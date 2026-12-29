//! Keeps the windows while the connection to the server is down, and makes it again.
//!
//! The windows show how the link is doing (see `window::keep`): less colour once nothing has
//! arrived for a while, nearly none once the connection is given up. Another connection needs a
//! new single-use token, which `--reconnect` names the command for.

#![warn(
    unsafe_op_in_unsafe_fn,
    clippy::allow_attributes,
    clippy::allow_attributes_without_reason,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::expect_used,
    clippy::multiple_unsafe_ops_per_block,
    clippy::panic,
    clippy::undocumented_unsafe_blocks,
    clippy::unwrap_used
)]

use std::collections::HashMap;
use std::net::SocketAddr;
use std::process::Stdio;
use std::time::Duration;

use anyhow::{bail, Context, Result};
use futures_util::StreamExt;
use oriel_proto::ControlMessage;
use tokio::sync::mpsc;
use tokio::time::Instant;
use tracing::{info, warn};

use crate::hosts::parse_uri;
use crate::quic::{self, Connected, OtherVersion, SessionTakenOver};
use crate::window::{ClientUiEvent, UiSender};

/// With nothing arriving for this long, the link is poor. The server sends its resource usage
/// every second, and answers this client's keep-alives.
const POOR_AFTER: Duration = Duration::from_secs(3);
/// With nothing arriving for this long, the connection is given up.
pub(crate) const LOST_AFTER: Duration = Duration::from_secs(10);
/// How long nothing arrives before this client asks for a sign of life. Often enough for
/// `POOR_AFTER`, and rarer than what the server sends anyway.
pub(crate) const KEEP_ALIVE: Duration = Duration::from_millis(1500);
/// How often to look whether something arrived.
const LOOK_EVERY: Duration = Duration::from_millis(500);

/// Wait before trying to connect again: doubled after each failure, up to the longest.
const RETRY_FIRST: Duration = Duration::from_secs(1);
const RETRY_LONGEST: Duration = Duration::from_secs(15);
/// A connection that ends before this counts as another failure. One that worked until the link
/// went away lasts longer.
const STABLE_AFTER: Duration = LOST_AFTER;
/// How long the command may take to print a URI.
const COMMAND_TIMEOUT: Duration = Duration::from_secs(20);
/// Exit status of the command when the server has ended, and its windows with it.
const EXIT_SERVER_ENDED: i32 = 3;

/// How long after connecting again the server may take to name its first window. After that it
/// has none, and the windows kept here are closed.
pub(crate) const FIRST_WINDOW_WAIT: Duration = Duration::from_secs(5);

/// How a picture is changed: the weights, in 1/256, of each pixel's own colour and of its grey.
/// Together they give the brightness.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Look {
    colour: u32,
    grey: u32,
}

/// 40% of the colour.
pub(crate) const POOR: Look = Look {
    colour: 102,
    grey: 154,
};
/// 10% of the colour, as KWin shows an app that does not respond, and 70% of the brightness, to
/// be told apart without colours too.
pub(crate) const LOST: Look = Look {
    colour: 18,
    grey: 161,
};

/// Added to the titles of the windows while the connection is lost.
pub(crate) const LOST_TITLE: &str = "（切断中）";

const ENDED: (&str, &str) = (
    "接続が終わりました",
    "接続先のOrielが終了したため、窓を閉じました。",
);
const TAKEN: (&str, &str) = (
    "接続が終わりました",
    "別の場所で開かれました。アプリは動き続けています。",
);
const OTHER_VERSION: (&str, &str) = (
    "接続が終わりました",
    "接続先のOrielが別の版に変わり、つなげないため、窓を閉じました。",
);
const RESTARTED: (&str, &str) = (
    "つなぎ直しました",
    "接続先のOrielが起動し直していたため、前の窓は閉じました。",
);

/// `bgra`, premultiplied, with `look`.
pub(crate) fn tinted(bgra: &[u8], look: Look) -> Vec<u8> {
    let mut out = bgra.to_vec();
    for pixel in out.as_chunks_mut::<4>().0 {
        let [b, g, r, _] = pixel.map(u32::from);
        // Rec. 601, never above the largest of the three, so the result stays premultiplied.
        let grey = (29 * b + 150 * g + 77 * r) >> 8;
        for channel in &mut pixel[..3] {
            #[expect(
                clippy::cast_possible_truncation,
                reason = "a mean of values up to 255, with weights of at most 256 in all"
            )]
            {
                *channel = ((u32::from(*channel) * look.colour + grey * look.grey) >> 8) as u8;
            }
        }
    }
    out
}

/// What the UI's messages for one connection go through.
type Control = (
    mpsc::UnboundedSender<ControlMessage>,
    mpsc::UnboundedReceiver<ControlMessage>,
);

/// Stay connected to `server` (an address, a certificate fingerprint and a token) until it ends
/// or another client takes the session. The shell command `reconnect` prints each further URI.
/// `ctrl_rx` carries the UI's messages for the first connection, and `greeting` starts each
/// later one.
pub async fn stay_connected(
    server: (SocketAddr, String, String),
    reconnect: &str,
    mut ctrl_rx: mpsc::UnboundedReceiver<ControlMessage>,
    greeting: &[ControlMessage],
    ui_tx: &UiSender,
) {
    let mut fingerprint = String::new();
    let mut connected = match connect(server, &mut fingerprint).await {
        Ok(connected) => connected,
        Err(err) => return tell(("接続できませんでした", &format!("{err:#}"))).await,
    };
    let mut backoff = RETRY_FIRST;
    loop {
        let since = Instant::now();
        let watcher = tokio::spawn(watch(connected.0.clone(), ui_tx.clone()));
        let end = quic::run_session(connected, true, ui_tx.clone(), ctrl_rx, None, None).await;
        watcher.abort();
        // A watcher that is just reporting must not do so after `LinkLost`.
        let _ = watcher.await;
        if end.as_ref().is_err_and(|err| err.is::<SessionTakenOver>()) {
            return tell(TAKEN).await;
        }
        info!(?end, "connection lost; keeping the windows");
        let _ = ui_tx.send(ClientUiEvent::LinkLost);
        if since.elapsed() >= STABLE_AFTER {
            backoff = RETRY_FIRST;
        }

        let before = fingerprint.clone();
        connected = match connect_again(reconnect, &mut fingerprint, &mut backoff).await {
            Again::Connected(connected) => connected,
            Again::ServerEnded => return tell(ENDED).await,
            Again::OtherVersion => return tell(OTHER_VERSION).await,
            Again::Taken => return tell(TAKEN).await,
        };
        let (ctrl_tx, next_rx): Control = mpsc::unbounded_channel();
        ctrl_rx = next_rx;
        for message in greeting {
            let _ = ctrl_tx.send(message.clone());
        }
        // A server makes its certificate when it starts, and counts its windows from 1.
        let same_server = fingerprint == before;
        info!(same_server, "connected again");
        let _ = ui_tx.send(ClientUiEvent::LinkRestored {
            ctrl_tx,
            same_server,
        });
        if !same_server {
            tell(RESTARTED).await;
        }
    }
}

/// Connect, and note the fingerprint of the server's certificate.
async fn connect(
    (address, server, token): (SocketAddr, String, String),
    fingerprint: &mut String,
) -> Result<Connected> {
    let connected = quic::connect_display(address, server.clone(), token).await?;
    *fingerprint = server;
    Ok(connected)
}

enum Again {
    Connected(Connected),
    ServerEnded,
    OtherVersion,
    Taken,
}

/// Try until there is a connection, or there is no use in trying.
async fn connect_again(command: &str, fingerprint: &mut String, backoff: &mut Duration) -> Again {
    let mut network = network_changes().await;
    loop {
        tokio::select! {
            () = tokio::time::sleep(*backoff) => {}
            () = next_connected(&mut network) => {
                info!("the network is back; connecting again");
                *backoff = RETRY_FIRST;
            }
        }
        *backoff = (*backoff * 2).min(RETRY_LONGEST);
        let attempt = async {
            let Some(uri) = new_uri(command).await? else {
                return Ok(Again::ServerEnded);
            };
            connect(parse_uri(&uri)?, fingerprint)
                .await
                .map(Again::Connected)
        };
        match attempt.await {
            Ok(again) => return again,
            Err(err) if err.is::<SessionTakenOver>() => return Again::Taken,
            Err(err) if err.is::<OtherVersion>() => {
                warn!(
                    error = format!("{err:#}"),
                    "cannot use the restarted server"
                );
                return Again::OtherVersion;
            }
            Err(err) => info!(error = format!("{err:#}"), "could not connect again yet"),
        }
    }
}

/// Run `command` for a new URI. `None` if it says that the server has ended.
async fn new_uri(command: &str) -> Result<Option<String>> {
    let run = tokio::process::Command::new("sh")
        .args(["-c", command])
        .stdin(Stdio::null())
        .stderr(Stdio::inherit())
        .kill_on_drop(true)
        .output();
    let output = tokio::time::timeout(COMMAND_TIMEOUT, run)
        .await
        .context("the reconnect command took too long")?
        .context("failed to run the reconnect command")?;
    if output.status.code() == Some(EXIT_SERVER_ENDED) {
        return Ok(None);
    }
    // Never put the output into an error or the log: a URI carries a token.
    let uri = String::from_utf8(output.stdout).ok().and_then(|text| {
        text.lines()
            .find(|l| l.starts_with("oriel://"))
            .map(str::to_owned)
    });
    match uri {
        Some(uri) if output.status.success() => Ok(Some(uri)),
        _ => bail!("the reconnect command gave no URI ({})", output.status),
    }
}

/// What the link is like, from when something last arrived.
#[derive(Debug)]
struct Silence {
    arrived: u64,
    last: Duration,
    looked: Duration,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum LinkState {
    Good,
    Poor,
    Lost,
}

impl Silence {
    /// `arrived` counts what has arrived until `now`.
    fn look(&mut self, arrived: u64, now: Duration) -> LinkState {
        // This computer slept for that long, or this process did not run. The server has given
        // up the connection by now, whatever had arrived here before.
        let away = now.saturating_sub(self.looked) >= LOST_AFTER;
        self.looked = now;
        if arrived != self.arrived {
            self.arrived = arrived;
            self.last = now;
        }
        match now.saturating_sub(self.last) {
            silent if away || silent >= LOST_AFTER => LinkState::Lost,
            silent if silent >= POOR_AFTER => LinkState::Poor,
            _ => LinkState::Good,
        }
    }
}

/// The time since boot, including the time this computer slept, which `Instant` leaves out.
fn boot_time() -> Duration {
    let mut time = libc::timespec {
        tv_sec: 0,
        tv_nsec: 0,
    };
    // SAFETY: the call writes one `timespec`, and this clock always exists.
    unsafe { libc::clock_gettime(libc::CLOCK_BOOTTIME, &mut time) };
    let part = |n: i64| u64::try_from(n).unwrap_or(0);
    Duration::from_secs(part(time.tv_sec)) + Duration::from_nanos(part(time.tv_nsec))
}

/// Tell the UI when nothing has arrived on `conn` for a while, and when something has again.
/// Closes `conn` when it has been silent for so long that it is lost, also while asleep.
async fn watch(conn: quinn::Connection, ui_tx: UiSender) {
    let datagrams = || conn.stats().udp_rx.datagrams;
    let now = boot_time();
    let mut silence = Silence {
        arrived: datagrams(),
        last: now,
        looked: now,
    };
    let mut before = LinkState::Good;
    loop {
        tokio::time::sleep(LOOK_EVERY).await;
        let state = silence.look(datagrams(), boot_time());
        if state == before {
            continue;
        }
        info!(?state, "the link changed");
        if state == LinkState::Lost {
            conn.close(0u32.into(), b"nothing arrived");
            return;
        }
        let _ = ui_tx.send(ClientUiEvent::LinkPoor(state == LinkState::Poor));
        before = state;
    }
}

const NETWORK_MANAGER: &str = "org.freedesktop.NetworkManager";
/// `NM_STATE_CONNECTED_LOCAL`; the states above are connected, too.
const NM_CONNECTED: u32 = 50;

type NetworkChanges = Option<zbus::proxy::SignalStream<'static>>;

/// The state changes `NetworkManager` reports. `None` without a system bus; without
/// `NetworkManager` there are none, and the next attempt waits for its time.
async fn network_changes() -> NetworkChanges {
    let subscribe = async {
        let bus = zbus::Connection::system().await?;
        let path = "/org/freedesktop/NetworkManager";
        zbus::Proxy::new_owned(bus, NETWORK_MANAGER, path, NETWORK_MANAGER)
            .await?
            .receive_signal("StateChanged")
            .await
    };
    subscribe
        .await
        .inspect_err(|err: &zbus::Error| warn!(error = %err, "cannot watch the network"))
        .ok()
}

/// Resolves when the network has come up; never if that cannot be told.
async fn next_connected(changes: &mut NetworkChanges) {
    if let Some(changes) = changes {
        while let Some(signal) = changes.next().await {
            if (signal.body().deserialize::<u32>()).is_ok_and(|state| state >= NM_CONNECTED) {
                return;
            }
        }
    }
    std::future::pending().await
}

/// Show a desktop notification.
async fn tell((summary, body): (&str, &str)) {
    let send = async {
        let hints: HashMap<&str, zbus::zvariant::Value<'_>> = HashMap::new();
        let actions: [&str; 0] = [];
        zbus::Connection::session()
            .await?
            .call_method(
                Some("org.freedesktop.Notifications"),
                "/org/freedesktop/Notifications",
                Some("org.freedesktop.Notifications"),
                "Notify",
                &(
                    "Oriel",
                    0u32,
                    "dev.knoll.Oriel",
                    summary,
                    body,
                    &actions[..],
                    hints,
                    -1i32,
                ),
            )
            .await
    };
    match tokio::time::timeout(Duration::from_secs(5), send).await {
        Ok(Ok(_)) => {}
        Ok(Err(err)) => warn!(error = %err, "could not show a notification"),
        Err(_) => warn!("showing a notification timed out"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_tint_takes_colour_and_keeps_alpha() {
        // Opaque red, a premultiplied half-transparent blue, transparent, and white.
        let bgra = [
            0, 0, 255, 255, 128, 0, 0, 128, 0, 0, 0, 0, 255, 255, 255, 255,
        ];
        let spread = |p: &[u8]| p[..3].iter().max().unwrap() - p[..3].iter().min().unwrap();
        let poor = tinted(&bgra, POOR);
        let lost = tinted(&bgra, LOST);
        for (i, pixel) in bgra.chunks(4).enumerate() {
            let [poor, lost] = [&poor, &lost].map(|t| &t[i * 4..i * 4 + 4]);
            assert_eq!((poor[3], lost[3]), (pixel[3], pixel[3]));
            assert!(poor[..3].iter().all(|&c| c <= pixel[3]), "{poor:?}");
            if spread(pixel) > 0 {
                assert!(spread(pixel) > spread(poor) && spread(poor) > 2 * spread(lost));
            }
        }
        assert_eq!(poor[12..], [255; 4], "white stays white on a poor link");
        assert!(lost[12] < 200, "and gets darker on a lost one");
    }

    #[test]
    fn silence_makes_the_link_poor_and_then_lost_also_while_asleep() {
        let s = Duration::from_secs;
        let mut silence = Silence {
            arrived: 1,
            last: s(100),
            looked: s(100),
        };
        assert_eq!(silence.look(2, s(101)), LinkState::Good);
        assert_eq!(silence.look(2, s(103)), LinkState::Good);
        assert_eq!(silence.look(2, s(104)), LinkState::Poor);
        assert_eq!(silence.look(3, s(105)), LinkState::Good);
        // A short sleep only counts as silence.
        assert_eq!(silence.look(3, s(109)), LinkState::Poor);
        assert_eq!(silence.look(3, s(115)), LinkState::Lost);
        // After a long one, what had arrived before it means nothing.
        assert_eq!(silence.look(4, s(116)), LinkState::Good);
        assert_eq!(silence.look(5, s(200)), LinkState::Lost);
    }

    #[tokio::test]
    async fn the_reconnect_command_says_what_to_do() {
        let uri = new_uri("echo note; echo oriel://h:1?fp=a").await.unwrap();
        assert_eq!(uri.as_deref(), Some("oriel://h:1?fp=a"));
        assert!(new_uri("exit 3").await.unwrap().is_none());
        assert!(new_uri("exit 255").await.is_err());
        assert!(new_uri("true").await.is_err());
        let err = new_uri("echo oriel://secret; exit 1").await.unwrap_err();
        assert!(!format!("{err:#}").contains("secret"));
    }
}
