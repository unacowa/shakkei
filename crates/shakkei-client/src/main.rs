//! Shakkei client entrypoint.
//!
//! Connects to a Shakkei server over QUIC (directly or SSH-bootstrapped),
//! renders rootless remote windows & native `xdg_popup`s via `smithay-client-toolkit`,
//! and bridges local PipeWire audio.

use shakkei_client::{audio, link, quic, window, xfer};

use std::net::SocketAddr;

use anyhow::{Context, Result};
use clap::{CommandFactory, Parser, Subcommand};
use shakkei_proto::{config, ControlMessage};
use tokio::sync::mpsc;
use tracing::error;
use tracing_subscriber::layer::SubscriberExt;
use tracing_subscriber::util::SubscriberInitExt;
use tracing_subscriber::{EnvFilter, Layer};

use shakkei_client::hosts::{
    load_client_settings, parse_uri, resolve_uri, ssh_bootstrap, take_env_secret, RenderScaleCap,
    TOKEN_ENV, URI_ENV,
};
use shakkei_client::window::ClientUiEvent;

#[derive(Debug, Parser)]
#[command(name = "shakkei-client", about = "Shakkei client")]
struct Cli {
    #[command(subcommand)]
    subcommand: Option<ClientSubcommand>,

    /// Read the connection URI printed by `shakkei-server attach`
    /// (shakkei://host:port?fp=...&token=...) from stdin. Only `-` is accepted: a URI
    /// on the command line would expose its token to other local users. The URI can also be
    /// given in $SHAKKEI_URI.
    #[arg(long, value_name = "-")]
    uri: Option<String>,

    /// Keep the windows when the connection is lost, and connect again with the URI this shell
    /// command prints. It exits with status 3 if the server has ended, which closes them.
    #[arg(long, value_name = "COMMAND", requires = "uri")]
    reconnect: Option<String>,

    /// Server UDP address (if not using a URI); the token goes in $SHAKKEI_TOKEN.
    #[arg(long)]
    server: Option<SocketAddr>,

    /// Expected server TLS certificate SHA-256 hex fingerprint (if not using --uri).
    #[arg(long)]
    fingerprint: Option<String>,

    /// Host PipeWire microphone source name or serial to use (default: system default).
    #[arg(long)]
    mic: Option<String>,

    /// Cap remote window render scale (uncapped, 2.0, 1.5, or 1.0).
    #[arg(long)]
    max_scale: Option<String>,

    /// Permit `shakkei-client trace` to stream the log, which is refused otherwise. `trace --save` needs no permission.
    #[arg(long)]
    allow_trace: bool,

    /// Show streaming statistics in the top left corner of each window. Ctrl+Alt+Shift+S
    /// turns them on and off at any time.
    #[arg(long, global = true)]
    stats: bool,
}

#[derive(Debug, Subcommand)]
enum ClientSubcommand {
    /// Connect to a remote host or local user via SSH (`ssh <target> shakkei-server attach`).
    Connect {
        /// SSH target (`user@host`, `otheruser@localhost`, etc.).
        target: String,

        /// Remote path to `shakkei-server` binary.
        #[arg(long)]
        server_bin: Option<String>,

        /// UDP port or inclusive port range (`7443`, `7443-7462`) the remote server must
        /// listen on. Without it, the server uses any free port.
        #[arg(long, value_name = "PORT[-END]")]
        port: Option<shakkei_proto::PortRange>,

        /// Disable PipeWire audio bridging.
        #[arg(long)]
        no_audio: bool,

        /// Host PipeWire microphone source name or serial to use (default: system default).
        #[arg(long)]
        mic: Option<String>,

        /// Cap remote window render scale (uncapped, 2.0, 1.5, or 1.0).
        #[arg(long)]
        max_scale: Option<String>,

        /// Optional remote GUI application command to launch immediately upon connecting.
        #[arg(last = true)]
        command: Vec<String>,
    },

    /// Show the settings in effect (from `~/.config/shakkei/config.toml`) and any mistakes in
    /// them. Fails if there are any.
    Config,

    /// Attach to a running client's live tracing stream without restarting it.
    Trace {
        /// Filter directive (e.g. `shakkei_client::audio=debug`, `debug`).
        #[arg(long, default_value = shakkei_proto::live_trace::DEFAULT_CLIENT_FILTER)]
        filter: String,

        /// Stop automatically after this many seconds (streams until Ctrl-C if omitted).
        #[arg(long)]
        duration: Option<u64>,

        /// Override the live trace Unix socket path.
        #[arg(long)]
        socket: Option<std::path::PathBuf>,

        /// Write what the flight recorder holds of the last minutes to this file instead: a
        /// Perfetto trace of the stages of video frames, for `ui.perfetto.dev`.
        #[arg(long)]
        save: Option<std::path::PathBuf>,
    },
}

fn main() -> Result<()> {
    shakkei_proto::heap::share();
    let cli = Cli::parse();
    if let Some(ClientSubcommand::Trace {
        filter,
        duration,
        socket,
        save,
    }) = cli.subcommand
    {
        let sock_path = match socket {
            Some(path) => path,
            None => shakkei_proto::live_trace::default_trace_socket_path(
                shakkei_proto::live_trace::CLIENT_TRACE_SOCKET_NAME,
            )?,
        };
        if let Some(into) = save {
            return shakkei_proto::live_trace::save_flight_record(&sock_path, &into);
        }
        return shakkei_proto::live_trace::run_trace_client(&sock_path, Some(filter), duration);
    }

    let settings = config::load();
    if matches!(cli.subcommand, Some(ClientSubcommand::Config)) {
        print!("{}", settings.describe(&["client"]));
        std::process::exit(i32::from(!settings.problems.is_empty()));
    }
    shakkei_client::stats::set_visible(cli.stats || settings.config.client.show_statistics);
    if cli.allow_trace {
        shakkei_proto::live_trace::set_allowed(true);
    }
    shakkei_proto::flight::start(shakkei_proto::flight::MEGABYTES);
    let (live_layer, live_handle) = shakkei_proto::live_trace::layer();
    let fmt_filter = EnvFilter::from_default_env().add_directive("info".parse()?);
    tracing_subscriber::registry()
        .with(tracing_subscriber::fmt::layer().with_filter(fmt_filter))
        .with(live_layer)
        .init();
    settings.install();

    let _live_trace_server = shakkei_proto::live_trace::default_trace_socket_path(
        shakkei_proto::live_trace::CLIENT_TRACE_SOCKET_NAME,
    )
    .and_then(|sock_path| {
        shakkei_proto::live_trace::LiveTraceServer::start(
            sock_path,
            live_handle,
            shakkei_proto::live_trace::DEFAULT_CLIENT_FILTER,
        )
    })
    .map_err(|err| tracing::warn!(error = %err, "live trace socket unavailable"))
    .ok();

    // Taken before any threads start, and removed so nothing this client starts inherits them.
    let env_uri = take_env_secret(URI_ENV);
    let env_token = take_env_secret(TOKEN_ENV);

    xfer::cleanup_stale_in_background();
    xfer::unmount_on_termination_signals();
    let result = match cli.subcommand {
        Some(ClientSubcommand::Trace { .. } | ClientSubcommand::Config) => {
            unreachable!("handled above")
        }
        Some(ClientSubcommand::Connect {
            target,
            server_bin,
            port,
            no_audio,
            mic,
            max_scale,
            command,
        }) => {
            audio::set_mic_target(mic);
            let scale_cap = match max_scale {
                Some(s) => RenderScaleCap::parse_cli(&s)?,
                None => load_client_settings().max_scale,
            };
            let uri = ssh_bootstrap(&target, server_bin.as_deref(), port)?;
            let (server, fingerprint, token) = parse_uri(&uri)?;
            let initial_exec = if command.is_empty() {
                None
            } else {
                Some(command.join(" "))
            };
            run_gui_session(
                server,
                fingerprint,
                token,
                !no_audio,
                scale_cap,
                initial_exec,
                None,
            )
        }
        None => {
            audio::set_mic_target(cli.mic);
            let cli_max_scale = cli
                .max_scale
                .as_deref()
                .map(RenderScaleCap::parse_cli)
                .transpose()?;
            let effective_scale_cap =
                cli_max_scale.unwrap_or_else(|| load_client_settings().max_scale);
            if let Some(uri) = resolve_uri(cli.uri.as_deref(), env_uri)? {
                let (server, fingerprint, token) = parse_uri(&uri)?;
                run_gui_session(
                    server,
                    fingerprint,
                    token,
                    true,
                    effective_scale_cap,
                    None,
                    cli.reconnect,
                )
            } else if let (Some(server), Some(fp)) = (cli.server, cli.fingerprint) {
                let token = env_token
                    .with_context(|| format!("--server/--fingerprint need {TOKEN_ENV} set"))?;
                let scale_cap = effective_scale_cap;
                run_gui_session(server, fp, token, true, scale_cap, None, None)
            } else {
                Cli::command()
                    .error(
                        clap::error::ErrorKind::MissingRequiredArgument,
                        format!("nothing to connect to: give --uri - (or {URI_ENV}) or connect"),
                    )
                    .exit()
            }
        }
    };
    // Files offered by servers vanish from the local clipboard with this process.
    xfer::unmount();
    result
}

fn run_gui_session(
    server: SocketAddr,
    fingerprint: String,
    token: String,
    enable_audio: bool,
    max_scale: RenderScaleCap,
    initial_exec: Option<String>,
    reconnect: Option<String>,
) -> Result<()> {
    let (ui_tx, ui_rx) = window::create_ui_channel();
    let (ctrl_tx, ctrl_rx) = mpsc::unbounded_channel();

    let settings = load_client_settings();
    let greeting = [
        ControlMessage::ServerDownscale {
            enabled: settings.downscale_hidpi,
        },
        ControlMessage::StreamLimits(settings.stream_limits()),
    ];
    for message in &greeting {
        let _ = ctrl_tx.send(message.clone());
    }
    if let Some(exec) = initial_exec {
        let _ = ctrl_tx.send(ControlMessage::LaunchApp { exec });
    }

    std::thread::Builder::new()
        .name("shakkei-net".into())
        .spawn(move || {
            let rt = tokio::runtime::Builder::new_multi_thread()
                .enable_all()
                .build()
                .expect("failed to build tokio runtime");
            rt.block_on(async move {
                if let Some(command) = reconnect {
                    let server = (server, fingerprint, token);
                    link::stay_connected(server, &command, ctrl_rx, &greeting, &ui_tx).await;
                    let _ = ui_tx.send(ClientUiEvent::Disconnected);
                    return;
                }
                if let Err(err) = quic::run_client(
                    server,
                    fingerprint,
                    token,
                    enable_audio,
                    1.0,
                    ui_tx.clone(),
                    ctrl_rx,
                )
                .await
                {
                    error!(error = %err, "QUIC client exited with error");
                    let _ = ui_tx.send(ClientUiEvent::Disconnected);
                }
            });
        })
        .context("failed to spawn client network thread")?;

    window::run_event_loop(ui_rx, ctrl_tx, max_scale)
}
