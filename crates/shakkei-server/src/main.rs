//! Shakkei server entrypoint.
//!
//! Runs a headless Wayland compositor as the user's graphical session and streams its windows
//! and audio over QUIC.

use shakkei_server::{audio, compositor, gpu, login_session, quic, session, shell_env, wallet};

use std::os::unix::fs::OpenOptionsExt;
use std::os::unix::process::CommandExt;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::Duration;

use anyhow::{Context, Result};
use clap::{Parser, Subcommand};
use serde::{Deserialize, Serialize};
use shakkei_proto::config;
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};
use tokio::net::{UnixListener, UnixStream};
use tokio::signal::unix::{signal, SignalKind};
use tracing::{error, info, warn};
use tracing_subscriber::layer::SubscriberExt;
use tracing_subscriber::util::SubscriberInitExt;
use tracing_subscriber::{EnvFilter, Layer};

/// How long the server's end waits for the compositor to let go of the GPU and the apps.
const COMPOSITOR_STOP_TIMEOUT: Duration = Duration::from_secs(2);
/// How long the server's end waits for the clients to hear of it.
const GOODBYE_TIMEOUT: Duration = Duration::from_millis(500);

/// TTL for single-use tokens minted via `attach` / control socket.
const ATTACH_TOKEN_TTL: Duration = Duration::from_secs(60);
/// Exit status of `attach --reconnect` when no server runs any more.
const EXIT_SERVER_ENDED: i32 = 3;
/// TTL for the initial single-use token in foreground mode.
const FOREGROUND_TOKEN_TTL: Duration = Duration::from_secs(300);

#[derive(Debug, Parser)]
#[command(
    name = "shakkei-server",
    about = "Shakkei headless app server",
    // Server options belong after a subcommand (`attach --no-gpu`); before it they'd be ignored.
    args_conflicts_with_subcommands = true
)]
struct Cli {
    #[command(subcommand)]
    subcommand: Option<ServerSubcommand>,

    /// IP to bind the QUIC server on, optionally with a UDP port or inclusive port range:
    /// `0.0.0.0`, `0.0.0.0:7443`, `0.0.0.0:7443-7462`, `[::]:7443`. Without a port, any
    /// free port is used; with one, the server only starts if it can bind a port in it.
    #[arg(long, default_value = "0.0.0.0", value_name = "IP[:PORT[-END]]")]
    listen: quic::ListenSpec,

    /// Run quietly as a background daemon (used internally by `attach`).
    #[arg(long, hide = true)]
    daemon: bool,

    /// Disable embedded XWayland support (Wayland-only session).
    #[arg(long)]
    no_xwayland: bool,

    /// Permit `shakkei-server trace` to stream the log, which is refused otherwise. `trace --save` needs no permission.
    #[arg(long)]
    allow_trace: bool,

    /// Accepted for units that give it: the server always is the user's graphical session.
    #[arg(long, hide = true)]
    session: bool,

    #[command(flatten)]
    gpu: GpuArgs,

    /// Target GUI application and arguments to launch in the session.
    #[arg(last = true)]
    command: Vec<String>,
}

#[derive(Debug, Subcommand)]
enum ServerSubcommand {
    /// Attach to an existing persistent user session (or start one) and print a fresh connect URI.
    Attach {
        /// Where a newly started daemon listens, as for the server's own `--listen`. With a
        /// port or range, attaching to an already running daemon also requires its port to
        /// be in it.
        #[arg(long, default_value = "0.0.0.0", value_name = "IP[:PORT[-END]]")]
        listen: quic::ListenSpec,

        /// Hostname or IP to embed in the printed URI (defaults to listen IP).
        #[arg(long)]
        host: Option<String>,

        /// Disable embedded XWayland support when starting a new daemon.
        #[arg(long)]
        no_xwayland: bool,

        /// Bind the printed URI's token to the client certificate with this SHA-256 hex
        /// fingerprint: only a client holding that certificate's private key can use it.
        #[arg(long, value_name = "SHA256", value_parser = parse_cert_fingerprint)]
        client_fp: Option<String>,

        /// For a client making a lost connection again: exit with status 3 if no server runs
        /// any more, and refuse the client if another one has connected in the meantime.
        #[arg(long, conflicts_with = "replace")]
        reconnect: bool,

        /// If the running server speaks a different protocol version than this binary (it
        /// is from an older or newer install), stop it and start this version. Its apps are
        /// closed.
        #[arg(long)]
        replace: bool,

        /// Accepted for older launchers; there is one kind of session.
        #[arg(long, hide = true, value_parser = ["auto", "guest"])]
        session: Option<String>,

        #[command(flatten)]
        gpu: GpuArgs,
    },
    /// Stop this user's running server, closing its apps.
    Stop,
    /// List the open windows of this user's running server as JSON
    /// (`[{"id", "title", "app_id", "pid"}]`).
    Windows,
    /// Ask windows of this user's running server to close, as their close buttons do. The app
    /// decides what happens next: it may save its state and exit, or ask the user first.
    CloseWindows {
        /// Window IDs from `shakkei-server windows`; all windows if none are given.
        ids: Vec<shakkei_proto::WindowId>,
    },
    /// Make sure a password store (`org.freedesktop.secrets`) runs on the user bus, starting one
    /// in this user's running session if none does, and print its state as JSON. Fails if none
    /// could be started. Apps started without theirs may drop what they had encrypted with it.
    Secrets,
    /// Attach to a running server's live tracing stream without restarting it.
    Trace {
        /// Filter directive (e.g. `shakkei_server::quic=debug`, `debug`).
        #[arg(long, default_value = shakkei_proto::live_trace::DEFAULT_SERVER_FILTER)]
        filter: String,

        /// Stop automatically after this many seconds (streams until Ctrl-C if omitted).
        #[arg(long)]
        duration: Option<u64>,

        /// Override the live trace Unix socket path.
        #[arg(long)]
        socket: Option<PathBuf>,

        /// Write what the flight recorder holds of the last minutes to this file instead: a
        /// Perfetto trace of the stages of video frames, for `ui.perfetto.dev`.
        #[arg(long)]
        save: Option<PathBuf>,
    },
    /// Show the settings in effect (from `~/.config/shakkei/config.toml`) and any mistakes in
    /// them. Fails if there are any.
    Config,
    /// Print the environment for `attach`'s login-shell environment resolution.
    #[command(name = shell_env::PRINT_SUBCOMMAND, hide = true)]
    PrintShellEnv,
}

/// GPU acceleration options for apps in the session.
#[derive(Debug, Clone, clap::Args)]
struct GpuArgs {
    /// DRM render node apps render on (default: the first hardware GPU EGL reports).
    #[arg(long, value_name = "PATH", conflicts_with = "no_gpu")]
    render_node: Option<PathBuf>,

    /// Disable GPU acceleration; apps render in software and share frames via `wl_shm`.
    #[arg(long)]
    no_gpu: bool,
}

impl GpuArgs {
    fn mode(&self) -> gpu::GpuMode {
        match (&self.render_node, self.no_gpu) {
            (_, true) => gpu::GpuMode::Disabled,
            (Some(path), false) => gpu::GpuMode::Node(path.clone()),
            (None, false) => gpu::GpuMode::Auto,
        }
    }

    fn push_args(&self, cmd: &mut Command) {
        if self.no_gpu {
            cmd.arg("--no-gpu");
        }
        if let Some(path) = &self.render_node {
            cmd.arg("--render-node").arg(path);
        }
    }
}

/// What `attach` asks the daemon for over the control socket, as one JSON line.
#[derive(Debug, Default, Serialize, Deserialize)]
struct ControlSockRequest {
    /// Client certificate fingerprint to bind the minted token to.
    #[serde(default)]
    client_fp: Option<String>,
    /// See [`quic::TokenGrant::reconnect`].
    #[serde(default)]
    reconnect: bool,
    /// Asks for a [`WindowList`] instead of connect details.
    #[serde(default)]
    windows: bool,
    /// Asks these windows to close, or all of them if this is empty, and for a [`WindowList`]
    /// of the ones that were asked.
    #[serde(default)]
    close: Option<Vec<shakkei_proto::WindowId>>,
    /// Asks for a password store to run, and for its [`wallet::WalletSnapshot`].
    #[serde(default)]
    secrets: bool,
}

#[derive(Debug, Serialize, Deserialize)]
struct WindowList {
    windows: Vec<compositor::WindowInfo>,
}

#[derive(Debug, Serialize, Deserialize)]
struct ControlSockInfo {
    port: u16,
    fp: String,
    token: String,
    /// The daemon's [`shakkei_proto::PROTOCOL_VERSION`]; older daemons do not send it.
    #[serde(default)]
    protocol: Option<u32>,
}

/// How long `stop` waits for a stopped daemon to clean up its session and exit.
const STOP_TIMEOUT: Duration = Duration::from_secs(20);

/// How long the daemon waits for `attach`'s request line.
const CONTROL_REQUEST_TIMEOUT: Duration = Duration::from_secs(5);

/// A SHA-256 certificate fingerprint: 64 hex digits, normalized to lowercase.
fn parse_cert_fingerprint(s: &str) -> Result<String, String> {
    if s.len() == 64 && s.bytes().all(|b| b.is_ascii_hexdigit()) {
        Ok(s.to_ascii_lowercase())
    } else {
        Err("expected a SHA-256 fingerprint of 64 hex digits".into())
    }
}

fn main() -> Result<()> {
    shakkei_proto::heap::init();
    let cli = Cli::parse();
    if matches!(cli.subcommand, Some(ServerSubcommand::PrintShellEnv)) {
        return shell_env::print_env();
    }
    if matches!(cli.subcommand, Some(ServerSubcommand::Config)) {
        let settings = config::load();
        print!("{}", settings.describe(&["presence", "performance"]));
        std::process::exit(i32::from(!settings.problems.is_empty()));
    }
    if let Some(ServerSubcommand::Trace {
        filter,
        duration,
        socket,
        save,
    }) = cli.subcommand
    {
        let sock_path = match socket {
            Some(path) => path,
            None => shakkei_proto::live_trace::default_trace_socket_path(
                shakkei_proto::live_trace::SERVER_TRACE_SOCKET_NAME,
            )?,
        };
        if let Some(into) = save {
            return shakkei_proto::live_trace::save_flight_record(&sock_path, &into);
        }
        return shakkei_proto::live_trace::run_trace_client(&sock_path, Some(filter), duration);
    }
    // A server started by hand, from a service or from cron gets the login-shell environment
    // here, before the runtime starts any threads (`attach` resolves it for its own daemon).
    let startup_env = cli.subcommand.is_none().then(shell_env::apply_at_startup);

    tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()
        .context("failed to start the tokio runtime")?
        .block_on(run(cli, startup_env))
}

async fn run(cli: Cli, startup_env: Option<shell_env::StartupOutcome>) -> Result<()> {
    // Validate host XDG_RUNTIME_DIR up front (strict 0700 owned by current UID, no /tmp fallback).
    let host_runtime_dir = session::validate_host_runtime_dir()?;

    if let Some(ServerSubcommand::Attach {
        listen,
        host,
        no_xwayland,
        client_fp,
        reconnect,
        replace,
        session: _,
        gpu,
    }) = cli.subcommand
    {
        let request = ControlSockRequest {
            client_fp,
            reconnect,
            ..Default::default()
        };
        return run_attach(
            &host_runtime_dir,
            listen,
            host,
            no_xwayland,
            replace,
            &gpu,
            &request,
        )
        .await;
    }
    let window_request = match &cli.subcommand {
        Some(ServerSubcommand::Windows) => Some(ControlSockRequest {
            windows: true,
            ..Default::default()
        }),
        Some(ServerSubcommand::CloseWindows { ids }) => Some(ControlSockRequest {
            close: Some(ids.clone()),
            ..Default::default()
        }),
        _ => None,
    };
    if let Some(request) = window_request {
        let list: WindowList =
            query_control_socket(&session::control_socket_path(&host_runtime_dir), &request)
                .await
                .context("no Shakkei server that can list windows is running for this user")?;
        println!("{}", serde_json::to_string(&list.windows)?);
        return Ok(());
    }
    if matches!(cli.subcommand, Some(ServerSubcommand::Secrets)) {
        let request = ControlSockRequest {
            secrets: true,
            ..Default::default()
        };
        let status: wallet::WalletSnapshot =
            query_control_socket(&session::control_socket_path(&host_runtime_dir), &request)
                .await
                .context("no Shakkei server that can start a password store is running")?;
        println!("{}", serde_json::to_string(&status)?);
        // Without any password store installed there is nothing an app could lose.
        let none_installed = matches!(
            status.state,
            shakkei_proto::SecretsServiceState::Unavailable { .. }
        );
        let running = matches!(
            status.state,
            shakkei_proto::SecretsServiceState::RunningHosted
                | shakkei_proto::SecretsServiceState::RunningExternal
        );
        std::process::exit(i32::from(
            !(none_installed || running && status.error.is_none()),
        ));
    }
    if matches!(cli.subcommand, Some(ServerSubcommand::Stop)) {
        let sock_path = session::control_socket_path(&host_runtime_dir);
        return match stop_daemon(&sock_path).await? {
            Some(pid) => {
                eprintln!("stopped the Shakkei server (pid {pid})");
                Ok(())
            }
            None => {
                eprintln!("no Shakkei server is running for this user");
                Ok(())
            }
        };
    }

    if let Some(ServerSubcommand::Trace { .. }) = cli.subcommand {
        unreachable!("handled in main()");
    }

    if cli.allow_trace {
        shakkei_proto::live_trace::set_allowed(true);
    }
    shakkei_proto::flight::start(shakkei_proto::flight::MEGABYTES);
    let (live_layer, live_handle) = shakkei_proto::live_trace::layer();
    let fmt_filter = EnvFilter::from_default_env()
        .add_directive("info".parse()?)
        // Render nodes never grant DRM master; smithay warns about it regardless.
        .add_directive("smithay::backend::drm::device::fd=error".parse()?);
    tracing_subscriber::registry()
        .with(tracing_subscriber::fmt::layer().with_filter(fmt_filter))
        .with(live_layer)
        .init();

    config::load().install();

    let trace_sock = host_runtime_dir.join(shakkei_proto::live_trace::SERVER_TRACE_SOCKET_NAME);
    let _live_trace_server = match shakkei_proto::live_trace::LiveTraceServer::start(
        trace_sock,
        live_handle,
        shakkei_proto::live_trace::DEFAULT_SERVER_FILTER,
    ) {
        Ok(srv) => Some(srv),
        Err(err) => {
            warn!(error = %err, "live trace socket unavailable");
            None
        }
    };

    match startup_env {
        Some(shell_env::StartupOutcome::Applied(count)) => {
            info!(count, "applied variables from the login shell environment")
        }
        Some(shell_env::StartupOutcome::Fallback(count, err)) => warn!(
            count,
            error = format!("{err:#}"),
            "login shell environment unavailable; using a minimal login environment"
        ),
        Some(shell_env::StartupOutcome::NoLoginShell(reason)) => warn!(
            reason,
            "no login shell to read an environment from; using the inherited environment"
        ),
        Some(shell_env::StartupOutcome::NotApplied(err)) => warn!(
            error = format!("{err:#}"),
            "login shell environment not applied; using the inherited environment"
        ),
        Some(shell_env::StartupOutcome::Skipped) => {
            info!("login shell environment skipped (SHAKKEI_SKIP_SHELL_ENV)")
        }
        Some(shell_env::StartupOutcome::ResolvedByAttach) | None => {}
    }

    let control_sock = session::control_socket_path(&host_runtime_dir);

    // There is deliberately no flag to supply a token: another local user could read it
    // from this process's arguments. Clients get one from `attach` instead.
    let token = generate_ephemeral_token()?;
    let initial_ttl = if cli.daemon {
        ATTACH_TOKEN_TTL
    } else {
        FOREGROUND_TOKEN_TTL
    };
    let creds = Arc::new(quic::generate_ephemeral_credentials(token, initial_ttl)?);

    // Bind before setting up the session, so a server that cannot get a port in the
    // requested range fails without starting anything.
    let endpoint = quic::bind_endpoint(creds.server_config.clone(), cli.listen)?;
    let port = endpoint
        .local_addr()
        .context("failed to read the bound QUIC address")?
        .port();

    let mut session_guard = session::SessionGuard::init(&host_runtime_dir)?;

    if let Err(err) = audio::ensure_virtual_audio_devices() {
        warn!(error = %err, "no virtual audio devices at startup");
    }

    // Files the client puts on the clipboard appear here, streamed on demand.
    let xfer_mount = match shakkei_proto::xfer_fuse::XferMount::mount(
        &session_guard.runtime_dir().join(session::XFER_MOUNT_DIR),
        tokio::runtime::Handle::current(),
    ) {
        Ok(mount) => {
            let mount = Arc::new(mount);
            session_guard.set_xfer_mount(Arc::clone(&mount));
            Some(mount)
        }
        Err(err) => {
            warn!(error = %format!("{err:#}"), "file transfer unavailable: cannot mount FUSE");
            None
        }
    };

    let (comp_handle, event_rx, mut comp_exited) =
        compositor::start_compositor(compositor::Options {
            command: cli.command,
            xwayland: !cli.no_xwayland,
            gpu: cli.gpu.mode(),
            presence: shakkei_proto::config::get().presence,
        })?;
    info!(
        socket = ?comp_handle.socket_name,
        session_dir = %session_guard.runtime_dir().display(),
        "headless Wayland compositor ready"
    );
    let share_tx = comp_handle.cmd_tx.clone();
    session_guard.desktop().screen_share.connect(
        move |request| {
            let _ = share_tx.send(compositor::CompositorCommand::Share(request));
        },
        session::apply_session_env,
    );
    session_guard.announce(&comp_handle.socket_name, !cli.no_xwayland);
    let wayland_socket = wallet::wayland_socket_path(&host_runtime_dir, &comp_handle.socket_name);
    let wallet_mgr = wallet::WalletManager::start_manager(wallet::WalletConfig::detect(
        login_session::user_bus_address(&host_runtime_dir),
        &host_runtime_dir,
        wayland_socket,
    ));
    let compositor_tx = comp_handle.cmd_tx.clone();
    // The initial command waits for this, so what it starts through D-Bus finds the session.
    let _ = comp_handle
        .cmd_tx
        .send(compositor::CompositorCommand::SessionReady);

    let owns_control_sock = Arc::new(AtomicBool::new(false));
    let sock_creds = Arc::clone(&creds);
    let sock_path_task = control_sock.clone();
    let sock_cmd_tx = comp_handle.cmd_tx.clone();
    let sock_wallet_mgr = Arc::clone(&wallet_mgr);
    let owns_flag = Arc::clone(&owns_control_sock);
    tokio::spawn(async move {
        if let Err(err) = run_control_socket(
            &sock_path_task,
            port,
            sock_creds,
            sock_cmd_tx,
            sock_wallet_mgr,
            owns_flag,
        )
        .await
        {
            warn!(error = %err, "control Unix socket failed");
        }
    });

    let server_creds = quic::EphemeralCredentials {
        server_config: creds.server_config.clone(),
        cert_sha256_hex: creds.cert_sha256_hex.clone(),
        valid_tokens: Arc::clone(&creds.valid_tokens),
    };

    let mut sigterm = signal(SignalKind::terminate())?;
    let mut sigint = signal(SignalKind::interrupt())?;
    // A closed terminal or SSH session sends SIGHUP, whose default action would skip the
    // session cleanup below.
    let mut sighup = signal(SignalKind::hangup())?;

    let mut compositor_runs = true;
    let server_res = tokio::select! {
        res = quic::run_server(
            endpoint.clone(),
            server_creds,
            comp_handle,
            event_rx,
            xfer_mount.clone(),
            session_guard.desktop(),
        ) => res,
        _ = sigterm.recv() => {
            info!("received SIGTERM; shutting down");
            Ok(())
        }
        _ = sigint.recv() => {
            info!("received SIGINT; shutting down");
            Ok(())
        }
        _ = sighup.recv() => {
            info!("received SIGHUP; shutting down");
            Ok(())
        }
        _ = &mut comp_exited => {
            compositor_runs = false;
            // Keeping the server up would leave `attach` handing out URIs for a session
            // that can show nothing; shut down so the next `attach` starts a fresh one.
            error!("headless compositor stopped; shutting down");
            Err(anyhow::anyhow!("headless compositor stopped"))
        }
    };

    // The hosted secrets daemon first: it locks and flushes its collections, and is an app of
    // the session itself.
    wallet_mgr.shutdown().await;
    // Then the compositor, and with it the apps' display: the transfer filesystem, which they
    // may be reading, goes after them, and no thread is left in the GPU driver when the
    // process's exit handlers take that down. The connections and their encoders end with the
    // runtime, after this returns; it waits for encodes that have begun.
    if compositor_runs
        && compositor_tx
            .send(compositor::CompositorCommand::Stop)
            .is_ok()
        && tokio::time::timeout(COMPOSITOR_STOP_TIMEOUT, comp_exited)
            .await
            .is_err()
    {
        warn!("the compositor did not stop in time; exiting without it");
    }

    if owns_control_sock.load(Ordering::SeqCst) {
        let _ = std::fs::remove_file(&control_sock);
    }
    drop(session_guard);
    // Last, so that a client that asks for the server again finds that it has ended. Without
    // this it would wait for a lost link to come back.
    endpoint.close(0u32.into(), b"server ended");
    let _ = tokio::time::timeout(GOODBYE_TIMEOUT, endpoint.wait_idle()).await;

    server_res
}

async fn run_control_socket(
    sock_path: &Path,
    port: u16,
    creds: Arc<quic::EphemeralCredentials>,
    cmd_tx: compositor::CommandSender,
    wallet_mgr: Arc<wallet::WalletManager>,
    owns_control_sock: Arc<AtomicBool>,
) -> Result<()> {
    if sock_path.exists() {
        if UnixStream::connect(sock_path).await.is_ok() {
            warn!(
                path = %sock_path.display(),
                "another server owns the control socket; `shakkei-server attach` will \
                 connect to that one, not this one"
            );
            return Ok(());
        }
        let _ = std::fs::remove_file(sock_path);
    }

    let listener = UnixListener::bind(sock_path)
        .with_context(|| format!("failed to bind control socket {}", sock_path.display()))?;
    session::set_mode(sock_path, 0o600)?;
    owns_control_sock.store(true, Ordering::SeqCst);
    info!(path = %sock_path.display(), "control Unix socket listening (mode 0600)");
    info!("run `shakkei-server attach --host <addr>` to print a connect URI");
    login_session::notify_ready();

    loop {
        let (stream, _) = listener.accept().await?;
        let creds = Arc::clone(&creds);
        let cmd_tx = cmd_tx.clone();
        let wallet_mgr = Arc::clone(&wallet_mgr);
        tokio::spawn(async move {
            if let Err(err) =
                answer_control_request(stream, port, &creds, &cmd_tx, &wallet_mgr).await
            {
                warn!(error = %err, "control socket request failed");
            }
        });
    }
}

/// Answer one request on the control socket: list or close windows, make sure a password store
/// runs, or mint a token for one `attach` and send it the connect details.
async fn answer_control_request(
    stream: UnixStream,
    port: u16,
    creds: &quic::EphemeralCredentials,
    cmd_tx: &compositor::CommandSender,
    wallet_mgr: &wallet::WalletManager,
) -> Result<()> {
    let mut reader = BufReader::new(stream);
    let mut line = String::new();
    let n = tokio::time::timeout(CONTROL_REQUEST_TIMEOUT, reader.read_line(&mut line))
        .await
        .context("timed out waiting for the control socket request")?
        .context("failed to read the control socket request")?;
    if n == 0 {
        // A server checking whether this socket is live connects and leaves.
        return Ok(());
    }
    let request: ControlSockRequest =
        serde_json::from_str(line.trim()).context("invalid control socket request")?;
    if request.windows || request.close.is_some() {
        let (reply, windows) = tokio::sync::oneshot::channel();
        let _ = cmd_tx.send(compositor::CompositorCommand::ListWindows { reply });
        let mut windows = windows.await.context("this session cannot list windows")?;
        if let Some(ids) = request.close {
            windows.retain(|w| ids.is_empty() || ids.contains(&w.id));
            for window in &windows {
                let _ = cmd_tx.send(compositor::CompositorCommand::CloseWindow {
                    window_id: window.id,
                });
            }
        }
        let list = WindowList { windows };
        let mut json = serde_json::to_string(&list)?;
        json.push('\n');
        reader.get_mut().write_all(json.as_bytes()).await?;
        return Ok(());
    }
    if request.secrets {
        let mut json = serde_json::to_string(&wallet_mgr.keep_running().await)?;
        json.push('\n');
        reader.get_mut().write_all(json.as_bytes()).await?;
        return Ok(());
    }
    let client_fp = match request.client_fp {
        Some(fp) => Some(parse_cert_fingerprint(&fp).map_err(anyhow::Error::msg)?),
        None => None,
    };
    let token = generate_ephemeral_token().context("failed to generate CSPRNG session token")?;
    creds.add_token(
        token.clone(),
        ATTACH_TOKEN_TTL,
        client_fp,
        request.reconnect,
    );
    let info = ControlSockInfo {
        port,
        fp: creds.cert_sha256_hex.clone(),
        token,
        protocol: Some(shakkei_proto::PROTOCOL_VERSION),
    };
    let mut json = serde_json::to_string(&info)?;
    json.push('\n');
    reader.get_mut().write_all(json.as_bytes()).await?;
    Ok(())
}

async fn run_attach(
    host_runtime_dir: &Path,
    listen: quic::ListenSpec,
    host: Option<String>,
    no_xwayland: bool,
    replace: bool,
    gpu: &GpuArgs,
    request: &ControlSockRequest,
) -> Result<()> {
    let sock_path = session::control_socket_path(host_runtime_dir);
    let mut running = query_control_socket::<ControlSockInfo>(&sock_path, request)
        .await
        .ok();
    if let Some(mismatch) = running.as_ref().and_then(protocol_mismatch) {
        let known = running.as_ref().is_some_and(|info| info.protocol.is_some());
        if !replace && !known {
            // It may well speak this version; only the client can tell.
            eprintln!(
                "warning: {mismatch}; if the client reports a protocol version mismatch, \
                 run `shakkei-server attach --replace` to stop it (closing its apps) and \
                 start this version"
            );
        } else if !replace {
            anyhow::bail!(
                "{mismatch}, so clients of this version cannot connect to it. Run \
                 `shakkei-server attach --replace` to stop it (closing its apps) and start \
                 this version, or `shakkei-server stop`"
            );
        } else {
            eprintln!("{mismatch}; stopping it to start this version");
            stop_daemon(&sock_path).await?;
            running = None;
        }
    }
    if let Some(info) = running {
        if let Some(range) = listen.ports.filter(|r| !r.contains(info.port)) {
            anyhow::bail!(
                "a Shakkei server is already running for this user on UDP port {}, \
                     outside the requested ports {range}; stop that server or allow port {}",
                info.port,
                info.port
            );
        }
        if gpu.no_gpu || gpu.render_node.is_some() {
            eprintln!(
                "warning: a Shakkei server is already running for this user; \
                     --no-gpu/--render-node only apply when attach starts a new server"
            );
        }
        print_attach_uri(&host, listen, &info);
        return Ok(());
    }
    if request.reconnect {
        eprintln!("the Shakkei server has ended");
        std::process::exit(EXIT_SERVER_ENDED);
    }

    let _ = std::fs::remove_file(&sock_path);
    let exe = std::env::current_exe().context("failed to locate shakkei-server binary")?;
    // Give the daemon the user's login environment: a one-off SSH command gets no login
    // shell, so it lacks /etc/profile.d additions such as Flatpak's XDG_DATA_DIRS. Resolve
    // it here rather than in the daemon so failures reach this command's stderr, and so the
    // daemon's startup isn't delayed past the wait below; the daemon is told to skip it.
    let (shell_env, shell_env_note) = match shell_env::resolve(&exe).await {
        shell_env::Resolution::Resolved(env) => {
            let note = format!("attach: using {} variables from the login shell", env.len());
            (Some(env), note)
        }
        shell_env::Resolution::Fallback { env, error } => {
            eprintln!("warning: {error:#}; starting the server with a minimal login environment");
            let note = format!("attach: login shell environment unavailable: {error:#}");
            (Some(env), note)
        }
        shell_env::Resolution::NoLoginShell(reason) => (
            None,
            format!("attach: no login shell ({reason}); keeping the SSH environment"),
        ),
        shell_env::Resolution::Skipped => (
            None,
            "attach: login shell environment skipped (SHAKKEI_SKIP_SHELL_ENV)".into(),
        ),
    };

    let log_path = session::daemon_log_path(host_runtime_dir);
    let mut log_file = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .mode(0o600)
        .open(&log_path)
        .ok();
    let _ = session::set_mode(&log_path, 0o600);
    // Where this daemon's output starts, to report its error if it fails to start.
    let log_start = log_file
        .as_ref()
        .and_then(|f| f.metadata().ok())
        .map_or(0, |m| m.len());
    if let Some(file) = log_file.as_mut() {
        use std::io::Write;
        let _ = writeln!(file, "{shell_env_note}");
    }

    let mut cmd = Command::new(exe);
    // The daemon's environment is the login one only: nothing from this SSH connection.
    if let Some(env) = &shell_env {
        cmd.env_clear().envs(env);
    }
    cmd.env(shell_env::ATTACH_RESOLVED_VAR, "1");
    cmd.arg("--daemon")
        .arg("--listen")
        .arg(listen.to_string())
        .stdin(Stdio::null());
    if no_xwayland {
        cmd.arg("--no-xwayland");
    }
    gpu.push_args(&mut cmd);
    if let Some(file) = log_file {
        match file.try_clone() {
            Ok(err_file) => {
                cmd.stdout(Stdio::from(file));
                cmd.stderr(Stdio::from(err_file));
            }
            Err(_) => {
                cmd.stdout(Stdio::from(file));
                cmd.stderr(Stdio::null());
            }
        }
    } else {
        cmd.stdout(Stdio::null()).stderr(Stdio::null());
    }
    // SAFETY: setsid is async-signal-safe, all that may be called between fork and exec.
    unsafe {
        cmd.pre_exec(|| {
            libc::setsid();
            Ok(())
        });
    }
    let mut child = cmd
        .spawn()
        .context("failed to spawn shakkei-server daemon")?;

    for _ in 0..80 {
        tokio::time::sleep(Duration::from_millis(50)).await;
        if let Ok(info) = query_control_socket::<ControlSockInfo>(&sock_path, request).await {
            print_attach_uri(&host, listen, &info);
            return Ok(());
        }
        if let Ok(Some(status)) = child.try_wait() {
            match daemon_startup_error(&log_path, log_start) {
                Some(err) => anyhow::bail!("shakkei-server failed to start: {err}"),
                None => anyhow::bail!(
                    "shakkei-server exited during startup ({status}); see {}",
                    log_path.display()
                ),
            }
        }
    }

    anyhow::bail!(
        "timed out waiting for shakkei-server daemon to start; see {}",
        log_path.display()
    )
}

/// The error a daemon printed on exit (`Error: ...` from `main`), from its part of the log.
fn daemon_startup_error(log_path: &Path, log_start: u64) -> Option<String> {
    let log = std::fs::read(log_path).ok()?;
    let ours = log.get(usize::try_from(log_start).ok()?..)?;
    let text = String::from_utf8_lossy(ours);
    let start = text
        .match_indices("Error: ")
        .map(|(i, _)| i)
        .filter(|&i| i == 0 || text.as_bytes()[i - 1] == b'\n')
        .last()?;
    let err = text[start + "Error: ".len()..].trim();
    (!err.is_empty()).then(|| err.to_string())
}

/// Why the daemon that sent `info` is not this binary's protocol version, if it is not.
fn protocol_mismatch(info: &ControlSockInfo) -> Option<String> {
    let ours = shakkei_proto::PROTOCOL_VERSION;
    match info.protocol {
        Some(v) if v == ours => None,
        Some(v) => Some(format!(
            "the running Shakkei server speaks protocol version {v}, this one {ours}"
        )),
        None => Some(format!(
            "the running Shakkei server is from an older install that does not report its \
             protocol version (this one speaks {ours})"
        )),
    }
}

/// Stop the daemon that owns the control socket at `sock_path`: SIGTERM, then wait for it
/// to clean up its session and exit. Returns its pid, or `None` if no daemon is running.
///
/// The daemon is found through the socket's peer credentials rather than a request, so
/// daemons from any older install can be stopped too.
async fn stop_daemon(sock_path: &Path) -> Result<Option<i32>> {
    let Ok(stream) = UnixStream::connect(sock_path).await else {
        return Ok(None);
    };
    let cred = stream
        .peer_cred()
        .context("failed to read the Shakkei server's credentials from its control socket")?;
    drop(stream);
    // SAFETY: getuid has no preconditions.
    let uid = unsafe { libc::getuid() };
    let pid = match cred.pid() {
        Some(pid) if pid > 0 && cred.uid() == uid => pid,
        _ => anyhow::bail!(
            "the control socket {} is not owned by a server of this user",
            sock_path.display()
        ),
    };
    // SAFETY: plain syscall on a pid; a gone process gives ESRCH.
    if unsafe { libc::kill(pid, libc::SIGTERM) } != 0 {
        let err = std::io::Error::last_os_error();
        if err.raw_os_error() == Some(libc::ESRCH) {
            return Ok(Some(pid));
        }
        return Err(err).with_context(|| format!("failed to stop the Shakkei server (pid {pid})"));
    }
    let deadline = tokio::time::Instant::now() + STOP_TIMEOUT;
    while process_running(pid) {
        if tokio::time::Instant::now() >= deadline {
            anyhow::bail!(
                "the Shakkei server (pid {pid}) did not exit within {}s of SIGTERM",
                STOP_TIMEOUT.as_secs()
            );
        }
        tokio::time::sleep(Duration::from_millis(100)).await;
    }
    Ok(Some(pid))
}

/// Whether `pid` is still running. A process that has exited but not been reaped (its
/// parent does not wait for it) still exists as a zombie, and counts as stopped.
fn process_running(pid: i32) -> bool {
    // SAFETY: signal 0 only checks that the process exists.
    if unsafe { libc::kill(pid, 0) } != 0 {
        return false;
    }
    // The state follows the parenthesized command name, which may itself contain ") ".
    std::fs::read_to_string(format!("/proc/{pid}/stat"))
        .ok()
        .and_then(|stat| {
            let (_, rest) = stat.rsplit_once(')')?;
            rest.trim_start().chars().next()
        })
        .is_none_or(|state| state != 'Z' && state != 'X')
}

async fn query_control_socket<T: serde::de::DeserializeOwned>(
    path: &Path,
    request: &ControlSockRequest,
) -> Result<T> {
    let mut stream = UnixStream::connect(path).await?;
    let mut json = serde_json::to_string(request)?;
    json.push('\n');
    stream.write_all(json.as_bytes()).await?;
    let mut reader = BufReader::new(stream);
    let mut line = String::new();
    reader.read_line(&mut line).await?;
    serde_json::from_str(line.trim()).context("invalid control socket response")
}

fn print_attach_uri(host: &Option<String>, listen: quic::ListenSpec, info: &ControlSockInfo) {
    let host_str = host.clone().unwrap_or_else(|| match listen.ip {
        std::net::IpAddr::V6(ip) => format!("[{ip}]"),
        ip => ip.to_string(),
    });
    println!(
        "shakkei://{}:{}?fp={}&token={}",
        host_str, info.port, info.fp, info.token
    );
}

/// Generate a 256-bit cryptographically random session token via `getrandom(2)`.
fn generate_ephemeral_token() -> Result<String> {
    let mut bytes = [0u8; 32];
    session::fill_random_bytes(&mut bytes).context("failed to generate session token")?;

    let mut hex = String::with_capacity("shakkei-".len() + bytes.len() * 2);
    hex.push_str("shakkei-");
    for b in bytes {
        use std::fmt::Write;
        let _ = write!(&mut hex, "{b:02x}");
    }
    Ok(hex)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn csprng_tokens_have_256_bits_and_are_unique() {
        let t1 = generate_ephemeral_token().unwrap();
        let t2 = generate_ephemeral_token().unwrap();
        assert!(t1.starts_with("shakkei-"));
        assert_eq!(t1.len(), "shakkei-".len() + 64);
        assert_ne!(t1, t2);
    }

    #[test]
    fn exited_processes_count_as_stopped_before_they_are_reaped() {
        assert!(process_running(std::process::id() as i32));
        let mut child = std::process::Command::new("true").spawn().unwrap();
        let pid = child.id() as i32;
        let deadline = std::time::Instant::now() + Duration::from_secs(10);
        // Until it is waited for, the exited child is a zombie that signal 0 still finds.
        while process_running(pid) {
            assert!(std::time::Instant::now() < deadline, "child still running");
            std::thread::sleep(Duration::from_millis(10));
        }
        // SAFETY: signal 0 only asks whether the process is there.
        assert_eq!(unsafe { libc::kill(pid, 0) }, 0, "child was reaped early");
        child.wait().unwrap();
        assert!(!process_running(pid));
    }

    #[test]
    fn attach_spots_daemons_of_another_protocol_version() {
        let info = |json: &str| serde_json::from_str::<ControlSockInfo>(json).unwrap();
        let ours = shakkei_proto::PROTOCOL_VERSION;
        let same = info(&format!(
            r#"{{"port":1,"fp":"f","token":"t","protocol":{ours}}}"#
        ));
        assert_eq!(protocol_mismatch(&same), None);
        let other = info(&format!(
            r#"{{"port":1,"fp":"f","token":"t","protocol":{}}}"#,
            ours + 1
        ));
        assert!(protocol_mismatch(&other)
            .unwrap()
            .contains("speaks protocol version"));
        // Daemons from before the field existed still parse, as of unknown version.
        let old = info(r#"{"port":1,"fp":"f","token":"t"}"#);
        assert_eq!(old.protocol, None);
        assert!(protocol_mismatch(&old).unwrap().contains("does not report"));
    }
}
