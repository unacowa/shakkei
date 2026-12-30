//! Connects to the host compositor and runs the event loop.

use std::collections::HashMap;
use std::time::Duration;

use anyhow::{Context, Result};
use shakkei_proto::ControlMessage;
use smithay_client_toolkit::reexports::{
    calloop::{channel, EventLoop},
    calloop_wayland_source::WaylandSource,
};
use tokio::sync::mpsc;
use wayland_client::globals::registry_queue_init;
use wayland_client::Connection;

use crate::gpu_buffers::GpuBuffers;
use shakkei_proto::config::RenderScaleCap;

use super::clipboard::Clipboard;
use super::cursor::Cursor;
use super::drag::Drags;
use super::icons::Icons;
use super::input::Input;
use super::keep::Keep;
use super::pointer_constraint::Constraints;
use super::scale::Scale;
use super::stats_overlay::Stats;
use super::tablet::Tablets;
use super::wayland::Wayland;
use super::{ClientApp, UiReceiver};
use crate::idle_inhibit::IdleInhibit;

/// Run the native `smithay-client-toolkit` Wayland event loop on the current thread.
pub fn run_event_loop(
    ui_rx: UiReceiver,
    ctrl_tx: mpsc::UnboundedSender<ControlMessage>,
    max_scale: RenderScaleCap,
) -> Result<()> {
    let UiReceiver {
        rx: ui_rx,
        latest_frames,
    } = ui_rx;
    let conn =
        Connection::connect_to_env().context("failed to connect to local Wayland display")?;
    let (globals, event_queue) =
        registry_queue_init(&conn).context("failed to initialize Wayland registry queue")?;
    let qh = event_queue.handle();

    let mut event_loop: EventLoop<ClientApp> =
        EventLoop::try_new().context("failed to create calloop EventLoop")?;
    let loop_handle = event_loop.handle();

    WaylandSource::new(conn.clone(), event_queue)
        .insert(loop_handle.clone())
        .map_err(|e| anyhow::anyhow!("failed to insert WaylandSource: {e:?}"))?;

    loop_handle
        .insert_source(ui_rx, |event, _, app| match event {
            channel::Event::Msg(ui_ev) => app.handle_ui_event(ui_ev),
            channel::Event::Closed => app.exit = true,
        })
        .map_err(|e| anyhow::anyhow!("failed to insert UI event channel: {e:?}"))?;

    let settings = &shakkei_proto::config::get().client;
    let wl = Wayland::bind(conn, &globals, qh.clone(), loop_handle)?;
    let mut app = ClientApp {
        input: Input::bind(&globals, &qh, settings.share_activity),
        cursor: Cursor::new(&wl.shm)?,
        constraints: Constraints::bind(&globals, &qh),
        tablets: Tablets::bind(&globals, &qh),
        clipboard: Clipboard::bind(&globals, &qh),
        drags: Drags::default(),
        icons: Icons::bind(&globals, &qh, &wl.shm)?,
        stats: Stats::bind(&globals, &qh, &wl.compositor_state),
        scale: Scale::new(max_scale),
        mark_windows: settings.mark_windows,
        gpu_buffers: settings
            .gpu_buffers
            .then(|| GpuBuffers::bind(&globals, &qh).ok())
            .flatten(),
        wl,
        windows: HashMap::new(),
        popups: HashMap::new(),
        surface_to_remote: HashMap::new(),
        latest_frames,
        ctrl_tx,
        keep: Keep::new(),
        idle_inhibit: IdleInhibit::bind(&globals, &qh),
        exit: false,
    };

    while !app.exit {
        event_loop.dispatch(Duration::from_millis(16), &mut app)?;
        app.flush_pending_resizes();
        app.update_stats_overlays();
    }

    Ok(())
}
