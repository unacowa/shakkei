//! What the host compositor offers, for all parts of the window code.

use anyhow::{Context, Result};
use smithay_client_toolkit::activation::{ActivationHandler, ActivationState, RequestData};
use smithay_client_toolkit::compositor::CompositorState;
use smithay_client_toolkit::dispatch2::Dispatch2;
use smithay_client_toolkit::output::OutputState;
use smithay_client_toolkit::reexports::calloop::LoopHandle;
use smithay_client_toolkit::registry::{ProvidesRegistryState, RegistryState};
use smithay_client_toolkit::seat::SeatState;
use smithay_client_toolkit::shell::xdg::XdgShell;
use smithay_client_toolkit::shm::{Shm, ShmHandler};
use smithay_client_toolkit::{delegate_dispatch2, delegate_registry, registry_handlers};
use wayland_client::globals::GlobalList;
use wayland_client::{Connection, Proxy, QueueHandle};
use wayland_protocols::ext::idle_notify::v1::client::ext_idle_notifier_v1::ExtIdleNotifierV1;
use wayland_protocols::wp::{
    fractional_scale::v1::client::wp_fractional_scale_manager_v1::WpFractionalScaleManagerV1,
    presentation_time::client::wp_presentation::WpPresentation,
    viewporter::client::{wp_viewport::WpViewport, wp_viewporter::WpViewporter},
};
use wayland_protocols::xdg::{
    dialog::v1::client::{xdg_dialog_v1::XdgDialogV1, xdg_wm_dialog_v1::XdgWmDialogV1},
    toplevel_icon::v1::client::{
        xdg_toplevel_icon_manager_v1::XdgToplevelIconManagerV1,
        xdg_toplevel_icon_v1::XdgToplevelIconV1,
    },
    toplevel_tag::v1::client::xdg_toplevel_tag_manager_v1::XdgToplevelTagManagerV1,
};

use super::ClientApp;

pub(super) struct Wayland {
    pub(super) conn: Connection,
    pub(super) qh: QueueHandle<ClientApp>,
    pub(super) loop_handle: LoopHandle<'static, ClientApp>,
    registry_state: RegistryState,
    pub(super) seat_state: SeatState,
    pub(super) output_state: OutputState,
    pub(super) compositor_state: CompositorState,
    pub(super) xdg_shell: XdgShell,
    pub(super) shm: Shm,
    /// `xdg_activation_v1`, for raising windows with tokens the local desktop issued.
    pub(super) activation: Option<ActivationState>,
    pub(super) toplevel_tag_manager: Option<XdgToplevelTagManagerV1>,
    pub(super) dialog_manager: Option<XdgWmDialogV1>,
    pub(super) fractional_scale_manager: Option<WpFractionalScaleManagerV1>,
    pub(super) viewporter: Option<WpViewporter>,
    pub(super) presentation: Option<WpPresentation>,
}

impl Wayland {
    pub(super) fn bind(
        conn: Connection,
        globals: &GlobalList,
        qh: QueueHandle<ClientApp>,
        loop_handle: LoopHandle<'static, ClientApp>,
    ) -> Result<Self> {
        Ok(Self {
            conn,
            registry_state: RegistryState::new(globals),
            seat_state: SeatState::new(globals, &qh),
            output_state: OutputState::new(globals, &qh),
            compositor_state: CompositorState::bind(globals, &qh)
                .context("wl_compositor not available")?,
            xdg_shell: XdgShell::bind(globals, &qh).context("xdg_wm_base not available")?,
            shm: Shm::bind(globals, &qh).context("wl_shm not available")?,
            activation: ActivationState::bind(globals, &qh).ok(),
            toplevel_tag_manager: globals.bind(&qh, 1..=1, ()).ok(),
            dialog_manager: globals.bind(&qh, 1..=1, ()).ok(),
            fractional_scale_manager: globals.bind(&qh, 1..=1, ()).ok(),
            viewporter: globals.bind(&qh, 1..=1, ()).ok(),
            presentation: globals.bind(&qh, 1..=1, ()).ok(),
            qh,
            loop_handle,
        })
    }
}

impl ShmHandler for ClientApp {
    fn shm_state(&mut self) -> &mut Shm {
        &mut self.wl.shm
    }
}

impl ProvidesRegistryState for ClientApp {
    fn registry(&mut self) -> &mut RegistryState {
        &mut self.wl.registry_state
    }
    registry_handlers![OutputState, SeatState];
}

delegate_dispatch2!(ClientApp);
delegate_registry!(ClientApp);

/// Only `activate` is used: the client never asks for tokens of its own.
impl ActivationHandler for ClientApp {
    type RequestUdata = ();

    fn new_token(&mut self, _token: String, _data: &RequestData<()>) {}
}

/// Objects that have no events, or none that matter here.
macro_rules! ignore_events {
    ($($proxy:ty),* $(,)?) => {$(
        impl Dispatch2<$proxy, ClientApp> for () {
            fn event(
                &self,
                _: &mut ClientApp,
                _: &$proxy,
                _: <$proxy as Proxy>::Event,
                _: &Connection,
                _: &QueueHandle<ClientApp>,
            ) {
            }
        }
    )*};
}

ignore_events!(
    ExtIdleNotifierV1,
    WpFractionalScaleManagerV1,
    WpViewport,
    WpViewporter,
    XdgDialogV1,
    XdgToplevelIconManagerV1,
    XdgToplevelIconV1,
    XdgToplevelTagManagerV1,
    XdgWmDialogV1,
);
