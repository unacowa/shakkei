//! Holds a `zwp_idle_inhibitor_v1` on each local window whose remote window has one, so the
//! local desktop keeps the screen on while it shows that window, as for a local app.

#![warn(
    clippy::allow_attributes,
    clippy::allow_attributes_without_reason,
    clippy::expect_used,
    clippy::indexing_slicing,
    clippy::panic,
    clippy::unwrap_used
)]

use std::collections::{HashMap, HashSet};

use shakkei_proto::WindowId;
use smithay_client_toolkit::dispatch2::Dispatch2;
use wayland_client::globals::GlobalList;
use wayland_client::protocol::wl_surface::WlSurface;
use wayland_client::{Connection, Dispatch, QueueHandle};
use wayland_protocols::wp::idle_inhibit::zv1::client::{
    zwp_idle_inhibit_manager_v1::{self, ZwpIdleInhibitManagerV1},
    zwp_idle_inhibitor_v1::{self, ZwpIdleInhibitorV1},
};

pub(crate) struct IdleInhibit {
    /// `None` on a desktop without the protocol, where nothing is held.
    manager: Option<ZwpIdleInhibitManagerV1>,
    /// Remote windows that ask, whether or not their local window exists yet.
    wanted: HashSet<WindowId>,
    held: HashMap<WindowId, ZwpIdleInhibitorV1>,
}

impl IdleInhibit {
    pub(crate) fn bind<D>(globals: &GlobalList, qh: &QueueHandle<D>) -> Self
    where
        D: Dispatch<ZwpIdleInhibitManagerV1, IdleInhibitData> + 'static,
    {
        Self {
            manager: globals.bind(qh, 1..=1, IdleInhibitData).ok(),
            wanted: HashSet::new(),
            held: HashMap::new(),
        }
    }

    /// The server said whether `window_id` holds an inhibitor; `surface` is its local window,
    /// once there is one.
    pub(crate) fn set<D>(
        &mut self,
        window_id: WindowId,
        active: bool,
        surface: Option<&WlSurface>,
        qh: &QueueHandle<D>,
    ) where
        D: Dispatch<ZwpIdleInhibitorV1, IdleInhibitData> + 'static,
    {
        if !active {
            self.wanted.remove(&window_id);
            self.release(window_id);
            return;
        }
        self.wanted.insert(window_id);
        if let Some(surface) = surface {
            self.window_created(window_id, surface, qh);
        }
    }

    /// The local window of `window_id` exists now.
    pub(crate) fn window_created<D>(
        &mut self,
        window_id: WindowId,
        surface: &WlSurface,
        qh: &QueueHandle<D>,
    ) where
        D: Dispatch<ZwpIdleInhibitorV1, IdleInhibitData> + 'static,
    {
        let Some(manager) = &self.manager else {
            return;
        };
        if self.wanted.contains(&window_id) && !self.held.contains_key(&window_id) {
            let inhibitor = manager.create_inhibitor(surface, qh, IdleInhibitData);
            self.held.insert(window_id, inhibitor);
        }
    }

    /// The local window goes away; call before its surface is destroyed.
    pub(crate) fn window_closed(&mut self, window_id: WindowId) {
        self.wanted.remove(&window_id);
        self.release(window_id);
    }

    /// The connection is gone: nothing of the session keeps the screen on until the server
    /// says so again.
    pub(crate) fn clear(&mut self) {
        self.wanted.clear();
        for (_, inhibitor) in self.held.drain() {
            inhibitor.destroy();
        }
    }

    fn release(&mut self, window_id: WindowId) {
        if let Some(inhibitor) = self.held.remove(&window_id) {
            inhibitor.destroy();
        }
    }
}

pub(crate) struct IdleInhibitData;

impl<D> Dispatch2<ZwpIdleInhibitManagerV1, D> for IdleInhibitData {
    fn event(
        &self,
        _: &mut D,
        _: &ZwpIdleInhibitManagerV1,
        _: zwp_idle_inhibit_manager_v1::Event,
        _: &Connection,
        _: &QueueHandle<D>,
    ) {
    }
}

impl<D> Dispatch2<ZwpIdleInhibitorV1, D> for IdleInhibitData {
    fn event(
        &self,
        _: &mut D,
        _: &ZwpIdleInhibitorV1,
        _: zwp_idle_inhibitor_v1::Event,
        _: &Connection,
        _: &QueueHandle<D>,
    ) {
    }
}
