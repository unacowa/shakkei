//! The ledger of windows and popups: what a client is told about each of them.
//!
//! Every change goes through here and comes back as the events that tell clients about it;
//! the same state gives the events that bring a client that was not listening up to date.
//! Nothing of Wayland or X11: the compositor keeps the handles, decides parents and
//! positions, and makes the pictures.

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

use std::collections::BTreeMap;

use oriel_proto::{FrameRect, LaunchState, WindowId, WINDOW_LAUNCH_ID_BASE};

use crate::damage::FrameDamage;

/// A picture of a window or popup, with pixels of type `P`.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Frame<P> {
    pub(crate) width: u32,
    pub(crate) height: u32,
    pub(crate) logical_width: u32,
    pub(crate) logical_height: u32,
    /// Window rectangle inside the frame (logical); the rest is the app's drop shadow.
    pub(crate) geometry: FrameRect,
    /// Bounding box of the app's input region inside the frame (logical).
    pub(crate) input_bounds: FrameRect,
    pub(crate) opaque: FrameRect,
    pub(crate) pixels: P,
}

/// A toplevel's dialog relationship: the window it is a dialog of, and whether it is modal.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct DialogOf {
    pub(crate) parent_id: Option<WindowId>,
    pub(crate) modal: bool,
}

/// Something an app asked for its window that only the client's desktop can grant.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Ask {
    Maximized(bool),
    Fullscreen(bool),
}

/// What clients are told about windows and popups.
#[derive(Debug, Clone, PartialEq)]
pub(crate) enum Event<P> {
    /// A window appeared, or its names changed.
    Created {
        id: WindowId,
        title: String,
        app_id: String,
        width: u32,
        height: u32,
    },
    Decoration {
        id: WindowId,
        server_side: bool,
    },
    Parent {
        id: WindowId,
        dialog_of: DialogOf,
    },
    Resized {
        id: WindowId,
        width: u32,
        height: u32,
        scale_factor: f64,
    },
    Asked {
        id: WindowId,
        ask: Ask,
    },
    Frame {
        id: WindowId,
        frame: Frame<P>,
        damage: FrameDamage,
    },
    PopupCreated {
        id: WindowId,
        parent_id: WindowId,
        x: i32,
        y: i32,
        width: u32,
        height: u32,
    },
    PopupMoved {
        id: WindowId,
        x: i32,
        y: i32,
        width: u32,
        height: u32,
    },
    PopupFrame {
        id: WindowId,
        frame: Frame<P>,
    },
    Closed {
        id: WindowId,
    },
    /// An entry in the client's list of programs.
    Program {
        launch_id: u64,
        name: String,
        state: LaunchState,
    },
    /// Window `id` belongs to launch `launch_id`.
    ProgramWindow {
        launch_id: u64,
        id: WindowId,
    },
}

#[derive(Debug, Default)]
pub(crate) struct Toplevel {
    pub(crate) title: String,
    pub(crate) app_id: String,
    width: u32,
    height: u32,
    server_side_decoration: bool,
    /// As last told to clients.
    pub(crate) dialog_of: DialogOf,
    /// Listed as a program of its own: no launch claimed it, or its launch has exited.
    has_entry: bool,
    /// What the app asked for and no client has answered yet with a size of its own.
    asked_maximized: Option<bool>,
    asked_fullscreen: Option<bool>,
}

impl Toplevel {
    fn asks(&self) -> impl Iterator<Item = Ask> {
        let maximized = self.asked_maximized.map(Ask::Maximized);
        let fullscreen = self.asked_fullscreen.map(Ask::Fullscreen);
        maximized.into_iter().chain(fullscreen)
    }

    fn entry_name(&self, id: WindowId) -> String {
        if !self.title.is_empty() {
            self.title.clone()
        } else if !self.app_id.is_empty() {
            self.app_id.clone()
        } else {
            format!("Window #{id}")
        }
    }
}

#[derive(Debug)]
struct Popup {
    parent_id: WindowId,
    /// Relative to the parent.
    x: i32,
    y: i32,
}

#[derive(Debug)]
enum Kind {
    Toplevel(Toplevel),
    Popup(Popup),
}

#[derive(Debug)]
struct Entry<P> {
    /// Clients have been told of it. Before its first picture, nobody has.
    announced: bool,
    frame: Option<Frame<P>>,
    kind: Kind,
}

#[derive(Debug)]
pub(crate) struct Ledger<P> {
    entries: BTreeMap<WindowId, Entry<P>>,
}

impl<P> Default for Ledger<P> {
    fn default() -> Self {
        Self {
            entries: BTreeMap::new(),
        }
    }
}

impl<P: Clone + PartialEq> Ledger<P> {
    pub(crate) fn add_toplevel(&mut self, id: WindowId, server_side_decoration: bool) {
        let toplevel = Toplevel {
            server_side_decoration,
            ..Toplevel::default()
        };
        self.add(id, Kind::Toplevel(toplevel));
    }

    pub(crate) fn add_popup(&mut self, id: WindowId, parent_id: WindowId, (x, y): (i32, i32)) {
        self.add(id, Kind::Popup(Popup { parent_id, x, y }));
    }

    fn add(&mut self, id: WindowId, kind: Kind) {
        let entry = Entry {
            announced: false,
            frame: None,
            kind,
        };
        self.entries.insert(id, entry);
    }

    /// Forget `id` and the popups on it, however deep. Returns those popups, and the events.
    pub(crate) fn remove(&mut self, id: WindowId) -> (Vec<WindowId>, Vec<Event<P>>) {
        let mut events = Vec::new();
        let mut popups = Vec::new();
        let mut next = vec![id];
        while let Some(id) = next.pop() {
            let Some(entry) = self.entries.remove(&id) else {
                continue;
            };
            if entry.announced {
                events.push(Event::Closed { id });
            }
            if let Kind::Toplevel(toplevel) = entry.kind {
                if toplevel.has_entry {
                    events.push(Event::Program {
                        launch_id: WINDOW_LAUNCH_ID_BASE | id,
                        name: toplevel.title,
                        state: LaunchState::Exited(0),
                    });
                }
            }
            let children: Vec<WindowId> = self.popups_of(id).collect();
            popups.extend(&children);
            next.extend(children);
        }
        (popups, events)
    }

    pub(crate) fn is_announced(&self, id: WindowId) -> bool {
        self.entries.get(&id).is_some_and(|e| e.announced)
    }

    pub(crate) fn toplevel(&self, id: WindowId) -> Option<&Toplevel> {
        match &self.entries.get(&id)?.kind {
            Kind::Toplevel(toplevel) => Some(toplevel),
            Kind::Popup(_) => None,
        }
    }

    fn toplevel_mut(&mut self, id: WindowId) -> Option<(bool, &mut Toplevel)> {
        let entry = self.entries.get_mut(&id)?;
        match &mut entry.kind {
            Kind::Toplevel(toplevel) => Some((entry.announced, toplevel)),
            Kind::Popup(_) => None,
        }
    }

    /// The announced toplevels, oldest first.
    pub(crate) fn announced_toplevels(&self) -> impl Iterator<Item = (WindowId, &Toplevel)> {
        self.entries.iter().filter_map(|(&id, e)| match &e.kind {
            Kind::Toplevel(toplevel) if e.announced => Some((id, toplevel)),
            _ => None,
        })
    }

    pub(crate) fn frame(&self, id: WindowId) -> Option<&Frame<P>> {
        self.entries.get(&id)?.frame.as_ref()
    }

    /// The picture is the same, in other memory.
    pub(crate) fn replace_pixels(&mut self, id: WindowId, pixels: P) {
        if let Some(frame) = self.entries.get_mut(&id).and_then(|e| e.frame.as_mut()) {
            frame.pixels = pixels;
        }
    }

    fn popup(&self, id: WindowId) -> Option<&Popup> {
        match &self.entries.get(&id)?.kind {
            Kind::Popup(popup) => Some(popup),
            Kind::Toplevel(_) => None,
        }
    }

    pub(crate) fn parent_of(&self, id: WindowId) -> Option<WindowId> {
        Some(self.popup(id)?.parent_id)
    }

    pub(crate) fn popup_position(&self, id: WindowId) -> Option<(i32, i32)> {
        self.popup(id).map(|p| (p.x, p.y))
    }

    /// The popups directly on `parent_id`.
    pub(crate) fn popups_of(&self, parent_id: WindowId) -> impl Iterator<Item = WindowId> + '_ {
        self.entries
            .iter()
            .filter_map(move |(&id, e)| match &e.kind {
                Kind::Popup(popup) if popup.parent_id == parent_id => Some(id),
                _ => None,
            })
    }

    pub(crate) fn set_names(
        &mut self,
        id: WindowId,
        title: String,
        app_id: String,
    ) -> Option<Event<P>> {
        let (announced, toplevel) = self.toplevel_mut(id)?;
        if toplevel.title == title && toplevel.app_id == app_id {
            return None;
        }
        toplevel.title = title;
        toplevel.app_id = app_id;
        announced.then(|| created(id, toplevel))
    }

    pub(crate) fn set_decoration(&mut self, id: WindowId, server_side: bool) -> Option<Event<P>> {
        let (announced, toplevel) = self.toplevel_mut(id)?;
        if toplevel.server_side_decoration == server_side {
            return None;
        }
        toplevel.server_side_decoration = server_side;
        announced.then_some(Event::Decoration { id, server_side })
    }

    /// Before the window is announced this does nothing: whoever announces it calls again.
    pub(crate) fn set_dialog_of(&mut self, id: WindowId, dialog_of: DialogOf) -> Option<Event<P>> {
        let (announced, toplevel) = self.toplevel_mut(id)?;
        if !announced || toplevel.dialog_of == dialog_of {
            return None;
        }
        toplevel.dialog_of = dialog_of;
        Some(Event::Parent { id, dialog_of })
    }

    /// The app asks for `ask`. A window nobody knows yet is asked for when it is announced.
    pub(crate) fn ask(&mut self, id: WindowId, ask: Ask) -> Option<Event<P>> {
        let (announced, toplevel) = self.toplevel_mut(id)?;
        match ask {
            Ask::Maximized(on) => toplevel.asked_maximized = Some(on),
            Ask::Fullscreen(on) => toplevel.asked_fullscreen = Some(on),
        }
        announced.then_some(Event::Asked { id, ask })
    }

    /// A client gave the window its size and state: from here on its desktop knows better
    /// than what the app once asked for.
    pub(crate) fn answered(&mut self, id: WindowId) {
        if let Some((_, toplevel)) = self.toplevel_mut(id) {
            toplevel.asked_maximized = None;
            toplevel.asked_fullscreen = None;
        }
    }

    /// List the window as a program of its own (its launch has exited), under `name` if
    /// that is not empty.
    pub(crate) fn give_entry(&mut self, id: WindowId, name: &str) -> Option<Event<P>> {
        let (announced, toplevel) = self.toplevel_mut(id)?;
        if !announced || toplevel.has_entry {
            return None;
        }
        toplevel.has_entry = true;
        let name = if !name.is_empty() {
            name.to_owned()
        } else if !toplevel.title.is_empty() {
            toplevel.title.clone()
        } else {
            toplevel.app_id.clone()
        };
        Some(Event::Program {
            launch_id: WINDOW_LAUNCH_ID_BASE | id,
            name,
            state: LaunchState::Running,
        })
    }

    /// A new picture of toplevel `id`. The first one announces the window: `claim` then
    /// names the launch it belongs to, if any.
    pub(crate) fn commit(
        &mut self,
        id: WindowId,
        frame: Frame<P>,
        damage: FrameDamage,
        scale_factor: f64,
        claim: impl FnOnce() -> Option<(u64, String)>,
    ) -> Vec<Event<P>> {
        let mut events = Vec::new();
        let Some(entry) = self.entries.get_mut(&id) else {
            return events;
        };
        let Kind::Toplevel(toplevel) = &mut entry.kind else {
            return events;
        };
        if entry.frame.as_ref() == Some(&frame) {
            return events;
        }
        let (width, height) = (frame.geometry.width, frame.geometry.height);
        if !entry.announced && width > 0 && height > 0 {
            entry.announced = true;
            toplevel.width = width;
            toplevel.height = height;
            events.push(created(id, toplevel));
            events.push(Event::Decoration {
                id,
                server_side: toplevel.server_side_decoration,
            });
            events.extend(toplevel.asks().map(|ask| Event::Asked { id, ask }));
            if let Some((launch_id, name)) = claim() {
                events.push(Event::Program {
                    launch_id,
                    name,
                    state: LaunchState::Running,
                });
                events.push(Event::ProgramWindow { launch_id, id });
            } else {
                toplevel.has_entry = true;
                events.push(entry_program(id, toplevel));
            }
        } else if (width, height) != (toplevel.width, toplevel.height) {
            toplevel.width = width;
            toplevel.height = height;
            events.push(Event::Resized {
                id,
                width,
                height,
                scale_factor,
            });
        }
        entry.frame = Some(frame.clone());
        events.push(Event::Frame { id, frame, damage });
        events
    }

    /// A new picture of popup `id`. The first one on an announced parent announces it.
    pub(crate) fn commit_popup(&mut self, id: WindowId, frame: Frame<P>) -> Vec<Event<P>> {
        let mut events = Vec::new();
        let parent = self.parent_of(id);
        let parent_announced = parent.is_some_and(|parent| self.is_announced(parent));
        let Some(entry) = self.entries.get_mut(&id) else {
            return events;
        };
        let Kind::Popup(popup) = &entry.kind else {
            return events;
        };
        // A client cannot place a popup on something it has not heard of.
        if entry.frame.as_ref() == Some(&frame) || !(entry.announced || parent_announced) {
            return events;
        }
        if !entry.announced {
            entry.announced = true;
            events.push(popup_created(id, popup, &frame));
        }
        entry.frame = Some(frame.clone());
        events.push(Event::PopupFrame { id, frame });
        events
    }

    /// The popup moved or changed size.
    pub(crate) fn move_popup(
        &mut self,
        id: WindowId,
        (x, y): (i32, i32),
        (width, height): (u32, u32),
    ) -> Option<Event<P>> {
        self.popup(id)?;
        self.set_popup_position(id, (x, y));
        self.is_announced(id).then_some(Event::PopupMoved {
            id,
            x,
            y,
            width,
            height,
        })
    }

    /// Where a client that hears of the popup from now on puts it; the others are not told.
    pub(crate) fn set_popup_position(&mut self, id: WindowId, (x, y): (i32, i32)) {
        if let Some(Kind::Popup(popup)) = self.entries.get_mut(&id).map(|e| &mut e.kind) {
            popup.x = x;
            popup.y = y;
        }
    }

    /// The events that show a client that knows nothing every window and popup as it is.
    /// A window is shown even before its first picture is kept, a popup is not.
    pub(crate) fn snapshot(&self) -> Vec<Event<P>> {
        let mut events = Vec::new();
        for (id, toplevel) in self.announced_toplevels() {
            if toplevel.has_entry {
                events.push(entry_program(id, toplevel));
            }
            self.toplevel_events(id, toplevel, None, &mut events);
        }
        for (&id, entry) in &self.entries {
            self.popup_events(id, entry, &mut events);
        }
        // After every window is announced, so each parent already exists on the client.
        // Plain windows too: a resyncing client may have missed the message that unlinked
        // one.
        // A client that kept its windows also takes the first of these as the end of the list.
        for (id, toplevel) in self.announced_toplevels() {
            events.push(Event::Parent {
                id,
                dialog_of: toplevel.dialog_of,
            });
        }
        events
    }

    /// The events that show announced toplevel `id` and the popups on it again, as when a
    /// client takes a detached window back. Of a popup, only its picture.
    pub(crate) fn snapshot_of(&self, id: WindowId) -> Vec<Event<P>> {
        let mut events = Vec::new();
        let Some(entry) = self.entries.get(&id).filter(|e| e.announced) else {
            return events;
        };
        match &entry.kind {
            Kind::Toplevel(toplevel) => {
                let parent = Some(toplevel.dialog_of).filter(|d| *d != DialogOf::default());
                self.toplevel_events(id, toplevel, parent, &mut events);
                for popup_id in self.popups_of(id) {
                    if let Some(popup) = self.entries.get(&popup_id) {
                        self.popup_events(popup_id, popup, &mut events);
                    }
                }
            }
            Kind::Popup(_) => {
                events.extend(
                    entry
                        .frame
                        .clone()
                        .map(|frame| Event::PopupFrame { id, frame }),
                );
            }
        }
        events
    }

    fn toplevel_events(
        &self,
        id: WindowId,
        toplevel: &Toplevel,
        parent: Option<DialogOf>,
        events: &mut Vec<Event<P>>,
    ) {
        events.push(created(id, toplevel));
        events.push(Event::Decoration {
            id,
            server_side: toplevel.server_side_decoration,
        });
        events.extend(toplevel.asks().map(|ask| Event::Asked { id, ask }));
        events.extend(parent.map(|dialog_of| Event::Parent { id, dialog_of }));
        events.extend(self.frame(id).cloned().map(|frame| Event::Frame {
            id,
            frame,
            damage: FrameDamage::Full,
        }));
    }

    fn popup_events(&self, id: WindowId, entry: &Entry<P>, events: &mut Vec<Event<P>>) {
        let (Kind::Popup(popup), Some(frame), true) = (&entry.kind, &entry.frame, entry.announced)
        else {
            return;
        };
        events.push(popup_created(id, popup, frame));
        events.push(Event::PopupFrame {
            id,
            frame: frame.clone(),
        });
    }
}

fn created<P>(id: WindowId, toplevel: &Toplevel) -> Event<P> {
    Event::Created {
        id,
        title: toplevel.title.clone(),
        app_id: toplevel.app_id.clone(),
        width: toplevel.width,
        height: toplevel.height,
    }
}

fn entry_program<P>(id: WindowId, toplevel: &Toplevel) -> Event<P> {
    Event::Program {
        launch_id: WINDOW_LAUNCH_ID_BASE | id,
        name: toplevel.entry_name(id),
        state: LaunchState::Running,
    }
}

fn popup_created<P>(id: WindowId, popup: &Popup, frame: &Frame<P>) -> Event<P> {
    Event::PopupCreated {
        id,
        parent_id: popup.parent_id,
        x: popup.x,
        y: popup.y,
        width: frame.geometry.width,
        height: frame.geometry.height,
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeSet;

    use super::*;

    /// Pixels are a picture number.
    type Events = Vec<Event<u32>>;

    fn frame(pixels: u32, width: u32, height: u32) -> Frame<u32> {
        Frame {
            width,
            height,
            logical_width: width,
            logical_height: height,
            geometry: FrameRect::full(width, height),
            input_bounds: FrameRect::full(width, height),
            opaque: FrameRect::NONE,
            pixels,
        }
    }

    fn commit(ledger: &mut Ledger<u32>, id: WindowId, pixels: u32) -> Events {
        ledger.commit(id, frame(pixels, 80, 60), FrameDamage::Full, 1.0, || None)
    }

    fn kinds(events: &Events) -> Vec<&'static str> {
        events
            .iter()
            .map(|event| match event {
                Event::Created { .. } => "created",
                Event::Decoration { .. } => "decoration",
                Event::Parent { .. } => "parent",
                Event::Resized { .. } => "resized",
                Event::Asked { .. } => "asked",
                Event::Frame { .. } => "frame",
                Event::PopupCreated { .. } => "popup",
                Event::PopupMoved { .. } => "popup moved",
                Event::PopupFrame { .. } => "popup frame",
                Event::Closed { .. } => "closed",
                Event::Program { .. } => "program",
                Event::ProgramWindow { .. } => "program window",
            })
            .collect()
    }

    #[derive(Debug, Default, PartialEq)]
    struct ShownWindow {
        title: String,
        app_id: String,
        size: (u32, u32),
        server_side: bool,
        dialog_of: DialogOf,
        picture: Option<u32>,
    }

    #[derive(Debug, PartialEq)]
    struct ShownPopup {
        parent_id: WindowId,
        position: (i32, i32),
        picture: Option<u32>,
    }

    /// What a client shows after the events it was sent. It panics when told about a
    /// window it has not been told exists.
    #[derive(Debug, Default, PartialEq)]
    struct Shown {
        windows: BTreeMap<WindowId, ShownWindow>,
        popups: BTreeMap<WindowId, ShownPopup>,
        /// The windows listed as programs of their own.
        entries: BTreeSet<WindowId>,
    }

    impl Shown {
        fn window(&mut self, id: WindowId) -> &mut ShownWindow {
            let Some(window) = self.windows.get_mut(&id) else {
                panic!("window {id} was not announced");
            };
            window
        }

        fn apply(&mut self, events: &Events) {
            for event in events.iter().cloned() {
                match event {
                    Event::Created {
                        id,
                        title,
                        app_id,
                        width,
                        height,
                    } => {
                        let window = self.windows.entry(id).or_default();
                        window.title = title;
                        window.app_id = app_id;
                        window.size = (width, height);
                    }
                    Event::Decoration { id, server_side } => {
                        self.window(id).server_side = server_side;
                    }
                    Event::Parent { id, dialog_of } => {
                        if let Some(parent_id) = dialog_of.parent_id {
                            self.window(parent_id);
                        }
                        self.window(id).dialog_of = dialog_of;
                    }
                    Event::Resized {
                        id, width, height, ..
                    } => self.window(id).size = (width, height),
                    Event::Asked { id, .. } => {
                        self.window(id);
                    }
                    Event::Frame { id, frame, .. } => self.window(id).picture = Some(frame.pixels),
                    Event::PopupCreated {
                        id,
                        parent_id,
                        x,
                        y,
                        ..
                    } => {
                        assert!(
                            self.windows.contains_key(&parent_id)
                                || self.popups.contains_key(&parent_id),
                            "popup {id} on {parent_id}, which was not announced"
                        );
                        let popup = ShownPopup {
                            parent_id,
                            position: (x, y),
                            picture: None,
                        };
                        self.popups.entry(id).or_insert(popup).position = (x, y);
                    }
                    Event::PopupMoved { id, x, y, .. } => {
                        self.popups.get_mut(&id).unwrap().position = (x, y);
                    }
                    Event::PopupFrame { id, frame } => {
                        self.popups.get_mut(&id).unwrap().picture = Some(frame.pixels);
                    }
                    Event::Closed { id } => {
                        let known =
                            self.windows.remove(&id).is_some() || self.popups.remove(&id).is_some();
                        assert!(known, "{id} closed, which was not announced");
                    }
                    Event::Program {
                        launch_id, state, ..
                    } => {
                        if launch_id & WINDOW_LAUNCH_ID_BASE == 0 {
                            continue;
                        }
                        let id = launch_id & !WINDOW_LAUNCH_ID_BASE;
                        if matches!(state, LaunchState::Exited(_)) {
                            self.entries.remove(&id);
                        } else {
                            self.entries.insert(id);
                        }
                    }
                    Event::ProgramWindow { id, .. } => {
                        self.window(id);
                    }
                }
            }
        }

        /// As the forwarder does with a snapshot: first drop what it no longer names.
        fn resync(&mut self, snapshot: &Events) {
            let mut named = Shown::default();
            named.apply(snapshot);
            self.windows.retain(|id, _| named.windows.contains_key(id));
            self.popups.retain(|id, _| named.popups.contains_key(id));
            self.entries.retain(|id| named.entries.contains(id));
            self.apply(snapshot);
        }
    }

    #[test]
    fn the_first_picture_announces_a_window() {
        let mut ledger = Ledger::default();
        ledger.add_toplevel(1, true);
        assert_eq!(ledger.set_names(1, "a".into(), "app".into()), None);
        assert_eq!(ledger.snapshot(), vec![]);
        let events = commit(&mut ledger, 1, 7);
        assert_eq!(
            kinds(&events),
            ["created", "decoration", "program", "frame"]
        );
        assert_eq!(
            events[0],
            Event::Created {
                id: 1,
                title: "a".into(),
                app_id: "app".into(),
                width: 80,
                height: 60,
            }
        );
        assert_eq!(kinds(&commit(&mut ledger, 1, 7)), [] as [&str; 0]);
        assert_eq!(kinds(&commit(&mut ledger, 1, 8)), ["frame"]);
        let resized = ledger.commit(1, frame(9, 90, 60), FrameDamage::Full, 2.0, || None);
        assert_eq!(kinds(&resized), ["resized", "frame"]);
        assert_eq!(
            kinds(&ledger.snapshot()),
            ["program", "created", "decoration", "frame", "parent"]
        );
    }

    #[test]
    fn a_window_of_a_launch_is_not_a_program_of_its_own_until_the_launch_exits() {
        let mut ledger = Ledger::default();
        ledger.add_toplevel(1, false);
        let claim = || Some((5, "launched".to_owned()));
        let events = ledger.commit(1, frame(1, 80, 60), FrameDamage::Full, 1.0, claim);
        assert_eq!(
            kinds(&events),
            [
                "created",
                "decoration",
                "program",
                "program window",
                "frame"
            ]
        );
        assert_eq!(
            kinds(&ledger.snapshot()),
            ["created", "decoration", "frame", "parent"]
        );
        let entry = ledger.give_entry(1, "launched");
        assert_eq!(
            entry,
            Some(Event::Program {
                launch_id: WINDOW_LAUNCH_ID_BASE | 1,
                name: "launched".into(),
                state: LaunchState::Running,
            })
        );
        assert_eq!(ledger.give_entry(1, "launched"), None);
        assert_eq!(kinds(&ledger.remove(1).1), ["closed", "program"]);
    }

    #[test]
    fn changes_are_told_once_the_window_is_announced() {
        let mut ledger = Ledger::default();
        ledger.add_toplevel(1, false);
        ledger.add_toplevel(2, false);
        let dialog = DialogOf {
            parent_id: Some(1),
            modal: true,
        };
        assert_eq!(ledger.set_decoration(2, true), None);
        assert_eq!(ledger.set_dialog_of(2, dialog), None);
        commit(&mut ledger, 1, 1);
        let announced = commit(&mut ledger, 2, 2);
        assert_eq!(
            announced[1],
            Event::Decoration {
                id: 2,
                server_side: true
            }
        );
        // The relationship was not kept: who announces the window tells it.
        let parent = Event::Parent {
            id: 2,
            dialog_of: dialog,
        };
        assert_eq!(ledger.set_dialog_of(2, dialog), Some(parent.clone()));
        assert_eq!(ledger.set_dialog_of(2, dialog), None);
        assert_eq!(ledger.set_decoration(2, true), None);
        assert!(ledger.set_decoration(2, false).is_some());
        assert!(ledger.set_names(2, "t".into(), String::new()).is_some());
        assert_eq!(ledger.set_names(2, "t".into(), String::new()), None);
        assert_eq!(ledger.snapshot().last(), Some(&parent));
        assert_eq!(
            kinds(&ledger.snapshot_of(2)),
            ["created", "decoration", "parent", "frame"]
        );
        assert_eq!(
            kinds(&ledger.snapshot_of(1)),
            ["created", "decoration", "frame"]
        );
    }

    #[test]
    fn what_an_app_asked_for_is_repeated_until_a_client_answers() {
        let mut ledger = Ledger::default();
        ledger.add_toplevel(1, false);
        assert_eq!(ledger.ask(1, Ask::Maximized(true)), None);
        let asked = Event::Asked {
            id: 1,
            ask: Ask::Maximized(true),
        };
        let announced = commit(&mut ledger, 1, 1);
        assert_eq!(announced[2], asked);
        assert!(ledger.snapshot().contains(&asked));
        assert!(ledger.snapshot_of(1).contains(&asked));
        ledger.answered(1);
        assert!(!ledger.snapshot().contains(&asked));
        let fullscreen = Ask::Fullscreen(false);
        let asked = Event::Asked {
            id: 1,
            ask: fullscreen,
        };
        assert_eq!(ledger.ask(1, fullscreen), Some(asked.clone()));
        assert!(ledger.snapshot().contains(&asked));
    }

    #[test]
    fn a_popup_is_announced_by_its_first_picture_on_an_announced_parent() {
        let mut ledger = Ledger::default();
        ledger.add_toplevel(1, false);
        ledger.add_popup(2, 1, (10, 20));
        ledger.add_popup(3, 2, (1, 2));
        assert_eq!(ledger.commit_popup(2, frame(1, 30, 40)), vec![]);
        assert_eq!(ledger.move_popup(2, (11, 21), (30, 40)), None);
        commit(&mut ledger, 1, 1);
        assert_eq!(ledger.commit_popup(3, frame(1, 5, 5)), vec![]);
        // Known by the size of its window, which is smaller than its picture with a shadow.
        let mut shadowed = frame(2, 30, 40);
        shadowed.geometry = FrameRect {
            x: 2,
            y: 2,
            width: 26,
            height: 36,
        };
        let created = Event::PopupCreated {
            id: 2,
            parent_id: 1,
            x: 11,
            y: 21,
            width: 26,
            height: 36,
        };
        let events = ledger.commit_popup(2, shadowed.clone());
        assert_eq!(events[0], created);
        assert_eq!(kinds(&events), ["popup", "popup frame"]);
        assert_eq!(
            kinds(&ledger.commit_popup(3, frame(3, 5, 5))),
            ["popup", "popup frame"]
        );
        assert_eq!(ledger.commit_popup(2, shadowed), vec![]);
        assert!(ledger.move_popup(2, (0, 0), (26, 36)).is_some());
        assert_eq!(ledger.move_popup(1, (0, 0), (26, 36)), None);
        assert_eq!(ledger.popups_of(1).collect::<Vec<_>>(), [2]);
        assert_eq!(ledger.parent_of(3), Some(2));
        // Taking a window back shows the popups on it, not the ones on those.
        assert_eq!(
            kinds(&ledger.snapshot_of(1)),
            ["created", "decoration", "frame", "popup", "popup frame"]
        );
        assert_eq!(kinds(&ledger.snapshot_of(2)), ["popup frame"]);
        let (popups, events) = ledger.remove(1);
        assert_eq!(popups, [2, 3]);
        assert_eq!(kinds(&events), ["closed", "program", "closed", "closed"]);
        assert_eq!(ledger.snapshot(), vec![]);
    }

    #[test]
    fn what_nobody_was_told_of_goes_silently() {
        let mut ledger: Ledger<u32> = Ledger::default();
        ledger.add_toplevel(1, false);
        ledger.add_popup(2, 1, (0, 0));
        assert_eq!(ledger.remove(1), (vec![2], vec![]));
        assert_eq!(ledger.remove(1), (vec![], vec![]));
    }

    /// A small fixed-seed generator: the runs must be the same every time.
    struct Random(u64);

    impl Random {
        fn below(&mut self, n: u64) -> u64 {
            self.0 = self
                .0
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            (self.0 >> 33) % n
        }

        fn pick(&mut self, ids: &[WindowId]) -> WindowId {
            if ids.is_empty() {
                return 0;
            }
            ids[usize::try_from(self.below(ids.len() as u64)).unwrap()]
        }
    }

    /// One random change to the ledger, as the compositor makes them.
    fn random_step(
        ledger: &mut Ledger<u32>,
        random: &mut Random,
        next_id: &mut WindowId,
        step: u32,
    ) -> Events {
        let ids: Vec<WindowId> = ledger.entries.keys().copied().collect();
        let toplevels: Vec<WindowId> = ids
            .iter()
            .copied()
            .filter(|&id| ledger.toplevel(id).is_some())
            .collect();
        let popups: Vec<WindowId> = ids
            .iter()
            .copied()
            .filter(|&id| ledger.popup(id).is_some())
            .collect();
        let id = random.pick(&toplevels);
        let popup = random.pick(&popups);
        let small = |random: &mut Random| u32::try_from(random.below(3)).unwrap();
        let place = |random: &mut Random| i32::try_from(random.below(4)).unwrap();
        match random.below(15) {
            0 if ids.len() < 12 => {
                *next_id += 1;
                ledger.add_toplevel(*next_id, random.below(2) == 0);
                vec![]
            }
            1 if ids.len() < 12 => {
                *next_id += 1;
                let position = (place(random), place(random));
                ledger.add_popup(*next_id, random.pick(&ids), position);
                vec![]
            }
            2 => {
                let title = format!("title {}", random.below(3));
                let app_id = format!("app {}", random.below(2));
                ledger.set_names(id, title, app_id).into_iter().collect()
            }
            3 => {
                let server_side = random.below(2) == 0;
                ledger.set_decoration(id, server_side).into_iter().collect()
            }
            4 => {
                // As the compositor: only an announced window that is not this one.
                let parent = random.pick(&toplevels);
                let parent_id = Some(parent).filter(|&p| p != id && ledger.is_announced(p));
                let dialog_of = DialogOf {
                    parent_id,
                    modal: random.below(2) == 0,
                };
                ledger.set_dialog_of(id, dialog_of).into_iter().collect()
            }
            5..=7 => {
                let claim = || {
                    step.is_multiple_of(5)
                        .then(|| (u64::from(step), "launch".to_owned()))
                };
                let frame = frame(step, 10 + small(random), 10);
                ledger.commit(id, frame, FrameDamage::Full, 1.0, claim)
            }
            8 | 9 => ledger.commit_popup(popup, frame(step, 5 + small(random), 5)),
            10 => {
                let position = (place(random), place(random));
                ledger
                    .move_popup(popup, position, (5, 5))
                    .into_iter()
                    .collect()
            }
            11 => {
                let ask = match random.below(2) {
                    0 => Ask::Maximized(random.below(2) == 0),
                    _ => Ask::Fullscreen(random.below(2) == 0),
                };
                if random.below(3) == 0 {
                    ledger.answered(id);
                }
                ledger.ask(id, ask).into_iter().collect()
            }
            12 => ledger.give_entry(id, "").into_iter().collect(),
            13 => {
                let gone = random.pick(&ids);
                let mut events = ledger.remove(gone).1;
                // As the compositor: dialogs of a window that is gone are unlinked.
                for id in toplevels {
                    let Some(toplevel) = ledger.toplevel(id) else {
                        continue;
                    };
                    let mut dialog_of = toplevel.dialog_of;
                    if dialog_of.parent_id == Some(gone) {
                        dialog_of.parent_id = None;
                        events.extend(ledger.set_dialog_of(id, dialog_of));
                    }
                }
                events
            }
            _ => vec![],
        }
    }

    /// Whoever starts to look in the middle, or looks again from a snapshot, shows what
    /// someone who saw every event shows.
    #[test]
    fn a_snapshot_and_what_follows_show_what_all_events_showed() {
        for seed in 0..40 {
            let mut random = Random(seed);
            let mut ledger = Ledger::default();
            let mut next_id = 0;
            let mut first = Shown::default();
            let mut late: Option<Shown> = None;
            let mut seen = (0, 0);
            for step in 0..600 {
                let events = random_step(&mut ledger, &mut random, &mut next_id, step);
                first.apply(&events);
                if let Some(late) = &mut late {
                    late.apply(&events);
                }
                match random.below(40) {
                    0 => late = None,
                    1 | 2 => late.get_or_insert_default().resync(&ledger.snapshot()),
                    _ => {}
                }
                if let Some(late) = &late {
                    assert_eq!(late, &first, "seed {seed}, step {step}");
                    seen = (seen.0 + first.windows.len(), seen.1 + first.popups.len());
                }
            }
            assert!(
                seen.0 > 100 && seen.1 > 20,
                "seed {seed} compared too little: {seen:?}"
            );
        }
    }
}
