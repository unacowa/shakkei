//! What a desktop environment does for apps over D-Bus, for a session whose windows are shown
//! somewhere else: notifications, settings, the password store and the list of apps.

pub mod apps;
pub mod notifications;
pub mod settings_portal;
pub mod wallet;

/// The desktop services of one session that talk to its client. Clones share one state.
#[derive(Clone, Default)]
pub struct Desktop {
    pub notifications: notifications::Notifications,
}
