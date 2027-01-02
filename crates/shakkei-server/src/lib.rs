//! Shakkei server: a headless Wayland compositor that streams rootless windows and audio
//! over QUIC. The `shakkei-server` binary is a thin entry point over these
//! modules; they are a library so integration tests can drive them.

mod app_frames;
pub mod audio;
pub mod camera;
pub mod compositor;
pub mod damage;
pub mod downscale;
#[cfg(test)]
mod gbm;
pub mod gpu;
mod idle_inhibit;
pub mod login_session;
pub mod media;
pub mod quic;
mod resync;
pub mod session;
mod share;
pub mod shell_env;
pub mod shm_frames;
pub mod text_input;
mod video;
mod video_node;
mod windows;
pub mod x11_selection;

// The desktop services live in their own crate; the paths stay for this crate's modules.
pub use shakkei_desktop::{apps, notifications, settings_portal, wallet};
