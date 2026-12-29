//! Oriel server: a headless Wayland compositor that streams rootless windows and audio
//! over QUIC. The `oriel-server` binary is a thin entry point over these
//! modules; they are a library so integration tests can drive them.

pub mod apps;
pub mod audio;
pub mod compositor;
pub mod damage;
pub mod downscale;
pub mod gpu;
mod link_rate;
pub mod login_session;
pub mod media;
pub mod notifications;
pub mod quic;
mod resync;
pub mod session;
pub mod settings_portal;
pub mod shell_env;
pub mod shm_frames;
pub mod text_input;
pub mod wallet;
mod windows;
pub mod x11_selection;
