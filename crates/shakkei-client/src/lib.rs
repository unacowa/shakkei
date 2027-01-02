//! Shakkei client: renders remote windows streamed by an Shakkei server, bridges audio,
//! clipboard and files. The `shakkei-client` binary is a thin entry point over these modules;
//! they are a library so integration tests can drive them.

pub mod audio;
pub mod camera;
mod desktop_settings;
mod gpu_buffers;
mod gpu_images;
pub mod hosts;
pub mod icon;
mod idle_inhibit;
pub mod link;
pub mod media;
mod newest;
pub mod notify;
pub mod quic;
mod screen;
mod shm_buffers;
pub mod stats;
pub mod text_input;
mod video;
pub mod window;
pub mod xfer;
