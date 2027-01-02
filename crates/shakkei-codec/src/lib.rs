//! The picture codec: pixels in, packets out, and back.
//!
//! It knows nothing of Wayland, of the network, of windows or of the settings file; whoever
//! uses it passes those choices in. The encoder keeps the picture the decoder has, so both
//! live here and share their arithmetic.

pub mod camera;
pub mod downscale;
mod h264;
mod pool;
pub mod screen;
pub mod smart_tile;
