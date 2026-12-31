//! Tests of the encoder and the decoder together, by theme.

mod bad_packets;
#[cfg(feature = "gpu-encoder")]
mod h264;
mod history;
mod kernels;
mod postfilter;
mod refine;
mod resize;
mod screen_content;
mod scroll;
mod transforms;
mod typing;
mod video_beside_ui;
#[cfg(feature = "gpu-encoder")]
mod vram;
