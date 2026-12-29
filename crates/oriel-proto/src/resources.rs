//! Per-process CPU, RAM, GPU, and VRAM usage, as older servers report it.

use serde::{Deserialize, Serialize};

/// Process resource usage reported for Oriel (server or client).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ResourceUsage {
    /// Process CPU usage in percent (`100.0` = one full CPU core).
    pub cpu_percent: f32,
    /// Resident set size (`VmRSS`) in bytes.
    pub ram_bytes: u64,
    /// Best-effort per-process GPU engine busy percent (`0.0..=100.0`), if exposed by DRM fdinfo.
    pub gpu_percent: Option<f32>,
    /// Best-effort per-process VRAM bytes, if exposed by DRM fdinfo.
    pub vram_bytes: Option<u64>,
}

impl Default for ResourceUsage {
    fn default() -> Self {
        Self {
            cpu_percent: 0.0,
            ram_bytes: 0,
            gpu_percent: None,
            vram_bytes: None,
        }
    }
}
