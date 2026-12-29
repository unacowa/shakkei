//! Smoothing of video tiles in the picture that is shown. The reference stays as it is.

pub(super) mod cdef;
pub(super) mod chroma;
pub(super) mod obmc;
pub(super) mod seams;

/// Returns `true` if any two horizontally or vertically adjacent tiles are both non-SCC video DCT.
pub(super) fn has_adjacent_video_seams(tile_video_scale: &[u8], cols: usize, rows: usize) -> bool {
    if tile_video_scale.len() != cols * rows {
        return false;
    }
    for ty in 0..rows {
        let row = ty * cols;
        for tx in 0..cols {
            let s = tile_video_scale[row + tx];
            if s == 0 {
                continue;
            }
            if (tx + 1 < cols && tile_video_scale[row + tx + 1] > 0)
                || (ty + 1 < rows && tile_video_scale[row + cols + tx] > 0)
            {
                return true;
            }
        }
    }
    false
}
