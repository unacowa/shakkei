//! The lines that scrolled out of sight, kept by both sides so that scrolling back need not send
//! them again.
//!
//! They are kept in a ring of rows as wide as the window. The packet says which row of it belongs
//! to the top of the window, and which rows of the frame before to put into it. A tile may then
//! take rows from there. The encoder compares them with the new frame first, so a wrong place, or
//! a row that was never kept, only costs what would have been sent anyway.

#![warn(
    unsafe_op_in_unsafe_fn,
    clippy::allow_attributes,
    clippy::allow_attributes_without_reason,
    clippy::arithmetic_side_effects,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::expect_used,
    clippy::indexing_slicing,
    clippy::panic,
    clippy::undocumented_unsafe_blocks,
    clippy::unwrap_used
)]

use std::ops::Range;

use anyhow::{bail, Context, Result};

use crate::smart_tile::format::MAX_DECODED_FRAME_BYTES;

/// How many times the height of the window to keep.
const HEIGHTS: u32 = 3;

/// In the first word: forget what was kept before.
const FRESH: u32 = 1 << 31;

/// The rows to keep for a window of a size that `validate_frame_dims` accepts.
pub(super) fn num_rows(width: u32, height: u32) -> u32 {
    let stride = usize::try_from(width).map_or(usize::MAX, |w| w.saturating_mul(4));
    let max_rows = MAX_DECODED_FRAME_BYTES
        .checked_div(stride)
        .and_then(|rows| u32::try_from(rows).ok());
    height
        .saturating_mul(HEIGHTS)
        .min(max_rows.unwrap_or_default())
}

/// What a packet that moves the frame up or down says about the rows kept.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct HistoryHeader {
    /// Forget what was kept before.
    pub(super) fresh: bool,
    /// The row of the ring that belongs to the top row of the frame, once it has moved.
    pub(super) row: u32,
    /// The rows of the frame between which its contents move, or none.
    pub(super) top: u16,
    pub(super) bottom: u16,
}

impl HistoryHeader {
    /// Its size.
    pub(super) const LEN: usize = 8;

    pub(super) fn to_bytes(self) -> [u8; Self::LEN] {
        let word = self.row | if self.fresh { FRESH } else { 0 };
        let ([a, b, c, d], [e, f], [g, h]) = (
            word.to_le_bytes(),
            self.top.to_le_bytes(),
            self.bottom.to_le_bytes(),
        );
        [a, b, c, d, e, f, g, h]
    }

    /// Read it from `raw` at `pos`, for a window of this size.
    pub(super) fn read(raw: &[u8], pos: &mut usize, (width, height): (u32, u32)) -> Result<Self> {
        let bytes = raw.get(*pos..).and_then(<[u8]>::first_chunk);
        let &[a, b, c, d, e, f, g, h] = bytes.context("unexpected EOF reading the kept rows")?;
        *pos = pos.saturating_add(Self::LEN);
        let word = u32::from_le_bytes([a, b, c, d]);
        let header = Self {
            fresh: word & FRESH != 0,
            row: word & !FRESH,
            top: u16::from_le_bytes([e, f]),
            bottom: u16::from_le_bytes([g, h]),
        };
        if header.row >= num_rows(width, height)
            || header.top > header.bottom
            || u32::from(header.bottom) > height
        {
            bail!("invalid kept rows of a {width}x{height} frame: {header:?}");
        }
        Ok(header)
    }

    /// The rows of the frame before that leave when it moves by `dy`.
    pub(super) fn leaving(self, dy: i16) -> Range<u32> {
        let (top, bottom) = (u32::from(self.top), u32::from(self.bottom));
        let step = u32::from(dy.unsigned_abs());
        if dy < 0 {
            top..top.saturating_add(step).min(bottom)
        } else {
            bottom.saturating_sub(step).max(top)..bottom
        }
    }
}

/// The row of a ring of `rows` that is `by` further on than `row`.
pub(super) fn ring_row(row: u32, by: i32, rows: u32) -> u32 {
    let at = i64::from(row).saturating_add(by.into());
    at.checked_rem_euclid(rows.into())
        .and_then(|at| u32::try_from(at).ok())
        .unwrap_or_default()
}

/// Where in a ring of `rows` the rows `from` of the frame before go, in runs of rows that follow
/// each other: the first row of the frame, the first of the ring, and how many. `row` belongs to
/// the top of the frame after it moved by `dy`.
pub(super) fn kept_runs(
    row: u32,
    from: Range<u32>,
    dy: i16,
    rows: u32,
) -> impl Iterator<Item = (u32, u32, u32)> {
    let len = from.end.saturating_sub(from.start).min(rows);
    let first = ring_row(row, i32::try_from(from.start).unwrap_or_default(), rows);
    let first = ring_row(first, dy.into(), rows);
    let until_end = len.min(rows.saturating_sub(first));
    let rest = len.saturating_sub(until_end);
    [
        (from.start, first, until_end),
        (from.start.saturating_add(until_end), 0, rest),
    ]
    .into_iter()
    .filter(|run| run.2 > 0)
}

/// The rows as the decoder keeps them.
pub(super) struct KeptRows {
    pixels: Vec<u8>,
    stride: usize,
    rows: u32,
}

impl KeptRows {
    pub(super) fn new(width: u32, height: u32) -> Result<Self> {
        let stride = usize::try_from(width)?.saturating_mul(4);
        let rows = num_rows(width, height);
        // Pages that nothing was kept in take no memory.
        let pixels = vec![0; stride.saturating_mul(usize::try_from(rows)?)];
        Ok(Self {
            pixels,
            stride,
            rows,
        })
    }

    /// Where row `y` of the frame would be, if `row` belongs to its top.
    pub(super) fn row(&self, row: u32, y: u32) -> Option<&[u8]> {
        let at = usize::try_from(ring_row(row, i32::try_from(y).ok()?, self.rows)).ok()?;
        self.pixels.chunks_exact(self.stride.max(1)).nth(at)
    }

    /// Keep the rows of `prev`, the frame before, that leave when it moves by `dy`.
    pub(super) fn keep(&mut self, header: HistoryHeader, dy: i16, prev: &[u8]) -> Result<()> {
        let bytes = |start: u32, len: u32| -> Option<Range<usize>> {
            let start = usize::try_from(start).ok()?.checked_mul(self.stride)?;
            let len = usize::try_from(len).ok()?.checked_mul(self.stride)?;
            Some(start..start.checked_add(len)?)
        };
        for (y, at, len) in kept_runs(header.row, header.leaving(dy), dy, self.rows) {
            let from = bytes(y, len).and_then(|b| prev.get(b));
            let to = bytes(at, len).and_then(|b| self.pixels.get_mut(b));
            let (from, to) = from.zip(to).context("rows to keep out of bounds")?;
            to.copy_from_slice(from);
        }
        Ok(())
    }
}
