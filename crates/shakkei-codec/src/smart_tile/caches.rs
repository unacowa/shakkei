//! What both sides remember of earlier tiles, in lockstep.

use std::collections::HashMap;

use anyhow::{bail, Result};

/// Number of 64x64 lossless tile slots in the lockstep Persistent Tile Cache (`256 * 16 KiB = 4 MiB` flat slab).
pub(super) const TILE_CACHE_SLOTS: usize = 256;

#[inline]
fn hash_tile64(tile: &[u8]) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for &chunk in tile.as_chunks::<8>().0 {
        let v = u64::from_le_bytes(chunk);
        h = (h ^ v).wrapping_mul(0x1000_0000_01b3);
    }
    h
}

/// Deterministic 256-slot flat-slab ring-buffer Persistent Tile Cache (AV1 Golden-Frame / RDP
/// style), kept in 100% lockstep between encoder and decoder with zero extra wire messages.
#[derive(Default)]
pub(super) struct TileRingCache {
    pub(super) slots_slab: Vec<u8>,
    pub(super) num_slots: usize,
    hashes: Vec<u64>,
    pub(super) index: HashMap<u64, u16>,
    pub(super) next_slot: usize,
}

impl TileRingCache {
    pub(super) fn clear(&mut self) {
        self.slots_slab.clear();
        self.num_slots = 0;
        self.hashes.clear();
        self.index.clear();
        self.next_slot = 0;
    }

    fn copy_fb_tile64(fb: &[u8], fb_w: u32, x0: u32, y0: u32, dst: &mut [u8]) {
        let stride = fb_w as usize * 4;
        for py in 0..64usize {
            let src_off = (y0 as usize + py) * stride + (x0 as usize) * 4;
            dst[py * 256..py * 256 + 256].copy_from_slice(&fb[src_off..src_off + 256]);
        }
    }

    #[inline]
    fn slot_slice(&self, slot: usize) -> Option<&[u8]> {
        if slot >= self.num_slots {
            return None;
        }
        let off = slot * 16384;
        self.slots_slab.get(off..off + 16384)
    }

    pub(super) fn lookup_tile64(&self, tile: &[u8]) -> Option<u16> {
        if self.index.is_empty() || tile.len() != 16384 {
            return None;
        }
        let h = hash_tile64(tile);
        let &slot = self.index.get(&h)?;
        if self.slot_slice(slot as usize) == Some(tile) {
            Some(slot)
        } else {
            None
        }
    }

    pub(super) fn lookup_fb(
        &self,
        fb: &[u8],
        fb_w: u32,
        x0: u32,
        y0: u32,
        scratch: &mut [u8; 16384],
    ) -> Option<u16> {
        if self.index.is_empty() {
            return None;
        }
        Self::copy_fb_tile64(fb, fb_w, x0, y0, scratch);
        self.lookup_tile64(scratch)
    }

    #[cfg(feature = "gpu-encoder")]
    pub(super) fn insert_tile64(&mut self, tile: &[u8], track_index: bool) {
        self.insert(track_index, |slot| slot.copy_from_slice(tile));
    }

    pub(super) fn insert_fb(&mut self, fb: &[u8], fb_w: u32, x0: u32, y0: u32, track_index: bool) {
        self.insert(track_index, |slot| {
            Self::copy_fb_tile64(fb, fb_w, x0, y0, slot);
        });
    }

    /// Have `write` put a tile into the next slot.
    fn insert(&mut self, track_index: bool, write: impl FnOnce(&mut [u8])) {
        let slot = self.next_slot;
        self.next_slot = (self.next_slot + 1) % TILE_CACHE_SLOTS;
        let off = slot * 16384;
        if slot == self.num_slots {
            self.slots_slab.resize(off + 16384, 0);
            self.num_slots += 1;
            if track_index {
                self.hashes.push(0);
            }
        } else if track_index {
            let old_h = self.hashes[slot];
            if self.index.get(&old_h) == Some(&(slot as u16)) {
                self.index.remove(&old_h);
            }
        }
        let tile = &mut self.slots_slab[off..off + 16384];
        write(tile);
        if track_index {
            let h = hash_tile64(tile);
            self.hashes[slot] = h;
            self.index.insert(h, slot as u16);
        }
    }

    pub(super) fn copy_slot_to_fb(
        &self,
        slot: u16,
        fb: &mut [u8],
        fb_w: u32,
        x0: u32,
        y0: u32,
    ) -> Result<()> {
        let Some(tile) = self.slot_slice(slot as usize) else {
            bail!(
                "SmartTile cache slot {slot} out of bounds (len {})",
                self.num_slots
            );
        };
        let stride = fb_w as usize * 4;
        for py in 0..64usize {
            let dst_off = (y0 as usize + py) * stride + (x0 as usize) * 4;
            fb[dst_off..dst_off + 256].copy_from_slice(&tile[py * 256..py * 256 + 256]);
        }
        Ok(())
    }
}

#[derive(Clone)]
pub(super) struct RowColorCache {
    row_ty: u32,
    last_tx: u32,
    pub(super) len: u8,
    pub(super) colors: [u32; 16],
}

impl Default for RowColorCache {
    fn default() -> Self {
        Self::new()
    }
}

impl RowColorCache {
    #[inline]
    pub(super) const fn new() -> Self {
        Self {
            row_ty: u32::MAX,
            last_tx: u32::MAX,
            len: 0,
            colors: [0; 16],
        }
    }

    /// Synchronize cache lifecycle across left-to-right tile rows and horizontal worker bands.
    #[inline]
    pub(super) fn advance_tile(&mut self, tx: u32, ty: u32) {
        if ty != self.row_ty || tx <= self.last_tx {
            self.row_ty = ty;
            self.len = 0;
        }
        self.last_tx = tx;
    }

    #[inline]
    pub(super) fn find(&self, color: u32) -> Option<u8> {
        for (i, &c) in self.colors.iter().enumerate().take(self.len as usize) {
            if c == color {
                return Some(i as u8);
            }
        }
        None
    }

    #[inline]
    pub(super) fn insert(&mut self, color: u32) {
        if let Some(pos) = self.find(color) {
            let p = pos as usize;
            if p > 0 {
                self.colors.copy_within(0..p, 1);
                self.colors[0] = color;
            }
            return;
        }
        let cap = (self.len as usize).min(15);
        if cap > 0 {
            self.colors.copy_within(0..cap, 1);
        }
        self.colors[0] = color;
        if self.len < 16 {
            self.len += 1;
        }
    }
}
