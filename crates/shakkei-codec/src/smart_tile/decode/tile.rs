//! What the tiles of a packet have in common, and the header of one.

use anyhow::{bail, Result};

use crate::smart_tile::format::{
    MODE_DCT_HALF_INTER, MODE_DCT_HALF_INTRA, MODE_DCT_INTER, MODE_DCT_INTRA,
    MODE_DCT_QUARTER_INTER, MODE_DCT_QUARTER_INTRA, MODE_DCT_SCC_INTER, MODE_DCT_SCC_INTRA,
    MODE_FLAG_ALPHA, MODE_FLAG_LOCAL_MV, MODE_FLAG_MV, MODE_FLAG_SUBBLOCK_MASK, MODE_LOSSLESS_RAW,
    MODE_LOSSLESS_RESIDUAL, MODE_MV_SKIP, MODE_PALETTE, MODE_SOLID, MODE_TEXT_RAMP, TILE_SIZE,
};
use crate::smart_tile::quant::{build_quant_table, BASE_CHROMA_QUANT, BASE_LUMA_QUANT};

/// What decoding a packet's tiles needs, whichever thread does it.
#[derive(Clone, Copy)]
pub(super) struct PacketTiles<'a> {
    pub(super) raw: &'a [u8],
    pub(super) size: (u32, u32),
    pub(super) quality: u8,
    pub(super) quant: (&'a [i32; 64], &'a [i32; 64]),
    pub(super) has_tile_aq: bool,
    pub(super) chroma_444: bool,
    /// Whether tiles may come from the frame before.
    pub(super) has_prev: bool,
    pub(super) frame_mv: Option<(i16, i16)>,
    /// The row kept that belongs to the top of the frame, if tiles may use any.
    pub(super) kept_row: Option<u32>,
}

impl PacketTiles<'_> {
    pub(super) fn cols(&self) -> usize {
        self.size.0.div_ceil(TILE_SIZE) as usize
    }
}

/// The bits of a tile's mode byte.
#[derive(Clone, Copy)]
pub(super) struct TileMode {
    pub(super) bits: u8,
    /// One of the `MODE_*` numbers.
    pub(super) base: u8,
    pub(super) has_alpha: bool,
    /// It moved with the whole frame.
    pub(super) frame_mv: bool,
    /// It brings motion vectors of its own.
    pub(super) local_mv: bool,
    /// The low frequencies only, the rest comes later.
    pub(super) spectral_base: bool,
    /// The rest for an earlier `spectral_base`.
    pub(super) spectral_hf: bool,
    pub(super) subtract_green: bool,
    pub(super) lossless_med: bool,
    pub(super) cache_hit: bool,
    /// Only some of its 16x16 blocks changed.
    pub(super) masked: bool,
}

impl TileMode {
    pub(super) fn new(bits: u8) -> Self {
        let base = bits & 0x0F;
        // Two bits mean different things in different modes.
        let bit4 = bits & MODE_FLAG_SUBBLOCK_MASK != 0;
        let bit5 = bits & MODE_FLAG_LOCAL_MV != 0;
        let spectral = matches!(base, MODE_DCT_INTRA | MODE_DCT_SCC_INTRA);
        let subtract_green = base == MODE_LOSSLESS_RESIDUAL && bit4;
        let lossless_med = base == MODE_LOSSLESS_RAW && bit4;
        let cache_hit = base == MODE_MV_SKIP && bit4;
        Self {
            bits,
            base,
            has_alpha: bits & MODE_FLAG_ALPHA != 0,
            frame_mv: bits & MODE_FLAG_MV != 0,
            local_mv: !spectral && bit5,
            spectral_base: spectral && bit4,
            spectral_hf: spectral && bit5,
            subtract_green,
            lossless_med,
            cache_hit,
            masked: bit4 && !spectral && !subtract_green && !lossless_med && !cache_hit,
        }
    }

    /// Refuse bits that don't go together.
    pub(super) fn check(self) -> Result<Self> {
        let mode = self.bits;
        let spectral = self.spectral_base || self.spectral_hf;
        if self.spectral_base && self.spectral_hf {
            bail!("invalid SmartTile mode with both SPECTRAL_BASE and SPECTRAL_HF: {mode:#x}");
        }
        if spectral && (self.frame_mv || self.has_alpha) {
            bail!("invalid SmartTile spectral mode flags: {mode:#x}");
        }
        if self.frame_mv && self.local_mv {
            bail!("invalid SmartTile mode with both MV and LOCAL_MV flags: {mode}");
        }
        if self.masked && (self.base != MODE_DCT_INTER || self.moved()) {
            bail!("invalid MODE_FLAG_SUBBLOCK_MASK on SmartTile mode: {mode:#x}");
        }
        Ok(self)
    }

    pub(super) fn moved(self) -> bool {
        self.frame_mv || self.local_mv
    }

    /// Only a part of it is new, and the rest moved with the frame.
    pub(super) fn is_partly_moved(self) -> bool {
        let exact = matches!(
            self.base,
            MODE_LOSSLESS_RAW | MODE_SOLID | MODE_PALETTE | MODE_TEXT_RAMP
        );
        exact && self.frame_mv
    }

    /// Its rows moved, stayed, or are among those kept.
    pub(super) fn is_of_known_rows(self) -> bool {
        self.bits == MODE_MV_SKIP | MODE_FLAG_MV
    }

    pub(super) fn is_inter(self) -> bool {
        matches!(
            self.base,
            MODE_DCT_INTER | MODE_DCT_SCC_INTER | MODE_DCT_HALF_INTER | MODE_DCT_QUARTER_INTER
        )
    }

    /// How much smaller than the tile its picture was sent, or 0 if it is not video.
    pub(super) fn video_scale(self) -> u8 {
        match self.base {
            _ if self.masked => 0,
            MODE_DCT_INTRA | MODE_DCT_INTER => 1,
            MODE_DCT_HALF_INTRA | MODE_DCT_HALF_INTER => 2,
            MODE_DCT_QUARTER_INTRA | MODE_DCT_QUARTER_INTER => 4,
            _ => 0,
        }
    }
}

/// The place of a tile.
#[derive(Clone, Copy)]
pub(super) struct TileAt {
    pub(super) tx: u32,
    pub(super) ty: u32,
    pub(super) x0: u32,
    pub(super) y0: u32,
    /// Its first row in the buffer it is decoded into, which may hold only a band of the frame.
    pub(super) top: u32,
    pub(super) tw: u32,
    pub(super) th: u32,
}

impl TileAt {
    /// `band_y0` is the frame's row that the buffer starts with.
    pub(super) fn new((tx, ty): (u32, u32), size: (u32, u32), band_y0: u32) -> Result<Self> {
        let (width, height) = size;
        let (x0, y0) = (tx * TILE_SIZE, ty * TILE_SIZE);
        if x0 >= width || y0 >= height {
            bail!("SmartTile out of bounds: ({tx}, {ty}) for {width}x{height}");
        }
        Ok(Self {
            tx,
            ty,
            x0,
            y0,
            top: y0 - band_y0,
            tw: (width - x0).min(TILE_SIZE),
            th: (height - y0).min(TILE_SIZE),
        })
    }

    pub(super) fn is_full(&self) -> bool {
        self.tw == TILE_SIZE && self.th == TILE_SIZE
    }
}

/// The quantiser tables of a packet, and of the last tile with a quality of its own.
pub(super) struct QuantTables<'a> {
    quality: u8,
    packet: (&'a [i32; 64], &'a [i32; 64]),
    other: Option<(u8, [i32; 64], [i32; 64])>,
}

impl QuantTables<'_> {
    /// For luma and for chroma.
    pub(super) fn tables(&mut self, quality: u8) -> (&[i32; 64], &[i32; 64]) {
        if quality == self.quality {
            return self.packet;
        }
        if self.other.as_ref().is_none_or(|o| o.0 != quality) {
            self.other = None;
        }
        let (_, luma, chroma) = self.other.get_or_insert_with(|| {
            (
                quality,
                build_quant_table(&BASE_LUMA_QUANT, quality),
                build_quant_table(&BASE_CHROMA_QUANT, quality),
            )
        });
        (luma, chroma)
    }
}

/// Reads the tiles of a packet, or of one chunk of it, front to back.
pub(super) struct TileReader<'a> {
    pub(super) packet: PacketTiles<'a>,
    pub(super) pos: usize,
    pub(super) quant: QuantTables<'a>,
}

impl<'a> TileReader<'a> {
    pub(super) fn new(packet: PacketTiles<'a>, pos: usize) -> Self {
        Self {
            packet,
            pos,
            quant: QuantTables {
                quality: packet.quality,
                packet: packet.quant,
                other: None,
            },
        }
    }

    /// Read a tile's column, row and mode, or `None` at the end of the data.
    pub(super) fn tile_header(&mut self) -> Option<((u32, u32), u8)> {
        let &[x0, x1, y0, y1, mode] = self.packet.raw.get(self.pos..)?.first_chunk()?;
        self.pos += 5;
        let tx = u16::from_le_bytes([x0, x1]);
        let ty = u16::from_le_bytes([y0, y1]);
        Some(((tx.into(), ty.into()), mode))
    }

    /// Read the quality of a tile that may have its own.
    pub(super) fn tile_quality(&mut self) -> Result<u8> {
        let quality = self.packet.quality;
        if !self.packet.has_tile_aq {
            return Ok(quality);
        }
        let Some(&delta) = self.packet.raw.get(self.pos) else {
            bail!("unexpected EOF reading AQ delta_q");
        };
        self.pos += 1;
        Ok((i32::from(quality) + i32::from(delta as i8)).clamp(20, 95) as u8)
    }
}

/// What decoding a tile changed.
pub(super) struct TileDone {
    pub(super) at: TileAt,
    pub(super) video_scale: u8,
    pub(super) mvs: Option<super::dct::TileMvs>,
    /// It is as it was before, elsewhere: moved with the frame.
    pub(super) moved: bool,
}
