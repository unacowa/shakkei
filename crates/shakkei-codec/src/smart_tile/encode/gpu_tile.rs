//! Writing a tile that the GPU transformed.

use crate::smart_tile::encode::plane::encode_plane_packed;
use crate::smart_tile::encode::spectral::{
    encode_plane_packed_spectral_base, packed_blocks_have_hf, EncoderSpectralTile,
};
use crate::smart_tile::encode::track::TileFidelity;
use crate::smart_tile::format::{
    MODE_DCT_HALF_INTER, MODE_DCT_HALF_INTRA, MODE_DCT_INTER, MODE_DCT_INTRA,
    MODE_DCT_QUARTER_INTER, MODE_DCT_QUARTER_INTRA, MODE_DCT_SCC_INTER, MODE_DCT_SCC_INTRA,
    MODE_FLAG_LOCAL_MV, MODE_FLAG_SPECTRAL_BASE,
};
use crate::smart_tile::planes::Grid;

/// What the shader was told for all tiles.
#[derive(Clone, Copy)]
pub(super) struct GpuTilePolicy {
    pub(super) quality: u8,
    /// Tiles have 1/`scale` of the resolution.
    pub(super) scale: u32,
    pub(super) allow_aq: bool,
    pub(super) allow_spectral: bool,
}

/// One tile as the shader left it.
pub(super) struct GpuTile<'a> {
    /// From the tile's header on; the blocks of Y, Cb and Cr follow, two coefficients in a word.
    pub(super) words: &'a [i32],
    pub(super) size: (u32, u32),
    /// The motion it is predicted with, if its header says that it is predicted at all.
    pub(super) mv_flag: u8,
    pub(super) local_mv: (i8, i8),
    pub(super) scc_hint: bool,
    /// At full resolution whatever the policy says.
    pub(super) full_res: bool,
}

/// What the encoder has to remember of a tile it wrote.
pub(super) struct WrittenTile {
    pub(super) fidelity: TileFidelity,
    pub(super) local_mv: Option<(i8, i8)>,
    /// The tile, if its high frequencies are still to be sent.
    pub(super) spectral: Option<EncoderSpectralTile>,
}

impl GpuTile<'_> {
    pub(super) fn write(&self, policy: GpuTilePolicy, out: &mut Vec<u8>) -> WrittenTile {
        let [kind, alpha_cb, alpha_cr, aq_delta] = self.words[0].to_le_bytes();
        let (is_inter, is_scc) = (kind & 1 != 0, kind & 2 != 0);
        let scale = if is_scc || self.full_res {
            1
        } else {
            policy.scale
        };
        let has_quality = policy.allow_aq && scale == 1 && !is_scc;
        let quality = if has_quality {
            (i32::from(policy.quality) + i32::from(aq_delta as i8)).clamp(20, 95) as u8
        } else {
            policy.quality
        };
        let (inter, intra) = match scale {
            _ if is_scc => (MODE_DCT_SCC_INTER, MODE_DCT_SCC_INTRA),
            4 => (MODE_DCT_QUARTER_INTER, MODE_DCT_QUARTER_INTRA),
            2 => (MODE_DCT_HALF_INTER, MODE_DCT_HALF_INTRA),
            _ => (MODE_DCT_INTER, MODE_DCT_INTRA),
        };
        let Grid { luma, chroma } = Grid::new(self.size.0, self.size.1, scale as usize);
        let num_blocks = luma.count() + 2 * chroma.count();
        let blocks = &self.words[1..1 + num_blocks * 32];
        let in_passes = policy.allow_spectral
            && scale == 1
            && !is_inter
            && packed_blocks_have_hf(blocks, num_blocks);

        let mut local_mv = None;
        if is_inter {
            out.push(inter | self.mv_flag);
            if self.mv_flag == MODE_FLAG_LOCAL_MV {
                out.extend([self.local_mv.0 as u8, self.local_mv.1 as u8]);
                local_mv = Some(self.local_mv);
            }
        } else if in_passes {
            out.push(intra | MODE_FLAG_SPECTRAL_BASE);
        } else {
            out.push(intra);
        }
        if has_quality {
            out.push(aq_delta);
        }
        if is_scc {
            out.extend([alpha_cb, alpha_cr]);
        }
        let (y, rest) = blocks.split_at(luma.count() * 32);
        let (cb, cr) = rest.split_at(chroma.count() * 32);
        for (words, plane) in [(y, luma), (cb, chroma), (cr, chroma)] {
            if in_passes {
                encode_plane_packed_spectral_base(words, plane.x, plane.y, out);
            } else {
                encode_plane_packed(words, plane.x, plane.y, out);
            }
        }

        let hint = self.scc_hint;
        let scc = is_scc || hint;
        WrittenTile {
            fidelity: match scale {
                _ if in_passes => TileFidelity::SpectralBase { q: quality, scc },
                4 => TileFidelity::QuarterDct { scc: hint },
                2 => TileFidelity::HalfDct { scc: hint },
                _ => TileFidelity::FullDct {
                    q: quality.max(policy.quality),
                    scc,
                },
            },
            local_mv,
            spectral: in_passes.then(|| EncoderSpectralTile {
                quality,
                is_scc,
                alpha_cb: alpha_cb as i8,
                alpha_cr: alpha_cr as i8,
                q_words: blocks.to_vec(),
            }),
        }
    }
}
