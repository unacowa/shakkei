//! The colour planes of one tile, and the 8x8 blocks they are made of.

/// Y, Cb, Cr and alpha, with room for `L` values of Y and alpha and `C` of each chroma.
pub(super) struct Planes<const L: usize, const C: usize> {
    pub(super) y: [i32; L],
    pub(super) cb: [i32; C],
    pub(super) cr: [i32; C],
    pub(super) a: [i32; L],
}

pub(super) type FullPlanes = Planes<{ 64 * 64 }, { 32 * 32 }>;
/// With as much chroma as luma.
pub(super) type FullPlanes444 = Planes<{ 64 * 64 }, { 64 * 64 }>;
pub(super) type HalfPlanes = Planes<{ 32 * 32 }, { 16 * 16 }>;
pub(super) type QuarterPlanes = Planes<{ 16 * 16 }, { 8 * 8 }>;

impl<const L: usize, const C: usize> Default for Planes<L, C> {
    fn default() -> Self {
        Self {
            y: [0; L],
            cb: [0; C],
            cr: [0; C],
            a: [0; L],
        }
    }
}

impl<const L: usize, const C: usize> Planes<L, C> {
    pub(super) fn all(&self) -> [&[i32]; 4] {
        [&self.y, &self.cb, &self.cr, &self.a]
    }

    pub(super) fn all_mut(&mut self) -> [&mut [i32]; 4] {
        [&mut self.y, &mut self.cb, &mut self.cr, &mut self.a]
    }
}

/// The 8x8 blocks that one plane of a tile fills.
#[derive(Clone, Copy)]
pub(super) struct Blocks {
    /// The width of the buffer that holds the plane.
    pub(super) dim: usize,
    pub(super) x: usize,
    pub(super) y: usize,
}

impl Blocks {
    pub(super) fn count(self) -> usize {
        self.x * self.y
    }
}

/// The blocks of all planes of a tile.
#[derive(Clone, Copy)]
pub(super) struct Grid {
    pub(super) luma: Blocks,
    pub(super) chroma: Blocks,
}

impl Grid {
    /// Of a tile of `tw`x`th` pixels, at 1/`scale` of its size.
    pub(super) fn new(tw: u32, th: u32, scale: usize) -> Self {
        let w = (tw as usize).div_ceil(scale);
        let h = (th as usize).div_ceil(scale);
        Self {
            luma: Blocks {
                dim: 64 / scale,
                x: w.div_ceil(8),
                y: h.div_ceil(8),
            },
            chroma: Blocks {
                dim: 32 / scale,
                x: w.div_ceil(2).div_ceil(8),
                y: h.div_ceil(2).div_ceil(8),
            },
        }
    }

    /// With as much chroma as luma.
    pub(super) fn new_444(tw: u32, th: u32) -> Self {
        let luma = Self::new(tw, th, 1).luma;
        Self { luma, chroma: luma }
    }

    /// The blocks and the quantiser of Y, Cb, Cr and alpha.
    pub(super) fn planes<'q>(
        self,
        (luma_q, chroma_q): (&'q [i32; 64], &'q [i32; 64]),
    ) -> [(Blocks, &'q [i32; 64]); 4] {
        [
            (self.luma, luma_q),
            (self.chroma, chroma_q),
            (self.chroma, chroma_q),
            (self.luma, luma_q),
        ]
    }
}
