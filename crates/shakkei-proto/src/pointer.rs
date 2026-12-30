//! Locking the pointer in place and confining it, as in `zwp_pointer_constraints_v1`. Only the
//! compositor the user is at can do either, so the server passes on what the app under the
//! pointer asks for, and the app hears what the client's compositor made of it.

use serde::{Deserialize, Serialize};

use crate::{FrameRect, WindowId};

/// How many rectangles of a region are passed on.
pub const MAX_REGION_RECTS: usize = 256;

/// The longest relative motion passed on, in logical pixels. No hand moves a mouse as far
/// between two events, and it fits into Wayland's numbers in any scale.
pub const MAX_RELATIVE_MOTION: f64 = 100_000.0;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum ConstraintKind {
    /// The pointer stays where it is. The app gets [`RelativeMotion`] only.
    Lock,
    /// The pointer does not leave the region.
    Confine,
}

/// What an app asks for while the pointer is in its window.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PointerConstraint {
    /// Names it in the client's answers. The same one may be told again with another region.
    pub id: u32,
    pub window_id: WindowId,
    pub kind: ConstraintKind,
    /// Where in the window it applies: rectangles that are added (`true`) or taken away, in
    /// this order. `None` is the whole window.
    pub region: Option<Vec<(bool, FrameRect)>>,
}

/// How far the pointing device moved, also where the pointer could not follow.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct RelativeMotion {
    /// With the acceleration of the client's desktop, in logical pixels.
    pub delta: (f64, f64),
    pub unaccelerated: (f64, f64),
}

impl RelativeMotion {
    /// The motion in the bounds Wayland can carry. `None` if it is not one at all.
    pub fn checked(self) -> Option<Self> {
        let check = |(x, y): (f64, f64)| {
            let clamp = |v: f64| v.clamp(-MAX_RELATIVE_MOTION, MAX_RELATIVE_MOTION);
            (x.is_finite() && y.is_finite()).then(|| (clamp(x), clamp(y)))
        };
        Some(Self {
            delta: check(self.delta)?,
            unaccelerated: check(self.unaccelerated)?,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_motion_is_finite_and_bounded() {
        let motion = |x| RelativeMotion {
            delta: (x, -1.5),
            unaccelerated: (-0.25, 2.0),
        };
        assert_eq!(motion(3.0).checked(), Some(motion(3.0)));
        assert_eq!(motion(1e300).checked(), Some(motion(MAX_RELATIVE_MOTION)));
        assert_eq!(motion(f64::NAN).checked(), None);
        assert_eq!(motion(f64::NEG_INFINITY).checked(), None);
    }
}
