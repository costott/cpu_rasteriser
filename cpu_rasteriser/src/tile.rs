use wide::f32x8;

use crate::depthbuffer::DepthBuffer;
use crate::framebuffer::FrameBuffer;
use crate::prelude::*;
use crate::renderer::{Rect, TilePool};

/// The region of a render target one tile covers, and the tile's own colour and optional depth
/// buffers, which a raster command draws into.
///
/// The buffers are exactly [`bounds`](Self::bounds) in size, with their top-left pixel at
/// `(bounds.min_x, bounds.min_y)`. The accessors take positions in target coordinates.
#[derive(Debug)]
pub struct TileTarget {
    bounds: Rect,
    framebuffer: FrameBuffer,
    depthbuffer: Option<DepthBuffer>,
}
impl TileTarget {
    /// Creates the target for the tile covering `bounds`, taking its buffers from `pool` and seeding
    /// them from `render_target` by the load operations. The target has a depth buffer when
    /// `depth_load_op` is `Some`.
    ///
    /// # Panics
    ///
    /// Panics if `bounds` isn't a region of `render_target` (an inverted region is not one), or if
    /// `depth_load_op` is `Some` and `render_target` has no depth buffer.
    pub(crate) fn new<D: DepthAttachment>(
        bounds: Rect,
        render_target: &RenderTarget<D>,
        colour_load_op: &LoadOp<Colour>,
        depth_load_op: &Option<LoadOp<f32>>,
        pool: &mut TilePool,
    ) -> Self {
        // Bounds within the render target keep the buffer sizes from overflowing.
        let within =
            |min: i32, max: i32, size: usize| 0 <= min && min <= max && max as usize <= size;
        assert!(
            within(bounds.min_x, bounds.max_x, render_target.width())
                && within(bounds.min_y, bounds.max_y, render_target.height()),
            "tile bounds outside the render target"
        );

        let width = (bounds.max_x - bounds.min_x) as usize;
        let height = (bounds.max_y - bounds.min_y) as usize;
        let origin = (bounds.min_x as usize, bounds.min_y as usize);

        let mut framebuffer = pool.take_framebuffer(width, height);

        match colour_load_op {
            LoadOp::Load => {
                framebuffer.blit_from(
                    (0, 0),
                    render_target.framebuffer(),
                    origin,
                    Extent::new(width, height),
                );
            }
            LoadOp::Clear(colour) => {
                framebuffer.clear(*colour);
            }
        }

        let depthbuffer = depth_load_op.as_ref().map(|load_op| {
            let src = render_target
                .depthbuffer()
                .expect("depth load op specified but render target has no depth buffer");

            let mut depthbuffer = pool.take_depthbuffer(width, height);

            match load_op {
                LoadOp::Load => {
                    depthbuffer.blit_from((0, 0), src, origin, Extent::new(width, height));
                }
                LoadOp::Clear(depth) => {
                    depthbuffer.clear(*depth);
                }
            }

            depthbuffer
        });

        Self {
            bounds,
            framebuffer,
            depthbuffer,
        }
    }

    /// Returns the region of the render target the tile covers.
    #[inline(always)]
    pub fn bounds(&self) -> Rect {
        self.bounds
    }

    /// Returns the buffers, ending the tile.
    pub fn into_buffers(self) -> (FrameBuffer, Option<DepthBuffer>) {
        (self.framebuffer, self.depthbuffer)
    }

    /// Returns the colour of the pixel at (`x`, `y`), or `None` if it is outside the bounds.
    #[inline(always)]
    pub fn colour(&self, x: i32, y: i32) -> Option<Colour> {
        let (x, y) = self.local(x, y);
        self.framebuffer.get_pixel(x, y)
    }

    /// Sets the pixel at (`x`, `y`) to `colour`, or does nothing if it is outside the bounds.
    #[inline(always)]
    pub fn set_colour(&mut self, x: i32, y: i32, colour: Colour) {
        let (x, y) = self.local(x, y);
        self.framebuffer.set_pixel(x, y, colour);
    }

    /// Returns the depth of the pixel at (`x`, `y`).
    ///
    /// # Panics
    ///
    /// Panics if the tile has no depth buffer or the pixel is outside the bounds.
    #[inline(always)]
    pub fn depth(&self, x: i32, y: i32) -> f32 {
        let (x, y) = self.local(x, y);
        self.depthbuffer().get(x, y)
    }

    /// Sets the depth of the pixel at (`x`, `y`).
    ///
    /// # Panics
    ///
    /// Panics if the tile has no depth buffer or the pixel is outside the bounds.
    #[inline(always)]
    pub fn set_depth(&mut self, x: i32, y: i32, depth: f32) {
        let (x, y) = self.local(x, y);
        self.depthbuffer_mut().set_depth(x, y, depth);
    }

    /// Returns the colours of the eight pixels starting at (`x`, `y`) and running right, one per
    /// lane, without bounds checks.
    ///
    /// Lanes past the right edge of the bounds read values that aren't part of the tile's contents.
    ///
    /// # Safety
    ///
    /// `(x, y)` must lie inside [`bounds`](Self::bounds).
    #[inline(always)]
    pub unsafe fn colour8(&self, x: i32, y: i32) -> ColourSimd {
        let (x, y) = self.local(x, y);
        let index = self.framebuffer.index_unchecked(x, y);

        // SAFETY: (`x`, `y`) is inside the bounds, which the framebuffer exactly covers.
        unsafe { self.framebuffer.get8_unchecked(index) }
    }

    /// Sets the lanes of the eight pixels starting at (`x`, `y`) whose `mask` is all ones to the
    /// lanes of `colour`, without bounds checks. Lanes whose `mask` is zero are left unchanged.
    ///
    /// Mask lanes must be all ones or all zeros. Lanes past the right edge of the bounds write to
    /// storage that isn't part of the tile's contents.
    ///
    /// # Safety
    ///
    /// `(x, y)` must lie inside [`bounds`](Self::bounds).
    #[inline(always)]
    pub unsafe fn set_colour8(&mut self, x: i32, y: i32, colour: ColourSimd, mask: f32x8) {
        let (x, y) = self.local(x, y);
        let index = self.framebuffer.index_unchecked(x, y);

        let mask = mask.to_bitmask();
        let r = colour.r.to_array();
        let g = colour.g.to_array();
        let b = colour.b.to_array();
        let a = colour.a.to_array();

        for lane in 0..8 {
            if mask & (1 << lane) == 0 {
                continue;
            }

            // SAFETY: (`x`, `y`) is inside the bounds, which the framebuffer exactly covers, and
            // `lane < 8`.
            unsafe {
                self.framebuffer.set_pixel_index_unchecked(
                    index + lane,
                    Colour::new(r[lane], g[lane], b[lane], a[lane]),
                );
            }
        }
    }

    /// Returns the depths of the eight pixels starting at (`x`, `y`) and running right, one per
    /// lane, without bounds checks.
    ///
    /// Lanes past the right edge of the bounds read values that aren't part of the tile's contents.
    ///
    /// # Panics
    ///
    /// Panics if the tile has no depth buffer.
    ///
    /// # Safety
    ///
    /// `(x, y)` must lie inside [`bounds`](Self::bounds).
    #[inline(always)]
    pub unsafe fn depth8(&self, x: i32, y: i32) -> f32x8 {
        let (x, y) = self.local(x, y);
        let depthbuffer = self.depthbuffer();
        let index = depthbuffer.index_unchecked(x, y);

        // SAFETY: (`x`, `y`) is inside the bounds, which the depth buffer exactly covers.
        unsafe { depthbuffer.get8_unchecked(index) }
    }

    #[inline(always)]
    fn depthbuffer(&self) -> &DepthBuffer {
        self.depthbuffer
            .as_ref()
            .expect("the tile has no depth buffer")
    }

    /// Sets the lanes of the eight depths starting at (`x`, `y`) whose `mask` is all ones to the
    /// lanes of `depth`, without bounds checks. Lanes whose `mask` is zero keep their values.
    ///
    /// Mask lanes must be all ones or all zeros. Lanes past the right edge of the bounds write to
    /// storage that isn't part of the tile's contents.
    ///
    /// # Panics
    ///
    /// Panics if the tile has no depth buffer.
    ///
    /// # Safety
    ///
    /// `(x, y)` must lie inside [`bounds`](Self::bounds).
    #[inline(always)]
    pub unsafe fn set_depth8(&mut self, x: i32, y: i32, depth: f32x8, mask: f32x8) {
        let (x, y) = self.local(x, y);
        let depthbuffer = self.depthbuffer_mut();
        let index = depthbuffer.index_unchecked(x, y);

        // SAFETY: (`x`, `y`) is inside the bounds, which the depth buffer exactly covers.
        unsafe { depthbuffer.set8_unchecked_with_mask(index, depth, mask) }
    }

    /// Returns the buffer position of the target position (`x`, `y`). A position outside the
    /// bounds maps to one outside the buffers.
    #[inline(always)]
    fn local(&self, x: i32, y: i32) -> (usize, usize) {
        // Wrapping subtraction is one to one on i32, and the bounds span fewer than 2³² pixels.
        (
            x.wrapping_sub(self.bounds.min_x) as u32 as usize,
            y.wrapping_sub(self.bounds.min_y) as u32 as usize,
        )
    }

    #[inline(always)]
    fn depthbuffer_mut(&mut self) -> &mut DepthBuffer {
        self.depthbuffer
            .as_mut()
            .expect("the tile has no depth buffer")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const BOUNDS: Rect = Rect {
        min_x: 64,
        min_y: 128,
        max_x: 101,
        max_y: 133,
    };

    const ALL_LANES: f32 = f32::from_bits(u32::MAX);

    fn tile(depth_load_op: Option<LoadOp<f32>>) -> TileTarget {
        TileTarget::new(
            BOUNDS,
            &RenderTarget::new(Extent::new(256, 256)).with_depth(),
            &LoadOp::Clear(Colour::BLACK),
            &depth_load_op,
            &mut TilePool::default(),
        )
    }

    #[test]
    fn buffers_cover_exactly_the_bounds() {
        let tile = tile(Some(LoadOp::Clear(1.0)));

        assert_eq!(tile.depth(BOUNDS.max_x - 1, BOUNDS.max_y - 1), 1.0);

        let (framebuffer, _) = tile.into_buffers();
        assert_eq!(framebuffer.extent(), Extent::new(37, 5));
    }

    #[test]
    #[should_panic(expected = "outside the depth buffer")]
    fn depth_right_of_the_bounds_panics() {
        tile(Some(LoadOp::Clear(1.0))).depth(BOUNDS.max_x, BOUNDS.min_y);
    }

    #[test]
    fn positions_are_in_target_coordinates() {
        let mut tile = tile(Some(LoadOp::Clear(1.0)));
        let (x, y) = (BOUNDS.min_x + 3, BOUNDS.min_y + 2);

        tile.set_colour(x, y, Colour::RED);
        tile.set_depth(x, y, 0.25);

        let (framebuffer, depthbuffer) = tile.into_buffers();
        assert_eq!(framebuffer.get_pixel(3, 2), Some(Colour::RED));
        assert_eq!(depthbuffer.unwrap().get(3, 2), 0.25);
    }

    #[test]
    fn scalar_and_8_wide_accessors_address_the_same_pixels() {
        let mut tile = tile(Some(LoadOp::Clear(1.0)));
        let (x, y) = (BOUNDS.max_x - 8, BOUNDS.max_y - 1);
        let lanes = f32x8::new([0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0]);
        let colours = ColourSimd {
            r: lanes,
            ..ColourSimd::splat(Colour::BLACK)
        };
        let all = f32x8::splat(ALL_LANES);

        // SAFETY: (`x`, `y`) is inside `BOUNDS`.
        unsafe {
            tile.set_colour8(x, y, colours, all);
            tile.set_depth8(x, y, lanes, all);
        }

        for lane in 0..8 {
            assert_eq!(tile.colour(x + lane, y).unwrap().r, lane as f32);
            assert_eq!(tile.depth(x + lane, y), lane as f32);
        }
        // SAFETY: as above.
        let (colours, depths) = unsafe { (tile.colour8(x, y), tile.depth8(x, y)) };
        assert_eq!(colours.r.to_array(), lanes.to_array());
        assert_eq!(depths.to_array(), lanes.to_array());
    }

    #[test]
    fn masked_lanes_keep_their_values() {
        let mut tile = tile(Some(LoadOp::Clear(1.0)));
        let (x, y) = (BOUNDS.min_x, BOUNDS.min_y);
        let first_two = f32x8::new([ALL_LANES, ALL_LANES, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]);

        // SAFETY: (`x`, `y`) is inside `BOUNDS`.
        unsafe {
            tile.set_colour8(x, y, ColourSimd::splat(Colour::RED), first_two);
            tile.set_depth8(x, y, f32x8::splat(0.5), first_two);
        }

        for lane in 0..8 {
            let written = lane < 2;
            let colour = if written { Colour::RED } else { Colour::BLACK };
            let depth = if written { 0.5 } else { 1.0 };
            assert_eq!(tile.colour(x + lane, y), Some(colour), "lane {lane}");
            assert_eq!(tile.depth(x + lane, y), depth, "lane {lane}");
        }
    }

    #[test]
    fn colour_positions_outside_the_bounds_are_neither_read_nor_written() {
        let mut tile = tile(None);

        for (x, y) in [
            (BOUNDS.min_x - 1, BOUNDS.min_y),
            (BOUNDS.max_x, BOUNDS.min_y),
            (BOUNDS.min_x, BOUNDS.min_y - 1),
            (BOUNDS.min_x, BOUNDS.max_y),
            (i32::MIN, i32::MAX),
        ] {
            tile.set_colour(x, y, Colour::RED);

            assert!(tile.colour(x, y).is_none(), "({x}, {y})");
        }

        let (framebuffer, _) = tile.into_buffers();
        assert!(
            framebuffer
                .pixels_compact()
                .iter()
                .all(|&pixel| pixel == Colour::BLACK)
        );
    }

    #[test]
    #[should_panic(expected = "the tile has no depth buffer")]
    fn depth_without_a_depth_buffer_panics() {
        tile(None).depth(BOUNDS.min_x, BOUNDS.min_y);
    }

    #[test]
    fn bounds_must_be_a_region_of_the_render_target() {
        let target = RenderTarget::new(Extent::new(256, 256));
        let new = |bounds| {
            std::panic::catch_unwind(|| {
                TileTarget::new(
                    bounds,
                    &target,
                    &LoadOp::Load,
                    &None,
                    &mut TilePool::default(),
                )
            })
            .is_ok()
        };
        let rect = |min_x, min_y, max_x, max_y| Rect {
            min_x,
            min_y,
            max_x,
            max_y,
        };

        assert!(new(rect(0, 0, 256, 256)));
        assert!(new(rect(256, 0, 256, 256)), "an empty region on the edge");
        for bounds in [
            rect(-1, 0, 64, 64),
            rect(0, -1, 64, 64),
            rect(200, 0, 257, 64),
            rect(0, 200, 64, 257),
            rect(64, 0, 63, 64),
            rect(i32::MIN, 0, i32::MAX, 1),
        ] {
            assert!(!new(bounds), "{bounds:?}");
        }
    }
}
