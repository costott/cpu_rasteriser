use wide::f32x8;

use crate::extent::Extent;
use crate::grid::Grid;

/// A 2D buffer of depths: the depth attachment of a render target, and of each tile while a pass
/// renders.
///
/// Depths are normalised device `z` values, as the [`VertexShader`](crate::VertexShader) contract
/// defines them. A fragment passes the depth test when its depth is less than the stored one. Pixel
/// positions and the storage layout, including the row padding the unchecked 8-wide methods rely
/// on, are those of [`FrameBuffer`](crate::framebuffer::FrameBuffer).
pub struct DepthBuffer {
    depths: Grid<f32>,
}
impl DepthBuffer {
    const FAR: f32 = 1.0;

    /// Creates a `width` × `height` depth buffer with every depth at the far plane, 1.0.
    pub fn new(width: usize, height: usize) -> Self {
        Self {
            depths: Grid::new(width, height, Self::FAR),
        }
    }

    /// Sets every depth, and the row padding, to `depth`.
    pub fn clear(&mut self, depth: f32) {
        self.depths.fill(depth);
    }

    /// Changes the size to `width` × `height`, reusing the allocation where it is large enough.
    ///
    /// The depths are unspecified afterwards; clear the buffer before reading it.
    pub fn resize(&mut self, width: usize, height: usize) {
        self.depths.resize(width, height, Self::FAR);
    }

    /// Returns the storage index of pixel (`x`, `y`) without checking that it is inside the buffer.
    ///
    /// The result is the `index` argument of the unchecked 8-wide methods.
    #[inline(always)]
    pub fn index_unchecked(&self, x: usize, y: usize) -> usize {
        self.depths.index_unchecked(x, y)
    }

    /// Sets the depth of the pixel at (`x`, `y`).
    ///
    /// # Panics
    ///
    /// Panics if the pixel is outside the buffer.
    #[inline(always)]
    pub fn set_depth(&mut self, x: usize, y: usize, depth: f32) {
        let index = self.index(x, y);
        self.depths.as_mut_slice()[index] = depth;
    }

    /// Overwrites the eight consecutive depths starting at storage `index` with the lanes of
    /// `depth`, without bounds checks.
    ///
    /// # Safety
    ///
    /// `index` must be `self.index_unchecked(x, y)` for some `x < self.width()` and
    /// `y < self.height()`. Lanes past the end of row `y` write into the row's padding, which
    /// isn't part of the buffer's contents.
    #[inline(always)]
    pub unsafe fn set8_unchecked(&mut self, index: usize, depth: f32x8) {
        debug_assert!(index + 8 <= self.depths.as_slice().len());

        // check if stores auto vectorise with LLVM, otherwise look into finding out how to get as 1 SIMD store
        let values = depth.to_array();
        let buffer = self.depths.as_mut_slice();
        // SAFETY: the caller guarantees `index` is an in-bounds pixel, and `Grid` pads every row so
        // that the eight elements starting at any in-bounds pixel are inside the allocation.
        unsafe {
            *buffer.get_unchecked_mut(index) = values[0];
            *buffer.get_unchecked_mut(index + 1) = values[1];
            *buffer.get_unchecked_mut(index + 2) = values[2];
            *buffer.get_unchecked_mut(index + 3) = values[3];
            *buffer.get_unchecked_mut(index + 4) = values[4];
            *buffer.get_unchecked_mut(index + 5) = values[5];
            *buffer.get_unchecked_mut(index + 6) = values[6];
            *buffer.get_unchecked_mut(index + 7) = values[7];
        }
    }

    /// Overwrites the lanes of the eight consecutive depths starting at storage `index` whose
    /// `mask` is all ones with the lanes of `depth`, without bounds checks.
    ///
    /// Lanes whose `mask` is zero are rewritten with their current values. Mask lanes must be all
    /// ones or all zeros.
    ///
    /// # Safety
    ///
    /// The same as [`set8_unchecked`](Self::set8_unchecked).
    pub unsafe fn set8_unchecked_with_mask(&mut self, index: usize, depth: f32x8, mask: f32x8) {
        debug_assert!(index + 8 <= self.depths.as_slice().len());

        // SAFETY: `get8_unchecked` and `set8_unchecked` share this function's contract.
        let current_depth = unsafe { self.get8_unchecked(index) };
        let new_depth = mask.select(depth, current_depth);

        // SAFETY: as above.
        unsafe { self.set8_unchecked(index, new_depth) };
    }

    /// Returns the depth of the pixel at (`x`, `y`).
    ///
    /// # Panics
    ///
    /// Panics if the pixel is outside the buffer.
    #[inline(always)]
    pub fn get(&self, x: usize, y: usize) -> f32 {
        self.depths.as_slice()[self.index(x, y)]
    }

    #[inline(always)]
    fn index(&self, x: usize, y: usize) -> usize {
        // Checked against the logical size: row padding is inside the storage.
        assert!(
            x < self.depths.width() && y < self.depths.height(),
            "pixel position outside the depth buffer"
        );

        self.depths.index(x, y)
    }

    /// Returns the eight consecutive depths starting at storage `index`, one per lane, without
    /// bounds checks.
    ///
    /// # Safety
    ///
    /// `index` must be `self.index_unchecked(x, y)` for some `x < self.width()` and
    /// `y < self.height()`. Lanes past the end of row `y` read the row's padding, whose values
    /// are unspecified.
    #[inline(always)]
    pub unsafe fn get8_unchecked(&self, index: usize) -> f32x8 {
        debug_assert!(index + 8 <= self.depths.as_slice().len());

        // check if loads auto vectorise with LLVM, otherwise look into finding out how to get as 1 SIMD load
        let buffer = self.depths.as_slice();
        // SAFETY: the caller guarantees `index` is an in-bounds pixel, and `Grid` pads every row so
        // that the eight elements starting at any in-bounds pixel are inside the allocation.
        let values = unsafe {
            [
                *buffer.get_unchecked(index),
                *buffer.get_unchecked(index + 1),
                *buffer.get_unchecked(index + 2),
                *buffer.get_unchecked(index + 3),
                *buffer.get_unchecked(index + 4),
                *buffer.get_unchecked(index + 5),
                *buffer.get_unchecked(index + 6),
                *buffer.get_unchecked(index + 7),
            ]
        };
        f32x8::new(values)
    }

    /// Copies the `size` region of `src` whose top-left corner is `src_origin` to `dst_origin`.
    ///
    /// # Panics
    ///
    /// In debug builds, panics if the region lies outside either buffer. In release builds, a
    /// region that leaves a buffer is copied through the row padding and the next row, and the call
    /// panics only if the region runs past the end of a buffer's storage.
    pub fn blit_from(
        &mut self,
        dst_origin: (usize, usize),
        src: &DepthBuffer,
        src_origin: (usize, usize),
        size: Extent,
    ) {
        self.depths
            .blit_from(dst_origin, &src.depths, src_origin, size);
    }
}
/// Unused methods, kept for now.
impl DepthBuffer {
    /// Returns the width in pixels.
    #[cfg_attr(
        not(feature = "internals"),
        expect(dead_code, reason = "unused; kept rather than deleted for now")
    )]
    pub fn width(&self) -> usize {
        self.depths.width()
    }

    /// Returns the height in pixels.
    #[cfg_attr(
        not(feature = "internals"),
        expect(dead_code, reason = "unused; kept rather than deleted for now")
    )]
    pub fn height(&self) -> usize {
        self.depths.height()
    }

    /// Sets the depth of the pixel at (`x`, `y`), without bounds checks.
    ///
    /// # Safety
    ///
    /// The pixel must lie inside the buffer: `x < self.width()` and `y < self.height()`.
    #[cfg_attr(
        not(feature = "internals"),
        expect(dead_code, reason = "unused; kept rather than deleted for now")
    )]
    pub unsafe fn set_depth_unchecked(&mut self, x: usize, y: usize, depth: f32) {
        let index = self.index_unchecked(x, y);

        // SAFETY: the caller guarantees the pixel lies inside the buffer, so `index` is in bounds.
        unsafe {
            *self.depths.as_mut_slice().get_unchecked_mut(index) = depth;
        }
    }

    /// Returns the depth of the pixel at (`x`, `y`), without bounds checks.
    ///
    /// # Safety
    ///
    /// The pixel must lie inside the buffer: `x < self.width()` and `y < self.height()`.
    #[inline(always)]
    #[cfg_attr(
        not(feature = "internals"),
        expect(dead_code, reason = "unused; kept rather than deleted for now")
    )]
    pub unsafe fn get_unchecked(&self, x: usize, y: usize) -> f32 {
        let index = self.index_unchecked(x, y);

        // SAFETY: the caller guarantees the pixel lies inside the buffer, so `index` is in bounds.
        unsafe { *self.depths.as_slice().get_unchecked(index) }
    }
}
impl std::fmt::Debug for DepthBuffer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("DepthBuffer")
            .field("width", &self.depths.width())
            .field("height", &self.depths.height())
            .finish_non_exhaustive()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[should_panic(expected = "outside the depth buffer")]
    fn reading_past_the_end_of_a_row_panics() {
        DepthBuffer::new(5, 3).get(5, 0);
    }

    #[test]
    #[should_panic(expected = "outside the depth buffer")]
    fn writing_past_the_end_of_a_row_panics() {
        DepthBuffer::new(5, 3).set_depth(5, 0, 0.5);
    }
}
