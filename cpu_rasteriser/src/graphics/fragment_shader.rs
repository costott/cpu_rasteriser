use crate::prelude::*;
use crate::wide::f32x8;

/// A fragment shader for a scalar [`Pipeline`]: computes the colour of each pixel a triangle
/// covers.
///
/// `V` is the varying type, the [`Varyings`](VertexShader::Varyings) of the vertex shader it is
/// paired with in a [`Pipeline`]. A shader may implement the trait for several varying types.
///
/// # Contract
///
/// - **Inputs:** [`shade`](Self::shade) receives the vertex shader's varyings, interpolated with
///   perspective correction to the centre of the pixel, the [`Pixel`] itself, and a shared
///   reference to the draw's [`Uniforms`](Self::Uniforms).
/// - **Uniforms** are the data that is the same for every fragment of a draw, such as a material,
///   lights, or a time. They are passed to [`DrawCall::new`] and shared, read-only, by every
///   fragment of that draw.
/// - **When it is called:** during [`RenderPass::finish`], once for each pixel whose centre lies
///   inside a triangle of the draw and inside the pass's viewport. If the pipeline's
///   [`DepthState`] tests depth, fragments that fail the test are discarded before shading.
///   Don't rely on the order in which fragments are shaded; their results reach the target in
///   the order the draws were submitted (see [`RenderPass`]). Fragments may be shaded
///   concurrently, so the shader and its uniforms must be `Send + Sync + 'static`.
/// - **Output:** `Some` with the fragment's [`Colour`], which is written to the render target, or
///   combined with the colour already there if the pipeline has a [`BlendState`]. `None` drops the
///   fragment: the colour and depth of its pixel stay as they were, so that something else can
///   still be drawn there.
///
/// For the 8-wide path of a [`SimdPipeline`], implement [`FragmentShaderSimd`] instead. The two
/// traits are independent; a shader may implement either or both.
///
/// # Examples
///
/// A shader that darkens the vertex colour by an ambient light level given as a uniform, drawn
/// over a whole render target:
///
/// ```
/// use cpu_rasteriser::prelude::*;
///
/// #[derive(Interpolate)]
/// struct Varyings {
///     colour: Vec4,
/// }
///
/// struct Lighting {
///     ambient: f32,
/// }
///
/// struct AmbientShader;
///
/// impl FragmentShader<Varyings> for AmbientShader {
///     type Uniforms = Lighting;
///
///     fn shade(&self, varyings: Varyings, _: Pixel, uniforms: &Lighting) -> Option<Colour> {
///         Some(Colour::from(varyings.colour) * uniforms.ambient)
///     }
/// }
/// #
/// # #[derive(Clone)]
/// # struct Vertex {
/// #     position: Vec3,
/// #     colour: Vec4,
/// # }
/// #
/// # struct PassThrough;
/// #
/// # impl VertexShader for PassThrough {
/// #     type Vertex = Vertex;
/// #     type Uniforms = ();
/// #     type Varyings = Varyings;
/// #
/// #     fn shade(&self, vertex: Vertex, _: &()) -> (Vec4, Varyings) {
/// #         (vertex.position.to_point4(), Varyings { colour: vertex.colour })
/// #     }
/// # }
///
/// # fn main() -> Result<(), Box<dyn std::error::Error>> {
/// let orange = Vec4::new(1.0, 0.5, 0.0, 1.0);
/// // One triangle that covers the whole viewport.
/// let vertices = [
///     Vertex { position: Vec3::new(-1.0, -1.0, 0.0), colour: orange },
///     Vertex { position: Vec3::new(3.0, -1.0, 0.0), colour: orange },
///     Vertex { position: Vec3::new(-1.0, 3.0, 0.0), colour: orange },
/// ];
///
/// let mut renderer = Renderer::new()?;
/// let extent = Extent::new(4, 4);
/// let mut target = RenderTarget::new(extent);
/// let pipeline = Pipeline::new(PassThrough, AmbientShader);
///
/// let mut pass = renderer.begin_render_pass(
///     &mut target,
///     RenderPassDescriptor {
///         viewport: Viewport::full(&extent),
///         colour_load_op: LoadOp::Clear(Colour::BLACK),
///         depth_load_op: None,
///     },
/// );
/// pass.draw(
///     &pipeline,
///     DrawCall::new(&vertices, &[0, 1, 2], PrimitiveMode::TRIANGLES, Lighting { ambient: 0.5 }),
///     (),
/// );
/// pass.finish();
///
/// assert!(target.pixels().iter().all(|&pixel| pixel == Colour::new(0.5, 0.25, 0.0, 1.0)));
/// # Ok(())
/// # }
/// ```
///
/// # Known issues
///
/// - A panic in [`shade`](Self::shade) doesn't reach the caller: [`RenderPass::finish`] returns
///   normally, and the region of the target around the pixels it was shading keeps its previous
///   contents, including what other draws in the pass drew there
///   ([#58](https://github.com/costott/cpu_rasteriser/issues/58)).
pub trait FragmentShader<V>: Send + Sync + 'static
where
    V: Interpolate,
{
    /// The data shared by every fragment of a draw, passed to [`DrawCall::new`].
    type Uniforms: Send + Sync + 'static;

    /// Returns the colour of the fragment at `pixel` with the given interpolated `varyings`, or
    /// `None` to drop it.
    ///
    /// Drop fragments to cut holes in a surface, or to cross-fade two meshes by giving each a share
    /// of the pixels.
    ///
    /// See the [trait documentation](FragmentShader#contract) for when it is called and what the
    /// result is used for.
    ///
    /// # Examples
    ///
    /// A shader that draws every other pixel, as on a chessboard:
    ///
    /// ```
    /// use cpu_rasteriser::prelude::*;
    ///
    /// struct Chessboard;
    ///
    /// impl FragmentShader<f32> for Chessboard {
    ///     type Uniforms = ();
    ///
    ///     fn shade(&self, _: f32, pixel: Pixel, _: &()) -> Option<Colour> {
    ///         ((pixel.x + pixel.y) % 2 == 0).then_some(Colour::WHITE)
    ///     }
    /// }
    /// #
    /// # struct PassThrough;
    /// #
    /// # impl VertexShader for PassThrough {
    /// #     type Vertex = Vec3;
    /// #     type Uniforms = ();
    /// #     type Varyings = f32;
    /// #
    /// #     fn shade(&self, position: Vec3, _: &()) -> (Vec4, f32) {
    /// #         (position.to_point4(), 0.0)
    /// #     }
    /// # }
    ///
    /// # fn main() -> Result<(), Box<dyn std::error::Error>> {
    /// // One triangle that covers the whole viewport.
    /// let vertices = [
    ///     Vec3::new(-1.0, -1.0, 0.0),
    ///     Vec3::new(3.0, -1.0, 0.0),
    ///     Vec3::new(-1.0, 3.0, 0.0),
    /// ];
    ///
    /// let mut renderer = Renderer::new()?;
    /// let extent = Extent::new(4, 4);
    /// let mut target = RenderTarget::new(extent);
    /// let pipeline = Pipeline::new(PassThrough, Chessboard);
    ///
    /// let mut pass = renderer.begin_render_pass(
    ///     &mut target,
    ///     RenderPassDescriptor {
    ///         viewport: Viewport::full(&extent),
    ///         colour_load_op: LoadOp::Clear(Colour::BLACK),
    ///         depth_load_op: None,
    ///     },
    /// );
    /// pass.draw(
    ///     &pipeline,
    ///     DrawCall::new(&vertices, &[0, 1, 2], PrimitiveMode::TRIANGLES, ()),
    ///     (),
    /// );
    /// pass.finish();
    ///
    /// assert_eq!(target.pixels()[0], Colour::WHITE);
    /// assert_eq!(target.pixels()[1], Colour::BLACK);
    /// # Ok(())
    /// # }
    /// ```
    fn shade(&self, varyings: V, pixel: Pixel, uniforms: &Self::Uniforms) -> Option<Colour>;
}

/// The pixel of the render target that a fragment covers, as [`FragmentShader::shade`] receives it.
///
/// Columns are counted from the left and rows from the top of the whole target, whatever the
/// viewport of the pass.
///
/// # Examples
///
/// A shader can be called directly, to test it:
///
/// ```
/// use cpu_rasteriser::prelude::*;
///
/// struct Stripes;
///
/// impl FragmentShader<f32> for Stripes {
///     type Uniforms = ();
///
///     fn shade(&self, _: f32, pixel: Pixel, _: &()) -> Option<Colour> {
///         (pixel.x % 2 == 0).then_some(Colour::WHITE)
///     }
/// }
///
/// assert_eq!(Stripes.shade(0.0, Pixel::new(2, 0), &()), Some(Colour::WHITE));
/// assert_eq!(Stripes.shade(0.0, Pixel::new(3, 0), &()), None);
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub struct Pixel {
    /// The column.
    pub x: i32,
    /// The row.
    pub y: i32,
}

impl Pixel {
    /// The pixel at column `x`, row `y`.
    #[inline(always)]
    pub const fn new(x: i32, y: i32) -> Self {
        Self { x, y }
    }
}

/// A fragment shader for a [`SimdPipeline`]: computes the colours of eight pixels at once.
///
/// `V` is the varying type, the [`Varyings`](VertexShader::Varyings) of the vertex shader it is
/// paired with in a [`SimdPipeline`]; it must implement [`SimdInterpolate`].
/// [`shade_simd`](Self::shade_simd) receives `V::Simd`, which holds the varyings of eight
/// adjacent pixels with one [`f32x8`](crate::wide::f32x8) per component, and returns their
/// colours, with which of them are drawn, as a [`MaskedColourSimd`].
///
/// # Contract
///
/// The contract is that of [`FragmentShader`], eight pixels at a time:
///
/// - **When it is called:** during [`RenderPass::finish`], for groups of eight horizontally
///   adjacent pixels of one row, as long as at least one pixel of the group is covered by a
///   triangle of the draw and passes the depth test. Groups aren't aligned to multiples of eight.
/// - **Lanes:** lane `i` of every input and of the returned [`MaskedColourSimd`] belongs to the
///   pixel `i` places to the right of the group's first pixel. A lane's colour is written only if
///   its pixel is covered, passes the depth test, and is drawn by the returned mask.
/// - **Masked lanes still run.** The shader is called on all eight lanes, and a lane whose pixel
///   isn't covered or fails the depth test can hold varyings extrapolated beyond the triangle, and
///   a column at or past the width of the target. It must therefore accept any input without
///   panicking, for example by clamping texture coordinates before using them as indices.
/// - **Uniforms** are passed to [`DrawCall::new`] and shared by every fragment of the draw.
///   Fragments may be shaded concurrently, so [`RenderPass::draw_simd`] requires the shader to be
///   `Send + Sync + 'static`, and the trait requires it of the uniforms.
///
/// The traits are independent; a shader may implement either or both.
///
/// # Examples
///
/// A shader that scales the vertex colour by a brightness uniform. The derive of
/// [`SimdInterpolate`] generates `VaryingsSimd`, whose private fields are readable in this module:
///
/// ```
/// use cpu_rasteriser::prelude::*;
/// use cpu_rasteriser::wide::f32x8;
///
/// #[derive(Interpolate, SimdInterpolate)]
/// struct Varyings {
///     colour: Vec4,
/// }
///
/// struct Brightness(f32);
///
/// struct BrightnessShader;
///
/// impl FragmentShaderSimd<Varyings> for BrightnessShader {
///     type Uniforms = Brightness;
///
///     fn shade_simd(
///         &self,
///         varyings: VaryingsSimd,
///         _: PixelSimd,
///         uniforms: &Brightness,
///     ) -> MaskedColourSimd {
///         let [r, g, b, a] = varyings.colour;
///         let brightness = f32x8::splat(uniforms.0);
///
///         ColourSimd { r: r * brightness, g: g * brightness, b: b * brightness, a }.into()
///     }
/// }
/// #
/// # #[derive(Clone)]
/// # struct Vertex {
/// #     position: Vec3,
/// #     colour: Vec4,
/// # }
/// #
/// # struct PassThrough;
/// #
/// # impl VertexShader for PassThrough {
/// #     type Vertex = Vertex;
/// #     type Uniforms = ();
/// #     type Varyings = Varyings;
/// #
/// #     fn shade(&self, vertex: Vertex, _: &()) -> (Vec4, Varyings) {
/// #         (vertex.position.to_point4(), Varyings { colour: vertex.colour })
/// #     }
/// # }
///
/// # fn main() -> Result<(), Box<dyn std::error::Error>> {
/// let white = Vec4::new(1.0, 1.0, 1.0, 1.0);
/// // One triangle that covers the whole viewport.
/// let vertices = [
///     Vertex { position: Vec3::new(-1.0, -1.0, 0.0), colour: white },
///     Vertex { position: Vec3::new(3.0, -1.0, 0.0), colour: white },
///     Vertex { position: Vec3::new(-1.0, 3.0, 0.0), colour: white },
/// ];
///
/// let mut renderer = Renderer::new()?;
/// let extent = Extent::new(16, 4);
/// let mut target = RenderTarget::new(extent);
/// let pipeline = SimdPipeline::new(PassThrough, BrightnessShader);
///
/// let mut pass = renderer.begin_render_pass(
///     &mut target,
///     RenderPassDescriptor {
///         viewport: Viewport::full(&extent),
///         colour_load_op: LoadOp::Clear(Colour::BLACK),
///         depth_load_op: None,
///     },
/// );
/// pass.draw_simd(
///     &pipeline,
///     DrawCall::new(&vertices, &[0, 1, 2], PrimitiveMode::TRIANGLES, Brightness(0.5)),
///     (),
/// );
/// pass.finish();
///
/// assert!(target.pixels().iter().all(|pixel| (pixel.r - 0.5).abs() <= f32::EPSILON));
/// # Ok(())
/// # }
/// ```
///
/// # Known issues
///
/// - With [`BlendState`], a [`SimdPipeline`] leaves different alpha in the target from a
///   [`Pipeline`] with an equivalent scalar shader
///   ([#18](https://github.com/costott/cpu_rasteriser/issues/18)).
/// - A panic in [`shade_simd`](Self::shade_simd) doesn't reach the caller: [`RenderPass::finish`]
///   returns normally, and the region of the target around the pixels it was shading keeps its
///   previous contents, including what other draws in the pass drew there
///   ([#58](https://github.com/costott/cpu_rasteriser/issues/58)).
pub trait FragmentShaderSimd<V>
where
    V: SimdInterpolate,
{
    /// The data shared by every fragment of a draw, passed to [`DrawCall::new`].
    type Uniforms: Send + Sync + 'static;

    /// Returns the colours of the eight fragments at `pixels` whose interpolated varyings are
    /// `varyings`, one lane per fragment, and which of them are drawn.
    ///
    /// A [`ColourSimd`] converts into a result that draws all eight, and
    /// [`masked`](ColourSimd::masked) drops some of them, to cut holes in a surface, or to
    /// cross-fade two meshes by giving each a share of the pixels.
    ///
    /// See the [trait documentation](FragmentShaderSimd#contract) for when it is called and which
    /// lanes are used.
    ///
    /// # Examples
    ///
    /// A shader that draws every other pixel, as on a chessboard:
    ///
    /// ```
    /// use cpu_rasteriser::prelude::*;
    /// use cpu_rasteriser::wide::f32x8;
    ///
    /// #[derive(Interpolate, SimdInterpolate)]
    /// struct Varyings {
    ///     unused: f32,
    /// }
    ///
    /// struct Chessboard;
    ///
    /// impl FragmentShaderSimd<Varyings> for Chessboard {
    ///     type Uniforms = ();
    ///
    ///     fn shade_simd(&self, _: VaryingsSimd, pixels: PixelSimd, _: &()) -> MaskedColourSimd {
    ///         let parity =
    ///             std::array::from_fn(|lane| ((pixels.x + lane as i32 + pixels.y) % 2) as f32);
    ///         let even = f32x8::new(parity).simd_eq(f32x8::ZERO);
    ///
    ///         ColourSimd::splat(Colour::WHITE).masked(even)
    ///     }
    /// }
    /// #
    /// # struct PassThrough;
    /// #
    /// # impl VertexShader for PassThrough {
    /// #     type Vertex = Vec3;
    /// #     type Uniforms = ();
    /// #     type Varyings = Varyings;
    /// #
    /// #     fn shade(&self, position: Vec3, _: &()) -> (Vec4, Varyings) {
    /// #         (position.to_point4(), Varyings { unused: 0.0 })
    /// #     }
    /// # }
    ///
    /// # fn main() -> Result<(), Box<dyn std::error::Error>> {
    /// // One triangle that covers the whole viewport.
    /// let vertices = [
    ///     Vec3::new(-1.0, -1.0, 0.0),
    ///     Vec3::new(3.0, -1.0, 0.0),
    ///     Vec3::new(-1.0, 3.0, 0.0),
    /// ];
    ///
    /// let mut renderer = Renderer::new()?;
    /// let extent = Extent::new(16, 4);
    /// let mut target = RenderTarget::new(extent);
    /// let pipeline = SimdPipeline::new(PassThrough, Chessboard);
    ///
    /// let mut pass = renderer.begin_render_pass(
    ///     &mut target,
    ///     RenderPassDescriptor {
    ///         viewport: Viewport::full(&extent),
    ///         colour_load_op: LoadOp::Clear(Colour::BLACK),
    ///         depth_load_op: None,
    ///     },
    /// );
    /// pass.draw_simd(
    ///     &pipeline,
    ///     DrawCall::new(&vertices, &[0, 1, 2], PrimitiveMode::TRIANGLES, ()),
    ///     (),
    /// );
    /// pass.finish();
    ///
    /// assert_eq!(target.pixels()[0], Colour::WHITE);
    /// assert_eq!(target.pixels()[1], Colour::BLACK);
    /// # Ok(())
    /// # }
    /// ```
    fn shade_simd(
        &self,
        varyings: V::Simd,
        pixels: PixelSimd,
        uniforms: &Self::Uniforms,
    ) -> MaskedColourSimd;
}

/// Eight horizontally adjacent pixels of one row of the render target, as
/// [`FragmentShaderSimd::shade_simd`] receives them: lane `i` is the pixel at column `x + i`.
///
/// Columns and rows are counted as for [`Pixel`].
///
/// # Examples
///
/// The columns of all eight lanes, for arithmetic on them:
///
/// ```
/// use cpu_rasteriser::prelude::*;
/// use cpu_rasteriser::wide::f32x8;
///
/// let pixels = PixelSimd::new(16, 3);
/// let columns = f32x8::new(std::array::from_fn(|lane| (pixels.x + lane as i32) as f32));
///
/// assert_eq!(columns.to_array()[7], 23.0);
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub struct PixelSimd {
    /// The column of lane 0.
    pub x: i32,
    /// The row of all eight lanes.
    pub y: i32,
}

impl PixelSimd {
    /// The eight pixels of row `y` from column `x`.
    #[inline(always)]
    pub const fn new(x: i32, y: i32) -> Self {
        Self { x, y }
    }
}

/// What [`FragmentShaderSimd::shade_simd`] returns: the colours of eight fragments, and which of
/// them are drawn.
///
/// Make one from a [`ColourSimd`] with `into`, which draws all eight, or with
/// [`ColourSimd::masked`].
///
/// # Examples
///
/// ```
/// use cpu_rasteriser::prelude::*;
/// use cpu_rasteriser::wide::f32x8;
///
/// let white = ColourSimd::splat(Colour::WHITE);
///
/// assert_eq!(MaskedColourSimd::from(white).mask().to_bitmask(), 0b1111_1111);
/// assert_eq!(white.masked(f32x8::ZERO).mask().to_bitmask(), 0);
/// ```
#[derive(Debug, Clone, Copy)]
pub struct MaskedColourSimd {
    colour: ColourSimd,
    mask: f32x8,
}

impl MaskedColourSimd {
    /// The colour of each lane, those that are dropped included.
    #[inline(always)]
    pub fn colour(&self) -> ColourSimd {
        self.colour
    }

    /// The lanes that are drawn: all the bits of a lane are set where it is, and none where it is
    /// dropped.
    #[inline(always)]
    pub fn mask(&self) -> f32x8 {
        self.mask
    }
}

impl From<ColourSimd> for MaskedColourSimd {
    /// Draws all eight lanes.
    #[inline(always)]
    fn from(colour: ColourSimd) -> Self {
        colour.masked(f32x8::splat(f32::from_bits(u32::MAX)))
    }
}

/// Dropping lanes in a fragment shader.
impl ColourSimd {
    /// These colours, drawn only in the lanes that `mask` sets. A fragment that is dropped leaves
    /// the colour and depth of its pixel as they were, so that something else can still be drawn
    /// there.
    ///
    /// Each lane of `mask` has all its bits set, to draw it, or none, to drop it, as the
    /// comparisons of [`f32x8`](crate::wide::f32x8) return them. Values such as an alpha of `1.0`
    /// are not a mask: compare them first.
    ///
    /// # Panics
    ///
    /// In builds with debug assertions, if a lane of `mask` has only some of its bits set.
    ///
    /// # Examples
    ///
    /// ```
    /// use cpu_rasteriser::prelude::*;
    /// use cpu_rasteriser::wide::f32x8;
    ///
    /// let alpha = f32x8::new([0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0]);
    /// let colour = ColourSimd { a: alpha, ..ColourSimd::splat(Colour::WHITE) };
    ///
    /// // Cut out what is transparent.
    /// let shaded = colour.masked(colour.a.simd_gt(f32x8::splat(0.5)));
    ///
    /// assert_eq!(shaded.mask().to_bitmask(), 0b1010_1010);
    /// ```
    #[inline(always)]
    pub fn masked(self, mask: f32x8) -> MaskedColourSimd {
        debug_assert!(
            mask.to_array()
                .iter()
                .all(|lane| matches!(lane.to_bits(), 0 | u32::MAX)),
            "a lane of a mask has all its bits set or none, as a comparison returns it: {mask:?}"
        );

        MaskedColourSimd { colour: self, mask }
    }
}

#[cfg(all(test, debug_assertions))]
mod tests {
    use super::*;

    #[test]
    #[should_panic(expected = "all its bits set or none")]
    fn values_that_are_not_a_mask_are_rejected() {
        let _ = ColourSimd::splat(Colour::WHITE).masked(f32x8::splat(1.0));
    }
}
