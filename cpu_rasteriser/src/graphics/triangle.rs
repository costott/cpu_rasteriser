use std::ops::Range;

use wide::f32x8;

use crate::graphics::fragment::{Fragment, FragmentSimd};
use crate::graphics::vertex::{ClipVertex, RasterVertex};
use crate::prelude::*;

/// A triangle in screen space, ready to rasterise: the output of vertex processing, clipping,
/// and culling.
///
/// Its vertices are [`RasterVertex`] values. The rasterisation methods fill the pixels whose
/// centres the triangle covers, and give each one varyings interpolated as [`Interpolate`]
/// describes. The order of the vertices doesn't matter.
#[derive(Debug, Clone, PartialEq)]
pub struct Triangle2D<V>
where
    V: Interpolate,
{
    /// The first vertex.
    pub a: RasterVertex<V>,
    /// The second vertex.
    pub b: RasterVertex<V>,
    /// The third vertex.
    pub c: RasterVertex<V>,
}
impl<V: Interpolate> Triangle2D<V> {
    /// Returns the minimum and maximum corners of the axis-aligned box around the vertices'
    /// screen positions, in pixels.
    pub fn bounding_box(&self) -> (Vec2, Vec2) {
        let min_x = self
            .a
            .position
            .x
            .min(self.b.position.x)
            .min(self.c.position.x);
        let max_x = self
            .a
            .position
            .x
            .max(self.b.position.x)
            .max(self.c.position.x);
        let min_y = self
            .a
            .position
            .y
            .min(self.b.position.y)
            .min(self.c.position.y);
        let max_y = self
            .a
            .position
            .y
            .max(self.b.position.y)
            .max(self.c.position.y);
        (Vec2::new(min_x, min_y), Vec2::new(max_x, max_y))
    }

    /// Returns whether the triangle's bounding box, widened to whole pixels, overlaps `rect`.
    ///
    /// The test is conservative: it can return `true` for a triangle that covers no pixel of
    /// `rect`, but never `false` for one that does. It treats `rect.max_x` and `rect.max_y` as
    /// inclusive.
    pub fn intersects_rect(&self, rect: crate::renderer::Rect) -> bool {
        let (min, max) = self.bounding_box();

        let triangle_min_x = min.x.floor() as i32;
        let triangle_max_x = max.x.ceil() as i32;
        let triangle_min_y = min.y.floor() as i32;
        let triangle_max_y = max.y.ceil() as i32;

        !(triangle_max_x < rect.min_x
            || triangle_min_x > rect.max_x
            || triangle_max_y < rect.min_y
            || triangle_min_y > rect.max_y)
    }

    // pub fn wireframe(&self, renderer: &mut Renderer) {
    //     draw_line(renderer, self.a, self.b);
    //     draw_line(renderer, self.b, self.c);
    //     draw_line(renderer, self.c, self.a);
    // }

    /// Rasterises the part of the triangle inside `bounds`, calling `callback` with one fragment
    /// per covered pixel.
    ///
    /// A pixel is covered when its centre lies inside the triangle, with half-open ranges on each
    /// row and column so that pixels on an edge shared by two triangles are drawn by exactly one.
    /// Rows are visited top to bottom and pixels left to right. Each fragment carries the pixel's
    /// column and row in screen space (not relative to `bounds`), its interpolated depth, and its
    /// perspective-correct varyings. A triangle with zero height produces no fragments.
    ///
    /// The depth and varyings of a covered pixel are weighted means of the vertices' depths and of
    /// their varyings before the division by `w`, so they stay between those however thin the
    /// triangle is, up to rounding. The exception is a pixel whose `1/w` is below
    /// [`f32::EPSILON`], whose varyings are zero.
    ///
    /// `bounds` is inclusive of `min_x` and `min_y` and exclusive of `max_x` and `max_y`.
    ///
    /// # Panics
    ///
    /// Panics if the `y` position of a vertex is NaN.
    pub fn rasterise_segment<F>(&self, bounds: crate::renderer::Rect, mut callback: F)
    where
        F: FnMut(Fragment<V>),
    {
        self.for_each_span(bounds, |span| {
            let mut attributes = span.start;

            for x in span.columns {
                let perspective = if attributes.inv_w.abs() < f32::EPSILON {
                    0.0
                } else {
                    1.0 / attributes.inv_w
                };

                callback(Fragment::new(
                    (x, span.y).into(),
                    attributes.depth,
                    attributes.varyings.scale(perspective),
                ));

                attributes = attributes.add_scaled(&span.step, 1.0);
            }
        });
    }

    /// Calls `callback` with the covered pixels of each row inside `bounds`, from top to bottom,
    /// leaving out rows without any.
    ///
    /// Both rasterisers fill these spans, so that they cover the same pixels.
    #[inline(always)]
    fn for_each_span<F>(&self, bounds: crate::renderer::Rect, mut callback: F)
    where
        F: FnMut(Span<V>),
    {
        let mut vertices = [&self.a, &self.b, &self.c];

        vertices.sort_by(|a, b| a.position.y.partial_cmp(&b.position.y).unwrap());

        let [v0, v1, v2] = vertices;

        if (v0.position.y - v2.position.y).abs() < f32::EPSILON {
            return;
        }

        let y_start = ((v0.position.y - 0.5).ceil() as i32).max(bounds.min_y);
        let y_end = ((v2.position.y - 0.5).ceil() as i32).min(bounds.max_y);

        if y_start >= y_end {
            return;
        }

        let gradients = Gradients::new(v0, v1, v2);

        let mut edge_long = EdgeLine::new(v0.position, v2.position, y_start as f32 + 0.5);

        let mut using_second_half = y_start as f32 + 0.5 > v1.position.y;

        let mut edge_short = if using_second_half {
            EdgeLine::new(v1.position, v2.position, y_start as f32 + 0.5)
        } else {
            EdgeLine::new(v0.position, v1.position, y_start as f32 + 0.5)
        };

        for y in y_start..y_end {
            let centre_y = y as f32 + 0.5;

            if !using_second_half && centre_y > v1.position.y {
                using_second_half = true;
                edge_short = EdgeLine::new(v1.position, v2.position, centre_y);
            }

            let (long_x, short_x) = (edge_long.x, edge_short.x);

            edge_long.step();
            edge_short.step();

            let (left_x, right_x) = if long_x < short_x {
                (long_x, short_x)
            } else {
                (short_x, long_x)
            };

            let x_start = ((left_x - 0.5).ceil() as i32).max(bounds.min_x);
            let x_end = ((right_x - 0.5).ceil() as i32).min(bounds.max_x);

            if x_start >= x_end {
                continue;
            }

            let (start, step) = gradients.span(centre_y, long_x, short_x, x_start as f32 + 0.5);

            callback(Span {
                y,
                columns: x_start..x_end,
                start,
                step,
            });
        }
    }
}

impl<V> Triangle2D<V>
where
    V: Interpolate + SimdInterpolate,
{
    /// Rasterises the part of the triangle inside `bounds` eight pixels at a time, calling
    /// `simd_callback` with one group of fragments per call.
    ///
    /// Coverage and the visiting order are those of [`rasterise_segment`](Self::rasterise_segment).
    /// Each covered run of pixels in a row is split into groups of eight from its first pixel, so
    /// groups aren't aligned to multiples of eight. A group carries the screen-space column and row
    /// of its first pixel, the depths and perspective-correct varyings of all eight lanes, and a
    /// mask whose lanes are all ones for covered pixels and zero for the rest. Only the last group
    /// of a run can be partial. See [`FragmentShaderSimd`] for the mapping of lanes to pixels and
    /// for masked lanes.
    ///
    /// The depth and varyings of a covered pixel are the weighted means that
    /// [`rasterise_segment`](Self::rasterise_segment) describes, without its exception for a small
    /// `1/w`. The perspective correction uses an approximate reciprocal, which gives the varyings
    /// a relative error of at most 1.5 × 2⁻¹².
    ///
    /// # Panics
    ///
    /// Panics if the `y` position of a vertex is NaN.
    ///
    /// # Known issues
    ///
    /// - The error of the approximate reciprocal makes the varyings differ from those
    ///   [`rasterise_segment`](Self::rasterise_segment) gives the same pixel by more than intended
    ///   ([#21](https://github.com/costott/cpu_rasteriser/issues/21)).
    pub fn rasterise_segment_simd<F>(&self, bounds: crate::renderer::Rect, mut simd_callback: F)
    where
        F: FnMut(FragmentSimd<V>),
    {
        let lanes = f32x8::new([0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0]);
        let step8 = f32x8::splat(8.0);

        self.for_each_span(bounds, |span| {
            let Span {
                y,
                columns,
                start,
                step,
            } = span;

            let depth_step8 = f32x8::splat(step.depth);
            let inv_w_step8 = f32x8::splat(step.inv_w);

            let mut depth8 = f32x8::splat(start.depth) + lanes * depth_step8;

            let mut inv_w8 = f32x8::splat(start.inv_w) + lanes * inv_w_step8;

            let mut varyings8 = V::simd_step(&start.varyings, &step.varyings, lanes);

            let mut x = columns.start;

            while x + 8 <= columns.end {
                let perspective8 = inv_w8.recip();
                let corrected_varyings8 = V::simd_perspective(varyings8, perspective8);

                simd_callback(FragmentSimd::new(
                    x,
                    y,
                    depth8,
                    corrected_varyings8,
                    f32x8::splat(f32::from_bits(u32::MAX)),
                ));

                depth8 += depth_step8 * step8;
                inv_w8 += inv_w_step8 * step8;

                varyings8 = V::simd_add_scaled(&varyings8, &step.varyings, step8);

                x += 8;
            }

            let remaining = (columns.end - x) as usize;

            if remaining != 0 {
                let perspective8 = inv_w8.recip();
                let corrected_varyings8 = V::simd_perspective(varyings8, perspective8);

                simd_callback(FragmentSimd::new(
                    x,
                    y,
                    depth8,
                    corrected_varyings8,
                    mask_for_lanes(remaining),
                ));
            }
        });
    }
}

/// Constructor for the unit tests and benchmarks.
#[cfg(any(test, feature = "internals"))]
impl<V: Interpolate> Triangle2D<V> {
    /// Creates a triangle from its three vertices.
    pub fn new(a: RasterVertex<V>, b: RasterVertex<V>, c: RasterVertex<V>) -> Self {
        Self { a, b, c }
    }
}

#[inline(always)]
fn mask_for_lanes(lanes: usize) -> f32x8 {
    debug_assert!(lanes <= 8);

    f32x8::new([
        if lanes > 0 {
            f32::from_bits(u32::MAX)
        } else {
            0.0
        },
        if lanes > 1 {
            f32::from_bits(u32::MAX)
        } else {
            0.0
        },
        if lanes > 2 {
            f32::from_bits(u32::MAX)
        } else {
            0.0
        },
        if lanes > 3 {
            f32::from_bits(u32::MAX)
        } else {
            0.0
        },
        if lanes > 4 {
            f32::from_bits(u32::MAX)
        } else {
            0.0
        },
        if lanes > 5 {
            f32::from_bits(u32::MAX)
        } else {
            0.0
        },
        if lanes > 6 {
            f32::from_bits(u32::MAX)
        } else {
            0.0
        },
        if lanes > 7 {
            f32::from_bits(u32::MAX)
        } else {
            0.0
        },
    ])
}

/// The covered pixels of one row, at least one, and the values to fill them with.
struct Span<V: Interpolate> {
    y: i32,
    columns: Range<i32>,

    /// The values at the centre of the first pixel.
    start: Attributes<V>,
    /// Their change from one pixel to the next.
    step: Attributes<V>,
}

/// How the depth, `1/w`, and varyings of a triangle change over the screen.
///
/// Each value is affine over the triangle. On a row it is its value on the long edge, from `top`
/// to the bottom vertex, plus a share of `across`, the change from the long edge to the middle
/// vertex, where the triangle is widest. The share is the row's width as a fraction of the widest
/// (`span`'s `reach`) times the fraction of the row crossed.
struct Gradients<V: Interpolate> {
    top: Attributes<V>,
    down: Attributes<V>,
    across: Attributes<V>,

    top_y: f32,
    middle_y: f32,

    long_rate: f32,
    upper_rate: f32,
    lower_rate: f32,
}
impl<V: Interpolate> Gradients<V> {
    /// Takes the vertices in order of their `y` positions, which must span a non-zero height.
    #[inline(always)]
    fn new(v0: &RasterVertex<V>, v1: &RasterVertex<V>, v2: &RasterVertex<V>) -> Self {
        let (y0, y1, y2) = (v0.position.y, v1.position.y, v2.position.y);
        let long_rate = edge_rate(y0, y2);

        let top = Attributes::of(v0);
        let down = Attributes::of(v2).difference(&top);
        let across = Attributes::of(v1).difference(&top.add_scaled(&down, (y1 - y0) * long_rate));

        Self {
            top,
            down,
            across,
            top_y: y0,
            middle_y: y1,
            long_rate,
            upper_rate: edge_rate(y0, y1),
            lower_rate: edge_rate(y1, y2),
        }
    }

    /// Returns the values at `x` on the row at `y`, and their change from one pixel to the next.
    ///
    /// The row meets the long edge at `long_x` and a short one at `short_x`. For `x` between them
    /// every value is a weighted mean of the vertices' values, up to rounding, however thin the
    /// triangle: no weight is divided by the triangle's area.
    #[inline(always)]
    fn span(&self, y: f32, long_x: f32, short_x: f32, x: f32) -> (Attributes<V>, Attributes<V>) {
        let reach = if y > self.middle_y {
            1.0 - (y - self.middle_y) * self.lower_rate
        } else {
            (y - self.top_y) * self.upper_rate
        };

        let width = short_x - long_x;

        let reach_step = if width.abs() < f32::EPSILON {
            0.0
        } else {
            reach / width
        };

        let start = self
            .top
            .add_scaled(&self.down, (y - self.top_y) * self.long_rate)
            .add_scaled(&self.across, (x - long_x) * reach_step);

        (start, self.across.scale(reach_step))
    }
}

/// The values the rasterisers interpolate over a triangle.
#[derive(Clone)]
struct Attributes<V: Interpolate> {
    depth: f32,
    inv_w: f32,
    varyings: V,
}
impl<V: Interpolate> Attributes<V> {
    fn of(vertex: &RasterVertex<V>) -> Self {
        Self {
            depth: vertex.depth,
            inv_w: vertex.inv_w,
            varyings: vertex.varyings.clone(),
        }
    }
}
impl<V: Interpolate> Interpolate for Attributes<V> {
    #[inline(always)]
    fn interpolate(&self, other: &Self, t: f32) -> Self {
        Self {
            depth: self.depth.interpolate(&other.depth, t),
            inv_w: self.inv_w.interpolate(&other.inv_w, t),
            varyings: self.varyings.interpolate(&other.varyings, t),
        }
    }

    #[inline(always)]
    fn difference(&self, other: &Self) -> Self {
        Self {
            depth: self.depth - other.depth,
            inv_w: self.inv_w - other.inv_w,
            varyings: self.varyings.difference(&other.varyings),
        }
    }

    #[inline(always)]
    fn scale(&self, factor: f32) -> Self {
        Self {
            depth: self.depth * factor,
            inv_w: self.inv_w * factor,
            varyings: self.varyings.scale(factor),
        }
    }

    #[inline(always)]
    fn add_scaled(&self, other: &Self, factor: f32) -> Self {
        Self {
            depth: self.depth + other.depth * factor,
            inv_w: self.inv_w + other.inv_w * factor,
            varyings: self.varyings.add_scaled(&other.varyings, factor),
        }
    }
}

/// Where a triangle's edge crosses a row of pixel centres, stepped from row to row.
struct EdgeLine {
    x: f32,
    x_step: f32,
}
impl EdgeLine {
    #[inline(always)]
    fn new(a: Vec2, b: Vec2, y_start: f32) -> Self {
        Self {
            x: a.x + (b.x - a.x) * edge_fraction(a.y, b.y, y_start),
            x_step: (b.x - a.x) * edge_rate(a.y, b.y),
        }
    }

    #[inline(always)]
    fn step(&mut self) {
        self.x += self.x_step;
    }
}

/// Returns how far down an edge from `y0` to `y1` the row at `y` is: 0 at `y0`, 1 at `y1`, and 0
/// for an edge without height.
#[inline(always)]
fn edge_fraction(y0: f32, y1: f32, y: f32) -> f32 {
    let height = y1 - y0;

    if height.abs() < f32::EPSILON {
        0.0
    } else {
        (y - y0) / height
    }
}

/// Returns the change in [`edge_fraction`] from one row to the next.
#[inline(always)]
fn edge_rate(y0: f32, y1: f32) -> f32 {
    let height = y1 - y0;

    if height.abs() < f32::EPSILON {
        0.0
    } else {
        1.0 / height
    }
}

/// A triangle in clip space: the vertex shader's output for a triangle, and the form clipping
/// returns its pieces in.
#[derive(Debug, Clone, PartialEq)]
pub struct TriangleClip<V>
where
    V: Interpolate,
{
    /// The first vertex.
    pub a: ClipVertex<V>,
    /// The second vertex.
    pub b: ClipVertex<V>,
    /// The third vertex.
    pub c: ClipVertex<V>,
}
impl<V: Interpolate> TriangleClip<V> {
    /// Creates a triangle from its three vertices.
    pub fn new(a: ClipVertex<V>, b: ClipVertex<V>, c: ClipVertex<V>) -> Self {
        Self { a, b, c }
    }
}

/// A triangle of three vertices of any type, before vertex shading.
///
/// The renderer assembles triangles from a draw's vertices and indices itself, so drawing doesn't
/// take this type. With [`ObjVertex`] vertices it can compute the triangle's face normal.
#[derive(Debug, Clone, PartialEq)]
pub struct Triangle3D<V: Clone> {
    /// The first vertex.
    pub a: V,
    /// The second vertex.
    pub b: V,
    /// The third vertex.
    pub c: V,
}
impl<V: Clone> Triangle3D<V> {
    /// Creates a triangle from its three vertices.
    ///
    /// See [`normal`](Triangle3D::normal) for an example.
    pub fn new(a: V, b: V, c: V) -> Self {
        Self { a, b, c }
    }
}
impl Triangle3D<ObjVertex> {
    /// Returns the unit normal of the triangle's face, from its vertex positions.
    ///
    /// The normal is `(b - a) × (c - a)`, normalised. With the crate's right-handed coordinates it
    /// points towards a viewer who sees `a`, `b`, and `c` counter-clockwise, the winding the
    /// renderer treats as front-facing (see [`VertexShader`]). A degenerate triangle, whose
    /// vertices are collinear, gives [`Vec3::ZERO`].
    ///
    /// # Examples
    ///
    /// Finding which way a triangle faces, for example to compute flat shading:
    ///
    /// ```
    /// use cpu_rasteriser::prelude::*;
    ///
    /// let triangle = Triangle3D::new(
    ///     ObjVertex::simple(Vec3::new(0.0, 0.0, 0.0), Colour::RED),
    ///     ObjVertex::simple(Vec3::new(2.0, 0.0, 0.0), Colour::RED),
    ///     ObjVertex::simple(Vec3::new(0.0, 2.0, 0.0), Colour::RED),
    /// );
    ///
    /// assert_eq!(triangle.normal(), Vec3::new(0.0, 0.0, 1.0));
    /// ```
    pub fn normal(&self) -> Vec3 {
        let ab = self.b.position - self.a.position;
        let ac = self.c.position - self.a.position;

        ab.cross(ac).normalise()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[derive(Debug, PartialEq, Interpolate)]
    struct TestVaryings {
        colour: Vec3,
    }

    impl SimdInterpolate for TestVaryings {
        type Simd = TestVaryingsSimd;

        fn simd_step(value: &Self, step: &Self, lanes: f32x8) -> Self::Simd {
            TestVaryingsSimd {
                colour: [
                    f32x8::splat(value.colour.x) + f32x8::splat(step.colour.x) * lanes,
                    f32x8::splat(value.colour.y) + f32x8::splat(step.colour.y) * lanes,
                    f32x8::splat(value.colour.z) + f32x8::splat(step.colour.z) * lanes,
                ],
            }
        }

        fn simd_add_scaled(value: &Self::Simd, step: &Self, scale: f32x8) -> Self::Simd {
            TestVaryingsSimd {
                colour: [
                    value.colour[0] + f32x8::splat(step.colour.x) * scale,
                    value.colour[1] + f32x8::splat(step.colour.y) * scale,
                    value.colour[2] + f32x8::splat(step.colour.z) * scale,
                ],
            }
        }

        fn simd_perspective(value: Self::Simd, perspective: f32x8) -> Self::Simd {
            TestVaryingsSimd {
                colour: [
                    value.colour[0] * perspective,
                    value.colour[1] * perspective,
                    value.colour[2] * perspective,
                ],
            }
        }

        fn simd_extract_all(value: &Self::Simd) -> [Self; 8] {
            let r = value.colour[0].to_array();
            let g = value.colour[1].to_array();
            let b = value.colour[2].to_array();

            [
                Self {
                    colour: Vec3::new(r[0], g[0], b[0]),
                },
                Self {
                    colour: Vec3::new(r[1], g[1], b[1]),
                },
                Self {
                    colour: Vec3::new(r[2], g[2], b[2]),
                },
                Self {
                    colour: Vec3::new(r[3], g[3], b[3]),
                },
                Self {
                    colour: Vec3::new(r[4], g[4], b[4]),
                },
                Self {
                    colour: Vec3::new(r[5], g[5], b[5]),
                },
                Self {
                    colour: Vec3::new(r[6], g[6], b[6]),
                },
                Self {
                    colour: Vec3::new(r[7], g[7], b[7]),
                },
            ]
        }
    }

    #[derive(Debug, Clone, Copy)]
    struct TestVaryingsSimd {
        colour: [f32x8; 3],
    }

    fn vertex(x: f32, y: f32, colour: Vec3) -> RasterVertex<TestVaryings> {
        RasterVertex {
            position: Vec2::new(x, y),
            depth: 0.5,
            inv_w: 1.0,
            varyings: TestVaryings { colour },
        }
    }

    fn bounds() -> crate::renderer::Rect {
        crate::renderer::Rect {
            min_x: 0,
            min_y: 0,
            max_x: 4,
            max_y: 4,
        }
    }

    const TARGET: crate::renderer::Rect = crate::renderer::Rect {
        min_x: 0,
        min_y: 0,
        max_x: 256,
        max_y: 256,
    };

    /// A tile that starts below the middle vertex of some of the triangles below, and cuts the left
    /// of their spans.
    const TILE: crate::renderer::Rect = crate::renderer::Rect {
        min_x: 128,
        min_y: 128,
        max_x: 192,
        max_y: 192,
    };

    type Corners = [(f32, f32); 3];

    /// The middle vertex on either side of the long edge, a flat top, a flat bottom, and a triangle
    /// cut by `TARGET` on every side.
    const BROAD: [Corners; 5] = [
        [(200.3, 10.2), (20.7, 90.4), (180.1, 240.8)],
        [(20.3, 10.2), (230.7, 150.4), (60.1, 240.8)],
        [(10.2, 20.3), (240.6, 20.3), (130.1, 230.7)],
        [(130.1, 20.3), (10.2, 230.7), (240.6, 230.7)],
        [(-900.0, -40.0), (1100.0, 90.0), (100.0, 1300.0)],
    ];

    /// Triangles thinner than a pixel, and one seen almost edge on.
    const SLIVERS: [Corners; 4] = [
        [(10.501, 3.5), (210.5, 203.5), (110.4999, 103.5)],
        [(3.5, 7.4999), (253.5, 7.4998), (120.5, 7.5001)],
        [(40.0, 5.0), (40.6, 5.0), (40.2, 250.0)],
        [(2.0, 100.2), (254.0, 100.9), (130.0, 101.6)],
    ];

    /// Returns a triangle whose vertices each have their own depth and colour. `1/w` falls by a
    /// factor of 1000 from the first to the last.
    fn varied_triangle(corners: Corners) -> Triangle2D<TestVaryings> {
        let corner = |i: usize, depth, inv_w, colour: Vec3| RasterVertex {
            position: Vec2::new(corners[i].0, corners[i].1),
            depth,
            inv_w,
            varyings: TestVaryings { colour }.scale(inv_w),
        };
        Triangle2D::new(
            corner(0, 0.1, 1.0, Vec3::new(1.0, 0.2, 0.5)),
            corner(1, 0.9, 0.03, Vec3::new(0.2, 1.0, 0.5)),
            corner(2, 0.4, 0.001, Vec3::new(0.6, 0.6, 0.5)),
        )
    }

    #[derive(Debug)]
    struct Pixel {
        position: (i32, i32),
        depth: f32,
        colour: Vec3,
    }

    fn scalar_pixels(
        triangle: &Triangle2D<TestVaryings>,
        bounds: crate::renderer::Rect,
    ) -> Vec<Pixel> {
        let mut pixels = Vec::new();
        triangle.rasterise_segment(bounds, |fragment| {
            pixels.push(Pixel {
                position: (fragment.position.x as i32, fragment.position.y as i32),
                depth: fragment.depth,
                colour: fragment.varyings.colour,
            });
        });
        pixels
    }

    fn simd_pixels(
        triangle: &Triangle2D<TestVaryings>,
        bounds: crate::renderer::Rect,
    ) -> Vec<Pixel> {
        let mut pixels = Vec::new();
        triangle.rasterise_segment_simd(bounds, |fragment| {
            let depth = fragment.depth.to_array();
            let varyings = TestVaryings::simd_extract_all(&fragment.varyings);
            for lane in 0..8 {
                if fragment.mask.to_bitmask() & (1 << lane) != 0 {
                    pixels.push(Pixel {
                        position: (fragment.x_start + lane as i32, fragment.y),
                        depth: depth[lane],
                        colour: varyings[lane].colour,
                    });
                }
            }
        });
        pixels
    }

    /// Returns the weights of the three vertices at a pixel's centre, from the areas of the
    /// triangles that the centre makes with the edges. All are positive inside the triangle.
    fn weights_at(triangle: &Triangle2D<TestVaryings>, (x, y): (i32, i32)) -> [f64; 3] {
        let centre = (f64::from(x) + 0.5, f64::from(y) + 0.5);
        let [a, b, c] = [&triangle.a, &triangle.b, &triangle.c]
            .map(|vertex| (f64::from(vertex.position.x), f64::from(vertex.position.y)));
        let area = |a: (f64, f64), b: (f64, f64), c: (f64, f64)| {
            (b.0 - a.0) * (c.1 - a.1) - (b.1 - a.1) * (c.0 - a.0)
        };

        [area(centre, b, c), area(a, centre, c), area(a, b, centre)]
            .map(|part| part / area(a, b, c))
    }

    /// Returns the depth and perspective-correct colour of the triangle at a pixel's centre.
    fn values_at(triangle: &Triangle2D<TestVaryings>, position: (i32, i32)) -> (f32, Vec3) {
        let vertices = [&triangle.a, &triangle.b, &triangle.c];
        let weights = weights_at(triangle, position);
        let mean = |value: fn(&RasterVertex<TestVaryings>) -> f32| -> f64 {
            vertices
                .into_iter()
                .zip(weights)
                .map(|(vertex, weight)| weight * f64::from(value(vertex)))
                .sum()
        };

        let w = 1.0 / mean(|vertex| vertex.inv_w);
        let colour = Vec3::new(
            (mean(|vertex| vertex.varyings.colour.x) * w) as f32,
            (mean(|vertex| vertex.varyings.colour.y) * w) as f32,
            (mean(|vertex| vertex.varyings.colour.z) * w) as f32,
        );
        (mean(|vertex| vertex.depth) as f32, colour)
    }

    fn positions(pixels: &[Pixel]) -> Vec<(i32, i32)> {
        pixels.iter().map(|pixel| pixel.position).collect()
    }

    /// Provisional: above the rounding of both paths, and the error of the approximate reciprocal
    /// in the SIMD one, at most 1.5 × 2⁻¹² of a colour of at most 1.
    const TOLERANCE: f32 = 1e-3;

    #[test]
    fn bounding_box_returns_expected_values() {
        let triangle = Triangle2D::new(
            vertex(1.0, 2.0, Vec3::ZERO),
            vertex(4.0, 0.0, Vec3::ZERO),
            vertex(2.0, 3.0, Vec3::ZERO),
        );

        let (min, max) = triangle.bounding_box();

        assert_eq!(min, Vec2::new(1.0, 0.0));
        assert_eq!(max, Vec2::new(4.0, 3.0));
    }

    #[test]
    fn intersects_rect_returns_true_when_overlapping() {
        let triangle = Triangle2D::new(
            vertex(1.0, 1.0, Vec3::ZERO),
            vertex(3.0, 1.0, Vec3::ZERO),
            vertex(2.0, 3.0, Vec3::ZERO),
        );

        let rect = crate::renderer::Rect {
            min_x: 2,
            min_y: 2,
            max_x: 4,
            max_y: 4,
        };

        assert!(triangle.intersects_rect(rect));
    }

    #[test]
    fn intersects_rect_returns_false_when_disjoint() {
        let triangle = Triangle2D::new(
            vertex(0.0, 0.0, Vec3::ZERO),
            vertex(1.0, 0.0, Vec3::ZERO),
            vertex(0.0, 1.0, Vec3::ZERO),
        );

        let rect = crate::renderer::Rect {
            min_x: 5,
            min_y: 5,
            max_x: 6,
            max_y: 6,
        };

        assert!(!triangle.intersects_rect(rect));
    }

    #[test]
    fn rasterise_respects_bounds() {
        let triangle = Triangle2D::new(
            vertex(0.0, 0.0, Vec3::ZERO),
            vertex(4.0, 0.0, Vec3::ZERO),
            vertex(0.0, 4.0, Vec3::ZERO),
        );

        let rect = crate::renderer::Rect {
            min_x: 1,
            min_y: 1,
            max_x: 2,
            max_y: 2,
        };

        triangle.rasterise_segment(rect, |fragment| {
            assert!(fragment.position.x >= 1.0);
            assert!(fragment.position.x < 2.0);
            assert!(fragment.position.y >= 1.0);
            assert!(fragment.position.y < 2.0);
        });
    }

    #[test]
    fn rasterise_zero_height_triangle_emits_no_fragments() {
        let triangle = Triangle2D::new(
            vertex(0.0, 1.0, Vec3::ZERO),
            vertex(2.0, 1.0, Vec3::ZERO),
            vertex(4.0, 1.0, Vec3::ZERO),
        );

        let mut fragments = Vec::new();

        triangle.rasterise_segment(bounds(), |fragment| {
            fragments.push(fragment);
        });

        assert!(fragments.is_empty());
    }

    #[test]
    fn rasterise_simd_matches_scalar() {
        let triangle = Triangle2D::new(
            vertex(0.5, 0.5, Vec3::new(1.0, 0.0, 0.0)),
            vertex(3.5, 0.5, Vec3::new(0.0, 1.0, 0.0)),
            vertex(0.5, 3.5, Vec3::new(1.0, 0.0, 0.0)),
        );

        let bounds = crate::renderer::Rect {
            min_x: 0,
            min_y: 0,
            max_x: 4,
            max_y: 4,
        };

        let mut scalar_fragments = Vec::new();

        triangle.rasterise_segment(bounds, |fragment| {
            scalar_fragments.push(fragment);
        });

        let mut simd_fragments = Vec::new();

        triangle.rasterise_segment_simd(bounds, |fragment_simd| {
            let depth = fragment_simd.depth.to_array();
            let r = fragment_simd.varyings.colour[0].to_array();
            let g = fragment_simd.varyings.colour[1].to_array();
            let b = fragment_simd.varyings.colour[2].to_array();

            let mask_bits = fragment_simd.mask.to_bitmask();

            for lane in 0..8 {
                if mask_bits & (1 << lane) == 0 {
                    continue;
                }

                simd_fragments.push((
                    fragment_simd.x_start + lane as i32,
                    fragment_simd.y,
                    depth[lane],
                    r[lane],
                    g[lane],
                    b[lane],
                ));
            }
        });

        assert_eq!(scalar_fragments.len(), simd_fragments.len(),);

        for (scalar, simd) in scalar_fragments.iter().zip(&simd_fragments) {
            assert_eq!(scalar.position.x as i32, simd.0,);

            assert_eq!(scalar.position.y as i32, simd.1,);

            assert!((scalar.depth - simd.2).abs() < 1e-5);

            assert!((scalar.varyings.colour.x - simd.3).abs() < 1e-5);

            assert!((scalar.varyings.colour.y - simd.4).abs() < 1e-5);

            assert!((scalar.varyings.colour.z - simd.5).abs() < 1e-5);
        }
    }

    #[test]
    fn rasterise_uses_pixel_centres_for_coverage() {
        for corners in BROAD {
            let triangle = varied_triangle(corners);
            for bounds in [TARGET, TILE] {
                let inside: Vec<_> = (bounds.min_y..bounds.max_y)
                    .flat_map(|y| (bounds.min_x..bounds.max_x).map(move |x| (x, y)))
                    .filter(|&position| {
                        weights_at(&triangle, position)
                            .iter()
                            .all(|&weight| weight > 0.0)
                    })
                    .collect();

                assert!(!inside.is_empty());
                assert_eq!(positions(&scalar_pixels(&triangle, bounds)), inside);
                assert_eq!(positions(&simd_pixels(&triangle, bounds)), inside);
            }
        }
    }

    #[test]
    fn rasterise_draws_pixels_centred_on_a_shared_edge_once() {
        let diagonal = [(2.0, 2.0), (18.0, 18.0)];
        let vertical = [(10.5, 2.0), (10.5, 18.0)];
        let cases = [
            (
                diagonal,
                [(18.0, 2.0), (2.0, 18.0)],
                (2..18).map(|i| (i, i)).collect(),
            ),
            (
                vertical,
                [(2.0, 10.0), (19.0, 10.0)],
                (2..18).map(|y| (10, y)).collect::<Vec<_>>(),
            ),
        ];

        for ([a, b], sides, on_edge) in cases {
            for rasterise in [scalar_pixels, simd_pixels] {
                let drawn: Vec<_> = sides
                    .iter()
                    .flat_map(|&side| positions(&rasterise(&varied_triangle([a, b, side]), TARGET)))
                    .collect();

                for position in &on_edge {
                    let times = drawn.iter().filter(|&drawn| drawn == position).count();
                    assert_eq!(times, 1, "{position:?}");
                }
            }
        }
    }

    #[test]
    fn rasterise_leaves_out_pixels_centred_on_a_bottom_edge() {
        let triangle = varied_triangle([(10.0, 2.0), (2.0, 10.5), (18.0, 10.5)]);

        for pixels in [
            scalar_pixels(&triangle, TARGET),
            simd_pixels(&triangle, TARGET),
        ] {
            let last_row = pixels.iter().map(|pixel| pixel.position.1).max();
            assert_eq!(last_row, Some(9));
        }
    }

    /// Rounding can put the edge of a sliver on the other side of a pixel centre, so which pixels
    /// it covers isn't exact, but the two paths must agree.
    #[test]
    fn rasterise_simd_covers_the_same_pixels_of_slivers_as_the_scalar_path() {
        for corners in SLIVERS {
            let triangle = varied_triangle(corners);
            for bounds in [TARGET, TILE] {
                assert_eq!(
                    positions(&simd_pixels(&triangle, bounds)),
                    positions(&scalar_pixels(&triangle, bounds)),
                );
            }
        }
    }

    #[test]
    fn rasterise_gives_pixels_the_values_at_their_centres() {
        for corners in BROAD {
            let triangle = varied_triangle(corners);
            for bounds in [TARGET, TILE] {
                for pixels in [
                    scalar_pixels(&triangle, bounds),
                    simd_pixels(&triangle, bounds),
                ] {
                    assert!(!pixels.is_empty());
                    for pixel in pixels {
                        let (depth, colour) = values_at(&triangle, pixel.position);
                        let error = pixel.colour - colour;
                        assert!(
                            [pixel.depth - depth, error.x, error.y, error.z]
                                .iter()
                                .all(|error| error.abs() < TOLERANCE),
                            "{corners:?}: {pixel:?}, expected depth {depth}, colour {colour:?}",
                        );
                    }
                }
            }
        }
    }

    /// The rounding of a sliver's edges is large against its width, so its pixels have no exact
    /// values to compare with.
    #[test]
    fn rasterise_keeps_the_values_of_slivers_between_those_of_the_vertices() {
        let within =
            |value: f32, min: f32, max: f32| (min - TOLERANCE..=max + TOLERANCE).contains(&value);

        for corners in SLIVERS {
            let triangle = varied_triangle(corners);
            for pixels in [
                scalar_pixels(&triangle, TARGET),
                simd_pixels(&triangle, TARGET),
            ] {
                assert!(!pixels.is_empty());
                for pixel in pixels {
                    assert!(
                        within(pixel.depth, 0.1, 0.9)
                            && within(pixel.colour.x, 0.2, 1.0)
                            && within(pixel.colour.y, 0.2, 1.0)
                            && within(pixel.colour.z, 0.5, 0.5),
                        "{corners:?}: {pixel:?}",
                    );
                }
            }
        }
    }
}
