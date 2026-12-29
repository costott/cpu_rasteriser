use crate::graphics::triangle::TriangleClip;
use crate::graphics::vertex::ClipVertex;
use crate::prelude::*;

const PLANES: [ClipPlane; 6] = [
    ClipPlane::Left,
    ClipPlane::Right,
    ClipPlane::Top,
    ClipPlane::Bottom,
    ClipPlane::Near,
    ClipPlane::Far,
];

/// Clips `triangle` to the view volume, and returns the pieces inside it.
///
/// A triangle wholly inside comes back unchanged, and one wholly outside a plane gives no pieces.
/// The rest go through the Sutherland-Hodgman algorithm.
pub fn clip_triangle<V: Interpolate>(
    triangle: TriangleClip<V>,
) -> impl Iterator<Item = TriangleClip<V>> {
    let [a, b, c] = [&triangle.a, &triangle.b, &triangle.c].map(outside_planes);

    let (whole, pieces) = if a | b | c == 0 {
        (Some(triangle), Vec::new())
    } else if a & b & c != 0 {
        (None, Vec::new())
    } else {
        (None, clip_against_planes(triangle))
    };

    whole.into_iter().chain(pieces)
}

/// Returns a mask with the bit of each plane of [`PLANES`] that `v` is outside of.
#[inline(always)]
fn outside_planes<V: Interpolate>(v: &ClipVertex<V>) -> u8 {
    PLANES.iter().enumerate().fold(0, |mask, (bit, &plane)| {
        mask | u8::from(!is_inside(v, plane)) << bit
    })
}

fn clip_against_planes<V: Interpolate>(triangle: TriangleClip<V>) -> Vec<TriangleClip<V>> {
    let mut triangles = vec![triangle];

    for plane in PLANES.iter() {
        triangles = triangles
            .into_iter()
            .flat_map(|triangle| clip_triangle_against_plane(triangle, *plane))
            .collect();
    }

    triangles
}

fn clip_triangle_against_plane<V: Interpolate>(
    triangle: TriangleClip<V>,
    plane: ClipPlane,
) -> Vec<TriangleClip<V>> {
    let vertices = [triangle.a, triangle.b, triangle.c];

    let mut output = Vec::new();

    for i in 0..3 {
        let current = vertices[i].clone();
        let next = vertices[(i + 1) % 3].clone();

        let current_inside = is_inside(&current, plane);
        let next_inside = is_inside(&next, plane);

        match (current_inside, next_inside) {
            // Inside -> Inside
            (true, true) => {
                output.push(next);
            }

            // Inside -> Outside
            (true, false) => {
                output.push(intersection(current, next, plane));
            }

            // Outside -> Inside
            (false, true) => {
                output.push(intersection(current, next.clone(), plane));
                output.push(next);
            }

            // Outside -> Outside
            (false, false) => {}
        }
    }

    triangulate(output)
}

fn intersection<V: Interpolate>(
    a: ClipVertex<V>,
    b: ClipVertex<V>,
    plane: ClipPlane,
) -> ClipVertex<V> {
    let da = signed_distance(&a, plane);
    let db = signed_distance(&b, plane);

    let t = da / (da - db);

    a.interpolate(&b, t)
}

#[inline(always)]
fn is_inside<V: Interpolate>(v: &ClipVertex<V>, plane: ClipPlane) -> bool {
    signed_distance(v, plane) >= 0.0
}

#[inline(always)]
fn signed_distance<V: Interpolate>(v: &ClipVertex<V>, plane: ClipPlane) -> f32 {
    match plane {
        ClipPlane::Left => v.position.x + v.position.w,
        ClipPlane::Right => -v.position.x + v.position.w,
        ClipPlane::Top => -v.position.y + v.position.w,
        ClipPlane::Bottom => v.position.y + v.position.w,
        ClipPlane::Near => v.position.z + v.position.w,
        ClipPlane::Far => -v.position.z + v.position.w,
    }
}

#[derive(Debug, Clone, Copy)]
enum ClipPlane {
    Left,
    Right,
    Top,
    Bottom,
    Near,
    Far,
}

/// Triangulates a polygon represented by a list of vertices into triangles.
/// Clip result for a triangle can have either 0, 3, or 4 vertices. If it has 4 vertices, it will be split into 2 triangles.
fn triangulate<V: Interpolate>(vertices: Vec<ClipVertex<V>>) -> Vec<TriangleClip<V>> {
    match vertices.len() {
        3 => vec![TriangleClip::new(
            vertices[0].clone(),
            vertices[1].clone(),
            vertices[2].clone(),
        )],

        4 => vec![
            TriangleClip::new(
                vertices[0].clone(),
                vertices[1].clone(),
                vertices[2].clone(),
            ),
            TriangleClip::new(
                vertices[0].clone(),
                vertices[2].clone(),
                vertices[3].clone(),
            ),
        ],

        _ => vec![],
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn triangle(corners: [(f32, f32); 3]) -> TriangleClip<f32> {
        let [a, b, c] = corners.map(|(x, y)| ClipVertex {
            position: Vec4::new(2.0 * x, 2.0 * y, 0.5, 2.0),
            varyings: x,
        });
        TriangleClip::new(a, b, c)
    }

    #[test]
    fn clip_triangle_returns_a_triangle_inside_the_volume_unchanged() {
        let inside = triangle([(-1.0, -1.0), (1.0, -1.0), (0.0, 1.0)]);

        let pieces: Vec<_> = clip_triangle(inside.clone()).collect();

        assert_eq!(pieces, [inside]);
    }

    #[test]
    fn clip_triangle_keeps_the_part_of_a_crossing_triangle_inside_the_volume() {
        let crossing = triangle([(0.0, -0.5), (2.0, 0.0), (0.0, 0.5)]);

        let pieces: Vec<_> = clip_triangle(crossing).collect();

        let mut area = 0.0;
        for piece in &pieces {
            let [a, b, c] = [&piece.a, &piece.b, &piece.c].map(|v| {
                let ndc = v.position * (1.0 / v.position.w);
                assert!(ndc.x <= 1.0 && (ndc.x - v.varyings).abs() < 1e-6);
                Vec2::new(ndc.x, ndc.y)
            });
            area += 0.5 * (b - a).cross(c - a);
        }
        // The tip beyond x = 1 is similar to the whole triangle, at half its size.
        assert!((area - 0.75).abs() < 1e-6);
    }

    #[test]
    fn clip_triangle_discards_a_triangle_that_passes_a_corner_of_the_volume() {
        let outside = triangle([(0.5, 2.0), (2.0, 0.5), (2.0, 2.0)]);

        assert_eq!(clip_triangle(outside).count(), 0);
    }
}
