use std::f32::consts::PI;
use std::hint::black_box;

use cpu_rasteriser::prelude::*;
use criterion::Criterion;

use crate::fixtures::{Variant, bench_map, bench_zip, scalars};
use crate::maths::{components, maths_group};

/// Benchmarks `Angle`'s operators and computing methods.
pub(super) fn benchmark_angle(c: &mut Criterion) {
    let mut group = maths_group(c);

    let a = angles(0);
    let b = angles(1);
    let degrees: Vec<f32> = a.iter().map(|a| a.degrees()).collect();
    let factors = scalars();
    let limit = black_box(Angle::from_radians(PI / 2.0));

    bench_map(
        &mut group,
        "angle_from_degrees",
        Variant::Only,
        &degrees,
        Angle::from_degrees,
    );
    bench_map(&mut group, "angle_degrees", Variant::Only, &a, |a| {
        a.degrees()
    });
    bench_map(&mut group, "angle_sin", Variant::Only, &a, |a| a.sin());
    bench_map(&mut group, "angle_cos", Variant::Only, &a, |a| a.cos());
    bench_map(&mut group, "angle_tan", Variant::Only, &a, |a| a.tan());
    bench_map(&mut group, "angle_clamp", Variant::Only, &a, |a| {
        a.clamp(-limit, limit)
    });
    bench_zip(&mut group, "angle_add", Variant::Only, &a, &b, |a, b| a + b);
    bench_zip(&mut group, "angle_sub", Variant::Only, &a, &b, |a, b| a - b);
    bench_map(&mut group, "angle_neg", Variant::Only, &a, |a| -a);
    bench_zip(
        &mut group,
        "angle_mul_scalar",
        Variant::Only,
        &a,
        &factors,
        |a, s| a * s,
    );
    bench_zip(
        &mut group,
        "angle_div_scalar",
        Variant::Only,
        &a,
        &factors,
        |a, s| a / s,
    );
    bench_zip(
        &mut group,
        "angle_add_assign",
        Variant::Only,
        &a,
        &b,
        |mut a, b| {
            a += b;
            a
        },
    );
    bench_zip(
        &mut group,
        "angle_sub_assign",
        Variant::Only,
        &a,
        &b,
        |mut a, b| {
            a -= b;
            a
        },
    );

    group.finish();
}

/// Returns `BATCH` angles within half a turn either way; `stream` selects an independent set.
fn angles(stream: usize) -> Vec<Angle> {
    components::<1>(stream)
        .into_iter()
        .map(|[turn]| Angle::from_radians(turn * PI))
        .collect()
}
