use std::ops::{Add, AddAssign, Div, Mul, Neg, Sub, SubAssign};

/// An angle, such as a rotation or a field of view, made with
/// [`from_radians`](Angle::from_radians) or [`from_degrees`](Angle::from_degrees).
///
/// Values aren't wrapped to one turn.
///
/// The operators are `a + b`, `a - b`, `a += b`, `a -= b`, `-a`, `a * s`, and `a / s` with
/// `s: f32`.
///
/// # Examples
///
/// ```
/// use cpu_rasteriser::prelude::*;
///
/// let one = Angle::from_radians(1.0);
/// let half = Angle::from_radians(0.5);
///
/// assert_eq!(one + half, Angle::from_radians(1.5));
/// assert_eq!(one - half, half);
/// assert_eq!(-one, Angle::from_radians(-1.0));
/// assert_eq!(half * 4.0, Angle::from_radians(2.0));
/// assert_eq!(one / 2.0, half);
///
/// let mut angle = one;
/// angle += half;
/// angle -= one;
/// assert_eq!(angle, half);
///
/// let turn = Angle::from_degrees(360.0);
/// assert!(turn > Angle::ZERO);
/// assert!(turn + one > turn);
/// ```
#[derive(Debug, Clone, Copy, PartialEq, PartialOrd, Default)]
pub struct Angle {
    radians: f32,
}
impl Angle {
    /// The zero angle.
    ///
    /// # Examples
    ///
    /// ```
    /// use cpu_rasteriser::prelude::*;
    ///
    /// assert_eq!(Angle::ZERO.radians(), 0.0);
    /// ```
    pub const ZERO: Self = Self::from_radians(0.0);

    /// Creates an angle from a measure in radians.
    ///
    /// # Examples
    ///
    /// ```
    /// use std::f32::consts::PI;
    ///
    /// use cpu_rasteriser::prelude::*;
    ///
    /// assert_eq!(Angle::from_radians(PI), Angle::from_degrees(180.0));
    /// ```
    pub const fn from_radians(radians: f32) -> Self {
        Self { radians }
    }

    /// Creates an angle from a measure in degrees.
    ///
    /// # Examples
    ///
    /// ```
    /// use std::f32::consts::FRAC_PI_2;
    ///
    /// use cpu_rasteriser::prelude::*;
    ///
    /// assert_eq!(Angle::from_degrees(90.0), Angle::from_radians(FRAC_PI_2));
    /// ```
    pub const fn from_degrees(degrees: f32) -> Self {
        Self {
            radians: degrees.to_radians(),
        }
    }

    /// Returns the angle in radians.
    ///
    /// # Examples
    ///
    /// ```
    /// use std::f32::consts::PI;
    ///
    /// use cpu_rasteriser::prelude::*;
    ///
    /// assert_eq!(Angle::from_degrees(180.0).radians(), PI);
    /// ```
    pub const fn radians(self) -> f32 {
        self.radians
    }

    /// Returns the angle in degrees.
    ///
    /// # Examples
    ///
    /// ```
    /// use std::f32::consts::PI;
    ///
    /// use cpu_rasteriser::prelude::*;
    ///
    /// assert_eq!(Angle::from_radians(PI).degrees(), 180.0);
    /// ```
    pub const fn degrees(self) -> f32 {
        self.radians.to_degrees()
    }

    /// Returns the sine of the angle.
    ///
    /// # Examples
    ///
    /// ```
    /// use cpu_rasteriser::prelude::*;
    ///
    /// assert!((Angle::from_degrees(30.0).sin() - 0.5).abs() < 1e-6);
    /// ```
    pub fn sin(self) -> f32 {
        self.radians.sin()
    }

    /// Returns the cosine of the angle.
    ///
    /// # Examples
    ///
    /// ```
    /// use cpu_rasteriser::prelude::*;
    ///
    /// assert!((Angle::from_degrees(60.0).cos() - 0.5).abs() < 1e-6);
    /// ```
    pub fn cos(self) -> f32 {
        self.radians.cos()
    }

    /// Returns the tangent of the angle.
    ///
    /// # Examples
    ///
    /// ```
    /// use cpu_rasteriser::prelude::*;
    ///
    /// assert!((Angle::from_degrees(45.0).tan() - 1.0).abs() < 1e-6);
    /// ```
    pub fn tan(self) -> f32 {
        self.radians.tan()
    }

    /// Returns the angle limited to the range from `min` to `max`.
    ///
    /// # Panics
    ///
    /// Panics if `min` is greater than `max`, or if either is NaN.
    ///
    /// # Examples
    ///
    /// ```
    /// use cpu_rasteriser::prelude::*;
    ///
    /// let limit = Angle::from_degrees(80.0);
    ///
    /// assert_eq!(Angle::from_degrees(100.0).clamp(-limit, limit), limit);
    /// assert_eq!(Angle::from_degrees(-100.0).clamp(-limit, limit), -limit);
    /// assert_eq!(Angle::ZERO.clamp(-limit, limit), Angle::ZERO);
    /// ```
    pub fn clamp(self, min: Self, max: Self) -> Self {
        Self::from_radians(self.radians.clamp(min.radians, max.radians))
    }
}

impl Add for Angle {
    type Output = Self;

    fn add(self, other: Self) -> Self {
        Self::from_radians(self.radians + other.radians)
    }
}

impl Sub for Angle {
    type Output = Self;

    fn sub(self, other: Self) -> Self {
        Self::from_radians(self.radians - other.radians)
    }
}

impl Neg for Angle {
    type Output = Self;

    fn neg(self) -> Self {
        Self::from_radians(-self.radians)
    }
}

impl AddAssign for Angle {
    fn add_assign(&mut self, other: Self) {
        self.radians += other.radians;
    }
}

impl SubAssign for Angle {
    fn sub_assign(&mut self, other: Self) {
        self.radians -= other.radians;
    }
}

impl Mul<f32> for Angle {
    type Output = Self;

    fn mul(self, scalar: f32) -> Self {
        Self::from_radians(self.radians * scalar)
    }
}

impl Div<f32> for Angle {
    type Output = Self;

    fn div(self, scalar: f32) -> Self {
        Self::from_radians(self.radians / scalar)
    }
}

/// An orientation given by an angle about each of the x, y, and z axes.
///
/// The rotations are about the fixed axes, applied in x, y, z order. Each is counter-clockwise
/// looking from the positive end of its axis towards the origin, as for
/// [`Mat4::rotate_x`](crate::Mat4::rotate_x) and its siblings.
/// [`Mat4::rotate_euler`](crate::Mat4::rotate_euler) builds the matrix.
///
/// # Examples
///
/// ```
/// use cpu_rasteriser::prelude::*;
///
/// // A quarter turn about y, leaving the other axes alone.
/// let rotation = EulerAngles {
///     y: Angle::from_degrees(90.0),
///     ..EulerAngles::ZERO
/// };
///
/// let turned = Mat4::rotate_euler(rotation) * Vec4::new(0.0, 0.0, 1.0, 0.0);
/// assert!((turned.x - 1.0).abs() < 1e-6 && turned.z.abs() < 1e-6);
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct EulerAngles {
    /// The angle about the x axis.
    pub x: Angle,
    /// The angle about the y axis.
    pub y: Angle,
    /// The angle about the z axis.
    pub z: Angle,
}
impl EulerAngles {
    /// No rotation about any axis.
    ///
    /// # Examples
    ///
    /// ```
    /// use cpu_rasteriser::prelude::*;
    ///
    /// assert_eq!(Mat4::rotate_euler(EulerAngles::ZERO), Mat4::identity());
    /// ```
    pub const ZERO: Self = Self {
        x: Angle::ZERO,
        y: Angle::ZERO,
        z: Angle::ZERO,
    };
}
