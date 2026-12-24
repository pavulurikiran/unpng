//! An exact model of what libjpeg-turbo does after entropy decoding (its default settings:
//! "islow" inverse DCT, triangular chroma upsampling, integer YCbCr to RGB). Pure functions.

pub const ZIGZAG: [usize; 64] = [
    0, 1, 8, 16, 9, 2, 3, 10, 17, 24, 32, 25, 18, 11, 4, 5, 12, 19, 26, 33, 40, 48, 41, 34, 27, 20, 13, 6, 7, 14, 21, 28, 35, 42, 49, 56,
    57, 50, 43, 36, 29, 22, 15, 23, 30, 37, 44, 51, 58, 59, 52, 45, 38, 31, 39, 46, 53, 60, 61, 54, 47, 55, 62, 63,
];

type Lanes = [i32; 8];

/// One pass of the inverse DCT over eight columns at once, so the compiler can use vector instructions.
#[inline(always)]
fn pass(i: &[Lanes; 8], round: i32, shift: i32) -> [Lanes; 8] {
    let mut o = [[0i32; 8]; 8];
    for l in 0..8 {
        let v = |n: usize| i[n][l];
        let z1 = (v(2) + v(6)) * 4433;
        let (t2, t3) = (z1 - v(6) * 15137, z1 + v(2) * 6270);
        let (t0, t1) = ((v(0) + v(4)) << 13, (v(0) - v(4)) << 13);
        let (a, d, b, c) = (t0 + t3, t0 - t3, t1 + t2, t1 - t2);
        let (z1, z2, z3, z4) = (v(7) + v(1), v(5) + v(3), v(7) + v(3), v(5) + v(1));
        let z5 = (z3 + z4) * 9633;
        let (z1, z2, z3, z4) = (-z1 * 7373, -z2 * 20995, z5 - z3 * 16069, z5 - z4 * 3196);
        let (o0, o1, o2, o3) = (v(7) * 2446 + z1 + z3, v(5) * 16819 + z2 + z4, v(3) * 25172 + z2 + z3, v(1) * 12299 + z1 + z4);
        o[0][l] = (a + o3 + round) >> shift;
        o[1][l] = (b + o2 + round) >> shift;
        o[2][l] = (c + o1 + round) >> shift;
        o[3][l] = (d + o0 + round) >> shift;
        o[4][l] = (d - o0 + round) >> shift;
        o[5][l] = (c - o1 + round) >> shift;
        o[6][l] = (b - o2 + round) >> shift;
        o[7][l] = (a - o3 + round) >> shift;
    }
    o
}

#[inline(always)]
fn turn<T: Copy + Default>(m: &[[T; 8]; 8]) -> [[T; 8]; 8] {
    let mut o = [[T::default(); 8]; 8];
    for y in 0..8 {
        for x in 0..8 {
            o[x][y] = m[y][x];
        }
    }
    o
}

#[inline(always)]
fn idct_body(c: &[i32; 64]) -> [i32; 64] {
    let mut m = [[0i32; 8]; 8];
    (0..64).for_each(|i| m[i / 8][i % 8] = c[i]);
    let m = turn(&pass(&turn(&pass(&m, 1 << 10, 11)), 1 << 17, 18));
    let mut out = [0i32; 64];
    (0..64).for_each(|i| out[i] = m[i / 8][i % 8] + 128);
    out
}

#[inline(always)]
fn fdct_body(p: &[f32; 64], t: &[[f32; 8]; 8]) -> [f32; 64] {
    let (mut w, mut out) = ([0f32; 64], [0f32; 64]);
    for y in 0..8 {
        for x in 0..8 {
            let v = p[y * 8 + x] - 128.0;
            for u in 0..8 {
                w[y * 8 + u] += v * t[x][u];
            }
        }
    }
    for y in 0..8 {
        for v in 0..8 {
            let k = t[y][v];
            for u in 0..8 {
                out[v * 8 + u] += w[y * 8 + u] * k;
            }
        }
    }
    out
}

/// t[x][u]: orthonormal DCT-II basis.
fn cosines() -> &'static [[f32; 8]; 8] {
    use std::sync::OnceLock;
    static T: OnceLock<[[f32; 8]; 8]> = OnceLock::new();
    T.get_or_init(|| {
        std::array::from_fn(|x| {
            std::array::from_fn(|u| {
                let s = if u == 0 { 0.125f64.sqrt() } else { 0.5 };
                (s * ((2 * x + 1) as f64 * u as f64 * std::f64::consts::PI / 16.0).cos()) as f32
            })
        })
    })
}

/// Compile a function twice and pick the AVX2 version at run time where the processor has it.
macro_rules! fast {
    ($(#[$doc:meta])* $name:ident, $wide:ident, $body:ident, ($($a:ident: $t:ty),*) -> $r:ty) => {
        #[cfg(target_arch = "x86_64")]
        #[target_feature(enable = "avx2")]
        unsafe fn $wide($($a: $t),*) -> $r {
            $body($($a),*)
        }
        $(#[$doc])*
        #[inline]
        pub fn $name($($a: $t),*) -> $r {
            #[cfg(target_arch = "x86_64")]
            if is_x86_feature_detected!("avx2") {
                // Safety: the feature was just checked.
                return unsafe { $wide($($a),*) };
            }
            $body($($a),*)
        }
    };
}
pub(crate) use fast;

fast!(
    /// Dequantised coefficients to samples, before clamping to 0..=255.
    idct, idct_avx2, idct_body, (c: &[i32; 64]) -> [i32; 64]);
fast!(fdct_with, fdct_avx2, fdct_body, (p: &[f32; 64], t: &[[f32; 8]; 8]) -> [f32; 64]);

/// Exact real-valued forward DCT, scaled as JPEG coefficients.
pub fn fdct(p: &[f32; 64]) -> [f32; 64] {
    fdct_with(p, cosines())
}

const fn fix(v: f64) -> i32 {
    (v * 65536.0 + 0.5) as i32
}

pub fn cr_to_r(cr: i32) -> i32 {
    (fix(1.402) * (cr - 128) + 32768) >> 16
}
pub fn cb_to_b(cb: i32) -> i32 {
    (fix(1.772) * (cb - 128) + 32768) >> 16
}
pub fn to_g(cb: i32, cr: i32) -> i32 {
    (-fix(0.34414) * (cb - 128) + 32768 - fix(0.71414) * (cr - 128)) >> 16
}
pub fn to_rgb(y: i32, cb: i32, cr: i32) -> [u8; 3] {
    [y + cr_to_r(cr), y + to_g(cb, cr), y + cb_to_b(cb)].map(|v| v.clamp(0, 255) as u8)
}

/// Chroma resolution relative to luma.
#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Sub {
    S444,
    S422,
    S420,
}
impl Sub {
    pub fn factors(self) -> (usize, usize) {
        match self {
            Sub::S444 => (1, 1),
            Sub::S422 => (2, 1),
            Sub::S420 => (2, 2),
        }
    }
}

pub struct Plane {
    pub w: usize,
    pub h: usize,
    pub v: Vec<i32>,
}

/// libjpeg-turbo's "fancy" upsampling, cropped to w x h.
pub fn upsample(c: &Plane, sub: Sub, w: usize, h: usize) -> Vec<i32> {
    if sub == Sub::S444 {
        return c.v.clone();
    }
    let mut out = vec![0; w * h];
    let last = c.w - 1;
    for y in 0..h {
        let row = &mut out[y * w..(y + 1) * w];
        // Horizontal weights 3:1 of `col`; the scale and rounding differ between the two layouts.
        let mut across = |col: &dyn Fn(usize) -> i32, unit: i32, left: i32, right: i32, shift: i32| {
            for (x, o) in row.iter_mut().enumerate() {
                let i = x / 2;
                *o = if x % 2 == 0 {
                    if i == 0 { (col(0) * 4 + left * unit) >> shift } else { (col(i) * 3 + col(i - 1) + left) >> shift }
                } else if i == last {
                    (col(i) * 4 + right * unit) >> shift
                } else {
                    (col(i) * 3 + col(i + 1) + right) >> shift
                };
            }
        };
        if sub == Sub::S422 {
            let r = &c.v[y * c.w..(y + 1) * c.w];
            across(&|i| r[i], 0, 1, 2, 2);
        } else {
            let near = y / 2;
            let far = if y % 2 == 0 { near.saturating_sub(1) } else { (near + 1).min(c.h - 1) };
            let (a, b) = (&c.v[near * c.w..], &c.v[far * c.w..]);
            across(&|i| a[i] * 3 + b[i], 1, 8, 7, 4);
        }
    }
    out
}
