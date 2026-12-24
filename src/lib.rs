//! Many "lossless" PNG training images were decoded from a JPEG and saved again. The pixels still sit
//! exactly where a JPEG decoder puts them, so the original quantised coefficients can be solved for.
//! recover() returns a JPEG that decodes to the same pixels; the few it cannot explain are stored
//! inside the file as a correction. (Exact inversion idea: Lewis & Kuhn, "Exact JPEG recompression", 2010.)
mod jpeg;
mod model;
use jpeg::Component;
use model::*;
use pyo3::{exceptions::PyValueError, prelude::*, types::PyBytes};

const LUMA: [u16; 64] = [
    16, 11, 10, 16, 24, 40, 51, 61, 12, 12, 14, 19, 26, 58, 60, 55, 14, 13, 16, 24, 40, 57, 69, 56, 14, 17, 22, 29, 51, 87, 80, 62, 18, 22,
    37, 56, 68, 109, 103, 77, 24, 35, 55, 64, 81, 104, 113, 92, 49, 64, 78, 87, 103, 121, 120, 101, 72, 92, 95, 98, 112, 100, 103, 99,
];
const CHROMA: [u16; 64] = [
    17, 18, 24, 47, 99, 99, 99, 99, 18, 21, 26, 66, 99, 99, 99, 99, 24, 26, 56, 99, 99, 99, 99, 99, 47, 66, 99, 99, 99, 99, 99, 99, 99, 99,
    99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99,
];

fn standard(base: &[u16; 64], q: i32) -> [u16; 64] {
    let s = if q < 50 { 5000 / q } else { 200 - 2 * q };
    base.map(|v| ((v as i32 * s + 50) / 100).clamp(1, 255) as u16)
}

/// How sure we are of a sample before solving.
#[derive(Clone, Copy, PartialEq)]
enum Know {
    Exact,
    Guess,
}

/// The one (Y, Cb, Cr) that a decoder turns into this RGB, if any. Only about a quarter of all colours have one.
struct Inverse {
    cr: [i16; 1024],
    cb: [i16; 1024],
}
impl Inverse {
    fn new() -> Self {
        let mut t = Inverse { cr: [-1; 1024], cb: [-1; 1024] };
        for c in 0..256 {
            t.cr[(cr_to_r(c) + 512) as usize] = c as i16;
            t.cb[(cb_to_b(c) + 512) as usize] = c as i16;
        }
        t
    }
    fn ycc(&self, p: &[u8]) -> Option<[i32; 3]> {
        let [r, g, b] = [p[0] as i32, p[1] as i32, p[2] as i32];
        let y0 = (19595 * r + 38470 * g + 7471 * b + 32768) >> 16;
        [y0, y0 - 1, y0 + 1].into_iter().find_map(|y| {
            let (cr, cb) = (self.cr[(r - y + 512) as usize] as i32, self.cb[(b - y + 512) as usize] as i32);
            (cr >= 0 && cb >= 0 && (0..256).contains(&y) && y + to_g(cb, cr) == g).then_some([y, cb, cr])
        })
    }
}

/// Best explanation of a pixel with a channel at 0 or 255, where the true value may lie beyond: among the
/// (Y, Cb, Cr) that give this colour, the one closest to the chroma of its neighbourhood.
fn explain(inv: &Inverse, p: &[u8], cb0: i32, cr0: i32) -> Option<[i32; 3]> {
    let v = [p[0] as i32, p[1] as i32, p[2] as i32];
    let near = [cr_to_r(cr0), to_g(cb0, cr0), cb_to_b(cb0)];
    let open: Vec<usize> = (0..3).filter(|c| v[*c] != 0 && v[*c] != 255).collect();
    let y0 = match open.len() {
        0 => v.iter().sum::<i32>() / 3,
        n => open.iter().map(|c| v[*c] - near[*c]).sum::<i32>() / n as i32,
    };
    let fits = |v: i32, got: i32| got.clamp(0, 255) == v;
    let mut best: Option<(i32, [i32; 3])> = None;
    for y in (y0 - 10).max(0)..=(y0 + 10).min(255) {
        // An open channel fixes its chroma; a clipped one starts from the neighbour and may move a little.
        let one = |v: i32, table: &[i16; 1024]| (v != 0 && v != 255).then(|| table[(v - y + 512) as usize] as i32);
        let (cr, cb) = (one(v[0], &inv.cr), one(v[2], &inv.cb));
        if cr == Some(-1) || cb == Some(-1) {
            continue;
        }
        let range = |c: Option<i32>, near: i32| if let Some(c) = c { c..=c } else { (near - 6).max(0)..=(near + 6).min(255) };
        for r in range(cr, cr0) {
            if !fits(v[0], y + cr_to_r(r)) {
                continue;
            }
            for b in range(cb, cb0) {
                let cost = 4 * ((r - cr0).abs() + (b - cb0).abs()) + (y - y0).abs();
                if best.map_or(true, |t| cost < t.0) && fits(v[2], y + cb_to_b(b)) && fits(v[1], y + to_g(b, r)) {
                    best = Some((cost, [y, b, r]));
                }
            }
        }
    }
    best.map(|b| b.1)
}

fn clipped(p: &[u8]) -> bool {
    p.iter().any(|v| *v == 0 || *v == 255)
}

/// Quick exact test on a sample of pixels: could these colours have come out of a JPEG decoder?
fn plausible(rgb: &[u8], inv: &Inverse) -> bool {
    let step = (rgb.len() / 3 / 20_000).max(1) * 3;
    let (mut seen, mut hit) = (0, 0);
    for p in rgb.chunks_exact(3).step_by(step / 3).filter(|p| !clipped(p)) {
        seen += 1;
        hit += inv.ycc(p).is_some() as u32;
    }
    seen < 50 || hit as f32 > 0.97 * seen as f32
}

/// Rounding samples to whole numbers moves each coefficient by this much on average (uniform error, sd 1/sqrt(12)).
const ROUNDING: f32 = 0.2887;

/// Largest step that explains the coefficients at each frequency. None where every coefficient is zero.
fn steps(coefs: &[[f32; 64]]) -> [Option<u16>; 64] {
    let limit = 4.5 * ROUNDING;
    let outliers = 2 + coefs.len() / 30;
    std::array::from_fn(|f| {
        let v: Vec<f32> = coefs.iter().map(|c| c[f].abs()).filter(|v| *v > limit).collect();
        if v.len() <= 2 {
            return None;
        }
        let top = v.iter().cloned().fold(0.0, f32::max);
        let fit = (2..=(top + limit).min(255.0) as u16).rev().find(|t| {
            let (tf, mut far, mut sum) = (*t as f32, 0, 0.0);
            for c in &v {
                let k = (c / tf).round();
                let r = (c - k * tf).abs();
                far += (r > limit || k == 0.0) as usize;
                sum += if r > limit { 0.0 } else { r };
            }
            // Mean absolute error of rounding noise is 0.8 sd; allow for the luck of a small sample.
            let close = v.len().saturating_sub(far) as f32;
            far <= outliers.min(v.len() / 4) && sum < ROUNDING * (0.8 * close + 1.8 * close.sqrt())
        });
        Some(fit.unwrap_or(1))
    })
}

/// A block of trusted samples and its transform.
struct Sample {
    px: [f32; 64],
    dct: [f32; 64],
}

/// Average number of samples per block (of 64) that this table fails to reproduce.
fn misfit(s: &[Sample], t: &[u16; 64]) -> f32 {
    let bad = |b: &Sample| {
        let px = decode(&quantise(&b.dct, t), t);
        (0..64).filter(|i| px[*i].clamp(0, 255) != b.px[*i] as i32).count()
    };
    s.iter().map(bad).sum::<usize>() as f32 / s.len().max(1) as f32
}

/// Work out the quantisation table. Nearly every encoder scales the tables in the JPEG standard, so take the one
/// of those that reproduces the textured blocks best (an image compressed twice also comes close with its first,
/// coarser table, but not as close). If none does, estimate each entry.
fn table(samples: &[Sample], base: &[u16; 64]) -> [u16; 64] {
    let few = &samples[..samples.len().min(40)];
    let score: Vec<f32> = (1..=99).map(|q| misfit(few, &standard(base, q))).collect();
    let best = score.iter().cloned().fold(f32::MAX, f32::min);
    let q = score.iter().position(|s| *s <= best + 0.3).unwrap() as i32 + 1;
    if best < 9.0 && q < 97 {
        return standard(base, q);
    }
    // Near quality 100 every step is 1 or 2, which reproduces anything, so look for something more specific first.
    // A table of the encoder's own (cameras, Photoshop): estimate every entry from its coefficients, then settle
    // the doubtful ones (too few coefficients, or an implausibly fine step) by trying every value.
    let c: Vec<[f32; 64]> = samples.iter().map(|b| b.dct).collect();
    let guess = steps(&c);
    let mut t = guess.map(|t| t.unwrap_or(99));
    for f in (0..64).filter(|f| guess[*f].map_or(true, |t| t < 3)) {
        let top = (few.iter().map(|b| b.dct[f].abs()).fold(0.0, f32::max) as u16 + 2).min(255);
        if top < 4 {
            continue; // nothing but rounding noise here: any step will do
        }
        let score: Vec<f32> = (1..=top).map(|v| misfit(few, &std::array::from_fn(|i| if i == f { v } else { t[i] }))).collect();
        let best = score.iter().cloned().fold(f32::MAX, f32::min);
        t[f] = score.iter().rposition(|s| *s <= best + 0.3).unwrap() as u16 + 1;
    }
    if best < 9.0 && misfit(few, &t) > 9.0 { standard(base, q) } else { t }
}

struct Solved {
    k: [i16; 64],
    px: [i32; 64],
}

fn decode(k: &[i16; 64], t: &[u16; 64]) -> [i32; 64] {
    idct(&std::array::from_fn(|i| k[i] as i32 * t[i] as i32))
}

fn quantise(c: &[f32; 64], t: &[u16; 64]) -> [i16; 64] {
    std::array::from_fn(|i| (c[i] / t[i] as f32).round() as i16)
}

/// Coefficients whose decoded block equals `want` wherever it is known. Clamped samples (0, 255) only bound the value.
fn solve(want: &[f32; 64], know: &[Know; 64], t: &[u16; 64]) -> (Solved, u32) {
    let misses = |px: &[i32; 64]| (0..64).filter(|i| know[*i] == Know::Exact && px[*i].clamp(0, 255) != want[*i] as i32).count() as u32;
    let (mut aim, mut best): ([f32; 64], Option<(Solved, u32)>) = (*want, None);
    for _ in 0..16 {
        let k = quantise(&fdct(&aim), t);
        let px = decode(&k, t);
        let m = misses(&px);
        if best.as_ref().map_or(true, |b| m < b.1) {
            best = Some((Solved { k, px }, m));
        }
        if m == 0 {
            return best.unwrap();
        }
        for i in 0..64 {
            let (p, w) = (px[i] as f32, want[i]);
            if know[i] == Know::Guess || p.clamp(0.0, 255.0) == w && p != w {
                aim[i] = p;
            } else {
                aim[i] += w - p; // push the estimate until rounding goes the right way
            }
        }
    }
    let hidden = (0..64).filter(|i| know[*i] == Know::Guess || want[*i] <= 0.0 || want[*i] >= 255.0).count();
    if hidden > 0 {
        let found = pursue(want, know, t, &best.as_ref().unwrap().0.k);
        let px = decode(&found, t);
        let m = misses(&px);
        if m < best.as_ref().unwrap().1 {
            best = Some((Solved { k: found, px }, m));
        }
        if m == 0 || hidden > 8 {
            return best.unwrap();
        }
    }
    // Small steps leave a few coefficients on the fence: try the most doubtful ones, alone and in pairs.
    let (mut at, mut m) = best.unwrap();
    let full: [f32; 64] = std::array::from_fn(|i| if know[i] == Know::Guess { at.px[i] as f32 } else { want[i] });
    let c = fdct(&full);
    let mut doubt: Vec<(f32, usize, i16)> = (0..64)
        .map(|i| {
            let d = c[i] / t[i] as f32 - at.k[i] as f32;
            (d.abs() * (t[i] as f32).min(4.0).recip(), i, if d > 0.0 { 1 } else { -1 })
        })
        .collect();
    doubt.sort_by(|a, b| b.0.total_cmp(&a.0));
    if m > 32 {
        return (at, m); // too far off for a few flips to repair
    }
    let base = at.k;
    let mut attempt = |flips: &[(f32, usize, i16)]| {
        let mut k = base;
        flips.iter().for_each(|f| k[f.1] += f.2);
        let px = decode(&k, t);
        let n = misses(&px);
        if n < m {
            (at, m) = (Solved { k, px }, n);
        }
        m == 0
    };
    'search: for i in 0..14 {
        if attempt(&doubt[i..=i]) {
            break;
        }
        for j in 0..i.min(9) {
            if attempt(&[doubt[i], doubt[j]]) || i < 9 && (0..j).any(|l| attempt(&[doubt[i], doubt[j], doubt[l]])) {
                break 'search;
            }
        }
    }
    (at, m)
}

/// Contribution of one unit of each coefficient to each sample.
fn basis() -> &'static [[f32; 64]; 64] {
    use std::sync::OnceLock;
    static B: OnceLock<Box<[[f32; 64]; 64]>> = OnceLock::new();
    B.get_or_init(|| {
        let mut b = Box::new([[0f32; 64]; 64]);
        for i in 0..64 {
            let mut one = [128f32; 64];
            one[i] = 129.0;
            let c = fdct(&one); // the transform is orthonormal, so its inverse is its transpose
            (0..64).for_each(|f| b[f][i] = c[f]);
        }
        b
    })
}

/// Expected drop in squared error, and direction, for one step of each coefficient.
#[inline(always)]
fn project_body(b: &[[f32; 64]; 64], r: &[f32; 64], on: &[f32; 64], t: &[u16; 64]) -> [(f32, f32); 64] {
    let mut out = [(0f32, 0f32); 64];
    for f in 0..64 {
        let (mut slope, mut size) = ([0f32; 8], [0f32; 8]);
        for i in (0..64).step_by(8) {
            for l in 0..8 {
                let v = b[f][i + l];
                slope[l] += r[i + l] * v;
                size[l] += on[i + l] * v * v;
            }
        }
        let (slope, size, q) = (slope.iter().sum::<f32>(), size.iter().sum::<f32>(), t[f] as f32);
        out[f] = (2.0 * q * slope.abs() - q * q * size, slope.signum());
    }
    out
}
fast!(project, project_avx2, project_body, (b: &[[f32; 64]; 64], r: &[f32; 64], on: &[f32; 64], t: &[u16; 64]) -> [(f32, f32); 64]);

/// For blocks with hidden samples (image edge, clipping) rounding alone is not enough: walk over the grid,
/// one coefficient step at a time, always taking the step that best matches the visible samples.
fn pursue(want: &[f32; 64], know: &[Know; 64], t: &[u16; 64], start: &[i16; 64]) -> [i16; 64] {
    let b = basis();
    // Distance from a sample to what is allowed there; 255 and 0 also stand for anything beyond them.
    let gap = |i: usize, p: f32| match want[i] {
        _ if know[i] == Know::Guess => 0.0,
        w if w >= 255.0 && p > w || w <= 0.0 && p < w => 0.0,
        w => w - p,
    };
    let fixed: [bool; 64] = std::array::from_fn(|i| know[i] == Know::Exact && want[i] > 0.0 && want[i] < 255.0);
    let step = |k: &mut [i16; 64], p: &mut [f32; 64], f: usize, d: f32| {
        k[f] += d as i16;
        (0..64).for_each(|i| p[i] += d * t[f] as f32 * b[f][i]);
    };
    let error = |p: &[f32; 64]| (0..64).map(|i| gap(i, p[i]).powi(2)).sum::<f32>();
    let gains = |p: &[f32; 64]| -> [(f32, f32); 64] {
        let r: [f32; 64] = std::array::from_fn(|i| gap(i, p[i]));
        let on: [f32; 64] = std::array::from_fn(|i| if fixed[i] || r[i] != 0.0 { 1.0 } else { 0.0 });
        project(b, &r, &on, t)
    };
    let descend = |k: &mut [i16; 64], p: &mut [f32; 64]| {
        let mut e = error(p);
        for _ in 0..60 {
            let g = gains(p);
            let f = (0..64).max_by(|a, b| g[*a].0.total_cmp(&g[*b].0)).unwrap();
            if g[f].0 < 0.02 {
                break;
            }
            step(k, p, f, g[f].1);
            let now = error(p);
            if now >= e {
                step(k, p, f, -g[f].1);
                break;
            }
            e = now;
        }
        e
    };
    let begin = |mut k: [i16; 64]| {
        let mut p: [f32; 64] = std::array::from_fn(|i| 128.0 + (0..64).filter(|f| k[*f] != 0).map(|f| k[f] as f32 * t[f] as f32 * b[f][i]).sum::<f32>());
        let e = descend(&mut k, &mut p);
        (e, k, p)
    };
    let mut flat = [0i16; 64];
    flat[0] = start[0];
    // The encoder filled hidden samples by repeating the last visible one, so that is the best first guess.
    let starts = [quantise(&fdct(want), t), *start, flat];
    let mut best = starts.into_iter().map(begin).min_by(|a, b| a.0.total_cmp(&b.0)).unwrap();
    let noise = 0.09 * fixed.iter().filter(|f| **f).count() as f32; // what rounding to whole numbers leaves behind
    // Stuck in a local dip: take one of the least bad steps uphill and descend again.
    for _ in 0..4 {
        if best.0 < noise {
            break;
        }
        let g = gains(&best.2);
        let mut order: Vec<usize> = (0..64).collect();
        order.sort_by(|a, b| g[*b].0.total_cmp(&g[*a].0));
        let mut next = None;
        for &f in &order[..14] {
            let (mut k, mut r) = (best.1, best.2);
            step(&mut k, &mut r, f, g[f].1);
            let e = descend(&mut k, &mut r);
            if e < best.0 - 0.02 && next.as_ref().map_or(true, |n: &(f32, _, _)| e < n.0) {
                next = Some((e, k, r));
            }
        }
        match next {
            Some(n) => best = n,
            None => break,
        }
    }
    best.1
}

/// Cut a block out of a plane; samples past the edge repeat the last one, as encoders do.
fn cut<T: Copy>(v: &[T], w: usize, h: usize, bx: usize, by: usize) -> [T; 64] {
    std::array::from_fn(|i| v[(by * 8 + i / 8).min(h - 1) * w + (bx * 8 + i % 8).min(w - 1)])
}

fn beyond(w: usize, h: usize, bx: usize, by: usize) -> [bool; 64] {
    std::array::from_fn(|i| by * 8 + i / 8 >= h || bx * 8 + i % 8 >= w)
}

struct Coded {
    comp: Component,
    plane: Plane,
    clean: Vec<bool>, // blocks that reproduce every known sample
}

impl Coded {
    fn put(&mut self, b: usize, px: &[i32; 64]) {
        let (w, h, bx, by) = (self.plane.w, self.plane.h, b % self.comp.bw, b / self.comp.bw);
        let out = beyond(w, h, bx, by);
        for i in (0..64).filter(|i| !out[*i]) {
            self.plane.v[(by * 8 + i / 8) * w + bx * 8 + i % 8] = px[i].clamp(0, 255);
        }
    }
}

fn code_block(c: &mut Coded, want: &[f32], know: &[Know], b: usize, search: bool) {
    let (w, h, bx, by) = (c.plane.w, c.plane.h, b % c.comp.bw, b / c.comp.bw);
    let (out, mut k, aim) = (beyond(w, h, bx, by), cut(know, w, h, bx, by), cut(want, w, h, bx, by));
    (0..64).filter(|i| out[*i]).for_each(|i| k[i] = Know::Guess);
    let (s, missed) = if search {
        solve(&aim, &k, &c.comp.table)
    } else {
        let q = quantise(&fdct(&aim), &c.comp.table);
        (Solved { k: q, px: decode(&q, &c.comp.table) }, 1)
    };
    c.comp.blocks[b] = s.k;
    c.clean[b] = missed == 0;
    c.put(b, &s.px);
}

/// Code a whole plane block by block.
fn code_plane(want: &[f32], know: &[Know], w: usize, h: usize, t: [u16; 64], search: bool) -> Coded {
    let (bw, bh) = (w.div_ceil(8), h.div_ceil(8));
    let mut c = Coded { comp: Component { bw, bh, table: t, blocks: vec![[0; 64]; bw * bh] }, plane: Plane { w, h, v: vec![0; w * h] }, clean: vec![false; bw * bh] };
    (0..bw * bh).for_each(|b| code_block(&mut c, want, know, b, search));
    c
}

/// Up to 1000 blocks made only of trusted samples, most textured first.
fn samples(v: &[f32], know: &[Know], w: usize, h: usize) -> Vec<Sample> {
    let (bw, bh) = (w / 8, h / 8);
    let ok: Vec<usize> = (0..bw * bh).filter(|b| cut(know, w, h, b % bw, b / bw).iter().all(|k| *k == Know::Exact)).collect();
    let mut s: Vec<(f32, Sample)> = ok
        .iter()
        .step_by(ok.len() / 2000 + 1)
        .map(|b| {
            let px = cut(v, w, h, b % bw, b / bw);
            let dct = fdct(&px);
            (dct[1..].iter().map(|c| c * c).sum(), Sample { px, dct })
        })
        .collect();
    s.sort_by(|a, b| b.0.total_cmp(&a.0));
    s.truncate((s.len() / 2).max(8)); // in smooth blocks rounding errors line up and mislead the estimate
    s.into_iter().map(|s| s.1).collect()
}

/// Undo triangular upsampling along one axis by solving its tridiagonal system. `o` holds n samples, returns ceil(n/2).
fn halve(o: &[f32]) -> Vec<f32> {
    let n = o.len();
    let m = n.div_ceil(2);
    let (mut up, mut rhs) = (vec![0f32; m], vec![0f32; m]);
    for i in 0..m {
        let pair = 2 * i + 1 < n;
        let t = if pair { (o[2 * i] + o[2 * i + 1]) * 0.5 } else { o[2 * i] };
        let (mut diag, mut left, mut right) = if pair { (0.75, 0.125, 0.125) } else { (0.75, 0.25, 0.0) };
        if i == 0 {
            diag += left;
            left = 0.0;
        }
        if i == m - 1 {
            diag += right;
            right = 0.0;
        }
        let (pu, pr) = if i > 0 { (up[i - 1], rhs[i - 1]) } else { (0.0, 0.0) };
        let d = diag - left * pu;
        up[i] = right / d;
        rhs[i] = (t - left * pr) / d;
    }
    for i in (0..m - 1).rev() {
        rhs[i] -= up[i] * rhs[i + 1];
    }
    rhs
}

fn downsample(u: &[f32], w: usize, h: usize, sub: Sub) -> (Vec<f32>, usize, usize) {
    let (fx, fy) = sub.factors();
    let (cw, ch) = (w.div_ceil(fx), h.div_ceil(fy));
    let mut a: Vec<f32> = if fx == 2 { u.chunks_exact(w).flat_map(halve).collect() } else { u.to_vec() };
    if fy == 2 {
        let mut b = vec![0f32; cw * ch];
        for x in 0..cw {
            let col: Vec<f32> = (0..h).map(|y| a[y * cw + x]).collect();
            halve(&col).iter().enumerate().for_each(|(y, v)| b[y * cw + x] = *v);
        }
        a = b;
    }
    (a, cw, ch)
}

/// Integer chroma samples whose upsampling reproduces `u`. Rounding the estimate gets most of them right;
/// the rest are found by nudging samples next to a mismatch.
fn sharpen(est: &[f32], u: &[f32], know: &[Know], w: usize, h: usize, cw: usize, ch: usize, sub: Sub) -> Vec<i32> {
    let mut c: Vec<i32> = est.iter().map(|v| v.round().clamp(0.0, 255.0) as i32).collect();
    if sub == Sub::S444 {
        return c;
    }
    let (_, fy) = sub.factors();
    // The value upsampling gives one pixel (same arithmetic as model::upsample).
    let at = |c: &[i32], x: usize, y: usize| {
        let (i, j) = (x / 2, y / fy);
        let side = if x % 2 == 0 { i.saturating_sub(1) } else { (i + 1).min(cw - 1) };
        if fy == 1 {
            let (a, b) = (c[j * cw + i], c[j * cw + side]);
            return if a == b { a } else { (a * 3 + b + if x % 2 == 0 { 1 } else { 2 }) >> 2 };
        }
        let far = if y % 2 == 0 { j.saturating_sub(1) } else { (j + 1).min(ch - 1) };
        let col = |i: usize| c[j * cw + i] * 3 + c[far * cw + i];
        (col(i) * 3 + col(side) + if x % 2 == 0 { 8 } else { 7 }) >> 4
    };
    let cost = |c: &[i32], i: usize, j: usize| {
        let mut e = 0;
        for y in (j * fy).saturating_sub(fy - 1)..(j * fy + 2 * fy - 1).min(h) {
            for x in (i * 2).saturating_sub(1)..(i * 2 + 3).min(w) {
                if know[y * w + x] == Know::Exact {
                    e += (at(c, x, y) - u[y * w + x] as i32).abs();
                }
            }
        }
        e
    };
    // Start from every sample next to a pixel that comes out wrong; afterwards only what changed needs a look.
    let mut todo = vec![false; cw * ch];
    let up = upsample(&Plane { w: cw, h: ch, v: c.clone() }, sub, w, h);
    let mark = |todo: &mut Vec<bool>, i: usize, j: usize| {
        for b in j.saturating_sub(fy - 1)..(j + fy).min(ch) {
            for a in i.saturating_sub(1)..(i + 2).min(cw) {
                todo[b * cw + a] = true;
            }
        }
    };
    for i in (0..w * h).filter(|i| know[*i] == Know::Exact && up[*i] != u[*i] as i32) {
        mark(&mut todo, i % w / 2, i / w / fy);
    }
    for _ in 0..8 {
        let mut next = vec![false; cw * ch];
        let mut moved = false;
        for s in (0..cw * ch).filter(|s| todo[*s]) {
            let (i, j, start) = (s % cw, s / cw, c[s]);
            let mut best = cost(&c, i, j);
            if best == 0 {
                continue;
            }
            let mut keep = start;
            for d in [-1, 1, -2, 2] {
                c[s] = (start + d).clamp(0, 255);
                let e = cost(&c, i, j);
                if e < best {
                    (best, keep) = (e, c[s]);
                }
            }
            c[s] = keep;
            if keep != start {
                moved = true;
                mark(&mut next, i, j);
            }
        }
        if !moved {
            break;
        }
        todo = next;
    }
    c
}

/// Rounding settles most chroma blocks. The careful search runs only where the full-size samples disagree.
#[allow(clippy::too_many_arguments)]
fn chroma_plane(u: &[f32], know: &[Know], small: &[f32], soft: &[Know], w: usize, h: usize, cw: usize, ch: usize, sub: Sub, t: [u16; 64]) -> Coded {
    let (fx, fy) = sub.factors();
    let mut c = code_plane(small, soft, cw, ch, t, false);
    let faults = |p: &Plane| {
        let up = upsample(p, sub, w, h);
        let mut n = vec![0u32; cw.div_ceil(8) * ch.div_ceil(8)];
        for i in (0..w * h).filter(|i| know[*i] == Know::Exact && u[*i] as i32 != up[*i]) {
            n[i / w / fy / 8 * cw.div_ceil(8) + i % w / fx / 8] += 1;
        }
        n
    };
    let before = faults(&c.plane);
    let old: Vec<(usize, [i16; 64], [i32; 64])> = (0..before.len())
        .filter(|b| before[*b] > 0)
        .map(|b| {
            let was = (b, c.comp.blocks[b], cut(&c.plane.v, cw, ch, b % c.comp.bw, b / c.comp.bw));
            code_block(&mut c, small, soft, b, true);
            was
        })
        .collect();
    let after = faults(&c.plane);
    for (b, k, px) in old {
        if after[b] >= before[b] {
            c.comp.blocks[b] = k;
            c.put(b, &px);
        }
    }
    let last = faults(&c.plane);
    c.clean = last.iter().map(|n| *n == 0).collect();
    c
}

/// Solve both chroma planes from their full-size samples. They share one table, so it is estimated from both.
fn chroma(u: &[Vec<f32>], know: &[Vec<Know>; 2], w: usize, h: usize, sub: Sub) -> [Coded; 2] {
    let (fx, fy) = sub.factors();
    let (cw, ch) = (w.div_ceil(fx), h.div_ceil(fy));
    let small: [(Vec<f32>, Vec<Know>); 2] = std::array::from_fn(|c| {
        let (est, ..) = downsample(&u[c], w, h, sub);
        let sure = |i: usize| {
            let (x, y) = (i % cw * fx, i / cw * fy);
            (y..(y + fy).min(h)).all(|y| (x..(x + fx).min(w)).all(|x| know[c][y * w + x] == Know::Exact))
        };
        let soft = (0..cw * ch).map(|i| if sure(i) { Know::Exact } else { Know::Guess }).collect();
        (sharpen(&est, &u[c], &know[c], w, h, cw, ch, sub).iter().map(|v| *v as f32).collect(), soft)
    });
    let mut both: Vec<Sample> = vec![];
    let (a, b) = (samples(&small[0].0, &small[0].1, cw, ch), samples(&small[1].0, &small[1].1, cw, ch));
    let (mut a, mut b) = (a.into_iter(), b.into_iter());
    loop {
        let (x, y) = (a.next(), b.next());
        if x.is_none() && y.is_none() {
            break;
        }
        both.extend(x.into_iter().chain(y));
    }
    let t = table(&both, &CHROMA);
    let mut c = 0;
    small.map(|(v, k)| {
        c += 1;
        chroma_plane(&u[c - 1], &know[c - 1], &v, &k, w, h, cw, ch, sub, t)
    })
}

fn varint(out: &mut Vec<u8>, mut v: u32) {
    while v > 127 {
        out.push(v as u8 | 128);
        v >>= 7;
    }
    out.push(v as u8);
}

/// What we store inside every file: format version, whether the source was grayscale, a checksum of the true
/// pixels, then positions and true values of the pixels the JPEG gets wrong.
fn correction(rgb: &[u8], got: &[u8], was_gray: bool) -> (Vec<u8>, usize) {
    let mut out = vec![1, was_gray as u8];
    out.extend(crc32fast::hash(rgb).to_le_bytes());
    let (mut gaps, mut vals, mut last, mut n) = (vec![], [vec![], vec![], vec![]], 0, 0);
    for (i, (a, b)) in rgb.chunks_exact(3).zip(got.chunks_exact(3)).enumerate() {
        if a != b {
            varint(&mut gaps, (i - last) as u32);
            (0..3).for_each(|c| vals[c].push(a[c].wrapping_sub(b[c])));
            (last, n) = (i, n + 1);
        }
    }
    if n == 0 {
        return (out, 0);
    }
    let body = [&(n as u32).to_le_bytes()[..], &gaps, &vals.concat()].concat();
    out.extend((body.len() as u32).to_le_bytes());
    out.extend(zstd::bulk::compress(&body, 19).unwrap());
    (out, n)
}

pub struct Found {
    pub jpeg: Vec<u8>,
    pub wrong: usize,
}

/// `was_gray`: the source file had one channel, so the JPEG may have one too. A colour file that happens to
/// hold only grays stays a three-channel JPEG, because loaders would otherwise return a different shape.
pub fn recover(rgb: &[u8], w: usize, h: usize, was_gray: bool) -> Option<Found> {
    if w < 16 || h < 16 {
        return None;
    }
    let inv = Inverse::new();
    if !plausible(rgb, &inv) {
        return None;
    }
    let gray = rgb.chunks_exact(3).all(|p| p[0] == p[1] && p[1] == p[2]);
    let mut know = vec![Know::Exact; w * h];
    let mut ycc = [vec![0f32; w * h], vec![128f32; w * h], vec![128f32; w * h]];
    for (i, p) in rgb.chunks_exact(3).enumerate() {
        if gray {
            ycc[0][i] = p[0] as f32;
        } else if p[..] == [255; 3] || p[..] == [0; 3] {
            // Only Y at (or beyond) the limit with neutral chroma can produce pure white or black.
            ycc[0][i] = p[0] as f32;
        } else if let Some(v) = (!clipped(p)).then(|| inv.ycc(p)).flatten() {
            (0..3).for_each(|c| ycc[c][i] = v[c] as f32);
        } else {
            know[i] = Know::Guess;
        }
    }
    let offsets = |cb: i32, cr: i32| [cr_to_r(cr), to_g(cb, cr), cb_to_b(cb)];
    for i in (0..w * h).filter(|i| know[*i] == Know::Guess).collect::<Vec<_>>() {
        // Rows are visited in order, so the pixels to the left and above already have a value.
        let near: Vec<usize> = [(i % w > 0).then(|| i - 1), (i >= w).then(|| i - w)].into_iter().flatten().collect();
        let mean = |c: usize| if near.is_empty() { 128 } else { (near.iter().map(|j| ycc[c][*j]).sum::<f32>() / near.len() as f32).round() as i32 };
        let p = &rgb[i * 3..i * 3 + 3];
        let v = explain(&inv, p, mean(1), mean(2)).or_else(|| explain(&inv, p, 128, 128)).unwrap_or([p.iter().map(|v| *v as i32).sum::<i32>() / 3, mean(1), mean(2)]);
        (0..3).for_each(|c| ycc[c][i] = v[c] as f32);
    }
    let trusted: Vec<Know> = know.iter().zip(&ycc[0]).map(|(k, y)| if *y <= 0.0 || *y >= 255.0 { Know::Guess } else { *k }).collect();
    let sample = samples(&ycc[0], &trusted, w, h);
    if sample.len() < 4 {
        return None;
    }
    let t = table(&sample, &LUMA);
    // A grid of ones fits anything. Real JPEG tables have larger steps, at least away from the average.
    if t.iter().filter(|s| **s > 1).count() < 3 {
        return None;
    }
    let mut luma = code_plane(&ycc[0], &know, w, h, t, true);
    if gray {
        let got: Vec<u8> = luma.plane.v.iter().flat_map(|v| [*v as u8; 3]).collect();
        let (extra, wrong) = correction(rgb, &got, was_gray);
        let mut comps = vec![luma.comp];
        if !was_gray {
            let (bw, bh) = (w.div_ceil(16), h.div_ceil(16));
            comps.extend((0..2).map(|_| Component { bw, bh, table: CHROMA, blocks: vec![[0; 64]; bw * bh] }));
        }
        return jpeg::write(w, h, Sub::S420, &comps, &extra).map(|jpeg| Found { jpeg, wrong });
    }
    // Full-size chroma from a subsampled JPEG can be reproduced from the smaller plane; anything else cannot.
    let sub = [Sub::S420, Sub::S422, Sub::S444].into_iter().find(|s| {
        *s == Sub::S444 || {
            let bad = |u: &[f32]| {
                let (e, cw, ch) = downsample(u, w, h, *s);
                let up = upsample(&Plane { w: cw, h: ch, v: e.iter().map(|v| v.round() as i32).collect() }, *s, w, h);
                (0..w * h).filter(|i| know[*i] == Know::Exact && (up[*i] as f32 - u[*i]).abs() > 1.0).count()
            };
            bad(&ycc[1]) + bad(&ycc[2]) < w * h / 50
        }
    })?;
    let mut best: Option<(usize, [Coded; 3])> = None;
    // More rounds only help when some pixels are partly clipped, because each round reveals more about those.
    let tricky = rgb.chunks_exact(3).any(|p| clipped(p) && p[..] != [255; 3] && p[..] != [0; 3]);
    for _ in 0..3 {
        // Where a luma block is fully solved, an unclipped red or blue channel gives the exact chroma.
        let mut known = [know.clone(), know.clone()];
        for (i, p) in rgb.chunks_exact(3).enumerate() {
            if !clipped(p) || p[..] == [255; 3] || p[..] == [0; 3] {
                continue;
            }
            let trusted = luma.clean[i / w / 8 * luma.comp.bw + i % w / 8];
            for (c, channel, inverse) in [(0, 2, &inv.cb), (1, 0, &inv.cr)] {
                let v = inverse[(p[channel] as i32 - luma.plane.v[i] + 512) as usize];
                known[c][i] = Know::Guess;
                if trusted && p[channel] != 0 && p[channel] != 255 && v >= 0 {
                    (ycc[c + 1][i], known[c][i]) = (v as f32, Know::Exact);
                }
            }
        }
        let [cb, cr] = chroma(&ycc[1..], &known, w, h, sub);
        let (ub, ur) = (upsample(&cb.plane, sub, w, h), upsample(&cr.plane, sub, w, h));
        let render = |y: &Plane| (0..w * h).flat_map(|i| to_rgb(y.v[i], ub[i], ur[i])).collect::<Vec<u8>>();
        // With chroma known, a pixel with one clipped channel still reveals its luma through the others.
        for (i, p) in rgb.chunks_exact(3).enumerate().filter(|(_, p)| clipped(p) && p[..] != [255; 3] && p[..] != [0; 3]) {
            let o = offsets(ub[i], ur[i]);
            let open = (0..3).find(|c| p[*c] != 0 && p[*c] != 255);
            let y = open.map(|c| p[c] as i32 - o[c]).filter(|y| to_rgb(*y, ub[i], ur[i]) == p[..3]);
            know[i] = if y.is_some() { Know::Exact } else { Know::Guess };
            if let Some(v) = y.map(|y| [y, ub[i], ur[i]]).or_else(|| explain(&inv, p, ub[i], ur[i])) {
                (0..3).for_each(|c| ycc[c][i] = v[c] as f32);
            }
        }
        // Solve again only the luma blocks that show errors, and keep a new solution only where it is better.
        let (bw, blocks) = (luma.comp.bw, luma.comp.blocks.len());
        let faults = |g: &[u8]| {
            let mut n = vec![0u32; blocks];
            for (i, _) in rgb.chunks_exact(3).zip(g.chunks_exact(3)).enumerate().filter(|(_, (a, b))| a != b) {
                n[i / w / 8 * bw + i % w / 8] += 1;
            }
            n
        };
        let before = faults(&render(&luma.plane));
        let redo: Vec<usize> = (0..before.len()).filter(|b| before[*b] > 0).collect();
        let old: Vec<([i16; 64], [i32; 64], bool)> = redo.iter().map(|&b| (luma.comp.blocks[b], cut(&luma.plane.v, w, h, b % bw, b / bw), luma.clean[b])).collect();
        redo.iter().for_each(|&b| code_block(&mut luma, &ycc[0], &know, b, true));
        let after = faults(&render(&luma.plane));
        let mut n: usize = after.iter().sum::<u32>() as usize;
        for (&b, (k, px, clean)) in redo.iter().zip(&old) {
            if after[b] >= before[b] {
                (luma.comp.blocks[b], luma.clean[b]) = (*k, *clean);
                luma.put(b, px);
                n = n + before[b] as usize - after[b] as usize;
            }
        }
        let done = n == 0 || best.as_ref().map_or(false, |b| n + n / 20 >= b.0);
        if best.as_ref().map_or(true, |b| n < b.0) {
            let copy = Coded { comp: Component { blocks: luma.comp.blocks.clone(), ..luma.comp }, plane: Plane { v: luma.plane.v.clone(), ..luma.plane }, clean: luma.clean.clone() };
            best = Some((n, [copy, cb, cr]));
        }
        if done || !tricky {
            break;
        }
    }
    let (_, planes) = best?;
    let ups: Vec<Vec<i32>> = planes[1..].iter().map(|c| upsample(&c.plane, sub, w, h)).collect();
    let got: Vec<u8> = (0..w * h).flat_map(|i| to_rgb(planes[0].plane.v[i], ups[0][i], ups[1][i])).collect();
    let (extra, wrong) = correction(rgb, &got, false);
    let comps = planes.map(|p| p.comp);
    jpeg::write(w, h, sub, &comps, &extra).map(|jpeg| Found { jpeg, wrong })
}

/// Apply what is stored in a file to the pixels an ordinary decoder produced, and check the result.
/// Returns whether the source was grayscale.
fn correct(rgb: &mut [u8], extra: &[u8]) -> Result<bool, String> {
    let bad = || "damaged correction data".to_string();
    let (head, extra) = extra.split_at_checked(6).ok_or_else(bad)?;
    if head[0] != 1 {
        return Err("written by a newer version of unpng".into());
    }
    if !extra.is_empty() {
        patch(rgb, extra)?;
    }
    if crc32fast::hash(rgb).to_le_bytes() != head[2..6] {
        return Err("pixels do not match the stored checksum: the file was changed, or decoded by a different JPEG library".into());
    }
    Ok(head[1] == 1)
}

fn patch(rgb: &mut [u8], extra: &[u8]) -> Result<(), String> {
    let bad = || "damaged correction data".to_string();
    let size = u32::from_le_bytes(extra.get(..4).ok_or_else(bad)?.try_into().unwrap()) as usize;
    if size > rgb.len() * 4 + 64 {
        return Err(bad());
    }
    let body = zstd::bulk::decompress(&extra[4..], size).map_err(|_| bad())?;
    let n = u32::from_le_bytes(body.get(..4).ok_or_else(bad)?.try_into().unwrap()) as usize;
    let vals = body.len().checked_sub(n.checked_mul(3).ok_or_else(bad)?).filter(|v| *v >= 4).ok_or_else(bad)?;
    let (mut gaps, mut at) = (body[4..vals].iter(), 0usize);
    for i in 0..n {
        let (mut v, mut shift) = (0usize, 0);
        loop {
            let b = *gaps.next().ok_or_else(bad)?;
            v |= (b as usize & 127) << shift;
            shift += 7;
            if b < 128 || shift > 35 {
                break;
            }
        }
        at += v;
        let p = rgb.get_mut(at * 3..at * 3 + 3).ok_or_else(bad)?;
        (0..3).for_each(|c| p[c] = p[c].wrapping_add(body[vals + c * n + i]));
    }
    Ok(())
}

#[pyfunction]
#[pyo3(name = "recover")]
fn py_recover<'py>(py: Python<'py>, rgb: &[u8], w: usize, h: usize, was_gray: bool) -> PyResult<Option<(Bound<'py, PyBytes>, usize)>> {
    if w.checked_mul(h).and_then(|n| n.checked_mul(3)) != Some(rgb.len()) || rgb.is_empty() {
        return Err(PyValueError::new_err("rgb must hold w * h * 3 bytes"));
    }
    Ok(py.detach(|| recover(rgb, w, h, was_gray)).map(|f| (PyBytes::new(py, &f.jpeg), f.wrong)))
}

#[pyfunction]
#[pyo3(name = "correct")]
fn py_correct<'py>(py: Python<'py>, rgb: &[u8], extra: &[u8]) -> PyResult<(Bound<'py, PyBytes>, bool)> {
    let mut v = rgb.to_vec();
    let was_gray = correct(&mut v, extra).map_err(PyValueError::new_err)?;
    Ok((PyBytes::new(py, &v), was_gray))
}

#[pymodule]
fn _unpng(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(py_recover, m)?)?;
    m.add_function(wrap_pyfunction!(py_correct, m)?)
}
