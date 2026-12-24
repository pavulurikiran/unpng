//! Minimal baseline JPEG writer: quantised coefficients in, file out, Huffman tables fitted to the image.
use crate::model::{Sub, ZIGZAG};

pub struct Component {
    pub bw: usize,
    pub bh: usize,
    pub table: [u16; 64],
    pub blocks: Vec<[i16; 64]>,
}

struct Huffman {
    bits: [u8; 17],
    values: Vec<u8>,
    code: [(u16, u8); 256],
}

/// Annex K.2 of the JPEG standard: optimal code lengths, limited to 16 bits, all-ones code reserved.
fn huffman(freq: &[u32; 256]) -> Huffman {
    let mut f: Vec<u64> = freq.iter().map(|v| *v as u64).chain([1]).collect();
    let (mut size, mut other) = ([0u32; 257], [usize::MAX; 257]);
    loop {
        let pick = |f: &[u64], skip: usize| (0..257).rev().filter(|i| f[*i] > 0 && *i != skip).min_by_key(|i| f[*i]);
        let Some(mut a) = pick(&f, usize::MAX) else { break };
        let Some(mut b) = pick(&f, a) else { break };
        f[a] += f[b];
        f[b] = 0;
        loop {
            size[a] += 1;
            if other[a] == usize::MAX {
                break;
            }
            a = other[a];
        }
        other[a] = b;
        loop {
            size[b] += 1;
            if other[b] == usize::MAX {
                break;
            }
            b = other[b];
        }
    }
    let mut count = [0i32; 300];
    size.iter().filter(|s| **s > 0).for_each(|s| count[*s as usize] += 1);
    for i in (17..300).rev() {
        while count[i] > 0 {
            let mut j = i - 2;
            while count[j] == 0 {
                j -= 1;
            }
            count[i] -= 2;
            count[i - 1] += 1;
            count[j + 1] += 2;
            count[j] -= 1;
        }
    }
    let longest = (1..17).rev().find(|i| count[*i] > 0).unwrap();
    count[longest] -= 1;
    let mut values: Vec<u8> = vec![];
    for s in 1..300 {
        values.extend((0..256).filter(|i| size[*i] == s).map(|i| i as u8));
    }
    let (mut code, mut next, mut at) = ([(0u16, 0u8); 256], 0u16, 0);
    let bits = std::array::from_fn(|i| if i == 0 { 0 } else { count[i] as u8 });
    for (len, n) in bits.iter().enumerate().skip(1) {
        for _ in 0..*n {
            code[values[at] as usize] = (next, len as u8);
            next = next.wrapping_add(1);
            at += 1;
        }
        next = next.wrapping_shl(1);
    }
    Huffman { bits, values, code }
}

fn category(v: i32) -> u32 {
    32 - v.unsigned_abs().leading_zeros()
}

/// Visit the symbols of one block: (is_ac, symbol, extra bits, how many).
fn symbols(b: &[i16; 64], pred: i32, mut emit: impl FnMut(bool, u8, u32, u32)) {
    let low = |v: i32, n: u32| (if v < 0 { v - 1 } else { v }) as u32 & ((1u32 << n) - 1);
    let d = b[0] as i32 - pred;
    let n = category(d);
    emit(false, n as u8, low(d, n), n);
    let mut run = 0;
    for &z in &ZIGZAG[1..] {
        let v = b[z] as i32;
        if v == 0 {
            run += 1;
            continue;
        }
        while run > 15 {
            emit(true, 0xF0, 0, 0);
            run -= 16;
        }
        let n = category(v);
        emit(true, (run << 4) as u8 | n as u8, low(v, n), n);
        run = 0;
    }
    if run > 0 {
        emit(true, 0, 0, 0);
    }
}

/// `extra` goes into APP11 segments, which every decoder skips. None if a coefficient does not fit baseline JPEG.
pub fn write(w: usize, h: usize, sub: Sub, comps: &[Component], extra: &[u8]) -> Option<Vec<u8>> {
    let (fx, fy) = if comps.len() == 1 { (1, 1) } else { sub.factors() };
    let sampling = |c: usize| if c == 0 { (fx, fy) } else { (1, 1) };
    let (mx, my) = (w.div_ceil(8 * fx), h.div_ceil(8 * fy));
    // Blocks in stream order; ones beyond the image edge repeat the previous DC, which costs almost nothing.
    let walk = |f: &mut dyn FnMut(usize, &[i16; 64], i32)| {
        let mut pred = [0i32; 3];
        for m in 0..mx * my {
            for (c, comp) in comps.iter().enumerate() {
                let (sx, sy) = sampling(c);
                for i in 0..sx * sy {
                    let (x, y) = (m % mx * sx + i % sx, m / mx * sy + i / sx);
                    if x < comp.bw && y < comp.bh {
                        let b = &comp.blocks[y * comp.bw + x];
                        f(c, b, pred[c]);
                        pred[c] = b[0] as i32;
                    } else {
                        let mut b = [0i16; 64];
                        b[0] = pred[c] as i16;
                        f(c, &b, pred[c]);
                    }
                }
            }
        }
    };
    let (mut freq, mut fits) = ([[[0u32; 256]; 2]; 2], true);
    walk(&mut |c, b, pred| {
        symbols(b, pred, |ac, s, _, n| {
            fits &= n <= if ac { 10 } else { 11 };
            freq[(c > 0) as usize][ac as usize][s as usize] += 1;
        })
    });
    if !fits || w > 65500 || h > 65500 {
        return None;
    }
    let mut out = vec![0xFF, 0xD8, 0xFF, 0xE0, 0, 16, b'J', b'F', b'I', b'F', 0, 1, 1, 0, 0, 1, 0, 1, 0, 0];
    let segment = |out: &mut Vec<u8>, marker: u8, body: &[u8]| {
        out.extend([0xFF, marker]);
        out.extend((body.len() as u16 + 2).to_be_bytes());
        out.extend_from_slice(body);
    };
    for part in extra.chunks(65000) {
        segment(&mut out, 0xEB, &[b"UNPNG\0", part].concat());
    }
    let kinds = comps.len().min(2);
    for t in 0..kinds {
        let mut body = vec![t as u8];
        body.extend(ZIGZAG.iter().map(|z| comps[t].table[*z] as u8));
        segment(&mut out, 0xDB, &body);
    }
    let mut body = vec![8];
    body.extend((h as u16).to_be_bytes());
    body.extend((w as u16).to_be_bytes());
    body.push(comps.len() as u8);
    let mut scan = vec![comps.len() as u8];
    for c in 0..comps.len() {
        let ((sx, sy), t) = (sampling(c), (c > 0) as u8);
        body.extend([c as u8 + 1, (sx << 4 | sy) as u8, t]);
        scan.extend([c as u8 + 1, t << 4 | t]);
    }
    segment(&mut out, 0xC0, &body);
    let tables: Vec<[Huffman; 2]> = (0..kinds).map(|t| [huffman(&freq[t][0]), huffman(&freq[t][1])]).collect();
    for (t, pair) in tables.iter().enumerate() {
        for (ac, h) in pair.iter().enumerate() {
            segment(&mut out, 0xC4, &[&[(ac << 4 | t) as u8], &h.bits[1..], &h.values[..]].concat());
        }
    }
    scan.extend([0, 63, 0]);
    segment(&mut out, 0xDA, &scan);
    let (mut acc, mut have) = (0u64, 0u32);
    let mut put = |out: &mut Vec<u8>, v: u32, n: u32| {
        acc = acc << n | v as u64;
        have += n;
        while have >= 8 {
            have -= 8;
            let b = (acc >> have) as u8;
            out.push(b);
            if b == 0xFF {
                out.push(0);
            }
        }
    };
    walk(&mut |c, b, pred| {
        symbols(b, pred, |ac, s, v, n| {
            let (code, len) = tables[(c > 0) as usize][ac as usize].code[s as usize];
            put(&mut out, code as u32, len as u32);
            put(&mut out, v, n);
        })
    });
    put(&mut out, 0x7F, 7);
    out.extend([0xFF, 0xD9]);
    Some(out)
}
