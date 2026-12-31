//! K-quant kernels for x86: Q4_K, Q5_K and Q6_K weights times Q8_K activations.
//!
//! Every kernel here, and the portable ones in `scalar.rs`, computes one definition.
//! For each 256-value block of a weight row and an activation row, the integer sums
//!
//!   s1 = sum over sub-blocks of scale * sum(q * a)      (Q6_K: (q - 32) * a)
//!   s2 = sum over sub-blocks of min * sum(a)            (Q4_K and Q5_K)
//!
//! are exact (they fit in 32 bits), and then, block after block,
//!
//!   r   = f32(s1) * d_w - dmin_w * f32(s2)    (the subtraction fused)
//!   acc = fma(r, d_a, acc)
//!
//! Integer sums come out the same whatever instructions add them up, and the float
//! steps are fixed, so every kernel gives the same bits on every CPU, and a row's result
//! never depends on whether it was computed alone (generation) or in a batch (prompts,
//! checking guesses).
//!
//! - `dot_*`: one weight row times one activation row (AVX2).
//! - `gemm_*`: a few activation rows; each weight block is unpacked once (AVX2).
//! - `gemm_*_vnni`: batches on AVX-512 VNNI. Sixteen activation rows sit side by side
//!   in the lanes of a vector, 4 bytes each per group of 4 values, and 8 weight rows
//!   broadcast 4 bytes at a time against them: one `vpdpbusd` does 64 multiply-adds
//!   and every activation load feeds 8 of them (the layout llama.cpp's tiled kernels
//!   use). Q4_K adds the scaled sub-block sums in floats: each product and each partial
//!   sum of half a block stays below 2^24, so they are exact, and adding the two halves
//!   rounds once, exactly as converting the integer total would.

#![allow(clippy::missing_safety_doc, clippy::too_many_arguments)]

use super::avx2::{k4_unpack, scale_shuffle_q6, shuffle_k4};
use super::scalar::{k4_scales_mins, rd16, rd32, rdf32};
use crate::f16::f16_to_f32;
use crate::pool::SyncPtr;
use std::arch::x86_64::*;
use std::cell::UnsafeCell;

// ================================================================ AVX2

/// One Q4_K or Q5_K block: 8 vectors of 32 weights (vector k meets activation values
/// 32k..32k+32), their scales as 16-bit lanes, the mins, d and dmin.
struct K4 {
    q: [__m256i; 8],
    sc: [__m256i; 8],
    mins: __m128i,
    dw: f32,
    dm: f32,
}

/// One Q6_K block: 8 vectors of 32 weights (0..63), their scales, all 16 scales, d.
struct K6 {
    q: [__m256i; 8],
    sc: [__m256i; 8],
    scales: __m256i,
    dw: f32,
}

#[inline(always)]
unsafe fn k4_head(x: *const u8) -> K4 {
    let ms = k4_unpack(x.add(4));
    let sc128 = _mm256_castsi256_si128(ms);
    let scales = _mm256_set_m128i(sc128, sc128);
    let mut k = K4 {
        q: [_mm256_setzero_si256(); 8],
        sc: [_mm256_setzero_si256(); 8],
        mins: _mm256_extracti128_si256::<1>(ms),
        dw: f16_to_f32(rd16(x)),
        dm: f16_to_f32(rd16(x.add(2))),
    };
    for (j, s) in k.sc.iter_mut().enumerate() {
        *s = _mm256_shuffle_epi8(scales, shuffle_k4(j));
    }
    k
}

#[inline(always)]
unsafe fn unpack_q4k(x: *const u8) -> K4 {
    let m4 = _mm256_set1_epi8(0xf);
    let mut k = k4_head(x);
    for j in 0..4 {
        let bits = _mm256_loadu_si256(x.add(16 + 32 * j) as *const __m256i);
        k.q[2 * j] = _mm256_and_si256(bits, m4);
        k.q[2 * j + 1] = _mm256_and_si256(_mm256_srli_epi16::<4>(bits), m4);
    }
    k
}

#[inline(always)]
unsafe fn unpack_q5k(x: *const u8) -> K4 {
    let m4 = _mm256_set1_epi8(0xf);
    let one = _mm256_set1_epi8(1);
    let mut k = k4_head(x);
    let hbits = _mm256_loadu_si256(x.add(16) as *const __m256i);
    for j in 0..4 {
        let bits = _mm256_loadu_si256(x.add(48 + 32 * j) as *const __m256i);
        // the fifth bit of value l of sub-block s is bit s of byte l of hbits
        let h0 = _mm256_and_si256(_mm256_srl_epi16(hbits, _mm_cvtsi32_si128(2 * j as i32)), one);
        let h1 = _mm256_and_si256(_mm256_srl_epi16(hbits, _mm_cvtsi32_si128(2 * j as i32 + 1)), one);
        k.q[2 * j] = _mm256_or_si256(_mm256_and_si256(bits, m4), _mm256_slli_epi16::<4>(h0));
        k.q[2 * j + 1] =
            _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16::<4>(bits), m4), _mm256_slli_epi16::<4>(h1));
    }
    k
}

#[inline(always)]
unsafe fn unpack_q6k(x: *const u8) -> K6 {
    let m15 = _mm256_set1_epi8(15);
    let raw = _mm_loadu_si128(x.add(192) as *const __m128i);
    let mut k = K6 {
        q: [_mm256_setzero_si256(); 8],
        sc: [_mm256_setzero_si256(); 8],
        scales: _mm256_cvtepi8_epi16(raw),
        dw: f16_to_f32(rd16(x.add(208))),
    };
    for h in 0..2 {
        let b1 = _mm256_loadu_si256(x.add(64 * h) as *const __m256i);
        let b2 = _mm256_loadu_si256(x.add(64 * h + 32) as *const __m256i);
        let hb = _mm256_loadu_si256(x.add(128 + 32 * h) as *const __m256i);
        let h0 = _mm256_slli_epi16::<4>(_mm256_and_si256(hb, _mm256_set1_epi8(3)));
        let h1 = _mm256_slli_epi16::<2>(_mm256_and_si256(hb, _mm256_set1_epi8(12)));
        let h2 = _mm256_and_si256(hb, _mm256_set1_epi8(48));
        let h3 = _mm256_srli_epi16::<2>(_mm256_and_si256(hb, _mm256_set1_epi8(-64)));
        k.q[4 * h] = _mm256_or_si256(_mm256_and_si256(b1, m15), h0);
        k.q[4 * h + 1] = _mm256_or_si256(_mm256_and_si256(b2, m15), h1);
        k.q[4 * h + 2] = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16::<4>(b1), m15), h2);
        k.q[4 * h + 3] = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16::<4>(b2), m15), h3);
    }
    for (j, s) in k.sc.iter_mut().enumerate() {
        *s = _mm256_cvtepi8_epi16(_mm_shuffle_epi8(raw, scale_shuffle_q6(j)));
    }
    k
}

/// Partial sums of s1 (8 lanes) and s2 (4 lanes) of a Q4_K/Q5_K block and an activation block.
#[inline(always)]
unsafe fn sums_k4(k: &K4, y: *const u8) -> (__m256i, __m128i) {
    let bsums = _mm256_loadu_si256(y.add(260) as *const __m256i);
    let b32 = _mm_hadd_epi16(_mm256_castsi256_si128(bsums), _mm256_extracti128_si256::<1>(bsums));
    let s2 = _mm_madd_epi16(k.mins, b32);
    let mut s1 = _mm256_setzero_si256();
    for j in 0..8 {
        let a = _mm256_loadu_si256(y.add(4 + 32 * j) as *const __m256i);
        s1 = _mm256_add_epi32(s1, _mm256_madd_epi16(k.sc[j], _mm256_maddubs_epi16(k.q[j], a)));
    }
    (s1, s2)
}

/// Partial sums of s1 (8 lanes) of a Q6_K block and an activation block.
#[inline(always)]
unsafe fn sums_q6(k: &K6, y: *const u8) -> __m256i {
    let bsums = _mm256_loadu_si256(y.add(260) as *const __m256i);
    let off = _mm256_slli_epi32::<5>(_mm256_madd_epi16(bsums, k.scales));
    let mut s1 = _mm256_setzero_si256();
    for j in 0..8 {
        let a = _mm256_loadu_si256(y.add(4 + 32 * j) as *const __m256i);
        s1 = _mm256_add_epi32(s1, _mm256_madd_epi16(k.sc[j], _mm256_maddubs_epi16(k.q[j], a)));
    }
    _mm256_sub_epi32(s1, off)
}

#[inline(always)]
unsafe fn fold8(v: __m256i) -> __m128i {
    _mm_add_epi32(_mm256_castsi256_si128(v), _mm256_extracti128_si256::<1>(v))
}

/// [s1, s2, s1, s2] from one block's partial sums.
#[inline(always)]
unsafe fn red1(s1: __m256i, s2: __m128i) -> __m128i {
    let h = _mm_hadd_epi32(fold8(s1), s2);
    _mm_hadd_epi32(h, h)
}

/// Totals of four blocks' partial sums, one per lane.
#[inline(always)]
unsafe fn red4(v: &[__m128i; 4]) -> __m128i {
    _mm_hadd_epi32(_mm_hadd_epi32(v[0], v[1]), _mm_hadd_epi32(v[2], v[3]))
}

/// The float step on lane 0: `acc + (f32(s1) * dw - dm * f32(s2)) * da`, with `s` from `red1`.
#[inline(always)]
unsafe fn step1(acc: __m128, s: __m128i, dw: f32, dm: f32, da: f32) -> __m128 {
    let f = _mm_cvtepi32_ps(s);
    let r = _mm_mul_ss(f, _mm_set_ss(dw));
    let r = _mm_fnmadd_ss(_mm_set_ss(dm), _mm_movehdup_ps(f), r);
    _mm_fmadd_ss(r, _mm_set_ss(da), acc)
}

/// The float step for four activations at once.
#[inline(always)]
unsafe fn step4(acc: __m128, s1: __m128i, s2: __m128i, dw: f32, dm: f32, da: __m128) -> __m128 {
    let r = _mm_mul_ps(_mm_cvtepi32_ps(s1), _mm_set1_ps(dw));
    let r = _mm_fnmadd_ps(_mm_set1_ps(dm), _mm_cvtepi32_ps(s2), r);
    _mm_fmadd_ps(r, da, acc)
}

/// The Q6_K float step on lane 0 (no mins): `acc + f32(s1) * dw * da`.
#[inline(always)]
unsafe fn step1_q6(acc: __m128, s1: __m128i, dw: f32, da: f32) -> __m128 {
    let r = _mm_mul_ss(_mm_cvtepi32_ps(s1), _mm_set_ss(dw));
    _mm_fmadd_ss(r, _mm_set_ss(da), acc)
}

#[inline(always)]
unsafe fn step4_q6(acc: __m128, s1: __m128i, dw: f32, da: __m128) -> __m128 {
    let r = _mm_mul_ps(_mm_cvtepi32_ps(s1), _mm_set1_ps(dw));
    _mm_fmadd_ps(r, da, acc)
}

#[inline(always)]
unsafe fn dot_k4<const Q5: bool>(n: usize, w: *const u8, a: *const u8) -> f32 {
    let bs = if Q5 { 176 } else { 144 };
    let mut acc = _mm_setzero_ps();
    for i in 0..n / 256 {
        let x = w.add(i * bs);
        let y = a.add(i * 292);
        let k = if Q5 { unpack_q5k(x) } else { unpack_q4k(x) };
        let (s1, s2) = sums_k4(&k, y);
        acc = step1(acc, red1(s1, s2), k.dw, k.dm, rdf32(y));
    }
    _mm_cvtss_f32(acc)
}

/// One Q4_K row times one Q8_K row.
#[target_feature(enable = "avx2,fma,f16c")]
pub unsafe fn dot_q4_k(n: usize, w: *const u8, a: *const u8) -> f32 {
    dot_k4::<false>(n, w, a)
}

/// One Q5_K row times one Q8_K row.
#[target_feature(enable = "avx2,fma,f16c")]
pub unsafe fn dot_q5_k(n: usize, w: *const u8, a: *const u8) -> f32 {
    dot_k4::<true>(n, w, a)
}

/// One Q6_K row times one Q8_K row.
#[target_feature(enable = "avx2,fma,f16c")]
pub unsafe fn dot_q6_k(n: usize, w: *const u8, a: *const u8) -> f32 {
    let mut acc = _mm_setzero_ps();
    for i in 0..n / 256 {
        let x = w.add(i * 210);
        let y = a.add(i * 292);
        let k = unpack_q6k(x);
        let s = fold8(sums_q6(&k, y));
        let s = _mm_hadd_epi32(s, s);
        acc = step1_q6(acc, _mm_hadd_epi32(s, s), k.dw, rdf32(y));
    }
    _mm_cvtss_f32(acc)
}

/// Activation rows handled per pass over a weight row.
const TM: usize = 32;

#[inline(always)]
unsafe fn multi<const T: u8>(
    w: *const u8,
    rb: usize,
    nb: usize,
    act: *const u8,
    stride: usize,
    a0: usize,
    a1: usize,
    out: SyncPtr<f32>,
    ldo: usize,
    r0: usize,
    r1: usize,
) {
    let bs = [144, 176, 210][T as usize];
    let mut acc = [_mm_setzero_ps(); TM / 4];
    let mut tail = [_mm_setzero_ps(); 3];
    let mut ahead = super::Prefetch::new(w, r0 * rb, r1 * rb);
    for r in r0..r1 {
        ahead.up_to((r + 1) * rb);
        let wr = w.add(r * rb);
        let mut t0 = a0;
        while t0 < a1 {
            let n = (a1 - t0).min(TM);
            let (full, rest) = (n / 4, n % 4);
            acc[..full].fill(_mm_setzero_ps());
            tail.fill(_mm_setzero_ps());
            for i in 0..nb {
                let x = wr.add(i * bs);
                let yb = act.add(t0 * stride + i * 292);
                if T == 2 {
                    let k = unpack_q6k(x);
                    for g in 0..full {
                        let mut s = [_mm_setzero_si128(); 4];
                        let mut da = [0f32; 4];
                        for c in 0..4 {
                            let y = yb.add((4 * g + c) * stride);
                            s[c] = fold8(sums_q6(&k, y));
                            da[c] = rdf32(y);
                        }
                        acc[g] = step4_q6(acc[g], red4(&s), k.dw, _mm_loadu_ps(da.as_ptr()));
                    }
                    for c in 0..rest {
                        let y = yb.add((4 * full + c) * stride);
                        let s = fold8(sums_q6(&k, y));
                        let s = _mm_hadd_epi32(s, s);
                        tail[c] = step1_q6(tail[c], _mm_hadd_epi32(s, s), k.dw, rdf32(y));
                    }
                } else {
                    let k = if T == 1 { unpack_q5k(x) } else { unpack_q4k(x) };
                    for g in 0..full {
                        let mut s1 = [_mm_setzero_si128(); 4];
                        let mut s2 = [_mm_setzero_si128(); 4];
                        let mut da = [0f32; 4];
                        for c in 0..4 {
                            let y = yb.add((4 * g + c) * stride);
                            let (a, b) = sums_k4(&k, y);
                            s1[c] = fold8(a);
                            s2[c] = b;
                            da[c] = rdf32(y);
                        }
                        acc[g] = step4(acc[g], red4(&s1), red4(&s2), k.dw, k.dm, _mm_loadu_ps(da.as_ptr()));
                    }
                    for c in 0..rest {
                        let y = yb.add((4 * full + c) * stride);
                        let (a, b) = sums_k4(&k, y);
                        tail[c] = step1(tail[c], red1(a, b), k.dw, k.dm, rdf32(y));
                    }
                }
            }
            for g in 0..full {
                let mut v = [0f32; 4];
                _mm_storeu_ps(v.as_mut_ptr(), acc[g]);
                for (c, x) in v.iter().enumerate() {
                    *out.add((t0 + 4 * g + c) * ldo + r) = *x;
                }
            }
            for c in 0..rest {
                *out.add((t0 + 4 * full + c) * ldo + r) = _mm_cvtss_f32(tail[c]);
            }
            t0 += n;
        }
    }
}

macro_rules! kernel {
    ($(#[$m:meta])* $name:ident, $features:literal, $body:expr) => {
        $(#[$m])*
        #[target_feature(enable = $features)]
        pub unsafe fn $name(
            w: *const u8,
            rb: usize,
            nb: usize,
            act: *const u8,
            stride: usize,
            a0: usize,
            a1: usize,
            out: SyncPtr<f32>,
            ldo: usize,
            r0: usize,
            r1: usize,
        ) {
            $body(w, rb, nb, act, stride, a0, a1, out, ldo, r0, r1)
        }
    };
}

// ---------------------------------------------------------------- AVX2 batches
//
// The same layout as the VNNI kernels below with 8 activation rows per lane group:
// a weight row's 4 bytes are broadcast against 8 activation rows; `maddubs` makes
// 16-bit pair sums and `madd` multiplies them by the sub-block scale and adds pairs,
// so each 32-bit lane collects exactly that activation row's s1. No horizontal sums.

/// Activation rows per lane group (AVX2).
const CT2: usize = 8;
/// Weight rows per band (AVX2); their scales and sums stay in registers.
const RB2: usize = 4;
/// Weight rows unpacked together (AVX2).
const RC2: usize = 32;
/// Bytes of per-row weight data (AVX2): d at 0, dmin at 4, Q4_K/Q5_K min pairs at 16,
/// Q6_K scale pairs at 32, scale vectors (16 x 16-bit copies) at 64.
const META2: usize = 576;
/// Fewest activation rows for which the AVX2 lane-group kernels beat `multi`.
pub const AVX2_MIN: usize = 6;

/// Transpose an 8x8 matrix of 32-bit words held in 8 vectors.
#[inline(always)]
unsafe fn transpose8(r: &mut [__m256i; 8]) {
    let mut t = [_mm256_setzero_si256(); 8];
    for i in 0..4 {
        t[2 * i] = _mm256_unpacklo_epi32(r[2 * i], r[2 * i + 1]);
        t[2 * i + 1] = _mm256_unpackhi_epi32(r[2 * i], r[2 * i + 1]);
    }
    let mut u = [_mm256_setzero_si256(); 8];
    for i in 0..2 {
        let (a, b, c, d) = (t[4 * i], t[4 * i + 1], t[4 * i + 2], t[4 * i + 3]);
        u[4 * i] = _mm256_unpacklo_epi64(a, c);
        u[4 * i + 1] = _mm256_unpackhi_epi64(a, c);
        u[4 * i + 2] = _mm256_unpacklo_epi64(b, d);
        u[4 * i + 3] = _mm256_unpackhi_epi64(b, d);
    }
    for j in 0..4 {
        r[j] = _mm256_permute2x128_si256::<0x20>(u[j], u[4 + j]);
        r[4 + j] = _mm256_permute2x128_si256::<0x31>(u[j], u[4 + j]);
    }
}

/// Bytes of block sums per (group, block), AVX2: pairs of 16-bit sums for 8 rows.
const fn bs2_bytes(q6: bool) -> usize {
    if q6 {
        256
    } else {
        128
    }
}

/// Lay out activation rows `a0..a1` in lane groups of 8; returns the number of groups.
#[inline(always)]
unsafe fn fill2(wk: &mut Work, act: *const u8, stride: usize, a0: usize, a1: usize, nb: usize, q6: bool) -> usize {
    let rows = a1 - a0;
    let groups = rows.div_ceil(CT2);
    let n = groups * nb;
    let qa = wk.qa.get(n * 2048);
    let da = wk.da.get(n * 32) as *mut f32;
    let bs = wk.bs.get(n * bs2_bytes(q6)) as *mut u32;
    let zero = _mm256_setzero_si256();
    for g in 0..groups {
        let valid = (rows - g * CT2).min(CT2);
        let base = act.add((a0 + g * CT2) * stride);
        for b in 0..nb {
            let tb = g * nb + b;
            for c in 0..8 {
                let mut m = [zero; 8];
                for (r, v) in m.iter_mut().enumerate().take(valid) {
                    *v = _mm256_loadu_si256(base.add(r * stride + b * 292 + 4 + 32 * c) as *const __m256i);
                }
                transpose8(&mut m);
                let dst = qa.add(tb * 2048 + c * 256) as *mut __m256i;
                for (k, v) in m.iter().enumerate() {
                    _mm256_store_si256(dst.add(k), *v);
                }
            }
            let o = bs.add(tb * bs2_bytes(q6) / 4);
            let d = da.add(tb * CT2);
            for r in 0..CT2 {
                let y = base.add(r * stride + b * 292);
                let sum = |j: usize| if r < valid { rd16(y.add(260 + 2 * j)) as i16 as i32 } else { 0 };
                let pair = |lo: i32, hi: i32| (lo as u16 as u32) | ((hi as u16 as u32) << 16);
                if q6 {
                    for p in 0..8 {
                        *o.add(p * CT2 + r) = pair(sum(2 * p), sum(2 * p + 1));
                    }
                } else {
                    for p in 0..4 {
                        let s0 = sum(4 * p) + sum(4 * p + 1);
                        let s1 = sum(4 * p + 2) + sum(4 * p + 3);
                        *o.add(p * CT2 + r) = pair(s0, s1);
                    }
                }
                *d.add(r) = if r < valid { rdf32(y) } else { 0.0 };
            }
        }
    }
    groups
}

/// Unpack block `b` of weight rows `c0..c0+nr` for the AVX2 band kernels.
#[inline(always)]
unsafe fn unpack_rows2<const T: u8>(
    wq: *mut u8,
    meta: *mut u8,
    w: *const u8,
    rb: usize,
    c0: usize,
    nr: usize,
    nrp: usize,
    b: usize,
) {
    let bsz = [144, 176, 210][T as usize];
    let pair = |lo: i32, hi: i32| (lo as u16 as u32) | ((hi as u16 as u32) << 16);
    for i in 0..nrp {
        let o = wq.add(256 * i);
        let m = meta.add(META2 * i);
        if i >= nr {
            std::ptr::write_bytes(o, 0, 256);
            std::ptr::write_bytes(m, 0, META2);
            continue;
        }
        let x = w.add((c0 + i) * rb + b * bsz);
        unpack_bytes::<T>(o, x);
        let vecs = m.add(64) as *mut __m256i;
        if T == 2 {
            *(m as *mut f32) = f16_to_f32(rd16(x.add(208)));
            let sc = |g: usize| *(x.add(192 + g) as *const i8) as i32;
            for p in 0..8 {
                *(m.add(32 + 4 * p) as *mut u32) = pair(sc(2 * p), sc(2 * p + 1));
            }
            for g in 0..16 {
                _mm256_store_si256(vecs.add(g), _mm256_set1_epi16(sc(g) as i16));
            }
        } else {
            *(m as *mut f32) = f16_to_f32(rd16(x));
            *(m.add(4) as *mut f32) = f16_to_f32(rd16(x.add(2)));
            let u = k4_scales_mins(x.add(4));
            let sm: [u8; 16] = std::mem::transmute(u);
            for p in 0..4 {
                *(m.add(16 + 4 * p) as *mut u32) = pair(sm[8 + 2 * p] as i32, sm[9 + 2 * p] as i32);
            }
            for s in 0..8 {
                _mm256_store_si256(vecs.add(s), _mm256_set1_epi16(sm[s] as i16));
            }
        }
    }
}

/// 4 weight rows (one block, unpacked) times 8 activation rows.
#[inline(always)]
unsafe fn band2<const T: u8>(
    wq: *const u8,
    meta: *const u8,
    qa: *const u8,
    bs: *const u8,
    da: __m256,
    acc: *mut f32,
    ld: usize,
) {
    let nsub = if T == 2 { 16 } else { 8 };
    let per = 64 / nsub;
    let mut s1 = [_mm256_setzero_si256(); RB2];
    for s in 0..nsub {
        let mut sc = [_mm256_setzero_si256(); RB2];
        for (t, v) in sc.iter_mut().enumerate() {
            *v = _mm256_load_si256(meta.add(META2 * t + 64 + 32 * s) as *const __m256i);
        }
        // Add maddubs results as 16-bit lanes for as many groups of 4 values as cannot
        // overflow, then scale them once: with activations in -128..127 a pair is at most
        // 2 * 128 * (15 | 31 | 63) = 3840 | 7936 | 16128, so 8 | 4 | 2 of them fit in 32767.
        // The integer sums are the same, so the results are the same bits.
        let run = match T {
            0 => 8,
            1 => 4,
            _ => 2,
        }
        .min(per);
        let mut k0 = 0;
        while k0 < per {
            let mut p16 = [_mm256_setzero_si256(); RB2];
            for k in k0..k0 + run {
                let kg = per * s + k;
                let codes = _mm256_load_si256(qa.add(32 * kg) as *const __m256i);
                for t in 0..RB2 {
                    let wv = _mm256_set1_epi32(rd32(wq.add(256 * t + 4 * kg)) as i32);
                    p16[t] = _mm256_add_epi16(p16[t], _mm256_maddubs_epi16(wv, codes));
                }
            }
            for t in 0..RB2 {
                s1[t] = _mm256_add_epi32(s1[t], _mm256_madd_epi16(sc[t], p16[t]));
            }
            k0 += run;
        }
    }
    for t in 0..RB2 {
        let m = meta.add(META2 * t);
        let dw = _mm256_set1_ps(*(m as *const f32));
        let r = if T == 2 {
            let mut c = _mm256_setzero_si256();
            for p in 0..8 {
                let sp = _mm256_set1_epi32(rd32(m.add(32 + 4 * p)) as i32);
                c = _mm256_add_epi32(c, _mm256_madd_epi16(_mm256_load_si256(bs.add(32 * p) as *const __m256i), sp));
            }
            let v = _mm256_sub_epi32(s1[t], _mm256_slli_epi32::<5>(c));
            _mm256_mul_ps(_mm256_cvtepi32_ps(v), dw)
        } else {
            let mut s2 = _mm256_setzero_si256();
            for p in 0..4 {
                let mp = _mm256_set1_epi32(rd32(m.add(16 + 4 * p)) as i32);
                s2 = _mm256_add_epi32(s2, _mm256_madd_epi16(_mm256_load_si256(bs.add(32 * p) as *const __m256i), mp));
            }
            let dm = _mm256_set1_ps(*(m.add(4) as *const f32));
            _mm256_fnmadd_ps(dm, _mm256_cvtepi32_ps(s2), _mm256_mul_ps(_mm256_cvtepi32_ps(s1[t]), dw))
        };
        let p = acc.add(t * ld);
        _mm256_store_ps(p, _mm256_fmadd_ps(r, da, _mm256_load_ps(p)));
    }
}

/// Write an AVX2 chunk's accumulators to `out[(a0 + activation) * ldo + c0 + row]`.
#[inline(always)]
unsafe fn store2(
    acc: *const f32,
    groups: usize,
    rows: usize,
    out: SyncPtr<f32>,
    ldo: usize,
    a0: usize,
    c0: usize,
    nr: usize,
) {
    for g in 0..groups {
        let valid = (rows - g * CT2).min(CT2);
        let mut r8 = 0;
        while r8 < nr {
            let n = (nr - r8).min(8);
            let mut m = [_mm256_setzero_si256(); 8];
            for (i, v) in m.iter_mut().enumerate().take(n) {
                *v = _mm256_load_si256(acc.add(((r8 + i) * groups + g) * CT2) as *const __m256i);
            }
            transpose8(&mut m);
            for (lane, v) in m.iter().enumerate().take(valid) {
                let o = out.add((a0 + g * CT2 + lane) * ldo + c0 + r8);
                if n == 8 {
                    _mm256_storeu_ps(o, _mm256_castsi256_ps(*v));
                } else {
                    let mut tmp = [0f32; 8];
                    _mm256_storeu_ps(tmp.as_mut_ptr(), _mm256_castsi256_ps(*v));
                    std::ptr::copy_nonoverlapping(tmp.as_ptr(), o, n);
                }
            }
            r8 += 8;
        }
    }
}

#[inline(always)]
unsafe fn avx2_band<const T: u8>(
    w: *const u8,
    rb: usize,
    nb: usize,
    act: *const u8,
    stride: usize,
    a0: usize,
    a1: usize,
    out: SyncPtr<f32>,
    ldo: usize,
    r0: usize,
    r1: usize,
) {
    if a1 - a0 < AVX2_MIN {
        multi::<T>(w, rb, nb, act, stride, a0, a1, out, ldo, r0, r1);
        return;
    }
    // the loops must stay in this function: closures do not get its target features
    let wk = &mut *WORK.with(|c| c.get());
    let q6 = T == 2;
    let groups = fill2(wk, act, stride, a0, a1, nb, q6);
    let (qa, da, bs) = (wk.qa.get(0), wk.da.get(0) as *const f32, wk.bs.get(0));
    let wq = wk.wq.get(RC2 * 256);
    let meta = wk.meta.get(RC2 * META2);
    let acc = wk.acc.get(RC2 * groups * CT2 * 4) as *mut f32;
    let ld = groups * CT2;
    let mut c0 = r0;
    while c0 < r1 {
        let nr = (r1 - c0).min(RC2);
        let nrp = nr.div_ceil(RB2) * RB2;
        let next = w.add((c0 + nr) * rb);
        for off in (0..(r1 - c0 - nr).min(RC2) * rb).step_by(64) {
            _mm_prefetch::<_MM_HINT_T1>(next.add(off) as *const i8);
        }
        std::ptr::write_bytes(acc, 0, nrp * ld);
        for b in 0..nb {
            unpack_rows2::<T>(wq, meta, w, rb, c0, nr, nrp, b);
            for g in 0..groups {
                let tb = g * nb + b;
                let dav = _mm256_load_ps(da.add(tb * CT2));
                let (qg, bg) = (qa.add(tb * 2048) as *const u8, bs.add(tb * bs2_bytes(q6)) as *const u8);
                let mut t = 0;
                while t < nrp {
                    band2::<T>(wq.add(256 * t), meta.add(META2 * t), qg, bg, dav, acc.add(t * ld + g * CT2), ld);
                    t += RB2;
                }
            }
        }
        store2(acc, groups, a1 - a0, out, ldo, a0, c0, nr);
        c0 += nr;
    }
}

// ================================================================ AVX-512 VNNI

/// Activation rows per lane group.
const CT: usize = 16;
/// Weight rows per band (their sums stay in registers).
const RB: usize = 8;
/// Weight rows unpacked together.
const RC: usize = 64;
/// 32-bit words of per-row weight data: d, dmin, mins at 8.., scales at 16...
const META: usize = 32;
/// Fewest activation rows for which the VNNI kernels beat the AVX2 ones.
pub const VNNI_MIN: usize = 8;

#[repr(C, align(64))]
#[derive(Clone, Copy)]
struct Line([u8; 64]);

/// A growable 64-byte-aligned scratch buffer.
#[derive(Default)]
struct Buf(Vec<Line>);

impl Buf {
    fn get(&mut self, bytes: usize) -> *mut u8 {
        let n = bytes.div_ceil(64);
        if self.0.len() < n {
            self.0.resize(n, Line([0; 64]));
        }
        self.0.as_mut_ptr() as *mut u8
    }
}

/// Per-thread scratch: activations laid out in lane groups, one chunk of unpacked
/// weights, and the chunk's accumulators.
#[derive(Default)]
struct Work {
    /// [group][block][64 groups of 4 values][16 rows][4 bytes]
    qa: Buf,
    /// [group][block][16 rows]: activation scales (0 for missing rows)
    da: Buf,
    /// [group][block]: Q4_K/Q5_K 8 x 16 f32 sums of 32 values; Q6_K 16 x 16 i32, 32 x sums of 16
    bs: Buf,
    /// [row][256]: weights in value order
    wq: Buf,
    /// [row][META]
    meta: Buf,
    /// [row][group][16]
    acc: Buf,
}

thread_local! {
    static WORK: UnsafeCell<Work> = UnsafeCell::new(Work::default());
}

/// Transpose a 16x16 matrix of 32-bit words held in 16 vectors.
#[inline(always)]
unsafe fn transpose16(r: &mut [__m512i; 16]) {
    let mut t = [_mm512_setzero_si512(); 16];
    for i in 0..8 {
        t[2 * i] = _mm512_unpacklo_epi32(r[2 * i], r[2 * i + 1]);
        t[2 * i + 1] = _mm512_unpackhi_epi32(r[2 * i], r[2 * i + 1]);
    }
    for i in 0..4 {
        let (a, b, c, d) = (t[4 * i], t[4 * i + 1], t[4 * i + 2], t[4 * i + 3]);
        r[4 * i] = _mm512_unpacklo_epi64(a, c);
        r[4 * i + 1] = _mm512_unpackhi_epi64(a, c);
        r[4 * i + 2] = _mm512_unpacklo_epi64(b, d);
        r[4 * i + 3] = _mm512_unpackhi_epi64(b, d);
    }
    for i in 0..2 {
        for j in 0..4 {
            let (a, b) = (r[8 * i + j], r[8 * i + 4 + j]);
            t[8 * i + j] = _mm512_shuffle_i32x4::<0x88>(a, b);
            t[8 * i + 4 + j] = _mm512_shuffle_i32x4::<0xdd>(a, b);
        }
    }
    for j in 0..8 {
        let (a, b) = (t[j], t[8 + j]);
        r[j] = _mm512_shuffle_i32x4::<0x88>(a, b);
        r[8 + j] = _mm512_shuffle_i32x4::<0xdd>(a, b);
    }
}

/// Bytes of block sums per (group, block).
const fn bs_bytes(q6: bool) -> usize {
    if q6 {
        1024
    } else {
        512
    }
}

/// Lay out activation rows `a0..a1` in lane groups; returns the number of groups.
#[inline(always)]
unsafe fn fill(wk: &mut Work, act: *const u8, stride: usize, a0: usize, a1: usize, nb: usize, q6: bool) -> usize {
    let rows = a1 - a0;
    let groups = rows.div_ceil(CT);
    let n = groups * nb;
    let qa = wk.qa.get(n * 4096);
    let da = wk.da.get(n * 64) as *mut f32;
    let bs = wk.bs.get(n * bs_bytes(q6));
    let zero = _mm512_setzero_si512();
    for g in 0..groups {
        let valid = (rows - g * CT).min(CT);
        let base = act.add((a0 + g * CT) * stride);
        for b in 0..nb {
            let tb = g * nb + b;
            for quarter in 0..4 {
                let mut m = [zero; 16];
                for (c, v) in m.iter_mut().enumerate().take(valid) {
                    *v = _mm512_loadu_si512(base.add(c * stride + b * 292 + 4 + 64 * quarter) as *const _);
                }
                transpose16(&mut m);
                let dst = qa.add(tb * 4096 + quarter * 1024);
                for (k, v) in m.iter().enumerate() {
                    _mm512_store_si512(dst.add(64 * k) as *mut _, *v);
                }
            }
            let mut m = [zero; 16];
            for (c, v) in m.iter_mut().enumerate().take(valid) {
                *v = _mm512_cvtepi16_epi32(_mm256_loadu_si256(base.add(c * stride + b * 292 + 260) as *const __m256i));
            }
            transpose16(&mut m);
            let o = bs.add(tb * bs_bytes(q6));
            if q6 {
                for (j, v) in m.iter().enumerate() {
                    _mm512_store_si512(o.add(64 * j) as *mut _, _mm512_slli_epi32::<5>(*v));
                }
            } else {
                for s in 0..8 {
                    let v = _mm512_cvtepi32_ps(_mm512_add_epi32(m[2 * s], m[2 * s + 1]));
                    _mm512_store_ps(o.add(64 * s) as *mut f32, v);
                }
            }
            let d = da.add(tb * CT);
            for c in 0..CT {
                *d.add(c) = if c < valid { rdf32(base.add(c * stride + b * 292)) } else { 0.0 };
            }
        }
    }
    groups
}

/// The 256 weights of one block in value order (Q4_K `T`=0, Q5_K 1, Q6_K 2), as bytes.
#[inline(always)]
unsafe fn unpack_bytes<const T: u8>(o: *mut u8, x: *const u8) {
    let m4 = _mm256_set1_epi8(0xf);
    if T == 2 {
        for h in 0..2 {
            let b1 = _mm256_loadu_si256(x.add(64 * h) as *const __m256i);
            let b2 = _mm256_loadu_si256(x.add(64 * h + 32) as *const __m256i);
            let hb = _mm256_loadu_si256(x.add(128 + 32 * h) as *const __m256i);
            let h0 = _mm256_slli_epi16::<4>(_mm256_and_si256(hb, _mm256_set1_epi8(3)));
            let h1 = _mm256_slli_epi16::<2>(_mm256_and_si256(hb, _mm256_set1_epi8(12)));
            let h2 = _mm256_and_si256(hb, _mm256_set1_epi8(48));
            let h3 = _mm256_srli_epi16::<2>(_mm256_and_si256(hb, _mm256_set1_epi8(-64)));
            let p = o.add(128 * h) as *mut __m256i;
            _mm256_store_si256(p, _mm256_or_si256(_mm256_and_si256(b1, m4), h0));
            _mm256_store_si256(p.add(1), _mm256_or_si256(_mm256_and_si256(b2, m4), h1));
            _mm256_store_si256(p.add(2), _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16::<4>(b1), m4), h2));
            _mm256_store_si256(p.add(3), _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16::<4>(b2), m4), h3));
        }
    } else if T == 0 {
        for j in 0..4 {
            let bits = _mm256_loadu_si256(x.add(16 + 32 * j) as *const __m256i);
            let p = o.add(64 * j) as *mut __m256i;
            _mm256_store_si256(p, _mm256_and_si256(bits, m4));
            _mm256_store_si256(p.add(1), _mm256_and_si256(_mm256_srli_epi16::<4>(bits), m4));
        }
    } else {
        let one = _mm256_set1_epi8(1);
        let hbits = _mm256_loadu_si256(x.add(16) as *const __m256i);
        for j in 0..4 {
            let bits = _mm256_loadu_si256(x.add(48 + 32 * j) as *const __m256i);
            let h0 = _mm256_and_si256(_mm256_srl_epi16(hbits, _mm_cvtsi32_si128(2 * j as i32)), one);
            let h1 = _mm256_and_si256(_mm256_srl_epi16(hbits, _mm_cvtsi32_si128(2 * j as i32 + 1)), one);
            let p = o.add(64 * j) as *mut __m256i;
            _mm256_store_si256(p, _mm256_or_si256(_mm256_and_si256(bits, m4), _mm256_slli_epi16::<4>(h0)));
            _mm256_store_si256(
                p.add(1),
                _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16::<4>(bits), m4), _mm256_slli_epi16::<4>(h1)),
            );
        }
    }
}

/// Unpack block `b` of weight rows `c0..c0+nr` (Q4_K `T`=0, Q5_K 1, Q6_K 2) into the
/// chunk buffers, zeroing rows `nr..nrp`.
#[inline(always)]
unsafe fn unpack_rows<const T: u8>(
    wq: *mut u8,
    meta: *mut f32,
    w: *const u8,
    rb: usize,
    c0: usize,
    nr: usize,
    nrp: usize,
    b: usize,
) {
    let bsz = [144, 176, 210][T as usize];
    for i in 0..nrp {
        let o = wq.add(256 * i);
        let m = meta.add(META * i);
        if i >= nr {
            std::ptr::write_bytes(o, 0, 256);
            std::ptr::write_bytes(m, 0, META);
            continue;
        }
        let x = w.add((c0 + i) * rb + b * bsz);
        unpack_bytes::<T>(o, x);
        if T == 2 {
            *m = f16_to_f32(rd16(x.add(208)));
            let sc = m.add(16) as *mut i32;
            for g in 0..16 {
                *sc.add(g) = *(x.add(192 + g) as *const i8) as i32;
            }
        } else {
            *m = f16_to_f32(rd16(x));
            *m.add(1) = f16_to_f32(rd16(x.add(2)));
            let u = k4_scales_mins(x.add(4));
            let sm: [u8; 16] = std::mem::transmute(u);
            for s in 0..8 {
                *m.add(8 + s) = sm[8 + s] as f32;
                if T == 0 {
                    *m.add(16 + s) = sm[s] as f32;
                } else {
                    *(m.add(16 + s) as *mut i32) = sm[s] as i32;
                }
            }
        }
    }
}

/// Integer sums of `n` groups of 4 values starting at `kg0`, for 8 weight rows and 16 lanes.
#[inline(always)]
unsafe fn dp<const N: usize>(wq: *const u8, qa: *const u8, kg0: usize) -> [__m512i; RB] {
    let mut a = [_mm512_setzero_si512(); RB];
    for k in 0..N {
        let kg = kg0 + k;
        let codes = _mm512_load_si512(qa.add(64 * kg) as *const _);
        for (t, at) in a.iter_mut().enumerate() {
            let wv = _mm512_set1_epi32(rd32(wq.add(256 * t + 4 * kg)) as i32);
            *at = _mm512_dpbusd_epi32(*at, wv, codes);
        }
    }
    a
}

/// `s2 = sum_s min[s] * bsum[s]` for one weight row (exact: every partial sum < 2^24).
#[inline(always)]
unsafe fn mins_sum(m: *const f32, bs: *const f32) -> __m512 {
    let mut s2 = _mm512_setzero_ps();
    for s in 0..8 {
        s2 = _mm512_fmadd_ps(_mm512_set1_ps(*m.add(8 + s)), _mm512_load_ps(bs.add(16 * s)), s2);
    }
    s2
}

/// The float step for one weight row and 16 activation rows.
#[inline(always)]
unsafe fn finish(s1: __m512, s2: Option<__m512>, m: *const f32, da: __m512, p: *mut f32) {
    let mut r = _mm512_mul_ps(s1, _mm512_set1_ps(*m));
    if let Some(s2) = s2 {
        r = _mm512_fnmadd_ps(_mm512_set1_ps(*m.add(1)), s2, r);
    }
    _mm512_store_ps(p, _mm512_fmadd_ps(r, da, _mm512_load_ps(p)));
}

/// 8 weight rows (one block, unpacked) times 16 activation rows.
#[inline(always)]
unsafe fn band<const T: u8>(
    wq: *const u8,
    meta: *const f32,
    qa: *const u8,
    bs: *const u8,
    da: __m512,
    acc: *mut f32,
    ld: usize,
) {
    if T == 0 {
        // scaled sub-block sums of each half block, in floats (exact, see the top)
        let mut half = [[_mm512_setzero_ps(); RB]; 2];
        for (h, f) in half.iter_mut().enumerate() {
            for s in 4 * h..4 * h + 4 {
                let a = dp::<8>(wq, qa, 8 * s);
                for t in 0..RB {
                    let c = _mm512_set1_ps(*meta.add(META * t + 16 + s));
                    f[t] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(a[t]), c, f[t]);
                }
            }
        }
        for t in 0..RB {
            let m = meta.add(META * t);
            let s1 = _mm512_add_ps(half[0][t], half[1][t]);
            finish(s1, Some(mins_sum(m, bs as *const f32)), m, da, acc.add(t * ld));
        }
    } else if T == 1 {
        let mut s1 = [_mm512_setzero_si512(); RB];
        for s in 0..8 {
            let a = dp::<8>(wq, qa, 8 * s);
            for t in 0..RB {
                let c = _mm512_set1_epi32(*(meta.add(META * t + 16 + s) as *const i32));
                s1[t] = _mm512_add_epi32(s1[t], _mm512_mullo_epi32(a[t], c));
            }
        }
        for t in 0..RB {
            let m = meta.add(META * t);
            finish(_mm512_cvtepi32_ps(s1[t]), Some(mins_sum(m, bs as *const f32)), m, da, acc.add(t * ld));
        }
    } else {
        let mut s1 = [_mm512_setzero_si512(); RB];
        for g in 0..16 {
            let a = dp::<4>(wq, qa, 4 * g);
            let off = _mm512_load_si512(bs.add(64 * g) as *const _);
            for t in 0..RB {
                let c = _mm512_set1_epi32(*(meta.add(META * t + 16 + g) as *const i32));
                s1[t] = _mm512_add_epi32(s1[t], _mm512_mullo_epi32(_mm512_sub_epi32(a[t], off), c));
            }
        }
        for t in 0..RB {
            finish(_mm512_cvtepi32_ps(s1[t]), None, meta.add(META * t), da, acc.add(t * ld));
        }
    }
}

/// Write a chunk's accumulators to `out[(a0 + activation) * ldo + c0 + row]`.
#[inline(always)]
unsafe fn store(
    acc: *const f32,
    groups: usize,
    rows: usize,
    out: SyncPtr<f32>,
    ldo: usize,
    a0: usize,
    c0: usize,
    nr: usize,
) {
    for g in 0..groups {
        let valid = (rows - g * CT).min(CT);
        let mut r16 = 0;
        while r16 < nr {
            let n = (nr - r16).min(16);
            let mut m = [_mm512_setzero_si512(); 16];
            for (i, v) in m.iter_mut().enumerate().take(n) {
                *v = _mm512_load_si512(acc.add(((r16 + i) * groups + g) * CT) as *const _);
            }
            transpose16(&mut m);
            let mask: __mmask16 = if n == 16 { 0xffff } else { (1u16 << n) - 1 };
            for (lane, v) in m.iter().enumerate().take(valid) {
                _mm512_mask_storeu_ps(out.add((a0 + g * CT + lane) * ldo + c0 + r16), mask, _mm512_castsi512_ps(*v));
            }
            r16 += 16;
        }
    }
}

#[inline(always)]
unsafe fn vnni<const T: u8>(
    w: *const u8,
    rb: usize,
    nb: usize,
    act: *const u8,
    stride: usize,
    a0: usize,
    a1: usize,
    out: SyncPtr<f32>,
    ldo: usize,
    r0: usize,
    r1: usize,
) {
    if a1 - a0 < VNNI_MIN {
        multi::<T>(w, rb, nb, act, stride, a0, a1, out, ldo, r0, r1);
        return;
    }
    // the loops must stay in this function: closures do not get its target features
    let wk = &mut *WORK.with(|c| c.get());
    let q6 = T == 2;
    let groups = fill(wk, act, stride, a0, a1, nb, q6);
    let (qa, da, bs) = (wk.qa.get(0), wk.da.get(0) as *const f32, wk.bs.get(0));
    let wq = wk.wq.get(RC * 256);
    let meta = wk.meta.get(RC * META * 4) as *mut f32;
    let acc = wk.acc.get(RC * groups * CT * 4) as *mut f32;
    let ld = groups * CT;
    let mut c0 = r0;
    while c0 < r1 {
        let nr = (r1 - c0).min(RC);
        let nrp = nr.div_ceil(RB) * RB;
        // ask for the next chunk's weights while this one is computed
        let next = w.add((c0 + nr) * rb);
        for off in (0..(r1 - c0 - nr).min(RC) * rb).step_by(64) {
            _mm_prefetch::<_MM_HINT_T1>(next.add(off) as *const i8);
        }
        std::ptr::write_bytes(acc, 0, nrp * ld);
        for b in 0..nb {
            unpack_rows::<T>(wq, meta, w, rb, c0, nr, nrp, b);
            for g in 0..groups {
                let tb = g * nb + b;
                let dav = _mm512_load_ps(da.add(tb * CT));
                let (qg, bg) = (qa.add(tb * 4096) as *const u8, bs.add(tb * bs_bytes(q6)) as *const u8);
                let mut t = 0;
                while t < nrp {
                    band::<T>(wq.add(256 * t), meta.add(META * t), qg, bg, dav, acc.add(t * ld + g * CT), ld);
                    t += RB;
                }
            }
        }
        store(acc, groups, a1 - a0, out, ldo, a0, c0, nr);
        c0 += nr;
    }
}

kernel!(
    /// Rows `r0..r1` of a Q4_K matrix times activations `a0..a1` (Q8_K rows `stride` bytes apart).
    gemm_q4_k,
    "avx2,fma,f16c",
    avx2_band::<0>
);
kernel!(gemm_q5_k, "avx2,fma,f16c", avx2_band::<1>);
kernel!(gemm_q6_k, "avx2,fma,f16c", avx2_band::<2>);

kernel!(
    /// Q4_K rows `r0..r1` times activations `a0..a1` on AVX-512 VNNI (AVX2 for small batches).
    gemm_q4_k_vnni,
    "avx512f,avx512bw,avx512vl,avx512vnni,avx512dq,avx2,fma,f16c",
    vnni::<0>
);
kernel!(gemm_q5_k_vnni, "avx512f,avx512bw,avx512vl,avx512vnni,avx512dq,avx2,fma,f16c", vnni::<1>);
kernel!(gemm_q6_k_vnni, "avx512f,avx512bw,avx512vl,avx512vnni,avx512dq,avx2,fma,f16c", vnni::<2>);
