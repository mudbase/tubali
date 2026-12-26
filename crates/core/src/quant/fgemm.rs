//! Batches of float weights (F32, F16, BF16) times f32 activations, with AVX-512.
//!
//! Each (row, token) result is `scalar::dot_float` bit for bit: per 32 values, lanes
//! 0..16 and 16..32 are fused-multiply-added into two vectors (the definition's four
//! accumulators of eight lanes), which are added as `(a0 + a1) + (a2 + a3)` and summed in
//! the definition's order at the end. The weights are converted once per 32 values and used
//! for six tokens; two rows share each token's loads.

#![allow(clippy::missing_safety_doc, clippy::too_many_arguments)]

use crate::pool::SyncPtr;
use std::arch::x86_64::*;

pub const F32W: u8 = 0;
pub const F16W: u8 = 1;
pub const BF16W: u8 = 2;

/// Rows per block: their weights stay in L2 while every token goes past them.
const ROWS_PER_BLOCK: usize = 64;

#[inline]
#[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,avx2,fma,f16c")]
unsafe fn bf16x16(q: *const u8) -> __m512 {
    _mm512_castsi512_ps(_mm512_slli_epi32::<16>(_mm512_cvtepu16_epi32(_mm256_loadu_si256(q as *const __m256i))))
}

#[inline]
#[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,avx2,fma,f16c")]
unsafe fn load_w<const KIND: u8>(p: *const u8, i: usize) -> (__m512, __m512) {
    match KIND {
        F32W => {
            let p = p as *const f32;
            (_mm512_loadu_ps(p.add(i)), _mm512_loadu_ps(p.add(i + 16)))
        }
        F16W => (
            _mm512_cvtph_ps(_mm256_loadu_si256(p.add(2 * i) as *const __m256i)),
            _mm512_cvtph_ps(_mm256_loadu_si256(p.add(2 * i + 32) as *const __m256i)),
        ),
        _ => (bf16x16(p.add(2 * i)), bf16x16(p.add(2 * i + 32))),
    }
}

/// `((v0 + v4) + (v2 + v6)) + ((v1 + v5) + (v3 + v7))` of `v = (a0 + a1) + (a2 + a3)`, with
/// `z0 = [a0 | a1]` and `z1 = [a2 | a3]`.
#[inline]
#[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,avx2,fma,f16c")]
unsafe fn reduce(z0: __m512, z1: __m512) -> f32 {
    let a = _mm256_add_ps(_mm512_castps512_ps256(z0), _mm512_extractf32x8_ps::<1>(z0));
    let b = _mm256_add_ps(_mm512_castps512_ps256(z1), _mm512_extractf32x8_ps::<1>(z1));
    let v = _mm256_add_ps(a, b);
    let s = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps::<1>(v));
    let s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    let s = _mm_add_ss(s, _mm_movehdup_ps(s));
    _mm_cvtss_f32(s)
}

/// R rows (1 or 2) times T tokens (1..=6) from row `r` and token `t`.
#[inline]
#[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,avx2,fma,f16c")]
unsafe fn tile<const KIND: u8, const R: usize, const T: usize>(
    w: *const u8,
    rb: usize,
    n: usize,
    act: *const u8,
    stride: usize,
    out: SyncPtr<f32>,
    ldo: usize,
    r: usize,
    t: usize,
) {
    let mut acc = [[[_mm512_setzero_ps(); 2]; T]; R];
    let mut wr = [w; R];
    for (k, p) in wr.iter_mut().enumerate() {
        *p = w.add((r + k) * rb);
    }
    let mut ar = [act as *const f32; T];
    for (k, p) in ar.iter_mut().enumerate() {
        *p = act.add((t + k) * stride) as *const f32;
    }
    let mut i = 0;
    while i < n {
        let mut ws = [(_mm512_setzero_ps(), _mm512_setzero_ps()); R];
        for (k, x) in ws.iter_mut().enumerate() {
            *x = load_w::<KIND>(wr[k], i);
        }
        for (tt, &a) in ar.iter().enumerate() {
            let x0 = _mm512_loadu_ps(a.add(i));
            let x1 = _mm512_loadu_ps(a.add(i + 16));
            for k in 0..R {
                acc[k][tt][0] = _mm512_fmadd_ps(ws[k].0, x0, acc[k][tt][0]);
                acc[k][tt][1] = _mm512_fmadd_ps(ws[k].1, x1, acc[k][tt][1]);
            }
        }
        i += 32;
    }
    for (k, ak) in acc.iter().enumerate() {
        for (tt, z) in ak.iter().enumerate() {
            *out.add((t + tt) * ldo + r + k) = reduce(z[0], z[1]);
        }
    }
}

#[inline]
#[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,avx2,fma,f16c")]
unsafe fn tokens<const KIND: u8, const R: usize>(
    w: *const u8,
    rb: usize,
    n: usize,
    act: *const u8,
    stride: usize,
    out: SyncPtr<f32>,
    ldo: usize,
    r: usize,
    t: usize,
    left: usize,
) {
    match left {
        1 => tile::<KIND, R, 1>(w, rb, n, act, stride, out, ldo, r, t),
        2 => tile::<KIND, R, 2>(w, rb, n, act, stride, out, ldo, r, t),
        3 => tile::<KIND, R, 3>(w, rb, n, act, stride, out, ldo, r, t),
        4 => tile::<KIND, R, 4>(w, rb, n, act, stride, out, ldo, r, t),
        5 => tile::<KIND, R, 5>(w, rb, n, act, stride, out, ldo, r, t),
        _ => tile::<KIND, R, 6>(w, rb, n, act, stride, out, ldo, r, t),
    }
}

/// `out[t * ldo + r] = dot_float(w[r], act[t])` for rows `r0..r1` and tokens `a0..a1`
/// (`n`, the row length, a multiple of 32).
#[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,avx2,fma,f16c")]
pub unsafe fn gemm_float<const KIND: u8>(
    w: *const u8,
    rb: usize,
    n: usize,
    act: *const u8,
    stride: usize,
    a0: usize,
    a1: usize,
    out: SyncPtr<f32>,
    ldo: usize,
    r0: usize,
    r1: usize,
) {
    debug_assert!(n % 32 == 0);
    let mut b0 = r0;
    while b0 < r1 {
        let b1 = (b0 + ROWS_PER_BLOCK).min(r1);
        let mut t = a0;
        while t < a1 {
            let left = (a1 - t).min(6);
            let mut r = b0;
            while r + 2 <= b1 {
                tokens::<KIND, 2>(w, rb, n, act, stride, out, ldo, r, t, left);
                r += 2;
            }
            if r < b1 {
                tokens::<KIND, 1>(w, rb, n, act, stride, out, ldo, r, t, left);
            }
            t += left;
        }
        b0 = b1;
    }
}

/// The GemmFn shape for each weight type.
pub unsafe fn gemm_f32(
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
    gemm_float::<F32W>(w, rb, nb, act, stride, a0, a1, out, ldo, r0, r1)
}
pub unsafe fn gemm_f16(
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
    gemm_float::<F16W>(w, rb, nb, act, stride, a0, a1, out, ldo, r0, r1)
}
pub unsafe fn gemm_bf16(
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
    gemm_float::<BF16W>(w, rb, nb, act, stride, a0, a1, out, ldo, r0, r1)
}
