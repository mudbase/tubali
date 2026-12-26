//! Matrix products for batches of activations: each weight block is unpacked once and
//! used for many activation rows, instead of once per (row, activation) pair.
//!
//! Every result is computed with exactly the operations of the single-row kernels in
//! `avx2.rs`, in the same order, so the output is bit-for-bit identical whichever path
//! runs. That keeps a request's results independent of what else is in its batch.
//! (The K-quants have their own file, `kq.rs`.)
//!
//! The VNNI versions use fused instructions, but every 32-bit lane ends up holding
//! exactly the integer sum the AVX2 kernel's lane holds (integer arithmetic is exact),
//! and the float steps are the same per lane, so they agree too.

use super::avx2::hsum_ps;
use super::scalar::{rd16, rdf32};
use crate::f16::f16_to_f32;
use crate::pool::SyncPtr;
#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;

/// Activations handled per pass; their accumulators live on the stack.
const TMAX: usize = 32;

/// The signature every batch kernel shares: weight rows `r0..r1` (`rb` bytes each, `nb`
/// blocks) times activation rows `a0..a1` (`stride` bytes apart), into `out[t*ldo + r]`.
pub type GemmFn = unsafe fn(*const u8, usize, usize, *const u8, usize, usize, usize, SyncPtr<f32>, usize, usize, usize);

#[inline(always)]
unsafe fn join(lo: __m256i, hi: __m256i) -> __m512i {
    _mm512_inserti64x4::<1>(_mm512_castsi256_si512(lo), hi)
}

#[inline(always)]
unsafe fn join_ps(lo: __m256, hi: __m256) -> __m512 {
    _mm512_insertf32x8::<1>(_mm512_castps256_ps512(lo), hi)
}

// ---------------------------------------------------------------- Q8_0 and Q4_0
//
// The single-row kernels add even blocks into one accumulator and odd blocks into
// another. The VNNI versions take two blocks per 512-bit step, the even one in the low
// half and the odd one in the high half: each half then sees exactly the operations of
// the matching AVX2 accumulator.

/// Q8_0 weight block `i` of a row: its scale and 32 signed weights.
#[inline(always)]
unsafe fn q8_0_block(wr: *const u8, i: usize) -> (f32, __m256i) {
    let x = wr.add(i * 34);
    (f16_to_f32(rd16(x)), _mm256_loadu_si256(x.add(2) as *const __m256i))
}

/// Q4_0 weight block `i` of a row: its scale and 32 weights minus 8, as signed bytes.
#[inline(always)]
unsafe fn q4_0_block(wr: *const u8, i: usize) -> (f32, __m256i) {
    let x = wr.add(i * 18);
    let tmp = _mm_loadu_si128(x.add(2) as *const __m128i);
    let qx = _mm256_sub_epi8(
        _mm256_and_si256(_mm256_set_m128i(_mm_srli_epi16(tmp, 4), tmp), _mm256_set1_epi8(0x0f)),
        _mm256_set1_epi8(8),
    );
    (f16_to_f32(rd16(x)), qx)
}

/// Block kinds of the 32-value formats: Q8_0, Q4_0, IQ4_NL, MXFP4.
const K_Q8_0: u8 = 0;
const K_Q4_0: u8 = 1;
const K_IQ4_NL: u8 = 2;
const K_MXFP4: u8 = 3;
const K_Q5_0: u8 = 4;

/// Weight block `i` of a row of kind `K`: its scale and 32 signed weights.
#[inline(always)]
unsafe fn block<const K: u8>(wr: *const u8, i: usize) -> (f32, __m256i) {
    match K {
        K_Q8_0 => q8_0_block(wr, i),
        K_Q4_0 => q4_0_block(wr, i),
        K_Q5_0 => {
            let x = wr.add(i * 22);
            (f16_to_f32(rd16(x)), super::avx2::q5_0_values(x))
        }
        K_IQ4_NL => {
            let x = wr.add(i * 18);
            let t = _mm_loadu_si128(super::scalar::KVALUES_IQ4NL.as_ptr() as *const __m128i);
            (f16_to_f32(rd16(x)), super::avx2::table_nibbles(x.add(2), t))
        }
        _ => {
            let x = wr.add(i * 17);
            let t = _mm_loadu_si128(super::scalar::KVALUES_MXFP4.as_ptr() as *const __m128i);
            (super::scalar::e8m0_half(*x), super::avx2::table_nibbles(x.add(1), t))
        }
    }
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn gemm_q0_avx2<const K: u8>(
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
    let ones = _mm256_set1_epi16(1);
    let mut acc0 = [_mm256_setzero_ps(); TMAX];
    let mut acc1 = [_mm256_setzero_ps(); TMAX];
    let mut ahead = super::Prefetch::new(w, r0 * rb, r1 * rb);
    for r in r0..r1 {
        ahead.up_to((r + 1) * rb);
        let wr = w.add(r * rb);
        let mut t0 = a0;
        while t0 < a1 {
            let t1 = (t0 + TMAX).min(a1);
            let n = t1 - t0;
            acc0[..n].fill(_mm256_setzero_ps());
            acc1[..n].fill(_mm256_setzero_ps());
            for i in 0..nb {
                let (dw, qx) = block::<K>(wr, i);
                let ax = _mm256_sign_epi8(qx, qx);
                let accs = if i & 1 == 0 { &mut acc0 } else { &mut acc1 };
                for t in 0..n {
                    let y = act.add((t0 + t) * stride + i * 40);
                    let d = _mm256_set1_ps(dw * rdf32(y));
                    let qy = _mm256_loadu_si256(y.add(8) as *const __m256i);
                    let dot = _mm256_maddubs_epi16(ax, _mm256_sign_epi8(qy, qx));
                    let s = _mm256_cvtepi32_ps(_mm256_madd_epi16(ones, dot));
                    accs[t] = _mm256_fmadd_ps(d, s, accs[t]);
                }
            }
            for t in 0..n {
                *out.add((t0 + t) * ldo + r) = hsum_ps(_mm256_add_ps(acc0[t], acc1[t]));
            }
            t0 = t1;
        }
    }
}

#[target_feature(enable = "avx2,fma,f16c")]
#[allow(clippy::too_many_arguments)]
pub unsafe fn gemm_q8_0(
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
    gemm_q0_avx2::<K_Q8_0>(w, rb, nb, act, stride, a0, a1, out, ldo, r0, r1)
}

#[target_feature(enable = "avx2,fma,f16c")]
#[allow(clippy::too_many_arguments)]
pub unsafe fn gemm_q4_0(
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
    gemm_q0_avx2::<K_Q4_0>(w, rb, nb, act, stride, a0, a1, out, ldo, r0, r1)
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn gemm_q0_vnni<const K: u8>(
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
    let mut acc = [_mm512_setzero_ps(); TMAX];
    let zero = _mm512_setzero_si512();
    let mut ahead = super::Prefetch::new(w, r0 * rb, r1 * rb);
    for r in r0..r1 {
        ahead.up_to((r + 1) * rb);
        let wr = w.add(r * rb);
        let mut t0 = a0;
        while t0 < a1 {
            let t1 = (t0 + TMAX).min(a1);
            let n = t1 - t0;
            acc[..n].fill(_mm512_setzero_ps());
            let mut i = 0;
            while i + 2 <= nb {
                let (dw0, qx0) = block::<K>(wr, i);
                let (dw1, qx1) = block::<K>(wr, i + 1);
                let qx = join(qx0, qx1);
                // |x| as unsigned bytes and y with x's sign: the products sign(y, x) * |x|
                let neg = _mm512_movepi8_mask(qx);
                let ax = _mm512_abs_epi8(qx);
                for t in 0..n {
                    let y0 = act.add((t0 + t) * stride + i * 40);
                    let y1 = y0.add(40);
                    let qy = join(
                        _mm256_loadu_si256(y0.add(8) as *const __m256i),
                        _mm256_loadu_si256(y1.add(8) as *const __m256i),
                    );
                    let sy = _mm512_mask_sub_epi8(qy, neg, zero, qy);
                    let dot = _mm512_dpbusd_epi32(zero, ax, sy);
                    let d = join_ps(_mm256_set1_ps(dw0 * rdf32(y0)), _mm256_set1_ps(dw1 * rdf32(y1)));
                    acc[t] = _mm512_fmadd_ps(d, _mm512_cvtepi32_ps(dot), acc[t]);
                }
                i += 2;
            }
            if i < nb {
                // an odd number of blocks: the last one (even) goes to the low half
                let (dw, qx) = block::<K>(wr, i);
                let ax = _mm256_sign_epi8(qx, qx);
                for t in 0..n {
                    let y = act.add((t0 + t) * stride + i * 40);
                    let d = _mm256_set1_ps(dw * rdf32(y));
                    let qy = _mm256_loadu_si256(y.add(8) as *const __m256i);
                    let dot = _mm256_dpbusd_epi32(_mm256_setzero_si256(), ax, _mm256_sign_epi8(qy, qx));
                    let lo = _mm256_fmadd_ps(d, _mm256_cvtepi32_ps(dot), _mm512_castps512_ps256(acc[t]));
                    acc[t] = _mm512_insertf32x8::<0>(acc[t], lo);
                }
            }
            for t in 0..n {
                let lo = _mm512_castps512_ps256(acc[t]);
                let hi = _mm512_extractf32x8_ps::<1>(acc[t]);
                *out.add((t0 + t) * ldo + r) = hsum_ps(_mm256_add_ps(lo, hi));
            }
            t0 = t1;
        }
    }
}

#[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,avx512vnni,avx2,fma,f16c")]
#[allow(clippy::too_many_arguments)]
pub unsafe fn gemm_q8_0_vnni(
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
    gemm_q0_vnni::<K_Q8_0>(w, rb, nb, act, stride, a0, a1, out, ldo, r0, r1)
}

#[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,avx512vnni,avx2,fma,f16c")]
#[allow(clippy::too_many_arguments)]
pub unsafe fn gemm_q4_0_vnni(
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
    gemm_q0_vnni::<K_Q4_0>(w, rb, nb, act, stride, a0, a1, out, ldo, r0, r1)
}

#[target_feature(enable = "avx2,fma,f16c")]
#[allow(clippy::too_many_arguments)]
pub unsafe fn gemm_iq4_nl(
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
    gemm_q0_avx2::<K_IQ4_NL>(w, rb, nb, act, stride, a0, a1, out, ldo, r0, r1)
}

#[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,avx512vnni,avx2,fma,f16c")]
#[allow(clippy::too_many_arguments)]
pub unsafe fn gemm_iq4_nl_vnni(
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
    gemm_q0_vnni::<K_IQ4_NL>(w, rb, nb, act, stride, a0, a1, out, ldo, r0, r1)
}

#[target_feature(enable = "avx2,fma,f16c")]
#[allow(clippy::too_many_arguments)]
pub unsafe fn gemm_mxfp4(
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
    gemm_q0_avx2::<K_MXFP4>(w, rb, nb, act, stride, a0, a1, out, ldo, r0, r1)
}

#[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,avx512vnni,avx2,fma,f16c")]
#[allow(clippy::too_many_arguments)]
pub unsafe fn gemm_mxfp4_vnni(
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
    gemm_q0_vnni::<K_MXFP4>(w, rb, nb, act, stride, a0, a1, out, ldo, r0, r1)
}

#[target_feature(enable = "avx2,fma,f16c")]
#[allow(clippy::too_many_arguments)]
pub unsafe fn gemm_q5_0(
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
    gemm_q0_avx2::<K_Q5_0>(w, rb, nb, act, stride, a0, a1, out, ldo, r0, r1)
}

#[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,avx512vnni,avx2,fma,f16c")]
#[allow(clippy::too_many_arguments)]
pub unsafe fn gemm_q5_0_vnni(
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
    gemm_q0_vnni::<K_Q5_0>(w, rb, nb, act, stride, a0, a1, out, ldo, r0, r1)
}
