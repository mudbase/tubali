//! Matrix products for batches of activations: each weight block is unpacked once and
//! used for many activation rows, instead of once per (row, activation) pair.
//!
//! Every result is computed with exactly the operations of the single-row kernels in
//! `avx2.rs`, in the same order, so the output is bit-for-bit identical whichever path
//! runs. That keeps a request's results independent of what else is in its batch.

use super::avx2::{hsum_ps, k4_unpack, scale_shuffle_q6, shuffle_k4};
use super::scalar::{rd16, rdf32};
use crate::f16::f16_to_f32;
use crate::pool::SyncPtr;
#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;

/// Activations handled per pass; their accumulators live on the stack.
const TMAX: usize = 64;

/// Rows `r0..r1` of a Q4_K matrix times activations `a0..a1` (Q8_K rows `stride` bytes apart).
#[target_feature(enable = "avx2,fma,f16c")]
#[allow(clippy::too_many_arguments)]
pub unsafe fn gemm_q4_k(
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
    let m4 = _mm256_set1_epi8(0xf);
    let mut acc = [_mm256_setzero_ps(); TMAX];
    let mut acc_m = [_mm_setzero_ps(); TMAX];
    let mut ql = [_mm256_setzero_si256(); 4];
    let mut qh = [_mm256_setzero_si256(); 4];
    let mut sl = [_mm256_setzero_si256(); 4];
    let mut sh = [_mm256_setzero_si256(); 4];
    let mut ahead = super::Prefetch::new(w, r0 * rb, r1 * rb);
    for r in r0..r1 {
        ahead.up_to((r + 1) * rb);
        let wr = w.add(r * rb);
        let mut t0 = a0;
        while t0 < a1 {
            let t1 = (t0 + TMAX).min(a1);
            let n = t1 - t0;
            acc[..n].fill(_mm256_setzero_ps());
            acc_m[..n].fill(_mm_setzero_ps());
            for i in 0..nb {
                let x = wr.add(i * 144);
                let dw = f16_to_f32(rd16(x));
                let dminw = f16_to_f32(rd16(x.add(2)));
                let mins_and_scales = k4_unpack(x.add(4));
                let mins = _mm256_extracti128_si256::<1>(mins_and_scales);
                let sc128 = _mm256_extracti128_si256::<0>(mins_and_scales);
                let scales = _mm256_set_m128i(sc128, sc128);
                for j in 0..4 {
                    sl[j] = _mm256_shuffle_epi8(scales, shuffle_k4(2 * j));
                    sh[j] = _mm256_shuffle_epi8(scales, shuffle_k4(2 * j + 1));
                    let bits = _mm256_loadu_si256(x.add(16 + 32 * j) as *const __m256i);
                    ql[j] = _mm256_and_si256(bits, m4);
                    qh[j] = _mm256_and_si256(_mm256_srli_epi16(bits, 4), m4);
                }
                for t in 0..n {
                    let y = act.add((t0 + t) * stride + i * 292);
                    let yd = rdf32(y);
                    let d = yd * dw;
                    let dmin = -yd * dminw;
                    let q8sums = _mm256_loadu_si256(y.add(260) as *const __m256i);
                    let q8s =
                        _mm_hadd_epi16(_mm256_extracti128_si256::<0>(q8sums), _mm256_extracti128_si256::<1>(q8sums));
                    let prod = _mm_madd_epi16(mins, q8s);
                    acc_m[t] = _mm_fmadd_ps(_mm_set1_ps(dmin), _mm_cvtepi32_ps(prod), acc_m[t]);
                    let q8 = y.add(4);
                    let mut sumi = _mm256_setzero_si256();
                    for j in 0..4 {
                        let q8l = _mm256_loadu_si256(q8.add(64 * j) as *const __m256i);
                        let q8h = _mm256_loadu_si256(q8.add(64 * j + 32) as *const __m256i);
                        let p16l = _mm256_madd_epi16(sl[j], _mm256_maddubs_epi16(ql[j], q8l));
                        let p16h = _mm256_madd_epi16(sh[j], _mm256_maddubs_epi16(qh[j], q8h));
                        sumi = _mm256_add_epi32(sumi, _mm256_add_epi32(p16l, p16h));
                    }
                    acc[t] = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(sumi), acc[t]);
                }
            }
            for t in 0..n {
                let am = _mm_add_ps(acc_m[t], _mm_movehl_ps(acc_m[t], acc_m[t]));
                let am = _mm_add_ss(am, _mm_movehdup_ps(am));
                *out.add((t0 + t) * ldo + r) = hsum_ps(acc[t]) + _mm_cvtss_f32(am);
            }
            t0 = t1;
        }
    }
}

/// Rows `r0..r1` of a Q6_K matrix times activations `a0..a1`.
#[target_feature(enable = "avx2,fma,f16c")]
#[allow(clippy::too_many_arguments)]
pub unsafe fn gemm_q6_k(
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
    let m3 = _mm256_set1_epi8(3);
    let m15 = _mm256_set1_epi8(15);
    let mut acc = [_mm256_setzero_ps(); TMAX];
    let mut q = [_mm256_setzero_si256(); 8];
    let mut sc = [_mm256_setzero_si256(); 8];
    let mut ahead = super::Prefetch::new(w, r0 * rb, r1 * rb);
    for r in r0..r1 {
        ahead.up_to((r + 1) * rb);
        let wr = w.add(r * rb);
        let mut t0 = a0;
        while t0 < a1 {
            let t1 = (t0 + TMAX).min(a1);
            let n = t1 - t0;
            acc[..n].fill(_mm256_setzero_ps());
            for i in 0..nb {
                let x = wr.add(i * 210);
                let dw = f16_to_f32(rd16(x.add(208)));
                let scales = _mm_loadu_si128(x.add(192) as *const __m128i);
                let scales_16 = _mm256_cvtepi8_epi16(scales);
                for h in 0..2 {
                    let q4bits1 = _mm256_loadu_si256(x.add(64 * h) as *const __m256i);
                    let q4bits2 = _mm256_loadu_si256(x.add(64 * h + 32) as *const __m256i);
                    let q4bits_h = _mm256_loadu_si256(x.add(128 + 32 * h) as *const __m256i);
                    let q4h_0 = _mm256_slli_epi16(_mm256_and_si256(q4bits_h, m3), 4);
                    let q4h_1 = _mm256_slli_epi16(_mm256_and_si256(q4bits_h, _mm256_set1_epi8(12)), 2);
                    let q4h_2 = _mm256_and_si256(q4bits_h, _mm256_set1_epi8(48));
                    let q4h_3 = _mm256_srli_epi16(_mm256_and_si256(q4bits_h, _mm256_set1_epi8(-64)), 2);
                    q[4 * h] = _mm256_or_si256(_mm256_and_si256(q4bits1, m15), q4h_0);
                    q[4 * h + 1] = _mm256_or_si256(_mm256_and_si256(q4bits2, m15), q4h_1);
                    q[4 * h + 2] = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(q4bits1, 4), m15), q4h_2);
                    q[4 * h + 3] = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(q4bits2, 4), m15), q4h_3);
                    for k in 0..4 {
                        sc[4 * h + k] = _mm256_cvtepi8_epi16(_mm_shuffle_epi8(scales, scale_shuffle_q6(4 * h + k)));
                    }
                }
                for t in 0..n {
                    let y = act.add((t0 + t) * stride + i * 292);
                    let d = rdf32(y) * dw;
                    let q8sums = _mm256_loadu_si256(y.add(260) as *const __m256i);
                    let q8sclsub = _mm256_slli_epi32(_mm256_madd_epi16(q8sums, scales_16), 5);
                    let q8 = y.add(4);
                    let mut sumi = _mm256_setzero_si256();
                    for h in 0..2 {
                        let b = q8.add(128 * h);
                        let p0 = _mm256_maddubs_epi16(q[4 * h], _mm256_loadu_si256(b as *const __m256i));
                        let p1 = _mm256_maddubs_epi16(q[4 * h + 1], _mm256_loadu_si256(b.add(32) as *const __m256i));
                        let p2 = _mm256_maddubs_epi16(q[4 * h + 2], _mm256_loadu_si256(b.add(64) as *const __m256i));
                        let p3 = _mm256_maddubs_epi16(q[4 * h + 3], _mm256_loadu_si256(b.add(96) as *const __m256i));
                        let p0 = _mm256_madd_epi16(sc[4 * h], p0);
                        let p1 = _mm256_madd_epi16(sc[4 * h + 1], p1);
                        let p2 = _mm256_madd_epi16(sc[4 * h + 2], p2);
                        let p3 = _mm256_madd_epi16(sc[4 * h + 3], p3);
                        sumi = _mm256_add_epi32(sumi, _mm256_add_epi32(p0, p1));
                        sumi = _mm256_add_epi32(sumi, _mm256_add_epi32(p2, p3));
                    }
                    sumi = _mm256_sub_epi32(sumi, q8sclsub);
                    acc[t] = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(sumi), acc[t]);
                }
            }
            for t in 0..n {
                *out.add((t0 + t) * ldo + r) = hsum_ps(acc[t]);
            }
            t0 = t1;
        }
    }
}

// ---------------------------------------------------------------- AVX-512 versions
//
// Same arithmetic with two 32-byte chunks per instruction. The integer partial sums of
// the two halves are added at the end, which gives exactly the 8-lane sums of the AVX2
// kernels (integer addition is exact), so the results are still bit-for-bit identical.

#[inline(always)]
unsafe fn join(lo: __m256i, hi: __m256i) -> __m512i {
    _mm512_inserti64x4::<1>(_mm512_castsi256_si512(lo), hi)
}

#[inline(always)]
unsafe fn fold(v: __m512i) -> __m256i {
    _mm256_add_epi32(_mm512_castsi512_si256(v), _mm512_extracti64x4_epi64::<1>(v))
}

#[target_feature(enable = "avx512f,avx512bw,avx2,fma,f16c")]
#[allow(clippy::too_many_arguments)]
pub unsafe fn gemm_q4_k_512(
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
    let m4 = _mm256_set1_epi8(0xf);
    let mut acc = [_mm256_setzero_ps(); TMAX];
    let mut acc_m = [_mm_setzero_ps(); TMAX];
    let mut q = [_mm512_setzero_si512(); 4];
    let mut s = [_mm512_setzero_si512(); 4];
    let mut ahead = super::Prefetch::new(w, r0 * rb, r1 * rb);
    for r in r0..r1 {
        ahead.up_to((r + 1) * rb);
        let wr = w.add(r * rb);
        let mut t0 = a0;
        while t0 < a1 {
            let t1 = (t0 + TMAX).min(a1);
            let n = t1 - t0;
            acc[..n].fill(_mm256_setzero_ps());
            acc_m[..n].fill(_mm_setzero_ps());
            for i in 0..nb {
                let x = wr.add(i * 144);
                let dw = f16_to_f32(rd16(x));
                let dminw = f16_to_f32(rd16(x.add(2)));
                let mins_and_scales = k4_unpack(x.add(4));
                let mins = _mm256_extracti128_si256::<1>(mins_and_scales);
                let sc128 = _mm256_extracti128_si256::<0>(mins_and_scales);
                let scales = _mm256_set_m128i(sc128, sc128);
                for j in 0..4 {
                    let bits = _mm256_loadu_si256(x.add(16 + 32 * j) as *const __m256i);
                    q[j] = join(_mm256_and_si256(bits, m4), _mm256_and_si256(_mm256_srli_epi16(bits, 4), m4));
                    s[j] = join(
                        _mm256_shuffle_epi8(scales, shuffle_k4(2 * j)),
                        _mm256_shuffle_epi8(scales, shuffle_k4(2 * j + 1)),
                    );
                }
                for t in 0..n {
                    let y = act.add((t0 + t) * stride + i * 292);
                    let yd = rdf32(y);
                    let d = yd * dw;
                    let dmin = -yd * dminw;
                    let q8sums = _mm256_loadu_si256(y.add(260) as *const __m256i);
                    let q8s =
                        _mm_hadd_epi16(_mm256_extracti128_si256::<0>(q8sums), _mm256_extracti128_si256::<1>(q8sums));
                    let prod = _mm_madd_epi16(mins, q8s);
                    acc_m[t] = _mm_fmadd_ps(_mm_set1_ps(dmin), _mm_cvtepi32_ps(prod), acc_m[t]);
                    let q8 = y.add(4);
                    let mut sumi = _mm512_setzero_si512();
                    for j in 0..4 {
                        let a = _mm512_loadu_si512(q8.add(64 * j) as *const _);
                        sumi = _mm512_add_epi32(sumi, _mm512_madd_epi16(s[j], _mm512_maddubs_epi16(q[j], a)));
                    }
                    acc[t] = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(fold(sumi)), acc[t]);
                }
            }
            for t in 0..n {
                let am = _mm_add_ps(acc_m[t], _mm_movehl_ps(acc_m[t], acc_m[t]));
                let am = _mm_add_ss(am, _mm_movehdup_ps(am));
                *out.add((t0 + t) * ldo + r) = hsum_ps(acc[t]) + _mm_cvtss_f32(am);
            }
            t0 = t1;
        }
    }
}

#[target_feature(enable = "avx512f,avx512bw,avx2,fma,f16c")]
#[allow(clippy::too_many_arguments)]
pub unsafe fn gemm_q6_k_512(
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
    let m3 = _mm256_set1_epi8(3);
    let m15 = _mm256_set1_epi8(15);
    let mut acc = [_mm256_setzero_ps(); TMAX];
    let mut q = [_mm512_setzero_si512(); 4];
    let mut sc = [_mm512_setzero_si512(); 4];
    let mut ahead = super::Prefetch::new(w, r0 * rb, r1 * rb);
    for r in r0..r1 {
        ahead.up_to((r + 1) * rb);
        let wr = w.add(r * rb);
        let mut t0 = a0;
        while t0 < a1 {
            let t1 = (t0 + TMAX).min(a1);
            let n = t1 - t0;
            acc[..n].fill(_mm256_setzero_ps());
            for i in 0..nb {
                let x = wr.add(i * 210);
                let dw = f16_to_f32(rd16(x.add(208)));
                let scales = _mm_loadu_si128(x.add(192) as *const __m128i);
                let scales_16 = _mm256_cvtepi8_epi16(scales);
                for h in 0..2 {
                    let q4bits1 = _mm256_loadu_si256(x.add(64 * h) as *const __m256i);
                    let q4bits2 = _mm256_loadu_si256(x.add(64 * h + 32) as *const __m256i);
                    let q4bits_h = _mm256_loadu_si256(x.add(128 + 32 * h) as *const __m256i);
                    let q4h_0 = _mm256_slli_epi16(_mm256_and_si256(q4bits_h, m3), 4);
                    let q4h_1 = _mm256_slli_epi16(_mm256_and_si256(q4bits_h, _mm256_set1_epi8(12)), 2);
                    let q4h_2 = _mm256_and_si256(q4bits_h, _mm256_set1_epi8(48));
                    let q4h_3 = _mm256_srli_epi16(_mm256_and_si256(q4bits_h, _mm256_set1_epi8(-64)), 2);
                    let v0 = _mm256_or_si256(_mm256_and_si256(q4bits1, m15), q4h_0);
                    let v1 = _mm256_or_si256(_mm256_and_si256(q4bits2, m15), q4h_1);
                    let v2 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(q4bits1, 4), m15), q4h_2);
                    let v3 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(q4bits2, 4), m15), q4h_3);
                    q[2 * h] = join(v0, v1);
                    q[2 * h + 1] = join(v2, v3);
                    let s = |k: usize| _mm256_cvtepi8_epi16(_mm_shuffle_epi8(scales, scale_shuffle_q6(4 * h + k)));
                    sc[2 * h] = join(s(0), s(1));
                    sc[2 * h + 1] = join(s(2), s(3));
                }
                for t in 0..n {
                    let y = act.add((t0 + t) * stride + i * 292);
                    let d = rdf32(y) * dw;
                    let q8sums = _mm256_loadu_si256(y.add(260) as *const __m256i);
                    let q8sclsub = _mm256_slli_epi32(_mm256_madd_epi16(q8sums, scales_16), 5);
                    let q8 = y.add(4);
                    let mut sumi = _mm512_setzero_si512();
                    for k in 0..4 {
                        let a = _mm512_loadu_si512(q8.add(64 * k) as *const _);
                        sumi = _mm512_add_epi32(sumi, _mm512_madd_epi16(sc[k], _mm512_maddubs_epi16(q[k], a)));
                    }
                    let sumi = _mm256_sub_epi32(fold(sumi), q8sclsub);
                    acc[t] = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(sumi), acc[t]);
                }
            }
            for t in 0..n {
                *out.add((t0 + t) * ldo + r) = hsum_ps(acc[t]);
            }
            t0 = t1;
        }
    }
}
