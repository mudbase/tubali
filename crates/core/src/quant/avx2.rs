//! AVX2 + FMA + F16C kernels, ported from ggml's x86 implementations.
//! Each one is checked against its scalar counterpart in the tests.

#![allow(clippy::missing_safety_doc)]

use super::scalar::{k4_scales_mins, rd16, rdf32};
use crate::f16::f16_to_f32;
use std::arch::x86_64::*;

#[inline(always)]
pub(super) unsafe fn hsum_ps(v: __m256) -> f32 {
    let s = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    let s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    let s = _mm_add_ss(s, _mm_movehdup_ps(s));
    _mm_cvtss_f32(s)
}

/// Sum of products of signed bytes, as 8 floats (pairwise partial sums).
#[inline(always)]
unsafe fn mul_sum_i8_pairs_float(x: __m256i, y: __m256i) -> __m256 {
    let ax = _mm256_sign_epi8(x, x);
    let sy = _mm256_sign_epi8(y, x);
    let dot = _mm256_maddubs_epi16(ax, sy);
    _mm256_cvtepi32_ps(_mm256_madd_epi16(_mm256_set1_epi16(1), dot))
}

#[target_feature(enable = "avx2,fma,f16c")]
pub unsafe fn dot_f32(n: usize, w: *const u8, a: *const u8) -> f32 {
    let w = w as *const f32;
    let a = a as *const f32;
    let mut acc = [_mm256_setzero_ps(); 4];
    let mut i = 0;
    while i + 32 <= n {
        for k in 0..4 {
            acc[k] = _mm256_fmadd_ps(_mm256_loadu_ps(w.add(i + k * 8)), _mm256_loadu_ps(a.add(i + k * 8)), acc[k]);
        }
        i += 32;
    }
    while i + 8 <= n {
        acc[0] = _mm256_fmadd_ps(_mm256_loadu_ps(w.add(i)), _mm256_loadu_ps(a.add(i)), acc[0]);
        i += 8;
    }
    let mut s = hsum_ps(_mm256_add_ps(_mm256_add_ps(acc[0], acc[1]), _mm256_add_ps(acc[2], acc[3])));
    while i < n {
        s += *w.add(i) * *a.add(i);
        i += 1;
    }
    s
}

#[target_feature(enable = "avx2,fma,f16c")]
pub unsafe fn dot_f16(n: usize, w: *const u8, a: *const u8) -> f32 {
    let a = a as *const f32;
    let mut acc = [_mm256_setzero_ps(); 4];
    let mut i = 0;
    while i + 32 <= n {
        for k in 0..4 {
            let h = _mm_loadu_si128(w.add((i + k * 8) * 2) as *const __m128i);
            acc[k] = _mm256_fmadd_ps(_mm256_cvtph_ps(h), _mm256_loadu_ps(a.add(i + k * 8)), acc[k]);
        }
        i += 32;
    }
    while i + 8 <= n {
        let h = _mm_loadu_si128(w.add(i * 2) as *const __m128i);
        acc[0] = _mm256_fmadd_ps(_mm256_cvtph_ps(h), _mm256_loadu_ps(a.add(i)), acc[0]);
        i += 8;
    }
    let mut s = hsum_ps(_mm256_add_ps(_mm256_add_ps(acc[0], acc[1]), _mm256_add_ps(acc[2], acc[3])));
    while i < n {
        s += f16_to_f32(rd16(w.add(i * 2))) * *a.add(i);
        i += 1;
    }
    s
}

#[target_feature(enable = "avx2,fma,f16c")]
pub unsafe fn dot_bf16(n: usize, w: *const u8, a: *const u8) -> f32 {
    let a = a as *const f32;
    let mut acc = [_mm256_setzero_ps(); 2];
    let mut i = 0;
    while i + 16 <= n {
        for k in 0..2 {
            let h = _mm_loadu_si128(w.add((i + k * 8) * 2) as *const __m128i);
            let f = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(h), 16));
            acc[k] = _mm256_fmadd_ps(f, _mm256_loadu_ps(a.add(i + k * 8)), acc[k]);
        }
        i += 16;
    }
    let mut s = hsum_ps(_mm256_add_ps(acc[0], acc[1]));
    while i < n {
        s += crate::f16::bf16_to_f32(rd16(w.add(i * 2))) * *a.add(i);
        i += 1;
    }
    s
}

#[target_feature(enable = "avx2,fma,f16c")]
pub unsafe fn dot_q4_0(n: usize, w: *const u8, a: *const u8) -> f32 {
    let nb = n / 32;
    let m4 = _mm256_set1_epi8(0x0f);
    let off = _mm256_set1_epi8(8);
    let mut acc0 = _mm256_setzero_ps();
    let mut acc1 = _mm256_setzero_ps();
    let mut i = 0;
    while i < nb {
        let x = w.add(i * 18);
        let y = a.add(i * 40);
        let d = _mm256_set1_ps(f16_to_f32(rd16(x)) * rdf32(y));
        let tmp = _mm_loadu_si128(x.add(2) as *const __m128i);
        let qx = _mm256_sub_epi8(_mm256_and_si256(_mm256_set_m128i(_mm_srli_epi16(tmp, 4), tmp), m4), off);
        let qy = _mm256_loadu_si256(y.add(8) as *const __m256i);
        if i & 1 == 0 {
            acc0 = _mm256_fmadd_ps(d, mul_sum_i8_pairs_float(qx, qy), acc0);
        } else {
            acc1 = _mm256_fmadd_ps(d, mul_sum_i8_pairs_float(qx, qy), acc1);
        }
        i += 1;
    }
    hsum_ps(_mm256_add_ps(acc0, acc1))
}

#[target_feature(enable = "avx2,fma,f16c")]
pub unsafe fn dot_q8_0(n: usize, w: *const u8, a: *const u8) -> f32 {
    let nb = n / 32;
    let mut acc0 = _mm256_setzero_ps();
    let mut acc1 = _mm256_setzero_ps();
    for i in 0..nb {
        let x = w.add(i * 34);
        let y = a.add(i * 40);
        let d = _mm256_set1_ps(f16_to_f32(rd16(x)) * rdf32(y));
        let qx = _mm256_loadu_si256(x.add(2) as *const __m256i);
        let qy = _mm256_loadu_si256(y.add(8) as *const __m256i);
        if i & 1 == 0 {
            acc0 = _mm256_fmadd_ps(d, mul_sum_i8_pairs_float(qx, qy), acc0);
        } else {
            acc1 = _mm256_fmadd_ps(d, mul_sum_i8_pairs_float(qx, qy), acc1);
        }
    }
    hsum_ps(_mm256_add_ps(acc0, acc1))
}

/// Q4_K/Q5_K scales (low 128 bits) and mins (high 128 bits) as 16-bit lanes.
#[inline(always)]
pub(super) unsafe fn k4_unpack(sc: *const u8) -> __m256i {
    let u = k4_scales_mins(sc);
    _mm256_cvtepu8_epi16(_mm_set_epi32(u[3] as i32, u[2] as i32, u[1] as i32, u[0] as i32))
}

#[inline(always)]
pub(super) unsafe fn shuffle_k4(i: usize) -> __m256i {
    _mm256_set1_epi16((((2 * i + 1) << 8) | (2 * i)) as i16)
}

#[target_feature(enable = "avx2,fma,f16c")]
pub unsafe fn dot_q4_k(n: usize, w: *const u8, a: *const u8) -> f32 {
    let nb = n / 256;
    let m4 = _mm256_set1_epi8(0xf);
    let mut acc = _mm256_setzero_ps();
    let mut acc_m = _mm_setzero_ps();
    for i in 0..nb {
        let x = w.add(i * 144);
        let y = a.add(i * 292);
        let yd = rdf32(y);
        let d = yd * f16_to_f32(rd16(x));
        let dmin = -yd * f16_to_f32(rd16(x.add(2)));
        let u = k4_scales_mins(x.add(4));
        let mins_and_scales = _mm256_cvtepu8_epi16(_mm_set_epi32(u[3] as i32, u[2] as i32, u[1] as i32, u[0] as i32));
        let q8sums = _mm256_loadu_si256(y.add(260) as *const __m256i);
        let q8s = _mm_hadd_epi16(_mm256_extracti128_si256::<0>(q8sums), _mm256_extracti128_si256::<1>(q8sums));
        let prod = _mm_madd_epi16(_mm256_extracti128_si256::<1>(mins_and_scales), q8s);
        acc_m = _mm_fmadd_ps(_mm_set1_ps(dmin), _mm_cvtepi32_ps(prod), acc_m);
        let sc128 = _mm256_extracti128_si256::<0>(mins_and_scales);
        let scales = _mm256_set_m128i(sc128, sc128);
        let mut sumi = _mm256_setzero_si256();
        let mut q4 = x.add(16);
        let mut q8 = y.add(4);
        for j in 0..4 {
            let scale_l = _mm256_shuffle_epi8(scales, shuffle_k4(2 * j));
            let scale_h = _mm256_shuffle_epi8(scales, shuffle_k4(2 * j + 1));
            let q4bits = _mm256_loadu_si256(q4 as *const __m256i);
            q4 = q4.add(32);
            let q4l = _mm256_and_si256(q4bits, m4);
            let q4h = _mm256_and_si256(_mm256_srli_epi16(q4bits, 4), m4);
            let q8l = _mm256_loadu_si256(q8 as *const __m256i);
            q8 = q8.add(32);
            let p16l = _mm256_madd_epi16(scale_l, _mm256_maddubs_epi16(q4l, q8l));
            let q8h = _mm256_loadu_si256(q8 as *const __m256i);
            q8 = q8.add(32);
            let p16h = _mm256_madd_epi16(scale_h, _mm256_maddubs_epi16(q4h, q8h));
            sumi = _mm256_add_epi32(sumi, _mm256_add_epi32(p16l, p16h));
        }
        acc = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(sumi), acc);
    }
    let am = _mm_add_ps(acc_m, _mm_movehl_ps(acc_m, acc_m));
    let am = _mm_add_ss(am, _mm_movehdup_ps(am));
    hsum_ps(acc) + _mm_cvtss_f32(am)
}

#[target_feature(enable = "avx2,fma,f16c")]
pub unsafe fn dot_q5_k(n: usize, w: *const u8, a: *const u8) -> f32 {
    let nb = n / 256;
    let m4 = _mm256_set1_epi8(0xf);
    let mone = _mm256_set1_epi8(1);
    let mut acc = _mm256_setzero_ps();
    let mut summs = 0f32;
    for i in 0..nb {
        let x = w.add(i * 176);
        let y = a.add(i * 292);
        let yd = rdf32(y);
        let d = yd * f16_to_f32(rd16(x));
        let dmin = -yd * f16_to_f32(rd16(x.add(2)));
        let u = k4_scales_mins(x.add(4));
        let mins_and_scales = _mm256_cvtepu8_epi16(_mm_set_epi32(u[3] as i32, u[2] as i32, u[1] as i32, u[0] as i32));
        let q8sums = _mm256_loadu_si256(y.add(260) as *const __m256i);
        let q8s = _mm_hadd_epi16(_mm256_extracti128_si256::<0>(q8sums), _mm256_extracti128_si256::<1>(q8sums));
        let prod = _mm_madd_epi16(_mm256_extracti128_si256::<1>(mins_and_scales), q8s);
        let hs = _mm_hadd_epi32(_mm_hadd_epi32(prod, _mm_setzero_si128()), _mm_setzero_si128());
        summs += dmin * _mm_extract_epi32::<0>(hs) as f32;
        let sc128 = _mm256_extracti128_si256::<0>(mins_and_scales);
        let scales = _mm256_set_m128i(sc128, sc128);
        let hbits = _mm256_loadu_si256(x.add(16) as *const __m256i);
        let mut hmask = mone;
        let mut sumi = _mm256_setzero_si256();
        let mut q5 = x.add(48);
        let mut q8 = y.add(4);
        let mut bit = 0i32;
        for j in 0..4 {
            let scale_0 = _mm256_shuffle_epi8(scales, shuffle_k4(2 * j));
            let scale_1 = _mm256_shuffle_epi8(scales, shuffle_k4(2 * j + 1));
            let q5bits = _mm256_loadu_si256(q5 as *const __m256i);
            q5 = q5.add(32);
            let q5l_0 = _mm256_and_si256(q5bits, m4);
            let q5h_0 = _mm256_slli_epi16(
                _mm256_srl_epi16(_mm256_and_si256(hbits, hmask), _mm_cvtsi32_si128(bit)),
                4,
            );
            bit += 1;
            let q5_0 = _mm256_add_epi8(q5l_0, q5h_0);
            hmask = _mm256_slli_epi16(hmask, 1);
            let q5l_1 = _mm256_and_si256(_mm256_srli_epi16(q5bits, 4), m4);
            let q5h_1 = _mm256_slli_epi16(
                _mm256_srl_epi16(_mm256_and_si256(hbits, hmask), _mm_cvtsi32_si128(bit)),
                4,
            );
            bit += 1;
            let q5_1 = _mm256_add_epi8(q5l_1, q5h_1);
            hmask = _mm256_slli_epi16(hmask, 1);
            let q8_0 = _mm256_loadu_si256(q8 as *const __m256i);
            q8 = q8.add(32);
            let q8_1 = _mm256_loadu_si256(q8 as *const __m256i);
            q8 = q8.add(32);
            let p16_0 = _mm256_madd_epi16(scale_0, _mm256_maddubs_epi16(q5_0, q8_0));
            let p16_1 = _mm256_madd_epi16(scale_1, _mm256_maddubs_epi16(q5_1, q8_1));
            sumi = _mm256_add_epi32(sumi, _mm256_add_epi32(p16_0, p16_1));
        }
        acc = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(sumi), acc);
    }
    hsum_ps(acc) + summs
}

#[inline(always)]
pub(super) unsafe fn scale_shuffle_q6(i: usize) -> __m128i {
    let lo = 0x0101_0101_0101_0101u64 * (2 * i) as u64;
    let hi = 0x0101_0101_0101_0101u64 * (2 * i + 1) as u64;
    _mm_set_epi64x(hi as i64, lo as i64)
}

#[target_feature(enable = "avx2,fma,f16c")]
pub unsafe fn dot_q6_k(n: usize, w: *const u8, a: *const u8) -> f32 {
    let nb = n / 256;
    let m3 = _mm256_set1_epi8(3);
    let m15 = _mm256_set1_epi8(15);
    let mut acc = _mm256_setzero_ps();
    for i in 0..nb {
        let x = w.add(i * 210);
        let y = a.add(i * 292);
        let d = rdf32(y) * f16_to_f32(rd16(x.add(208)));
        let mut q4 = x;
        let mut qh = x.add(128);
        let mut q8 = y.add(4);
        let q8sums = _mm256_loadu_si256(y.add(260) as *const __m256i);
        let scales = _mm_loadu_si128(x.add(192) as *const __m128i);
        let scales_16 = _mm256_cvtepi8_epi16(scales);
        let q8sclsub = _mm256_slli_epi32(_mm256_madd_epi16(q8sums, scales_16), 5);
        let mut sumi = _mm256_setzero_si256();
        let mut is = 0;
        for _j in 0..2 {
            let q4bits1 = _mm256_loadu_si256(q4 as *const __m256i);
            q4 = q4.add(32);
            let q4bits2 = _mm256_loadu_si256(q4 as *const __m256i);
            q4 = q4.add(32);
            let q4bits_h = _mm256_loadu_si256(qh as *const __m256i);
            qh = qh.add(32);
            let q4h_0 = _mm256_slli_epi16(_mm256_and_si256(q4bits_h, m3), 4);
            let q4h_1 = _mm256_slli_epi16(_mm256_and_si256(q4bits_h, _mm256_set1_epi8(12)), 2);
            let q4h_2 = _mm256_and_si256(q4bits_h, _mm256_set1_epi8(48));
            let q4h_3 = _mm256_srli_epi16(_mm256_and_si256(q4bits_h, _mm256_set1_epi8(-64)), 2);
            let q4_0 = _mm256_or_si256(_mm256_and_si256(q4bits1, m15), q4h_0);
            let q4_1 = _mm256_or_si256(_mm256_and_si256(q4bits2, m15), q4h_1);
            let q4_2 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(q4bits1, 4), m15), q4h_2);
            let q4_3 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(q4bits2, 4), m15), q4h_3);
            let q8_0 = _mm256_loadu_si256(q8 as *const __m256i);
            let q8_1 = _mm256_loadu_si256(q8.add(32) as *const __m256i);
            let q8_2 = _mm256_loadu_si256(q8.add(64) as *const __m256i);
            let q8_3 = _mm256_loadu_si256(q8.add(96) as *const __m256i);
            q8 = q8.add(128);
            let mut p0 = _mm256_maddubs_epi16(q4_0, q8_0);
            let mut p1 = _mm256_maddubs_epi16(q4_1, q8_1);
            let mut p2 = _mm256_maddubs_epi16(q4_2, q8_2);
            let mut p3 = _mm256_maddubs_epi16(q4_3, q8_3);
            let s0 = _mm_shuffle_epi8(scales, scale_shuffle_q6(is));
            let s1 = _mm_shuffle_epi8(scales, scale_shuffle_q6(is + 1));
            let s2 = _mm_shuffle_epi8(scales, scale_shuffle_q6(is + 2));
            let s3 = _mm_shuffle_epi8(scales, scale_shuffle_q6(is + 3));
            is += 4;
            p0 = _mm256_madd_epi16(_mm256_cvtepi8_epi16(s0), p0);
            p1 = _mm256_madd_epi16(_mm256_cvtepi8_epi16(s1), p1);
            p2 = _mm256_madd_epi16(_mm256_cvtepi8_epi16(s2), p2);
            p3 = _mm256_madd_epi16(_mm256_cvtepi8_epi16(s3), p3);
            sumi = _mm256_add_epi32(sumi, _mm256_add_epi32(p0, p1));
            sumi = _mm256_add_epi32(sumi, _mm256_add_epi32(p2, p3));
        }
        sumi = _mm256_sub_epi32(sumi, q8sclsub);
        acc = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(sumi), acc);
    }
    hsum_ps(acc)
}

/// AVX2 version of [`super::scalar::quantize_q8k_act`] (ggml's block_q8_K), byte for byte.
#[target_feature(enable = "avx2,fma")]
pub unsafe fn quantize_q8k_act(x: &[f32], out: &mut [u8]) {
    let nb = x.len() / 256;
    let sign = _mm256_set1_ps(-0.0);
    let lim = _mm256_set1_epi32(127);
    let perm = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);
    let bias = _mm256_set1_epi8(-128);
    for i in 0..nb {
        let xs = x.as_ptr().add(i * 256);
        let o = out.as_mut_ptr().add(i * 292);
        let mut m = _mm256_setzero_ps();
        for k in 0..32 {
            m = _mm256_max_ps(m, _mm256_andnot_ps(sign, _mm256_loadu_ps(xs.add(8 * k))));
        }
        let m4 = _mm_max_ps(_mm256_extractf128_ps(m, 1), _mm256_castps256_ps128(m));
        let m4 = _mm_max_ps(m4, _mm_movehl_ps(m4, m4));
        let m4 = _mm_max_ss(m4, _mm_movehdup_ps(m4));
        let amax = _mm_cvtss_f32(m4);
        if amax == 0.0 {
            std::ptr::write_bytes(o, 0, 292);
            continue;
        }
        // the signed value of the first element with the largest magnitude
        let am = _mm256_set1_ps(amax);
        let mut max = amax;
        for k in 0..32 {
            let v = _mm256_andnot_ps(sign, _mm256_loadu_ps(xs.add(8 * k)));
            let msk = _mm256_movemask_ps(_mm256_cmp_ps::<_CMP_EQ_OQ>(v, am));
            if msk != 0 {
                max = *xs.add(8 * k + msk.trailing_zeros() as usize);
                break;
            }
        }
        let iscale = -127.0 / max;
        let mul = _mm256_set1_ps(iscale);
        let r = |v: __m256| {
            let q = _mm256_round_ps::<{ _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC }>(_mm256_mul_ps(v, mul));
            _mm256_min_epi32(_mm256_cvtps_epi32(q), lim)
        };
        for g in 0..8 {
            let p = xs.add(g * 32);
            let i0 = r(_mm256_loadu_ps(p));
            let i1 = r(_mm256_loadu_ps(p.add(8)));
            let i2 = r(_mm256_loadu_ps(p.add(16)));
            let i3 = r(_mm256_loadu_ps(p.add(24)));
            let bytes = _mm256_permutevar8x32_epi32(
                _mm256_packs_epi16(_mm256_packs_epi32(i0, i1), _mm256_packs_epi32(i2, i3)),
                perm,
            );
            _mm256_storeu_si256(o.add(4 + g * 32) as *mut __m256i, bytes);
            // sums of each 16 values: bias to unsigned, sum absolute differences from 0
            let sad = _mm256_sad_epu8(_mm256_xor_si256(bytes, bias), _mm256_setzero_si256());
            let s = _mm256_add_epi64(sad, _mm256_shuffle_epi32::<0b01_00_11_10>(sad));
            let s0 = (_mm256_extract_epi32::<0>(s) - 2048) as i16;
            let s1 = (_mm256_extract_epi32::<4>(s) - 2048) as i16;
            std::ptr::write_unaligned(o.add(260 + g * 4) as *mut i16, s0.to_le());
            std::ptr::write_unaligned(o.add(262 + g * 4) as *mut i16, s1.to_le());
        }
        std::ptr::write_unaligned(o as *mut f32, 1.0 / iscale);
    }
}

/// AVX2 quantizer for the 40-byte Q8 activation blocks.
#[target_feature(enable = "avx2,fma,f16c")]
pub unsafe fn quantize_q8_0_act(x: &[f32], out: &mut [u8]) {
    let nb = x.len() / 32;
    let sign_bit = _mm256_set1_ps(-0.0);
    for i in 0..nb {
        let p = x.as_ptr().add(i * 32);
        let v0 = _mm256_loadu_ps(p);
        let v1 = _mm256_loadu_ps(p.add(8));
        let v2 = _mm256_loadu_ps(p.add(16));
        let v3 = _mm256_loadu_ps(p.add(24));
        let mut m = _mm256_andnot_ps(sign_bit, v0);
        m = _mm256_max_ps(m, _mm256_andnot_ps(sign_bit, v1));
        m = _mm256_max_ps(m, _mm256_andnot_ps(sign_bit, v2));
        m = _mm256_max_ps(m, _mm256_andnot_ps(sign_bit, v3));
        let m4 = _mm_max_ps(_mm256_extractf128_ps(m, 1), _mm256_castps256_ps128(m));
        let m4 = _mm_max_ps(m4, _mm_movehl_ps(m4, m4));
        let m4 = _mm_max_ss(m4, _mm_movehdup_ps(m4));
        let amax = _mm_cvtss_f32(m4);
        let d = amax / 127.0;
        let id = if amax != 0.0 { 127.0 / amax } else { 0.0 };
        let mul = _mm256_set1_ps(id);
        // round half away from zero, like the scalar version
        let r = |v: __m256| {
            let s = _mm256_mul_ps(v, mul);
            _mm256_cvtps_epi32(_mm256_round_ps::<{ _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC }>(s))
        };
        let i0 = r(v0);
        let i1 = r(v1);
        let i2 = r(v2);
        let i3 = r(v3);
        let sum = _mm256_add_epi32(_mm256_add_epi32(i0, i1), _mm256_add_epi32(i2, i3));
        let s4 = _mm_add_epi32(_mm256_castsi256_si128(sum), _mm256_extracti128_si256::<1>(sum));
        let s4 = _mm_hadd_epi32(s4, s4);
        let s4 = _mm_hadd_epi32(s4, s4);
        let isum = _mm_cvtsi128_si32(s4);
        let p01 = _mm256_packs_epi32(i0, i1);
        let p23 = _mm256_packs_epi32(i2, i3);
        let bytes = _mm256_packs_epi16(p01, p23);
        let perm = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);
        let bytes = _mm256_permutevar8x32_epi32(bytes, perm);
        let o = out.as_mut_ptr().add(i * 40);
        let d16 = f16_to_f32(crate::f16::f32_to_f16(d));
        let s16 = f16_to_f32(crate::f16::f32_to_f16(d * isum as f32));
        std::ptr::write_unaligned(o as *mut f32, d16);
        std::ptr::write_unaligned(o.add(4) as *mut f32, s16);
        _mm256_storeu_si256(o.add(8) as *mut __m256i, bytes);
    }
}
