//! AVX2 + FMA + F16C kernels, ported from ggml's x86 implementations.
//! Each one is checked against its scalar counterpart in the tests.

#![allow(clippy::missing_safety_doc)]

use super::scalar::{k4_scales_mins, rd16, rd32, rdf32};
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
    // the same lanes and order as dot_f32 (see scalar::dot_float)
    let a = a as *const f32;
    let bf = |p: *const u8| {
        _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm_loadu_si128(p as *const __m128i)), 16))
    };
    let mut acc = [_mm256_setzero_ps(); 4];
    let mut i = 0;
    while i + 32 <= n {
        for k in 0..4 {
            acc[k] = _mm256_fmadd_ps(bf(w.add((i + k * 8) * 2)), _mm256_loadu_ps(a.add(i + k * 8)), acc[k]);
        }
        i += 32;
    }
    while i + 8 <= n {
        acc[0] = _mm256_fmadd_ps(bf(w.add(i * 2)), _mm256_loadu_ps(a.add(i)), acc[0]);
        i += 8;
    }
    let mut s = hsum_ps(_mm256_add_ps(_mm256_add_ps(acc[0], acc[1]), _mm256_add_ps(acc[2], acc[3])));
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

#[inline(always)]
pub(super) unsafe fn scale_shuffle_q6(i: usize) -> __m128i {
    let lo = 0x0101_0101_0101_0101u64 * (2 * i) as u64;
    let hi = 0x0101_0101_0101_0101u64 * (2 * i + 1) as u64;
    _mm_set_epi64x(hi as i64, lo as i64)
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

// ---------------------------------------------------------------- 4-bit table formats

/// The 32 signed values of a nibble block (Q4_0 layout) looked up in `table`.
#[inline(always)]
pub(super) unsafe fn table_nibbles(qs: *const u8, table: __m128i) -> __m256i {
    let m4 = _mm_set1_epi8(0x0f);
    let tmp = _mm_loadu_si128(qs as *const __m128i);
    let lo = _mm_shuffle_epi8(table, _mm_and_si128(tmp, m4));
    let hi = _mm_shuffle_epi8(table, _mm_and_si128(_mm_srli_epi16(tmp, 4), m4));
    _mm256_set_m128i(hi, lo)
}

/// IQ4_NL (`MX = false`) or MXFP4 (`MX = true`) against Q8 activations, with the lane
/// structure of [`dot_q4_0`] (even blocks in one accumulator, odd in another), which the
/// batch kernels in `tiled.rs` reproduce exactly.
#[inline(always)]
unsafe fn dot_table32<const MX: bool>(n: usize, w: *const u8, a: *const u8) -> f32 {
    let nb = n / 32;
    let (table, bs, qo) = if MX {
        (_mm_loadu_si128(super::scalar::KVALUES_MXFP4.as_ptr() as *const __m128i), 17, 1)
    } else {
        (_mm_loadu_si128(super::scalar::KVALUES_IQ4NL.as_ptr() as *const __m128i), 18, 2)
    };
    let mut acc0 = _mm256_setzero_ps();
    let mut acc1 = _mm256_setzero_ps();
    for i in 0..nb {
        let x = w.add(i * bs);
        let y = a.add(i * 40);
        let dw = if MX { super::scalar::e8m0_half(*x) } else { f16_to_f32(rd16(x)) };
        let d = _mm256_set1_ps(dw * rdf32(y));
        let qx = table_nibbles(x.add(qo), table);
        let qy = _mm256_loadu_si256(y.add(8) as *const __m256i);
        if i & 1 == 0 {
            acc0 = _mm256_fmadd_ps(d, mul_sum_i8_pairs_float(qx, qy), acc0);
        } else {
            acc1 = _mm256_fmadd_ps(d, mul_sum_i8_pairs_float(qx, qy), acc1);
        }
    }
    hsum_ps(_mm256_add_ps(acc0, acc1))
}

#[target_feature(enable = "avx2,fma,f16c")]
pub unsafe fn dot_iq4_nl(n: usize, w: *const u8, a: *const u8) -> f32 {
    dot_table32::<false>(n, w, a)
}

#[target_feature(enable = "avx2,fma,f16c")]
pub unsafe fn dot_mxfp4(n: usize, w: *const u8, a: *const u8) -> f32 {
    dot_table32::<true>(n, w, a)
}

#[inline(always)]
unsafe fn hsum_epi32(v: __m256i) -> i32 {
    let s = _mm_add_epi32(_mm256_castsi256_si128(v), _mm256_extracti128_si256::<1>(v));
    let s = _mm_add_epi32(s, _mm_shuffle_epi32::<0b01_00_11_10>(s));
    let s = _mm_add_epi32(s, _mm_shuffle_epi32::<0b10_11_00_01>(s));
    _mm_cvtsi128_si32(s)
}

/// IQ4_XS against Q8_K activations: each block's exact integer sum, then the same float
/// step as the scalar kernel.
#[target_feature(enable = "avx2,fma,f16c")]
pub unsafe fn dot_iq4_xs(n: usize, w: *const u8, a: *const u8) -> f32 {
    let table = _mm_loadu_si128(super::scalar::KVALUES_IQ4NL.as_ptr() as *const __m128i);
    let mut acc = 0f32;
    for i in 0..n / 256 {
        let x = w.add(i * 136);
        let y = a.add(i * 292);
        let yq = y.add(4);
        let mut sumi = _mm256_setzero_si256();
        for ib in 0..8 {
            let qx = table_nibbles(x.add(8 + ib * 16), table);
            let qy = _mm256_loadu_si256(yq.add(ib * 32) as *const __m256i);
            let p16 = _mm256_maddubs_epi16(_mm256_sign_epi8(qx, qx), _mm256_sign_epi8(qy, qx));
            let ls = super::scalar::iq4_xs_scale(x, ib) as i16;
            sumi = _mm256_add_epi32(sumi, _mm256_madd_epi16(p16, _mm256_set1_epi16(ls)));
        }
        let s = hsum_epi32(sumi);
        acc = (s as f32 * f16_to_f32(rd16(x))).mul_add(rdf32(y), acc);
    }
    acc
}

// ---------------------------------------------------------------- i-quants
//
// Each group of 8 weights is a grid entry (8 unsigned magnitudes) and 8 sign bits. The
// magnitudes multiply the activations with the signs applied to the activations
// (`maddubs(|w|, sign(a, s))`), then each sub-block's scale; each block's sum is an exact
// integer, finished like the scalar kernel, so the two agree bit for bit.

use super::iq_tables::*;
use crate::GgmlType;

/// For each sign byte, 8 bytes of +1 or -1.
static SIGN_BYTES: std::sync::OnceLock<[u64; 256]> = std::sync::OnceLock::new();

fn sign_bytes() -> &'static [u64; 256] {
    SIGN_BYTES.get_or_init(|| {
        let mut t = [0u64; 256];
        for (b, e) in t.iter_mut().enumerate() {
            for j in 0..8 {
                let v: u8 = if b & (1 << j) != 0 { 0xff } else { 0x01 };
                *e |= (v as u64) << (8 * j);
            }
        }
        t
    })
}

#[inline(always)]
unsafe fn set4(a: u64, b: u64, c: u64, d: u64) -> __m256i {
    _mm256_set_epi64x(d as i64, c as i64, b as i64, a as i64)
}

/// One sub-block of 32: magnitudes, ±1 signs, and the scales of its two halves.
#[inline(always)]
unsafe fn iq_sub(ty: GgmlType, x: *const u8, ib: usize, sb: &[u64; 256]) -> (__m256i, __m256i, i16, i16) {
    match ty {
        GgmlType::IQ2_XXS => {
            let qs = x.add(2 + 8 * ib);
            let (a0, a1) = (rd32(qs), rd32(qs.add(4)));
            let g = |k: u32| IQ2XXS_GRID[((a0 >> (8 * k)) & 0xff) as usize];
            let s = |k: u32| sb[KSIGNS_IQ2XS[((a1 >> (7 * k)) & 127) as usize] as usize];
            let ls = (2 * (a1 >> 28) + 1) as i16;
            (set4(g(0), g(1), g(2), g(3)), set4(s(0), s(1), s(2), s(3)), ls, ls)
        }
        GgmlType::IQ2_XS => {
            let qs = x.add(2 + 8 * ib);
            let q = |k: usize| rd16(qs.add(2 * k));
            let g = |k: usize| IQ2XS_GRID[(q(k) & 511) as usize];
            let s = |k: usize| sb[KSIGNS_IQ2XS[(q(k) >> 9) as usize] as usize];
            let sc = *x.add(66 + ib);
            (
                set4(g(0), g(1), g(2), g(3)),
                set4(s(0), s(1), s(2), s(3)),
                (2 * (sc & 0xf) + 1) as i16,
                (2 * (sc >> 4) + 1) as i16,
            )
        }
        GgmlType::IQ2_S => {
            let (qs, signs) = (x.add(2 + 4 * ib), x.add(34 + 4 * ib));
            let h = *x.add(66 + ib) as usize;
            let g = |l: usize| IQ2S_GRID[*qs.add(l) as usize | ((h << (8 - 2 * l)) & 0x300)];
            let s = |l: usize| sb[*signs.add(l) as usize];
            let sc = *x.add(74 + ib);
            (
                set4(g(0), g(1), g(2), g(3)),
                set4(s(0), s(1), s(2), s(3)),
                (2 * (sc & 0xf) + 1) as i16,
                (2 * (sc >> 4) + 1) as i16,
            )
        }
        GgmlType::IQ3_XXS => {
            let qs = x.add(2 + 8 * ib);
            let a = rd32(x.add(66 + 4 * ib));
            let g = |l: usize| {
                IQ3XXS_GRID[*qs.add(2 * l) as usize] as u64 | (IQ3XXS_GRID[*qs.add(2 * l + 1) as usize] as u64) << 32
            };
            let s = |l: usize| sb[KSIGNS_IQ2XS[((a >> (7 * l)) & 127) as usize] as usize];
            let ls = (2 * (a >> 28) + 1) as i16;
            (set4(g(0), g(1), g(2), g(3)), set4(s(0), s(1), s(2), s(3)), ls, ls)
        }
        _ => {
            // IQ3_S
            let qs = x.add(2 + 8 * ib);
            let h = *x.add(66 + ib) as usize;
            let signs = x.add(74 + 4 * ib);
            let g = |l: usize| {
                let i1 = *qs.add(2 * l) as usize | ((h << (8 - 2 * l)) & 256);
                let i2 = *qs.add(2 * l + 1) as usize | ((h << (7 - 2 * l)) & 256);
                IQ3S_GRID[i1] as u64 | (IQ3S_GRID[i2] as u64) << 32
            };
            let s = |l: usize| sb[*signs.add(l) as usize];
            let sc = *x.add(106 + ib / 2);
            let ls = (2 * (if ib % 2 == 0 { sc & 0xf } else { sc >> 4 }) + 1) as i16;
            (set4(g(0), g(1), g(2), g(3)), set4(s(0), s(1), s(2), s(3)), ls, ls)
        }
    }
}

#[inline(always)]
unsafe fn dot_iq_avx2(ty: GgmlType, n: usize, w: *const u8, a: *const u8) -> f32 {
    let (bs, _, factor) = super::scalar::iq_shape(ty).unwrap();
    let sb = sign_bytes();
    let mut acc = 0f32;
    for i in 0..n / 256 {
        let x = w.add(i * bs);
        let y = a.add(i * 292);
        let mut sumi = _mm256_setzero_si256();
        for ib in 0..8 {
            let (mag, sgn, l1, l2) = iq_sub(ty, x, ib, sb);
            let q8 = _mm256_loadu_si256(y.add(4 + 32 * ib) as *const __m256i);
            let dot = _mm256_maddubs_epi16(mag, _mm256_sign_epi8(q8, sgn));
            let ls = _mm256_set_m128i(_mm_set1_epi16(l2), _mm_set1_epi16(l1));
            sumi = _mm256_add_epi32(sumi, _mm256_madd_epi16(dot, ls));
        }
        let s = hsum_epi32(sumi);
        acc = (s as f32 * f16_to_f32(rd16(x))).mul_add(rdf32(y), acc);
    }
    acc * factor
}

macro_rules! iq_avx2 {
    ($name:ident, $ty:ident) => {
        #[target_feature(enable = "avx2,fma,f16c")]
        pub unsafe fn $name(n: usize, w: *const u8, a: *const u8) -> f32 {
            dot_iq_avx2(GgmlType::$ty, n, w, a)
        }
    };
}
iq_avx2!(dot_iq2_xxs, IQ2_XXS);
iq_avx2!(dot_iq2_xs, IQ2_XS);
iq_avx2!(dot_iq2_s, IQ2_S);
iq_avx2!(dot_iq3_xxs, IQ3_XXS);
iq_avx2!(dot_iq3_s, IQ3_S);

// ---------------------------------------------------------------- Q5_0

/// The 32 signed values of a Q5_0 block (`(nibble | high bit << 4) - 16`), as bytes: a
/// value whose high bit is clear is `nibble - 16`, which is `nibble | 0xF0` as a byte.
#[inline(always)]
pub(super) unsafe fn q5_0_values(x: *const u8) -> __m256i {
    let tmp = _mm_loadu_si128(x.add(6) as *const __m128i);
    let nib = _mm256_and_si256(_mm256_set_m128i(_mm_srli_epi16(tmp, 4), tmp), _mm256_set1_epi8(0x0f));
    // byte j of `bits` is 0xFF when bit j of qh is set
    let qh = rd32(x.add(2)) as i32;
    let shuf = _mm256_set_epi64x(0x0303030303030303, 0x0202020202020202, 0x0101010101010101, 0);
    let bytes = _mm256_shuffle_epi8(_mm256_set1_epi32(qh), shuf);
    let bits =
        _mm256_cmpeq_epi8(_mm256_or_si256(bytes, _mm256_set1_epi64x(0x7fbfdfeff7fbfdfe)), _mm256_set1_epi64x(-1));
    _mm256_or_si256(nib, _mm256_andnot_si256(bits, _mm256_set1_epi8(0xF0u8 as i8)))
}

/// Q5_0 against Q8 activations, with the lane structure of [`dot_q4_0`].
#[target_feature(enable = "avx2,fma,f16c")]
pub unsafe fn dot_q5_0(n: usize, w: *const u8, a: *const u8) -> f32 {
    let mut acc0 = _mm256_setzero_ps();
    let mut acc1 = _mm256_setzero_ps();
    for i in 0..n / 32 {
        let x = w.add(i * 22);
        let y = a.add(i * 40);
        let d = _mm256_set1_ps(f16_to_f32(rd16(x)) * rdf32(y));
        let qx = q5_0_values(x);
        let qy = _mm256_loadu_si256(y.add(8) as *const __m256i);
        if i & 1 == 0 {
            acc0 = _mm256_fmadd_ps(d, mul_sum_i8_pairs_float(qx, qy), acc0);
        } else {
            acc1 = _mm256_fmadd_ps(d, mul_sum_i8_pairs_float(qx, qy), acc1);
        }
    }
    hsum_ps(_mm256_add_ps(acc0, acc1))
}
