//! NEON kernels for ARM (aarch64): AWS Graviton, Ampere, Apple silicon, Raspberry Pi.
//!
//! Every quantized kernel computes each block's exact integer sum and then the same float
//! steps, in the same order, as the scalar kernel in `scalar.rs`, so the results are bit
//! for bit those of the scalar code: an ARM server and an x86 server give the same tokens
//! for the K-quants and the i-quants (whose x86 kernels follow the same rule). The integer
//! sums use the dot-product instructions when the CPU has them (ARMv8.2 and later) and
//! widening multiplies otherwise.

#![allow(clippy::missing_safety_doc)]

use super::scalar::{iq4_xs_scale, k4_scales_mins, q32_step, rd16, rdf32, KVALUES_IQ4NL, KVALUES_MXFP4};
use crate::f16::{bf16_to_f32, f16_to_f32};
use std::arch::aarch64::*;

/// How 16 signed bytes are multiplied and summed: with the ARMv8.2 dot-product
/// instruction, or with widening multiplies. Both give the same (exact) integers.
pub(crate) trait Isa {
    /// Sum of the products of 16 signed bytes, as 4 lanes.
    unsafe fn dot16(a: int8x16_t, b: int8x16_t) -> int32x4_t;
}

pub(crate) struct Dot;
pub(crate) struct NoDot;

impl Isa for Dot {
    #[inline(always)]
    unsafe fn dot16(a: int8x16_t, b: int8x16_t) -> int32x4_t {
        vdotq_s32(vdupq_n_s32(0), a, b)
    }
}

impl Isa for NoDot {
    #[inline(always)]
    unsafe fn dot16(a: int8x16_t, b: int8x16_t) -> int32x4_t {
        let lo = vmull_s8(vget_low_s8(a), vget_low_s8(b));
        let hi = vmull_high_s8(a, b);
        vpaddq_s32(vpaddlq_s16(lo), vpaddlq_s16(hi))
    }
}

#[inline(always)]
unsafe fn dot16<I: Isa>(a: int8x16_t, b: int8x16_t) -> int32x4_t {
    I::dot16(a, b)
}

/// Exact sum of the products of 32 signed bytes.
#[inline(always)]
unsafe fn isum32<I: Isa>(a0: int8x16_t, a1: int8x16_t, b: *const i8) -> i32 {
    vaddvq_s32(vaddq_s32(dot16::<I>(a0, vld1q_s8(b)), dot16::<I>(a1, vld1q_s8(b.add(16)))))
}

/// A dot-product entry point that uses the dot-product instructions when the CPU has them.
macro_rules! both {
    ($name:ident, $body:ident) => {
        pub unsafe fn $name(n: usize, w: *const u8, a: *const u8) -> f32 {
            #[target_feature(enable = "neon,dotprod")]
            unsafe fn with_dot(n: usize, w: *const u8, a: *const u8) -> f32 {
                $body::<Dot>(n, w, a)
            }
            if dotprod() {
                with_dot(n, w, a)
            } else {
                $body::<NoDot>(n, w, a)
            }
        }
    };
}

/// Whether this CPU has the ARMv8.2 dot-product instructions.
pub fn dotprod() -> bool {
    static D: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *D.get_or_init(|| {
        std::arch::is_aarch64_feature_detected!("dotprod") && std::env::var_os("TUBALI_NO_DOTPROD").is_none()
    })
}

// ---------------------------------------------------------------- 32-value blocks

#[inline(always)]
unsafe fn nibbles(qs: *const u8) -> (uint8x16_t, uint8x16_t) {
    let v = vld1q_u8(qs);
    (vandq_u8(v, vdupq_n_u8(0x0f)), vshrq_n_u8::<4>(v))
}

#[inline(always)]
unsafe fn q8_0_body<I: Isa>(n: usize, w: *const u8, a: *const u8) -> f32 {
    let mut sum = 0f32;
    for i in 0..n / 32 {
        let x = w.add(i * 34);
        let y = a.add(i * 40);
        let s = isum32::<I>(vld1q_s8(x.add(2) as *const i8), vld1q_s8(x.add(18) as *const i8), y.add(8) as *const i8);
        sum = q32_step(sum, s, f16_to_f32(rd16(x)), rdf32(y));
    }
    sum
}

#[inline(always)]
unsafe fn q4_0_body<I: Isa>(n: usize, w: *const u8, a: *const u8) -> f32 {
    let mut sum = 0f32;
    let eight = vdupq_n_s8(8);
    for i in 0..n / 32 {
        let x = w.add(i * 18);
        let y = a.add(i * 40);
        let (lo, hi) = nibbles(x.add(2));
        let lo = vsubq_s8(vreinterpretq_s8_u8(lo), eight);
        let hi = vsubq_s8(vreinterpretq_s8_u8(hi), eight);
        let s = isum32::<I>(lo, hi, y.add(8) as *const i8);
        sum = q32_step(sum, s, f16_to_f32(rd16(x)), rdf32(y));
    }
    sum
}

#[inline(always)]
unsafe fn table32<I: Isa, const MX: bool>(n: usize, w: *const u8, a: *const u8) -> f32 {
    let table = vld1q_s8(if MX { KVALUES_MXFP4.as_ptr() } else { KVALUES_IQ4NL.as_ptr() });
    let (bs, qo) = if MX { (17, 1) } else { (18, 2) };
    let mut sum = 0f32;
    for i in 0..n / 32 {
        let x = w.add(i * bs);
        let y = a.add(i * 40);
        let (lo, hi) = nibbles(x.add(qo));
        let s = isum32::<I>(vqtbl1q_s8(table, lo), vqtbl1q_s8(table, hi), y.add(8) as *const i8);
        let dw = if MX { super::scalar::e8m0_half(*x) } else { f16_to_f32(rd16(x)) };
        sum = q32_step(sum, s, dw, rdf32(y));
    }
    sum
}

#[inline(always)]
unsafe fn iq4_nl_body<I: Isa>(n: usize, w: *const u8, a: *const u8) -> f32 {
    table32::<I, false>(n, w, a)
}
#[inline(always)]
unsafe fn mxfp4_body<I: Isa>(n: usize, w: *const u8, a: *const u8) -> f32 {
    table32::<I, true>(n, w, a)
}

/// For 16 values, 0x10 where bit j of the 16-bit mask `h` is set (j = lane).
#[inline(always)]
unsafe fn high_bits16(h: u16) -> uint8x16_t {
    let bytes = vcombine_u8(vdup_n_u8(h as u8), vdup_n_u8((h >> 8) as u8));
    let sel = vld1q_u8([1u8, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128].as_ptr());
    vandq_u8(vtstq_u8(bytes, sel), vdupq_n_u8(0x10))
}

#[inline(always)]
unsafe fn q5_0_body<I: Isa>(n: usize, w: *const u8, a: *const u8) -> f32 {
    let mut sum = 0f32;
    let sixteen = vdupq_n_s8(16);
    for i in 0..n / 32 {
        let x = w.add(i * 22);
        let y = a.add(i * 40);
        let qh = super::scalar::rd32(x.add(2));
        let (lo, hi) = nibbles(x.add(6));
        let lo = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(lo, high_bits16(qh as u16))), sixteen);
        let hi = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(hi, high_bits16((qh >> 16) as u16))), sixteen);
        let s = isum32::<I>(lo, hi, y.add(8) as *const i8);
        sum = q32_step(sum, s, f16_to_f32(rd16(x)), rdf32(y));
    }
    sum
}

both!(dot_q8_0, q8_0_body);
both!(dot_q5_0, q5_0_body);
both!(dot_q4_0, q4_0_body);
both!(dot_iq4_nl, iq4_nl_body);
both!(dot_mxfp4, mxfp4_body);

// ---------------------------------------------------------------- 256-value blocks

/// `sum_j bsum[j] * scale[j / 2]` over a Q8_K block's 16 partial sums.
#[inline(always)]
unsafe fn min_sum(y: *const u8, sm: &[u8; 16]) -> i32 {
    let mut s = 0i32;
    for j in 0..16 {
        s += super::scalar::bsum(y, j) * sm[8 + j / 2] as i32;
    }
    s
}

#[inline(always)]
unsafe fn q4_k_body<I: Isa>(n: usize, w: *const u8, a: *const u8) -> f32 {
    let mut acc = 0f32;
    for i in 0..n / 256 {
        let x = w.add(i * 144);
        let y = a.add(i * 292);
        let sm: [u8; 16] = std::mem::transmute(k4_scales_mins(x.add(4)));
        let q4 = x.add(16);
        let q8 = y.add(4) as *const i8;
        let mut v = vdupq_n_s32(0);
        for j in 0..4 {
            let (l0, h0) = nibbles(q4.add(j * 32));
            let (l1, h1) = nibbles(q4.add(j * 32 + 16));
            let lo = vaddq_s32(
                dot16::<I>(vreinterpretq_s8_u8(l0), vld1q_s8(q8.add(j * 64))),
                dot16::<I>(vreinterpretq_s8_u8(l1), vld1q_s8(q8.add(j * 64 + 16))),
            );
            let hi = vaddq_s32(
                dot16::<I>(vreinterpretq_s8_u8(h0), vld1q_s8(q8.add(j * 64 + 32))),
                dot16::<I>(vreinterpretq_s8_u8(h1), vld1q_s8(q8.add(j * 64 + 48))),
            );
            v = vmlaq_n_s32(v, lo, sm[2 * j] as i32);
            v = vmlaq_n_s32(v, hi, sm[2 * j + 1] as i32);
        }
        let s1 = vaddvq_s32(v);
        acc =
            super::scalar::k_step(acc, s1, min_sum(y, &sm), f16_to_f32(rd16(x)), f16_to_f32(rd16(x.add(2))), rdf32(y));
    }
    acc
}

#[inline(always)]
unsafe fn q5_k_body<I: Isa>(n: usize, w: *const u8, a: *const u8) -> f32 {
    let mut acc = 0f32;
    let sixteen = vdupq_n_u8(16);
    for i in 0..n / 256 {
        let x = w.add(i * 176);
        let y = a.add(i * 292);
        let sm: [u8; 16] = std::mem::transmute(k4_scales_mins(x.add(4)));
        let (qh0, qh1) = (vld1q_u8(x.add(16)), vld1q_u8(x.add(32)));
        let q4 = x.add(48);
        let q8 = y.add(4) as *const i8;
        let mut v = vdupq_n_s32(0);
        for j in 0..4 {
            let (m1, m2) = (vdupq_n_u8(1 << (2 * j)), vdupq_n_u8(2 << (2 * j)));
            let high = |h: uint8x16_t, m: uint8x16_t| vandq_u8(vtstq_u8(h, m), sixteen);
            let (l0, h0) = nibbles(q4.add(j * 32));
            let (l1, h1) = nibbles(q4.add(j * 32 + 16));
            let l0 = vreinterpretq_s8_u8(vaddq_u8(l0, high(qh0, m1)));
            let l1 = vreinterpretq_s8_u8(vaddq_u8(l1, high(qh1, m1)));
            let h0 = vreinterpretq_s8_u8(vaddq_u8(h0, high(qh0, m2)));
            let h1 = vreinterpretq_s8_u8(vaddq_u8(h1, high(qh1, m2)));
            let lo = vaddq_s32(dot16::<I>(l0, vld1q_s8(q8.add(j * 64))), dot16::<I>(l1, vld1q_s8(q8.add(j * 64 + 16))));
            let hi =
                vaddq_s32(dot16::<I>(h0, vld1q_s8(q8.add(j * 64 + 32))), dot16::<I>(h1, vld1q_s8(q8.add(j * 64 + 48))));
            v = vmlaq_n_s32(v, lo, sm[2 * j] as i32);
            v = vmlaq_n_s32(v, hi, sm[2 * j + 1] as i32);
        }
        let s1 = vaddvq_s32(v);
        acc =
            super::scalar::k_step(acc, s1, min_sum(y, &sm), f16_to_f32(rd16(x)), f16_to_f32(rd16(x.add(2))), rdf32(y));
    }
    acc
}

#[inline(always)]
unsafe fn q6_k_body<I: Isa>(n: usize, w: *const u8, a: *const u8) -> f32 {
    let mut acc = 0f32;
    let (m4, m3, off) = (vdupq_n_u8(0x0f), vdupq_n_u8(3), vdupq_n_s8(32));
    for i in 0..n / 256 {
        let x = w.add(i * 210);
        let y = a.add(i * 292);
        let sc = x.add(192) as *const i8;
        let q8 = y.add(4) as *const i8;
        let mut v = vdupq_n_s32(0);
        for half in 0..2 {
            let ql = x.add(64 * half);
            let qh = x.add(128 + 32 * half);
            for k in 0..2 {
                // 16 positions l = 16k..16k+16 of this half, in its four quarters
                let h = vld1q_u8(qh.add(16 * k));
                let (a, b) = (vld1q_u8(ql.add(16 * k)), vld1q_u8(ql.add(32 + 16 * k)));
                let q = |low: uint8x16_t, hb: uint8x16_t| {
                    vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(low, vshlq_n_u8::<4>(vandq_u8(hb, m3)))), off)
                };
                let quarters = [
                    q(vandq_u8(a, m4), h),
                    q(vandq_u8(b, m4), vshrq_n_u8::<2>(h)),
                    q(vshrq_n_u8::<4>(a), vshrq_n_u8::<4>(h)),
                    q(vshrq_n_u8::<4>(b), vshrq_n_u8::<6>(h)),
                ];
                for (qi, w8) in quarters.iter().enumerate() {
                    // values at aux positions half*128 + qi*32 + 16k: one 16-value group
                    let g = (half * 128 + qi * 32 + 16 * k) / 16;
                    let d = dot16::<I>(*w8, vld1q_s8(q8.add(g * 16)));
                    v = vmlaq_n_s32(v, d, *sc.add(g) as i32);
                }
            }
        }
        let isum = vaddvq_s32(v);
        acc = (isum as f32 * f16_to_f32(rd16(x.add(208)))).mul_add(rdf32(y), acc);
    }
    acc
}

#[inline(always)]
unsafe fn iq4_xs_body<I: Isa>(n: usize, w: *const u8, a: *const u8) -> f32 {
    let table = vld1q_s8(KVALUES_IQ4NL.as_ptr());
    let mut acc = 0f32;
    for i in 0..n / 256 {
        let x = w.add(i * 136);
        let y = a.add(i * 292);
        let q8 = y.add(4) as *const i8;
        let mut v = vdupq_n_s32(0);
        for ib in 0..8 {
            let (lo, hi) = nibbles(x.add(8 + ib * 16));
            let d = vaddq_s32(
                dot16::<I>(vqtbl1q_s8(table, lo), vld1q_s8(q8.add(ib * 32))),
                dot16::<I>(vqtbl1q_s8(table, hi), vld1q_s8(q8.add(ib * 32 + 16))),
            );
            v = vmlaq_n_s32(v, d, iq4_xs_scale(x, ib));
        }
        let s = vaddvq_s32(v);
        acc = (s as f32 * f16_to_f32(rd16(x))).mul_add(rdf32(y), acc);
    }
    acc
}

both!(dot_q4_k, q4_k_body);
both!(dot_q5_k, q5_k_body);
both!(dot_q6_k, q6_k_body);
both!(dot_iq4_xs, iq4_xs_body);

// ---------------------------------------------------------------- float weights

/// The float-weight dot product in the lanes and order of the x86 kernels (see
/// `scalar::dot_float`): eight accumulators of four lanes stand for four of eight.
#[inline(always)]
unsafe fn dot_float(n: usize, w: impl Fn(usize) -> float32x4_t, wt: impl Fn(usize) -> f32, a: *const f32) -> f32 {
    let mut acc = [vdupq_n_f32(0.0); 8];
    let mut i = 0;
    while i + 32 <= n {
        for k in 0..4 {
            let j = i + 8 * k;
            acc[2 * k] = vfmaq_f32(acc[2 * k], w(j), vld1q_f32(a.add(j)));
            acc[2 * k + 1] = vfmaq_f32(acc[2 * k + 1], w(j + 4), vld1q_f32(a.add(j + 4)));
        }
        i += 32;
    }
    while i + 8 <= n {
        acc[0] = vfmaq_f32(acc[0], w(i), vld1q_f32(a.add(i)));
        acc[1] = vfmaq_f32(acc[1], w(i + 4), vld1q_f32(a.add(i + 4)));
        i += 8;
    }
    // lanes 0..3 and 4..7 of (a0 + a1) + (a2 + a3)
    let lo = vaddq_f32(vaddq_f32(acc[0], acc[2]), vaddq_f32(acc[4], acc[6]));
    let hi = vaddq_f32(vaddq_f32(acc[1], acc[3]), vaddq_f32(acc[5], acc[7]));
    let s4 = vaddq_f32(lo, hi);
    let mut s =
        (vgetq_lane_f32::<0>(s4) + vgetq_lane_f32::<2>(s4)) + (vgetq_lane_f32::<1>(s4) + vgetq_lane_f32::<3>(s4));
    while i < n {
        s += wt(i) * *a.add(i);
        i += 1;
    }
    s
}

pub unsafe fn dot_f32(n: usize, w: *const u8, a: *const u8) -> f32 {
    let w = w as *const f32;
    dot_float(n, |j| vld1q_f32(w.add(j)), |j| *w.add(j), a as *const f32)
}

pub unsafe fn dot_f16(n: usize, w: *const u8, a: *const u8) -> f32 {
    let w = w as *const u16;
    dot_float(n, |j| f16x4_to_f32(vld1_u16(w.add(j))), |j| f16_to_f32(*w.add(j)), a as *const f32)
}

/// Four f16 values to f32 (exact). FCVTL is in every ARMv8 CPU, though Rust ties its
/// intrinsic to the later FP16 extension, so it is written out.
#[inline(always)]
pub unsafe fn f16x4_to_f32(h: uint16x4_t) -> float32x4_t {
    let r: float32x4_t;
    std::arch::asm!("fcvtl {0:v}.4s, {1:v}.4h", out(vreg) r, in(vreg) h, options(pure, nomem, nostack));
    r
}

pub unsafe fn dot_bf16(n: usize, w: *const u8, a: *const u8) -> f32 {
    let w = w as *const u16;
    dot_float(
        n,
        |j| vreinterpretq_f32_u32(vshll_n_u16::<16>(vld1_u16(w.add(j)))),
        |j| bf16_to_f32(*w.add(j)),
        a as *const f32,
    )
}
