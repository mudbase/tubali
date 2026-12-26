//! Reference (portable) kernels. They are the ground truth the SIMD kernels are tested against.

use crate::f16::{bf16_to_f32, f16_to_f32};
use std::ptr;

pub(crate) const KMASK1: u32 = 0x3f3f_3f3f;
pub(crate) const KMASK2: u32 = 0x0f0f_0f0f;
pub(crate) const KMASK3: u32 = 0x0303_0303;

#[inline(always)]
pub(crate) unsafe fn rd16(p: *const u8) -> u16 {
    ptr::read_unaligned(p as *const u16)
}
#[inline(always)]
pub(crate) unsafe fn rdf32(p: *const u8) -> f32 {
    ptr::read_unaligned(p as *const f32)
}
#[inline(always)]
pub(crate) unsafe fn rd32(p: *const u8) -> u32 {
    ptr::read_unaligned(p as *const u32)
}

/// Q4_K / Q5_K: unpack 12 bytes into 8 six-bit scales (bytes 0..8) and 8 mins (bytes 8..16).
#[inline(always)]
pub(crate) unsafe fn k4_scales_mins(sc: *const u8) -> [u32; 4] {
    let mut u = [0u32; 4];
    ptr::copy_nonoverlapping(sc, u.as_mut_ptr() as *mut u8, 12);
    u[3] = ((u[2] >> 4) & KMASK2) | (((u[1] >> 6) & KMASK3) << 4);
    let uaux = u[1] & KMASK1;
    u[1] = (u[2] & KMASK2) | (((u[0] >> 6) & KMASK3) << 4);
    u[2] = uaux;
    u[0] &= KMASK1;
    u
}

/// Q3_K: unpack 12 bytes into 16 signed six-bit scales (still offset by 32).
#[inline(always)]
pub(crate) unsafe fn q3k_scales(sc: *const u8) -> [i8; 16] {
    const M1: u32 = 0x0303_0303;
    const M2: u32 = 0x0f0f_0f0f;
    let mut a = [0u32; 4];
    ptr::copy_nonoverlapping(sc, a.as_mut_ptr() as *mut u8, 12);
    let tmp = a[2];
    a[2] = ((a[0] >> 4) & M2) | (((tmp >> 4) & M1) << 4);
    a[3] = ((a[1] >> 4) & M2) | (((tmp >> 6) & M1) << 4);
    a[0] = (a[0] & M2) | ((tmp & M1) << 4);
    a[1] = (a[1] & M2) | (((tmp >> 2) & M1) << 4);
    std::mem::transmute::<[u32; 4], [i8; 16]>(a)
}

// ---------------------------------------------------------------- activation quantizers

/// Quantize `x` (a multiple of 32 long) into Q8 blocks of 40 bytes: f32 d, f32 d*sum(q), 32 x i8.
pub fn quantize_q8_0_act(x: &[f32], out: &mut [u8]) {
    let nb = x.len() / 32;
    assert!(out.len() >= nb * 40);
    for i in 0..nb {
        let xs = &x[i * 32..i * 32 + 32];
        let amax = xs.iter().fold(0f32, |m, v| m.max(v.abs()));
        let d = amax / 127.0;
        let id = if amax != 0.0 { 127.0 / amax } else { 0.0 };
        let o = &mut out[i * 40..i * 40 + 40];
        let mut sum = 0i32;
        for j in 0..32 {
            let q = (xs[j] * id).round_ties_even() as i32;
            let q = q.clamp(-127, 127);
            sum += q;
            o[8 + j] = q as i8 as u8;
        }
        // ggml keeps these scales as f16; round them the same way so results match it.
        let d16 = crate::f16::f16_to_f32(crate::f16::f32_to_f16(d));
        o[0..4].copy_from_slice(&d16.to_le_bytes());
        o[4..6].copy_from_slice(&crate::f16::f32_to_f16(d * sum as f32).to_le_bytes());
        o[6..8].copy_from_slice(&(sum as i16).to_le_bytes());
    }
}

/// Quantize `x` (a multiple of 256 long) into ggml's block_q8_K layout (292 bytes per block).
pub fn quantize_q8k_act(x: &[f32], out: &mut [u8]) {
    let nb = x.len() / 256;
    assert!(out.len() >= nb * 292);
    for i in 0..nb {
        let xs = &x[i * 256..i * 256 + 256];
        let o = &mut out[i * 292..i * 292 + 292];
        let mut max = 0f32;
        let mut amax = 0f32;
        for &v in xs {
            if v.abs() > amax {
                amax = v.abs();
                max = v;
            }
        }
        if amax == 0.0 {
            o.fill(0);
            continue;
        }
        let iscale = -127.0 / max;
        for j in 0..256 {
            let q = ((iscale * xs[j]).round_ties_even() as i32).min(127);
            o[4 + j] = q as i8 as u8;
        }
        for j in 0..16 {
            let mut s = 0i32;
            for k in 0..16 {
                s += o[4 + j * 16 + k] as i8 as i32;
            }
            o[260 + j * 2..262 + j * 2].copy_from_slice(&(s as i16).to_le_bytes());
        }
        o[0..4].copy_from_slice(&(1.0 / iscale).to_le_bytes());
    }
}

// ---------------------------------------------------------------- dot products (weight row x activation row)

/// The dot product of float weights that every path computes, so x86 and ARM give the
/// same bits: 32 lanes of fused multiply-adds (four accumulators of eight lanes, a run of
/// 8 left over going to the first), the accumulators added lane by lane as
/// `(a0 + a1) + (a2 + a3)`, the eight lanes summed as
/// `((l0 + l4) + (l2 + l6)) + ((l1 + l5) + (l3 + l7))`, then the last values one by one.
#[inline(always)]
pub unsafe fn dot_float(n: usize, w: impl Fn(usize) -> f32, a: *const f32) -> f32 {
    let mut acc = [[0f32; 8]; 4];
    let mut i = 0;
    while i + 32 <= n {
        for (k, ak) in acc.iter_mut().enumerate() {
            for (l, x) in ak.iter_mut().enumerate() {
                let j = i + 8 * k + l;
                *x = w(j).mul_add(ptr::read_unaligned(a.add(j)), *x);
            }
        }
        i += 32;
    }
    while i + 8 <= n {
        for (l, x) in acc[0].iter_mut().enumerate() {
            *x = w(i + l).mul_add(ptr::read_unaligned(a.add(i + l)), *x);
        }
        i += 8;
    }
    let v: [f32; 8] = std::array::from_fn(|l| (acc[0][l] + acc[1][l]) + (acc[2][l] + acc[3][l]));
    let mut s = ((v[0] + v[4]) + (v[2] + v[6])) + ((v[1] + v[5]) + (v[3] + v[7]));
    while i < n {
        s += w(i) * ptr::read_unaligned(a.add(i));
        i += 1;
    }
    s
}

pub unsafe fn dot_f32(n: usize, w: *const u8, a: *const u8) -> f32 {
    let w = w as *const f32;
    dot_float(n, |i| ptr::read_unaligned(w.add(i)), a as *const f32)
}

pub unsafe fn dot_f16(n: usize, w: *const u8, a: *const u8) -> f32 {
    dot_float(n, |i| f16_to_f32(rd16(w.add(i * 2))), a as *const f32)
}

pub unsafe fn dot_bf16(n: usize, w: *const u8, a: *const u8) -> f32 {
    dot_float(n, |i| bf16_to_f32(rd16(w.add(i * 2))), a as *const f32)
}

/// The float step every kernel for the 32-value formats (Q4_0, Q5_0, Q8_0, IQ4_NL, MXFP4)
/// takes after a block's exact integer sum `s`, block after block:
/// `acc = fma(f32(s) * d_w, d_a, acc)`. The scalar, NEON, AVX2, AVX-512 and AMX kernels
/// all take exactly these steps, so they give the same bits on every CPU, and a row's result
/// does not depend on whether it was computed alone or in a batch.
#[inline(always)]
pub(crate) fn q32_step(acc: f32, s: i32, dw: f32, da: f32) -> f32 {
    (s as f32 * dw).mul_add(da, acc)
}

/// A Q8 activation block's `d * sum(q)` (rounded to f16, as ggml keeps it).
#[inline(always)]
pub(crate) unsafe fn act_s(y: *const u8) -> f32 {
    f16_to_f32(rd16(y.add(4)))
}

/// A Q8 activation block's exact `sum(q)`.
#[inline(always)]
#[cfg_attr(not(target_arch = "x86_64"), allow(dead_code))]
pub(crate) unsafe fn act_isum(y: *const u8) -> i32 {
    rd16(y.add(6)) as i16 as i32
}

pub unsafe fn dot_q4_0(n: usize, w: *const u8, a: *const u8) -> f32 {
    let mut sum = 0f32;
    for i in 0..n / 32 {
        let x = w.add(i * 18);
        let y = a.add(i * 40);
        let yq = y.add(8) as *const i8;
        let mut s = 0i32;
        for j in 0..16 {
            let b = *x.add(2 + j);
            s += ((b & 0xf) as i32 - 8) * *yq.add(j) as i32;
            s += ((b >> 4) as i32 - 8) * *yq.add(j + 16) as i32;
        }
        sum = q32_step(sum, s, f16_to_f32(rd16(x)), rdf32(y));
    }
    sum
}

pub unsafe fn dot_q4_1(n: usize, w: *const u8, a: *const u8) -> f32 {
    let mut sum = 0f32;
    for i in 0..n / 32 {
        let x = w.add(i * 20);
        let y = a.add(i * 40);
        let yq = y.add(8) as *const i8;
        let mut s = 0i32;
        for j in 0..16 {
            let b = *x.add(4 + j);
            s += (b & 0xf) as i32 * *yq.add(j) as i32;
            s += (b >> 4) as i32 * *yq.add(j + 16) as i32;
        }
        sum += f16_to_f32(rd16(x)) * rdf32(y) * s as f32 + f16_to_f32(rd16(x.add(2))) * act_s(y);
    }
    sum
}

pub unsafe fn dot_q5_0(n: usize, w: *const u8, a: *const u8) -> f32 {
    let mut sum = 0f32;
    for i in 0..n / 32 {
        let x = w.add(i * 22);
        let y = a.add(i * 40);
        let yq = y.add(8) as *const i8;
        let qh = rd32(x.add(2));
        let mut s = 0i32;
        for j in 0..16 {
            let b = *x.add(6 + j);
            let h0 = ((qh >> j) << 4) & 0x10;
            let h1 = (qh >> (j + 12)) & 0x10;
            s += (((b & 0xf) as u32 | h0) as i32 - 16) * *yq.add(j) as i32;
            s += (((b >> 4) as u32 | h1) as i32 - 16) * *yq.add(j + 16) as i32;
        }
        sum = q32_step(sum, s, f16_to_f32(rd16(x)), rdf32(y));
    }
    sum
}

pub unsafe fn dot_q5_1(n: usize, w: *const u8, a: *const u8) -> f32 {
    let mut sum = 0f32;
    for i in 0..n / 32 {
        let x = w.add(i * 24);
        let y = a.add(i * 40);
        let yq = y.add(8) as *const i8;
        let qh = rd32(x.add(4));
        let mut s = 0i32;
        for j in 0..16 {
            let b = *x.add(8 + j);
            let h0 = ((qh >> j) << 4) & 0x10;
            let h1 = (qh >> (j + 12)) & 0x10;
            s += ((b & 0xf) as u32 | h0) as i32 * *yq.add(j) as i32;
            s += ((b >> 4) as u32 | h1) as i32 * *yq.add(j + 16) as i32;
        }
        sum += f16_to_f32(rd16(x)) * rdf32(y) * s as f32 + f16_to_f32(rd16(x.add(2))) * act_s(y);
    }
    sum
}

pub unsafe fn dot_q8_0(n: usize, w: *const u8, a: *const u8) -> f32 {
    let mut sum = 0f32;
    for i in 0..n / 32 {
        let x = w.add(i * 34);
        let y = a.add(i * 40);
        let xq = x.add(2) as *const i8;
        let yq = y.add(8) as *const i8;
        let mut s = 0i32;
        for j in 0..32 {
            s += *xq.add(j) as i32 * *yq.add(j) as i32;
        }
        sum = q32_step(sum, s, f16_to_f32(rd16(x)), rdf32(y));
    }
    sum
}

#[inline(always)]
pub(crate) unsafe fn bsum(y: *const u8, j: usize) -> i32 {
    ptr::read_unaligned(y.add(260 + j * 2) as *const i16) as i32
}

pub unsafe fn dot_q2_k(n: usize, w: *const u8, a: *const u8) -> f32 {
    let mut sumf = 0f32;
    for i in 0..n / 256 {
        let x = w.add(i * 84);
        let y = a.add(i * 292);
        let sc = x;
        let mut q2 = x.add(16);
        let mut q8 = y.add(4) as *const i8;
        let mut summs = 0i32;
        for j in 0..16 {
            summs += bsum(y, j) * (*sc.add(j) >> 4) as i32;
        }
        let yd = rdf32(y);
        let dall = yd * f16_to_f32(rd16(x.add(80)));
        let dmin = yd * f16_to_f32(rd16(x.add(82)));
        let mut isum = 0i32;
        let mut is = 0;
        for _k in 0..2 {
            let mut shift = 0;
            for _j in 0..4 {
                let d = (*sc.add(is) & 0xf) as i32;
                is += 1;
                let mut isuml = 0i32;
                for l in 0..16 {
                    isuml += *q8.add(l) as i32 * ((*q2.add(l) >> shift) & 3) as i32;
                }
                isum += d * isuml;
                let d = (*sc.add(is) & 0xf) as i32;
                is += 1;
                isuml = 0;
                for l in 16..32 {
                    isuml += *q8.add(l) as i32 * ((*q2.add(l) >> shift) & 3) as i32;
                }
                isum += d * isuml;
                shift += 2;
                q8 = q8.add(32);
            }
            q2 = q2.add(32);
        }
        sumf += dall * isum as f32 - dmin * summs as f32;
    }
    sumf
}

pub unsafe fn dot_q3_k(n: usize, w: *const u8, a: *const u8) -> f32 {
    let mut sumf = 0f32;
    let mut aux8 = [0i8; 256];
    for i in 0..n / 256 {
        let x = w.add(i * 110);
        let y = a.add(i * 292);
        let hm = x;
        let mut q3 = x.add(32);
        let mut m: u8 = 1;
        let mut ai = 0usize;
        for _j in 0..2 {
            for shift in [0u32, 2, 4, 6] {
                for l in 0..32 {
                    let v = ((*q3.add(l) >> shift) & 3) as i8;
                    aux8[ai + l] = v - if *hm.add(l) & m != 0 { 0 } else { 4 };
                }
                ai += 32;
                m <<= 1;
            }
            q3 = q3.add(32);
        }
        let scales = q3k_scales(x.add(96));
        let q8 = y.add(4) as *const i8;
        let mut isum = 0i32;
        for j in 0..16 {
            let sc = scales[j] as i32 - 32;
            let mut s = 0i32;
            for l in 0..16 {
                s += *q8.add(j * 16 + l) as i32 * aux8[j * 16 + l] as i32;
            }
            isum += sc * s;
        }
        sumf += f16_to_f32(rd16(x.add(108))) * rdf32(y) * isum as f32;
    }
    sumf
}

/// The float step of the K-quants with mins (Q4_K, Q5_K), once per 256-value block: the
/// block's exact integer sums `s1` (scaled weights times activations) and `s2` (mins times
/// activation sums) are rounded to f32 once each and scaled by the weight's d and dmin,
/// and the result goes into the accumulator by the activation's scale in one fused step.
/// Every K-quant kernel, scalar or SIMD, takes exactly these steps (see `kq.rs`).
#[inline(always)]
pub(crate) fn k_step(acc: f32, s1: i32, s2: i32, dw: f32, dminw: f32, da: f32) -> f32 {
    let r = (-dminw).mul_add(s2 as f32, s1 as f32 * dw);
    r.mul_add(da, acc)
}

pub unsafe fn dot_q4_k(n: usize, w: *const u8, a: *const u8) -> f32 {
    let mut acc = 0f32;
    for i in 0..n / 256 {
        let x = w.add(i * 144);
        let y = a.add(i * 292);
        let u = k4_scales_mins(x.add(4));
        let sm: [u8; 16] = std::mem::transmute(u);
        let q4 = x.add(16);
        let q8 = y.add(4) as *const i8;
        let mut sumi = 0i32;
        for j in 0..16 {
            sumi += bsum(y, j) * sm[8 + j / 2] as i32;
        }
        let mut isum = 0i32;
        for j in 0..4 {
            let mut lo = 0i32;
            let mut hi = 0i32;
            for l in 0..32 {
                let b = *q4.add(j * 32 + l);
                lo += (b & 0xf) as i32 * *q8.add(j * 64 + l) as i32;
                hi += (b >> 4) as i32 * *q8.add(j * 64 + 32 + l) as i32;
            }
            isum += sm[2 * j] as i32 * lo + sm[2 * j + 1] as i32 * hi;
        }
        acc = k_step(acc, isum, sumi, f16_to_f32(rd16(x)), f16_to_f32(rd16(x.add(2))), rdf32(y));
    }
    acc
}

pub unsafe fn dot_q5_k(n: usize, w: *const u8, a: *const u8) -> f32 {
    let mut acc = 0f32;
    for i in 0..n / 256 {
        let x = w.add(i * 176);
        let y = a.add(i * 292);
        let u = k4_scales_mins(x.add(4));
        let sm: [u8; 16] = std::mem::transmute(u);
        let qh = x.add(16);
        let q4 = x.add(48);
        let q8 = y.add(4) as *const i8;
        let mut sumi = 0i32;
        for j in 0..16 {
            sumi += bsum(y, j) * sm[8 + j / 2] as i32;
        }
        let mut isum = 0i32;
        let mut m1: u8 = 1;
        let mut m2: u8 = 2;
        for j in 0..4 {
            let mut lo = 0i32;
            let mut hi = 0i32;
            for l in 0..32 {
                let b = *q4.add(j * 32 + l);
                let h = *qh.add(l);
                let v0 = (b & 0xf) as i32 + if h & m1 != 0 { 16 } else { 0 };
                let v1 = (b >> 4) as i32 + if h & m2 != 0 { 16 } else { 0 };
                lo += v0 * *q8.add(j * 64 + l) as i32;
                hi += v1 * *q8.add(j * 64 + 32 + l) as i32;
            }
            isum += sm[2 * j] as i32 * lo + sm[2 * j + 1] as i32 * hi;
            m1 <<= 2;
            m2 <<= 2;
        }
        acc = k_step(acc, isum, sumi, f16_to_f32(rd16(x)), f16_to_f32(rd16(x.add(2))), rdf32(y));
    }
    acc
}

pub unsafe fn dot_q6_k(n: usize, w: *const u8, a: *const u8) -> f32 {
    let mut acc = 0f32;
    let mut aux8 = [0i8; 256];
    for i in 0..n / 256 {
        let x = w.add(i * 210);
        let y = a.add(i * 292);
        let mut ql = x;
        let mut qh = x.add(128);
        let sc = x.add(192) as *const i8;
        let mut ai = 0;
        for _ in 0..2 {
            for l in 0..32 {
                let h = *qh.add(l);
                aux8[ai + l] = ((*ql.add(l) & 0xf) | ((h & 3) << 4)) as i8 - 32;
                aux8[ai + l + 32] = ((*ql.add(l + 32) & 0xf) | (((h >> 2) & 3) << 4)) as i8 - 32;
                aux8[ai + l + 64] = ((*ql.add(l) >> 4) | (((h >> 4) & 3) << 4)) as i8 - 32;
                aux8[ai + l + 96] = ((*ql.add(l + 32) >> 4) | (((h >> 6) & 3) << 4)) as i8 - 32;
            }
            ai += 128;
            ql = ql.add(64);
            qh = qh.add(32);
        }
        let q8 = y.add(4) as *const i8;
        let mut isum = 0i32;
        for j in 0..16 {
            let mut s = 0i32;
            for l in 0..16 {
                s += *q8.add(j * 16 + l) as i32 * aux8[j * 16 + l] as i32;
            }
            isum += *sc.add(j) as i32 * s;
        }
        acc = (isum as f32 * f16_to_f32(rd16(x.add(208)))).mul_add(rdf32(y), acc);
    }
    acc
}

// ---------------------------------------------------------------- dequantization

pub unsafe fn dequant_q4_0(x: *const u8, y: &mut [f32]) {
    for i in 0..y.len() / 32 {
        let b = x.add(i * 18);
        let d = f16_to_f32(rd16(b));
        for j in 0..16 {
            let q = *b.add(2 + j);
            y[i * 32 + j] = ((q & 0xf) as i32 - 8) as f32 * d;
            y[i * 32 + j + 16] = ((q >> 4) as i32 - 8) as f32 * d;
        }
    }
}

pub unsafe fn dequant_q4_1(x: *const u8, y: &mut [f32]) {
    for i in 0..y.len() / 32 {
        let b = x.add(i * 20);
        let d = f16_to_f32(rd16(b));
        let m = f16_to_f32(rd16(b.add(2)));
        for j in 0..16 {
            let q = *b.add(4 + j);
            y[i * 32 + j] = (q & 0xf) as f32 * d + m;
            y[i * 32 + j + 16] = (q >> 4) as f32 * d + m;
        }
    }
}

pub unsafe fn dequant_q5_0(x: *const u8, y: &mut [f32]) {
    for i in 0..y.len() / 32 {
        let b = x.add(i * 22);
        let d = f16_to_f32(rd16(b));
        let qh = rd32(b.add(2));
        for j in 0..16 {
            let q = *b.add(6 + j);
            let h0 = ((qh >> j) << 4) & 0x10;
            let h1 = (qh >> (j + 12)) & 0x10;
            y[i * 32 + j] = (((q & 0xf) as u32 | h0) as i32 - 16) as f32 * d;
            y[i * 32 + j + 16] = (((q >> 4) as u32 | h1) as i32 - 16) as f32 * d;
        }
    }
}

pub unsafe fn dequant_q5_1(x: *const u8, y: &mut [f32]) {
    for i in 0..y.len() / 32 {
        let b = x.add(i * 24);
        let d = f16_to_f32(rd16(b));
        let m = f16_to_f32(rd16(b.add(2)));
        let qh = rd32(b.add(4));
        for j in 0..16 {
            let q = *b.add(8 + j);
            let h0 = ((qh >> j) << 4) & 0x10;
            let h1 = (qh >> (j + 12)) & 0x10;
            y[i * 32 + j] = ((q & 0xf) as u32 | h0) as f32 * d + m;
            y[i * 32 + j + 16] = ((q >> 4) as u32 | h1) as f32 * d + m;
        }
    }
}

pub unsafe fn dequant_q8_0(x: *const u8, y: &mut [f32]) {
    for i in 0..y.len() / 32 {
        let b = x.add(i * 34);
        let d = f16_to_f32(rd16(b));
        for j in 0..32 {
            y[i * 32 + j] = (*b.add(2 + j) as i8) as f32 * d;
        }
    }
}

pub unsafe fn dequant_q2_k(x: *const u8, y: &mut [f32]) {
    let mut o = 0;
    for i in 0..y.len() / 256 {
        let b = x.add(i * 84);
        let d = f16_to_f32(rd16(b.add(80)));
        let min = f16_to_f32(rd16(b.add(82)));
        let mut q = b.add(16);
        let mut is = 0;
        for _n in 0..2 {
            let mut shift = 0;
            for _j in 0..4 {
                let sc = *b.add(is);
                is += 1;
                let (dl, ml) = (d * (sc & 0xf) as f32, min * (sc >> 4) as f32);
                for l in 0..16 {
                    y[o] = dl * ((*q.add(l) >> shift) & 3) as f32 - ml;
                    o += 1;
                }
                let sc = *b.add(is);
                is += 1;
                let (dl, ml) = (d * (sc & 0xf) as f32, min * (sc >> 4) as f32);
                for l in 0..16 {
                    y[o] = dl * ((*q.add(l + 16) >> shift) & 3) as f32 - ml;
                    o += 1;
                }
                shift += 2;
            }
            q = q.add(32);
        }
    }
}

pub unsafe fn dequant_q3_k(x: *const u8, y: &mut [f32]) {
    let mut o = 0;
    for i in 0..y.len() / 256 {
        let b = x.add(i * 110);
        let d_all = f16_to_f32(rd16(b.add(108)));
        let hm = b;
        let mut q = b.add(32);
        let scales = q3k_scales(b.add(96));
        let mut m: u8 = 1;
        let mut is = 0;
        for _n in 0..2 {
            let mut shift = 0;
            for _j in 0..4 {
                let dl = d_all * (scales[is] as i32 - 32) as f32;
                is += 1;
                for l in 0..16 {
                    let v = ((*q.add(l) >> shift) & 3) as i32 - if *hm.add(l) & m != 0 { 0 } else { 4 };
                    y[o] = dl * v as f32;
                    o += 1;
                }
                let dl = d_all * (scales[is] as i32 - 32) as f32;
                is += 1;
                for l in 0..16 {
                    let v = ((*q.add(l + 16) >> shift) & 3) as i32 - if *hm.add(l + 16) & m != 0 { 0 } else { 4 };
                    y[o] = dl * v as f32;
                    o += 1;
                }
                shift += 2;
                m <<= 1;
            }
            q = q.add(32);
        }
    }
}

#[inline(always)]
fn scale_min_k4(j: usize, q: &[u8]) -> (u8, u8) {
    if j < 4 {
        (q[j] & 63, q[j + 4] & 63)
    } else {
        ((q[j + 4] & 0xf) | ((q[j - 4] >> 6) << 4), (q[j + 4] >> 4) | ((q[j] >> 6) << 4))
    }
}

pub unsafe fn dequant_q4_k(x: *const u8, y: &mut [f32]) {
    let mut o = 0;
    for i in 0..y.len() / 256 {
        let b = x.add(i * 144);
        let d = f16_to_f32(rd16(b));
        let min = f16_to_f32(rd16(b.add(2)));
        let sc = std::slice::from_raw_parts(b.add(4), 12);
        let mut q = b.add(16);
        let mut is = 0;
        for _j in 0..4 {
            let (s1, m1) = scale_min_k4(is, sc);
            let (s2, m2) = scale_min_k4(is + 1, sc);
            let (d1, mm1, d2, mm2) = (d * s1 as f32, min * m1 as f32, d * s2 as f32, min * m2 as f32);
            for l in 0..32 {
                y[o + l] = d1 * (*q.add(l) & 0xf) as f32 - mm1;
                y[o + 32 + l] = d2 * (*q.add(l) >> 4) as f32 - mm2;
            }
            o += 64;
            q = q.add(32);
            is += 2;
        }
    }
}

pub unsafe fn dequant_q5_k(x: *const u8, y: &mut [f32]) {
    let mut o = 0;
    for i in 0..y.len() / 256 {
        let b = x.add(i * 176);
        let d = f16_to_f32(rd16(b));
        let min = f16_to_f32(rd16(b.add(2)));
        let sc = std::slice::from_raw_parts(b.add(4), 12);
        let qh = b.add(16);
        let mut ql = b.add(48);
        let mut is = 0;
        let (mut u1, mut u2) = (1u8, 2u8);
        for _j in 0..4 {
            let (s1, m1) = scale_min_k4(is, sc);
            let (s2, m2) = scale_min_k4(is + 1, sc);
            let (d1, mm1, d2, mm2) = (d * s1 as f32, min * m1 as f32, d * s2 as f32, min * m2 as f32);
            for l in 0..32 {
                let h = *qh.add(l);
                y[o + l] = d1 * ((*ql.add(l) & 0xf) as f32 + if h & u1 != 0 { 16.0 } else { 0.0 }) - mm1;
                y[o + 32 + l] = d2 * ((*ql.add(l) >> 4) as f32 + if h & u2 != 0 { 16.0 } else { 0.0 }) - mm2;
            }
            o += 64;
            ql = ql.add(32);
            is += 2;
            u1 <<= 2;
            u2 <<= 2;
        }
    }
}

pub unsafe fn dequant_q6_k(x: *const u8, y: &mut [f32]) {
    let mut o = 0;
    for i in 0..y.len() / 256 {
        let b = x.add(i * 210);
        let d = f16_to_f32(rd16(b.add(208)));
        let mut ql = b;
        let mut qh = b.add(128);
        let mut sc = b.add(192) as *const i8;
        for _n in 0..2 {
            for l in 0..32 {
                let is = l / 16;
                let h = *qh.add(l);
                let q1 = ((*ql.add(l) & 0xf) | ((h & 3) << 4)) as i32 - 32;
                let q2 = ((*ql.add(l + 32) & 0xf) | (((h >> 2) & 3) << 4)) as i32 - 32;
                let q3 = ((*ql.add(l) >> 4) | (((h >> 4) & 3) << 4)) as i32 - 32;
                let q4 = ((*ql.add(l + 32) >> 4) | (((h >> 6) & 3) << 4)) as i32 - 32;
                y[o + l] = d * *sc.add(is) as f32 * q1 as f32;
                y[o + l + 32] = d * *sc.add(is + 2) as f32 * q2 as f32;
                y[o + l + 64] = d * *sc.add(is + 4) as f32 * q3 as f32;
                y[o + l + 96] = d * *sc.add(is + 6) as f32 * q4 as f32;
            }
            o += 128;
            ql = ql.add(64);
            qh = qh.add(32);
            sc = sc.add(8);
        }
    }
}

// ---------------------------------------------------------------- 4-bit table formats
//
// IQ4_NL and MXFP4 keep Q4_0's layout (16 bytes of nibbles per 32 values: low nibbles
// are values 0..16, high nibbles 16..32) but look each nibble up in a table of signed
// values. IQ4_NL blocks start with an f16 scale; MXFP4 blocks with an E8M0 exponent.
// IQ4_XS groups eight IQ4_NL-style sub-blocks under one f16 scale with 6-bit sub-scales.

/// IQ4_NL's non-linear 4-bit values.
pub const KVALUES_IQ4NL: [i8; 16] = [-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113];
/// FP4 (E2M1) values, doubled so they are integers; MXFP4 scales are halved to match.
pub const KVALUES_MXFP4: [i8; 16] = [0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12];

/// Half of an E8M0 scale, `2^(e - 128)` (MXFP4's values are stored doubled).
#[inline(always)]
pub fn e8m0_half(e: u8) -> f32 {
    if e < 2 {
        f32::from_bits(0x0020_0000 << e)
    } else {
        f32::from_bits(((e as u32) - 1) << 23)
    }
}

#[inline(always)]
unsafe fn table_block_isum(qs: *const u8, yq: *const i8, t: &[i8; 16]) -> i32 {
    let mut s = 0i32;
    for j in 0..16 {
        let b = *qs.add(j);
        s += t[(b & 0xf) as usize] as i32 * *yq.add(j) as i32;
        s += t[(b >> 4) as usize] as i32 * *yq.add(j + 16) as i32;
    }
    s
}

pub unsafe fn dot_iq4_nl(n: usize, w: *const u8, a: *const u8) -> f32 {
    let mut sum = 0f32;
    for i in 0..n / 32 {
        let x = w.add(i * 18);
        let y = a.add(i * 40);
        let s = table_block_isum(x.add(2), y.add(8) as *const i8, &KVALUES_IQ4NL);
        sum = q32_step(sum, s, f16_to_f32(rd16(x)), rdf32(y));
    }
    sum
}

pub unsafe fn dot_mxfp4(n: usize, w: *const u8, a: *const u8) -> f32 {
    let mut sum = 0f32;
    for i in 0..n / 32 {
        let x = w.add(i * 17);
        let y = a.add(i * 40);
        let s = table_block_isum(x.add(1), y.add(8) as *const i8, &KVALUES_MXFP4);
        sum = q32_step(sum, s, e8m0_half(*x), rdf32(y));
    }
    sum
}

/// IQ4_XS sub-block `ib`'s scale minus 32.
#[inline(always)]
pub(crate) unsafe fn iq4_xs_scale(x: *const u8, ib: usize) -> i32 {
    let sh = rd16(x.add(2)) as i32;
    let sl = *x.add(4 + ib / 2) as i32;
    (((sl >> (4 * (ib % 2))) & 0xf) | (((sh >> (2 * ib)) & 3) << 4)) - 32
}

/// IQ4_XS against Q8_K activations. Each 256-value block's sum is an exact integer
/// (`sum_ib scale_ib * sum_j value * a`), so every implementation agrees bit for bit:
/// `acc = (s * d_w).mul_add(d_a, acc)` in block order.
pub unsafe fn dot_iq4_xs(n: usize, w: *const u8, a: *const u8) -> f32 {
    let mut acc = 0f32;
    for i in 0..n / 256 {
        let x = w.add(i * 136);
        let y = a.add(i * 292);
        let yq = y.add(4) as *const i8;
        let mut s = 0i32;
        for ib in 0..8 {
            s += iq4_xs_scale(x, ib) * table_block_isum(x.add(8 + ib * 16), yq.add(ib * 32), &KVALUES_IQ4NL);
        }
        acc = (s as f32 * f16_to_f32(rd16(x))).mul_add(rdf32(y), acc);
    }
    acc
}

pub unsafe fn dequant_iq4_nl(x: *const u8, y: &mut [f32]) {
    for i in 0..y.len() / 32 {
        let b = x.add(i * 18);
        let d = f16_to_f32(rd16(b));
        for j in 0..16 {
            let q = *b.add(2 + j);
            y[i * 32 + j] = d * KVALUES_IQ4NL[(q & 0xf) as usize] as f32;
            y[i * 32 + j + 16] = d * KVALUES_IQ4NL[(q >> 4) as usize] as f32;
        }
    }
}

pub unsafe fn dequant_mxfp4(x: *const u8, y: &mut [f32]) {
    for i in 0..y.len() / 32 {
        let b = x.add(i * 17);
        let d = e8m0_half(*b);
        for j in 0..16 {
            let q = *b.add(1 + j);
            y[i * 32 + j] = KVALUES_MXFP4[(q & 0xf) as usize] as f32 * d;
            y[i * 32 + j + 16] = KVALUES_MXFP4[(q >> 4) as usize] as f32 * d;
        }
    }
}

pub unsafe fn dequant_iq4_xs(x: *const u8, y: &mut [f32]) {
    for i in 0..y.len() / 256 {
        let b = x.add(i * 136);
        let d = f16_to_f32(rd16(b));
        for ib in 0..8 {
            let dl = d * iq4_xs_scale(b, ib) as f32;
            let qs = b.add(8 + ib * 16);
            let o = &mut y[i * 256 + ib * 32..i * 256 + ib * 32 + 32];
            for j in 0..16 {
                let q = *qs.add(j);
                o[j] = dl * KVALUES_IQ4NL[(q & 0xf) as usize] as f32;
                o[j + 16] = dl * KVALUES_IQ4NL[(q >> 4) as usize] as f32;
            }
        }
    }
}

// ---------------------------------------------------------------- i-quants (IQ1..IQ3)
//
// Each 256-value block decodes into 256 signed bytes and a scale per sub-block (16 or 32
// values), with value = d * FACTOR * scale * byte. The dot product is then an exact
// integer per block, `s = sum_sub scale * sum_j byte * a`, and every implementation
// finishes the same way: `acc = (s * d_w).mul_add(d_a, acc)` in block order, times
// FACTOR at the end. IQ1's ±1/8 offsets are folded into the bytes as `8 * grid ± 1`.

use super::iq_tables::*;

/// Bytes per block, sub-block count and the overall factor of an i-quant type.
pub(crate) fn iq_shape(ty: crate::GgmlType) -> Option<(usize, usize, f32)> {
    use crate::GgmlType::*;
    Some(match ty {
        IQ2_XXS => (66, 8, 0.125),
        IQ2_XS => (74, 16, 0.125),
        IQ2_S => (82, 16, 0.125),
        IQ3_XXS => (98, 8, 0.25),
        IQ3_S => (110, 8, 1.0),
        IQ1_S => (50, 8, 0.125),
        IQ1_M => (56, 16, 0.125),
        _ => return None,
    })
}

#[inline(always)]
fn put_signed(w: &mut [i8], grid: u64, n: usize, signs: u8, sign_shift: usize) {
    for j in 0..n {
        let g = ((grid >> (8 * j)) & 0xff) as i8;
        w[j] = if signs & KMASK_IQ2XS[(j + sign_shift) & 7] != 0 { -g } else { g };
    }
}

/// Decode block `x` of type `ty` into `w` and `ls`; returns the block scale `d`.
pub(crate) unsafe fn iq_decode(ty: crate::GgmlType, x: *const u8, w: &mut [i8; 256], ls: &mut [i32; 16]) -> f32 {
    use crate::GgmlType::*;
    match ty {
        IQ2_XXS => {
            let qs = x.add(2);
            for ib in 0..8 {
                let a0 = rd32(qs.add(8 * ib));
                let a1 = rd32(qs.add(8 * ib + 4));
                ls[ib] = 2 * (a1 >> 28) as i32 + 1;
                for l in 0..4 {
                    let grid = IQ2XXS_GRID[((a0 >> (8 * l)) & 0xff) as usize];
                    let signs = KSIGNS_IQ2XS[((a1 >> (7 * l)) & 127) as usize];
                    put_signed(&mut w[ib * 32 + l * 8..], grid, 8, signs, 0);
                }
            }
            f16_to_f32(rd16(x))
        }
        IQ2_XS => {
            let (qs, sc) = (x.add(2), x.add(66));
            for ib in 0..8 {
                let s = *sc.add(ib);
                ls[2 * ib] = 2 * (s & 0xf) as i32 + 1;
                ls[2 * ib + 1] = 2 * (s >> 4) as i32 + 1;
                for l in 0..4 {
                    let q = rd16(qs.add(2 * (4 * ib + l)));
                    let grid = IQ2XS_GRID[(q & 511) as usize];
                    put_signed(&mut w[ib * 32 + l * 8..], grid, 8, KSIGNS_IQ2XS[(q >> 9) as usize], 0);
                }
            }
            f16_to_f32(rd16(x))
        }
        IQ2_S => {
            let (qs, signs, qh, sc) = (x.add(2), x.add(34), x.add(66), x.add(74));
            for ib in 0..8 {
                let s = *sc.add(ib);
                ls[2 * ib] = 2 * (s & 0xf) as i32 + 1;
                ls[2 * ib + 1] = 2 * (s >> 4) as i32 + 1;
                let h = *qh.add(ib) as usize;
                for l in 0..4 {
                    let idx = *qs.add(4 * ib + l) as usize | ((h << (8 - 2 * l)) & 0x300);
                    put_signed(&mut w[ib * 32 + l * 8..], IQ2S_GRID[idx], 8, *signs.add(4 * ib + l), 0);
                }
            }
            f16_to_f32(rd16(x))
        }
        IQ3_XXS => {
            let (qs, sas) = (x.add(2), x.add(66));
            for ib in 0..8 {
                let a = rd32(sas.add(4 * ib));
                ls[ib] = 2 * (a >> 28) as i32 + 1;
                for l in 0..4 {
                    let signs = KSIGNS_IQ2XS[((a >> (7 * l)) & 127) as usize];
                    let g1 = IQ3XXS_GRID[*qs.add(8 * ib + 2 * l) as usize] as u64;
                    let g2 = IQ3XXS_GRID[*qs.add(8 * ib + 2 * l + 1) as usize] as u64;
                    put_signed(&mut w[ib * 32 + l * 8..], g1 | (g2 << 32), 8, signs, 0);
                }
            }
            f16_to_f32(rd16(x))
        }
        IQ3_S => {
            let (qs, qh, signs, sc) = (x.add(2), x.add(66), x.add(74), x.add(106));
            for ib in 0..8 {
                let s = *sc.add(ib / 2);
                ls[ib] = 2 * (if ib % 2 == 0 { s & 0xf } else { s >> 4 }) as i32 + 1;
                let h = *qh.add(ib) as usize;
                for l in 0..4 {
                    let i1 = *qs.add(8 * ib + 2 * l) as usize | ((h << (8 - 2 * l)) & 256);
                    let i2 = *qs.add(8 * ib + 2 * l + 1) as usize | ((h << (7 - 2 * l)) & 256);
                    let grid = IQ3S_GRID[i1] as u64 | ((IQ3S_GRID[i2] as u64) << 32);
                    put_signed(&mut w[ib * 32 + l * 8..], grid, 8, *signs.add(4 * ib + l), 0);
                }
            }
            f16_to_f32(rd16(x))
        }
        IQ1_S => {
            let (qs, qh) = (x.add(2), x.add(34));
            for ib in 0..8 {
                let h = rd16(qh.add(2 * ib)) as usize;
                ls[ib] = 2 * ((h >> 12) & 7) as i32 + 1;
                let delta: i8 = if h & 0x8000 != 0 { -1 } else { 1 };
                for l in 0..4 {
                    let grid = IQ1S_GRID[*qs.add(4 * ib + l) as usize | (((h >> (3 * l)) & 7) << 8)];
                    for j in 0..8 {
                        w[ib * 32 + l * 8 + j] = 8 * ((grid >> (8 * j)) as u8 as i8) + delta;
                    }
                }
            }
            f16_to_f32(rd16(x))
        }
        IQ1_M => {
            let (qs, qh, sc) = (x, x.add(32), x.add(48));
            let s = [rd16(sc), rd16(sc.add(2)), rd16(sc.add(4)), rd16(sc.add(6))];
            let d = (s[0] >> 12) | ((s[1] >> 8) & 0x00f0) | ((s[2] >> 4) & 0x0f00) | (s[3] & 0xf000);
            for ib in 0..8 {
                let sh = 6 * (ib % 2);
                ls[2 * ib] = 2 * ((s[ib / 2] >> sh) & 7) as i32 + 1;
                ls[2 * ib + 1] = 2 * ((s[ib / 2] >> (sh + 3)) & 7) as i32 + 1;
                let (h0, h1) = (*qh.add(2 * ib) as usize, *qh.add(2 * ib + 1) as usize);
                let idx = [
                    *qs.add(4 * ib) as usize | ((h0 << 8) & 0x700),
                    *qs.add(4 * ib + 1) as usize | ((h0 << 4) & 0x700),
                    *qs.add(4 * ib + 2) as usize | ((h1 << 8) & 0x700),
                    *qs.add(4 * ib + 3) as usize | ((h1 << 4) & 0x700),
                ];
                let delta = [h0 & 0x08, h0 & 0x80, h1 & 0x08, h1 & 0x80].map(|b| if b != 0 { -1i8 } else { 1 });
                for l in 0..4 {
                    let grid = IQ1S_GRID[idx[l]];
                    for j in 0..8 {
                        w[ib * 32 + l * 8 + j] = 8 * ((grid >> (8 * j)) as u8 as i8) + delta[l];
                    }
                }
            }
            f16_to_f32(d)
        }
        _ => unreachable!(),
    }
}

/// The exact integer sum of an i-quant block against Q8_K values.
#[inline(always)]
fn iq_block_sum(w: &[i8; 256], ls: &[i32; 16], nsub: usize, q8: &[i8]) -> i32 {
    let per = 256 / nsub;
    let mut s = 0i32;
    for sub in 0..nsub {
        let mut t = 0i32;
        for j in sub * per..(sub + 1) * per {
            t += w[j] as i32 * q8[j] as i32;
        }
        s += ls[sub] * t;
    }
    s
}

/// Any i-quant type against Q8_K activations.
pub unsafe fn dot_iq(ty: crate::GgmlType, n: usize, x: *const u8, a: *const u8) -> f32 {
    let (bs, nsub, factor) = iq_shape(ty).unwrap();
    let (mut w, mut ls) = ([0i8; 256], [0i32; 16]);
    let mut acc = 0f32;
    for i in 0..n / 256 {
        let d = iq_decode(ty, x.add(i * bs), &mut w, &mut ls);
        let y = a.add(i * 292);
        let q8 = std::slice::from_raw_parts(y.add(4) as *const i8, 256);
        let s = iq_block_sum(&w, &ls, nsub, q8);
        acc = (s as f32 * d).mul_add(rdf32(y), acc);
    }
    acc * factor
}

pub unsafe fn dequant_iq(ty: crate::GgmlType, x: *const u8, y: &mut [f32]) {
    let (bs, nsub, factor) = iq_shape(ty).unwrap();
    let per = 256 / nsub;
    let (mut w, mut ls) = ([0i8; 256], [0i32; 16]);
    for i in 0..y.len() / 256 {
        let d = iq_decode(ty, x.add(i * bs), &mut w, &mut ls);
        for sub in 0..nsub {
            let dl = d * (ls[sub] as f32 * factor);
            for j in sub * per..(sub + 1) * per {
                y[i * 256 + j] = dl * w[j] as f32;
            }
        }
    }
}

macro_rules! iq_entry {
    ($dot:ident, $deq:ident, $ty:ident) => {
        pub unsafe fn $dot(n: usize, w: *const u8, a: *const u8) -> f32 {
            dot_iq(crate::GgmlType::$ty, n, w, a)
        }
        pub unsafe fn $deq(x: *const u8, y: &mut [f32]) {
            dequant_iq(crate::GgmlType::$ty, x, y)
        }
    };
}
iq_entry!(dot_iq2_xxs, dequant_iq2_xxs, IQ2_XXS);
iq_entry!(dot_iq2_xs, dequant_iq2_xs, IQ2_XS);
iq_entry!(dot_iq2_s, dequant_iq2_s, IQ2_S);
iq_entry!(dot_iq3_xxs, dequant_iq3_xxs, IQ3_XXS);
iq_entry!(dot_iq3_s, dequant_iq3_s, IQ3_S);
iq_entry!(dot_iq1_s, dequant_iq1_s, IQ1_S);
iq_entry!(dot_iq1_m, dequant_iq1_m, IQ1_M);
