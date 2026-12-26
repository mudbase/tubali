//! The 32-value block formats on x86: Q8_0, Q4_0, Q5_0, IQ4_NL and MXFP4 weights times Q8
//! activations.
//!
//! Every kernel here, and the scalar and NEON ones, computes one definition. For each block
//! of a weight row and an activation row, the sum `s = sum(q * a)` is an exact integer, and
//! then, block after block,
//!
//!   acc = fma(f32(s) * d_w, d_a, acc)
//!
//! (see [`super::scalar::q32_step`]). Integer sums come out the same whatever instructions
//! add them up, and the float steps are fixed, so every kernel gives the same bits on every
//! CPU, and a row's result never depends on whether it was computed alone (generation) or
//! in a batch (prompts, checking guesses).
//!
//! - `dot_*`: one weight row times one activation row (AVX2).
//! - `gemv_*`: many weight rows times one activation row. Groups of 16 rows (8 with AVX2
//!   only) are multiplied side by side and their per-block sums gathered into one vector,
//!   a lane per row, so the float steps run 16 rows at a time. The next group is fetched
//!   from memory while the current one is computed.
//! - `gemm_*`: many weight rows times a few activation rows. Each group of rows is unpacked
//!   once into a small buffer and reused for every activation.
//! - `gemm_amx`: batches on Intel AMX (Xeon 4th generation and later): a 16x16 tile of
//!   products per block per instruction.
//!
//! With VNNI the weights are made unsigned by adding `off(K)` to each value, and
//! `off(K) * sum(a)` (kept exactly in each activation block) is taken off afterwards.

#![allow(clippy::missing_safety_doc, clippy::too_many_arguments)]

use super::avx2::{q5_0_values, table_nibbles};
use super::scalar::{act_isum, e8m0_half, q32_step, rd16, rdf32, KVALUES_IQ4NL, KVALUES_MXFP4};
use crate::f16::f16_to_f32;
use crate::pool::SyncPtr;
use std::arch::x86_64::*;
use std::cell::UnsafeCell;

pub(super) const K_Q8_0: u8 = 0;
pub(super) const K_Q4_0: u8 = 1;
pub(super) const K_IQ4_NL: u8 = 2;
pub(super) const K_MXFP4: u8 = 3;
pub(super) const K_Q5_0: u8 = 4;

/// The signature every batch kernel shares: weight rows `r0..r1` (`rb` bytes each, `nb`
/// blocks) times activation rows `a0..a1` (`stride` bytes apart), into `out[t*ldo + r]`.
pub type GemmFn = unsafe fn(*const u8, usize, usize, *const u8, usize, usize, usize, SyncPtr<f32>, usize, usize, usize);

/// Weight rows `r0..r1` (`rb` bytes each, `nb` blocks) times one activation row, into
/// `out[r]`.
pub type GemvFn = unsafe fn(*const u8, usize, usize, *const u8, *mut f32, usize, usize);

/// Bytes of one block.
#[inline(always)]
const fn bsize(k: u8) -> usize {
    match k {
        K_Q8_0 => 34,
        K_Q4_0 | K_IQ4_NL => 18,
        K_MXFP4 => 17,
        _ => 22,
    }
}

/// What [`ublock`] adds to every value to make it unsigned.
#[inline(always)]
const fn off(k: u8) -> i32 {
    match k {
        K_Q4_0 => 8,
        K_Q5_0 => 16,
        _ => 128,
    }
}

const fn plus128(t: [i8; 16]) -> [u8; 16] {
    let mut o = [0u8; 16];
    let mut i = 0;
    while i < 16 {
        o[i] = (t[i] as i16 + 128) as u8;
        i += 1;
    }
    o
}
static IQ4NL_U: [u8; 16] = plus128(KVALUES_IQ4NL);
static MXFP4_U: [u8; 16] = plus128(KVALUES_MXFP4);

/// The weight scale of the block at `x`.
#[inline(always)]
unsafe fn wscale<const K: u8>(x: *const u8) -> f32 {
    if K == K_MXFP4 {
        e8m0_half(*x)
    } else {
        f16_to_f32(rd16(x))
    }
}

/// The 32 values of the block at `x`, as signed bytes.
#[inline(always)]
unsafe fn sblock<const K: u8>(x: *const u8) -> __m256i {
    match K {
        K_Q8_0 => _mm256_loadu_si256(x.add(2) as *const __m256i),
        K_Q4_0 => {
            let tmp = _mm_loadu_si128(x.add(2) as *const __m128i);
            let nib = _mm256_and_si256(_mm256_set_m128i(_mm_srli_epi16(tmp, 4), tmp), _mm256_set1_epi8(0x0f));
            _mm256_sub_epi8(nib, _mm256_set1_epi8(8))
        }
        K_Q5_0 => q5_0_values(x),
        K_IQ4_NL => table_nibbles(x.add(2), _mm_loadu_si128(KVALUES_IQ4NL.as_ptr() as *const __m128i)),
        _ => table_nibbles(x.add(1), _mm_loadu_si128(KVALUES_MXFP4.as_ptr() as *const __m128i)),
    }
}

/// The 32 values of the block at `x` plus `off(K)`, as unsigned bytes.
#[inline(always)]
unsafe fn ublock<const K: u8>(x: *const u8) -> __m256i {
    match K {
        K_Q8_0 => _mm256_xor_si256(_mm256_loadu_si256(x.add(2) as *const __m256i), _mm256_set1_epi8(-128)),
        K_Q4_0 => {
            let tmp = _mm_loadu_si128(x.add(2) as *const __m128i);
            _mm256_and_si256(_mm256_set_m128i(_mm_srli_epi16(tmp, 4), tmp), _mm256_set1_epi8(0x0f))
        }
        K_Q5_0 => _mm256_add_epi8(q5_0_values(x), _mm256_set1_epi8(16)),
        K_IQ4_NL => table_nibbles(x.add(2), _mm_loadu_si128(IQ4NL_U.as_ptr() as *const __m128i)),
        _ => table_nibbles(x.add(1), _mm_loadu_si128(MXFP4_U.as_ptr() as *const __m128i)),
    }
}

#[inline(always)]
unsafe fn hsum_epi32(v: __m256i) -> i32 {
    let s = _mm_add_epi32(_mm256_castsi256_si128(v), _mm256_extracti128_si256::<1>(v));
    let s = _mm_add_epi32(s, _mm_shuffle_epi32::<0b01_00_11_10>(s));
    let s = _mm_add_epi32(s, _mm_shuffle_epi32::<0b10_11_00_01>(s));
    _mm_cvtsi128_si32(s)
}

/// Exact sums of products of 32 signed bytes, as 8 lanes of 4 (no VNNI needed).
#[inline(always)]
unsafe fn sum8(qx: __m256i, qy: __m256i) -> __m256i {
    let p = _mm256_maddubs_epi16(_mm256_sign_epi8(qx, qx), _mm256_sign_epi8(qy, qx));
    _mm256_madd_epi16(p, _mm256_set1_epi16(1))
}

// ================================================================ one row

#[inline(always)]
unsafe fn dot_body<const K: u8>(n: usize, w: *const u8, a: *const u8) -> f32 {
    let mut acc = 0f32;
    for i in 0..n / 32 {
        let x = w.add(i * bsize(K));
        let y = a.add(i * 40);
        let s = hsum_epi32(sum8(sblock::<K>(x), _mm256_loadu_si256(y.add(8) as *const __m256i)));
        acc = q32_step(acc, s, wscale::<K>(x), rdf32(y));
    }
    acc
}

macro_rules! dot_entry {
    ($name:ident, $k:expr) => {
        #[target_feature(enable = "avx2,fma,f16c")]
        pub unsafe fn $name(n: usize, w: *const u8, a: *const u8) -> f32 {
            dot_body::<{ $k }>(n, w, a)
        }
    };
}
dot_entry!(dot_q8_0, K_Q8_0);
dot_entry!(dot_q4_0, K_Q4_0);
dot_entry!(dot_q5_0, K_Q5_0);
dot_entry!(dot_iq4_nl, K_IQ4_NL);
dot_entry!(dot_mxfp4, K_MXFP4);

// ================================================================ scales

/// The 8 weight scales at `w + idx[j]` (AVX2).
#[inline(always)]
unsafe fn scales8<const K: u8>(w: *const u8, idx: __m256i) -> __m256 {
    let g = _mm256_i32gather_epi32::<1>(w as *const i32, idx);
    if K == K_MXFP4 {
        let e = _mm256_and_si256(g, _mm256_set1_epi32(0xff));
        let normal = _mm256_slli_epi32::<23>(_mm256_sub_epi32(e, _mm256_set1_epi32(1)));
        let small = _mm256_sllv_epi32(_mm256_set1_epi32(0x0020_0000), e);
        let is_small = _mm256_cmpgt_epi32(_mm256_set1_epi32(2), e);
        _mm256_castsi256_ps(_mm256_blendv_epi8(normal, small, is_small))
    } else {
        // the low 16 bits of each lane, packed, as halves
        let h = _mm256_shuffle_epi8(
            g,
            _mm256_setr_epi8(
                0, 1, 4, 5, 8, 9, 12, 13, -1, -1, -1, -1, -1, -1, -1, -1, 0, 1, 4, 5, 8, 9, 12, 13, -1, -1, -1, -1, -1,
                -1, -1, -1,
            ),
        );
        let h = _mm256_permute4x64_epi64::<0b00_00_10_00>(h);
        _mm256_cvtph_ps(_mm256_castsi256_si128(h))
    }
}

/// The 16 weight scales at `w + idx[j]` (AVX-512).
#[inline(always)]
unsafe fn scales16<const K: u8>(w: *const u8, idx: __m512i) -> __m512 {
    let g = _mm512_i32gather_epi32::<1>(idx, w as *const i32);
    if K == K_MXFP4 {
        let e = _mm512_and_si512(g, _mm512_set1_epi32(0xff));
        let normal = _mm512_slli_epi32::<23>(_mm512_sub_epi32(e, _mm512_set1_epi32(1)));
        let small = _mm512_sllv_epi32(_mm512_set1_epi32(0x0020_0000), e);
        let m = _mm512_cmplt_epu32_mask(e, _mm512_set1_epi32(2));
        _mm512_castsi512_ps(_mm512_mask_blend_epi32(m, normal, small))
    } else {
        _mm512_cvtph_ps(_mm512_cvtepi32_epi16(g))
    }
}

// ================================================================ reductions

/// Eight vectors of 8 partial sums (one vector per row) to one vector of 8 row sums.
#[inline(always)]
unsafe fn reduce8(v: &[__m256i; 8]) -> __m256i {
    let h0 = _mm256_hadd_epi32(v[0], v[1]);
    let h1 = _mm256_hadd_epi32(v[2], v[3]);
    let h2 = _mm256_hadd_epi32(v[4], v[5]);
    let h3 = _mm256_hadd_epi32(v[6], v[7]);
    let g0 = _mm256_hadd_epi32(h0, h1);
    let g1 = _mm256_hadd_epi32(h2, h3);
    _mm256_add_epi32(_mm256_permute2x128_si256::<0x20>(g0, g1), _mm256_permute2x128_si256::<0x31>(g0, g1))
}

/// Sixteen vectors, each 8 partial sums of an even block and 8 of the next (one vector per
/// row), to the 16 rows' sums of the even block and of the odd block.
#[inline(always)]
unsafe fn reduce16(v: &[__m512i; 16]) -> (__m512i, __m512i) {
    let mut t = [_mm512_setzero_si512(); 8];
    for k in 0..8 {
        t[k] = _mm512_add_epi32(
            _mm512_unpacklo_epi32(v[2 * k], v[2 * k + 1]),
            _mm512_unpackhi_epi32(v[2 * k], v[2 * k + 1]),
        );
    }
    let mut u = [_mm512_setzero_si512(); 4];
    for k in 0..4 {
        u[k] = _mm512_add_epi32(
            _mm512_unpacklo_epi64(t[2 * k], t[2 * k + 1]),
            _mm512_unpackhi_epi64(t[2 * k], t[2 * k + 1]),
        );
    }
    let z0 = _mm512_add_epi32(_mm512_shuffle_i32x4::<0x88>(u[0], u[1]), _mm512_shuffle_i32x4::<0xdd>(u[0], u[1]));
    let z1 = _mm512_add_epi32(_mm512_shuffle_i32x4::<0x88>(u[2], u[3]), _mm512_shuffle_i32x4::<0xdd>(u[2], u[3]));
    (_mm512_shuffle_i32x4::<0x88>(z0, z1), _mm512_shuffle_i32x4::<0xdd>(z0, z1))
}

#[inline(always)]
unsafe fn join(lo: __m256i, hi: __m256i) -> __m512i {
    _mm512_inserti64x4::<1>(_mm512_castsi256_si512(lo), hi)
}

/// Ask for `[from, to)` of `base` to be brought into L2.
#[inline(always)]
unsafe fn prefetch_l2(base: *const u8, from: usize, to: usize) {
    let mut o = from & !63;
    while o < to {
        _mm_prefetch::<_MM_HINT_T1>(base.wrapping_add(o) as *const i8);
        o += 64;
    }
}

/// While group `g` of `rows` rows is computed in `steps` steps, the next group (up to row
/// `r1`) is fetched a slice per step.
struct Ahead {
    start: usize,
    len: usize,
    steps: usize,
}

impl Ahead {
    /// The next group is fetched even past `r1`: the thread usually goes on with the rows
    /// after its range (see [`super::gemm_many`]), and a prefetch never faults.
    #[inline(always)]
    fn new(r: usize, rows: usize, _r1: usize, rb: usize, steps: usize) -> Ahead {
        Ahead { start: (r + rows) * rb, len: rows * rb, steps: steps.max(1) }
    }
    #[inline(always)]
    unsafe fn step(&self, w: *const u8, p: usize) {
        if self.len > 0 {
            prefetch_l2(w, self.start + self.len * p / self.steps, self.start + self.len * (p + 1) / self.steps);
        }
    }
}

// ================================================================ many rows, one activation

#[inline(always)]
unsafe fn gemv_avx2_body<const K: u8>(
    w: *const u8,
    rb: usize,
    nb: usize,
    a: *const u8,
    out: *mut f32,
    r0: usize,
    r1: usize,
) {
    let bs = bsize(K);
    let idx = _mm256_mullo_epi32(_mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7), _mm256_set1_epi32(rb as i32));
    let mut r = r0;
    if r + 8 <= r1 {
        prefetch_l2(w, r * rb, (r + 8) * rb);
    }
    while r + 8 <= r1 {
        let g = w.add(r * rb);
        let ahead = Ahead::new(r, 8, r1, rb, nb);
        let mut acc = _mm256_setzero_ps();
        for i in 0..nb {
            ahead.step(w, i);
            let y = a.add(i * 40);
            let qy = _mm256_loadu_si256(y.add(8) as *const __m256i);
            let mut v = [_mm256_setzero_si256(); 8];
            for (k, vk) in v.iter_mut().enumerate() {
                *vk = sum8(sblock::<K>(g.add(k * rb + i * bs)), qy);
            }
            let s = reduce8(&v);
            let dw = scales8::<K>(g, _mm256_add_epi32(idx, _mm256_set1_epi32((i * bs) as i32)));
            acc = _mm256_fmadd_ps(_mm256_mul_ps(_mm256_cvtepi32_ps(s), dw), _mm256_set1_ps(rdf32(y)), acc);
        }
        _mm256_storeu_ps(out.add(r), acc);
        r += 8;
    }
    while r < r1 {
        *out.add(r) = dot_body::<K>(nb * 32, w.add(r * rb), a);
        r += 1;
    }
}

#[inline(always)]
unsafe fn gemv_vnni_body<const K: u8>(
    w: *const u8,
    rb: usize,
    nb: usize,
    a: *const u8,
    out: *mut f32,
    r0: usize,
    r1: usize,
) {
    let bs = bsize(K);
    let np = nb.div_ceil(2);
    let idx = _mm512_mullo_epi32(
        _mm512_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15),
        _mm512_set1_epi32(rb as i32),
    );
    let zero = _mm512_setzero_si512();
    let z256 = _mm256_setzero_si256();
    let mut r = r0;
    if r + 16 <= r1 {
        prefetch_l2(w, r * rb, (r + 16) * rb);
    }
    while r + 16 <= r1 {
        let g = w.add(r * rb);
        let ahead = Ahead::new(r, 16, r1, rb, np);
        let mut acc = _mm512_setzero_ps();
        for p in 0..np {
            ahead.step(w, p);
            let i = 2 * p;
            let two = i + 1 < nb;
            let y0 = a.add(i * 40);
            let y1 = y0.add(40);
            let q0 = _mm256_loadu_si256(y0.add(8) as *const __m256i);
            let aq = join(q0, if two { _mm256_loadu_si256(y1.add(8) as *const __m256i) } else { z256 });
            let mut v = [zero; 16];
            for (k, vk) in v.iter_mut().enumerate() {
                let x = g.add(k * rb + i * bs);
                let wq = join(ublock::<K>(x), if two { ublock::<K>(x.add(bs)) } else { z256 });
                *vk = _mm512_dpbusd_epi32(zero, wq, aq);
            }
            let (e, o) = reduce16(&v);
            let ie = _mm512_add_epi32(idx, _mm512_set1_epi32((i * bs) as i32));
            let se = _mm512_sub_epi32(e, _mm512_set1_epi32(off(K) * act_isum(y0)));
            let re = _mm512_mul_ps(_mm512_cvtepi32_ps(se), scales16::<K>(g, ie));
            acc = _mm512_fmadd_ps(re, _mm512_set1_ps(rdf32(y0)), acc);
            if two {
                let so = _mm512_sub_epi32(o, _mm512_set1_epi32(off(K) * act_isum(y1)));
                let ro = _mm512_mul_ps(
                    _mm512_cvtepi32_ps(so),
                    scales16::<K>(g, _mm512_add_epi32(ie, _mm512_set1_epi32(bs as i32))),
                );
                acc = _mm512_fmadd_ps(ro, _mm512_set1_ps(rdf32(y1)), acc);
            }
        }
        _mm512_storeu_ps(out.add(r), acc);
        r += 16;
    }
    while r < r1 {
        *out.add(r) = dot_body::<K>(nb * 32, w.add(r * rb), a);
        r += 1;
    }
}

macro_rules! gemv_entries {
    ($avx2:ident, $vnni:ident, $k:expr) => {
        #[target_feature(enable = "avx2,fma,f16c")]
        pub unsafe fn $avx2(w: *const u8, rb: usize, nb: usize, a: *const u8, out: *mut f32, r0: usize, r1: usize) {
            gemv_avx2_body::<{ $k }>(w, rb, nb, a, out, r0, r1)
        }
        #[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,avx512vnni,avx2,fma,f16c")]
        pub unsafe fn $vnni(w: *const u8, rb: usize, nb: usize, a: *const u8, out: *mut f32, r0: usize, r1: usize) {
            gemv_vnni_body::<{ $k }>(w, rb, nb, a, out, r0, r1)
        }
    };
}
gemv_entries!(gemv_q8_0, gemv_q8_0_vnni, K_Q8_0);
gemv_entries!(gemv_q4_0, gemv_q4_0_vnni, K_Q4_0);
gemv_entries!(gemv_q5_0, gemv_q5_0_vnni, K_Q5_0);
gemv_entries!(gemv_iq4_nl, gemv_iq4_nl_vnni, K_IQ4_NL);
gemv_entries!(gemv_mxfp4, gemv_mxfp4_vnni, K_MXFP4);

// ================================================================ batches

thread_local! {
    /// Per-thread buffer for unpacked weight rows and their scales.
    static SCRATCH: UnsafeCell<Vec<u8>> = const { UnsafeCell::new(Vec::new()) };
}

/// A 64-byte aligned per-thread buffer of at least `n` bytes (valid until the next call).
unsafe fn scratch(n: usize) -> *mut u8 {
    SCRATCH.with(|s| {
        let v = &mut *s.get();
        if v.len() < n + 64 {
            *v = vec![0u8; n + 64];
        }
        let p = v.as_mut_ptr();
        p.add(p.align_offset(64))
    })
}

#[inline(always)]
unsafe fn gemm_avx2_body<const K: u8>(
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
    let bs = bsize(K);
    let kb = nb * 32;
    // 8 rows of signed values, then the scales [block][8]
    let buf = scratch(8 * kb + nb * 32);
    let dws = buf.add(8 * kb) as *mut f32;
    let idx = _mm256_mullo_epi32(_mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7), _mm256_set1_epi32(rb as i32));
    let mut r = r0;
    while r + 8 <= r1 {
        let g = w.add(r * rb);
        for k in 0..8 {
            for i in 0..nb {
                _mm256_store_si256(buf.add(k * kb + i * 32) as *mut __m256i, sblock::<K>(g.add(k * rb + i * bs)));
            }
        }
        for i in 0..nb {
            let dw = scales8::<K>(g, _mm256_add_epi32(idx, _mm256_set1_epi32((i * bs) as i32)));
            _mm256_store_ps(dws.add(i * 8), dw);
        }
        for t in a0..a1 {
            let y = act.add(t * stride);
            let mut acc = _mm256_setzero_ps();
            for i in 0..nb {
                let yb = y.add(i * 40);
                let qy = _mm256_loadu_si256(yb.add(8) as *const __m256i);
                let mut v = [_mm256_setzero_si256(); 8];
                for (k, vk) in v.iter_mut().enumerate() {
                    *vk = sum8(_mm256_load_si256(buf.add(k * kb + i * 32) as *const __m256i), qy);
                }
                let s = reduce8(&v);
                let rr = _mm256_mul_ps(_mm256_cvtepi32_ps(s), _mm256_load_ps(dws.add(i * 8)));
                acc = _mm256_fmadd_ps(rr, _mm256_set1_ps(rdf32(yb)), acc);
            }
            _mm256_storeu_ps(out.add(t * ldo + r), acc);
        }
        r += 8;
    }
    while r < r1 {
        for t in a0..a1 {
            *out.add(t * ldo + r) = dot_body::<K>(kb, w.add(r * rb), act.add(t * stride));
        }
        r += 1;
    }
}

#[inline(always)]
unsafe fn gemm_vnni_body<const K: u8>(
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
    let bs = bsize(K);
    let np = nb.div_ceil(2);
    let kp = np * 64;
    // 16 rows of unsigned values (padded to whole pairs of blocks), then the scales [block][16]
    let buf = scratch(16 * kp + nb * 64);
    let dws = buf.add(16 * kp) as *mut f32;
    let idx = _mm512_mullo_epi32(
        _mm512_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15),
        _mm512_set1_epi32(rb as i32),
    );
    let zero = _mm512_setzero_si512();
    let z256 = _mm256_setzero_si256();
    let mut r = r0;
    while r + 16 <= r1 {
        let g = w.add(r * rb);
        for k in 0..16 {
            let row = buf.add(k * kp);
            for i in 0..nb {
                _mm256_store_si256(row.add(i * 32) as *mut __m256i, ublock::<K>(g.add(k * rb + i * bs)));
            }
            if nb % 2 == 1 {
                _mm256_store_si256(row.add(nb * 32) as *mut __m256i, z256);
            }
        }
        for i in 0..nb {
            let dw = scales16::<K>(g, _mm512_add_epi32(idx, _mm512_set1_epi32((i * bs) as i32)));
            _mm512_store_ps(dws.add(i * 16), dw);
        }
        for t in a0..a1 {
            let y = act.add(t * stride);
            let mut acc = _mm512_setzero_ps();
            for p in 0..np {
                let i = 2 * p;
                let two = i + 1 < nb;
                let y0 = y.add(i * 40);
                let y1 = y0.add(40);
                let q0 = _mm256_loadu_si256(y0.add(8) as *const __m256i);
                let aq = join(q0, if two { _mm256_loadu_si256(y1.add(8) as *const __m256i) } else { z256 });
                let mut v = [zero; 16];
                for (k, vk) in v.iter_mut().enumerate() {
                    *vk = _mm512_dpbusd_epi32(zero, _mm512_load_si512(buf.add(k * kp + p * 64) as *const _), aq);
                }
                let (e, o) = reduce16(&v);
                let se = _mm512_sub_epi32(e, _mm512_set1_epi32(off(K) * act_isum(y0)));
                let re = _mm512_mul_ps(_mm512_cvtepi32_ps(se), _mm512_load_ps(dws.add(i * 16)));
                acc = _mm512_fmadd_ps(re, _mm512_set1_ps(rdf32(y0)), acc);
                if two {
                    let so = _mm512_sub_epi32(o, _mm512_set1_epi32(off(K) * act_isum(y1)));
                    let ro = _mm512_mul_ps(_mm512_cvtepi32_ps(so), _mm512_load_ps(dws.add((i + 1) * 16)));
                    acc = _mm512_fmadd_ps(ro, _mm512_set1_ps(rdf32(y1)), acc);
                }
            }
            _mm512_storeu_ps(out.add(t * ldo + r), acc);
        }
        r += 16;
    }
    while r < r1 {
        for t in a0..a1 {
            *out.add(t * ldo + r) = dot_body::<K>(nb * 32, w.add(r * rb), act.add(t * stride));
        }
        r += 1;
    }
}

macro_rules! gemm_entries {
    ($avx2:ident, $vnni:ident, $k:expr) => {
        #[target_feature(enable = "avx2,fma,f16c")]
        pub unsafe fn $avx2(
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
            gemm_avx2_body::<{ $k }>(w, rb, nb, act, stride, a0, a1, out, ldo, r0, r1)
        }
        #[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,avx512vnni,avx2,fma,f16c")]
        pub unsafe fn $vnni(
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
            gemm_vnni_body::<{ $k }>(w, rb, nb, act, stride, a0, a1, out, ldo, r0, r1)
        }
    };
}
gemm_entries!(gemm_q8_0, gemm_q8_0_vnni, K_Q8_0);
gemm_entries!(gemm_q4_0, gemm_q4_0_vnni, K_Q4_0);
gemm_entries!(gemm_q5_0, gemm_q5_0_vnni, K_Q5_0);
gemm_entries!(gemm_iq4_nl, gemm_iq4_nl_vnni, K_IQ4_NL);
gemm_entries!(gemm_mxfp4, gemm_mxfp4_vnni, K_MXFP4);

// ================================================================ AMX

/// Tile layout: tmm0/tmm1 hold 16 activations' block (16 x 32 bytes), tmm2/tmm3 16 weight
/// rows' block in the VNNI layout (8 x 64 bytes: 4 values of each of 16 rows per line),
/// tmm4/tmm5 the 16 x 16 integer sums. Two of each, for blocks alternately, so the next
/// block's product runs while the last one is scaled.
#[repr(C, align(64))]
struct TileCfg([u8; 64]);

fn tile_cfg() -> TileCfg {
    let mut c = [0u8; 64];
    c[0] = 1; // palette 1
    let mut set = |t: usize, rows: u8, colsb: u16| {
        c[16 + 2 * t..18 + 2 * t].copy_from_slice(&colsb.to_le_bytes());
        c[48 + t] = rows;
    };
    set(0, 16, 32);
    set(1, 16, 32);
    set(2, 8, 64);
    set(3, 8, 64);
    set(4, 16, 64);
    set(5, 16, 64);
    TileCfg(c)
}

/// `C = A . B` for one block: 16 activation rows of 32 bytes `sa` apart at `a`, and the
/// block's B tile at `b`.
#[inline(always)]
unsafe fn amx_block<const ODD: bool>(a: *const u8, sa: usize, b: *const u8) {
    use std::arch::asm;
    if ODD {
        asm!(
            "tileloadd tmm1, [{a} + {sa}*1]",
            "tileloadd tmm3, [{b} + {sb}*1]",
            "tilezero tmm5",
            "tdpbssd tmm5, tmm1, tmm3",
            a = in(reg) a, sa = in(reg) sa, b = in(reg) b, sb = in(reg) 64usize,
            options(nostack, readonly)
        );
    } else {
        asm!(
            "tileloadd tmm0, [{a} + {sa}*1]",
            "tileloadd tmm2, [{b} + {sb}*1]",
            "tilezero tmm4",
            "tdpbssd tmm4, tmm0, tmm2",
            a = in(reg) a, sa = in(reg) sa, b = in(reg) b, sb = in(reg) 64usize,
            options(nostack, readonly)
        );
    }
}

/// Store the last block's 16 x 16 sums to `c` (64-byte rows).
#[inline(always)]
unsafe fn amx_store<const ODD: bool>(c: *mut i32) {
    use std::arch::asm;
    if ODD {
        asm!("tilestored [{c} + {sc}*1], tmm5", c = in(reg) c, sc = in(reg) 64usize, options(nostack));
    } else {
        asm!("tilestored [{c} + {sc}*1], tmm4", c = in(reg) c, sc = in(reg) 64usize, options(nostack));
    }
}

/// The float steps for block `i` of 16 activations (`sa` apart at `act`) and 16 rows.
#[inline(always)]
unsafe fn amx_scale(acc: &mut [__m512; 16], c: *const i32, dw: __m512, act: *const u8, sa: usize, i: usize) {
    for (m, am) in acc.iter_mut().enumerate() {
        let cv = _mm512_load_si512(c.add(m * 16) as *const _);
        let r = _mm512_mul_ps(_mm512_cvtepi32_ps(cv), dw);
        *am = _mm512_fmadd_ps(r, _mm512_set1_ps(rdf32(act.add(m * sa + i * 40))), *am);
    }
}

/// Lay out block `i` of 16 weight rows (`nn` of them real, `rb` apart at `g`) as a B tile at
/// `dst`: line k holds values 4k..4k+3 of rows 0..15. Each row's 8 groups of 4 are
/// transposed 16 rows at a time (two 8 x 8 transposes side by side).
#[inline(always)]
unsafe fn amx_b_tile<const K: u8>(g: *const u8, rb: usize, nn: usize, i: usize, dst: *mut u8) {
    let bs = bsize(K);
    let row = |n: usize| if n < nn { sblock::<K>(g.add(n * rb + i * bs)) } else { _mm256_setzero_si256() };
    let x: [__m512i; 8] = std::array::from_fn(|j| join(row(j), row(j + 8)));
    let t: [__m512i; 8] = std::array::from_fn(|j| {
        let (a, b) = (x[j & !1], x[j | 1]);
        if j & 1 == 0 {
            _mm512_unpacklo_epi32(a, b)
        } else {
            _mm512_unpackhi_epi32(a, b)
        }
    });
    // u[2q + h]: (t[4q/2..]) pairs (t0,t2), (t1,t3), (t4,t6), (t5,t7)
    let u = [
        _mm512_unpacklo_epi64(t[0], t[2]),
        _mm512_unpackhi_epi64(t[0], t[2]),
        _mm512_unpacklo_epi64(t[1], t[3]),
        _mm512_unpackhi_epi64(t[1], t[3]),
        _mm512_unpacklo_epi64(t[4], t[6]),
        _mm512_unpackhi_epi64(t[4], t[6]),
        _mm512_unpacklo_epi64(t[5], t[7]),
        _mm512_unpackhi_epi64(t[5], t[7]),
    ];
    let lo = _mm512_setr_epi64(0, 1, 8, 9, 4, 5, 12, 13);
    let hi = _mm512_setr_epi64(2, 3, 10, 11, 6, 7, 14, 15);
    for k in 0..4 {
        // u[k] holds groups k (lanes 0, 2) and k + 4 (lanes 1, 3) of rows 0-3 and 8-11;
        // u[k + 4] the same for rows 4-7 and 12-15
        let (a, b) = (u[k], u[k + 4]);
        _mm512_store_si512(dst.add(k * 64) as *mut _, _mm512_permutex2var_epi64(a, lo, b));
        _mm512_store_si512(dst.add((k + 4) * 64) as *mut _, _mm512_permutex2var_epi64(a, hi, b));
    }
}

#[inline(always)]
unsafe fn gemm_amx_body<const K: u8>(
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
    use std::arch::asm;
    let bs = bsize(K);
    let cfg = tile_cfg();
    asm!("ldtilecfg [{}]", in(reg) cfg.0.as_ptr(), options(nostack, readonly));
    // B tiles for 16 rows [nb][512], their scales [nb][16], two blocks of sums, and room
    // for a last, partial group of 16 activations
    let bsz = nb * 512;
    let buf = scratch(bsz + nb * 64 + 2048 + 16 * stride);
    let bt = buf;
    let dws = buf.add(bsz) as *mut f32;
    let cb = buf.add(bsz + nb * 64) as *mut i32;
    let pad = buf.add(bsz + nb * 64 + 2048);
    let idx = _mm512_mullo_epi32(
        _mm512_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15),
        _mm512_set1_epi32(rb as i32),
    );
    let mut n0 = r0;
    while n0 < r1 {
        let nn = (r1 - n0).min(16);
        let g = w.add(n0 * rb);
        for i in 0..nb {
            amx_b_tile::<K>(g, rb, nn, i, bt.add(i * 512));
            let dw = if nn == 16 {
                scales16::<K>(g, _mm512_add_epi32(idx, _mm512_set1_epi32((i * bs) as i32)))
            } else {
                let mut v = [0f32; 16];
                for (n, vn) in v.iter_mut().enumerate().take(nn) {
                    *vn = wscale::<K>(g.add(n * rb + i * bs));
                }
                _mm512_loadu_ps(v.as_ptr())
            };
            _mm512_store_ps(dws.add(i * 16), dw);
        }
        let mut t0 = a0;
        while t0 < a1 {
            let mm = (a1 - t0).min(16);
            let ap = if mm == 16 {
                act.add(t0 * stride)
            } else {
                std::ptr::write_bytes(pad, 0, 16 * stride);
                std::ptr::copy_nonoverlapping(act.add(t0 * stride), pad, mm * stride);
                pad as *const u8
            };
            let mut acc = [_mm512_setzero_ps(); 16];
            for i in 0..nb {
                let ai = ap.add(i * 40 + 8);
                let bi = bt.add(i * 512);
                if i & 1 == 0 {
                    amx_block::<false>(ai, stride, bi);
                } else {
                    amx_block::<true>(ai, stride, bi);
                }
                if i > 0 {
                    let j = i - 1;
                    amx_scale(&mut acc, cb.add((j & 1) * 256), _mm512_load_ps(dws.add(j * 16)), ap, stride, j);
                }
                if i & 1 == 0 {
                    amx_store::<false>(cb);
                } else {
                    amx_store::<true>(cb.add(256));
                }
            }
            let j = nb - 1;
            amx_scale(&mut acc, cb.add((j & 1) * 256), _mm512_load_ps(dws.add(j * 16)), ap, stride, j);
            let mask: u16 = if nn == 16 { 0xffff } else { (1u16 << nn) - 1 };
            for (m, am) in acc.iter().enumerate().take(mm) {
                _mm512_mask_storeu_ps(out.add((t0 + m) * ldo + n0), mask, *am);
            }
            t0 += 16;
        }
        n0 += 16;
    }
    asm!("tilerelease", options(nostack, nomem));
}

macro_rules! amx_entry {
    ($name:ident, $k:expr) => {
        #[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,avx512vnni,avx2,fma,f16c")]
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
            gemm_amx_body::<{ $k }>(w, rb, nb, act, stride, a0, a1, out, ldo, r0, r1)
        }
    };
}
amx_entry!(gemm_q8_0_amx, K_Q8_0);
amx_entry!(gemm_q4_0_amx, K_Q4_0);
amx_entry!(gemm_q5_0_amx, K_Q5_0);
amx_entry!(gemm_iq4_nl_amx, K_IQ4_NL);
amx_entry!(gemm_mxfp4_amx, K_MXFP4);

// ================================================================ packed groups of rows
//
// A Q8_0 matrix held in memory can be laid out for these kernels when it is loaded: per
// group of 16 rows, per block, 512 bytes holding the 16 rows' values plus 128 (unsigned),
// 4 values of each row per 64 bytes (exactly an AMX B tile, and 8 VNNI products with no
// rearranging), then the 16 rows' f16 scales. A group takes the bytes its 16 rows took, so
// a matrix keeps its size and place, and each thread reads one stream of whole cache lines.
// The arithmetic is unchanged: these kernels give the bits of all the others.

/// Bytes of one packed block of 16 rows.
pub const P16_BLOCK_Q8_0: usize = 16 * 34;

/// Lay out 16 Q8_0 rows (row-major at `src`, `rb` bytes each) as one packed group at `dst`.
pub fn pack16_q8_0(src: &[u8], rb: usize, dst: &mut [u8]) {
    let nb = rb / 34;
    assert!(src.len() >= 16 * rb && dst.len() >= 16 * rb);
    for i in 0..nb {
        let o = &mut dst[i * P16_BLOCK_Q8_0..(i + 1) * P16_BLOCK_Q8_0];
        for n in 0..16 {
            let x = &src[n * rb + i * 34..n * rb + i * 34 + 34];
            for k in 0..8 {
                for b in 0..4 {
                    o[k * 64 + n * 4 + b] = x[2 + 4 * k + b] ^ 0x80;
                }
            }
            o[512 + 2 * n] = x[0];
            o[512 + 2 * n + 1] = x[1];
        }
    }
}

/// Row `n` (0..16) of a packed group, back in the row-major Q8_0 layout.
pub fn unpack16_row_q8_0(group: &[u8], rb: usize, n: usize, dst: &mut [u8]) {
    let nb = rb / 34;
    for i in 0..nb {
        let o = &group[i * P16_BLOCK_Q8_0..(i + 1) * P16_BLOCK_Q8_0];
        let x = &mut dst[i * 34..i * 34 + 34];
        x[0] = o[512 + 2 * n];
        x[1] = o[512 + 2 * n + 1];
        for k in 0..8 {
            for b in 0..4 {
                x[2 + 4 * k + b] = o[k * 64 + n * 4 + b] ^ 0x80;
            }
        }
    }
}

/// Packed Q8_0 rows `r0..r1` (multiples of 16) times activations `a0..a1` (VNNI): each
/// block's 16 row sums come out of 8 instructions, a lane per row, with no rearranging.
#[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,avx512vnni,avx2,fma,f16c")]
pub unsafe fn gemm_p16_q8_0_vnni(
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
    let gb = 16 * rb;
    let mut g = r0;
    if g < r1 {
        prefetch_l2(w, g * rb, g * rb + gb);
    }
    while g < r1 {
        let gp = w.add(g * rb);
        let next = (g + 16) * rb;
        for t in a0..a1 {
            let y = act.add(t * stride);
            let mut acc = _mm512_setzero_ps();
            for i in 0..nb {
                if t == a0 {
                    // the next group, a slice per block (a prefetch never faults)
                    prefetch_l2(w, next + gb * i / nb, next + gb * (i + 1) / nb);
                }
                let b = gp.add(i * P16_BLOCK_Q8_0);
                let ya = y.add(i * 40);
                let mut s0 = _mm512_setzero_si512();
                let mut s1 = _mm512_setzero_si512();
                for k in (0..8).step_by(2) {
                    let x0 = std::ptr::read_unaligned(ya.add(8 + 4 * k) as *const i32);
                    let x1 = std::ptr::read_unaligned(ya.add(12 + 4 * k) as *const i32);
                    s0 = _mm512_dpbusd_epi32(s0, _mm512_loadu_si512(b.add(k * 64) as *const _), _mm512_set1_epi32(x0));
                    s1 = _mm512_dpbusd_epi32(
                        s1,
                        _mm512_loadu_si512(b.add(k * 64 + 64) as *const _),
                        _mm512_set1_epi32(x1),
                    );
                }
                let s = _mm512_sub_epi32(_mm512_add_epi32(s0, s1), _mm512_set1_epi32(128 * act_isum(ya)));
                let dw = _mm512_cvtph_ps(_mm256_loadu_si256(b.add(512) as *const __m256i));
                acc = _mm512_fmadd_ps(_mm512_mul_ps(_mm512_cvtepi32_ps(s), dw), _mm512_set1_ps(rdf32(ya)), acc);
            }
            _mm512_storeu_ps(out.add(t * ldo + g), acc);
        }
        g += 16;
    }
}

/// `C = A . B` for one block with unsigned B (packed weights).
#[inline(always)]
unsafe fn amx_block_u<const ODD: bool>(a: *const u8, sa: usize, b: *const u8) {
    use std::arch::asm;
    if ODD {
        asm!(
            "tileloadd tmm1, [{a} + {sa}*1]",
            "tileloadd tmm3, [{b} + {sb}*1]",
            "tilezero tmm5",
            "tdpbsud tmm5, tmm1, tmm3",
            a = in(reg) a, sa = in(reg) sa, b = in(reg) b, sb = in(reg) 64usize,
            options(nostack, readonly)
        );
    } else {
        asm!(
            "tileloadd tmm0, [{a} + {sa}*1]",
            "tileloadd tmm2, [{b} + {sb}*1]",
            "tilezero tmm4",
            "tdpbsud tmm4, tmm0, tmm2",
            a = in(reg) a, sa = in(reg) sa, b = in(reg) b, sb = in(reg) 64usize,
            options(nostack, readonly)
        );
    }
}

/// The float steps for block `i` of packed weights: the sums less `128 * sum(a)` (in
/// `corr`, 16 tokens' worth for this block), then the usual steps.
#[inline(always)]
unsafe fn amx_scale_u(
    acc: &mut [__m512; 16],
    c: *const i32,
    corr: *const i32,
    dw: __m512,
    act: *const u8,
    sa: usize,
    i: usize,
) {
    for (m, am) in acc.iter_mut().enumerate() {
        let cv = _mm512_sub_epi32(_mm512_load_si512(c.add(m * 16) as *const _), _mm512_set1_epi32(*corr.add(m)));
        let r = _mm512_mul_ps(_mm512_cvtepi32_ps(cv), dw);
        *am = _mm512_fmadd_ps(r, _mm512_set1_ps(rdf32(act.add(m * sa + i * 40))), *am);
    }
}

/// Packed Q8_0 rows `r0..r1` (multiples of 16) times activations `a0..a1` on AMX: the
/// packed blocks are the B tiles.
#[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,avx512vnni,avx2,fma,f16c")]
pub unsafe fn gemm_p16_q8_0_amx(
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
    use std::arch::asm;
    let cfg = tile_cfg();
    asm!("ldtilecfg [{}]", in(reg) cfg.0.as_ptr(), options(nostack, readonly));
    // 128 * sum(a) for every token and block ([block][token], tokens padded to 16), two
    // blocks of sums, and a last, partial group of 16 activations
    let nt = (a1 - a0).div_ceil(16) * 16;
    let csz = nb * nt * 4;
    let buf = scratch(csz + 2048 + 16 * stride);
    let corr = buf as *mut i32;
    let cb = buf.add(csz) as *mut i32;
    let pad = buf.add(csz + 2048);
    for i in 0..nb {
        for t in 0..nt {
            *corr.add(i * nt + t) = if a0 + t < a1 { 128 * act_isum(act.add((a0 + t) * stride + i * 40)) } else { 0 };
        }
    }
    let mut g = r0;
    while g < r1 {
        let gp = w.add(g * rb);
        let mut t0 = a0;
        while t0 < a1 {
            let mm = (a1 - t0).min(16);
            let ap = if mm == 16 {
                act.add(t0 * stride)
            } else {
                std::ptr::write_bytes(pad, 0, 16 * stride);
                std::ptr::copy_nonoverlapping(act.add(t0 * stride), pad, mm * stride);
                pad as *const u8
            };
            let ct = corr.add(t0 - a0);
            let mut acc = [_mm512_setzero_ps(); 16];
            for i in 0..nb {
                let ai = ap.add(i * 40 + 8);
                let bi = gp.add(i * P16_BLOCK_Q8_0);
                if i & 1 == 0 {
                    amx_block_u::<false>(ai, stride, bi);
                } else {
                    amx_block_u::<true>(ai, stride, bi);
                }
                if i > 0 {
                    let j = i - 1;
                    let dw = _mm512_cvtph_ps(_mm256_loadu_si256(gp.add(j * P16_BLOCK_Q8_0 + 512) as *const __m256i));
                    amx_scale_u(&mut acc, cb.add((j & 1) * 256), ct.add(j * nt), dw, ap, stride, j);
                }
                if i & 1 == 0 {
                    amx_store::<false>(cb);
                } else {
                    amx_store::<true>(cb.add(256));
                }
            }
            let j = nb - 1;
            let dw = _mm512_cvtph_ps(_mm256_loadu_si256(gp.add(j * P16_BLOCK_Q8_0 + 512) as *const __m256i));
            amx_scale_u(&mut acc, cb.add((j & 1) * 256), ct.add(j * nt), dw, ap, stride, j);
            for (m, am) in acc.iter().enumerate().take(mm) {
                _mm512_storeu_ps(out.add((t0 + m) * ldo + g), *am);
            }
            t0 += 16;
        }
        g += 16;
    }
    asm!("tilerelease", options(nostack, nomem));
}
