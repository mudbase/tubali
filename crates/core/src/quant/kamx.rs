//! Q4_K and Q5_K batches on Intel AMX.
//!
//! The definition is the one in `kq.rs`: per 256-value block, the exact integers
//! `s1 = sum_j scale_j * sum(q * a)` and `s2 = sum_j min_j * sum(a)`, then
//! `r = fma(-dmin, f32(s2), f32(s1) * d)` and `acc = fma(r, d_a, acc)`.
//!
//! A tile product sums over a whole tile row, so each sub-block's scale has to be inside the
//! tile: the weights go in as `q * (scale >> 3)` and `q * (scale & 7)` (both fit in a byte,
//! since q < 32), two products per block give `hi` and `lo`, and `s1 = 8 * hi + lo` exactly.
//! The weights are the A side (16 rows, 64 values each, as stored), the activations the B
//! side, laid out once per call (16 tokens' 4-value groups per 64-byte line). `s2` comes
//! from VNNI word products of the mins and the activations' sums.

#![allow(clippy::missing_safety_doc, clippy::too_many_arguments)]

use super::scalar::{k4_scales_mins, rd16, rdf32};
use crate::f16::f16_to_f32;
use crate::pool::SyncPtr;
use std::arch::asm;
use std::arch::x86_64::*;
use std::cell::UnsafeCell;

thread_local! {
    /// Weight tiles and constants for 16 rows.
    static WBUF: UnsafeCell<Vec<u8>> = const { UnsafeCell::new(Vec::new()) };
    /// Activations laid out as B tiles, and what they were laid out from.
    static ABUF: UnsafeCell<(Vec<u8>, [usize; 6])> = const { UnsafeCell::new((Vec::new(), [0; 6])) };
    /// The version of the activations the next call gets (see [`set_act_version`]).
    static ACT_VERSION: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

/// Tell this thread's next call which version of its activations it gets
/// ([`super::Act::version`]): a thread working through several row ranges of the same
/// activations then lays them out once.
pub fn set_act_version(v: u64) {
    ACT_VERSION.with(|c| c.set(v));
}

/// A 64-byte aligned per-thread buffer of at least `n` bytes (valid until the next call).
unsafe fn wbuf(n: usize) -> *mut u8 {
    WBUF.with(|s| {
        let v = &mut *s.get();
        if v.len() < n + 64 {
            *v = vec![0u8; n + 64];
        }
        let p = v.as_mut_ptr();
        p.add(p.align_offset(64))
    })
}

/// The activation buffer (at least `n` bytes), and whether it already holds `key`'s layout.
unsafe fn abuf(n: usize, key: [usize; 6]) -> (*mut u8, bool) {
    ABUF.with(|s| {
        let (v, k) = &mut *s.get();
        let mut fresh = *k == key && key[0] != 0;
        if v.len() < n + 64 {
            *v = vec![0u8; n + 64];
            fresh = false;
        }
        *k = key;
        let p = v.as_mut_ptr();
        (p.add(p.align_offset(64)), fresh)
    })
}

#[repr(C, align(64))]
struct TileCfg([u8; 64]);

/// tmm0/tmm1: weights (hi and lo), tmm2/tmm3: two groups of 16 tokens, tmm4-tmm7: the
/// hi and lo sums for each; all 16 x 64 bytes.
fn tile_cfg() -> TileCfg {
    let mut c = [0u8; 64];
    c[0] = 1;
    for t in 0..8 {
        c[16 + 2 * t..18 + 2 * t].copy_from_slice(&64u16.to_le_bytes());
        c[48 + t] = 16;
    }
    TileCfg(c)
}

/// Transpose 16 vectors of 16 dwords: `out[j]` holds element j of each `r[i]`, in order.
#[inline(always)]
unsafe fn transpose16(r: &[__m512i; 16]) -> [__m512i; 16] {
    let t: [__m512i; 16] = std::array::from_fn(|k| {
        let i = k / 2;
        if k % 2 == 0 {
            _mm512_unpacklo_epi32(r[2 * i], r[2 * i + 1])
        } else {
            _mm512_unpackhi_epi32(r[2 * i], r[2 * i + 1])
        }
    });
    let u: [__m512i; 16] = std::array::from_fn(|k| {
        let (i, j) = (k / 4, k % 4);
        let (a, b) = if j < 2 { (t[4 * i], t[4 * i + 2]) } else { (t[4 * i + 1], t[4 * i + 3]) };
        if j % 2 == 0 {
            _mm512_unpacklo_epi64(a, b)
        } else {
            _mm512_unpackhi_epi64(a, b)
        }
    });
    let v: [__m512i; 16] = std::array::from_fn(|k| {
        let (i, j) = (k / 8, k % 8);
        if j < 4 {
            _mm512_shuffle_i32x4::<0x88>(u[8 * i + j], u[8 * i + j + 4])
        } else {
            _mm512_shuffle_i32x4::<0xdd>(u[8 * i + j - 4], u[8 * i + j])
        }
    });
    std::array::from_fn(|k| {
        if k < 8 {
            _mm512_shuffle_i32x4::<0x88>(v[k], v[k + 8])
        } else {
            _mm512_shuffle_i32x4::<0xdd>(v[k - 8], v[k])
        }
    })
}

const Q4K: bool = false;
const Q5K: bool = true;

/// The 256 values (0..31) of a Q4_K or Q5_K block, in activation order, as four 64-byte
/// chunks (sub-blocks 2c and 2c + 1).
#[inline(always)]
unsafe fn values<const Q5: bool>(x: *const u8, c: usize) -> __m512i {
    let m4 = _mm256_set1_epi8(0x0f);
    let q4 = x.add(if Q5 { 48 } else { 16 } + 32 * c);
    let b = _mm256_loadu_si256(q4 as *const __m256i);
    let mut lo = _mm256_and_si256(b, m4);
    let mut hi = _mm256_and_si256(_mm256_srli_epi16::<4>(b), m4);
    if Q5 {
        let qh = _mm256_loadu_si256(x.add(16) as *const __m256i);
        let sixteen = _mm256_set1_epi8(16);
        let bit_lo = _mm256_set1_epi8((1u8 << (2 * c)) as i8);
        let bit_hi = _mm256_set1_epi8((2u8 << (2 * c)) as i8);
        let has = |bit: __m256i| _mm256_cmpeq_epi8(_mm256_and_si256(qh, bit), bit);
        lo = _mm256_add_epi8(lo, _mm256_and_si256(has(bit_lo), sixteen));
        hi = _mm256_add_epi8(hi, _mm256_and_si256(has(bit_hi), sixteen));
    }
    _mm512_inserti64x4::<1>(_mm512_castsi256_si512(lo), hi)
}

/// 64 values times a scale per 32 (both small enough for the product to fit in a byte).
#[inline(always)]
unsafe fn scaled(v: __m512i, s0: u8, s1: u8) -> __m512i {
    let lo = _mm512_cvtepu8_epi16(_mm512_castsi512_si256(v));
    let hi = _mm512_cvtepu8_epi16(_mm512_extracti64x4_epi64::<1>(v));
    let lo = _mm512_cvtepi16_epi8(_mm512_mullo_epi16(lo, _mm512_set1_epi16(s0 as i16)));
    let hi = _mm512_cvtepi16_epi8(_mm512_mullo_epi16(hi, _mm512_set1_epi16(s1 as i16)));
    _mm512_inserti64x4::<1>(_mm512_castsi256_si512(lo), hi)
}

/// The integer and float steps for one block of 16 rows times 16 tokens: `hi` and `lo`
/// are the tile sums (row n's 16 tokens at n * 16), `bsv` the tokens' pairs of activation
/// sums, `da` their scales; `dw`, `dm` (negated) and `mp` are the rows' constants.
#[inline(always)]
unsafe fn epilogue(
    acc: &mut [__m512; 16],
    hi: *const i32,
    lo: *const i32,
    bsv: &[__m512i; 4],
    da: __m512,
    dw: *const f32,
    dm: *const f32,
    mp: *const u32,
) {
    for (n, an) in acc.iter_mut().enumerate() {
        let s1 = _mm512_add_epi32(
            _mm512_slli_epi32::<3>(_mm512_load_si512(hi.add(n * 16) as *const _)),
            _mm512_load_si512(lo.add(n * 16) as *const _),
        );
        let mut s2 = _mm512_setzero_si512();
        for (p, bv) in bsv.iter().enumerate() {
            s2 = _mm512_dpwssd_epi32(s2, *bv, _mm512_set1_epi32(*mp.add(p * 16 + n) as i32));
        }
        let t = _mm512_mul_ps(_mm512_cvtepi32_ps(s1), _mm512_set1_ps(*dw.add(n)));
        let r = _mm512_fmadd_ps(_mm512_set1_ps(*dm.add(n)), _mm512_cvtepi32_ps(s2), t);
        *an = _mm512_fmadd_ps(r, da, *an);
    }
}

/// Write 16 rows' results (`acc[n]` holds row n for 16 tokens) to `out[(t0 + t) * ldo + n0 + n]`.
#[inline(always)]
unsafe fn store_tile(
    acc: &[__m512; 16],
    out: SyncPtr<f32>,
    ldo: usize,
    t0: usize,
    tokens: usize,
    n0: usize,
    nn: usize,
) {
    let rows: [__m512i; 16] = std::array::from_fn(|n| _mm512_castps_si512(acc[n]));
    let mask: u16 = if nn == 16 { 0xffff } else { (1u16 << nn) - 1 };
    for (t, v) in transpose16(&rows).iter().enumerate().take(tokens.min(16)) {
        _mm512_mask_storeu_ps(out.add((t0 + t) * ldo + n0), mask, _mm512_castsi512_ps(*v));
    }
}

#[inline(always)]
unsafe fn gemm_body<const Q5: bool>(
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
    let bsz = if Q5 { 176 } else { 144 };
    let cfg = tile_cfg();
    asm!("ldtilecfg [{}]", in(reg) cfg.0.as_ptr(), options(nostack, readonly));
    let nt = a1 - a0;
    let mt = nt.div_ceil(16);
    // activations: B tiles [m tile][block][chunk] (1 KiB each), d_a [m tile][block][16],
    // pairs of 32-value sums as words [m tile][block][4][16]
    let b_bytes = mt * nb * 4 * 1024;
    let da_bytes = mt * nb * 64;
    let bs_bytes = mt * nb * 256;
    let version = ACT_VERSION.with(|c| c.replace(0)) as usize;
    let (bt, laid_out) = abuf(b_bytes + da_bytes + bs_bytes, [version, act as usize, stride, a0, a1, nb]);
    let das = bt.add(b_bytes) as *mut f32;
    let bss = bt.add(b_bytes + da_bytes) as *mut u32;
    // weights for 16 rows: A tiles [block][chunk][hi, lo], d and -dmin [block][16], pairs
    // of mins [block][4][16]; then four tiles of sums
    let a_bytes = nb * 8 * 1024;
    let at = wbuf(a_bytes + nb * (64 + 64 + 256) + 4096);
    let dws = at.add(a_bytes) as *mut f32;
    let dms = dws.add(nb * 16);
    let mps = dms.add(nb * 16) as *mut u32;
    let cb = (mps.add(nb * 64) as *mut u8) as *mut i32;

    // ---- activations, laid out once: per chunk, 16 tokens' 64 bytes transposed so that
    // line k holds the 4-value group k of each token
    if !laid_out {
        for m in 0..mt {
            for i in 0..nb {
                let blk = (m * nb + i) * 4;
                for c in 0..4 {
                    let rows: [__m512i; 16] = std::array::from_fn(|t| {
                        let tok = a0 + m * 16 + t;
                        if tok < a1 {
                            _mm512_loadu_si512(act.add(tok * stride + i * 292 + 4 + 64 * c) as *const _)
                        } else {
                            _mm512_setzero_si512()
                        }
                    });
                    for (k, line) in transpose16(&rows).iter().enumerate() {
                        _mm512_store_si512(bt.add((blk + c) * 1024 + k * 64) as *mut _, *line);
                    }
                }
                for t in 0..16 {
                    let tok = a0 + m * 16 + t;
                    if tok < a1 {
                        let y = act.add(tok * stride + i * 292);
                        *das.add((m * nb + i) * 16 + t) = rdf32(y);
                        let bsum = |j: usize| std::ptr::read_unaligned(y.add(260 + 2 * j) as *const i16) as i32;
                        for p in 0..4 {
                            let s0 = bsum(4 * p) + bsum(4 * p + 1);
                            let s1 = bsum(4 * p + 2) + bsum(4 * p + 3);
                            *bss.add(((m * nb + i) * 4 + p) * 16 + t) = (s0 as u16 as u32) | ((s1 as u16 as u32) << 16);
                        }
                    } else {
                        *das.add((m * nb + i) * 16 + t) = 0.0;
                        for p in 0..4 {
                            *bss.add(((m * nb + i) * 4 + p) * 16 + t) = 0;
                        }
                    }
                }
            }
        }
    }
    let bs_of = |m: usize, i: usize| -> [__m512i; 4] {
        let mb = (m * nb + i) * 4;
        std::array::from_fn(|p| _mm512_load_si512(bss.add((mb + p) * 16) as *const _))
    };

    let mut n0 = r0;
    while n0 < r1 {
        let nn = (r1 - n0).min(16);
        // ---- 16 weight rows: scaled values as A tiles, and each row's constants
        for n in 0..16 {
            for i in 0..nb {
                let base = at.add(i * 8 * 1024 + n * 64);
                if n >= nn {
                    for k in 0..8 {
                        _mm512_storeu_si512(base.add(k * 1024) as *mut _, _mm512_setzero_si512());
                    }
                    *dws.add(i * 16 + n) = 0.0;
                    *dms.add(i * 16 + n) = 0.0;
                    for p in 0..4 {
                        *mps.add((i * 4 + p) * 16 + n) = 0;
                    }
                    continue;
                }
                let x = w.add((n0 + n) * rb + i * bsz);
                let sm: [u8; 16] = std::mem::transmute(k4_scales_mins(x.add(4)));
                for c in 0..4 {
                    let v = values::<Q5>(x, c);
                    let (s0, s1) = (sm[2 * c], sm[2 * c + 1]);
                    _mm512_storeu_si512(base.add((2 * c) * 1024) as *mut _, scaled(v, s0 >> 3, s1 >> 3));
                    _mm512_storeu_si512(base.add((2 * c + 1) * 1024) as *mut _, scaled(v, s0 & 7, s1 & 7));
                }
                *dws.add(i * 16 + n) = f16_to_f32(rd16(x));
                *dms.add(i * 16 + n) = -f16_to_f32(rd16(x.add(2)));
                for p in 0..4 {
                    *mps.add((i * 4 + p) * 16 + n) = sm[8 + 2 * p] as u32 | ((sm[9 + 2 * p] as u32) << 16);
                }
            }
        }
        // ---- two groups of 16 tokens at a time: each weight tile loaded once for both
        let mut m = 0;
        while m < mt {
            let two = m + 1 < mt;
            let mut acc0 = [_mm512_setzero_ps(); 16];
            let mut acc1 = [_mm512_setzero_ps(); 16];
            for i in 0..nb {
                asm!("tilezero tmm4", "tilezero tmm5", "tilezero tmm6", "tilezero tmm7", options(nostack, nomem));
                for c in 0..4 {
                    let a_hi = at.add(i * 8 * 1024 + (2 * c) * 1024);
                    let a_lo = a_hi.add(1024);
                    let b0 = bt.add(((m * nb + i) * 4 + c) * 1024);
                    if two {
                        let b1 = bt.add((((m + 1) * nb + i) * 4 + c) * 1024);
                        asm!(
                            "tileloadd tmm0, [{h} + {s}*1]",
                            "tileloadd tmm1, [{l} + {s}*1]",
                            "tileloadd tmm2, [{b0} + {s}*1]",
                            "tileloadd tmm3, [{b1} + {s}*1]",
                            "tdpbusd tmm4, tmm0, tmm2",
                            "tdpbusd tmm5, tmm1, tmm2",
                            "tdpbusd tmm6, tmm0, tmm3",
                            "tdpbusd tmm7, tmm1, tmm3",
                            h = in(reg) a_hi, l = in(reg) a_lo, b0 = in(reg) b0, b1 = in(reg) b1, s = in(reg) 64usize,
                            options(nostack, readonly)
                        );
                    } else {
                        asm!(
                            "tileloadd tmm0, [{h} + {s}*1]",
                            "tileloadd tmm1, [{l} + {s}*1]",
                            "tileloadd tmm2, [{b0} + {s}*1]",
                            "tdpbusd tmm4, tmm0, tmm2",
                            "tdpbusd tmm5, tmm1, tmm2",
                            h = in(reg) a_hi, l = in(reg) a_lo, b0 = in(reg) b0, s = in(reg) 64usize,
                            options(nostack, readonly)
                        );
                    }
                }
                asm!(
                    "tilestored [{c} + {s}*1], tmm4",
                    "tilestored [{d} + {s}*1], tmm5",
                    "tilestored [{e} + {s}*1], tmm6",
                    "tilestored [{f} + {s}*1], tmm7",
                    c = in(reg) cb, d = in(reg) cb.add(256), e = in(reg) cb.add(512), f = in(reg) cb.add(768),
                    s = in(reg) 64usize,
                    options(nostack)
                );
                let (dw, dm, mp) = (dws.add(i * 16), dms.add(i * 16), mps.add(i * 64));
                let da0 = _mm512_load_ps(das.add((m * nb + i) * 16));
                epilogue(&mut acc0, cb, cb.add(256), &bs_of(m, i), da0, dw, dm, mp);
                if two {
                    let da1 = _mm512_load_ps(das.add(((m + 1) * nb + i) * 16));
                    epilogue(&mut acc1, cb.add(512), cb.add(768), &bs_of(m + 1, i), da1, dw, dm, mp);
                }
            }
            let t0 = a0 + m * 16;
            store_tile(&acc0, out, ldo, t0, a1 - t0, n0, nn);
            if two {
                store_tile(&acc1, out, ldo, t0 + 16, a1 - t0 - 16, n0, nn);
            }
            m += 2;
        }
        n0 += 16;
    }
    asm!("tilerelease", options(nostack, nomem));
}

macro_rules! entry {
    ($name:ident, $q5:expr) => {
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
            gemm_body::<{ $q5 }>(w, rb, nb, act, stride, a0, a1, out, ldo, r0, r1)
        }
    };
}
entry!(gemm_q4_k_amx, Q4K);
entry!(gemm_q5_k_amx, Q5K);
