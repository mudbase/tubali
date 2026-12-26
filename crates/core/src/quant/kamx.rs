//! K-quant batches on Intel AMX: Q4_K, Q5_K and Q6_K.
//!
//! Every kernel computes the definition in `kq.rs` bit for bit: per 256-value block the
//! block's exact integer sums, rounded to f32 once each, then the block's fused steps, in
//! block order.
//!
//! The activations are the A side of each tile product, copied once per batch into aligned
//! tiles (tiles read where the activations are straddle cache lines and load at half
//! speed). The weights are the B side: 16 rows of one block at a time are unpacked into the
//! VNNI layout (line k holds values 4k..4k+3 of each row) and used for every token. A tile
//! product sums over a whole tile row, so the sub-block scales have to be inside the weights:
//!
//! * Q4_K and Q5_K: `q * (scale >> 3)` and `q * (scale & 7)` (both fit in a byte, since
//!   q < 32) give two sums, `hi` and `lo`, and `s1 = 8 * hi + lo` exactly. The mins' sum
//!   `s2 = sum_j min_j * sum(a in sub-block j)` takes four VNNI word products per token
//!   (mins and 32-value sums as 16-bit pairs; a tile product for it cost more in loads and
//!   stores than it saved).
//! * Q6_K: `(32 - q) * digit` for each of the three base-8 digits (-4..3) of `-scale`, three
//!   sums with `s = 64 * c2 + 8 * c1 + c0` exactly.
//!
//! Three streams are kept busy at once: while the tile unit multiplies one pair of token
//! groups, the vector units finish the previous pair's float steps and unpack a slice of the
//! next block's weights (two weight buffers, two result buffers). The blocks are walked in ranges
//! small enough for every token's activations in a range to stay in the L2 cache, and the
//! running sums stay in a small buffer until a row group is done.

#![allow(clippy::missing_safety_doc, clippy::too_many_arguments)]

use crate::pool::SyncPtr;
use std::arch::asm;
use std::arch::x86_64::*;
use std::cell::{Cell, UnsafeCell};
use std::thread::LocalKey;

type Buf = UnsafeCell<Vec<u8>>;

thread_local! {
    /// Two unpacked weight blocks (16 rows each).
    static WB: Buf = const { UnsafeCell::new(Vec::new()) };
    /// Tile results: two sets, then the mins' sums for every group of tokens.
    static CB: Buf = const { UnsafeCell::new(Vec::new()) };
    /// Running sums, [row group][token][16 rows], until they go to the output.
    static ACC: Buf = const { UnsafeCell::new(Vec::new()) };
    /// The activations as tiles, and what they were made from (see [`prepare`]).
    static PREP: UnsafeCell<(Vec<u8>, [usize; 6])> = const { UnsafeCell::new((Vec::new(), [0; 6])) };
    /// The version of the activations the next call gets (see [`set_act_version`]).
    static ACT_VERSION: Cell<u64> = const { Cell::new(0) };
}

/// Tell this thread's next call which version of its activations it gets
/// ([`super::Act::version`]): a thread working through several row ranges of the same
/// activations then prepares them once.
pub fn set_act_version(v: u64) {
    ACT_VERSION.with(|c| c.set(v));
}

/// A 64-byte aligned per-thread buffer of at least `n` bytes (valid until the next call).
unsafe fn buf(key: &'static LocalKey<Buf>, n: usize) -> *mut u8 {
    key.with(|s| {
        let v = &mut *s.get();
        if v.len() < n + 64 {
            *v = vec![0u8; n + 64];
        }
        let p = v.as_mut_ptr();
        p.add(p.align_offset(64))
    })
}

/// Zeros standing in for the missing rows of a last group of fewer than 16 rows.
#[repr(C, align(64))]
struct Zeros([u8; 256]);
static ZERO: Zeros = Zeros([0; 256]);

/// The bytes of prepared activations one range of blocks may take per thread (most of a
/// Sapphire Rapids core's 2 MiB L2).
const PANEL: usize = 5 << 18;

/// Outputs of at least this many bytes are written past the caches (they would not stay
/// there, and their lines would push out the activations).
const STREAM_BYTES: usize = 8 << 20;

/// The vector code: inlined into the kernels, which have the same target features.
macro_rules! simd_fn {
    ($(#[$m:meta])* unsafe fn $($rest:tt)*) => {
        $(#[$m])*
        #[inline]
        #[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,avx512vnni,avx2,fma,f16c")]
        unsafe fn $($rest)*
    };
}

#[repr(C, align(64))]
struct TileCfg([u8; 64]);

/// Eight tiles of 16 rows x 64 bytes.
fn tile_cfg() -> TileCfg {
    let mut c = [0u8; 64];
    c[0] = 1;
    for t in 0..8 {
        c[16 + 2 * t..18 + 2 * t].copy_from_slice(&64u16.to_le_bytes());
        c[48 + t] = 16;
    }
    TileCfg(c)
}

simd_fn! {
    unsafe fn srl32(x: __m512i, n: usize) -> __m512i {
        _mm512_srl_epi32(x, _mm_cvtsi32_si128(n as i32))
    }
}

simd_fn! {
    /// Move bit `b` of every byte to bit 4 (the other bits are left over and must be masked).
    unsafe fn bit_to_4(x: __m512i, b: usize) -> __m512i {
        if b <= 4 {
            _mm512_sll_epi16(x, _mm_cvtsi32_si128(4 - b as i32))
        } else {
            _mm512_srl_epi16(x, _mm_cvtsi32_si128(b as i32 - 4))
        }
    }
}

simd_fn! {
    /// Dwords j (0..8) of 16 rows' 32 bytes at `p[n] + off`: `out[j]` holds row n's in lane n.
    unsafe fn t16x8(p: &[*const u8; 16], off: usize) -> [__m512i; 8] {
        let mut z = [_mm512_setzero_si512(); 8];
        for (n, zn) in z.iter_mut().enumerate() {
            let lo = _mm256_loadu_si256(p[n].add(off) as *const __m256i);
            let hi = _mm256_loadu_si256(p[n + 8].add(off) as *const __m256i);
            *zn = _mm512_inserti64x4::<1>(_mm512_castsi256_si512(lo), hi);
        }
        // per 128-bit lane: rows (n, n+1) interleaved, then four rows per lane
        let mut t = [_mm512_setzero_si512(); 8];
        for i in 0..4 {
            t[2 * i] = _mm512_unpacklo_epi32(z[2 * i], z[2 * i + 1]);
            t[2 * i + 1] = _mm512_unpackhi_epi32(z[2 * i], z[2 * i + 1]);
        }
        // u[j] (j < 4): dword j (lanes 0, 2) and j + 4 (lanes 1, 3) of rows 0-3 and 8-11;
        // u[j + 4] the same for rows 4-7 and 12-15
        let mut u = [_mm512_setzero_si512(); 8];
        for b in 0..2 {
            u[4 * b] = _mm512_unpacklo_epi64(t[4 * b], t[4 * b + 2]);
            u[4 * b + 1] = _mm512_unpackhi_epi64(t[4 * b], t[4 * b + 2]);
            u[4 * b + 2] = _mm512_unpacklo_epi64(t[4 * b + 1], t[4 * b + 3]);
            u[4 * b + 3] = _mm512_unpackhi_epi64(t[4 * b + 1], t[4 * b + 3]);
        }
        let mut out = [_mm512_setzero_si512(); 8];
        for (j, o) in out.iter_mut().enumerate() {
            let (a, b) = (u[j % 4], u[j % 4 + 4]);
            let v = if j < 4 { _mm512_shuffle_i32x4::<0x88>(a, b) } else { _mm512_shuffle_i32x4::<0xdd>(a, b) };
            *o = _mm512_shuffle_i32x4::<0xd8>(v, v);
        }
        out
    }
}

/// The 16 rows' pointers for one block (missing rows read zeros), the gather mask and
/// offsets.
#[inline(always)]
unsafe fn rows16(base: *const u8, rb: usize, nn: usize) -> ([*const u8; 16], __mmask16, [i32; 16]) {
    let zero = ZERO.0.as_ptr();
    let rows: [*const u8; 16] = std::array::from_fn(|n| if n < nn { base.add(n * rb) } else { zero });
    let mask: __mmask16 = if nn >= 16 { 0xffff } else { (1u16 << nn) - 1 };
    (rows, mask, std::array::from_fn(|n| (n * rb) as i32))
}

simd_fn! {
    unsafe fn gather(base: *const u8, off: usize, mask: __mmask16, idx: &[i32; 16]) -> __m512i {
        let idx = _mm512_loadu_si512(idx.as_ptr() as *const _);
        _mm512_mask_i32gather_epi32::<1>(_mm512_setzero_si512(), mask, idx, base.add(off) as *const _)
    }
}

/// The order the blocks are unpacked in: ranges of blocks, then row groups, then blocks.
#[derive(Clone, Copy)]
/// The order blocks are visited in: row groups in bands of `band`, and within a band each
/// K-range of `kb` blocks for every row group of the band before the next K-range, so the
/// prepared activations of a K-range and the band's running sums both stay in cache.
struct Sched {
    kb: usize,
    nb: usize,
    rgs: usize,
    band: usize,
    r0: usize,
    r1: usize,
}

/// Bytes of running sums a band may hold when the blocks come in several K-ranges.
const BAND_BYTES: usize = 512 << 10;

impl Sched {
    fn new(ng: usize, nb: usize, r0: usize, r1: usize) -> Sched {
        let kb = (PANEL / (ng * P_BLK)).clamp(1, nb);
        let rgs = (r1 - r0).div_ceil(16);
        let band = if kb >= nb { rgs } else { (BAND_BYTES / (ng * 1024)).clamp(1, rgs) };
        Sched { kb, nb, rgs, band, r0, r1 }
    }
    fn next(&self, (rg, i): (usize, usize)) -> Option<(usize, usize)> {
        let i0 = i / self.kb * self.kb;
        let i1 = (i0 + self.kb).min(self.nb);
        let b0 = rg / self.band * self.band;
        let b1 = (b0 + self.band).min(self.rgs);
        if i + 1 < i1 {
            Some((rg, i + 1))
        } else if rg + 1 < b1 {
            Some((rg + 1, i0))
        } else if i1 < self.nb {
            Some((b0, i1))
        } else if b1 < self.rgs {
            Some((b1, 0))
        } else {
            None
        }
    }
    /// Whether every block comes in one K-range (one row group's sums at a time).
    fn single(&self) -> bool {
        self.kb >= self.nb
    }
    /// Row group `rg`'s running sums.
    fn acc(&self, accs: *mut f32, ng: usize, rg: usize) -> *mut f32 {
        if self.single() {
            accs
        } else {
            accs.wrapping_add(rg % self.band * ng * 256)
        }
    }
    fn n0(&self, rg: usize) -> usize {
        self.r0 + 16 * rg
    }
    fn nn(&self, rg: usize) -> usize {
        (self.r1 - self.n0(rg)).min(16)
    }
}

simd_fn! {
    /// Ask for some of a block's 16 rows ahead of time (the weights come from memory once
    /// per call, in an order the hardware prefetcher does not follow).
    unsafe fn prefetch_block(w: *const u8, rb: usize, bsz: usize, s: &Sched, blk: Option<(usize, usize)>, rows: std::ops::Range<usize>) {
        if let Some((rg, i)) = blk {
            for n in rows.start..rows.end.min(s.nn(rg)) {
                let p = w.add((s.n0(rg) + n) * rb + i * bsz);
                let mut o = 0;
                while o < bsz + 63 {
                    _mm_prefetch::<_MM_HINT_T0>(p.add(o.min(bsz - 1)) as *const i8);
                    o += 64;
                }
            }
        }
    }
}

// ---------------------------------------------------------------- activations

/// Activations prepared for the tile products, per [group of 16 tokens][block]: four
/// A tiles (16 tokens x 64 values), each token's eight 32-value sums as 16-bit pairs
/// (16 bytes a token), and the tokens' scales. Tokens past the end are zeros.
const P_S2: usize = 4096;
const P_DA: usize = 4352;
const P_BLK: usize = 4416;

simd_fn! {
    unsafe fn prepare(act: *const u8, stride: usize, a0: usize, a1: usize, nb: usize, version: usize) -> *const u8 {
        let ng = (a1 - a0).div_ceil(16);
        let n = ng * nb * P_BLK;
        let key = [version, act as usize, stride, a0, a1, nb];
        let (p, fresh) = PREP.with(|s| {
            let (v, k) = &mut *s.get();
            let mut fresh = *k == key && key[0] != 0;
            if v.len() < n + 64 {
                *v = vec![0u8; n + 64];
                fresh = false;
            }
            *k = key;
            let p = v.as_mut_ptr();
            (p.add(p.align_offset(64)), fresh)
        });
        if fresh {
            return p;
        }
        let ones = _mm256_set1_epi16(1);
        for g in 0..ng {
            for i in 0..nb {
                let blk = p.add((g * nb + i) * P_BLK);
                for t in 0..16 {
                    let tok = a0 + 16 * g + t;
                    let sums = blk.add(P_S2 + 16 * t);
                    let da = blk.add(P_DA + 4 * t) as *mut f32;
                    if tok < a1 {
                        let y = act.add(tok * stride + i * 292);
                        for c in 0..4 {
                            let v = _mm512_loadu_si512(y.add(4 + 64 * c) as *const _);
                            _mm512_store_si512(blk.add(c * 1024 + 64 * t) as *mut _, v);
                        }
                        // 32-value sums (at most 32 * 127 in size: they fit 16 bits)
                        let bs = _mm256_loadu_si256(y.add(260) as *const __m256i);
                        let s = _mm256_madd_epi16(bs, ones);
                        let pk = _mm256_permute4x64_epi64::<0x08>(_mm256_packs_epi32(s, s));
                        _mm_store_si128(sums as *mut __m128i, _mm256_castsi256_si128(pk));
                        *da = std::ptr::read_unaligned(y as *const f32);
                    } else {
                        for c in 0..4 {
                            _mm512_store_si512(blk.add(c * 1024 + 64 * t) as *mut _, _mm512_setzero_si512());
                        }
                        _mm_store_si128(sums as *mut __m128i, _mm_setzero_si128());
                        *da = 0.0;
                    }
                }
            }
        }
        p
    }
}

/// What the tile loop needs to know about the tokens.
#[derive(Clone, Copy)]
struct Toks {
    prep: *const u8,
    nb: usize,
    a0: usize,
    a1: usize,
}

impl Toks {
    /// Group `g`'s prepared block `i`.
    #[inline(always)]
    fn blk(&self, g: usize, i: usize) -> *const u8 {
        self.prep.wrapping_add((g * self.nb + i) * P_BLK)
    }
    #[inline(always)]
    fn count(&self, g: usize) -> usize {
        (self.a1 - self.a0 - 16 * g).min(16)
    }
}

/// One row group's running sums: token t's 16 rows at `acc + 16 t`.
#[derive(Clone, Copy)]
struct Dst {
    acc: *mut f32,
    /// The first block: the running sums start at zero.
    first: bool,
}

simd_fn! {
    /// acc = fma(r, d_a, acc) for tokens `ts` of group `g` (row t of a tile is token t).
    unsafe fn finish(tk: &Toks, g: usize, i: usize, d: &Dst, ts: std::ops::Range<usize>, mut r: impl FnMut(usize) -> __m512) {
        let das = tk.blk(g, i).add(P_DA) as *const f32;
        for t in ts.start..ts.end.min(tk.count(g)) {
            let rt = r(t);
            let da = _mm512_set1_ps(*das.add(t));
            let o = d.acc.add((16 * g + t) * 16);
            let acc = if d.first { _mm512_setzero_ps() } else { _mm512_load_ps(o) };
            _mm512_store_ps(o, _mm512_fmadd_ps(rt, da, acc));
        }
    }
}

/// The running sums for `rgs` row groups (one at a time when the blocks are walked in a
/// single range).
unsafe fn acc_buf(ng: usize, s: &Sched) -> *mut f32 {
    buf(&ACC, if s.single() { 2 } else { s.band } * ng * 1024) as *mut f32
}

simd_fn! {
    /// Copy row group `n0`'s sums to the output.
    unsafe fn write_out(acc: *const f32, tk: &Toks, out: SyncPtr<f32>, ldo: usize, n0: usize, nn: usize, stream: bool) {
        let mask: __mmask16 = if nn >= 16 { 0xffff } else { (1u16 << nn) - 1 };
        for t in 0..tk.a1 - tk.a0 {
            let o = out.add((tk.a0 + t) * ldo + n0);
            let v = _mm512_load_ps(acc.add(16 * t));
            if stream && nn == 16 && (o as usize) % 64 == 0 {
                _mm512_stream_ps(o, v);
            } else {
                _mm512_mask_storeu_ps(o, mask, v);
            }
        }
    }
}

/// The weight buffers' layout (each `W_SIZE` bytes). Q4_K/Q5_K: hi tiles [4], lo tiles [4],
/// the mins as 16-bit pairs, d, -dmin, the scale pairs per chunk, Q5_K's high bits
/// (transposed).
const W_LO: usize = 4096;
const W_S2: usize = 8192;
const W_DW: usize = 9216;
const W_DM: usize = 9280;
const W_SP: usize = 9344;
const W_QH: usize = 10368;
/// Q6_K: the three digits' tiles [4] each, d, the scales (as gathered).
const W_DQ: usize = 12288;
const W_SC: usize = 12352;
const W_SIZE: usize = 12608;

// ---------------------------------------------------------------- Q4_K and Q5_K

simd_fn! {
    /// Unpack slice `slice` (0: the block's constants, 1..=4: chunk slice - 1) of block `i`
    /// of rows `n0..n0 + nn` into `wb`.
    unsafe fn decode_k45<const Q5: bool>(w: *const u8, rb: usize, n0: usize, nn: usize, i: usize, wb: *mut u8, slice: usize) {
        let bsz = if Q5 { 176 } else { 144 };
        let base = w.add(n0 * rb + i * bsz);
        let (rows, mask, idx) = rows16(base, rb, nn);
        let m4 = _mm512_set1_epi8(0x0f);
        if slice == 0 {
            let d0 = gather(base, 0, mask, &idx);
            let d1 = gather(base, 4, mask, &idx);
            let d2 = gather(base, 8, mask, &idx);
            let d3 = gather(base, 12, mask, &idx);
            // the twelve scale bytes, as in `k4_scales_mins`, for 16 rows at once
            let km1 = _mm512_set1_epi32(0x3f3f_3f3f);
            let km2 = _mm512_set1_epi32(0x0f0f_0f0f);
            let km3 = _mm512_set1_epi32(0x0303_0303);
            let mins_hi = _mm512_or_si512(
                _mm512_and_si512(_mm512_srli_epi32::<4>(d3), km2),
                _mm512_slli_epi32::<4>(_mm512_and_si512(_mm512_srli_epi32::<6>(d2), km3)),
            );
            let mins_lo = _mm512_and_si512(d2, km1);
            let sc_hi = _mm512_or_si512(
                _mm512_and_si512(d3, km2),
                _mm512_slli_epi32::<4>(_mm512_and_si512(_mm512_srli_epi32::<6>(d1), km3)),
            );
            let sc_lo = _mm512_and_si512(d1, km1);
            let ff = _mm512_set1_epi32(0xff);
            let byte = |x: __m512i, j: usize| _mm512_and_si512(srl32(x, 8 * (j % 4)), ff);
            let dw = _mm512_cvtph_ps(_mm512_cvtepi32_epi16(d0));
            let dm = _mm512_cvtph_ps(_mm512_cvtepi32_epi16(_mm512_srli_epi32::<16>(d0)));
            _mm512_store_ps(wb.add(W_DW) as *mut f32, dw);
            _mm512_store_ps(wb.add(W_DM) as *mut f32, _mm512_sub_ps(_mm512_setzero_ps(), dm));
            // the mins as 16-bit pairs (min_2p, min_2p+1) per row
            for p in 0..4 {
                let src = if p < 2 { mins_lo } else { mins_hi };
                let (m0, m1) = (byte(src, 2 * p), byte(src, 2 * p + 1));
                _mm512_store_si512(wb.add(W_S2 + 64 * p) as *mut _, _mm512_or_si512(m0, _mm512_slli_epi32::<16>(m1)));
            }
            // per chunk: the scales of sub-blocks 2c and 2c + 1, split as (>> 3, & 7), each
            // in both words of a row's dword
            let pair = |x: __m512i| _mm512_or_si512(x, _mm512_slli_epi32::<16>(x));
            let seven = _mm512_set1_epi32(7);
            for c in 0..4 {
                let src = if c < 2 { sc_lo } else { sc_hi };
                let (s0, s1) = (byte(src, 2 * c), byte(src, 2 * c + 1));
                let v = [
                    pair(_mm512_srli_epi32::<3>(s0)),
                    pair(_mm512_and_si512(s0, seven)),
                    pair(_mm512_srli_epi32::<3>(s1)),
                    pair(_mm512_and_si512(s1, seven)),
                ];
                for (k, x) in v.iter().enumerate() {
                    _mm512_store_si512(wb.add(W_SP + 256 * c + 64 * k) as *mut _, *x);
                }
            }
            if Q5 {
                for (j, x) in t16x8(&rows, 16).iter().enumerate() {
                    _mm512_store_si512(wb.add(W_QH + 64 * j) as *mut _, *x);
                }
            }
            return;
        }
        // chunk c of 64 values: dword j of its 32 bytes gives line j (low nibbles, sub-block
        // 2c) and line j + 8 (high nibbles, sub-block 2c + 1)
        let c = slice - 1;
        let m16 = _mm512_set1_epi8(0x10);
        let t = t16x8(&rows, if Q5 { 48 } else { 16 } + 32 * c);
        let sp = wb.add(W_SP + 256 * c);
        let h0 = _mm512_load_si512(sp as *const _);
        let l0 = _mm512_load_si512(sp.add(64) as *const _);
        let h1 = _mm512_load_si512(sp.add(128) as *const _);
        let l1 = _mm512_load_si512(sp.add(192) as *const _);
        let hi_t = wb.add(c * 1024);
        let lo_t = wb.add(W_LO + c * 1024);
        for (j, &tj) in t.iter().enumerate() {
            let mut a = _mm512_and_si512(tj, m4);
            let mut b = _mm512_and_si512(_mm512_srli_epi16::<4>(tj), m4);
            if Q5 {
                let qh = _mm512_load_si512(wb.add(W_QH + 64 * j) as *const _);
                a = _mm512_or_si512(a, _mm512_and_si512(bit_to_4(qh, 2 * c), m16));
                b = _mm512_or_si512(b, _mm512_and_si512(bit_to_4(qh, 2 * c + 1), m16));
            }
            _mm512_store_si512(hi_t.add(64 * j) as *mut _, _mm512_mullo_epi16(a, h0));
            _mm512_store_si512(lo_t.add(64 * j) as *mut _, _mm512_mullo_epi16(a, l0));
            _mm512_store_si512(hi_t.add(64 * (j + 8)) as *mut _, _mm512_mullo_epi16(b, h1));
            _mm512_store_si512(lo_t.add(64 * (j + 8)) as *mut _, _mm512_mullo_epi16(b, l1));
        }
    }
}

simd_fn! {
    /// Quarter `q` of the float steps for a pair of groups: group q / 2, tokens 8 (q % 2) on.
    unsafe fn epilogue_k45(cs: *const u8, mp: &[__m512i; 4], g: usize, two: bool, i: usize, tk: &Toks, d: &Dst, dw: __m512, ndm: __m512, q: usize) {
        let k = q / 2;
        if k == 1 && !two {
            return;
        }
        let hi = cs.add(k * 2048);
        let lo = hi.add(1024);
        let sums = tk.blk(g + k, i).add(P_S2) as *const i32;
        finish(tk, g + k, i, d, 8 * (q % 2)..8 * (q % 2) + 8, |t| {
            let s1 = _mm512_add_epi32(
                _mm512_slli_epi32::<3>(_mm512_load_si512(hi.add(64 * t) as *const _)),
                _mm512_load_si512(lo.add(64 * t) as *const _),
            );
            // s2 = sum_j min_j * sum_j(a), exactly, as 16-bit pairs
            let mut s2 = _mm512_setzero_si512();
            for (p, m) in mp.iter().enumerate() {
                s2 = _mm512_dpwssd_epi32(s2, *m, _mm512_set1_epi32(*sums.add(4 * t + p)));
            }
            let x = _mm512_mul_ps(_mm512_cvtepi32_ps(s1), dw);
            _mm512_fmadd_ps(ndm, _mm512_cvtepi32_ps(s2), x)
        });
    }
}

simd_fn! {
    unsafe fn gemm_k45<const Q5: bool>(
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
        if a1 <= a0 || r1 <= r0 {
            return;
        }
        let bsz = if Q5 { 176 } else { 144 };
        let ng = (a1 - a0).div_ceil(16);
        let version = ACT_VERSION.with(|c| c.replace(0)) as usize;
        let tk = Toks { prep: prepare(act, stride, a0, a1, nb, version), nb, a0, a1 };
        let wbs = buf(&WB, 2 * W_SIZE);
        let cb = buf(&CB, 2 * 4096);
        let s = Sched::new(ng, nb, r0, r1);
        let accs = acc_buf(ng, &s);
        let stream = (a1 - a0) * ldo * 4 >= STREAM_BYTES;
        let npairs = ng.div_ceil(2);
        for slice in 0..5 {
            decode_k45::<Q5>(w, rb, s.n0(0), s.nn(0), 0, wbs, slice);
        }
        let cfg = tile_cfg();
        asm!("ldtilecfg [{}]", in(reg) cfg.0.as_ptr(), options(nostack, readonly));
        let mut item = Some((0usize, 0usize));
        let mut cur = 0;
        while let Some((rg, i)) = item {
            let next = s.next((rg, i));
            let after = next.and_then(|b| s.next(b));
            let wb = wbs.add(cur * W_SIZE);
            let nwb = wbs.add((cur ^ 1) * W_SIZE);
            let (n0, nn) = (s.n0(rg), s.nn(rg));
            let acc = s.acc(accs, ng, rg);
            let d = Dst { acc, first: i == 0 };
            let dw = _mm512_load_ps(wb.add(W_DW) as *const f32);
            let ndm = _mm512_load_ps(wb.add(W_DM) as *const f32);
            let mp: [__m512i; 4] = [
                _mm512_load_si512(wb.add(W_S2) as *const _),
                _mm512_load_si512(wb.add(W_S2 + 64) as *const _),
                _mm512_load_si512(wb.add(W_S2 + 128) as *const _),
                _mm512_load_si512(wb.add(W_S2 + 192) as *const _),
            ];
            let mut prev: Option<(usize, bool, *const u8)> = None;
            for p in 0..npairs {
                let g = 2 * p;
                let two = g + 1 < ng;
                let cs = cb.add((p & 1) * 4096);
                let x = tk.blk(g, i);
                let y = if two { tk.blk(g + 1, i) } else { x };
                asm!("tilezero tmm4", "tilezero tmm5", "tilezero tmm6", "tilezero tmm7", options(nostack, nomem));
                for c in 0..4 {
                    let bh = wb.add(c * 1024);
                    let bl = wb.add(W_LO + c * 1024);
                    if two {
                        asm!(
                            "tileloadd tmm0, [{bh} + {s}*1]",
                            "tileloadd tmm1, [{bl} + {s}*1]",
                            "tileloadd tmm2, [{x} + {s}*1]",
                            "tileloadd tmm3, [{y} + {s}*1]",
                            "tdpbsud tmm4, tmm2, tmm0",
                            "tdpbsud tmm5, tmm2, tmm1",
                            "tdpbsud tmm6, tmm3, tmm0",
                            "tdpbsud tmm7, tmm3, tmm1",
                            bh = in(reg) bh, bl = in(reg) bl, x = in(reg) x.add(1024 * c), y = in(reg) y.add(1024 * c),
                            s = in(reg) 64usize,
                            options(nostack, readonly)
                        );
                    } else {
                        asm!(
                            "tileloadd tmm0, [{bh} + {s}*1]",
                            "tileloadd tmm1, [{bl} + {s}*1]",
                            "tileloadd tmm2, [{x} + {s}*1]",
                            "tdpbsud tmm4, tmm2, tmm0",
                            "tdpbsud tmm5, tmm2, tmm1",
                            bh = in(reg) bh, bl = in(reg) bl, x = in(reg) x.add(1024 * c),
                            s = in(reg) 64usize,
                            options(nostack, readonly)
                        );
                    }
                    // the previous pair's float steps while the tiles multiply
                    if let Some((pg, ptwo, pc)) = prev {
                        epilogue_k45(pc, &mp, pg, ptwo, i, &tk, &d, dw, ndm, c);
                    }
                }
                if two {
                    asm!(
                        "tilestored [{c} + {s}*1], tmm4",
                        "tilestored [{c} + {s}*1 + 1024], tmm5",
                        "tilestored [{c} + {s}*1 + 2048], tmm6",
                        "tilestored [{c} + {s}*1 + 3072], tmm7",
                        c = in(reg) cs, s = in(reg) 64usize,
                        options(nostack)
                    );
                } else {
                    asm!(
                        "tilestored [{c} + {s}*1], tmm4",
                        "tilestored [{c} + {s}*1 + 1024], tmm5",
                        c = in(reg) cs, s = in(reg) 64usize,
                        options(nostack)
                    );
                }
                // a slice of the next block's weights, and some of the one after's rows
                if let Some((nrg, ni)) = next {
                    if p < 5 {
                        decode_k45::<Q5>(w, rb, s.n0(nrg), s.nn(nrg), ni, nwb, p);
                    }
                }
                prefetch_block(w, rb, bsz, &s, after, p * 16 / npairs..(p + 1) * 16 / npairs);
                prev = Some((g, two, cs));
            }
            if let Some((pg, ptwo, pc)) = prev {
                for q in 0..4 {
                    epilogue_k45(pc, &mp, pg, ptwo, i, &tk, &d, dw, ndm, q);
                }
            }
            if let Some((nrg, ni)) = next {
                for slice in npairs..5 {
                    decode_k45::<Q5>(w, rb, s.n0(nrg), s.nn(nrg), ni, nwb, slice);
                }
            }
            if i + 1 == nb {
                write_out(acc, &tk, out, ldo, n0, nn, stream);
            }
            item = next;
            cur ^= 1;
        }
        _mm_sfence();
        asm!("tilerelease", options(nostack, nomem));
    }
}

// ---------------------------------------------------------------- Q6_K

simd_fn! {
    /// Unpack slice `slice` (0: the block's constants, 1..=4: chunk slice - 1) of block `i`
    /// of rows `n0..n0 + nn` into `wb`.
    unsafe fn decode_q6k(w: *const u8, rb: usize, n0: usize, nn: usize, i: usize, wb: *mut u8, slice: usize) {
        let base = w.add(n0 * rb + i * 210);
        let (rows, mask, idx) = rows16(base, rb, nn);
        if slice == 0 {
            // d is the block's last two bytes: read the dword that ends there
            let d = _mm512_srli_epi32::<16>(gather(base, 206, mask, &idx));
            _mm512_store_ps(wb.add(W_DQ) as *mut f32, _mm512_cvtph_ps(_mm512_cvtepi32_epi16(d)));
            for k in 0..4 {
                _mm512_store_si512(wb.add(W_SC + 64 * k) as *mut _, gather(base, 192 + 4 * k, mask, &idx));
            }
            return;
        }
        let c = slice - 1;
        let (h, odd) = (c / 2, c % 2);
        // per sub-block of this chunk: the digits of -scale (each -4..3) plus 4, as byte
        // patterns for maddubs: (u, 0, u, 0) and (0, u, 0, u) per row
        let seven = _mm512_set1_epi32(7);
        let four = _mm512_set1_epi32(4);
        let x = _mm512_load_si512(wb.add(W_SC + 64 * c) as *const _);
        let mut pats = [[(_mm512_setzero_si512(), _mm512_setzero_si512()); 3]; 4];
        for (j, pj) in pats.iter_mut().enumerate() {
            let sc = _mm512_srai_epi32::<24>(_mm512_sll_epi32(x, _mm_cvtsi32_si128(24 - 8 * j as i32)));
            let s = _mm512_sub_epi32(_mm512_setzero_si512(), sc);
            let u0 = _mm512_and_si512(_mm512_add_epi32(s, four), seven);
            let r = _mm512_srai_epi32::<3>(_mm512_sub_epi32(s, _mm512_sub_epi32(u0, four)));
            let u1 = _mm512_and_si512(_mm512_add_epi32(r, four), seven);
            let u2 = _mm512_add_epi32(_mm512_srai_epi32::<3>(_mm512_sub_epi32(r, _mm512_sub_epi32(u1, four))), four);
            for (k, u) in [u0, u1, u2].into_iter().enumerate() {
                let e = _mm512_or_si512(u, _mm512_slli_epi32::<16>(u));
                pj[k] = (e, _mm512_slli_epi32::<8>(e));
            }
        }
        let m4 = _mm512_set1_epi8(0x0f);
        let m30 = _mm512_set1_epi8(0x30);
        let b32 = _mm512_set1_epi8(32);
        let low = _mm512_set1_epi16(0xff);
        let ql0 = t16x8(&rows, 64 * h);
        let ql1 = t16x8(&rows, 64 * h + 32);
        let qh = t16x8(&rows, 128 + 32 * h);
        for k in 0..16 {
            let ql = if k < 8 { ql0[k] } else { ql1[k - 8] };
            let nib = if odd == 1 { _mm512_srli_epi16::<4>(ql) } else { ql };
            // bits b, b + 1 of the high bits to bits 4, 5
            let b = 2 * (2 * odd + (k >= 8) as usize);
            let hb = if b <= 4 {
                _mm512_sll_epi16(qh[k % 8], _mm_cvtsi32_si128(4 - b as i32))
            } else {
                _mm512_srl_epi16(qh[k % 8], _mm_cvtsi32_si128(b as i32 - 4))
            };
            let q = _mm512_or_si512(_mm512_and_si512(nib, m4), _mm512_and_si512(hb, m30));
            let qq = _mm512_sub_epi8(b32, q);
            let q2 = _mm512_add_epi8(qq, qq);
            let q4 = _mm512_add_epi8(q2, q2);
            for (dg, &(ue, uo)) in pats[k / 4].iter().enumerate() {
                let e = _mm512_maddubs_epi16(ue, qq);
                let o = _mm512_slli_epi16::<8>(_mm512_maddubs_epi16(uo, qq));
                let r = _mm512_sub_epi8(_mm512_ternarylogic_epi32::<0xe4>(e, o, low), q4);
                _mm512_store_si512(wb.add(dg * 4096 + c * 1024 + 64 * k) as *mut _, r);
            }
        }
    }
}

simd_fn! {
    /// Quarter `q` of the float steps for group `g`: tokens 4q..4q + 4.
    unsafe fn epilogue_q6k(cs: *const u8, g: usize, i: usize, tk: &Toks, d: &Dst, dq: __m512, q: usize) {
        finish(tk, g, i, d, 4 * q..4 * q + 4, |t| {
            let c0 = _mm512_load_si512(cs.add(64 * t) as *const _);
            let c1 = _mm512_load_si512(cs.add(1024 + 64 * t) as *const _);
            let c2 = _mm512_load_si512(cs.add(2048 + 64 * t) as *const _);
            let s = _mm512_add_epi32(_mm512_add_epi32(_mm512_slli_epi32::<6>(c2), _mm512_slli_epi32::<3>(c1)), c0);
            _mm512_mul_ps(_mm512_cvtepi32_ps(s), dq)
        });
    }
}

simd_fn! {
    unsafe fn gemm_q6k(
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
        if a1 <= a0 || r1 <= r0 {
            return;
        }
        let ng = (a1 - a0).div_ceil(16);
        let version = ACT_VERSION.with(|c| c.replace(0)) as usize;
        let tk = Toks { prep: prepare(act, stride, a0, a1, nb, version), nb, a0, a1 };
        let wbs = buf(&WB, 2 * W_SIZE);
        let cb = buf(&CB, 2 * 4096);
        let s = Sched::new(ng, nb, r0, r1);
        let accs = acc_buf(ng, &s);
        let stream = (a1 - a0) * ldo * 4 >= STREAM_BYTES;
        for slice in 0..5 {
            decode_q6k(w, rb, s.n0(0), s.nn(0), 0, wbs, slice);
        }
        let cfg = tile_cfg();
        asm!("ldtilecfg [{}]", in(reg) cfg.0.as_ptr(), options(nostack, readonly));
        let mut item = Some((0usize, 0usize));
        let mut cur = 0;
        while let Some((rg, i)) = item {
            let next = s.next((rg, i));
            let after = next.and_then(|b| s.next(b));
            let wb = wbs.add(cur * W_SIZE);
            let nwb = wbs.add((cur ^ 1) * W_SIZE);
            let (n0, nn) = (s.n0(rg), s.nn(rg));
            let acc = s.acc(accs, ng, rg);
            let d = Dst { acc, first: i == 0 };
            let dq = _mm512_load_ps(wb.add(W_DQ) as *const f32);
            let mut prev: Option<(usize, *const u8)> = None;
            for g in 0..ng {
                let cs = cb.add((g & 1) * 4096);
                let x = tk.blk(g, i);
                asm!("tilezero tmm4", "tilezero tmm5", "tilezero tmm6", options(nostack, nomem));
                for c in 0..4 {
                    asm!(
                        "tileloadd tmm3, [{x} + {s}*1]",
                        "tileloadd tmm0, [{b0} + {s}*1]",
                        "tileloadd tmm1, [{b1} + {s}*1]",
                        "tileloadd tmm2, [{b2} + {s}*1]",
                        "tdpbssd tmm4, tmm3, tmm0",
                        "tdpbssd tmm5, tmm3, tmm1",
                        "tdpbssd tmm6, tmm3, tmm2",
                        x = in(reg) x.add(1024 * c),
                        b0 = in(reg) wb.add(c * 1024), b1 = in(reg) wb.add(4096 + c * 1024),
                        b2 = in(reg) wb.add(8192 + c * 1024), s = in(reg) 64usize,
                        options(nostack, readonly)
                    );
                    if let Some((pg, pc)) = prev {
                        epilogue_q6k(pc, pg, i, &tk, &d, dq, c);
                    }
                }
                asm!(
                    "tilestored [{c} + {s}*1], tmm4",
                    "tilestored [{c} + {s}*1 + 1024], tmm5",
                    "tilestored [{c} + {s}*1 + 2048], tmm6",
                    c = in(reg) cs, s = in(reg) 64usize,
                    options(nostack)
                );
                if let Some((nrg, ni)) = next {
                    if g < 5 {
                        decode_q6k(w, rb, s.n0(nrg), s.nn(nrg), ni, nwb, g);
                    }
                }
                prefetch_block(w, rb, 210, &s, after, g * 16 / ng..(g + 1) * 16 / ng);
                prev = Some((g, cs));
            }
            if let Some((pg, pc)) = prev {
                for q in 0..4 {
                    epilogue_q6k(pc, pg, i, &tk, &d, dq, q);
                }
            }
            if let Some((nrg, ni)) = next {
                for slice in ng..5 {
                    decode_q6k(w, rb, s.n0(nrg), s.nn(nrg), ni, nwb, slice);
                }
            }
            if i + 1 == nb {
                write_out(acc, &tk, out, ldo, n0, nn, stream);
            }
            item = next;
            cur ^= 1;
        }
        _mm_sfence();
        asm!("tilerelease", options(nostack, nomem));
    }
}

macro_rules! entry {
    ($name:ident, $body:expr) => {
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
            $body(w, rb, nb, act, stride, a0, a1, out, ldo, r0, r1)
        }
    };
}
entry!(gemm_q4_k_amx, gemm_k45::<false>);
entry!(gemm_q5_k_amx, gemm_k45::<true>);
entry!(gemm_q6_k_amx, gemm_q6k);
