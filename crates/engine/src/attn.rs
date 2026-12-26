//! Attention over the KV cache.
//!
//! Each query walks its keys in chunks of `KB` positions with a running softmax (the
//! FlashAttention recurrence): per chunk, the scores of all KB positions come from `head
//! dim` multiply-adds of a broadcast query value against one row of the chunk's transposed
//! keys, then the running maximum, sum and output are rescaled and the chunk's values added.
//! Nothing of size `positions` is ever stored, and queries that share a KV head (the
//! heads of a GQA group, and the rows of one sequence in a prompt) share each chunk's
//! loads and conversions.
//!
//! Batch invariance: every number a query computes depends only on that query and its
//! keys. Chunk boundaries are fixed positions (multiples of KB), each score lane is its
//! own chain of multiply-adds over the head dimension, the softmax sums run over the
//! query's own positions in order, and the exp is the same function everywhere. So a
//! query gives bit-identical output alone (generation) or in a batch (a prompt, or a
//! verification step), whatever else shares its tasks.

use crate::config::Glu;
use crate::kv::{KeyChunk, KvCache, ValueRows};
use std::cell::RefCell;
use tubali_core::pool::SyncPtr;

/// Positions per chunk (one 512-bit vector of f32 scores).
pub const KB: usize = 16;

/// One query vector: a (row, head) pair of the batch.
#[derive(Clone, Copy, Debug)]
pub struct QVec {
    /// Offset of its `hd` query values in the query buffer.
    pub q: usize,
    /// Offset of its `hdv` outputs in the output buffer.
    pub out: usize,
    /// Its position: it sees keys `start(pos)..=pos`.
    pub pos: usize,
    /// Its query head (for per-head sinks).
    pub head: usize,
}

#[derive(Clone, Copy, Debug)]
pub struct AttnShape {
    pub hd: usize,
    pub hdv: usize,
    pub scale: f32,
    /// Sliding window: a query at `pos` sees only the last `window` positions (0: all).
    pub window: usize,
}

impl AttnShape {
    #[inline]
    pub fn start(&self, pos: usize) -> usize {
        if self.window > 0 {
            (pos + 1).saturating_sub(self.window)
        } else {
            0
        }
    }
}

#[derive(Default)]
struct Scratch {
    s: Vec<f32>,
    /// One chunk of keys as f32 (8-bit caches).
    k: Vec<f32>,
    v: Vec<f32>,
    m: Vec<f32>,
    l: Vec<f32>,
    o: Vec<f32>,
    offs: Vec<usize>,
}

impl Scratch {
    fn fit(&mut self, n: usize, hd: usize, hdv: usize) {
        let grow = |v: &mut Vec<f32>, len: usize| {
            if v.len() < len {
                v.resize(len, 0.0)
            }
        };
        grow(&mut self.s, n * KB);
        grow(&mut self.k, KB * hd);
        grow(&mut self.v, KB * hdv);
        grow(&mut self.m, n);
        grow(&mut self.l, n);
        grow(&mut self.o, n * hdv);
        self.offs.clear();
    }
}

thread_local! {
    static SCRATCH: RefCell<Scratch> = RefCell::new(Scratch::default());
}

/// Attend the query vectors `qv` (all of one sequence and one KV head `kvh`) over `kv`,
/// writing `hdv` outputs each into `out`. `sinks` holds an extra logit per query head
/// that joins each softmax's denominator (gpt-oss).
#[allow(clippy::too_many_arguments)]
pub fn attend(
    kv: &KvCache,
    layer: usize,
    kvh: usize,
    q: &[f32],
    out: SyncPtr<f32>,
    qv: &[QVec],
    sh: &AttnShape,
    sinks: Option<&[f32]>,
) {
    if qv.is_empty() {
        return;
    }
    SCRATCH.with(|st| {
        let st = &mut *st.borrow_mut();
        #[cfg(target_arch = "x86_64")]
        {
            if tubali_core::simd_x86_512() {
                // SAFETY: features checked; offsets are in range of q and out (callers).
                unsafe { attend_512(kv, layer, kvh, q, out, qv, sh, sinks, st) };
                return;
            }
            if tubali_core::simd_x86() {
                unsafe { attend_avx2(kv, layer, kvh, q, out, qv, sh, sinks, st) };
                return;
            }
        }
        #[cfg(target_arch = "aarch64")]
        {
            unsafe { attend_core::<arm::Neon>(kv, layer, kvh, q, out, qv, sh, sinks, st) };
            return;
        }
        #[allow(unreachable_code)]
        unsafe {
            attend_core::<Scalar>(kv, layer, kvh, q, out, qv, sh, sinks, st)
        };
    })
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx2,fma,f16c")]
#[allow(clippy::too_many_arguments)]
unsafe fn attend_512(
    kv: &KvCache,
    layer: usize,
    kvh: usize,
    q: &[f32],
    out: SyncPtr<f32>,
    qv: &[QVec],
    sh: &AttnShape,
    sinks: Option<&[f32]>,
    st: &mut Scratch,
) {
    attend_core::<x86::Avx512>(kv, layer, kvh, q, out, qv, sh, sinks, st)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
#[allow(clippy::too_many_arguments)]
unsafe fn attend_avx2(
    kv: &KvCache,
    layer: usize,
    kvh: usize,
    q: &[f32],
    out: SyncPtr<f32>,
    qv: &[QVec],
    sh: &AttnShape,
    sinks: Option<&[f32]>,
    st: &mut Scratch,
) {
    attend_core::<x86::Avx2>(kv, layer, kvh, q, out, qv, sh, sinks, st)
}

/// The vector operations attention needs, per instruction set. Every implementation
/// computes the same values lane by lane (fused multiply-adds in the same order).
trait Ops {
    /// `out[g*KB + j] = scale * sum_d q_g[d] * kt[d*KB + j]` for each query `g`.
    unsafe fn scores(kt: *const u16, hd: usize, q: *const f32, offs: &[usize], scale: f32, out: *mut f32);
    /// `p[j] = exp(s[j] - m)`.
    unsafe fn exp_shift(s: *const f32, m: f32, p: &mut [f32; KB]);
    /// `o = o * corr`, then `o += p[j] * v[j]` for `j` in `a..b`, in order.
    unsafe fn update(o: &mut [f32], corr: f32, p: &[f32; KB], v: &[f32], hdv: usize, a: usize, b: usize);
    /// [`Ops::update`] for four queries over the same keys `a..b` (the same operations per
    /// value; kernels may share the value loads).
    unsafe fn update4(o: [*mut f32; 4], corr: [f32; 4], p: &[[f32; KB]; 4], v: &[f32], hdv: usize, a: usize, b: usize) {
        for k in 0..4 {
            Self::update(std::slice::from_raw_parts_mut(o[k], hdv), corr[k], &p[k], v, hdv, a, b);
        }
    }
    unsafe fn f16_to_f32(src: &[u16], dst: &mut [f32]);
    /// `scores` with keys already in f32.
    unsafe fn scores_f32(kt: *const f32, hd: usize, q: *const f32, offs: &[usize], scale: f32, out: *mut f32);
    /// 8-bit keys `[d][KB]` with scales `[d / block][KB]` to f32.
    unsafe fn dq8_keys(src: &[i8], scales: &[f32], block: usize, dst: &mut [f32]) {
        for (i, x) in dst.iter_mut().enumerate() {
            let (d, j) = (i / KB, i % KB);
            *x = src[i] as f32 * scales[(d / block) * KB + j];
        }
    }
    /// 8-bit value rows `[pos][hdv]` with scales `[pos][hdv / block]` to f32.
    unsafe fn dq8_rows(src: &[i8], scales: &[f32], block: usize, _hdv: usize, dst: &mut [f32]) {
        for (i, x) in dst.iter_mut().enumerate() {
            *x = src[i] as f32 * scales[i / block];
        }
    }
}

/// `h[i] = g[i] / (1 + exp(-g[i])) * u[i]`: SiLU of the gate times the up projection.
/// Uses [`exp_s`] and its vector versions, so every CPU gets the same bits.
pub fn silu_mul(g: &[f32], u: &[f32], h: &mut [f32]) {
    let n = h.len().min(g.len()).min(u.len());
    #[cfg_attr(target_arch = "aarch64", allow(unused_assignments))]
    let mut i = 0;
    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: the kernel stays within n.
        i = unsafe { arm::glu_neon(Glu::Silu, g.as_ptr(), u.as_ptr(), h.as_mut_ptr(), n) };
    }
    #[cfg(target_arch = "x86_64")]
    {
        if tubali_core::simd_x86_512() {
            // SAFETY: features checked; the kernel stays within n.
            i = unsafe { x86::silu_mul_512(g.as_ptr(), u.as_ptr(), h.as_mut_ptr(), n) };
        } else if tubali_core::simd_x86() {
            i = unsafe { x86::silu_mul_avx2(g.as_ptr(), u.as_ptr(), h.as_mut_ptr(), n) };
        }
    }
    for j in i..n {
        h[j] = silu_s(g[j]) * u[j];
    }
}

/// [`silu_mul`] writing over the gate values.
pub fn silu_mul_inplace(g: &mut [f32], u: &[f32]) {
    let n = g.len().min(u.len());
    #[cfg_attr(target_arch = "aarch64", allow(unused_assignments))]
    let mut i = 0;
    #[cfg(target_arch = "aarch64")]
    {
        let p = g.as_mut_ptr();
        // SAFETY: each vector is read before it is overwritten.
        i = unsafe { arm::glu_neon(Glu::Silu, p, u.as_ptr(), p, n) };
    }
    #[cfg(target_arch = "x86_64")]
    {
        let p = g.as_mut_ptr();
        // SAFETY: features checked; each vector is read before it is overwritten.
        if tubali_core::simd_x86_512() {
            i = unsafe { x86::silu_mul_512(p, u.as_ptr(), p, n) };
        } else if tubali_core::simd_x86() {
            i = unsafe { x86::silu_mul_avx2(p, u.as_ptr(), p, n) };
        }
    }
    for j in i..n {
        g[j] = silu_s(g[j]) * u[j];
    }
}

/// `h = act(g) * u` for any gated activation ([`Glu`]); SiLU is [`silu_mul`]. Each value is
/// computed with the same operations on every CPU (vector or scalar).
pub fn glu_mul(kind: Glu, g: &[f32], u: &[f32], h: &mut [f32]) {
    let n = h.len().min(g.len()).min(u.len());
    glu_ptr(kind, g.as_ptr(), u.as_ptr(), h.as_mut_ptr(), n);
}

/// [`glu_mul`] writing over the gate values.
pub fn glu_mul_inplace(kind: Glu, g: &mut [f32], u: &[f32]) {
    let n = g.len().min(u.len());
    let p = g.as_mut_ptr();
    glu_ptr(kind, p, u.as_ptr(), p, n);
}

/// llama.cpp's GELU, for comparing against it (`TUBALI_GELU_F16=1`): the input rounded to
/// f16, looked up in a table of f16 results. Tubali normally computes GELU in f32.
fn gelu_f16_table() -> Option<&'static [f32]> {
    use std::sync::OnceLock;
    static T: OnceLock<Option<Vec<f32>>> = OnceLock::new();
    T.get_or_init(|| {
        std::env::var_os("TUBALI_GELU_F16")?;
        use tubali_core::f16::{f16_to_f32, f32_to_f16};
        Some(
            (0..=u16::MAX)
                .map(|h| {
                    let x = f16_to_f32(h);
                    let y = 0.5 * x * (1.0 + (0.797_884_6 * x * (1.0 + 0.044_715 * x * x)).tanh());
                    f16_to_f32(f32_to_f16(y))
                })
                .collect(),
        )
    })
    .as_deref()
}

fn glu_ptr(kind: Glu, g: *const f32, u: *const f32, h: *mut f32, n: usize) {
    if let (Glu::Gelu, Some(tab)) = (kind, gelu_f16_table()) {
        for j in 0..n {
            // SAFETY: j < n, the length of all three.
            unsafe {
                let x = *g.add(j);
                let y = if x <= -10.0 {
                    0.0
                } else if x >= 10.0 {
                    x
                } else {
                    tab[tubali_core::f16::f32_to_f16(x) as usize]
                };
                *h.add(j) = y * *u.add(j);
            }
        }
        return;
    }
    #[cfg_attr(target_arch = "aarch64", allow(unused_assignments))]
    let mut i = 0;
    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: NEON is always there on aarch64; each vector is read before it is written.
        i = unsafe { arm::glu_neon(kind, g, u, h, n) };
    }
    #[cfg(target_arch = "x86_64")]
    {
        // SAFETY: features checked; each vector is read before it is written.
        if tubali_core::simd_x86_512() {
            i = unsafe { x86::glu_512(kind, g, u, h, n) };
        } else if tubali_core::simd_x86() {
            i = unsafe { x86::glu_avx2(kind, g, u, h, n) };
        }
    }
    for j in i..n {
        // SAFETY: j < n, the length of all three.
        unsafe { *h.add(j) = glu_s(kind, *g.add(j), *u.add(j)) };
    }
}

/// GELU (tanh form) is `x * sigmoid(2 sqrt(2/pi) (x + 0.044715 x^3))`.
pub(crate) const GELU_K1: f32 = 1.595_769_2;
pub(crate) const GELU_K2: f32 = 0.071_354_82;

/// One value of a gated activation.
#[inline(always)]
pub fn glu_s(kind: Glu, g: f32, u: f32) -> f32 {
    match kind {
        Glu::Silu => silu_s(g) * u,
        Glu::Gelu => {
            let b = (g * g).mul_add(GELU_K2, GELU_K1);
            g / (1.0 + exp_s(-(g * b))) * u
        }
        Glu::SwigluOai { alpha, limit } => {
            let x = g.min(limit);
            let y = u.max(-limit).min(limit) + 1.0;
            x / (1.0 + exp_s(x * -alpha)) * y
        }
    }
}

/// SiLU of one value: `x / (1 + exp(-x))`.
#[inline(always)]
pub fn silu_s(x: f32) -> f32 {
    x / (1.0 + exp_s(-x))
}

/// `exp(x)`: Cephes' expf with fused multiply-adds; 0 below -87. Every vector version
/// below does exactly these operations lane by lane.
#[inline(always)]
pub fn exp_s(x: f32) -> f32 {
    if x < EXP_MIN {
        return 0.0;
    }
    let x = x.min(EXP_MAX);
    let fx = (x * LOG2E).round_ties_even();
    let r = (-fx).mul_add(C1, x);
    let r = (-fx).mul_add(C2, r);
    let z = r * r;
    let mut y = P[0];
    for &c in &P[1..] {
        y = y.mul_add(r, c);
    }
    let y = y.mul_add(z, r) + 1.0;
    y * f32::from_bits(((fx as i32 + 127) as u32) << 23)
}

const EXP_MIN: f32 = -87.0;
const EXP_MAX: f32 = 88.0;
const LOG2E: f32 = std::f32::consts::LOG2_E;
const C1: f32 = 0.693_359_4;
const C2: f32 = -2.121_944_4e-4;
const P: [f32; 6] = [1.987_569_1e-4, 1.398_199_9e-3, 8.333_452e-3, 4.166_579_6e-2, 1.666_666_5e-1, 5.000_000_1e-1];

#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn attend_core<S: Ops>(
    kv: &KvCache,
    layer: usize,
    kvh: usize,
    q: &[f32],
    out: SyncPtr<f32>,
    qv: &[QVec],
    sh: &AttnShape,
    sinks: Option<&[f32]>,
    st: &mut Scratch,
) {
    let n = qv.len();
    let (hd, hdv) = (sh.hd, sh.hdv);
    st.fit(n, hd, hdv);
    st.m[..n].fill(f32::NEG_INFINITY);
    st.l[..n].fill(0.0);
    st.o[..n * hdv].fill(0.0);
    st.offs.extend(qv.iter().map(|v| v.q));
    let max_pos = qv.iter().map(|v| v.pos).max().unwrap_or(0);
    let first = qv.iter().map(|v| sh.start(v.pos)).min().unwrap_or(0);
    let mut p4 = [[0f32; KB]; 4];
    // queries in position order: each chunk is needed by a run of them (those not before
    // it and whose window reaches it), so the others' scores are not computed
    let ordered = qv.windows(2).all(|w| w[0].pos <= w[1].pos);
    let (mut qa, mut qb) = (0, 0);
    for c in first / KB..=max_pos / KB {
        let c0 = c * KB;
        let cnt = (max_pos + 1 - c0).min(KB);
        let (ia, ib) = if ordered {
            while qa < n && qv[qa].pos < c0 {
                qa += 1;
            }
            while qb < n && sh.start(qv[qb].pos) < c0 + KB {
                qb += 1;
            }
            (qa, qb.max(qa))
        } else {
            (0, n)
        };
        if ia >= ib {
            continue;
        }
        match kv.values(layer, kvh, c0, c0 + cnt) {
            ValueRows::F16(vals) => S::f16_to_f32(vals, &mut st.v[..cnt * hdv]),
            ValueRows::Q8(vals, scales) => S::dq8_rows(vals, scales, kv.blocks(layer).1, hdv, &mut st.v[..cnt * hdv]),
        }
        let sp = st.s.as_mut_ptr().add(ia * KB);
        match kv.key_chunk(layer, kvh, c) {
            KeyChunk::F16(kt) => S::scores(kt.as_ptr(), hd, q.as_ptr(), &st.offs[ia..ib], sh.scale, sp),
            KeyChunk::Q8(kq, ks) => {
                S::dq8_keys(kq, ks, kv.blocks(layer).0, &mut st.k[..hd * KB]);
                S::scores_f32(st.k.as_ptr(), hd, q.as_ptr(), &st.offs[ia..ib], sh.scale, sp)
            }
        }
        let range = |v: &QVec| (sh.start(v.pos).max(c0), (v.pos + 1).min(c0 + KB));
        let mut i = ia;
        while i < ib {
            // four queries that see the same keys (the heads of one token) share the work
            let four = i + 4 <= ib && (1..4).all(|k| range(&qv[i + k]) == range(&qv[i]));
            let cnt = if four { 4 } else { 1 };
            let (lo, hi) = range(&qv[i]);
            if lo >= hi {
                i += cnt;
                continue;
            }
            let (a, b) = (lo - c0, hi - c0);
            let mut corrs = [0f32; 4];
            // each query's running max and sum in the defined order; the queries' chains
            // are interleaved so they run side by side
            let mut mc = [f32::NEG_INFINITY; 4];
            for j in a..b {
                for (k, m) in mc.iter_mut().enumerate().take(cnt) {
                    *m = m.max(st.s[(i + k) * KB + j]);
                }
            }
            let mut ls = [0f32; 4];
            for k in 0..cnt {
                let g = i + k;
                let m_old = st.m[g];
                let m_new = m_old.max(mc[k]);
                let corr = if m_old == f32::NEG_INFINITY { 0.0 } else { exp_s(m_old - m_new) };
                S::exp_shift(st.s.as_ptr().add(g * KB), m_new, &mut p4[k]);
                ls[k] = st.l[g] * corr;
                st.m[g] = m_new;
                corrs[k] = corr;
            }
            for j in a..b {
                for (k, l) in ls.iter_mut().enumerate().take(cnt) {
                    *l += p4[k][j];
                }
            }
            for (k, &l) in ls.iter().enumerate().take(cnt) {
                st.l[i + k] = l;
            }
            if four {
                let o = st.o.as_mut_ptr();
                let rows = [o.add(i * hdv), o.add((i + 1) * hdv), o.add((i + 2) * hdv), o.add((i + 3) * hdv)];
                S::update4(rows, corrs, &p4, &st.v, hdv, a, b);
            } else {
                S::update(&mut st.o[i * hdv..(i + 1) * hdv], corrs[0], &p4[0], &st.v, hdv, a, b);
            }
            i += cnt;
        }
    }
    for (i, v) in qv.iter().enumerate() {
        let o = &mut st.o[i * hdv..(i + 1) * hdv];
        let mut l = st.l[i];
        if let Some(sk) = sinks {
            let (m, s) = (st.m[i], sk[v.head]);
            let m2 = m.max(s);
            let c = exp_s(m - m2);
            l = l * c + exp_s(s - m2);
            o.iter_mut().for_each(|x| *x *= c);
        }
        let inv = 1.0 / l;
        let dst = out.add(v.out);
        for (d, &x) in o.iter().enumerate() {
            *dst.add(d) = x * inv;
        }
    }
}

struct Scalar;

impl Ops for Scalar {
    unsafe fn scores_f32(kt: *const f32, hd: usize, q: *const f32, offs: &[usize], scale: f32, out: *mut f32) {
        for (g, &off) in offs.iter().enumerate() {
            for j in 0..KB {
                let mut acc = 0f32;
                for d in 0..hd {
                    acc = (*q.add(off + d)).mul_add(*kt.add(d * KB + j), acc);
                }
                *out.add(g * KB + j) = acc * scale;
            }
        }
    }
    unsafe fn scores(kt: *const u16, hd: usize, q: *const f32, offs: &[usize], scale: f32, out: *mut f32) {
        for (g, &off) in offs.iter().enumerate() {
            for j in 0..KB {
                let mut acc = 0f32;
                for d in 0..hd {
                    let k = tubali_core::f16::f16_to_f32(*kt.add(d * KB + j));
                    acc = (*q.add(off + d)).mul_add(k, acc);
                }
                *out.add(g * KB + j) = acc * scale;
            }
        }
    }
    unsafe fn exp_shift(s: *const f32, m: f32, p: &mut [f32; KB]) {
        for (j, pj) in p.iter_mut().enumerate() {
            *pj = exp_s(*s.add(j) - m);
        }
    }
    unsafe fn update(o: &mut [f32], corr: f32, p: &[f32; KB], v: &[f32], hdv: usize, a: usize, b: usize) {
        for (d, x) in o.iter_mut().enumerate() {
            let mut acc = *x * corr;
            for j in a..b {
                acc = p[j].mul_add(v[j * hdv + d], acc);
            }
            *x = acc;
        }
    }
    unsafe fn f16_to_f32(src: &[u16], dst: &mut [f32]) {
        for (d, s) in dst.iter_mut().zip(src) {
            *d = tubali_core::f16::f16_to_f32(*s);
        }
    }
}

#[cfg(target_arch = "x86_64")]
mod x86 {
    use super::{Ops, C1, C2, EXP_MAX, EXP_MIN, GELU_K1, GELU_K2, KB, LOG2E, P};
    use crate::config::Glu;
    use std::arch::x86_64::*;

    pub struct Avx512;
    pub struct Avx2;

    #[inline(always)]
    unsafe fn exp512(x: __m512) -> __m512 {
        let small = _mm512_cmp_ps_mask::<_CMP_LT_OQ>(x, _mm512_set1_ps(EXP_MIN));
        let x = _mm512_min_ps(x, _mm512_set1_ps(EXP_MAX));
        let fx = _mm512_roundscale_ps::<{ _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC }>(_mm512_mul_ps(
            x,
            _mm512_set1_ps(LOG2E),
        ));
        let r = _mm512_fnmadd_ps(fx, _mm512_set1_ps(C1), x);
        let r = _mm512_fnmadd_ps(fx, _mm512_set1_ps(C2), r);
        let z = _mm512_mul_ps(r, r);
        let mut y = _mm512_set1_ps(P[0]);
        for &c in &P[1..] {
            y = _mm512_fmadd_ps(y, r, _mm512_set1_ps(c));
        }
        let y = _mm512_add_ps(_mm512_fmadd_ps(y, z, r), _mm512_set1_ps(1.0));
        let pow = _mm512_castsi512_ps(_mm512_slli_epi32::<23>(_mm512_add_epi32(
            _mm512_cvtps_epi32(fx),
            _mm512_set1_epi32(127),
        )));
        _mm512_maskz_mov_ps(!small, _mm512_mul_ps(y, pow))
    }

    #[inline(always)]
    unsafe fn exp256(x: __m256) -> __m256 {
        let small = _mm256_cmp_ps::<_CMP_LT_OQ>(x, _mm256_set1_ps(EXP_MIN));
        let x = _mm256_min_ps(x, _mm256_set1_ps(EXP_MAX));
        let fx = _mm256_round_ps::<{ _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC }>(_mm256_mul_ps(
            x,
            _mm256_set1_ps(LOG2E),
        ));
        let r = _mm256_fnmadd_ps(fx, _mm256_set1_ps(C1), x);
        let r = _mm256_fnmadd_ps(fx, _mm256_set1_ps(C2), r);
        let z = _mm256_mul_ps(r, r);
        let mut y = _mm256_set1_ps(P[0]);
        for &c in &P[1..] {
            y = _mm256_fmadd_ps(y, r, _mm256_set1_ps(c));
        }
        let y = _mm256_add_ps(_mm256_fmadd_ps(y, z, r), _mm256_set1_ps(1.0));
        let pow = _mm256_castsi256_ps(_mm256_slli_epi32::<23>(_mm256_add_epi32(
            _mm256_cvtps_epi32(fx),
            _mm256_set1_epi32(127),
        )));
        _mm256_andnot_ps(small, _mm256_mul_ps(y, pow))
    }

    /// SiLU(g) * u for the first multiple of 16 values; returns how many were done.
    #[target_feature(enable = "avx512f,avx2,fma")]
    pub unsafe fn silu_mul_512(g: *const f32, u: *const f32, h: *mut f32, n: usize) -> usize {
        let (one, sign) = (_mm512_set1_ps(1.0), _mm512_set1_ps(-0.0));
        let mut i = 0;
        while i + 16 <= n {
            let x = _mm512_loadu_ps(g.add(i));
            let e = exp512(_mm512_xor_ps(x, sign));
            let s = _mm512_div_ps(x, _mm512_add_ps(one, e));
            _mm512_storeu_ps(h.add(i), _mm512_mul_ps(s, _mm512_loadu_ps(u.add(i))));
            i += 16;
        }
        i
    }

    /// Any gated activation for the first multiple of 16 values; returns how many were done.
    #[target_feature(enable = "avx512f,avx2,fma")]
    pub unsafe fn glu_512(kind: Glu, g: *const f32, u: *const f32, h: *mut f32, n: usize) -> usize {
        let (one, sign) = (_mm512_set1_ps(1.0), _mm512_set1_ps(-0.0));
        let mut i = 0;
        while i + 16 <= n {
            let x = _mm512_loadu_ps(g.add(i));
            let y = _mm512_loadu_ps(u.add(i));
            let out = match kind {
                Glu::Silu => {
                    let e = exp512(_mm512_xor_ps(x, sign));
                    _mm512_mul_ps(_mm512_div_ps(x, _mm512_add_ps(one, e)), y)
                }
                Glu::Gelu => {
                    let b = _mm512_fmadd_ps(_mm512_mul_ps(x, x), _mm512_set1_ps(GELU_K2), _mm512_set1_ps(GELU_K1));
                    let e = exp512(_mm512_xor_ps(_mm512_mul_ps(x, b), sign));
                    _mm512_mul_ps(_mm512_div_ps(x, _mm512_add_ps(one, e)), y)
                }
                Glu::SwigluOai { alpha, limit } => {
                    let lim = _mm512_set1_ps(limit);
                    let xc = _mm512_min_ps(x, lim);
                    let yc = _mm512_add_ps(_mm512_min_ps(_mm512_max_ps(y, _mm512_set1_ps(-limit)), lim), one);
                    let e = exp512(_mm512_mul_ps(xc, _mm512_set1_ps(-alpha)));
                    _mm512_mul_ps(_mm512_div_ps(xc, _mm512_add_ps(one, e)), yc)
                }
            };
            _mm512_storeu_ps(h.add(i), out);
            i += 16;
        }
        i
    }

    /// Any gated activation for the first multiple of 8 values; returns how many were done.
    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn glu_avx2(kind: Glu, g: *const f32, u: *const f32, h: *mut f32, n: usize) -> usize {
        let (one, sign) = (_mm256_set1_ps(1.0), _mm256_set1_ps(-0.0));
        let mut i = 0;
        while i + 8 <= n {
            let x = _mm256_loadu_ps(g.add(i));
            let y = _mm256_loadu_ps(u.add(i));
            let out = match kind {
                Glu::Silu => {
                    let e = exp256(_mm256_xor_ps(x, sign));
                    _mm256_mul_ps(_mm256_div_ps(x, _mm256_add_ps(one, e)), y)
                }
                Glu::Gelu => {
                    let b = _mm256_fmadd_ps(_mm256_mul_ps(x, x), _mm256_set1_ps(GELU_K2), _mm256_set1_ps(GELU_K1));
                    let e = exp256(_mm256_xor_ps(_mm256_mul_ps(x, b), sign));
                    _mm256_mul_ps(_mm256_div_ps(x, _mm256_add_ps(one, e)), y)
                }
                Glu::SwigluOai { alpha, limit } => {
                    let lim = _mm256_set1_ps(limit);
                    let xc = _mm256_min_ps(x, lim);
                    let yc = _mm256_add_ps(_mm256_min_ps(_mm256_max_ps(y, _mm256_set1_ps(-limit)), lim), one);
                    let e = exp256(_mm256_mul_ps(xc, _mm256_set1_ps(-alpha)));
                    _mm256_mul_ps(_mm256_div_ps(xc, _mm256_add_ps(one, e)), yc)
                }
            };
            _mm256_storeu_ps(h.add(i), out);
            i += 8;
        }
        i
    }

    /// SiLU(g) * u for the first multiple of 8 values; returns how many were done.
    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn silu_mul_avx2(g: *const f32, u: *const f32, h: *mut f32, n: usize) -> usize {
        let (one, sign) = (_mm256_set1_ps(1.0), _mm256_set1_ps(-0.0));
        let mut i = 0;
        while i + 8 <= n {
            let x = _mm256_loadu_ps(g.add(i));
            let e = exp256(_mm256_xor_ps(x, sign));
            let s = _mm256_div_ps(x, _mm256_add_ps(one, e));
            _mm256_storeu_ps(h.add(i), _mm256_mul_ps(s, _mm256_loadu_ps(u.add(i))));
            i += 8;
        }
        i
    }

    #[inline(always)]
    unsafe fn scores512<const N: usize, const F32: bool>(
        kt: *const u8,
        hd: usize,
        q: *const f32,
        offs: &[usize],
        scale: f32,
        out: *mut f32,
    ) {
        let mut acc = [_mm512_setzero_ps(); N];
        let qs: [*const f32; N] = std::array::from_fn(|g| q.add(offs[g]));
        for d in 0..hd {
            let k = if F32 {
                _mm512_loadu_ps((kt as *const f32).add(d * KB))
            } else {
                _mm512_cvtph_ps(_mm256_loadu_si256((kt as *const u16).add(d * KB) as *const __m256i))
            };
            for g in 0..N {
                acc[g] = _mm512_fmadd_ps(_mm512_set1_ps(*qs[g].add(d)), k, acc[g]);
            }
        }
        let sc = _mm512_set1_ps(scale);
        for g in 0..N {
            _mm512_storeu_ps(out.add(g * KB), _mm512_mul_ps(acc[g], sc));
        }
    }

    #[inline(always)]
    unsafe fn scores256<const N: usize, const F32: bool>(
        kt: *const u8,
        hd: usize,
        q: *const f32,
        offs: &[usize],
        scale: f32,
        out: *mut f32,
    ) {
        let mut lo = [_mm256_setzero_ps(); N];
        let mut hi = [_mm256_setzero_ps(); N];
        let qs: [*const f32; N] = std::array::from_fn(|g| q.add(offs[g]));
        for d in 0..hd {
            let (k0, k1) = if F32 {
                let p = (kt as *const f32).add(d * KB);
                (_mm256_loadu_ps(p), _mm256_loadu_ps(p.add(8)))
            } else {
                let p = (kt as *const u16).add(d * KB);
                (
                    _mm256_cvtph_ps(_mm_loadu_si128(p as *const __m128i)),
                    _mm256_cvtph_ps(_mm_loadu_si128(p.add(8) as *const __m128i)),
                )
            };
            for g in 0..N {
                let qd = _mm256_set1_ps(*qs[g].add(d));
                lo[g] = _mm256_fmadd_ps(qd, k0, lo[g]);
                hi[g] = _mm256_fmadd_ps(qd, k1, hi[g]);
            }
        }
        let sc = _mm256_set1_ps(scale);
        for g in 0..N {
            _mm256_storeu_ps(out.add(g * KB), _mm256_mul_ps(lo[g], sc));
            _mm256_storeu_ps(out.add(g * KB + 8), _mm256_mul_ps(hi[g], sc));
        }
    }

    #[inline(always)]
    unsafe fn all512<const F32: bool>(
        kt: *const u8,
        hd: usize,
        q: *const f32,
        offs: &[usize],
        scale: f32,
        out: *mut f32,
    ) {
        let mut i = 0;
        while i + 8 <= offs.len() {
            scores512::<8, F32>(kt, hd, q, &offs[i..], scale, out.add(i * KB));
            i += 8;
        }
        if i + 4 <= offs.len() {
            scores512::<4, F32>(kt, hd, q, &offs[i..], scale, out.add(i * KB));
            i += 4;
        }
        if i + 2 <= offs.len() {
            scores512::<2, F32>(kt, hd, q, &offs[i..], scale, out.add(i * KB));
            i += 2;
        }
        if i < offs.len() {
            scores512::<1, F32>(kt, hd, q, &offs[i..], scale, out.add(i * KB));
        }
    }

    #[inline(always)]
    unsafe fn all256<const F32: bool>(
        kt: *const u8,
        hd: usize,
        q: *const f32,
        offs: &[usize],
        scale: f32,
        out: *mut f32,
    ) {
        let mut i = 0;
        while i + 4 <= offs.len() {
            scores256::<4, F32>(kt, hd, q, &offs[i..], scale, out.add(i * KB));
            i += 4;
        }
        if i + 2 <= offs.len() {
            scores256::<2, F32>(kt, hd, q, &offs[i..], scale, out.add(i * KB));
            i += 2;
        }
        if i < offs.len() {
            scores256::<1, F32>(kt, hd, q, &offs[i..], scale, out.add(i * KB));
        }
    }

    impl Ops for Avx512 {
        #[inline(always)]
        unsafe fn scores(kt: *const u16, hd: usize, q: *const f32, offs: &[usize], scale: f32, out: *mut f32) {
            all512::<false>(kt as *const u8, hd, q, offs, scale, out)
        }
        #[inline(always)]
        unsafe fn scores_f32(kt: *const f32, hd: usize, q: *const f32, offs: &[usize], scale: f32, out: *mut f32) {
            all512::<true>(kt as *const u8, hd, q, offs, scale, out)
        }
        #[inline(always)]
        unsafe fn dq8_keys(src: &[i8], scales: &[f32], block: usize, dst: &mut [f32]) {
            for d in 0..dst.len() / KB {
                let k = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128(
                    src.as_ptr().add(d * KB) as *const __m128i
                )));
                let s = _mm512_loadu_ps(scales.as_ptr().add((d / block) * KB));
                _mm512_storeu_ps(dst.as_mut_ptr().add(d * KB), _mm512_mul_ps(k, s));
            }
        }
        #[inline(always)]
        unsafe fn dq8_rows(src: &[i8], scales: &[f32], block: usize, _hdv: usize, dst: &mut [f32]) {
            let n = dst.len();
            if block % 16 != 0 {
                for i in 0..n {
                    dst[i] = src[i] as f32 * scales[i / block];
                }
                return;
            }
            let mut i = 0;
            while i < n {
                let v =
                    _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128(src.as_ptr().add(i) as *const __m128i)));
                _mm512_storeu_ps(dst.as_mut_ptr().add(i), _mm512_mul_ps(v, _mm512_set1_ps(scales[i / block])));
                i += 16;
            }
        }
        #[inline(always)]
        unsafe fn exp_shift(s: *const f32, m: f32, p: &mut [f32; KB]) {
            let x = _mm512_sub_ps(_mm512_loadu_ps(s), _mm512_set1_ps(m));
            _mm512_storeu_ps(p.as_mut_ptr(), exp512(x));
        }
        #[inline(always)]
        unsafe fn update(o: &mut [f32], corr: f32, p: &[f32; KB], v: &[f32], hdv: usize, a: usize, b: usize) {
            let c = _mm512_set1_ps(corr);
            let mut d = 0;
            while d + 16 <= hdv {
                let mut acc = _mm512_mul_ps(_mm512_loadu_ps(o.as_ptr().add(d)), c);
                for j in a..b {
                    acc = _mm512_fmadd_ps(_mm512_set1_ps(p[j]), _mm512_loadu_ps(v.as_ptr().add(j * hdv + d)), acc);
                }
                _mm512_storeu_ps(o.as_mut_ptr().add(d), acc);
                d += 16;
            }
            for d in d..hdv {
                let mut acc = o[d] * corr;
                for j in a..b {
                    acc = p[j].mul_add(v[j * hdv + d], acc);
                }
                o[d] = acc;
            }
        }
        #[inline(always)]
        unsafe fn update4(
            o: [*mut f32; 4],
            corr: [f32; 4],
            p: &[[f32; KB]; 4],
            v: &[f32],
            hdv: usize,
            a: usize,
            b: usize,
        ) {
            if hdv % 64 != 0 {
                for k in 0..4 {
                    Self::update(std::slice::from_raw_parts_mut(o[k], hdv), corr[k], &p[k], v, hdv, a, b);
                }
                return;
            }
            let c: [__m512; 4] =
                [_mm512_set1_ps(corr[0]), _mm512_set1_ps(corr[1]), _mm512_set1_ps(corr[2]), _mm512_set1_ps(corr[3])];
            let vp = v.as_ptr();
            let mut d = 0;
            while d < hdv {
                // 4 queries x 64 values: each value row's loads serve the four queries
                let mut acc = [[_mm512_setzero_ps(); 4]; 4];
                for q in 0..4 {
                    for k in 0..4 {
                        acc[q][k] = _mm512_mul_ps(_mm512_loadu_ps(o[q].add(d + 16 * k)), c[q]);
                    }
                }
                for j in a..b {
                    let row = vp.add(j * hdv + d);
                    let vs = [
                        _mm512_loadu_ps(row),
                        _mm512_loadu_ps(row.add(16)),
                        _mm512_loadu_ps(row.add(32)),
                        _mm512_loadu_ps(row.add(48)),
                    ];
                    for q in 0..4 {
                        let pj = _mm512_set1_ps(p[q][j]);
                        for k in 0..4 {
                            acc[q][k] = _mm512_fmadd_ps(pj, vs[k], acc[q][k]);
                        }
                    }
                }
                for q in 0..4 {
                    for k in 0..4 {
                        _mm512_storeu_ps(o[q].add(d + 16 * k), acc[q][k]);
                    }
                }
                d += 64;
            }
        }
        #[inline(always)]
        unsafe fn f16_to_f32(src: &[u16], dst: &mut [f32]) {
            let n = dst.len();
            let mut i = 0;
            while i + 16 <= n {
                let h = _mm256_loadu_si256(src.as_ptr().add(i) as *const __m256i);
                _mm512_storeu_ps(dst.as_mut_ptr().add(i), _mm512_cvtph_ps(h));
                i += 16;
            }
            for i in i..n {
                dst[i] = tubali_core::f16::f16_to_f32(src[i]);
            }
        }
    }

    impl Ops for Avx2 {
        #[inline(always)]
        unsafe fn scores(kt: *const u16, hd: usize, q: *const f32, offs: &[usize], scale: f32, out: *mut f32) {
            all256::<false>(kt as *const u8, hd, q, offs, scale, out)
        }
        #[inline(always)]
        unsafe fn scores_f32(kt: *const f32, hd: usize, q: *const f32, offs: &[usize], scale: f32, out: *mut f32) {
            all256::<true>(kt as *const u8, hd, q, offs, scale, out)
        }
        #[inline(always)]
        unsafe fn dq8_keys(src: &[i8], scales: &[f32], block: usize, dst: &mut [f32]) {
            for d in 0..dst.len() / KB {
                for h in 0..2 {
                    let p = src.as_ptr().add(d * KB + 8 * h) as *const i64;
                    let k = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_set_epi64x(0, std::ptr::read_unaligned(p))));
                    let s = _mm256_loadu_ps(scales.as_ptr().add((d / block) * KB + 8 * h));
                    _mm256_storeu_ps(dst.as_mut_ptr().add(d * KB + 8 * h), _mm256_mul_ps(k, s));
                }
            }
        }
        #[inline(always)]
        unsafe fn dq8_rows(src: &[i8], scales: &[f32], block: usize, _hdv: usize, dst: &mut [f32]) {
            let n = dst.len();
            if block % 8 != 0 {
                for i in 0..n {
                    dst[i] = src[i] as f32 * scales[i / block];
                }
                return;
            }
            let mut i = 0;
            while i < n {
                let p = src.as_ptr().add(i) as *const i64;
                let v = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_set_epi64x(0, std::ptr::read_unaligned(p))));
                _mm256_storeu_ps(dst.as_mut_ptr().add(i), _mm256_mul_ps(v, _mm256_set1_ps(scales[i / block])));
                i += 8;
            }
        }
        #[inline(always)]
        unsafe fn exp_shift(s: *const f32, m: f32, p: &mut [f32; KB]) {
            let mv = _mm256_set1_ps(m);
            for h in 0..2 {
                let x = _mm256_sub_ps(_mm256_loadu_ps(s.add(8 * h)), mv);
                _mm256_storeu_ps(p.as_mut_ptr().add(8 * h), exp256(x));
            }
        }
        #[inline(always)]
        unsafe fn update(o: &mut [f32], corr: f32, p: &[f32; KB], v: &[f32], hdv: usize, a: usize, b: usize) {
            let c = _mm256_set1_ps(corr);
            let mut d = 0;
            while d + 8 <= hdv {
                let mut acc = _mm256_mul_ps(_mm256_loadu_ps(o.as_ptr().add(d)), c);
                for j in a..b {
                    acc = _mm256_fmadd_ps(_mm256_set1_ps(p[j]), _mm256_loadu_ps(v.as_ptr().add(j * hdv + d)), acc);
                }
                _mm256_storeu_ps(o.as_mut_ptr().add(d), acc);
                d += 8;
            }
            for d in d..hdv {
                let mut acc = o[d] * corr;
                for j in a..b {
                    acc = p[j].mul_add(v[j * hdv + d], acc);
                }
                o[d] = acc;
            }
        }
        #[inline(always)]
        unsafe fn f16_to_f32(src: &[u16], dst: &mut [f32]) {
            let n = dst.len();
            let mut i = 0;
            while i + 8 <= n {
                let h = _mm_loadu_si128(src.as_ptr().add(i) as *const __m128i);
                _mm256_storeu_ps(dst.as_mut_ptr().add(i), _mm256_cvtph_ps(h));
                i += 8;
            }
            for i in i..n {
                dst[i] = tubali_core::f16::f16_to_f32(src[i]);
            }
        }
    }
}

#[cfg(target_arch = "aarch64")]
mod arm {
    //! NEON versions: every lane does the scalar code's operations in its order (fused
    //! multiply-adds included), so attention and activations give the scalar bits.
    use super::{Ops, C1, C2, EXP_MAX, EXP_MIN, GELU_K1, GELU_K2, KB, LOG2E, P};
    use crate::config::Glu;
    use std::arch::aarch64::*;

    pub struct Neon;

    #[inline(always)]
    unsafe fn exp4(x: float32x4_t) -> float32x4_t {
        let small = vcltq_f32(x, vdupq_n_f32(EXP_MIN));
        let x = vminq_f32(x, vdupq_n_f32(EXP_MAX));
        let fx = vrndnq_f32(vmulq_f32(x, vdupq_n_f32(LOG2E)));
        let r = vfmsq_f32(x, fx, vdupq_n_f32(C1));
        let r = vfmsq_f32(r, fx, vdupq_n_f32(C2));
        let z = vmulq_f32(r, r);
        let mut y = vdupq_n_f32(P[0]);
        for &c in &P[1..] {
            y = vfmaq_f32(vdupq_n_f32(c), y, r);
        }
        let y = vaddq_f32(vfmaq_f32(r, y, z), vdupq_n_f32(1.0));
        let pow = vreinterpretq_f32_s32(vshlq_n_s32::<23>(vaddq_s32(vcvtq_s32_f32(fx), vdupq_n_s32(127))));
        vbslq_f32(small, vdupq_n_f32(0.0), vmulq_f32(y, pow))
    }

    /// Any gated activation for the first multiple of 4 values; returns how many were done.
    pub unsafe fn glu_neon(kind: Glu, g: *const f32, u: *const f32, h: *mut f32, n: usize) -> usize {
        let one = vdupq_n_f32(1.0);
        let mut i = 0;
        while i + 4 <= n {
            let x = vld1q_f32(g.add(i));
            let y = vld1q_f32(u.add(i));
            let out = match kind {
                Glu::Silu => vmulq_f32(vdivq_f32(x, vaddq_f32(one, exp4(vnegq_f32(x)))), y),
                Glu::Gelu => {
                    let b = vfmaq_f32(vdupq_n_f32(GELU_K1), vmulq_f32(x, x), vdupq_n_f32(GELU_K2));
                    let e = exp4(vnegq_f32(vmulq_f32(x, b)));
                    vmulq_f32(vdivq_f32(x, vaddq_f32(one, e)), y)
                }
                Glu::SwigluOai { alpha, limit } => {
                    let xc = vminq_f32(x, vdupq_n_f32(limit));
                    let yc = vaddq_f32(vminq_f32(vmaxq_f32(y, vdupq_n_f32(-limit)), vdupq_n_f32(limit)), one);
                    let e = exp4(vmulq_f32(xc, vdupq_n_f32(-alpha)));
                    vmulq_f32(vdivq_f32(xc, vaddq_f32(one, e)), yc)
                }
            };
            vst1q_f32(h.add(i), out);
            i += 4;
        }
        i
    }

    #[inline(always)]
    unsafe fn keys4<const F32: bool>(kt: *const u8, d: usize, k: usize) -> float32x4_t {
        if F32 {
            vld1q_f32((kt as *const f32).add(d * KB + 4 * k))
        } else {
            tubali_core::quant::neon::f16x4_to_f32(vld1_u16((kt as *const u16).add(d * KB + 4 * k)))
        }
    }

    #[inline(always)]
    unsafe fn scores_n<const N: usize, const F32: bool>(
        kt: *const u8,
        hd: usize,
        q: *const f32,
        offs: &[usize],
        scale: f32,
        out: *mut f32,
    ) {
        let mut acc = [[vdupq_n_f32(0.0); 4]; N];
        let qs: [*const f32; N] = std::array::from_fn(|g| q.add(offs[g]));
        for d in 0..hd {
            let k = [keys4::<F32>(kt, d, 0), keys4::<F32>(kt, d, 1), keys4::<F32>(kt, d, 2), keys4::<F32>(kt, d, 3)];
            for g in 0..N {
                let qd = vdupq_n_f32(*qs[g].add(d));
                for (a, kk) in acc[g].iter_mut().zip(&k) {
                    *a = vfmaq_f32(*a, qd, *kk);
                }
            }
        }
        let sc = vdupq_n_f32(scale);
        for g in 0..N {
            for (j, a) in acc[g].iter().enumerate() {
                vst1q_f32(out.add(g * KB + 4 * j), vmulq_f32(*a, sc));
            }
        }
    }

    #[inline(always)]
    unsafe fn all<const F32: bool>(kt: *const u8, hd: usize, q: *const f32, offs: &[usize], scale: f32, out: *mut f32) {
        let mut i = 0;
        while i + 2 <= offs.len() {
            scores_n::<2, F32>(kt, hd, q, &offs[i..], scale, out.add(i * KB));
            i += 2;
        }
        if i < offs.len() {
            scores_n::<1, F32>(kt, hd, q, &offs[i..], scale, out.add(i * KB));
        }
    }

    impl Ops for Neon {
        #[inline(always)]
        unsafe fn scores(kt: *const u16, hd: usize, q: *const f32, offs: &[usize], scale: f32, out: *mut f32) {
            all::<false>(kt as *const u8, hd, q, offs, scale, out)
        }
        #[inline(always)]
        unsafe fn scores_f32(kt: *const f32, hd: usize, q: *const f32, offs: &[usize], scale: f32, out: *mut f32) {
            all::<true>(kt as *const u8, hd, q, offs, scale, out)
        }
        #[inline(always)]
        unsafe fn exp_shift(s: *const f32, m: f32, p: &mut [f32; KB]) {
            let mv = vdupq_n_f32(m);
            for k in 0..KB / 4 {
                vst1q_f32(p.as_mut_ptr().add(4 * k), exp4(vsubq_f32(vld1q_f32(s.add(4 * k)), mv)));
            }
        }
        #[inline(always)]
        unsafe fn update(o: &mut [f32], corr: f32, p: &[f32; KB], v: &[f32], hdv: usize, a: usize, b: usize) {
            let c = vdupq_n_f32(corr);
            let mut d = 0;
            while d + 4 <= hdv {
                let mut acc = vmulq_f32(vld1q_f32(o.as_ptr().add(d)), c);
                for j in a..b {
                    acc = vfmaq_f32(acc, vdupq_n_f32(p[j]), vld1q_f32(v.as_ptr().add(j * hdv + d)));
                }
                vst1q_f32(o.as_mut_ptr().add(d), acc);
                d += 4;
            }
            for d in d..hdv {
                let mut acc = o[d] * corr;
                for j in a..b {
                    acc = p[j].mul_add(v[j * hdv + d], acc);
                }
                o[d] = acc;
            }
        }
        #[inline(always)]
        unsafe fn f16_to_f32(src: &[u16], dst: &mut [f32]) {
            let n = dst.len();
            let mut i = 0;
            while i + 4 <= n {
                vst1q_f32(
                    dst.as_mut_ptr().add(i),
                    tubali_core::quant::neon::f16x4_to_f32(vld1_u16(src.as_ptr().add(i))),
                );
                i += 4;
            }
            for i in i..n {
                dst[i] = tubali_core::f16::f16_to_f32(src[i]);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::Config;
    use crate::kv::KvType;

    fn cfg(hd: usize, nkv: usize) -> Config {
        let mut c = Config::default();
        c.n_layer = 1;
        c.n_head_kv = nkv;
        c.head_dim = hd;
        c.head_dim_v = hd;
        c
    }

    struct Rng(u64);
    impl Rng {
        fn f(&mut self) -> f32 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            (self.0 >> 40) as f32 / (1u64 << 24) as f32 * 2.0 - 1.0
        }
    }

    #[test]
    fn silu_mul_is_the_same_everywhere() {
        let g: Vec<f32> =
            (0..1000).map(|i| (i as f32 - 500.0) * 0.21).chain([f32::NAN, 90.0, -90.0, 0.0, -0.0]).collect();
        let u: Vec<f32> = (0..g.len()).map(|i| 1.0 + i as f32 * 0.001).collect();
        let mut h = vec![0f32; g.len()];
        silu_mul(&g, &u, &mut h);
        for i in 0..g.len() {
            let e = silu_s(g[i]) * u[i];
            assert!(h[i].to_bits() == e.to_bits() || (h[i].is_nan() && e.is_nan()), "{} -> {} vs {}", g[i], h[i], e);
            let r = g[i] as f64 / (1.0 + (-(g[i] as f64)).exp()) * u[i] as f64;
            if r.is_finite() {
                assert!((h[i] as f64 - r).abs() <= 1e-6 * r.abs().max(1e-30), "{} -> {} vs {}", g[i], h[i], r);
            }
        }
    }

    #[test]
    fn gated_activations_are_the_same_everywhere() {
        use crate::config::Glu;
        let g: Vec<f32> = (0..1003).map(|i| (i as f32 - 500.0) * 0.037).collect();
        let u: Vec<f32> = (0..g.len()).map(|i| -9.0 + i as f32 * 0.018).collect();
        for kind in [Glu::Silu, Glu::Gelu, Glu::SwigluOai { alpha: 1.702, limit: 7.0 }] {
            let mut h = vec![0f32; g.len()];
            glu_mul(kind, &g, &u, &mut h);
            let mut h2 = g.clone();
            glu_mul_inplace(kind, &mut h2, &u);
            for i in 0..g.len() {
                let e = glu_s(kind, g[i], u[i]);
                assert_eq!(h[i].to_bits(), e.to_bits(), "{kind:?} {} -> {} vs {}", g[i], h[i], e);
                assert_eq!(h2[i].to_bits(), e.to_bits());
                let (x, y) = (g[i] as f64, u[i] as f64);
                let r = match kind {
                    Glu::Silu => x / (1.0 + (-x).exp()) * y,
                    Glu::Gelu => {
                        0.5 * x * (1.0 + ((2.0 / std::f64::consts::PI).sqrt() * (x + 0.044715 * x * x * x)).tanh()) * y
                    }
                    Glu::SwigluOai { .. } => {
                        let xc = x.min(7.0);
                        xc / (1.0 + (-1.702 * xc).exp()) * (y.clamp(-7.0, 7.0) + 1.0)
                    }
                };
                assert!((h[i] as f64 - r).abs() <= 2e-6 * r.abs().max(1e-6), "{kind:?} {} -> {} vs {}", g[i], h[i], r);
            }
        }
    }

    #[test]
    fn exp_is_accurate() {
        let mut worst = 0f64;
        let mut x = -87.0f32;
        while x < 20.0 {
            let e = exp_s(x) as f64;
            let r = (x as f64).exp();
            worst = worst.max(((e - r) / r).abs());
            x += 0.0137;
        }
        assert!(worst < 3e-7, "worst relative error {worst}");
        assert_eq!(exp_s(-100.0), 0.0);
        assert_eq!(exp_s(0.0), 1.0);
    }

    /// Fill a cache with random keys and values; return them as stored (as f32).
    fn filled(c: &Config, n: usize, rng: &mut Rng, kind: KvType) -> (KvCache, Vec<Vec<f32>>, Vec<Vec<f32>>) {
        let mut kv = KvCache::new(c, n, kind, n);
        for p in 0..n {
            let k: Vec<f32> = (0..c.n_head_kv * c.head_dim).map(|_| rng.f() * 2.0).collect();
            let v: Vec<f32> = (0..c.n_head_kv * c.head_dim_v).map(|_| rng.f()).collect();
            kv.store(0, p, &k, &v);
        }
        let all = |f: &dyn Fn(usize, usize) -> Vec<f32>| -> Vec<Vec<f32>> {
            (0..n).map(|p| (0..c.n_head_kv).flat_map(|h| f(h, p)).collect()).collect()
        };
        let ks = all(&|h, p| kv.key(0, h, p));
        let vs = all(&|h, p| kv.value(0, h, p));
        (kv, ks, vs)
    }

    #[test]
    fn eight_bit_cache_is_close_to_the_input() {
        let mut rng = Rng(9);
        for hd in [64usize, 80] {
            let c = cfg(hd, 2);
            let mut kv = KvCache::new(&c, 20, KvType::Q8, 20);
            let k: Vec<f32> = (0..2 * hd).map(|_| rng.f() * 3.0).collect();
            let v: Vec<f32> = (0..2 * hd).map(|_| rng.f()).collect();
            kv.store(0, 17, &k, &v);
            for h in 0..2 {
                let (kk, vv) = (kv.key(0, h, 17), kv.value(0, h, 17));
                for d in 0..hd {
                    assert!((kk[d] - k[h * hd + d]).abs() <= 3.0 / 127.0, "key {d}");
                    assert!((vv[d] - v[h * hd + d]).abs() <= 1.0 / 127.0, "value {d}");
                }
            }
        }
    }

    #[test]
    fn matches_reference_and_is_batch_invariant() {
        let mut rng = Rng(5);
        for (kind, &(hd, window, sink)) in [KvType::F16, KvType::Q8].into_iter().flat_map(|k| {
            [(64usize, 0usize, None), (80, 0, Some(0.7f32)), (128, 37, None), (64, 16, Some(-2.0))]
                .iter()
                .map(move |x| (k, x))
        }) {
            let c = cfg(hd, 2);
            let n = 70;
            let (kv, ks, vs) = filled(&c, n, &mut rng, kind);
            let sh = AttnShape { hd, hdv: hd, scale: 1.0 / (hd as f32).sqrt(), window };
            let sinks = [sink.unwrap_or(0.0); 4];
            let sinks = sink.map(|_| &sinks[..]);
            // 12 rows at positions 0..70, two heads each on KV head 1
            let positions: Vec<usize> = (0..12).map(|i| (i * 13 + 3) % n).collect();
            let q: Vec<f32> = (0..positions.len() * 2 * hd).map(|_| rng.f()).collect();
            let qv: Vec<QVec> = (0..positions.len() * 2)
                .map(|i| QVec { q: i * hd, out: i * hd, pos: positions[i / 2], head: i % 2 })
                .collect();
            let mut out = vec![0f32; qv.len() * hd];
            attend(&kv, 0, 1, &q, SyncPtr::new(out.as_mut_ptr()), &qv, &sh, sinks);
            for (i, v) in qv.iter().enumerate() {
                // reference in f64
                let qs = &q[v.q..v.q + hd];
                let lo = sh.start(v.pos);
                let sc: Vec<f64> = (lo..=v.pos)
                    .map(|p| {
                        let k = &ks[p][hd..2 * hd];
                        qs.iter().zip(k).map(|(a, b)| *a as f64 * *b as f64).sum::<f64>() * sh.scale as f64
                    })
                    .collect();
                let mut mx = sc.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
                if let Some(s) = sink {
                    mx = mx.max(s as f64);
                }
                let e: Vec<f64> = sc.iter().map(|s| (s - mx).exp()).collect();
                let mut sum: f64 = e.iter().sum();
                if let Some(s) = sink {
                    sum += (s as f64 - mx).exp();
                }
                for d in 0..hd {
                    let r: f64 = e.iter().enumerate().map(|(j, w)| w * vs[lo + j][hd + d] as f64).sum::<f64>() / sum;
                    let got = out[v.out + d] as f64;
                    assert!(
                        (got - r).abs() < 2e-5,
                        "{kind:?} hd {hd} window {window} pos {} d {d}: {got} vs {r}",
                        v.pos
                    );
                }
                // the same query alone gives the same bits
                let mut one = vec![0f32; hd];
                let solo = [QVec { q: v.q, out: 0, pos: v.pos, head: v.head }];
                attend(&kv, 0, 1, &q, SyncPtr::new(one.as_mut_ptr()), &solo, &sh, sinks);
                for d in 0..hd {
                    assert_eq!(one[d].to_bits(), out[v.out + d].to_bits(), "batch invariance, query {i} d {d}");
                }
            }
        }
    }
}
