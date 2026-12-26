//! Per-sequence key/value cache, as f16 or as 8-bit integers with scales.
//!
//! Keys: `[layer][kv head][chunk of KB positions][head dim][KB]`. Within a chunk the keys
//! are transposed, so one vector load holds dimension `d` of KB consecutive positions and
//! attention scores KB positions per multiply-add (see `attn`).
//! Values: `[layer][kv head][position][head dim]`, one row per position.
//!
//! The 8-bit cache (`KvType::Q8`) keeps each run of 32 values of a key or value (the
//! whole head when its size is not a multiple of 32) as signed bytes and one f32 scale,
//! like ggml's Q8_0: a little over half the memory of f16, so twice the tokens fit.

use crate::attn::KB;
use crate::config::Config;

/// How keys and values are stored.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, serde::Serialize)]
pub enum KvType {
    #[default]
    F16,
    /// Signed bytes, one scale per 32 values.
    Q8,
}

impl std::str::FromStr for KvType {
    type Err = String;
    fn from_str(s: &str) -> Result<KvType, String> {
        match s.to_ascii_lowercase().as_str() {
            "f16" => Ok(KvType::F16),
            "q8" | "q8_0" | "int8" => Ok(KvType::Q8),
            o => Err(format!("KV type {o} is not f16 or q8")),
        }
    }
}

/// Values per scale in the 8-bit cache, for vectors of `n` values.
pub fn q8_block(n: usize) -> usize {
    if n % 32 == 0 {
        32
    } else {
        n
    }
}

/// One chunk of keys as stored.
pub enum KeyChunk<'a> {
    /// `[head dim][KB]` f16.
    F16(&'a [u16]),
    /// `[head dim][KB]` bytes, and `[head dim / block][KB]` scales.
    Q8(&'a [i8], &'a [f32]),
}

/// Rows of values as stored.
pub enum ValueRows<'a> {
    /// `[position][head dim]` f16.
    F16(&'a [u16]),
    /// `[position][head dim]` bytes, and `[position][head dim / block]` scales.
    Q8(&'a [i8], &'a [f32]),
}

/// How many positions each layer keeps. Full-attention layers keep every position; a
/// sliding-window layer keeps a ring of the last `window + step` positions or so, where
/// `step` is the most tokens one forward call adds (all of a call's keys are stored
/// before any of its queries attend, so the ring must hold the oldest query's window
/// and the newest key at once).
#[derive(Clone, Debug)]
struct Shape {
    /// Key chunks kept per layer.
    chunks: Vec<usize>,
    /// Value rows kept per layer.
    rows: Vec<usize>,
    /// The layer's window (0: full).
    window: Vec<usize>,
}

impl Shape {
    fn new(cfg: &Config, max_tokens: usize, step: usize) -> Shape {
        let all = max_tokens.div_ceil(KB);
        let mut chunks = Vec::with_capacity(cfg.n_layer);
        let mut rows = Vec::with_capacity(cfg.n_layer);
        let mut window = Vec::with_capacity(cfg.n_layer);
        for l in 0..cfg.n_layer {
            let w = cfg.window(l);
            let ring = if w > 0 { (w + step.max(1) + KB - 2) / KB + 2 } else { usize::MAX };
            if cfg.is_recurrent(l) {
                // a Gated DeltaNet layer keeps a recurrent state instead (see `Sequence`)
                chunks.push(0);
                rows.push(0);
                window.push(0);
            } else if ring < all {
                chunks.push(ring);
                rows.push(ring * KB);
                window.push(w);
            } else {
                chunks.push(all);
                rows.push(max_tokens);
                window.push(0);
            }
        }
        Shape { chunks, rows, window }
    }

    /// Key and value elements (per KV head and dimension: chunk positions and rows).
    fn positions(&self) -> (usize, usize) {
        (self.chunks.iter().map(|c| c * KB).sum(), self.rows.iter().sum())
    }
}

pub struct KvCache {
    pub max_tokens: usize,
    pub kind: KvType,
    /// Most tokens one forward call may add (sliding-window rings are sized for it).
    pub max_step: usize,
    n_layer: usize,
    n_kv: usize,
    hd_k: usize,
    hd_v: usize,
    shape: Shape,
    /// Per layer, where its keys and values start.
    k_base: Vec<usize>,
    v_base: Vec<usize>,
    /// One past the highest position written (ring slots below it may be reused).
    written: usize,
    k: Vec<u16>,
    v: Vec<u16>,
    k8: Vec<i8>,
    v8: Vec<i8>,
    ks: Vec<f32>,
    vs: Vec<f32>,
}

impl KvCache {
    /// A cache for up to `max_tokens` positions, filled at most `step` tokens per call.
    pub fn new(cfg: &Config, max_tokens: usize, kind: KvType, step: usize) -> KvCache {
        let shape = Shape::new(cfg, max_tokens, step);
        let (mut k_base, mut v_base) = (Vec::with_capacity(cfg.n_layer), Vec::with_capacity(cfg.n_layer));
        let (mut ko, mut vo) = (0, 0);
        for l in 0..cfg.n_layer {
            k_base.push(ko);
            v_base.push(vo);
            ko += cfg.n_head_kv * shape.chunks[l] * KB * cfg.head_dim;
            vo += cfg.n_head_kv * shape.rows[l] * cfg.head_dim_v;
        }
        let (nk, nv) = (ko, vo);
        // vec![0; n] asks the allocator for zeroed pages, which the OS only backs once written.
        let (k, v, k8, v8, ks, vs) = match kind {
            KvType::F16 => (vec![0u16; nk], vec![0u16; nv], Vec::new(), Vec::new(), Vec::new(), Vec::new()),
            KvType::Q8 => (
                Vec::new(),
                Vec::new(),
                vec![0i8; nk],
                vec![0i8; nv],
                vec![0f32; nk / q8_block(cfg.head_dim)],
                vec![0f32; nv / q8_block(cfg.head_dim_v)],
            ),
        };
        KvCache {
            max_tokens,
            kind,
            max_step: step.max(1),
            n_layer: cfg.n_layer,
            n_kv: cfg.n_head_kv,
            hd_k: cfg.head_dim,
            hd_v: cfg.head_dim_v,
            shape,
            k_base,
            v_base,
            written: 0,
            k,
            v,
            k8,
            v8,
            ks,
            vs,
        }
    }

    fn bytes_of(cfg: &Config, key_pos: usize, val_pos: usize, kind: KvType) -> u64 {
        let keys = cfg.n_head_kv * key_pos * cfg.head_dim;
        let vals = cfg.n_head_kv * val_pos * cfg.head_dim_v;
        match kind {
            KvType::F16 => ((keys + vals) * 2) as u64,
            KvType::Q8 => (keys + vals + 4 * (keys / q8_block(cfg.head_dim) + vals / q8_block(cfg.head_dim_v))) as u64,
        }
    }

    /// Bytes a cache for `max_tokens` positions takes (filled `step` tokens at a time).
    pub fn bytes_for(cfg: &Config, max_tokens: usize, kind: KvType, step: usize) -> u64 {
        let (k, v) = Shape::new(cfg, max_tokens, step).positions();
        Self::bytes_of(cfg, k, v, kind)
    }

    /// Bytes for any set of at most `max_seqs` sequences (0: any number) holding `tokens`
    /// positions between them: every position in full-attention layers, and at most a
    /// ring per sequence in sliding-window layers.
    pub fn pool_bytes(cfg: &Config, tokens: usize, kind: KvType, step: usize, max_seqs: usize) -> u64 {
        let one = Shape::new(cfg, tokens, step);
        let (mut k, mut v) = (0, 0);
        for l in 0..cfg.n_layer {
            if cfg.is_recurrent(l) {
                continue;
            }
            let (kp, vp) = if one.window[l] > 0 && max_seqs > 0 {
                ((max_seqs * one.chunks[l] * KB).min(tokens.div_ceil(KB) * KB), (max_seqs * one.rows[l]).min(tokens))
            } else {
                (tokens.div_ceil(KB) * KB, tokens)
            };
            k += kp;
            v += vp;
        }
        Self::bytes_of(cfg, k, v, kind)
    }

    pub fn bytes(&self) -> u64 {
        (self.k.len() * 2 + self.v.len() * 2 + self.k8.len() + self.v8.len() + 4 * (self.ks.len() + self.vs.len()))
            as u64
    }

    /// Values per scale for keys and for values (8-bit cache).
    pub fn blocks(&self) -> (usize, usize) {
        (q8_block(self.hd_k), q8_block(self.hd_v))
    }

    #[inline]
    fn k_chunk_off(&self, layer: usize, h: usize, chunk: usize) -> usize {
        let n = self.shape.chunks[layer];
        self.k_base[layer] + (h * n + chunk % n) * KB * self.hd_k
    }
    #[inline]
    fn v_off(&self, layer: usize, h: usize, pos: usize) -> usize {
        let n = self.shape.rows[layer];
        self.v_base[layer] + (h * n + pos % n) * self.hd_v
    }

    /// Store the keys and values of one token (all KV heads, f32 input).
    pub fn store(&mut self, layer: usize, pos: usize, k: &[f32], v: &[f32]) {
        assert!(pos < self.max_tokens);
        self.written = self.written.max(pos + 1);
        let (c, lane) = (pos / KB, pos % KB);
        match self.kind {
            KvType::F16 => {
                let mut kh = vec![0u16; self.hd_k];
                for h in 0..self.n_kv {
                    tubali_core::f16::f32_slice_to_f16(&k[h * self.hd_k..(h + 1) * self.hd_k], &mut kh);
                    let base = self.k_chunk_off(layer, h, c) + lane;
                    for (d, &x) in kh.iter().enumerate() {
                        self.k[base + d * KB] = x;
                    }
                    let vo = self.v_off(layer, h, pos);
                    tubali_core::f16::f32_slice_to_f16(
                        &v[h * self.hd_v..(h + 1) * self.hd_v],
                        &mut self.v[vo..vo + self.hd_v],
                    );
                }
            }
            KvType::Q8 => {
                let (bk, bv) = self.blocks();
                let mut q = vec![0i8; bk];
                for h in 0..self.n_kv {
                    let base = self.k_chunk_off(layer, h, c);
                    let src = &k[h * self.hd_k..(h + 1) * self.hd_k];
                    for (b, x) in src.chunks(bk).enumerate() {
                        let s = quantize(x, &mut q);
                        self.ks[base / bk + b * KB + lane] = s;
                        for (i, &qi) in q.iter().enumerate() {
                            self.k8[base + (b * bk + i) * KB + lane] = qi;
                        }
                    }
                    let vo = self.v_off(layer, h, pos);
                    let src = &v[h * self.hd_v..(h + 1) * self.hd_v];
                    for (b, x) in src.chunks(bv).enumerate() {
                        self.vs[vo / bv + b] = quantize(x, &mut self.v8[vo + b * bv..vo + (b + 1) * bv]);
                    }
                }
            }
        }
    }

    /// Keys of head `h` for positions `chunk*KB .. chunk*KB+KB`.
    pub fn key_chunk(&self, layer: usize, h: usize, chunk: usize) -> KeyChunk<'_> {
        let o = self.k_chunk_off(layer, h, chunk);
        let n = KB * self.hd_k;
        match self.kind {
            KvType::F16 => KeyChunk::F16(&self.k[o..o + n]),
            KvType::Q8 => {
                let b = q8_block(self.hd_k);
                KeyChunk::Q8(&self.k8[o..o + n], &self.ks[o / b..(o + n) / b])
            }
        }
    }

    /// Values of head `h` for positions `a..b`, one row each. A ring keeps whole chunks
    /// together, so `a..b` must not cross a chunk boundary when the layer has a window.
    pub fn values(&self, layer: usize, h: usize, a: usize, b: usize) -> ValueRows<'_> {
        debug_assert!(self.shape.window[layer] == 0 || b <= a / KB * KB + KB);
        let o = self.v_off(layer, h, a);
        let e = o + (b - a) * self.hd_v;
        match self.kind {
            KvType::F16 => ValueRows::F16(&self.v[o..e]),
            KvType::Q8 => {
                let bl = q8_block(self.hd_v);
                ValueRows::Q8(&self.v8[o..e], &self.vs[o / bl..e / bl])
            }
        }
    }

    /// Key of position `pos` as f32 (for tests and debugging).
    pub fn key(&self, layer: usize, h: usize, pos: usize) -> Vec<f32> {
        let base = self.k_chunk_off(layer, h, pos / KB) + pos % KB;
        match self.kind {
            KvType::F16 => (0..self.hd_k).map(|d| tubali_core::f16::f16_to_f32(self.k[base + d * KB])).collect(),
            KvType::Q8 => {
                let b = q8_block(self.hd_k);
                let sbase = self.k_chunk_off(layer, h, pos / KB) / b + pos % KB;
                (0..self.hd_k).map(|d| self.k8[base + d * KB] as f32 * self.ks[sbase + (d / b) * KB]).collect()
            }
        }
    }

    /// Value of position `pos` as f32 (for tests and debugging).
    pub fn value(&self, layer: usize, h: usize, pos: usize) -> Vec<f32> {
        let o = self.v_off(layer, h, pos);
        match self.kind {
            KvType::F16 => self.v[o..o + self.hd_v].iter().map(|&x| tubali_core::f16::f16_to_f32(x)).collect(),
            KvType::Q8 => {
                let b = q8_block(self.hd_v);
                (0..self.hd_v).map(|d| self.v8[o + d] as f32 * self.vs[o / b + d / b]).collect()
            }
        }
    }

    /// The chunks of layer `l` a sequence continuing after position `n` still reads.
    fn needed_chunks(&self, l: usize, n: usize) -> std::ops::Range<usize> {
        if self.shape.chunks[l] == 0 {
            return 0..0; // no KV (a recurrent layer)
        }
        let w = self.shape.window[l];
        let lo = if w > 0 { n.saturating_sub(w) / KB } else { 0 };
        lo..n.div_ceil(KB)
    }

    /// Whether this cache still holds what a sequence continuing after its first `n`
    /// positions needs: a sliding-window layer's ring may have moved past them.
    pub fn can_copy_prefix(&self, n: usize) -> bool {
        if n > self.written {
            return false;
        }
        let newest = self.written.saturating_sub(1) / KB;
        (0..self.n_layer).all(|l| {
            let need = self.needed_chunks(l, n);
            need.is_empty() || need.start + self.shape.chunks[l] > newest
        })
    }

    /// Copy what positions `0..n` left in every layer from `src`, which must have the
    /// same model shape and still hold them ([`KvCache::can_copy_prefix`]).
    pub fn copy_prefix(&mut self, src: &KvCache, n: usize) {
        assert!(self.n_kv == src.n_kv && self.hd_k == src.hd_k && self.hd_v == src.hd_v);
        assert!(n <= self.max_tokens && n <= src.max_tokens);
        assert!(self.n_layer == src.n_layer && self.kind == src.kind);
        assert!(src.can_copy_prefix(n), "copy_prefix: the source no longer holds {n} positions");
        let (bk, bv) = self.blocks();
        let klen = KB * self.hd_k;
        for l in 0..self.n_layer {
            let need = src.needed_chunks(l, n);
            assert!(need.len() <= self.shape.chunks[l], "copy_prefix: the window does not fit");
            for h in 0..self.n_kv {
                for c in need.clone() {
                    // whole chunks of keys (lanes past n hold stale data, which attention never reads)
                    let (a, b) = (self.k_chunk_off(l, h, c), src.k_chunk_off(l, h, c));
                    let (p0, p1) = (c * KB, ((c + 1) * KB).min(n));
                    let (va, vb) = (self.v_off(l, h, p0), src.v_off(l, h, p0));
                    let vlen = (p1 - p0) * self.hd_v;
                    match self.kind {
                        KvType::F16 => {
                            self.k[a..a + klen].copy_from_slice(&src.k[b..b + klen]);
                            self.v[va..va + vlen].copy_from_slice(&src.v[vb..vb + vlen]);
                        }
                        KvType::Q8 => {
                            self.k8[a..a + klen].copy_from_slice(&src.k8[b..b + klen]);
                            self.ks[a / bk..(a + klen) / bk].copy_from_slice(&src.ks[b / bk..(b + klen) / bk]);
                            self.v8[va..va + vlen].copy_from_slice(&src.v8[vb..vb + vlen]);
                            self.vs[va / bv..(va + vlen) / bv].copy_from_slice(&src.vs[vb / bv..(vb + vlen) / bv]);
                        }
                    }
                }
            }
        }
        self.written = n;
    }
}

/// Quantize `x` to signed bytes with one scale (the largest magnitude maps to 127).
fn quantize(x: &[f32], q: &mut [i8]) -> f32 {
    let amax = x.iter().fold(0f32, |m, v| m.max(v.abs()));
    let d = amax / 127.0;
    let id = if d > 0.0 { 1.0 / d } else { 0.0 };
    for (qi, &v) in q.iter_mut().zip(x) {
        *qi = (v * id).round().clamp(-127.0, 127.0) as i8;
    }
    d
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cfg() -> Config {
        Config {
            n_layer: 2,
            n_head_kv: 2,
            head_dim: 32,
            head_dim_v: 32,
            n_swa: 20,
            swa: vec![true, false],
            ..Config::default()
        }
    }

    fn row(pos: usize, layer: usize, n: usize) -> Vec<f32> {
        (0..n).map(|i| ((pos * 7 + layer * 13 + i) % 97) as f32 * 0.25 - 12.0).collect()
    }

    #[test]
    fn sliding_window_layers_keep_a_ring() {
        let c = cfg();
        for kind in [KvType::F16, KvType::Q8] {
            let full = KvCache::bytes_for(&Config { swa: vec![false, false], ..cfg() }, 1000, kind, 8);
            let ring = KvCache::bytes_for(&c, 1000, kind, 8);
            assert!(ring < full * 6 / 10, "{ring} vs {full}");
            // one sequence or a pool of them: never less than one sequence needs
            assert_eq!(KvCache::pool_bytes(&c, 1000, kind, 8, 1), ring);
            assert!(KvCache::pool_bytes(&c, 1000, kind, 8, 0) == full);

            let mut kv = KvCache::new(&c, 1000, kind, 8);
            for pos in 0..300 {
                for l in 0..2 {
                    kv.store(l, pos, &row(pos, l, 64), &row(pos + 1, l, 64));
                }
            }
            // recent positions read back in both layers; the window layer forgot old ones
            let tol = if kind == KvType::F16 { 1e-2 } else { 0.1 };
            for pos in 280..300 {
                for l in 0..2 {
                    let k = kv.key(l, 1, pos);
                    for (a, b) in k.iter().zip(&row(pos, l, 64)[32..]) {
                        assert!((a - b).abs() < tol, "layer {l} pos {pos}: {a} vs {b}");
                    }
                }
            }
            assert!(kv.can_copy_prefix(300));
            assert!(kv.can_copy_prefix(290));
            assert!(!kv.can_copy_prefix(100), "the ring moved past position 100");
            assert!(!kv.can_copy_prefix(301));

            // copied into a sequence of another size: the window and every full-layer
            // position come along
            let mut dst = KvCache::new(&c, 400, kind, 8);
            dst.copy_prefix(&kv, 300);
            for pos in (300 - 20)..300 {
                assert_eq!(dst.key(0, 0, pos), kv.key(0, 0, pos));
                assert_eq!(dst.value(0, 1, pos), kv.value(0, 1, pos));
            }
            for pos in [0, 17, 150, 299] {
                assert_eq!(dst.key(1, 1, pos), kv.key(1, 1, pos));
                assert_eq!(dst.value(1, 0, pos), kv.value(1, 0, pos));
            }
        }
    }
}
