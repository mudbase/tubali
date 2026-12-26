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
            if !cfg.has_kv(l) {
                // a Gated DeltaNet layer keeps a recurrent state instead (see `Sequence`), and a
                // layer sharing another's KV reads that layer's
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
}

pub struct KvCache {
    pub max_tokens: usize,
    pub kind: KvType,
    /// Most tokens one forward call may add (sliding-window rings are sized for it).
    pub max_step: usize,
    n_layer: usize,
    /// Per layer: KV heads and the key and value head sizes.
    n_kv: Vec<usize>,
    hd_k: Vec<usize>,
    hd_v: Vec<usize>,
    shape: Shape,
    /// Per layer, where its keys and values start, and their 8-bit scales.
    k_base: Vec<usize>,
    v_base: Vec<usize>,
    ks_base: Vec<usize>,
    vs_base: Vec<usize>,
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
        // 8-bit scales: one per block of each layer's head size, stored after its values
        let (mut kso, mut vso) = (0, 0);
        let (mut ks_base, mut vs_base) = (Vec::with_capacity(cfg.n_layer), Vec::with_capacity(cfg.n_layer));
        for l in 0..cfg.n_layer {
            k_base.push(ko);
            v_base.push(vo);
            ks_base.push(kso);
            vs_base.push(vso);
            let (nk, nv) = (
                cfg.kv_heads_of(l) * shape.chunks[l] * KB * cfg.hd_of(l),
                cfg.kv_heads_of(l) * shape.rows[l] * cfg.hdv_of(l),
            );
            ko += nk;
            vo += nv;
            kso += nk / q8_block(cfg.hd_of(l));
            vso += nv / q8_block(cfg.hdv_of(l));
        }
        let (nk, nv) = (ko, vo);
        // vec![0; n] asks the allocator for zeroed pages, which the OS only backs once written.
        let (k, v, k8, v8, ks, vs) = match kind {
            KvType::F16 => (vec![0u16; nk], vec![0u16; nv], Vec::new(), Vec::new(), Vec::new(), Vec::new()),
            KvType::Q8 => (Vec::new(), Vec::new(), vec![0i8; nk], vec![0i8; nv], vec![0f32; kso], vec![0f32; vso]),
        };
        KvCache {
            max_tokens,
            kind,
            max_step: step.max(1),
            n_layer: cfg.n_layer,
            n_kv: (0..cfg.n_layer).map(|l| cfg.kv_heads_of(l)).collect(),
            hd_k: (0..cfg.n_layer).map(|l| cfg.hd_of(l)).collect(),
            hd_v: (0..cfg.n_layer).map(|l| cfg.hdv_of(l)).collect(),
            shape,
            k_base,
            v_base,
            ks_base,
            vs_base,
            written: 0,
            k,
            v,
            k8,
            v8,
            ks,
            vs,
        }
    }

    /// Bytes of layer `l`'s keys and values for `key_pos` and `val_pos` positions.
    fn bytes_of(cfg: &Config, l: usize, key_pos: usize, val_pos: usize, kind: KvType) -> u64 {
        let (hk, hv) = (cfg.hd_of(l), cfg.hdv_of(l));
        let keys = cfg.kv_heads_of(l) * key_pos * hk;
        let vals = cfg.kv_heads_of(l) * val_pos * hv;
        match kind {
            KvType::F16 => ((keys + vals) * 2) as u64,
            KvType::Q8 => (keys + vals + 4 * (keys / q8_block(hk) + vals / q8_block(hv))) as u64,
        }
    }

    /// Bytes a cache for `max_tokens` positions takes (filled `step` tokens at a time).
    pub fn bytes_for(cfg: &Config, max_tokens: usize, kind: KvType, step: usize) -> u64 {
        let sh = Shape::new(cfg, max_tokens, step);
        (0..cfg.n_layer).map(|l| Self::bytes_of(cfg, l, sh.chunks[l] * KB, sh.rows[l], kind)).sum()
    }

    /// Bytes for any set of at most `max_seqs` sequences (0: any number) holding `tokens`
    /// positions between them: every position in full-attention layers, and at most a
    /// ring per sequence in sliding-window layers.
    pub fn pool_bytes(cfg: &Config, tokens: usize, kind: KvType, step: usize, max_seqs: usize) -> u64 {
        let one = Shape::new(cfg, tokens, step);
        let mut total = 0;
        for l in 0..cfg.n_layer {
            if !cfg.has_kv(l) {
                continue;
            }
            let (kp, vp) = if one.window[l] > 0 && max_seqs > 0 {
                ((max_seqs * one.chunks[l] * KB).min(tokens.div_ceil(KB) * KB), (max_seqs * one.rows[l]).min(tokens))
            } else {
                (tokens.div_ceil(KB) * KB, tokens)
            };
            total += Self::bytes_of(cfg, l, kp, vp, kind);
        }
        total
    }

    pub fn bytes(&self) -> u64 {
        (self.k.len() * 2 + self.v.len() * 2 + self.k8.len() + self.v8.len() + 4 * (self.ks.len() + self.vs.len()))
            as u64
    }

    /// Values per scale for layer `layer`'s keys and values (8-bit cache).
    pub fn blocks(&self, layer: usize) -> (usize, usize) {
        (q8_block(self.hd_k[layer]), q8_block(self.hd_v[layer]))
    }

    #[inline]
    fn k_chunk_off(&self, layer: usize, h: usize, chunk: usize) -> usize {
        let n = self.shape.chunks[layer];
        self.k_base[layer] + (h * n + chunk % n) * KB * self.hd_k[layer]
    }
    #[inline]
    fn v_off(&self, layer: usize, h: usize, pos: usize) -> usize {
        let n = self.shape.rows[layer];
        self.v_base[layer] + (h * n + pos % n) * self.hd_v[layer]
    }
    /// Where the scales of the keys at `koff` start (8-bit cache).
    #[inline]
    fn ks_off(&self, layer: usize, koff: usize) -> usize {
        self.ks_base[layer] + (koff - self.k_base[layer]) / q8_block(self.hd_k[layer])
    }
    #[inline]
    fn vs_off(&self, layer: usize, voff: usize) -> usize {
        self.vs_base[layer] + (voff - self.v_base[layer]) / q8_block(self.hd_v[layer])
    }

    /// Store the keys and values of one token (all KV heads, f32 input).
    pub fn store(&mut self, layer: usize, pos: usize, k: &[f32], v: &[f32]) {
        assert!(pos < self.max_tokens);
        self.written = self.written.max(pos + 1);
        let (c, lane) = (pos / KB, pos % KB);
        let (hk, hv, nkv) = (self.hd_k[layer], self.hd_v[layer], self.n_kv[layer]);
        match self.kind {
            KvType::F16 => {
                let mut kh = vec![0u16; hk];
                for h in 0..nkv {
                    tubali_core::f16::f32_slice_to_f16(&k[h * hk..(h + 1) * hk], &mut kh);
                    let base = self.k_chunk_off(layer, h, c) + lane;
                    for (d, &x) in kh.iter().enumerate() {
                        self.k[base + d * KB] = x;
                    }
                    let vo = self.v_off(layer, h, pos);
                    tubali_core::f16::f32_slice_to_f16(&v[h * hv..(h + 1) * hv], &mut self.v[vo..vo + hv]);
                }
            }
            KvType::Q8 => {
                let (bk, bv) = self.blocks(layer);
                let mut q = vec![0i8; bk];
                for h in 0..nkv {
                    let base = self.k_chunk_off(layer, h, c);
                    let sb = self.ks_off(layer, base);
                    let src = &k[h * hk..(h + 1) * hk];
                    for (b, x) in src.chunks(bk).enumerate() {
                        let s = quantize(x, &mut q);
                        self.ks[sb + b * KB + lane] = s;
                        for (i, &qi) in q.iter().enumerate() {
                            self.k8[base + (b * bk + i) * KB + lane] = qi;
                        }
                    }
                    let vo = self.v_off(layer, h, pos);
                    let vsb = self.vs_off(layer, vo);
                    let src = &v[h * hv..(h + 1) * hv];
                    for (b, x) in src.chunks(bv).enumerate() {
                        self.vs[vsb + b] = quantize(x, &mut self.v8[vo + b * bv..vo + (b + 1) * bv]);
                    }
                }
            }
        }
    }

    /// Keys of head `h` for positions `chunk*KB .. chunk*KB+KB`.
    pub fn key_chunk(&self, layer: usize, h: usize, chunk: usize) -> KeyChunk<'_> {
        let o = self.k_chunk_off(layer, h, chunk);
        let n = KB * self.hd_k[layer];
        match self.kind {
            KvType::F16 => KeyChunk::F16(&self.k[o..o + n]),
            KvType::Q8 => {
                let (s, b) = (self.ks_off(layer, o), q8_block(self.hd_k[layer]));
                KeyChunk::Q8(&self.k8[o..o + n], &self.ks[s..s + n / b])
            }
        }
    }

    /// Values of head `h` for positions `a..b`, one row each. A ring keeps whole chunks
    /// together, so `a..b` must not cross a chunk boundary when the layer has a window.
    pub fn values(&self, layer: usize, h: usize, a: usize, b: usize) -> ValueRows<'_> {
        debug_assert!(self.shape.window[layer] == 0 || b <= a / KB * KB + KB);
        let o = self.v_off(layer, h, a);
        let len = (b - a) * self.hd_v[layer];
        match self.kind {
            KvType::F16 => ValueRows::F16(&self.v[o..o + len]),
            KvType::Q8 => {
                let (s, bl) = (self.vs_off(layer, o), q8_block(self.hd_v[layer]));
                ValueRows::Q8(&self.v8[o..o + len], &self.vs[s..s + len / bl])
            }
        }
    }

    /// Key of position `pos` as f32 (for tests and debugging).
    pub fn key(&self, layer: usize, h: usize, pos: usize) -> Vec<f32> {
        let hk = self.hd_k[layer];
        let cbase = self.k_chunk_off(layer, h, pos / KB);
        let base = cbase + pos % KB;
        match self.kind {
            KvType::F16 => (0..hk).map(|d| tubali_core::f16::f16_to_f32(self.k[base + d * KB])).collect(),
            KvType::Q8 => {
                let b = q8_block(hk);
                let sbase = self.ks_off(layer, cbase) + pos % KB;
                (0..hk).map(|d| self.k8[base + d * KB] as f32 * self.ks[sbase + (d / b) * KB]).collect()
            }
        }
    }

    /// Value of position `pos` as f32 (for tests and debugging).
    pub fn value(&self, layer: usize, h: usize, pos: usize) -> Vec<f32> {
        let hv = self.hd_v[layer];
        let o = self.v_off(layer, h, pos);
        match self.kind {
            KvType::F16 => self.v[o..o + hv].iter().map(|&x| tubali_core::f16::f16_to_f32(x)).collect(),
            KvType::Q8 => {
                let b = q8_block(hv);
                let s = self.vs_off(layer, o);
                (0..hv).map(|d| self.v8[o + d] as f32 * self.vs[s + d / b]).collect()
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
        for l in 0..self.n_layer {
            let need = src.needed_chunks(l, n);
            assert!(need.len() <= self.shape.chunks[l], "copy_prefix: the window does not fit");
            let (bk, bv) = self.blocks(l);
            let klen = KB * self.hd_k[l];
            for h in 0..self.n_kv[l] {
                for c in need.clone() {
                    // whole chunks of keys (lanes past n hold stale data, which attention never reads)
                    let (a, b) = (self.k_chunk_off(l, h, c), src.k_chunk_off(l, h, c));
                    let (p0, p1) = (c * KB, ((c + 1) * KB).min(n));
                    let (va, vb) = (self.v_off(l, h, p0), src.v_off(l, h, p0));
                    let vlen = (p1 - p0) * self.hd_v[l];
                    match self.kind {
                        KvType::F16 => {
                            self.k[a..a + klen].copy_from_slice(&src.k[b..b + klen]);
                            self.v[va..va + vlen].copy_from_slice(&src.v[vb..vb + vlen]);
                        }
                        KvType::Q8 => {
                            self.k8[a..a + klen].copy_from_slice(&src.k8[b..b + klen]);
                            let (sa, sb) = (self.ks_off(l, a), src.ks_off(l, b));
                            self.ks[sa..sa + klen / bk].copy_from_slice(&src.ks[sb..sb + klen / bk]);
                            self.v8[va..va + vlen].copy_from_slice(&src.v8[vb..vb + vlen]);
                            let (sa, sb) = (self.vs_off(l, va), src.vs_off(l, vb));
                            self.vs[sa..sa + vlen / bv].copy_from_slice(&src.vs[sb..sb + vlen / bv]);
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
