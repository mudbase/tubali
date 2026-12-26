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

pub struct KvCache {
    pub max_tokens: usize,
    pub kind: KvType,
    n_layer: usize,
    n_kv: usize,
    hd_k: usize,
    hd_v: usize,
    chunks: usize,
    k: Vec<u16>,
    v: Vec<u16>,
    k8: Vec<i8>,
    v8: Vec<i8>,
    ks: Vec<f32>,
    vs: Vec<f32>,
}

impl KvCache {
    pub fn new(cfg: &Config, max_tokens: usize, kind: KvType) -> KvCache {
        let chunks = max_tokens.div_ceil(KB);
        let nk = cfg.n_layer * cfg.n_head_kv * chunks * KB * cfg.head_dim;
        let nv = cfg.n_layer * cfg.n_head_kv * max_tokens * cfg.head_dim_v;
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
            n_layer: cfg.n_layer,
            n_kv: cfg.n_head_kv,
            hd_k: cfg.head_dim,
            hd_v: cfg.head_dim_v,
            chunks,
            k,
            v,
            k8,
            v8,
            ks,
            vs,
        }
    }

    /// Bytes a cache for `max_tokens` positions takes (keys are allocated in whole chunks).
    pub fn bytes_for(cfg: &Config, max_tokens: usize, kind: KvType) -> u64 {
        let keys = cfg.n_layer * cfg.n_head_kv * max_tokens.div_ceil(KB) * KB * cfg.head_dim;
        let vals = cfg.n_layer * cfg.n_head_kv * max_tokens * cfg.head_dim_v;
        match kind {
            KvType::F16 => ((keys + vals) * 2) as u64,
            KvType::Q8 => (keys + vals + 4 * (keys / q8_block(cfg.head_dim) + vals / q8_block(cfg.head_dim_v))) as u64,
        }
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
        ((layer * self.n_kv + h) * self.chunks + chunk) * KB * self.hd_k
    }
    #[inline]
    fn v_off(&self, layer: usize, h: usize, pos: usize) -> usize {
        ((layer * self.n_kv + h) * self.max_tokens + pos) * self.hd_v
    }

    /// Store the keys and values of one token (all KV heads, f32 input).
    pub fn store(&mut self, layer: usize, pos: usize, k: &[f32], v: &[f32]) {
        assert!(pos < self.max_tokens);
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

    /// Values of head `h` for positions `a..b`, one row each.
    pub fn values(&self, layer: usize, h: usize, a: usize, b: usize) -> ValueRows<'_> {
        let (o, e) = (self.v_off(layer, h, a), self.v_off(layer, h, b));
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

    /// Copy positions `0..n` of every layer from `src`, which must have the same shape.
    pub fn copy_prefix(&mut self, src: &KvCache, n: usize) {
        assert!(self.n_kv == src.n_kv && self.hd_k == src.hd_k && self.hd_v == src.hd_v);
        assert!(n <= self.max_tokens && n <= src.max_tokens);
        assert!(self.n_layer == src.n_layer && self.kind == src.kind);
        let full = n.div_ceil(KB);
        let (bk, bv) = self.blocks();
        for l in 0..self.n_layer {
            for h in 0..self.n_kv {
                // whole chunks (lanes past n hold stale data, which attention never reads)
                let (a, b) = (self.k_chunk_off(l, h, 0), src.k_chunk_off(l, h, 0));
                let len = full * KB * self.hd_k;
                let (va, vb) = (self.v_off(l, h, 0), src.v_off(l, h, 0));
                let vlen = n * self.hd_v;
                match self.kind {
                    KvType::F16 => {
                        self.k[a..a + len].copy_from_slice(&src.k[b..b + len]);
                        self.v[va..va + vlen].copy_from_slice(&src.v[vb..vb + vlen]);
                    }
                    KvType::Q8 => {
                        self.k8[a..a + len].copy_from_slice(&src.k8[b..b + len]);
                        self.ks[a / bk..(a + len) / bk].copy_from_slice(&src.ks[b / bk..(b + len) / bk]);
                        self.v8[va..va + vlen].copy_from_slice(&src.v8[vb..vb + vlen]);
                        self.vs[va / bv..(va + vlen) / bv].copy_from_slice(&src.vs[vb / bv..(vb + vlen) / bv]);
                    }
                }
            }
        }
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
