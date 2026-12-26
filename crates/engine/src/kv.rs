//! Per-sequence key/value cache, stored as f16.
//!
//! Keys: `[layer][kv head][chunk of KB positions][head dim][KB]`. Within a chunk the keys
//! are transposed, so one vector load holds dimension `d` of KB consecutive positions and
//! attention scores KB positions per multiply-add (see `attn`).
//! Values: `[layer][kv head][position][head dim]`, one row per position.

use crate::attn::KB;
use crate::config::Config;

pub struct KvCache {
    pub max_tokens: usize,
    n_layer: usize,
    n_kv: usize,
    hd_k: usize,
    hd_v: usize,
    chunks: usize,
    k: Vec<u16>,
    v: Vec<u16>,
}

impl KvCache {
    pub fn new(cfg: &Config, max_tokens: usize) -> KvCache {
        let chunks = max_tokens.div_ceil(KB);
        let nk = cfg.n_layer * cfg.n_head_kv * chunks * KB * cfg.head_dim;
        let nv = cfg.n_layer * cfg.n_head_kv * max_tokens * cfg.head_dim_v;
        KvCache {
            max_tokens,
            n_layer: cfg.n_layer,
            n_kv: cfg.n_head_kv,
            hd_k: cfg.head_dim,
            hd_v: cfg.head_dim_v,
            chunks,
            // vec![0; n] asks the allocator for zeroed pages, which the OS only backs once written.
            k: vec![0u16; nk],
            v: vec![0u16; nv],
        }
    }

    /// Bytes a cache for `max_tokens` positions takes (keys are allocated in whole chunks).
    pub fn bytes_for(cfg: &Config, max_tokens: usize) -> u64 {
        let keys = cfg.n_layer * cfg.n_head_kv * max_tokens.div_ceil(KB) * KB * cfg.head_dim;
        let vals = cfg.n_layer * cfg.n_head_kv * max_tokens * cfg.head_dim_v;
        ((keys + vals) * 2) as u64
    }

    pub fn bytes(&self) -> u64 {
        ((self.k.len() + self.v.len()) * 2) as u64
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
        let mut kh = vec![0u16; self.hd_k];
        let (c, lane) = (pos / KB, pos % KB);
        for h in 0..self.n_kv {
            tubali_core::f16::f32_slice_to_f16(&k[h * self.hd_k..(h + 1) * self.hd_k], &mut kh);
            let base = self.k_chunk_off(layer, h, c) + lane;
            for (d, &x) in kh.iter().enumerate() {
                self.k[base + d * KB] = x;
            }
            let vo = self.v_off(layer, h, pos);
            tubali_core::f16::f32_slice_to_f16(&v[h * self.hd_v..(h + 1) * self.hd_v], &mut self.v[vo..vo + self.hd_v]);
        }
    }

    /// Keys of head `h` for positions `chunk*KB .. chunk*KB+KB`: `[head dim][KB]`.
    pub fn key_chunk(&self, layer: usize, h: usize, chunk: usize) -> &[u16] {
        let o = self.k_chunk_off(layer, h, chunk);
        &self.k[o..o + KB * self.hd_k]
    }

    /// Values of head `h` for positions `0..n`, one row each.
    pub fn values(&self, layer: usize, h: usize, n: usize) -> &[u16] {
        let o = self.v_off(layer, h, 0);
        &self.v[o..o + n * self.hd_v]
    }

    /// Key `d` values of position `pos` (for tests and debugging).
    pub fn key(&self, layer: usize, h: usize, pos: usize) -> Vec<u16> {
        let base = self.k_chunk_off(layer, h, pos / KB) + pos % KB;
        (0..self.hd_k).map(|d| self.k[base + d * KB]).collect()
    }

    /// Copy positions `0..n` of every layer from `src`, which must have the same shape.
    pub fn copy_prefix(&mut self, src: &KvCache, n: usize) {
        assert!(self.n_kv == src.n_kv && self.hd_k == src.hd_k && self.hd_v == src.hd_v);
        assert!(n <= self.max_tokens && n <= src.max_tokens);
        assert!(self.n_layer == src.n_layer);
        let full = n.div_ceil(KB);
        for l in 0..self.n_layer {
            for h in 0..self.n_kv {
                // whole chunks (lanes past n hold stale data, which attention never reads)
                let (a, b) = (self.k_chunk_off(l, h, 0), src.k_chunk_off(l, h, 0));
                let len = full * KB * self.hd_k;
                self.k[a..a + len].copy_from_slice(&src.k[b..b + len]);
                let (a, b) = (self.v_off(l, h, 0), src.v_off(l, h, 0));
                let len = n * self.hd_v;
                self.v[a..a + len].copy_from_slice(&src.v[b..b + len]);
            }
        }
    }
}
