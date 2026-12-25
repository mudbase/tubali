//! Per-sequence key/value cache, stored as f16.
//! Layout: `[layer][kv head][position][head dim]`, so one head's keys are contiguous over time.

use crate::config::Config;

pub struct KvCache {
    pub max_tokens: usize,
    n_kv: usize,
    hd_k: usize,
    hd_v: usize,
    k: Vec<u16>,
    v: Vec<u16>,
}

impl KvCache {
    pub fn new(cfg: &Config, max_tokens: usize) -> KvCache {
        let nk = cfg.n_layer * cfg.n_head_kv * max_tokens * cfg.head_dim;
        let nv = cfg.n_layer * cfg.n_head_kv * max_tokens * cfg.head_dim_v;
        KvCache {
            max_tokens,
            n_kv: cfg.n_head_kv,
            hd_k: cfg.head_dim,
            hd_v: cfg.head_dim_v,
            // vec![0; n] asks the allocator for zeroed pages, which the OS only backs once written.
            k: vec![0u16; nk],
            v: vec![0u16; nv],
        }
    }

    pub fn bytes_for(cfg: &Config, max_tokens: usize) -> u64 {
        (cfg.kv_bytes_per_token() * max_tokens) as u64
    }

    pub fn bytes(&self) -> u64 {
        ((self.k.len() + self.v.len()) * 2) as u64
    }

    #[inline]
    fn k_off(&self, layer: usize, h: usize, pos: usize) -> usize {
        ((layer * self.n_kv + h) * self.max_tokens + pos) * self.hd_k
    }
    #[inline]
    fn v_off(&self, layer: usize, h: usize, pos: usize) -> usize {
        ((layer * self.n_kv + h) * self.max_tokens + pos) * self.hd_v
    }

    /// Store the keys and values of one token (all KV heads, f32 input).
    pub fn store(&mut self, layer: usize, pos: usize, k: &[f32], v: &[f32]) {
        assert!(pos < self.max_tokens);
        for h in 0..self.n_kv {
            let ko = self.k_off(layer, h, pos);
            tubali_core::f16::f32_slice_to_f16(&k[h * self.hd_k..(h + 1) * self.hd_k], &mut self.k[ko..ko + self.hd_k]);
            let vo = self.v_off(layer, h, pos);
            tubali_core::f16::f32_slice_to_f16(&v[h * self.hd_v..(h + 1) * self.hd_v], &mut self.v[vo..vo + self.hd_v]);
        }
    }

    /// Keys of head `h` for positions `0..n`, contiguous.
    pub fn keys(&self, layer: usize, h: usize, n: usize) -> &[u16] {
        let o = self.k_off(layer, h, 0);
        &self.k[o..o + n * self.hd_k]
    }

    pub fn values(&self, layer: usize, h: usize, n: usize) -> &[u16] {
        let o = self.v_off(layer, h, 0);
        &self.v[o..o + n * self.hd_v]
    }
}

/// q . k for an f32 query and an f16 key.
#[inline]
pub fn dot_f16(q: &[f32], k: &[u16]) -> f32 {
    #[cfg(target_arch = "x86_64")]
    if tubali_core::simd_x86() {
        // SAFETY: feature checked; lengths equal.
        return unsafe { simd::dot_f16(q, k) };
    }
    q.iter().zip(k).map(|(a, &b)| a * tubali_core::f16::f16_to_f32(b)).sum()
}

/// out += p * v for an f16 vector v.
#[inline]
pub fn axpy_f16(out: &mut [f32], p: f32, v: &[u16]) {
    #[cfg(target_arch = "x86_64")]
    if tubali_core::simd_x86() {
        // SAFETY: feature checked; lengths equal.
        return unsafe { simd::axpy_f16(out, p, v) };
    }
    for (o, &b) in out.iter_mut().zip(v) {
        *o += p * tubali_core::f16::f16_to_f32(b);
    }
}

#[cfg(target_arch = "x86_64")]
mod simd {
    use std::arch::x86_64::*;

    #[target_feature(enable = "avx2,fma,f16c")]
    pub unsafe fn dot_f16(q: &[f32], k: &[u16]) -> f32 {
        let n = q.len().min(k.len());
        let mut acc0 = _mm256_setzero_ps();
        let mut acc1 = _mm256_setzero_ps();
        let mut i = 0;
        while i + 16 <= n {
            let k0 = _mm256_cvtph_ps(_mm_loadu_si128(k.as_ptr().add(i) as *const __m128i));
            let k1 = _mm256_cvtph_ps(_mm_loadu_si128(k.as_ptr().add(i + 8) as *const __m128i));
            acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(q.as_ptr().add(i)), k0, acc0);
            acc1 = _mm256_fmadd_ps(_mm256_loadu_ps(q.as_ptr().add(i + 8)), k1, acc1);
            i += 16;
        }
        while i + 8 <= n {
            let k0 = _mm256_cvtph_ps(_mm_loadu_si128(k.as_ptr().add(i) as *const __m128i));
            acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(q.as_ptr().add(i)), k0, acc0);
            i += 8;
        }
        let v = _mm256_add_ps(acc0, acc1);
        let s = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
        let s = _mm_add_ps(s, _mm_movehl_ps(s, s));
        let s = _mm_add_ss(s, _mm_movehdup_ps(s));
        let mut r = _mm_cvtss_f32(s);
        while i < n {
            r += q[i] * tubali_core::f16::f16_to_f32(k[i]);
            i += 1;
        }
        r
    }

    #[target_feature(enable = "avx2,fma,f16c")]
    pub unsafe fn axpy_f16(out: &mut [f32], p: f32, v: &[u16]) {
        let n = out.len().min(v.len());
        let pv = _mm256_set1_ps(p);
        let mut i = 0;
        while i + 8 <= n {
            let x = _mm256_cvtph_ps(_mm_loadu_si128(v.as_ptr().add(i) as *const __m128i));
            let o = _mm256_loadu_ps(out.as_ptr().add(i));
            _mm256_storeu_ps(out.as_mut_ptr().add(i), _mm256_fmadd_ps(pv, x, o));
            i += 8;
        }
        while i < n {
            out[i] += p * tubali_core::f16::f16_to_f32(v[i]);
            i += 1;
        }
    }
}
