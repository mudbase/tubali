//! Rotary position embeddings, computed the way ggml computes them: angles by repeated
//! multiplication, YaRN's blend of interpolated and original frequencies, per-frequency
//! divisors (Llama 3.1, LongRoPE) and a magnitude factor on cos and sin.

use crate::config::{Rope, RopeStyle};

/// Precomputed settings for one group of layers.
#[derive(Clone, Debug)]
pub struct RopeTable {
    /// Rotated pairs (half the rotated dimensions).
    pub half: usize,
    theta_scale: f32,
    freq_scale: f32,
    ext_factor: f32,
    attn_factor: f32,
    corr: [f32; 2],
    factors: Option<Vec<f32>>,
    /// Pairs turned by position 0 whatever the token's position (M-RoPE's fourth section,
    /// which text tokens leave at 0).
    fixed: Vec<bool>,
}

impl RopeTable {
    /// `n_dims` rotated dimensions; `factors` divides each pair's frequency.
    pub fn new(r: &Rope, n_dims: usize, factors: Option<Vec<f32>>) -> RopeTable {
        let factors = factors.filter(|f| f.len() >= n_dims / 2);
        RopeTable {
            half: n_dims / 2,
            theta_scale: r.base.powf(-2.0 / n_dims as f32),
            freq_scale: r.freq_scale,
            ext_factor: r.ext_factor,
            attn_factor: r.attn_factor,
            corr: corr_dims(n_dims, r.n_ctx_orig, r.base, r.beta_fast, r.beta_slow),
            factors,
            fixed: Vec::new(),
        }
    }

    /// Turn the pairs marked in `fixed` by position 0 (see [`crate::config::Config::rope_fixed`]).
    pub fn with_fixed(mut self, fixed: &[bool]) -> RopeTable {
        self.fixed = fixed.to_vec();
        self
    }

    /// cos and sin of every rotated pair at position `pos`.
    pub fn fill(&self, pos: usize, cos: &mut [f32], sin: &mut [f32]) {
        let mut theta = pos as f32;
        for i in 0..self.half {
            let ff = self.factors.as_ref().map_or(1.0, |f| f[i]);
            // ggml keeps a separate angle per M-RoPE section; the fourth starts (and stays) at 0
            let th = if self.fixed.get(i).copied().unwrap_or(false) { 0.0 } else { theta };
            let (c, s) = yarn(th / ff, self.freq_scale, self.corr, i, self.ext_factor, self.attn_factor);
            cos[i] = c;
            sin[i] = s;
            theta *= self.theta_scale;
        }
    }
}

/// ggml_rope_yarn_corr_dim: the dimension whose wavelength fits `n_rot` times into the
/// original context.
fn corr_dim(n_dims: usize, n_ctx_orig: usize, n_rot: f32, base: f32) -> f32 {
    n_dims as f32 * (n_ctx_orig as f32 / (n_rot * 2.0 * std::f32::consts::PI)).ln() / (2.0 * base.ln())
}

fn corr_dims(n_dims: usize, n_ctx_orig: usize, base: f32, beta_fast: f32, beta_slow: f32) -> [f32; 2] {
    let start = corr_dim(n_dims, n_ctx_orig, beta_fast, base).floor();
    let end = corr_dim(n_dims, n_ctx_orig, beta_slow, base).ceil();
    [start.max(0.0), end.min(n_dims as f32 - 1.0)]
}

/// ggml's rope_yarn for pair `i` (dimension 2i).
fn yarn(theta_extrap: f32, freq_scale: f32, corr: [f32; 2], i: usize, ext_factor: f32, mscale: f32) -> (f32, f32) {
    let theta_interp = freq_scale * theta_extrap;
    let mut theta = theta_interp;
    let mut mscale = mscale;
    if ext_factor != 0.0 {
        let y = (i as f32 - corr[0]) / (corr[1] - corr[0]).max(0.001);
        let ramp = 1.0 - y.clamp(0.0, 1.0);
        let mix = ramp * ext_factor;
        theta = theta_interp * (1.0 - mix) + theta_extrap * mix;
        mscale *= 1.0 + 0.1 * (1.0 / freq_scale).ln();
    }
    (theta.cos() * mscale, theta.sin() * mscale)
}

/// Rotate one head's values in place (`cos.len()` pairs; values past them are left alone).
#[inline]
pub fn apply(x: &mut [f32], cos: &[f32], sin: &[f32], style: RopeStyle) {
    let half = cos.len();
    match style {
        RopeStyle::Interleaved => {
            for i in 0..half {
                let (a, b) = (x[2 * i], x[2 * i + 1]);
                x[2 * i] = a * cos[i] - b * sin[i];
                x[2 * i + 1] = a * sin[i] + b * cos[i];
            }
        }
        RopeStyle::Halves => {
            for i in 0..half {
                let (a, b) = (x[i], x[i + half]);
                x[i] = a * cos[i] - b * sin[i];
                x[i + half] = a * sin[i] + b * cos[i];
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn plain_rope_matches_the_formula() {
        let r = Rope { base: 10000.0, ..Rope::default() };
        let t = RopeTable::new(&r, 64, None);
        let (mut c, mut s) = (vec![0.0; 32], vec![0.0; 32]);
        t.fill(7, &mut c, &mut s);
        for i in 0..32 {
            let th = 7.0f64 * 10000f64.powf(-2.0 * i as f64 / 64.0);
            assert!((c[i] as f64 - th.cos()).abs() < 1e-5 && (s[i] as f64 - th.sin()).abs() < 1e-5, "pair {i}");
        }
    }

    #[test]
    fn yarn_keeps_high_frequencies_and_interpolates_low_ones() {
        // gpt-oss: factor 32 over an original context of 4096
        let base = 150000.0;
        let mut r = Rope { base, freq_scale: 1.0 / 32.0, ext_factor: 1.0, n_ctx_orig: 4096, ..Rope::default() };
        r.attn_factor = 1.0 / (1.0 + 0.1 * 32f32.ln()) * (0.1 * 32f32.ln() + 1.0);
        let t = RopeTable::new(&r, 64, None);
        let (mut c, mut s) = (vec![0.0; 32], vec![0.0; 32]);
        t.fill(1000, &mut c, &mut s);
        let mag = 1.0 + 0.1 * 32f32.ln();
        // the fastest pair keeps its original frequency, the slowest is divided by 32
        let th0 = 1000.0f32;
        assert!((c[0] - th0.cos() * mag).abs() < 1e-3);
        let th31 = 1000.0 * base.powf(-62.0 / 64.0) / 32.0;
        assert!((s[31] - th31.sin() * mag).abs() < 1e-4);
    }
}
