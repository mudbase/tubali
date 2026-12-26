//! Gated DeltaNet, the linear attention of Qwen3.5 (and Qwen3.6, Qwen3.8, Qwen3-Next):
//! a short causal convolution over Q, K and V, then the gated delta rule, whose state is
//! one square matrix per value head instead of a KV cache that grows with the context.
//!
//! The operations follow llama.cpp's CPU code (ggml_ssm_conv, the L2 norm built from
//! ggml_rms_norm, ggml_gated_delta_net) in the same order, so results agree with it to
//! within the rounding of differently ordered sums. Sums here use a fixed 8-lane order,
//! so every machine gives the same bits.

use crate::attn::exp_s;
use crate::config::Config;
use crate::math::{exp, ln};

/// Saved copies a sequence keeps of its recurrent state (see [`RecState::snaps`]).
pub const MAX_SAVES: usize = 2;

/// A sequence's recurrent state: for each Gated DeltaNet layer in order, its convolution
/// history `[d_conv - 1][conv channels]` (oldest input first), then its delta-rule state
/// `[value head][value dim][key dim]`.
#[derive(Clone)]
pub struct RecState {
    pub data: Vec<f32>,
    /// The state after the first `.0` tokens, for up to [`MAX_SAVES`] positions: a prompt
    /// starting with those tokens can continue from it (the state cannot go back to an
    /// earlier position by itself). In order of position.
    pub snaps: Vec<(usize, Vec<f32>)>,
}

impl RecState {
    /// A zero state (the start of a sequence) for `cfg`, if it has recurrent layers.
    pub fn new(cfg: &Config) -> Option<RecState> {
        cfg.has_recurrent().then(|| RecState { data: vec![0.0; cfg.recurrent_len()], snaps: Vec::new() })
    }

    /// Bytes one sequence's state takes, with room for its saved copies.
    pub fn bytes(cfg: &Config) -> u64 {
        (1 + MAX_SAVES as u64) * 4 * cfg.recurrent_len() as u64
    }

    /// The saved state after `pos` tokens, if there is one.
    pub fn saved(&self, pos: usize) -> Option<&[f32]> {
        self.snaps.iter().find(|s| s.0 == pos).map(|s| s.1.as_slice())
    }

    /// Save the state as the one after `pos` tokens. With no room left, the copy saved
    /// furthest back gives way (unless `keep_first`, then the one after it).
    pub fn save(&mut self, pos: usize, keep_first: bool) {
        if let Some(i) = self.snaps.iter().position(|s| s.0 == pos) {
            self.snaps[i].1.copy_from_slice(&self.data);
            return;
        }
        if self.snaps.len() < MAX_SAVES {
            self.snaps.push((pos, self.data.clone()));
        } else {
            let i = if keep_first && MAX_SAVES > 1 { 1 } else { 0 };
            let (_, mut v) = self.snaps.remove(i);
            v.copy_from_slice(&self.data);
            self.snaps.push((pos, v));
        }
        self.snaps.sort_by_key(|s| s.0);
    }
}

/// Where layer `l`'s convolution history and delta-rule state start in [`RecState::data`].
pub fn offsets(cfg: &Config, l: usize) -> (usize, usize) {
    let s = cfg.ssm.as_ref().expect("a recurrent layer needs its sizes");
    let before = (0..l).filter(|&i| cfg.is_recurrent(i)).count();
    let base = before * (s.conv_len() + s.state_len());
    (base, base + s.conv_len())
}

/// Convolve one sequence's rows `x` (`[t][cd]`, in order) with the taps `w`
/// (`[tap][cd]`, oldest input first) after the history `hist` (`[d_conv - 1][cd]`), then
/// SiLU, into `out` (`[t][cd]`). `hist` then holds the last `d_conv - 1` inputs.
pub fn conv_silu(x: &[f32], hist: &mut [f32], w: &[f32], dc: usize, cd: usize, out: &mut [f32]) {
    let t = x.len() / cd;
    let nh = dc - 1;
    for r in 0..t {
        let o = &mut out[r * cd..(r + 1) * cd];
        o.fill(0.0);
        for k in 0..dc {
            // the input at time r - nh + k: from the history, or one of the new rows
            let m = r + k;
            let src = if m < nh { &hist[m * cd..(m + 1) * cd] } else { &x[(m - nh) * cd..(m - nh + 1) * cd] };
            let wk = &w[k * cd..(k + 1) * cd];
            for c in 0..cd {
                o[c] += src[c] * wk[c];
            }
        }
    }
    // SiLU, eight or sixteen at a time (times 1, which changes nothing)
    let ones = vec![1.0f32; cd];
    for o in out[..t * cd].chunks_exact_mut(cd) {
        crate::attn::silu_mul_inplace(o, &ones);
    }
    if nh == 0 {
        return;
    }
    if t >= nh {
        hist.copy_from_slice(&x[(t - nh) * cd..t * cd]);
    } else {
        hist.copy_within(t * cd.., 0);
        hist[(nh - t) * cd..].copy_from_slice(&x[..t * cd]);
    }
}

/// `x / sqrt(sum(x^2) + eps)`, computed as llama.cpp does: an RMS norm with `eps / n`,
/// then a scale by `1 / sqrt(n)`.
pub fn l2norm(x: &mut [f32], eps: f32) {
    let n = x.len() as f32;
    let ss: f64 = x.iter().map(|&v| (v * v) as f64).sum();
    let mean = (ss / x.len() as f64) as f32;
    let scale = 1.0 / (mean + eps / n).sqrt();
    let after = 1.0 / n.sqrt();
    for v in x.iter_mut() {
        *v = (*v * scale) * after;
    }
}

/// The write strength of a token: `sigmoid(b)`.
#[inline]
pub fn beta(b: f32) -> f32 {
    1.0 / (1.0 + exp_s(-b))
}

/// The log decay of a token: `softplus(alpha + dt_bias) * a` (`a = -exp(A_log)` < 0).
#[inline]
pub fn log_decay(alpha: f32, dt_bias: f32, a: f32) -> f32 {
    let x = alpha + dt_bias;
    let sp = if x > 20.0 { x } else { ln(1.0 + exp(x as f64)) as f32 };
    sp * a
}

/// `exp(g)` for a decay.
#[inline]
pub fn decay(g: f32) -> f32 {
    exp(g as f64) as f32
}

#[inline(always)]
fn reduce(acc: [f32; 8]) -> f32 {
    ((acc[0] + acc[4]) + (acc[1] + acc[5])) + ((acc[2] + acc[6]) + (acc[3] + acc[7]))
}

/// One token of the gated delta rule on one head's state `st` (`[S][S]`, row j for
/// value dimension j over the key dimensions): decay every entry by `decay`, move row j
/// toward `v[j]` along `k` with strength `beta`, then read the rows with `q` into `out`
/// (scaled by `scale`). The same steps as ggml_gated_delta_net, row by row.
pub fn step(st: &mut [f32], q: &[f32], k: &[f32], v: &[f32], decay: f32, beta: f32, scale: f32, out: &mut [f32]) {
    #[cfg(target_arch = "x86_64")]
    {
        if std::is_x86_feature_detected!("avx2") {
            // SAFETY: AVX2 is present.
            unsafe { step_avx2(st, q, k, v, decay, beta, scale, out) };
            return;
        }
    }
    step_body(st, q, k, v, decay, beta, scale, out);
}

/// [`step`] compiled for AVX2: the same operations (no fused multiply-adds), eight lanes
/// at a time, so the same bits.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn step_avx2(
    st: &mut [f32],
    q: &[f32],
    k: &[f32],
    v: &[f32],
    decay: f32,
    beta: f32,
    scale: f32,
    out: &mut [f32],
) {
    step_body(st, q, k, v, decay, beta, scale, out);
}

#[inline(always)]
fn step_body(st: &mut [f32], q: &[f32], k: &[f32], v: &[f32], decay: f32, beta: f32, scale: f32, out: &mut [f32]) {
    let s = k.len();
    let n8 = s / 8 * 8;
    for j in 0..s {
        let row = &mut st[j * s..(j + 1) * s];
        // decay, and how much of k the row already holds
        let mut acc = [0f32; 8];
        for (cr, ck) in row[..n8].chunks_exact_mut(8).zip(k[..n8].chunks_exact(8)) {
            for l in 0..8 {
                cr[l] *= decay;
                acc[l] += cr[l] * ck[l];
            }
        }
        let mut dk = reduce(acc);
        for i in n8..s {
            row[i] *= decay;
            dk += row[i] * k[i];
        }
        let delta = (v[j] - dk) * beta;
        // write, and read with q
        let mut acc = [0f32; 8];
        for ((cr, ck), cq) in row[..n8].chunks_exact_mut(8).zip(k[..n8].chunks_exact(8)).zip(q[..n8].chunks_exact(8)) {
            for l in 0..8 {
                cr[l] += ck[l] * delta;
                acc[l] += cr[l] * cq[l];
            }
        }
        let mut dq = reduce(acc);
        for i in n8..s {
            row[i] += k[i] * delta;
            dq += row[i] * q[i];
        }
        out[j] = dq * scale;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::attn::silu_s;

    /// The rule written out plainly: S *= exp(g); S += k (v - S^T k)^T beta; out = S^T q.
    fn reference(st: &mut [Vec<f64>], q: &[f32], k: &[f32], v: &[f32], decay: f32, beta: f32, scale: f32) -> Vec<f64> {
        let s = k.len();
        for row in st.iter_mut() {
            row.iter_mut().for_each(|x| *x *= decay as f64);
        }
        let mut out = vec![0.0; s];
        for j in 0..s {
            let dk: f64 = (0..s).map(|i| st[j][i] * k[i] as f64).sum();
            let delta = (v[j] as f64 - dk) * beta as f64;
            for i in 0..s {
                st[j][i] += k[i] as f64 * delta;
            }
            out[j] = (0..s).map(|i| st[j][i] * q[i] as f64).sum::<f64>() * scale as f64;
        }
        out
    }

    #[test]
    fn delta_rule_matches_plain_version() {
        let s = 20; // not a multiple of 8, so the tails run too
        let mut seed = 7u64;
        let mut rnd = || {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((seed >> 40) as f32 / (1u64 << 24) as f32) - 0.5
        };
        let mut st = vec![0f32; s * s];
        let mut st64 = vec![vec![0f64; s]; s];
        for _ in 0..12 {
            let mut q: Vec<f32> = (0..s).map(|_| rnd()).collect();
            let mut k: Vec<f32> = (0..s).map(|_| rnd()).collect();
            let v: Vec<f32> = (0..s).map(|_| rnd()).collect();
            l2norm(&mut q, 1e-6);
            l2norm(&mut k, 1e-6);
            let decay = decay(log_decay(rnd(), 0.3, -0.8));
            let b = beta(rnd() * 4.0);
            let mut out = vec![0f32; s];
            step(&mut st, &q, &k, &v, decay, b, 0.25, &mut out);
            let want = reference(&mut st64, &q, &k, &v, decay, b, 0.25);
            for (a, b) in out.iter().zip(&want) {
                assert!((*a as f64 - b).abs() < 1e-5, "{a} vs {b}");
            }
        }
    }

    #[test]
    fn convolution_continues_across_calls() {
        // the same rows convolved at once or split over calls give the same output
        let (cd, dc, t) = (5, 4, 7);
        let x: Vec<f32> = (0..t * cd).map(|i| ((i * 37 % 11) as f32 - 5.0) / 7.0).collect();
        let w: Vec<f32> = (0..dc * cd).map(|i| ((i * 13 % 7) as f32 - 3.0) / 5.0).collect();
        let mut h1 = vec![0f32; (dc - 1) * cd];
        let mut whole = vec![0f32; t * cd];
        conv_silu(&x, &mut h1, &w, dc, cd, &mut whole);
        for split in [1, 2, 3, 5] {
            let mut h2 = vec![0f32; (dc - 1) * cd];
            let mut parts = vec![0f32; t * cd];
            let (a, b) = parts.split_at_mut(split * cd);
            conv_silu(&x[..split * cd], &mut h2, &w, dc, cd, a);
            conv_silu(&x[split * cd..], &mut h2, &w, dc, cd, b);
            assert_eq!(parts, whole, "split at {split}");
            assert_eq!(h1, h2);
        }
        // the first output only sees the zero history and the first input's last tap
        for c in 0..cd {
            let want = silu_s(x[c] * w[(dc - 1) * cd + c]);
            assert_eq!(whole[c], want);
        }
    }

    #[test]
    fn saved_states_keep_the_first_point_when_asked() {
        let mut rs = RecState { data: vec![1.0; 4], snaps: Vec::new() };
        rs.save(10, true);
        rs.data[0] = 2.0;
        rs.save(20, true);
        rs.data[0] = 3.0;
        rs.save(30, true); // full: the first stays, the one after it goes
        assert_eq!(rs.snaps.iter().map(|s| s.0).collect::<Vec<_>>(), vec![10, 30]);
        assert_eq!(rs.saved(10).unwrap()[0], 1.0);
        assert_eq!(rs.saved(30).unwrap()[0], 3.0);
        rs.data[0] = 4.0;
        rs.save(40, false); // the oldest goes
        assert_eq!(rs.snaps.iter().map(|s| s.0).collect::<Vec<_>>(), vec![30, 40]);
        rs.data[0] = 5.0;
        rs.save(30, false); // the same point again is overwritten in place
        assert_eq!(rs.saved(30).unwrap()[0], 5.0);
        assert!(rs.saved(10).is_none());
    }

    #[test]
    fn l2norm_gives_unit_length() {
        let mut x = vec![3.0f32, 4.0, 0.0, 12.0];
        l2norm(&mut x, 0.0);
        let len: f32 = x.iter().map(|v| v * v).sum::<f32>().sqrt();
        assert!((len - 1.0).abs() < 1e-6);
        assert!((x[0] - 3.0 / 13.0).abs() < 1e-6);
    }
}
