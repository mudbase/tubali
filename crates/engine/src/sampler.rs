//! Turning logits into the next token.

use serde::{Deserialize, Serialize};

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SamplingParams {
    /// 0 means greedy (always the most likely token).
    pub temperature: f32,
    pub top_k: usize,
    pub top_p: f32,
    pub min_p: f32,
    pub repeat_penalty: f32,
    pub presence_penalty: f32,
    pub frequency_penalty: f32,
    pub repeat_last_n: usize,
    pub seed: u64,
}

impl Default for SamplingParams {
    fn default() -> Self {
        SamplingParams {
            temperature: 0.7,
            top_k: 40,
            top_p: 0.95,
            min_p: 0.05,
            repeat_penalty: 1.0,
            presence_penalty: 0.0,
            frequency_penalty: 0.0,
            repeat_last_n: 64,
            seed: 0,
        }
    }
}

impl SamplingParams {
    pub fn greedy() -> Self {
        SamplingParams { temperature: 0.0, ..Default::default() }
    }
}

pub struct Sampler {
    pub params: SamplingParams,
    state: u64,
}

impl Sampler {
    pub fn new(params: SamplingParams) -> Sampler {
        let seed = if params.seed == 0 {
            std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_nanos() as u64).unwrap_or(1)
                | 1
        } else {
            params.seed
        };
        Sampler { params, state: seed }
    }

    fn next_f32(&mut self) -> f32 {
        // splitmix64
        self.state = self.state.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^= z >> 31;
        (z >> 40) as f32 / (1u64 << 24) as f32
    }

    /// The distribution the next token is drawn from: penalties, temperature, top-k, min-p
    /// and top-p applied, in that order.
    fn dist(&self, logits: &mut [f32], history: &[u32]) -> Dist {
        let p = &self.params;
        if p.repeat_penalty != 1.0 || p.presence_penalty != 0.0 || p.frequency_penalty != 0.0 {
            let start = history.len().saturating_sub(p.repeat_last_n);
            let mut counts: std::collections::HashMap<u32, u32> = Default::default();
            for &t in &history[start..] {
                *counts.entry(t).or_default() += 1;
            }
            for (&t, &c) in &counts {
                if let Some(l) = logits.get_mut(t as usize) {
                    if p.repeat_penalty != 1.0 {
                        *l = if *l > 0.0 { *l / p.repeat_penalty } else { *l * p.repeat_penalty };
                    }
                    *l -= p.presence_penalty + p.frequency_penalty * c as f32;
                }
            }
        }
        if p.temperature <= 0.0 {
            return Dist::Greedy(argmax(logits));
        }
        let mut cand: Vec<(u32, f32)> = logits.iter().enumerate().map(|(i, &l)| (i as u32, l)).collect();
        let k = if p.top_k == 0 { cand.len() } else { p.top_k.min(cand.len()) };
        if k < cand.len() {
            cand.select_nth_unstable_by(k - 1, |a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
            cand.truncate(k);
        }
        cand.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
        let max = cand[0].1;
        let mut probs: Vec<f32> = cand.iter().map(|c| ((c.1 - max) / p.temperature).exp()).collect();
        let sum: f32 = probs.iter().sum();
        probs.iter_mut().for_each(|x| *x /= sum);
        if p.min_p > 0.0 {
            let cut = probs[0] * p.min_p;
            let n = probs.iter().take_while(|&&x| x >= cut).count().max(1);
            probs.truncate(n);
            cand.truncate(n);
        }
        if p.top_p < 1.0 {
            let mut acc = 0.0;
            let mut n = probs.len();
            for (i, &x) in probs.iter().enumerate() {
                acc += x;
                if acc >= p.top_p {
                    n = i + 1;
                    break;
                }
            }
            probs.truncate(n);
            cand.truncate(n);
        }
        Dist::Probs { tokens: cand.into_iter().map(|c| c.0).collect(), probs }
    }

    /// Draw from `probs` (not necessarily summing to 1); entries of 0 are never drawn.
    fn draw(&mut self, tokens: &[u32], probs: &[f32]) -> u32 {
        let total: f32 = probs.iter().sum();
        let mut r = self.next_f32() * total;
        let mut last = tokens[0];
        for (i, &x) in probs.iter().enumerate() {
            if x > 0.0 {
                last = tokens[i];
                r -= x;
                if r <= 0.0 {
                    return tokens[i];
                }
            }
        }
        last
    }

    pub fn sample(&mut self, logits: &mut [f32], history: &[u32]) -> u32 {
        match self.dist(logits, history) {
            Dist::Greedy(t) => t,
            Dist::Probs { tokens, probs } => self.draw(&tokens, &probs),
        }
    }

    /// Check a guessed next token against the model's logits. Returns the token to emit and
    /// whether it is the guess. Greedy: the guess is kept when it is the most likely token.
    /// Sampling: it is kept with its probability; if not, the token is drawn from the other
    /// tokens' probabilities. Either way the emitted token has exactly the distribution that
    /// [`Sampler::sample`] would give, so guessing changes speed, not output.
    pub fn verify(&mut self, logits: &mut [f32], history: &[u32], guess: u32) -> (u32, bool) {
        match self.dist(logits, history) {
            Dist::Greedy(t) => (t, t == guess),
            Dist::Probs { tokens, mut probs } => {
                let total: f32 = probs.iter().sum();
                let gi = tokens.iter().position(|&t| t == guess);
                let pg = gi.map(|i| probs[i] / total).unwrap_or(0.0);
                if pg > 0.0 && self.next_f32() < pg {
                    return (guess, true);
                }
                if let Some(i) = gi {
                    probs[i] = 0.0;
                }
                if probs.iter().all(|&x| x <= 0.0) {
                    return (guess, true);
                }
                (self.draw(&tokens, &probs), false)
            }
        }
    }
}

enum Dist {
    Greedy(u32),
    Probs { tokens: Vec<u32>, probs: Vec<f32> },
}

pub fn argmax(v: &[f32]) -> u32 {
    let mut best = 0;
    for (i, &x) in v.iter().enumerate() {
        if x > v[best] {
            best = i;
        }
    }
    best as u32
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn greedy_and_seeded() {
        let mut s = Sampler::new(SamplingParams::greedy());
        let mut l = vec![0.1, 3.0, -1.0, 2.9];
        assert_eq!(s.sample(&mut l, &[]), 1);
        let params =
            SamplingParams { seed: 7, temperature: 1.0, top_k: 0, top_p: 1.0, min_p: 0.0, ..Default::default() };
        let a: Vec<u32> = {
            let mut s = Sampler::new(params.clone());
            (0..20).map(|_| s.sample(&mut vec![0.0, 0.5, 1.0, 0.2], &[])).collect()
        };
        let b: Vec<u32> = {
            let mut s = Sampler::new(params);
            (0..20).map(|_| s.sample(&mut vec![0.0, 0.5, 1.0, 0.2], &[])).collect()
        };
        assert_eq!(a, b);
        assert!(a.iter().any(|&x| x != a[0]));
    }

    #[test]
    fn verify_keeps_the_distribution() {
        // Whatever is guessed, the emitted tokens follow the sampling distribution.
        let params =
            SamplingParams { seed: 11, temperature: 1.0, top_k: 0, top_p: 1.0, min_p: 0.0, ..Default::default() };
        let logits = [0.0f32, 1.0, 2.0, 0.5];
        let z: f32 = logits.iter().map(|l| l.exp()).sum();
        let want: Vec<f32> = logits.iter().map(|l| l.exp() / z).collect();
        for guess in 0..4u32 {
            let mut s = Sampler::new(params.clone());
            let n = 200_000;
            let mut counts = [0usize; 4];
            let mut kept = 0;
            for _ in 0..n {
                let (t, ok) = s.verify(&mut logits.clone(), &[], guess);
                counts[t as usize] += 1;
                kept += ok as usize;
                assert_eq!(ok, t == guess);
            }
            for i in 0..4 {
                let got = counts[i] as f32 / n as f32;
                assert!((got - want[i]).abs() < 0.005, "guess {guess}: token {i} {got} vs {}", want[i]);
            }
            assert!((kept as f32 / n as f32 - want[guess as usize]).abs() < 0.005);
        }
        // greedy: kept only when it is the argmax
        let mut g = Sampler::new(SamplingParams::greedy());
        assert_eq!(g.verify(&mut logits.clone(), &[], 2), (2, true));
        assert_eq!(g.verify(&mut logits.clone(), &[], 1), (2, false));
    }
}
