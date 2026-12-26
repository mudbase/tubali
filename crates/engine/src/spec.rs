//! Speculative decoding by looking up earlier text.
//!
//! On a CPU a generation step spends most of its time reading weights, so running a few more
//! tokens through the same step costs much less than running them one by one. When the text so
//! far suggests what comes next (an answer quoting its prompt, a rewrite or translation that
//! keeps most words, repeated JSON keys, code), the engine guesses several tokens: it finds the
//! last few tokens earlier in the text and takes what followed them there. It runs the current
//! token and the guesses in one step, keeps the guesses the model agrees with, and adds the
//! model's own next token. A rejected guess costs part of a step; an accepted one saves a step.
//!
//! The output is what decoding one token at a time gives. With greedy decoding it is the same
//! token for token, because Tubali's batch kernels give bit-identical logits for a token whether
//! it runs alone or with others. With sampling the guesses are checked so that every emitted
//! token keeps exactly its sampling distribution ([`crate::Sampler::verify`]).

use serde::{Deserialize, Serialize};

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default)]
pub struct SpecOptions {
    /// Most tokens to guess in one step; 0 turns guessing off.
    pub max_draft: usize,
    /// Shortest run of tokens that must repeat before its continuation is used as a guess.
    pub min_ngram: usize,
    /// Longest run of tokens looked up (longer runs are tried first).
    pub max_ngram: usize,
}

impl Default for SpecOptions {
    fn default() -> Self {
        SpecOptions { max_draft: 8, min_ngram: 3, max_ngram: 4 }
    }
}

/// The tokens that followed the most recent earlier occurrence of the text's last `n` tokens,
/// trying the longest `n` first, at most `max` of them. Empty when nothing repeats.
pub fn lookup(text: &[u32], o: &SpecOptions, max: usize) -> Vec<u32> {
    let len = text.len();
    if max == 0 || o.min_ngram == 0 {
        return Vec::new();
    }
    for n in (o.min_ngram..=o.max_ngram.max(o.min_ngram)).rev() {
        if len <= n {
            continue;
        }
        let pat = &text[len - n..];
        // the most recent earlier start, so the guess follows the latest context
        for start in (0..len - n).rev() {
            if &text[start..start + n] == pat {
                let from = start + n;
                let to = (from + max).min(len);
                if from < to {
                    return text[from..to].to_vec();
                }
            }
        }
    }
    Vec::new()
}

/// How long model steps take, by how many tokens they run. Measured while running, so the
/// planner knows what an extra token costs on this machine with this model: little on a dense
/// model, more on a mixture-of-experts model, whose extra tokens bring their own experts.
#[derive(Clone, Debug)]
pub struct StepCosts {
    secs: Vec<f32>,
}

impl StepCosts {
    pub fn new(max_tokens: usize) -> StepCosts {
        StepCosts { secs: vec![0.0; max_tokens + 2] }
    }
    /// Record a step that ran `tokens` tokens in `secs` seconds.
    pub fn record(&mut self, tokens: usize, secs: f64) {
        if let Some(c) = self.secs.get_mut(tokens) {
            *c = if *c == 0.0 { secs as f32 } else { 0.9 * *c + 0.1 * secs as f32 };
        }
    }
    /// Seconds of a one-token step, once measured.
    pub fn one_step(&self) -> f32 {
        self.secs.get(1).copied().unwrap_or(0.0)
    }

    /// Cost of a step with `tokens` tokens relative to a step with one. Until both are
    /// measured, assume each extra token costs 0.3 of a step: low enough that guessing is
    /// tried, and then measured, wherever guesses are often kept.
    fn relative(&self, tokens: usize) -> f32 {
        let one = self.secs[1];
        match self.secs.get(tokens) {
            Some(&c) if c > 0.0 && one > 0.0 => c / one,
            _ => 1.0 + 0.3 * (tokens.saturating_sub(1)) as f32,
        }
    }
}

/// Decides how many tokens to guess: the number expected to give the most tokens per second,
/// from how often guesses are kept and what bigger steps cost on this machine. It keeps learning
/// how often guesses would be kept while it is not guessing, by checking guesses it did not run
/// against the tokens the model then picks. So it stops guessing on text that does not repeat
/// without paying to find out, and starts again when the text starts repeating.
#[derive(Clone, Debug)]
pub struct DraftPlanner {
    max: usize,
    /// Chance the first guessed token is kept.
    first: f32,
    /// Chance a guessed token is kept when the one before it was.
    next: f32,
    /// Guesses that were not run, checked against the tokens the model picks.
    shadow: Vec<u32>,
    shadow_at: usize,
}

impl DraftPlanner {
    pub fn new(max: usize) -> DraftPlanner {
        DraftPlanner { max, first: 0.3, next: 0.8, shadow: Vec::new(), shadow_at: 0 }
    }
    /// (chance the first guess is kept, chance a later guess is kept when the one before was)
    pub fn keep_rates(&self) -> (f32, f32) {
        (self.first, self.next)
    }
    /// Most tokens to guess this step (0: none).
    pub fn plan(&self, costs: &StepCosts) -> usize {
        self.plan_with(costs, 0.0)
    }

    /// [`DraftPlanner::plan`] when making each guess costs `extra` of a one-token step
    /// (a draft model's step).
    pub fn plan_with(&self, costs: &StepCosts, extra: f32) -> usize {
        if self.max == 0 {
            return 0;
        }
        // expected tokens from a step with k guesses: 1 + first * (1 + next + ... + next^(k-1))
        let (mut best_k, mut best) = (0, 1.02f32);
        let (mut expect, mut p) = (1.0f32, self.first);
        for k in 1..=self.max {
            expect += p;
            let rate = expect / (costs.relative(k + 1) + extra * k as f32);
            if rate > best {
                best = rate;
                best_k = k;
            }
            p *= self.next;
        }
        best_k
    }
    fn learn(&mut self, pos: usize, kept: bool) {
        let x = if kept { 1.0 } else { 0.0 };
        if pos == 0 {
            self.first = 0.9 * self.first + 0.1 * x;
        } else {
            self.next = 0.9 * self.next + 0.1 * x;
        }
    }
    /// After a step that ran `drafted` guesses and kept `kept`: each kept guess counts as kept
    /// and the first rejected one as rejected (the ones after it were never really tried).
    pub fn record(&mut self, drafted: usize, kept: usize) {
        for i in 0..(kept + 1).min(drafted) {
            self.learn(i, i < kept);
        }
        self.shadow_at = self.shadow.len();
    }
    /// Whether guesses that were not run are still being checked.
    pub fn watching(&self) -> bool {
        self.shadow_at < self.shadow.len()
    }
    /// Guesses found but not run: check them against the tokens the model picks next.
    pub fn watch(&mut self, draft: Vec<u32>) {
        if !self.watching() {
            self.shadow = draft;
            self.shadow_at = 0;
        }
    }
    /// The model picked `tok` in a step without guesses.
    pub fn observe(&mut self, tok: u32) {
        if self.watching() {
            let ok = self.shadow[self.shadow_at] == tok;
            self.learn(self.shadow_at, ok);
            self.shadow_at = if ok { self.shadow_at + 1 } else { self.shadow.len() };
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn looks_up_the_latest_continuation() {
        let o = SpecOptions::default();
        // "a b c d | x b c d" -> after "b c d" came "x" (the latest occurrence before the end is at 1)
        let text = [1, 2, 3, 4, 9, 2, 3, 4];
        assert_eq!(lookup(&text, &o, 3), vec![9, 2, 3]);
        // nothing repeats
        assert!(lookup(&[1, 2, 3, 4, 5], &o, 4).is_empty());
        // a 2-token match when no longer one exists (if 2 is allowed)
        let text = [7, 8, 5, 6, 1, 7, 8];
        assert!(lookup(&text, &o, 2).is_empty());
        let o2 = SpecOptions { min_ngram: 2, ..o.clone() };
        assert_eq!(lookup(&text, &o2, 2), vec![5, 6]);
        // never past the end of the text
        let text = [1, 2, 1, 2];
        assert_eq!(lookup(&text, &o2, 8), vec![1, 2]);
        assert!(lookup(&text, &o2, 0).is_empty());
    }

    #[test]
    fn guesses_only_when_it_pays() {
        // a mixture-of-experts-like cost: each extra token costs 0.4 of a step
        let mut c = StepCosts::new(8);
        for t in 1..=9 {
            c.record(t, 0.010 * (1.0 + 0.4 * (t - 1) as f64));
        }
        let mut p = DraftPlanner::new(8);
        // often kept: guess several
        for _ in 0..50 {
            p.record(4, 4);
        }
        assert!(p.plan(&c) >= 3);
        // rarely kept: stop guessing
        for _ in 0..50 {
            p.record(2, 0);
        }
        assert_eq!(p.plan(&c), 0);
        // guesses that were not run but turn out right bring guessing back
        for _ in 0..30 {
            p.watch(vec![7, 8, 9]);
            for t in [7, 8, 9] {
                p.observe(t);
            }
        }
        assert!(p.plan(&c) >= 2);
        // and ones that turn out wrong stop it again
        for _ in 0..50 {
            p.watch(vec![7, 8]);
            p.observe(1);
        }
        assert_eq!(p.plan(&c), 0);
        // nearly free extra tokens (a dense model): even modest keep rates pay
        let mut cheap = StepCosts::new(8);
        for t in 1..=9 {
            cheap.record(t, 0.010 * (1.0 + 0.05 * (t - 1) as f64));
        }
        let mut q = DraftPlanner::new(8);
        for _ in 0..50 {
            q.record(4, 3);
            q.record(4, 0);
        }
        assert!(q.plan(&cheap) >= 2);
    }
}
