//! Speculative decoding with a draft model: a small model of the same family proposes the
//! next few tokens, and the large model checks them all in one step (see `spec.rs` for why
//! that is cheap on a CPU, and for how kept tokens keep the large model's distribution).
//!
//! The draft model keeps its own sequence in step with the large model's text: before each
//! proposal it drops whatever the large model did not keep and reads what it added. It runs
//! on the large model's threads, one after the other.

use crate::engine::{BatchItem, Engine, Logits, Sequence};
use crate::{Error, Result};

pub struct Drafter {
    engine: Engine,
    seq: Option<Sequence>,
    /// Stop proposing when the draft model's best token is less likely than this.
    pub p_min: f32,
    /// Seconds per draft token, measured (to weigh drafting against what it saves).
    secs_per_token: f32,
}

impl Drafter {
    /// `engine` must read text the way the large model does (the same vocabulary).
    pub fn new(engine: Engine, main: &Engine, p_min: f32) -> Result<Drafter> {
        if engine.cfg.has_recurrent() || main.cfg.has_recurrent() {
            // rejected guesses would need the recurrent state from before them
            return Err(Error::Unsupported(
                "a draft model with a model that has recurrent (linear-attention) layers".into(),
            ));
        }
        let (a, b) = (&engine.tokenizer, &main.tokenizer);
        let n = a.vocab_size().min(b.vocab_size());
        let differ = a.vocab_size().abs_diff(b.vocab_size()) > 128
            || (0..n).step_by(97).chain([n - 1]).any(|t| a.token_text(t as u32) != b.token_text(t as u32));
        if differ {
            return Err(Error::Unsupported("the draft model's vocabulary differs from the model's".into()));
        }
        Ok(Drafter { engine, seq: None, p_min: p_min.clamp(0.0, 1.0), secs_per_token: 0.0 })
    }

    /// Cost of one draft token relative to `step_secs`, a one-token step of the large model.
    pub fn relative_cost(&self, step_secs: f32) -> f32 {
        if step_secs > 0.0 && self.secs_per_token > 0.0 {
            self.secs_per_token / step_secs
        } else {
            0.15
        }
    }

    /// Forget the current text (a new generation starts).
    pub fn reset(&mut self) {
        self.seq = None;
    }

    /// Up to `max` tokens the draft model expects after `text` (the large model's tokens,
    /// including the one chosen but not yet run). Greedy; stops early when unsure.
    pub fn propose(&mut self, text: &[u32], max: usize, capacity: usize) -> Result<Vec<u32>> {
        if max == 0 || text.is_empty() {
            return Ok(Vec::new());
        }
        let t0 = std::time::Instant::now();
        let fits = |s: &Sequence| s.capacity() >= capacity;
        if !self.seq.as_ref().is_some_and(fits) {
            self.seq = Some(self.engine.new_sequence(capacity)?);
        }
        let seq = self.seq.as_mut().unwrap();
        // keep what both agree on, read the rest (at least the last token, for its logits)
        let common = seq.tokens.iter().zip(text).take_while(|(a, b)| a == b).count().min(text.len() - 1);
        seq.truncate(common);
        let room = seq.remaining();
        if room < text.len() - common + max {
            return Ok(Vec::new());
        }
        let mb = self.engine.max_batch();
        let mut logits = Vec::new();
        let mut i = common;
        while i < text.len() {
            let j = (i + mb).min(text.len());
            let mut out = self.engine.forward(&mut [BatchItem {
                seq,
                tokens: &text[i..j],
                logits: Logits::last_if(j == text.len()),
            }])?;
            if j == text.len() {
                logits = out.pop().unwrap_or_default();
            }
            i = j;
        }
        let mut draft = Vec::with_capacity(max);
        let mut ran = 0usize;
        loop {
            let (best, p) = top_prob(&logits);
            if p < self.p_min {
                break;
            }
            draft.push(best);
            if draft.len() >= max || self.engine.tokenizer.is_eog(best) {
                break;
            }
            let mut out = self.engine.forward(&mut [BatchItem { seq, tokens: &[best], logits: Logits::Last }])?;
            ran += 1;
            logits = out.pop().unwrap_or_default();
        }
        if ran > 0 {
            let per = t0.elapsed().as_secs_f32() / (ran + 1) as f32;
            self.secs_per_token = if self.secs_per_token == 0.0 { per } else { 0.8 * self.secs_per_token + 0.2 * per };
        }
        Ok(draft)
    }
}

/// The most likely token and its probability.
fn top_prob(logits: &[f32]) -> (u32, f32) {
    let best = crate::sampler::argmax(logits);
    let m = logits[best as usize];
    let sum: f32 = logits.iter().map(|&x| (x - m).exp()).sum();
    (best, 1.0 / sum)
}

#[cfg(test)]
mod tests {
    #[test]
    fn top_prob_is_the_softmax_maximum() {
        let (t, p) = super::top_prob(&[0.0, 2.0, 1.0]);
        assert_eq!(t, 1);
        let e: f32 = [0.0f32, 2.0, 1.0].iter().map(|x| x.exp()).sum();
        assert!((p - 2f32.exp() / e).abs() < 1e-6);
    }
}
