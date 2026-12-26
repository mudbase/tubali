//! Prompt caching: the KV of finished requests, kept so a request that starts the same
//! way (a system prompt, the earlier turns of a chat) skips reading that part again.
//!
//! Entries belong to one tenant and are only reused for that tenant: a shared cache
//! would let one customer learn from response times what another one sent.
//!
//! Reusing an entry copies the matching part of its KV into the new request's own
//! sequence, so the entry stays available to others. The kernels give the same bits
//! whatever else is in a batch, so a cached prefix holds exactly the values reading the
//! prompt again would give.

use std::time::Instant;
use tubali_engine::{Engine, Sequence};

struct Entry {
    tenant: String,
    seq: Sequence,
    used: Instant,
}

pub struct PrefixCache {
    entries: Vec<Entry>,
    max_entries: usize,
    min_tokens: usize,
}

/// How many tokens `a` and `b` share at their start, at most `limit`.
fn common_start(a: &[u32], b: &[u32], limit: usize) -> usize {
    a.iter().zip(b).take(limit).take_while(|(x, y)| x == y).count()
}

/// A usable entry: its index and how many prompt tokens it covers.
pub struct Hit {
    index: usize,
    pub tokens: usize,
}

impl PrefixCache {
    /// Keep up to `max_entries` sequences (0 turns caching off); reuse prefixes of at
    /// least `min_tokens` tokens.
    pub fn new(max_entries: usize, min_tokens: usize) -> PrefixCache {
        PrefixCache { entries: Vec::new(), max_entries, min_tokens: min_tokens.max(1) }
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Tokens held in all entries.
    pub fn tokens(&self) -> usize {
        self.entries.iter().map(|e| e.seq.pos).sum()
    }

    /// The entry of `tenant` sharing the longest start with `prompt`. At least one prompt
    /// token is always left to read, for the logits of the next token.
    pub fn find(&self, tenant: &str, prompt: &[u32]) -> Option<Hit> {
        let limit = prompt.len().saturating_sub(1);
        let mut best: Option<Hit> = None;
        for (i, e) in self.entries.iter().enumerate() {
            if e.tenant != tenant {
                continue;
            }
            let n = common_start(&e.seq.tokens[..e.seq.pos.min(e.seq.tokens.len())], prompt, limit);
            // a model with recurrent layers can only resume at the points it saved
            let n = e.seq.share_len(n);
            if n >= self.min_tokens && best.as_ref().map_or(true, |b| n > b.tokens) {
                best = Some(Hit { index: i, tokens: n });
            }
        }
        best
    }

    /// Copy the hit's KV into `seq` (which must be empty).
    pub fn apply(&mut self, hit: &Hit, seq: &mut Sequence) {
        let e = &mut self.entries[hit.index];
        seq.copy_prefix(&e.seq, hit.tokens);
        e.used = Instant::now();
    }

    /// Drop the least recently used entry, except `keep`. Returns false if there was none.
    /// When the dropped entry sits before `keep`, `keep` moves down by one.
    pub fn evict(&mut self, keep: Option<&mut Hit>) -> bool {
        let k = keep.as_ref().map(|h| h.index);
        let Some(i) = (0..self.entries.len()).filter(|&i| Some(i) != k).min_by_key(|&i| self.entries[i].used) else {
            return false;
        };
        self.entries.remove(i);
        if let Some(h) = keep {
            if i < h.index {
                h.index -= 1;
            }
        }
        true
    }

    /// Keep a finished request's sequence. Entries it extends are dropped; a sequence
    /// reserved for many more tokens than it holds is first copied into one that fits.
    pub fn insert(&mut self, engine: &Engine, tenant: &str, seq: Sequence) {
        if self.max_entries == 0 || seq.pos < self.min_tokens {
            return;
        }
        let held = &seq.tokens[..seq.pos];
        self.entries.retain(|e| e.tenant != tenant || !held.starts_with(&e.seq.tokens[..e.seq.pos]));
        let seq = if seq.capacity() > seq.pos + seq.pos / 4 + 16 {
            match engine.new_sequence(seq.pos) {
                Ok(mut small) => {
                    small.copy_prefix(&seq, seq.pos);
                    small
                }
                Err(_) => seq,
            }
        } else {
            seq
        };
        self.entries.push(Entry { tenant: tenant.to_string(), seq, used: Instant::now() });
        while self.entries.len() > self.max_entries {
            self.evict(None);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::common_start;

    #[test]
    fn common_start_stops_at_the_first_difference_and_the_limit() {
        assert_eq!(common_start(&[1, 2, 3, 4], &[1, 2, 9, 4], 10), 2);
        assert_eq!(common_start(&[1, 2, 3], &[1, 2, 3, 4, 5], 10), 3);
        assert_eq!(common_start(&[1, 2, 3, 4, 5], &[1, 2, 3, 4, 5], 4), 4);
        assert_eq!(common_start(&[], &[1], 10), 0);
    }
}
