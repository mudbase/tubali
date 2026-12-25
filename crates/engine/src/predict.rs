//! Guessing which experts coming layers will choose, and learning how far to trust the guess.
//!
//! At layer `l`, the router of layer `l + d`, applied to the current hidden state (normalized
//! with layer `l + d`'s norm weights), ranks the experts that layer is likely to choose. The
//! guess is good for the top ranks and poor further down, and it gets worse the further ahead
//! it looks. On IBM Granite 3.1 1B-A400M, the expert ranked first one layer ahead is chosen
//! 99% of the time, the one ranked ninth 30%; three layers ahead, the top four are still
//! chosen about 90% of the time.
//!
//! So the predictor counts, while the model runs, how often the expert at each rank and
//! distance is then really chosen, and the engine reads ahead only the experts whose chance
//! of being needed is above a threshold. Only predictions of experts that are not in memory
//! are counted: those are the ones a read ahead acts on, and they are less reliable than
//! average, because the experts that stay in memory are the popular ones. Reading further
//! ahead hides more of the disk's latency; reading only likely experts keeps wasted reads,
//! and the evictions they cause, low. Counting starts once the expert cache is full: while
//! it fills, popular experts are not in memory yet, and their easy predictions would make
//! the steady state look more predictable than it is.

use serde::Serialize;

/// Each count decays by this factor per new observation of its rank and distance, so the
/// estimates follow the model and workload as they change.
const DECAY: f32 = 0.995;
/// Weight of the starting guess, in observations.
const PRIOR_WEIGHT: f32 = 16.0;

pub struct Predictor {
    /// Layers ahead to predict.
    pub depth: usize,
    /// Read an expert ahead when its chance of being needed is at least this.
    pub threshold: f32,
    /// Ranks tracked per token and distance.
    pub width: usize,
    k: usize,
    /// [distance][rank] -> (times chosen, times predicted), decayed.
    cal: Vec<Vec<(f32, f32)>>,
    /// Predictions waiting for their layer: (row, distance, [(rank, expert)]).
    pending: Vec<Vec<(u32, u8, Vec<(u8, u16)>)>>,
}

#[derive(Clone, Debug, Serialize)]
pub struct PredictorSummary {
    pub depth: usize,
    pub threshold: f32,
    /// Estimated chance, in percent, that the expert at each rank is chosen, for 1..=depth layers ahead.
    pub chance_by_rank: Vec<Vec<u32>>,
}

impl Predictor {
    pub fn new(n_layer: usize, k: usize, depth: usize, threshold: f32) -> Predictor {
        let width = k + 2;
        Predictor {
            depth,
            threshold,
            width,
            k,
            cal: vec![vec![(0.0, 0.0); width]; depth + 1],
            pending: vec![Vec::new(); n_layer],
        }
    }

    fn prior(&self, dist: usize, rank: usize) -> f32 {
        let base = if rank < self.k / 2 {
            0.9
        } else if rank < self.k {
            0.6
        } else {
            0.2
        };
        base * (1.0 - 0.1 * (dist as f32 - 1.0)).max(0.5)
    }

    /// Estimated chance that the expert predicted at `rank`, `dist` layers ahead, is chosen.
    pub fn chance(&self, dist: usize, rank: usize) -> f32 {
        let (u, n) = self.cal[dist][rank];
        (u + self.prior(dist, rank) * PRIOR_WEIGHT) / (n + PRIOR_WEIGHT)
    }

    /// Forget predictions of an unfinished forward pass.
    pub fn begin(&mut self) {
        for p in &mut self.pending {
            p.clear();
        }
    }

    /// Keep predictions for `target` layer, made `dist` layers ahead for token `row`:
    /// (rank, expert) pairs, for the experts that were not in memory.
    pub fn record(&mut self, target: usize, row: usize, dist: usize, items: &[(usize, usize)]) {
        if items.is_empty() {
            return;
        }
        let v = items.iter().map(|&(r, e)| (r as u8, e as u16)).collect();
        self.pending[target].push((row as u32, dist as u8, v));
    }

    /// Compare the predictions made for `layer` with the experts each token chose:
    /// `chosen[row * k..(row + 1) * k]`. With `learn` false they are only dropped.
    pub fn score(&mut self, layer: usize, k: usize, chosen: &[(usize, f32)], learn: bool) {
        let pend = std::mem::take(&mut self.pending[layer]);
        for (row, dist, list) in pend.iter().filter(|_| learn) {
            let row = *row as usize;
            let Some(ch) = chosen.get(row * k..(row + 1) * k) else { continue };
            for &(rank, e) in list {
                let c = &mut self.cal[*dist as usize][rank as usize];
                c.0 *= DECAY;
                c.1 = c.1 * DECAY + 1.0;
                if ch.iter().any(|&(x, _)| x == e as usize) {
                    c.0 += 1.0;
                }
            }
        }
        self.pending[layer] = pend;
        self.pending[layer].clear();
    }

    pub fn summary(&self) -> PredictorSummary {
        PredictorSummary {
            depth: self.depth,
            threshold: self.threshold,
            chance_by_rank: (1..=self.depth)
                .map(|d| (0..self.width).map(|r| (100.0 * self.chance(d, r)).round() as u32).collect())
                .collect(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn learns_how_often_each_rank_is_right() {
        let mut p = Predictor::new(4, 2, 1, 0.8);
        assert!((p.chance(1, 0) - 0.9).abs() < 1e-6);
        // rank 0 always right, rank 1 never, rank 2 always
        for _ in 0..400 {
            p.begin();
            p.record(1, 0, 1, &[(0, 3), (1, 5), (2, 7), (3, 1)]);
            p.score(1, 2, &[(3, 0.5), (7, 0.5)], true);
        }
        assert!(p.chance(1, 0) > 0.97);
        assert!(p.chance(1, 1) < 0.08);
        assert!(p.chance(1, 2) > 0.9);
        assert!(p.chance(1, 3) < 0.08);
        // predictions for other layers are not scored against this one
        p.record(2, 0, 1, &[(0, 9)]);
        p.score(1, 2, &[(9, 1.0), (3, 0.0)], true);
        assert_eq!(p.pending[2].len(), 1);
        // not learning: the prediction is dropped and nothing changes
        let before = p.chance(1, 0);
        p.score(2, 2, &[(1, 1.0), (2, 0.0)], false);
        assert!(p.pending[2].is_empty());
        assert_eq!(p.chance(1, 0), before);
    }
}
