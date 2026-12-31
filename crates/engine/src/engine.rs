//! Loading, memory planning and the forward pass.

use crate::attn::{self, AttnShape, QVec};
use crate::config::{Config, Gating, Glu, QkNorm};
use crate::delta::{self, RecState};
use crate::experts::{CacheOptions, CacheStats, ExpertCache, ExpertView, Policy};
use crate::governor::{Governor, GovernorOptions};
use crate::kv::{KvCache, KvType};
use crate::math;
use crate::predict::{Predictor, PredictorSummary};
use crate::rope::{self, RopeTable};
use crate::sampler::Sampler;
use crate::weights::{self, ExpertBias, Ffn, LoadMode, Mixer, Tensor, Weights};
use crate::{fmt_bytes, Error, Result};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::time::Instant;
use tubali_core::aligned::F32Buf;
use tubali_core::gguf::Gguf;
use tubali_core::pool::{PoolOptions, SyncPtr, ThreadPool};
use tubali_core::quant::{self, act_kind, act_row_bytes, gemm, gemm_rows, Act, ActKind, QMat};
use tubali_core::sys::IoPriority;
use tubali_tokenizer::Tokenizer;

#[derive(Clone, Debug)]
pub struct EngineOptions {
    pub threads: usize,
    /// `None` picks: everything in RAM if it fits the budget, else stream experts.
    pub load_mode: Option<LoadMode>,
    /// Total memory for weights, KV cache, buffers and expert cache. `None`: free memory minus `reserve`.
    pub mem_budget: Option<u64>,
    /// Memory to leave free for other programs when the budget is automatic.
    pub reserve: u64,
    /// Use exactly this many expert slots (for experiments). Implies streaming.
    pub cache_slots: Option<usize>,
    /// Tokens of KV cache to reserve across all sequences.
    pub kv_tokens: usize,
    /// Most sequences alive at once (0: unknown). Sliding-window layers keep a bounded
    /// ring per sequence, so knowing this lets the KV reservation shrink for such models.
    pub max_seqs: usize,
    /// How keys and values are stored (f16, or 8-bit for about half the memory).
    pub kv_type: KvType,
    /// Most sequences with a recurrent state (models with linear-attention layers, such
    /// as Qwen3.5) to reserve memory for: each holds its state and a saved copy whatever
    /// its length (tens of MB on large models). Sequences past this wait, and cached
    /// prompts make way for them.
    pub recurrent_seqs: usize,
    /// Largest number of tokens one forward call may take.
    pub max_batch: usize,
    pub io_threads: usize,
    /// Reader threads kept for reads compute is waiting for.
    pub demand_threads: usize,
    pub direct_io: bool,
    pub policy: Policy,
    pub io_priority: IoPriority,
    pub prefetch: bool,
    /// Guessing several tokens per step from earlier text (speculative decoding).
    pub spec: crate::spec::SpecOptions,
    /// Layers ahead to predict and read experts for.
    pub prefetch_depth: usize,
    /// Read an expert ahead when the learned chance that it is needed is at least this.
    pub prefetch_threshold: f32,
    pub prefetch_inflight: usize,
    pub prefetch_rate: u64,
    pub io_rate: u64,
    pub cpu_nice: i32,
    pub batch_sched: bool,
    pub spin_iters: u32,
    /// Watch memory and I/O pressure and give memory back when the machine needs it.
    pub adaptive: Option<GovernorOptions>,
}

impl Default for EngineOptions {
    fn default() -> Self {
        EngineOptions {
            threads: tubali_core::pool::default_threads(),
            load_mode: None,
            mem_budget: None,
            reserve: 1 << 30,
            cache_slots: None,
            kv_tokens: 4096,
            max_seqs: 0,
            kv_type: KvType::F16,
            recurrent_seqs: 4,
            max_batch: 256,
            io_threads: 8,
            demand_threads: 3,
            direct_io: true,
            policy: Policy::Crf,
            io_priority: IoPriority::Low,
            prefetch: true,
            spec: crate::spec::SpecOptions::default(),
            prefetch_depth: 3,
            prefetch_threshold: 0.8,
            prefetch_inflight: 16,
            prefetch_rate: 0,
            io_rate: 0,
            cpu_nice: 0,
            batch_sched: false,
            spin_iters: 20_000,
            adaptive: None,
        }
    }
}

/// How the budget was split.
#[derive(Clone, Debug, serde::Serialize)]
pub struct MemoryPlan {
    pub mode: LoadMode,
    pub budget: u64,
    pub model_bytes: u64,
    pub trunk_bytes: u64,
    pub expert_bytes: u64,
    pub kv_bytes: u64,
    pub scratch_bytes: u64,
    pub overhead_bytes: u64,
    pub cache_bytes: u64,
    pub slots: usize,
    pub slot_bytes: usize,
    pub experts_total: usize,
}

impl MemoryPlan {
    pub fn describe(&self) -> String {
        match self.mode {
            LoadMode::Stream => format!(
                "budget {}: trunk {} + KV {} + buffers {} + expert cache {} ({} slots of {}, {:.1}% of {} experts)",
                fmt_bytes(self.budget),
                fmt_bytes(self.trunk_bytes),
                fmt_bytes(self.kv_bytes),
                fmt_bytes(self.scratch_bytes + self.overhead_bytes),
                fmt_bytes(self.cache_bytes),
                self.slots,
                fmt_bytes(self.slot_bytes as u64),
                100.0 * self.slots as f64 / self.experts_total.max(1) as f64,
                self.experts_total
            ),
            LoadMode::Ram => {
                let in_ram = self.trunk_bytes + self.expert_bytes;
                // Gemma 4's per-layer embeddings stay on disk, a row per token
                let on_disk = self.model_bytes.saturating_sub(in_ram);
                let disk = if on_disk > (16 << 20) {
                    format!(" ({} of per-layer embeddings read from disk as needed)", fmt_bytes(on_disk))
                } else {
                    String::new()
                };
                format!(
                    "all {} of weights in RAM{disk}, KV {}, buffers {} (budget {})",
                    fmt_bytes(if on_disk > (16 << 20) { in_ram } else { self.model_bytes }),
                    fmt_bytes(self.kv_bytes),
                    fmt_bytes(self.scratch_bytes + self.overhead_bytes),
                    fmt_bytes(self.budget)
                )
            }
            LoadMode::Mmap => format!(
                "{} of weights mapped from disk (the OS decides what stays in memory), KV {}",
                fmt_bytes(self.model_bytes),
                fmt_bytes(self.kv_bytes)
            ),
        }
    }
}

#[derive(Clone, Debug, Default, serde::Serialize)]
pub struct EngineStats {
    pub forward_calls: u64,
    pub tokens: u64,
    pub forward_seconds: f64,
    /// Experts the next-layer predictor got right / experts actually used, over predicted layers.
    pub predicted_hits: u64,
    pub predicted_needed: u64,
}

#[derive(Clone, Debug, Default, serde::Serialize)]
pub struct GenerationStats {
    pub prompt_tokens: usize,
    pub generated_tokens: usize,
    pub prefill_seconds: f64,
    pub decode_seconds: f64,
    /// Model steps after the prompt (each emits one token, or several when guesses are kept).
    pub decode_steps: usize,
    /// Guessed tokens checked, and how many of them the model agreed with.
    pub drafted: usize,
    pub accepted: usize,
}

impl GenerationStats {
    pub fn prefill_tps(&self) -> f64 {
        self.prompt_tokens as f64 / self.prefill_seconds.max(1e-9)
    }
    /// The decode window starts at the first generated token and covers one model step for
    /// each generated token, so the rate is tokens over that time.
    pub fn decode_tps(&self) -> f64 {
        self.generated_tokens as f64 / self.decode_seconds.max(1e-9)
    }
}

/// A sequence's state: its KV cache, the recurrent state of any Gated DeltaNet layers,
/// and how far it has got.
pub struct Sequence {
    pub kv: KvCache,
    pub rs: Option<RecState>,
    /// Positions to save the recurrent state at as the prompt is read (where later prompts
    /// are likely to part from this one: the start of a chat message). Empty: after each
    /// call that reads several tokens.
    pub save_at: Vec<usize>,
    pub pos: usize,
    pub tokens: Vec<u32>,
    reserved: u64,
    ledger: Arc<AtomicU64>,
}

impl Sequence {
    pub fn capacity(&self) -> usize {
        self.kv.max_tokens
    }
    pub fn remaining(&self) -> usize {
        self.kv.max_tokens - self.pos
    }
    /// Whether [`Sequence::copy_prefix`] can take the first `n` tokens of this sequence
    /// (a sliding-window layer keeps only its recent positions; a recurrent state exists
    /// only after all the tokens run and after the saved point).
    pub fn can_share_prefix(&self, n: usize) -> bool {
        n <= self.pos
            && self.kv.can_copy_prefix(n)
            && self.rs.as_ref().is_none_or(|rs| n == self.pos || rs.saved(n).is_some())
    }
    /// The most of the first `n` tokens [`Sequence::copy_prefix`] can take (0: none).
    pub fn share_len(&self, n: usize) -> usize {
        let n = n.min(self.pos);
        match &self.rs {
            None => {
                if self.kv.can_copy_prefix(n) {
                    n
                } else {
                    0
                }
            }
            Some(rs) => {
                // the saved points, and the end
                rs.snaps
                    .iter()
                    .map(|s| s.0)
                    .chain([self.pos])
                    .filter(|&m| m <= n && self.can_share_prefix(m))
                    .max()
                    .unwrap_or(0)
            }
        }
    }
    /// Start this empty sequence with the first `n` tokens of `src`: their KV, recurrent
    /// state and ids. The values are exactly those running the tokens again would give.
    pub fn copy_prefix(&mut self, src: &Sequence, n: usize) {
        assert!(self.pos == 0 && n <= src.pos && n <= self.capacity(), "copy_prefix: {n} tokens do not fit");
        assert!(src.can_share_prefix(n), "copy_prefix: no state after {n} tokens");
        self.kv.copy_prefix(&src.kv, n);
        if let (Some(dst), Some(rs)) = (self.rs.as_mut(), src.rs.as_ref()) {
            dst.data.copy_from_slice(if n == src.pos { &rs.data } else { rs.saved(n).unwrap() });
            // saved points within the copy stay usable
            dst.snaps = rs.snaps.iter().filter(|s| s.0 <= n).cloned().collect();
        }
        self.pos = n;
        self.tokens.clear();
        self.tokens.extend_from_slice(&src.tokens[..n]);
    }
    /// Forget everything after the first `len` tokens (for example guessed tokens the model
    /// rejected). Their KV entries are overwritten by the next tokens run. A recurrent
    /// state can only go back to its saved point.
    pub fn truncate(&mut self, len: usize) {
        if len < self.pos {
            if let Some(rs) = self.rs.as_mut() {
                let Some(i) = rs.snaps.iter().position(|s| s.0 == len) else {
                    panic!("a recurrent state cannot go back to position {len} (it is at {})", self.pos)
                };
                let (data, snaps) = (&mut rs.data, &rs.snaps);
                data.copy_from_slice(&snaps[i].1);
                rs.snaps.retain(|s| s.0 <= len);
            }
            self.pos = len;
            self.tokens.truncate(len);
        }
    }
}

/// Which logits a batch item wants back.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Logits {
    None,
    /// After the last of its tokens.
    Last,
    /// After each of its tokens, in order (to check guessed tokens).
    All,
    /// The hidden state after the final norm, for each of its tokens (embeddings).
    Hidden,
}

impl Logits {
    /// `Last` when `b`, else `None`.
    pub fn last_if(b: bool) -> Logits {
        if b {
            Logits::Last
        } else {
            Logits::None
        }
    }
}

impl Drop for Sequence {
    fn drop(&mut self) {
        self.ledger.fetch_sub(self.reserved, Ordering::SeqCst);
    }
}

/// Tokens to run for one sequence in a forward call.
pub struct BatchItem<'a> {
    pub seq: &'a mut Sequence,
    pub tokens: &'a [u32],
    pub logits: Logits,
}

struct Scratch {
    x: Vec<f32>,
    xn: Vec<f32>,
    inv: Vec<f32>,
    q: F32Buf,
    k: F32Buf,
    v: F32Buf,
    att: F32Buf,
    /// Attention output gates (t * natt).
    gate: Vec<f32>,
    /// Queries and gates as projected, interleaved per head (t * 2 * nq; Qwen3.5).
    qg: Vec<f32>,
    /// Gemma 4: the router's and the experts' inputs (t * d), the per-layer inputs
    /// (t * n_layer * width) and one layer's slice of them at work (t * width).
    xr: Vec<f32>,
    pl: Vec<f32>,
    pe: Vec<f32>,
    /// Gated DeltaNet: Q, K and V before and after the convolution (t * conv channels),
    /// the gate z and the output (t * d_inner), beta and the log decay (t * value heads).
    dqkv: Vec<f32>,
    dconv: Vec<f32>,
    dz: Vec<f32>,
    dout: Vec<f32>,
    dbeta: Vec<f32>,
    dalpha: Vec<f32>,
    proj: F32Buf,
    g: F32Buf,
    u: F32Buf,
    router: Vec<f32>,
    eg: Vec<f32>,
    eu: Vec<f32>,
    ey: Vec<f32>,
    cos: Vec<f32>,
    sin: Vec<f32>,
    a: Act,
    b: Act,
    c: Act,
    h: Act,
}

impl Scratch {
    fn new(cfg: &Config, t: usize) -> Scratch {
        let d = cfg.n_embd;
        let nq = cfg.n_head * cfg.head_dim;
        let nk = cfg.n_head_kv * cfg.head_dim;
        let nv = cfg.n_head_kv * cfg.head_dim_v;
        let natt = cfg.n_head * cfg.head_dim_v;
        let ff = cfg.n_ff.max(cfg.n_ff_shexp);
        let k = cfg.n_expert_used.max(1);
        let (cd, vd, nvh) = cfg.ssm.as_ref().map_or((0, 0, 0), |s| (s.conv_dim(), s.d_inner, s.n_v_heads));
        Scratch {
            x: vec![0.0; t * d],
            xn: vec![0.0; t * d],
            inv: vec![0.0; t],
            q: F32Buf::zeroed(t * nq),
            k: F32Buf::zeroed(t * nk),
            v: F32Buf::zeroed(t * nv),
            att: F32Buf::zeroed(t * natt),
            gate: if cfg.arch == "muse-glimmer" || cfg.q_gate { vec![0.0; t * natt] } else { Vec::new() },
            qg: if cfg.q_gate { vec![0.0; t * 2 * nq] } else { Vec::new() },
            xr: if cfg.arch == "gemma4" && cfg.is_moe() { vec![0.0; t * d] } else { Vec::new() },
            pl: vec![0.0; t * cfg.n_layer * cfg.n_embd_per_layer],
            pe: vec![0.0; t * cfg.n_embd_per_layer],
            dqkv: vec![0.0; t * cd],
            dconv: vec![0.0; t * cd],
            dz: vec![0.0; t * vd],
            dout: vec![0.0; t * vd],
            dbeta: vec![0.0; t * nvh],
            dalpha: vec![0.0; t * nvh],
            proj: F32Buf::zeroed(t * d.max(1)),
            g: F32Buf::zeroed(t * ff),
            u: F32Buf::zeroed(t * ff),
            router: vec![0.0; t * cfg.n_expert.max(1)],
            eg: vec![0.0; t * k * cfg.n_ff_exp],
            eu: vec![0.0; t * k * cfg.n_ff_exp],
            ey: vec![0.0; t * k * d],
            cos: vec![0.0; 2 * t * cfg.rope_dim / 2],
            sin: vec![0.0; 2 * t * cfg.rope_dim / 2],
            a: Act::new(),
            b: Act::new(),
            c: Act::new(),
            h: Act::new(),
        }
    }

    fn bytes_estimate(cfg: &Config, t: usize) -> u64 {
        let d = cfg.n_embd;
        let ff = cfg.n_ff.max(cfg.n_ff_shexp);
        let k = cfg.n_expert_used.max(1);
        let floats = t
            * (4 * d
                + 2 * cfg.n_head * cfg.head_dim
                + 2 * cfg.n_head_kv * cfg.head_dim
                + 2 * ff
                + cfg.n_expert
                + 2 * k * cfg.n_ff_exp
                + k * d
                + 2 * cfg.rope_dim
                + if cfg.q_gate { 3 * cfg.n_head * cfg.head_dim } else { 0 }
                + cfg.ssm.as_ref().map_or(0, |s| 2 * s.conv_dim() + 2 * s.d_inner + 2 * s.n_v_heads)
                + d
                + (cfg.n_layer + 1) * cfg.n_embd_per_layer);
        // activations quantized (at most f32-sized) for a few of those buffers
        (floats * 4 + t * (2 * d + k * cfg.n_ff_exp.max(ff)) * 4) as u64
    }
}

#[derive(Clone, Debug, serde::Serialize)]
pub struct RoutingSummary {
    pub experts_per_layer: usize,
    /// Expert choices counted (tokens times experts per token, per layer).
    pub choices: u64,
    pub mean_experts_used: f64,
    pub min_experts_used: usize,
    pub max_experts_used: usize,
    /// Share of choices that went to the most-used 10% of a layer's experts (0.1 = even).
    pub top_tenth_share: f64,
}

/// Time spent in each part of the forward pass (set TUBALI_PROFILE=1).
pub const PHASES: [&str; 14] = [
    "embed",
    "qkv",
    "rope_kv",
    "attention",
    "attn_out",
    "router",
    "predict",
    "gather",
    "experts_gate_up",
    "experts_act",
    "experts_down",
    "combine_shared",
    "lm_head",
    "dense_ffn",
];

struct Prof {
    t: Instant,
    acc: [f64; 14],
}

impl Prof {
    fn lap(&mut self, phase: usize) {
        let now = Instant::now();
        self.acc[phase] += now.duration_since(self.t).as_secs_f64();
        self.t = now;
    }
}

pub struct Engine {
    pub cfg: Config,
    pub tokenizer: Tokenizer,
    pub plan: MemoryPlan,
    pub stats: EngineStats,
    pub opts: EngineOptions,
    pub path: PathBuf,
    w: Weights,
    cache: Option<Arc<ExpertCache>>,
    governor: Option<Governor>,
    pool: Arc<ThreadPool>,
    s: Scratch,
    /// A small model that proposes tokens for this one to check (speculative decoding).
    drafter: Option<Box<crate::draft::Drafter>>,
    prof: Option<Box<Prof>>,
    /// How many times each (layer, expert) was chosen.
    routes: Vec<u64>,
    /// Rope tables (full-attention layers first, then sliding-window layers if they differ).
    ropes: Vec<RopeTable>,
    /// Which table each layer uses.
    layer_rope: Vec<usize>,
    kv_used: Arc<AtomicU64>,
    kv_limit: u64,
    /// Experts predicted for each layer during the current forward call.
    predicted: Vec<Vec<usize>>,
    predictor: Option<Predictor>,
}

/// The sum of squares every RMS norm takes: in f64 (each square is exact), eight lanes
/// (value i into lane i % 8), then the lanes as `((l0 + l4) + (l2 + l6)) + ((l1 + l5) + (l3 + l7))`.
/// The same order on every CPU, and short enough dependency chains to vectorize.
#[inline]
fn sumsq(x: &[f32]) -> f64 {
    let mut l = [0f64; 8];
    let mut c = x.chunks_exact(8);
    // (a square of an f32 is exact in f64, so a plain add rounds once, like a fused one)
    for ch in &mut c {
        for k in 0..8 {
            l[k] += ch[k] as f64 * ch[k] as f64;
        }
    }
    for (k, &v) in c.remainder().iter().enumerate() {
        l[k] += v as f64 * v as f64;
    }
    ((l[0] + l[4]) + (l[2] + l[6])) + ((l[1] + l[5]) + (l[3] + l[7]))
}

fn rmsnorm(x: &[f32], w: &[f32], eps: f32, out: &mut [f32]) -> f32 {
    let ss = sumsq(x);
    let inv = (1.0 / (ss / x.len() as f64 + eps as f64).sqrt()) as f32;
    for i in 0..x.len() {
        out[i] = x[i] * inv * w[i];
    }
    inv
}

/// RMS norm with no weight.
fn rmsnorm_plain(x: &mut [f32], eps: f32) {
    let ss = sumsq(x);
    let inv = (1.0 / (ss / x.len() as f64 + eps as f64).sqrt()) as f32;
    x.iter_mut().for_each(|v| *v *= inv);
}

fn rmsnorm_inplace(x: &mut [f32], w: &[f32], eps: f32) {
    let ss = sumsq(x);
    let inv = (1.0 / (ss / x.len() as f64 + eps as f64).sqrt()) as f32;
    for i in 0..x.len() {
        x[i] = x[i] * inv * w[i];
    }
}

#[inline]
/// Indices of the `k` largest values, largest first (ties: lower index first).
fn top_k(v: &[f32], k: usize) -> Vec<usize> {
    let mut idx: Vec<usize> = (0..v.len()).collect();
    idx.sort_by(|&a, &b| v[b].partial_cmp(&v[a]).unwrap_or(std::cmp::Ordering::Equal).then(a.cmp(&b)));
    idx.truncate(k);
    idx
}

impl Engine {
    /// Open a model and plan its memory.
    pub fn load(path: impl AsRef<Path>, opts: EngineOptions) -> Result<Engine> {
        Self::load_with_progress(path, opts, &|_, _| {})
    }

    pub fn load_with_progress(
        path: impl AsRef<Path>,
        opts: EngineOptions,
        progress: &dyn Fn(u64, u64),
    ) -> Result<Engine> {
        Self::load_inner(path, opts, progress, None)
    }

    /// Load a second model that runs on this engine's threads (a draft model).
    pub fn load_sharing_threads(&self, path: impl AsRef<Path>, opts: EngineOptions) -> Result<Engine> {
        Self::load_inner(path, opts, &|_, _| {}, Some(self.pool.clone()))
    }

    fn load_inner(
        path: impl AsRef<Path>,
        opts: EngineOptions,
        progress: &dyn Fn(u64, u64),
        pool: Option<Arc<ThreadPool>>,
    ) -> Result<Engine> {
        let path = path.as_ref().to_path_buf();
        let rss_before = tubali_core::sys::self_rss().rss;
        let g = Gguf::open(&path)?;
        let cfg = Config::from_gguf(&g)?;
        let tokenizer = Tokenizer::from_gguf(&g)?;
        let rss_after = tubali_core::sys::self_rss().rss;
        let mut max_batch = opts.max_batch.clamp(1, 4096);
        let model_bytes: u64 = g.tensors.iter().map(|t| t.nbytes).sum();
        let trunk = weights::trunk_bytes(&g);
        let experts = weights::expert_bytes(&g);
        // KV for the attention layers, and a recurrent state per sequence for any others
        let rec_seqs = if opts.max_seqs == 0 { opts.recurrent_seqs } else { opts.max_seqs.min(opts.recurrent_seqs) };
        let kv_bytes = KvCache::pool_bytes(&cfg, opts.kv_tokens, opts.kv_type, max_batch, opts.max_seqs)
            + rec_seqs.max(1) as u64 * RecState::bytes(&cfg);
        let mut scratch = Scratch::bytes_estimate(&cfg, max_batch);
        // Everything outside the weights, KV cache, buffers and expert cache: code, the
        // GGUF metadata, tokenizer tables, thread stacks and allocator slack. Measured here,
        // before any weight is loaded: the whole process for the first model, what loading
        // added for a second model on the same threads. A big vocabulary with its merges
        // (gpt-oss: 201K tokens) takes well over 100 MiB, so a fixed guess is not enough.
        // 24 MiB on top covers the threads started later and allocator slack; the old
        // estimate stays as a floor.
        let measured = if pool.is_some() { rss_after.saturating_sub(rss_before) } else { rss_after };
        let overhead = (48 * cfg.n_vocab as u64 + (40 << 20)).max(measured + (24 << 20));
        let fixed = kv_bytes + scratch + overhead;
        let layouts = weights::expert_layouts(&g, &cfg)?;
        let slot_bytes_probe = {
            let mut part = [0usize; 3];
            for lay in layouts.iter().flatten() {
                for (j, p) in lay.parts().iter().enumerate() {
                    part[j] = part[j].max((p.bytes + 4095) / 4096 * 4096 + 4096);
                }
            }
            part.iter().sum::<usize>() as u64
        };
        let budget = match (opts.mem_budget, opts.cache_slots) {
            (Some(b), _) => b,
            (None, Some(n)) => trunk + fixed + n as u64 * slot_bytes_probe,
            (None, None) => tubali_core::sys::available_memory().saturating_sub(opts.reserve),
        };
        let mode = match (opts.load_mode, opts.cache_slots) {
            (Some(m), _) => m,
            (None, Some(_)) => LoadMode::Stream,
            (None, None) => {
                if trunk + experts + fixed <= budget {
                    LoadMode::Ram
                } else if experts > 0 {
                    LoadMode::Stream
                } else {
                    return Err(Error::Budget(format!(
                        "this dense model needs {} plus {} for its KV cache and buffers, but the budget is {}",
                        fmt_bytes(model_bytes),
                        fmt_bytes(fixed),
                        fmt_bytes(budget)
                    )));
                }
            }
        };
        if mode == LoadMode::Stream && experts == 0 {
            return Err(Error::Unsupported("streaming needs a mixture-of-experts model".into()));
        }
        let experts_total = layouts.iter().filter(|l| l.is_some()).count() * cfg.n_expert;
        let (slot_bytes, _) = ExpertCache::slot_bytes_for(&layouts);
        let mut plan = MemoryPlan {
            mode,
            budget,
            model_bytes,
            trunk_bytes: trunk,
            expert_bytes: experts,
            kv_bytes,
            scratch_bytes: scratch,
            overhead_bytes: overhead,
            cache_bytes: 0,
            slots: 0,
            slot_bytes,
            experts_total,
        };
        if mode == LoadMode::Stream {
            let slots_with = |scratch: u64| {
                (budget.saturating_sub(trunk + kv_bytes + scratch + overhead) / slot_bytes.max(1) as u64) as usize
            };
            // On a tight budget, a smaller batch (less scratch memory) buys expert slots:
            // aim for twice the experts one token uses, so prefetching has room.
            let want = 2 * cfg.n_expert_used.max(1);
            while opts.cache_slots.is_none() && slots_with(scratch) < want && max_batch > 16 {
                max_batch = (max_batch / 2).max(16);
                scratch = Scratch::bytes_estimate(&cfg, max_batch);
            }
            plan.scratch_bytes = scratch;
            let mut slots = slots_with(scratch);
            if let Some(n) = opts.cache_slots {
                if n > slots {
                    return Err(Error::Budget(format!(
                        "{n} expert slots do not fit the budget of {}",
                        fmt_bytes(budget)
                    )));
                }
                slots = n;
            }
            let slots = slots.min(experts_total);
            let min_slots = cfg.n_expert_used.max(1);
            if slots < min_slots {
                return Err(Error::Budget(format!(
                    "the budget of {} leaves room for {} expert slots after trunk {} + KV {} + buffers {}; at least {} slots ({}) are needed. Raise the budget or lower --ctx",
                    fmt_bytes(budget),
                    slots,
                    fmt_bytes(trunk),
                    fmt_bytes(kv_bytes),
                    fmt_bytes(scratch + overhead),
                    min_slots,
                    fmt_bytes((min_slots * slot_bytes) as u64)
                )));
            }
            plan.slots = slots;
            plan.cache_bytes = (slots * slot_bytes) as u64;
        } else if mode == LoadMode::Ram && trunk + experts + fixed > budget && opts.mem_budget.is_some() {
            return Err(Error::Budget(format!(
                "loading everything takes {} but the budget is {}",
                fmt_bytes(trunk + experts + fixed),
                fmt_bytes(budget)
            )));
        }

        let w = weights::load(&g, &cfg, mode, progress)?;
        let cache = if mode == LoadMode::Stream {
            let c = ExpertCache::new(
                layouts,
                cfg.n_expert,
                &g.paths,
                &CacheOptions {
                    slots: plan.slots,
                    io_threads: opts.io_threads,
                    demand_threads: opts.demand_threads,
                    direct_io: opts.direct_io,
                    policy: opts.policy,
                    io_priority: opts.io_priority,
                    prefetch_inflight: if opts.prefetch { opts.prefetch_inflight } else { 0 },
                    prefetch_rate: opts.prefetch_rate,
                    io_rate: opts.io_rate,
                    crf_half_life: 128.0,
                },
            )?;
            Some(Arc::new(c))
        } else {
            None
        };
        let governor = match (&cache, &opts.adaptive) {
            (Some(c), Some(go)) => {
                let mut go = go.clone();
                go.min_slots = go.min_slots.max(cfg.n_expert_used * 2);
                Some(Governor::start(c.clone(), go))
            }
            _ => None,
        };
        let pool = pool.unwrap_or_else(|| {
            Arc::new(ThreadPool::with_options(PoolOptions {
                threads: opts.threads.max(1),
                spin_iters: opts.spin_iters,
                nice: opts.cpu_nice,
                batch_sched: opts.batch_sched,
            }))
        });
        if opts.cpu_nice != 0 {
            let _ = tubali_core::sys::set_thread_nice(opts.cpu_nice);
        }
        if opts.batch_sched {
            let _ = tubali_core::sys::set_thread_sched_batch();
        }
        // Frequency divisors: Llama 3.1's, or Phi-3's long or short LongRoPE factors (long
        // when a sequence may run past the original context, as llama.cpp decides).
        let factors = w.rope_freqs.clone().or_else(|| {
            if opts.kv_tokens > cfg.rope.n_ctx_orig {
                w.rope_long.clone()
            } else {
                w.rope_short.clone()
            }
        });
        // One table for full-attention layers and, when they rotate differently, one for
        // sliding-window layers (another base; Gemma 4: smaller heads, and its divisors only
        // for the full layers)
        let dim_of = |swa: bool| {
            (0..cfg.n_layer).find(|&l| (cfg.window(l) > 0) == swa).map_or(cfg.rope_dim, |l| cfg.rope_dim_of(l))
        };
        let (full_dim, swa_dim) = (dim_of(false), dim_of(true));
        let gemma4 = cfg.arch == "gemma4";
        let mut ropes = vec![RopeTable::new(&cfg.rope, full_dim, factors.clone()).with_fixed(&cfg.rope_fixed)];
        let swa_differs = cfg.rope_swa != cfg.rope || swa_dim != full_dim || (gemma4 && factors.is_some());
        let layer_rope: Vec<usize> = (0..cfg.n_layer).map(|l| usize::from(cfg.window(l) > 0 && swa_differs)).collect();
        if layer_rope.contains(&1) {
            let f = if gemma4 { None } else { factors };
            ropes.push(RopeTable::new(&cfg.rope_swa, swa_dim, f).with_fixed(&cfg.rope_fixed));
        }
        let s = Scratch::new(&cfg, max_batch);
        let n_layer = cfg.n_layer;
        let mut opts = opts;
        opts.max_batch = max_batch;
        if cfg.has_recurrent() {
            // guessed tokens the model rejects would need the recurrent state from before them
            opts.spec.max_draft = 0;
        }
        let predictor = (cache.is_some() && opts.prefetch).then(|| {
            Predictor::new(n_layer, cfg.n_expert_used.max(1), opts.prefetch_depth.max(1), opts.prefetch_threshold)
        });
        Ok(Engine {
            tokenizer,
            plan,
            stats: EngineStats::default(),
            path,
            w,
            cache,
            governor,
            pool,
            s,
            drafter: None,
            prof: std::env::var_os("TUBALI_PROFILE").map(|_| Box::new(Prof { t: Instant::now(), acc: [0.0; 14] })),
            routes: vec![0; if cfg.is_moe() { cfg.n_layer * cfg.n_expert } else { 0 }],
            ropes,
            layer_rope,
            kv_used: Arc::new(AtomicU64::new(0)),
            kv_limit: kv_bytes,
            predicted: vec![Vec::new(); n_layer],
            predictor,
            opts,
            cfg,
        })
    }

    /// How spread out expert choices have been: experts used per layer, and the share of
    /// choices that went to the most-used tenth of each layer's experts. Concentrated
    /// routing caches well; spread-out routing needs more memory or more disk reads.
    /// What the expert predictor has learned: the chance that the expert it ranks at each
    /// position is needed, for each distance ahead. `None` when it is not running.
    pub fn predictor_summary(&self) -> Option<PredictorSummary> {
        self.predictor.as_ref().map(|p| p.summary())
    }

    pub fn routing_summary(&self) -> Option<RoutingSummary> {
        let ne = self.cfg.n_expert;
        if self.routes.is_empty() || ne == 0 {
            return None;
        }
        let (mut used, mut shares) = (Vec::new(), Vec::new());
        for layer in self.routes.chunks(ne) {
            let total: u64 = layer.iter().sum();
            if total == 0 {
                continue;
            }
            used.push(layer.iter().filter(|&&c| c > 0).count());
            let mut sorted = layer.to_vec();
            sorted.sort_unstable_by(|a, b| b.cmp(a));
            let top = ne.div_ceil(10);
            shares.push(sorted[..top].iter().sum::<u64>() as f64 / total as f64);
        }
        if used.is_empty() {
            return None;
        }
        Some(RoutingSummary {
            experts_per_layer: ne,
            choices: self.routes.iter().sum(),
            mean_experts_used: used.iter().sum::<usize>() as f64 / used.len() as f64,
            min_experts_used: *used.iter().min().unwrap(),
            max_experts_used: *used.iter().max().unwrap(),
            top_tenth_share: shares.iter().sum::<f64>() / shares.len() as f64,
        })
    }

    /// Seconds spent in each phase so far, when TUBALI_PROFILE was set at load.
    pub fn profile(&self) -> Option<Vec<(&'static str, f64)>> {
        self.prof.as_ref().map(|p| PHASES.iter().zip(p.acc.iter()).map(|(n, v)| (*n, *v)).collect())
    }

    pub fn max_batch(&self) -> usize {
        self.opts.max_batch
    }

    pub fn threads(&self) -> usize {
        self.pool.active()
    }

    /// Use fewer (or more, up to the pool size) compute threads from now on.
    pub fn set_threads(&self, n: usize) {
        self.pool.set_active(n)
    }

    pub fn cache_stats(&self) -> Option<CacheStats> {
        self.cache.as_ref().map(|c| c.stats())
    }

    pub fn cache(&self) -> Option<&Arc<ExpertCache>> {
        self.cache.as_ref()
    }

    pub fn governor_status(&self) -> Option<crate::GovernorStatus> {
        self.governor.as_ref().map(|g| g.status())
    }

    /// KV memory in use and reserved for this engine.
    pub fn kv_usage(&self) -> (u64, u64) {
        (self.kv_used.load(Ordering::SeqCst), self.kv_limit)
    }

    /// Bytes a sequence of `max_tokens` reserves (its KV cache and any recurrent state).
    pub fn kv_bytes_for(&self, max_tokens: usize) -> u64 {
        KvCache::bytes_for(&self.cfg, max_tokens, self.opts.kv_type, self.opts.max_batch) + RecState::bytes(&self.cfg)
    }

    /// Reserve KV memory for a sequence of up to `max_tokens` tokens.
    pub fn new_sequence(&self, max_tokens: usize) -> Result<Sequence> {
        let max_tokens = max_tokens.max(1);
        let bytes = self.kv_bytes_for(max_tokens);
        let mut cur = self.kv_used.load(Ordering::SeqCst);
        loop {
            if cur + bytes > self.kv_limit {
                return Err(Error::Budget(format!(
                    "no KV memory left for {max_tokens} more tokens ({} of {} in use)",
                    fmt_bytes(cur),
                    fmt_bytes(self.kv_limit)
                )));
            }
            match self.kv_used.compare_exchange(cur, cur + bytes, Ordering::SeqCst, Ordering::SeqCst) {
                Ok(_) => break,
                Err(v) => cur = v,
            }
        }
        Ok(Sequence {
            kv: KvCache::new(&self.cfg, max_tokens, self.opts.kv_type, self.opts.max_batch),
            rs: RecState::new(&self.cfg),
            save_at: Vec::new(),
            pos: 0,
            tokens: Vec::new(),
            reserved: bytes,
            ledger: self.kv_used.clone(),
        })
    }

    /// Run `items` through the model. Returns the logits the items asked for, in item order:
    /// one vector for `Logits::Last`, one per token for `Logits::All`, and one hidden state
    /// per token for `Logits::Hidden`.
    pub fn forward(&mut self, items: &mut [BatchItem]) -> Result<Vec<Vec<f32>>> {
        let t0 = Instant::now();
        let n: usize = items.iter().map(|i| i.tokens.len()).sum();
        if n == 0 {
            return Ok(items.iter().filter(|i| i.logits == Logits::Last).map(|_| Vec::new()).collect());
        }
        if n > self.opts.max_batch {
            return Err(Error::Format(format!("{n} tokens is more than the batch limit of {}", self.opts.max_batch)));
        }
        for it in items.iter() {
            if it.seq.pos + it.tokens.len() > it.seq.kv.max_tokens {
                return Err(Error::ContextFull);
            }
            if it.tokens.len() > it.seq.kv.max_step {
                return Err(Error::Format(format!(
                    "{} tokens in one step is more than the sequence was made for ({})",
                    it.tokens.len(),
                    it.seq.kv.max_step
                )));
            }
            if it.logits != Logits::None && it.tokens.is_empty() {
                return Err(Error::Format("asked for logits without tokens".into()));
            }
            if let Some(&bad) = it.tokens.iter().find(|&&t| t as usize >= self.w.token_embd.rows()) {
                return Err(Error::Format(format!("token {bad} is outside the vocabulary")));
            }
        }
        let out = self.forward_inner(items)?;
        for it in items.iter_mut() {
            it.seq.pos += it.tokens.len();
            it.seq.tokens.extend_from_slice(it.tokens);
            // save the recurrent state at the asked points (or after reading part of a
            // prompt): a later prompt that starts the same way continues from there
            let pos = it.seq.pos;
            let save = if it.seq.save_at.is_empty() { it.tokens.len() > 1 } else { it.seq.save_at.contains(&pos) };
            if save {
                let keep_first = it.seq.save_at.len() > 1;
                if let Some(rs) = it.seq.rs.as_mut() {
                    rs.save(pos, keep_first);
                }
            }
        }
        if let Some(c) = &self.cache {
            c.advance(n as u64);
        }
        self.stats.forward_calls += 1;
        self.stats.tokens += n as u64;
        self.stats.forward_seconds += t0.elapsed().as_secs_f64();
        Ok(out)
    }

    fn forward_inner(&mut self, items: &mut [BatchItem]) -> Result<Vec<Vec<f32>>> {
        let Engine {
            cfg, w, cache, pool, s, ropes, layer_rope, predicted, stats, opts, prof, routes, predictor, ..
        } = self;
        if let Some(p) = prof.as_mut() {
            p.t = Instant::now();
        }
        macro_rules! lap {
            ($i:expr) => {
                if let Some(p) = prof.as_mut() {
                    p.lap($i);
                }
            };
        }
        let cache = cache.as_deref();
        let prefetch = opts.prefetch && cache.is_some();
        #[derive(Clone, Copy)]
        struct Row {
            item: usize,
            pos: usize,
            tok: u32,
        }
        let mut rows = Vec::new();
        for (i, it) in items.iter().enumerate() {
            for (j, &tk) in it.tokens.iter().enumerate() {
                rows.push(Row { item: i, pos: it.seq.pos + j, tok: tk });
            }
        }
        let mut t = rows.len();
        let d = cfg.n_embd;
        // The rows the items want logits (or hidden states) for, in item order.
        let mut out_rows = Vec::new();
        {
            let mut acc = 0;
            for it in items.iter() {
                let start = acc;
                acc += it.tokens.len();
                match it.logits {
                    Logits::None => {}
                    Logits::Last => out_rows.push((acc - 1, false)),
                    Logits::All => out_rows.extend((start..acc).map(|r| (r, false))),
                    Logits::Hidden => out_rows.extend((start..acc).map(|r| (r, true))),
                }
            }
        }
        // Layers that read another layer's KV and keep none (Gemma 4 E2B/E4B's last 20) change
        // nothing later rows depend on, so from the first of them on only the rows that give
        // output go through (llama.cpp does the same). Dense layers only.
        let prune_at = (0..cfg.n_layer).find(|&l| !cfg.has_kv(l)).filter(|&p| {
            p > 0
                && (p..cfg.n_layer).all(|l| {
                    !cfg.has_kv(l) && !cfg.is_recurrent(l) && matches!(w.layers[l].ffn, Ffn::Dense { .. })
                })
                && out_rows.len() < t
                && std::env::var_os("TUBALI_NO_PRUNE").is_none()
        });
        // the original row of each row still in the batch
        let mut orig: Vec<usize> = (0..t).collect();
        let eps = cfg.rms_eps;
        let rscale = if cfg.residual_scale != 0.0 { cfg.residual_scale } else { 1.0 };
        let threads = pool.active();

        // Embeddings
        let te = &w.token_embd;
        let erb = te.ty.row_bytes(d).ok_or_else(|| Error::Format("bad embedding row".into()))?;
        let mut raw = vec![0u8; erb];
        for (r, row) in rows.iter().enumerate() {
            te.row(row.tok as usize, &mut raw)?;
            quant::dequantize_row(te.ty, &raw, &mut s.x[r * d..(r + 1) * d])?;
            if cfg.embed_scale != 0.0 {
                s.x[r * d..(r + 1) * d].iter_mut().for_each(|v| *v *= cfg.embed_scale);
            }
            if cfg.embed_norm {
                rmsnorm_plain(&mut s.x[r * d..(r + 1) * d], eps);
            }
        }
        // Per-layer token embeddings (Gemma 4 E2B, E4B): each layer's slice for each row
        if let Some(pli) = &w.per_layer_inputs {
            per_layer_inputs(cfg, pool, pli, &rows.iter().map(|r| r.tok).collect::<Vec<_>>(), s)?;
        }
        // Rotary tables for each row's position (one set per rope table; rows `max_half` apart)
        let max_half = cfg.rope_dim / 2;
        for (ti, table) in ropes.iter().enumerate() {
            let half = table.half;
            for (r, row) in rows.iter().enumerate() {
                let o = (ti * t + r) * max_half;
                table.fill(row.pos, &mut s.cos[o..o + half], &mut s.sin[o..o + half]);
            }
        }
        for p in predicted.iter_mut() {
            p.clear();
        }
        if let Some(pr) = predictor.as_mut() {
            pr.begin();
        }

        // Attention work: per sequence and KV head, blocks of rows with their GQA heads (one
        // list per head layout; Gemma 4's layers differ).
        let mut task_lists: Vec<((usize, usize, usize, usize), Vec<(usize, usize, Vec<QVec>)>)> = Vec::new();
        let tasks_for = |rows: &[Row], nh: usize, nkv: usize, hd: usize, hdv: usize| -> Vec<(usize, usize, Vec<QVec>)> {
            const ROWS: usize = 8;
            let (group, nq, natt) = (nh / nkv, nh * hd, nh * hdv);
            let mut atasks = Vec::new();
            let mut r0 = 0;
            // rows of one item are next to each other
            while r0 < rows.len() {
                let i = rows[r0].item;
                let len = rows[r0..].iter().take_while(|r| r.item == i).count();
                for kvh in 0..nkv {
                    let mut b = 0;
                    while b < len {
                        let e = (b + ROWS).min(len);
                        let mut qv = Vec::with_capacity((e - b) * group);
                        for r in r0 + b..r0 + e {
                            for h in kvh * group..(kvh + 1) * group {
                                qv.push(QVec {
                                    q: r * nq + h * hd,
                                    out: r * natt + h * hdv,
                                    pos: rows[r].pos,
                                    head: h,
                                });
                            }
                        }
                        atasks.push((i, kvh, qv));
                        b = e;
                    }
                }
                r0 += len;
            }
            atasks
        };
        for l in 0..cfg.n_layer {
            let key = (cfg.heads_of(l), cfg.kv_heads_of(l), cfg.hd_of(l), cfg.hdv_of(l));
            if !cfg.is_recurrent(l) && !task_lists.iter().any(|(k, _)| *k == key) {
                task_lists.push((key, tasks_for(&rows, key.0, key.1, key.2, key.3)));
            }
        }

        lap!(0);

        for l in 0..cfg.n_layer {
            if prune_at == Some(l) {
                let keep: Vec<usize> = {
                    let mut k: Vec<usize> = out_rows.iter().map(|&(r, _)| r).collect();
                    k.sort_unstable();
                    k.dedup();
                    k
                };
                if keep.is_empty() {
                    break;
                }
                // move the kept rows to the front; each goes to a lower or equal place
                let (nl, n) = (cfg.n_layer, cfg.n_embd_per_layer);
                for (i, &r) in keep.iter().enumerate() {
                    s.x.copy_within(r * d..(r + 1) * d, i * d);
                    if w.per_layer_inputs.is_some() {
                        s.pl.copy_within(r * nl * n..(r + 1) * nl * n, i * nl * n);
                    }
                }
                let t2 = keep.len();
                for ti in 0..ropes.len() {
                    for (i, &r) in keep.iter().enumerate() {
                        let (from, to) = ((ti * t + r) * max_half, (ti * t2 + i) * max_half);
                        s.cos.copy_within(from..from + max_half, to);
                        s.sin.copy_within(from..from + max_half, to);
                    }
                }
                rows = keep.iter().map(|&r| rows[r]).collect();
                orig = keep;
                t = t2;
                for (key, list) in task_lists.iter_mut() {
                    *list = tasks_for(&rows, key.0, key.1, key.2, key.3);
                }
            }
            let lw = &w.layers[l];
            // ---------------- attention (or the recurrent mixer)
            norm_rows(pool, &s.x, &mut s.xn, &mut s.inv, &lw.attn_norm, eps, t, d);
            match &lw.mixer {
                Mixer::Attn(at) => {
                    let (nh, nkv, hd, hdv) = (cfg.heads_of(l), cfg.kv_heads_of(l), cfg.hd_of(l), cfg.hdv_of(l));
                    let (nq, nk, nv, natt) = (nh * hd, nkv * hd, nkv * hdv, nh * hdv);
                    // queries (with Qwen3.5's gate), and keys and values unless this layer reads
                    // another's; Gemma 4's full-attention layers take the keys as values
                    {
                        let mut mats: Vec<(&Tensor, &mut [f32], usize)> = Vec::with_capacity(3);
                        if cfg.q_gate {
                            mats.push((&at.wq, &mut s.qg[..], 2 * nq));
                        } else {
                            mats.push((&at.wq, &mut s.q[..], nq));
                        }
                        if let Some(wk) = &at.wk {
                            mats.push((wk, &mut s.k[..], nk));
                        }
                        if let Some(wv) = &at.wv {
                            mats.push((wv, &mut s.v[..], nv));
                        }
                        project_many(pool, &s.xn, t, d, &mut s.a, &mut mats)?;
                    }
                    if cfg.q_gate {
                        for r in 0..t {
                            for h in 0..nh {
                                let src = r * 2 * nq + h * 2 * hd;
                                s.q[r * nq + h * hd..r * nq + (h + 1) * hd].copy_from_slice(&s.qg[src..src + hd]);
                                s.gate[r * natt + h * hdv..r * natt + (h + 1) * hdv]
                                    .copy_from_slice(&s.qg[src + hd..src + hd + hdv]);
                            }
                        }
                    }
                    let own_kv = at.wk.is_some();
                    if own_kv && at.wv.is_none() {
                        s.v[..t * nv].copy_from_slice(&s.k[..t * nk]);
                    }
                    add_bias(&mut s.q, &at.bq, t, nq);
                    add_bias(&mut s.k, &at.bk, t, nk);
                    add_bias(&mut s.v, &at.bv, t, nv);
                    lap!(1);
                    if let Some(qn) = &at.q_norm {
                        for r in 0..t {
                            match cfg.qk_norm {
                                QkNorm::PerHead | QkNorm::None if qn.len() == hd => {
                                    for h in 0..nh {
                                        rmsnorm_inplace(&mut s.q[r * nq + h * hd..r * nq + (h + 1) * hd], qn, eps);
                                    }
                                }
                                _ => rmsnorm_inplace(&mut s.q[r * nq..(r + 1) * nq], qn, eps),
                            }
                        }
                    }
                    if let (Some(kn), true) = (&at.k_norm, own_kv) {
                        for r in 0..t {
                            match cfg.qk_norm {
                                QkNorm::PerHead | QkNorm::None if kn.len() == hd => {
                                    for h in 0..nkv {
                                        rmsnorm_inplace(&mut s.k[r * nk + h * hd..r * nk + (h + 1) * hd], kn, eps);
                                    }
                                }
                                _ => rmsnorm_inplace(&mut s.k[r * nk..(r + 1) * nk], kn, eps),
                            }
                        }
                    }
                    if cfg.v_norm && own_kv {
                        for r in 0..t {
                            for h in 0..nkv {
                                rmsnorm_plain(&mut s.v[r * nv + h * hdv..r * nv + (h + 1) * hdv], eps);
                            }
                        }
                    }
                    let nope = cfg.nope.get(l).copied().unwrap_or(false);
                    let half = ropes[layer_rope[l]].half;
                    for r in (0..t).filter(|_| !nope) {
                        let o = (layer_rope[l] * t + r) * max_half;
                        let (c, sn) = (&s.cos[o..o + half], &s.sin[o..o + half]);
                        for h in 0..nh {
                            rope::apply(&mut s.q[r * nq + h * hd..r * nq + (h + 1) * hd], c, sn, cfg.rope_style);
                        }
                        if own_kv {
                            for h in 0..nkv {
                                rope::apply(&mut s.k[r * nk + h * hd..r * nk + (h + 1) * hd], c, sn, cfg.rope_style);
                            }
                        }
                    }
                    if own_kv {
                        for (r, row) in rows.iter().enumerate() {
                            items[row.item].seq.kv.store(
                                l,
                                row.pos,
                                &s.k[r * nk..(r + 1) * nk],
                                &s.v[r * nv..(r + 1) * nv],
                            );
                        }
                    }
                    lap!(2);
                    {
                        let kvs: Vec<&KvCache> = items.iter().map(|it| &it.seq.kv).collect();
                        let q = &s.q;
                        let att = SyncPtr::new(s.att.as_mut_ptr());
                        let sh = AttnShape { hd, hdv, scale: cfg.attn_scale, window: cfg.window(l) };
                        let key = (nh, nkv, hd, hdv);
                        let atasks = &task_lists.iter().find(|(k, _)| *k == key).unwrap().1;
                        let sinks = at.sinks.as_deref();
                        let kvl = cfg.kv_layer(l);
                        pool.run(atasks.len(), &|ti| {
                            let (it, kvh, qv) = &atasks[ti];
                            attn::attend(kvs[*it], kvl, *kvh, q, att, qv, &sh, sinks);
                        });
                    }
                    lap!(3);
                    if let Some(gate) = &at.gate {
                        // out *= sigmoid(gate . x), x the normalized layer input
                        project(pool, gate, &s.xn, t, d, &mut s.a, &mut s.gate, natt)?;
                    }
                    if at.gate.is_some() || cfg.q_gate {
                        for (o, &g) in s.att[..t * natt].iter_mut().zip(&s.gate[..t * natt]) {
                            *o *= 1.0 / (1.0 + attn::exp_s(-g));
                        }
                    }
                    project(pool, &at.wo, &s.att, t, natt, &mut s.a, &mut s.proj, d)?;
                    add_bias(&mut s.proj, &at.bo, t, d);
                }
                Mixer::Delta(dn) => {
                    delta_layer(cfg, pool, dn, l, items, s, t)?;
                    lap!(3);
                }
            }
            {
                let pn = lw.attn_post_norm.as_deref();
                let (proj, eps2) = (&mut s.proj[..t * d], cfg.post_norm_eps);
                rows_par(pool, proj, t, d, &|_, row| {
                    if let Some(pn) = pn {
                        rmsnorm_inplace(row, pn, eps2);
                    }
                });
                let pr = &s.proj[..t * d];
                rows_par(pool, &mut s.x[..t * d], t, d, &|r, row| {
                    for (i, x) in row.iter_mut().enumerate() {
                        *x += pr[r * d + i] * rscale;
                    }
                });
            }

            lap!(4);
            // ---------------- feed-forward
            norm_rows(pool, &s.x, &mut s.xn, &mut s.inv, &lw.ffn_norm, eps, t, d);
            match &lw.ffn {
                Ffn::Dense { gate, up, down } => {
                    let bufs = (&mut s.a, &mut s.h, &mut s.g[..], &mut s.u[..]);
                    gated_ffn(pool, cfg.glu, (gate, up, down), &s.xn, t, d, bufs, &mut s.proj)?;
                    lap!(13);
                }
                Ffn::Moe { router, router_b, shared, layout, resident, bias, exp_scale, norms } => {
                    let ne = cfg.n_expert;
                    let k = cfg.n_expert_used;
                    if let Some(nm) = norms {
                        // Gemma 4: the router reads the unweighted norm of x, scaled per input,
                        // and the experts their own norm of x (s.xn stays the dense MLP's input)
                        let sc = 1.0 / (d as f32).sqrt();
                        for r in 0..t {
                            let inv = s.inv[r];
                            for i in 0..d {
                                s.xr[r * d + i] = ((s.x[r * d + i] * inv) * sc) * nm.router_scale[i];
                            }
                        }
                        project(pool, router, &s.xr, t, d, &mut s.a, &mut s.router, ne)?;
                        norm_rows(pool, &s.x, &mut s.xr, &mut s.inv, &nm.pre_experts, eps, t, d);
                    } else {
                        project(pool, router, &s.xn, t, d, &mut s.a, &mut s.router, ne)?;
                    }
                    // the experts' input
                    let xin: &[f32] = if norms.is_some() { &s.xr } else { &s.xn };
                    add_bias(&mut s.router, router_b, t, ne);
                    // routing
                    let mut sel = vec![(0usize, 0f32); t * k];
                    for r in 0..t {
                        let lg = &s.router[r * ne..(r + 1) * ne];
                        let probs: Vec<f32> = match cfg.gating {
                            Gating::Softmax => {
                                let mx = lg.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
                                let e: Vec<f32> = lg.iter().map(|&v| math::expf(v - mx)).collect();
                                let sum: f32 = e.iter().sum();
                                e.iter().map(|v| v / sum).collect()
                            }
                            Gating::Sigmoid => lg.iter().map(|&v| math::sigmoidf(v)).collect(),
                            Gating::SoftmaxWeight => lg.to_vec(),
                        };
                        let top = top_k(&probs, k);
                        let mut ws: Vec<f32> = top.iter().map(|&e| probs[e]).collect();
                        if cfg.gating == Gating::SoftmaxWeight {
                            let mx = ws.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
                            ws.iter_mut().for_each(|v| *v = math::expf(*v - mx));
                            let sum: f32 = ws.iter().sum();
                            ws.iter_mut().for_each(|v| *v /= sum);
                        }
                        if cfg.norm_topk {
                            let sum: f32 = ws.iter().sum::<f32>().max(6.103_515_6e-5);
                            ws.iter_mut().for_each(|v| *v /= sum);
                        }
                        if cfg.expert_weights_scale != 0.0 && cfg.expert_weights_scale != 1.0 {
                            ws.iter_mut().for_each(|v| *v *= cfg.expert_weights_scale);
                        }
                        for j in 0..k {
                            sel[r * k + j] = (top[j], ws[j]);
                        }
                    }
                    // group assignments by expert
                    let mut count = vec![0usize; ne];
                    for &(e, _) in &sel {
                        count[e] += 1;
                    }
                    if let Some(r) = routes.get_mut(l * ne..(l + 1) * ne) {
                        r.iter_mut().zip(&count).for_each(|(a, &c)| *a += c as u64);
                    }
                    let needed: Vec<usize> = (0..ne).filter(|&e| count[e] > 0).collect();
                    let mut start = vec![0usize; ne];
                    let mut acc = 0;
                    for &e in &needed {
                        start[e] = acc;
                        acc += count[e];
                    }
                    let mut fill = start.clone();
                    let mut order = vec![0usize; t * k]; // assignment slot -> row
                    let mut slot_of = vec![0usize; t * k]; // (r, j) -> assignment slot
                    for r in 0..t {
                        for j in 0..k {
                            let e = sel[r * k + j].0;
                            order[fill[e]] = r;
                            slot_of[r * k + j] = fill[e];
                            fill[e] += 1;
                        }
                    }
                    lap!(5);
                    // predictor accuracy for this layer
                    if !predicted[l].is_empty() {
                        stats.predicted_needed += needed.len() as u64;
                        stats.predicted_hits += needed.iter().filter(|e| predicted[l].contains(e)).count() as u64;
                    }
                    // Experts coming layers will probably want: each coming layer's router applied
                    // to the current hidden state. Read ahead the ones likely enough to be needed.
                    let mut ahead: Vec<(usize, Vec<usize>)> = Vec::new();
                    if let (true, Some(pr)) = (prefetch, predictor.as_mut()) {
                        let learn = cache.as_ref().is_some_and(|c| c.is_full());
                        pr.score(l, k, &sel, learn);
                        // a long prompt wants nearly every expert anyway: look one layer ahead
                        let depth = if t > 32 { 1 } else { pr.depth };
                        for dist in 1..=depth {
                            let tl = l + dist;
                            if tl >= cfg.n_layer {
                                break;
                            }
                            let Ffn::Moe { router: nr, router_b: nrb, norms: nn, .. } = &w.layers[tl].ffn else {
                                continue;
                            };
                            // that router's input, from this layer's hidden state
                            let nw = match nn {
                                Some(m) => &m.router_scale,
                                None => &w.layers[tl].ffn_norm,
                            };
                            let sc = if nn.is_some() { 1.0 / (d as f32).sqrt() } else { 1.0 };
                            let mut xp = vec![0f32; t * d];
                            for r in 0..t {
                                let inv = s.inv[r] * sc;
                                for i in 0..d {
                                    xp[r * d + i] = s.x[r * d + i] * inv * nw[i];
                                }
                            }
                            let mut lg = vec![0f32; t * ne];
                            project(pool, nr, &xp, t, d, &mut s.c, &mut lg, ne)?;
                            add_bias(&mut lg, nrb, t, ne);
                            // Chance that no token in the batch wants each expert, for experts not
                            // in memory (the only ones a read ahead is for).
                            let cached = cache.as_ref().map(|c| c.cached_mask(tl)).unwrap_or_default();
                            let mut unwanted = vec![1f32; ne];
                            let mut items = Vec::with_capacity(pr.width);
                            for r in 0..t {
                                items.clear();
                                for (rank, e) in
                                    top_k(&lg[r * ne..(r + 1) * ne], pr.width.min(ne)).into_iter().enumerate()
                                {
                                    if !cached.get(e).copied().unwrap_or(false) {
                                        unwanted[e] *= 1.0 - pr.chance(dist, rank);
                                        items.push((rank, e));
                                    }
                                }
                                pr.record(tl, r, dist, &items);
                            }
                            let mut want: Vec<(usize, f32)> =
                                (0..ne).map(|e| (e, 1.0 - unwanted[e])).filter(|&(_, p)| p >= pr.threshold).collect();
                            want.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
                            let want: Vec<usize> = want.into_iter().map(|w| w.0).collect();
                            if dist == 1 {
                                predicted[tl] = want.clone();
                            }
                            ahead.push((tl, want));
                        }
                    }
                    lap!(6);
                    // quantize each assignment's input row in the formats the experts need
                    let kg = act_kind(layout.gate.ty)?;
                    let ku = act_kind(layout.up.ty)?;
                    let kd = act_kind(layout.down.ty)?;
                    // quantize each row once, then copy it to every expert that wants it
                    s.c.quantize(kg, xin, t, d);
                    s.a.gather(&s.c, &order);
                    if ku != kg {
                        s.c.quantize(ku, xin, t, d);
                        s.b.gather(&s.c, &order);
                    }
                    s.h.prepare(kd, t * k, cfg.n_ff_exp);
                    lap!(7);
                    let mut wave_t = [0f64; 3];
                    let ffx = cfg.n_ff_exp;
                    let ctx = MoeCtx {
                        pool,
                        threads,
                        glu: cfg.glu_exp,
                        bias: bias.as_ref(),
                        act_g: &s.a,
                        act_u: if ku != kg { &s.b } else { &s.a },
                        act_h: &s.h,
                        eg: SyncPtr::new(s.eg.as_mut_ptr()),
                        eu: SyncPtr::new(s.eu.as_mut_ptr()),
                        ey: SyncPtr::new(s.ey.as_mut_ptr()),
                        start: &start,
                        count: &count,
                        ff: ffx,
                        d,
                        kd,
                        exp_scale: exp_scale.as_deref(),
                    };
                    match (resident, cache) {
                        (Some(res), _) => {
                            let views: Vec<(usize, ExpertView)> =
                                needed.iter().map(|&e| (e, resident_view(res, ffx, e))).collect();
                            let wt = ctx.wave(&views)?;
                            wave_t.iter_mut().zip(wt).for_each(|(a, b)| *a += b);
                        }
                        (None, Some(c)) => {
                            let mut pending = needed.clone();
                            pending.reverse(); // pop from the back in ascending order
                            let mut held: Vec<(usize, u32)> = Vec::new();
                            let mut prefetched = false;
                            let r = (|| -> Result<()> {
                                let mut stalled = Instant::now();
                                while !pending.is_empty() || !held.is_empty() {
                                    while let Some(&e) = pending.last() {
                                        match c.acquire(l, e) {
                                            Some(slot) => {
                                                held.push((e, slot));
                                                pending.pop();
                                            }
                                            None => break,
                                        }
                                    }
                                    // Once this layer has its slots, read ahead for coming layers,
                                    // nearest first, while this layer computes.
                                    if !prefetched {
                                        prefetched = true;
                                        for (tl, want) in &ahead {
                                            if !want.is_empty() {
                                                c.prefetch(*tl, want, tl - l);
                                            }
                                        }
                                    }
                                    if held.is_empty() {
                                        // Every slot is busy with reads in flight: wait for one to land.
                                        if stalled.elapsed().as_secs() > 60 {
                                            return Err(Error::Budget(
                                                "no expert slot became free within a minute".into(),
                                            ));
                                        }
                                        c.wait_progress(std::time::Duration::from_millis(50));
                                        continue;
                                    }
                                    stalled = Instant::now();
                                    let slots: Vec<u32> = held.iter().map(|h| h.1).collect();
                                    let ready = c.wait_any(&slots)?;
                                    let views: Vec<(usize, ExpertView)> =
                                        ready.iter().map(|&i| (held[i].0, c.view(held[i].1, l))).collect();
                                    let wt = ctx.wave(&views)?;
                                    wave_t.iter_mut().zip(wt).for_each(|(a, b)| *a += b);
                                    let mut keep = Vec::with_capacity(held.len());
                                    for (i, h) in held.drain(..).enumerate() {
                                        if ready.contains(&i) {
                                            c.release(h.1);
                                        } else {
                                            keep.push(h);
                                        }
                                    }
                                    held = keep;
                                }
                                Ok(())
                            })();
                            if r.is_err() {
                                for h in &held {
                                    c.release(h.1);
                                }
                            }
                            r?;
                        }
                        _ => return Err(Error::Format("experts are neither loaded nor streamed".into())),
                    }
                    if let Some(p) = prof.as_mut() {
                        // waiting for disk counts as gate/up time
                        let total = p.t.elapsed().as_secs_f64();
                        p.acc[9] += wave_t[1];
                        p.acc[10] += wave_t[2];
                        p.acc[8] += (total - wave_t[1] - wave_t[2]).max(0.0);
                        p.t = Instant::now();
                    }
                    // combine in a fixed order so results do not depend on arrival order
                    for r in 0..t {
                        let out = &mut s.proj[r * d..(r + 1) * d];
                        out.fill(0.0);
                        for j in 0..k {
                            let (_, wgt) = sel[r * k + j];
                            let y = &s.ey[slot_of[r * k + j] * d..(slot_of[r * k + j] + 1) * d];
                            for i in 0..d {
                                out[i] += wgt * y[i];
                            }
                        }
                    }
                    if let Some(nm) = norms {
                        for r in 0..t {
                            rmsnorm_inplace(&mut s.proj[r * d..(r + 1) * d], &nm.post_experts, eps);
                        }
                    }
                    if let Some(sh) = shared {
                        let mut so = vec![0f32; t * d];
                        let bufs = (&mut s.a, &mut s.h, &mut s.g[..], &mut s.u[..]);
                        gated_ffn(pool, cfg.glu, (&sh.gate, &sh.up, &sh.down), &s.xn, t, d, bufs, &mut so)?;
                        if let Some(nm) = norms {
                            for r in 0..t {
                                rmsnorm_inplace(&mut so[r * d..(r + 1) * d], &nm.post_shared, eps);
                            }
                        }
                        for r in 0..t {
                            let gate = match &sh.gate_inp {
                                Some(gi) => {
                                    let z: f32 = gi.iter().zip(&s.xn[r * d..(r + 1) * d]).map(|(a, b)| a * b).sum();
                                    math::sigmoidf(z)
                                }
                                None => 1.0,
                            };
                            for i in 0..d {
                                s.proj[r * d + i] += gate * so[r * d + i];
                            }
                        }
                    }
                }
            }
            {
                let pn = lw.ffn_post_norm.as_deref();
                let eps2 = cfg.post_norm_eps;
                rows_par(pool, &mut s.proj[..t * d], t, d, &|_, row| {
                    if let Some(pn) = pn {
                        rmsnorm_inplace(row, pn, eps2);
                    }
                });
                let pr = &s.proj[..t * d];
                rows_par(pool, &mut s.x[..t * d], t, d, &|r, row| {
                    for (i, x) in row.iter_mut().enumerate() {
                        *x += pr[r * d + i] * rscale;
                    }
                });
            }
            if let Some(pe) = &lw.per_layer {
                // x += norm(proj(gelu(gate . x) * this layer's slice of the token's embedding))
                let n = cfg.n_embd_per_layer;
                project(pool, &pe.gate, &s.x, t, d, &mut s.a, &mut s.pe, n)?;
                let (pl, nl) = (&s.pl, cfg.n_layer);
                rows_par(pool, &mut s.pe[..t * n], t, n, &|r, row| {
                    let off = (r * nl + l) * n;
                    crate::attn::glu_mul_inplace(Glu::Gelu, row, &pl[off..off + n]);
                });
                project(pool, &pe.proj, &s.pe, t, n, &mut s.a, &mut s.proj, d)?;
                let post = &pe.post_norm;
                rows_par(pool, &mut s.proj[..t * d], t, d, &|_, row| rmsnorm_inplace(row, post, eps));
                let pr = &s.proj[..t * d];
                let sc = lw.out_scale;
                rows_par(pool, &mut s.x[..t * d], t, d, &|r, row| {
                    for (i, x) in row.iter_mut().enumerate() {
                        *x += pr[r * d + i];
                    }
                    if let Some(sc) = sc {
                        row.iter_mut().for_each(|v| *v *= sc);
                    }
                });
            } else if let Some(sc) = lw.out_scale {
                rows_par(pool, &mut s.x[..t * d], t, d, &|_, row| row.iter_mut().for_each(|v| *v *= sc));
            }
            lap!(11);
        }

        // Logits (or hidden states) for the rows the items asked for, in item order
        let mut hidden = Vec::new();
        for (r, _) in out_rows.iter_mut() {
            *r = orig.binary_search(r).expect("output row kept");
        }
        if out_rows.is_empty() {
            return Ok(Vec::new());
        }
        let no = out_rows.len();
        let mut xo = vec![0f32; no * d];
        for (i, &(r, _)) in out_rows.iter().enumerate() {
            rmsnorm(&s.x[r * d..(r + 1) * d], &w.output_norm, eps, &mut xo[i * d..(i + 1) * d]);
        }
        // rows that want logits go through the output matrix
        let want: Vec<usize> = (0..no).filter(|&i| !out_rows[i].1).collect();
        let nvocab = w.output.rows();
        let mut logits = Vec::new();
        if !want.is_empty() {
            let mut xl = Vec::with_capacity(want.len() * d);
            for &i in &want {
                xl.extend_from_slice(&xo[i * d..(i + 1) * d]);
            }
            logits = vec![0f32; want.len() * nvocab];
            project(pool, &w.output, &xl, want.len(), d, &mut s.a, &mut logits, nvocab)?;
            if cfg.logit_scale != 0.0 {
                logits.iter_mut().for_each(|v| *v /= cfg.logit_scale);
            }
            if cfg.logit_mul != 0.0 {
                logits.iter_mut().for_each(|v| *v *= cfg.logit_mul);
            }
            if cfg.final_softcap != 0.0 {
                let cap = cfg.final_softcap;
                logits.iter_mut().for_each(|v| *v = math::tanhf(*v * (1.0 / cap)) * cap);
            }
        }
        lap!(12);
        let mut li = 0;
        for (i, &(_, h)) in out_rows.iter().enumerate() {
            if h {
                hidden.push(xo[i * d..(i + 1) * d].to_vec());
            } else {
                hidden.push(logits[li * nvocab..(li + 1) * nvocab].to_vec());
                li += 1;
            }
        }
        Ok(hidden)
    }

    /// Use `drafter`'s model to propose tokens in [`Engine::generate`] (speculative decoding).
    pub fn set_drafter(&mut self, drafter: Option<crate::draft::Drafter>) {
        self.drafter = drafter.map(Box::new);
    }

    pub fn has_drafter(&self) -> bool {
        self.drafter.is_some()
    }

    /// The draft model, if one is set (for callers that run their own decoding loop).
    pub fn drafter_mut(&mut self) -> Option<&mut crate::draft::Drafter> {
        self.drafter.as_deref_mut()
    }

    /// Whether the model has a classifier head (rerankers).
    pub fn has_classifier(&self) -> bool {
        self.w.cls_out.is_some()
    }

    /// The classifier head's scores for a pooled state (rerankers), if the model has one.
    /// Qwen3 rerankers give probabilities (a softmax over their labels), as llama.cpp does.
    pub fn classify(&self, h: &[f32]) -> Option<Vec<f32>> {
        let w = self.w.cls_out.as_ref()?;
        let m = w.mat();
        if m.cols != h.len() {
            return None;
        }
        let mut act = Act::default();
        act.quantize(act_kind(m.ty).ok()?, h, 1, m.cols);
        let mut out = vec![0f32; m.rows];
        gemm(&self.pool, &m, &act, &mut out, m.rows).ok()?;
        if let Some(b) = &self.w.cls_out_b {
            out.iter_mut().zip(b).for_each(|(o, b)| *o += b);
        }
        if self.cfg.arch.starts_with("qwen3") {
            let mx = out.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
            let mut sum = 0.0;
            for o in out.iter_mut() {
                *o = math::expf(*o - mx);
                sum += *o;
            }
            out.iter_mut().for_each(|o| *o /= sum);
        }
        Some(out)
    }

    /// Generate from a prompt with one sequence. `on_token` returns false to stop early.
    pub fn generate(
        &mut self,
        prompt: &[u32],
        max_new: usize,
        sampler: &mut Sampler,
        on_token: &mut dyn FnMut(u32) -> bool,
    ) -> Result<GenerationStats> {
        self.generate_ext(prompt, max_new, sampler, false, on_token)
    }

    /// Like [`Engine::generate`]; `ignore_eog` keeps going past end-of-text tokens (benchmarks).
    pub fn generate_ext(
        &mut self,
        prompt: &[u32],
        max_new: usize,
        sampler: &mut Sampler,
        ignore_eog: bool,
        on_token: &mut dyn FnMut(u32) -> bool,
    ) -> Result<GenerationStats> {
        if prompt.is_empty() {
            return Err(Error::Format("empty prompt".into()));
        }
        let mut seq = self.new_sequence(prompt.len() + max_new)?;
        let mut st = GenerationStats { prompt_tokens: prompt.len(), ..Default::default() };
        let t0 = Instant::now();
        let mb = self.opts.max_batch;
        let mut logits = Vec::new();
        let mut i = 0;
        while i < prompt.len() {
            let j = (i + mb).min(prompt.len());
            let last = j == prompt.len();
            let mut out =
                self.forward(&mut [BatchItem { seq: &mut seq, tokens: &prompt[i..j], logits: Logits::last_if(last) }])?;
            if last {
                logits = out.pop().unwrap_or_default();
            }
            i = j;
        }
        st.prefill_seconds = t0.elapsed().as_secs_f64();
        if max_new == 0 {
            return Ok(st);
        }
        let spec = self.opts.spec.clone();
        let mut planner = crate::spec::DraftPlanner::new(spec.max_draft);
        let mut costs = crate::spec::StepCosts::new(spec.max_draft);
        let mut first_token_at = None;
        let mut next = sampler.sample(&mut logits, &seq.tokens);
        'gen: loop {
            // emit `next`, the token chosen but not yet run through the model
            st.generated_tokens += 1;
            first_token_at.get_or_insert_with(Instant::now);
            if !on_token(next)
                || (!ignore_eog && self.tokenizer.is_eog(next))
                || st.generated_tokens >= max_new
                || seq.remaining() == 0
            {
                break;
            }
            // Guess what follows from earlier text, as many tokens as pays on this machine,
            // leaving room for the token chosen after the guesses.
            let room = (max_new - st.generated_tokens).min(seq.remaining()).saturating_sub(1);
            let draft = if let (Some(d), true) = (self.drafter.as_mut(), room > 0 && spec.max_draft > 0) {
                // a draft model: worth its own steps when its guesses are kept often enough;
                // now and then one guess anyway, to keep learning how often that is
                let mut want = planner.plan_with(&costs, d.relative_cost(costs.one_step())).min(room);
                if want == 0 && st.decode_steps % 8 == 0 {
                    want = 1;
                }
                if want > 0 {
                    let mut text = Vec::with_capacity(seq.tokens.len() + 1);
                    text.extend_from_slice(&seq.tokens);
                    text.push(next);
                    d.propose(&text, want, seq.capacity())?
                } else {
                    Vec::new()
                }
            } else {
                Vec::new()
            };
            let want = if self.drafter.is_some() { 0 } else { planner.plan(&costs).min(room) };
            let draft = if !draft.is_empty() || self.drafter.is_some() {
                draft
            } else if room > 0 && spec.max_draft > 0 && (want > 0 || !planner.watching()) {
                let mut text = Vec::with_capacity(seq.tokens.len() + 1);
                text.extend_from_slice(&seq.tokens);
                text.push(next);
                if want > 0 {
                    crate::spec::lookup(&text, &spec, want)
                } else {
                    // not worth guessing now: still check what the guesses would have been
                    planner.watch(crate::spec::lookup(&text, &spec, spec.max_draft.min(room)));
                    Vec::new()
                }
            } else {
                Vec::new()
            };
            st.decode_steps += 1;
            let ts = Instant::now();
            if draft.is_empty() {
                let mut out =
                    self.forward(&mut [BatchItem { seq: &mut seq, tokens: &[next], logits: Logits::Last }])?;
                costs.record(1, ts.elapsed().as_secs_f64());
                logits = out.pop().unwrap_or_default();
                next = sampler.sample(&mut logits, &seq.tokens);
                planner.observe(next);
                continue;
            }
            // Run `next` and the guesses in one step; logits after each of them.
            let base = seq.pos;
            let mut toks = Vec::with_capacity(draft.len() + 1);
            toks.push(next);
            toks.extend_from_slice(&draft);
            let mut out = self.forward(&mut [BatchItem { seq: &mut seq, tokens: &toks, logits: Logits::All }])?;
            costs.record(toks.len(), ts.elapsed().as_secs_f64());
            st.drafted += draft.len();
            let mut kept = 0;
            let mut chosen = None;
            for (i, &g) in draft.iter().enumerate() {
                let (tok, ok) = sampler.verify(&mut out[i], &seq.tokens[..base + 1 + i], g);
                if !ok {
                    chosen = Some(tok);
                    break;
                }
                kept += 1;
            }
            planner.record(draft.len(), kept);
            for &g in &draft[..kept] {
                st.accepted += 1;
                st.generated_tokens += 1;
                if !on_token(g) || (!ignore_eog && self.tokenizer.is_eog(g)) || st.generated_tokens >= max_new {
                    break 'gen;
                }
            }
            next = match chosen {
                Some(t) => t,
                // every guess kept: the logits after the last one give the next token
                None => sampler.sample(&mut out[draft.len()], &seq.tokens[..base + 1 + draft.len()]),
            };
            // keep `next`'s predecessor and the kept guesses; forget the rejected ones
            seq.truncate(base + 1 + kept);
        }
        // decode speed counts the time between the first and the last generated token
        st.decode_seconds = first_token_at.map(|f| f.elapsed().as_secs_f64()).unwrap_or(0.0);
        Ok(st)
    }
}

/// Expert `e`'s matrices among experts held in memory (`ff` rows each in gate and up).
fn resident_view<'a>(res: &'a weights::Resident, ff: usize, e: usize) -> ExpertView<'a> {
    let one = |t: &'a Tensor| {
        let (cols, rows) = (t.shape[0], t.shape[1]);
        let bytes = t.ty.row_bytes(cols).unwrap() * rows;
        QMat { ty: t.ty, rows, cols, data: &t.data()[e * bytes..(e + 1) * bytes], packed: t.packed }
    };
    match (&res.gate_up, &res.gate, &res.up) {
        (Some(gu), _, _) => {
            // gate rows, then up rows
            let both = one(gu);
            let half = both.data.len() / 2;
            ExpertView {
                gate: QMat { rows: ff, data: &both.data[..half], ..both },
                up: QMat { rows: ff, data: &both.data[half..], ..both },
                down: one(&res.down),
            }
        }
        (None, Some(g), Some(u)) => ExpertView { gate: one(g), up: one(u), down: one(&res.down) },
        _ => unreachable!("resident experts without gate and up"),
    }
}

struct MoeCtx<'a> {
    pool: &'a ThreadPool,
    threads: usize,
    glu: Glu,
    bias: Option<&'a ExpertBias>,
    act_g: &'a Act,
    act_u: &'a Act,
    act_h: &'a Act,
    eg: SyncPtr<f32>,
    eu: SyncPtr<f32>,
    ey: SyncPtr<f32>,
    start: &'a [usize],
    count: &'a [usize],
    ff: usize,
    d: usize,
    kd: ActKind,
    /// Multiplies each expert's output (Gemma 4).
    exp_scale: Option<&'a [f32]>,
}

impl MoeCtx<'_> {
    /// Run gate/up, activation and down for a set of experts whose weights are ready.
    /// Returns seconds spent in gate/up, activation and down.
    fn wave(&self, experts: &[(usize, ExpertView)]) -> Result<[f64; 3]> {
        if experts.is_empty() {
            return Ok([0.0; 3]);
        }
        let t0 = Instant::now();
        let (ff, d) = (self.ff, self.d);
        let gate_dot = quant::dot_fn(experts[0].1.gate.ty)?;
        let up_dot = quant::dot_fn(experts[0].1.up.ty)?;
        let down_dot = quant::dot_fn(experts[0].1.down.ty)?;
        let total_rows: usize = experts.iter().map(|(e, _)| self.count[*e]).sum();
        let target = (self.threads * 3).max(1);
        // gate and up
        let chunk = ((ff * experts.len()) / target).clamp(16, ff.max(16)).next_multiple_of(16);
        let nch = (ff + chunk - 1) / chunk;
        self.pool.run(experts.len() * nch, &|task| {
            let (wi, c) = (task / nch, task % nch);
            let (e, v) = &experts[wi];
            let (a0, a1) = (self.start[*e], self.start[*e] + self.count[*e]);
            let (r0, r1) = (c * chunk, ((c + 1) * chunk).min(ff));
            gemm_rows(&v.gate, self.act_g, a0, a1, self.eg, ff, r0, r1, gate_dot);
            gemm_rows(&v.up, self.act_u, a0, a1, self.eu, ff, r0, r1, up_dot);
        });
        let t1 = Instant::now();
        // activation, quantized for the down projection
        let assigned: Vec<(usize, usize)> = experts
            .iter()
            .flat_map(|(e, _)| (self.start[*e]..self.start[*e] + self.count[*e]).map(move |slot| (slot, *e)))
            .collect();
        let hb = act_row_bytes(self.kd, ff);
        let kd = self.kd;
        self.pool.run_ranges(assigned.len(), self.threads.min(assigned.len()), &|a, b| {
            let mut h = vec![0f32; ff];
            for &(slot, e) in &assigned[a..b] {
                // SAFETY: each assignment slot is handled by one task; rows hold ff values.
                let (g, u) = unsafe {
                    (
                        std::slice::from_raw_parts_mut(self.eg.add(slot * ff), ff),
                        std::slice::from_raw_parts_mut(self.eu.add(slot * ff), ff),
                    )
                };
                if let Some(bias) = self.bias {
                    g.iter_mut().zip(&bias.gate[e * ff..(e + 1) * ff]).for_each(|(x, b)| *x += b);
                    u.iter_mut().zip(&bias.up[e * ff..(e + 1) * ff]).for_each(|(x, b)| *x += b);
                }
                crate::attn::glu_mul(self.glu, g, u, &mut h);
                // SAFETY: the row belongs to this task.
                let o = unsafe { std::slice::from_raw_parts_mut(self.act_h.row_mut_ptr(slot).0, hb) };
                quant::quantize_into(kd, &h, o);
            }
        });
        let t2 = Instant::now();
        // down
        let chunk = ((d * experts.len()) / target).clamp(16, d.max(16)).next_multiple_of(16);
        let nch = (d + chunk - 1) / chunk;
        let _ = total_rows;
        self.pool.run(experts.len() * nch, &|task| {
            let (wi, c) = (task / nch, task % nch);
            let (e, v) = &experts[wi];
            let (a0, a1) = (self.start[*e], self.start[*e] + self.count[*e]);
            let (r0, r1) = (c * chunk, ((c + 1) * chunk).min(d));
            gemm_rows(&v.down, self.act_h, a0, a1, self.ey, d, r0, r1, down_dot);
        });
        if let Some(bias) = self.bias {
            for &(slot, e) in &assigned {
                // SAFETY: the down products above are done; each slot holds d values.
                let y = unsafe { std::slice::from_raw_parts_mut(self.ey.add(slot * d), d) };
                y.iter_mut().zip(&bias.down[e * d..(e + 1) * d]).for_each(|(x, b)| *x += b);
            }
        }
        if let Some(sc) = self.exp_scale {
            for &(slot, e) in &assigned {
                // SAFETY: as above.
                let y = unsafe { std::slice::from_raw_parts_mut(self.ey.add(slot * d), d) };
                y.iter_mut().for_each(|x| *x *= sc[e]);
            }
        }
        let t3 = Instant::now();
        Ok([(t1 - t0).as_secs_f64(), (t2 - t1).as_secs_f64(), (t3 - t2).as_secs_f64()])
    }
}

#[allow(clippy::too_many_arguments)]
/// Gemma 4's per-layer inputs for `toks` (rows of `s.x`, the scaled embeddings), into
/// `s.pl` (`[row][layer][width]`): each token's slices of the table, scaled by
/// `sqrt(width / 2)`, plus a normalized projection of its embedding, as llama.cpp folds the
/// scales.
fn per_layer_inputs(
    cfg: &Config,
    pool: &ThreadPool,
    pli: &weights::PerLayerInputs,
    toks: &[u32],
    s: &mut Scratch,
) -> Result<()> {
    let (t, d, n, nl) = (toks.len(), cfg.n_embd, cfg.n_embd_per_layer, cfg.n_layer);
    let all = n * nl;
    project(pool, &pli.model_proj, &s.x, t, d, &mut s.a, &mut s.pl, all)?;
    // norm(proj * 1/sqrt(d)) == norm(proj) with eps * d; the 1/sqrt(2) goes into the weights
    let eps = cfg.rms_eps / ((1.0 / (d as f32).sqrt()) * (1.0 / (d as f32).sqrt()));
    let w: Vec<f32> = pli.proj_norm.iter().map(|v| v * (1.0 / 2f32.sqrt())).collect();
    let tsc = (n as f32).sqrt() / 2f32.sqrt();
    let mut row = vec![0f32; all];
    let mut raw = Vec::new();
    for (r, &tok) in toks.iter().enumerate() {
        pli.table.read_row(tok as usize, &mut raw)?;
        quant::dequantize_row(pli.table.ty(), &raw, &mut row)?;
        for l in 0..nl {
            let o = r * all + l * n;
            rmsnorm_inplace(&mut s.pl[o..o + n], &w, eps);
            for i in 0..n {
                s.pl[o + i] += row[l * n + i] * tsc;
            }
        }
    }
    Ok(())
}

/// A Gated DeltaNet layer over the normalized rows `s.xn` (`t` rows of `items`, in order),
/// into `s.proj`; each item's recurrent state moves on by its tokens.
fn delta_layer(
    cfg: &Config,
    pool: &ThreadPool,
    dn: &weights::DeltaNet,
    l: usize,
    items: &mut [BatchItem],
    s: &mut Scratch,
    t: usize,
) -> Result<()> {
    let ss = cfg.ssm.as_ref().ok_or_else(|| Error::Format("recurrent layer without its sizes".into()))?;
    let d = cfg.n_embd;
    let eps = cfg.rms_eps;
    let (sk, nkh, nvh, vd, cd, dc) = (ss.d_state, ss.n_k_heads, ss.n_v_heads, ss.d_inner, ss.conv_dim(), ss.d_conv);
    let (kd, sv) = (ss.key_dim(), ss.head_v_dim());
    project_many(
        pool,
        &s.xn,
        t,
        d,
        &mut s.a,
        &mut [
            (&dn.wqkv, &mut s.dqkv[..], cd),
            (&dn.wz, &mut s.dz[..], vd),
            (&dn.wbeta, &mut s.dbeta[..], nvh),
            (&dn.walpha, &mut s.dalpha[..], nvh),
        ],
    )?;
    for r in 0..t {
        for h in 0..nvh {
            let i = r * nvh + h;
            s.dbeta[i] = delta::beta(s.dbeta[i]);
            s.dalpha[i] = delta::log_decay(s.dalpha[i], dn.dt_bias[h], dn.a[h]);
        }
    }
    // the convolution continues each sequence's history
    let (coff, soff) = delta::offsets(cfg, l);
    let mut spans = Vec::with_capacity(items.len());
    let mut r0 = 0;
    for it in items.iter_mut() {
        let len = it.tokens.len();
        let rs = it.seq.rs.as_mut().ok_or_else(|| Error::Format("sequence without a recurrent state".into()))?;
        delta::conv_silu(
            &s.dqkv[r0 * cd..(r0 + len) * cd],
            &mut rs.data[coff..coff + ss.conv_len()],
            &dn.conv,
            dc,
            cd,
            &mut s.dconv[r0 * cd..(r0 + len) * cd],
        );
        spans.push((r0, len));
        r0 += len;
    }
    for r in 0..t {
        for h in 0..nkh {
            delta::l2norm(&mut s.dconv[r * cd + h * sk..r * cd + (h + 1) * sk], eps);
            delta::l2norm(&mut s.dconv[r * cd + kd + h * sk..r * cd + kd + (h + 1) * sk], eps);
        }
    }
    // the delta rule: each (sequence, value head) runs its tokens in order
    {
        let states: Vec<SyncPtr<f32>> =
            items.iter_mut().map(|it| SyncPtr::new(it.seq.rs.as_mut().unwrap().data.as_mut_ptr())).collect();
        let out = SyncPtr::new(s.dout.as_mut_ptr());
        let (conv, g, beta) = (&s.dconv, &s.dalpha, &s.dbeta);
        let scale = 1.0 / (sv as f32).sqrt();
        let spans = &spans;
        pool.run(items.len() * nvh, &|ti| {
            let (i, h) = (ti / nvh, ti % nvh);
            let (r0, len) = spans[i];
            // SAFETY: each task owns one head of one sequence's state, and that head's
            // columns of the output rows.
            let st = unsafe { std::slice::from_raw_parts_mut(states[i].add(soff + h * sv * sv), sv * sv) };
            // value heads share key heads in turn (llama.cpp's files are ordered for this)
            let kh = h % nkh;
            for r in r0..r0 + len {
                let row = &conv[r * cd..(r + 1) * cd];
                let o = unsafe { std::slice::from_raw_parts_mut(out.add(r * vd + h * sv), sv) };
                delta::step(
                    st,
                    &row[kh * sk..(kh + 1) * sk],
                    &row[kd + kh * sk..kd + (kh + 1) * sk],
                    &row[2 * kd + h * sv..2 * kd + (h + 1) * sv],
                    delta::decay(g[r * nvh + h]),
                    beta[r * nvh + h],
                    scale,
                    o,
                );
            }
        });
    }
    // each head's output: RMS norm, times silu(z) (into z's rows)
    for r in 0..t {
        for h in 0..nvh {
            let o = &mut s.dout[r * vd + h * sv..r * vd + (h + 1) * sv];
            rmsnorm_inplace(o, &dn.norm, eps);
        }
        attn::silu_mul_inplace(&mut s.dz[r * vd..(r + 1) * vd], &s.dout[r * vd..(r + 1) * vd]);
    }
    project(pool, &dn.wout, &s.dz, t, vd, &mut s.a, &mut s.proj, d)
}

/// `f(row, x[row])` for each of `t` rows of `d` values, the rows shared among the pool's
/// threads (each row's arithmetic is the same wherever it runs).
fn rows_par(pool: &ThreadPool, x: &mut [f32], t: usize, d: usize, f: &(dyn Fn(usize, &mut [f32]) + Sync)) {
    if t < 8 || pool.active() == 1 {
        for r in 0..t {
            f(r, &mut x[r * d..(r + 1) * d]);
        }
        return;
    }
    let xp = SyncPtr::new(x.as_mut_ptr());
    pool.run_ranges(t, pool.active(), &|a, b| {
        for r in a..b {
            // SAFETY: each row is touched by exactly one task.
            f(r, unsafe { std::slice::from_raw_parts_mut(xp.add(r * d), d) });
        }
    });
}

fn norm_rows(pool: &ThreadPool, x: &[f32], out: &mut [f32], inv: &mut [f32], w: &[f32], eps: f32, t: usize, d: usize) {
    if t < 8 {
        for r in 0..t {
            inv[r] = rmsnorm(&x[r * d..(r + 1) * d], w, eps, &mut out[r * d..(r + 1) * d]);
        }
        return;
    }
    let op = SyncPtr::new(out.as_mut_ptr());
    let ip = SyncPtr::new(inv.as_mut_ptr());
    pool.run_ranges(t, pool.active(), &|a, b| {
        for r in a..b {
            // SAFETY: each row is written by exactly one task.
            let o = unsafe { std::slice::from_raw_parts_mut(op.add(r * d), d) };
            let iv = rmsnorm(&x[r * d..(r + 1) * d], w, eps, o);
            unsafe { *ip.add(r) = iv };
        }
    });
}

/// Several projections of the same input: x is quantized once per activation format.
fn project_many(
    pool: &ThreadPool,
    x: &[f32],
    t: usize,
    cols: usize,
    act: &mut Act,
    outs: &mut [(&Tensor, &mut [f32], usize)],
) -> Result<()> {
    for (wt, _, rows) in outs.iter() {
        let m = wt.mat();
        if m.cols != cols || m.rows != *rows {
            return Err(Error::Format(format!("{} is {}x{}, expected {}x{}", wt.name, m.rows, m.cols, rows, cols)));
        }
    }
    // matrices whose weights take the same activation format run in one parallel loop
    let mut i = 0;
    while i < outs.len() {
        let kind = act_kind(outs[i].0.ty)?;
        let mut j = i + 1;
        while j < outs.len() && act_kind(outs[j].0.ty)? == kind {
            j += 1;
        }
        act.quantize_par(pool, kind, x, t, cols);
        let group = &mut outs[i..j];
        let mats: Vec<QMat> = group.iter().map(|(wt, _, _)| wt.mat()).collect();
        let ldos: Vec<usize> = group.iter().map(|(_, _, rows)| *rows).collect();
        let mut bufs: Vec<&mut [f32]> = group.iter_mut().map(|(_, out, _)| &mut **out).collect();
        quant::gemm_many(pool, &mats, act, &mut bufs, &ldos)?;
        i = j;
    }
    Ok(())
}

/// out[t, rows] = W . x[t, cols], quantizing x for W's type.
fn project(
    pool: &ThreadPool,
    wt: &Tensor,
    x: &[f32],
    t: usize,
    cols: usize,
    act: &mut Act,
    out: &mut [f32],
    rows: usize,
) -> Result<()> {
    let m = wt.mat();
    if m.cols != cols || m.rows != rows {
        return Err(Error::Format(format!("{} is {}x{}, expected {}x{}", wt.name, m.rows, m.cols, rows, cols)));
    }
    act.quantize_par(pool, act_kind(wt.ty)?, x, t, cols);
    gemm(pool, &m, act, out, rows)?;
    Ok(())
}

/// Rows of the gate and up projections computed together by [`gated_ffn`]: one Q8_K block
/// (and eight Q8_0 blocks) of the down projection's input per token.
const FFN_SLAB: usize = 256;

/// Fewest tokens for which [`gated_ffn`] turns the gate and up outputs into the down
/// projection's input slab by slab (with fewer, the weights dominate and the plain path,
/// which streams each matrix whole, reads them faster).
const FFN_SLAB_MIN: usize = 16;

/// A gated feed-forward block: `out = down . glu(gate . x, up . x)` for `t` rows of `x`.
///
/// With a batch of tokens the gate and up rows are done 256 at a time and each slab becomes
/// the down projection's quantized input while it is still in cache, instead of writing both
/// outputs to memory and reading them back for the GLU and again for quantizing. Every value
/// goes through the same steps either way, so the results are the same bit for bit.
#[allow(clippy::too_many_arguments)]
fn gated_ffn(
    pool: &ThreadPool,
    glu: Glu,
    (gate, up, down): (&Tensor, &Tensor, &Tensor),
    x: &[f32],
    t: usize,
    d: usize,
    (a, h, g, u): (&mut Act, &mut Act, &mut [f32], &mut [f32]),
    out: &mut [f32],
) -> Result<()> {
    let ff = gate.rows();
    let kind = act_kind(gate.ty)?;
    let slabs = t >= FFN_SLAB_MIN && ff % FFN_SLAB == 0 && up.rows() == ff && act_kind(up.ty)? == kind;
    if !slabs || std::env::var_os("TUBALI_NO_FFN_SLABS").is_some() {
        project_many(pool, x, t, d, a, &mut [(gate, &mut g[..], ff), (up, &mut u[..], ff)])?;
        glu_mul_par(pool, glu, &mut g[..t * ff], &u[..t * ff]);
        return project(pool, down, g, t, ff, a, out, d);
    }
    let (gm, um, dm) = (gate.mat(), up.mat(), down.mat());
    for (wt, m, rows, cols) in [(gate, &gm, ff, d), (up, &um, ff, d), (down, &dm, d, ff)] {
        if m.rows != rows || m.cols != cols {
            return Err(Error::Format(format!("{} is {}x{}, expected {}x{}", wt.name, m.rows, m.cols, rows, cols)));
        }
    }
    a.quantize_par(pool, kind, x, t, d);
    let hk = act_kind(down.ty)?;
    h.prepare(hk, t, ff);
    let (dg, du) = (quant::dot_fn(gm.ty)?, quant::dot_fn(um.ty)?);
    let (hb, hs, hn) = (h.row_mut_ptr(0), h.stride(), act_row_bytes(hk, FFN_SLAB));
    let a = &*a;
    let n = ff / FFN_SLAB;
    let slab = |sl: usize| {
        thread_local! {
            static BUF: std::cell::RefCell<(F32Buf, F32Buf)> = std::cell::RefCell::new(Default::default());
        }
        BUF.with(|b| {
            let mut b = b.borrow_mut();
            if b.0.len() < t * FFN_SLAB {
                *b = (F32Buf::zeroed(t * FFN_SLAB), F32Buf::zeroed(t * FFN_SLAB));
            }
            let (gs, us) = &mut *b;
            let r0 = sl * FFN_SLAB;
            for (m, buf, dot) in [(&gm, &mut *gs, dg), (&um, &mut *us, du)] {
                let rb = m.row_bytes();
                let rows = QMat { rows: FFN_SLAB, data: &m.data[r0 * rb..(r0 + FFN_SLAB) * rb], ..*m };
                gemm_rows(&rows, a, 0, t, SyncPtr::new(buf.as_mut_ptr()), FFN_SLAB, 0, FFN_SLAB, dot);
            }
            attn::glu_mul_inplace(glu, &mut gs[..t * FFN_SLAB], &us[..t * FFN_SLAB]);
            let off = act_row_bytes(hk, r0);
            for i in 0..t {
                // SAFETY: row i of h holds act_row_bytes(hk, ff) bytes; this slab's blocks are
                // [off, off + hn) of it, written by this task only.
                let o = unsafe { std::slice::from_raw_parts_mut(hb.add(i * hs + off), hn) };
                quant::quantize_into(hk, &gs[i * FFN_SLAB..(i + 1) * FFN_SLAB], o);
            }
        });
    };
    // contiguous runs of slabs per thread (one stream of weights each), then help the others
    let parts = pool.active().min(n).max(1);
    let seg = |p: usize| (p * n / parts, (p + 1) * n / parts);
    let next: Vec<AtomicU64> = (0..parts).map(|p| AtomicU64::new(seg(p).0 as u64)).collect();
    let run = |q: usize| loop {
        let sl = next[q].fetch_add(1, Ordering::Relaxed) as usize;
        if sl >= seg(q).1 {
            break;
        }
        slab(sl);
    };
    pool.run(parts, &|p| {
        run(p);
        for q in (p + 1..parts).chain(0..p) {
            run(q);
        }
    });
    gemm(pool, &dm, h, out, d)?;
    Ok(())
}

/// [`crate::attn::glu_mul_inplace`] with the values shared among the pool's threads (each
/// value is computed the same way wherever it lands).
fn glu_mul_par(pool: &ThreadPool, kind: Glu, g: &mut [f32], u: &[f32]) {
    let n = g.len().min(u.len());
    let parts = pool.active().min(n / 4096).max(1);
    if parts == 1 {
        return crate::attn::glu_mul_inplace(kind, &mut g[..n], &u[..n]);
    }
    let gp = SyncPtr::new(g.as_mut_ptr());
    pool.run(parts, &|p| {
        // chunks of whole cache lines
        let (a, b) = ((p * n / parts) & !15, if p + 1 == parts { n } else { ((p + 1) * n / parts) & !15 });
        // SAFETY: each task takes its own range of g.
        let gs = unsafe { std::slice::from_raw_parts_mut(gp.add(a), b - a) };
        crate::attn::glu_mul_inplace(kind, gs, &u[a..b]);
    });
}

fn add_bias(x: &mut [f32], b: &Option<Vec<f32>>, t: usize, n: usize) {
    if let Some(b) = b {
        for r in 0..t {
            for i in 0..n {
                x[r * n + i] += b[i];
            }
        }
    }
}
