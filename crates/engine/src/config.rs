//! Model hyperparameters read from GGUF metadata.

use crate::{Error, Result};
use tubali_core::gguf::Gguf;

#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize)]
pub enum RopeStyle {
    /// Rotate pairs of neighbouring values (ggml "normal": Llama, Granite, Mixtral).
    Interleaved,
    /// Rotate value i with value i + n/2 (ggml "neox": Qwen, OLMoE).
    Halves,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize)]
pub enum QkNorm {
    None,
    /// RMS norm over each head (Qwen3).
    PerHead,
    /// RMS norm over the whole projection (OLMoE).
    Full,
}

/// How a model turns per-token hidden states into one vector (`{arch}.pooling_type`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize)]
pub enum Pooling {
    /// Not an embedding model (generative); embeddings then average the tokens.
    None,
    Mean,
    /// The first token's state.
    Cls,
    /// The last token's state.
    Last,
    /// A reranker: the last token's state through the classifier head.
    Rank,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize)]
pub enum Gating {
    Softmax,
    Sigmoid,
    /// Pick the top experts by raw score, then softmax over just those (gpt-oss).
    SoftmaxWeight,
}

/// The gated activation of a feed-forward block: `h = act(gate) * up`.
#[derive(Clone, Copy, Debug, PartialEq, serde::Serialize)]
pub enum Glu {
    /// SiLU (Llama, Qwen, Mistral, Granite, Phi).
    Silu,
    /// GELU with the tanh approximation (Gemma).
    Gelu,
    /// gpt-oss: `x * sigmoid(alpha * x) * (clamp(up, -limit, limit) + 1)` where `x = min(gate, limit)`.
    SwigluOai { alpha: f32, limit: f32 },
}

/// Rotary position settings for a group of layers (ggml's rope, with YaRN).
#[derive(Clone, Debug, PartialEq, serde::Serialize)]
pub struct Rope {
    pub base: f32,
    /// Positions are multiplied by this (1 / the linear or YaRN scaling factor).
    pub freq_scale: f32,
    /// YaRN's blend of interpolated and original frequencies (0: plain rope).
    pub ext_factor: f32,
    /// Multiplies cos and sin (YaRN's magnitude correction, LongRoPE's attention factor).
    pub attn_factor: f32,
    pub beta_fast: f32,
    pub beta_slow: f32,
    /// The context the model was trained at before scaling.
    pub n_ctx_orig: usize,
}

impl Default for Rope {
    fn default() -> Rope {
        Rope {
            base: 10000.0,
            freq_scale: 1.0,
            ext_factor: 0.0,
            attn_factor: 1.0,
            beta_fast: 32.0,
            beta_slow: 1.0,
            n_ctx_orig: 4096,
        }
    }
}

/// Sizes of Gated DeltaNet layers (linear attention with a recurrent state: Qwen3.5,
/// Qwen3.6, Qwen3.8, Qwen3-Next).
#[derive(Clone, Debug, PartialEq, serde::Serialize)]
pub struct Ssm {
    /// Taps of the short causal convolution over Q, K and V.
    pub d_conv: usize,
    /// Size of a key head, and of a value head (the state of one head is `d_state x d_state`).
    pub d_state: usize,
    pub n_k_heads: usize,
    pub n_v_heads: usize,
    /// Width of all value heads together.
    pub d_inner: usize,
}

impl Ssm {
    pub fn key_dim(&self) -> usize {
        self.d_state * self.n_k_heads
    }
    pub fn head_v_dim(&self) -> usize {
        self.d_inner / self.n_v_heads
    }
    /// Channels of the convolution: Q, K and V.
    pub fn conv_dim(&self) -> usize {
        2 * self.key_dim() + self.d_inner
    }
    /// f32 values of one layer's convolution history (its last `d_conv - 1` inputs).
    pub fn conv_len(&self) -> usize {
        (self.d_conv - 1) * self.conv_dim()
    }
    /// f32 values of one layer's delta-rule state (one square matrix per value head).
    pub fn state_len(&self) -> usize {
        self.n_v_heads * self.head_v_dim() * self.head_v_dim()
    }
}

#[derive(Clone, Debug, serde::Serialize)]
pub struct Config {
    pub arch: String,
    pub name: String,
    pub n_vocab: usize,
    pub n_embd: usize,
    pub n_layer: usize,
    pub n_head: usize,
    pub n_head_kv: usize,
    pub head_dim: usize,
    pub head_dim_v: usize,
    pub n_ff: usize,
    pub ctx_train: usize,
    pub rms_eps: f32,
    pub rope_dim: usize,
    pub rope_style: RopeStyle,
    /// Rope for full-attention layers.
    pub rope: Rope,
    /// Rope for sliding-window layers.
    pub rope_swa: Rope,
    /// Sliding window size (0: none).
    pub n_swa: usize,
    /// Which layers use the sliding window.
    pub swa: Vec<bool>,
    /// Layers without rotary positions (Muse Glimmer's full-attention layers).
    pub nope: Vec<bool>,
    /// Rotated pairs that M-RoPE turns by a position text tokens leave at 0 (its fourth section).
    pub rope_fixed: Vec<bool>,
    /// Per layer, for models whose layers differ (Gemma 4): query heads, KV heads, key and
    /// value head sizes, rotated dimensions. Empty: every layer uses the scalar fields, which
    /// otherwise hold the largest value.
    pub heads: Vec<usize>,
    pub kv_heads: Vec<usize>,
    pub head_dims: Vec<usize>,
    pub head_dims_v: Vec<usize>,
    pub rope_dims: Vec<usize>,
    /// Layers that attend over another layer's KV instead of keeping their own (Gemma 4).
    pub kv_source: Vec<Option<usize>>,
    /// Values go through a weightless RMS norm (Gemma 4).
    pub v_norm: bool,
    /// Width of each layer's slice of the per-layer token embeddings (Gemma 4 E2B and E4B).
    pub n_embd_per_layer: usize,
    /// Gated DeltaNet layers (recurrent state, no KV cache).
    pub recurrent: Vec<bool>,
    pub ssm: Option<Ssm>,
    /// Multi-token prediction layers after the main ones (not run in the main pass).
    pub n_nextn: usize,
    /// The query projection gives a query and an output gate per head (Qwen3.5, Qwen3-Next).
    pub q_gate: bool,
    pub qk_norm: QkNorm,
    pub n_expert: usize,
    pub n_expert_used: usize,
    pub n_ff_exp: usize,
    pub n_ff_shexp: usize,
    pub norm_topk: bool,
    pub expert_weights_scale: f32,
    pub gating: Gating,
    /// Activation of dense feed-forward blocks and shared experts.
    pub glu: Glu,
    /// Activation of routed experts.
    pub glu_exp: Glu,
    /// Logits become `cap * tanh(logits / cap)` (0: off).
    pub final_softcap: f32,
    pub embed_scale: f32,
    /// RMS-normalize the embeddings, with no weight (Muse Glimmer).
    pub embed_norm: bool,
    /// Epsilon of the post-attention and post-feed-forward norms.
    pub post_norm_eps: f32,
    /// Logits are multiplied by this (0: off; Muse Glimmer).
    pub logit_mul: f32,
    pub residual_scale: f32,
    pub attn_scale: f32,
    pub logit_scale: f32,
    pub pooling: Pooling,
}

impl Default for Config {
    /// A small Llama-shaped model (for tests).
    fn default() -> Config {
        Config {
            arch: "llama".into(),
            name: String::new(),
            n_vocab: 32,
            n_embd: 64,
            n_layer: 1,
            n_head: 1,
            n_head_kv: 1,
            head_dim: 64,
            head_dim_v: 64,
            n_ff: 128,
            ctx_train: 2048,
            rms_eps: 1e-5,
            rope_dim: 64,
            rope_style: RopeStyle::Interleaved,
            rope: Rope::default(),
            rope_swa: Rope::default(),
            n_swa: 0,
            swa: vec![false],
            nope: vec![false],
            rope_fixed: Vec::new(),
            heads: Vec::new(),
            kv_heads: Vec::new(),
            head_dims: Vec::new(),
            head_dims_v: Vec::new(),
            rope_dims: Vec::new(),
            kv_source: Vec::new(),
            v_norm: false,
            n_embd_per_layer: 0,
            recurrent: vec![false],
            ssm: None,
            n_nextn: 0,
            q_gate: false,
            qk_norm: QkNorm::None,
            n_expert: 0,
            n_expert_used: 0,
            n_ff_exp: 0,
            n_ff_shexp: 0,
            norm_topk: false,
            expert_weights_scale: 1.0,
            gating: Gating::Softmax,
            glu: Glu::Silu,
            glu_exp: Glu::Silu,
            final_softcap: 0.0,
            embed_scale: 0.0,
            embed_norm: false,
            post_norm_eps: 1e-5,
            logit_mul: 0.0,
            residual_scale: 0.0,
            attn_scale: 0.125,
            logit_scale: 0.0,
            pooling: Pooling::None,
        }
    }
}

const SUPPORTED: &[&str] = &[
    "llama",
    "mistral",
    "qwen2",
    "qwen3",
    "qwen2moe",
    "qwen3moe",
    "olmoe",
    "granite",
    "granitemoe",
    "granitemoeshared",
    "gemma3",
    "phi3",
    "gpt-oss",
    "muse-glimmer",
    "qwen35",
    "qwen35moe",
    "gemma4",
];

impl Config {
    pub fn from_gguf(g: &Gguf) -> Result<Config> {
        let arch = g.arch().to_string();
        if !SUPPORTED.contains(&arch.as_str()) {
            return Err(Error::Unsupported(format!("architecture '{arch}' (supported: {})", SUPPORTED.join(", "))));
        }
        let k = |s: &str| format!("{arch}.{s}");
        let req = |s: &str| -> Result<usize> {
            g.get_u64(&k(s)).map(|v| v as usize).ok_or_else(|| Error::Format(format!("missing {arch}.{s}")))
        };
        let n_embd = req("embedding_length")?;
        let qwen35 = matches!(arch.as_str(), "qwen35" | "qwen35moe");
        let block_count = req("block_count")?;
        // Qwen3.5 files can carry multi-token prediction layers after the main ones
        let n_nextn = if qwen35 { g.get_u64(&k("nextn_predict_layers")).unwrap_or(0) as usize } else { 0 };
        if n_nextn >= block_count {
            return Err(Error::Format("no layers left after the multi-token prediction layers".into()));
        }
        let n_layer = block_count - n_nextn;
        let gemma4 = arch == "gemma4";
        // a value per layer, from an array or one number for all
        let layer_vals = |s: &str| -> Option<Vec<usize>> {
            let mut v: Vec<usize> = match g.get(&k(s))? {
                tubali_core::gguf::Value::Arr(a) => a.iter().map(|x| x.as_u64().unwrap_or(0) as usize).collect(),
                v => vec![v.as_u64()? as usize; n_layer],
            };
            v.resize(n_layer, *v.last().unwrap_or(&0));
            Some(v)
        };
        let heads = layer_vals("attention.head_count").ok_or_else(|| Error::Format("missing head count".into()))?;
        let kv_heads = layer_vals("attention.head_count_kv").unwrap_or_else(|| heads.clone());
        let n_head = *heads.iter().max().unwrap_or(&0);
        let n_head_kv = *kv_heads.iter().max().unwrap_or(&0);
        if n_head == 0 || n_head_kv == 0 {
            return Err(Error::Format("bad head counts".into()));
        }
        if !gemma4 && (heads.iter().any(|&h| h != n_head) || kv_heads.iter().any(|&h| h != n_head_kv)) {
            return Err(Error::Unsupported("head counts that differ between layers".into()));
        }
        let head_dim_full = g.get_u64(&k("attention.key_length")).map(|v| v as usize).unwrap_or(n_embd / n_head);
        let head_dim_v_full = g.get_u64(&k("attention.value_length")).map(|v| v as usize).unwrap_or(head_dim_full);
        let head_dim_swa = g.get_u64(&k("attention.key_length_swa")).map(|v| v as usize).unwrap_or(head_dim_full);
        let head_dim_v_swa = g.get_u64(&k("attention.value_length_swa")).map(|v| v as usize).unwrap_or(head_dim_v_full);
        let head_dim = head_dim_full.max(head_dim_swa);
        let head_dim_v = head_dim_v_full.max(head_dim_v_swa);
        let n_vocab = g
            .get_u64(&k("vocab_size"))
            .map(|v| v as usize)
            .or_else(|| g.get_arr("tokenizer.ggml.tokens").map(|a| a.len()))
            .ok_or_else(|| Error::Format("unknown vocabulary size".into()))?;
        // the widest dense feed-forward (Gemma 4 E2B doubles some layers')
        let n_ff = layer_vals("feed_forward_length").and_then(|v| v.into_iter().max()).unwrap_or(0);
        let n_expert = g.get_u64(&k("expert_count")).unwrap_or(0) as usize;
        let n_expert_used = g.get_u64(&k("expert_used_count")).unwrap_or(0) as usize;
        // The expert width is not always in the metadata (Mixtral and Granite use
        // feed_forward_length), so read it from the first expert tensor.
        let n_ff_exp = (0..g.get_u64(&k("block_count")).unwrap_or(0))
            .find_map(|i| g.tensor(&format!("blk.{i}.ffn_gate_exps.weight")).map(|t| t.shape[1] as usize))
            .or_else(|| g.get_u64(&k("expert_feed_forward_length")).map(|v| v as usize))
            .unwrap_or(0);
        let n_ff_shexp = g.get_u64(&k("expert_shared_feed_forward_length")).unwrap_or(0) as usize;
        let rope_style = match arch.as_str() {
            "qwen2" | "qwen3" | "qwen2moe" | "qwen3moe" | "olmoe" | "gemma3" | "phi3" | "gpt-oss" | "qwen35"
            | "qwen35moe" | "gemma4" => RopeStyle::Halves,
            _ => RopeStyle::Interleaved,
        };
        let qk_norm = match arch.as_str() {
            "qwen3" | "qwen3moe" | "gemma3" | "muse-glimmer" | "qwen35" | "qwen35moe" | "gemma4" => QkNorm::PerHead,
            "olmoe" => QkNorm::Full,
            _ => QkNorm::None,
        };
        let default_norm =
            matches!(arch.as_str(), "llama" | "mistral" | "qwen3moe" | "granitemoe" | "granitemoeshared");
        // llama.cpp always normalizes Qwen3.5's expert weights, whatever the file says
        let norm_topk = matches!(arch.as_str(), "qwen35moe" | "gemma4")
            || g.get_bool(&k("expert_weights_norm")).unwrap_or(default_norm);
        let gating = match g.get_u64(&k("expert_gating_func")) {
            _ if arch == "gpt-oss" => Gating::SoftmaxWeight,
            Some(2) => Gating::Sigmoid,
            Some(3) => Gating::SoftmaxWeight,
            _ => Gating::Softmax,
        };
        let f32k = |s: &str| g.get_f64(&k(s)).map(|v| v as f32);
        let ctx_train = g.get_u64(&k("context_length")).unwrap_or(4096) as usize;

        // Rope, as llama.cpp sets it up (llama-model.cpp load_hparams, llama-context.cpp).
        let scaling = g.get_str(&k("rope.scaling.type")).unwrap_or("linear").to_string();
        let factor = f32k("rope.scaling.factor").or(f32k("rope.scale_linear")).unwrap_or(0.0);
        let freq_scale = match scaling.as_str() {
            "none" => 1.0,
            "linear" | "yarn" => {
                if factor == 0.0 {
                    1.0
                } else {
                    1.0 / factor
                }
            }
            other => {
                eprintln!("note: rope scaling '{other}' is not applied; quality may drop past the training context");
                1.0
            }
        };
        let ext_factor = f32k("rope.scaling.yarn_ext_factor").filter(|&v| v >= 0.0).unwrap_or(if scaling == "yarn" {
            1.0
        } else {
            0.0
        });
        let mscale = |s: f32, m: f32| if s <= 1.0 { 1.0 } else { 0.1 * m * s.ln() + 1.0 };
        let mut attn_factor = f32k("rope.scaling.yarn_attn_factor").unwrap_or(1.0);
        if ext_factor != 0.0 {
            let fac = 1.0 / freq_scale;
            let log_mul = f32k("rope.scaling.yarn_log_multiplier").unwrap_or(0.0);
            attn_factor = if log_mul != 0.0 { mscale(fac, 1.0) / mscale(fac, log_mul) } else { mscale(fac, 1.0) };
            // ggml multiplies by (1 + 0.1 ln(1 / freq_scale)) again when ext_factor is set
            attn_factor *= 1.0 / (1.0 + 0.1 * fac.ln());
        }
        attn_factor *= f32k("rope.scaling.attn_factor").unwrap_or(1.0);
        let rope = Rope {
            base: f32k("rope.freq_base").unwrap_or(10000.0),
            freq_scale,
            ext_factor,
            attn_factor,
            beta_fast: f32k("rope.scaling.yarn_beta_fast").unwrap_or(32.0),
            beta_slow: f32k("rope.scaling.yarn_beta_slow").unwrap_or(1.0),
            n_ctx_orig: g
                .get_u64(&k("rope.scaling.original_context_length"))
                .map(|v| v as usize)
                .filter(|&v| v > 0)
                .unwrap_or(ctx_train),
        };

        // Sliding-window layers: gpt-oss alternates (even layers slide); Gemma 3 slides five
        // layers in six. A per-layer array in the file overrides the pattern.
        let n_swa = match arch.as_str() {
            "gemma3" | "gpt-oss" | "muse-glimmer" | "gemma4" => {
                g.get_u64(&k("attention.sliding_window")).unwrap_or(0) as usize
            }
            // llama.cpp turns Phi-3's window off (the converted files describe it wrongly)
            _ => 0,
        };
        let mut swa = vec![false; n_layer];
        let mut rope_swa = rope.clone();
        if n_swa > 0 {
            let pattern = match g.get(&k("attention.sliding_window_pattern")) {
                Some(tubali_core::gguf::Value::Arr(a)) => {
                    let v: Vec<bool> = a.iter().map(|x| x.as_u64().unwrap_or(0) != 0).collect();
                    if v.len() == n_layer {
                        swa = v;
                    }
                    None
                }
                Some(v) => v.as_u64().map(|x| x as usize),
                None => Some(match arch.as_str() {
                    "gpt-oss" => 2,
                    "muse-glimmer" => 4,
                    _ => 6,
                }),
            };
            if let Some(p) = pattern {
                for (il, s) in swa.iter_mut().enumerate() {
                    *s = p == 0 || il % p < p - 1;
                }
            }
            if arch == "gemma3" {
                // llama.cpp: local layers keep plain rope at base 10000 unless the file says otherwise
                rope_swa.base = f32k("rope.freq_base_swa").unwrap_or(10000.0);
                rope_swa.freq_scale = 1.0;
            } else {
                rope_swa.base = f32k("rope.freq_base_swa").unwrap_or(rope.base);
            }
        }
        // Per-layer attention shapes: Gemma 4's sliding-window layers have smaller heads (and
        // more KV heads) than its full-attention layers, and its last layers can reuse the KV
        // of the last layer of the same kind that keeps its own.
        let rope_dim_full = g.get_u64(&k("rope.dimension_count")).map(|v| v as usize).unwrap_or(head_dim_full);
        let rope_dim_swa = g.get_u64(&k("rope.dimension_count_swa")).map(|v| v as usize).unwrap_or(rope_dim_full);
        let (head_dims, head_dims_v, rope_dims, kv_source) = if gemma4 {
            let shared = g.get_u64(&k("attention.shared_kv_layers")).unwrap_or(0) as usize;
            let own = n_layer.saturating_sub(shared);
            if shared > 0 && own < 2 {
                return Err(Error::Format("too many layers share KV".into()));
            }
            (
                swa.iter().map(|&w| if w { head_dim_swa } else { head_dim_full }).collect(),
                swa.iter().map(|&w| if w { head_dim_v_swa } else { head_dim_v_full }).collect(),
                swa.iter().map(|&w| if w { rope_dim_swa } else { rope_dim_full }).collect::<Vec<usize>>(),
                (0..n_layer).map(|l| (l >= own).then(|| own - if swa[l] { 2 } else { 1 })).collect::<Vec<_>>(),
            )
        } else {
            (Vec::new(), Vec::new(), Vec::new(), Vec::new())
        };
        if kv_source.iter().enumerate().any(|(l, s)| s.is_some_and(|s| swa[s] != swa[l])) {
            return Err(Error::Format("a layer shares the KV of a layer of the other kind".into()));
        }
        // Muse Glimmer rotates positions only in its sliding-window layers
        let nope: Vec<bool> = match arch.as_str() {
            "muse-glimmer" => swa.iter().map(|&w| !w).collect(),
            _ => vec![false; n_layer],
        };
        // Gated DeltaNet layers: listed in the file, or all but every full_attention_interval-th
        let (recurrent, ssm) = if qwen35 {
            let mut rec: Vec<bool> = match g.get_arr(&k("attention.recurrent_layers")) {
                Some(a) => a.iter().map(|v| v.as_bool().unwrap_or(false)).collect(),
                None => {
                    let every = g.get_u64(&k("full_attention_interval")).unwrap_or(4).max(1) as usize;
                    (0..n_layer).map(|i| (i + 1) % every != 0).collect()
                }
            };
            rec.resize(n_layer, false);
            let ssm = Ssm {
                d_conv: req("ssm.conv_kernel")?,
                d_state: req("ssm.state_size")?,
                n_k_heads: req("ssm.group_count")?,
                n_v_heads: req("ssm.time_step_rank")?,
                d_inner: req("ssm.inner_size")?,
            };
            if ssm.d_conv < 1
                || ssm.n_k_heads == 0
                || ssm.n_v_heads == 0
                || ssm.n_v_heads % ssm.n_k_heads != 0
                || ssm.d_inner % ssm.n_v_heads != 0
                || ssm.head_v_dim() != ssm.d_state
            {
                return Err(Error::Format(format!("unsupported linear-attention sizes {ssm:?}")));
            }
            (rec, Some(ssm))
        } else {
            (vec![false; n_layer], None)
        };
        // M-RoPE (Qwen3.5 rotates with interleaved sections): text tokens take position
        // p in the first three sections and 0 in the fourth.
        let rope_dim = g.get_u64(&k("rope.dimension_count")).map(|v| v as usize).unwrap_or(head_dim);
        let rope_fixed: Vec<bool> = match g.get_arr(&k("rope.dimension_sections")) {
            Some(a) if qwen35 => {
                let sec: Vec<usize> = a.iter().map(|v| v.as_u64().unwrap_or(0) as usize).take(4).collect();
                let sec = [0, 1, 2, 3].map(|i| sec.get(i).copied().unwrap_or(0));
                let total: usize = sec.iter().sum();
                if total == 0 {
                    Vec::new()
                } else {
                    (0..rope_dim / 2)
                        .map(|i| {
                            let s = i % total;
                            !((s % 3 == 1 && s < 3 * sec[1])
                                || (s % 3 == 2 && s < 3 * sec[2])
                                || (s % 3 == 0 && s < 3 * sec[0]))
                        })
                        .collect()
                }
            }
            _ => Vec::new(),
        };
        let rope_fixed = if rope_fixed.iter().any(|&f| f) { rope_fixed } else { Vec::new() };
        let (glu, glu_exp) = match arch.as_str() {
            "gemma3" | "gemma4" => (Glu::Gelu, Glu::Gelu),
            "gpt-oss" => (Glu::Silu, Glu::SwigluOai { alpha: 1.702, limit: 7.0 }),
            _ => (Glu::Silu, Glu::Silu),
        };
        let attn_scale_meta = f32k("attention.scale").unwrap_or(0.0);
        let attn_scale = if attn_scale_meta != 0.0 {
            attn_scale_meta
        } else if gemma4 {
            // queries and keys are normalized; Gemma 4 does not scale the scores
            1.0
        } else if arch == "gemma3" && n_layer == 62 {
            // Gemma 3 27B scales queries by 1/sqrt(n_embd / n_head) rather than the head size
            1.0 / ((n_embd / n_head) as f32).sqrt()
        } else {
            1.0 / (head_dim as f32).sqrt()
        };
        let cfg = Config {
            name: g.get_str("general.name").unwrap_or("").to_string(),
            n_vocab,
            n_embd,
            n_layer,
            n_head,
            n_head_kv,
            head_dim,
            head_dim_v,
            n_ff,
            ctx_train,
            rms_eps: g.get_f64(&k("attention.layer_norm_rms_epsilon")).unwrap_or(1e-6) as f32,
            rope_dim: if gemma4 { rope_dim_full.max(rope_dim_swa) } else { rope_dim },
            rope_style,
            rope,
            rope_swa,
            n_swa,
            heads: if gemma4 { heads } else { Vec::new() },
            kv_heads: if gemma4 { kv_heads } else { Vec::new() },
            head_dims,
            head_dims_v,
            rope_dims,
            kv_source,
            v_norm: gemma4,
            n_embd_per_layer: g.get_u64(&k("embedding_length_per_layer_input")).unwrap_or(0) as usize,
            swa,
            nope,
            rope_fixed,
            recurrent,
            ssm,
            n_nextn,
            q_gate: qwen35,
            qk_norm,
            n_expert,
            n_expert_used,
            n_ff_exp,
            n_ff_shexp,
            norm_topk,
            expert_weights_scale: g.get_f64(&k("expert_weights_scale")).unwrap_or(1.0) as f32,
            gating,
            glu,
            glu_exp,
            final_softcap: f32k("final_logit_softcapping").unwrap_or(0.0),
            embed_scale: match arch.as_str() {
                "gemma3" | "gemma4" => (n_embd as f32).sqrt(),
                _ => f32k("embedding_scale").unwrap_or(0.0),
            },
            embed_norm: arch == "muse-glimmer",
            post_norm_eps: if arch == "muse-glimmer" {
                1e-8
            } else {
                g.get_f64(&k("attention.layer_norm_rms_epsilon")).unwrap_or(1e-6) as f32
            },
            logit_mul: if arch == "muse-glimmer" { f32k("logit_scale").unwrap_or(0.0) } else { 0.0 },
            residual_scale: g.get_f64(&k("residual_scale")).unwrap_or(0.0) as f32,
            attn_scale,
            logit_scale: if arch == "muse-glimmer" { 0.0 } else { g.get_f64(&k("logit_scale")).unwrap_or(0.0) as f32 },
            pooling: match g.get_u64(&k("pooling_type")) {
                Some(1) => Pooling::Mean,
                Some(2) => Pooling::Cls,
                Some(3) => Pooling::Last,
                Some(4) => Pooling::Rank,
                _ => Pooling::None,
            },
            arch,
        };
        if cfg.n_head % cfg.n_head_kv != 0 {
            return Err(Error::Format("head count is not a multiple of the KV head count".into()));
        }
        for l in 0..cfg.n_layer {
            let (rd, hd) = (cfg.rope_dim_of(l), cfg.hd_of(l));
            if rd > hd || rd % 2 != 0 {
                return Err(Error::Format("bad rope dimension".into()));
            }
            if cfg.heads_of(l) % cfg.kv_heads_of(l) != 0 {
                return Err(Error::Format("head count is not a multiple of the KV head count".into()));
            }
        }
        if cfg.n_expert > 0 && (cfg.n_expert_used == 0 || cfg.n_expert_used > cfg.n_expert) {
            return Err(Error::Format("bad expert counts".into()));
        }
        Ok(cfg)
    }

    pub fn is_moe(&self) -> bool {
        self.n_expert > 0
    }

    /// Query heads of layer `l`.
    pub fn heads_of(&self, l: usize) -> usize {
        self.heads.get(l).copied().unwrap_or(self.n_head)
    }
    /// KV heads of layer `l`.
    pub fn kv_heads_of(&self, l: usize) -> usize {
        self.kv_heads.get(l).copied().unwrap_or(self.n_head_kv)
    }
    /// Key (and query) head size of layer `l`.
    pub fn hd_of(&self, l: usize) -> usize {
        self.head_dims.get(l).copied().unwrap_or(self.head_dim)
    }
    /// Value head size of layer `l`.
    pub fn hdv_of(&self, l: usize) -> usize {
        self.head_dims_v.get(l).copied().unwrap_or(self.head_dim_v)
    }
    /// Rotated dimensions of layer `l`'s queries and keys.
    pub fn rope_dim_of(&self, l: usize) -> usize {
        self.rope_dims.get(l).copied().unwrap_or(self.rope_dim)
    }
    /// The layer whose KV layer `l` attends over (itself, or the layer it shares with).
    pub fn kv_layer(&self, l: usize) -> usize {
        self.kv_source.get(l).copied().flatten().unwrap_or(l)
    }
    /// Whether layer `l` keeps KV of its own (not recurrent, not shared).
    pub fn has_kv(&self, l: usize) -> bool {
        !self.is_recurrent(l) && self.kv_layer(l) == l
    }

    /// Whether layer `l` is a Gated DeltaNet layer (a recurrent state, no KV cache).
    pub fn is_recurrent(&self, l: usize) -> bool {
        self.recurrent.get(l).copied().unwrap_or(false)
    }

    /// Whether any layer keeps a recurrent state. Such a sequence cannot go back to an
    /// earlier position without a saved state (no speculative decoding, prompt reuse only
    /// at saved points).
    pub fn has_recurrent(&self) -> bool {
        self.recurrent.iter().any(|&r| r)
    }

    /// f32 values of a sequence's recurrent state (all Gated DeltaNet layers).
    pub fn recurrent_len(&self) -> usize {
        match &self.ssm {
            Some(s) => self.recurrent.iter().filter(|&&r| r).count() * (s.conv_len() + s.state_len()),
            None => 0,
        }
    }

    /// The sliding window of layer `l` (0: it sees the whole context).
    pub fn window(&self, l: usize) -> usize {
        if self.swa.get(l).copied().unwrap_or(false) {
            self.n_swa
        } else {
            0
        }
    }

    /// The rope settings of layer `l`.
    pub fn rope_of(&self, l: usize) -> &Rope {
        if self.window(l) > 0 {
            &self.rope_swa
        } else {
            &self.rope
        }
    }

    /// KV cache bytes per token (f16 keys and values, all layers that keep KV).
    pub fn kv_bytes_per_token(&self) -> usize {
        (0..self.n_layer)
            .filter(|&l| self.has_kv(l))
            .map(|l| self.kv_heads_of(l) * (self.hd_of(l) + self.hdv_of(l)) * 2)
            .sum()
    }
}
