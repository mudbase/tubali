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
        // head_count_kv can be a per-layer array; we need it uniform.
        let per_layer = |s: &str| -> Option<usize> {
            match g.get(&k(s))? {
                tubali_core::gguf::Value::Arr(a) => {
                    let v: Vec<u64> = a.iter().filter_map(|x| x.as_u64()).collect();
                    let first = *v.first()?;
                    v.iter().all(|&x| x == first).then_some(first as usize)
                }
                v => v.as_u64().map(|x| x as usize),
            }
        };
        let n_embd = req("embedding_length")?;
        let n_layer = req("block_count")?;
        let n_head = per_layer("attention.head_count").ok_or_else(|| Error::Format("missing head count".into()))?;
        let n_head_kv = per_layer("attention.head_count_kv").unwrap_or(n_head);
        let head_dim = g.get_u64(&k("attention.key_length")).map(|v| v as usize).unwrap_or(n_embd / n_head);
        let head_dim_v = g.get_u64(&k("attention.value_length")).map(|v| v as usize).unwrap_or(head_dim);
        let n_vocab = g
            .get_u64(&k("vocab_size"))
            .map(|v| v as usize)
            .or_else(|| g.get_arr("tokenizer.ggml.tokens").map(|a| a.len()))
            .ok_or_else(|| Error::Format("unknown vocabulary size".into()))?;
        let n_ff = per_layer("feed_forward_length").unwrap_or(0);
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
            "qwen2" | "qwen3" | "qwen2moe" | "qwen3moe" | "olmoe" | "gemma3" | "phi3" | "gpt-oss" => RopeStyle::Halves,
            _ => RopeStyle::Interleaved,
        };
        let qk_norm = match arch.as_str() {
            "qwen3" | "qwen3moe" | "gemma3" | "muse-glimmer" => QkNorm::PerHead,
            "olmoe" => QkNorm::Full,
            _ => QkNorm::None,
        };
        let default_norm =
            matches!(arch.as_str(), "llama" | "mistral" | "qwen3moe" | "granitemoe" | "granitemoeshared");
        let norm_topk = g.get_bool(&k("expert_weights_norm")).unwrap_or(default_norm);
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
            "gemma3" | "gpt-oss" | "muse-glimmer" => g.get_u64(&k("attention.sliding_window")).unwrap_or(0) as usize,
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
        // Muse Glimmer rotates positions only in its sliding-window layers
        let nope: Vec<bool> = match arch.as_str() {
            "muse-glimmer" => swa.iter().map(|&w| !w).collect(),
            _ => vec![false; n_layer],
        };
        let (glu, glu_exp) = match arch.as_str() {
            "gemma3" => (Glu::Gelu, Glu::Gelu),
            "gpt-oss" => (Glu::Silu, Glu::SwigluOai { alpha: 1.702, limit: 7.0 }),
            _ => (Glu::Silu, Glu::Silu),
        };
        let attn_scale_meta = f32k("attention.scale").unwrap_or(0.0);
        let attn_scale = if attn_scale_meta != 0.0 {
            attn_scale_meta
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
            rope_dim: g.get_u64(&k("rope.dimension_count")).map(|v| v as usize).unwrap_or(head_dim),
            rope_style,
            rope,
            rope_swa,
            n_swa,
            swa,
            nope,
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
                "gemma3" => (n_embd as f32).sqrt(),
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
        if cfg.rope_dim > cfg.head_dim || cfg.rope_dim % 2 != 0 {
            return Err(Error::Format("bad rope dimension".into()));
        }
        if cfg.n_expert > 0 && (cfg.n_expert_used == 0 || cfg.n_expert_used > cfg.n_expert) {
            return Err(Error::Format("bad expert counts".into()));
        }
        Ok(cfg)
    }

    pub fn is_moe(&self) -> bool {
        self.n_expert > 0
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

    /// KV cache bytes per token (f16 keys and values, all layers).
    pub fn kv_bytes_per_token(&self) -> usize {
        self.n_layer * self.n_head_kv * (self.head_dim + self.head_dim_v) * 2
    }
}
