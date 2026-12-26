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
    pub rope_base: f32,
    pub rope_dim: usize,
    pub rope_style: RopeStyle,
    pub rope_freq_scale: f32,
    pub qk_norm: QkNorm,
    pub n_expert: usize,
    pub n_expert_used: usize,
    pub n_ff_exp: usize,
    pub n_ff_shexp: usize,
    pub norm_topk: bool,
    pub expert_weights_scale: f32,
    pub gating: Gating,
    pub embed_scale: f32,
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
            rope_base: 10000.0,
            rope_dim: 64,
            rope_style: RopeStyle::Interleaved,
            rope_freq_scale: 1.0,
            qk_norm: QkNorm::None,
            n_expert: 0,
            n_expert_used: 0,
            n_ff_exp: 0,
            n_ff_shexp: 0,
            norm_topk: false,
            expert_weights_scale: 1.0,
            gating: Gating::Softmax,
            embed_scale: 0.0,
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
            "qwen2" | "qwen3" | "qwen2moe" | "qwen3moe" | "olmoe" => RopeStyle::Halves,
            _ => RopeStyle::Interleaved,
        };
        let qk_norm = match arch.as_str() {
            "qwen3" | "qwen3moe" => QkNorm::PerHead,
            "olmoe" => QkNorm::Full,
            _ => QkNorm::None,
        };
        let default_norm =
            matches!(arch.as_str(), "llama" | "mistral" | "qwen3moe" | "granitemoe" | "granitemoeshared");
        let norm_topk = g.get_bool(&k("expert_weights_norm")).unwrap_or(default_norm);
        let gating = match g.get_u64(&k("expert_gating_func")) {
            Some(2) => Gating::Sigmoid,
            _ => Gating::Softmax,
        };
        let mut rope_freq_scale = 1.0f32;
        match g.get_str(&k("rope.scaling.type")) {
            Some("linear") => {
                if let Some(f) = g.get_f64(&k("rope.scaling.factor")) {
                    if f > 0.0 {
                        rope_freq_scale = (1.0 / f) as f32;
                    }
                }
            }
            Some("none") | None => {}
            Some(other) => {
                eprintln!("note: rope scaling '{other}' is not applied; quality may drop past the training context");
            }
        }
        if let Some(f) = g.get_f64(&k("rope.scale_linear")) {
            if f > 0.0 {
                rope_freq_scale = (1.0 / f) as f32;
            }
        }
        let attn_scale_meta = g.get_f64(&k("attention.scale")).unwrap_or(0.0) as f32;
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
            ctx_train: g.get_u64(&k("context_length")).unwrap_or(4096) as usize,
            rms_eps: g.get_f64(&k("attention.layer_norm_rms_epsilon")).unwrap_or(1e-6) as f32,
            rope_base: g.get_f64(&k("rope.freq_base")).unwrap_or(10000.0) as f32,
            rope_dim: g.get_u64(&k("rope.dimension_count")).map(|v| v as usize).unwrap_or(head_dim),
            rope_style,
            rope_freq_scale,
            qk_norm,
            n_expert,
            n_expert_used,
            n_ff_exp,
            n_ff_shexp,
            norm_topk,
            expert_weights_scale: g.get_f64(&k("expert_weights_scale")).unwrap_or(1.0) as f32,
            gating,
            embed_scale: g.get_f64(&k("embedding_scale")).unwrap_or(0.0) as f32,
            residual_scale: g.get_f64(&k("residual_scale")).unwrap_or(0.0) as f32,
            attn_scale: if attn_scale_meta != 0.0 { attn_scale_meta } else { 1.0 / (head_dim as f32).sqrt() },
            logit_scale: g.get_f64(&k("logit_scale")).unwrap_or(0.0) as f32,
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

    /// KV cache bytes per token (f16 keys and values, all layers).
    pub fn kv_bytes_per_token(&self) -> usize {
        self.n_layer * self.n_head_kv * (self.head_dim + self.head_dim_v) * 2
    }
}
