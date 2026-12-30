//! Server configuration, read from a TOML file.
//!
//! ```toml
//! [server]
//! listen = "127.0.0.1:8080"
//! model = "models/granite-3.1-1b-a400m-instruct-Q4_K_M.gguf"
//! admin_key = "sha256:..."          # `tubali keygen` prints one
//! usage_log = "usage.jsonl"
//!
//! [engine]
//! threads = 4
//! budget = "2G"                     # hard ceiling for the whole process
//! kv_tokens = 16384                 # KV cache shared by all running requests
//!
//! [[tenant]]
//! id = "acme"
//! keys = ["sha256:..."]
//! weight = 1
//! tokens_per_minute = 20000
//! monthly_tokens = 5000000
//! ```

use crate::tenants::{TenantConfig, TenantDefaults};
use serde::{Deserialize, Deserializer};
use std::path::PathBuf;
use tubali_core::sys::IoPriority;
use tubali_engine::{EngineOptions, GovernorOptions, LoadMode, Policy};

fn size<'de, D: Deserializer<'de>>(d: D) -> Result<Option<u64>, D::Error> {
    #[derive(Deserialize)]
    #[serde(untagged)]
    enum S {
        N(u64),
        T(String),
    }
    match Option::<S>::deserialize(d)? {
        None => Ok(None),
        Some(S::N(n)) => Ok(Some(n)),
        Some(S::T(t)) => tubali_engine::parse_size(&t).map(Some).map_err(serde::de::Error::custom),
    }
}

#[derive(Clone, Debug, Default, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ServerSection {
    pub listen: Option<String>,
    pub model: Option<PathBuf>,
    /// Name reported by /v1/models and accepted in requests (default: the file name).
    pub model_name: Option<String>,
    /// `sha256:<hex>` digest of the key for /admin and /metrics.
    pub admin_key: Option<String>,
    /// Append one JSON line per finished request here.
    pub usage_log: Option<PathBuf>,
    /// Requests generating at once, across all tenants.
    pub max_running: Option<usize>,
    /// Largest piece of a prompt read per step (smaller keeps other requests flowing).
    pub prefill_chunk: Option<usize>,
    /// Finished requests whose KV is kept for prompt caching, per server (default 32; 0
    /// turns it off). Each tenant only ever reuses its own.
    pub prompt_cache: Option<usize>,
    pub default_max_tokens: Option<usize>,
    /// Longest request (prompt + completion) in tokens.
    pub max_context: Option<usize>,
    #[serde(default, deserialize_with = "size")]
    pub body_limit: Option<u64>,
    /// Replace the chat template from the model file.
    pub chat_template: Option<String>,
    /// Where tenants created through the admin API are saved (JSON).
    pub tenants_file: Option<PathBuf>,
    /// `sha256:` digests of keys a trusted backend uses; it names the tenant in `X-Tubali-Tenant`.
    #[serde(default)]
    pub service_keys: Vec<String>,
    /// Limits for tenants a service key names before they exist (created on first use).
    pub default_tenant: Option<TenantDefaults>,
}

#[derive(Clone, Debug, Default, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct EngineSection {
    pub threads: Option<usize>,
    #[serde(default, deserialize_with = "size")]
    pub budget: Option<u64>,
    pub mode: Option<String>,
    pub kv_tokens: Option<usize>,
    /// "f16" (default) or "q8": keys and values as 8-bit integers, about half the memory.
    pub kv_type: Option<String>,
    /// Requests with a recurrent state to reserve memory for (Qwen3.5 and other models with
    /// linear-attention layers; default 4).
    pub recurrent_seqs: Option<usize>,
    pub max_batch: Option<usize>,
    pub io_threads: Option<usize>,
    pub demand_threads: Option<usize>,
    pub direct_io: Option<bool>,
    pub policy: Option<String>,
    pub prefetch: Option<bool>,
    /// Most tokens guessed per step from earlier text; 0 turns guessing off.
    pub draft: Option<usize>,
    pub draft_min_ngram: Option<usize>,
    /// A small model of the same family that proposes tokens (speculative decoding).
    pub model_draft: Option<PathBuf>,
    /// Stop a draft when the draft model's best token is less likely than this.
    pub draft_p_min: Option<f32>,
    pub prefetch_depth: Option<usize>,
    pub prefetch_threshold: Option<f32>,
    pub prefetch_inflight: Option<usize>,
    #[serde(default, deserialize_with = "size")]
    pub prefetch_rate: Option<u64>,
    #[serde(default, deserialize_with = "size")]
    pub io_rate: Option<u64>,
    pub io_priority: Option<String>,
    pub nice: Option<i32>,
    pub batch_sched: Option<bool>,
    pub adaptive: Option<bool>,
    pub cache_slots: Option<usize>,
    #[serde(default, deserialize_with = "size")]
    pub reserve: Option<u64>,
}

impl EngineSection {
    pub fn options(&self) -> Result<EngineOptions, String> {
        let mut o = EngineOptions::default();
        if let Some(t) = self.threads {
            o.threads = t.max(1);
        }
        o.mem_budget = self.budget;
        o.load_mode = match self.mode.as_deref().unwrap_or("auto") {
            "auto" => None,
            "ram" => Some(LoadMode::Ram),
            "stream" => Some(LoadMode::Stream),
            "mmap" => Some(LoadMode::Mmap),
            m => return Err(format!("unknown engine.mode '{m}' (auto, ram, stream, mmap)")),
        };
        if let Some(v) = self.kv_tokens {
            o.kv_tokens = v;
        }
        if let Some(v) = &self.kv_type {
            o.kv_type = v.parse()?;
        }
        if let Some(v) = self.recurrent_seqs {
            o.recurrent_seqs = v.max(1);
        }
        if let Some(v) = self.max_batch {
            o.max_batch = v.max(1);
        }
        if let Some(v) = self.io_threads {
            o.io_threads = v.max(1);
        }
        if let Some(v) = self.demand_threads {
            o.demand_threads = v;
        }
        if let Some(v) = self.direct_io {
            o.direct_io = v;
        }
        if let Some(p) = &self.policy {
            o.policy = p.parse::<Policy>()?;
        }
        if let Some(v) = self.prefetch {
            o.prefetch = v;
        }
        if let Some(v) = self.draft {
            o.spec.max_draft = v;
        }
        if let Some(v) = self.draft_min_ngram {
            o.spec.min_ngram = v.max(1);
            o.spec.max_ngram = o.spec.max_ngram.max(o.spec.min_ngram);
        }
        if let Some(v) = self.prefetch_depth {
            o.prefetch_depth = v.max(1);
        }
        if let Some(v) = self.prefetch_threshold {
            if !(0.0..=1.0).contains(&v) {
                return Err(format!("engine.prefetch_threshold must be between 0 and 1, not {v}"));
            }
            o.prefetch_threshold = v;
        }
        if let Some(v) = self.prefetch_inflight {
            o.prefetch_inflight = v;
        }
        o.prefetch_rate = self.prefetch_rate.unwrap_or(0);
        o.io_rate = self.io_rate.unwrap_or(0);
        if let Some(p) = &self.io_priority {
            o.io_priority = match p.as_str() {
                "normal" => IoPriority::Normal,
                "low" => IoPriority::Low,
                "idle" => IoPriority::Idle,
                p => return Err(format!("unknown engine.io_priority '{p}' (normal, low, idle)")),
            };
        }
        if let Some(v) = self.nice {
            o.cpu_nice = v;
        }
        if let Some(v) = self.batch_sched {
            o.batch_sched = v;
        }
        if let Some(v) = self.reserve {
            o.reserve = v;
        }
        o.cache_slots = self.cache_slots;
        if self.adaptive.unwrap_or(false) {
            o.adaptive = Some(GovernorOptions { reserve: o.reserve, ..Default::default() });
        }
        Ok(o)
    }
}

#[derive(Clone, Debug, Default, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ServeConfig {
    #[serde(default)]
    pub server: ServerSection,
    #[serde(default)]
    pub engine: EngineSection,
    #[serde(default)]
    pub tenant: Vec<TenantConfig>,
    /// `[license]`: the licence file of a paid edition. The engine runs the same without one.
    #[serde(default)]
    pub license: LicenseSection,
}

#[derive(Clone, Debug, Default, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LicenseSection {
    /// Path to `tubali.lic` (default: /etc/tubali/tubali.lic if it exists).
    pub file: Option<PathBuf>,
}

impl ServeConfig {
    pub fn from_file(path: &std::path::Path) -> Result<ServeConfig, String> {
        let text = std::fs::read_to_string(path).map_err(|e| format!("cannot read {}: {e}", path.display()))?;
        let mut cfg: ServeConfig = toml::from_str(&text).map_err(|e| format!("{}: {e}", path.display()))?;
        // Relative paths in the file are relative to the file.
        let base = path.parent().map(|p| p.to_path_buf()).unwrap_or_default();
        let fix = |p: &mut Option<PathBuf>| {
            if let Some(x) = p {
                if x.is_relative() {
                    *x = base.join(&*x);
                }
            }
        };
        fix(&mut cfg.server.model);
        fix(&mut cfg.server.usage_log);
        fix(&mut cfg.server.tenants_file);
        fix(&mut cfg.license.file);
        Ok(cfg)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_example() {
        let t = r#"
[server]
listen = "0.0.0.0:9000"
model = "m.gguf"
usage_log = "u.jsonl"
body_limit = "2M"

[engine]
threads = 2
budget = "1.5G"
kv_tokens = 8192
policy = "crf"
adaptive = true

[[tenant]]
id = "acme"
keys = ["sha256:0000000000000000000000000000000000000000000000000000000000000000"]
weight = 2.0
tokens_per_minute = 6000

[[tenant]]
id = "beta"

[server.default_tenant]
max_concurrent = 2
tokens_per_minute = 9000
"#;
        let c: ServeConfig = toml::from_str(t).unwrap();
        assert_eq!(c.server.body_limit, Some(2 << 20));
        let o = c.engine.options().unwrap();
        assert_eq!(o.mem_budget, Some(3 << 29));
        assert_eq!(o.kv_tokens, 8192);
        assert!(o.adaptive.is_some());
        assert_eq!(c.tenant.len(), 2);
        assert_eq!(c.tenant[1].max_concurrent, 4);
        let d = c.server.default_tenant.as_ref().unwrap();
        assert_eq!((d.max_concurrent, d.tokens_per_minute, d.weight), (2, Some(9000), 1.0));
        assert!(toml::from_str::<ServeConfig>("[server]\nlisten_typo = 1").is_err());
    }
}
