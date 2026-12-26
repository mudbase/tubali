//! The Tubali inference engine.
//!
//! [`Engine::load`] opens a GGUF model and plans its memory: the trunk (attention,
//! embeddings, norms, shared experts) is held in RAM, and routed experts are held
//! in RAM too when they fit the budget, or streamed from disk through a fixed-size
//! [`experts::ExpertCache`] when they do not. [`Engine::forward`] runs a batch of
//! tokens from any number of sequences.

pub mod attn;
pub mod config;
pub mod delta;
pub mod draft;
pub mod engine;
pub mod experts;
pub mod governor;
pub mod kv;
pub mod math;
pub mod predict;
pub mod rope;
pub mod sampler;
pub mod spec;
pub mod weights;

pub use config::{Config, Pooling};
pub use engine::{BatchItem, Engine, EngineOptions, EngineStats, GenerationStats, Logits, MemoryPlan, Sequence};
pub use experts::{CacheStats, Policy};
pub use governor::{Governor, GovernorOptions, GovernorStatus};
pub use kv::KvType;
pub use predict::PredictorSummary;
pub use sampler::{Sampler, SamplingParams};
pub use spec::SpecOptions;
pub use weights::LoadMode;

#[derive(Debug)]
pub enum Error {
    Io(std::io::Error),
    Format(String),
    Unsupported(String),
    /// The memory budget is too small for what was asked.
    Budget(String),
    /// A sequence ran out of the context it reserved.
    ContextFull,
    Tokenizer(String),
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Error::Io(e) => write!(f, "I/O error: {e}"),
            Error::Format(s) => write!(f, "invalid model: {s}"),
            Error::Unsupported(s) => write!(f, "not supported: {s}"),
            Error::Budget(s) => write!(f, "memory budget: {s}"),
            Error::ContextFull => write!(f, "the sequence is out of context"),
            Error::Tokenizer(s) => write!(f, "tokenizer: {s}"),
        }
    }
}

impl std::error::Error for Error {}

impl From<std::io::Error> for Error {
    fn from(e: std::io::Error) -> Self {
        Error::Io(e)
    }
}

impl From<tubali_core::Error> for Error {
    fn from(e: tubali_core::Error) -> Self {
        match e {
            tubali_core::Error::Io(e) => Error::Io(e),
            tubali_core::Error::Format(s) => Error::Format(s),
            tubali_core::Error::Unsupported(s) => Error::Unsupported(s),
        }
    }
}

impl From<tubali_tokenizer::Error> for Error {
    fn from(e: tubali_tokenizer::Error) -> Self {
        Error::Tokenizer(e.0)
    }
}

pub type Result<T> = std::result::Result<T, Error>;

/// Parse sizes such as `512M`, `2G`, `1.5GiB` or plain bytes.
pub fn parse_size(s: &str) -> std::result::Result<u64, String> {
    let t = s.trim().to_ascii_lowercase();
    let t = t.trim_end_matches("ib").trim_end_matches('b');
    let (num, mul) = match t.chars().last() {
        Some('k') => (&t[..t.len() - 1], 1u64 << 10),
        Some('m') => (&t[..t.len() - 1], 1u64 << 20),
        Some('g') => (&t[..t.len() - 1], 1u64 << 30),
        Some('t') => (&t[..t.len() - 1], 1u64 << 40),
        _ => (t, 1),
    };
    let v: f64 = num.trim().parse().map_err(|_| format!("cannot read size '{s}'"))?;
    if v < 0.0 {
        return Err(format!("negative size '{s}'"));
    }
    Ok((v * mul as f64) as u64)
}

pub fn fmt_bytes(b: u64) -> String {
    let b = b as f64;
    if b >= (1u64 << 30) as f64 {
        format!("{:.2} GiB", b / (1u64 << 30) as f64)
    } else if b >= (1u64 << 20) as f64 {
        format!("{:.1} MiB", b / (1u64 << 20) as f64)
    } else if b >= 1024.0 {
        format!("{:.1} KiB", b / 1024.0)
    } else {
        format!("{b} B")
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn sizes() {
        assert_eq!(super::parse_size("512M").unwrap(), 512 << 20);
        assert_eq!(super::parse_size("2GiB").unwrap(), 2 << 30);
        assert_eq!(super::parse_size("1.5g").unwrap(), 3 << 29);
        assert_eq!(super::parse_size("100").unwrap(), 100);
        assert!(super::parse_size("x").is_err());
    }
}
