//! Tubali server: one model shared by many customers on one machine.
//!
//! - OpenAI-compatible `/v1/chat/completions` and `/v1/completions` (with streaming)
//! - one API key (or more) per customer, stored as SHA-256 digests
//! - weighted fair sharing of the model between customers, with continuous batching
//! - per-customer concurrency, queue, tokens-per-minute and monthly limits
//! - a usage ledger (one JSON line per request) with tokens, model time and disk reads

pub mod api;
pub mod chat;
pub mod config;
pub mod grammar;
pub mod json_schema;
pub mod prefix;
pub mod reply;
pub mod scheduler;
pub mod tenants;
pub mod tools;

use std::path::PathBuf;
use std::sync::atomic::AtomicU64;
use std::sync::Arc;
use tubali_engine::Engine;

pub use config::{EngineSection, LicenseSection, ServeConfig, ServerSection};
pub use tenants::{new_key, TenantConfig, TenantDefaults};

pub struct Settings {
    pub listen: String,
    pub model_name: Option<String>,
    pub admin_key: Option<String>,
    pub usage_log: Option<PathBuf>,
    pub max_running: usize,
    pub prefill_chunk: usize,
    pub prompt_cache: usize,
    pub default_max_tokens: usize,
    pub max_context: Option<usize>,
    pub body_limit: usize,
    pub chat_template: Option<String>,
    pub tenants: Vec<TenantConfig>,
    pub tenants_file: Option<PathBuf>,
    pub service_keys: Vec<String>,
    pub default_tenant: Option<TenantDefaults>,
}

impl Settings {
    pub fn from_section(s: &ServerSection, tenants: Vec<TenantConfig>) -> Settings {
        Settings {
            listen: s.listen.clone().unwrap_or_else(|| "127.0.0.1:8080".into()),
            model_name: s.model_name.clone(),
            admin_key: s.admin_key.clone(),
            usage_log: s.usage_log.clone(),
            max_running: s.max_running.unwrap_or(16).max(1),
            prefill_chunk: s.prefill_chunk.unwrap_or(256).max(1),
            prompt_cache: s.prompt_cache.unwrap_or(32),
            default_max_tokens: s.default_max_tokens.unwrap_or(512).max(1),
            max_context: s.max_context,
            body_limit: s.body_limit.unwrap_or(4 << 20) as usize,
            chat_template: s.chat_template.clone(),
            tenants,
            tenants_file: s.tenants_file.clone(),
            service_keys: s.service_keys.clone(),
            default_tenant: s.default_tenant.clone(),
        }
    }
}

/// Tokenize a rendered prompt the way the server does: templates often begin with the
/// BOS text, and the tokenizer adds BOS itself, so a leading BOS text is dropped.
pub fn encode_prompt(tok: &tubali_tokenizer::Tokenizer, text: &str) -> Vec<u32> {
    let mut t = text;
    if tok.add_bos {
        if let Some(b) = tok.bos.and_then(|b| tok.token_text(b)) {
            if !b.is_empty() {
                t = t.strip_prefix(b).unwrap_or(t);
            }
        }
    }
    tok.encode(t, true, true)
}

fn is_loopback(addr: &str) -> bool {
    addr.starts_with("127.") || addr.starts_with("localhost") || addr.starts_with("[::1]")
}

/// Run the server until Ctrl-C or SIGTERM. Requests already accepted are finished first.
pub fn serve(engine: Engine, s: Settings) -> Result<(), String> {
    let tok = Arc::new(engine.tokenizer.clone());
    let text_of = |t: Option<u32>| t.and_then(|t| tok.token_text(t)).unwrap_or("").to_string();
    let (bos, eos) = (text_of(tok.bos), text_of(tok.eos));
    let source = s.chat_template.clone().or_else(|| tok.chat_template.clone());
    let template = match chat::ChatTemplate::new(source.as_deref(), &bos, &eos) {
        Ok(t) => t,
        Err(e) => {
            eprintln!("warning: {e}; using a ChatML template instead (set server.chat_template to override)");
            chat::ChatTemplate::new(None, &bos, &eos)?
        }
    };
    if source.is_none() {
        eprintln!("note: the model has no chat template; using ChatML");
    }
    let model_name = s.model_name.clone().unwrap_or_else(|| {
        engine.path.file_stem().map(|f| f.to_string_lossy().to_string()).unwrap_or_else(|| "model".into())
    });
    let kv_tokens = engine.opts.kv_tokens;
    let max_context = s.max_context.unwrap_or(4096).min(engine.cfg.ctx_train.max(1)).min(kv_tokens.max(1));
    let gateway = !s.service_keys.is_empty();
    let runtime_tenants = s.tenants_file.is_some();
    let registry = Arc::new(tenants::Registry::new(tenants::RegistryOptions {
        tenants: s.tenants,
        admin_key: s.admin_key.clone(),
        service_keys: s.service_keys.clone(),
        tenants_file: s.tenants_file.clone(),
        default_tenant: s.default_tenant.clone(),
    })?);
    if let Some(p) = &s.usage_log {
        registry.load_ledger(p);
    }
    let ledger = Arc::new(tenants::Ledger::open(s.usage_log.as_deref()).map_err(|e| format!("usage log: {e}"))?);
    let info = serde_json::json!({
        "arch": engine.cfg.arch,
        "context_per_request": max_context,
        "kv_tokens_total": kv_tokens,
        "memory_plan": engine.plan,
    });
    let pooling = engine.cfg.pooling;
    let classifier = engine.has_classifier();
    // a model's own one-token spellings of yes and no, for ranking with a chat model
    let ids = |words: [&str; 4]| -> Vec<u32> {
        let mut v: Vec<u32> = words
            .iter()
            .filter_map(|w| {
                let t = tok.encode(w, false, false);
                (t.len() == 1).then(|| t[0])
            })
            .collect();
        v.sort_unstable();
        v.dedup();
        v
    };
    let (yes, no) = (ids(["yes", "Yes", " yes", " Yes"]), ids(["no", "No", " no", " No"]));
    let yes_no = (!yes.is_empty() && !no.is_empty()).then(|| Arc::new((yes, no)));
    let sched = Arc::new(scheduler::Scheduler::start(
        engine,
        tok.clone(),
        ledger,
        scheduler::SchedulerOptions {
            max_running: s.max_running,
            prefill_chunk: s.prefill_chunk,
            model_name: model_name.clone(),
            spec_max_running: 1,
            prompt_cache: s.prompt_cache,
            prompt_cache_min: 32,
        },
    ));
    let state = Arc::new(api::AppState {
        pooling,
        classifier,
        yes_no,
        vocab: std::sync::OnceLock::new(),
        vocab_special: std::sync::OnceLock::new(),
        registry: registry.clone(),
        sched: sched.clone(),
        tok,
        template: Arc::new(template),
        model_name: model_name.clone(),
        default_max_tokens: s.default_max_tokens,
        max_context,
        started: tenants::now_secs(),
        counter: AtomicU64::new(1),
        info,
        usage_log: s.usage_log.clone(),
    });
    let app = api::router(state, s.body_limit);
    let rt = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(2)
        .enable_all()
        .thread_name("tubali-http")
        .build()
        .map_err(|e| e.to_string())?;
    let listen = s.listen.clone();
    rt.block_on(async move {
        let listener =
            tokio::net::TcpListener::bind(&listen).await.map_err(|e| format!("cannot listen on {listen}: {e}"))?;
        if registry.open {
            eprintln!("no tenants configured: requests need no key");
            if !is_loopback(&listen) {
                eprintln!("warning: {listen} is reachable from other machines and no API keys are set");
            }
        } else {
            let list = registry.list();
            eprintln!(
                "{} tenants ({} with keys){}{}",
                list.len(),
                list.iter().filter(|t| !t.config().keys.is_empty()).count(),
                if gateway { ", gateway mode on" } else { "" },
                if runtime_tenants { ", admin API can add tenants" } else { "" }
            );
        }
        eprintln!("serving {model_name} on http://{listen} ({max_context} tokens per request)");
        let shutdown = async {
            let ctrl_c = tokio::signal::ctrl_c();
            #[cfg(unix)]
            {
                let mut term =
                    tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate()).expect("signal");
                tokio::select! { _ = ctrl_c => {}, _ = term.recv() => {} }
            }
            #[cfg(not(unix))]
            {
                let _ = ctrl_c.await;
            }
            eprintln!("shutting down: finishing requests in progress");
        };
        axum::serve(listener, app).with_graceful_shutdown(shutdown).await.map_err(|e| e.to_string())
    })?;
    sched.shutdown();
    Ok(())
}
