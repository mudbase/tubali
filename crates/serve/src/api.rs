//! HTTP API: OpenAI-compatible endpoints plus usage, status and metrics.

use crate::chat::{ChatTemplate, Message};
use crate::scheduler::{Event, Job, JobKind, Scheduler, Summary};
use crate::tenants::{now_secs, AuthError, Refusal, Registry, Tenant, TenantUpdate};
use axum::body::Bytes;
use axum::extract::{Path, State};
use axum::http::{header, HeaderMap, HeaderValue, StatusCode};
use axum::response::sse::{Event as SseEvent, KeepAlive, Sse};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use serde::Deserialize;
use serde_json::{json, Value};
use std::convert::Infallible;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::time::Instant;
use tokio::sync::mpsc;
use tokio_stream::wrappers::ReceiverStream;
use tubali_engine::SamplingParams;
use tubali_tokenizer::Tokenizer;

pub struct AppState {
    /// How the model pools hidden states, whether it has a classifier head (rerankers),
    /// and its `yes` and `no` tokens (to score with any chat model).
    pub pooling: tubali_engine::Pooling,
    pub classifier: bool,
    pub yes_no: Option<Arc<(Vec<u32>, Vec<u32>)>>,
    /// Token bytes and a trie of them, built for the first constrained request (with and
    /// without control tokens' text).
    pub vocab: std::sync::OnceLock<Arc<crate::grammar::Vocab>>,
    pub vocab_special: std::sync::OnceLock<Arc<crate::grammar::Vocab>>,
    pub registry: Arc<Registry>,
    pub sched: Arc<Scheduler>,
    pub tok: Arc<Tokenizer>,
    pub template: Arc<ChatTemplate>,
    pub model_name: String,
    pub default_max_tokens: usize,
    pub max_context: usize,
    pub started: u64,
    pub counter: AtomicU64,
    pub info: Value,
    pub usage_log: Option<std::path::PathBuf>,
}

pub fn router(state: Arc<AppState>, body_limit: usize) -> Router {
    Router::new()
        .route("/health", get(health))
        .route("/v1/models", get(models))
        .route("/v1/chat/completions", post(chat))
        .route("/v1/completions", post(completions))
        .route("/v1/embeddings", post(embeddings))
        .route("/v1/rerank", post(rerank))
        .route("/rerank", post(rerank))
        .route("/v1/usage", get(own_usage))
        .route("/admin/usage", get(admin_usage))
        .route("/admin/usage/log", get(usage_log))
        .route("/admin/tenants", get(list_tenants))
        .route("/admin/tenants/{id}", get(get_tenant).put(put_tenant).delete(delete_tenant))
        .route("/admin/tenants/{id}/keys", post(new_tenant_key))
        .route("/admin/tenants/{id}/keys/{digest}", axum::routing::delete(revoke_tenant_key))
        .route("/admin/status", get(admin_status))
        .route("/metrics", get(metrics))
        .fallback(|| async {
            error(StatusCode::NOT_FOUND, "invalid_request_error", Some("not_found"), "no such endpoint")
        })
        .layer(axum::extract::DefaultBodyLimit::max(body_limit))
        .with_state(state)
}

pub fn error(status: StatusCode, kind: &str, code: Option<&str>, msg: impl Into<String>) -> Response {
    (status, Json(json!({ "error": { "message": msg.into(), "type": kind, "param": Value::Null, "code": code } })))
        .into_response()
}

fn bearer(headers: &HeaderMap) -> Option<&str> {
    if let Some(v) = headers.get(header::AUTHORIZATION).and_then(|v| v.to_str().ok()) {
        let v = v.trim();
        if v.len() > 7 && v[..7].eq_ignore_ascii_case("bearer ") {
            return Some(v[7..].trim());
        }
    }
    headers.get("x-api-key").and_then(|v| v.to_str().ok()).map(|s| s.trim())
}

fn tenant_header(headers: &HeaderMap) -> Option<&str> {
    headers.get("x-tubali-tenant").and_then(|v| v.to_str().ok())
}

fn auth(st: &AppState, headers: &HeaderMap) -> Result<Arc<Tenant>, Response> {
    st.registry.authenticate(bearer(headers), tenant_header(headers)).map_err(|e| match e {
        AuthError::BadKey => {
            error(StatusCode::UNAUTHORIZED, "invalid_request_error", Some("invalid_api_key"), e.to_string())
        }
        AuthError::NoTenant | AuthError::BadTenantId => {
            error(StatusCode::BAD_REQUEST, "invalid_request_error", Some("invalid_tenant"), e.to_string())
        }
        AuthError::UnknownTenant(_) => {
            error(StatusCode::NOT_FOUND, "invalid_request_error", Some("unknown_tenant"), e.to_string())
        }
    })
}

fn admin(st: &AppState, headers: &HeaderMap) -> Result<(), Response> {
    if st.registry.is_admin(bearer(headers)) || (st.registry.open && !st.registry.has_admin()) {
        Ok(())
    } else if !st.registry.has_admin() {
        Err(error(StatusCode::FORBIDDEN, "invalid_request_error", None, "set server.admin_key to use this endpoint"))
    } else {
        Err(error(StatusCode::UNAUTHORIZED, "invalid_request_error", Some("invalid_api_key"), "admin key required"))
    }
}

async fn health(State(st): State<Arc<AppState>>) -> Response {
    Json(json!({ "status": "ok", "model": st.model_name })).into_response()
}

async fn models(State(st): State<Arc<AppState>>, headers: HeaderMap) -> Response {
    if let Err(r) = auth(&st, &headers) {
        return r;
    }
    Json(json!({
        "object": "list",
        "data": [{ "id": st.model_name, "object": "model", "created": st.started, "owned_by": "tubali", "meta": st.info }]
    }))
    .into_response()
}

#[derive(Deserialize)]
#[serde(untagged)]
enum Stop {
    One(String),
    Many(Vec<String>),
}

#[derive(Deserialize, Default)]
struct StreamOptions {
    #[serde(default)]
    include_usage: bool,
}

/// Fields shared by chat and text completions. Unknown fields are ignored.
#[derive(Deserialize, Default)]
struct Common {
    /// Accepted and ignored: one model per server for now.
    #[allow(dead_code)]
    model: Option<String>,
    max_tokens: Option<usize>,
    max_completion_tokens: Option<usize>,
    temperature: Option<f32>,
    top_p: Option<f32>,
    top_k: Option<usize>,
    min_p: Option<f32>,
    presence_penalty: Option<f32>,
    frequency_penalty: Option<f32>,
    repeat_penalty: Option<f32>,
    seed: Option<u64>,
    stop: Option<Stop>,
    #[serde(default)]
    stream: bool,
    stream_options: Option<StreamOptions>,
    n: Option<usize>,
    logprobs: Option<Value>,
    echo: Option<bool>,
    /// `{"type": "json_object"}` or `{"type": "json_schema", "json_schema": {"schema": ...}}`.
    response_format: Option<Value>,
    /// A JSON schema for the output (llama.cpp's extension).
    json_schema: Option<Value>,
    /// A GBNF grammar for the output (llama.cpp's extension).
    grammar: Option<String>,
}

#[derive(Deserialize)]
struct ChatRequest {
    messages: Vec<Message>,
    #[serde(default)]
    tools: Vec<Value>,
    tool_choice: Option<Value>,
    parallel_tool_calls: Option<bool>,
    /// "none" leaves reasoning in the content; anything else splits it out (llama.cpp's
    /// option).
    reasoning_format: Option<String>,
    /// "low", "medium" or "high" for models that take it (gpt-oss).
    reasoning_effort: Option<String>,
    /// More variables for the chat template, such as `{"enable_thinking": false}`.
    chat_template_kwargs: Option<serde_json::Map<String, Value>>,
    #[serde(flatten)]
    common: Common,
}

#[derive(Deserialize)]
#[serde(untagged)]
enum Prompt {
    One(String),
    Many(Vec<String>),
}

#[derive(Deserialize)]
struct CompletionRequest {
    prompt: Prompt,
    #[serde(flatten)]
    common: Common,
}

fn bad(msg: impl Into<String>) -> Response {
    error(StatusCode::BAD_REQUEST, "invalid_request_error", None, msg)
}

fn parse<T: serde::de::DeserializeOwned>(body: &Bytes) -> Result<T, Response> {
    serde_json::from_slice(body).map_err(|e| bad(format!("request body is not valid: {e}")))
}

struct Prepared {
    rx: mpsc::UnboundedReceiver<Event>,
    id: String,
    created: u64,
    stream: bool,
    include_usage: bool,
    /// The tool-call format to read from the output, when the request has tools.
    tools: Option<crate::tools::Format>,
    /// More than one call allowed in a reply.
    parallel: bool,
    /// How to split reasoning from the answer, and whether the prompt opened a `<think>`.
    reply: Option<(crate::reply::Style, bool)>,
    /// The request's tools (Muse calls read their argument types from these).
    tool_defs: Vec<Value>,
}

/// What a chat request adds for tools: a grammar for forced calls, control tokens shown.
#[derive(Default)]
struct ToolSetup {
    grammar: Option<crate::grammar::Grammar>,
    format: Option<crate::tools::Format>,
    parallel: bool,
}

/// The grammar a request's output must follow, if it asks for one.
fn output_grammar(c: &Common) -> Result<Option<crate::grammar::Grammar>, Response> {
    use crate::json_schema::{object_grammar, schema_grammar};
    let given = [c.grammar.is_some(), c.json_schema.is_some(), c.response_format.is_some()];
    if given.iter().filter(|&&x| x).count() > 1 {
        return Err(bad("give only one of response_format, json_schema and grammar"));
    }
    let g = if let Some(text) = &c.grammar {
        crate::grammar::Grammar::parse(text).map_err(bad)?
    } else if let Some(schema) = &c.json_schema {
        schema_grammar(schema).map_err(|e| bad(format!("json_schema: {e}")))?
    } else if let Some(rf) = &c.response_format {
        match rf.get("type").and_then(|t| t.as_str()) {
            None | Some("text") => return Ok(None),
            Some("json_object") => match rf.get("schema") {
                Some(schema) => schema_grammar(schema).map_err(|e| bad(format!("response_format.schema: {e}")))?,
                None => object_grammar().map_err(bad)?,
            },
            Some("json_schema") => {
                let schema = rf
                    .pointer("/json_schema/schema")
                    .or_else(|| rf.get("schema"))
                    .ok_or_else(|| bad("response_format.json_schema.schema is missing"))?;
                schema_grammar(schema).map_err(|e| bad(format!("response_format.json_schema: {e}")))?
            }
            Some(t) => return Err(bad(format!("response_format type {t} is not supported"))),
        }
    } else {
        return Ok(None);
    };
    Ok(Some(g))
}

fn new_id(st: &AppState, prefix: &str) -> String {
    let n = st.counter.fetch_add(1, Ordering::Relaxed);
    let t = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_nanos()).unwrap_or(0);
    format!("{prefix}-{:x}{:04x}", (t as u64) ^ 0x5bd1_e995_u64.wrapping_mul(n + 1), n & 0xffff)
}

/// Validate, check the tenant's limits and hand the request to the scheduler.
fn submit(
    st: &AppState,
    tenant: Arc<Tenant>,
    c: &Common,
    prompt: Vec<u32>,
    prefix: &str,
    tools: ToolSetup,
) -> Result<Prepared, Response> {
    if c.n.unwrap_or(1) != 1 {
        return Err(bad("only n = 1 is supported"));
    }
    if matches!(&c.logprobs, Some(v) if !v.is_null() && v != &Value::Bool(false)) {
        return Err(bad("logprobs are not supported yet"));
    }
    if c.echo == Some(true) {
        return Err(bad("echo is not supported"));
    }
    if prompt.is_empty() {
        return Err(bad("the prompt is empty"));
    }
    // control tokens show when a tool-call format needs them; harmony and Muse structure
    // tokens show anyway, and the rest of their control tokens would only get in the way
    let special =
        tools.format.is_some_and(|f| !matches!(f, crate::tools::Format::Harmony | crate::tools::Format::Muse));
    let grammar = match tools.grammar {
        Some(g) => Some(g),
        None => output_grammar(c)?,
    };
    let constraint = match grammar {
        None => None,
        Some(g) => {
            let cell = if special { &st.vocab_special } else { &st.vocab };
            let vocab = cell.get_or_init(|| Arc::new(crate::grammar::Vocab::new(&st.tok, special))).clone();
            Some(crate::grammar::Constraint::new(Arc::new(g), vocab).map_err(bad)?)
        }
    };
    if prompt.len() >= st.max_context {
        return Err(error(
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            Some("context_length_exceeded"),
            format!(
                "the prompt is {} tokens; this server takes at most {} tokens per request, prompt and completion together",
                prompt.len(),
                st.max_context
            ),
        ));
    }
    let stop: Vec<String> = match &c.stop {
        None => vec![],
        Some(Stop::One(s)) => vec![s.clone()],
        Some(Stop::Many(v)) => v.clone(),
    }
    .into_iter()
    .filter(|s| !s.is_empty())
    .collect();
    if stop.len() > 16 {
        return Err(bad("at most 16 stop strings"));
    }
    let room = st.max_context - prompt.len();
    let mut max_tokens = c.max_completion_tokens.or(c.max_tokens).unwrap_or(st.default_max_tokens);
    if max_tokens == 0 {
        return Err(bad("max_tokens must be at least 1"));
    }
    if let Some(cap) = tenant.max_tokens() {
        max_tokens = max_tokens.min(cap);
    }
    max_tokens = max_tokens.min(room);

    let mut params = SamplingParams::default();
    if let Some(t) = c.temperature {
        if !(0.0..=2.0).contains(&t) {
            return Err(bad("temperature must be between 0 and 2"));
        }
        params.temperature = t;
    }
    if let Some(p) = c.top_p {
        if !(0.0..=1.0).contains(&p) {
            return Err(bad("top_p must be between 0 and 1"));
        }
        params.top_p = p;
    }
    if let Some(k) = c.top_k {
        params.top_k = k;
    }
    if let Some(m) = c.min_p {
        params.min_p = m.clamp(0.0, 1.0);
    }
    if let Some(p) = c.presence_penalty {
        params.presence_penalty = p.clamp(-2.0, 2.0);
    }
    if let Some(p) = c.frequency_penalty {
        params.frequency_penalty = p.clamp(-2.0, 2.0);
    }
    if let Some(p) = c.repeat_penalty {
        params.repeat_penalty = p.max(0.0);
    }
    params.seed = c.seed.unwrap_or_else(|| {
        let t = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_nanos()).unwrap_or(0);
        (t as u64) ^ st.counter.fetch_add(1, Ordering::Relaxed).wrapping_mul(0x9e37_79b9_7f4a_7c15)
    });

    if let Err(refusal) = tenant.admit(prompt.len()) {
        return Err(match refusal {
            Refusal::QueueFull => error(
                StatusCode::TOO_MANY_REQUESTS,
                "rate_limit_error",
                Some("rate_limit_exceeded"),
                refusal.to_string(),
            ),
            Refusal::RateLimited { retry_after_s } => {
                let mut r = error(
                    StatusCode::TOO_MANY_REQUESTS,
                    "rate_limit_error",
                    Some("rate_limit_exceeded"),
                    refusal.to_string(),
                );
                if let Ok(v) = HeaderValue::from_str(&retry_after_s.to_string()) {
                    r.headers_mut().insert(header::RETRY_AFTER, v);
                }
                r
            }
            Refusal::QuotaExhausted => error(
                StatusCode::TOO_MANY_REQUESTS,
                "insufficient_quota",
                Some("insufficient_quota"),
                refusal.to_string(),
            ),
        });
    }
    let (tx, rx) = mpsc::unbounded_channel();
    let id = new_id(st, prefix);
    let job = Job {
        kind: JobKind::Generate,
        id: id.clone(),
        tenant: tenant.clone(),
        prompt,
        constraint,
        special,
        max_tokens,
        params,
        stop,
        events: tx,
        received: Instant::now(),
    };
    if st.sched.submit(job).is_err() {
        tenant.finish(0, 0, 0.0, 0);
        return Err(error(
            StatusCode::SERVICE_UNAVAILABLE,
            "server_error",
            Some("shutting_down"),
            "the server is shutting down",
        ));
    }
    Ok(Prepared {
        rx,
        id,
        created: now_secs(),
        stream: c.stream,
        include_usage: c.stream_options.as_ref().map(|o| o.include_usage).unwrap_or(false),
        tools: tools.format,
        parallel: tools.parallel,
        reply: None,
        tool_defs: Vec::new(),
    })
}

fn usage(s: &Summary) -> Value {
    json!({
        "prompt_tokens": s.prompt_tokens,
        "completion_tokens": s.completion_tokens,
        "total_tokens": s.prompt_tokens + s.completion_tokens,
        "prompt_tokens_details": { "cached_tokens": s.cached_tokens },
    })
}

fn timings(s: &Summary) -> Value {
    json!({
        "queue_ms": s.queue_ms,
        "time_to_first_token_ms": s.time_to_first_token_ms,
        "total_ms": s.total_ms,
        "compute_ms": s.compute_ms,
        "disk_read_bytes": s.disk_read_bytes,
    })
}

async fn tokenize(st: &Arc<AppState>, text: String) -> Vec<u32> {
    let tok = st.tok.clone();
    tokio::task::spawn_blocking(move || crate::encode_prompt(&tok, &text)).await.unwrap_or_default()
}

async fn chat(State(st): State<Arc<AppState>>, headers: HeaderMap, body: Bytes) -> Response {
    let tenant = match auth(&st, &headers) {
        Ok(t) => t,
        Err(r) => return r,
    };
    let req: ChatRequest = match parse(&body) {
        Ok(r) => r,
        Err(r) => return r,
    };
    if req.messages.is_empty() {
        return bad("messages must not be empty");
    }
    let choice = match crate::tools::Choice::from_request(req.tool_choice.as_ref()) {
        Ok(c) => c,
        Err(e) => return bad(e),
    };
    let use_tools = !req.tools.is_empty() && choice != crate::tools::Choice::None;
    let template = st.template.clone();
    let mut setup = ToolSetup::default();
    let mut messages = req.messages;
    let tools = req.tools;
    if use_tools {
        if tools.iter().any(|t| crate::tools::tool_parts(t).is_none()) {
            return bad("every tool needs a function with a name");
        }
        // templates that never mention tools get them in the system prompt instead
        let format = if template.source.contains("tools") {
            crate::tools::detect(&template.source)
        } else {
            crate::tools::Format::Generic
        };
        messages = crate::tools::polyfill(format, &template.source, &messages);
        if format == crate::tools::Format::Generic {
            let text = crate::tools::generic_instructions(&tools, &choice);
            match messages.iter_mut().find(|m| m.role == "system") {
                Some(m) => m.content = crate::chat::Content::Text(format!("{}\n\n{text}", m.content.text())),
                None => messages.insert(
                    0,
                    Message { role: "system".into(), content: crate::chat::Content::Text(text), ..Default::default() },
                ),
            }
        }
        setup.grammar = match crate::tools::grammar(format, &tools, &choice, req.parallel_tool_calls.unwrap_or(true)) {
            Ok(g) => g,
            Err(e) => return bad(e),
        };
        setup.format = Some(format);
        setup.parallel = req.parallel_tool_calls.unwrap_or(true);
    }
    let pass_tools = use_tools && setup.format != Some(crate::tools::Format::Generic);
    let tool_defs = if use_tools { tools.clone() } else { Vec::new() };
    let mut extra = req.chat_template_kwargs.unwrap_or_default();
    if let Some(e) = req.reasoning_effort {
        extra.insert("reasoning_effort".into(), Value::String(e));
    }
    let style = match req.reasoning_format.as_deref() {
        Some("none") => crate::reply::Style::Plain,
        _ => crate::reply::style_for(&template.source),
    };
    let text = match tokio::task::spawn_blocking(move || {
        template.render_with(&messages, if pass_tools { Some(tools.as_slice()) } else { None }, true, &extra)
    })
    .await
    {
        Ok(Ok(t)) => t,
        Ok(Err(e)) => return bad(e),
        Err(_) => return error(StatusCode::INTERNAL_SERVER_ERROR, "server_error", None, "template task failed"),
    };
    let thinking_open = crate::reply::opens_thinking(&text);
    let prompt = tokenize(&st, text).await;
    let mut p = match submit(&st, tenant, &req.common, prompt, "chatcmpl", setup) {
        Ok(p) => p,
        Err(r) => return r,
    };
    p.tool_defs = tool_defs;
    if style != crate::reply::Style::Plain {
        p.reply = Some((style, thinking_open));
    }
    if p.stream {
        stream_response(st, p, true)
    } else {
        whole_response(st, p, true).await
    }
}

async fn completions(State(st): State<Arc<AppState>>, headers: HeaderMap, body: Bytes) -> Response {
    let tenant = match auth(&st, &headers) {
        Ok(t) => t,
        Err(r) => return r,
    };
    let req: CompletionRequest = match parse(&body) {
        Ok(r) => r,
        Err(r) => return r,
    };
    let text = match req.prompt {
        Prompt::One(s) => s,
        Prompt::Many(mut v) if v.len() == 1 => v.remove(0),
        Prompt::Many(_) => return bad("send one prompt per request"),
    };
    let prompt = tokenize(&st, text).await;
    let p = match submit(&st, tenant, &req.common, prompt, "cmpl", ToolSetup::default()) {
        Ok(p) => p,
        Err(r) => return r,
    };
    if p.stream {
        stream_response(st, p, false)
    } else {
        whole_response(st, p, false).await
    }
}

/// Streams the text of a reply that may hold tool calls: text goes out as it comes,
/// except what may be the start of a call, which is held back; once a call starts, the
/// rest is kept and read when the reply ends.
struct ToolStream {
    format: crate::tools::Format,
    full: String,
    /// Bytes of `full` already sent as text.
    sent: usize,
    held: bool,
}

impl ToolStream {
    fn new(format: crate::tools::Format) -> ToolStream {
        ToolStream { format, full: String::new(), sent: 0, held: false }
    }

    /// Text that can go out now.
    fn push(&mut self, t: &str) -> Option<String> {
        self.full.push_str(t);
        if self.held {
            return None;
        }
        let pending = &self.full[self.sent..];
        // replies that are bare JSON when they call tools: wait while undecided
        if crate::tools::json_reply(self.format) && self.sent == 0 {
            let tr = pending.trim_start();
            if tr.is_empty()
                || tr.starts_with('{')
                || tr.starts_with("<|python_tag|>")
                || "<|python_tag|>".starts_with(tr)
            {
                return None;
            }
        }
        let markers = &crate::tools::ALL_MARKERS;
        if let Some(i) = markers.iter().filter_map(|m| pending.find(m)).min() {
            self.held = true;
            let out = pending[..i].to_string();
            self.sent += i;
            return (!out.is_empty()).then_some(out);
        }
        // hold back an ending that may be the start of a marker
        let mut keep = 0;
        for m in markers {
            for k in (1..m.len().min(pending.len()) + 1).rev() {
                if pending.is_char_boundary(pending.len() - k) && m.starts_with(&pending[pending.len() - k..]) {
                    keep = keep.max(k);
                    break;
                }
            }
        }
        let n = pending.len() - keep;
        if n == 0 {
            return None;
        }
        let out = pending[..n].to_string();
        self.sent += n;
        Some(out)
    }

    /// The text still to send and the calls, at the end of the reply.
    fn finish(self) -> (Option<String>, Vec<crate::tools::Call>) {
        let (content, calls) = crate::tools::parse(self.format, &self.full);
        let rest = if calls.is_empty() {
            if self.sent == 0 {
                content
            } else {
                self.full[self.sent..].to_string()
            }
        } else if self.held {
            String::new()
        } else {
            // a bare JSON call: the reply is the calls alone
            String::new()
        };
        ((!rest.is_empty()).then_some(rest), calls)
    }
}

/// A tool call as the API returns it.
fn call_json(st: &AppState, c: &crate::tools::Call) -> Value {
    let id = new_id(st, "call").replacen('-', "_", 1);
    json!({ "id": id, "type": "function", "function": { "name": c.name, "arguments": c.arguments } })
}

async fn whole_response(st: Arc<AppState>, mut p: Prepared, chat: bool) -> Response {
    let mut text = String::new();
    loop {
        match p.rx.recv().await {
            Some(Event::Text(t)) => text.push_str(&t),
            Some(Event::Vector(_)) => {}
            Some(Event::Done(s)) => {
                let choice = if chat {
                    // reasoning apart from the answer, and calls a harmony reply addressed
                    let (reasoning, text, harmony_calls) = match p.reply {
                        Some((style, open)) => crate::reply::split(style, open, &text),
                        None => (String::new(), text.clone(), Vec::new()),
                    };
                    let (mut message, finish) = match p.tools {
                        Some(f) => {
                            let (content, mut calls) =
                                if matches!(f, crate::tools::Format::Harmony | crate::tools::Format::Muse) {
                                    let mut calls = harmony_calls;
                                    if f == crate::tools::Format::Muse {
                                        crate::tools::type_arguments(&p.tool_defs, &mut calls);
                                    }
                                    (text.trim().to_string(), calls)
                                } else {
                                    crate::tools::parse(f, &text)
                                };
                            if !p.parallel {
                                calls.truncate(1);
                            }
                            if calls.is_empty() {
                                (json!({ "role": "assistant", "content": content }), s.finish_reason)
                            } else {
                                let content = if content.is_empty() { Value::Null } else { Value::String(content) };
                                let calls: Vec<Value> = calls.iter().map(|c| call_json(&st, c)).collect();
                                let finish = if s.finish_reason == "stop" { "tool_calls" } else { s.finish_reason };
                                (json!({ "role": "assistant", "content": content, "tool_calls": calls }), finish)
                            }
                        }
                        None => (json!({ "role": "assistant", "content": text }), s.finish_reason),
                    };
                    if !reasoning.is_empty() {
                        message["reasoning_content"] = Value::String(reasoning);
                    }
                    json!({ "index": 0, "message": message, "logprobs": Value::Null, "finish_reason": finish })
                } else {
                    json!({ "index": 0, "text": text, "logprobs": Value::Null, "finish_reason": s.finish_reason })
                };
                return Json(json!({
                    "id": p.id,
                    "object": if chat { "chat.completion" } else { "text_completion" },
                    "created": p.created,
                    "model": st.model_name,
                    "choices": [choice],
                    "usage": usage(&s),
                    "timings": timings(&s),
                }))
                .into_response();
            }
            Some(Event::Error(e)) => return error(StatusCode::INTERNAL_SERVER_ERROR, "server_error", None, e),
            None => return error(StatusCode::INTERNAL_SERVER_ERROR, "server_error", None, "request dropped"),
        }
    }
}

fn stream_response(st: Arc<AppState>, mut p: Prepared, chat: bool) -> Response {
    let (tx, rx) = mpsc::channel::<Result<SseEvent, Infallible>>(64);
    let object = if chat { "chat.completion.chunk" } else { "text_completion" };
    let model = st.model_name.clone();
    tokio::spawn(async move {
        let chunk = |choice: Value| {
            SseEvent::default().data(
                json!({ "id": p.id, "object": object, "created": p.created, "model": model, "choices": [choice] })
                    .to_string(),
            )
        };
        if chat {
            let first = chunk(
                json!({ "index": 0, "delta": { "role": "assistant", "content": "" }, "finish_reason": Value::Null }),
            );
            if tx.send(Ok(first)).await.is_err() {
                return;
            }
        }
        // harmony calls come from the reply parser, other formats' from the tool stream
        let harmony = matches!(p.tools, Some(crate::tools::Format::Harmony | crate::tools::Format::Muse));
        let mut ts = p.tools.filter(|_| !harmony).map(ToolStream::new);
        let mut rs = p.reply.map(|(style, open)| crate::reply::ReplyStream::new(style, open));
        // answer text through the tool stream (when there is one) into chunks
        let content_chunks = |ts: &mut Option<ToolStream>, t: &str| -> Vec<SseEvent> {
            if let Some(ts) = ts.as_mut() {
                match ts.push(t) {
                    Some(c) => {
                        vec![chunk(json!({ "index": 0, "delta": { "content": c }, "finish_reason": Value::Null }))]
                    }
                    None => vec![],
                }
            } else if chat {
                vec![chunk(json!({ "index": 0, "delta": { "content": t }, "finish_reason": Value::Null }))]
            } else {
                vec![chunk(json!({ "index": 0, "text": t, "logprobs": Value::Null, "finish_reason": Value::Null }))]
            }
        };
        let piece_chunks = |ts: &mut Option<ToolStream>, pieces: Vec<crate::reply::Piece>| -> Vec<SseEvent> {
            let mut v = Vec::new();
            for piece in pieces {
                match piece {
                    crate::reply::Piece::Reasoning(r) => v.push(chunk(
                        json!({ "index": 0, "delta": { "reasoning_content": r }, "finish_reason": Value::Null }),
                    )),
                    crate::reply::Piece::Content(c) => v.extend(content_chunks(ts, &c)),
                }
            }
            v
        };
        while let Some(ev) = p.rx.recv().await {
            let out = match ev {
                Event::Vector(_) => vec![],
                Event::Text(t) => match rs.as_mut() {
                    Some(r) => piece_chunks(&mut ts, r.push(&t)),
                    None => content_chunks(&mut ts, &t),
                },
                Event::Done(s) => {
                    let mut v = Vec::new();
                    let mut finish = s.finish_reason;
                    let mut harmony_calls = Vec::new();
                    if let Some(r) = rs.take() {
                        let (pieces, calls) = r.finish();
                        v.extend(piece_chunks(&mut ts, pieces));
                        harmony_calls = calls;
                    }
                    let tool_end = match ts.take() {
                        Some(ts) => Some(ts.finish()),
                        None if harmony => Some((None, harmony_calls)),
                        None => None,
                    };
                    if let Some((rest, mut calls)) = tool_end {
                        if p.tools == Some(crate::tools::Format::Muse) {
                            crate::tools::type_arguments(&p.tool_defs, &mut calls);
                        }
                        if !p.parallel {
                            calls.truncate(1);
                        }
                        if let Some(c) = rest {
                            v.push(chunk(
                                json!({ "index": 0, "delta": { "content": c }, "finish_reason": Value::Null }),
                            ));
                        }
                        for (i, c) in calls.iter().enumerate() {
                            let mut call = call_json(&st, c);
                            call["index"] = json!(i);
                            v.push(chunk(
                                json!({ "index": 0, "delta": { "tool_calls": [call] }, "finish_reason": Value::Null }),
                            ));
                        }
                        if !calls.is_empty() && finish == "stop" {
                            finish = "tool_calls";
                        }
                    }
                    let last = if chat {
                        chunk(json!({ "index": 0, "delta": {}, "finish_reason": finish }))
                    } else {
                        chunk(
                            json!({ "index": 0, "text": "", "logprobs": Value::Null, "finish_reason": s.finish_reason }),
                        )
                    };
                    v.push(last);
                    if p.include_usage {
                        v.push(
                            SseEvent::default().data(
                                json!({ "id": p.id, "object": object, "created": p.created, "model": model,
                                    "choices": [], "usage": usage(&s), "timings": timings(&s) })
                                .to_string(),
                            ),
                        );
                    }
                    v.push(SseEvent::default().data("[DONE]"));
                    v
                }
                Event::Error(e) => vec![
                    SseEvent::default().data(json!({ "error": { "message": e, "type": "server_error" } }).to_string()),
                    SseEvent::default().data("[DONE]"),
                ],
            };
            for e in out {
                if tx.send(Ok(e)).await.is_err() {
                    return; // client went away; dropping p.rx cancels the request
                }
            }
        }
    });
    Sse::new(ReceiverStream::new(rx)).keep_alive(KeepAlive::default()).into_response()
}

#[derive(Deserialize)]
#[serde(untagged)]
enum EmbedInput {
    One(String),
    Many(Vec<String>),
    Tokens(Vec<u32>),
    ManyTokens(Vec<Vec<u32>>),
}

#[derive(Deserialize)]
struct EmbeddingRequest {
    input: EmbedInput,
    #[allow(dead_code)]
    model: Option<String>,
    encoding_format: Option<String>,
    dimensions: Option<usize>,
    /// "mean", "last" or "cls", for models whose file does not say (an extension).
    pooling: Option<String>,
}

/// Inputs one embeddings or rerank request may carry.
const MAX_INPUTS: usize = 512;

/// Queue one prompt as an embedding or rank job; the receiver gets its vector.
fn submit_vector(
    st: &AppState,
    tenant: &Arc<Tenant>,
    prompt: Vec<u32>,
    kind: JobKind,
) -> Result<mpsc::UnboundedReceiver<Event>, Response> {
    if prompt.is_empty() {
        return Err(bad("an input is empty"));
    }
    if prompt.len() > st.max_context {
        return Err(error(
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            Some("context_length_exceeded"),
            format!("an input is {} tokens; this server takes at most {}", prompt.len(), st.max_context),
        ));
    }
    if let Err(refusal) = tenant.admit(prompt.len()) {
        return Err(error(
            StatusCode::TOO_MANY_REQUESTS,
            "rate_limit_error",
            Some("rate_limit_exceeded"),
            refusal.to_string(),
        ));
    }
    let (tx, rx) = mpsc::unbounded_channel();
    let job = Job {
        kind,
        id: new_id(st, "emb"),
        tenant: tenant.clone(),
        prompt,
        constraint: None,
        special: false,
        max_tokens: 0,
        params: SamplingParams::greedy(),
        stop: vec![],
        events: tx,
        received: Instant::now(),
    };
    if st.sched.submit(job).is_err() {
        tenant.finish(0, 0, 0.0, 0);
        return Err(error(
            StatusCode::SERVICE_UNAVAILABLE,
            "server_error",
            Some("shutting_down"),
            "the server is shutting down",
        ));
    }
    Ok(rx)
}

/// Wait for one job's vector and its token count.
async fn vector_of(mut rx: mpsc::UnboundedReceiver<Event>) -> Result<(Vec<f32>, usize), String> {
    let mut v = None;
    loop {
        match rx.recv().await {
            Some(Event::Vector(x)) => v = Some(x),
            Some(Event::Done(s)) => return v.map(|v| (v, s.prompt_tokens)).ok_or_else(|| "no result".to_string()),
            Some(Event::Error(e)) => return Err(e),
            Some(Event::Text(_)) => {}
            None => return Err("request dropped".into()),
        }
    }
}

fn base64(bytes: &[u8]) -> String {
    const T: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity(bytes.len().div_ceil(3) * 4);
    for c in bytes.chunks(3) {
        let n = (c[0] as u32) << 16 | (*c.get(1).unwrap_or(&0) as u32) << 8 | *c.get(2).unwrap_or(&0) as u32;
        for i in 0..4 {
            if i <= c.len() {
                out.push(T[(n >> (18 - 6 * i) & 63) as usize] as char);
            } else {
                out.push('=');
            }
        }
    }
    out
}

/// OpenAI-compatible embeddings: hidden states pooled the way the model says (the mean
/// for models that do not say), scaled to length 1.
async fn embeddings(State(st): State<Arc<AppState>>, headers: HeaderMap, body: Bytes) -> Response {
    let tenant = match auth(&st, &headers) {
        Ok(t) => t,
        Err(r) => return r,
    };
    let req: EmbeddingRequest = match parse(&body) {
        Ok(r) => r,
        Err(r) => return r,
    };
    let base64_out = match req.encoding_format.as_deref() {
        None | Some("float") => false,
        Some("base64") => true,
        Some(o) => return bad(format!("encoding_format {o} is not float or base64")),
    };
    let prompts: Vec<Vec<u32>> = match req.input {
        EmbedInput::One(s) => vec![tokenize(&st, s).await],
        EmbedInput::Many(v) => {
            if v.len() > MAX_INPUTS {
                return bad(format!("at most {MAX_INPUTS} inputs"));
            }
            let mut out = Vec::with_capacity(v.len());
            for s in v {
                out.push(tokenize(&st, s).await);
            }
            out
        }
        EmbedInput::Tokens(t) => vec![t],
        EmbedInput::ManyTokens(v) => v,
    };
    if prompts.is_empty() || prompts.len() > MAX_INPUTS {
        return bad(format!("give between 1 and {MAX_INPUTS} inputs"));
    }
    let vocab = st.tok.vocab_size() as u32;
    if prompts.iter().flatten().any(|&t| t >= vocab) {
        return bad("a token id is outside the vocabulary");
    }
    let pooling = match (req.pooling.as_deref(), st.pooling) {
        (Some("mean"), _) => tubali_engine::Pooling::Mean,
        (Some("last"), _) => tubali_engine::Pooling::Last,
        (Some("cls"), _) => tubali_engine::Pooling::Cls,
        (Some(o), _) => return bad(format!("pooling {o} is not mean, last or cls")),
        (None, tubali_engine::Pooling::Rank) => tubali_engine::Pooling::Last,
        (None, p) => p,
    };
    let mut rxs = Vec::with_capacity(prompts.len());
    for p in prompts {
        match submit_vector(&st, &tenant, p, JobKind::Embed { pooling, normalize: true }) {
            Ok(rx) => rxs.push(rx),
            Err(r) => return r,
        }
    }
    let mut data = Vec::with_capacity(rxs.len());
    let mut tokens = 0;
    for (i, rx) in rxs.into_iter().enumerate() {
        let (mut v, n) = match vector_of(rx).await {
            Ok(x) => x,
            Err(e) => return error(StatusCode::INTERNAL_SERVER_ERROR, "server_error", None, e),
        };
        tokens += n;
        if let Some(d) = req.dimensions {
            if d == 0 || d > v.len() {
                return bad(format!("dimensions must be between 1 and {}", v.len()));
            }
            // shortened embeddings are scaled to length 1 again
            v.truncate(d);
            let n = v.iter().map(|x| (*x as f64) * (*x as f64)).sum::<f64>().sqrt();
            if n > 0.0 {
                v.iter_mut().for_each(|x| *x = (*x as f64 / n) as f32);
            }
        }
        let emb = if base64_out {
            Value::String(base64(&v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>()))
        } else {
            json!(v)
        };
        data.push(json!({ "object": "embedding", "index": i, "embedding": emb }));
    }
    Json(json!({
        "object": "list",
        "data": data,
        "model": st.model_name,
        "usage": { "prompt_tokens": tokens, "total_tokens": tokens },
    }))
    .into_response()
}

#[derive(Deserialize)]
struct RerankRequest {
    query: String,
    documents: Vec<Value>,
    top_n: Option<usize>,
    return_documents: Option<bool>,
    #[allow(dead_code)]
    model: Option<String>,
}

/// Fill a reranker's template.
fn rerank_prompt(tmpl: &str, query: &str, doc: &str) -> String {
    tmpl.replace("{query}", "\u{0}q").replace("{document}", "\u{0}d").replace("\u{0}q", query).replace("\u{0}d", doc)
}

/// The prompt for scoring with a chat model's own `yes`/`no` (Qwen3-Reranker's layout).
fn judge_prompt(query: &str, doc: &str) -> Vec<crate::chat::Message> {
    use crate::chat::{Content, Message};
    let sys = "Judge whether the Document meets the requirements based on the Query and the Instruct provided. Note that the answer can only be \"yes\" or \"no\".";
    let user = format!("<Instruct>: Given a web search query, retrieve relevant passages that answer the query\n<Query>: {query}\n<Document>: {doc}");
    vec![
        Message { role: "system".into(), content: Content::Text(sys.into()), ..Default::default() },
        Message { role: "user".into(), content: Content::Text(user), ..Default::default() },
    ]
}

/// Rerank documents for a query (the Jina/Cohere shape, as llama.cpp's server has it).
/// Rerankers with a classifier head score with it; other models score by how likely
/// they are to answer `yes` to "is this document relevant?".
async fn rerank(State(st): State<Arc<AppState>>, headers: HeaderMap, body: Bytes) -> Response {
    let tenant = match auth(&st, &headers) {
        Ok(t) => t,
        Err(r) => return r,
    };
    let req: RerankRequest = match parse(&body) {
        Ok(r) => r,
        Err(r) => return r,
    };
    if req.documents.is_empty() || req.documents.len() > MAX_INPUTS {
        return bad(format!("give between 1 and {MAX_INPUTS} documents"));
    }
    let docs: Vec<String> = req
        .documents
        .iter()
        .map(|d| match d {
            Value::String(s) => s.clone(),
            o => o.get("text").and_then(|t| t.as_str()).map(String::from).unwrap_or_else(|| o.to_string()),
        })
        .collect();
    let kind = if st.classifier {
        JobKind::Rank { yes_no: None }
    } else if let Some(yn) = &st.yes_no {
        JobKind::Rank { yes_no: Some(yn.clone()) }
    } else {
        return bad("this model cannot rank: it has no classifier head and no yes/no tokens");
    };
    let mut rxs = Vec::with_capacity(docs.len());
    for doc in &docs {
        let prompt = match (&st.tok.rerank_template, &kind) {
            (Some(t), _) => {
                let text = rerank_prompt(t, &req.query, doc);
                let tok = st.tok.clone();
                tokio::task::spawn_blocking(move || tok.encode(&text, false, true)).await.unwrap_or_default()
            }
            (None, JobKind::Rank { yes_no: Some(_) }) => {
                let template = st.template.clone();
                let msgs = judge_prompt(&req.query, doc);
                let mut text = match tokio::task::spawn_blocking(move || template.render(&msgs, true)).await {
                    Ok(Ok(t)) => t,
                    Ok(Err(e)) => return bad(e),
                    Err(_) => {
                        return error(StatusCode::INTERNAL_SERVER_ERROR, "server_error", None, "template task failed")
                    }
                };
                // thinking models: skip straight to the answer
                if st.template.source.contains("<think>") {
                    text.push_str("<think>\n\n</think>\n\n");
                }
                tokenize(&st, text).await
            }
            (None, _) => {
                // cross-encoders: query and document as one sequence
                let text = format!("{}\n{}", req.query, doc);
                tokenize(&st, text).await
            }
        };
        match submit_vector(&st, &tenant, prompt, kind.clone()) {
            Ok(rx) => rxs.push(rx),
            Err(r) => return r,
        }
    }
    let mut results = Vec::with_capacity(rxs.len());
    let mut tokens = 0;
    for (i, rx) in rxs.into_iter().enumerate() {
        let (v, n) = match vector_of(rx).await {
            Ok(x) => x,
            Err(e) => return error(StatusCode::INTERNAL_SERVER_ERROR, "server_error", None, e),
        };
        tokens += n;
        results.push((i, v.first().copied().unwrap_or(f32::NEG_INFINITY)));
    }
    results.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal).then(a.0.cmp(&b.0)));
    if let Some(n) = req.top_n {
        results.truncate(n);
    }
    let with_docs = req.return_documents.unwrap_or(false);
    let results: Vec<Value> = results
        .into_iter()
        .map(|(i, score)| {
            let mut r = json!({ "index": i, "relevance_score": score });
            if with_docs {
                r["document"] = json!({ "text": docs[i] });
            }
            r
        })
        .collect();
    Json(json!({
        "object": "list",
        "model": st.model_name,
        "results": results,
        "usage": { "prompt_tokens": tokens, "total_tokens": tokens },
    }))
    .into_response()
}

async fn own_usage(State(st): State<Arc<AppState>>, headers: HeaderMap) -> Response {
    let tenant = match auth(&st, &headers) {
        Ok(t) => t,
        Err(r) => return r,
    };
    Json(json!({ "tenant": tenant.id(), "usage": tenant.totals(), "limits": limits(&tenant) })).into_response()
}

fn limits(t: &Tenant) -> Value {
    let c = t.config();
    json!({
        "weight": c.weight,
        "max_concurrent": c.max_concurrent,
        "max_queue": c.max_queue,
        "tokens_per_minute": c.tokens_per_minute,
        "monthly_tokens": c.monthly_tokens,
        "max_tokens": c.max_tokens,
    })
}

fn tenant_json(t: &Tenant) -> Value {
    let c = t.config();
    json!({
        "id": t.id(),
        "name": c.name,
        "source": if t.dynamic { "api" } else { "config" },
        "keys": c.keys,
        "limits": limits(t),
        "usage": t.totals(),
    })
}

#[derive(Deserialize)]
struct UsageQuery {
    tenant: Option<String>,
}

async fn admin_usage(
    State(st): State<Arc<AppState>>,
    headers: HeaderMap,
    axum::extract::Query(q): axum::extract::Query<UsageQuery>,
) -> Response {
    if let Err(r) = admin(&st, &headers) {
        return r;
    }
    let tenants: Vec<Value> = st
        .registry
        .list()
        .iter()
        .filter(|t| q.tenant.as_deref().is_none_or(|id| id == t.id()))
        .map(|t| json!({ "tenant": t.id(), "name": t.name(), "usage": t.totals() }))
        .collect();
    if let (Some(id), true) = (&q.tenant, tenants.is_empty()) {
        return error(
            StatusCode::NOT_FOUND,
            "invalid_request_error",
            Some("unknown_tenant"),
            format!("no tenant '{id}'"),
        );
    }
    Json(json!({ "tenants": tenants })).into_response()
}

#[derive(Deserialize)]
struct LogQuery {
    /// Byte offset to continue from (the `next` of the previous page).
    after: Option<u64>,
    tenant: Option<String>,
    limit: Option<usize>,
}

/// Page through the usage log: per-request records for billing. Keep `next` and pass it
/// back as `after`; records are never returned twice, and restarts do not reset anything.
async fn usage_log(
    State(st): State<Arc<AppState>>,
    headers: HeaderMap,
    axum::extract::Query(q): axum::extract::Query<LogQuery>,
) -> Response {
    if let Err(r) = admin(&st, &headers) {
        return r;
    }
    let Some(path) = st.usage_log.clone() else {
        return error(StatusCode::NOT_FOUND, "invalid_request_error", None, "set server.usage_log to keep a usage log");
    };
    let limit = q.limit.unwrap_or(1000).clamp(1, 10_000);
    let res = tokio::task::spawn_blocking(move || -> std::io::Result<Value> {
        use std::io::{BufRead, Seek, SeekFrom};
        let mut f = match std::fs::File::open(&path) {
            Ok(f) => f,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
                return Ok(json!({ "records": [], "next": 0, "reset": false }));
            }
            Err(e) => return Err(e),
        };
        let len = f.metadata()?.len();
        let mut start = q.after.unwrap_or(0);
        // a smaller file than the offset means the log was rotated: start over
        let reset = start > len;
        if reset {
            start = 0;
        }
        f.seek(SeekFrom::Start(start))?;
        let mut r = std::io::BufReader::new(f);
        let (mut records, mut pos, mut line) = (Vec::new(), start, String::new());
        while records.len() < limit {
            line.clear();
            let n = r.read_line(&mut line)?;
            if n == 0 || !line.ends_with('\n') {
                break; // end of file, or a line still being written
            }
            pos += n as u64;
            if let Ok(rec) = serde_json::from_str::<crate::tenants::UsageRecord>(&line) {
                if q.tenant.as_deref().is_none_or(|t| t == rec.tenant) {
                    records.push(rec);
                }
            }
        }
        Ok(json!({ "records": records, "next": pos, "reset": reset }))
    })
    .await;
    match res {
        Ok(Ok(v)) => Json(v).into_response(),
        Ok(Err(e)) => error(StatusCode::INTERNAL_SERVER_ERROR, "server_error", None, format!("usage log: {e}")),
        Err(_) => error(StatusCode::INTERNAL_SERVER_ERROR, "server_error", None, "usage log read failed"),
    }
}

fn tenant_error(e: String) -> Response {
    let status = if e.starts_with("no tenant") {
        StatusCode::NOT_FOUND
    } else if e.contains("comes from the config file") || e.contains("open mode") {
        StatusCode::CONFLICT
    } else if e.starts_with("cannot save") {
        StatusCode::INTERNAL_SERVER_ERROR
    } else {
        StatusCode::BAD_REQUEST
    };
    error(status, "invalid_request_error", None, e)
}

async fn list_tenants(State(st): State<Arc<AppState>>, headers: HeaderMap) -> Response {
    if let Err(r) = admin(&st, &headers) {
        return r;
    }
    let list: Vec<Value> = st.registry.list().iter().map(|t| tenant_json(t)).collect();
    Json(json!({ "tenants": list })).into_response()
}

async fn get_tenant(State(st): State<Arc<AppState>>, headers: HeaderMap, Path(id): Path<String>) -> Response {
    if let Err(r) = admin(&st, &headers) {
        return r;
    }
    match st.registry.get(&id) {
        Some(t) => Json(tenant_json(&t)).into_response(),
        None => tenant_error(format!("no tenant '{id}'")),
    }
}

async fn put_tenant(
    State(st): State<Arc<AppState>>,
    headers: HeaderMap,
    Path(id): Path<String>,
    body: Bytes,
) -> Response {
    if let Err(r) = admin(&st, &headers) {
        return r;
    }
    let u: TenantUpdate = if body.iter().all(|b| b.is_ascii_whitespace()) {
        TenantUpdate::default()
    } else {
        match parse(&body) {
            Ok(u) => u,
            Err(r) => return r,
        }
    };
    let reg = st.registry.clone();
    let id2 = id.clone();
    match tokio::task::spawn_blocking(move || reg.upsert(&id2, &u)).await {
        Ok(Ok((t, created))) => {
            let status = if created { StatusCode::CREATED } else { StatusCode::OK };
            (status, Json(tenant_json(&t))).into_response()
        }
        Ok(Err(e)) => tenant_error(e),
        Err(_) => error(StatusCode::INTERNAL_SERVER_ERROR, "server_error", None, "tenant update failed"),
    }
}

async fn delete_tenant(State(st): State<Arc<AppState>>, headers: HeaderMap, Path(id): Path<String>) -> Response {
    if let Err(r) = admin(&st, &headers) {
        return r;
    }
    let reg = st.registry.clone();
    match tokio::task::spawn_blocking(move || reg.remove(&id)).await {
        Ok(Ok(t)) => Json(json!({ "deleted": t.id(), "usage": t.totals() })).into_response(),
        Ok(Err(e)) => tenant_error(e),
        Err(_) => error(StatusCode::INTERNAL_SERVER_ERROR, "server_error", None, "tenant removal failed"),
    }
}

async fn new_tenant_key(State(st): State<Arc<AppState>>, headers: HeaderMap, Path(id): Path<String>, body: Bytes) -> Response {
    if let Err(r) = admin(&st, &headers) {
        return r;
    }
    let reg = st.registry.clone();
    // {"digest": "sha256:..."} adds a key made elsewhere (a failover pair shares keys); no body makes a new one.
    if !body.iter().all(|b| b.is_ascii_whitespace()) {
        let v: Value = match serde_json::from_slice(&body) {
            Ok(v) => v,
            Err(_) => return error(StatusCode::BAD_REQUEST, "invalid_request_error", None, "body must be JSON"),
        };
        let Some(digest) = v.get("digest").and_then(|d| d.as_str()).map(str::to_string) else {
            return error(StatusCode::BAD_REQUEST, "invalid_request_error", None, "send {\"digest\": \"sha256:...\"} or no body");
        };
        return match tokio::task::spawn_blocking(move || reg.add_digest(&id, &digest)).await {
            Ok(Ok(d)) => (StatusCode::CREATED, Json(json!({ "digest": d }))).into_response(),
            Ok(Err(e)) => tenant_error(e),
            Err(_) => error(StatusCode::INTERNAL_SERVER_ERROR, "server_error", None, "key import failed"),
        };
    }
    match tokio::task::spawn_blocking(move || reg.add_key(&id)).await {
        Ok(Ok((key, digest))) => (StatusCode::CREATED, Json(json!({ "key": key, "digest": digest }))).into_response(),
        Ok(Err(e)) => tenant_error(e),
        Err(_) => error(StatusCode::INTERNAL_SERVER_ERROR, "server_error", None, "key creation failed"),
    }
}

async fn revoke_tenant_key(
    State(st): State<Arc<AppState>>,
    headers: HeaderMap,
    Path((id, digest)): Path<(String, String)>,
) -> Response {
    if let Err(r) = admin(&st, &headers) {
        return r;
    }
    let reg = st.registry.clone();
    match tokio::task::spawn_blocking(move || reg.revoke_key(&id, &digest)).await {
        Ok(Ok(())) => StatusCode::NO_CONTENT.into_response(),
        Ok(Err(e)) => tenant_error(e),
        Err(_) => error(StatusCode::INTERNAL_SERVER_ERROR, "server_error", None, "key removal failed"),
    }
}

async fn admin_status(State(st): State<Arc<AppState>>, headers: HeaderMap) -> Response {
    if let Err(r) = admin(&st, &headers) {
        return r;
    }
    let live = &st.sched.live;
    let tenants = live.tenants.lock().unwrap().clone();
    let engine = live.engine_stats.lock().unwrap().clone();
    Json(json!({
        "model": st.model_name,
        "uptime_s": now_secs().saturating_sub(st.started),
        "running": live.running.load(Ordering::Relaxed),
        "waiting": live.waiting.load(Ordering::Relaxed),
        "steps": live.steps.load(Ordering::Relaxed),
        "tokens_processed": live.tokens.load(Ordering::Relaxed),
        "prompt_cache": {
            "entries": live.prompt_cache_entries.load(Ordering::Relaxed),
            "tokens": live.prompt_cache_tokens.load(Ordering::Relaxed),
            "hits": live.prompt_cache_hits.load(Ordering::Relaxed),
            "hit_tokens": live.prompt_cache_hit_tokens.load(Ordering::Relaxed),
        },
        "tenants": tenants,
        "engine": engine,
    }))
    .into_response()
}

fn label(s: &str) -> String {
    s.replace('\\', "\\\\").replace('"', "\\\"").replace('\n', "\\n")
}

async fn metrics(State(st): State<Arc<AppState>>, headers: HeaderMap) -> Response {
    if let Err(r) = admin(&st, &headers) {
        return r;
    }
    use std::fmt::Write;
    let mut o = String::new();
    let family = |o: &mut String, name: &str, kind: &str, help: &str| {
        let _ = writeln!(o, "# HELP {name} {help}\n# TYPE {name} {kind}");
    };
    let totals: Vec<(String, crate::tenants::UsageTotals)> =
        st.registry.list().iter().map(|t| (t.id().to_string(), t.totals())).collect();
    let per_tenant: [(&str, &str, &str, fn(&crate::tenants::UsageTotals) -> f64); 6] = [
        ("tubali_requests_total", "counter", "Finished requests", |u| u.requests as f64),
        ("tubali_requests_rejected_total", "counter", "Requests refused by limits or quotas", |u| u.rejected as f64),
        ("tubali_prompt_tokens_total", "counter", "Prompt tokens processed", |u| u.prompt_tokens as f64),
        ("tubali_completion_tokens_total", "counter", "Tokens generated", |u| u.completion_tokens as f64),
        ("tubali_compute_seconds_total", "counter", "Model time attributed to the tenant", |u| u.compute_seconds),
        ("tubali_disk_read_bytes_total", "counter", "Expert bytes read from disk, attributed to the tenant", |u| {
            u.disk_read_bytes as f64
        }),
    ];
    for (name, kind, help, f) in per_tenant {
        family(&mut o, name, kind, help);
        for (id, u) in &totals {
            let _ = writeln!(o, "{name}{{tenant=\"{}\"}} {}", label(id), f(u));
        }
    }
    let live = &st.sched.live;
    let tl = live.tenants.lock().unwrap().clone();
    family(&mut o, "tubali_tenant_running", "gauge", "Requests generating, by tenant");
    for (id, t) in &tl {
        let _ = writeln!(o, "tubali_tenant_running{{tenant=\"{}\"}} {}", label(id), t.running);
    }
    family(&mut o, "tubali_tenant_waiting", "gauge", "Requests waiting, by tenant");
    for (id, t) in &tl {
        let _ = writeln!(o, "tubali_tenant_waiting{{tenant=\"{}\"}} {}", label(id), t.waiting);
    }
    family(&mut o, "tubali_running", "gauge", "Requests generating");
    let _ = writeln!(o, "tubali_running {}", live.running.load(Ordering::Relaxed));
    family(&mut o, "tubali_waiting", "gauge", "Requests waiting");
    let _ = writeln!(o, "tubali_waiting {}", live.waiting.load(Ordering::Relaxed));
    family(&mut o, "tubali_steps_total", "counter", "Model steps run");
    let _ = writeln!(o, "tubali_steps_total {}", live.steps.load(Ordering::Relaxed));
    family(&mut o, "tubali_tokens_processed_total", "counter", "Tokens run through the model");
    let _ = writeln!(o, "tubali_tokens_processed_total {}", live.tokens.load(Ordering::Relaxed));
    family(&mut o, "tubali_prompt_cache_hits_total", "counter", "Requests that started from a cached prompt");
    let _ = writeln!(o, "tubali_prompt_cache_hits_total {}", live.prompt_cache_hits.load(Ordering::Relaxed));
    family(&mut o, "tubali_prompt_cache_hit_tokens_total", "counter", "Prompt tokens taken from the cache");
    let _ =
        writeln!(o, "tubali_prompt_cache_hit_tokens_total {}", live.prompt_cache_hit_tokens.load(Ordering::Relaxed));
    family(&mut o, "tubali_prompt_cache_tokens", "gauge", "Tokens held in the prompt cache");
    let _ = writeln!(o, "tubali_prompt_cache_tokens {}", live.prompt_cache_tokens.load(Ordering::Relaxed));
    let e = live.engine_stats.lock().unwrap().clone();
    let num = |v: &Value, path: &[&str]| -> Option<f64> {
        let mut c = v;
        for p in path {
            c = c.get(*p)?;
        }
        c.as_f64()
    };
    let gauges: [(&str, &str, &[&str]); 6] = [
        ("tubali_resident_bytes", "Resident memory of the server", &["resident_bytes"]),
        ("tubali_kv_bytes_used", "KV cache reserved by running requests", &["kv_bytes_used"]),
        ("tubali_kv_bytes_limit", "KV cache limit", &["kv_bytes_limit"]),
        ("tubali_memory_budget_bytes", "Memory budget of the engine", &["memory_plan", "budget"]),
        ("tubali_expert_slots_enabled", "Expert cache slots in use", &["expert_cache", "slots_enabled"]),
        ("tubali_expert_slot_bytes", "Bytes per expert slot", &["expert_cache", "slot_bytes"]),
    ];
    for (name, help, path) in gauges {
        if let Some(v) = num(&e, path) {
            family(&mut o, name, "gauge", help);
            let _ = writeln!(o, "{name} {v}");
        }
    }
    let counters: [(&str, &str, &[&str]); 5] = [
        ("tubali_expert_hits_total", "Expert lookups found in memory", &["expert_cache", "hits"]),
        ("tubali_expert_misses_total", "Expert lookups read from disk", &["expert_cache", "misses"]),
        ("tubali_expert_evictions_total", "Experts evicted", &["expert_cache", "evictions"]),
        ("tubali_expert_read_bytes_total", "Expert bytes read from disk", &["expert_cache", "bytes_read"]),
        (
            "tubali_expert_wait_seconds_total",
            "Compute time spent waiting for disk",
            &["expert_cache", "compute_wait_seconds"],
        ),
    ];
    for (name, help, path) in counters {
        if let Some(v) = num(&e, path) {
            family(&mut o, name, "counter", help);
            let _ = writeln!(o, "{name} {v}");
        }
    }
    ([(header::CONTENT_TYPE, "text/plain; version=0.0.4")], o).into_response()
}
