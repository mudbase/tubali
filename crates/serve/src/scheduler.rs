//! The scheduler owns the engine on one thread and runs all requests together.
//!
//! Every step it builds one batch: one token for each request that is generating,
//! then pieces of prompts for requests that are still reading theirs. When the
//! batch is full, tenants are served in order of their *virtual time* (tokens
//! processed divided by their weight), so a tenant sending many requests cannot
//! starve one sending few: each gets its weighted share of the model.
//! The time and disk reads of each step are split between the requests in it, by
//! tokens, which is what the usage ledger bills.

use crate::prefix::PrefixCache;
use crate::tenants::{now_secs, Ledger, Tenant, UsageRecord};
use std::collections::{HashMap, VecDeque};
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::mpsc::{Receiver, RecvTimeoutError, Sender};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};
use tokio::sync::mpsc::UnboundedSender;
use tubali_engine::spec::{lookup, DraftPlanner, StepCosts};
use tubali_engine::{BatchItem, Engine, Logits, Pooling, Sampler, SamplingParams, Sequence};
use tubali_tokenizer::{StreamDecoder, TokenType, Tokenizer};

/// What a request wants from its prompt.
#[derive(Clone, Debug, PartialEq)]
pub enum JobKind {
    /// Generate text after it.
    Generate,
    /// One vector for it: hidden states pooled, optionally scaled to length 1.
    Embed { pooling: Pooling, normalize: bool },
    /// A relevance score: the classifier head on the last state, or, for models scored by
    /// their answer, the probability of a yes (any of the first tokens) against a no (the
    /// second) after the prompt.
    Rank { yes_no: Option<Arc<(Vec<u32>, Vec<u32>)>> },
}

pub struct Job {
    pub kind: JobKind,
    pub id: String,
    pub tenant: Arc<Tenant>,
    pub prompt: Vec<u32>,
    /// A grammar the output must follow (JSON mode, a JSON schema, GBNF, tool calls).
    pub constraint: Option<crate::grammar::Constraint>,
    /// Show control tokens in the output text (tool-call markers are often control tokens).
    pub special: bool,
    pub max_tokens: usize,
    pub params: SamplingParams,
    pub stop: Vec<String>,
    pub events: UnboundedSender<Event>,
    pub received: Instant,
}

#[derive(Debug)]
pub enum Event {
    Text(String),
    /// An embedding or rank scores (then `Done`).
    Vector(Vec<f32>),
    Done(Summary),
    Error(String),
}

#[derive(Clone, Debug, serde::Serialize)]
pub struct Summary {
    pub prompt_tokens: usize,
    /// Prompt tokens whose KV came from the prompt cache instead of being read again.
    pub cached_tokens: usize,
    pub completion_tokens: usize,
    pub finish_reason: &'static str,
    pub queue_ms: u64,
    pub time_to_first_token_ms: u64,
    pub total_ms: u64,
    pub compute_ms: u64,
    pub disk_read_bytes: u64,
}

#[derive(Clone, Debug)]
pub struct SchedulerOptions {
    /// Requests generating at the same time.
    pub max_running: usize,
    /// Largest piece of a prompt read in one step.
    pub prefill_chunk: usize,
    pub model_name: String,
    /// Guess tokens from earlier text (speculative decoding) only while at most this many
    /// requests are running and none is reading its prompt. With more, the batch already
    /// shares the weights, and guesses would take room from other requests.
    pub spec_max_running: usize,
    /// Finished requests kept for their KV (prompt caching); 0 turns it off.
    pub prompt_cache: usize,
    /// Shortest prompt start worth taking from the cache.
    pub prompt_cache_min: usize,
}

#[derive(Default, Clone, serde::Serialize)]
pub struct TenantLive {
    pub waiting: usize,
    pub running: usize,
    pub virtual_time: f64,
}

#[derive(Default)]
pub struct Live {
    pub steps: AtomicU64,
    pub tokens: AtomicU64,
    pub running: AtomicUsize,
    pub waiting: AtomicUsize,
    pub tenants: Mutex<HashMap<String, TenantLive>>,
    pub engine_stats: Mutex<serde_json::Value>,
    pub prompt_cache_entries: AtomicUsize,
    pub prompt_cache_tokens: AtomicUsize,
    pub prompt_cache_hits: AtomicU64,
    pub prompt_cache_hit_tokens: AtomicU64,
}

struct Running {
    job: Job,
    seq: Sequence,
    prompt_done: usize,
    cached: usize,
    /// Pooled hidden states so far (embeddings), and how many were added.
    pool: Vec<f32>,
    pooled: usize,
    next: Option<u32>,
    sampler: Sampler,
    decoder: StreamDecoder,
    generated: usize,
    text: String,
    sent: usize,
    admitted: Instant,
    first_token: Option<Instant>,
    compute_s: f64,
    io_bytes: f64,
    step_tokens: Vec<u32>,
    step_logits: Logits,
    /// Tokens guessed for this step, after `next`.
    draft: Vec<u32>,
    planner: DraftPlanner,
    finished: Option<&'static str>,
}

pub struct Scheduler {
    tx: Mutex<Option<Sender<Job>>>,
    pub live: Arc<Live>,
    handle: Mutex<Option<std::thread::JoinHandle<()>>>,
}

impl Scheduler {
    pub fn start(engine: Engine, tok: Arc<Tokenizer>, ledger: Arc<Ledger>, opts: SchedulerOptions) -> Scheduler {
        let (tx, rx) = std::sync::mpsc::channel();
        let live = Arc::new(Live::default());
        let l2 = live.clone();
        let handle = std::thread::Builder::new()
            .name("tubali-scheduler".into())
            .spawn(move || run(engine, tok, rx, ledger, opts, l2))
            .expect("spawn scheduler");
        Scheduler { tx: Mutex::new(Some(tx)), live, handle: Mutex::new(Some(handle)) }
    }

    pub fn submit(&self, job: Job) -> Result<(), Job> {
        match self.tx.lock().unwrap().as_ref() {
            Some(tx) => tx.send(job).map_err(|e| e.0),
            None => Err(job),
        }
    }

    /// Stop taking requests and wait for the scheduler thread to finish the ones it has.
    pub fn shutdown(&self) {
        self.tx.lock().unwrap().take();
        if let Some(h) = self.handle.lock().unwrap().take() {
            let _ = h.join();
        }
    }
}

fn longest_stop(stop: &[String]) -> usize {
    stop.iter().map(|s| s.len()).max().unwrap_or(0)
}

/// Send any text that can no longer be part of a stop string. Returns true if a stop string was hit.
fn flush_text(r: &mut Running, final_flush: bool) -> bool {
    let stop = &r.job.stop;
    if let Some(pos) = stop
        .iter()
        .filter(|s| !s.is_empty())
        .filter_map(|s| r.text[r.sent..].find(s.as_str()).map(|p| r.sent + p))
        .min()
    {
        if pos > r.sent {
            let _ = r.job.events.send(Event::Text(r.text[r.sent..pos].to_string()));
        }
        r.sent = r.text.len();
        return true;
    }
    let keep = if final_flush { 0 } else { longest_stop(stop).saturating_sub(1) };
    let mut safe = r.text.len().saturating_sub(keep).max(r.sent);
    while !r.text.is_char_boundary(safe) {
        safe -= 1;
    }
    if safe > r.sent {
        let _ = r.job.events.send(Event::Text(r.text[r.sent..safe].to_string()));
        r.sent = safe;
    }
    false
}

/// Send a newly chosen token. Returns false when the request is finished. `last` marks the
/// token that will be run next, which needs room in the sequence.
/// Where a model with a recurrent state should save it while reading `prompt` past the
/// cached `from` tokens: before the second message and before the last one, found as the
/// control token that opens the reply's header (`<|im_start|>` in ChatML). A later prompt
/// usually parts from this one there: a new question after the same system prompt, the
/// next turn of the chat (earlier replies come back without their reasoning), or the same
/// prompt again. Empty when the prompt has no such token (the state is then saved where
/// the prompt ends).
fn save_points(tok: &Tokenizer, prompt: &[u32], from: usize) -> Vec<usize> {
    let control = |t: u32| tok.token_type(t) == TokenType::Control && !tok.is_eog(t);
    let Some(last) = (1..prompt.len()).rev().find(|&i| control(prompt[i])) else { return Vec::new() };
    let first = (1..last).find(|&i| prompt[i] == prompt[last]).unwrap_or(last);
    let mut points = vec![first, last];
    points.dedup();
    points.retain(|&p| p > from);
    points
}

fn emit(r: &mut Running, t: u32, last: bool, tok: &Tokenizer, ledger: &Ledger, model: &str) -> bool {
    if r.first_token.is_none() {
        r.first_token = Some(Instant::now());
    }
    r.generated += 1;
    if tok.is_eog(t) {
        finish(r, "stop", ledger, model);
        return false;
    }
    let piece = r.decoder.push(tok, t);
    r.text.push_str(&piece);
    if flush_text(r, false) {
        finish(r, "stop", ledger, model);
        return false;
    }
    if r.generated >= r.job.max_tokens || (last && r.seq.remaining() == 0) {
        let rest = r.decoder.finish();
        r.text.push_str(&rest);
        finish(r, "length", ledger, model);
        return false;
    }
    true
}

fn finish(r: &mut Running, reason: &'static str, ledger: &Ledger, model: &str) {
    if reason != "cancelled" {
        flush_text(r, true);
    }
    let s = record(r, reason, ledger, model);
    let _ = r.job.events.send(Event::Done(s));
    r.finished = Some(reason);
}

/// Close the books on a request: tenant totals and one line in the usage log.
fn record(r: &mut Running, reason: &'static str, ledger: &Ledger, model: &str) -> Summary {
    let now = Instant::now();
    let s = Summary {
        prompt_tokens: r.job.prompt.len(),
        cached_tokens: r.cached,
        completion_tokens: r.generated,
        finish_reason: reason,
        queue_ms: r.admitted.duration_since(r.job.received).as_millis() as u64,
        time_to_first_token_ms: r.first_token.map(|f| f.duration_since(r.job.received).as_millis() as u64).unwrap_or(0),
        total_ms: now.duration_since(r.job.received).as_millis() as u64,
        compute_ms: (r.compute_s * 1000.0) as u64,
        disk_read_bytes: r.io_bytes as u64,
    };
    r.job.tenant.finish(s.prompt_tokens as u64, s.completion_tokens as u64, r.compute_s, s.disk_read_bytes);
    ledger.write(&UsageRecord {
        ts: now_secs(),
        tenant: r.job.tenant.id().to_string(),
        request_id: r.job.id.clone(),
        model: model.to_string(),
        prompt_tokens: s.prompt_tokens as u64,
        cached_tokens: s.cached_tokens as u64,
        completion_tokens: s.completion_tokens as u64,
        finish_reason: reason.to_string(),
        queue_ms: s.queue_ms,
        time_to_first_token_ms: s.time_to_first_token_ms,
        total_ms: s.total_ms,
        compute_ms: s.compute_ms,
        disk_read_bytes: s.disk_read_bytes,
    });
    s
}

fn run(
    mut engine: Engine,
    tok: Arc<Tokenizer>,
    rx: Receiver<Job>,
    ledger: Arc<Ledger>,
    opts: SchedulerOptions,
    live: Arc<Live>,
) {
    let mut waiting: HashMap<String, VecDeque<Job>> = HashMap::new();
    let mut vtime: HashMap<String, f64> = HashMap::new();
    let mut running: Vec<Running> = Vec::new();
    let mut step_costs = StepCosts::new(engine.opts.spec.max_draft);
    let mut cache = PrefixCache::new(opts.prompt_cache, opts.prompt_cache_min);
    let mut open = true;
    let max_batch = engine.max_batch();
    loop {
        // ---- take in new requests
        let idle = running.is_empty() && waiting.values().all(|q| q.is_empty());
        if idle {
            if !open {
                break;
            }
            match rx.recv_timeout(Duration::from_millis(200)) {
                Ok(j) => waiting.entry(j.tenant.id().to_string()).or_default().push_back(j),
                Err(RecvTimeoutError::Timeout) => {
                    publish(&live, &waiting, &running, &vtime, &engine, &cache);
                    continue;
                }
                Err(RecvTimeoutError::Disconnected) => {
                    open = false;
                    continue;
                }
            }
        }
        loop {
            match rx.try_recv() {
                Ok(j) => waiting.entry(j.tenant.id().to_string()).or_default().push_back(j),
                Err(std::sync::mpsc::TryRecvError::Empty) => break,
                Err(std::sync::mpsc::TryRecvError::Disconnected) => {
                    open = false;
                    break;
                }
            }
        }
        // drop waiting requests whose client went away
        for q in waiting.values_mut() {
            q.retain(|j| {
                if j.events.is_closed() {
                    j.tenant.finish(0, 0, 0.0, 0);
                    false
                } else {
                    true
                }
            });
        }

        // ---- admit waiting requests, fairest tenant first
        let min_active =
            running.iter().map(|r| vtime.get(r.job.tenant.id()).copied().unwrap_or(0.0)).fold(f64::INFINITY, f64::min);
        loop {
            if running.len() >= opts.max_running {
                break;
            }
            let mut best: Option<(String, f64, Instant)> = None;
            for (t, q) in &waiting {
                let Some(front) = q.front() else { continue };
                let n_run = running.iter().filter(|r| r.job.tenant.id() == t).count();
                if n_run >= front.tenant.max_concurrent() {
                    continue;
                }
                let v = vtime.get(t).copied().unwrap_or(0.0);
                if best.as_ref().map_or(true, |b| v < b.1 || (v == b.1 && front.received < b.2)) {
                    best = Some((t.clone(), v, front.received));
                }
            }
            let Some((t, _, _)) = best else { break };
            let job = waiting.get_mut(&t).unwrap().pop_front().unwrap();
            // A tenant that was idle starts level with the busiest active tenant,
            // so it cannot bank credit while away.
            let has_running = running.iter().any(|r| r.job.tenant.id() == t);
            if !has_running && min_active.is_finite() {
                let v = vtime.entry(t.clone()).or_insert(0.0);
                *v = v.max(min_active);
            }
            // the cached entry sharing the longest start with this prompt, if any; cached
            // entries give way when memory is short, this one last
            let mut hit = match &job.kind {
                JobKind::Embed { pooling: Pooling::Mean | Pooling::None | Pooling::Cls, .. } => None,
                _ => cache.find(job.tenant.id(), &job.prompt),
            };
            let seq = loop {
                match engine.new_sequence(job.prompt.len() + job.max_tokens) {
                    Ok(s) => break Ok(s),
                    Err(e) => {
                        if cache.evict(hit.as_mut()) {
                            continue;
                        }
                        if hit.take().is_some() {
                            continue;
                        }
                        break Err(e);
                    }
                }
            };
            match seq {
                Ok(mut seq) => {
                    let cached = match &hit {
                        Some(h) => {
                            cache.apply(h, &mut seq);
                            live.prompt_cache_hits.fetch_add(1, Ordering::Relaxed);
                            live.prompt_cache_hit_tokens.fetch_add(h.tokens as u64, Ordering::Relaxed);
                            h.tokens
                        }
                        None => 0,
                    };
                    if seq.rs.is_some() {
                        seq.save_at = save_points(&tok, &job.prompt, cached);
                    }
                    let sampler = Sampler::new(job.params.clone());
                    let decoder = StreamDecoder::new(&tok, job.special);
                    running.push(Running {
                        job,
                        seq,
                        prompt_done: cached,
                        cached,
                        pool: Vec::new(),
                        pooled: 0,
                        next: None,
                        sampler,
                        decoder,
                        generated: 0,
                        text: String::new(),
                        sent: 0,
                        admitted: Instant::now(),
                        first_token: None,
                        compute_s: 0.0,
                        io_bytes: 0.0,
                        step_tokens: Vec::new(),
                        step_logits: Logits::None,
                        draft: Vec::new(),
                        planner: DraftPlanner::new(engine.opts.spec.max_draft),
                        finished: None,
                    });
                }
                Err(e) => {
                    if running.is_empty() {
                        // Too large even with nothing else running.
                        let _ = job.events.send(Event::Error(format!("{e}")));
                        job.tenant.finish(0, 0, 0.0, 0);
                    } else {
                        waiting.get_mut(&t).unwrap().push_front(job);
                    }
                    break;
                }
            }
        }

        // ---- cancelled requests
        for r in running.iter_mut() {
            if r.job.events.is_closed() {
                finish(r, "cancelled", &ledger, &opts.model_name);
            }
        }
        retire(&mut running, &mut cache, &engine);
        if running.is_empty() {
            publish(&live, &waiting, &running, &vtime, &engine, &cache);
            continue;
        }

        // ---- plan this step
        let mut order: Vec<usize> = (0..running.len()).collect();
        order.sort_by(|&a, &b| {
            let va = vtime.get(running[a].job.tenant.id()).copied().unwrap_or(0.0);
            let vb = vtime.get(running[b].job.tenant.id()).copied().unwrap_or(0.0);
            va.partial_cmp(&vb).unwrap_or(std::cmp::Ordering::Equal).then(running[a].admitted.cmp(&running[b].admitted))
        });
        let mut budget = max_batch;
        for &i in &order {
            let r = &mut running[i];
            r.step_tokens.clear();
            r.draft.clear();
            r.step_logits = Logits::None;
            if let Some(t) = r.next {
                if budget > 0 {
                    r.step_tokens.push(t);
                    r.step_logits = Logits::Last;
                    budget -= 1;
                }
            }
        }
        // Guesses from earlier text or a draft model, when few requests are running and none
        // is reading a prompt.
        let spec = &engine.opts.spec.clone();
        let use_drafter = engine.has_drafter() && running.len() == 1;
        if spec.max_draft > 0
            && running.len() <= opts.spec_max_running
            && running.iter().all(|r| r.next.is_some() && !r.step_tokens.is_empty())
        {
            for &i in &order {
                let r = &mut running[i];
                if r.job.constraint.is_some() {
                    // guesses are not checked against grammars
                    continue;
                }
                let room =
                    (r.job.max_tokens.saturating_sub(r.generated)).min(r.seq.remaining()).saturating_sub(2).min(budget);
                let mut text = Vec::with_capacity(r.seq.tokens.len() + 1);
                text.extend_from_slice(&r.seq.tokens);
                text.push(r.step_tokens[0]);
                if use_drafter {
                    let Some(dr) = engine.drafter_mut() else { continue };
                    let extra = dr.relative_cost(step_costs.one_step());
                    let mut want = r.planner.plan_with(&step_costs, extra).min(room);
                    if want == 0 && r.generated % 8 == 0 {
                        // now and then a guess anyway, to keep learning how often they are kept
                        want = room.min(1);
                    }
                    if want == 0 {
                        continue;
                    }
                    let d = dr.propose(&text, want, r.seq.capacity()).unwrap_or_default();
                    if !d.is_empty() {
                        budget -= d.len();
                        r.step_tokens.extend_from_slice(&d);
                        r.step_logits = Logits::All;
                        r.draft = d;
                    }
                    continue;
                }
                let want = r.planner.plan(&step_costs).min(room);
                if room == 0 || (want == 0 && r.planner.watching()) {
                    continue;
                }
                if want == 0 {
                    // not worth guessing now: still check what the guesses would have been
                    r.planner.watch(lookup(&text, spec, spec.max_draft.min(room)));
                    continue;
                }
                let d = lookup(&text, spec, want);
                if !d.is_empty() {
                    budget -= d.len();
                    r.step_tokens.extend_from_slice(&d);
                    r.step_logits = Logits::All;
                    r.draft = d;
                }
            }
        }
        for &i in &order {
            let r = &mut running[i];
            if r.next.is_none() && r.prompt_done < r.job.prompt.len() && budget > 0 {
                let mut n = (r.job.prompt.len() - r.prompt_done).min(budget).min(opts.prefill_chunk.max(1));
                // stop where the recurrent state is to be saved
                if let Some(&p) = r.seq.save_at.iter().find(|&&p| p > r.prompt_done && p < r.prompt_done + n) {
                    n = p - r.prompt_done;
                }
                r.step_tokens.extend_from_slice(&r.job.prompt[r.prompt_done..r.prompt_done + n]);
                let last = r.prompt_done + n == r.job.prompt.len();
                r.step_logits = match &r.job.kind {
                    JobKind::Generate | JobKind::Rank { yes_no: Some(_) } => Logits::last_if(last),
                    JobKind::Embed { pooling: Pooling::Mean | Pooling::None, .. } => Logits::Hidden,
                    JobKind::Embed { pooling: Pooling::Cls, .. } if r.prompt_done == 0 => Logits::Hidden,
                    JobKind::Embed { pooling: Pooling::Cls, .. } => Logits::None,
                    JobKind::Embed { .. } | JobKind::Rank { yes_no: None } => {
                        if last {
                            Logits::Hidden
                        } else {
                            Logits::None
                        }
                    }
                };
                budget -= n;
            }
        }
        let step_total: usize = running.iter().map(|r| r.step_tokens.len()).sum();
        if step_total == 0 {
            continue;
        }

        // ---- run it
        let io0 = engine.cache_stats().map(|c| c.bytes_read).unwrap_or(0);
        let t0 = Instant::now();
        let result = {
            let mut items: Vec<BatchItem> = running
                .iter_mut()
                .filter(|r| !r.step_tokens.is_empty())
                .map(|r| {
                    let Running { seq, step_tokens, step_logits, .. } = r;
                    BatchItem { seq, tokens: step_tokens.as_slice(), logits: *step_logits }
                })
                .collect();
            engine.forward(&mut items)
        };
        let dt = t0.elapsed().as_secs_f64();
        if running.len() == 1 {
            step_costs.record(step_total, dt);
        }
        let io = engine.cache_stats().map(|c| c.bytes_read).unwrap_or(0).saturating_sub(io0) as f64;
        live.steps.fetch_add(1, Ordering::Relaxed);
        live.tokens.fetch_add(step_total as u64, Ordering::Relaxed);

        // ---- meter: split this step's time and reads by tokens
        for r in running.iter_mut().filter(|r| !r.step_tokens.is_empty()) {
            let share = r.step_tokens.len() as f64 / step_total as f64;
            r.compute_s += dt * share;
            r.io_bytes += io * share;
            let w = r.job.tenant.weight();
            *vtime.entry(r.job.tenant.id().to_string()).or_insert(0.0) += r.step_tokens.len() as f64 / w;
            r.job.tenant.charge_tokens(r.step_tokens.len() as u64);
        }

        match result {
            Err(e) => {
                let msg = format!("inference failed: {e}");
                for r in running.iter_mut().filter(|r| !r.step_tokens.is_empty()) {
                    record(r, "error", &ledger, &opts.model_name);
                    let _ = r.job.events.send(Event::Error(msg.clone()));
                    r.finished = Some("error");
                }
            }
            Ok(mut logits) => {
                let mut li = 0;
                for r in running.iter_mut().filter(|r| !r.step_tokens.is_empty()) {
                    if r.next.is_none() {
                        r.prompt_done += r.step_tokens.len();
                    }
                    match r.step_logits {
                        Logits::None => {}
                        Logits::Hidden => {
                            let rows = &logits[li..li + r.step_tokens.len()];
                            li += r.step_tokens.len();
                            match &r.job.kind {
                                JobKind::Embed { pooling: Pooling::Mean | Pooling::None, .. } => {
                                    if r.pool.is_empty() {
                                        r.pool = vec![0.0; rows[0].len()];
                                    }
                                    for row in rows {
                                        r.pool.iter_mut().zip(row).for_each(|(a, b)| *a += b);
                                    }
                                    r.pooled += rows.len();
                                }
                                JobKind::Embed { pooling: Pooling::Cls, .. } => {
                                    r.pool = rows[0].clone();
                                    r.pooled = 1;
                                }
                                _ => {
                                    r.pool = rows[rows.len() - 1].clone();
                                    r.pooled = 1;
                                }
                            }
                            if r.prompt_done == r.job.prompt.len() {
                                let v = match &r.job.kind {
                                    JobKind::Embed { normalize, .. } => {
                                        let mut v: Vec<f32> =
                                            r.pool.iter().map(|x| x / r.pooled.max(1) as f32).collect();
                                        if *normalize {
                                            let n = v.iter().map(|x| (*x as f64) * (*x as f64)).sum::<f64>().sqrt();
                                            if n > 0.0 {
                                                v.iter_mut().for_each(|x| *x = (*x as f64 / n) as f32);
                                            }
                                        }
                                        v
                                    }
                                    _ => engine.classify(&r.pool).unwrap_or_default(),
                                };
                                let _ = r.job.events.send(Event::Vector(v));
                                finish(r, "stop", &ledger, &opts.model_name);
                            }
                        }
                        Logits::Last if matches!(r.job.kind, JobKind::Rank { .. }) => {
                            let JobKind::Rank { yes_no: Some(yn) } = &r.job.kind else { unreachable!() };
                            let l = &logits[li];
                            li += 1;
                            // P(yes) between yes and no, each over its spellings
                            let lse = |ids: &[u32]| {
                                let m = ids.iter().map(|&t| l[t as usize]).fold(f32::NEG_INFINITY, f32::max);
                                m + ids.iter().map(|&t| (l[t as usize] - m).exp()).sum::<f32>().ln()
                            };
                            let p = 1.0 / (1.0 + (lse(&yn.1) - lse(&yn.0)).exp());
                            let _ = r.job.events.send(Event::Vector(vec![p]));
                            finish(r, "stop", &ledger, &opts.model_name);
                        }
                        Logits::Last => {
                            let t = match r.job.constraint.as_mut() {
                                None => Some(r.sampler.sample(&mut logits[li], &r.seq.tokens)),
                                Some(c) => r.sampler.sample_with(&mut logits[li], &r.seq.tokens, c),
                            };
                            li += 1;
                            let Some(t) = t else {
                                // the grammar allows no token at all from here
                                record(r, "error", &ledger, &opts.model_name);
                                let _ = r
                                    .job
                                    .events
                                    .send(Event::Error("the output cannot continue in the requested format".into()));
                                r.finished = Some("error");
                                continue;
                            };
                            if let Some(c) = r.job.constraint.as_mut() {
                                c.accept(t);
                            }
                            r.planner.observe(t);
                            if emit(r, t, true, &tok, &ledger, &opts.model_name) {
                                if r.job.constraint.as_ref().is_some_and(|c| c.must_end()) {
                                    // complete, and nothing may follow: no need to ask the model
                                    let rest = r.decoder.finish();
                                    r.text.push_str(&rest);
                                    finish(r, "stop", &ledger, &opts.model_name);
                                } else {
                                    r.next = Some(t);
                                }
                            }
                        }
                        Logits::All => {
                            // `next` and the guesses ran; logits after each. Keep the guesses the
                            // model agrees with, then its own choice after them.
                            let k = r.draft.len();
                            let base = r.seq.pos - (k + 1);
                            let mut kept = 0;
                            let mut chosen = None;
                            for i in 0..k {
                                let (t, ok) =
                                    r.sampler.verify(&mut logits[li + i], &r.seq.tokens[..base + 1 + i], r.draft[i]);
                                if !ok {
                                    chosen = Some(t);
                                    break;
                                }
                                kept += 1;
                            }
                            let last = match chosen {
                                Some(t) => t,
                                None => r.sampler.sample(&mut logits[li + k], &r.seq.tokens[..base + 1 + k]),
                            };
                            li += k + 1;
                            r.seq.truncate(base + 1 + kept);
                            r.planner.record(k, kept);
                            let accepted: Vec<u32> = r.draft[..kept].to_vec();
                            let mut alive = true;
                            for t in accepted {
                                if !emit(r, t, false, &tok, &ledger, &opts.model_name) {
                                    alive = false;
                                    break;
                                }
                            }
                            if alive && emit(r, last, true, &tok, &ledger, &opts.model_name) {
                                r.next = Some(last);
                            }
                        }
                    }
                }
            }
        }
        retire(&mut running, &mut cache, &engine);
        publish(&live, &waiting, &running, &vtime, &engine, &cache);
    }
}

/// Take finished requests out of the running set; keep their KV for prompt caching
/// (unless the step that ended them failed).
fn retire(running: &mut Vec<Running>, cache: &mut PrefixCache, engine: &Engine) {
    let mut i = 0;
    while i < running.len() {
        if running[i].finished.is_none() {
            i += 1;
            continue;
        }
        let r = running.remove(i);
        if r.finished != Some("error") && r.job.kind == JobKind::Generate {
            cache.insert(engine, r.job.tenant.id(), r.seq);
        }
    }
}

fn publish(
    live: &Live,
    waiting: &HashMap<String, VecDeque<Job>>,
    running: &[Running],
    vtime: &HashMap<String, f64>,
    engine: &Engine,
    cache: &PrefixCache,
) {
    live.running.store(running.len(), Ordering::Relaxed);
    live.prompt_cache_entries.store(cache.len(), Ordering::Relaxed);
    live.prompt_cache_tokens.store(cache.tokens(), Ordering::Relaxed);
    live.waiting.store(waiting.values().map(|q| q.len()).sum(), Ordering::Relaxed);
    let mut m: HashMap<String, TenantLive> = HashMap::new();
    for (t, q) in waiting {
        m.entry(t.clone()).or_default().waiting = q.len();
    }
    for r in running {
        m.entry(r.job.tenant.id().to_string()).or_default().running += 1;
    }
    for (t, v) in vtime {
        m.entry(t.clone()).or_default().virtual_time = *v;
    }
    *live.tenants.lock().unwrap() = m;
    let rss = tubali_core::sys::self_rss();
    let (kv_used, kv_limit) = engine.kv_usage();
    *live.engine_stats.lock().unwrap() = serde_json::json!({
        "memory_plan": engine.plan,
        "resident_bytes": rss.rss,
        "peak_resident_bytes": rss.peak,
        "kv_bytes_used": kv_used,
        "kv_bytes_limit": kv_limit,
        "expert_cache": engine.cache_stats(),
        "governor": engine.governor_status(),
        "engine": engine.stats,
        "threads": engine.threads(),
    });
}
