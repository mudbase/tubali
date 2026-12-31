mod hf;

use clap::{Args, Parser, Subcommand};
use std::io::Write;
use std::path::PathBuf;
use std::time::Instant;
use tubali_core::sys::IoPriority;
use tubali_engine::{
    fmt_bytes, parse_size, BatchItem, Engine, EngineOptions, GovernorOptions, LoadMode, Logits, Policy, Sampler,
    SamplingParams,
};

#[derive(Parser)]
#[command(
    name = "tubali",
    version,
    about = "Run mixture-of-experts models on CPU servers within a hard memory budget",
    after_help = "Docs: https://github.com/mudbase/tubali\nTubali is built by Mudbase. Build an app with private AI in Mudbase Studio: https://studio.mudbase.dev"
)]
struct Cli {
    #[command(subcommand)]
    cmd: Cmd,
}

#[derive(Subcommand)]
enum Cmd {
    /// Show a model's architecture and how it would fit a memory budget.
    Info {
        model: PathBuf,
        #[arg(long, value_parser = parse_size)]
        budget: Option<u64>,
        #[arg(long, default_value_t = 4096)]
        ctx: usize,
    },
    /// Tokenize text and print the token ids.
    Tokenize {
        model: PathBuf,
        text: String,
        /// Turn special-token text (like <|im_start|>) into special tokens.
        #[arg(long)]
        special: bool,
    },
    /// Write logits for a list of token ids (for comparing against other engines).
    Logits {
        model: PathBuf,
        /// Comma-separated token ids.
        #[arg(long)]
        tokens: String,
        #[arg(long)]
        out: PathBuf,
        /// Feed tokens one at a time and write every position's logits.
        #[arg(long)]
        all: bool,
        #[command(flatten)]
        eng: EngineArgs,
    },
    /// Generate text from a prompt.
    Run {
        model: PathBuf,
        /// A question or instruction, sent as a chat message when the model has a chat
        /// template (most instruct models do); with --raw, text to continue.
        #[arg(short, long)]
        prompt: String,
        /// Most tokens to generate (default: 512 in chat, 128 with --raw).
        #[arg(short = 'n', long)]
        max_tokens: Option<usize>,
        /// Continue the prompt as plain text, without the model's chat template.
        #[arg(long)]
        raw: bool,
        /// Let models that can reason first do so (Qwen3's thinking, gpt-oss at medium
        /// effort). Reasoning goes to stderr, the answer to stdout.
        #[arg(long)]
        think: bool,
        #[arg(long, default_value_t = 0.7)]
        temp: f32,
        #[arg(long, default_value_t = 0)]
        seed: u64,
        /// Print memory and cache statistics at the end.
        #[arg(long)]
        stats: bool,
        #[command(flatten)]
        eng: EngineArgs,
    },
    /// Measure prompt and generation speed, memory use and cache behaviour.
    Bench {
        model: PathBuf,
        #[arg(long, default_value_t = 64)]
        prompt_len: usize,
        #[arg(long, default_value_t = 64)]
        gen: usize,
        #[arg(long, default_value_t = 1)]
        runs: usize,
        /// Print one JSON object instead of text.
        #[arg(long)]
        json: bool,
        /// What to feed while generating: "random" tokens, as llama-bench does, or the
        /// "sampled" output. Random tokens spread work across experts like varied text;
        /// a model's own output can repeat and make caching look better than it is.
        #[arg(long, default_value = "random")]
        feed: String,
        #[command(flatten)]
        eng: EngineArgs,
    },
    /// Serve a model over an OpenAI-compatible HTTP API, shared fairly between customers.
    ///
    /// With --config, the server, engine and customer settings come from a TOML file
    /// (engine flags on the command line are then ignored). Without it, the model is
    /// served on localhost with no API keys.
    Serve {
        /// The model (overrides server.model in the config file).
        model: Option<PathBuf>,
        #[arg(long)]
        config: Option<PathBuf>,
        /// Address to listen on (default 127.0.0.1:8080).
        #[arg(long)]
        listen: Option<String>,
        /// Name to report for the model.
        #[arg(long)]
        model_name: Option<String>,
        /// Longest request in tokens, prompt and completion together (default 4096).
        #[arg(long)]
        max_context: Option<usize>,
        /// Requests generating at once (default 16).
        #[arg(long)]
        max_running: Option<usize>,
        /// Append one JSON line per finished request to this file.
        #[arg(long)]
        usage_log: Option<PathBuf>,
        /// Finished requests kept for prompt caching (default 32, 0 turns it off). A request
        /// that starts like an earlier one of the same customer skips that part.
        #[arg(long)]
        prompt_cache: Option<usize>,
        #[command(flatten)]
        eng: EngineArgs,
    },
    /// Print the prompt a model's chat template makes from a list of messages.
    Template {
        model: PathBuf,
        /// Messages as a JSON array, e.g. '[{"role":"user","content":"hi"}]'.
        messages: String,
        /// Print the token ids too.
        #[arg(long)]
        tokens: bool,
        /// Use this Jinja template file instead of the model's.
        #[arg(long)]
        template: Option<PathBuf>,
        /// Tools as a JSON array (OpenAI format).
        #[arg(long)]
        tools: Option<String>,
        /// More template variables as a JSON object, e.g. '{"reasoning_effort":"low"}'.
        #[arg(long)]
        kwargs: Option<String>,
    },
    /// Licence of a paid edition: check it, install it, show this server's id.
    License {
        #[command(subcommand)]
        action: LicenseCmd,
    },
    /// Make a new API key and print the line to put in the server config.
    Keygen {
        /// Tenant id to show in the example config.
        #[arg(default_value = "customer")]
        tenant: String,
    },
    /// List or remove models downloaded from Hugging Face.
    Models {
        /// Remove a cached model (owner/repo or owner/repo:QUANT).
        /// Without a quantization suffix, every file for the repository is removed.
        #[arg(long, value_name = "REPO[:QUANT]")]
        remove: Option<String>,
    },
}

#[derive(Subcommand)]
enum LicenseCmd {
    /// Check a licence file and print its edition, servers and expiry.
    Status {
        /// The file (default /etc/tubali/tubali.lic).
        file: Option<PathBuf>,
    },
    /// Check a licence file, then copy it where the server looks for it.
    Install {
        file: PathBuf,
        /// Where to put it.
        #[arg(long, default_value = DEFAULT_LICENSE)]
        to: PathBuf,
    },
    /// Print the id this server sends to the licence API (a SHA-256 of the machine id).
    MachineId,
}

const DEFAULT_LICENSE: &str = "/etc/tubali/tubali.lic";

fn license_cmd(action: LicenseCmd) -> Result<(), String> {
    match action {
        LicenseCmd::Status { file } => {
            let path = file.unwrap_or_else(|| PathBuf::from(DEFAULT_LICENSE));
            let text = std::fs::read_to_string(&path).map_err(|e| format!("{}: {e}", path.display()))?;
            let l = tubali_license::verify(&text).map_err(|e| e.to_string())?;
            println!("{}", l.summary());
            println!("features: {}", if l.payload.features.is_empty() { "none".to_string() } else { l.payload.features.join(", ") });
            println!("checks: {}", if l.payload.offline { "offline only" } else { "offline, plus activation and a daily check with the licence API" });
        }
        LicenseCmd::Install { file, to } => {
            let text = std::fs::read_to_string(&file).map_err(|e| format!("{}: {e}", file.display()))?;
            let l = tubali_license::verify(&text).map_err(|e| e.to_string())?;
            if let Some(dir) = to.parent() {
                std::fs::create_dir_all(dir).map_err(|e| format!("{}: {e}", dir.display()))?;
            }
            std::fs::write(&to, &text).map_err(|e| format!("{}: {e}", to.display()))?;
            println!("installed {}\n{}", to.display(), l.summary());
        }
        LicenseCmd::MachineId => println!("{}", tubali_license::machine_id()),
    }
    Ok(())
}

fn models_cmd(remove: Option<String>) -> Result<(), String> {
    let cache = hf::cache_dir()?;
    let hf_root = cache.join("hf");

    match remove {
        None => {
            // List all cached models.
            if !hf_root.exists() {
                println!("No models cached yet (cache: {})", hf_root.display());
                return Ok(());
            }
            let entries = hf::list_cached(&hf_root);
            if entries.is_empty() {
                println!("No models cached yet (cache: {})", hf_root.display());
                return Ok(());
            }
            let mut total: u64 = 0;
            let col_repo = entries.iter().map(|(r, _)| r.len()).max().unwrap_or(10).max(10);
            println!("{:<col_repo$}  {:>10}  {}", "REPOSITORY", "SIZE", "FILES");
            for (repo, files) in &entries {
                let size: u64 = files.iter().map(|(_, s)| s).sum();
                total += size;
                let count = files.len();
                println!("{:<col_repo$}  {:>10}  {}", repo, fmt_bytes(size), count);
                for (path, file_size) in files {
                    println!("  {:<col_repo$}  {:>10}", path, fmt_bytes(*file_size));
                }
            }
            println!("\nTotal: {}", fmt_bytes(total));
        }
        Some(spec) => {
            // Parse owner/repo or owner/repo:QUANT.
            let (repo, quant) = match spec.rsplit_once(':') {
                Some((r, q)) if !q.is_empty() && !q.contains('/') => (r, Some(q)),
                _ => (spec.as_str(), None),
            };
            if repo.split('/').count() != 2 {
                return Err(format!("expected owner/repo or owner/repo:QUANT, got '{spec}'"));
            }
            let repo_dir = hf_root.join(repo);
            if !repo_dir.exists() {
                return Err(format!("no cached model for '{repo}'"));
            }
            // Build the list of files to remove.
            let all_files = hf::local_files_in(&repo_dir, &repo_dir);
            let to_remove: Vec<_> = match quant {
                None => all_files,
                Some(q) => all_files.into_iter().filter(|(p, _)| hf::has_quant_name(p, q)).collect(),
            };
            if to_remove.is_empty() {
                return Err(format!("no cached files for '{spec}'"));
            }
            let total: u64 = to_remove.iter().map(|(_, s)| s).sum();
            for (rel, _) in &to_remove {
                let path = repo_dir.join(rel);
                std::fs::remove_file(&path).map_err(|e| format!("{}: {e}", path.display()))?;
                println!("removed {}", path.display());
            }
            // Remove the repo directory if it is now empty.
            if std::fs::read_dir(&repo_dir).is_ok_and(|mut d| d.next().is_none()) {
                let _ = std::fs::remove_dir(&repo_dir);
                // Also try the owner directory.
                if let Some(owner_dir) = repo_dir.parent() {
                    let _ = std::fs::remove_dir(owner_dir);
                }
            }
            println!("freed {}", fmt_bytes(total));
        }
    }
    Ok(())
}

/// Logs what the server's licence allows. Never fails: without a valid licence the engine runs
/// as the Community edition.
fn report_license(file: Option<PathBuf>) {
    let explicit = file.is_some();
    let path = file.unwrap_or_else(|| PathBuf::from(DEFAULT_LICENSE));
    match std::fs::read_to_string(&path) {
        Err(e) if explicit => eprintln!("licence: cannot read {}: {e}; running as the Community edition", path.display()),
        Err(_) => {}
        Ok(text) => match tubali_license::verify(&text) {
            Ok(l) => eprintln!("licence: {}", l.summary()),
            Err(e) => eprintln!("licence: {}: {e}; running as the Community edition", path.display()),
        },
    }
}

#[derive(Args, Clone)]
struct EngineArgs {
    /// Compute threads (default: all CPUs).
    #[arg(short, long)]
    threads: Option<usize>,
    /// Hard memory budget for the model, its KV cache and the expert cache (e.g. 2G).
    #[arg(long, value_parser = parse_size)]
    budget: Option<u64>,
    /// auto, ram, stream or mmap.
    #[arg(long, default_value = "auto")]
    mode: String,
    /// Tokens of KV cache to reserve.
    #[arg(long, default_value_t = 4096)]
    ctx: usize,
    /// How the KV cache stores keys and values: f16, or q8 (8-bit, about half the memory).
    #[arg(long, default_value = "f16")]
    kv_type: String,
    /// Requests with a recurrent state to reserve memory for (Qwen3.5 and other models with
    /// linear-attention layers): each holds a fixed-size state whatever its length.
    #[arg(long, default_value_t = 4)]
    recurrent_seqs: usize,
    /// Most tokens per forward pass.
    #[arg(long, default_value_t = 256)]
    batch: usize,
    #[arg(long, default_value_t = 8)]
    io_threads: usize,
    /// Reader threads kept for reads compute is waiting for.
    #[arg(long, default_value_t = 3)]
    demand_threads: usize,
    /// Read experts through the page cache instead of with direct I/O.
    #[arg(long)]
    no_direct_io: bool,
    /// Expert eviction: crf (use count that fades), lru or lfu.
    #[arg(long, default_value = "crf")]
    policy: String,
    #[arg(long)]
    no_prefetch: bool,
    /// Most tokens to guess per step from earlier text (speculative decoding); 0 turns it off.
    #[arg(long, default_value_t = 8)]
    draft: usize,
    /// Shortest repeated run of tokens whose continuation is used as a guess.
    #[arg(long, default_value_t = 3)]
    draft_min_ngram: usize,
    /// A small model of the same family that proposes tokens for the model to check
    /// (speculative decoding with a draft model, instead of guessing from earlier text).
    #[arg(long = "model-draft", alias = "md")]
    model_draft: Option<PathBuf>,
    /// Stop a draft when the draft model's best token is less likely than this.
    #[arg(long, default_value_t = 0.6)]
    draft_p_min: f32,
    /// Layers ahead to read experts for.
    #[arg(long, default_value_t = 3)]
    prefetch_depth: usize,
    /// Read an expert ahead when the learned chance it is needed is at least this (0 to 1).
    #[arg(long, default_value_t = 0.8)]
    prefetch_threshold: f32,
    /// Most experts being read ahead at once.
    #[arg(long, default_value_t = 16)]
    prefetch_inflight: usize,
    /// Cap on prefetch reads, bytes per second (e.g. 200M).
    #[arg(long, value_parser = parse_size)]
    prefetch_rate: Option<u64>,
    /// Cap on all expert reads, bytes per second.
    #[arg(long, value_parser = parse_size)]
    io_rate: Option<u64>,
    /// normal, low or idle.
    #[arg(long, default_value = "low")]
    io_priority: String,
    /// nice value for compute threads (0..19).
    #[arg(long, default_value_t = 0)]
    nice: i32,
    /// Run compute threads as SCHED_BATCH.
    #[arg(long)]
    batch_sched: bool,
    /// Give expert-cache memory back when the machine is short of memory.
    #[arg(long)]
    adaptive: bool,
    /// Use exactly this many expert slots (experiments; implies --mode stream).
    #[arg(long)]
    cache_slots: Option<usize>,
    /// Memory to keep free for other programs (automatic budget and --adaptive).
    #[arg(long, value_parser = parse_size, default_value = "1G")]
    reserve: u64,
}

impl EngineArgs {
    fn options(&self) -> Result<EngineOptions, String> {
        let load_mode = match self.mode.as_str() {
            "auto" => None,
            "ram" => Some(LoadMode::Ram),
            "stream" => Some(LoadMode::Stream),
            "mmap" => Some(LoadMode::Mmap),
            m => return Err(format!("unknown mode '{m}' (auto, ram, stream, mmap)")),
        };
        let io_priority = match self.io_priority.as_str() {
            "normal" => IoPriority::Normal,
            "low" => IoPriority::Low,
            "idle" => IoPriority::Idle,
            p => return Err(format!("unknown I/O priority '{p}' (normal, low, idle)")),
        };
        let policy: Policy = self.policy.parse()?;
        let mut o = EngineOptions {
            load_mode,
            mem_budget: self.budget,
            reserve: self.reserve,
            cache_slots: self.cache_slots,
            kv_tokens: self.ctx,
            // one sequence unless the server says otherwise
            max_seqs: 1,
            kv_type: self.kv_type.parse()?,
            recurrent_seqs: self.recurrent_seqs.max(1),
            max_batch: self.batch,
            io_threads: self.io_threads,
            demand_threads: self.demand_threads,
            direct_io: !self.no_direct_io,
            policy,
            io_priority,
            prefetch: !self.no_prefetch,
            spec: tubali_engine::SpecOptions {
                max_draft: self.draft,
                min_ngram: self.draft_min_ngram.max(1),
                max_ngram: self.draft_min_ngram.max(4),
            },
            prefetch_depth: self.prefetch_depth.max(1),
            prefetch_threshold: self.prefetch_threshold.clamp(0.0, 1.0),
            prefetch_inflight: self.prefetch_inflight,
            prefetch_rate: self.prefetch_rate.unwrap_or(0),
            io_rate: self.io_rate.unwrap_or(0),
            cpu_nice: self.nice,
            batch_sched: self.batch_sched,
            adaptive: self.adaptive.then(|| GovernorOptions { reserve: self.reserve, ..Default::default() }),
            ..Default::default()
        };
        if let Some(t) = self.threads {
            o.threads = t.max(1);
        }
        Ok(o)
    }
}

fn load(path: &PathBuf, eng: &EngineArgs, quiet: bool) -> Result<Engine, String> {
    let mut e = load_with(path, eng.options()?, quiet)?;
    attach_draft(&mut e, eng, quiet)?;
    Ok(e)
}

/// Load the draft model, if one was given, on the model's threads.
fn attach_draft(e: &mut Engine, eng: &EngineArgs, quiet: bool) -> Result<(), String> {
    let Some(p) = &eng.model_draft else { return Ok(()) };
    if eng.draft == 0 {
        return Err("--model-draft needs --draft above 0 (the most tokens per draft)".into());
    }
    let mut o = eng.options()?;
    o.load_mode = Some(tubali_engine::LoadMode::Ram);
    o.mem_budget = None;
    o.cache_slots = None;
    o.adaptive = None;
    o.max_batch = e.max_batch();
    // one sequence, as long as the longest the model may run
    o.kv_tokens = e.opts.kv_tokens;
    o.kv_type = e.opts.kv_type;
    o.max_seqs = 1;
    let t0 = Instant::now();
    let d = e.load_sharing_threads(p, o).map_err(|err| format!("draft model: {err}"))?;
    let name = if d.cfg.name.is_empty() { d.cfg.arch.clone() } else { d.cfg.name.clone() };
    let drafter = tubali_engine::draft::Drafter::new(d, e, eng.draft_p_min).map_err(|err| err.to_string())?;
    if !quiet {
        eprintln!("draft model: {name} loaded in {:.1}s", t0.elapsed().as_secs_f64());
    }
    e.set_drafter(Some(drafter));
    Ok(())
}

fn load_with(path: &PathBuf, opts: EngineOptions, quiet: bool) -> Result<Engine, String> {
    let t0 = Instant::now();
    let last = std::cell::Cell::new(0u64);
    let e = Engine::load_with_progress(path, opts, &|done, total| {
        if !quiet && total > 256 << 20 && done - last.get() > total / 20 {
            last.set(done);
            eprint!("\rloading {:>3}%", done * 100 / total.max(1));
        }
    })
    .map_err(|e| e.to_string())?;
    if !quiet {
        eprintln!(
            "\r{} ({}, {} layers{}) loaded in {:.1}s",
            if e.cfg.name.is_empty() { &e.cfg.arch } else { &e.cfg.name },
            e.cfg.arch,
            e.cfg.n_layer,
            if e.cfg.is_moe() {
                format!(", {} experts, {} per token", e.cfg.n_expert, e.cfg.n_expert_used)
            } else {
                String::new()
            },
            t0.elapsed().as_secs_f64()
        );
        eprintln!("memory: {}", e.plan.describe());
        if let Some(c) = e.cache() {
            if !c.direct_io() {
                eprintln!(
                    "note: direct I/O is not available here; reads go through the page cache and are dropped after use"
                );
            }
        }
    }
    Ok(e)
}

fn main() {
    let cli = Cli::parse();
    if let Err(e) = run(cli) {
        eprintln!("error: {e}");
        std::process::exit(1);
    }
}

/// Turns model arguments that name a Hugging Face repository into the downloaded file.
fn resolve_models(cmd: &mut Cmd) -> Result<(), String> {
    fn fix(p: &mut PathBuf) -> Result<(), String> {
        *p = hf::resolve(p)?;
        Ok(())
    }
    match cmd {
        Cmd::Info { model, .. } | Cmd::Tokenize { model, .. } | Cmd::Template { model, .. } => fix(model)?,
        Cmd::Logits { model, eng, .. } | Cmd::Run { model, eng, .. } | Cmd::Bench { model, eng, .. } => {
            fix(model)?;
            if let Some(d) = &mut eng.model_draft {
                fix(d)?;
            }
        }
        Cmd::Serve { model, eng, .. } => {
            if let Some(m) = model {
                fix(m)?;
            }
            if let Some(d) = &mut eng.model_draft {
                fix(d)?;
            }
        }
        Cmd::Keygen { .. } | Cmd::License { .. } | Cmd::Models { .. } => {}
    }
    Ok(())
}

fn run(mut cli: Cli) -> Result<(), String> {
    resolve_models(&mut cli.cmd)?;
    match cli.cmd {
        Cmd::Template { model, messages, tokens, template, tools, kwargs } => {
            let tok = tubali_tokenizer::from_file(&model).map_err(|e| e.to_string())?;
            let msgs: Vec<tubali_serve::chat::Message> =
                serde_json::from_str(&messages).map_err(|e| format!("messages: {e}"))?;
            let text_of = |t: Option<u32>| t.and_then(|t| tok.token_text(t)).unwrap_or("").to_string();
            let source = match &template {
                Some(p) => Some(std::fs::read_to_string(p).map_err(|e| format!("{}: {e}", p.display()))?),
                None => tok.chat_template.clone(),
            };
            let tmpl = tubali_serve::chat::ChatTemplate::new(source.as_deref(), &text_of(tok.bos), &text_of(tok.eos))?;
            let tools: Option<Vec<serde_json::Value>> = match &tools {
                Some(t) => Some(serde_json::from_str(t).map_err(|e| format!("tools: {e}"))?),
                None => None,
            };
            let extra: serde_json::Map<String, serde_json::Value> = match &kwargs {
                Some(k) => serde_json::from_str(k).map_err(|e| format!("kwargs: {e}"))?,
                None => Default::default(),
            };
            let text = tmpl.render_with(&msgs, tools.as_deref(), true, &extra)?;
            println!("{text}");
            if tokens {
                let ids = tubali_serve::encode_prompt(&tok, &text);
                println!("{} tokens: {:?}", ids.len(), ids);
            }
        }
        Cmd::License { action } => license_cmd(action)?,
        Cmd::Models { remove } => models_cmd(remove)?,
        Cmd::Keygen { tenant } => {
            let (key, digest) = tubali_serve::new_key();
            println!("API key (give this to the customer; it is not stored anywhere):\n  {key}\n");
            println!("Config entry:\n[[tenant]]\nid = \"{tenant}\"\nkeys = [\"{digest}\"]");
        }
        Cmd::Serve { model, config, listen, model_name, max_context, max_running, usage_log, prompt_cache, eng } => {
            let mut config_draft = None;
            let mut license_file = None;
            let (mut section, engine_opts, tenants) = match &config {
                Some(path) => {
                    let c = tubali_serve::ServeConfig::from_file(path)?;
                    license_file = c.license.file.clone();
                    let o = c.engine.options()?;
                    if c.engine.model_draft.is_some() {
                        config_draft = Some((c.engine.model_draft.clone(), c.engine.draft_p_min));
                    }
                    (c.server, o, c.tenant)
                }
                None => (tubali_serve::ServerSection::default(), eng.options()?, vec![]),
            };
            report_license(license_file);
            if let Some(m) = model {
                section.model = Some(m);
            }
            if listen.is_some() {
                section.listen = listen;
            }
            if model_name.is_some() {
                section.model_name = model_name;
            }
            if max_context.is_some() {
                section.max_context = max_context;
            }
            if max_running.is_some() {
                section.max_running = max_running;
            }
            if usage_log.is_some() {
                section.usage_log = usage_log;
            }
            if prompt_cache.is_some() {
                section.prompt_cache = prompt_cache;
            }
            let path = section.model.clone().ok_or("give a model path, or set server.model in the config file")?;
            let path = hf::resolve(&path)?;
            let settings = tubali_serve::Settings::from_section(&section, tenants);
            let mut engine_opts = engine_opts;
            // running requests plus finished ones kept for prompt caching
            engine_opts.max_seqs = settings.max_running + settings.prompt_cache;
            let mut engine = load_with(&path, engine_opts, false)?;
            let mut eng = eng;
            if let Some(c) = &config_draft {
                eng.model_draft = c.0.as_deref().map(hf::resolve).transpose()?;
                eng.draft_p_min = c.1.unwrap_or(eng.draft_p_min);
                eng.draft = engine.opts.spec.max_draft;
            }
            attach_draft(&mut engine, &eng, false)?;
            tubali_serve::serve(engine, settings)?;
        }
        Cmd::Info { model, budget, ctx } => {
            let g = tubali_core::gguf::Gguf::open(&model).map_err(|e| e.to_string())?;
            let cfg = tubali_engine::Config::from_gguf(&g).map_err(|e| e.to_string())?;
            println!("{}", serde_json::to_string_pretty(&cfg).unwrap());
            let trunk = tubali_engine::weights::trunk_bytes(&g);
            let experts = tubali_engine::weights::expert_bytes(&g);
            println!("file size:    {}", fmt_bytes(g.total_bytes()));
            println!("trunk:        {} (always in memory)", fmt_bytes(trunk));
            println!("experts:      {} (streamable)", fmt_bytes(experts));
            if let Some(t) = g.tensors.iter().find(|t| t.name == tubali_engine::weights::ROW_TABLE) {
                println!("on disk:      {} (per-layer embeddings, read a row per token)", fmt_bytes(t.nbytes));
            }
            println!("KV per token: {}", fmt_bytes(cfg.kv_bytes_per_token() as u64));
            let mut types: std::collections::BTreeMap<String, u64> = Default::default();
            for t in &g.tensors {
                *types.entry(t.ty.name().to_string()).or_default() += t.nbytes;
            }
            println!(
                "tensor types: {}",
                types.iter().map(|(k, v)| format!("{k} {}", fmt_bytes(*v))).collect::<Vec<_>>().join(", ")
            );
            if let Some(b) = budget {
                let need = trunk + cfg.kv_bytes_per_token() as u64 * ctx as u64;
                println!(
                    "with a {} budget and {} tokens of context: {}",
                    fmt_bytes(b),
                    ctx,
                    if need + experts <= b {
                        "everything fits in RAM".to_string()
                    } else if need < b {
                        format!("{} left for the expert cache", fmt_bytes(b - need))
                    } else {
                        "does not fit (the trunk and KV cache alone are larger)".into()
                    }
                );
            }
        }
        Cmd::Tokenize { model, text, special } => {
            let tok = tubali_tokenizer::from_file(&model).map_err(|e| e.to_string())?;
            let ids = tok.encode(&text, true, special);
            println!("{}", ids.iter().map(|t| t.to_string()).collect::<Vec<_>>().join(" "));
        }
        Cmd::Logits { model, tokens, out, all, eng } => {
            let mut e = load(&model, &eng, true)?;
            let ids: Vec<u32> = tokens
                .split(',')
                .map(|s| s.trim().parse().map_err(|_| format!("bad token id '{s}'")))
                .collect::<Result<_, _>>()?;
            let mut seq = e.new_sequence(ids.len()).map_err(|e| e.to_string())?;
            let mut f = std::fs::File::create(&out).map_err(|e| e.to_string())?;
            let mut write = |l: &[f32]| {
                let b: Vec<u8> = l.iter().flat_map(|v| v.to_le_bytes()).collect();
                f.write_all(&b).map_err(|e| e.to_string())
            };
            if all {
                for &t in &ids {
                    let o = e
                        .forward(&mut [BatchItem { seq: &mut seq, tokens: &[t], logits: Logits::Last }])
                        .map_err(|e| e.to_string())?;
                    write(&o[0])?;
                }
            } else {
                let mb = e.max_batch();
                let mut i = 0;
                while i < ids.len() {
                    let j = (i + mb).min(ids.len());
                    let o = e
                        .forward(&mut [BatchItem {
                            seq: &mut seq,
                            tokens: &ids[i..j],
                            logits: Logits::last_if(j == ids.len()),
                        }])
                        .map_err(|e| e.to_string())?;
                    if j == ids.len() {
                        write(&o[0])?;
                    }
                    i = j;
                }
            }
        }
        Cmd::Run { model, prompt, max_tokens, raw, think, temp, seed, stats, eng } => {
            let mut e = load(&model, &eng, false)?;
            let tok = tubali_tokenizer::from_file(&model).map_err(|e| e.to_string())?;
            let template = if raw { None } else { tok.chat_template.clone() };
            if !raw && template.is_none() {
                eprintln!("this model has no chat template, so the prompt is continued as plain text");
            }
            // In chat, the prompt goes in as a user message and the reply is split into
            // reasoning (to stderr, dimmed on a terminal) and the answer (to stdout).
            let (ids, mut reply) = match &template {
                Some(src) => {
                    let (text, reply) = chat_prompt(&tok, src, &prompt, think)?;
                    (tubali_serve::encode_prompt(&tok, &text), Some(reply))
                }
                None => {
                    print!("{prompt}");
                    (e.tokenizer.encode(&prompt, true, true), None)
                }
            };
            let max_tokens = max_tokens.unwrap_or(if reply.is_some() { 512 } else { 128 });
            let mut sampler = Sampler::new(SamplingParams { temperature: temp, seed, ..Default::default() });
            let mut dec = tubali_tokenizer::StreamDecoder::new(&e.tokenizer, false);
            let mut shown = Shown::default();
            let st = e
                .generate(&ids, max_tokens, &mut sampler, &mut |t| {
                    let text = dec.push(&tok, t);
                    match reply.as_mut() {
                        Some(r) => shown.show(r.push(&text)),
                        None => print!("{text}"),
                    }
                    let _ = std::io::stdout().flush();
                    true
                })
                .map_err(|e| e.to_string())?;
            let rest = dec.finish();
            match reply.take() {
                Some(mut r) => {
                    shown.show(r.push(&rest));
                    shown.show(r.finish().0);
                    shown.end();
                }
                None => println!("{rest}"),
            }
            if st.generated_tokens >= max_tokens {
                eprintln!("stopped at the limit of {max_tokens} tokens (-n sets it)");
            }
            eprintln!(
                "\nprompt {} tokens at {:.1} tok/s, generated {} tokens at {:.2} tok/s",
                st.prompt_tokens,
                st.prefill_tps(),
                st.generated_tokens,
                st.decode_tps()
            );
            if st.drafted > 0 {
                eprintln!(
                    "{} {} tokens and kept {} ({:.0}%): {} model steps for {} tokens",
                    if e.has_drafter() { "the draft model proposed" } else { "guessed from earlier text" },
                    st.drafted,
                    st.accepted,
                    100.0 * st.accepted as f64 / st.drafted as f64,
                    st.decode_steps,
                    st.generated_tokens
                );
            }
            if stats {
                print_stats(&e);
            }
        }
        Cmd::Bench { model, prompt_len, gen, runs, json, feed, eng } => {
            if feed != "random" && feed != "sampled" {
                return Err(format!("unknown --feed '{feed}' (random or sampled)"));
            }
            let mut e = load(&model, &eng, json)?;
            // A deterministic pseudo-text prompt of ordinary tokens.
            let n_vocab = e.cfg.n_vocab as u32;
            let mut x = 12345u32;
            let prompt: Vec<u32> = (0..prompt_len)
                .map(|_| {
                    x = x.wrapping_mul(1_103_515_245).wrapping_add(12345);
                    1000 + (x >> 8) % (n_vocab.saturating_sub(2000)).max(1)
                })
                .collect();
            let mut results = Vec::new();
            for run in 0..runs {
                let st = if feed == "sampled" {
                    let mut sampler = Sampler::new(SamplingParams::greedy());
                    e.generate_ext(&prompt, gen, &mut sampler, true, &mut |_| true).map_err(|e| e.to_string())?
                } else {
                    bench_random(&mut e, &prompt, gen, 777 + run as u32).map_err(|e| e.to_string())?
                };
                if !json {
                    eprintln!(
                        "run {}: prompt {:.1} tok/s, generation {:.2} tok/s ({} tokens)",
                        run + 1,
                        st.prefill_tps(),
                        st.decode_tps(),
                        st.generated_tokens
                    );
                }
                results.push(st);
            }
            let rss = tubali_core::sys::self_rss();
            let report = serde_json::json!({
                "model": model.display().to_string(),
                "arch": e.cfg.arch,
                "threads": e.threads(),
                "plan": e.plan,
                "runs": results,
                "prefill_tps": results.iter().map(|r| r.prefill_tps()).collect::<Vec<_>>(),
                "decode_tps": results.iter().map(|r| r.decode_tps()).collect::<Vec<_>>(),
                "rss_bytes": rss.rss,
                "peak_rss_bytes": rss.peak,
                "rss_file_bytes": rss.file,
                "profile": e.profile(),
                "routing": e.routing_summary(),
                "predictor": e.predictor_summary(),
                "cache": e.cache_stats(),
                "engine": e.stats,
                "process_read_bytes": tubali_core::sys::self_read_bytes(),
            });
            if json {
                println!("{report}");
            } else {
                print_stats(&e);
            }
        }
    }
    Ok(())
}

/// Read the prompt, then run `gen` single-token steps on random tokens (like llama-bench).
fn bench_random(
    e: &mut Engine,
    prompt: &[u32],
    gen: usize,
    seed: u32,
) -> Result<tubali_engine::GenerationStats, tubali_engine::Error> {
    let mut seq = e.new_sequence(prompt.len() + gen)?;
    let n_vocab = e.cfg.n_vocab as u32;
    let mut st = tubali_engine::GenerationStats { prompt_tokens: prompt.len(), ..Default::default() };
    let t0 = Instant::now();
    let mb = e.max_batch();
    let mut i = 0;
    while i < prompt.len() {
        let j = (i + mb).min(prompt.len());
        e.forward(&mut [BatchItem {
            seq: &mut seq,
            tokens: &prompt[i..j],
            logits: Logits::last_if(j == prompt.len()),
        }])?;
        i = j;
    }
    st.prefill_seconds = t0.elapsed().as_secs_f64();
    let t1 = Instant::now();
    let mut x = seed;
    for _ in 0..gen {
        x = x.wrapping_mul(1_103_515_245).wrapping_add(12345);
        let tok = (x >> 1) % n_vocab;
        e.forward(&mut [BatchItem { seq: &mut seq, tokens: &[tok], logits: Logits::Last }])?;
        st.generated_tokens += 1;
    }
    st.decode_seconds = t1.elapsed().as_secs_f64();
    Ok(st)
}

/// The prompt as a user message in the model's chat template, and a parser that splits
/// the reply into reasoning and answer.
fn chat_prompt(
    tok: &tubali_tokenizer::Tokenizer,
    source: &str,
    prompt: &str,
    think: bool,
) -> Result<(String, tubali_serve::reply::ReplyStream), String> {
    let text_of = |t: Option<u32>| t.and_then(|t| tok.token_text(t)).unwrap_or("").to_string();
    let tmpl = tubali_serve::chat::ChatTemplate::new(Some(source), &text_of(tok.bos), &text_of(tok.eos))?;
    let msgs = vec![tubali_serve::chat::Message {
        role: "user".into(),
        content: tubali_serve::chat::Content::Text(prompt.to_string()),
        ..Default::default()
    }];
    // Each template reads only the variables it knows: Qwen3's `enable_thinking`,
    // gpt-oss's `reasoning_effort`.
    let mut extra = serde_json::Map::new();
    extra.insert("enable_thinking".into(), think.into());
    extra.insert("reasoning_effort".into(), (if think { "medium" } else { "low" }).into());
    let text = tmpl.render_with(&msgs, None, true, &extra)?;
    let style = tubali_serve::reply::style_for(source);
    let open = tubali_serve::reply::opens_thinking(&text);
    Ok((text, tubali_serve::reply::ReplyStream::new(style, open)))
}

/// Prints a chat reply as it comes: reasoning to stderr (dimmed on a terminal), the answer
/// to stdout, so `> file` keeps only the answer.
#[derive(Default)]
struct Shown {
    reasoning: bool,
    answer: bool,
}

impl Shown {
    fn show(&mut self, pieces: Vec<tubali_serve::reply::Piece>) {
        use std::io::IsTerminal;
        use tubali_serve::reply::Piece;
        for p in pieces {
            match p {
                Piece::Reasoning(s) => {
                    if std::io::stderr().is_terminal() {
                        eprint!("\x1b[2m{s}\x1b[0m");
                    } else {
                        eprint!("{s}");
                    }
                    self.reasoning = true;
                }
                Piece::Content(s) => {
                    let s = if self.answer { s.as_str() } else { s.trim_start() };
                    if s.is_empty() {
                        continue;
                    }
                    if !self.answer && self.reasoning {
                        eprint!("\n\n");
                    }
                    self.answer = true;
                    print!("{s}");
                }
            }
        }
        let _ = std::io::stderr().flush();
        let _ = std::io::stdout().flush();
    }

    fn end(&self) {
        if self.reasoning && !self.answer {
            eprintln!();
        }
        println!();
    }
}

fn print_stats(e: &Engine) {
    let rss = tubali_core::sys::self_rss();
    eprintln!(
        "memory: resident {} (peak {}, of which file-backed {})",
        fmt_bytes(rss.rss),
        fmt_bytes(rss.peak),
        fmt_bytes(rss.file)
    );
    if let Some(c) = e.cache_stats() {
        eprintln!(
            "expert cache: {}/{} slots filled, hit rate {:.1}%, {} read in {} reads, waited {:.2}s for reads, prefetch {} issued / {} used",
            c.slots_filled,
            c.slots_enabled,
            c.hit_rate * 100.0,
            fmt_bytes(c.bytes_read),
            c.reads,
            c.compute_wait_seconds,
            c.prefetch_issued,
            c.prefetch_used
        );
    }
    if e.stats.predicted_needed > 0 {
        eprintln!(
            "next-layer predictor: {:.1}% of needed experts were predicted",
            100.0 * e.stats.predicted_hits as f64 / e.stats.predicted_needed as f64
        );
    }
}
