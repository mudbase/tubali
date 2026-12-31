//! Customers (tenants): API keys, limits, rate limiting and usage metering.
//!
//! Keys are never stored in clear: the config holds SHA-256 digests (`sha256:<hex>`),
//! and an incoming key is hashed and looked up by digest.
//!
//! Tenants come from three places:
//! - `[[tenant]]` entries in the config file (fixed while the server runs);
//! - the admin API, which creates, changes and removes tenants while the server runs and
//!   saves them to `tenants_file`;
//! - gateway mode: a backend holding a service key names the tenant in the
//!   `X-Tubali-Tenant` header, and unknown tenants can be created with default limits.

use serde::{Deserialize, Deserializer, Serialize};
use sha2::{Digest, Sha256};
use std::collections::HashMap;
use std::io::{BufRead, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, RwLock};
use std::time::{Instant, SystemTime, UNIX_EPOCH};

fn default_weight() -> f64 {
    1.0
}
fn default_concurrent() -> usize {
    4
}
fn default_queue() -> usize {
    32
}

#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct TenantConfig {
    pub id: String,
    #[serde(default)]
    pub name: Option<String>,
    /// `sha256:<hex>` digests of the tenant's API keys (plain keys are accepted, with a warning).
    #[serde(default)]
    pub keys: Vec<String>,
    /// Share of the model when several tenants are busy (2.0 gets twice the tokens of 1.0).
    #[serde(default = "default_weight")]
    pub weight: f64,
    /// Requests generating at the same time.
    #[serde(default = "default_concurrent")]
    pub max_concurrent: usize,
    /// Requests waiting their turn, beyond those running.
    #[serde(default = "default_queue")]
    pub max_queue: usize,
    /// Prompt plus generated tokens per minute.
    #[serde(default)]
    pub tokens_per_minute: Option<u64>,
    /// Tokens per calendar month (UTC).
    #[serde(default)]
    pub monthly_tokens: Option<u64>,
    /// Largest max_tokens a request may ask for.
    #[serde(default)]
    pub max_tokens: Option<usize>,
}

/// Limits for tenants created on first use in gateway mode (`[server.default_tenant]`).
#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct TenantDefaults {
    #[serde(default = "default_weight")]
    pub weight: f64,
    #[serde(default = "default_concurrent")]
    pub max_concurrent: usize,
    #[serde(default = "default_queue")]
    pub max_queue: usize,
    #[serde(default)]
    pub tokens_per_minute: Option<u64>,
    #[serde(default)]
    pub monthly_tokens: Option<u64>,
    #[serde(default)]
    pub max_tokens: Option<usize>,
}

impl Default for TenantDefaults {
    fn default() -> Self {
        TenantDefaults {
            weight: 1.0,
            max_concurrent: default_concurrent(),
            max_queue: default_queue(),
            tokens_per_minute: None,
            monthly_tokens: None,
            max_tokens: None,
        }
    }
}

impl TenantDefaults {
    fn to_config(&self, id: &str) -> TenantConfig {
        TenantConfig {
            id: id.to_string(),
            name: None,
            keys: vec![],
            weight: self.weight,
            max_concurrent: self.max_concurrent,
            max_queue: self.max_queue,
            tokens_per_minute: self.tokens_per_minute,
            monthly_tokens: self.monthly_tokens,
            max_tokens: self.max_tokens,
        }
    }
}

/// `Some(None)` when a JSON field is present and null, `None` when it is absent.
fn nullable<'de, D: Deserializer<'de>, T: Deserialize<'de>>(d: D) -> Result<Option<Option<T>>, D::Error> {
    Ok(Some(Option::deserialize(d)?))
}

/// A change to a tenant, as sent to `PUT /admin/tenants/{id}`. Absent fields keep their
/// value (or the default for a new tenant); `null` removes an optional limit.
#[derive(Clone, Debug, Default, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TenantUpdate {
    #[serde(default, deserialize_with = "nullable")]
    pub name: Option<Option<String>>,
    #[serde(default)]
    pub weight: Option<f64>,
    #[serde(default)]
    pub max_concurrent: Option<usize>,
    #[serde(default)]
    pub max_queue: Option<usize>,
    #[serde(default, deserialize_with = "nullable")]
    pub tokens_per_minute: Option<Option<u64>>,
    #[serde(default, deserialize_with = "nullable")]
    pub monthly_tokens: Option<Option<u64>>,
    #[serde(default, deserialize_with = "nullable")]
    pub max_tokens: Option<Option<usize>>,
}

impl TenantUpdate {
    fn apply(&self, c: &mut TenantConfig) {
        if let Some(v) = &self.name {
            c.name = v.clone();
        }
        if let Some(v) = self.weight {
            c.weight = v;
        }
        if let Some(v) = self.max_concurrent {
            c.max_concurrent = v;
        }
        if let Some(v) = self.max_queue {
            c.max_queue = v;
        }
        if let Some(v) = self.tokens_per_minute {
            c.tokens_per_minute = v;
        }
        if let Some(v) = self.monthly_tokens {
            c.monthly_tokens = v;
        }
        if let Some(v) = self.max_tokens {
            c.max_tokens = v;
        }
    }
}

pub fn hash_key(key: &str) -> [u8; 32] {
    let d = Sha256::digest(key.as_bytes());
    let mut out = [0u8; 32];
    out.copy_from_slice(&d);
    out
}

pub fn hex(b: &[u8]) -> String {
    b.iter().map(|x| format!("{x:02x}")).collect()
}

fn parse_digest(spec: &str) -> Result<[u8; 32], String> {
    let h = spec.strip_prefix("sha256:").unwrap_or(spec);
    if h.len() != 64 {
        return Err("a key digest is sha256: followed by 64 hex characters".into());
    }
    let mut out = [0u8; 32];
    for i in 0..32 {
        out[i] = u8::from_str_radix(&h[i * 2..i * 2 + 2], 16).map_err(|_| "bad hex in key digest".to_string())?;
    }
    Ok(out)
}

fn parse_key_spec(spec: &str) -> Result<[u8; 32], String> {
    if spec.starts_with("sha256:") {
        parse_digest(spec)
    } else {
        eprintln!("warning: a key is stored in clear in the config; use `tubali keygen` and store its sha256: digest");
        Ok(hash_key(spec))
    }
}

/// A new random API key and the digest to put in the config.
pub fn new_key() -> (String, String) {
    let mut buf = [0u8; 24];
    if let Ok(mut f) = std::fs::File::open("/dev/urandom") {
        let _ = std::io::Read::read_exact(&mut f, &mut buf);
    }
    let key = format!("tbl_{}", hex(&buf));
    let digest = format!("sha256:{}", hex(&hash_key(&key)));
    (key, digest)
}

/// Tenant ids appear in logs, metrics and file names: letters, digits and `._:-`, up to 128.
pub fn valid_id(id: &str) -> bool {
    !id.is_empty() && id.len() <= 128 && id.chars().all(|c| c.is_ascii_alphanumeric() || "._:-".contains(c))
}

fn check_limits(c: &TenantConfig) -> Result<(), String> {
    if !valid_id(&c.id) {
        return Err(format!(
            "tenant id '{}' is not valid: use 1 to 128 letters, digits or . _ : -",
            c.id.chars().take(40).collect::<String>()
        ));
    }
    if c.weight <= 0.0 || !c.weight.is_finite() || c.weight > 1000.0 {
        return Err(format!("tenant '{}' needs a weight between 0 and 1000", c.id));
    }
    if c.max_concurrent == 0 {
        return Err(format!("tenant '{}' needs max_concurrent of at least 1", c.id));
    }
    if c.tokens_per_minute == Some(0) {
        return Err(format!("tenant '{}': tokens_per_minute of 0 would refuse every request", c.id));
    }
    Ok(())
}

/// Token bucket for tokens-per-minute limits. The balance may go negative after a
/// long request; new requests wait until it refills.
struct Bucket {
    rate_per_s: f64,
    burst: f64,
    level: f64,
    at: Instant,
}

impl Bucket {
    fn new(per_minute: u64) -> Bucket {
        let burst = per_minute as f64;
        Bucket { rate_per_s: per_minute as f64 / 60.0, burst, level: burst, at: Instant::now() }
    }
    fn refill(&mut self) {
        let now = Instant::now();
        self.level = (self.level + now.duration_since(self.at).as_secs_f64() * self.rate_per_s).min(self.burst);
        self.at = now;
    }
}

#[derive(Clone, Debug, Default, Serialize)]
pub struct UsageTotals {
    pub requests: u64,
    pub rejected: u64,
    pub prompt_tokens: u64,
    pub completion_tokens: u64,
    pub compute_seconds: f64,
    pub disk_read_bytes: u64,
    pub month: String,
    pub month_tokens: u64,
}

pub struct Tenant {
    id: String,
    cfg: RwLock<TenantConfig>,
    /// Created through the admin API or gateway mode (saved to the tenants file).
    pub dynamic: bool,
    /// Requests accepted and not finished (waiting or running).
    pub inflight: AtomicUsize,
    pub queued_tokens: AtomicU64,
    bucket: Mutex<Option<Bucket>>,
    totals: Mutex<UsageTotals>,
}

impl std::fmt::Debug for Tenant {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Tenant").field("id", &self.id).field("dynamic", &self.dynamic).finish()
    }
}

#[derive(Debug)]
pub enum Refusal {
    QueueFull,
    RateLimited { retry_after_s: u64 },
    QuotaExhausted,
}

impl std::fmt::Display for Refusal {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Refusal::QueueFull => write!(f, "too many requests in flight for this key; retry shortly"),
            Refusal::RateLimited { retry_after_s } => {
                write!(f, "tokens-per-minute limit reached; retry in about {retry_after_s}s")
            }
            Refusal::QuotaExhausted => write!(f, "monthly token quota used up"),
        }
    }
}

fn month_of(secs: u64) -> String {
    let days = (secs / 86400) as i64 + 719_468;
    let era = days.div_euclid(146_097);
    let doe = days - era * 146_097;
    let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let y = yoe + era * 400 + if m <= 2 { 1 } else { 0 };
    format!("{y:04}-{m:02}")
}

pub fn current_month() -> String {
    month_of(now_secs())
}

impl Tenant {
    pub fn new(cfg: TenantConfig, dynamic: bool) -> Tenant {
        let bucket = cfg.tokens_per_minute.map(Bucket::new);
        Tenant {
            id: cfg.id.clone(),
            cfg: RwLock::new(cfg),
            dynamic,
            inflight: AtomicUsize::new(0),
            queued_tokens: AtomicU64::new(0),
            bucket: Mutex::new(bucket),
            totals: Mutex::new(UsageTotals { month: current_month(), ..Default::default() }),
        }
    }

    pub fn id(&self) -> &str {
        &self.id
    }

    /// A copy of the current settings.
    pub fn config(&self) -> TenantConfig {
        self.cfg.read().unwrap().clone()
    }

    pub fn weight(&self) -> f64 {
        self.cfg.read().unwrap().weight
    }

    pub fn max_concurrent(&self) -> usize {
        self.cfg.read().unwrap().max_concurrent
    }

    pub fn max_tokens(&self) -> Option<usize> {
        self.cfg.read().unwrap().max_tokens
    }

    pub fn name(&self) -> Option<String> {
        self.cfg.read().unwrap().name.clone()
    }

    fn set_config(&self, new: TenantConfig) {
        let mut c = self.cfg.write().unwrap();
        if c.tokens_per_minute != new.tokens_per_minute {
            *self.bucket.lock().unwrap() = new.tokens_per_minute.map(Bucket::new);
        }
        *c = new;
    }

    /// Decide whether a request of `prompt_tokens` may be queued now.
    pub fn admit(&self, prompt_tokens: usize) -> Result<(), Refusal> {
        let (limit, quota) = {
            let c = self.cfg.read().unwrap();
            (c.max_concurrent + c.max_queue, c.monthly_tokens)
        };
        if self.inflight.load(Ordering::SeqCst) >= limit {
            self.totals.lock().unwrap().rejected += 1;
            return Err(Refusal::QueueFull);
        }
        {
            let mut t = self.totals.lock().unwrap();
            let month = current_month();
            if t.month != month {
                t.month = month;
                t.month_tokens = 0;
            }
            if let Some(q) = quota {
                if t.month_tokens >= q {
                    t.rejected += 1;
                    return Err(Refusal::QuotaExhausted);
                }
            }
        }
        if let Some(b) = self.bucket.lock().unwrap().as_mut() {
            b.refill();
            let need = (prompt_tokens as f64).min(b.burst);
            if b.level < need {
                let wait = ((need - b.level) / b.rate_per_s.max(1e-9)).ceil() as u64;
                self.totals.lock().unwrap().rejected += 1;
                return Err(Refusal::RateLimited { retry_after_s: wait.max(1) });
            }
        }
        self.inflight.fetch_add(1, Ordering::SeqCst);
        Ok(())
    }

    /// Record tokens as they are processed (drains the rate-limit bucket).
    pub fn charge_tokens(&self, n: u64) {
        if let Some(b) = self.bucket.lock().unwrap().as_mut() {
            b.refill();
            b.level -= n as f64;
        }
    }

    pub fn finish(&self, prompt: u64, completion: u64, compute_s: f64, io_bytes: u64) {
        self.inflight.fetch_sub(1, Ordering::SeqCst);
        let mut t = self.totals.lock().unwrap();
        let month = current_month();
        if t.month != month {
            t.month = month;
            t.month_tokens = 0;
        }
        t.requests += 1;
        t.prompt_tokens += prompt;
        t.completion_tokens += completion;
        t.compute_seconds += compute_s;
        t.disk_read_bytes += io_bytes;
        t.month_tokens += prompt + completion;
    }

    pub fn totals(&self) -> UsageTotals {
        self.totals.lock().unwrap().clone()
    }

    fn restore_month(&self, tokens: u64) {
        self.totals.lock().unwrap().month_tokens += tokens;
    }
}

/// One line of the usage ledger, written when a request ends. Billing can be computed from these.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct UsageRecord {
    pub ts: u64,
    pub tenant: String,
    pub request_id: String,
    pub model: String,
    pub prompt_tokens: u64,
    /// Prompt tokens taken from the prompt cache (included in `prompt_tokens`).
    #[serde(default)]
    pub cached_tokens: u64,
    pub completion_tokens: u64,
    pub finish_reason: String,
    pub queue_ms: u64,
    pub time_to_first_token_ms: u64,
    pub total_ms: u64,
    pub compute_ms: u64,
    pub disk_read_bytes: u64,
}

pub struct Ledger {
    file: Option<Mutex<std::fs::File>>,
}

impl Ledger {
    pub fn open(path: Option<&std::path::Path>) -> std::io::Result<Ledger> {
        let file = match path {
            Some(p) => Some(Mutex::new(std::fs::OpenOptions::new().create(true).append(true).open(p)?)),
            None => None,
        };
        Ok(Ledger { file })
    }

    pub fn write(&self, r: &UsageRecord) {
        if let Some(f) = &self.file {
            if let Ok(line) = serde_json::to_string(r) {
                let mut f = f.lock().unwrap();
                let _ = writeln!(f, "{line}");
                let _ = f.flush();
            }
        }
    }
}

/// Why a request could not be tied to a tenant.
#[derive(Debug, PartialEq)]
pub enum AuthError {
    /// No key, or a key nobody has.
    BadKey,
    /// A service key without the `X-Tubali-Tenant` header.
    NoTenant,
    /// A service key naming a tenant that does not exist (and no default_tenant is set).
    UnknownTenant(String),
    BadTenantId,
}

impl std::fmt::Display for AuthError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            AuthError::BadKey => write!(f, "missing or unknown API key"),
            AuthError::NoTenant => write!(f, "requests with a service key must name the tenant in X-Tubali-Tenant"),
            AuthError::UnknownTenant(id) => write!(f, "no tenant '{id}'"),
            AuthError::BadTenantId => write!(f, "X-Tubali-Tenant is not a valid tenant id"),
        }
    }
}

#[derive(Default)]
pub struct RegistryOptions {
    pub tenants: Vec<TenantConfig>,
    pub admin_key: Option<String>,
    /// Digests of keys a trusted backend uses; the tenant comes from X-Tubali-Tenant.
    pub service_keys: Vec<String>,
    /// Where tenants created through the admin API are kept.
    pub tenants_file: Option<PathBuf>,
    /// Limits for tenants a service key names before they exist.
    pub default_tenant: Option<TenantDefaults>,
}

struct Inner {
    /// In creation order.
    order: Vec<Arc<Tenant>>,
    by_id: HashMap<String, Arc<Tenant>>,
    by_key: HashMap<[u8; 32], Arc<Tenant>>,
}

impl Inner {
    fn insert(&mut self, t: Arc<Tenant>) -> Result<(), String> {
        let keys = t.config().keys;
        let mut digests = Vec::new();
        for k in &keys {
            let d = parse_key_spec(k)?;
            if self.by_key.get(&d).is_some_and(|o| o.id() != t.id()) {
                return Err(format!("a key of tenant '{}' is also used by another tenant", t.id()));
            }
            digests.push(d);
        }
        for d in digests {
            self.by_key.insert(d, t.clone());
        }
        if self.by_id.insert(t.id().to_string(), t.clone()).is_none() {
            self.order.push(t);
        }
        Ok(())
    }

    fn remove(&mut self, id: &str) -> Option<Arc<Tenant>> {
        let t = self.by_id.remove(id)?;
        self.order.retain(|x| x.id() != id);
        self.by_key.retain(|_, x| x.id() != id);
        Some(t)
    }
}

pub struct Registry {
    inner: RwLock<Inner>,
    admin: Option<[u8; 32]>,
    service: Vec<[u8; 32]>,
    tenants_file: Option<PathBuf>,
    default_tenant: Option<TenantDefaults>,
    save_lock: Mutex<()>,
    /// No keys of any kind: everyone is the single "default" tenant.
    pub open: bool,
}

impl Registry {
    pub fn new(o: RegistryOptions) -> Result<Registry, String> {
        let file_tenants = match &o.tenants_file {
            Some(p) if p.exists() => {
                let text = std::fs::read_to_string(p).map_err(|e| format!("cannot read {}: {e}", p.display()))?;
                if text.trim().is_empty() {
                    vec![]
                } else {
                    serde_json::from_str::<Vec<TenantConfig>>(&text).map_err(|e| format!("{}: {e}", p.display()))?
                }
            }
            _ => vec![],
        };
        let open =
            o.tenants.is_empty() && file_tenants.is_empty() && o.service_keys.is_empty() && o.tenants_file.is_none();
        let mut inner = Inner { order: vec![], by_id: HashMap::new(), by_key: HashMap::new() };
        if open {
            let mut c = TenantDefaults::default().to_config("default");
            c.max_concurrent = 64;
            c.max_queue = 256;
            inner.insert(Arc::new(Tenant::new(c, false)))?;
        }
        for (list, dynamic) in [(o.tenants, false), (file_tenants, true)] {
            for c in list {
                check_limits(&c)?;
                if inner.by_id.contains_key(&c.id) {
                    return Err(format!("tenant id '{}' appears twice", c.id));
                }
                inner.insert(Arc::new(Tenant::new(c, dynamic)))?;
            }
        }
        let admin = match &o.admin_key {
            Some(k) => Some(parse_key_spec(k)?),
            None => None,
        };
        let service = o.service_keys.iter().map(|k| parse_key_spec(k)).collect::<Result<Vec<_>, _>>()?;
        if let Some(d) = &o.default_tenant {
            check_limits(&d.to_config("default"))?;
        }
        Ok(Registry {
            inner: RwLock::new(inner),
            admin,
            service,
            tenants_file: o.tenants_file,
            default_tenant: o.default_tenant,
            save_lock: Mutex::new(()),
            open,
        })
    }

    /// Tie a request to a tenant: by its own key, or by a service key plus the tenant header.
    pub fn authenticate(&self, bearer: Option<&str>, tenant_header: Option<&str>) -> Result<Arc<Tenant>, AuthError> {
        if self.open {
            return Ok(self.inner.read().unwrap().order[0].clone());
        }
        let key = bearer.ok_or(AuthError::BadKey)?;
        let digest = hash_key(key);
        if let Some(t) = self.inner.read().unwrap().by_key.get(&digest) {
            return Ok(t.clone());
        }
        use subtle::ConstantTimeEq;
        if !self.service.iter().any(|s| bool::from(s.ct_eq(&digest))) {
            return Err(AuthError::BadKey);
        }
        let id = tenant_header.map(str::trim).filter(|s| !s.is_empty()).ok_or(AuthError::NoTenant)?;
        if !valid_id(id) {
            return Err(AuthError::BadTenantId);
        }
        if let Some(t) = self.get(id) {
            return Ok(t);
        }
        let Some(defaults) = &self.default_tenant else { return Err(AuthError::UnknownTenant(id.to_string())) };
        let t = {
            let mut inner = self.inner.write().unwrap();
            if let Some(t) = inner.by_id.get(id) {
                return Ok(t.clone()); // created by another request meanwhile
            }
            let t = Arc::new(Tenant::new(defaults.to_config(id), true));
            inner.insert(t.clone()).map_err(|_| AuthError::BadTenantId)?;
            t
        };
        if let Err(e) = self.save() {
            eprintln!("warning: could not save tenants: {e}");
        }
        Ok(t)
    }

    pub fn is_admin(&self, bearer: Option<&str>) -> bool {
        use subtle::ConstantTimeEq;
        match (self.admin, bearer) {
            (Some(a), Some(k)) => bool::from(a.ct_eq(&hash_key(k))),
            _ => false,
        }
    }

    pub fn has_admin(&self) -> bool {
        self.admin.is_some()
    }

    pub fn get(&self, id: &str) -> Option<Arc<Tenant>> {
        self.inner.read().unwrap().by_id.get(id).cloned()
    }

    /// Every tenant, in creation order.
    pub fn list(&self) -> Vec<Arc<Tenant>> {
        self.inner.read().unwrap().order.clone()
    }

    pub fn len(&self) -> usize {
        self.inner.read().unwrap().order.len()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Create a tenant or change one. Returns the tenant and whether it was created.
    pub fn upsert(&self, id: &str, u: &TenantUpdate) -> Result<(Arc<Tenant>, bool), String> {
        if self.open {
            return Err("this server has no tenants (open mode); add tenants_file or [[tenant]] to the config".into());
        }
        let created;
        let t = {
            let mut inner = self.inner.write().unwrap();
            match inner.by_id.get(id).cloned() {
                Some(t) => {
                    if !t.dynamic {
                        return Err(format!("tenant '{id}' comes from the config file; change it there"));
                    }
                    let mut c = t.config();
                    u.apply(&mut c);
                    check_limits(&c)?;
                    t.set_config(c);
                    created = false;
                    t
                }
                None => {
                    let mut c = self.default_tenant.clone().unwrap_or_default().to_config(id);
                    u.apply(&mut c);
                    check_limits(&c)?;
                    let t = Arc::new(Tenant::new(c, true));
                    inner.insert(t.clone())?;
                    created = true;
                    t
                }
            }
        };
        self.save()?;
        Ok((t, created))
    }

    pub fn remove(&self, id: &str) -> Result<Arc<Tenant>, String> {
        let t = {
            let mut inner = self.inner.write().unwrap();
            match inner.by_id.get(id) {
                None => return Err(format!("no tenant '{id}'")),
                Some(t) if !t.dynamic => {
                    return Err(format!("tenant '{id}' comes from the config file; remove it there"))
                }
                Some(_) => inner.remove(id).unwrap(),
            }
        };
        self.save()?;
        Ok(t)
    }

    /// Make a key for a tenant. Returns the key (shown once) and its digest.
    pub fn add_key(&self, id: &str) -> Result<(String, String), String> {
        let (key, digest) = new_key();
        {
            let mut inner = self.inner.write().unwrap();
            let t = inner.by_id.get(id).cloned().ok_or_else(|| format!("no tenant '{id}'"))?;
            if !t.dynamic {
                return Err(format!("tenant '{id}' comes from the config file; add keys there"));
            }
            let mut c = t.config();
            c.keys.push(digest.clone());
            t.set_config(c);
            inner.by_key.insert(hash_key(&key), t);
        }
        self.save()?;
        Ok((key, digest))
    }

    /// Adds a key that was made elsewhere, by its digest: the console uses this to give the same
    /// key to both servers of a failover pair. The plain key is never sent.
    pub fn add_digest(&self, id: &str, digest: &str) -> Result<String, String> {
        let d = parse_digest(digest)?;
        let spec = format!("sha256:{}", hex(&d));
        {
            let mut inner = self.inner.write().unwrap();
            let t = inner.by_id.get(id).cloned().ok_or_else(|| format!("no tenant '{id}'"))?;
            if !t.dynamic {
                return Err(format!("tenant '{id}' comes from the config file; add keys there"));
            }
            if let Some(owner) = inner.by_key.get(&d) {
                if owner.id() == id {
                    return Ok(spec);
                }
                return Err("that key belongs to another tenant".into());
            }
            let mut c = t.config();
            c.keys.push(spec.clone());
            t.set_config(c);
            inner.by_key.insert(d, t);
        }
        self.save()?;
        Ok(spec)
    }

    pub fn revoke_key(&self, id: &str, digest: &str) -> Result<(), String> {
        let d = parse_digest(digest)?;
        {
            let mut inner = self.inner.write().unwrap();
            let t = inner.by_id.get(id).cloned().ok_or_else(|| format!("no tenant '{id}'"))?;
            if !t.dynamic {
                return Err(format!("tenant '{id}' comes from the config file; remove keys there"));
            }
            let mut c = t.config();
            let before = c.keys.len();
            c.keys.retain(|k| parse_key_spec(k).map(|x| x != d).unwrap_or(true));
            if c.keys.len() == before {
                return Err(format!("tenant '{id}' has no key with that digest"));
            }
            t.set_config(c);
            inner.by_key.remove(&d);
        }
        self.save()
    }

    /// Write the tenants created at run time to the tenants file (atomically).
    fn save(&self) -> Result<(), String> {
        let Some(path) = &self.tenants_file else { return Ok(()) };
        let _g = self.save_lock.lock().unwrap();
        let list: Vec<TenantConfig> =
            self.inner.read().unwrap().order.iter().filter(|t| t.dynamic).map(|t| t.config()).collect();
        let text = serde_json::to_string_pretty(&list).map_err(|e| e.to_string())?;
        write_atomic(path, text.as_bytes()).map_err(|e| format!("cannot save {}: {e}", path.display()))
    }

    /// Re-apply this month's usage from an existing ledger, so quotas survive restarts.
    pub fn load_ledger(&self, path: &Path) {
        let Ok(f) = std::fs::File::open(path) else { return };
        let month = current_month();
        for line in std::io::BufReader::new(f).lines().map_while(Result::ok) {
            let Ok(r) = serde_json::from_str::<UsageRecord>(&line) else { continue };
            if month_of(r.ts) == month {
                if let Some(t) = self.get(&r.tenant) {
                    t.restore_month(r.prompt_tokens + r.completion_tokens);
                }
            }
        }
    }
}

fn write_atomic(path: &Path, data: &[u8]) -> std::io::Result<()> {
    let tmp = path.with_extension("tmp");
    {
        let mut f = std::fs::File::create(&tmp)?;
        f.write_all(data)?;
        f.sync_all()?;
    }
    std::fs::rename(&tmp, path)
}

pub fn now_secs() -> u64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cfg(id: &str, key: &str) -> TenantConfig {
        TenantConfig {
            id: id.into(),
            name: None,
            keys: vec![format!("sha256:{}", hex(&hash_key(key)))],
            weight: 1.0,
            max_concurrent: 1,
            max_queue: 1,
            tokens_per_minute: Some(600),
            monthly_tokens: Some(1000),
            max_tokens: None,
        }
    }

    fn reg(tenants: Vec<TenantConfig>) -> Registry {
        Registry::new(RegistryOptions { tenants, admin_key: Some("admin".into()), ..Default::default() }).unwrap()
    }

    #[test]
    fn keys_limits_and_quota() {
        let reg = reg(vec![cfg("a", "ka"), cfg("b", "kb")]);
        assert_eq!(reg.authenticate(Some("ka"), None).unwrap().id(), "a");
        assert_eq!(reg.authenticate(Some("nope"), None).unwrap_err(), AuthError::BadKey);
        assert_eq!(reg.authenticate(None, None).unwrap_err(), AuthError::BadKey);
        assert!(reg.is_admin(Some("admin")) && !reg.is_admin(Some("ka")));
        let a = reg.get("a").unwrap();
        a.admit(10).unwrap();
        a.admit(10).unwrap();
        assert!(matches!(a.admit(10), Err(Refusal::QueueFull)));
        a.finish(10, 0, 0.0, 0);
        a.charge_tokens(700);
        assert!(matches!(a.admit(10), Err(Refusal::RateLimited { .. })));
        let b = reg.get("b").unwrap();
        b.admit(1).unwrap();
        b.finish(600, 400, 1.0, 0);
        assert!(matches!(b.admit(1), Err(Refusal::QuotaExhausted)));
    }

    #[test]
    fn generated_keys_verify() {
        let (key, digest) = new_key();
        let mut c = cfg("x", "unused");
        c.keys = vec![digest];
        let reg = reg(vec![c]);
        assert_eq!(reg.authenticate(Some(&key), None).unwrap().id(), "x");
    }

    #[test]
    fn runtime_tenants_persist_and_reload() {
        let dir = std::env::temp_dir().join(format!("tubali-test-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let file = dir.join("tenants.json");
        let _ = std::fs::remove_file(&file);
        let opts = || RegistryOptions {
            tenants: vec![cfg("fixed", "kf")],
            tenants_file: Some(file.clone()),
            ..Default::default()
        };
        let reg = Registry::new(opts()).unwrap();
        let u: TenantUpdate = serde_json::from_str(r#"{"weight":2,"tokens_per_minute":6000,"name":"Shop"}"#).unwrap();
        let (t, created) = reg.upsert("proj_1", &u).unwrap();
        assert!(created && t.weight() == 2.0);
        let (key, digest) = reg.add_key("proj_1").unwrap();
        assert_eq!(reg.authenticate(Some(&key), None).unwrap().id(), "proj_1");
        // null removes a limit, absent fields stay
        let u: TenantUpdate = serde_json::from_str(r#"{"tokens_per_minute":null,"max_concurrent":8}"#).unwrap();
        let (t, created) = reg.upsert("proj_1", &u).unwrap();
        assert!(!created);
        let c = t.config();
        assert_eq!((c.tokens_per_minute, c.max_concurrent, c.weight), (None, 8, 2.0));
        assert!(reg.upsert("fixed", &TenantUpdate::default()).is_err());
        assert!(reg.upsert("bad id!", &TenantUpdate::default()).is_err());
        // a new registry reads the file back
        let again = Registry::new(opts()).unwrap();
        let t = again.get("proj_1").unwrap();
        assert_eq!(t.name().as_deref(), Some("Shop"));
        assert_eq!(again.authenticate(Some(&key), None).unwrap().id(), "proj_1");
        again.revoke_key("proj_1", &digest).unwrap();
        assert_eq!(again.authenticate(Some(&key), None).unwrap_err(), AuthError::BadKey);
        again.remove("proj_1").unwrap();
        assert!(again.get("proj_1").is_none());
        assert!(again.remove("fixed").is_err());
        let third = Registry::new(opts()).unwrap();
        assert!(third.get("proj_1").is_none() && third.get("fixed").is_some());
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn gateway_mode() {
        let (service, digest) = new_key();
        let opts = |default_tenant| RegistryOptions {
            service_keys: vec![digest.clone()],
            default_tenant,
            ..Default::default()
        };
        let strict = Registry::new(opts(None)).unwrap();
        assert!(!strict.open);
        assert_eq!(strict.authenticate(Some(&service), None).unwrap_err(), AuthError::NoTenant);
        assert_eq!(strict.authenticate(Some(&service), Some("p1")).unwrap_err(), AuthError::UnknownTenant("p1".into()));
        assert_eq!(strict.authenticate(Some(&service), Some("a b")).unwrap_err(), AuthError::BadTenantId);
        strict.upsert("p1", &TenantUpdate::default()).unwrap();
        assert_eq!(strict.authenticate(Some(&service), Some("p1")).unwrap().id(), "p1");
        let defaults = TenantDefaults { max_concurrent: 2, tokens_per_minute: Some(9000), ..Default::default() };
        let auto = Registry::new(opts(Some(defaults))).unwrap();
        let t = auto.authenticate(Some(&service), Some("proj_42")).unwrap();
        assert_eq!((t.id(), t.max_concurrent()), ("proj_42", 2));
        assert_eq!(auto.len(), 1);
        assert!(Arc::ptr_eq(&t, &auto.authenticate(Some(&service), Some("proj_42")).unwrap()));
        assert_eq!(auto.authenticate(Some("other"), Some("proj_42")).unwrap_err(), AuthError::BadKey);
    }
}
