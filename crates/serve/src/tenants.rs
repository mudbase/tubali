//! Customers (tenants): API keys, limits, rate limiting and usage metering.
//!
//! Keys are never stored in clear: the config holds SHA-256 digests (`sha256:<hex>`),
//! and an incoming key is hashed and looked up by digest.

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::HashMap;
use std::io::{BufRead, Write};
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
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

#[derive(Clone, Debug, Deserialize, Serialize)]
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

pub fn hash_key(key: &str) -> [u8; 32] {
    let d = Sha256::digest(key.as_bytes());
    let mut out = [0u8; 32];
    out.copy_from_slice(&d);
    out
}

pub fn hex(b: &[u8]) -> String {
    b.iter().map(|x| format!("{x:02x}")).collect()
}

fn parse_key_spec(spec: &str) -> Result<[u8; 32], String> {
    if let Some(h) = spec.strip_prefix("sha256:") {
        if h.len() != 64 {
            return Err("a sha256: key digest must be 64 hex characters".into());
        }
        let mut out = [0u8; 32];
        for i in 0..32 {
            out[i] = u8::from_str_radix(&h[i * 2..i * 2 + 2], 16).map_err(|_| "bad hex in key digest".to_string())?;
        }
        Ok(out)
    } else {
        eprintln!(
            "warning: a tenant key is stored in clear in the config; use `tubali keygen` and store its sha256: digest"
        );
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
    pub cfg: TenantConfig,
    /// Requests accepted and not finished (waiting or running).
    pub inflight: AtomicUsize,
    pub queued_tokens: AtomicU64,
    bucket: Option<Mutex<Bucket>>,
    totals: Mutex<UsageTotals>,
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

pub fn current_month() -> String {
    let secs = SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0);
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

impl Tenant {
    pub fn new(cfg: TenantConfig) -> Tenant {
        let bucket = cfg.tokens_per_minute.map(|r| Mutex::new(Bucket::new(r)));
        Tenant {
            cfg,
            inflight: AtomicUsize::new(0),
            queued_tokens: AtomicU64::new(0),
            bucket,
            totals: Mutex::new(UsageTotals { month: current_month(), ..Default::default() }),
        }
    }

    pub fn id(&self) -> &str {
        &self.cfg.id
    }

    /// Decide whether a request of `prompt_tokens` may be queued now.
    pub fn admit(&self, prompt_tokens: usize) -> Result<(), Refusal> {
        let limit = self.cfg.max_concurrent + self.cfg.max_queue;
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
            if let Some(q) = self.cfg.monthly_tokens {
                if t.month_tokens >= q {
                    t.rejected += 1;
                    return Err(Refusal::QuotaExhausted);
                }
            }
        }
        if let Some(b) = &self.bucket {
            let mut b = b.lock().unwrap();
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
        if let Some(b) = &self.bucket {
            let mut b = b.lock().unwrap();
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

pub struct Registry {
    pub tenants: Vec<Arc<Tenant>>,
    by_key: HashMap<[u8; 32], usize>,
    admin: Option<[u8; 32]>,
    /// No keys configured: everyone is the single "default" tenant.
    pub open: bool,
}

impl Registry {
    pub fn new(configs: Vec<TenantConfig>, admin_key: Option<&str>) -> Result<Registry, String> {
        let open = configs.is_empty();
        let configs = if open {
            vec![TenantConfig {
                id: "default".into(),
                name: None,
                keys: vec![],
                weight: 1.0,
                max_concurrent: 64,
                max_queue: 256,
                tokens_per_minute: None,
                monthly_tokens: None,
                max_tokens: None,
            }]
        } else {
            configs
        };
        let mut by_key = HashMap::new();
        let mut tenants = Vec::new();
        let mut ids = std::collections::HashSet::new();
        for (i, c) in configs.into_iter().enumerate() {
            if !ids.insert(c.id.clone()) {
                return Err(format!("tenant id '{}' appears twice", c.id));
            }
            if c.weight <= 0.0 || !c.weight.is_finite() {
                return Err(format!("tenant '{}' needs a positive weight", c.id));
            }
            for k in &c.keys {
                if by_key.insert(parse_key_spec(k)?, i).is_some() {
                    return Err(format!("a key of tenant '{}' is also used by another tenant", c.id));
                }
            }
            tenants.push(Arc::new(Tenant::new(c)));
        }
        let admin = match admin_key {
            Some(k) => Some(parse_key_spec(k)?),
            None => None,
        };
        Ok(Registry { tenants, by_key, admin, open })
    }

    pub fn authenticate(&self, bearer: Option<&str>) -> Option<Arc<Tenant>> {
        if self.open {
            return Some(self.tenants[0].clone());
        }
        let key = bearer?;
        self.by_key.get(&hash_key(key)).map(|&i| self.tenants[i].clone())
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
        self.tenants.iter().find(|t| t.id() == id).cloned()
    }

    /// Re-apply this month's usage from an existing ledger, so quotas survive restarts.
    pub fn load_ledger(&self, path: &std::path::Path) {
        let Ok(f) = std::fs::File::open(path) else { return };
        let month = current_month();
        for line in std::io::BufReader::new(f).lines().map_while(Result::ok) {
            let Ok(r) = serde_json::from_str::<UsageRecord>(&line) else { continue };
            let secs = r.ts;
            let m = {
                let days = (secs / 86400) as i64 + 719_468;
                let era = days.div_euclid(146_097);
                let doe = days - era * 146_097;
                let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146_096) / 365;
                let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
                let mp = (5 * doy + 2) / 153;
                let mo = if mp < 10 { mp + 3 } else { mp - 9 };
                let y = yoe + era * 400 + if mo <= 2 { 1 } else { 0 };
                format!("{y:04}-{mo:02}")
            };
            if m == month {
                if let Some(t) = self.get(&r.tenant) {
                    t.restore_month(r.prompt_tokens + r.completion_tokens);
                }
            }
        }
    }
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

    #[test]
    fn keys_limits_and_quota() {
        let reg = Registry::new(vec![cfg("a", "ka"), cfg("b", "kb")], Some("admin")).unwrap();
        assert_eq!(reg.authenticate(Some("ka")).unwrap().id(), "a");
        assert!(reg.authenticate(Some("nope")).is_none());
        assert!(reg.authenticate(None).is_none());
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
        let reg = Registry::new(vec![c], None).unwrap();
        assert_eq!(reg.authenticate(Some(&key)).unwrap().id(), "x");
    }
}
