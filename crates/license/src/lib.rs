//! Licence files for Tubali's paid editions.
//!
//! A licence is a small text file signed with Ed25519 by the licence shop (mudbase/tubali-web). It is
//! checked on the server itself: no call home is needed to read it. The format (version 1) is the
//! shop's `docs/LICENCE_FORMAT.md`, mirrored in this repo's docs/licence.md:
//!
//! ```text
//! # Tubali licence. Do not edit: any change breaks the signature.
//! -----BEGIN TUBALI LICENSE-----
//! <standard base64 of the payload JSON, wrapped at 64 columns>
//! -----END TUBALI LICENSE-----
//! -----BEGIN TUBALI SIGNATURE-----
//! <standard base64 of the 64-byte Ed25519 signature over the payload bytes>
//! -----END TUBALI SIGNATURE-----
//! ```
//!
//! Lines starting with `#` are for people and never read. An expired or missing licence never stops
//! the engine: only the paid features switch off, after `grace_days` past the paid period.

use base64::engine::general_purpose::{STANDARD as B64, URL_SAFE_NO_PAD as B64URL};
use base64::Engine;
use ed25519_dalek::{Signature, Signer, SigningKey, VerifyingKey};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

pub const BEGIN_PAYLOAD: &str = "-----BEGIN TUBALI LICENSE-----";
pub const END_PAYLOAD: &str = "-----END TUBALI LICENSE-----";
pub const BEGIN_SIG: &str = "-----BEGIN TUBALI SIGNATURE-----";
pub const END_SIG: &str = "-----END TUBALI SIGNATURE-----";

/// Public keys whose signatures this build accepts: (key id, the 32 key bytes). The shop's
/// `npm run keys:generate` prints each one as a Rust constant to paste here; the matching private
/// key lives only in the shop's server secrets. A key id is never reused, and the public test key
/// (`kid` "test") never goes in this list.
pub const KEY_K2027A: (&str, [u8; 32]) = ("k2027a", [0x0c, 0xbe, 0x92, 0xde, 0xf6, 0xf9, 0x93, 0xb0, 0xe7, 0x63, 0xd3, 0x4a, 0x0c, 0x90, 0xd6, 0x66, 0x7e, 0xf2, 0x43, 0xf2, 0xf0, 0x24, 0xd5, 0xe4, 0x12, 0x63, 0x01, 0x14, 0x55, 0x48, 0x65, 0x00]);

pub const KEYS: &[(&str, [u8; 32])] = &[KEY_K2027A];

/// Editions a licence can name.
pub const EDITIONS: &[&str] = &["pilot", "pro", "business", "enterprise"];

const DAY: i64 = 86_400;

/// What the licence says. Field names and order are part of the file format.
#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
pub struct Payload {
    /// Format version, 1.
    pub v: u32,
    /// Licence id: `lic_` and 24 hex characters.
    pub id: String,
    /// Id of the key that signed it.
    pub kid: String,
    /// Organization the licence is for.
    pub org: String,
    /// `pilot`, `pro`, `business` or `enterprise`.
    pub edition: String,
    /// Servers allowed to run it; 0 means every server of the organization.
    pub servers: u32,
    /// Features the edition switches on, such as `console`. Unknown names are ignored.
    #[serde(default)]
    pub features: Vec<String>,
    /// ISO 8601 UTC timestamps (a plain `YYYY-MM-DD` is read as midnight UTC).
    pub issued: String,
    pub starts: String,
    pub expires: String,
    /// Days after `expires` before the paid features switch off (pilots: 0).
    #[serde(default)]
    pub grace_days: u32,
    /// True for sites with no internet: the server never calls the licence API.
    #[serde(default)]
    pub offline: bool,
    /// Last release date this licence covers (a plain `YYYY-MM-DD` or ISO 8601), for licences that do not expire
    /// but pay yearly for support and updates. A build released after this date switches the paid features off;
    /// builds released on or before it keep working for good. Absent means every release is covered.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub updates_until: Option<String>,
}

/// Release date of this build (`YYYY-MM-DD`), set by the release script through `TUBALI_RELEASE_DATE`.
/// Development builds have none, and are always covered.
const RELEASE_DATE: Option<&str> = option_env!("TUBALI_RELEASE_DATE");

/// Where a valid licence stands at a given moment. Day counts round down.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum State {
    /// Signed and valid, but `starts` is still ahead.
    NotYet { days_until: i64 },
    /// Within the paid period.
    Active { days_left: i64 },
    /// Past `expires` but inside the grace period.
    Grace { days_left: i64 },
    /// Past the grace period: paid features are off.
    Expired { days_ago: i64 },
}

#[derive(Clone, Debug, PartialEq)]
pub struct Licence {
    pub payload: Payload,
    pub state: State,
}

impl Licence {
    /// True while paid features should be on (active or in grace). Online licences also need a
    /// valid activation token (see [`verify_activation`]).
    pub fn in_force(&self) -> bool {
        matches!(self.state, State::Active { .. } | State::Grace { .. }) && self.covers_release(RELEASE_DATE)
    }

    /// True if a build released on `release` (`YYYY-MM-DD`) is inside this licence's support and updates period.
    /// No `updates_until` means every release is covered; so is a build with no release date.
    pub fn covers_release(&self, release: Option<&str>) -> bool {
        let (Some(until), Some(release)) = (self.payload.updates_until.as_deref(), release) else { return true };
        match (parse_time(until), parse_time(release)) {
            (Some(until), Some(release)) => release <= until + DAY - 1,
            _ => true,
        }
    }

    /// True if the licence is in force and lists `feature`.
    pub fn allows(&self, feature: &str) -> bool {
        self.in_force() && self.payload.features.iter().any(|f| f == feature)
    }

    /// One line for logs and `tubali license status`.
    pub fn summary(&self) -> String {
        let p = &self.payload;
        let servers = if p.servers == 0 { "every server".to_string() } else { format!("{} server{}", p.servers, if p.servers == 1 { "" } else { "s" }) };
        let exp = p.expires.get(..10).unwrap_or(&p.expires);
        let state = match self.state {
            State::NotYet { days_until } => format!("starts {} (in {days_until} days)", p.starts.get(..10).unwrap_or(&p.starts)),
            State::Active { days_left } => format!("valid until {exp} ({days_left} days left)"),
            State::Grace { days_left } => format!("expired {exp}, paid features stay on for {days_left} more days"),
            State::Expired { days_ago } => format!("expired {days_ago} days ago; paid features are off, the engine keeps serving"),
        };
        let updates = match p.updates_until.as_deref() {
            Some(u) => format!(", updates until {}", u.get(..10).unwrap_or(u)),
            None => String::new(),
        };
        format!("{} licence {} for {}, {servers}: {state}{updates}", p.edition, p.id, p.org)
    }
}

#[derive(Debug, PartialEq, Eq)]
pub enum Error {
    /// Missing markers, bad base64, or a signature that is not 64 bytes.
    Format(String),
    /// The signing key id is not one this build knows.
    UnknownKey(String),
    /// The signature does not match: the file was changed or not made by Mudbase.
    BadSignature,
    /// Signed, but the payload is not a licence this version understands.
    Payload(String),
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Error::Format(m) => write!(f, "not a Tubali licence file: {m}"),
            Error::UnknownKey(k) => write!(f, "licence signed with key '{k}', which this build does not know (update tubali)"),
            Error::BadSignature => write!(f, "licence signature does not match: the file was changed or was not issued by Mudbase"),
            Error::Payload(m) => write!(f, "licence contents not understood: {m}"),
        }
    }
}

impl std::error::Error for Error {}

fn between(lines: &[&str], begin: &str, end: &str) -> Result<String, Error> {
    let i = lines.iter().position(|l| *l == begin);
    let j = lines.iter().position(|l| *l == end);
    match (i, j) {
        (Some(i), Some(j)) if j > i => Ok(lines[i + 1..j].concat()),
        _ => Err(Error::Format(format!("missing {begin}"))),
    }
}

/// Splits a licence file into the payload bytes and the signature, without checking anything.
fn split(text: &str) -> Result<(Vec<u8>, Signature), Error> {
    let lines: Vec<&str> = text.lines().map(|l| l.trim()).filter(|l| !l.is_empty() && !l.starts_with('#')).collect();
    let payload = B64.decode(between(&lines, BEGIN_PAYLOAD, END_PAYLOAD)?).map_err(|e| Error::Format(format!("payload: {e}")))?;
    let sig = B64.decode(between(&lines, BEGIN_SIG, END_SIG)?).map_err(|e| Error::Format(format!("signature: {e}")))?;
    let sig: [u8; 64] = sig.try_into().map_err(|_| Error::Format("signature must be 64 bytes".into()))?;
    Ok((payload, Signature::from_bytes(&sig)))
}

fn key_for(keys: &[(&str, &str)], kid: &str) -> Option<VerifyingKey> {
    let (_, b64) = keys.iter().find(|(k, _)| *k == kid)?;
    let bytes: [u8; 32] = B64.decode(b64.trim()).ok()?.try_into().ok()?;
    VerifyingKey::from_bytes(&bytes).ok()
}

#[derive(Deserialize)]
struct Kid {
    kid: String,
}

/// Checks a licence file against the keys built into this binary, at the current time.
pub fn verify(text: &str) -> Result<Licence, Error> {
    verify_with(text, &built_in_keys().iter().map(|(k, v)| (*k, v.as_str())).collect::<Vec<_>>(), now())
}

/// The built-in keys as (key id, standard base64), the form `verify_with` takes.
pub fn built_in_keys() -> Vec<(&'static str, String)> {
    KEYS.iter().map(|(k, b)| (*k, B64.encode(b))).collect()
}

/// Checks a licence file against `keys` at `now` (seconds since 1970, UTC).
pub fn verify_with(text: &str, keys: &[(&str, &str)], now: i64) -> Result<Licence, Error> {
    let (bytes, sig) = split(text)?;
    // The key id is read before the signature is checked only to pick the key; nothing else in
    // the payload is trusted until the signature holds.
    let kid = serde_json::from_slice::<Kid>(&bytes).map_err(|e| Error::Payload(e.to_string()))?.kid;
    let key = key_for(keys, &kid).ok_or(Error::UnknownKey(kid))?;
    key.verify_strict(&bytes, &sig).map_err(|_| Error::BadSignature)?;
    let payload: Payload = serde_json::from_slice(&bytes).map_err(|e| Error::Payload(e.to_string()))?;
    if payload.v != 1 {
        return Err(Error::Payload(format!("format version {} (this build reads 1)", payload.v)));
    }
    if !EDITIONS.contains(&payload.edition.as_str()) {
        return Err(Error::Payload(format!("unknown edition '{}'", payload.edition)));
    }
    let time = |s: &str| parse_time(s).ok_or_else(|| Error::Payload(format!("bad timestamp '{s}'")));
    let starts = time(&payload.starts)?;
    let expires = time(&payload.expires)?;
    time(&payload.issued)?;
    let grace_end = expires + payload.grace_days as i64 * DAY;
    let state = if now < starts {
        State::NotYet { days_until: (starts - now) / DAY }
    } else if now <= expires {
        State::Active { days_left: (expires - now) / DAY }
    } else if now <= grace_end {
        State::Grace { days_left: (grace_end - now) / DAY }
    } else {
        State::Expired { days_ago: (now - grace_end) / DAY }
    };
    Ok(Licence { payload, state })
}

/// Signs `payload` with a 32-byte Ed25519 secret key and returns the file text, as the shop does.
/// For tests and tools; the shop is the only place production files are signed.
pub fn sign(payload: &Payload, secret: &[u8; 32]) -> String {
    let bytes = serde_json::to_vec(payload).expect("payload serializes");
    let sig = SigningKey::from_bytes(secret).sign(&bytes);
    format_file(payload, &bytes, &sig.to_bytes())
}

fn wrap(b64: &str) -> String {
    b64.as_bytes().chunks(64).map(|c| std::str::from_utf8(c).unwrap()).collect::<Vec<_>>().join("\n")
}

/// Builds the file text from payload bytes and a signature.
pub fn format_file(p: &Payload, bytes: &[u8], sig: &[u8; 64]) -> String {
    let servers = if p.servers == 0 { "every server".to_string() } else { format!("{} server{}", p.servers, if p.servers == 1 { "" } else { "s" }) };
    format!(
        "# Tubali licence. Do not edit: any change breaks the signature.\n# Organization: {}\n# Edition: {}, {servers}, expires {}{}\n# Install: tubali license install tubali.lic\n{BEGIN_PAYLOAD}\n{}\n{END_PAYLOAD}\n{BEGIN_SIG}\n{}\n{END_SIG}\n",
        p.org.replace(['\r', '\n'], " "),
        p.edition,
        p.expires.get(..10).unwrap_or(&p.expires),
        if p.offline { ", offline" } else { "" },
        wrap(&B64.encode(bytes)),
        wrap(&B64.encode(sig)),
    )
}

/// The claims of an activation token from the licence API (`/v1/activate`, `/v1/check`).
#[derive(Deserialize, Clone, Debug, PartialEq)]
pub struct Activation {
    pub v: u32,
    pub kid: String,
    #[serde(rename = "type")]
    pub kind: String,
    pub licence: String,
    pub machine: String,
    pub activation: String,
    pub issued: String,
    pub valid_until: String,
}

/// Checks an activation token (`base64url(claims).base64url(signature)`) for this licence and
/// machine at `now`. Paid features of an online licence stay on until `valid_until`, so a server
/// keeps working through an outage of the licence API.
pub fn verify_activation(token: &str, keys: &[(&str, &str)], licence_id: &str, machine: &str, now: i64) -> Result<Activation, Error> {
    let (p, s) = token.trim().split_once('.').ok_or_else(|| Error::Format("activation token".into()))?;
    let bytes = B64URL.decode(p).map_err(|e| Error::Format(format!("activation: {e}")))?;
    let sig: [u8; 64] = B64URL.decode(s).ok().and_then(|v| v.try_into().ok()).ok_or_else(|| Error::Format("activation signature".into()))?;
    let kid = serde_json::from_slice::<Kid>(&bytes).map_err(|e| Error::Payload(e.to_string()))?.kid;
    let key = key_for(keys, &kid).ok_or(Error::UnknownKey(kid))?;
    key.verify_strict(&bytes, &Signature::from_bytes(&sig)).map_err(|_| Error::BadSignature)?;
    let a: Activation = serde_json::from_slice(&bytes).map_err(|e| Error::Payload(e.to_string()))?;
    if a.v != 1 || a.kind != "activation" || a.licence != licence_id || a.machine != machine {
        return Err(Error::Payload("activation is for another licence or machine".into()));
    }
    match parse_time(&a.valid_until) {
        Some(t) if t >= now => Ok(a),
        Some(_) => Err(Error::Payload("activation has run out; the server must check in with the licence API".into())),
        None => Err(Error::Payload(format!("bad timestamp '{}'", a.valid_until))),
    }
}

/// A new signing key pair: (secret, public), both standard base64 of 32 bytes.
pub fn keypair() -> (String, String) {
    let key = SigningKey::generate(&mut rand_core::OsRng);
    (B64.encode(key.to_bytes()), B64.encode(key.verifying_key().to_bytes()))
}

/// The id this server sends to the licence API: 64 hex characters, the SHA-256 of the machine's
/// id. The raw id never leaves the server.
pub fn machine_id() -> String {
    let local = ["/etc/machine-id", "/var/lib/dbus/machine-id"]
        .iter()
        .find_map(|p| std::fs::read_to_string(p).ok().map(|s| s.trim().to_string()).filter(|s| !s.is_empty()))
        .or_else(|| std::fs::read_to_string("/etc/hostname").ok().map(|s| s.trim().to_string()))
        .unwrap_or_default();
    Sha256::digest(local.as_bytes()).iter().map(|b| format!("{b:02x}")).collect()
}

/// Now, in seconds since 1970 (UTC).
pub fn now() -> i64 {
    std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_secs() as i64).unwrap_or(0)
}

/// Days since 1970-01-01 for a `YYYY-MM-DD` date, or None if it is not a real date.
pub fn parse_date(s: &str) -> Option<i64> {
    let b = s.as_bytes();
    if b.len() != 10 || b[4] != b'-' || b[7] != b'-' {
        return None;
    }
    let y: i64 = s[0..4].parse().ok()?;
    let m: i64 = s[5..7].parse().ok()?;
    let d: i64 = s[8..10].parse().ok()?;
    if !(1..=12).contains(&m) || d < 1 {
        return None;
    }
    let leap = (y % 4 == 0 && y % 100 != 0) || y % 400 == 0;
    let dim = [31, if leap { 29 } else { 28 }, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31][(m - 1) as usize];
    if d > dim {
        return None;
    }
    // Days from civil, after Howard Hinnant's algorithm.
    let y = if m <= 2 { y - 1 } else { y };
    let era = y.div_euclid(400);
    let yoe = y - era * 400;
    let mp = (m + 9) % 12;
    let doy = (153 * mp + 2) / 5 + d - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    Some(era * 146_097 + doe - 719_468)
}

/// Seconds since 1970 for an ISO 8601 UTC timestamp (`2027-01-01T00:00:00.000Z`, seconds and
/// fraction optional) or a plain `YYYY-MM-DD` (midnight UTC).
pub fn parse_time(s: &str) -> Option<i64> {
    let days = parse_date(s.get(..10)?)?;
    let rest = &s[10..];
    if rest.is_empty() {
        return Some(days * DAY);
    }
    let rest = rest.strip_prefix('T')?.strip_suffix('Z')?;
    let (hms, _frac) = rest.split_once('.').unwrap_or((rest, ""));
    let parts: Vec<i64> = hms.split(':').map(|x| x.parse().ok()).collect::<Option<_>>()?;
    let (h, m, sec) = match parts[..] {
        [h, m] => (h, m, 0),
        [h, m, s] => (h, m, s),
        _ => return None,
    };
    if h > 23 || m > 59 || sec > 60 {
        return None;
    }
    Some(days * DAY + h * 3600 + m * 60 + sec)
}

#[cfg(test)]
mod tests {
    use super::*;

    // The shop's public test vector (docs/LICENCE_FORMAT.md in mudbase/tubali-web).
    const TEST_PUB: &str = "A6EHv/POEL4dcN0Y50vAmWfk1jCbpQ1fHdyGZBJVMbg=";
    const TEST_FILE: &str = "# Tubali licence. Do not edit: any change breaks the signature.
# Organization: Acme Ltd
# Edition: business, 3 servers, expires 2028-01-01
# Install: tubali license install tubali.lic
-----BEGIN TUBALI LICENSE-----
eyJ2IjoxLCJpZCI6ImxpY182NWYwYzBmZmVlMDAwMDAwMDAwMGFiY2QiLCJraWQi
OiJ0ZXN0Iiwib3JnIjoiQWNtZSBMdGQiLCJlZGl0aW9uIjoiYnVzaW5lc3MiLCJz
ZXJ2ZXJzIjozLCJmZWF0dXJlcyI6WyJjb25zb2xlIiwidXNhZ2UiLCJidWRnZXRz
Iiwic3NvX2dvb2dsZSIsInNzb19taWNyb3NvZnQiLCJsdHMiLCJzc29fc2FtbCIs
InNjaW0iLCJyb2xlcyIsImF1ZGl0X2V4cG9ydCIsImZhaWxvdmVyIl0sImlzc3Vl
ZCI6IjIwMjctMDEtMDFUMDA6MDA6MDAuMDAwWiIsInN0YXJ0cyI6IjIwMjctMDEt
MDFUMDA6MDA6MDAuMDAwWiIsImV4cGlyZXMiOiIyMDI4LTAxLTAxVDAwOjAwOjAw
LjAwMFoiLCJncmFjZV9kYXlzIjoxNCwib2ZmbGluZSI6ZmFsc2V9
-----END TUBALI LICENSE-----
-----BEGIN TUBALI SIGNATURE-----
t03urlHvGRfq8+h3K4a5kT/HLgvDmxPQmpuf0pMFB5AbNgdr9k76VIYSdxN6rial
zRZwhLZtXShvP4ZbgWmdAw==
-----END TUBALI SIGNATURE-----
";

    fn t(s: &str) -> i64 {
        parse_time(s).unwrap()
    }

    #[test]
    fn times() {
        assert_eq!(parse_date("1970-01-01"), Some(0));
        assert_eq!(parse_date("2027-02-29"), None);
        assert_eq!(t("1970-01-02T00:00:01.000Z"), DAY + 1);
        assert_eq!(t("2027-01-01"), t("2027-01-01T00:00:00Z"));
        assert_eq!(parse_time("2027-01-01T25:00:00Z"), None);
        assert_eq!(parse_time("2027-01-01 00:00"), None);
    }

    #[test]
    fn shop_test_vector() {
        let keys = [("test", TEST_PUB)];
        let l = verify_with(TEST_FILE, &keys, t("2027-06-01T00:00:00Z")).unwrap();
        assert_eq!(l.payload.edition, "business");
        assert_eq!(l.payload.servers, 3);
        assert!(l.allows("failover") && !l.allows("custom_models"));
        assert_eq!(l.state, State::Active { days_left: 214 });
        assert_eq!(verify_with(TEST_FILE, &keys, t("2028-01-10")).unwrap().state, State::Grace { days_left: 5 });
        assert!(!verify_with(TEST_FILE, &keys, t("2028-02-01")).unwrap().in_force());
        // The test key is never built in.
        assert!(matches!(verify(TEST_FILE), Err(Error::UnknownKey(_))));
    }

    #[test]
    fn any_changed_character_is_refused() {
        let keys = [("test", TEST_PUB)];
        let now = t("2027-06-01");
        let lines: Vec<&str> = TEST_FILE.lines().collect();
        for (i, line) in lines.iter().enumerate() {
            if line.starts_with('#') || line.starts_with("-----") {
                continue;
            }
            for j in 0..line.len() {
                let mut l = line.as_bytes().to_vec();
                l[j] = if l[j] == b'A' { b'B' } else { b'A' };
                if l == line.as_bytes() {
                    continue;
                }
                let mut changed = lines.clone();
                let s = String::from_utf8(l).unwrap();
                changed[i] = &s;
                assert!(verify_with(&changed.join("\n"), &keys, now).is_err(), "line {i} char {j}");
            }
        }
        // Comment lines are not signed and may say anything.
        let edited = TEST_FILE.replace("# Organization: Acme Ltd", "# Organization: someone else");
        assert!(verify_with(&edited, &keys, now).is_ok());
    }

    #[test]
    fn sign_round_trip_with_crlf() {
        let secret = [7u8; 32];
        let public = B64.encode(SigningKey::from_bytes(&secret).verifying_key().to_bytes());
        let p = Payload {
            v: 1,
            id: "lic_000000000000000000000001".into(),
            kid: "k1".into(),
            org: "Acme".into(),
            edition: "pilot".into(),
            servers: 1,
            features: vec!["console".into(), "some_future_feature".into()],
            issued: "2027-01-01T00:00:00.000Z".into(),
            starts: "2027-01-01T00:00:00.000Z".into(),
            expires: "2027-01-31T00:00:00.000Z".into(),
            grace_days: 0,
            updates_until: None,
            offline: true,
        };
        let file = sign(&p, &secret).replace('\n', "\r\n");
        let l = verify_with(&file, &[("k1", public.as_str())], t("2027-01-31T12:00:00Z")).unwrap();
        assert_eq!(l.payload, p);
        assert_eq!(l.state, State::Expired { days_ago: 0 });
    }

    #[test]
    fn updates_until_covers_releases_up_to_that_day() {
        let secret = [7u8; 32];
        let public = B64.encode(SigningKey::from_bytes(&secret).verifying_key().to_bytes());
        let mut p = Payload {
            v: 1,
            id: "lic_000000000000000000000002".into(),
            kid: "k1".into(),
            org: "Acme".into(),
            edition: "enterprise".into(),
            servers: 0,
            features: vec!["console".into()],
            issued: "2027-01-01T00:00:00.000Z".into(),
            starts: "2027-01-01T00:00:00.000Z".into(),
            expires: "2126-01-01T00:00:00.000Z".into(),
            grace_days: 0,
            updates_until: Some("2028-01-01".into()),
            offline: true,
        };
        let file = sign(&p, &secret);
        let l = verify_with(&file, &[("k1", public.as_str())], t("2030-06-01")).unwrap();
        // The licence never lapses; only builds released after the support period are left out.
        assert!(matches!(l.state, State::Active { .. }));
        assert!(l.covers_release(Some("2027-06-01")));
        assert!(l.covers_release(Some("2028-01-01")));
        assert!(!l.covers_release(Some("2028-01-02")));
        assert!(l.covers_release(None));
        assert!(l.summary().contains("updates until 2028-01-01"));
        // Without the field every release is covered, and the signed bytes do not mention it.
        p.updates_until = None;
        assert!(!String::from_utf8(serde_json::to_vec(&p).unwrap()).unwrap().contains("updates_until"));
        let file = sign(&p, &secret);
        let l = verify_with(&file, &[("k1", public.as_str())], t("2030-06-01")).unwrap();
        assert!(l.covers_release(Some("2099-01-01")));
    }

    #[test]
    fn activation_tokens() {
        let secret = [9u8; 32];
        let public = B64.encode(SigningKey::from_bytes(&secret).verifying_key().to_bytes());
        let keys = [("k1", public.as_str())];
        let claims = r#"{"v":1,"kid":"k1","type":"activation","licence":"lic_a","machine":"m1","activation":"act_1","issued":"2027-01-01T00:00:00.000Z","valid_until":"2027-01-15T00:00:00.000Z"}"#;
        let sig = SigningKey::from_bytes(&secret).sign(claims.as_bytes());
        let token = format!("{}.{}", B64URL.encode(claims), B64URL.encode(sig.to_bytes()));
        assert!(verify_activation(&token, &keys, "lic_a", "m1", t("2027-01-10")).is_ok());
        assert!(verify_activation(&token, &keys, "lic_a", "m2", t("2027-01-10")).is_err());
        assert!(verify_activation(&token, &keys, "lic_b", "m1", t("2027-01-10")).is_err());
        assert!(verify_activation(&token, &keys, "lic_a", "m1", t("2027-01-16")).is_err());
        let forged = token.replacen('.', "x.", 1);
        assert!(verify_activation(&forged, &keys, "lic_a", "m1", t("2027-01-10")).is_err());
    }

    #[test]
    fn machine_id_is_sha256_hex() {
        let m = machine_id();
        assert_eq!(m.len(), 64);
        assert!(m.chars().all(|c| c.is_ascii_hexdigit()));
    }
}
