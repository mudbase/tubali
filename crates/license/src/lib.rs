//! Licence files for Tubali's paid editions.
//!
//! A licence is a small text file signed with Ed25519 by the licence web app. It is checked on the
//! server itself: no call home is needed to read it. The format:
//!
//! ```text
//! -----BEGIN TUBALI LICENCE-----
//! <payload: JSON, base64url without padding, may be wrapped over several lines>
//! .
//! <signature over the payload bytes, base64url without padding>
//! -----END TUBALI LICENCE-----
//! ```
//!
//! An expired or missing licence never stops the engine. Only the paid features switch off, after
//! `grace_days` past the paid period.

use base64::engine::general_purpose::URL_SAFE_NO_PAD as B64;
use base64::Engine;
use ed25519_dalek::{Signature, Signer, SigningKey, VerifyingKey};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

pub const BEGIN: &str = "-----BEGIN TUBALI LICENCE-----";
pub const END: &str = "-----END TUBALI LICENCE-----";

/// Public keys whose signatures this build accepts: (key id, base64url of the 32-byte key).
/// Mudbase adds its production key here; the matching private key lives only in the licence
/// web app's server secrets. A key id is never reused for a different key.
pub const KEYS: &[(&str, &str)] = &[];

/// Editions a licence can name.
pub const EDITIONS: &[&str] = &["pilot", "pro", "business", "enterprise"];

fn default_grace() -> u32 {
    14
}

/// What the licence says. Field names are part of the file format: keep them stable.
#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
pub struct Payload {
    /// Format version, 1.
    pub v: u32,
    /// Licence id, the same as in the web app (`lic_...`).
    pub id: String,
    /// Id of the key that signed it.
    pub kid: String,
    /// Organization the licence is for.
    pub org: String,
    /// `pilot`, `pro`, `business` or `enterprise`.
    pub edition: String,
    /// Servers allowed to run it; 0 means every server of the organization.
    pub servers: u32,
    /// Features the edition switches on, such as `console` or `sso_saml`.
    #[serde(default)]
    pub features: Vec<String>,
    /// Dates as `YYYY-MM-DD`, in UTC.
    pub issued: String,
    pub starts: String,
    pub expires: String,
    /// Days after `expires` before the paid features switch off.
    #[serde(default = "default_grace")]
    pub grace_days: u32,
    /// True for sites with no internet: the server never calls the licence API.
    #[serde(default)]
    pub offline: bool,
}

/// Where a valid licence stands on a given day.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum State {
    /// Signed and valid, but `starts` is still ahead.
    NotYet { days_until: i64 },
    /// Within the paid period; `days_left` until `expires` (0 on the last day).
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
    /// True while paid features should be on (active or in grace).
    pub fn in_force(&self) -> bool {
        matches!(self.state, State::Active { .. } | State::Grace { .. })
    }

    /// True if the licence is in force and lists `feature`.
    pub fn allows(&self, feature: &str) -> bool {
        self.in_force() && self.payload.features.iter().any(|f| f == feature)
    }

    /// One line for logs and `tubali license status`.
    pub fn summary(&self) -> String {
        let p = &self.payload;
        let servers = if p.servers == 0 {
            "every server".to_string()
        } else {
            format!("{} server{}", p.servers, if p.servers == 1 { "" } else { "s" })
        };
        let state = match self.state {
            State::NotYet { days_until } => format!("starts {} (in {days_until} days)", p.starts),
            State::Active { days_left } => format!("valid until {} ({days_left} days left)", p.expires),
            State::Grace { days_left } => {
                format!("expired {}, paid features stay on for {days_left} more days", p.expires)
            }
            State::Expired { days_ago } => {
                format!("expired {} days ago; paid features are off, the engine keeps serving", days_ago)
            }
        };
        format!("{} licence {} for {}, {servers}: {state}", p.edition, p.id, p.org)
    }
}

#[derive(Debug, PartialEq, Eq)]
pub enum Error {
    /// No BEGIN/END lines, or not two parts.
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
            Error::UnknownKey(k) => {
                write!(f, "licence signed with key '{k}', which this build does not know (update tubali)")
            }
            Error::BadSignature => {
                write!(f, "licence signature does not match: the file was changed or was not issued by Mudbase")
            }
            Error::Payload(m) => write!(f, "licence contents not understood: {m}"),
        }
    }
}

impl std::error::Error for Error {}

/// Splits a licence file into the payload bytes and the signature.
fn split(text: &str) -> Result<(Vec<u8>, Signature), Error> {
    let start = text.find(BEGIN).ok_or_else(|| Error::Format("no BEGIN line".into()))? + BEGIN.len();
    let end = text[start..].find(END).ok_or_else(|| Error::Format("no END line".into()))? + start;
    let body: String = text[start..end].chars().filter(|c| !c.is_whitespace()).collect();
    let mut parts = body.split('.');
    let (p, s) = match (parts.next(), parts.next(), parts.next()) {
        (Some(p), Some(s), None) if !p.is_empty() && !s.is_empty() => (p, s),
        _ => return Err(Error::Format("expected payload '.' signature".into())),
    };
    let payload = B64.decode(p).map_err(|e| Error::Format(format!("payload: {e}")))?;
    let sig = B64.decode(s).map_err(|e| Error::Format(format!("signature: {e}")))?;
    let sig: [u8; 64] = sig.try_into().map_err(|_| Error::Format("signature is not 64 bytes".into()))?;
    Ok((payload, Signature::from_bytes(&sig)))
}

fn decode_key(b64: &str) -> Option<VerifyingKey> {
    let bytes: [u8; 32] = B64.decode(b64.trim()).ok()?.try_into().ok()?;
    VerifyingKey::from_bytes(&bytes).ok()
}

/// Checks a licence file against the keys built into this binary, for today's date (UTC).
pub fn verify(text: &str) -> Result<Licence, Error> {
    verify_with(text, KEYS, today())
}

/// Checks a licence file against `keys` for the day `today` (days since 1970-01-01).
pub fn verify_with(text: &str, keys: &[(&str, &str)], today: i64) -> Result<Licence, Error> {
    let (bytes, sig) = split(text)?;
    // The key id is read before the signature is checked only to pick the key; nothing else
    // in the payload is trusted until the signature holds.
    #[derive(Deserialize)]
    struct Kid {
        kid: String,
    }
    let kid = serde_json::from_slice::<Kid>(&bytes).map_err(|e| Error::Payload(e.to_string()))?.kid;
    let key = keys.iter().find(|(k, _)| *k == kid).and_then(|(_, pk)| decode_key(pk)).ok_or(Error::UnknownKey(kid))?;
    key.verify_strict(&bytes, &sig).map_err(|_| Error::BadSignature)?;
    let payload: Payload = serde_json::from_slice(&bytes).map_err(|e| Error::Payload(e.to_string()))?;
    if payload.v != 1 {
        return Err(Error::Payload(format!("format version {} (this build reads 1)", payload.v)));
    }
    if !EDITIONS.contains(&payload.edition.as_str()) {
        return Err(Error::Payload(format!("unknown edition '{}'", payload.edition)));
    }
    let starts = parse_date(&payload.starts).ok_or_else(|| Error::Payload(format!("bad date '{}'", payload.starts)))?;
    let expires =
        parse_date(&payload.expires).ok_or_else(|| Error::Payload(format!("bad date '{}'", payload.expires)))?;
    parse_date(&payload.issued).ok_or_else(|| Error::Payload(format!("bad date '{}'", payload.issued)))?;
    let grace_end = expires + payload.grace_days as i64;
    let state = if today < starts {
        State::NotYet { days_until: starts - today }
    } else if today <= expires {
        State::Active { days_left: expires - today }
    } else if today <= grace_end {
        State::Grace { days_left: grace_end - today }
    } else {
        State::Expired { days_ago: today - grace_end }
    };
    Ok(Licence { payload, state })
}

/// Signs `payload` with a 32-byte Ed25519 secret key and returns the licence file text.
/// Used by tests and tools; the web app signs with the same rules (see docs/licence.md).
pub fn sign(payload: &Payload, secret: &[u8; 32]) -> String {
    let bytes = serde_json::to_vec(payload).expect("payload serializes");
    let sig = SigningKey::from_bytes(secret).sign(&bytes);
    format_file(&bytes, &sig.to_bytes())
}

/// Builds the file text from payload bytes and a signature.
pub fn format_file(payload: &[u8], sig: &[u8; 64]) -> String {
    let p = B64.encode(payload);
    let mut out = String::new();
    out.push_str(BEGIN);
    out.push('\n');
    for chunk in p.as_bytes().chunks(64) {
        out.push_str(std::str::from_utf8(chunk).unwrap());
        out.push('\n');
    }
    out.push_str(".\n");
    out.push_str(&B64.encode(sig));
    out.push('\n');
    out.push_str(END);
    out.push('\n');
    out
}

/// A new signing key pair: (secret, public), both base64url of 32 bytes.
pub fn keypair() -> (String, String) {
    let key = SigningKey::generate(&mut rand_core::OsRng);
    (B64.encode(key.to_bytes()), B64.encode(key.verifying_key().to_bytes()))
}

/// The id this server reports to the licence API: a hash of the machine's id and the licence
/// id, so it is stable on one machine, different for each licence, and reveals nothing else.
pub fn machine_id(licence_id: &str) -> String {
    let local = ["/etc/machine-id", "/var/lib/dbus/machine-id"]
        .iter()
        .find_map(|p| std::fs::read_to_string(p).ok().map(|s| s.trim().to_string()).filter(|s| !s.is_empty()))
        .or_else(|| std::fs::read_to_string("/etc/hostname").ok().map(|s| s.trim().to_string()))
        .unwrap_or_default();
    let mut h = Sha256::new();
    h.update(b"tubali-machine:");
    h.update(licence_id.as_bytes());
    h.update(b":");
    h.update(local.as_bytes());
    h.finalize().iter().take(16).map(|b| format!("{b:02x}")).collect()
}

/// Today's date in UTC, as days since 1970-01-01.
pub fn today() -> i64 {
    let secs =
        std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_secs() as i64).unwrap_or(0);
    secs.div_euclid(86_400)
}

/// `YYYY-MM-DD` to days since 1970-01-01 (proleptic Gregorian), or None if it is not a real date.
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

#[cfg(test)]
mod tests {
    use super::*;

    fn sample() -> Payload {
        Payload {
            v: 1,
            id: "lic_test".into(),
            kid: "t1".into(),
            org: "Acme Ltd".into(),
            edition: "pro".into(),
            servers: 3,
            features: vec!["console".into(), "lts".into()],
            issued: "2027-01-10".into(),
            starts: "2027-01-10".into(),
            expires: "2027-02-10".into(),
            grace_days: 14,
            offline: false,
        }
    }

    fn keys() -> ([u8; 32], String) {
        let secret = [7u8; 32];
        let public = B64.encode(SigningKey::from_bytes(&secret).verifying_key().to_bytes());
        (secret, public)
    }

    #[test]
    fn dates() {
        assert_eq!(parse_date("1970-01-01"), Some(0));
        assert_eq!(parse_date("2000-03-01"), Some(11_017));
        assert_eq!(parse_date("2027-02-29"), None);
        assert_eq!(parse_date("2028-02-29").map(|d| d - parse_date("2028-02-28").unwrap()), Some(1));
        assert_eq!(parse_date("2027-1-10"), None);
    }

    #[test]
    fn round_trip_and_states() {
        let (secret, public) = keys();
        let file = sign(&sample(), &secret);
        let ks = [("t1", public.as_str())];
        let d = |s| parse_date(s).unwrap();
        let l = verify_with(&file, &ks, d("2027-01-20")).unwrap();
        assert_eq!(l.payload, sample());
        assert_eq!(l.state, State::Active { days_left: 21 });
        assert!(l.allows("console") && !l.allows("sso_saml"));
        assert_eq!(verify_with(&file, &ks, d("2027-01-01")).unwrap().state, State::NotYet { days_until: 9 });
        assert_eq!(verify_with(&file, &ks, d("2027-02-10")).unwrap().state, State::Active { days_left: 0 });
        let g = verify_with(&file, &ks, d("2027-02-11")).unwrap();
        assert_eq!(g.state, State::Grace { days_left: 13 });
        assert!(g.allows("console"));
        let e = verify_with(&file, &ks, d("2027-02-25")).unwrap();
        assert_eq!(e.state, State::Expired { days_ago: 1 });
        assert!(!e.allows("console"));
    }

    #[test]
    fn rejects_changes_and_unknown_keys() {
        let (secret, public) = keys();
        let ks = [("t1", public.as_str())];
        let mut p = sample();
        let file = sign(&p, &secret);
        // A payload with more servers, re-encoded with the old signature.
        p.servers = 300;
        let forged_payload = B64.encode(serde_json::to_vec(&p).unwrap());
        let sig_line = file.lines().rev().nth(1).unwrap();
        let forged = format!("{BEGIN}\n{forged_payload}\n.\n{sig_line}\n{END}\n");
        assert_eq!(verify_with(&forged, &ks, 20_000), Err(Error::BadSignature));
        assert_eq!(verify_with(&file, &[("t2", public.as_str())], 20_000), Err(Error::UnknownKey("t1".into())));
        assert!(matches!(verify_with("hello", &ks, 20_000), Err(Error::Format(_))));
        // Built-in keys: none in the open-source build, so nothing verifies.
        assert!(matches!(verify(&file), Err(Error::UnknownKey(_))));
    }

    #[test]
    fn tolerates_wrapping_and_spaces() {
        let (secret, public) = keys();
        let file = sign(&sample(), &secret);
        let messy = format!("note from the email\n\n  {}\n", file.replace('\n', "\r\n  "));
        assert!(verify_with(&messy, &[("t1", public.as_str())], parse_date("2027-01-20").unwrap()).is_ok());
    }

    #[test]
    fn machine_id_is_stable_and_per_licence() {
        assert_eq!(machine_id("a"), machine_id("a"));
        assert_ne!(machine_id("a"), machine_id("b"));
        assert_eq!(machine_id("a").len(), 32);
    }
}
