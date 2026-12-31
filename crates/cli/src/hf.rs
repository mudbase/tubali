//! Models straight from Hugging Face.
//!
//! Wherever a command takes a model file it also takes a Hugging Face repository:
//! `hf:owner/repo`, `hf:owner/repo:Q4_K_M`, `owner/repo:Q4_K_M`, `hf.co/owner/repo:Q8_0`,
//! `hf:owner/repo/file.gguf`, or a huggingface.co link. The GGUF file (every shard of a split
//! model) is downloaded once with curl into the cache, `TUBALI_CACHE` or `~/.cache/tubali`,
//! and used from there; later runs work offline. `HF_TOKEN` is sent for gated repositories
//! (through curl's standard input, so it never shows in the process list) and `HF_ENDPOINT`
//! picks a mirror.

use serde_json::Value;
use std::io::{IsTerminal, Write};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use tubali_engine::fmt_bytes;

/// A model on Hugging Face.
#[derive(Debug, PartialEq)]
pub struct HfRef {
    /// `owner/name`
    pub repo: String,
    pub revision: String,
    /// A quantization to pick, like `Q4_K_M`.
    pub quant: Option<String>,
    /// A file inside the repository.
    pub file: Option<String>,
}

/// Picked in this order when no quantization is given.
const PREFERRED: [&str; 7] = ["Q4_K_M", "Q4_K_S", "Q4_0", "MXFP4", "Q5_K_M", "Q8_0", "IQ4_XS"];

/// The local path for a model argument: the argument itself, or the cached copy of the
/// Hugging Face file it names, downloaded first if needed.
pub fn resolve(p: &Path) -> Result<PathBuf, String> {
    let Some(arg) = p.to_str() else { return Ok(p.to_path_buf()) };
    if Path::new(arg).exists() {
        return Ok(p.to_path_buf());
    }
    match parse(arg) {
        Some(r) => fetch(&r),
        None => Ok(p.to_path_buf()),
    }
}

/// What `arg` names on Hugging Face, or None for a local path. A bare `owner/name` is a
/// repository only with a quantization after it (`owner/name:Q4_K_M`, as llama.cpp's `-hf`
/// takes it); with an `hf:` or `hf.co/` prefix or a huggingface.co link, anything goes.
pub fn parse(arg: &str) -> Option<HfRef> {
    let mut s = arg.trim();
    let mut explicit = false;
    for prefix in [
        "hf://",
        "hf:",
        "https://huggingface.co/",
        "http://huggingface.co/",
        "huggingface.co/",
        "https://hf.co/",
        "hf.co/",
    ] {
        if let Some(rest) = s.strip_prefix(prefix) {
            s = rest;
            explicit = true;
            break;
        }
    }
    let s = s.split(['?', '#']).next().unwrap_or(s);
    let (body, quant) = match s.rsplit_once(':') {
        Some((b, q)) if !q.is_empty() && q.chars().all(name_char) => (b, Some(q.to_string())),
        Some(_) => return None,
        None => (s, None),
    };
    let parts: Vec<&str> = body.split('/').filter(|p| !p.is_empty()).collect();
    if parts.len() < 2 || !parts[0].chars().all(name_char) || !parts[1].chars().all(name_char) {
        return None;
    }
    if !explicit && (parts.len() != 2 || quant.is_none()) {
        return None;
    }
    let mut revision = "main".to_string();
    let mut file = None;
    let rest = &parts[2..];
    if !rest.is_empty() {
        if matches!(rest[0], "resolve" | "blob" | "tree") && rest.len() >= 2 {
            revision = rest[1].to_string();
            if rest.len() > 2 {
                file = Some(rest[2..].join("/"));
            }
        } else {
            file = Some(rest.join("/"));
        }
    }
    if file.as_deref().is_some_and(|f| !f.to_ascii_lowercase().ends_with(".gguf")) {
        return None;
    }
    Some(HfRef { repo: format!("{}/{}", parts[0], parts[1]), revision, quant, file })
}

fn name_char(c: char) -> bool {
    c.is_ascii_alphanumeric() || "-_.".contains(c)
}

fn fetch(r: &HfRef) -> Result<PathBuf, String> {
    let dir = cache_dir()?.join("hf").join(&r.repo);
    let files = match list(r) {
        Ok(f) => f,
        Err(e) => {
            let local = local_files(&dir, &dir);
            if local.is_empty() {
                return Err(e);
            }
            eprintln!("note: could not reach Hugging Face ({e}); using the copy downloaded earlier");
            local
        }
    };
    let chosen = choose(r, &files)?;
    for (path, size) in &chosen {
        let dest = dir.join(path);
        let have = dest.metadata().map(|m| m.len()).ok();
        if have.is_some_and(|n| *size == 0 || n == *size) {
            continue;
        }
        download(r, path, *size, &dest)?;
    }
    Ok(dir.join(&chosen[0].0))
}

pub fn cache_dir() -> Result<PathBuf, String> {
    let var = |k: &str| std::env::var(k).ok().filter(|v| !v.is_empty());
    if let Some(d) = var("TUBALI_CACHE") {
        return Ok(PathBuf::from(d));
    }
    if let Some(d) = var("XDG_CACHE_HOME") {
        return Ok(PathBuf::from(d).join("tubali"));
    }
    if let Some(h) = var("HOME") {
        return Ok(PathBuf::from(h).join(".cache").join("tubali"));
    }
    Err("set TUBALI_CACHE to a folder for downloaded models".into())
}

fn endpoint() -> String {
    std::env::var("HF_ENDPOINT")
        .ok()
        .filter(|s| !s.is_empty())
        .map(|s| s.trim_end_matches('/').to_string())
        .unwrap_or_else(|| "https://huggingface.co".into())
}

/// The repository's files and their sizes.
fn list(r: &HfRef) -> Result<Vec<(String, u64)>, String> {
    let url = format!("{}/api/models/{}/tree/{}?recursive=true", endpoint(), r.repo, encode(&r.revision));
    let out = curl(&["-fsSL", "--retry", "3", &url], false)?;
    let v: Value = serde_json::from_slice(&out)
        .map_err(|e| format!("reading the file list of {} on Hugging Face: {e}", r.repo))?;
    let entries = v.as_array().ok_or_else(|| format!("unexpected file list from Hugging Face for {}", r.repo))?;
    Ok(entries
        .iter()
        .filter(|e| e["type"] == "file")
        .filter_map(|e| {
            let path = e["path"].as_str()?.to_string();
            let size = e["lfs"]["size"].as_u64().or_else(|| e["size"].as_u64()).unwrap_or(0);
            Some((path, size))
        })
        .collect())
}

/// GGUF files an earlier run downloaded into `dir`, as paths relative to `root`.
/// Public for use by the `tubali models` subcommand.
pub fn local_files_in(root: &Path, dir: &Path) -> Vec<(String, u64)> {
    local_files(root, dir)
}

/// All cached repositories under `hf_root`, each with their files.
/// Returns `Vec<(repo, Vec<(relative_path, size)>)>`, sorted by repo name.
pub fn list_cached(hf_root: &Path) -> Vec<(String, Vec<(String, u64)>)> {
    let mut out: Vec<(String, Vec<(String, u64)>)> = vec![];
    // Walk owner dirs.
    let Ok(owners) = std::fs::read_dir(hf_root) else { return out };
    for owner_entry in owners.flatten() {
        let owner_path = owner_entry.path();
        if !owner_path.is_dir() {
            continue;
        }
        let Ok(repos) = std::fs::read_dir(&owner_path) else { continue };
        for repo_entry in repos.flatten() {
            let repo_path = repo_entry.path();
            if !repo_path.is_dir() {
                continue;
            }
            let Some(owner) = owner_path.file_name().and_then(|n| n.to_str()) else { continue };
            let Some(repo) = repo_path.file_name().and_then(|n| n.to_str()) else { continue };
            let files = local_files(&repo_path, &repo_path);
            if !files.is_empty() {
                out.push((format!("{owner}/{repo}"), files));
            }
        }
    }
    out.sort_by(|(a, _), (b, _)| a.to_ascii_lowercase().cmp(&b.to_ascii_lowercase()));
    out
}

/// Whether the file's name contains quantization `q` as a whole token.
/// Public alias of `has_quant` for use by the `tubali models` subcommand.
pub fn has_quant_name(path: &str, q: &str) -> bool {
    has_quant(path, q)
}

fn local_files(root: &Path, dir: &Path) -> Vec<(String, u64)> {
    let mut out = vec![];
    let Ok(rd) = std::fs::read_dir(dir) else { return out };
    for e in rd.flatten() {
        let p = e.path();
        if p.is_dir() {
            out.extend(local_files(root, &p));
        } else if p.extension().is_some_and(|x| x == "gguf") {
            if let (Ok(rel), Ok(m)) = (p.strip_prefix(root), e.metadata()) {
                out.push((rel.to_string_lossy().into_owned(), m.len()));
            }
        }
    }
    out
}

/// `-00002-of-00005.gguf` at the end of a shard's name: (2, 5).
fn shard(path: &str) -> Option<(u32, u32)> {
    let stem = path.strip_suffix(".gguf")?;
    let (head, n) = stem.rsplit_once("-of-")?;
    let (_, i) = head.rsplit_once('-')?;
    if i.len() != 5 || n.len() != 5 {
        return None;
    }
    Some((i.parse().ok()?, n.parse().ok()?))
}

/// Whether the file's path names quantization `q` (any case) as a whole word: `Q4_K` is not
/// `Q4_K_M`, and `Q4_XS` is not `IQ4_XS`.
fn has_quant(path: &str, q: &str) -> bool {
    let p = path.to_ascii_uppercase();
    let q = q.to_ascii_uppercase();
    let b = p.as_bytes();
    let mut from = 0;
    while let Some(i) = p[from..].find(&q) {
        let at = from + i;
        let end = at + q.len();
        let before = at == 0 || !b[at - 1].is_ascii_alphanumeric();
        let after = end == b.len() || !(b[end].is_ascii_alphanumeric() || b[end] == b'_');
        if before && after {
            return true;
        }
        from = at + 1;
    }
    false
}

/// The file to load (and every shard of it), from the repository's files.
fn choose(r: &HfRef, files: &[(String, u64)]) -> Result<Vec<(String, u64)>, String> {
    let file_name = |p: &str| p.rsplit('/').next().unwrap_or(p).to_ascii_lowercase();
    let ggufs: Vec<&(String, u64)> = files
        .iter()
        .filter(|(p, _)| p.to_ascii_lowercase().ends_with(".gguf") && !file_name(p).contains("mmproj"))
        .collect();
    if ggufs.is_empty() {
        return Err(format!("{} has no GGUF files", r.repo));
    }
    let first_shard = |p: &str| shard(p).is_none_or(|(i, _)| i == 1);
    let first: &(String, u64) = if let Some(f) = &r.file {
        ggufs.iter().copied().find(|(p, _)| p == f).ok_or_else(|| format!("{} has no file {f}", r.repo))?
    } else {
        let wanted: Vec<&str> = match &r.quant {
            Some(q) => vec![q.as_str()],
            None => PREFERRED.to_vec(),
        };
        let mut pick = None;
        for q in wanted {
            let mut m: Vec<&(String, u64)> =
                ggufs.iter().copied().filter(|(p, _)| has_quant(p, q) && first_shard(p)).collect();
            // a single file before a split one, then the shortest name (the plain variant)
            m.sort_by_key(|(p, _)| (shard(p).is_some(), p.len(), p.clone()));
            if let Some(x) = m.first() {
                pick = Some(*x);
                break;
            }
        }
        let singles: Vec<&(String, u64)> = ggufs.iter().copied().filter(|(p, _)| first_shard(p)).collect();
        match pick {
            Some(x) => x,
            None if r.quant.is_none() && singles.len() == 1 => singles[0],
            None => {
                let names: Vec<String> = singles.iter().take(16).map(|(p, _)| p.clone()).collect();
                return Err(format!(
                    "{}: no GGUF file matches {}. Pick one with {}:QUANT or hf:{}/FILE.gguf; files: {}",
                    r.repo,
                    r.quant.as_deref().unwrap_or("a common quantization"),
                    r.repo,
                    r.repo,
                    names.join(", ")
                ));
            }
        }
    };
    match shard(&first.0) {
        None => Ok(vec![first.clone()]),
        Some((_, n)) => {
            let prefix = &first.0[..first.0.len() - "-00001-of-00000.gguf".len()];
            (1..=n)
                .map(|i| {
                    let name = format!("{prefix}-{i:05}-of-{n:05}.gguf");
                    files
                        .iter()
                        .find(|(p, _)| *p == name)
                        .cloned()
                        .ok_or_else(|| format!("{} is missing shard {name}", r.repo))
                })
                .collect()
        }
    }
}

fn download(r: &HfRef, path: &str, size: u64, dest: &Path) -> Result<(), String> {
    let parent = dest.parent().ok_or("bad cache path")?;
    std::fs::create_dir_all(parent).map_err(|e| format!("{}: {e}", parent.display()))?;
    let part = PathBuf::from(format!("{}.part", dest.display()));
    if size > 0 && part.metadata().is_ok_and(|m| m.len() > size) {
        let _ = std::fs::remove_file(&part);
    }
    let url = format!("{}/{}/resolve/{}/{}", endpoint(), r.repo, encode(&r.revision), encode(path));
    eprintln!(
        "downloading {path}{} from huggingface.co/{} into {}",
        if size > 0 { format!(" ({})", fmt_bytes(size)) } else { String::new() },
        r.repo,
        parent.display()
    );
    let part_s = part.to_string_lossy().into_owned();
    let quiet = if std::io::stderr().is_terminal() { "-#" } else { "-sS" };
    curl(&[quiet, "-fL", "--retry", "5", "--retry-delay", "2", "-C", "-", "-o", &part_s, &url], true)?;
    let got = part.metadata().map(|m| m.len()).unwrap_or(0);
    if size > 0 && got != size {
        return Err(format!(
            "download of {path} stopped at {} of {}; run again to resume",
            fmt_bytes(got),
            fmt_bytes(size)
        ));
    }
    std::fs::rename(&part, dest).map_err(|e| format!("{}: {e}", dest.display()))
}

/// Runs curl, sending the HF_TOKEN header through standard input. `progress`: curl's own
/// output goes to the terminal; otherwise its standard output is returned.
fn curl(args: &[&str], progress: bool) -> Result<Vec<u8>, String> {
    let token = std::env::var("HF_TOKEN").ok().filter(|t| !t.is_empty());
    let mut c = Command::new("curl");
    if token.is_some() {
        c.args(["-H", "@-"]);
    }
    c.args(args).stdin(if token.is_some() { Stdio::piped() } else { Stdio::null() });
    if progress {
        c.stdout(Stdio::inherit()).stderr(Stdio::inherit());
    } else {
        c.stdout(Stdio::piped()).stderr(Stdio::piped());
    }
    let mut child = c.spawn().map_err(|e| {
        if e.kind() == std::io::ErrorKind::NotFound {
            "downloading from Hugging Face needs curl: install it, or download the .gguf file yourself and pass its path"
                .to_string()
        } else {
            format!("curl: {e}")
        }
    })?;
    if let (Some(t), Some(mut stdin)) = (&token, child.stdin.take()) {
        let _ = writeln!(stdin, "Authorization: Bearer {t}");
    }
    let out = child.wait_with_output().map_err(|e| format!("curl: {e}"))?;
    if out.status.success() {
        return Ok(out.stdout);
    }
    let err = String::from_utf8_lossy(&out.stderr).trim().to_string();
    let code = out.status.code().unwrap_or(-1);
    Err(if err.contains("401") || err.contains("403") {
        format!(
            "Hugging Face refused the request ({err}). A gated or private repository needs a token: set HF_TOKEN{}",
            if token.is_some() { " (the one set was refused)" } else { "" }
        )
    } else if err.contains("404") {
        format!("not found on Hugging Face ({err}); check the repository name")
    } else if err.is_empty() {
        format!("curl exited with code {code}")
    } else if err.starts_with("curl:") {
        err
    } else {
        format!("curl: {err}")
    })
}

/// Percent-encodes a path for a URL, keeping slashes.
fn encode(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for b in s.bytes() {
        if b.is_ascii_alphanumeric() || b"-._~/".contains(&b) {
            out.push(b as char);
        } else {
            out.push_str(&format!("%{b:02X}"));
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn r(repo: &str, quant: Option<&str>, file: Option<&str>) -> Option<HfRef> {
        Some(HfRef {
            repo: repo.into(),
            revision: "main".into(),
            quant: quant.map(Into::into),
            file: file.map(Into::into),
        })
    }

    #[test]
    fn parses_references() {
        assert_eq!(parse("hf:Qwen/Qwen3-0.6B-GGUF"), r("Qwen/Qwen3-0.6B-GGUF", None, None));
        assert_eq!(parse("hf:unsloth/gpt-oss-20b-GGUF:Q4_K_M"), r("unsloth/gpt-oss-20b-GGUF", Some("Q4_K_M"), None));
        assert_eq!(parse("Qwen/Qwen3-0.6B-GGUF:Q8_0"), r("Qwen/Qwen3-0.6B-GGUF", Some("Q8_0"), None));
        assert_eq!(
            parse("hf.co/bartowski/Qwen_Qwen3-4B-GGUF:Q4_K_M"),
            r("bartowski/Qwen_Qwen3-4B-GGUF", Some("Q4_K_M"), None)
        );
        assert_eq!(
            parse("https://huggingface.co/ggml-org/gemma-3-1b-it-GGUF/resolve/main/gemma-3-1b-it-Q4_K_M.gguf?download=true"),
            r("ggml-org/gemma-3-1b-it-GGUF", None, Some("gemma-3-1b-it-Q4_K_M.gguf"))
        );
        assert_eq!(parse("hf:owner/repo/sub/Model-Q4_K_M.gguf"), r("owner/repo", None, Some("sub/Model-Q4_K_M.gguf")));
        let b = parse("https://huggingface.co/owner/repo/blob/v2/m.gguf").unwrap();
        assert_eq!((b.revision.as_str(), b.file.as_deref()), ("v2", Some("m.gguf")));
        // local paths stay local
        assert_eq!(parse("models/qwen.gguf"), None);
        assert_eq!(parse("owner/repo"), None);
        assert_eq!(parse("/abs/path/model.gguf"), None);
        assert_eq!(parse("model.gguf"), None);
        assert_eq!(parse("hf:owner/repo/README.md"), None);
    }

    #[test]
    fn matches_whole_quant_names() {
        assert!(has_quant("Qwen3-4B-Q4_K_M.gguf", "q4_k_m"));
        assert!(has_quant("model.Q4_K_M.gguf", "Q4_K_M"));
        assert!(!has_quant("Qwen3-4B-Q4_K_M.gguf", "Q4_K"));
        assert!(!has_quant("Qwen3-4B-IQ4_XS.gguf", "Q4_XS"));
        assert!(has_quant("Qwen3-4B-IQ4_XS.gguf", "IQ4_XS"));
        assert!(has_quant("Q4_K_M/Big-Q4_K_M-00001-of-00002.gguf", "Q4_K_M"));
    }

    #[test]
    fn chooses_files() {
        let files: Vec<(String, u64)> = [
            ("README.md", 10),
            ("M-Q8_0.gguf", 800),
            ("M-Q4_K_M.gguf", 400),
            ("M-UD-Q4_K_XL.gguf", 420),
            ("mmproj-M-F16.gguf", 90),
            ("Big/M-Q4_0-00001-of-00002.gguf", 500),
            ("Big/M-Q4_0-00002-of-00002.gguf", 300),
        ]
        .iter()
        .map(|(p, s)| (p.to_string(), *s))
        .collect();
        let pick = |quant: Option<&str>| {
            let r = HfRef { repo: "o/m".into(), revision: "main".into(), quant: quant.map(Into::into), file: None };
            choose(&r, &files).map(|v| v.into_iter().map(|(p, _)| p).collect::<Vec<_>>())
        };
        assert_eq!(pick(None).unwrap(), vec!["M-Q4_K_M.gguf"]);
        assert_eq!(pick(Some("Q8_0")).unwrap(), vec!["M-Q8_0.gguf"]);
        assert_eq!(pick(Some("ud-q4_k_xl")).unwrap(), vec!["M-UD-Q4_K_XL.gguf"]);
        assert_eq!(
            pick(Some("Q4_0")).unwrap(),
            vec!["Big/M-Q4_0-00001-of-00002.gguf", "Big/M-Q4_0-00002-of-00002.gguf"]
        );
        assert!(pick(Some("Q2_K")).unwrap_err().contains("M-Q8_0.gguf"));
        assert_eq!(shard("a/M-Q4_0-00002-of-00002.gguf"), Some((2, 2)));
        assert_eq!(shard("M-Q4_0.gguf"), None);
    }

    #[test]
    fn list_cached_on_temp_dir() {
        use std::fs;
        let tmp = std::env::temp_dir().join(format!("tubali-test-cache-{}", std::process::id()));
        // Build a fake cache tree:
        //   <tmp>/hf/Qwen/Qwen3-4B-GGUF/Qwen3-4B-Q4_K_M.gguf  (10 bytes)
        //   <tmp>/hf/Qwen/Qwen3-4B-GGUF/Qwen3-4B-Q8_0.gguf     (20 bytes)
        //   <tmp>/hf/bartowski/gemma-GGUF/gemma-Q4_K_M.gguf     (5 bytes)
        let hf = tmp.join("hf");
        let q3 = hf.join("Qwen").join("Qwen3-4B-GGUF");
        let bart = hf.join("bartowski").join("gemma-GGUF");
        fs::create_dir_all(&q3).unwrap();
        fs::create_dir_all(&bart).unwrap();
        fs::write(q3.join("Qwen3-4B-Q4_K_M.gguf"), vec![0u8; 10]).unwrap();
        fs::write(q3.join("Qwen3-4B-Q8_0.gguf"), vec![0u8; 20]).unwrap();
        fs::write(bart.join("gemma-Q4_K_M.gguf"), vec![0u8; 5]).unwrap();

        let entries = list_cached(&hf);
        // Should find both repos.
        assert_eq!(entries.len(), 2, "expected 2 repos, got {entries:?}");
        // Sorted by repo name: bartowski/... before Qwen/...
        assert_eq!(entries[0].0, "bartowski/gemma-GGUF");
        assert_eq!(entries[0].1.len(), 1);
        assert_eq!(entries[0].1[0].1, 5);
        assert_eq!(entries[1].0, "Qwen/Qwen3-4B-GGUF");
        assert_eq!(entries[1].1.len(), 2);
        let total: u64 = entries[1].1.iter().map(|(_, s)| s).sum();
        assert_eq!(total, 30);

        // has_quant_name should identify the right files.
        assert!(has_quant_name("Qwen3-4B-Q4_K_M.gguf", "Q4_K_M"));
        assert!(!has_quant_name("Qwen3-4B-Q4_K_M.gguf", "Q8_0"));

        // local_files_in should return all GGUFs in the repo dir.
        let files = local_files_in(&q3, &q3);
        assert_eq!(files.len(), 2);

        fs::remove_dir_all(&tmp).ok();
    }
}
