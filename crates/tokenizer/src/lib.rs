//! Tokenizers built from the vocabulary stored in a GGUF file.
//!
//! Two families cover most open models:
//! * byte-level BPE (`tokenizer.ggml.model = "gpt2"`): Qwen, Llama 3, Granite, OLMoE, DeepSeek...
//! * SentencePiece (`"llama"`): Llama 2, Mistral, Mixtral, TinyLlama...
//!
//! The behaviour follows llama.cpp so token ids match it exactly; the test suite
//! checks this against the reference vocabularies shipped with llama.cpp.

use fancy_regex::Regex;
use std::collections::{BinaryHeap, HashMap};
use tubali_core::gguf::{Gguf, Value};

pub type Token = u32;

#[derive(Debug)]
pub struct Error(pub String);
impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}
impl std::error::Error for Error {}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TokenType {
    Normal,
    Unknown,
    Control,
    UserDefined,
    Unused,
    Byte,
}

impl TokenType {
    fn from_i64(v: i64) -> TokenType {
        match v {
            2 => TokenType::Unknown,
            3 => TokenType::Control,
            4 => TokenType::UserDefined,
            5 => TokenType::Unused,
            6 => TokenType::Byte,
            _ => TokenType::Normal,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Model {
    Bpe,
    Spm,
}

#[derive(Clone)]
pub struct Tokenizer {
    model: Model,
    pre_name: String,
    tokens: Vec<String>,
    types: Vec<TokenType>,
    scores: Vec<f32>,
    to_id: HashMap<String, Token>,
    ranks: HashMap<(String, String), u32>,
    pre: Vec<Regex>,
    ignore_merges: bool,
    /// Byte-level BPE maps each byte to a printable character first; Gemma 4's BPE works on
    /// the UTF-8 text itself, with spaces written as U+2581 and `<0xXX>` tokens for bytes
    /// no merge covers.
    byte_level: bool,
    /// Special tokens to split on, longest first: (text, id, always_parsed)
    specials: Vec<(String, Token, bool)>,
    pub bos: Option<Token>,
    pub eos: Option<Token>,
    pub add_bos: bool,
    pub add_eos: bool,
    add_space_prefix: bool,
    eog: Vec<Token>,
    byte_dec: HashMap<char, u8>,
    byte_enc: [char; 256],
    spm_byte_tokens: [Option<Token>; 256],
    pub chat_template: Option<String>,
    /// How a reranker wants a query and a document laid out (`{query}`, `{document}`).
    pub rerank_template: Option<String>,
}

fn byte_encoder() -> [char; 256] {
    let mut bs: Vec<u32> = (33..=126).chain(161..=172).chain(174..=255).collect();
    let mut cs = bs.clone();
    let mut n = 0;
    for b in 0..256u32 {
        if !bs.contains(&b) {
            bs.push(b);
            cs.push(256 + n);
            n += 1;
        }
    }
    let mut out = ['\0'; 256];
    for (b, c) in bs.iter().zip(cs) {
        out[*b as usize] = char::from_u32(c).unwrap();
    }
    out
}

const GPT2: &str = r"'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+";
const LLAMA3: &str = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";
const QWEN2: &str =
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";
/// tiktoken's o200k (gpt-4o, gpt-oss): words split on case, contractions attached.
const O200K: &str = r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+";

/// Pre-tokenizer regexes for a `tokenizer.ggml.pre` value (applied one after the other).
fn pre_regexes(pre: &str) -> Result<Vec<&'static str>, Error> {
    Ok(match pre {
        "llama3" | "llama-v3" | "llama-bpe" | "dbrx" | "smaug-bpe" | "chatglm-bpe" | "falcon3" => vec![LLAMA3],
        "qwen2" | "qwen35" | "stablelm2" | "hunyuan" | "megrez" | "deepseek-r1-qwen" => vec![QWEN2],
        "gpt-4o" | "llama4" => vec![O200K],
        // SentencePiece-style BPE: only runs of newlines are split off
        "gemma4" => vec![r"[^\n]+|\n+"],
        "gpt-2" | "gpt2" | "mpt" | "olmo" | "jais" | "trillion" | "granite-docling" | "phi-2" => vec![GPT2],
        "starcoder" | "refact" | "command-r" | "smollm" | "codeshell" | "exaone" | "minerva-7b" => {
            vec![r"\p{N}", GPT2]
        }
        "falcon" => vec![r"[\p{P}\$\+<=>\^~\|`]+", GPT2, r"[0-9][0-9][0-9]"],
        "default" | "" => vec![r"[\p{P}\$\+<=>\^~\|]+", GPT2, r"\p{N}+", r"[0-9][0-9][0-9]"],
        other => return Err(Error(format!("pre-tokenizer '{other}' is not supported yet"))),
    })
}

/// Split `text` with each regex in turn; unmatched stretches are kept as pieces too.
fn regex_split(text: &str, regexes: &[Regex]) -> Vec<(usize, usize)> {
    let mut pieces = vec![(0usize, text.len())];
    for re in regexes {
        let mut next = Vec::with_capacity(pieces.len() * 2);
        for &(a, b) in &pieces {
            let s = &text[a..b];
            let mut last = 0;
            let mut pos = 0;
            while pos <= s.len() {
                let m = match re.find_from_pos(s, pos) {
                    Ok(Some(m)) => m,
                    _ => break,
                };
                if m.end() == m.start() {
                    // empty match: step over one character
                    pos = m.end() + s[m.end()..].chars().next().map_or(1, |c| c.len_utf8());
                    continue;
                }
                if m.start() > last {
                    next.push((a + last, a + m.start()));
                }
                next.push((a + m.start(), a + m.end()));
                last = m.end();
                pos = m.end();
            }
            if last < s.len() {
                next.push((a + last, b));
            }
        }
        pieces = next;
    }
    pieces
}

#[derive(PartialEq, Eq)]
struct Bigram {
    // ordering: lower rank first, then leftmost first (BinaryHeap is a max-heap)
    key: (std::cmp::Reverse<u32>, std::cmp::Reverse<usize>),
    left: usize,
    right: usize,
    size: usize,
}
impl Ord for Bigram {
    fn cmp(&self, o: &Self) -> std::cmp::Ordering {
        self.key.cmp(&o.key)
    }
}
impl PartialOrd for Bigram {
    fn partial_cmp(&self, o: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(o))
    }
}

struct SpmBigram {
    score: f32,
    left: usize,
    right: usize,
    size: usize,
}
impl PartialEq for SpmBigram {
    fn eq(&self, o: &Self) -> bool {
        self.score == o.score && self.left == o.left
    }
}
impl Eq for SpmBigram {}
impl Ord for SpmBigram {
    fn cmp(&self, o: &Self) -> std::cmp::Ordering {
        // highest score first, then leftmost first
        self.score.partial_cmp(&o.score).unwrap_or(std::cmp::Ordering::Equal).then(o.left.cmp(&self.left))
    }
}
impl PartialOrd for SpmBigram {
    fn partial_cmp(&self, o: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(o))
    }
}

#[derive(Clone, Copy)]
struct Sym {
    start: usize,
    len: usize,
    prev: isize,
    next: isize,
}

const EOG_NAMES: &[&str] = &[
    "<|eot_id|>",
    "<|eot|>",
    "<|im_end|>",
    "<|end|>",
    "<|return|>",
    "<|call|>",
    "<end_of_turn>",
    "<|endoftext|>",
    "<|eom_id|>",
    "<EOT>",
    "_<EOT>",
    "<|end_of_text|>",
    "<end_of_utterance>",
    "<｜end▁of▁sentence｜>",
    // Gemma 4: the end of a turn, and the model waiting for a tool's answer after a call
    "<turn|>",
    "<|tool_response>",
];

impl Tokenizer {
    pub fn from_gguf(g: &Gguf) -> Result<Tokenizer, Error> {
        let model_name = g.get_str("tokenizer.ggml.model").unwrap_or("");
        let model = match model_name {
            "gpt2" | "gemma4" => Model::Bpe,
            "llama" => Model::Spm,
            other => return Err(Error(format!("tokenizer model '{other}' is not supported yet"))),
        };
        let byte_level = model_name != "gemma4";
        let tokens: Vec<String> = g
            .get_arr("tokenizer.ggml.tokens")
            .ok_or_else(|| Error("the model has no vocabulary".into()))?
            .iter()
            .map(|v| v.as_str().unwrap_or("").to_string())
            .collect();
        let n = tokens.len();
        let mut types: Vec<TokenType> = match g.get_arr("tokenizer.ggml.token_type") {
            Some(a) => a.iter().map(|v| TokenType::from_i64(v.as_i64().unwrap_or(1))).collect(),
            None => vec![TokenType::Normal; n],
        };
        // gpt-oss (harmony): its structure tokens are part of the text the client parses, so
        // they are always written out, as llama.cpp does
        for (i, t) in tokens.iter().enumerate() {
            if matches!(t.as_str(), "<|channel|>" | "<|message|>" | "<|start|>" | "<|constrain|>") {
                if let Some(ty) = types.get_mut(i) {
                    *ty = TokenType::UserDefined;
                }
            }
        }
        let scores: Vec<f32> = match g.get_arr("tokenizer.ggml.scores") {
            Some(a) => a.iter().map(|v| v.as_f64().unwrap_or(0.0) as f32).collect(),
            None => vec![0.0; n],
        };
        if types.len() != n || scores.len() != n {
            return Err(Error("vocabulary arrays have different lengths".into()));
        }
        let mut to_id = HashMap::with_capacity(n);
        for (i, t) in tokens.iter().enumerate() {
            to_id.entry(t.clone()).or_insert(i as Token);
        }
        let mut ranks = HashMap::new();
        if let Some(m) = g.get_arr("tokenizer.ggml.merges") {
            ranks.reserve(m.len());
            for (i, v) in m.iter().enumerate() {
                let s = v.as_str().unwrap_or("");
                let sep = s.char_indices().skip(1).find(|&(_, c)| c == ' ').map(|(p, _)| p);
                let (l, r) = match sep {
                    Some(p) => (s[..p].to_string(), s[p + 1..].to_string()),
                    None => (s.to_string(), String::new()),
                };
                ranks.entry((l, r)).or_insert(i as u32);
            }
        }
        let pre_name = if byte_level {
            g.get_str("tokenizer.ggml.pre").unwrap_or("default").to_string()
        } else {
            "gemma4".to_string()
        };
        let pre = if model == Model::Bpe {
            pre_regexes(&pre_name)?
                .into_iter()
                .map(|r| Regex::new(r).map_err(|e| Error(format!("bad regex: {e}"))))
                .collect::<Result<Vec<_>, _>>()?
        } else {
            Vec::new()
        };
        let ignore_merges = matches!(pre_name.as_str(), "llama3" | "llama-v3" | "llama-bpe" | "falcon3");
        let get_id = |k: &str| g.get_u64(k).map(|v| v as Token).filter(|&v| (v as usize) < n);
        let bos = get_id("tokenizer.ggml.bos_token_id");
        let eos = get_id("tokenizer.ggml.eos_token_id");
        // llama.cpp always adds Gemma 4's BOS, whatever the file says
        let add_bos = !byte_level || g.get_bool("tokenizer.ggml.add_bos_token").unwrap_or(model == Model::Spm);
        let add_eos = g.get_bool("tokenizer.ggml.add_eos_token").unwrap_or(false);
        let add_space_prefix = g.get_bool("tokenizer.ggml.add_space_prefix").unwrap_or(model == Model::Spm);

        let mut eog: Vec<Token> = Vec::new();
        for k in ["tokenizer.ggml.eos_token_id", "tokenizer.ggml.eot_token_id", "tokenizer.ggml.eom_token_id"] {
            if let Some(t) = get_id(k) {
                eog.push(t);
            }
        }
        for name in EOG_NAMES {
            if let Some(&t) = to_id.get(*name) {
                if !eog.contains(&t) {
                    eog.push(t);
                }
            }
        }
        // harmony: "<|end|>" closes one message (the reasoning, say) but not the turn, which
        // ends with "<|return|>" or "<|call|>"
        if to_id.contains_key("<|return|>") && to_id.contains_key("<|call|>") {
            if let Some(&end) = to_id.get("<|end|>") {
                eog.retain(|&t| t != end);
            }
        }

        let mut specials: Vec<(String, Token, bool)> = tokens
            .iter()
            .enumerate()
            .filter(|(i, t)| {
                !t.is_empty() && matches!(types[*i], TokenType::Control | TokenType::UserDefined | TokenType::Unknown)
            })
            .map(|(i, t)| (t.clone(), i as Token, types[i] == TokenType::UserDefined))
            .collect();
        specials.sort_by(|a, b| b.0.len().cmp(&a.0.len()).then(a.1.cmp(&b.1)));

        let byte_enc = byte_encoder();
        let byte_dec = byte_enc.iter().enumerate().map(|(b, &c)| (c, b as u8)).collect();
        let mut spm_byte_tokens = [None; 256];
        if model == Model::Spm || !byte_level {
            for (b, slot) in spm_byte_tokens.iter_mut().enumerate() {
                *slot = to_id.get(&format!("<0x{b:02X}>")).copied();
            }
        }
        Ok(Tokenizer {
            model,
            pre_name,
            tokens,
            types,
            scores,
            to_id,
            ranks,
            pre,
            ignore_merges,
            byte_level,
            specials,
            bos,
            eos,
            add_bos,
            add_eos,
            add_space_prefix,
            eog,
            byte_dec,
            byte_enc,
            spm_byte_tokens,
            chat_template: g.get_str("tokenizer.chat_template").map(str::to_string),
            rerank_template: g.get_str("tokenizer.chat_template.rerank").map(str::to_string),
        })
    }

    pub fn model(&self) -> Model {
        self.model
    }
    pub fn pre_name(&self) -> &str {
        &self.pre_name
    }
    pub fn vocab_size(&self) -> usize {
        self.tokens.len()
    }
    pub fn token_text(&self, t: Token) -> Option<&str> {
        self.tokens.get(t as usize).map(String::as_str)
    }
    pub fn token_id(&self, s: &str) -> Option<Token> {
        self.to_id.get(s).copied()
    }
    pub fn is_eog(&self, t: Token) -> bool {
        self.eog.contains(&t)
    }
    pub fn eog_tokens(&self) -> &[Token] {
        &self.eog
    }
    pub fn token_type(&self, t: Token) -> TokenType {
        self.types.get(t as usize).copied().unwrap_or(TokenType::Normal)
    }

    /// Tokenize `text`. `add_special` adds BOS/EOS as the model asks; `parse_special`
    /// turns control-token text such as `<|im_start|>` into the control token.
    pub fn encode(&self, text: &str, add_special: bool, parse_special: bool) -> Vec<Token> {
        enum Frag<'a> {
            Text(&'a str),
            Tok(Token),
        }
        let mut frags: Vec<Frag> = if text.is_empty() { vec![] } else { vec![Frag::Text(text)] };
        for (s, id, always) in &self.specials {
            if !parse_special && !always {
                continue;
            }
            if !frags.iter().any(|f| matches!(f, Frag::Text(t) if t.contains(s.as_str()))) {
                continue;
            }
            let mut next = Vec::with_capacity(frags.len() + 2);
            for f in frags {
                match f {
                    Frag::Text(mut t) => {
                        while let Some(p) = t.find(s.as_str()) {
                            if p > 0 {
                                next.push(Frag::Text(&t[..p]));
                            }
                            next.push(Frag::Tok(*id));
                            t = &t[p + s.len()..];
                        }
                        if !t.is_empty() {
                            next.push(Frag::Text(t));
                        }
                    }
                    tok => next.push(tok),
                }
            }
            frags = next;
        }

        let mut out = Vec::new();
        if add_special && self.add_bos {
            if let Some(b) = self.bos {
                out.push(b);
            }
        }
        match self.model {
            Model::Bpe => {
                for f in &frags {
                    match f {
                        Frag::Text(t) => self.bpe_encode(t, &mut out),
                        Frag::Tok(id) => out.push(*id),
                    }
                }
            }
            Model::Spm => {
                let mut prepend = self.add_space_prefix;
                for f in &frags {
                    match f {
                        Frag::Text(t) => {
                            let mut s = String::with_capacity(t.len() + 3);
                            if prepend {
                                s.push('\u{2581}');
                            }
                            for c in t.chars() {
                                s.push(if c == ' ' { '\u{2581}' } else { c });
                            }
                            self.spm_encode(&s, &mut out);
                            prepend = false;
                        }
                        Frag::Tok(id) => {
                            out.push(*id);
                            prepend = self.add_space_prefix;
                        }
                    }
                }
            }
        }
        if add_special && self.add_eos {
            if let Some(e) = self.eos {
                out.push(e);
            }
        }
        out
    }

    fn bpe_encode(&self, text: &str, out: &mut Vec<Token>) {
        if !self.byte_level {
            let text = text.replace(' ', "\u{2581}");
            for (a, b) in regex_split(&text, &self.pre) {
                let word = &text[a..b];
                // a run of newlines that is a token stays whole (llama.cpp's Gemma 4 fix)
                if word.bytes().all(|c| c == b'\n') {
                    if let Some(&t) = self.to_id.get(word) {
                        out.push(t);
                        continue;
                    }
                }
                self.bpe_word(word, out);
            }
            return;
        }
        for (a, b) in regex_split(text, &self.pre) {
            let word: String = text[a..b].bytes().map(|x| self.byte_enc[x as usize]).collect();
            self.bpe_word(&word, out);
        }
    }

    fn bpe_word(&self, word: &str, out: &mut Vec<Token>) {
        if self.ignore_merges {
            if let Some(&t) = self.to_id.get(word) {
                out.push(t);
                return;
            }
        }
        let mut syms: Vec<Sym> = Vec::with_capacity(word.len());
        for (i, (p, c)) in word.char_indices().enumerate() {
            let len = c.len_utf8();
            syms.push(Sym {
                start: p,
                len,
                prev: i as isize - 1,
                next: if p + len == word.len() { -1 } else { i as isize + 1 },
            });
        }
        let mut heap = BinaryHeap::new();
        let push = |heap: &mut BinaryHeap<Bigram>, syms: &[Sym], l: isize, r: isize| {
            if l < 0 || r < 0 {
                return;
            }
            let (ls, rs) = (syms[l as usize], syms[r as usize]);
            let lt = &word[ls.start..ls.start + ls.len];
            let rt = &word[rs.start..rs.start + rs.len];
            if let Some(&rank) = self.ranks.get(&(lt.to_string(), rt.to_string())) {
                heap.push(Bigram {
                    key: (std::cmp::Reverse(rank), std::cmp::Reverse(l as usize)),
                    left: l as usize,
                    right: r as usize,
                    size: ls.len + rs.len,
                });
            }
        };
        for i in 1..syms.len() {
            push(&mut heap, &syms, i as isize - 1, i as isize);
        }
        while let Some(bg) = heap.pop() {
            let (l, r) = (syms[bg.left], syms[bg.right]);
            if l.len == 0 || r.len == 0 || l.len + r.len != bg.size {
                continue;
            }
            syms[bg.left].len += r.len;
            syms[bg.right].len = 0;
            syms[bg.left].next = r.next;
            if r.next >= 0 {
                syms[r.next as usize].prev = bg.left as isize;
            }
            let lp = syms[bg.left].prev;
            push(&mut heap, &syms, lp, bg.left as isize);
            let ln = syms[bg.left].next;
            push(&mut heap, &syms, bg.left as isize, ln);
        }
        let mut i: isize = if syms.is_empty() { -1 } else { 0 };
        while i >= 0 {
            let s = syms[i as usize];
            if s.len > 0 {
                let t = &word[s.start..s.start + s.len];
                match self.to_id.get(t) {
                    Some(&id) => out.push(id),
                    None if !self.byte_level => {
                        // no token for it: its bytes as <0xXX> tokens
                        for b in t.bytes() {
                            if let Some(id) = self.spm_byte_tokens[b as usize] {
                                out.push(id);
                            }
                        }
                    }
                    None => {
                        // unknown merge result: fall back to single characters
                        for c in t.chars() {
                            if let Some(&id) = self.to_id.get(c.encode_utf8(&mut [0; 4]) as &str) {
                                out.push(id);
                            }
                        }
                    }
                }
            }
            i = s.next;
        }
    }

    fn spm_encode(&self, text: &str, out: &mut Vec<Token>) {
        let mut syms: Vec<Sym> = Vec::with_capacity(text.len());
        for (i, (p, c)) in text.char_indices().enumerate() {
            let len = c.len_utf8();
            syms.push(Sym {
                start: p,
                len,
                prev: i as isize - 1,
                next: if p + len == text.len() { -1 } else { i as isize + 1 },
            });
        }
        let mut heap = BinaryHeap::new();
        let mut rev_merge: HashMap<String, (usize, usize)> = HashMap::new();
        let try_add = |heap: &mut BinaryHeap<SpmBigram>,
                       rev: &mut HashMap<String, (usize, usize)>,
                       syms: &[Sym],
                       l: isize,
                       r: isize| {
            if l < 0 || r < 0 {
                return;
            }
            let (ls, rs) = (syms[l as usize], syms[r as usize]);
            let t = &text[ls.start..rs.start + rs.len];
            if let Some(&id) = self.to_id.get(t) {
                heap.push(SpmBigram {
                    score: self.scores[id as usize],
                    left: l as usize,
                    right: r as usize,
                    size: t.len(),
                });
                rev.insert(t.to_string(), (l as usize, r as usize));
            }
        };
        for i in 1..syms.len() {
            try_add(&mut heap, &mut rev_merge, &syms, i as isize - 1, i as isize);
        }
        while let Some(bg) = heap.pop() {
            let (l, r) = (syms[bg.left], syms[bg.right]);
            if l.len == 0 || r.len == 0 || l.len + r.len != bg.size {
                continue;
            }
            syms[bg.left].len += r.len;
            syms[bg.right].len = 0;
            syms[bg.left].next = r.next;
            if r.next >= 0 {
                syms[r.next as usize].prev = bg.left as isize;
            }
            let lp = syms[bg.left].prev;
            try_add(&mut heap, &mut rev_merge, &syms, lp, bg.left as isize);
            let ln = syms[bg.left].next;
            try_add(&mut heap, &mut rev_merge, &syms, bg.left as isize, ln);
        }
        let mut i: isize = if syms.is_empty() { -1 } else { 0 };
        while i >= 0 {
            let s = syms[i as usize];
            self.spm_resegment(text, s.start, s.len, &rev_merge, &syms, out);
            i = s.next;
        }
    }

    fn spm_resegment(
        &self,
        text: &str,
        start: usize,
        len: usize,
        rev: &HashMap<String, (usize, usize)>,
        syms: &[Sym],
        out: &mut Vec<Token>,
    ) {
        if len == 0 {
            return;
        }
        let t = &text[start..start + len];
        if let Some(&id) = self.to_id.get(t) {
            out.push(id);
            return;
        }
        if let Some(&(l, r)) = rev.get(t) {
            let ls = syms[l].start;
            let rs = syms[r].start;
            if ls == start && rs > start && rs < start + len {
                self.spm_resegment(text, start, rs - start, rev, syms, out);
                self.spm_resegment(text, rs, start + len - rs, rev, syms, out);
                return;
            }
        }
        for b in t.bytes() {
            if let Some(id) = self.spm_byte_tokens[b as usize] {
                out.push(id);
            }
        }
    }

    /// Bytes a token stands for. Control tokens produce nothing unless `special` is set.
    pub fn token_bytes(&self, t: Token, special: bool) -> Vec<u8> {
        let Some(text) = self.tokens.get(t as usize) else { return Vec::new() };
        match self.types[t as usize] {
            TokenType::Control | TokenType::Unknown | TokenType::Unused => {
                if special {
                    text.as_bytes().to_vec()
                } else {
                    Vec::new()
                }
            }
            TokenType::UserDefined => text.as_bytes().to_vec(),
            TokenType::Byte if self.model == Model::Spm || !self.byte_level => {
                let hex = text.trim_start_matches("<0x").trim_end_matches('>');
                u8::from_str_radix(hex, 16).map(|b| vec![b]).unwrap_or_default()
            }
            _ => match self.model {
                Model::Bpe if self.byte_level => text.chars().filter_map(|c| self.byte_dec.get(&c).copied()).collect(),
                _ => text.replace('\u{2581}', " ").into_bytes(),
            },
        }
    }

    /// Decode a whole sequence to text (invalid UTF-8 is replaced).
    pub fn decode(&self, toks: &[Token], special: bool) -> String {
        let mut bytes = Vec::new();
        for &t in toks {
            bytes.extend(self.token_bytes(t, special));
        }
        if self.model == Model::Spm && self.add_space_prefix && bytes.first() == Some(&b' ') {
            bytes.remove(0);
        }
        String::from_utf8_lossy(&bytes).into_owned()
    }
}

/// Turns a stream of tokens into text pieces that are always valid UTF-8,
/// holding back bytes of a character that is split across tokens.
pub struct StreamDecoder {
    pending: Vec<u8>,
    first: bool,
    strip_first_space: bool,
    special: bool,
}

impl StreamDecoder {
    pub fn new(tok: &Tokenizer, special: bool) -> StreamDecoder {
        StreamDecoder {
            pending: Vec::new(),
            first: true,
            strip_first_space: tok.model == Model::Spm && tok.add_space_prefix,
            special,
        }
    }

    pub fn push(&mut self, tok: &Tokenizer, t: Token) -> String {
        let mut b = tok.token_bytes(t, self.special);
        if self.first && !b.is_empty() {
            if self.strip_first_space && b.first() == Some(&b' ') {
                b.remove(0);
            }
            self.first = false;
        }
        self.pending.extend(b);
        let valid = match std::str::from_utf8(&self.pending) {
            Ok(_) => self.pending.len(),
            Err(e) => {
                if e.error_len().is_some() {
                    // invalid bytes that will never complete: flush lossily
                    self.pending.len()
                } else {
                    e.valid_up_to()
                }
            }
        };
        let out: Vec<u8> = self.pending.drain(..valid).collect();
        String::from_utf8_lossy(&out).into_owned()
    }

    pub fn finish(&mut self) -> String {
        let out = String::from_utf8_lossy(&self.pending).into_owned();
        self.pending.clear();
        out
    }
}

/// Convenience used by tests and tools: open a GGUF and build its tokenizer.
pub fn from_file(path: &std::path::Path) -> Result<Tokenizer, Error> {
    let g = Gguf::open(path).map_err(|e| Error(e.to_string()))?;
    Tokenizer::from_gguf(&g)
}

#[allow(dead_code)]
fn _value_is_used(v: &Value) -> bool {
    matches!(v, Value::Str(_))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    fn vocab_dir() -> Option<PathBuf> {
        let d = std::env::var("TUBALI_VOCAB_DIR")
            .map(PathBuf::from)
            .unwrap_or_else(|_| PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../../refs/llama.cpp/models"));
        d.exists().then_some(d)
    }

    fn check_vocab(name: &str) -> (usize, usize) {
        let Some(dir) = vocab_dir() else { return (0, 0) };
        let path = dir.join(format!("ggml-vocab-{name}.gguf"));
        if !path.exists() {
            return (0, 0);
        }
        let tok = from_file(&path).unwrap_or_else(|e| panic!("{name}: {e}"));
        // Normalize line endings so the split pattern works on Windows (CRLF) and Unix (LF).
        let inp_raw = std::fs::read_to_string(dir.join(format!("ggml-vocab-{name}.gguf.inp"))).unwrap();
        let inp = inp_raw.replace("\r\n", "\n");
        let outp_raw = std::fs::read_to_string(dir.join(format!("ggml-vocab-{name}.gguf.out"))).unwrap();
        let outp = outp_raw.replace("\r\n", "\n");
        let mut cases: Vec<&str> = inp.split("\n__ggml_vocab_test__\n").collect();
        if cases.last() == Some(&"") {
            cases.pop();
        }
        let expected: Vec<&str> = outp.lines().collect();
        assert_eq!(cases.len(), expected.len(), "{name}: case count");
        let mut ok = 0;
        for (i, case) in cases.iter().enumerate() {
            let want: Vec<Token> = expected[i].split_whitespace().map(|s| s.parse().unwrap()).collect();
            let got = tok.encode(case, false, false);
            if got == want {
                ok += 1;
            } else {
                eprintln!("{name} case {i} {case:?}\n  want {want:?}\n  got  {got:?}");
            }
        }
        (ok, cases.len())
    }

    #[test]
    fn reference_vocabularies() {
        let mut total_ok = 0;
        let mut total = 0;
        for name in
            ["qwen2", "llama-bpe", "llama-spm", "gpt-2", "refact", "starcoder", "phi-3", "falcon", "mpt", "command-r"]
        {
            let (ok, n) = check_vocab(name);
            eprintln!("{name}: {ok}/{n}");
            total_ok += ok;
            total += n;
            assert_eq!(ok, n, "{name}: {ok}/{n} cases match llama.cpp");
        }
        eprintln!("total {total_ok}/{total}");
    }

    #[test]
    fn round_trip_and_streaming() {
        let Some(dir) = vocab_dir() else { return };
        for name in ["qwen2", "llama-spm"] {
            let tok = from_file(&dir.join(format!("ggml-vocab-{name}.gguf"))).unwrap();
            let text = "Hello world! Ẓ ɐ — 日本語 🦙 tab\tnewline\n  spaces";
            let ids = tok.encode(text, false, false);
            assert_eq!(tok.decode(&ids, false), text, "{name}");
            let mut sd = StreamDecoder::new(&tok, false);
            let mut s = String::new();
            for &t in &ids {
                s += &sd.push(&tok, t);
            }
            s += &sd.finish();
            assert_eq!(s, text, "{name} streaming");
        }
    }

    #[test]
    fn special_tokens_are_parsed_only_when_asked() {
        let Some(dir) = vocab_dir() else { return };
        let tok = from_file(&dir.join("ggml-vocab-qwen2.gguf")).unwrap();
        let s = "<|im_start|>user\nhi<|im_end|>";
        let a = tok.encode(s, false, true);
        let b = tok.encode(s, false, false);
        assert_eq!(a[0], tok.token_id("<|im_start|>").unwrap());
        assert!(a.len() < b.len());
        assert!(tok.is_eog(tok.token_id("<|im_end|>").unwrap()));
    }

    #[test]
    fn o200k_splits_like_tiktoken() {
        // expected pieces from Python's `regex` module with tiktoken's o200k pattern
        let re = vec![Regex::new(O200K).unwrap()];
        let cases: &[(&str, &[&str])] = &[
            (
                "Hello World's CamelCaseHTTPServer 1234567 /usr/bin/env\n\n  indented\tTAB I'M HERE",
                &[
                    "Hello",
                    " World's",
                    " Camel",
                    "Case",
                    "HTTPServer",
                    " ",
                    "123",
                    "456",
                    "7",
                    " /",
                    "usr",
                    "/bin",
                    "/env",
                    "\n\n",
                    " ",
                    " indented",
                    "\tTAB",
                    " I'M",
                    " HERE",
                ],
            ),
            (
                "naïve café — ÉCOLE 東京 x²+y² 3.14159 ",
                &["naïve", " café", " —", " ÉCOLE", " 東京", " x", "²", "+y", "²", " ", "3", ".", "141", "59", " "],
            ),
            (
                "<|start|>user<|message|>Hi!!  How're   you?\r\n",
                &[
                    "<|", "start", "|>", "user", "<|", "message", "|>", "Hi", "!!", " ", " How're", "  ", " you",
                    "?\r\n",
                ],
            ),
        ];
        for (text, want) in cases {
            let got: Vec<&str> = regex_split(text, &re).into_iter().map(|(a, b)| &text[a..b]).collect();
            assert_eq!(&got, want, "{text:?}");
        }
    }
}
