//! Constrained generation: grammars in GBNF (the format llama.cpp uses), a recognizer
//! that runs them over bytes, and the tokens that may come next.
//!
//! A grammar is a set of rules; each rule has alternatives; each alternative is a list
//! of byte sets and rule references. The recognizer keeps every way the output so far
//! can be read as a set of stacks of positions in the rules, like llama.cpp's. Stacks are
//! interned (shared tails, one id per distinct stack) and so are sets of stacks, and every
//! (set, byte) step is remembered: after a few tokens the recognizer is mostly a table
//! lookup per byte.
//!
//! Choosing a token checks the likeliest candidates one by one; only when none fits does
//! it work out the full set of allowed tokens, walking a trie of the vocabulary.

use std::collections::HashMap;
use std::hash::{BuildHasherDefault, Hasher};
use std::sync::Arc;

/// A fast hasher for small integer keys.
#[derive(Default)]
pub struct Fx(u64);
impl Hasher for Fx {
    fn finish(&self) -> u64 {
        self.0
    }
    fn write(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.0 = (self.0.rotate_left(5) ^ b as u64).wrapping_mul(0x51_7c_c1_b7_27_22_0a_95);
        }
    }
    fn write_u8(&mut self, i: u8) {
        self.0 = (self.0.rotate_left(5) ^ i as u64).wrapping_mul(0x51_7c_c1_b7_27_22_0a_95);
    }
    fn write_u32(&mut self, i: u32) {
        self.0 = (self.0.rotate_left(5) ^ i as u64).wrapping_mul(0x51_7c_c1_b7_27_22_0a_95);
    }
    fn write_u64(&mut self, i: u64) {
        self.0 = (self.0.rotate_left(5) ^ i).wrapping_mul(0x51_7c_c1_b7_27_22_0a_95);
    }
    fn write_usize(&mut self, i: usize) {
        self.write_u64(i as u64)
    }
}
pub type FxMap<K, V> = HashMap<K, V, BuildHasherDefault<Fx>>;

/// 256 bits: which bytes a set matches.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Default, Debug)]
pub struct ByteSet([u64; 4]);

impl ByteSet {
    pub fn add(&mut self, b: u8) {
        self.0[(b >> 6) as usize] |= 1 << (b & 63);
    }
    pub fn add_range(&mut self, lo: u8, hi: u8) {
        for b in lo..=hi {
            self.add(b);
        }
    }
    pub fn remove(&mut self, b: u8) {
        self.0[(b >> 6) as usize] &= !(1u64 << (b & 63));
    }
    pub fn has(&self, b: u8) -> bool {
        self.0[(b >> 6) as usize] >> (b & 63) & 1 != 0
    }
    pub fn invert(&mut self) {
        for w in &mut self.0 {
            *w = !*w;
        }
    }
    pub fn byte(b: u8) -> ByteSet {
        let mut s = ByteSet::default();
        s.add(b);
        s
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Elem {
    Set(u32),
    Ref(u32),
    End,
}

/// A compiled grammar.
#[derive(Debug)]
pub struct Grammar {
    elems: Vec<Elem>,
    sets: Vec<ByteSet>,
    /// For each rule, where its alternatives start in `elems`.
    alts: Vec<Vec<u32>>,
    names: Vec<String>,
    root: u32,
}

/// One part of a rule body while it is being built.
#[derive(Clone, Debug)]
pub enum Item {
    Set(ByteSet),
    Rule(String),
}

/// Builds a grammar rule by rule; repetitions and groups become helper rules.
#[derive(Default)]
pub struct Builder {
    rules: Vec<(String, Vec<Vec<Item>>)>,
    index: HashMap<String, usize>,
    fresh: usize,
}

impl Builder {
    pub fn new() -> Builder {
        Builder::default()
    }

    /// Define (or redefine) `name` with these alternatives.
    pub fn rule(&mut self, name: &str, alts: Vec<Vec<Item>>) {
        match self.index.get(name) {
            Some(&i) => self.rules[i].1 = alts,
            None => {
                self.index.insert(name.to_string(), self.rules.len());
                self.rules.push((name.to_string(), alts));
            }
        }
    }

    pub fn has(&self, name: &str) -> bool {
        self.index.contains_key(name)
    }

    /// A new rule with a name made from `hint`, returning the name.
    pub fn helper(&mut self, hint: &str, alts: Vec<Vec<Item>>) -> String {
        let mut name;
        loop {
            self.fresh += 1;
            name = format!("{hint}-{}", self.fresh);
            if !self.has(&name) {
                break;
            }
        }
        self.rule(&name, alts);
        name
    }

    /// Items matching `seq` repeated between `min` and `max` times (`None`: no limit).
    pub fn repeat(&mut self, hint: &str, seq: Vec<Item>, min: usize, max: Option<usize>) -> Vec<Item> {
        let mut out = Vec::new();
        for _ in 0..min {
            out.extend(seq.iter().cloned());
        }
        match max {
            None => {
                // r ::= seq r | (empty)
                let name = self.helper(&format!("{hint}-rep"), vec![]);
                let mut a = seq.clone();
                a.push(Item::Rule(name.clone()));
                self.rule(&name, vec![a, vec![]]);
                out.push(Item::Rule(name));
            }
            Some(max) if max > min => {
                // nested optionals: (seq (seq (...)?)?)?
                let mut inner: Option<String> = None;
                for _ in 0..max - min {
                    let mut a = seq.clone();
                    if let Some(i) = inner.take() {
                        a.push(Item::Rule(i));
                    }
                    inner = Some(self.helper(&format!("{hint}-opt"), vec![a, vec![]]));
                }
                out.push(Item::Rule(inner.unwrap()));
            }
            _ => {}
        }
        out
    }

    pub fn build(&self, root: &str) -> Result<Grammar, String> {
        let root_id = *self.index.get(root).ok_or_else(|| format!("grammar has no rule named {root}"))?;
        let mut g = Grammar {
            elems: Vec::new(),
            sets: Vec::new(),
            alts: vec![Vec::new(); self.rules.len()],
            names: self.rules.iter().map(|r| r.0.clone()).collect(),
            root: root_id as u32,
        };
        let mut set_ids: HashMap<ByteSet, u32> = HashMap::new();
        for (ri, (_, alts)) in self.rules.iter().enumerate() {
            for alt in alts {
                g.alts[ri].push(g.elems.len() as u32);
                for it in alt {
                    let e = match it {
                        Item::Set(s) => {
                            let n = g.sets.len() as u32;
                            Elem::Set(*set_ids.entry(*s).or_insert_with(|| {
                                g.sets.push(*s);
                                n
                            }))
                        }
                        Item::Rule(name) => match self.index.get(name) {
                            Some(&i) => Elem::Ref(i as u32),
                            None => {
                                return Err(format!("rule {} refers to an undefined rule {name}", self.rules[ri].0))
                            }
                        },
                    };
                    g.elems.push(e);
                }
                g.elems.push(Elem::End);
            }
        }
        g.check_left_recursion()?;
        Ok(g)
    }
}

/// The items matching the bytes of `s`.
pub fn lit(s: &str) -> Vec<Item> {
    s.bytes().map(|b| Item::Set(ByteSet::byte(b))).collect()
}

/// The items matching the UTF-8 encodings of code points `lo..=hi`, as alternatives.
pub fn utf8_ranges(lo: u32, hi: u32) -> Vec<Vec<ByteSet>> {
    let mut out = Vec::new();
    utf8_split(lo, hi, &mut out);
    out
}

fn utf8_split(lo: u32, hi: u32, out: &mut Vec<Vec<ByteSet>>) {
    if lo > hi {
        return;
    }
    // split at the encoded-length boundaries and around the surrogates
    for (a, b) in [(0u32, 0x7f), (0x80, 0x7ff), (0x800, 0xd7ff), (0xe000, 0xffff), (0x10000, 0x10ffff)] {
        let (l, h) = (lo.max(a), hi.min(b));
        if l <= h {
            utf8_same_len(l, h, out);
        }
    }
}

fn enc(c: u32) -> Vec<u8> {
    char::from_u32(c).map(|ch| ch.to_string().into_bytes()).unwrap_or_default()
}

fn utf8_same_len(lo: u32, hi: u32, out: &mut Vec<Vec<ByteSet>>) {
    let (a, b) = (enc(lo), enc(hi));
    let n = a.len();
    if n == 1 {
        let mut s = ByteSet::default();
        s.add_range(a[0], b[0]);
        out.push(vec![s]);
        return;
    }
    // split so that each piece is a product of byte ranges
    for i in 1..n {
        let m = (1u32 << (6 * i)) - 1;
        if lo & !m != hi & !m {
            if lo & m != 0 {
                utf8_same_len(lo, lo | m, out);
                utf8_same_len((lo | m) + 1, hi, out);
                return;
            }
            if hi & m != m {
                utf8_same_len(lo, (hi & !m) - 1, out);
                utf8_same_len(hi & !m, hi, out);
                return;
            }
        }
    }
    let mut seq = Vec::with_capacity(n);
    for i in 0..n {
        let mut s = ByteSet::default();
        s.add_range(a[i], b[i]);
        seq.push(s);
    }
    out.push(seq);
}

impl Grammar {
    /// Parse a grammar in GBNF; the start rule is `root`.
    pub fn parse(text: &str) -> Result<Grammar, String> {
        let mut b = Builder::new();
        gbnf::parse(text, &mut b)?;
        b.build("root")
    }

    pub fn rules(&self) -> usize {
        self.alts.len()
    }

    /// Rules that can reach themselves without reading a byte would make the recognizer
    /// loop forever: refuse them.
    fn check_left_recursion(&self) -> Result<(), String> {
        let n = self.alts.len();
        // nullable rules first
        let mut nullable = vec![false; n];
        loop {
            let mut changed = false;
            for r in 0..n {
                if nullable[r] {
                    continue;
                }
                if self.alts[r].iter().any(|&a| self.run_nullable(a as usize, &nullable)) {
                    nullable[r] = true;
                    changed = true;
                }
            }
            if !changed {
                break;
            }
        }
        // edges r -> s when s can start r
        let mut edges = vec![Vec::new(); n];
        for r in 0..n {
            for &a in &self.alts[r] {
                let mut p = a as usize;
                loop {
                    match self.elems[p] {
                        Elem::Ref(s) => {
                            edges[r].push(s as usize);
                            if !nullable[s as usize] {
                                break;
                            }
                        }
                        _ => break,
                    }
                    p += 1;
                }
            }
        }
        // a cycle in that graph is left recursion
        let mut color = vec![0u8; n];
        fn dfs(v: usize, e: &[Vec<usize>], color: &mut [u8]) -> Option<usize> {
            color[v] = 1;
            for &w in &e[v] {
                if color[w] == 1 {
                    return Some(w);
                }
                if color[w] == 0 {
                    if let Some(x) = dfs(w, e, color) {
                        return Some(x);
                    }
                }
            }
            color[v] = 2;
            None
        }
        for v in 0..n {
            if color[v] == 0 {
                if let Some(x) = dfs(v, &edges, &mut color) {
                    return Err(format!("rule {} is left-recursive", self.names[x]));
                }
            }
        }
        Ok(())
    }

    fn run_nullable(&self, mut p: usize, nullable: &[bool]) -> bool {
        loop {
            match self.elems[p] {
                Elem::End => return true,
                Elem::Set(_) => return false,
                Elem::Ref(s) => {
                    if !nullable[s as usize] {
                        return false;
                    }
                }
            }
            p += 1;
        }
    }
}

// ---------------------------------------------------------------- recognizer

/// The empty stack: the whole grammar has been read.
const EMPTY: u32 = 0;
/// The empty set of stacks: no way to read the output.
pub const DEAD: u32 = 0;

/// Interned stacks and stack sets of one grammar, with remembered steps.
pub struct Machine {
    g: Arc<Grammar>,
    /// stack node: (position of its top element, the rest of the stack)
    nodes: Vec<(u32, u32)>,
    node_ids: FxMap<(u32, u32), u32>,
    expanded: FxMap<u32, Box<[u32]>>,
    sets: Vec<Box<[u32]>>,
    set_ids: HashMap<Box<[u32]>, u32, BuildHasherDefault<Fx>>,
    steps: FxMap<(u32, u8), u32>,
    start: u32,
}

impl Machine {
    pub fn new(g: Arc<Grammar>) -> Result<Machine, String> {
        let mut m = Machine {
            g,
            nodes: vec![(u32::MAX, u32::MAX)],
            node_ids: FxMap::default(),
            expanded: FxMap::default(),
            sets: Vec::new(),
            set_ids: Default::default(),
            steps: FxMap::default(),
            start: 0,
        };
        m.intern_set(Vec::new()); // DEAD = 0
                                  // start: every alternative of the root rule
        let mut tops = Vec::new();
        let root = m.g.root as usize;
        for a in m.g.alts[root].clone() {
            if m.g.elems[a as usize] == Elem::End {
                tops.push(EMPTY);
            } else {
                let n = m.push(a, EMPTY);
                m.expand(n, &mut tops, 0)?;
            }
        }
        m.start = m.intern_set(tops);
        Ok(m)
    }

    pub fn start(&self) -> u32 {
        self.start
    }

    fn push(&mut self, pos: u32, parent: u32) -> u32 {
        if let Some(&id) = self.node_ids.get(&(pos, parent)) {
            return id;
        }
        let id = self.nodes.len() as u32;
        self.nodes.push((pos, parent));
        self.node_ids.insert((pos, parent), id);
        id
    }

    fn intern_set(&mut self, mut v: Vec<u32>) -> u32 {
        v.sort_unstable();
        v.dedup();
        let b = v.into_boxed_slice();
        if let Some(&id) = self.set_ids.get(&b) {
            return id;
        }
        let id = self.sets.len() as u32;
        self.sets.push(b.clone());
        self.set_ids.insert(b, id);
        id
    }

    /// The stacks `node` stands for once rule references at its top are opened up: each
    /// has a byte set at its top, or is empty.
    fn expand(&mut self, node: u32, out: &mut Vec<u32>, depth: usize) -> Result<(), String> {
        if node == EMPTY {
            out.push(EMPTY);
            return Ok(());
        }
        if let Some(e) = self.expanded.get(&node) {
            out.extend_from_slice(e);
            return Ok(());
        }
        if depth > 2000 {
            return Err("grammar nests too deeply".into());
        }
        let (pos, parent) = self.nodes[node as usize];
        let mut res = Vec::new();
        match self.g.elems[pos as usize] {
            Elem::Set(_) => res.push(node),
            Elem::Ref(r) => {
                let cont = self.after(pos, parent);
                for a in self.g.alts[r as usize].clone() {
                    if self.g.elems[a as usize] == Elem::End {
                        self.expand(cont, &mut res, depth + 1)?;
                    } else {
                        let n = self.push(a, cont);
                        self.expand(n, &mut res, depth + 1)?;
                    }
                }
            }
            Elem::End => unreachable!("an end marker is never a stack top"),
        }
        res.sort_unstable();
        res.dedup();
        out.extend_from_slice(&res);
        self.expanded.insert(node, res.into_boxed_slice());
        Ok(())
    }

    /// The stack after the element at `pos` (with `parent` below it) has been read.
    fn after(&mut self, pos: u32, parent: u32) -> u32 {
        if self.g.elems[pos as usize + 1] == Elem::End {
            parent
        } else {
            self.push(pos + 1, parent)
        }
    }

    /// The set of stacks after reading byte `b` in set `s`.
    pub fn step(&mut self, s: u32, b: u8) -> u32 {
        if s == DEAD {
            return DEAD;
        }
        if let Some(&n) = self.steps.get(&(s, b)) {
            return n;
        }
        let mut out = Vec::new();
        let stacks = self.sets[s as usize].clone();
        for &node in stacks.iter() {
            if node == EMPTY {
                continue;
            }
            let (pos, parent) = self.nodes[node as usize];
            let Elem::Set(si) = self.g.elems[pos as usize] else { continue };
            if !self.g.sets[si as usize].has(b) {
                continue;
            }
            let next = self.after(pos, parent);
            // expansions were checked when the grammar's stacks were first opened
            if self.expand(next, &mut out, 0).is_err() {
                continue;
            }
        }
        let n = self.intern_set(out);
        self.steps.insert((s, b), n);
        n
    }

    /// Read `bytes` from set `s`.
    pub fn run(&mut self, mut s: u32, bytes: &[u8]) -> u32 {
        for &b in bytes {
            s = self.step(s, b);
            if s == DEAD {
                break;
            }
        }
        s
    }

    /// Whether the output may end in set `s`.
    pub fn accepts(&self, s: u32) -> bool {
        self.sets[s as usize].first() == Some(&EMPTY)
    }

    /// Whether `s` can only end: the grammar is complete and nothing may follow.
    pub fn must_end(&self, s: u32) -> bool {
        &*self.sets[s as usize] == [EMPTY]
    }

    /// Distinct stack sets seen so far (memory use grows with this).
    pub fn states(&self) -> usize {
        self.sets.len()
    }
}

// ---------------------------------------------------------------- vocabulary

/// The bytes of every token, a trie over them, and which tokens end generation.
pub struct Vocab {
    pub bytes: Vec<Box<[u8]>>,
    pub eog: Vec<bool>,
    /// trie nodes: children as (byte, node), tokens ending here
    children: Vec<Vec<(u8, u32)>>,
    ends: Vec<Vec<u32>>,
}

impl Vocab {
    /// `special`: control tokens stand for their text (when the output shows them, as it
    /// does for tool calls); otherwise they stand for nothing and are never allowed.
    pub fn new(tok: &tubali_tokenizer::Tokenizer, special: bool) -> Vocab {
        let n = tok.vocab_size();
        let mut v = Vocab {
            bytes: Vec::with_capacity(n),
            eog: vec![false; n],
            children: vec![Vec::new()],
            ends: vec![Vec::new()],
        };
        for t in 0..n as u32 {
            v.eog[t as usize] = tok.is_eog(t);
            let b = if v.eog[t as usize] { Box::default() } else { tok.token_bytes(t, special).into_boxed_slice() };
            if !b.is_empty() {
                let mut node = 0usize;
                for &c in b.iter() {
                    node = match v.children[node].iter().find(|x| x.0 == c) {
                        Some(&(_, ch)) => ch as usize,
                        None => {
                            let id = v.children.len();
                            v.children.push(Vec::new());
                            v.ends.push(Vec::new());
                            v.children[node].push((c, id as u32));
                            id
                        }
                    };
                }
                v.ends[node].push(t);
            }
            v.bytes.push(b);
        }
        v
    }

    pub fn len(&self) -> usize {
        self.bytes.len()
    }

    pub fn is_empty(&self) -> bool {
        self.bytes.is_empty()
    }
}

/// One request's progress through its grammar.
pub struct Constraint {
    m: Machine,
    vocab: Arc<Vocab>,
    state: u32,
    masks: FxMap<u32, Arc<Vec<u64>>>,
}

impl Constraint {
    pub fn new(g: Arc<Grammar>, vocab: Arc<Vocab>) -> Result<Constraint, String> {
        let m = Machine::new(g)?;
        let state = m.start();
        Ok(Constraint { m, vocab, state, masks: FxMap::default() })
    }

    /// Whether token `t` may come next.
    pub fn allows(&mut self, t: u32) -> bool {
        let t = t as usize;
        if t >= self.vocab.len() {
            return false;
        }
        if self.vocab.eog[t] {
            return self.m.accepts(self.state);
        }
        let b = &self.vocab.bytes[t];
        !b.is_empty() && self.m.run(self.state, b) != DEAD
    }

    /// Every allowed token, as a bitmap.
    pub fn mask(&mut self) -> Arc<Vec<u64>> {
        if let Some(m) = self.masks.get(&self.state) {
            return m.clone();
        }
        let n = self.vocab.len();
        let mut bits = vec![0u64; n.div_ceil(64)];
        let vocab = self.vocab.clone();
        let mut stack: Vec<(u32, u32)> = vec![(0, self.state)];
        while let Some((node, s)) = stack.pop() {
            for &(c, ch) in &vocab.children[node as usize] {
                let s2 = self.m.step(s, c);
                if s2 == DEAD {
                    continue;
                }
                for &t in &vocab.ends[ch as usize] {
                    bits[t as usize / 64] |= 1 << (t % 64);
                }
                if !vocab.children[ch as usize].is_empty() {
                    stack.push((ch, s2));
                }
            }
        }
        if self.m.accepts(self.state) {
            for (t, &e) in vocab.eog.iter().enumerate() {
                if e {
                    bits[t / 64] |= 1 << (t % 64);
                }
            }
        }
        let m = Arc::new(bits);
        if self.masks.len() > 256 {
            self.masks.clear();
        }
        self.masks.insert(self.state, m.clone());
        m
    }

    /// Move past token `t` (which must be allowed).
    pub fn accept(&mut self, t: u32) {
        let t = t as usize;
        if t < self.vocab.len() && !self.vocab.eog[t] {
            let b = self.vocab.bytes[t].clone();
            self.state = self.m.run(self.state, &b);
        }
    }

    /// The output is complete and nothing may follow.
    pub fn must_end(&self) -> bool {
        self.m.must_end(self.state)
    }

    /// The output so far is a complete sentence of the grammar.
    pub fn complete(&self) -> bool {
        self.m.accepts(self.state)
    }

    /// No token at all can follow (the grammar cannot be satisfied from here).
    pub fn dead(&self) -> bool {
        self.state == DEAD
    }
}

impl tubali_engine::sampler::TokenFilter for Constraint {
    fn allows(&mut self, t: u32) -> bool {
        Constraint::allows(self, t)
    }
    fn mask(&mut self) -> Arc<Vec<u64>> {
        Constraint::mask(self)
    }
}

// ---------------------------------------------------------------- GBNF

mod gbnf {
    use super::{utf8_ranges, Builder, ByteSet, Item};

    struct P<'a> {
        s: &'a [u8],
        i: usize,
    }

    impl<'a> P<'a> {
        fn err<T>(&self, msg: &str) -> Result<T, String> {
            let line = self.s[..self.i.min(self.s.len())].iter().filter(|&&c| c == b'\n').count() + 1;
            Err(format!("grammar line {line}: {msg}"))
        }
        fn peek(&self) -> Option<u8> {
            self.s.get(self.i).copied()
        }
        /// Skip spaces and comments; newlines too when `nl`.
        fn ws(&mut self, nl: bool) {
            while let Some(c) = self.peek() {
                if c == b'#' {
                    while let Some(c) = self.peek() {
                        if c == b'\n' {
                            break;
                        }
                        self.i += 1;
                    }
                } else if c == b' ' || c == b'\t' || c == b'\r' || (nl && c == b'\n') {
                    self.i += 1;
                } else {
                    break;
                }
            }
        }
        fn name(&mut self) -> Option<String> {
            let st = self.i;
            while let Some(c) = self.peek() {
                if c.is_ascii_alphanumeric() || c == b'-' || c == b'_' {
                    self.i += 1;
                } else {
                    break;
                }
            }
            (self.i > st).then(|| String::from_utf8_lossy(&self.s[st..self.i]).into_owned())
        }
        /// Is the next thing `name ::=` (the start of the next rule)?
        fn at_rule_start(&self) -> bool {
            let mut j = self.i;
            while j < self.s.len() && (self.s[j].is_ascii_alphanumeric() || self.s[j] == b'-' || self.s[j] == b'_') {
                j += 1;
            }
            if j == self.i {
                return false;
            }
            while j < self.s.len() && (self.s[j] == b' ' || self.s[j] == b'\t') {
                j += 1;
            }
            self.s[j..].starts_with(b"::=")
        }
        /// One character of a literal or class, with escapes; returns a code point.
        fn ch(&mut self) -> Result<u32, String> {
            let Some(c) = self.peek() else { return self.err("unexpected end") };
            if c == b'\\' {
                self.i += 1;
                let Some(e) = self.peek() else { return self.err("unexpected end after \\") };
                self.i += 1;
                let hex = |p: &mut P, n: usize| -> Result<u32, String> {
                    if p.i + n > p.s.len() {
                        return p.err("short escape");
                    }
                    let h = std::str::from_utf8(&p.s[p.i..p.i + n]).map_err(|_| "bad escape".to_string())?;
                    let v = u32::from_str_radix(h, 16).map_err(|_| format!("bad escape \\{h}"))?;
                    p.i += n;
                    Ok(v)
                };
                return Ok(match e {
                    b'n' => 10,
                    b't' => 9,
                    b'r' => 13,
                    b'0' => 0,
                    b'x' => hex(self, 2)?,
                    b'u' => hex(self, 4)?,
                    b'U' => hex(self, 8)?,
                    other => other as u32,
                });
            }
            // a UTF-8 character
            let len = match c {
                0..=0x7f => 1,
                0xc0..=0xdf => 2,
                0xe0..=0xef => 3,
                _ => 4,
            };
            let end = (self.i + len).min(self.s.len());
            let t = std::str::from_utf8(&self.s[self.i..end]).map_err(|_| "bad UTF-8 in grammar".to_string())?;
            self.i = end;
            Ok(t.chars().next().map(|c| c as u32).unwrap_or(0))
        }
    }

    pub fn parse(text: &str, b: &mut Builder) -> Result<(), String> {
        let mut p = P { s: text.as_bytes(), i: 0 };
        loop {
            p.ws(true);
            if p.peek().is_none() {
                break;
            }
            let Some(name) = p.name() else { return p.err("expected a rule name") };
            p.ws(false);
            if !p.s[p.i..].starts_with(b"::=") {
                return p.err("expected ::=");
            }
            p.i += 3;
            let alts = alternatives(&mut p, b, &name, false)?;
            b.rule(&name, alts);
        }
        Ok(())
    }

    fn alternatives(p: &mut P, b: &mut Builder, name: &str, nested: bool) -> Result<Vec<Vec<Item>>, String> {
        let mut alts = vec![sequence(p, b, name, nested)?];
        loop {
            p.ws(nested);
            if p.peek() == Some(b'|') {
                p.i += 1;
                alts.push(sequence(p, b, name, nested)?);
            } else {
                break;
            }
        }
        Ok(alts)
    }

    fn sequence(p: &mut P, b: &mut Builder, name: &str, nested: bool) -> Result<Vec<Item>, String> {
        let mut seq: Vec<Item> = Vec::new();
        loop {
            p.ws(nested);
            // outside parentheses a rule may continue on the next line
            if !nested && p.peek() == Some(b'\n') {
                let save = p.i;
                p.ws(true);
                if p.peek().is_none() || p.at_rule_start() {
                    p.i = save;
                    return Ok(seq);
                }
                if p.peek() == Some(b'|') {
                    return Ok(seq);
                }
            }
            let Some(c) = p.peek() else { return Ok(seq) };
            let start = seq.len();
            match c {
                b'"' => {
                    p.i += 1;
                    while p.peek() != Some(b'"') {
                        if p.peek().is_none() {
                            return p.err("unterminated string");
                        }
                        let ch = p.ch()?;
                        let mut buf = [0u8; 4];
                        let s = char::from_u32(ch).unwrap_or('\u{fffd}').encode_utf8(&mut buf);
                        for &byte in s.as_bytes() {
                            seq.push(Item::Set(ByteSet::byte(byte)));
                        }
                    }
                    p.i += 1;
                }
                b'[' => {
                    p.i += 1;
                    let neg = p.peek() == Some(b'^');
                    if neg {
                        p.i += 1;
                    }
                    let mut ranges: Vec<(u32, u32)> = Vec::new();
                    while p.peek() != Some(b']') {
                        if p.peek().is_none() {
                            return p.err("unterminated character class");
                        }
                        let lo = p.ch()?;
                        let mut hi = lo;
                        if p.peek() == Some(b'-') && p.s.get(p.i + 1) != Some(&b']') {
                            p.i += 1;
                            hi = p.ch()?;
                        }
                        ranges.push((lo, hi));
                    }
                    p.i += 1;
                    seq.extend(class(b, &ranges, neg, name));
                }
                b'.' => {
                    p.i += 1;
                    seq.extend(class(b, &[], true, name));
                }
                b'(' => {
                    p.i += 1;
                    let alts = alternatives(p, b, name, true)?;
                    p.ws(true);
                    if p.peek() != Some(b')') {
                        return p.err("expected )");
                    }
                    p.i += 1;
                    let r = b.helper(name, alts);
                    seq.push(Item::Rule(r));
                }
                c if c.is_ascii_alphanumeric() || c == b'-' || c == b'_' => {
                    if !nested && p.at_rule_start() {
                        return Ok(seq);
                    }
                    let n = p.name().unwrap();
                    seq.push(Item::Rule(n));
                }
                _ => return Ok(seq),
            }
            // repetition of the element just added
            let (min, max) = match p.peek() {
                Some(b'*') => (0, None),
                Some(b'+') => (1, None),
                Some(b'?') => (0, Some(1)),
                Some(b'{') => {
                    let close = p.s[p.i..].iter().position(|&c| c == b'}').map(|k| p.i + k);
                    let Some(close) = close else { return p.err("unterminated {") };
                    let inner = String::from_utf8_lossy(&p.s[p.i + 1..close]).replace(' ', "");
                    let (a, z) = match inner.split_once(',') {
                        Some((a, z)) => (a.to_string(), Some(z.to_string())),
                        None => (inner.clone(), None),
                    };
                    let min: usize = a.parse().map_err(|_| format!("bad repetition {{{inner}}}"))?;
                    let max = match z {
                        None => Some(min),
                        Some(z) if z.is_empty() => None,
                        Some(z) => Some(z.parse().map_err(|_| format!("bad repetition {{{inner}}}"))?),
                    };
                    p.i = close;
                    (min, max)
                }
                _ => continue,
            };
            p.i += 1;
            let elem: Vec<Item> = seq.drain(start..).collect();
            let one = if elem.len() == 1 { elem } else { vec![Item::Rule(b.helper(name, vec![elem]))] };
            if let Some(max) = max {
                if max < min {
                    return p.err("repetition maximum below minimum");
                }
            }
            seq.extend(b.repeat(name, one, min, max));
        }
    }

    /// Items for a character class over code points (`neg`: all characters but these).
    fn class(b: &mut Builder, ranges: &[(u32, u32)], neg: bool, name: &str) -> Vec<Item> {
        let mut cps: Vec<(u32, u32)> = ranges.iter().map(|&(a, z)| (a.min(z), a.max(z))).collect();
        if neg {
            cps.sort_unstable();
            let mut out = Vec::new();
            let mut next = 0u32;
            for (a, z) in cps {
                if a > next {
                    out.push((next, a - 1));
                }
                next = next.max(z + 1);
            }
            if next <= 0x10ffff {
                out.push((next, 0x10ffff));
            }
            cps = out;
        }
        // plain bytes when everything is ASCII
        let mut ascii = ByteSet::default();
        let mut wide: Vec<(u32, u32)> = Vec::new();
        for (a, z) in cps {
            if a <= 0x7f {
                ascii.add_range(a as u8, z.min(0x7f) as u8);
            }
            if z >= 0x80 {
                wide.push((a.max(0x80), z));
            }
        }
        if wide.is_empty() {
            return vec![Item::Set(ascii)];
        }
        let mut alts: Vec<Vec<Item>> = Vec::new();
        if ascii != ByteSet::default() {
            alts.push(vec![Item::Set(ascii)]);
        }
        for (a, z) in wide {
            for seq in utf8_ranges(a, z) {
                alts.push(seq.into_iter().map(Item::Set).collect());
            }
        }
        vec![Item::Rule(b.helper(&format!("{name}-char"), alts))]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn accepts(g: &str, text: &str) -> bool {
        let g = Arc::new(Grammar::parse(g).unwrap());
        let mut m = Machine::new(g).unwrap();
        let s = m.run(m.start(), text.as_bytes());
        m.accepts(s)
    }

    fn prefix_ok(g: &str, text: &str) -> bool {
        let g = Arc::new(Grammar::parse(g).unwrap());
        let mut m = Machine::new(g).unwrap();
        m.run(m.start(), text.as_bytes()) != DEAD
    }

    #[test]
    fn literals_classes_and_repetition() {
        let g = r#"
            root ::= "a" [0-9]+ ("x" | "yz")? tail
            tail ::= [^\n]{0,3}
        "#;
        assert!(accepts(g, "a1"));
        assert!(accepts(g, "a123xab"));
        assert!(accepts(g, "a9yzabc"));
        assert!(!accepts(g, "a"));
        assert!(!accepts(g, "a1yzabcd"));
        assert!(!accepts(g, "b1"));
        assert!(prefix_ok(g, "a12y"));
        assert!(prefix_ok(g, "a1y1")); // "y1" read by the tail
        assert!(!prefix_ok(g, "a1\n"));
        assert!(!prefix_ok(g, "ab"));
    }

    #[test]
    fn unicode_classes() {
        let g = r#"root ::= [α-ω]+ [^a-z]"#;
        assert!(accepts(g, "αβγ!"));
        assert!(accepts(g, "ωé"));
        assert!(!accepts(g, "αβa"));
        assert!(!accepts(g, "aβ!"));
        // every code point range splits into well-formed UTF-8 sequences only
        let all = utf8_ranges(0, 0x10ffff);
        for c in ['a', 'é', '€', '😀', '\u{7ff}', '\u{800}', '\u{ffff}', '\u{10000}'] {
            let mut buf = [0u8; 4];
            let enc = c.encode_utf8(&mut buf).as_bytes();
            assert!(all.iter().any(|seq| seq.len() == enc.len() && seq.iter().zip(enc).all(|(s, &b)| s.has(b))), "{c}");
        }
        assert!(!all.iter().any(|seq| seq.len() == 3 && seq[0].has(0xed) && seq[1].has(0xa0)), "no surrogates");
    }

    #[test]
    fn multiline_rules_and_comments() {
        let g = "root ::= item (\",\" item)* # a list\nitem ::=\n  \"a\"\n  | \"b\"\n";
        assert!(accepts(g, "a,b,a"));
        assert!(!accepts(g, "a,"));
    }

    #[test]
    fn left_recursion_is_refused() {
        assert!(Grammar::parse("root ::= root \"a\" | \"a\"").is_err());
        assert!(Grammar::parse("root ::= x\nx ::= \"\"? root").is_err());
        assert!(Grammar::parse("root ::= \"a\" root | \"a\"").is_ok());
    }

    #[test]
    fn must_end_and_dead() {
        let g = Arc::new(Grammar::parse(r#"root ::= "ok""#).unwrap());
        let mut m = Machine::new(g).unwrap();
        let s = m.run(m.start(), b"ok");
        assert!(m.must_end(s));
        assert_eq!(m.run(m.start(), b"no"), DEAD);
    }
}
