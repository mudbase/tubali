//! JSON Schema to grammar, for `response_format` and tool arguments.
//!
//! Covers what structured-output APIs use: types (and lists of types), properties with
//! `required` (kept in the order written), `additionalProperties`, `items`,
//! `prefixItems`, `minItems`/`maxItems`, `enum`, `const`, `anyOf`/`oneOf`, `allOf` of
//! objects, `$ref` into `$defs`/`definitions` (recursion included), string `minLength`/
//! `maxLength`, the `date`, `time`, `date-time` and `uuid` formats, and `pattern` for
//! the usual regular expressions. Whitespace between tokens is allowed but bounded, so
//! a model cannot run on with blanks.

use crate::grammar::{lit, utf8_ranges, Builder, ByteSet, Grammar, Item};
use serde_json::Value;
use std::collections::HashMap;

/// A grammar for one JSON value matching `schema`.
pub fn schema_grammar(schema: &Value) -> Result<Grammar, String> {
    schema_grammar_wrapped(schema, "", "", 1, "")
}

/// A grammar for `prefix value suffix`, the value matching `schema`, written between 1
/// and `times` times with `sep` between (tool calls wrapped in a model's markers).
pub fn schema_grammar_wrapped(
    schema: &Value,
    prefix: &str,
    suffix: &str,
    times: usize,
    sep: &str,
) -> Result<Grammar, String> {
    let mut c = Conv::new(schema);
    let v = c.visit(schema, "root-value")?;
    if prefix.is_empty() && suffix.is_empty() && times <= 1 {
        return c.finish(&v);
    }
    let mut one = lit(prefix);
    one.push(r(&v));
    one.extend(lit(suffix));
    let one = c.b.helper("wrapped", vec![one]);
    let mut more = lit(sep);
    more.push(r(&one));
    let mut body = vec![r(&one)];
    body.extend(c.b.repeat("wrapped", more, 0, Some(times.max(1) - 1)));
    let body = c.b.helper("wrapped-all", vec![body]);
    c.finish(&body)
}

/// A grammar for any JSON object (`response_format: {"type": "json_object"}`).
pub fn object_grammar() -> Result<Grammar, String> {
    let mut c = Conv::new(&Value::Null);
    c.prim("object");
    c.finish("object")
}

struct Conv<'a> {
    b: Builder,
    root: &'a Value,
    refs: HashMap<String, String>,
}

fn chars(s: &str) -> Item {
    let mut set = ByteSet::default();
    s.bytes().for_each(|c| set.add(c));
    Item::Set(set)
}

fn r(name: &str) -> Item {
    Item::Rule(name.to_string())
}

impl<'a> Conv<'a> {
    fn new(root: &'a Value) -> Conv<'a> {
        let mut b = Builder::new();
        // bounded whitespace, as in llama.cpp: nothing, one space, or a newline and indent
        let ws = b.repeat("space", vec![chars(" \t")], 0, Some(20));
        let mut nl = lit("\n");
        nl.extend(ws);
        b.rule("space", vec![vec![], lit(" "), nl]);
        Conv { b, root, refs: HashMap::new() }
    }

    fn finish(mut self, value_rule: &str) -> Result<Grammar, String> {
        // an optional leading space: SentencePiece models often start with one
        let sp = self.b.repeat("root", vec![chars(" ")], 0, Some(1));
        let mut alt = sp;
        alt.push(r(value_rule));
        self.b.rule("root", vec![alt]);
        self.b.build("root")
    }

    /// The primitive rules, defined on first use.
    fn prim(&mut self, name: &str) -> String {
        if self.b.has(name) {
            return name.to_string();
        }
        let b = &mut self.b;
        match name {
            "value" => {
                b.rule("value", vec![]);
                let alts =
                    ["object", "array", "string", "number", "boolean", "null"].iter().map(|n| vec![r(n)]).collect();
                b.rule("value", alts);
                for n in ["object", "array", "string", "number", "boolean", "null"] {
                    self.prim(n);
                }
            }
            "object" => {
                b.rule("object", vec![]);
                self.prim("string");
                self.prim("value");
                let b = &mut self.b;
                let kv = vec![r("string"), chars(":"), r("space"), r("value")];
                let mut more = lit(",");
                more.push(r("space"));
                more.extend(kv.clone());
                let mut body = kv;
                body.extend(b.repeat("object-kv", more, 0, None));
                let body = b.helper("object-body", vec![body, vec![]]);
                let mut a = lit("{");
                a.extend([r("space"), r(&body)]);
                a.extend(lit("}"));
                a.push(r("space"));
                b.rule("object", vec![a]);
            }
            "array" => {
                b.rule("array", vec![]);
                self.prim("value");
                let b = &mut self.b;
                let mut more = lit(",");
                more.extend([r("space"), r("value")]);
                let mut body = vec![r("value")];
                body.extend(b.repeat("array-item", more, 0, None));
                let body = b.helper("array-body", vec![body, vec![]]);
                let mut a = lit("[");
                a.extend([r("space"), r(&body)]);
                a.extend(lit("]"));
                a.push(r("space"));
                b.rule("array", vec![a]);
            }
            "char" => {
                // any character but a quote, backslash or control character, or an escape
                let mut plain = ByteSet::default();
                plain.add_range(0x20, 0x7e);
                let mut alts: Vec<Vec<Item>> = vec![vec![Item::Set(remove(plain, b"\"\\"))]];
                for seq in utf8_ranges(0x80, 0x10ffff) {
                    alts.push(seq.into_iter().map(Item::Set).collect());
                }
                let mut esc = lit("\\");
                esc.push(chars("\"\\/bfnrt"));
                alts.push(esc);
                let mut u = lit("\\u");
                u.extend(std::iter::repeat_n(chars("0123456789abcdefABCDEF"), 4));
                alts.push(u);
                b.rule("char", alts);
            }
            "string" => {
                self.prim("char");
                let b = &mut self.b;
                let mut a = lit("\"");
                a.extend(b.repeat("string", vec![r("char")], 0, None));
                a.extend(lit("\""));
                a.push(r("space"));
                b.rule("string", vec![a]);
            }
            "integral" => {
                let mut nz = vec![chars("123456789")];
                nz.extend(b.repeat("digits", vec![chars("0123456789")], 0, Some(15)));
                b.rule("integral", vec![lit("0"), nz]);
            }
            "number" => {
                self.prim("integral");
                let b = &mut self.b;
                let sign = b.repeat("sign", lit("-"), 0, Some(1));
                let mut frac = lit(".");
                frac.extend(b.repeat("frac", vec![chars("0123456789")], 1, Some(16)));
                let frac = b.repeat("number-frac", frac, 0, Some(1));
                let mut exp = vec![chars("eE")];
                exp.extend(b.repeat("exp-sign", vec![chars("+-")], 0, Some(1)));
                exp.extend(b.repeat("exp", vec![chars("0123456789")], 1, Some(3)));
                let exp = b.repeat("number-exp", exp, 0, Some(1));
                let mut a = sign;
                a.push(r("integral"));
                a.extend(frac);
                a.extend(exp);
                a.push(r("space"));
                b.rule("number", vec![a]);
            }
            "integer" => {
                self.prim("integral");
                let b = &mut self.b;
                let mut a = b.repeat("sign", lit("-"), 0, Some(1));
                a.extend([r("integral"), r("space")]);
                b.rule("integer", vec![a]);
            }
            "boolean" => {
                let mut t = lit("true");
                t.push(r("space"));
                let mut f = lit("false");
                f.push(r("space"));
                b.rule("boolean", vec![t, f]);
            }
            "null" => {
                let mut n = lit("null");
                n.push(r("space"));
                b.rule("null", vec![n]);
            }
            _ => unreachable!("unknown primitive {name}"),
        }
        name.to_string()
    }

    /// A rule matching exactly the JSON text of `v`, then whitespace.
    fn literal(&mut self, v: &Value, hint: &str) -> String {
        let mut a = lit(&serde_json::to_string(v).unwrap_or_default());
        a.push(r("space"));
        self.b.helper(hint, vec![a])
    }

    fn visit(&mut self, s: &Value, hint: &str) -> Result<String, String> {
        match s {
            Value::Bool(true) => return Ok(self.prim("value")),
            Value::Bool(false) => return Err("a schema of false matches nothing".into()),
            Value::Object(_) => {}
            _ => return Err(format!("not a schema: {s}")),
        }
        if let Some(rf) = s.get("$ref").and_then(|v| v.as_str()) {
            return self.reference(rf);
        }
        if let Some(c) = s.get("const") {
            return Ok(self.literal(c, &format!("{hint}-const")));
        }
        if let Some(e) = s.get("enum").and_then(|v| v.as_array()) {
            if e.is_empty() {
                return Err("an empty enum matches nothing".into());
            }
            let alts = e
                .iter()
                .map(|v| {
                    let mut a = lit(&serde_json::to_string(v).unwrap_or_default());
                    a.push(r("space"));
                    a
                })
                .collect();
            return Ok(self.b.helper(&format!("{hint}-enum"), alts));
        }
        for key in ["anyOf", "oneOf"] {
            if let Some(list) = s.get(key).and_then(|v| v.as_array()) {
                let mut alts = Vec::new();
                for (i, sub) in list.iter().enumerate() {
                    alts.push(vec![r(&self.visit(sub, &format!("{hint}-{i}"))?)]);
                }
                return Ok(self.b.helper(hint, alts));
            }
        }
        if let Some(list) = s.get("allOf").and_then(|v| v.as_array()) {
            let merged = self.merge(list)?;
            return self.visit(&merged, hint);
        }
        let types: Vec<String> = match s.get("type") {
            Some(Value::String(t)) => vec![t.clone()],
            Some(Value::Array(ts)) => ts.iter().filter_map(|t| t.as_str().map(String::from)).collect(),
            _ => {
                if s.get("properties").is_some() || s.get("additionalProperties").is_some() {
                    vec!["object".into()]
                } else if s.get("items").is_some() || s.get("prefixItems").is_some() {
                    vec!["array".into()]
                } else {
                    return Ok(self.prim("value"));
                }
            }
        };
        if types.len() > 1 {
            let mut alts = Vec::new();
            for t in &types {
                let mut one = s.clone();
                one["type"] = Value::String(t.clone());
                alts.push(vec![r(&self.visit(&one, &format!("{hint}-{t}"))?)]);
            }
            return Ok(self.b.helper(hint, alts));
        }
        match types.first().map(String::as_str) {
            Some("object") => self.object(s, hint),
            Some("array") => self.array(s, hint),
            Some("string") => self.string(s, hint),
            Some("number") => Ok(self.prim("number")),
            Some("integer") => Ok(self.prim("integer")),
            Some("boolean") => Ok(self.prim("boolean")),
            Some("null") => Ok(self.prim("null")),
            Some(t) => Err(format!("unsupported type {t}")),
            None => Ok(self.prim("value")),
        }
    }

    fn reference(&mut self, rf: &str) -> Result<String, String> {
        if let Some(n) = self.refs.get(rf) {
            return Ok(n.clone());
        }
        let Some(ptr) = rf.strip_prefix('#') else {
            return Err(format!("only local references are supported, not {rf}"));
        };
        let target = self.root.pointer(ptr).ok_or_else(|| format!("reference {rf} points nowhere"))?.clone();
        let base: String =
            ptr.rsplit('/').next().unwrap_or("ref").chars().filter(|c| c.is_ascii_alphanumeric()).collect();
        let name = self.b.helper(&format!("ref-{}", if base.is_empty() { "root" } else { &base }), vec![]);
        self.refs.insert(rf.to_string(), name.clone());
        let body = self.visit(&target, &name)?;
        self.b.rule(&name, vec![vec![r(&body)]]);
        Ok(name)
    }

    /// One object schema from an `allOf` list (references followed).
    fn merge(&mut self, list: &[Value]) -> Result<Value, String> {
        let mut props = serde_json::Map::new();
        let mut req: Vec<Value> = Vec::new();
        let mut extra: Option<Value> = None;
        for s in list {
            let mut s = s.clone();
            let mut hops = 0;
            while let Some(rf) = s.get("$ref").and_then(|v| v.as_str()) {
                let ptr = rf.strip_prefix('#').ok_or("only local references are supported")?;
                s = self.root.pointer(ptr).ok_or_else(|| format!("reference {rf} points nowhere"))?.clone();
                hops += 1;
                if hops > 32 {
                    return Err("references loop".into());
                }
            }
            if let Some(p) = s.get("properties").and_then(|v| v.as_object()) {
                for (k, v) in p {
                    props.insert(k.clone(), v.clone());
                }
            }
            if let Some(r) = s.get("required").and_then(|v| v.as_array()) {
                req.extend(r.iter().cloned());
            }
            if let Some(a) = s.get("additionalProperties") {
                extra = Some(a.clone());
            }
            if s.get("properties").is_none() && s.get("type").and_then(|t| t.as_str()) != Some("object") {
                return Err("allOf is supported for objects only".into());
            }
        }
        let mut m = serde_json::json!({ "type": "object", "properties": props, "required": req });
        if let Some(a) = extra {
            m["additionalProperties"] = a;
        }
        Ok(m)
    }

    fn object(&mut self, s: &Value, hint: &str) -> Result<String, String> {
        let empty = serde_json::Map::new();
        let props = s.get("properties").and_then(|v| v.as_object()).unwrap_or(&empty);
        let required: Vec<&str> = s
            .get("required")
            .and_then(|v| v.as_array())
            .map(|a| a.iter().filter_map(|x| x.as_str()).collect())
            .unwrap_or_default();
        // extra keys: when asked for, or for an object with no properties at all
        let extra = match s.get("additionalProperties") {
            Some(Value::Bool(false)) => None,
            Some(Value::Bool(true)) => Some(self.prim("value")),
            Some(v @ Value::Object(_)) => Some(self.visit(v, &format!("{hint}-extra"))?),
            _ if props.is_empty() => Some(self.prim("value")),
            _ => None,
        };
        let mut kvs = Vec::new();
        for (k, v) in props {
            let val = self
                .visit(v, &format!("{hint}-{}", k.chars().filter(|c| c.is_ascii_alphanumeric()).collect::<String>()))?;
            let mut kv = lit(&serde_json::to_string(k).unwrap_or_default());
            kv.extend([r("space"), chars(":"), r("space"), r(&val)]);
            kvs.push((kv, required.contains(&k.as_str())));
        }
        let extra_kv = match &extra {
            Some(val) => {
                self.prim("string");
                Some(vec![r("string"), chars(":"), r("space"), r(val)])
            }
            None => None,
        };
        // tail(i, comma): properties i.. in order, each optional one present or not, then
        // any extra keys; `comma` says a comma must come before the next one written
        let n = kvs.len();
        let mut names: HashMap<(usize, bool), String> = HashMap::new();
        for i in (0..=n).rev() {
            for comma in [false, true] {
                let lead = |b: &mut Vec<Item>| {
                    if comma {
                        b.extend(lit(","));
                        b.push(r("space"));
                    }
                };
                let alts: Vec<Vec<Item>> = if i == n {
                    match &extra_kv {
                        None => vec![vec![]],
                        Some(kv) => {
                            let mut more = lit(",");
                            more.push(r("space"));
                            more.extend(kv.iter().cloned());
                            let rest = self.b.repeat(&format!("{hint}-more"), more, 0, None);
                            let mut first = Vec::new();
                            lead(&mut first);
                            first.extend(kv.iter().cloned());
                            first.extend(rest);
                            vec![first, vec![]]
                        }
                    }
                } else {
                    let (kv, req) = &kvs[i];
                    let mut with = Vec::new();
                    lead(&mut with);
                    with.extend(kv.iter().cloned());
                    with.push(r(&names[&(i + 1, true)]));
                    if *req {
                        vec![with]
                    } else {
                        vec![with, vec![r(&names[&(i + 1, comma)])]]
                    }
                };
                let name = self.b.helper(&format!("{hint}-props"), alts);
                names.insert((i, comma), name);
            }
        }
        let mut a = lit("{");
        a.extend([r("space"), r(&names[&(0, false)])]);
        a.extend(lit("}"));
        a.push(r("space"));
        Ok(self.b.helper(hint, vec![a]))
    }

    fn array(&mut self, s: &Value, hint: &str) -> Result<String, String> {
        let min = s.get("minItems").and_then(|v| v.as_u64()).unwrap_or(0) as usize;
        let max = s.get("maxItems").and_then(|v| v.as_u64()).map(|v| v as usize);
        let mut a = lit("[");
        a.push(r("space"));
        if let Some(prefix) = s.get("prefixItems").and_then(|v| v.as_array()) {
            for (i, sub) in prefix.iter().enumerate() {
                if i > 0 {
                    a.extend(lit(","));
                    a.push(r("space"));
                }
                a.push(r(&self.visit(sub, &format!("{hint}-{i}"))?));
            }
        } else {
            let item = match s.get("items") {
                Some(it) => self.visit(it, &format!("{hint}-item"))?,
                None => self.prim("value"),
            };
            let mut more = lit(",");
            more.extend([r("space"), r(&item)]);
            if min == 0 {
                if max != Some(0) {
                    let mut body = vec![r(&item)];
                    body.extend(self.b.repeat(&format!("{hint}-items"), more, 0, max.map(|m| m - 1)));
                    a.push(r(&self.b.helper(&format!("{hint}-body"), vec![body, vec![]])));
                }
            } else {
                if let Some(m) = max {
                    if m < min {
                        return Err("maxItems is below minItems".into());
                    }
                }
                a.push(r(&item));
                a.extend(self.b.repeat(&format!("{hint}-items"), more, min - 1, max.map(|m| m - 1)));
            }
        }
        a.extend(lit("]"));
        a.push(r("space"));
        Ok(self.b.helper(hint, vec![a]))
    }

    fn string(&mut self, s: &Value, hint: &str) -> Result<String, String> {
        if let Some(f) = s.get("format").and_then(|v| v.as_str()) {
            if let Some(body) = self.format(f) {
                let mut a = lit("\"");
                a.extend(body);
                a.extend(lit("\""));
                a.push(r("space"));
                return Ok(self.b.helper(&format!("{hint}-{f}"), vec![a]));
            }
        }
        if let Some(p) = s.get("pattern").and_then(|v| v.as_str()) {
            let body = regex::convert(&mut self.b, p, hint)?;
            let mut a = lit("\"");
            a.extend(body);
            a.extend(lit("\""));
            a.push(r("space"));
            return Ok(self.b.helper(&format!("{hint}-pattern"), vec![a]));
        }
        let min = s.get("minLength").and_then(|v| v.as_u64()).map(|v| v as usize);
        let max = s.get("maxLength").and_then(|v| v.as_u64()).map(|v| v as usize);
        if min.is_none() && max.is_none() {
            return Ok(self.prim("string"));
        }
        self.prim("char");
        let mut a = lit("\"");
        a.extend(self.b.repeat(&format!("{hint}-chars"), vec![r("char")], min.unwrap_or(0), max));
        a.extend(lit("\""));
        a.push(r("space"));
        Ok(self.b.helper(hint, vec![a]))
    }

    fn format(&mut self, f: &str) -> Option<Vec<Item>> {
        let d = || chars("0123456789");
        let b = &mut self.b;
        let two = |b: &mut Builder, alts: Vec<Vec<Item>>| -> Item { Item::Rule(b.helper("fmt", alts)) };
        let date = |b: &mut Builder| -> Vec<Item> {
            let month = two(b, vec![vec![chars("0"), chars("123456789")], vec![chars("1"), chars("012")]]);
            let day = two(b, vec![vec![chars("012"), d()], vec![chars("3"), chars("01")]]);
            vec![d(), d(), d(), d(), chars("-"), month, chars("-"), day]
        };
        let time = |b: &mut Builder| -> Vec<Item> {
            let hour = two(b, vec![vec![chars("01"), d()], vec![chars("2"), chars("0123")]]);
            let mut frac = lit(".");
            frac.extend(b.repeat("fmt-frac", vec![d()], 1, Some(9)));
            let frac = b.repeat("fmt-frac", frac, 0, Some(1));
            let hour2 = two(b, vec![vec![chars("01"), d()], vec![chars("2"), chars("0123")]]);
            let zone = Item::Rule(
                b.helper("fmt-zone", vec![lit("Z"), vec![chars("+-"), hour2, chars(":"), chars("012345"), d()]]),
            );
            let mut t = vec![hour, chars(":"), chars("012345"), d(), chars(":"), chars("012345"), d()];
            t.extend(frac);
            t.push(zone);
            t
        };
        match f {
            "date" => Some(date(b)),
            "time" => Some(time(b)),
            "date-time" => {
                let mut v = date(b);
                v.push(chars("T"));
                v.extend(time(b));
                Some(v)
            }
            "uuid" => {
                let h = || chars("0123456789abcdefABCDEF");
                let mut v = Vec::new();
                for (i, n) in [8, 4, 4, 4, 12].iter().enumerate() {
                    if i > 0 {
                        v.push(chars("-"));
                    }
                    v.extend(std::iter::repeat_with(h).take(*n));
                }
                Some(v)
            }
            _ => None,
        }
    }
}

/// `set` without the bytes in `drop`.
fn remove(mut set: ByteSet, drop: &[u8]) -> ByteSet {
    for &b in drop {
        set.remove(b);
    }
    set
}

/// Regular expressions (the common subset) to grammar items, for `pattern`. The text
/// they match is written inside a JSON string, so quotes, backslashes and control
/// characters are left out of character classes and written escaped as literals.
mod regex {
    use super::{remove, Builder, ByteSet, Item};
    use crate::grammar::utf8_ranges;

    struct P<'a> {
        c: Vec<char>,
        i: usize,
        b: &'a mut Builder,
        hint: &'a str,
    }

    pub fn convert(b: &mut Builder, pattern: &str, hint: &str) -> Result<Vec<Item>, String> {
        let mut p = P { c: pattern.chars().collect(), i: 0, b, hint };
        // anchors at the ends are implied: the whole string must match
        if p.c.first() == Some(&'^') {
            p.i = 1;
        }
        let mut end = p.c.len();
        if end > p.i && p.c[end - 1] == '$' && (end < 2 || p.c[end - 2] != '\\') {
            end -= 1;
        }
        p.c.truncate(end);
        let alts = p.alternatives()?;
        if p.i < p.c.len() {
            return Err(format!("pattern: unexpected {:?}", p.c[p.i]));
        }
        Ok(vec![Item::Rule(p.b.helper(&format!("{hint}-re"), alts))])
    }

    impl P<'_> {
        fn alternatives(&mut self) -> Result<Vec<Vec<Item>>, String> {
            let mut alts = vec![self.sequence()?];
            while self.c.get(self.i) == Some(&'|') {
                self.i += 1;
                alts.push(self.sequence()?);
            }
            Ok(alts)
        }

        fn sequence(&mut self) -> Result<Vec<Item>, String> {
            let mut seq = Vec::new();
            while let Some(&ch) = self.c.get(self.i) {
                if ch == '|' || ch == ')' {
                    break;
                }
                let start = seq.len();
                self.i += 1;
                match ch {
                    '(' => {
                        if self.c.get(self.i) == Some(&'?') {
                            // (?:...) and friends: treat as a plain group
                            while let Some(&c) = self.c.get(self.i) {
                                self.i += 1;
                                if c == ':' {
                                    break;
                                }
                            }
                        }
                        let alts = self.alternatives()?;
                        if self.c.get(self.i) != Some(&')') {
                            return Err("pattern: missing )".into());
                        }
                        self.i += 1;
                        let hint = format!("{}-re", self.hint);
                        seq.push(Item::Rule(self.b.helper(&hint, alts)));
                    }
                    '[' => {
                        let neg = self.c.get(self.i) == Some(&'^');
                        if neg {
                            self.i += 1;
                        }
                        let mut ranges: Vec<(u32, u32)> = Vec::new();
                        let mut first = true;
                        loop {
                            let Some(&c) = self.c.get(self.i) else { return Err("pattern: missing ]".into()) };
                            if c == ']' && !first {
                                self.i += 1;
                                break;
                            }
                            first = false;
                            self.i += 1;
                            if c == '\\' {
                                let e = *self.c.get(self.i).ok_or("pattern: trailing \\")?;
                                self.i += 1;
                                match class_escape(e) {
                                    Some(rs) => ranges.extend(rs),
                                    None => ranges.push((esc(e) as u32, esc(e) as u32)),
                                }
                                continue;
                            }
                            let lo = c as u32;
                            if self.c.get(self.i) == Some(&'-') && self.c.get(self.i + 1).is_some_and(|&n| n != ']') {
                                self.i += 1;
                                let mut hi = self.c[self.i];
                                self.i += 1;
                                if hi == '\\' {
                                    hi = esc(*self.c.get(self.i).ok_or("pattern: trailing \\")?);
                                    self.i += 1;
                                }
                                ranges.push((lo, hi as u32));
                            } else {
                                ranges.push((lo, lo));
                            }
                        }
                        seq.push(self.class(&ranges, neg));
                    }
                    '.' => seq.push(self.class(&[('\n' as u32, '\n' as u32)], true)),
                    '\\' => {
                        let e = *self.c.get(self.i).ok_or("pattern: trailing \\")?;
                        self.i += 1;
                        match class_escape(e) {
                            Some(rs) => seq.push(self.class(&rs, false)),
                            None if matches!(e, 'D' | 'W' | 'S') => {
                                let rs = class_escape(e.to_ascii_lowercase()).unwrap();
                                seq.push(self.class(&rs, true));
                            }
                            None => seq.extend(self.literal(esc(e))),
                        }
                    }
                    '^' | '$' => {}
                    c => seq.extend(self.literal(c)),
                }
                // quantifier
                let q = match self.c.get(self.i) {
                    Some('*') => Some((0, None)),
                    Some('+') => Some((1, None)),
                    Some('?') => Some((0, Some(1))),
                    Some('{') => {
                        let close = self.c[self.i..].iter().position(|&c| c == '}').map(|k| self.i + k);
                        match close {
                            Some(close) => {
                                let inner: String = self.c[self.i + 1..close].iter().collect();
                                let (a, z) = match inner.split_once(',') {
                                    Some((a, z)) => (a.trim().to_string(), Some(z.trim().to_string())),
                                    None => (inner.trim().to_string(), None),
                                };
                                match a.parse::<usize>() {
                                    Ok(min) => {
                                        let max = match z {
                                            None => Some(min),
                                            Some(z) if z.is_empty() => None,
                                            Some(z) => {
                                                Some(z.parse().map_err(|_| format!("pattern: bad {{{inner}}}"))?)
                                            }
                                        };
                                        self.i = close;
                                        Some((min, max))
                                    }
                                    Err(_) => None,
                                }
                            }
                            None => None,
                        }
                    }
                    _ => None,
                };
                if let Some((min, max)) = q {
                    self.i += 1;
                    // lazy and possessive markers change nothing here
                    if matches!(self.c.get(self.i), Some('?') | Some('+')) {
                        self.i += 1;
                    }
                    if min > 1000 || max.is_some_and(|m| m > 1000) {
                        return Err("pattern: repetition too large".into());
                    }
                    let elem: Vec<Item> = seq.drain(start..).collect();
                    let hint = format!("{}-re", self.hint);
                    let one = if elem.len() == 1 { elem } else { vec![Item::Rule(self.b.helper(&hint, vec![elem]))] };
                    seq.extend(self.b.repeat(&hint, one, min, max));
                }
            }
            Ok(seq)
        }

        /// A character as it is written inside a JSON string.
        fn literal(&mut self, c: char) -> Vec<Item> {
            let text = serde_json::to_string(&c.to_string()).unwrap_or_default();
            let inner = &text[1..text.len() - 1];
            inner.bytes().map(|b| Item::Set(ByteSet::byte(b))).collect()
        }

        fn class(&mut self, ranges: &[(u32, u32)], neg: bool) -> Item {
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
            let mut ascii = ByteSet::default();
            let mut alts: Vec<Vec<Item>> = Vec::new();
            for &(a, z) in &cps {
                if a <= 0x7f {
                    ascii.add_range(a as u8, z.min(0x7f) as u8);
                }
                if z >= 0x80 {
                    for seq in utf8_ranges(a.max(0x80), z) {
                        alts.push(seq.into_iter().map(Item::Set).collect());
                    }
                }
            }
            // no raw quotes, backslashes or control characters inside a JSON string
            let mut ascii = remove(ascii, b"\"\\\x7f");
            for c in 0..0x20u8 {
                ascii.remove(c);
            }
            if ascii != ByteSet::default() {
                alts.insert(0, vec![Item::Set(ascii)]);
            }
            if alts.len() == 1 && alts[0].len() == 1 {
                return alts.pop().unwrap().pop().unwrap();
            }
            let hint = format!("{}-class", self.hint);
            Item::Rule(self.b.helper(&hint, alts))
        }
    }

    fn esc(e: char) -> char {
        match e {
            'n' => '\n',
            't' => '\t',
            'r' => '\r',
            'f' => '\u{c}',
            'v' => '\u{b}',
            c => c,
        }
    }

    fn class_escape(e: char) -> Option<Vec<(u32, u32)>> {
        Some(match e {
            'd' => vec![('0' as u32, '9' as u32)],
            'w' => vec![
                ('a' as u32, 'z' as u32),
                ('A' as u32, 'Z' as u32),
                ('0' as u32, '9' as u32),
                ('_' as u32, '_' as u32),
            ],
            's' => vec![(' ' as u32, ' ' as u32), (9, 13)],
            _ => return None,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::grammar::{Machine, DEAD};
    use std::sync::Arc;

    fn check(schema: Value, good: &[&str], bad: &[&str]) {
        let g = Arc::new(schema_grammar(&schema).unwrap_or_else(|e| panic!("{schema}: {e}")));
        let mut m = Machine::new(g).unwrap();
        for t in good {
            let s = m.run(m.start(), t.as_bytes());
            assert!(s != DEAD && m.accepts(s), "{schema} should accept {t}");
        }
        for t in bad {
            let s = m.run(m.start(), t.as_bytes());
            assert!(s == DEAD || !m.accepts(s), "{schema} should reject {t}");
        }
    }

    #[test]
    fn json_object_mode() {
        let g = Arc::new(object_grammar().unwrap());
        let mut m = Machine::new(g).unwrap();
        for t in [r#"{}"#, r#"{"a": 1, "b": [true, null, "x\"y", -1.5e3], "c": {"d": {}}}"#, " {\"k\":\"é😀\\u00e9\"}"]
        {
            let s = m.run(m.start(), t.as_bytes());
            assert!(m.accepts(s), "{t}");
        }
        for t in [r#"[]"#, r#"{"a" 1}"#, r#"{"a": 01}"#, "{\"a\": \"\n\"}", r#"{"a": tru}"#, r#"{,}"#] {
            let s = m.run(m.start(), t.as_bytes());
            assert!(s == DEAD || !m.accepts(s), "{t}");
        }
    }

    #[test]
    fn objects_keep_order_and_required_keys() {
        let schema = serde_json::json!({
            "type": "object",
            "properties": {
                "name": {"type": "string"},
                "age": {"type": "integer"},
                "tags": {"type": "array", "items": {"type": "string"}, "maxItems": 2}
            },
            "required": ["name", "tags"]
        });
        check(
            schema,
            &[r#"{"name": "a", "age": 3, "tags": []}"#, r#"{"name":"a","tags":["x","y"]}"#],
            &[
                r#"{"age": 3, "name": "a", "tags": []}"#,
                r#"{"name": "a"}"#,
                r#"{"name": "a", "tags": ["1","2","3"]}"#,
                r#"{"name": "a", "tags": [], "x": 1}"#,
            ],
        );
    }

    #[test]
    fn optional_only_and_extra_keys() {
        check(
            serde_json::json!({"type": "object", "properties": {"a": {"type": "number"}, "b": {"type": "boolean"}}}),
            &["{}", r#"{"a": 1}"#, r#"{"b": false}"#, r#"{"a": 2.5, "b": true}"#],
            &[r#"{"b": true, "a": 1}"#, r#"{"a": 1,}"#, r#"{,"b": true}"#],
        );
        check(
            serde_json::json!({"type": "object", "properties": {"a": {"type": "number"}}, "additionalProperties": {"type": "string"}}),
            &[r#"{"a": 1, "x": "y"}"#, r#"{"x": "y", "z": "w"}"#, "{}"],
            &[r#"{"a": 1, "x": 2}"#],
        );
    }

    #[test]
    fn enums_consts_unions_and_refs() {
        check(serde_json::json!({"enum": ["red", 3, null]}), &[r#""red""#, "3", "null"], &[r#""blue""#, "4"]);
        check(serde_json::json!({"const": {"k": [1]}}), &[r#"{"k":[1]}"#], &[r#"{"k":[2]}"#]);
        check(serde_json::json!({"type": ["string", "null"]}), &[r#""x""#, "null"], &["1"]);
        check(
            serde_json::json!({"anyOf": [{"type": "integer"}, {"type": "array", "items": {"type": "integer"}, "minItems": 1}]}),
            &["5", "[1, 2]"],
            &["[]", "1.5"],
        );
        let tree = serde_json::json!({
            "$defs": {"node": {"type": "object", "properties": {"v": {"type": "integer"}, "kids": {"type": "array", "items": {"$ref": "#/$defs/node"}}}, "required": ["v"]}},
            "$ref": "#/$defs/node"
        });
        check(tree, &[r#"{"v": 1, "kids": [{"v": 2}, {"v": 3, "kids": []}]}"#], &[r#"{"kids": []}"#]);
        check(
            serde_json::json!({"allOf": [{"type": "object", "properties": {"a": {"type": "integer"}}, "required": ["a"]}, {"properties": {"b": {"type": "string"}}, "required": ["b"]}]}),
            &[r#"{"a": 1, "b": "x"}"#],
            &[r#"{"a": 1}"#],
        );
    }

    #[test]
    fn strings_formats_and_patterns() {
        check(
            serde_json::json!({"type": "string", "minLength": 2, "maxLength": 3}),
            &[r#""ab""#, r#""abc""#],
            &[r#""a""#, r#""abcd""#],
        );
        check(
            serde_json::json!({"type": "string", "format": "date"}),
            &[r#""2026-12-26""#],
            &[r#""2026-13-01""#, r#""26-12-2026""#],
        );
        check(
            serde_json::json!({"type": "string", "format": "date-time"}),
            &[r#""2026-12-26T01:34:00Z""#, r#""2026-12-26T01:34:00.123+01:00""#],
            &[r#""2026-12-26 01:34""#],
        );
        check(
            serde_json::json!({"type": "string", "format": "uuid"}),
            &[r#""123e4567-e89b-12d3-a456-426614174000""#],
            &[r#""123""#],
        );
        check(
            serde_json::json!({"type": "string", "pattern": "^[A-Z]{3}-\\d{2,4}$"}),
            &[r#""ABC-12""#, r#""XYZ-1234""#],
            &[r#""AB-12""#, r#""ABC-1""#],
        );
        check(
            serde_json::json!({"type": "string", "pattern": "(cat|dog)s?"}),
            &[r#""cat""#, r#""dogs""#],
            &[r#""cow""#],
        );
        check(serde_json::json!({"type": "string", "pattern": "[^0-9]+"}), &[r#""ab c""#], &[r#""a1""#, "\"a\"b\""]);
    }

    #[test]
    fn numbers_and_arrays() {
        check(serde_json::json!({"type": "integer"}), &["0", "-12", "1234567890"], &["01", "1.5", "-"]);
        check(serde_json::json!({"type": "number"}), &["0.5", "-3e10", "2E-3", "7"], &["1.", ".5", "1e"]);
        check(
            serde_json::json!({"type": "array", "items": {"type": "boolean"}, "minItems": 2, "maxItems": 3}),
            &["[true, false]", "[true,true,false]"],
            &["[true]", "[true,true,true,true]"],
        );
        check(
            serde_json::json!({"type": "array", "prefixItems": [{"type": "string"}, {"type": "integer"}]}),
            &[r#"["a", 1]"#],
            &[r#"[1, "a"]"#, r#"["a"]"#],
        );
    }
}
