//! Tool calling: tools go into the prompt through the chat template, tool calls come out
//! of the generated text in the format the model was trained on.
//!
//! Formats, picked from the chat template:
//! - Hermes (Qwen 2.5/3, Granite 4, Hermes and many more):
//!   `<tool_call>\n{"name": ..., "arguments": {...}}\n</tool_call>`, one block per call
//! - Granite 3: `<|tool_call|>[{"name": ..., "arguments": {...}}, ...]`
//! - Mistral: `[TOOL_CALLS][{"name": ..., "arguments": {...}}]`, or `[TOOL_CALLS]name[ARGS]{...}`
//! - Llama 3.1+: `{"name": ..., "parameters": {...}}` as the whole reply
//! - Generic, for templates that know nothing of tools: the tools are described in the
//!   system prompt and the reply is JSON, `{"tool_calls": [...]}` or `{"response": "..."}`,
//!   held to that shape by a grammar.
//!
//! With `tool_choice` set to `required` or to one function, a grammar makes the model
//! write a call, with arguments that match the function's parameter schema.

use crate::chat::{Content, Message};
use crate::grammar::Grammar;
use crate::json_schema::{schema_grammar, schema_grammar_wrapped};
use serde_json::{json, Value};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Format {
    /// gpt-oss: calls are messages addressed `to=functions.NAME` (see `reply.rs`).
    Harmony,
    /// Muse Glimmer and Muse Spark: calls are messages addressed `to=NAME` holding
    /// `<atem:function_calls>` markup (see `reply.rs`).
    Muse,
    Hermes,
    Granite,
    Mistral,
    Llama3,
    /// Gemma 4: `<|tool_call>call:NAME{key:value,...}<tool_call|>`, strings in `<|"|>`.
    Gemma4,
    Generic,
}

/// The tool-call format a chat template's model uses.
pub fn detect(template: &str) -> Format {
    if template.contains("<atem:function_calls>") {
        Format::Muse
    } else if template.contains("<|channel|>") && template.contains("functions.") {
        Format::Harmony
    } else if template.contains("<|tool_call>call:") {
        Format::Gemma4
    } else if template.contains("<tool_call>") {
        Format::Hermes
    } else if template.contains("<|tool_call|>") {
        Format::Granite
    } else if template.contains("[TOOL_CALLS]") {
        Format::Mistral
    } else if template.contains("<|python_tag|>") || template.contains("Environment: ipython") {
        Format::Llama3
    } else {
        Format::Generic
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct Call {
    pub name: String,
    /// The arguments as JSON text.
    pub arguments: String,
}

/// What the request asks of tools.
#[derive(Clone, Debug, PartialEq)]
pub enum Choice {
    None,
    Auto,
    Required,
    Named(String),
}

impl Choice {
    pub fn from_request(v: Option<&Value>) -> Result<Choice, String> {
        Ok(match v {
            None | Some(Value::Null) => Choice::Auto,
            Some(Value::String(s)) => match s.as_str() {
                "none" => Choice::None,
                "auto" => Choice::Auto,
                "required" | "any" => Choice::Required,
                o => return Err(format!("tool_choice {o} is not one of none, auto, required")),
            },
            Some(o) => match o.pointer("/function/name").and_then(|n| n.as_str()) {
                Some(n) => Choice::Named(n.to_string()),
                None => {
                    return Err(
                        "tool_choice must name a function: {\"type\": \"function\", \"function\": {\"name\": ...}}"
                            .into(),
                    )
                }
            },
        })
    }
}

/// A tool's name, description and parameter schema, from an OpenAI `tools` entry.
pub fn tool_parts(t: &Value) -> Option<(&str, &Value)> {
    let f = t.get("function").unwrap_or(t);
    let name = f.get("name")?.as_str()?;
    Some((name, f.get("parameters").unwrap_or(&Value::Null)))
}

/// Markers that start a tool call in text of this format (for holding back streamed text).
pub fn markers(f: Format) -> &'static [&'static str] {
    match f {
        Format::Hermes => &["<tool_call>"],
        Format::Granite => &["<|tool_call|>", "<tool_call>"],
        Format::Mistral => &["[TOOL_CALLS]"],
        Format::Llama3 => &["<|python_tag|>"],
        Format::Gemma4 => &[G4_CALL],
        Format::Generic | Format::Harmony | Format::Muse => &[],
    }
}

/// Whether text that begins this way may turn out to be a bare JSON tool call (Llama 3,
/// generic), so it has to be held back until the end.
pub fn json_reply(f: Format) -> bool {
    matches!(f, Format::Llama3 | Format::Generic)
}

/// The first JSON value in `s` and the bytes after it.
fn first_json(s: &str) -> Option<(Value, &str)> {
    let s = s.trim_start();
    let mut it = serde_json::Deserializer::from_str(s).into_iter::<Value>();
    let v = it.next()?.ok()?;
    Some((v, &s[it.byte_offset()..]))
}

fn call_of(v: &Value, args_key: &str) -> Option<Call> {
    let name = v.get("name")?.as_str()?.to_string();
    let args =
        v.get(args_key).or_else(|| v.get("arguments")).or_else(|| v.get("parameters")).cloned().unwrap_or(json!({}));
    let arguments = match args {
        Value::String(s) => s,
        o => o.to_string(),
    };
    Some(Call { name, arguments })
}

/// Every marker a call may start with, whatever the format: small models trained on one
/// often write another (Granite 3 models write `<tool_call>` as often as `<|tool_call|>`).
pub const ALL_MARKERS: [&str; 4] = ["<tool_call>", "<|tool_call|>", "[TOOL_CALLS]", "<|python_tag|>"];

/// Calls after `marker` in `text`: blocks (`<tool_call>{...}</tool_call>`, repeated), a JSON
/// list or object, or Mistral's `name[ARGS]{...}`. Returns the text before the first call.
fn parse_marked<'a>(text: &'a str, marker: &str, args_key: &str) -> Option<(&'a str, Vec<Call>)> {
    let i = text.find(marker)?;
    let content = &text[..i];
    let close = match marker {
        "<tool_call>" => Some("</tool_call>"),
        "<|tool_call|>" => Some("<|/tool_call|>"),
        _ => None,
    };
    let mut calls = Vec::new();
    let mut body = &text[i + marker.len()..];
    loop {
        let b = body.trim_start();
        if let Some((v, after)) = first_json(b) {
            match v {
                Value::Array(list) => calls.extend(list.iter().filter_map(|c| call_of(c, args_key))),
                o @ Value::Object(_) => calls.extend(call_of(&o, args_key)),
                _ => break,
            }
            body = after;
        } else if let Some(j) = b.find("[ARGS]") {
            let name = b[..j].trim().to_string();
            let (v, after) = first_json(&b[j + "[ARGS]".len()..])?;
            calls.push(Call { name, arguments: v.to_string() });
            body = after;
        } else {
            break;
        }
        let mut b = body.trim_start();
        if let Some(c) = close {
            b = b.strip_prefix(c).unwrap_or(b).trim_start();
        }
        b = b.trim_start_matches(';').trim_start();
        match b.strip_prefix(marker) {
            Some(r) => body = r,
            None => break,
        }
    }
    (!calls.is_empty()).then_some((content, calls))
}

const G4_CALL: &str = "<|tool_call>";
const G4_CALL_END: &str = "<tool_call|>";
const G4_QUOTE: &str = "<|\"|>";

/// One value in Gemma 4's argument syntax (`<|"|>text<|"|>`, numbers, `true`, `false`,
/// `null`, `[...]`, `{key:value,...}` with bare or quoted keys) as JSON, and the rest.
fn g4_value(s: &str) -> Option<(Value, &str)> {
    let s = s.trim_start();
    if let Some(r) = s.strip_prefix(G4_QUOTE) {
        let end = r.find(G4_QUOTE)?;
        return Some((Value::String(r[..end].to_string()), &r[end + G4_QUOTE.len()..]));
    }
    if let Some(mut r) = s.strip_prefix('{') {
        let mut obj = serde_json::Map::new();
        loop {
            r = r.trim_start();
            if let Some(after) = r.strip_prefix('}') {
                return Some((Value::Object(obj), after));
            }
            let (key, after) = match r.strip_prefix(G4_QUOTE) {
                Some(q) => {
                    let end = q.find(G4_QUOTE)?;
                    (q[..end].to_string(), &q[end + G4_QUOTE.len()..])
                }
                None => {
                    let end = r.find(':')?;
                    (r[..end].trim().to_string(), &r[end..])
                }
            };
            let after = after.trim_start().strip_prefix(':')?;
            let (v, after) = g4_value(after)?;
            obj.insert(key, v);
            r = after.trim_start();
            r = r.strip_prefix(',').unwrap_or(r);
        }
    }
    if let Some(mut r) = s.strip_prefix('[') {
        let mut arr = Vec::new();
        loop {
            r = r.trim_start();
            if let Some(after) = r.strip_prefix(']') {
                return Some((Value::Array(arr), after));
            }
            let (v, after) = g4_value(r)?;
            arr.push(v);
            r = after.trim_start();
            r = r.strip_prefix(',').unwrap_or(r);
        }
    }
    // a number, true, false, null, or bare text up to the next separator
    let end = s.find([',', '}', ']']).unwrap_or(s.len());
    let word = s[..end].trim();
    if word.is_empty() {
        return None;
    }
    let v = serde_json::from_str::<Value>(word).unwrap_or_else(|_| Value::String(word.to_string()));
    Some((v, &s[end..]))
}

/// Gemma 4's calls in `text`, and the text before the first one.
fn parse_gemma4(text: &str) -> Option<(&str, Vec<Call>)> {
    let i = text.find(G4_CALL)?;
    let mut calls = Vec::new();
    let mut rest = &text[i..];
    while let Some(r) = rest.trim_start().strip_prefix(G4_CALL) {
        let r = r.trim_start().strip_prefix("call:").unwrap_or(r);
        let brace = r.find('{')?;
        let name = r[..brace].trim().to_string();
        let (args, after) = g4_value(&r[brace..])?;
        calls.push(Call { name, arguments: args.to_string() });
        let after = after.trim_start();
        rest = after.strip_prefix(G4_CALL_END).unwrap_or(after);
    }
    (!calls.is_empty()).then_some((&text[..i], calls))
}

/// Split generated text into the reply text and the tool calls in it.
pub fn parse(f: Format, text: &str) -> (String, Vec<Call>) {
    if f == Format::Gemma4 {
        if let Some((content, calls)) = parse_gemma4(text) {
            return (content.trim().to_string(), calls);
        }
    }
    let args_key = if f == Format::Llama3 { "parameters" } else { "arguments" };
    // the format's own markers first, then the others
    let mut order: Vec<&str> = markers(f).to_vec();
    order.extend(ALL_MARKERS.iter().filter(|m| !markers(f).contains(m)));
    let found = order.iter().filter_map(|m| text.find(m).map(|i| (i, *m))).min();
    if let Some((_, m)) = found {
        if let Some((content, calls)) = parse_marked(text, m, args_key) {
            return (content.trim().to_string(), calls);
        }
    }
    match f {
        Format::Llama3 => {
            let mut calls = Vec::new();
            let mut rest = text.trim_start();
            while let Some((v, after)) = first_json(rest) {
                match call_of(&v, "parameters") {
                    Some(c) => calls.push(c),
                    None => break,
                }
                rest = after.trim_start().trim_start_matches(';');
            }
            if calls.is_empty() {
                (text.trim().to_string(), calls)
            } else {
                (String::new(), calls)
            }
        }
        Format::Generic => match first_json(text) {
            Some((v, _)) => {
                if let Some(list) = v.get("tool_calls").and_then(|l| l.as_array()) {
                    (String::new(), list.iter().filter_map(|c| call_of(c, "arguments")).collect())
                } else if let Some(r) = v.get("response") {
                    (r.as_str().map(String::from).unwrap_or_else(|| r.to_string()), Vec::new())
                } else {
                    (text.trim().to_string(), Vec::new())
                }
            }
            None => (text.trim().to_string(), Vec::new()),
        },
        _ => (text.trim().to_string(), Vec::new()),
    }
}

/// The JSON schema of one call to any of `tools` (or to `only`).
fn call_schema(tools: &[Value], only: Option<&str>, args_key: &str) -> Result<Value, String> {
    let mut alts = Vec::new();
    for t in tools {
        let Some((name, params)) = tool_parts(t) else { continue };
        if only.is_some_and(|o| o != name) {
            continue;
        }
        let params = if params.is_null() { json!({"type": "object"}) } else { params.clone() };
        alts.push(json!({
            "type": "object",
            "properties": { "name": { "const": name }, args_key: params },
            "required": ["name", args_key],
            "additionalProperties": false,
        }));
    }
    match alts.len() {
        0 => Err(match only {
            Some(n) => format!("tool_choice names {n}, which is not among the tools"),
            None => "no usable tools".into(),
        }),
        1 => Ok(alts.pop().unwrap()),
        _ => Ok(json!({ "anyOf": alts })),
    }
}

/// The grammar holding the reply to a tool call (`required`, a named function) or, in the
/// generic format, to a call or a plain answer (`auto`).
pub fn grammar(f: Format, tools: &[Value], choice: &Choice, parallel: bool) -> Result<Option<Grammar>, String> {
    let only = match choice {
        Choice::Named(n) => Some(n.as_str()),
        _ => None,
    };
    let forced = matches!(choice, Choice::Required | Choice::Named(_));
    if (!forced && f != Format::Generic) || matches!(f, Format::Harmony | Format::Muse | Format::Gemma4) {
        // a harmony or Muse reply reasons first; its calls are read from the message headers
        return Ok(None);
    }
    let one = call_schema(tools, only, if f == Format::Llama3 { "parameters" } else { "arguments" })?;
    let many = json!({"type": "array", "items": one, "minItems": 1, "maxItems": if parallel { 8 } else { 1 }});
    let g = match f {
        Format::Hermes => {
            schema_grammar_wrapped(&one, "<tool_call>\n", "\n</tool_call>", if parallel { 8 } else { 1 }, "\n")?
        }
        Format::Granite => schema_grammar_wrapped(&many, "<|tool_call|>", "", 1, "")?,
        Format::Mistral => schema_grammar_wrapped(&many, "[TOOL_CALLS]", "", 1, "")?,
        Format::Llama3 => schema_grammar(&one)?,
        Format::Harmony | Format::Muse | Format::Gemma4 => unreachable!(),
        Format::Generic => {
            let calls = json!({"type": "object", "properties": {"tool_calls": many}, "required": ["tool_calls"], "additionalProperties": false});
            let schema = if forced {
                calls
            } else {
                json!({"anyOf": [calls, {"type": "object", "properties": {"response": {"type": "string"}}, "required": ["response"], "additionalProperties": false}]})
            };
            schema_grammar(&schema)?
        }
    };
    Ok(Some(g))
}

/// System prompt text telling a model with no tool support in its template about the tools.
pub fn generic_instructions(tools: &[Value], choice: &Choice) -> String {
    let list: Vec<Value> = tools
        .iter()
        .filter_map(|t| {
            let f = t.get("function").unwrap_or(t);
            Some(json!({"name": f.get("name")?, "description": f.get("description").cloned().unwrap_or(Value::Null), "parameters": f.get("parameters").cloned().unwrap_or(json!({}))}))
        })
        .collect();
    let tools_json = serde_json::to_string_pretty(&list).unwrap_or_default();
    let reply = match choice {
        Choice::Required | Choice::Named(_) => {
            "Reply with a JSON object calling one or more tools: {\"tool_calls\": [{\"name\": <tool name>, \"arguments\": <arguments object>}]}".to_string()
        }
        _ => "Reply with a JSON object. To call tools: {\"tool_calls\": [{\"name\": <tool name>, \"arguments\": <arguments object>}]}. To answer directly: {\"response\": <your answer>}.".to_string(),
    };
    format!("You can use these tools:\n{tools_json}\n\n{reply}")
}

/// The text a call is written as in a format (for earlier assistant turns in templates
/// that know nothing of `tool_calls`).
pub fn render_calls(f: Format, calls: &[Value]) -> String {
    let parsed: Vec<Value> = calls
        .iter()
        .map(|c| {
            let fun = c.get("function").unwrap_or(c);
            let args = match fun.get("arguments") {
                Some(Value::String(s)) => serde_json::from_str(s).unwrap_or(Value::String(s.clone())),
                Some(v) => v.clone(),
                None => json!({}),
            };
            json!({"name": fun.get("name").cloned().unwrap_or(Value::Null), "arguments": args})
        })
        .collect();
    match f {
        Format::Hermes => {
            parsed.iter().map(|c| format!("<tool_call>\n{c}\n</tool_call>")).collect::<Vec<_>>().join("\n")
        }
        Format::Granite => format!("<|tool_call|>{}", Value::Array(parsed)),
        Format::Mistral => format!("[TOOL_CALLS]{}", Value::Array(parsed)),
        Format::Llama3 => parsed
            .iter()
            .map(|c| json!({"name": c["name"], "parameters": c["arguments"]}).to_string())
            .collect::<Vec<_>>()
            .join("; "),
        Format::Generic => json!({ "tool_calls": parsed }).to_string(),
        Format::Harmony => parsed
            .iter()
            .map(|c| {
                format!(
                    "<|start|>assistant to=functions.{}<|channel|>commentary json<|message|>{}<|call|>",
                    c["name"].as_str().unwrap_or(""),
                    c["arguments"]
                )
            })
            .collect::<Vec<_>>()
            .join(""),
        Format::Muse => parsed
            .iter()
            .map(|c| {
                let name = c["name"].as_str().unwrap_or("");
                let mut s = format!(
                    "<|start|>assistant to={name}<|message|><atem:function_calls>\n<atem:invoke name=\"{name}\">\n"
                );
                if let Some(args) = c["arguments"].as_object() {
                    for (k, v) in args {
                        let v = match v {
                            Value::String(t) => t.clone(),
                            v => v.to_string(),
                        };
                        s.push_str(&format!("<atem:parameter name=\"{k}\">{v}</atem:parameter>\n"));
                    }
                }
                s.push_str("</atem:invoke>\n</atem:function_calls><|eom|>");
                s
            })
            .collect::<Vec<_>>()
            .join(""),
        Format::Gemma4 => parsed
            .iter()
            .map(|c| {
                format!(
                    "{G4_CALL}call:{}{}{G4_CALL_END}",
                    c["name"].as_str().unwrap_or(""),
                    g4_text(&c["arguments"], false)
                )
            })
            .collect::<Vec<_>>()
            .join(""),
    }
}

/// A JSON value in Gemma 4's argument syntax (keys quoted only inside nested values when
/// `quote_keys`, as its template writes them).
fn g4_text(v: &Value, quote_keys: bool) -> String {
    match v {
        Value::Null => "null".into(),
        Value::String(s) => format!("{G4_QUOTE}{s}{G4_QUOTE}"),
        Value::Object(m) => {
            let mut keys: Vec<&String> = m.keys().collect();
            keys.sort();
            let parts: Vec<String> = keys
                .iter()
                .map(|k| {
                    let key = if quote_keys { format!("{G4_QUOTE}{k}{G4_QUOTE}") } else { k.to_string() };
                    format!("{key}:{}", g4_text(&m[*k], quote_keys))
                })
                .collect();
            format!("{{{}}}", parts.join(","))
        }
        Value::Array(a) => format!("[{}]", a.iter().map(|x| g4_text(x, quote_keys)).collect::<Vec<_>>().join(",")),
        o => o.to_string(),
    }
}

/// The arguments in Muse `<atem:function_calls>` markup, every value as its text.
pub fn atem_arguments(body: &str) -> Value {
    let mut args = serde_json::Map::new();
    let open = "<atem:parameter name=\"";
    let mut rest = body;
    while let Some(i) = rest.find(open) {
        rest = &rest[i + open.len()..];
        let Some(q) = rest.find("\">") else { break };
        let name = unescape_attr(&rest[..q]);
        rest = &rest[q + 2..];
        let end = rest.find("</atem:parameter>").unwrap_or(rest.len());
        args.insert(name, Value::String(rest[..end].to_string()));
        rest = &rest[end..];
    }
    Value::Object(args)
}

fn unescape_attr(s: &str) -> String {
    s.replace("&quot;", "\"").replace("&#39;", "'").replace("&lt;", "<").replace("&gt;", ">").replace("&amp;", "&")
}

/// Muse calls carry every argument as text; read each one as its parameter's schema says
/// (text stays text, anything else is read as JSON when it parses).
pub fn type_arguments(tools: &[Value], calls: &mut [Call]) {
    for c in calls.iter_mut() {
        let Ok(Value::Object(mut args)) = serde_json::from_str::<Value>(&c.arguments) else { continue };
        let params = tools.iter().filter_map(tool_parts).find(|(n, _)| *n == c.name).map(|(_, p)| p.clone());
        for (k, v) in args.iter_mut() {
            let Value::String(text) = v else { continue };
            let schema = params
                .as_ref()
                .and_then(|p| p.pointer(&format!("/properties/{}", k.replace('~', "~0").replace('/', "~1"))));
            let types: Vec<&str> = match schema.and_then(|s| s.get("type")) {
                Some(Value::String(t)) => vec![t.as_str()],
                Some(Value::Array(a)) => a.iter().filter_map(|t| t.as_str()).collect(),
                _ => vec![],
            };
            if types == ["string"] {
                continue;
            }
            if let Ok(parsed) = serde_json::from_str::<Value>(text.trim()) {
                // with no schema, plain words stay text; numbers, objects and the like do not
                if !parsed.is_string() && (types.is_empty() || types.iter().any(|t| *t != "string")) {
                    *v = parsed;
                }
            }
        }
        c.arguments = Value::Object(args).to_string();
    }
}

/// Messages for templates that cannot show tool calls or tool results themselves: calls
/// become assistant text in the model's format, results become user text.
pub fn polyfill(f: Format, template: &str, messages: &[Message]) -> Vec<Message> {
    let knows_calls = template.contains("tool_calls");
    let knows_results =
        template.contains("\"tool\"") || template.contains("'tool'") || template.contains("tool_response");
    messages
        .iter()
        .map(|m| {
            let mut m = m.clone();
            if m.role == "assistant" && !knows_calls {
                if let Some(calls) = m.tool_calls.take() {
                    let mut text = m.content.text();
                    if !text.is_empty() {
                        text.push('\n');
                    }
                    text.push_str(&render_calls(f, &calls));
                    m.content = Content::Text(text);
                }
            }
            if m.role == "tool" && !knows_results {
                let name = m.name.clone().unwrap_or_else(|| "tool".into());
                let body = json!({ "tool_response": { "name": name, "content": m.content.text() } });
                m = Message { role: "user".into(), content: Content::Text(body.to_string()), ..Default::default() };
            }
            m
        })
        .collect()
}

#[cfg(test)]
mod gemma4_tests {
    use super::*;

    #[test]
    fn gemma4_calls_parse_and_render() {
        let text = "Let me check.<|tool_call>call:get_weather{city:<|\"|>Lagos, NG<|\"|>,days:3,metric:true,tags:[<|\"|>a<|\"|>,2],opts:{x:null}}<tool_call|><|tool_call>call:now{}<tool_call|>";
        let (content, calls) = parse(Format::Gemma4, text);
        assert_eq!(content, "Let me check.");
        assert_eq!(calls.len(), 2);
        assert_eq!(calls[0].name, "get_weather");
        let args: Value = serde_json::from_str(&calls[0].arguments).unwrap();
        assert_eq!(
            args,
            json!({"city": "Lagos, NG", "days": 3, "metric": true, "tags": ["a", 2], "opts": {"x": null}})
        );
        assert_eq!(calls[1].name, "now");
        assert_eq!(calls[1].arguments, "{}");
        let back = render_calls(
            Format::Gemma4,
            &[json!({"function": {"name": "get_weather", "arguments": args.to_string()}})],
        );
        let (_, again) = parse(Format::Gemma4, &back);
        assert_eq!(serde_json::from_str::<Value>(&again[0].arguments).unwrap(), args);
        assert_eq!(detect("{{- '<|tool_call>call:' + function['name'] + '{' -}}"), Format::Gemma4);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn c(name: &str, args: &str) -> Call {
        Call { name: name.into(), arguments: args.into() }
    }

    #[test]
    fn hermes() {
        let t = "Let me check.\n<tool_call>\n{\"name\": \"weather\", \"arguments\": {\"city\": \"Lagos\"}}\n</tool_call>\n<tool_call>\n{\"name\": \"time\", \"arguments\": {}}\n</tool_call>";
        let (content, calls) = parse(Format::Hermes, t);
        assert_eq!(content, "Let me check.");
        assert_eq!(calls, vec![c("weather", r#"{"city":"Lagos"}"#), c("time", "{}")]);
        // unterminated at the end of generation
        let (_, calls) = parse(Format::Hermes, "<tool_call>\n{\"name\": \"x\", \"arguments\": {\"a\": 1}}");
        assert_eq!(calls, vec![c("x", r#"{"a":1}"#)]);
        // not JSON: left as text
        let (content, calls) = parse(Format::Hermes, "<tool_call> nope </tool_call>");
        assert!(calls.is_empty() && content.contains("nope"));
    }

    #[test]
    fn other_formats_markers_are_read_too() {
        // a Granite 3 model writing Hermes-style text
        let (content, calls) =
            parse(Format::Granite, "<tool_call>[{\"arguments\": {\"city\": \"Lagos\"}, \"name\": \"get_weather\"}]");
        assert_eq!(content, "");
        assert_eq!(calls, vec![c("get_weather", r#"{"city":"Lagos"}"#)]);
        let (_, calls) = parse(Format::Hermes, "[TOOL_CALLS][{\"name\": \"a\", \"arguments\": {}}]");
        assert_eq!(calls, vec![c("a", "{}")]);
    }

    #[test]
    fn granite_mistral_llama_generic() {
        let (content, calls) = parse(
            Format::Granite,
            "<|tool_call|>[{\"name\": \"a\", \"arguments\": {\"x\": 1}}, {\"name\": \"b\", \"arguments\": {}}]",
        );
        assert_eq!(content, "");
        assert_eq!(calls, vec![c("a", r#"{"x":1}"#), c("b", "{}")]);
        let (_, calls) = parse(Format::Mistral, "[TOOL_CALLS][{\"name\": \"a\", \"arguments\": {\"x\": 1}}]");
        assert_eq!(calls, vec![c("a", r#"{"x":1}"#)]);
        let (_, calls) = parse(Format::Mistral, "[TOOL_CALLS]a[ARGS]{\"x\": 1}[TOOL_CALLS]b[ARGS]{}");
        assert_eq!(calls, vec![c("a", r#"{"x":1}"#), c("b", "{}")]);
        let (_, calls) = parse(Format::Llama3, "{\"name\": \"a\", \"parameters\": {\"x\": \"y\"}}");
        assert_eq!(calls, vec![c("a", r#"{"x":"y"}"#)]);
        let (content, calls) = parse(Format::Llama3, "The answer is 4.");
        assert!(calls.is_empty() && content == "The answer is 4.");
        let (_, calls) = parse(Format::Generic, r#"{"tool_calls": [{"name": "a", "arguments": {"q": 2}}]}"#);
        assert_eq!(calls, vec![c("a", r#"{"q":2}"#)]);
        let (content, calls) = parse(Format::Generic, r#"{"response": "Hello there"}"#);
        assert!(calls.is_empty() && content == "Hello there");
    }

    #[test]
    fn grammars_force_valid_calls() {
        use crate::grammar::{Machine, DEAD};
        use std::sync::Arc;
        let tools = vec![
            json!({"type": "function", "function": {"name": "weather", "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}}),
        ];
        let check = |f: Format, choice: Choice, good: &str, bad: &str| {
            let g = Arc::new(grammar(f, &tools, &choice, true).unwrap().unwrap());
            let mut m = Machine::new(g).unwrap();
            let s = m.run(m.start(), good.as_bytes());
            assert!(s != DEAD && m.accepts(s), "{f:?} should accept {good}");
            let s = m.run(m.start(), bad.as_bytes());
            assert!(s == DEAD || !m.accepts(s), "{f:?} should reject {bad}");
        };
        check(
            Format::Hermes,
            Choice::Required,
            "<tool_call>\n{\"name\": \"weather\", \"arguments\": {\"city\": \"Lagos\"}}\n</tool_call>",
            "{\"name\": \"weather\"}",
        );
        check(
            Format::Granite,
            Choice::Named("weather".into()),
            "<|tool_call|>[{\"name\": \"weather\", \"arguments\": {\"city\": \"x\"}}]",
            "<|tool_call|>[{\"name\": \"other\", \"arguments\": {}}]",
        );
        check(
            Format::Llama3,
            Choice::Required,
            "{\"name\": \"weather\", \"parameters\": {\"city\": \"x\"}}",
            "{\"name\": \"weather\", \"arguments\": {\"city\": \"x\"}}",
        );
        check(Format::Generic, Choice::Auto, "{\"response\": \"hi\"}", "hi");
        assert!(grammar(Format::Hermes, &tools, &Choice::Auto, true).unwrap().is_none());
        assert!(grammar(Format::Hermes, &tools, &Choice::Named("nope".into()), true).is_err());
    }

    #[test]
    fn detects_formats_of_real_templates() {
        let dir = std::env::var("TUBALI_TEMPLATE_DIR").unwrap_or_else(|_| {
            concat!(env!("CARGO_MANIFEST_DIR"), "/../../../refs/llama.cpp/models/templates").into()
        });
        let read = |n: &str| std::fs::read_to_string(format!("{dir}/{n}.jinja")).ok();
        for (name, want) in [
            ("Qwen-Qwen2.5-7B-Instruct", Format::Hermes),
            ("Qwen-Qwen3-0.6B", Format::Hermes),
            ("ibm-granite-granite-4.0", Format::Hermes),
            ("meta-llama-Llama-3.1-8B-Instruct", Format::Llama3),
            ("mistralai-Mistral-Nemo-Instruct-2407", Format::Mistral),
            ("microsoft-Phi-3.5-mini-instruct", Format::Generic),
            ("google-gemma-4-31B-it", Format::Gemma4),
        ] {
            if let Some(t) = read(name) {
                assert_eq!(detect(&t), want, "{name}");
            }
        }
    }
}
