//! Chat templates: turning a list of messages into the prompt text a model expects.
//! Templates are the Jinja templates shipped inside GGUF files.

use minijinja::{Environment, Error, ErrorKind, Value};
use serde::{Deserialize, Serialize};

#[derive(Clone, Debug, Default, Deserialize, Serialize)]
pub struct Message {
    pub role: String,
    #[serde(default)]
    pub content: Content,
    /// Calls an assistant turn made (OpenAI format, arguments as JSON text).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_calls: Option<Vec<serde_json::Value>>,
    /// The call a `tool` message answers.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_call_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
    /// An assistant turn's reasoning (`thinking` in gpt-oss's template).
    #[serde(default, alias = "thinking", skip_serializing_if = "Option::is_none")]
    pub reasoning_content: Option<String>,
}

/// OpenAI allows a string or a list of typed parts.
#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(untagged)]
pub enum Content {
    Text(String),
    Parts(Vec<Part>),
    Null(()),
}

impl Default for Content {
    fn default() -> Self {
        Content::Text(String::new())
    }
}

#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct Part {
    #[serde(rename = "type", default)]
    pub kind: String,
    #[serde(default)]
    pub text: Option<String>,
}

impl Content {
    pub fn text(&self) -> String {
        match self {
            Content::Text(s) => s.clone(),
            Content::Parts(p) => p.iter().filter_map(|p| p.text.clone()).collect::<Vec<_>>().join("\n"),
            Content::Null(()) => String::new(),
        }
    }
}

const CHATML: &str = "{% for message in messages %}<|im_start|>{{ message.role }}\n{{ message.content }}<|im_end|>\n{% endfor %}{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}";

/// `{% generation %}` marks assistant text for training masks (a Hugging Face extension);
/// for rendering it does nothing, so it becomes an always-true `if`, keeping any `-` trims.
fn strip_generation_tags(src: &str) -> String {
    let mut out = String::with_capacity(src.len());
    let mut rest = src;
    while let Some(i) = rest.find("{%") {
        out.push_str(&rest[..i]);
        let tail = &rest[i..];
        let Some(j) = tail.find("%}") else {
            out.push_str(tail);
            return out;
        };
        let tag = &tail[..j + 2];
        let inner = tag[2..tag.len() - 2].trim_matches(|c: char| c == '-' || c == '+' || c.is_whitespace());
        let open = if tag[2..].starts_with('-') { "{%-" } else { "{%" };
        let close = if tag[..tag.len() - 2].ends_with('-') { "-%}" } else { "%}" };
        match inner {
            "generation" => out.push_str(&format!("{open} if true {close}")),
            "endgeneration" => out.push_str(&format!("{open} endif {close}")),
            _ => out.push_str(tag),
        }
        rest = &tail[j + 2..];
    }
    out.push_str(rest);
    out
}

pub struct ChatTemplate {
    env: Environment<'static>,
    bos: String,
    eos: String,
    /// The template text (to see what it supports).
    pub source: String,
}

fn strftime_now(fmt: String) -> String {
    let secs = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0);
    // civil date from days since 1970-01-01 (UTC)
    let days = (secs / 86400) as i64;
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z - era * 146_097;
    let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let y = yoe + era * 400 + if m <= 2 { 1 } else { 0 };
    const MONTHS: [&str; 12] = [
        "January",
        "February",
        "March",
        "April",
        "May",
        "June",
        "July",
        "August",
        "September",
        "October",
        "November",
        "December",
    ];
    let month_name = MONTHS[(m - 1) as usize];
    let mut out = String::new();
    let mut it = fmt.chars();
    while let Some(c) = it.next() {
        if c != '%' {
            out.push(c);
            continue;
        }
        match it.next() {
            Some('Y') => out += &y.to_string(),
            Some('m') => out += &format!("{m:02}"),
            Some('d') => out += &format!("{d:02}"),
            Some('B') => out += month_name,
            Some('b') => out += &month_name[..3],
            Some('H') => out += &format!("{:02}", secs % 86400 / 3600),
            Some('M') => out += &format!("{:02}", secs % 3600 / 60),
            Some('S') => out += &format!("{:02}", secs % 60),
            Some('%') => out.push('%'),
            Some(o) => {
                out.push('%');
                out.push(o);
            }
            None => out.push('%'),
        }
    }
    out
}

impl ChatTemplate {
    pub fn new(source: Option<&str>, bos: &str, eos: &str) -> Result<ChatTemplate, String> {
        let mut env = Environment::new();
        env.set_unknown_method_callback(minijinja_contrib::pycompat::unknown_method_callback);
        // keep a hostile template from looping forever
        env.set_fuel(Some(50_000_000));
        // Hugging Face renders chat templates with trim_blocks and lstrip_blocks on.
        let syntax = minijinja::syntax::SyntaxConfig::builder()
            .trim_blocks(true)
            .lstrip_blocks(true)
            .build()
            .map_err(|e| e.to_string())?;
        env.set_syntax(syntax);
        env.add_function("raise_exception", |msg: String| -> Result<Value, Error> {
            Err(Error::new(ErrorKind::InvalidOperation, msg))
        });
        env.add_function("strftime_now", strftime_now);
        let src = strip_generation_tags(source.unwrap_or(CHATML));
        env.add_template_owned("chat", src.clone()).map_err(|e| format!("chat template does not parse: {e}"))?;
        Ok(ChatTemplate { env, bos: bos.to_string(), eos: eos.to_string(), source: src })
    }

    /// Render the prompt. Templates that refuse a system message (Gemma 2, for one) get it
    /// folded into the next user message instead, as llama.cpp does.
    pub fn render(&self, messages: &[Message], add_generation_prompt: bool) -> Result<String, String> {
        self.render_with(messages, None, add_generation_prompt, &serde_json::Map::new())
    }

    /// Render with tool definitions (OpenAI `tools` entries) for templates that take them.
    /// `extra` holds more template variables (`enable_thinking`, `reasoning_effort`, ...).
    pub fn render_with(
        &self,
        messages: &[Message],
        tools: Option<&[serde_json::Value]>,
        add_generation_prompt: bool,
        extra: &serde_json::Map<String, serde_json::Value>,
    ) -> Result<String, String> {
        match self.render_raw(messages, tools, add_generation_prompt, extra) {
            Ok(s) => Ok(s),
            Err(e) if messages.iter().any(|m| m.role == "system") => {
                let mut out: Vec<Message> = Vec::new();
                let mut pending = String::new();
                for m in messages {
                    if m.role == "system" {
                        if !pending.is_empty() {
                            pending.push('\n');
                        }
                        pending.push_str(&m.content.text());
                        continue;
                    }
                    let mut m = m.clone();
                    if !pending.is_empty() {
                        if m.role == "user" {
                            let c = m.content.text();
                            m.content =
                                Content::Text(if c.is_empty() { pending.clone() } else { format!("{pending}\n{c}") });
                        } else {
                            out.push(Message {
                                role: "user".into(),
                                content: Content::Text(pending.clone()),
                                ..Default::default()
                            });
                        }
                        pending.clear();
                    }
                    out.push(m);
                }
                if !pending.is_empty() {
                    out.push(Message { role: "user".into(), content: Content::Text(pending), ..Default::default() });
                }
                self.render_raw(&out, tools, add_generation_prompt, extra).map_err(|_| e)
            }
            Err(e) => Err(e),
        }
    }

    fn render_raw(
        &self,
        messages: &[Message],
        tools: Option<&[serde_json::Value]>,
        add_generation_prompt: bool,
        extra: &serde_json::Map<String, serde_json::Value>,
    ) -> Result<String, String> {
        let msgs: Vec<Value> = messages.iter().map(message_value).collect();
        let t = self.env.get_template("chat").map_err(|e| e.to_string())?;
        let tools = tools.map(|t| Value::from(minijinja::value::Serde(t)));
        let base = minijinja::context! {
            messages => msgs,
            tools => tools,
            add_generation_prompt => add_generation_prompt,
            bos_token => self.bos.as_str(),
            eos_token => self.eos.as_str(),
        };
        let ctx = if extra.is_empty() {
            base
        } else {
            // the request's variables first, so they cannot replace the messages
            minijinja::context! { ..base, ..Value::from(minijinja::value::Serde(extra)) }
        };
        t.render(ctx).map_err(|e| format!("chat template failed: {e}"))
    }
}

/// A message as templates expect it: tool call arguments as objects (templates write
/// them with `tojson`), absent fields left out.
fn message_value(m: &Message) -> Value {
    let mut o = serde_json::Map::new();
    o.insert("role".into(), m.role.clone().into());
    let content = match (&m.content, &m.tool_calls) {
        // an assistant turn that only calls tools has no text
        (Content::Null(()), Some(_)) => serde_json::Value::Null,
        (c, _) => c.text().into(),
    };
    o.insert("content".into(), content);
    if let Some(calls) = &m.tool_calls {
        let calls: Vec<serde_json::Value> = calls
            .iter()
            .map(|c| {
                let mut c = c.clone();
                if let Some(a) = c.pointer_mut("/function/arguments") {
                    if let serde_json::Value::String(s) = a {
                        if let Ok(v) = serde_json::from_str::<serde_json::Value>(s) {
                            *a = v;
                        }
                    }
                }
                c
            })
            .collect();
        o.insert("tool_calls".into(), calls.into());
    }
    if let Some(id) = &m.tool_call_id {
        o.insert("tool_call_id".into(), id.clone().into());
    }
    if let Some(n) = &m.name {
        o.insert("name".into(), n.clone().into());
    }
    if let Some(r) = m.reasoning_content.as_ref().filter(|r| !r.is_empty()) {
        // Qwen3's templates read reasoning_content, gpt-oss's read thinking
        o.insert("reasoning_content".into(), r.clone().into());
        o.insert("thinking".into(), r.clone().into());
    }
    Value::from(minijinja::value::Serde(serde_json::Value::Object(o)))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn chatml_fallback() {
        let t = ChatTemplate::new(None, "", "").unwrap();
        let s = t
            .render(&[Message { role: "user".into(), content: Content::Text("hi".into()), ..Default::default() }], true)
            .unwrap();
        assert_eq!(s, "<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n");
    }

    #[test]
    fn generation_tags_and_system_fallback() {
        let src = "{%- for m in messages %}{% if m.role == 'system' %}{{ raise_exception('no system') }}{% endif %}[{{ m.role }}:{%- generation -%} {{ m.content }} {%- endgeneration %}]{% endfor %}";
        let t = ChatTemplate::new(Some(src), "", "").unwrap();
        let msgs = [
            Message { role: "system".into(), content: Content::Text("S".into()), ..Default::default() },
            Message { role: "user".into(), content: Content::Text("U".into()), ..Default::default() },
        ];
        assert_eq!(t.render(&msgs, false).unwrap(), "[user:S\nU]");
    }

    #[test]
    fn date_function() {
        let s = strftime_now("%d %B %Y".into());
        assert!(s.len() >= 10 && s.chars().last().unwrap().is_ascii_digit());
    }

    #[test]
    fn python_methods_work() {
        let src =
            "{% for m in messages %}{{ m.content.strip() }}{% if m.role.startswith('u') %}!{% endif %}{% endfor %}";
        let t = ChatTemplate::new(Some(src), "", "").unwrap();
        let s = t
            .render(
                &[Message { role: "user".into(), content: Content::Text("  x ".into()), ..Default::default() }],
                false,
            )
            .unwrap();
        assert_eq!(s, "x!");
    }
}
