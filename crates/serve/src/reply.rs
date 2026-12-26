//! Splitting a model's reply into reasoning and answer, as OpenAI-style clients expect
//! (`reasoning_content` beside `content`).
//!
//! Two styles, picked from the chat template:
//! - Think (Qwen3, DeepSeek-R1 and their kin): reasoning sits between `<think>` and
//!   `</think>`. The template may open the block itself at the end of the prompt.
//! - Harmony (gpt-oss): every message has a header, `<|channel|>analysis<|message|>...`.
//!   The analysis channel is reasoning, the final channel is the answer, and a message
//!   addressed `to=functions.NAME` is a tool call whose body is the arguments.
//! - Muse (Meta's Muse Glimmer and Muse Spark): every message has a recipient,
//!   `<|start|>assistant to=self<|message|>...`. Messages to `self` are reasoning, to
//!   `user` or `commentary` the answer, and to any other name a tool call whose body is
//!   `<atem:function_calls>` markup.
//!
//! The parser works on streamed text: it gives out what it is sure of and holds back
//! only an ending that may be the start of a marker.

use crate::tools::Call;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Style {
    /// The text is the answer.
    Plain,
    Think,
    /// Gemma 4: reasoning in `<|channel>thought ... <channel|>` before the answer.
    Gemma4,
    Harmony,
    Muse,
}

/// The reply style of a chat template.
pub fn style_for(template: &str) -> Style {
    if template.contains("<atem:function_calls>") || (template.contains("to=self") && template.contains("<|message|>"))
    {
        Style::Muse
    } else if template.contains("<|channel|>") && template.contains("<|message|>") {
        Style::Harmony
    } else if template.contains("<|channel>thought") && template.contains("<channel|>") {
        Style::Gemma4
    } else if template.contains("</think>") {
        Style::Think
    } else {
        Style::Plain
    }
}

/// Whether a rendered prompt leaves a reasoning block open for the model to continue.
pub fn opens_thinking(prompt: &str) -> bool {
    let t = prompt.trim_end();
    t.ends_with("<think>") || t.ends_with(G4_OPEN)
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Piece {
    Reasoning(String),
    Content(String),
}

#[derive(Clone, Debug, PartialEq)]
enum Channel {
    Reasoning,
    Content,
    /// A call to the named function; its arguments collect in `args`.
    Tool(String),
}

pub struct ReplyStream {
    style: Style,
    buf: String,
    /// Think: inside the reasoning block. Harmony: reading a message header.
    open: bool,
    /// Think: whether the reply may still open a block (nothing but space so far).
    at_start: bool,
    /// Think: drop the space between the end of the reasoning and the answer.
    skip_ws: bool,
    channel: Channel,
    args: String,
    calls: Vec<Call>,
    /// Think, Gemma4: the reasoning block has just opened (drop the space at its start).
    fresh: bool,
}

const THINK_OPEN: &str = "<think>";
const THINK_CLOSE: &str = "</think>";
const G4_OPEN: &str = "<|channel>thought";
const G4_CLOSE: &str = "<channel|>";
const H_START: &str = "<|start|>";
const H_CHANNEL: &str = "<|channel|>";
const H_MESSAGE: &str = "<|message|>";

/// Length of the longest ending of `s` that is a proper start of one of `markers`.
fn partial_suffix(s: &str, markers: &[&str]) -> usize {
    let mut keep = 0;
    for m in markers {
        for k in (1..m.len().min(s.len() + 1)).rev() {
            if s.is_char_boundary(s.len() - k) && m.starts_with(&s[s.len() - k..]) {
                keep = keep.max(k);
                break;
            }
        }
    }
    keep
}

impl ReplyStream {
    /// `thinking_open`: the prompt ended inside a `<think>` block (Think style).
    pub fn new(style: Style, thinking_open: bool) -> ReplyStream {
        ReplyStream {
            style,
            buf: String::new(),
            // a harmony or Muse reply starts with a header (the prompt ends with "<|start|>assistant")
            open: matches!(style, Style::Harmony | Style::Muse) || thinking_open,
            at_start: !thinking_open,
            skip_ws: false,
            channel: Channel::Content,
            args: String::new(),
            calls: Vec::new(),
            fresh: style == Style::Gemma4 && thinking_open,
        }
    }

    fn markers(&self) -> (&'static str, &'static str) {
        if self.style == Style::Gemma4 {
            (G4_OPEN, G4_CLOSE)
        } else {
            (THINK_OPEN, THINK_CLOSE)
        }
    }

    /// Reasoning text; Gemma 4's starts after the line naming its channel.
    fn reason(&mut self, r: String, out: &mut Vec<Piece>) {
        let r = if self.fresh { r.trim_start().to_string() } else { r };
        if !r.is_empty() {
            self.fresh = false;
            out.push(Piece::Reasoning(r));
        }
    }

    pub fn style(&self) -> Style {
        self.style
    }

    /// Feed more text; returns the pieces that are now certain.
    pub fn push(&mut self, t: &str) -> Vec<Piece> {
        self.buf.push_str(t);
        let mut out = Vec::new();
        match self.style {
            Style::Plain => {
                let s = std::mem::take(&mut self.buf);
                if !s.is_empty() {
                    out.push(Piece::Content(s));
                }
            }
            Style::Think | Style::Gemma4 => self.think(&mut out, false),
            Style::Harmony | Style::Muse => self.harmony(&mut out, false),
        }
        out
    }

    /// The rest of the pieces at the end of the reply, and any tool calls (harmony).
    pub fn finish(mut self) -> (Vec<Piece>, Vec<Call>) {
        let mut out = Vec::new();
        match self.style {
            Style::Plain => {
                if !self.buf.is_empty() {
                    out.push(Piece::Content(std::mem::take(&mut self.buf)));
                }
            }
            Style::Think | Style::Gemma4 => self.think(&mut out, true),
            Style::Harmony | Style::Muse => {
                self.harmony(&mut out, true);
                self.end_message();
            }
        }
        (merge(out), self.calls)
    }

    fn think(&mut self, out: &mut Vec<Piece>, last: bool) {
        let (open_m, close_m) = self.markers();
        loop {
            if self.open {
                match self.buf.find(close_m) {
                    Some(i) => {
                        let r: String = self.buf[..i].to_string();
                        self.reason(r, out);
                        self.buf.drain(..i + close_m.len());
                        self.open = false;
                        self.at_start = false;
                        // the answer usually starts after a blank line
                        self.skip_ws = true;
                        continue;
                    }
                    None => {
                        let keep = if last { 0 } else { partial_suffix(&self.buf, &[close_m]) };
                        let n = self.buf.len() - keep;
                        if n > 0 {
                            let r = self.buf[..n].to_string();
                            self.reason(r, out);
                            self.buf.drain(..n);
                        }
                        return;
                    }
                }
            }
            if self.at_start {
                let t = self.buf.trim_start();
                if t.starts_with(open_m) {
                    let skip = self.buf.len() - t.len() + open_m.len();
                    self.buf.drain(..skip);
                    self.open = true;
                    self.at_start = false;
                    self.fresh = self.style == Style::Gemma4;
                    continue;
                }
                if !last && (t.is_empty() || open_m.starts_with(t)) {
                    return; // may still open a block
                }
                self.at_start = false;
            }
            if self.skip_ws {
                let t = self.buf.trim_start();
                if t.is_empty() {
                    self.buf.clear();
                    return;
                }
                let skip = self.buf.len() - t.len();
                self.buf.drain(..skip);
                self.skip_ws = false;
            }
            if !self.buf.is_empty() {
                out.push(Piece::Content(std::mem::take(&mut self.buf)));
            }
            return;
        }
    }

    fn harmony(&mut self, out: &mut Vec<Piece>, last: bool) {
        loop {
            if self.open {
                // a header runs up to <|message|>
                match self.buf.find(H_MESSAGE) {
                    Some(i) => {
                        let header = self.buf[..i].to_string();
                        self.buf.drain(..i + H_MESSAGE.len());
                        self.channel = parse_header(&header, self.style);
                        self.open = false;
                        continue;
                    }
                    None => {
                        // text with no header at all: take it as the answer
                        let t = self.buf.trim_start();
                        let header_like = t.is_empty()
                            || t.starts_with(H_CHANNEL)
                            || t.starts_with(H_START)
                            || t.starts_with(H_MESSAGE)
                            || H_MESSAGE.starts_with(t)
                            || t.starts_with("to=")
                            || t.starts_with("assistant")
                            || H_CHANNEL.starts_with(t)
                            || H_START.starts_with(t)
                            || "assistant".starts_with(t)
                            || "to=".starts_with(t);
                        if header_like && !last {
                            return;
                        }
                        if !header_like {
                            self.open = false;
                            self.channel = Channel::Content;
                            continue;
                        }
                        self.buf.clear();
                        return;
                    }
                }
            }
            // a message body runs up to the next header
            let next = [H_START, H_CHANNEL].iter().filter_map(|m| self.buf.find(m).map(|i| (i, *m))).min();
            match next {
                Some((i, m)) => {
                    let body = self.buf[..i].to_string();
                    self.emit(body, out);
                    self.end_message();
                    let skip = if m == H_START { i + H_START.len() } else { i };
                    self.buf.drain(..skip);
                    self.open = true;
                }
                None => {
                    let keep = if last { 0 } else { partial_suffix(&self.buf, &[H_START, H_CHANNEL]) };
                    let n = self.buf.len() - keep;
                    let body = self.buf[..n].to_string();
                    self.buf.drain(..n);
                    self.emit(body, out);
                    return;
                }
            }
        }
    }

    fn emit(&mut self, s: String, out: &mut Vec<Piece>) {
        if s.is_empty() {
            return;
        }
        match &self.channel {
            Channel::Reasoning => out.push(Piece::Reasoning(s)),
            Channel::Content => out.push(Piece::Content(s)),
            Channel::Tool(_) => self.args.push_str(&s),
        }
    }

    fn end_message(&mut self) {
        if let Channel::Tool(name) = &self.channel {
            let args = self.args.trim();
            let arguments = if self.style == Style::Muse {
                // values stay text here; `tools::type_arguments` reads them by the schema
                crate::tools::atem_arguments(args).to_string()
            } else {
                match serde_json::from_str::<serde_json::Value>(args) {
                    Ok(v) => v.to_string(),
                    Err(_) => args.to_string(),
                }
            };
            self.calls.push(Call { name: name.clone(), arguments });
        }
        self.args.clear();
        self.channel = Channel::Content;
    }
}

/// A harmony header: `assistant to=functions.x<|channel|>commentary json`, or
/// `<|channel|>analysis`, and so on. A Muse header: ` to=self`, `assistant to=user`,
/// `assistant to=get_weather`.
fn parse_header(h: &str, style: Style) -> Channel {
    if let Some(i) = h.find("to=") {
        let rest = &h[i + 3..];
        let end = rest.find(|c: char| c.is_whitespace() || c == '<').unwrap_or(rest.len());
        let to = &rest[..end];
        if style == Style::Muse {
            return match to {
                "self" => Channel::Reasoning,
                "user" | "commentary" | "" => Channel::Content,
                name => Channel::Tool(name.to_string()),
            };
        }
        if let Some(name) = to.strip_prefix("functions.") {
            if !name.is_empty() {
                return Channel::Tool(name.to_string());
            }
        }
    }
    let channel = h.find(H_CHANNEL).map(|i| {
        let rest = &h[i + H_CHANNEL.len()..];
        let end = rest.find(|c: char| c.is_whitespace() || c == '<').unwrap_or(rest.len());
        &rest[..end]
    });
    match channel {
        Some("analysis") => Channel::Reasoning,
        _ => Channel::Content,
    }
}

/// Join neighbouring pieces of the same kind.
fn merge(v: Vec<Piece>) -> Vec<Piece> {
    let mut out: Vec<Piece> = Vec::with_capacity(v.len());
    for p in v {
        match (out.last_mut(), p) {
            (Some(Piece::Reasoning(a)), Piece::Reasoning(b)) => a.push_str(&b),
            (Some(Piece::Content(a)), Piece::Content(b)) => a.push_str(&b),
            (_, p) => out.push(p),
        }
    }
    out
}

/// The whole reply at once: (reasoning, answer, tool calls).
pub fn split(style: Style, thinking_open: bool, text: &str) -> (String, String, Vec<Call>) {
    let mut r = ReplyStream::new(style, thinking_open);
    let mut pieces = r.push(text);
    let (rest, calls) = r.finish();
    pieces.extend(rest);
    let (mut reasoning, mut content) = (String::new(), String::new());
    for p in pieces {
        match p {
            Piece::Reasoning(s) => reasoning.push_str(&s),
            Piece::Content(s) => content.push_str(&s),
        }
    }
    (reasoning, content, calls)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Feed the text in every split into two parts and in single characters: the result
    /// must not depend on how the text arrives.
    fn check(style: Style, open: bool, text: &str, want: (&str, &str, Vec<Call>)) {
        let whole = split(style, open, text);
        assert_eq!((whole.0.as_str(), whole.1.as_str()), (want.0, want.1), "{text:?}");
        assert_eq!(whole.2, want.2);
        let chars: Vec<char> = text.chars().collect();
        for cut in 0..=chars.len() {
            let (a, b): (String, String) = (chars[..cut].iter().collect(), chars[cut..].iter().collect());
            let mut r = ReplyStream::new(style, open);
            let mut pieces = r.push(&a);
            pieces.extend(r.push(&b));
            let (rest, calls) = r.finish();
            pieces.extend(rest);
            let (mut rs, mut cs) = (String::new(), String::new());
            for p in pieces {
                match p {
                    Piece::Reasoning(s) => rs.push_str(&s),
                    Piece::Content(s) => cs.push_str(&s),
                }
            }
            assert_eq!((rs.as_str(), cs.as_str()), (want.0, want.1), "cut at {cut} of {text:?}");
            assert_eq!(calls, want.2);
        }
        let mut r = ReplyStream::new(style, open);
        let mut pieces = Vec::new();
        for c in chars {
            pieces.extend(r.push(&c.to_string()));
        }
        let (rest, _) = r.finish();
        pieces.extend(rest);
        let joined: String = pieces
            .iter()
            .filter_map(|p| match p {
                Piece::Content(s) => Some(s.as_str()),
                _ => None,
            })
            .collect();
        assert_eq!(joined, want.1);
    }

    #[test]
    fn think_blocks() {
        check(Style::Think, false, "<think>\nhmm, 2+2\n</think>\n\nIt is 4.", ("\nhmm, 2+2\n", "It is 4.", vec![]));
        check(Style::Think, false, "It is 4.", ("", "It is 4.", vec![]));
        // the template opened the block
        check(Style::Think, true, "so 4\n</think>\n\n4", ("so 4\n", "4", vec![]));
        // no closing tag: all reasoning
        check(Style::Think, false, "<think>still thinking", ("still thinking", "", vec![]));
        check(Style::Gemma4, false, "<|channel>thought\nhmm, 2+2<channel|>It is 4.", ("hmm, 2+2", "It is 4.", vec![]));
        check(Style::Gemma4, false, "It is 4.", ("", "It is 4.", vec![]));
        check(Style::Gemma4, true, "\nso 4<channel|>4", ("so 4", "4", vec![]));
        assert!(opens_thinking("<|im_start|>assistant\n<think>\n"));
        assert!(!opens_thinking("<|im_start|>assistant\n<think>\n\n</think>\n\n"));
    }

    #[test]
    fn harmony_channels_and_calls() {
        check(
            Style::Harmony,
            false,
            "<|channel|>analysis<|message|>User asks 2+2.<|start|>assistant<|channel|>final<|message|>4",
            ("User asks 2+2.", "4", vec![]),
        );
        check(
            Style::Harmony,
            false,
            "<|channel|>analysis<|message|>Need weather.<|start|>assistant to=functions.get_weather<|channel|>commentary json<|message|>{\"city\": \"Paris\"}",
            ("Need weather.", "", vec![Call { name: "get_weather".into(), arguments: "{\"city\":\"Paris\"}".into() }]),
        );
        check(
            Style::Harmony,
            false,
            "<|channel|>commentary to=functions.lookup <|constrain|>json<|message|>{\"q\":1}",
            ("", "", vec![Call { name: "lookup".into(), arguments: "{\"q\":1}".into() }]),
        );
        // a reply with no harmony structure is the answer
        check(Style::Harmony, false, "Hello there", ("", "Hello there", vec![]));
        assert_eq!(style_for("<|start|>{{ x }}<|channel|>final<|message|>"), Style::Harmony);
        assert_eq!(style_for("{% if x %}<think>\n\n</think>{% endif %}"), Style::Think);
        assert_eq!(style_for("{{- '<|channel>thought\\n' + t + '\\n<channel|>' -}}"), Style::Gemma4);
        assert_eq!(style_for("<|im_start|>"), Style::Plain);
    }

    #[test]
    fn muse_recipients_and_calls() {
        // the prompt ends with "<|start|>assistant"; <|eom|> is a control token and not shown
        check(
            Style::Muse,
            false,
            " to=self<|message|>User asks 2+2.<|start|>assistant to=user<|message|>It is 4.",
            ("User asks 2+2.", "It is 4.", vec![]),
        );
        // no recipient: the answer
        check(Style::Muse, false, "<|message|>Hi!", ("", "Hi!", vec![]));
        check(
            Style::Muse,
            false,
            " to=self<|message|>Need weather.<|start|>assistant to=commentary<|message|>Checking.<|start|>assistant to=get_weather<|message|><atem:function_calls>\n<atem:invoke name=\"get_weather\">\n<atem:parameter name=\"city\">Paris</atem:parameter>\n<atem:parameter name=\"days\">3</atem:parameter>\n</atem:invoke>\n</atem:function_calls>",
            (
                "Need weather.",
                "Checking.",
                vec![Call { name: "get_weather".into(), arguments: "{\"city\":\"Paris\",\"days\":\"3\"}".into() }],
            ),
        );
        let tpl = "<|start|>assistant to=self<|message|>{{ r }}<|eom|><atem:function_calls>";
        assert_eq!(style_for(tpl), Style::Muse);
        // argument types come from the tool's schema
        let tools = vec![serde_json::json!({"type": "function", "function": {"name": "get_weather", "parameters": {
            "type": "object", "properties": {"city": {"type": "string"}, "days": {"type": "integer"}, "code": {"type": "string"}}}}})];
        let mut calls = vec![Call {
            name: "get_weather".into(),
            arguments: "{\"city\":\"Paris\",\"days\":\"3\",\"code\":\"75\"}".into(),
        }];
        crate::tools::type_arguments(&tools, &mut calls);
        assert_eq!(calls[0].arguments, "{\"city\":\"Paris\",\"days\":3,\"code\":\"75\"}");
    }
}
