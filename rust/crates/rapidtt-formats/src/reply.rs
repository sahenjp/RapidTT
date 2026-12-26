//! What the reply parsers of all formats share: deltas, stop strings and tool arguments.
//!
//! Parsers take the text of a reply in pieces of any size; any cuts give the same result. Text that
//! may still turn into markup is held back. Output that breaks a grammar is returned as content or
//! closed into valid JSON, and [`ReplyParser::malformed`] says why.

use std::collections::{BTreeSet, HashMap, VecDeque};
use std::ops::{Deref, Range, RangeTo};

use serde_json::Value;

use crate::models::Piece;
use crate::pyjson;
use crate::request::ToolDefinition;

/// One piece of a parsed reply.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Delta {
    Reasoning(String),
    Content(String),
    ToolStart { id: String, name: String },
    ToolArgs { id: String, arguments: String },
}

/// A tool call as read so far.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ParsedToolCall {
    pub id: String,
    pub name: String,
    pub namespace: Option<String>,
    /// JSON text; always valid once the parser is finished.
    pub arguments: String,
    /// False when the reply ended or broke off inside the call.
    pub complete: bool,
}

/// Reads a reply while it is generated.
pub trait ReplyParser {
    /// Parses decoded text with inline control token spellings.
    fn push(&mut self, text: &str) -> Vec<Delta>;

    /// Parses a tokenized piece, preserving literal text even when it spells a control.
    fn push_piece(&mut self, piece: &Piece) -> Vec<Delta>;

    /// Returns what was held back; the reply is over.
    fn finish(&mut self) -> Vec<Delta>;

    /// Returns the calls read so far.
    fn tool_calls(&self) -> &[ParsedToolCall];

    /// Returns why the reply broke its grammar, if it did.
    fn malformed(&self) -> Option<&str>;
}

/// Returns the length of the longest proper suffix of `buf` that is a prefix of `marker`.
pub(crate) fn held(buf: &str, marker: &str) -> usize {
    let max = buf.len().min(marker.len().saturating_sub(1));
    (1..=max)
        .rev()
        .find(|&n| {
            marker
                .as_bytes()
                .starts_with(&buf.as_bytes()[buf.len() - n..])
        })
        .unwrap_or(0)
}

/// OpenAI `stop` strings over streamed text.
///
/// Never emits a stop string (unless asked to include it) or a prefix that may become one.
#[derive(Clone, Debug, Default)]
pub struct StopMatcher {
    stops: Vec<String>,
    include: bool,
    buf: String,
    hit: Option<String>,
}

impl StopMatcher {
    pub fn new<I>(stops: I, include: bool) -> Self
    where
        I: IntoIterator,
        I::Item: Into<String>,
    {
        StopMatcher {
            stops: stops
                .into_iter()
                .map(Into::into)
                .filter(|s: &String| !s.is_empty())
                .collect(),
            include,
            ..Default::default()
        }
    }

    /// Returns the stop string that ended the text.
    pub fn hit(&self) -> Option<&str> {
        self.hit.as_deref()
    }

    /// Returns the text that is safe to emit; empty once a stop string was found.
    pub fn push(&mut self, text: &str) -> String {
        if self.hit.is_some() {
            return String::new();
        }
        if self.stops.is_empty() {
            return text.to_string();
        }
        self.buf.push_str(text);
        // Earliest match, and of those the longest.
        let best = self
            .stops
            .iter()
            .filter_map(|s| self.buf.find(s.as_str()).map(|i| (i, s)))
            .min_by_key(|(i, s)| (*i, usize::MAX - s.len()));
        if let Some((at, stop)) = best {
            let end = at + if self.include { stop.len() } else { 0 };
            self.hit = Some(stop.clone());
            let out = self.buf[..end].to_string();
            self.buf.clear();
            return out;
        }
        let keep = self
            .stops
            .iter()
            .map(|s| held(&self.buf, s))
            .max()
            .unwrap_or(0);
        let rest = self.buf.split_off(self.buf.len() - keep);
        std::mem::replace(&mut self.buf, rest)
    }

    /// Returns the held text at the end of the reply.
    pub fn finish(&mut self) -> String {
        std::mem::take(&mut self.buf)
    }
}

// ---- arguments that the model writes as text ---------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum Kind {
    Object,
    Array,
    String,
    Boolean,
    Integer,
    Number,
    Null,
}

type Kinds = BTreeSet<Kind>;

fn kind_of(value: &Value) -> Kind {
    match value {
        Value::Null => Kind::Null,
        Value::Bool(_) => Kind::Boolean,
        Value::Number(n) if n.is_f64() => Kind::Number,
        Value::Number(_) => Kind::Integer,
        Value::String(_) => Kind::String,
        Value::Array(_) => Kind::Array,
        Value::Object(_) => Kind::Object,
    }
}

fn kind_named(name: &str) -> Option<Kind> {
    Some(match name {
        "object" => Kind::Object,
        "array" => Kind::Array,
        "string" => Kind::String,
        "boolean" => Kind::Boolean,
        "integer" => Kind::Integer,
        "number" => Kind::Number,
        "null" => Kind::Null,
        _ => return None,
    })
}

/// Returns the JSON types a value of this schema can have; `None` if the schema does not say.
fn kinds(schema: &Value, root: &Value, refs: &mut HashMap<String, Option<Kinds>>) -> Option<Kinds> {
    let schema = schema.as_object()?;
    let mut found: Vec<Option<Kinds>> = Vec::new();
    if let Some(name) = schema
        .get("$ref")
        .and_then(Value::as_str)
        .filter(|r| r.starts_with('#'))
    {
        if !refs.contains_key(name) {
            // Stays unknown while it is followed, which ends cycles.
            refs.insert(name.to_string(), None);
            let mut node = Some(root);
            for part in name[1..].split('/').skip(1) {
                let key = part.replace("~1", "/").replace("~0", "~");
                node = node.and_then(|n| n.as_object()?.get(&key));
            }
            let result = node.and_then(|n| kinds(n, root, refs));
            refs.insert(name.to_string(), result);
        }
        found.push(refs[name].clone());
    }
    let declared: Vec<&str> = match schema.get("type") {
        Some(Value::String(t)) => vec![t],
        Some(Value::Array(t)) if t.iter().all(Value::is_string) => {
            t.iter().filter_map(Value::as_str).collect()
        }
        _ => Vec::new(),
    };
    if !declared.is_empty() {
        found.push(Some(declared.into_iter().filter_map(kind_named).collect()));
    }
    if let Some(values) = schema
        .get("enum")
        .and_then(Value::as_array)
        .filter(|v| !v.is_empty())
    {
        found.push(Some(values.iter().map(kind_of).collect()));
    }
    if let Some(value) = schema.get("const") {
        found.push(Some([kind_of(value)].into()));
    }
    for key in ["anyOf", "oneOf"] {
        if let Some(branches) = schema
            .get(key)
            .and_then(Value::as_array)
            .filter(|v| !v.is_empty())
        {
            let all: Option<Vec<Kinds>> = branches.iter().map(|s| kinds(s, root, refs)).collect();
            found.push(all.map(|k| k.into_iter().flatten().collect()));
        }
    }
    if let Some(branches) = schema.get("allOf").and_then(Value::as_array) {
        for branch in branches {
            found.push(kinds(branch, root, refs));
        }
    }
    found
        .into_iter()
        .flatten()
        .map(|mut k| {
            if k.contains(&Kind::Number) {
                k.insert(Kind::Integer);
            }
            k
        })
        .reduce(|a, b| a.intersection(&b).copied().collect())
        .filter(|k| !k.is_empty())
}

/// Returns the JSON of an argument the model wrote as `raw`.
///
/// Text stays text where it can be a string, unless it is a value of another allowed type.
fn json_value(raw: &str, allowed: Option<&Kinds>) -> String {
    let can = |k: Kind| allowed.is_some_and(|a| a.contains(&k));
    let only_string = allowed.is_some_and(|a| a.len() == 1) && can(Kind::String);
    if only_string {
        return pyjson::dumps_str(raw);
    }
    let word = pyjson::strip(raw);
    let Ok(value) = serde_json::from_str::<Value>(raw) else {
        if allowed.is_some() && !can(Kind::String) {
            // Booleans and null as Python spells them.
            let lower = word.to_lowercase();
            if can(Kind::Boolean) && (lower == "true" || lower == "false") {
                return lower;
            }
            if can(Kind::Null) && word == "None" {
                return "null".into();
            }
        }
        return pyjson::dumps_str(raw);
    };
    let mut kind = kind_of(&value);
    // Integers beyond 64 bits parse as floats.
    if kind == Kind::Number && !word.contains(['.', 'e', 'E']) {
        kind = Kind::Integer;
    }
    if allowed.is_some() && can(Kind::String) && (kind == Kind::String || !can(kind)) {
        return pyjson::dumps_str(raw);
    }
    if kind == Kind::Number && !can(Kind::Number) && can(Kind::Integer) {
        if let Some(f) = value.as_f64().filter(|f| f.fract() == 0.0) {
            return if f == 0.0 {
                "0".into()
            } else {
                format!("{f:.0}")
            };
        }
    }
    word.to_string()
}

/// Builds the JSON arguments of calls in formats that write every argument as plain text.
///
/// Strings are streamed; a value that may be something else becomes JSON once complete, as the
/// tool's parameter schema decides.
#[derive(Clone, Debug, Default)]
pub struct TextArguments {
    schemas: HashMap<String, Value>,
    allowed: Option<Kinds>,
    /// What there is of a value that is not streamed.
    value: Option<String>,
    params: usize,
}

impl TextArguments {
    pub fn new(tools: &[ToolDefinition]) -> Self {
        let schemas = tools
            .iter()
            .map(|t| {
                let schema = t.parameters().filter(|p| p.is_object()).cloned();
                (t.name().to_string(), schema.unwrap_or(Value::Null))
            })
            .collect();
        TextArguments {
            schemas,
            ..Default::default()
        }
    }

    pub fn has_tool(&self, name: &str) -> bool {
        self.schemas.contains_key(name)
    }

    pub(crate) fn tool_names(&self) -> impl Iterator<Item = &str> {
        self.schemas.keys().map(String::as_str)
    }

    /// Starts the arguments of another call.
    pub fn begin_call(&mut self) {
        self.params = 0;
        self.value = None;
    }

    /// Starts the argument `key` of `tool` and returns the JSON that opens it.
    pub fn start(&mut self, tool: &str, key: &str) -> String {
        let null = Value::Null;
        let schema = self.schemas.get(tool).unwrap_or(&null);
        let of_key = schema
            .get("properties")
            .and_then(|p| p.as_object()?.get(key))
            .or_else(|| schema.get("additionalProperties"));
        self.allowed = of_key.and_then(|s| kinds(s, schema, &mut HashMap::new()));
        let streamed = self
            .allowed
            .as_ref()
            .is_some_and(|a| a.len() == 1 && a.contains(&Kind::String));
        self.value = (!streamed).then(String::new);
        let comma = if self.params > 0 { ", " } else { "{" };
        self.params += 1;
        let quote = if streamed { "\"" } else { "" };
        format!("{comma}{}: {quote}", pyjson::dumps_str(key))
    }

    /// Returns the JSON that more text of the value adds.
    pub fn push(&mut self, text: &str) -> String {
        match &mut self.value {
            None => pyjson::escape(text),
            Some(value) => {
                value.push_str(text);
                String::new()
            }
        }
    }

    /// Ends the value with `text` and returns the rest of its JSON.
    pub fn end(&mut self, text: &str) -> String {
        match self.value.take() {
            None => pyjson::escape(text) + "\"",
            Some(value) => json_value(&(value + text), self.allowed.as_ref()),
        }
    }

    /// Returns what closes the arguments of the call.
    pub fn close(&self) -> &'static str {
        if self.params > 0 {
            "}"
        } else {
            "{}"
        }
    }
}

// ---- what parsers write into --------------------------------------------------------------------

/// Deltas and calls of one reply.
#[derive(Default)]
pub(crate) struct Sink {
    pub out: Vec<Delta>,
    pub calls: Vec<ParsedToolCall>,
    pub malformed: Option<String>,
    pub reasoned: bool,
    pub answered: bool,
}

impl Sink {
    pub fn reason(&mut self, text: impl Into<String>) {
        let text = text.into();
        if !text.is_empty() {
            self.reasoned = true;
            self.out.push(Delta::Reasoning(text));
        }
    }

    pub fn content(&mut self, text: impl Into<String>) {
        let text = text.into();
        if !text.is_empty() {
            self.answered = true;
            self.out.push(Delta::Content(text));
        }
    }

    pub fn problem(&mut self, why: &str) {
        self.malformed.get_or_insert_with(|| why.to_string());
    }

    pub fn start(&mut self, name: &str, namespace: Option<&str>) {
        let id = format!("call_{}", &uuid::Uuid::new_v4().simple().to_string()[..24]);
        self.out.push(Delta::ToolStart {
            id: id.clone(),
            name: name.to_string(),
        });
        self.calls.push(ParsedToolCall {
            id,
            name: name.to_string(),
            namespace: namespace.map(str::to_string),
            arguments: String::new(),
            complete: false,
        });
    }

    /// Appends to the arguments of the last call.
    pub fn args(&mut self, text: impl Into<String>) {
        let text = text.into();
        if let Some(call) = self.calls.last_mut().filter(|_| !text.is_empty()) {
            call.arguments.push_str(&text);
            self.out.push(Delta::ToolArgs {
                id: call.id.clone(),
                arguments: text,
            });
        }
    }

    pub fn complete(&mut self, complete: bool) {
        if let Some(call) = self.calls.last_mut() {
            call.complete = complete;
        }
    }
}

#[derive(Default)]
pub(crate) struct ReplyBuffer {
    text: String,
    // Only typed pieces need boundaries. Raw push() may span arbitrary cuts.
    spans: VecDeque<(Range<usize>, bool)>,
    offset: usize,
}

impl Deref for ReplyBuffer {
    type Target = str;

    fn deref(&self) -> &str {
        &self.text
    }
}

impl ReplyBuffer {
    fn push_piece(&mut self, piece: &Piece) {
        let (text, control) = match piece {
            Piece::Text(text) => (text.as_str(), false),
            Piece::Control(token) => (*token, true),
        };
        if text.is_empty() {
            return;
        }
        let start = self.offset + self.len();
        self.text.push_str(text);
        let end = start + text.len();
        if !control {
            if let Some((prev, false)) = self.spans.back_mut() {
                if prev.end == start {
                    prev.end = end;
                    return;
                }
            }
        }
        self.spans.push_back((start..end, control));
    }

    pub fn is_control(&self, at: usize, token: &str) -> bool {
        let start = self.offset + at;
        let end = start + token.len();
        let i = self.spans.partition_point(|(span, _)| span.end <= start);
        match self.spans.get(i) {
            Some((span, control)) if span.start < end => *control && *span == (start..end),
            _ => true,
        }
    }

    pub fn drain(&mut self, range: RangeTo<usize>) -> std::string::Drain<'_> {
        self.offset += range.end;
        while self
            .spans
            .front()
            .is_some_and(|(span, _)| span.end <= self.offset)
        {
            self.spans.pop_front();
        }
        self.text.drain(range)
    }

    pub fn clear(&mut self) {
        self.text.clear();
        self.spans.clear();
        self.offset = 0;
    }
}

/// A parser that consumes a buffer into a [`Sink`].
pub(crate) trait Grammar {
    fn sink(&mut self) -> &mut Sink;
    fn sink_ref(&self) -> &Sink;
    fn finished(&mut self) -> &mut bool;
    fn buffer(&mut self) -> &mut ReplyBuffer;
    /// Takes what can be read from the buffer; `last`: nothing comes any more.
    fn drain(&mut self, last: bool);
}

impl<T: Grammar> ReplyParser for T {
    fn push(&mut self, text: &str) -> Vec<Delta> {
        if *self.finished() || text.is_empty() {
            return Vec::new();
        }
        self.buffer().text.push_str(text);
        self.drain(false);
        std::mem::take(&mut self.sink().out)
    }

    fn push_piece(&mut self, piece: &Piece) -> Vec<Delta> {
        if *self.finished() {
            return Vec::new();
        }
        self.buffer().push_piece(piece);
        self.drain(false);
        std::mem::take(&mut self.sink().out)
    }

    fn finish(&mut self) -> Vec<Delta> {
        if std::mem::replace(self.finished(), true) {
            return Vec::new();
        }
        self.drain(true);
        std::mem::take(&mut self.sink().out)
    }

    fn tool_calls(&self) -> &[ParsedToolCall] {
        &self.sink_ref().calls
    }

    fn malformed(&self) -> Option<&str> {
        self.sink_ref().malformed.as_deref()
    }
}

macro_rules! grammar_fields {
    ($($path:ident).+) => {
        fn sink(&mut self) -> &mut Sink {
            &mut self.$($path).+
        }
        fn sink_ref(&self) -> &Sink {
            &self.$($path).+
        }
        fn finished(&mut self) -> &mut bool {
            &mut self.finished
        }
        fn buffer(&mut self) -> &mut ReplyBuffer {
            &mut self.buf
        }
    };
}
pub(crate) use grammar_fields;

// ---- grammars divided by control tokens ---------------------------------------------------------

/// What follows the text a state reads.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Mark {
    /// Nothing yet: the text may go on.
    Pending,
    /// The reply ends.
    End,
    Control(&'static str),
}

/// A grammar whose control tokens divide a reply.
pub(crate) trait Marked {
    const CONTROLS: &'static [&'static str];

    fn state(&self) -> u8;

    /// Reads the text up to `mark` in the current state and returns what it leaves.
    fn step<'a>(&mut self, text: &'a str, mark: Mark) -> &'a str;

    /// Acts on a control token or the end; `left` is the text no state took.
    fn mark(&mut self, mark: Mark, left: &str);
}

pub(crate) fn drain_marked<M: Marked>(parser: &mut M, buf: &mut ReplyBuffer, last: bool) {
    loop {
        let found = M::CONTROLS
            .iter()
            .filter_map(|&c| {
                buf.match_indices(c)
                    .find(|&(i, _)| buf.is_control(i, c))
                    .map(|(i, _)| (i, c))
            })
            .min_by_key(|&(i, _)| i);
        let (end, mark) = match found {
            Some((i, c)) => (i, Mark::Control(c)),
            None if last => (buf.len(), Mark::End),
            None => {
                let keep = M::CONTROLS.iter().map(|c| held(buf, c)).max().unwrap_or(0);
                (buf.len() - keep, Mark::Pending)
            }
        };
        let mut text = &buf[..end];
        while !text.is_empty() {
            let (state, size) = (parser.state(), text.len());
            text = parser.step(text, mark);
            if parser.state() == state && text.len() == size {
                break;
            }
        }
        match mark {
            Mark::Pending => {
                let taken = end - text.len();
                buf.drain(..taken);
                return;
            }
            Mark::End => {
                parser.mark(mark, text);
                buf.clear();
                return;
            }
            Mark::Control(c) => {
                parser.mark(mark, text);
                buf.drain(..end + c.len());
            }
        }
    }
}

/// Returns whether `text` can be the beginning of one of `tags`; an open tag stands without `>`.
pub(crate) fn unfinished(text: &str, tags: &[&str]) -> bool {
    tags.iter().any(|tag| {
        tag.starts_with(text) || !tag.ends_with('>') && text.starts_with(tag) && !text.contains('>')
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn run(stops: &[&str], include: bool, pieces: &[&str]) -> (Vec<String>, Option<String>) {
        let mut m = StopMatcher::new(stops.iter().copied(), include);
        let mut out: Vec<String> = pieces.iter().map(|p| m.push(p)).collect();
        out.push(m.finish());
        (out, m.hit().map(str::to_string))
    }

    #[test]
    fn stop_matcher_buffers_prefixes() {
        let (out, hit) = run(&["STOP"], false, &["a S", "T", "O", "x ST", "OP!", "more"]);
        assert_eq!(out, ["a ", "", "", "STOx ", "", "", ""]);
        assert_eq!(hit.as_deref(), Some("STOP"));
    }

    #[test]
    fn stop_matcher_flushes_a_partial_stop_at_the_end() {
        let (out, hit) = run(&["</s>"], false, &["é </"]);
        assert_eq!(out, ["é ", "</"]);
        assert_eq!(hit, None);
    }

    #[test]
    fn stop_matcher_prefers_the_earliest_then_longest_and_can_include() {
        assert_eq!(run(&["b", "ab", "abc"], true, &["xabcd"]).0, ["xabc", ""]);
        assert_eq!(run(&["", "z"], false, &["abc"]).0, ["abc", ""]);
        assert_eq!(run(&[], false, &["abc"]).0, ["abc", ""]);
    }

    fn tool() -> Vec<ToolDefinition> {
        vec![ToolDefinition::function(
            "f",
            "",
            json!({"type": "object", "$defs": {"n": {"type": "number"}}, "properties": {
                "s": {"type": "string"},
                "i": {"type": "integer"},
                "n": {"$ref": "#/$defs/n"},
                "b": {"type": "boolean"},
                "o": {"type": "object"},
                "a": {"type": "array"},
                "u": {"anyOf": [{"type": "string"}, {"type": "null"}]},
                "e": {"enum": [1, 2]}
            }}),
        )]
    }

    fn argument(key: &str, raw: &str) -> String {
        let mut args = TextArguments::new(&tool());
        let mut out = args.start("f", key);
        for c in raw.chars() {
            out += &args.push(&c.to_string());
        }
        out += &args.end("");
        out + args.close()
    }

    #[test]
    fn arguments_follow_the_schema() {
        for (key, raw, value) in [
            ("s", "12\n\"x\"", r#""12\n\"x\"""#),
            ("i", " 12 ", "12"),
            ("i", "2.0", "2"),
            ("i", "100000000000000000000000", "100000000000000000000000"),
            ("i", "twelve", r#""twelve""#),
            ("n", "2.5", "2.5"),
            ("b", "True", "true"),
            ("o", r#"{"a": [1]}"#, r#"{"a": [1]}"#),
            ("a", "[1, 2]", "[1, 2]"),
            ("a", "[1,", r#""[1,""#),
            ("u", "null", "null"),
            ("u", "5", r#""5""#),
            ("u", "\"q\"", r#""\"q\"""#),
            ("e", "2", "2"),
            ("missing", "7", "7"),
            ("missing", "NaN", r#""NaN""#),
        ] {
            assert_eq!(
                argument(key, raw),
                format!("{{\"{key}\": {value}}}"),
                "{key}={raw}"
            );
        }
    }

    #[test]
    fn arguments_separate_parameters() {
        let mut args = TextArguments::new(&tool());
        assert_eq!(args.close(), "{}");
        let mut out = args.start("f", "s") + &args.end("a");
        out += &args.start("f", "i");
        out += &args.end("1");
        assert_eq!(out + args.close(), r#"{"s": "a", "i": 1}"#);
        args.begin_call();
        assert_eq!(args.close(), "{}");
    }

    #[test]
    fn cyclic_refs_end() {
        let schema = json!({"$defs": {"a": {"$ref": "#/$defs/a"}}, "$ref": "#/$defs/a"});
        assert_eq!(kinds(&schema, &schema, &mut HashMap::new()), None);
    }
}
