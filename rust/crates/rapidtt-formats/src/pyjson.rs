//! JSON and string helpers that reproduce Python's output byte for byte.
//!
//! Prompts must match the official Python encoders, which use `json.dumps(ensure_ascii=False)`
//! (`", "` and `": "` separators) and `str.isspace()` for stripping.

use serde_json::Value;

/// Returns `json.dumps(value, ensure_ascii=False)`.
pub(crate) fn dumps(value: &Value) -> String {
    let mut out = String::new();
    write_value(&mut out, value);
    out
}

/// Returns the JSON string literal of `text`, quotes included.
pub(crate) fn dumps_str(text: &str) -> String {
    let mut out = String::with_capacity(text.len() + 2);
    write_str(&mut out, text);
    out
}

/// Returns `text` escaped for the inside of a JSON string; pieces can be escaped separately.
pub(crate) fn escape(text: &str) -> String {
    let quoted = dumps_str(text);
    quoted[1..quoted.len() - 1].to_string()
}

fn write_value(out: &mut String, value: &Value) {
    match value {
        Value::Null => out.push_str("null"),
        Value::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
        Value::Number(n) => out.push_str(&number(n)),
        Value::String(s) => write_str(out, s),
        Value::Array(items) => {
            out.push('[');
            for (i, item) in items.iter().enumerate() {
                if i > 0 {
                    out.push_str(", ");
                }
                write_value(out, item);
            }
            out.push(']');
        }
        Value::Object(map) => {
            out.push('{');
            for (i, (key, item)) in map.iter().enumerate() {
                if i > 0 {
                    out.push_str(", ");
                }
                write_str(out, key);
                out.push_str(": ");
                write_value(out, item);
            }
            out.push('}');
        }
    }
}

fn write_str(out: &mut String, text: &str) {
    // serde_json escapes exactly the set Python does with ensure_ascii=False.
    out.push_str(&serde_json::to_string(text).expect("strings always serialize"));
}

/// Returns `str()` of a Python number as `json.loads` would have produced it.
pub(crate) fn number(n: &serde_json::Number) -> String {
    if n.is_i64() || n.is_u64() {
        return n.to_string();
    }
    let f = n.as_f64().unwrap_or(0.0);
    py_float(f)
}

fn py_float(f: f64) -> String {
    if f.is_finite() && f == f.trunc() && f.abs() < 1e16 {
        return format!("{f:.1}");
    }
    let text = format!("{f:e}");
    // Rust writes 1e20 and 1.5e-7; Python writes 1e+20 and 1.5e-07.
    match text.split_once('e') {
        Some((mantissa, exp)) if f.abs() >= 1e16 || f.abs() < 1e-4 => {
            let (sign, digits) = match exp.strip_prefix('-') {
                Some(d) => ('-', d),
                None => ('+', exp),
            };
            format!("{mantissa}e{sign}{digits:0>2}")
        }
        _ => f.to_string(),
    }
}

/// Returns whether Python's `str.isspace()` holds for `c`.
pub(crate) fn is_space(c: char) -> bool {
    c.is_whitespace() || ('\x1c'..='\x1f').contains(&c)
}

pub(crate) fn strip(text: &str) -> &str {
    text.trim_matches(is_space)
}

pub(crate) fn lstrip(text: &str) -> &str {
    text.trim_start_matches(is_space)
}

pub(crate) fn rstrip(text: &str) -> &str {
    text.trim_end_matches(is_space)
}

/// Returns Python's truthiness of a JSON value.
pub(crate) fn truthy(value: &Value) -> bool {
    match value {
        Value::Null => false,
        Value::Bool(b) => *b,
        Value::Number(n) => n.as_f64().is_some_and(|f| f != 0.0),
        Value::String(s) => !s.is_empty(),
        Value::Array(a) => !a.is_empty(),
        Value::Object(o) => !o.is_empty(),
    }
}

/// Returns `f'{value}'` for a JSON value as Python would format the parsed object.
pub(crate) fn display(value: &Value) -> String {
    match value {
        Value::String(s) => s.clone(),
        Value::Null => "None".into(),
        Value::Bool(true) => "True".into(),
        Value::Bool(false) => "False".into(),
        Value::Number(n) => number(n),
        other => dumps(other),
    }
}

/// Returns the repr of a Python list of strings, e.g. `['a', 'b']`.
pub(crate) fn repr_list<S: AsRef<str>>(items: &[S]) -> String {
    let inner: Vec<String> = items.iter().map(|s| format!("'{}'", s.as_ref())).collect();
    format!("[{}]", inner.join(", "))
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn dumps_matches_python_separators_and_escapes() {
        let v = json!({"b": [1, 2.5, true, null], "a": "x\"\n\u{1}é"});
        assert_eq!(
            dumps(&v),
            r#"{"b": [1, 2.5, true, null], "a": "x\"\n\u0001é"}"#
        );
        assert_eq!(escape("a\"b"), "a\\\"b");
    }

    #[test]
    fn floats_render_like_python() {
        assert_eq!(py_float(1.0), "1.0");
        assert_eq!(py_float(2.5), "2.5");
        assert_eq!(py_float(1e20), "1e+20");
        assert_eq!(py_float(1.5e-7), "1.5e-07");
    }

    #[test]
    fn strip_uses_python_whitespace() {
        assert_eq!(strip("\x1c a \u{3000}"), "a");
        assert_eq!(lstrip("\n x "), "x ");
        assert_eq!(rstrip(" x \t"), " x");
    }
}
