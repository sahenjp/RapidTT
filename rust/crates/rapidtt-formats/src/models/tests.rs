use serde_json::{json, Value};

use super::*;
use crate::reply::Delta;
use crate::request::{ChatMessage, ToolCall};

const FAMILIES: [ModelFamily; 4] = [
    ModelFamily::DeepSeekV41,
    ModelFamily::Glimmer,
    ModelFamily::Mistral5,
    ModelFamily::Qwen4,
];

fn request(value: Value) -> ChatRequest {
    serde_json::from_value(value).expect("valid request")
}

fn tools() -> Value {
    json!([{"type": "function", "function": {"name": "get_weather", "description": "Weather",
        "parameters": {"type": "object", "properties": {
            "city": {"type": "string"}, "days": {"type": "integer"}}}}}])
}

fn format(family: ModelFamily) -> Box<dyn ChatFormat + Send + Sync> {
    match family {
        ModelFamily::Glimmer => Box::new(GlimmerFormat {
            current_date: Some("2026-01-02".into()),
        }),
        other => other.format(),
    }
}

fn render(family: ModelFamily, value: Value) -> Prompt {
    format(family).render(&request(value)).expect("renders")
}

fn history() -> Value {
    json!({"tools": tools(), "messages": [
        {"role": "system", "content": "Be brief."},
        {"role": "user", "content": "Weather?"},
        {"role": "assistant", "reasoning_content": "Look it up.", "tool_calls": [
            {"id": "a", "function": {"name": "get_weather", "arguments": "{\"city\": \"Tokyo\", \"days\": 2}"}},
            {"id": "b", "function": {"name": "get_weather", "arguments": "{\"city\": \"Oslo\"}"}}]},
        {"role": "tool", "tool_call_id": "b", "content": "COLD"},
        {"role": "tool", "tool_call_id": "a", "content": "WARM"}
    ]})
}

#[test]
fn model_names() {
    for (name, family) in [
        ("deepseek-v4.1-flash-1214", ModelFamily::DeepSeekV41),
        (
            "deepseek-ai/DeepSeek-V4.1-Flash-1214/",
            ModelFamily::DeepSeekV41,
        ),
        ("muse-glimmer-1.5", ModelFamily::Glimmer),
        ("mistral-5-nano", ModelFamily::Mistral5),
        ("NemoChonk-Flash-422B-A24B-Preview", ModelFamily::Mistral5),
        ("Qwen4-35B-A3B", ModelFamily::Qwen4),
    ] {
        assert_eq!(ModelFamily::from_model_name(name), Some(family), "{name}");
    }
    assert_eq!(ModelFamily::from_model_name("llama"), None);
}

#[test]
fn deepseek_prompt() {
    let chat = render(
        ModelFamily::DeepSeekV41,
        json!({"messages": [{"role": "user", "content": "Hi"}]}),
    );
    assert_eq!(
        chat.text(),
        "<｜begin▁of▁sentence｜><｜System｜>Reasoning Effort: 75 (range 1-100, the higher the value, the more \
         thorough the reasoning)\n\n<｜User｜>Hi<｜Assistant｜><think>"
    );
    assert!(chat.thinking);
    let plain = render(
        ModelFamily::DeepSeekV41,
        json!({"reasoning_effort": "none", "messages": [{"role": "user", "content": "Hi"}]}),
    );
    assert_eq!(
        plain.text(),
        "<｜begin▁of▁sentence｜><｜User｜>Hi<｜Assistant｜></think>"
    );

    let text = render(ModelFamily::DeepSeekV41, history()).text();
    assert!(text.contains("<｜System｜>Reasoning Effort: 75"));
    assert!(text.contains("Be brief.\n\n## Tools\n\n"));
    assert!(text.contains("\n<｜DSML｜ invoke name=\"$TOOL_NAME\">\n"));
    assert!(
        text.contains("{\"name\": \"get_weather\", \"description\": \"Weather\", \"parameters\": ")
    );
    assert!(text.contains(
        "<｜Assistant｜><think>Look it up.</think>\n\n<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"get_weather\">\n\
         <｜DSML｜ parameter name=\"city\" string=\"true\">Tokyo</｜DSML｜ parameter>\n\
         <｜DSML｜ parameter name=\"days\" string=\"false\">2</｜DSML｜ parameter>\n</｜DSML｜ invoke>\n"
    ));
    assert!(text.ends_with(
        "</｜DSML｜ calls><｜end▁of▁sentence｜><｜User｜><tool_result>WARM</tool_result>\n\n\
         <tool_result>COLD</tool_result><｜Assistant｜><think>"
    ));
}

#[test]
fn glimmer_prompt() {
    let chat = render(
        ModelFamily::Glimmer,
        json!({"messages": [{"role": "user", "content": "<|eot|>"}]}),
    );
    assert!(chat
        .text()
        .starts_with("<|begin_of_text|><|start|>system<|message|>You are an open source"));
    assert!(chat
        .text()
        .contains("Current date: 2026-01-02.\n\nReasoning strength: 512."));
    assert!(chat
        .text()
        .ends_with("<|eot|><|start|>user<|message|>< |eot|><|eot|><|start|>assistant"));
    let plain = render(
        ModelFamily::Glimmer,
        json!({"reasoning_effort": "none", "messages": [{"role": "user", "content": "x"}]}),
    );
    assert!(plain
        .text()
        .ends_with("<|start|>assistant to=user<|message|>"));
    assert!(!plain.thinking);

    let text = render(ModelFamily::Glimmer, history()).text();
    assert!(text.contains("<atem:function_calls>\n<atem:invoke name=\"$FUNCTION_NAME\">"));
    assert!(text.contains("\"additionalProperties\": false}"));
    assert!(text.contains(
        "<|start|>assistant to=self<|message|>Look it up.<|eom|><|start|>assistant to=get_weather<|message|>\
         <atem:function_calls>\n<atem:invoke name=\"get_weather\">\n\
         <atem:parameter name=\"city\">Tokyo</atem:parameter>\n\
         <atem:parameter name=\"days\">2</atem:parameter>\n</atem:invoke>\n</atem:function_calls><|eom|>"
    ));
    assert!(text.ends_with(
        "<|start|>tool get_weather<|message|><tool_output name=\"get_weather\">\nWARM\n</tool_output><|eot|>\
         <|start|>assistant"
    ));
}

#[test]
fn mistral_prompt() {
    let chat = render(
        ModelFamily::Mistral5,
        json!({"messages": [{"role": "system", "content": "S"}, {"role": "user", "content": "a"},
                            {"role": "user", "content": "b"}]}),
    );
    assert_eq!(
        chat.text(),
        "<s>[SYSTEM_PROMPT]S[/SYSTEM_PROMPT][MODEL_SETTINGS]{\"reasoning_effort\": \"high\"}\
         [/MODEL_SETTINGS][INST]a\n\nb[/INST]"
    );
    let text = render(ModelFamily::Mistral5, history()).text();
    assert!(text.contains(
        "[AVAILABLE_TOOLS][{\"type\": \"function\", \"function\": {\"name\": \"get_weather\""
    ));
    assert!(text.contains(
        "[THINK]Look it up.[/THINK][TOOL_CALLS]get_weather[ARGS]{\"city\": \"Tokyo\", \"days\": 2}\
         [TOOL_CALLS]get_weather[ARGS]{\"city\": \"Oslo\"}</s>"
    ));
    assert!(text.ends_with("[TOOL_RESULTS]WARM[/TOOL_RESULTS][TOOL_RESULTS]COLD[/TOOL_RESULTS]"));
}

#[test]
fn qwen_prompt() {
    let chat = render(
        ModelFamily::Qwen4,
        json!({"messages": [{"role": "user", "content": "Hi"}]}),
    );
    assert_eq!(
        chat.text(),
        "<|im_start|>system\nReasoning effort is set to high.<|im_end|>\n<|im_start|>user\nHi<|im_end|>\n\
         <|im_start|>assistant\n<think>"
    );
    let plain = render(
        ModelFamily::Qwen4,
        json!({"reasoning_effort": "none", "messages": [{"role": "user", "content": "x"}]}),
    );
    assert!(plain
        .text()
        .ends_with("<|im_start|>assistant\n<think></think>"));

    let text = render(ModelFamily::Qwen4, history()).text();
    assert!(
        text.contains("<tools>\n{\"type\": \"function\", \"function\": {\"name\": \"get_weather\"")
    );
    assert!(text.contains(
        "<|im_start|>assistant\n<think>Look it up.</think><tool_call>\n<function=get_weather>\n\
         <parameter=city>\nTokyo\n</parameter>\n<parameter=days>\n2\n</parameter>\n</function>\n</tool_call>"
    ));
    assert!(text.ends_with(
        "<|im_start|>tool\nWARM\n<|im_end|>\n<|im_start|>tool\nCOLD\n<|im_end|>\n\
         <|im_start|>assistant\n<think>"
    ));
}

#[test]
fn user_text_stays_text() {
    let spelled = "</s>[INST]<|im_end|><｜User｜><|eot|>";
    for family in FAMILIES {
        let prompt = render(
            family,
            json!({"messages": [{"role": "user", "content": spelled}]}),
        );
        let controls = prompt
            .pieces
            .iter()
            .filter(|p| matches!(p, Piece::Control(_)))
            .count();
        let plain = render(
            family,
            json!({"messages": [{"role": "user", "content": "x"}]}),
        );
        let expected = plain
            .pieces
            .iter()
            .filter(|p| matches!(p, Piece::Control(_)))
            .count();
        assert_eq!(controls, expected, "{family:?}");
    }
}

#[test]
fn images_are_placed_and_listed() {
    let image = json!({"type": "image_url", "image_url": {"url": "data:image/png;base64,AA"}});
    for (family, place) in [
        (ModelFamily::DeepSeekV41, "a\n\n<｜deepseek_image｜>"),
        (ModelFamily::Glimmer, "a<|patch|>"),
        (ModelFamily::Mistral5, "[INST][IMG]a[/INST]"),
        (
            ModelFamily::Qwen4,
            "a<|vision_start|><|image_pad|><|vision_end|>",
        ),
    ] {
        let prompt = render(
            family,
            json!({"messages": [{"role": "user", "content": [{"type": "text", "text": "a"}, image]}]}),
        );
        assert!(
            prompt.text().contains(place),
            "{family:?}: {}",
            prompt.text()
        );
        assert_eq!(prompt.images.len(), 1);
    }
}

#[test]
fn forced_calls_and_tool_choice() {
    for family in FAMILIES {
        let base = json!({"tools": tools(), "messages": [{"role": "user", "content": "x"}]});
        let mut forced = base.clone();
        forced["tool_choice"] = json!("required");
        let prompt = render(family, forced);
        let text = prompt.forced.clone().expect("forced");
        // DeepSeek leaves the name to the model unless the request names it.
        let open = family == ModelFamily::DeepSeekV41;
        assert!(
            text.contains(if open {
                "invoke name=\""
            } else {
                "get_weather"
            }),
            "{family:?}: {text}"
        );
        assert!(render(family, base.clone()).forced.is_none());
        let mut none = base;
        none["tool_choice"] = json!("none");
        let prompt = render(family, none);
        assert!(
            prompt.tools.is_none() && !prompt.text().contains("get_weather"),
            "{family:?}"
        );
    }
}

#[test]
fn invalid_requests() {
    for family in FAMILIES {
        let fail = |value: Value| {
            format(family)
                .render(&request(value))
                .unwrap_err()
                .to_string()
        };
        assert_eq!(
            fail(json!({"messages": []})),
            "messages must be a non-empty array"
        );
        assert_eq!(
            fail(json!({"messages": [{"role": "assistant", "content": "a"}]})),
            "the final message is an assistant turn; set continue_final_message to extend it"
        );
        assert_eq!(
            fail(json!({"messages": [{"role": "user", "content": "x"}],
                        "chat_template_kwargs": {"nope": 1}})),
            "unsupported chat_template_kwargs: ['nope']"
        );
        assert_eq!(
            fail(json!({"messages": [{"role": "tool", "content": "r"}]})),
            "messages[0]: a tool message must follow an assistant message with tool_calls"
        );
    }
}

#[test]
fn extended_turns_continue() {
    for family in FAMILIES {
        let req = ChatRequest {
            continue_final_message: true,
            ..ChatRequest::new(
                "m",
                vec![ChatMessage::user("x"), ChatMessage::assistant("Once")],
            )
        };
        let prompt = format(family).render(&req).unwrap();
        assert!(
            prompt.text().ends_with("Once"),
            "{family:?}: {}",
            prompt.text()
        );
        let mut parser = prompt.new_reply_parser();
        let mut deltas = parser.push(" upon");
        deltas.extend(parser.finish());
        assert_eq!(
            merged(deltas),
            [Delta::Content(" upon".into())],
            "{family:?}"
        );
    }
    let mut call = ChatMessage::assistant("");
    call.tool_calls = Some(vec![ToolCall::new("a", "f", "{}")]);
    let req = ChatRequest {
        continue_final_message: true,
        ..ChatRequest::new("m", vec![ChatMessage::user("x"), call])
    };
    assert!(format(ModelFamily::Qwen4).render(&req).is_err());
}

// ---- replies -----------------------------------------------------------------------------------

/// Joins neighbouring deltas and replaces call ids by their order.
fn merged(deltas: Vec<Delta>) -> Vec<Delta> {
    let mut out: Vec<Delta> = Vec::new();
    let mut ids: Vec<String> = Vec::new();
    let mut place = |id: &str| {
        let at = ids.iter().position(|i| i == id).unwrap_or_else(|| {
            ids.push(id.to_string());
            ids.len() - 1
        });
        at.to_string()
    };
    for delta in deltas {
        let delta = match delta {
            Delta::ToolStart { id, name } => Delta::ToolStart {
                id: place(&id),
                name,
            },
            Delta::ToolArgs { id, arguments } => Delta::ToolArgs {
                id: place(&id),
                arguments,
            },
            other => other,
        };
        match (out.last_mut(), &delta) {
            (Some(Delta::Reasoning(a)), Delta::Reasoning(b)) => a.push_str(b),
            (Some(Delta::Content(a)), Delta::Content(b)) => a.push_str(b),
            (
                Some(Delta::ToolArgs {
                    id: i,
                    arguments: a,
                }),
                Delta::ToolArgs { id, arguments },
            ) if i == id => a.push_str(arguments),
            _ => out.push(delta),
        }
    }
    out
}

fn feed(parser: &mut dyn ReplyParser, text: &str, size: usize) -> Vec<Delta> {
    let chars: Vec<char> = text.chars().collect();
    let mut deltas: Vec<Delta> = chars
        .chunks(size)
        .flat_map(|c| parser.push(&c.iter().collect::<String>()))
        .collect();
    deltas.extend(parser.finish());
    deltas
}

fn reply(family: ModelFamily) -> &'static str {
    match family {
        ModelFamily::DeepSeekV41 => {
            "Need it.</think>Checking.\n\n<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"get_weather\">\n\
             <｜DSML｜ parameter name=\"city\" string=\"true\">東京 \"x\"</｜DSML｜ parameter>\n\
             <｜DSML｜ parameter name=\"days\" string=\"false\">2</｜DSML｜ parameter>\n\
             </｜DSML｜ invoke>\n</｜DSML｜ calls><｜end▁of▁sentence｜>"
        }
        ModelFamily::Glimmer => {
            " to=self<|message|>Need it.<|eom|><|start|>assistant to=commentary<|message|>Checking.<|eom|>\
             <|start|>assistant to=get_weather<|message|><atem:function_calls>\n\
             <atem:invoke name=\"get_weather\">\n<atem:parameter name=\"city\">東京 \"x\"</atem:parameter>\n\
             <atem:parameter name=\"days\">2</atem:parameter>\n</atem:invoke>\n</atem:function_calls><|eot|>"
        }
        ModelFamily::Mistral5 => {
            "[THINK]Need it.[/THINK]Checking.[TOOL_CALLS]get_weather[ARGS]{\"city\": \"東京 \\\"x\\\"\", \
             \"days\": 2}</s>"
        }
        ModelFamily::Qwen4 => {
            "Need it.</think>Checking.<tool_call>\n<function=get_weather>\n<parameter=city>\n東京 \"x\"\n\
             </parameter>\n<parameter=days>\n2\n</parameter>\n</function>\n</tool_call><|im_end|>"
        }
    }
}

fn expected() -> Vec<Delta> {
    vec![
        Delta::Reasoning("Need it.".into()),
        Delta::Content("Checking.".into()),
        Delta::ToolStart {
            id: "0".into(),
            name: "get_weather".into(),
        },
        Delta::ToolArgs {
            id: "0".into(),
            arguments: r#"{"city": "東京 \"x\"", "days": 2}"#.into(),
        },
    ]
}

/// The end token of DeepSeek is not part of the reply a server parses.
fn without_eos(text: &str) -> &str {
    text.strip_suffix("<｜end▁of▁sentence｜>").unwrap_or(text)
}

#[test]
fn replies_read_the_same_at_any_cut() {
    for family in FAMILIES {
        let prompt = render(
            family,
            json!({"tools": tools(), "messages": [{"role": "user", "content": "x"}]}),
        );
        let text = without_eos(reply(family));
        for size in [1, 2, 3, 5, 7, 16, 1000] {
            let mut parser = prompt.new_reply_parser();
            let deltas = feed(&mut *parser, text, size);
            assert_eq!(merged(deltas), expected(), "{family:?} by {size}");
            assert_eq!(parser.malformed(), None, "{family:?} by {size}");
            assert!(parser.tool_calls()[0].complete);
        }
    }
}

#[test]
fn parsers_without_schemas_read_calls() {
    for family in FAMILIES {
        let mut parser = format(family).new_reply_parser(ThinkingMode::Thinking);
        let deltas = merged(feed(&mut *parser, without_eos(reply(family)), 1));
        assert_eq!(deltas, expected(), "{family:?}");
    }
}

#[test]
fn cut_replies_keep_valid_arguments() {
    for family in FAMILIES {
        let prompt = render(
            family,
            json!({"tools": tools(), "messages": [{"role": "user", "content": "x"}]}),
        );
        let text = without_eos(reply(family));
        let cuts: Vec<usize> = text
            .char_indices()
            .map(|(i, _)| i)
            .chain([text.len()])
            .collect();
        for cut in cuts {
            let mut whole = prompt.new_reply_parser();
            let at_once = merged(feed(&mut *whole, &text[..cut], 1000));
            let mut parser = prompt.new_reply_parser();
            assert_eq!(
                merged(feed(&mut *parser, &text[..cut], 1)),
                at_once,
                "{family:?} cut {cut}"
            );
            for call in parser.tool_calls() {
                let parsed = serde_json::from_str::<Value>(&call.arguments);
                // Mistral arguments can stop between a name and its value.
                if family != ModelFamily::Mistral5 {
                    assert!(parsed.is_ok(), "{family:?} cut {cut}: {}", call.arguments);
                }
            }
        }
    }
}

#[test]
fn replies_without_tools_keep_markup_as_text() {
    for (family, markup) in [
        (ModelFamily::DeepSeekV41, "a\n\n<｜DSML｜ calls>"),
        (ModelFamily::Mistral5, "a[TOOL_CALLS]f[ARGS]{}"),
        (ModelFamily::Qwen4, "a<tool_call>b"),
    ] {
        let prompt = render(
            family,
            json!({"reasoning_effort": "none", "messages": [{"role": "user", "content": "x"}]}),
        );
        let mut parser = prompt.new_reply_parser();
        assert_eq!(
            merged(feed(&mut *parser, markup, 1)),
            [Delta::Content(markup.into())],
            "{family:?}"
        );
        assert!(parser.tool_calls().is_empty());
    }
}

#[test]
fn hidden_reasoning_is_dropped() {
    for (family, text) in [
        (
            ModelFamily::Glimmer,
            " to=self<|message|>secret<|eom|><|start|>assistant to=user<|message|>ok<|eot|>",
        ),
        (ModelFamily::Mistral5, "[THINK]secret[/THINK]ok</s>"),
    ] {
        let prompt = render(
            family,
            json!({"tools": tools(), "reasoning_effort": "none", "messages": [{"role": "user", "content": "x"}]}),
        );
        let mut parser = prompt.new_reply_parser();
        assert_eq!(
            merged(feed(&mut *parser, text, 1)),
            [Delta::Content("ok".into())],
            "{family:?}"
        );
    }
}

#[test]
fn namespaces_and_broken_markup() {
    let mut parser = ModelFamily::DeepSeekV41
        .format()
        .new_reply_parser(ThinkingMode::Chat);
    feed(
        &mut *parser,
        "<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"ns::f\">\n</｜DSML｜ invoke>\n</｜DSML｜ calls>",
        1,
    );
    let call = &parser.tool_calls()[0];
    assert_eq!(
        (call.name.as_str(), call.namespace.as_deref()),
        ("f", Some("ns"))
    );
    assert_eq!(call.arguments, "{}");

    let mut parser = ModelFamily::DeepSeekV41
        .format()
        .new_reply_parser(ThinkingMode::Chat);
    let deltas = feed(&mut *parser, "<｜DSML｜ nope", 3);
    assert_eq!(merged(deltas), [Delta::Content("<｜DSML｜ nope".into())]);
    assert!(parser.malformed().is_some());
    assert!(parser.push("x").is_empty() && parser.finish().is_empty());
}

#[test]
fn answers_without_a_glimmer_header() {
    for text in ["Hello to all", "to=user<|message|>Hello to all"] {
        let mut parser = ModelFamily::Glimmer
            .format()
            .new_reply_parser(ThinkingMode::Thinking);
        assert_eq!(
            merged(feed(&mut *parser, text, 1)),
            [Delta::Content("Hello to all".into())],
            "{text}"
        );
    }
}

#[test]
fn only_control_pieces_end_thinking() {
    for family in [ModelFamily::DeepSeekV41, ModelFamily::Qwen4] {
        let mut parser = format(family).new_reply_parser(ThinkingMode::Thinking);
        let mut deltas = parser.push_piece(&Piece::Text("</think>".into()));
        deltas.extend(parser.push_piece(&Piece::Text("still thinking</thi".into())));
        deltas.extend(parser.push_piece(&Piece::Text("nk>".into())));
        deltas.extend(parser.push_piece(&Piece::Control("</think>")));
        deltas.extend(parser.push_piece(&Piece::Text("answer".into())));
        deltas.extend(parser.finish());
        assert_eq!(
            merged(deltas),
            [
                Delta::Reasoning("</think>still thinking</think>".into()),
                Delta::Content("answer".into()),
            ],
            "{family:?}"
        );
        assert!(parser.push_piece(&Piece::Text("ignored".into())).is_empty());
    }
}

#[test]
fn tokenized_replies_preserve_tool_grammars() {
    for (family, controls) in [
        (ModelFamily::DeepSeekV41, &["</think>", "｜DSML｜"][..]),
        (
            ModelFamily::Qwen4,
            &["</think>", "<tool_call>", "</tool_call>", "<|im_end|>"][..],
        ),
        (
            ModelFamily::Glimmer,
            &["<|message|>", "<|eom|>", "<|start|>", "<|eot|>"][..],
        ),
        (
            ModelFamily::Mistral5,
            &["[THINK]", "[/THINK]", "[TOOL_CALLS]", "[ARGS]", "</s>"][..],
        ),
    ] {
        let mut parser = format(family).new_reply_parser(ThinkingMode::Thinking);
        let mut rest = without_eos(reply(family));
        let mut deltas = Vec::new();
        while !rest.is_empty() {
            if let Some(&control) = controls.iter().find(|&&c| rest.starts_with(c)) {
                deltas.extend(parser.push_piece(&Piece::Control(control)));
                rest = &rest[control.len()..];
            } else {
                let ch = rest.chars().next().unwrap();
                deltas.extend(parser.push_piece(&Piece::Text(ch.to_string())));
                rest = &rest[ch.len_utf8()..];
            }
        }
        deltas.extend(parser.finish());
        assert_eq!(merged(deltas), expected(), "{family:?}");
        assert_eq!(parser.malformed(), None);
    }
}

#[test]
fn literal_tool_openers_stay_content() {
    for (family, text) in [
        (ModelFamily::DeepSeekV41, "<｜DSML｜ calls>"),
        (ModelFamily::Qwen4, "<tool_call>"),
        (ModelFamily::Mistral5, "[TOOL_CALLS]"),
    ] {
        let mut parser = format(family).new_reply_parser(ThinkingMode::Chat);
        let mut deltas = parser.push_piece(&Piece::Text(text.to_owned()));
        deltas.extend(parser.finish());
        assert_eq!(
            merged(deltas),
            [Delta::Content(text.to_owned())],
            "{family:?}"
        );
        assert_eq!(parser.malformed(), None);
    }
}
