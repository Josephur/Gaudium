//! Unit tests for chat template rendering, reasoning switches, and tool-choice policies.

use super::*;

const TEMPLATE: &str = TEST_TEMPLATE;

pub(super) fn block_prompt(t: &ChatTemplate, extra: &str) -> Result<ChatPrompt, String> {
    let body = format!("{{\"messages\":[{{\"role\":\"user\",\"content\":\"w?\"}}]{extra}}}");
    render_chat(t, &parse_json(&body).unwrap())
}

#[test]
fn reasoning_off_is_the_request_s_word_or_the_template_s_default() {
    let of = |source: &str, extra: &str| {
        let t = ChatTemplate::from_parts(source, None).unwrap().0;
        block_prompt(&t, extra).unwrap().reasoning_off
    };
    const ON: &str = ",\"chat_template_kwargs\":{\"enable_thinking\":true}";
    const OFF: &str = ",\"chat_template_kwargs\":{\"enable_thinking\":false}";
    const NONE: &str = ",\"reasoning_effort\":\"none\"";
    // off unless asked for, and no empty block in the prompt says so
    let default_off = "{%- if enable_thinking %}<|think|>{%- endif %}{{ messages[0].content }}";
    // on unless switched off
    let default_on = "{%- if enable_thinking is defined and enable_thinking is false %}/no{%- endif %}{{ messages[0].content }}";
    for (source, extra, off) in [
        (default_off, "", true),
        (default_off, ON, false),
        (default_off, OFF, true),
        (default_off, NONE, true),
        (default_on, "", false),
        (default_on, ON, false),
        (default_on, OFF, true),
        ("{{ messages[0].content }}", "", false),
        ("{{ messages[0].content }}", OFF, true),
    ] {
        assert_eq!(of(source, extra), off, "{source} {extra}");
    }
}

#[test]
fn the_least_reasoning_is_off_where_a_template_can_and_its_lowest_level_where_not() {
    // reads the flag: reasoning can be switched off
    let flagged = ChatTemplate::from_parts(EFFORT_TEMPLATE, None).unwrap().0;
    assert_eq!(flagged.least_effort(), "none");
    assert!(flagged.can_answer_directly());
    // levels only: no flag, no off level, and an unknown level raises
    const LEVELS_ONLY: &str = r#"{%- set level = reasoning_effort | default('xhigh', true) %}
{%- set strength = {'low': 8, 'medium': 32, 'high': 256, 'xhigh': 512} %}
{%- if level not in strength %}
{{- raise_exception('No effort ' ~ level ~ ' here.') }}
{%- endif %}
{{- '<|start|>system\nReasoning strength: ' ~ strength[level] ~ '.\n' }}
{%- for m in messages %}
{{- '<|start|>' ~ m.role ~ '\n' ~ m.content ~ '\n' }}
{%- endfor %}
{%- if add_generation_prompt %}{{- '<|start|>assistant' }}{%- endif %}"#;
    let levels = ChatTemplate::from_parts(LEVELS_ONLY, None).unwrap().0;
    assert_eq!(levels.effort.advertised(), ["low", "medium", "high", "xhigh"]);
    assert_eq!(levels.effort_form, EffortForm::default());
    assert_eq!(levels.least_effort(), "low");
    assert!(!levels.can_answer_directly());
    // no effort setting at all: only the flag is left to ask with
    let plain = ChatTemplate::from_parts("{%- for m in messages %}{{- m.content }}{%- endfor %}", None).unwrap().0;
    assert_eq!(plain.least_effort(), "none");
    assert!(!plain.can_answer_directly());
    // the flag alone, in a template without an effort setting; and one that refuses to go without reasoning
    let flag = "{%- for m in messages %}{{- m.content }}{%- endfor %}{%- if enable_thinking is defined and not enable_thinking %}WHAT{%- endif %}";
    for (act, can) in [("no thoughts", true), ("{{- raise_exception('It always thinks.') }}", false)] {
        let t = ChatTemplate::from_parts(&flag.replace("WHAT", act), None).unwrap().0;
        assert_eq!(t.can_answer_directly(), can, "{act}");
    }
}

/// A template with effort levels only, whose replies name their recipient: reasoning asked
/// off is the lowest level, and a plain answer is opened for the model.
#[test]
fn reasoning_off_reaches_a_template_that_has_no_switch_for_it() {
    const RECIPIENTS: &str = r#"{%- set level = reasoning_effort | default('xhigh', true) -%}
{%- if level not in ['low', 'high', 'xhigh'] -%}{{ raise_exception('No effort ' ~ level) }}{%- endif -%}
<|start|>system<|message|>{{ level }}{% if tools %} <atem:function_calls>{% endif %}<|eot|>
{%- for m in messages %}<|start|>{{ m.role }}<|message|>{{ m.content }}<|eot|>{% endfor -%}
{%- if add_generation_prompt %}<|start|>assistant{% endif %}"#;
    const OPEN: &str = "<|start|>assistant to=user<|message|>";
    let t = ChatTemplate::from_parts(RECIPIENTS, None).unwrap().0;
    assert_eq!(t.format.style, CallStyle::MuseGlimmer);
    assert_eq!(t.effort_form, EffortForm::default());
    let of = |extra: &str| block_prompt(&t, extra).unwrap();
    const FLAG: &str = ",\"chat_template_kwargs\":{\"enable_thinking\":false}";
    for off in [FLAG, ",\"reasoning_effort\":\"none\""] {
        let p = of(off);
        assert!(p.text.contains("<|message|>low<|eot|>") && p.text.ends_with(OPEN), "{}", p.text);
        assert_eq!(p.forced_prefix, " to=user<|message|>");
        assert!(!p.reasoning_open);
        // the parser reads the opening first, so the reply is content from its first byte
        let mut parser = crate::server::outparse::OutputParser::new(false, true, None, Vec::new(), t.format.clone());
        assert!(parser.feed(&p.forced_prefix).is_empty());
        assert_eq!(parser.feed("391").content, "391");
        // a call or a held JSON answer may follow: the lowest level only
        for extra in [format!("{off},{TOOLS}"), format!("{off},\"response_format\":{{\"type\":\"json_object\"}}")] {
            let p = of(&extra);
            assert!(p.text.contains("<|message|>low") && p.text.ends_with("<|start|>assistant"), "{}", p.text);
            assert!(p.forced_prefix.is_empty());
        }
    }
    // a level the request names wins, and reasoning left alone keeps the template's default
    let named = of(",\"chat_template_kwargs\":{\"enable_thinking\":false,\"reasoning_effort\":\"high\"}");
    assert!(named.text.contains("<|message|>high"));
    let plain = of("");
    assert!(plain.text.contains("<|message|>xhigh") && plain.forced_prefix.is_empty());
}

#[test]
fn block_templates_take_efforts_names_numbers_and_reasoning_off() {
    let t = ChatTemplate::from_parts(BLOCK_TEMPLATE, None).unwrap().0;
    assert_eq!(t.format.style, CallStyle::Blocks);
    assert_eq!(
        t.effort.advertised(),
        ["minimal", "low", "medium", "high", "xhigh", "max"]
    );
    assert_eq!(
        t.effort_form,
        EffortForm {
            off_level: true,
            numbers: true,
            reads_flag: false
        }
    );
    let effort = |extra: &str| {
        let p = block_prompt(&t, extra).unwrap();
        assert!(!p.reasoning_open);
        let at = p.text.find("Effort: ").unwrap() + 8;
        let level = p.text[at..p.text[at..].find('<').unwrap() + at].to_string();
        // reasoning off opens the text block: at its off level the model may still reason
        let open = if level.trim_matches(['0', '.']).is_empty() { "<|message_model|><|content_text|>" } else { "" };
        assert_eq!(p.forced_prefix, open, "{extra}");
        assert!(p.text.ends_with(if open.is_empty() { "<|end_message|>" } else { open }), "{}", p.text);
        level
    };
    assert_eq!(effort(""), "0.9");
    assert_eq!(effort(",\"reasoning_effort\":\"low\""), "0.2");
    assert_eq!(effort(",\"reasoning_effort\":\"max\""), "0.99");
    assert_eq!(effort(",\"reasoning_effort\":0.5"), "0.5");
    // reasoning off: the effort's own word, the flag (the Web UI), a zero effort
    assert_eq!(effort(",\"reasoning_effort\":\"none\""), "0.0");
    assert_eq!(
        effort(",\"reasoning_effort\":\"none\",\"chat_template_kwargs\":{\"enable_thinking\":true}"),
        "0.0"
    );
    assert_eq!(
        effort(",\"chat_template_kwargs\":{\"enable_thinking\":false}"),
        "0.0"
    );
    assert_eq!(effort(",\"reasoning_effort\":0"), "0.0");
    // the opening is read before the reply, so the reply is content from its first byte;
    // where a call or held JSON may follow, the off level alone
    let off = ",\"chat_template_kwargs\":{\"enable_thinking\":false}";
    let p = block_prompt(&t, off).unwrap();
    let mut parser = crate::server::outparse::OutputParser::new(false, true, None, Vec::new(), t.format.clone());
    assert!(parser.feed(&p.forced_prefix).is_empty());
    assert_eq!(parser.feed("391").content, "391");
    for extra in [format!("{off},{TOOLS}"), format!("{off},\"response_format\":{{\"type\":\"json_object\"}}")] {
        assert!(block_prompt(&t, &extra).unwrap().forced_prefix.is_empty());
    }
    // an effort the request names wins over the off level
    assert_eq!(
        effort(",\"chat_template_kwargs\":{\"enable_thinking\":false,\"reasoning_effort\":\"low\"}"),
        "0.2"
    );
    assert_eq!(
        block_prompt(&t, ",\"reasoning_effort\":\"turbo\"").unwrap_err(),
        "reasoning_effort 'turbo' is not a level of this model (its levels: none, minimal, low, medium, high, xhigh, max)"
    );
    // the template's own refusal is the request's error
    assert_eq!(
        block_prompt(&t, ",\"reasoning_effort\":1.5").unwrap_err(),
        "chat template: Unknown effort: 1.5"
    );
    // a template that takes no numbers refuses one (it would be ignored otherwise)
    let named = ChatTemplate::from_parts(EFFORT_TEMPLATE, None).unwrap().0;
    assert_eq!(
        named.effort_form,
        EffortForm {
            reads_flag: true,
            ..EffortForm::default()
        }
    );
    assert!(block_prompt(&named, ",\"reasoning_effort\":0.5")
        .unwrap_err()
        .starts_with(
            "reasoning_effort must be a level name for this model (its levels: none, low"
        ));
    // the flag reaches a template that reads it, without the off level
    let p = block_prompt(
        &named,
        ",\"chat_template_kwargs\":{\"enable_thinking\":false}",
    )
    .unwrap();
    assert!(p.text.starts_with("<|im_start|>user") && !p.reasoning_open);
}

#[test]
fn block_templates_keep_text_parts_and_force_named_calls() {
    let t = ChatTemplate::from_parts(BLOCK_TEMPLATE, None).unwrap().0;
    let body = parse_json(&format!(
        r#"{{"messages":[{{"role":"user","content":[{{"type":"text","text":"a"}},{{"type":"text","text":"b"}}]}},
            {{"role":"assistant","content":null,"tool_calls":[{{"id":"c1","type":"function","function":{{"name":"get_weather","arguments":"{{\"days\":2,\"city\":\"Oslo\"}}"}}}}]}},
            {{"role":"tool","tool_call_id":"c1","content":"sunny"}}],{TOOLS}}}"#
    ))
    .unwrap();
    let p = render_chat(&t, &body).unwrap();
    assert!(p.text.contains(
        "<|message_user|><|content_text|>a<|end_message|><|message_user|><|content_text|>b<|end_message|>\
         <|message_model|>get_weather<|content_invoke_tool_json|>{\"name\":\"get_weather\",\"args\":{\"city\":\"Oslo\",\"days\":2}}<|end_message|><|content_model_end_sampling|>\
         <|message_tool|><|content_text|>sunny<|end_message|>"
    ), "{}", p.text);
    // a named call opens the reply; reasoning is off through the off level
    let p = block_prompt(
        &t,
        &format!(",{TOOLS},\"tool_choice\":{{\"type\":\"function\",\"function\":{{\"name\":\"get_weather\"}}}}"),
    )
    .unwrap();
    assert_eq!(
        p.forced_prefix,
        "<|message_model|>get_weather<|content_invoke_tool_json|>{\"name\":\"get_weather\",\"args\":"
    );
    assert!(p.text.ends_with(&p.forced_prefix) && p.text.contains("Effort: 0.0"));
    assert!(p.ignored.is_empty());
    // a call to any tool cannot be opened in this form: noted, not forced
    let p = block_prompt(&t, &format!(",{TOOLS},\"tool_choice\":\"required\"")).unwrap();
    assert!(p.forced_prefix.is_empty() && p.ignored.len() == 1);
    assert!(p.ignored[0].contains("name the function"));
}

/// Set `GAUDIUM_INKLING2_DIR` to an Inkling 2 model directory.
#[test]
#[ignore = "needs GAUDIUM_INKLING2_DIR with the model's chat template and tokenizer configuration"]
fn inkling2_requests_render_through_the_model_template() {
    let dir = std::env::var("GAUDIUM_INKLING2_DIR").expect("GAUDIUM_INKLING2_DIR");
    let (t, note) = ChatTemplate::load(Path::new(&dir)).unwrap().unwrap();
    assert!(note.is_none() && t.supports_tools);
    assert_eq!(t.format.style, CallStyle::Blocks);
    assert_eq!(t.token("eos_token"), "<|content_model_end_sampling|>");
    assert_eq!(
        t.effort.advertised(),
        ["minimal", "low", "medium", "high", "xhigh", "max"]
    );
    assert_eq!(
        t.effort_form,
        EffortForm {
            off_level: true,
            numbers: true,
            reads_flag: false
        }
    );
    let level = |extra: &str| -> Result<String, String> {
        let p = block_prompt(&t, extra)?;
        let at = p.text.find("Thinking effort level: ").unwrap() + 23;
        Ok(p.text[at..p.text[at..].find('<').unwrap() + at].to_string())
    };
    for (extra, want) in [
        ("", "0.9"),
        (",\"reasoning_effort\":\"none\"", "0"),
        (",\"chat_template_kwargs\":{\"enable_thinking\":false}", "0"),
        (",\"reasoning_effort\":\"minimal\"", "0.1"),
        (",\"reasoning_effort\":\"medium\"", "0.7"),
        (",\"reasoning_effort\":\"xhigh\"", "0.99"),
        (",\"reasoning_effort\":0.5", "0.5"),
        (",\"reasoning_effort\":0", "0"),
    ] {
        assert_eq!(level(extra).unwrap(), want, "{extra}");
    }
    assert_eq!(
        level(",\"reasoning_effort\":1").unwrap_err(),
        "chat template: reasoning_effort must be in [0.0, 0.99]"
    );
    // the prompt ends after the last message: the model opens its own block
    let p = block_prompt(&t, "").unwrap();
    assert!(p
        .text
        .ends_with("<|message_user|><|content_text|>w?<|end_message|>"));
    // a client's tool calls (JSON text arguments) and results, the result named by its call
    let body = parse_json(&format!(
        r#"{{"messages":[{{"role":"user","content":"w?"}},
            {{"role":"assistant","content":"","reasoning_content":"r","tool_calls":[{{"id":"c1","type":"function","function":{{"name":"get_weather","arguments":"{{\"days\":2,\"city\":\"Oslo\"}}"}}}}]}},
            {{"role":"tool","tool_call_id":"c1","content":"sunny"}},
            {{"role":"user","content":[{{"type":"text","text":"and this?"}},{{"type":"image_url","image_url":{{"url":"data:x"}}}}]}}],{TOOLS}}}"#
    ))
    .unwrap();
    let p = render_chat(&t, &body).unwrap();
    assert!(p.text.contains(
        "<|message_model|><|content_thinking|>r<|end_message|>\
         <|message_model|>get_weather<|content_invoke_tool_json|>{\"name\":\"get_weather\",\"args\":{\"city\":\"Oslo\",\"days\":2}}<|end_message|><|content_model_end_sampling|>\
         <|message_tool|>get_weather<|content_text|>sunny<|end_message|>\
         <|message_user|><|content_text|>and this?<|end_message|><|message_user|><|content_image|><|unused_200054|><|end_message|>"
    ), "{}", p.text);
    assert_eq!(p.media.len(), 1);
    // the template's refusals are the request's error
    let err = render_chat(
        &t,
        &parse_json(r#"{"messages":[{"role":"user","content":[{"type":"input_audio","input_audio":{}}]}]}"#).unwrap(),
    )
    .unwrap_err();
    assert!(err.contains("audio"), "{err}");
    let err = render_chat(
        &t,
        &parse_json(r#"{"messages":[{"role":"user","content":"x"},{"role":"assistant","content":[{"type":"image_url","image_url":{"url":"data:x"}}]}]}"#).unwrap(),
    )
    .unwrap_err();
    assert_eq!(
        err,
        "chat template: Image content is only supported for user and tool messages"
    );
}

const TOOLS: &str = r#""tools":[{"type":"function","function":{"name":"get_weather","parameters":{"type":"object","properties":{"city":{"type":"string"}}}}}]"#;

pub(super) fn template() -> ChatTemplate {
    ChatTemplate::from_parts(TEMPLATE, None).unwrap().0
}

pub(super) fn render(extra: &str) -> Result<ChatPrompt, String> {
    let body = format!("{{\"messages\":[{{\"role\":\"user\",\"content\":\"w?\"}}]{extra}}}");
    render_chat(&template(), &parse_json(&body).unwrap())
}

#[test]
fn messages_tools_and_history_render_through_the_template() {
    let t = template();
    assert!(t.supports_tools);
    assert_eq!(
        (t.token("eos_token"), t.token("bos_token")),
        ("<|im_end|>", "")
    );
    let body = parse_json(&format!(
        r#"{{"messages":[
            {{"role":"developer","content":"Be brief."}},
            {{"role":"user","content":[{{"type":"text","text":"Weather "}},{{"type":"text","text":"in Oslo?"}}]}},
            {{"role":"assistant","content":null,"tool_calls":[{{"id":"c1","type":"function","function":{{"name":"get_weather","arguments":"{{\"city\":\"Oslo\",\"n\":2}}"}}}}]}},
            {{"role":"tool","tool_call_id":"c1","content":"sunny"}}],{TOOLS}}}"#
    ))
    .unwrap();
    let p = render_chat(&t, &body).unwrap();
    assert_eq!(
        p.text,
        "<|im_start|>system\n# Tools\n<tools>\n{\"type\": \"function\", \"function\": {\"name\": \"get_weather\", \"parameters\": {\"type\": \"object\", \"properties\": {\"city\": {\"type\": \"string\"}}}}}\n</tools><|im_end|>\n\
         <|im_start|>system\nBe brief.<|im_end|>\n<|im_start|>user\nWeather in Oslo?<|im_end|>\n\
         <|im_start|>assistant\n<tool_call>\n<function=get_weather>\n<parameter=city>\nOslo\n</parameter>\n<parameter=n>\n2\n</parameter>\n</function>\n</tool_call><|im_end|>\n\
         <|im_start|>user\n<tool_response>\nsunny\n</tool_response><|im_end|>\n<|im_start|>assistant\n<think>\n"
    );
    assert!(
        p.reasoning_open && p.tools.is_some() && p.forced_prefix.is_empty() && !p.single_call
    );
}

#[test]
fn tool_choice_follows_the_verified_policy() {
    // none hides the tools from the prompt and from the parser
    let p = render(&format!(",{TOOLS},\"tool_choice\":\"none\"")).unwrap();
    assert!(p.tools.is_none() && !p.text.contains("<tools>"));
    // a named call: reasoning off, the call's opening ends the prompt
    let p = render(&format!(
        ",{TOOLS},\"tool_choice\":{{\"type\":\"function\",\"function\":{{\"name\":\"get_weather\"}}}},\"parallel_tool_calls\":false"
    ))
    .unwrap();
    assert_eq!(p.forced_prefix, "<tool_call>\n<function=get_weather>\n");
    assert!(p
        .text
        .ends_with("<think>\n\n</think>\n\n<tool_call>\n<function=get_weather>\n"));
    assert!(!p.reasoning_open && p.single_call && p.ignored.is_empty());
    // required: the same, without a name; asking for reasoning as well is noted
    let p = render(&format!(
        ",{TOOLS},\"tool_choice\":\"required\",\"chat_template_kwargs\":{{\"enable_thinking\":true}}"
    ))
    .unwrap();
    assert!(p.text.ends_with("</think>\n\n<tool_call>\n"));
    assert_eq!(p.ignored.len(), 1);
    // refused requests
    assert!(render(",\"tool_choice\":\"required\"")
        .unwrap_err()
        .contains("non-empty 'tools'"));
    assert!(render(&format!(",{TOOLS},\"tool_choice\":\"sometimes\"")).is_err());
    assert!(render(&format!(
        ",{TOOLS},\"tool_choice\":{{\"type\":\"function\",\"function\":{{\"name\":\"nope\"}}}}"
    ))
    .unwrap_err()
    .contains("not in 'tools'"));
    // tools the parser knows but the prompt does not show
    let p = render(&format!(",{TOOLS},\"gaudium_hidden_tools\":[{{\"type\":\"function\",\"function\":{{\"name\":\"later\"}}}}]")).unwrap();
    assert_eq!(p.tools.unwrap().as_array().unwrap().len(), 2);
    assert!(!p.text.contains("later"));
}

