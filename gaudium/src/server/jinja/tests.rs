//! Tests of the template interpreter against Jinja2's results.

use super::*;
use crate::json::parse_json;

#[test]
fn features_render_like_jinja2() {
    let fixture =
        parse_json(include_str!("../../../tests/data/chat/jinja_features.json")).unwrap();
    let source = fixture.get("template").and_then(JsonValue::as_str).unwrap();
    let cases = fixture.get("cases").unwrap();
    assert!(cases.as_array().unwrap().len() >= 10);
    let bad = fixture_mismatches(source, cases);
    assert!(bad.is_empty(), "{}", bad.join("\n"));
}

fn render(src: &str, ctx: &str) -> String {
    try_render(src, ctx).unwrap_or_else(|e| panic!("{src}: {e}"))
}

fn try_render(src: &str, ctx: &str) -> Result<String, Error> {
    let ctx = parse_json(ctx).expect("context JSON");
    let vars = ctx
        .as_object()
        .unwrap()
        .iter()
        .map(|(k, v)| (k.clone(), Value::from_json(v)))
        .collect();
    Template::parse(src)?.render(vars)
}

#[test]
fn whitespace_control_follows_trim_and_lstrip_blocks() {
    // the newline after a block tag goes, and so does indentation before one
    let t = "a\n  {% if x %}\n    yes\n  {% endif %}\nb";
    assert_eq!(render(t, r#"{"x": true}"#), "a\n    yes\nb");
    assert_eq!(render(t, r#"{"x": false}"#), "a\nb");
    // an output tag keeps both; `-` strips everything on its side
    assert_eq!(render("a\n  {{ x }}\nb", r#"{"x": 1}"#), "a\n  1\nb");
    assert_eq!(render("a \n {{- x -}} \n b", r#"{"x": 1}"#), "a1b");
    // whitespace between two tags on one line is not at a line start
    assert_eq!(render("{% if x %}  {% endif %}|", r#"{"x": true}"#), "  |");
    assert_eq!(render("a {# note #}\nb{#- c -#}  d", "{}"), "a bd");
}

#[test]
fn values_print_and_compare_as_python_does() {
    let ctx = r#"{"f": 1.0, "g": 1e-05, "h": 2.5e16, "n": null, "t": true,
                  "l": [1, "a'b", null, {"k": false}], "s": "héllo"}"#;
    assert_eq!(
        render(
            "{{ f }} {{ g }} {{ h }} {{ n }} {{ t }} {{ l }} {{ missing }}|",
            ctx
        ),
        "1.0 1e-05 2.5e+16 None True [1, \"a'b\", None, {'k': False}] |"
    );
    assert_eq!(
        render("{{ s[1] }}{{ s[-1] }}{{ s[1:3] }}{{ s[::-1] }}", ctx),
        "éoélolléh"
    );
    assert_eq!(
        render("{{ 1 == 1.0 }} {{ 'a' in 'cat' }} {{ 2 in l }} {{ 'k' in l[3] }} {{ 7 // 2 }} {{ -7 % 3 }} {{ 1 / 2 }}", ctx),
        "True True False True 3 2 0.5"
    );
    assert_eq!(
        render("{{ 'a' ~ 1 ~ none }} {{ 'x' + 'y' }} {{ [1] + [2] }}", ctx),
        "a1None xy [1, 2]"
    );
    assert_eq!(
        render(
            "{{ (n or 'd') }} {{ t and 'yes' }} {{ 'a' if n else 'b' }}{{ 'c' if n }}",
            ctx
        ),
        "d yes b"
    );
}

#[test]
fn tojson_writes_python_json() {
    let ctx = r#"{"tool": {"name": "f", "n": 1.0, "s": "a\"b\nü\u0001", "l": [1, [], {}], "d": {"x": null, "y": true}}}"#;
    assert_eq!(
        render("{{ tool | tojson }}", ctx),
        "{\"name\": \"f\", \"n\": 1.0, \"s\": \"a\\\"b\\nü\\u0001\", \"l\": [1, [], {}], \"d\": {\"x\": null, \"y\": true}}"
    );
    assert_eq!(
        render("{{ tool.d | tojson(indent=2) }}", ctx),
        "{\n  \"x\": null,\n  \"y\": true\n}"
    );
    assert!(try_render("{{ nope | tojson }}", "{}").is_err());
}

#[test]
fn loops_scopes_namespaces_and_macros() {
    let ctx = r#"{"items": [{"r": "a"}, {"r": "b"}, {"r": "c"}]}"#;
    // a plain set inside a loop does not leave it; a namespace attribute does
    let t = "{%- set last = 'none' %}{%- set ns = namespace(n=0, seen='') %}\
             {%- for it in items %}{%- set last = it.r %}{%- set ns.n = ns.n + 1 %}\
             {%- set ns.seen = ns.seen ~ loop.index0 ~ it.r ~ (loop.previtem.r if loop.previtem else '-') ~ (loop.nextitem.r if not loop.last else '-') %}\
             {%- endfor %}{{ last }} {{ ns.n }} {{ ns.seen }}";
    assert_eq!(render(t, ctx), "none 3 0a-b1bac2cb-");
    assert_eq!(
        render("{% for it in items[::-1] if it.r != 'b' %}{{ it.r }}{{ loop.length }}{% else %}empty{% endfor %}", ctx),
        "c2a2"
    );
    assert_eq!(
        render("{% for it in [] %}x{% else %}empty{% endfor %}", ctx),
        "empty"
    );
    assert_eq!(
        render("{% for i in range(5) %}{% if i == 1 %}{% continue %}{% endif %}{% if i == 3 %}{% break %}{% endif %}{{ i }}{% endfor %}", ctx),
        "02"
    );
    // macros: defaults, keyword arguments, recursion, a later macro, top-level names
    let t = "{%- set sep = '/' %}\
             {%- macro show(v, wrap=true) %}{%- if v is mapping %}{{ '{' }}{% for k, x in v | dictsort %}{{ k }}:{{ show(x, wrap=false) }}{{ sep if not loop.last }}{% endfor %}{{ '}' }}\
             {%- elif v is string %}{{ quote(v) if wrap else v }}{%- else %}{{ v }}{%- endif %}{%- endmacro %}\
             {%- macro quote(s) %}'{{ s }}'{% endmacro %}\
             {{- show({'b': 1, 'A': {'z': 'q'}}) }} {{ show('w') }} {{ show('w', wrap=false) | upper }}";
    assert_eq!(render(t, "{}"), "{A:{z:q}/b:1} 'w' W");
    assert_eq!(
        render(
            "{% set body %}  x {{ 1 + 1 }} {% endset %}[{{ body | trim }}]",
            "{}"
        ),
        "[x 2]"
    );
}

#[test]
fn filters_tests_and_methods() {
    let ctx = r#"{"m": {"role": "user", "content": " hi \n"}, "l": [{"a": 1, "b": "x"}, {"a": 2}], "u": ["b", "a", "b"]}"#;
    assert_eq!(
        render("{{ m.content | trim | length }} {{ m.missing | default('d') }} {{ '' | default('e', true) }} {{ l | map(attribute='a') | list }} {{ u | unique | join(',') }} {{ u | map('upper') | join }}", ctx),
        "2 d e [1, 2] b,a BAB"
    );
    assert_eq!(
        render("{{ l | selectattr('b', 'defined') | list | length }} {{ l | rejectattr('a', 'eq', 1) | map(attribute='a') | first }} {{ m | items | list | length }} {{ m.get('x') is none }} {{ m.get('x', 3) }}", ctx),
        "1 2 2 True 3"
    );
    assert_eq!(
        render("{{ m.content.strip().startswith('h') }} {{ 'a</t>b'.split('</t>')[-1] }} {{ 'xxaxx'.strip('x') }} {{ '\\nq'.lstrip('\\n') }} {{ 'a,b'.split(',') | last }}", ctx),
        "True b a q b"
    );
    assert_eq!(
        render("{{ m is mapping }} {{ m.content is string }} {{ l is iterable and l is not mapping }} {{ x is undefined }} {{ m.role is defined }} {{ 3 is number }} {{ true is boolean }} {{ l is sequence }}", ctx),
        "True True True True True True True True"
    );
    // a filter binds tighter than a comparison or an addition
    assert_eq!(
        render("{{ m.role | upper == 'USER' }} {{ u | length - 1 }}", ctx),
        "True 2"
    );
}

#[test]
fn errors_are_reported() {
    assert_eq!(
        try_render("{{ raise_exception('no ' 'way') }}", "{}"),
        Err(Error::Raised("no way".into()))
    );
    assert!(matches!(
        Template::parse("{% if x %}a"),
        Err(Error::Syntax(_))
    ));
    assert!(matches!(
        Template::parse("{% frobnicate %}"),
        Err(Error::Syntax(_))
    ));
    assert!(matches!(
        try_render("{{ 'a' + 1 }}", "{}"),
        Err(Error::Runtime(_))
    ));
    assert!(matches!(
        try_render("{{ x | nosuch }}", "{}"),
        Err(Error::Runtime(_))
    ));
}

#[test]
fn what_nests_too_deep_is_refused() {
    let nested = |n: usize, open: &str, close: &str| format!("{{{{ {}1{} }}}}", open.repeat(n), close.repeat(n));
    for (open, close) in [("(", ")"), ("[", "]"), ("-", ""), ("not ", ""), ("1 if 1 else ", ""), ("x[", "]"), ("f(a=", ")"), ("x|f(", ")"), ("{1:", "}")] {
        assert!(Template::parse(&nested(MAX_NEST - 1, open, close)).is_ok(), "{open}");
        for n in [MAX_NEST, 200_000] {
            let e = Template::parse(&nested(n, open, close)).unwrap_err();
            assert!(e.to_string().ends_with("nests more than 100 levels deep"), "{open} {e}");
        }
    }
    let blocks = |n: usize| "{% if x %}".repeat(n) + &"{% endif %}".repeat(n);
    assert!(Template::parse(&blocks(MAX_NEST)).is_ok());
    assert!(Template::parse(&blocks(MAX_NEST + 1)).is_err() && Template::parse(&blocks(50_000)).is_err());
}

#[test]
fn strftime_formats_a_known_instant() {
    // 2026-11-22 13:05:09 UTC, a Sunday
    assert_eq!(
        strftime_utc("%Y-%m-%d %H:%M:%S %A %d %b %B %y %%", 1_795_352_709),
        "2026-11-22 13:05:09 Sunday 22 Nov November 26 %"
    );
}

#[test]
fn a_day_is_read_as_it_is_written() {
    // every day of 1970 to 2100, each a day behind the one before
    for (n, secs) in (0..=47_846 * 86_400).step_by(86_400).enumerate() {
        let day = strftime_utc("%Y-%m-%d", secs);
        assert_eq!(day_start(&day), Some(n as i64 * 86_400), "{day}");
    }
    assert_eq!(day_start("2026-12-24"), Some(1_798_070_400));
    for no in [
        "", "2026", "2026-12", "2026-12-24-1", "2026-2-3", "2026-02-29", "2026-04-31", "2026-13-01", "2026-00-10", "2026-01-00", "26-12-24", "+026-12-24",
        "24.12.2026", "2026-12-24T19:00", " 2026-12-24", "2026-12-24 ", "today",
    ] {
        assert_eq!(day_start(no), None, "{no:?}");
    }
}

#[test]
fn a_template_is_told_the_day_it_is_rendered_for() {
    let t = Template::parse("{{ strftime_now('%A, %d %B %Y %H:%M') }}").unwrap();
    assert_eq!(t.render_on(Vec::new(), day_start("2026-12-24")).unwrap(), "Thursday, 24 December 2026 00:00");
    // without one it is the clock's (which may pass midnight between the two)
    let today = || strftime_utc("%Y-%m-%d", now_utc());
    let (before, said, after) = (today(), render("{{ strftime_now('%Y-%m-%d') }}", "{}"), today());
    assert!(said == before || said == after, "{said}");
}
