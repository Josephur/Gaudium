//! The two parsers of a chat template beside each other.
use super::*;
use crate::json::parse_json;
use gaudium_base::both::{race, Dice};
use std::collections::BTreeSet;
use std::hint::black_box;

fn parsed(source: &str) -> Result<Template, Error> {
    let answer = Template::parse_in_rust(source);
    assert_eq!(answer, rattle::parse(source), "{source:?}");
    answer
}

fn pick<'a>(dice: &mut Dice, of: &[&'a str]) -> &'a str {
    of[dice.below(of.len())]
}

/// An expression, now and then with something that does not belong there.
fn expr(dice: &mut Dice, depth: usize) -> String {
    const LEAVES: [&str; 30] = [
        "x", "messages", "true", "False", "none", "None", "0", "17", "1.5", "2e3", "1e", "9223372036854775807", "9223372036854775808", "'a'", "\"b'c\"",
        "'a' 'b' \"c\"", "'\\n\\x41\\u00e9\\q\\\\'", "'\\x+4\\u+041\\ud800\\xé'", "'é\\é'", "''", "[]", "{}", "()", "1.x", "in", "is", "not", "if", "x.0", "1e400",
    ];
    const OPS: [&str; 22] =
        ["+", "-", "*", "/", "//", "%", "**", "~", "==", "!=", "<", ">", "<=", ">=", " in ", " not in ", " and ", " or ", " and not ", "=", "-", " not "];
    if depth == 0 || dice.below(5) == 0 {
        return pick(dice, &LEAVES).into();
    }
    let mut e = || expr(dice, depth - 1);
    let (a, b, c) = (e(), e(), e());
    let name = pick(dice, &["upper", "defined", "divisibleby", "x", "map", "if", "string"]);
    match dice.below(26) {
        0..=4 => format!("{a}{}{b}", pick(dice, &OPS)),
        5 => format!("({a})"),
        6 => format!("({a},{b}{}", pick(dice, &[")", ",)", ",,)", ""])),
        7 => format!("[{a}, {b}{}", pick(dice, &["]", ",]", ", {c}]", ")"])),
        8 => format!("{{{a}: {b}, {c}: 1{}", pick(dice, &["}", ",}", ""])),
        9 => format!("{a}.{name}"),
        10 => format!("{a}[{b}]"),
        11 => format!("{a}[{b}:{c}{}", pick(dice, &["]", ":2]", "::]", ":]"])),
        12 => format!("{a}[{}", pick(dice, &[":]", "::]", "]", "1 2]", "1 2:3 4]", "::-1]", ":::]"])),
        13 => format!("{a}({b}, {name}={c}{}", pick(dice, &[")", ",)", "", ", 1)"])),
        14 => format!("{a} | {name}"),
        15 => format!("{a} | {name}({b}, y={c}) | length"),
        16 => format!("{a} is {name}"),
        17 => format!("{a} is not {name}({b})"),
        18 => format!("{a} is {name} {b}"),
        19 => format!("{a} if {b} else {c}"),
        20 => format!("{a} if {b} if {c}"),
        21 => format!("not {a}"),
        22 => format!("-{a}"),
        23 => format!("+-{a}|{name}({b})(1)"),
        24 => format!("- - not {a}"),
        _ => format!("{a} {b}"),
    }
}

fn text(dice: &mut Dice) -> &'static str {
    pick(dice, &["a", " ", "\n", "\n  ", "  \t", "\r\n", "é\u{3000}\n", "{", "{ {", "}}", "%}", "\u{a0}", "x\n\n ", "", "#}", "-", "\u{b}\n"])
}

fn template(dice: &mut Dice, depth: usize, out: &mut String) {
    for _ in 0..1 + dice.below(4) {
        out.push_str(text(dice));
        let (a, b) = (pick(dice, &["", "", "-", "+"]), pick(dice, &["", "", "-", "+", " "]));
        let deep = 1 + dice.below(3);
        let e = expr(dice, deep);
        let tag = |out: &mut String, s: &str| *out += &format!("{{%{a} {s} {b}%}}");
        let kind = dice.below(if depth == 0 { 6 } else { 14 });
        match kind {
            0 | 1 => *out += &format!("{{{{{a}{e}{b}}}}}"),
            2 => *out += &format!("{{#{a} {} {b}#}}", text(dice)),
            3 => tag(out, &format!("set {}{} = {e}", pick(dice, &["x", "x, y", "ns", "ns.a", "x.y.z", "1"]), pick(dice, &["", "", "", ","]))),
            4 => tag(out, &format!("do {e}")),
            5 => tag(out, pick(dice, &["break", "continue", "break 1", "endif", "else", "endfor", "nothing", "", "'x'", "set x, y", "elif x", "macro", "for x", "generation x"])),
            6..=8 => {
                tag(out, &format!("if {e}"));
                template(dice, depth - 1, out);
                for _ in 0..dice.below(3) {
                    *out += &format!("{{% elif {} %}}", expr(dice, 1));
                    template(dice, depth - 1, out);
                }
                if dice.below(2) == 0 {
                    *out += "{%- else -%}";
                    template(dice, depth - 1, out);
                }
                *out += pick(dice, &["{% endif %}", "{% endif %}", "{% endif x %}", "{% endfor %}", ""]);
            }
            9 | 10 => {
                let head = pick(dice, &["x in", "x, y in", "x, in", "x", "x y in"]);
                tag(out, &format!("for {head} {e}{}", pick(dice, &["", "", " if x", " recursive", " if x recursive"])));
                template(dice, depth - 1, out);
                if dice.below(3) == 0 {
                    *out += "{% else %}";
                    template(dice, depth - 1, out);
                }
                *out += pick(dice, &["{% endfor %}", "{% endfor %}", "{% endfor %}", "{% endif %}"]);
            }
            11 => {
                tag(out, pick(dice, &["set x", "set x", "set x y"]));
                template(dice, depth - 1, out);
                *out += "{% endset %}";
            }
            12 => {
                let head = pick(dice, &["m()", "m(a)", "m(a, b=1)", "m(a, b=[1, 2], c)", "m(a,)", "m", "m(1)", "m(a b)", "m(a"]);
                tag(out, &format!("macro {head}"));
                template(dice, depth - 1, out);
                *out += "{% endmacro %}";
            }
            _ => {
                tag(out, "generation");
                template(dice, depth - 1, out);
                *out += "{% endgeneration %}";
            }
        }
    }
}

/// What is said, without the names and values in it.
fn kind(e: &Error) -> String {
    let Error::Syntax(why) = e else { panic!("{e}") };
    why.split(['\'', '\u{e9}']).next().unwrap_or(why).split_whitespace().take(5).filter(|w| !w.starts_with(|c: char| c.is_ascii_digit())).collect::<Vec<_>>().join(" ")
}

fn damaged(dice: &mut Dice, s: String) -> String {
    const ODD: &str = "{}%#()[]'\"\\-+|.,:=~x1é \n*!&;";
    let odd: Vec<char> = ODD.chars().collect();
    let mut c: Vec<char> = s.chars().collect();
    for _ in 0..1 + dice.below(3) {
        let at = dice.below(c.len() + 1);
        match dice.below(4) {
            0 => c.truncate(at),
            1 if at < c.len() => drop(c.remove(at)),
            2 if at < c.len() => c[at] = odd[dice.below(odd.len())],
            _ => c.insert(at, odd[dice.below(odd.len())]),
        }
    }
    c.into_iter().collect()
}

#[test]
fn random_expressions_are_the_same_in_both_languages() {
    let mut dice = Dice(1);
    let (mut fine, mut wrong) = (0, BTreeSet::new());
    for round in 0..30_000 {
        let mut s = format!("{{{{ {} }}}}", expr(&mut dice, 1 + round % 4));
        if dice.below(4) == 0 {
            s = damaged(&mut dice, s);
        }
        match parsed(&s) {
            Ok(_) => fine += 1,
            Err(e) => drop(wrong.insert(kind(&e))),
        }
    }
    assert!(fine > 5_000 && wrong.len() >= 11, "{fine} {wrong:#?}");
}

#[test]
fn random_templates_are_the_same_in_both_languages() {
    let mut dice = Dice(2);
    let (mut fine, mut wrong) = (0, BTreeSet::new());
    for round in 0..12_000 {
        let mut s = String::new();
        template(&mut dice, round % 4, &mut s);
        if dice.below(3) == 0 {
            s = damaged(&mut dice, s);
        }
        match parsed(&s) {
            Ok(_) => fine += 1,
            Err(e) => drop(wrong.insert(kind(&e))),
        }
    }
    assert!(fine > 1_000 && wrong.len() >= 15, "{fine} {wrong:#?}");
}

#[test]
fn a_template_cut_or_bent_anywhere_is_the_same_in_both_languages() {
    let fixture = parse_json(include_str!("../../../tests/data/chat/jinja_features.json")).unwrap();
    let source = fixture.get("template").and_then(JsonValue::as_str).unwrap();
    assert!(parsed(source).is_ok());
    for at in (0..source.len()).filter(|&i| source.is_char_boundary(i)).step_by(3) {
        assert!(parsed(&source[..at]).is_ok() || at > 0);
    }
    let mut dice = Dice(3);
    for _ in 0..1_000 {
        let _ = parsed(&damaged(&mut dice, source.into()));
    }
    for s in ["", "{", "{{", "{{}}", "{%%}", "{%-%}", "{#", "{##}", "{#-#}", "{{-}}", "{{--}}", "{{+-}}", "{{ '", "{{ '\\", "{{ 1 +}}", "a{#x#}\r\n b", "{{'\\x4", "\u{85}{{- 1 -}}\u{b} x"] {
        let _ = parsed(s);
    }
    // the same limit, and no stack is used up behind it
    for (open, n) in [("(", 99), ("(", 100), ("- ", 99), ("- ", 100), ("not ", 100), ("{% if x %}", 100), ("{% if x %}", 101), ("[", 300_000), ("{% for x in y %}", 100_000)] {
        let block = open.starts_with("{%");
        let _ = parsed(&if block { open.repeat(n) } else { format!("{{{{ {}1", open.repeat(n)) });
        let close = ["{% endif %}", ")"][usize::from(!block)];
        let s = if block { open.repeat(n) + &close.repeat(n) } else { format!("{{{{ {}1{} }}}}", open.repeat(n), if open == "(" { close.repeat(n) } else { String::new() }) };
        assert_eq!(parsed(&s).is_ok(), n == 99 || block && n == 100, "{open} {n}");
    }
}

/// `TEMPLATES` names files with templates of models, with a colon between two.
#[test]
#[ignore = "prints times: run it alone in a release build"]
fn times_of_both_languages() {
    println!("| template | bytes | Rust | Rattle | ratio |\n|---|---|---|---|---|");
    let fixture = parse_json(include_str!("../../../tests/data/chat/jinja_features.json")).unwrap();
    let mut all = vec![("features".to_string(), fixture.get("template").and_then(JsonValue::as_str).unwrap().to_string())];
    all.push(("one line".into(), "{% for m in messages %}{{ m.role }}: {{ m.content | trim }}\n{% endfor %}".into()));
    for path in std::env::var("TEMPLATES").unwrap_or_default().split(':').filter(|p| !p.is_empty()) {
        let name = path.rsplit('/').nth(1).unwrap_or(path);
        all.push((name.into(), std::fs::read_to_string(path).unwrap()));
    }
    for (name, s) in all {
        assert!(parsed(&s).is_ok(), "{name}");
        race(&name, s.len(), || drop(black_box(Template::parse_in_rust(black_box(&s)))), || drop(black_box(rattle::parse(black_box(&s)))));
    }
}
