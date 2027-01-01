//! The compiler's steps in Rust and in Rattle, on the same random and hostile input: every answer and every message
//! has to be the same. These compare both languages whatever `GAUDIUM_RATTLE` says. With `both` the other tests of the
//! grammar compare them too.
use super::super::calendar::Calendar;
use super::super::range::{self, Range};
use super::super::{build, regex, tries, Node, FINISH, MAX_ALIVE};
use crate::json::JsonValue;
use gaudium_both::both::{self, compare, race, Dice, Part, Same};
use gaudium_rattle::grammar as library;
use std::collections::BTreeSet;
use std::hint::black_box;

/// The answer, once both languages agree on it.
fn same<T: PartialEq>(rust: impl Fn() -> T, rattle: impl Fn() -> T) -> T {
    compare(Part::Grammar, 0, || Same(rust()), || Same(rattle())).0 .0
}

fn number(dice: &mut Dice) -> JsonValue {
    let sign = if dice.below(3) == 0 { -1.0 } else { 1.0 };
    match dice.below(16) {
        0 => JsonValue::Int(dice.next() as i64 >> dice.below(64)),
        1..=4 => JsonValue::Int(dice.below(200) as i64 - 100),
        5..=8 => JsonValue::Float(sign * dice.below(100_000) as f64 / 10f64.powi(dice.below(8) as i32)),
        9 => JsonValue::Float(f64::from_bits(dice.next())),
        10 => JsonValue::Float(sign * 10f64.powi(dice.below(44) as i32 - 22)),
        11 => JsonValue::Float([0.0, -0.0, f64::INFINITY, f64::NEG_INFINITY, f64::NAN, f64::MAX, f64::MIN_POSITIVE, 5e-324, 0.1 + 0.2, 1e18, 999_999_999_999_999_900.0][dice.below(11)]),
        12 => JsonValue::Int([0, 1, -1, i64::MAX, i64::MIN, 65535, 65536, 999_999_999_999_999_999, 1_000_000_000_000_000_000][dice.below(9)]),
        13 => JsonValue::Bool(dice.below(2) == 0),
        14 => JsonValue::Float([0.5, 0.25, 0.01, 0.001, 2.5, 6.5535, 6.5536, 1.5e-18, 1e-18, 1e-19][dice.below(10)]),
        _ => [JsonValue::Null, JsonValue::Str("1".into()), JsonValue::Array(Vec::new())][dice.below(3)].clone(),
    }
}

/// What is said, without the numbers and names in it.
fn kind(why: &str) -> String {
    let why = why.rsplit("': ").next().unwrap_or(why);
    why.chars().filter(|c| !c.is_ascii_digit()).take(24).collect()
}

#[test]
fn ranges_are_the_same_in_both_languages() {
    let mut dice = Dice(1);
    let (mut fine, mut wrong) = (0, BTreeSet::new());
    for _ in 0..60_000 {
        let v = number(&mut dice);
        same(|| range::scaled_in_rust(&v), || range::rattle::scaled(&v));
        same(|| range::step_digits_in_rust(&v), || range::rattle::step_digits(&v));
        let keys = ["minimum", "exclusiveMinimum", "maximum", "exclusiveMaximum", "multipleOf"];
        let schema = JsonValue::Object(keys.iter().filter_map(|k| (dice.below(5) < 2).then(|| (k.to_string(), number(&mut dice)))).collect());
        let integer = dice.below(2) == 0;
        match same(|| Range::new_in_rust(&schema, integer), || range::rattle::new(&schema, integer)) {
            Err((key, why)) => {
                wrong.insert(format!("{key} {}", kind(&why)));
            }
            Ok(r) => {
                fine += 1;
                // the numbers of the schema lie at the ends
                let near: Vec<JsonValue> = schema.as_object().unwrap().iter().map(|e| e.1.clone()).chain((0..6).map(|_| number(&mut dice))).collect();
                for v in &near {
                    same(|| r.holds_in_rust(v), || range::rattle::holds(&r, v));
                }
            }
        }
    }
    // each of 4 keys: precision and an empty range, 2 without their inclusive one, and the 4 of a step
    assert!(fine > 10_000 && wrong.len() == 14, "{fine} {wrong:#?}");
}

#[test]
fn formats_are_the_same_in_both_languages() {
    for c in [Calendar::Date, Calendar::Time, Calendar::DateTime] {
        assert_eq!(c.pattern_in_rust(), library::calendar::format(c.name()).unwrap().1);
    }
    for f in ["uuid", "ipv4", "date", "time", "date-time", "", "email", "uuid\0", "UUID", "datetime", "é"] {
        same(|| regex::format_pattern_in_rust(f), || regex::rattle::format_pattern(f));
    }
}

fn pattern(dice: &mut Dice, depth: usize, out: &mut String) {
    for _ in 0..1 + dice.below(4) {
        match dice.below(if depth == 0 { 9 } else { 12 }) {
            0..=3 => out.push(['a', 'b', 'c', '0', '-', ' ', 'é', '日', '🚀', '<', '/'][dice.below(11)]),
            4 => out.push('.'),
            5 => out.push_str(["\\d", "\\w", "\\s", "\\D", "\\W", "\\S", "\\n", "\\.", "\\x41", "\\u00e9", "\\0", "\\\\", "\\-", "\\t"][dice.below(14)]),
            6..=8 => {
                out.push('[');
                if dice.below(4) == 0 {
                    out.push('^');
                }
                for _ in 0..1 + dice.below(3) {
                    out.push_str(["a-c", "x", "0-9", "\\d", "\\w", "-", "é", "α-ω", "\\]", "_", "\\b", "\\x20-\\x7e", "y-é"][dice.below(13)]);
                }
                out.push(']');
            }
            _ => {
                out.push_str(["(", "(?:", "(?<n>"][dice.below(3)]);
                pattern(dice, depth - 1, out);
                if dice.below(2) == 0 {
                    out.push('|');
                    if dice.below(4) != 0 {
                        pattern(dice, depth - 1, out);
                    }
                }
                out.push(')');
            }
        }
        if dice.below(3) == 0 {
            out.push_str(["*", "+", "?", "{2}", "{1,}", "{0,3}", "{2,4}?", "*?", "{0}", "{,2}", "{x}"][dice.below(11)]);
        }
    }
}

fn any_pattern(dice: &mut Dice) -> String {
    let mut p = String::new();
    for i in 0..1 + dice.below(2) {
        if i > 0 {
            p.push('|');
        }
        if dice.below(4) != 0 {
            p.push('^');
        }
        pattern(dice, 2, &mut p);
        if dice.below(4) != 0 {
            p.push('$');
        }
    }
    // one in three is damaged
    if dice.below(3) == 0 {
        let odd = ['(', ')', '[', ']', '{', '}', '*', '+', '?', '|', '^', '$', '\\', '-', ',', '9', 'q', 'u', 'b', 'é', ':', '<', '>', '=', '!'];
        let mut c: Vec<char> = p.chars().collect();
        for _ in 0..1 + dice.below(3) {
            let at = dice.below(c.len() + 1);
            match c.get_mut(at) {
                Some(x) if dice.below(2) == 0 => *x = odd[dice.below(odd.len())],
                _ => c.insert(at, odd[dice.below(odd.len())]),
            }
        }
        p = c.into_iter().collect();
    }
    p
}

fn compiled(patterns: &[&str], min: u32, max: u32, avoid: &[&[u8]]) -> Result<regex::Dfa, (usize, String)> {
    same(|| regex::compile_in_rust(patterns, min, max, avoid), || regex::rattle::compile(patterns, min, max, avoid))
}

/// Words that must not come.
const AVOID: [&[&[u8]]; 5] = [&[], &[], &[b"</"], &[b"aab", b"ab"], &[b"<a<b", b"\xc3"]];

fn random_patterns(seed: u64, rounds: usize) {
    let mut dice = Dice(seed);
    let (mut fine, mut wrong) = (0, BTreeSet::new());
    for _ in 0..rounds {
        let patterns: Vec<String> = (0..[1, 1, 1, 2, 3, 0][dice.below(6)]).map(|_| any_pattern(&mut dice)).collect();
        let patterns: Vec<&str> = patterns.iter().map(String::as_str).collect();
        let min = [0, 0, 0, 1, 3, 9][dice.below(6)];
        let max = [u32::MAX, u32::MAX, u32::MAX, 0, 4, 12][dice.below(6)];
        let avoid = AVOID[dice.below(5)];
        match compiled(&patterns, min, max, avoid) {
            Ok(_) => fine += 1,
            Err((_, why)) => drop(wrong.insert(kind(&why))),
        }
    }
    assert!(fine > rounds / 4 && wrong.len() > 10, "{fine} of {rounds} {wrong:#?}");
}

// in parts, which the test runner runs side by side
#[test]
fn random_patterns_are_the_same_in_both_languages_1() {
    random_patterns(10, 700);
}

#[test]
fn random_patterns_are_the_same_in_both_languages_2() {
    random_patterns(20, 700);
}

#[test]
fn random_patterns_are_the_same_in_both_languages_3() {
    random_patterns(30, 700);
}

#[test]
fn every_refusal_of_a_pattern_is_the_same_in_both_languages() {
    let deep = |n: usize| format!("^{}a{}$", "(".repeat(n), ")".repeat(n));
    let owned = [deep(64), deep(65), "a".repeat(4096), "a".repeat(4097), "é".repeat(2049), "(".repeat(4096), "[À-ſ]{1000}".into(), "|".repeat(4096), "[α-ω]*".repeat(500)];
    let list = [
        "", "^", "$", "^$", "|", "()", "(|)", "^(a|)$", "(a)\\1", "a(?=b)", "a(?!b)", "(?<=a)b", "(?<!a)b", "(?<n", "(?<n>", "(?<>a)", "(?", "(?a)", "\\bword", "\\B", "a^b", "a$b", "(a$)",
        "(^a)", "(ab", "ab)", "a|b)", "(a|b", "[^é]", "[^\\D]", "[^\\W]", "[\\D]", "a{3,2}", "a{1001}", "a{1,1001}", "a{1001,}", "a{99999999999}", "a{2,1}", "*a", "+", "?", "a**", "a*+", "a???", "a??",
        "\\q", "\\_", "\\é", "\\", "a\\", "[", "[a", "[]", "[]a]", "[^]", "[^]a]", "[a-", "[a-]", "[a-\\", "[a-\\d]", "[\\d-z]", "[z-a]", "[é-a]", "[a-\\u00e9]", "[\\u0100-\\u01ff]", "[\\u0100-\\u0200]",
        "[a-\\uffff]", "[\\ud7ff-\\ue000]", "\\ud800", "\\udfff", "\\x4", "\\xzz", "\\u12", "\\u12g4", "\\x4é", "\\0", "\\00", "\\08", "\\7", "x{y}", "x{1", "x{1,", "x{1,2", "x{,2}", "x{}", "{", "}", "]", "a{0}",
        "a{0,0}", "(a{0}){3}", "(()*)*", "(a*)*", "((a|b)*c){2,3}", "^x</p>$", "^\\x01$", "^[\\x00-\\x1f]*$", "^\\x7f$", "(((a{1000}){1000}){1000})", "(a{100}){201}", "^[ab]*a[ab]{20}$", "^.{0,1000}$",
        "\u{10ffff}", "^[^a]{3}$", "-", "[--a]", "[a--]", "[+--]", "[\\]-a]", "[\\\\-a]", "^(?:)$",
    ];
    let mut wrong = BTreeSet::new();
    for p in list.iter().copied().chain(owned.iter().map(String::as_str)) {
        for (min, max) in [(0, u32::MAX), (2, 5)] {
            if let Err((_, why)) = compiled(&[p], min, max, &[b"</p>"]) {
                wrong.insert(kind(&why));
            }
        }
    }
    // two that fit alone and not together, and a wrong one behind a right one
    let half = "a{1000}".repeat(11);
    let e = compiled(&[&half, &half], 0, u32::MAX, &[]).unwrap_err();
    assert_eq!(e.0, 1);
    wrong.insert(kind(&e.1));
    assert_eq!(compiled(&["a", "("], 0, u32::MAX, &[]).unwrap_err().0, 1);
    assert!(compiled(&["^a+$", "^b+$"], 0, u32::MAX, &[]).is_err());
    // 25 reasons, and one of them with two texts: an escape of a letter and of another character. Two reasons of
    // `PatternWrong` can not come from a pattern, and one that takes too many steps is a test of its own
    assert_eq!(wrong.len(), 26, "{wrong:#?}");
}

/// The steps are counted alike: both languages refuse the same patterns from the same byte of a forbidden word on.
#[test]
fn a_pattern_of_too_many_steps_is_refused_in_both_languages() {
    // each byte that a state can take costs the length of all the words, and no pattern here takes the 'z' of one
    let word = vec![b'z'; 60_000];
    let refused = |p: &str, bytes: usize| {
        let mut words = vec![&word[..]; bytes / word.len()];
        words.push(&word[..1 + bytes % word.len()]);
        compiled(&[p], 0, u32::MAX, &words).is_err_and(|e| {
            assert!(e.1.contains("steps"), "{}", e.1);
            true
        })
    };
    for p in ["^a{31}$", "^(a[a-c]?){6}d{0,3}$", "^([a-f]|é){9}$", "^(ab?c?){0,12}$", "^[ -y]$"] {
        let (mut fits, mut over) = (0, 20_000_000);
        assert!(!refused(p, fits) && refused(p, over), "{p}");
        while over - fits > 1 {
            let mid = fits + (over - fits) / 2;
            *(if refused(p, mid) { &mut over } else { &mut fits }) = mid;
        }
        assert!(over > 100_000, "{p} {over}");
    }
}

fn word(dice: &mut Dice) -> String {
    (0..dice.below(9)).map(|_| ['a', 'b', 'c', '"', 'é', '_', '\0'][dice.below(7)]).collect()
}

#[test]
fn tries_are_the_same_in_both_languages() {
    // The trie root alone exceeds the remaining room. Retry with the refused ledger.
    for cap in [0, u64::MAX - 1] {
        let mut budget = tries::Budget { used: cap, cap };
        for _ in 0..2 {
            let (nodes, after) = same(
                || tries::literals_in_rust(&[], 0, budget),
                || tries::rattle::literals(&[], 0, budget),
            );
            assert!(nodes.is_none());
            assert_eq!(after, tries::Budget { used: cap + 1, cap });
            budget = after;
        }
    }
    let mut dice = Dice(3);
    let (mut fits, mut over) = (0, 0);
    for round in 0..4_000 {
        let n = if round % 100 == 0 { 300 } else { dice.below(12) };
        let words: Vec<String> = (0..n).map(|_| word(&mut dice)).collect();
        let base = [0, 7, 1 << 20][dice.below(3)];
        let used = dice.below(5_000) as u64;
        let cap = [32 << 20, used + dice.below(4_000) as u64, dice.below(5_000) as u64, u64::MAX - 1][dice.below(4)];
        let budget = tries::Budget { used, cap };
        let keys = same(|| tries::keys_in_rust(&words, base, budget), || tries::rattle::keys(&words, base, budget));
        *(if keys.0.is_some() { &mut fits } else { &mut over }) += 1;
        let lits: Vec<(Vec<u8>, u32)> = words.iter().map(|w| (w.clone().into_bytes(), if dice.below(2) == 0 { FINISH } else { dice.below(99) as u32 })).collect();
        same(|| tries::literals_in_rust(&lits, base, budget), || tries::rattle::literals(&lits, base, budget));
    }
    // every byte below one node
    let wide: Vec<(Vec<u8>, u32)> = (0..=255u8).rev().map(|b| (vec![b, b], b.into())).collect();
    let budget = tries::Budget { used: 0, cap: 1 << 20 };
    same(|| tries::literals_in_rust(&wide, 0, budget), || tries::rattle::literals(&wide, 0, budget));
    assert!(fits > 1_000 && over > 500, "{fits} {over}");
}

#[test]
fn alternatives_are_the_same_in_both_languages() {
    let mut dice = Dice(4);
    let mut seen = [0; 3];
    let mut check = |nodes: &[Node]| {
        let answer = same(|| tries::check_alternatives_in_rust(nodes), || tries::rattle::check_alternatives(nodes));
        seen[answer.map_or_else(|e| 1 + e as usize, |()| 0)] += 1;
    };
    for _ in 0..20_000 {
        let n = 1 + dice.below(24);
        // mostly downwards, so that not all of them have a loop
        let up = dice.below(4) == 0;
        let nodes: Vec<Node> = (0..n)
            .map(|i| match dice.below(3) {
                0 => Node::Ws,
                _ if !up && i + 1 == n => Node::Ws,
                _ => Node::Alt((0..dice.below(6)).map(|_| if up { dice.below(n) } else { i + 1 + dice.below(n - i - 1) } as u32).collect()),
            })
            .collect();
        check(&nodes);
    }
    for n in [MAX_ALIVE as usize - 1, MAX_ALIVE as usize, MAX_ALIVE as usize + 1] {
        check(&[Node::Alt(vec![1; n]), Node::Ws]);
    }
    // 2 to the 40 at the top, and a chain that would overflow a stack
    check(&(0..41).map(|i| if i == 40 { Node::Ws } else { Node::Alt(vec![i + 1; 2]) }).collect::<Vec<_>>());
    check(&(0..200_000).map(|i| if i == 199_999 { Node::Ws } else { Node::Alt(vec![i + 1]) }).collect::<Vec<_>>());
    check(&[Node::Alt(vec![0])]);
    check(&[]);
    assert!(seen.iter().all(|&n| n > 50), "{seen:?}");
}

/// A schema of random shape with everything that the compiler knows, and now and then something that is wrong.
fn schema(dice: &mut Dice, depth: usize) -> JsonValue {
    let mut o: Vec<(String, JsonValue)> = Vec::new();
    let mut add = |k: &str, v| o.push((k.to_string(), v));
    let text = |s: &str| JsonValue::Str(s.to_string());
    let list = |dice: &mut Dice, n: usize| -> JsonValue { JsonValue::Array((0..n).map(|_| schema(dice, depth - 1)).collect()) };
    match dice.below(if depth == 0 { 7 } else { 12 }) {
        0 => return JsonValue::Bool(dice.below(20) != 0),
        1 | 2 => {
            add("type", text(["number", "integer"][dice.below(2)]));
            for k in ["minimum", "exclusiveMinimum", "maximum", "exclusiveMaximum", "multipleOf"] {
                if dice.below(4) == 0 {
                    add(k, if dice.below(3) == 0 { number(dice) } else { JsonValue::Int(dice.below(50) as i64) });
                }
            }
        }
        3 | 4 => {
            add("type", text("string"));
            if dice.below(3) == 0 {
                add("pattern", JsonValue::Str(any_pattern(dice)));
            }
            if dice.below(3) == 0 {
                add("format", text(["date", "time", "date-time", "uuid", "ipv4", "email"][dice.below(6)]));
            }
            for k in ["minLength", "maxLength"] {
                if dice.below(4) == 0 {
                    add(k, JsonValue::Int(dice.below(12) as i64));
                }
            }
        }
        5 => add("enum", JsonValue::Array((0..1 + dice.below(5)).map(|_| if dice.below(2) == 0 { JsonValue::Str(word(dice)) } else { number(dice) }).collect())),
        6 => add("type", text(["boolean", "null", "string", "object", "array", "nothing"][dice.below(6)])),
        7 | 8 => {
            add("type", text("object"));
            let names: Vec<String> = (0..dice.below(6)).map(|_| word(dice)).collect();
            add("properties", JsonValue::Object(names.iter().map(|k| (k.clone(), schema(dice, depth - 1))).collect()));
            add("required", JsonValue::Array(names.iter().filter(|_| dice.below(2) == 0).map(|k| JsonValue::Str(k.clone())).collect()));
            if dice.below(2) == 0 {
                add("additionalProperties", JsonValue::Bool(false));
            }
        }
        9 => {
            add("type", text("array"));
            add("items", schema(dice, depth - 1));
            if dice.below(3) == 0 {
                add("minItems", JsonValue::Int(dice.below(4) as i64));
            }
        }
        10 => {
            let n = 1 + dice.below(4);
            add(["anyOf", "oneOf", "allOf"][dice.below(3)], list(dice, n));
        }
        _ => add("$ref", text(["#", "#/$defs/a", "#/$defs/b", "#/nothing"][dice.below(4)])),
    }
    JsonValue::Object(o)
}

fn random_schemas(seed: u64, rounds: usize) {
    let mut dice = Dice(seed);
    let mut fine = 0;
    for round in 0..rounds {
        let mut s = schema(&mut dice, 3);
        if let JsonValue::Object(o) = &mut s {
            o.push(("$defs".into(), JsonValue::Object(vec![("a".into(), schema(&mut dice, 1)), ("b".into(), schema(&mut dice, 1))])));
        }
        // one in eight has a budget that ends somewhere on the way
        let cap = if round % 8 == 0 { dice.below(6_000) as u64 } else { build::MAX_GRAMMAR_BYTES };
        fine += usize::from(build::schema_doc_within(&s, cap).is_ok_and(|g| !g.nodes.is_empty()));
    }
    println!("{fine} of {rounds} schemas compile\n{}", both::report());
    assert!(fine > rounds / 8, "{fine} of {rounds}");
}

/// With `GAUDIUM_RATTLE=both` every step of each schema is compared, and a difference ends the test.
#[test]
fn random_schemas_compile_in_every_mode_1() {
    random_schemas(100, 1500);
}

#[test]
fn random_schemas_compile_in_every_mode_2() {
    random_schemas(200, 1500);
}

/// What the times are taken of.
const SCHEMAS: [(&str, &str); 3] = [
    ("schema: weather tool", r#"{"type":"object","properties":{"city":{"type":"string"},"unit":{"enum":["celsius","fahrenheit"]},"days":{"type":"integer","minimum":1,"maximum":14}},"required":["city"],"additionalProperties":false}"#),
    ("schema: order", r##"{"type":"object","properties":{"id":{"type":"string","format":"uuid"},"date":{"type":"string","format":"date-time","maxLength":40},"sku":{"type":"string","pattern":"^[A-Z]{3}-\\d{4,6}$"},"price":{"type":"number","minimum":0,"maximum":99999.99,"multipleOf":0.01},"ip":{"type":"string","format":"ipv4"},"lines":{"type":"array","items":{"$ref":"#/$defs/line"},"minItems":1}},"required":["id","sku","lines"],"additionalProperties":false,"$defs":{"line":{"type":"object","properties":{"name":{"type":"string","minLength":1,"maxLength":80},"count":{"type":"integer","exclusiveMinimum":0},"state":{"enum":["new","paid","sent","lost","returned"]}},"required":["name","count"]}}}"##),
    ("schema: alternatives", r#"{"anyOf":[{"type":"object","properties":{"kind":{"const":"circle"},"radius":{"type":"number","exclusiveMinimum":0}},"required":["kind","radius"]},{"type":"object","properties":{"kind":{"const":"box"},"width":{"type":"number"},"height":{"type":"number"},"depth":{"type":"number"}},"required":["kind","width","height"]},{"type":"null"}]}"#),
];

/// `GAUDIUM_RATTLE=rust` and `=rattle` give the two times of a whole schema, any of them those of the steps.
#[test]
#[ignore = "prints times: run it alone in a release build"]
fn times_of_both_languages() {
    println!("| step | bytes | Rust | Rattle | ratio |\n|---|---|---|---|---|");
    let num = |s: &str| crate::json::parse_json(s).unwrap();
    for (name, s) in [("range: integer 1 to 14", r#"{"minimum":1,"maximum":14}"#), ("range: price", r#"{"minimum":0,"maximum":99999.99,"multipleOf":0.01}"#)] {
        let s = num(s);
        race(name, 80, || drop(black_box(Range::new_in_rust(black_box(&s), false))), || drop(black_box(range::rattle::new(black_box(&s), false))));
    }
    let (r, v) = (Range::new_in_rust(&num(r#"{"minimum":0,"maximum":99999.99,"multipleOf":0.01}"#), false).unwrap(), num("12.34"));
    race("range holds a number", 8, || _ = black_box(r.holds_in_rust(black_box(&v))), || _ = black_box(range::rattle::holds(&r, black_box(&v))));
    let date_time = Calendar::DateTime.pattern_in_rust();
    let patterns = [
        ("pattern: sku", "^[A-Z]{3}-\\d{4,6}$", u32::MAX),
        ("pattern: uuid", regex::format_pattern_in_rust("uuid").unwrap(), u32::MAX),
        ("pattern: ipv4", regex::format_pattern_in_rust("ipv4").unwrap(), u32::MAX),
        ("pattern: date-time", date_time, 40),
        ("pattern: mail", "^[\\w.+-]+@[a-z0-9-]+(\\.[a-z]{2,})+$", 254),
        ("pattern: not anchored", "cat|dog", u32::MAX),
        ("pattern: any text to 1,000", "^.{0,1000}$", u32::MAX),
    ];
    for (name, p, max) in patterns {
        let p = [p];
        race(name, p[0].len(), || drop(black_box(regex::compile_in_rust(black_box(&p), 0, max, &[]))), || drop(black_box(regex::rattle::compile(black_box(&p), 0, max, &[]))));
    }
    let budget = tries::Budget { used: 0, cap: build::MAX_GRAMMAR_BYTES };
    for n in [3, 12, 200] {
        let keys: Vec<String> = (0..n).map(|i| format!("\"{}_{i}\"", ["name", "count", "state", "created_at"][i % 4])).collect();
        let bytes = keys.iter().map(String::len).sum();
        race(&format!("trie of {n} keys"), bytes, || drop(black_box(tries::keys_in_rust(black_box(&keys), 0, budget))), || drop(black_box(tries::rattle::keys(black_box(&keys), 0, budget))));
        let lits: Vec<(Vec<u8>, u32)> = keys.iter().map(|k| (k.clone().into_bytes(), FINISH)).collect();
        race(&format!("trie of {n} literals"), bytes, || drop(black_box(tries::literals_in_rust(black_box(&lits), 0, budget))), || drop(black_box(tries::rattle::literals(black_box(&lits), 0, budget))));
    }
    for (name, s) in SCHEMAS {
        let s = num(s);
        let g = build::schema_doc(&s).unwrap();
        race(&format!("alternatives of {} nodes", g.nodes.len()), g.nodes.len(), || _ = black_box(tries::check_alternatives_in_rust(black_box(&g.nodes))), || _ = black_box(tries::rattle::check_alternatives(black_box(&g.nodes))));
        // the same on both sides: the column to read is the one for this process's language
        race(&format!("{name}, {:?} alone", both::side()), 0, || drop(black_box(build::schema_doc(black_box(&s)))), || drop(black_box(build::schema_doc(black_box(&s)))));
    }
}
