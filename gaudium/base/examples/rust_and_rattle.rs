//! Runs the parts that exist in Rust and in Rattle on the same inputs, compares every answer bit by bit and prints
//! the times: `tools/rattle/cargo run --release -p gaudium-base --example rust_and_rattle -- [FILE or FOLDER ...]`.
//! With files it takes their contents too: JSON, the headers of safetensors files, GGUF files.
use gaudium_base::both::{self, race, Dice};
use gaudium_base::{base64, json, safetensors};
use std::hint::black_box;

fn base64_answers(dice: &mut Dice) -> usize {
    let mut seen = 0;
    let mut try_text = |t: &str| {
        both::compare(both::Part::Base64Decode, t.len(), || base64::decode_in_rust(t), || gaudium_rattle::files::base64::decode(t.as_bytes()));
        seen += 1;
    };
    for round in 0..60_000 {
        let n = if round % 100 == 0 { dice.below(5000) } else { dice.below(40) };
        let data = dice.bytes(n);
        let (text, _) = both::compare(both::Part::Base64Encode, data.len(), || base64::encode_in_rust(&data), || String::from_utf8(gaudium_rattle::files::base64::encode(&data)).unwrap());
        try_text(&text);
        let mut damaged = text.into_bytes();
        for _ in 0..1 + dice.below(4) {
            let odd = b"=\n\r\t -_+/Az09$\xc3\xa4";
            let c = odd[dice.below(odd.len())];
            if damaged.is_empty() || dice.below(3) == 0 {
                damaged.insert(dice.below(damaged.len() + 1), c);
            } else {
                let at = dice.below(damaged.len());
                damaged[at] = c;
            }
        }
        try_text(&String::from_utf8_lossy(&damaged));
    }
    seen
}

/// A JSON text of random shape, with everything that a string and a number may hold.
fn json_text(dice: &mut Dice, depth: usize, out: &mut String) {
    let space = |dice: &mut Dice, out: &mut String| (0..dice.below(8).saturating_sub(5)).for_each(|_| out.push([' ', '\n', '\t', '\r'][dice.below(4)]));
    space(dice, out);
    match dice.below(if depth == 0 { 7 } else { 11 }) {
        0 => out.push_str(["null", "true", "false"][dice.below(3)]),
        1 => out.push_str(&(dice.next() as i64 >> dice.below(64)).to_string()),
        2 => out.push_str(&format!("{:?}", f64::from_bits(dice.next())).replace("inf", "9e999").replace("NaN", "-0")),
        3 => out.push_str(["-0", "0.0", "-0.0", "1E5", "1e-400", "9223372036854775808", "-9223372036854775808", "123456789012345678901234567890", "01", "2.5e+3"][dice.below(10)]),
        4..=6 => json_string(dice, out),
        n => {
            let (open, close) = if n < 9 { ('{', '}') } else { ('[', ']') };
            out.push(open);
            for i in 0..dice.below(6) {
                if i > 0 {
                    out.push(',');
                }
                if n < 9 {
                    space(dice, out);
                    json_string(dice, out);
                    space(dice, out);
                    out.push(':');
                }
                json_text(dice, depth - 1, out);
            }
            space(dice, out);
            out.push(close);
        }
    }
    space(dice, out);
}

fn json_string(dice: &mut Dice, out: &mut String) {
    out.push('"');
    for _ in 0..dice.below(12) {
        match dice.below(12) {
            0 => out.push_str(["\\n", "\\\"", "\\\\", "\\/", "\\b", "\\f", "\\r", "\\t", "\\u00e9", "\\uD83D\\uDE80", "\\u0000", "\\uFFFF"][dice.below(12)]),
            1 => out.push(['é', '🚀', '\u{7f}', '\u{1}', '中'][dice.below(5)]),
            _ => out.push((b'a' + dice.below(26) as u8) as char),
        }
    }
    out.push('"');
}

/// The text with some bytes changed, taken out, put in or cut off.
fn json_damaged(dice: &mut Dice, text: String) -> Vec<u8> {
    let mut b = text.into_bytes();
    for _ in 0..1 + dice.below(3) {
        let at = dice.below(b.len().max(1)).min(b.len().saturating_sub(1));
        let odd = b"{}[]\",:\\ue-+.0123456789 tfn\n\0\xff\xc3\xed";
        match dice.below(4) {
            _ if b.is_empty() => {}
            0 => b[at] = odd[dice.below(odd.len())],
            1 => drop(b.remove(at)),
            2 => b.insert(at, odd[dice.below(odd.len())]),
            _ => b.truncate(at),
        }
    }
    b
}

fn json_answers(dice: &mut Dice, texts: &[Vec<u8>]) -> [usize; 2] {
    let mut right = [0; 2];
    let mut check = |b: &[u8]| {
        let (a, _) = both::compare(both::Part::Json, b.len(), || json::parse_in_rust(b), || json::in_rattle::parse(b));
        right[a.is_ok() as usize] += 1;
        // the same as a checked text
        if let Ok(t) = std::str::from_utf8(b) {
            let _ = both::compare(both::Part::Json, b.len(), || json::parse_in_rust(b), || json::in_rattle::parse_str(t));
        }
    };
    for round in 0..150_000 {
        let mut text = String::new();
        json_text(dice, 1 + round % 6, &mut text);
        check(text.as_bytes());
        check(&json_damaged(dice, text));
    }
    // long ones, which the library hands over in parts, with a part ending at every depth and between a key and its value
    for round in 0..3_000 {
        let (mut text, mut closing) = (String::new(), Vec::new());
        for _ in 0..dice.below(122) {
            let object = dice.below(2) == 0;
            text.push_str(if object { "{\"a\":" } else { "[" });
            closing.push(if object { '}' } else { ']' });
        }
        let object = dice.below(2) == 0;
        text.push(if object { '{' } else { '[' });
        for i in 0..100 + dice.below(400) {
            if i > 0 {
                text.push(',');
            }
            if object {
                json_string(dice, &mut text);
                text.push(':');
            }
            json_text(dice, 1 + round % 4, &mut text);
        }
        text.push(if object { '}' } else { ']' });
        // more behind each of the outer ones
        while let Some(c) = closing.pop() {
            if dice.below(3) == 0 {
                text.push_str(if c == '}' { ",\"b\":[1,\"\\n\"]" } else { ",{\"c\":2}" });
            }
            text.push(c);
        }
        check(text.as_bytes());
        check(&json_damaged(dice, text));
    }
    for deep in 125..135 {
        for (open, close) in [("[", "]"), ("{\"a\":", "}"), ("[{\"b\":", "}]")] {
            for inner in ["", "1", "[]", "{}", "[1", "\"x\""] {
                check(format!("{}{inner}{}", open.repeat(deep), close.repeat(deep)).as_bytes());
                check(open.repeat(deep).as_bytes());
            }
        }
    }
    check("[".repeat(5_000_000).as_bytes());
    texts.iter().for_each(|t| check(t));
    right
}

/// Headers of random shape, right ones and wrong ones, with keys twice, numbers as floats and escapes in names.
fn header_text(dice: &mut Dice) -> String {
    let mut t = String::from("{");
    for i in 0..dice.below(6) {
        if i > 0 {
            t.push(',');
        }
        if dice.below(6) == 0 {
            t += r#""__metadata__":{"format":"pt","a":{"b":[1,[2]]}},"#;
        }
        json_string(dice, &mut t);
        t.push(':');
        if dice.below(40) == 0 {
            json_text(dice, 2, &mut t);
            continue;
        }
        t.push('{');
        let mut fields = vec![0, 1, 2];
        (0..dice.below(3)).for_each(|_| fields.push(dice.below(4)));
        if dice.below(3) == 0 {
            fields.swap(0, 2);
        }
        if dice.below(20) == 0 {
            fields.remove(dice.below(3));
        }
        for (n, field) in fields.into_iter().enumerate() {
            if n > 0 {
                t.push(',');
            }
            t += ["\"dtype\":", "\"shape\":", "\"data_offsets\":", "\"more\":"][field];
            if field == 3 || dice.below(60) == 0 {
                json_text(dice, 2, &mut t);
                continue;
            }
            let number = |dice: &mut Dice| match dice.below(40) {
                0 => ["-1", "1.5", "1e400", "-0.0", "9007199254740993.0", "4503599627370495.5", "1e30", "-1e30", "null", "[1]", "\"7\""][dice.below(11)].to_string(),
                1 | 2 => format!("{}.0", dice.below(900)),
                _ => dice.below(900).to_string(),
            };
            t += &match field {
                0 => ["\"BF16\"", "\"F32\"", "\"\\u0046\\u0038\""][dice.below(3)].to_string(),
                1 => format!("[{}]", (0..dice.below(5)).map(|_| number(dice)).collect::<Vec<_>>().join(", ")),
                _ => {
                    let (a, b) = (number(dice), number(dice));
                    let (a, b) = match (a.parse::<u32>(), b.parse::<u32>()) {
                        (Ok(x), Ok(y)) if x > y && dice.below(30) != 0 => (b, a),
                        _ => (a, b),
                    };
                    let more = ["", ",3", ",{}"][dice.below(60).saturating_sub(57)];
                    if dice.below(60) == 0 { format!("[{a}]") } else { format!("[{a},{b}{more}]") }
                }
            };
        }
        t.push('}');
    }
    t + "}"
}

fn header_answers(dice: &mut Dice, headers: &[&[u8]]) -> [usize; 2] {
    let mut right = [0; 2];
    let mut check = |b: &[u8], avail: u64| {
        let (a, _) = both::compare(both::Part::SafetensorsHeader, b.len(), || safetensors::header_in_rust(b, avail).map(safetensors::Entries), || safetensors::header_in_rattle(b, avail).map(safetensors::Entries));
        right[a.is_ok() as usize] += 1;
    };
    for _ in 0..100_000 {
        let mut b = header_text(dice).into_bytes();
        check(&b, 890);
        let at = dice.below(b.len());
        b[at] = b"{}[]\",:0-.e\xff"[dice.below(12)];
        check(&b, 1000);
    }
    for t in ["", "[]", "{}", "1", "{\"a\":1}", "{\"a\":{}}", "{\"__metadata__\":3}", "{\"\":{\"dtype\":\"\",\"shape\":[],\"data_offsets\":[0,0]}}"] {
        check(t.as_bytes(), 0);
    }
    // more dimensions and more tensors than there is room for at first
    check(format!("{{\"a\":{{\"dtype\":\"x\",\"shape\":[{}1],\"data_offsets\":[0,1]}}}}", "1,".repeat(5000)).as_bytes(), 1);
    check(format!("{{{}\"b\":{{\"dtype\":\"\",\"shape\":[],\"data_offsets\":[0,0]}}}}", "\"\":{\"dtype\":\"\",\"shape\":[],\"data_offsets\":[0,0]},".repeat(5000)).as_bytes(), 1);
    for b in headers {
        check(b, u64::MAX);
        check(b, 1 << 20);
    }
    right
}

/// A chat request with a picture of `picture` bytes in it, if any.
fn chat(turns: usize, picture: usize, dice: &mut Dice) -> Vec<u8> {
    let mut t = String::from(r#"{"model":"m","temperature":0.7,"top_p":0.95,"max_tokens":2048,"stream":true,"messages":[{"role":"system","content":"You are a helpful assistant."}"#);
    for i in 0..turns {
        t += &format!(r#",{{"role":"{}","content":{}}}"#, ["user", "assistant"][i % 2], json::quote_json(&"The quick brown fox jumps over the lazy dog, and then it asks:\n\"why?\" ".repeat(1 + dice.below(8))));
    }
    if picture > 0 {
        t += &format!(r#",{{"role":"user","content":[{{"type":"image_url","image_url":{{"url":"data:image/png;base64,{}"}}}}]}}"#, base64::encode_in_rust(&dice.bytes(picture)));
    }
    (t + "]}").into_bytes()
}

/// The header of a safetensors file, or the whole of another one. Not what is larger than 256 MB.
fn read(path: &std::path::Path) -> Option<Vec<u8>> {
    use std::io::Read;
    let mut f = std::fs::File::open(path).ok()?;
    let mut n = f.metadata().ok()?.len();
    if path.extension()? == "safetensors" {
        let mut first = [0; 8];
        f.read_exact(&mut first).ok()?;
        n = u64::from_le_bytes(first);
    }
    let mut b = vec![0; usize::try_from(n).ok().filter(|&n| n < 256 << 20)?];
    f.read_exact(&mut b).ok()?;
    Some(b)
}

fn main() {
    let mut files = Vec::new();
    for arg in std::env::args_os().skip(1) {
        let path = std::path::PathBuf::from(arg);
        let mut all: Vec<_> = if path.is_dir() { std::fs::read_dir(&path).unwrap().map(|e| e.unwrap().path()).collect() } else { vec![path] };
        all.sort();
        files.extend(all.into_iter().filter(|p| p.extension().is_some_and(|e| e == "json" || e == "safetensors")).filter_map(|p| Some((read(&p)?, p))));
    }
    let mut dice = Dice(1207);
    println!("base64: {} texts", base64_answers(&mut dice));
    let texts: Vec<_> = files.iter().map(|f| f.0.clone()).collect();
    let [refused, right] = json_answers(&mut dice, &texts);
    println!("json: {right} texts parsed, {refused} refused, {} files", files.len());
    let headers: Vec<&[u8]> = files.iter().filter(|f| f.1.extension().is_some_and(|e| e == "safetensors")).map(|f| &*f.0).collect();
    let [refused, right] = header_answers(&mut dice, &headers);
    println!("safetensors headers: {right} read, {refused} refused, {} files", headers.len());
    println!("\n| Part | Bytes | Rust | Rattle | Rattle / Rust |\n|---|---|---|---|---|");
    for n in [30, 3_000, 300_000, 6_000_000] {
        let data = dice.bytes(n);
        let text = base64::encode_in_rust(&data);
        race("base64 encode", n, || drop(black_box(base64::encode_in_rust(black_box(&data)))), || drop(black_box(String::from_utf8(gaudium_rattle::files::base64::encode(black_box(&data))).unwrap())));
        race("base64 decode", text.len(), || drop(black_box(base64::decode_in_rust(black_box(&text)))), || drop(black_box(gaudium_rattle::files::base64::decode(black_box(text.as_bytes())))));
    }
    let json = |name: &str, b: &[u8]| race(name, b.len(), || drop(black_box(json::parse_in_rust(black_box(b)))), || drop(black_box(json::in_rattle::parse(black_box(b)))));
    json("json, chat of 2 turns", &chat(2, 0, &mut dice));
    json("json, chat of 40 turns", &chat(40, 0, &mut dice));
    json("json, chat with a picture", &chat(4, 1_000_000, &mut dice));
    for (b, path) in &files {
        json(&format!("json, {}", path.file_name().unwrap().to_string_lossy()), b);
    }
    let small = br#"{"a.weight":{"dtype":"BF16","shape":[2,2],"data_offsets":[0,8]}}"#;
    for b in std::iter::once(&small[..]).chain(headers) {
        race("safetensors header", b.len(), || drop(black_box(safetensors::header_in_rust(black_box(b), u64::MAX))), || drop(black_box(safetensors::header_in_rattle(black_box(b), u64::MAX))));
    }
    for b in [&b"1"[..], b"{\"a\":[1,2.5,\"b\"]}", br#"{"role":"user","content":"Hello!\nHow are you?","n":[1,2,3],"stream":true}"#] {
        json("json, small", b);
    }
    print!("\n{}", both::report());
}
