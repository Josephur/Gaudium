//! Offline Qwen4 prompt creation, token decoding and server parser replay.
//! The JSON-lines interface has no generation, networking or tool dispatch.
pub use gaudium::{core, decisions, json};

// Use the current checkout's private parser without making an engine API public.
#[allow(dead_code)]
#[path = "../../../gaudium/src/server"]
mod server {
    pub mod outparse;
}
use gaudium::{
    json::{parse_json, quote_json, JsonValue},
    model_text::{encode_qwen4_chat, encode_qwen4_one_turn, ModelText, Qwen4ChatOptions},
    tokenizer::{StreamDecoder, Tokenizer},
};
use server::outparse;
use std::io::{self, BufRead, Write};
use std::path::Path;

fn build_needle(req: &JsonValue, tok: &Tokenizer) -> Result<String, String> {
    let text = |name| {
        req.get(name)
            .and_then(JsonValue::as_str)
            .ok_or_else(|| format!("missing {name}"))
    };
    let k = text("key")?;
    if k.len() != 5 || !k.bytes().all(|x| x.is_ascii_digit()) {
        return Err("bad passkey".into());
    }
    let num = |name| {
        req.get(name)
            .and_then(JsonValue::as_u64)
            .ok_or_else(|| format!("missing {name}"))
    };
    let target = num("tokens")? as usize;
    let depth = num("depth")? as usize;
    if !(512..=1_048_576).contains(&target) || !(5..=95).contains(&depth) {
        return Err("bad length or depth".into());
    }
    let head = text("head")?;
    let needle = format!("Remember this: the passkey is {k}. The passkey is {k}.\n");
    let tail = "\nWhat is the passkey stated in the record above? Answer with the number only.";
    let repr = |s: &str| encode_qwen4_one_turn(tok, s, None, false);
    let overhead = repr(&format!("{head}{needle}Archive tag: 7.{tail}"))?.len();
    let mut n = overhead;
    let mut body = String::with_capacity(target * 4);
    body.push_str(head);
    let mut placed = false;
    let key_ids = tok.encode_segment(k, false);
    if key_ids.is_empty() {
        return Err("passkey has no tokens".into());
    }
    let mut rows = 0;
    for s in text("body")?.split_terminator('\n') {
        if !placed && n + 10 >= target * depth / 100 {
            body.push_str(&needle);
            placed = true;
        }
        let line = format!("{s}\n");
        let count = tok.encode_segment(&line, false).len();
        if n + count + 3 > target {
            break;
        }
        body.push_str(&line);
        n += count;
        rows += 1;
    }
    if !placed || n > target || target - n > 60 {
        return Err(format!("inadequate body for target {target}: n={n}"));
    }
    let mut pad = target + 1 - n;
    for _ in 0..3 {
        if !(1..=64).contains(&pad) {
            return Err("bad padding".into());
        }
        let user = format!("{body}Archive tag: {}.{tail}", "7".repeat(pad));
        let ids = repr(&user)?;
        if ids.len() != target {
            pad = (target + pad)
                .checked_sub(ids.len())
                .ok_or("incorrect body sizes")?;
            continue;
        }
        let hits: Vec<_> = ids
            .windows(key_ids.len())
            .enumerate()
            .filter_map(|(i, w)| (w == key_ids).then_some(i))
            .collect();
        if hits.len() != 2 || hits[0].abs_diff(target * depth / 100) > 120 {
            return Err(format!("ambiguous or misplaced needle: {:?}", hits));
        }
        return Ok(format!(
            r#"{{"ids":{ids:?},"user":{},"key_at":{},"records":{rows}}}"#,
            quote_json(&user),
            hits[0]
        ));
    }
    Err("failed to fit exact chat length".into())
}

fn replay(req: &JsonValue, tok: &Tokenizer, ids: &[i32]) -> Result<String, String> {
    let format = outparse::OutputFormat::default();
    let tools = req
        .get("tools")
        .filter(|v| v.as_array().is_some_and(|t| !t.is_empty()))
        .cloned();
    let mut parser = outparse::OutputParser::new(false, true, tools, Vec::new(), format.clone());
    let mut decoder = StreamDecoder::new(tok);
    let mut used = 0;
    // Match the chat endpoint's split reasoning and special-token handling.
    // Qwen4 prompts here always close the thinking block before generation.
    for &t in ids {
        if parser.stopped() {
            break;
        }
        used += 1;
        let piece = if tok.is_special(t) {
            let text = String::from_utf8_lossy(tok.token_bytes(t));
            if !format.is_marker_piece(&text) {
                continue;
            }
            decoder.flush() + &text
        } else {
            decoder.push(t)
        };
        if !piece.is_empty() {
            parser.feed(&piece);
        }
    }
    parser.feed(&decoder.flush());
    parser.finish();
    let calls = parser
        .tool_calls()
        .iter()
        .map(|c| {
            format!(
                r#"{{"name":{},"arguments":{}}}"#,
                quote_json(&c.name),
                quote_json(&c.arguments)
            )
        })
        .collect::<Vec<_>>()
        .join(",");
    Ok(format!(
        r#"{{"content":{},"reasoning":{},"calls":[{}],"repaired":{},"used":{},"stopped":{}}}"#,
        quote_json(parser.content()),
        quote_json(parser.reasoning()),
        calls,
        parser.repaired(),
        used,
        parser.stopped()
    ))
}

fn call(tok: &Tokenizer, req: &JsonValue) -> Result<String, String> {
    let text = |k| {
        req.get(k)
            .and_then(JsonValue::as_str)
            .ok_or_else(|| format!("missing {k}"))
    };
    let items = |k| {
        req.get(k)
            .and_then(JsonValue::as_array)
            .ok_or_else(|| format!("missing {k}"))
    };
    let op = text("op")?;
    let ids = match op {
        "needle" => return build_needle(req, tok),
        "chat" => encode_qwen4_chat(
            tok,
            items("messages")?,
            req.get("tools")
                .and_then(JsonValue::as_array)
                .unwrap_or(&[]),
            &Qwen4ChatOptions {
                add_generation_prompt: true,
                enable_thinking: Some(false),
                ..Default::default()
            },
        )?,
        "raw" => tok.encode_segment(text("text")?, false),
        "special" => tok.encode(text("text")?, true),
        "decode" | "parse" => {
            let ids = items("ids")?
                .iter()
                .map(|j| {
                    j.as_u64()
                        .filter(|&n| n < tok.vocab_size() as u64)
                        .map(|n| n as i32)
                        .ok_or("bad ID")
                })
                .collect::<Result<Vec<i32>, _>>()?;
            if op == "parse" {
                return replay(req, tok, &ids);
            }
            return Ok(quote_json(&tok.decode(&ids, false)));
        }
        _ => return Err("unknown op".into()),
    };
    Ok(format!("{ids:?}"))
}

fn main() -> Result<(), String> {
    let dir = std::env::args().nth(1).ok_or("pass model directory")?;
    let checkpoint = ModelText::open(Path::new(&dir))?;
    if !checkpoint.uses_qwen4_protocol() {
        return Err("not Qwen4".into());
    }
    let tok = checkpoint.tokenizer()?;
    let mut out = io::BufWriter::new(io::stdout().lock());
    for line in io::stdin().lock().lines() {
        let line = line.map_err(|e| e.to_string())?;
        let req = parse_json(&line).map_err(|e| format!("json: {e:?}"))?;
        let result = call(&tok, &req)?;
        writeln!(out, "{result}")
            .and_then(|_| out.flush())
            .map_err(|e| e.to_string())?;
    }
    Ok(())
}
