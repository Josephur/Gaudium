//! Standalone Direct batch input and output. The device owners keep their
//! own admission and scheduling rules.
pub(in crate::engine) mod batch;
use crate::dfusion::BatchTeacher;
use crate::engine::GenReport;
use crate::json::{parse_json, quote_json};
use crate::tokenizer::Tokenizer;
use std::{fs::File, io::Write, path::Path};

// TODO(rusty-bends-overhaul): an input ID must fit the target vocabulary
// before narrowing. Only a runner with a tokenizer can admit text.
pub(in crate::engine) fn prompt(
    line: &str,
    idx: usize,
    default_max_new: u64,
    vocab: u64,
    max_ctx: u64,
    tokenizer: Option<&Tokenizer>,
) -> Result<(String, Vec<i32>, u64), String> {
    let line = line.trim();
    let encode = |text: &str| {
        let tok = tokenizer.ok_or_else(|| format!("line {idx}: expected prompt_ids"))?;
        Ok::<_, String>(tok.encode(text, true))
    };
    let mut id = format!("req_{idx}");
    let mut max_new = default_max_new;
    let ids = if tokenizer.is_some() && !line.starts_with('{') {
        encode(line)?
    } else {
        let v = parse_json(line).map_err(|e| format!("line {idx}: {e}"))?;
        for (field, _) in v.as_object().ok_or_else(|| format!("line {idx}: expected a batch object"))? {
            if !matches!(field.as_str(), "id" | "prompt_ids" | "prompt" | "max_new") {
                return Err(format!("line {idx}: unsupported batch field {field}"));
            }
        }
        if let Some(value) = v.get("id") {
            id = value
                .as_str()
                .ok_or_else(|| format!("line {idx}: expected a string id"))?
                .into();
        }
        if let Some(value) = v.get("max_new") {
            max_new = value
                .as_u64()
                .ok_or_else(|| format!("line {idx}: invalid max_new"))?;
        }
        match (v.get("prompt_ids"), v.get("prompt")) {
            (Some(tokens), None) => {
                let arr = tokens
                    .as_array()
                    .ok_or_else(|| format!("line {idx}: expected prompt_ids array"))?;
                if arr.len() as u64 > max_ctx {
                    return Err(format!("line {idx}: oversized batch prompt"));
                }
                arr.iter()
                    .map(|item| {
                        item.as_u64()
                            .filter(|&n| n < vocab)
                            .and_then(|n| i32::try_from(n).ok())
                            .ok_or_else(|| format!("line {idx}: invalid prompt_id"))
                    })
                    .collect::<Result<Vec<_>, _>>()?
            }
            (None, Some(text)) => encode(
                text.as_str()
                    .ok_or_else(|| format!("line {idx}: invalid prompt"))?,
            )?,
            _ => return Err(format!("line {idx}: expected exactly one prompt")),
        }
    };
    if max_new == 0
        || ids.is_empty()
        || ids.len() as u64 > max_ctx
        || ids.iter().any(|&n| n < 0 || n as u64 >= vocab)
    {
        return Err(format!("line {idx}: invalid batch prompt or reply limit"));
    }
    Ok((id, ids, max_new))
}

/// Token-only output in completion order.
pub(in crate::engine) fn write_jsonl_result(
    writer: &mut impl Write,
    id: &str,
    prompt_tokens: usize,
    generated: &[i32],
    stopped_by_eos: bool,
) -> std::io::Result<()> {
    let ids: Vec<_> = generated.iter().map(i32::to_string).collect();
    writeln!(
        writer,
        "{{\"id\":{},\"prompt_tokens\":{prompt_tokens},\"generated_ids\":[{}],\"stopped_by_eos\":{stopped_by_eos}}}",
        quote_json(id),
        ids.join(","),
    )?;
    writer.flush()
}

pub(in crate::engine) struct Replies<'a> {
    teacher: Option<&'a BatchTeacher>,
    out: Option<File>,
    pending: Vec<Option<(String, Vec<i32>)>>,
}

impl<'a> Replies<'a> {
    pub(in crate::engine) fn new(
        lanes: usize,
        teacher: Option<&'a BatchTeacher>,
        path: Option<&Path>,
    ) -> Result<Self, String> {
        let out = path.map(|p| BatchTeacher::output(teacher, p)).transpose()?;
        Ok(Self {
            teacher,
            out,
            pending: vec![None; lanes],
        })
    }

    pub(in crate::engine) fn vacant(&self, lane: usize) -> bool {
        self.pending.get(lane).is_some_and(Option::is_none)
    }

    pub(in crate::engine) fn empty(&self) -> bool {
        self.pending.iter().all(Option::is_none)
    }

    // TODO(rusty-bends-overhaul): one active request per slot, completed
    // exactly once. Keep only a permitted prompt tail for its own reply.
    pub(in crate::engine) fn assign(
        &mut self,
        lane: usize,
        id: String,
        prompt: &[i32],
    ) -> Result<(), String> {
        let slot = self
            .pending
            .get_mut(lane)
            .filter(|slot| slot.is_none())
            .ok_or("Direct batch requires a vacant lane")?;
        let tail = self
            .teacher
            .map(|t| t.prompt(prompt, |x| x))
            .unwrap_or_default();
        *slot = Some((id, tail));
        Ok(())
    }

    pub(in crate::engine) fn complete(
        &mut self,
        lane: usize,
        report: &GenReport,
    ) -> Result<String, String> {
        // TODO(rusty-bends-overhaul): no cancelled lane can be recorded as a finished answer.
        if report.stopped_by_cancel {
            return Err("stop requested during Direct batch".into());
        }
        let (id, tail) = self
            .pending
            .get_mut(lane)
            .and_then(Option::take)
            .ok_or("Direct batch completed an unassigned lane")?;
        if let Some(t) = self.teacher {
            t.observe(&tail, &report.generated_tokens);
        }
        if let Some(f) = &mut self.out {
            write_jsonl_result(
                f,
                &id,
                report.prompt_tokens,
                &report.generated_tokens,
                report.stopped_by_eos,
            )
            .map_err(|e| e.to_string())?;
        }
        Ok(id)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tokenizer::test_tokenizer;

    #[test]
    fn batch_input_distinguishes_text_from_token_arrays_and_preserves_escapes() {
        let tok = test_tokenizer(&[]);
        let line = r#"{"id":"a\\b\n\"","prompt":"two\nlines","max_new":3}"#;
        let (id, tokens, n) = prompt(line, 6, 8, 256, 128, Some(&tok)).unwrap();
        assert_eq!(id, "a\\b\n\"");
        assert_eq!(tokens, tok.encode("two\nlines", true));
        assert_eq!(n, 3);
        let raw = prompt("two lines", 7, 8, 256, 128, Some(&tok)).unwrap();
        assert_eq!(raw, ("req_7".into(), tok.encode("two lines", true), 8));
        assert!(prompt(line, 0, 8, 256, 128, None).is_err());
        for bad in [
            r#"{"prompt_ids": ] [}"#,
            r#"{"prompt_ids":[1],"max_new":0}"#,
            r#"{"prompt":"a","prompt_ids":[2]}"#,
            r#"{"prompt_ids":[3.5]}"#,
            r#"{"prompt_ids":[3],"temperature":0.5}"#,
            r#"{"prompt_ids":[4294967297]}"#,
        ] {
            assert!(prompt(bad, 0, 8, 256, 128, Some(&tok)).is_err());
        }
        let mut out = Vec::new();
        write_jsonl_result(&mut out, &id, tokens.len(), &[4, 5], false).unwrap();
        let text = std::str::from_utf8(&out).unwrap();
        assert_eq!(text.lines().count(), 1);
        let row = parse_json(text).unwrap();
        assert_eq!(row.get("id").unwrap().as_str(), Some(id.as_str()));
    }

    #[test]
    fn a_reply_releases_only_its_lane_and_cannot_repeat() {
        let mut replies = Replies::new(2, None, None).unwrap();
        let report = GenReport::default();
        assert!(replies.assign(2, "bad".into(), &[1]).is_err());
        replies.assign(0, "a".into(), &[2]).unwrap();
        replies.assign(1, "b".into(), &[3]).unwrap();
        assert!(replies.assign(0, "duplicate".into(), &[4]).is_err());
        replies.complete(1, &report).unwrap();
        assert!(replies.complete(1, &report).is_err());
        assert!(replies.vacant(1) && !replies.vacant(0));
        replies.assign(1, "c".into(), &[5]).unwrap();
        assert_eq!(replies.pending[0], Some(("a".into(), vec![])));
        assert_eq!(replies.pending[1], Some(("c".into(), vec![])));
        replies.complete(0, &report).unwrap();
        replies.complete(1, &report).unwrap();
        assert!(replies.empty());
    }
}
