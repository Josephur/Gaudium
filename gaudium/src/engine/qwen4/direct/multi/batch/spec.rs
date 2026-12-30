//! The command for pairs of requests with drafts, from a JSONL file.
//!
//! Paired JSONL admission. The live lanes own both the target and the drafter.
use super::{Batch, VOCAB};
use crate::engine::shared::spec::{SpecConfig, SpecMethod};
use std::fs::File;
use std::io::{BufRead, BufReader};
use std::path::PathBuf;

/// Lanes of a paired batch, and the positions each has.
const LANES: usize = 2;
const MAX_CTX: u64 = crate::engine::qwen4::KV_CHUNK;

mod cli;
use cli::{parse_spec_jsonl_line, validate_cli, validate_requests};

pub(super) struct SpecCliArgs {
    pub batch: Batch,
    pub draft_model: Option<PathBuf>,
    pub draft_k: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct SpecRequest {
    pub id: String,
    pub prompt: Vec<i32>,
    pub max_new: u64,
}

pub(super) fn run_cli(args: SpecCliArgs) -> std::result::Result<(), String> {
    let spec = validate_cli(&args)?;
    let mut batch = args.batch;
    batch.paired = true;
    let (mut cfg, _) = batch.config()?;
    cfg.spec = Some(spec);
    let mut reqs: Vec<SpecRequest> = Vec::new();
    if let Some(ref p) = batch.prompts {
        let f = File::open(p).map_err(|e| format!("open {}: {e}", p.display()))?;
        for (idx, line) in BufReader::new(f).lines().enumerate() {
            let line = line.map_err(|e| e.to_string())?;
            if line.trim().is_empty() {
                continue;
            }
            reqs.push(parse_spec_jsonl_line(&line, idx, batch.params.max_new)?);
        }
    } else {
        for r in 0..LANES {
            reqs.push(SpecRequest {
                id: format!("bench_{r}"),
                prompt: super::BENCH.to_vec(),
                max_new: batch.params.max_new,
            });
        }
    }
    validate_requests(&reqs)?;

    let requests = reqs.into_iter().map(|req| (req.id, req.prompt, req.max_new)).collect();
    super::run_lanes(batch, cfg, requests)
}

#[cfg(test)]
mod tests;
