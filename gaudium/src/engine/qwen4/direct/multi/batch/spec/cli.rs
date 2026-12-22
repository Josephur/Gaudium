//! Validate the fixed greedy mode and all requests before acquiring the card.
use super::{SpecCliArgs, SpecRequest, ValidatedCli, LANES, MAX_CTX, VOCAB};

// TODO(rusty-bends-overhaul): Refuse every non-B2, non-4096, sampled, seeded or non-K3
// draft invocation before touching files or opening the device.
pub(super) fn validate_cli(args: SpecCliArgs) -> std::result::Result<ValidatedCli, String> {
    let draft_model = match args.draft_model {
        Some(p) if !p.as_os_str().is_empty() => p,
        Some(_) => return Err("--q4-direct-batch --draft-model path must be non-empty".into()),
        None => return Err("--q4-direct-batch --draft-k requires --draft-model <dir>".into()),
    };
    match args.draft_k.as_deref() {
        Some("3") => {}
        Some(other) => {
            return Err(format!(
                "--q4-direct-batch speculative mode supports only --draft-k 3, got {other}"
            ));
        }
        None => {
            return Err(
                "--q4-direct-batch with --draft-model requires explicit --draft-k 3 (only fixed K=3 is supported)"
                    .into(),
            );
        }
    }
    if args.lanes != LANES as u32 {
        return Err(format!(
            "--q4-direct-batch speculative mode requires --lanes {LANES}, got {}",
            args.lanes
        ));
    }
    if args.max_ctx != MAX_CTX {
        return Err(format!(
            "--q4-direct-batch speculative mode requires --max-ctx {MAX_CTX}, got {}",
            args.max_ctx
        ));
    }
    if !args.temperature.is_finite()
        || args.temperature != 0.0
        || args.top_k != 0
        || !args.top_p.is_finite()
        || args.top_p != 1.0
    {
        return Err(format!(
            "--q4-direct-batch speculative mode is greedy-only (requires temperature=0, top_k=0, top_p=1; got temp={}, top_k={}, top_p={})",
            args.temperature, args.top_k, args.top_p
        ));
    }
    if args.seed.is_some() {
        return Err("--seed is unsupported for paired greedy Qwen4 DFlash2".into());
    }
    if args.max_new == 0 {
        return Err("--q4-direct-batch speculative mode requires --max-new >= 1".into());
    }
    let model_dir = args
        .model_dir
        .filter(|p| !p.as_os_str().is_empty())
        .ok_or("--q4-direct-batch requires --model <dir>")?;
    let kernels_dir = args
        .kernels_dir
        .filter(|p| !p.as_os_str().is_empty())
        .ok_or("--q4-direct-batch requires --kernels <dir>")?;
    let h6_path = args
        .h6_path
        .filter(|p| !p.as_os_str().is_empty())
        .ok_or("--q4-direct-batch requires --h6 <path>")?;
    Ok(ValidatedCli {
        model_dir,
        kernels_dir,
        h6_path,
        draft_model,
        prompts_path: args.prompts_path,
        out_path: args.out_path,
        max_new: args.max_new,
        stop_on_eos: args.stop_on_eos,
    })
}

pub(super) fn parse_spec_jsonl_line(
    line: &str,
    idx: usize,
    default_max_new: u64,
) -> std::result::Result<SpecRequest, String> {
    let v = crate::json::parse_json(line).map_err(|e| format!("line {idx}: {e}"))?;
    // Reject misspelled and unsupported controls before the first session.
    let entries = v
        .as_object()
        .ok_or_else(|| format!("line {idx}: expected an object"))?;
    let mut seen = std::collections::BTreeSet::new();
    for (field, _) in entries {
        if !matches!(
            field.as_str(),
            "id" | "prompt_ids"
                | "max_new"
                | "temperature"
                | "top_k"
                | "top_p"
                | "draft_k"
                | "spec_k"
        ) {
            return Err(format!(
                "line {idx}: unsupported speculative B=2 field {field}"
            ));
        }
        if !seen.insert(field) {
            return Err(format!(
                "line {idx}: repeated speculative B=2 field {field}"
            ));
        }
    }
    if let Some(t) = v.get("temperature") {
        let Some(f) = t.as_f64() else {
            return Err(format!("line {idx}: invalid temperature"));
        };
        if !f.is_finite() || f != 0.0 {
            return Err(format!(
                "line {idx}: speculative B=2 mode is greedy-only (temperature={f})"
            ));
        }
    }
    if let Some(tk) = v.get("top_k") {
        if tk.as_i64() != Some(0) {
            return Err(format!("line {idx}: speculative B=2 mode refuses top_k"));
        }
    }
    if let Some(tp) = v.get("top_p") {
        let Some(f) = tp.as_f64() else {
            return Err(format!("line {idx}: invalid top_p"));
        };
        if !f.is_finite() || f != 1.0 {
            return Err(format!(
                "line {idx}: speculative B=2 mode refuses top_p={f}"
            ));
        }
    }
    for field in ["draft_k", "spec_k"] {
        if v.get(field).is_some_and(|k| k.as_i64() != Some(3)) {
            return Err(format!(
                "line {idx}: speculative B=2 mode supports only K=3"
            ));
        }
    }
    let id = match v.get("id") {
        None => format!("req_{idx}"),
        Some(raw) => raw
            .as_str()
            .ok_or_else(|| format!("line {idx}: expected string id"))?
            .to_owned(),
    };
    let arr = v
        .get("prompt_ids")
        .and_then(|x| x.as_array())
        .ok_or_else(|| format!("line {idx}: missing prompt_ids"))?;
    let mut prompt = Vec::with_capacity(arr.len());
    for item in arr {
        let tok = item
            .as_i64()
            .and_then(|n| i32::try_from(n).ok())
            .filter(|&n| (0..VOCAB as i32).contains(&n))
            .ok_or_else(|| format!("line {idx}: invalid prompt_id"))?;
        prompt.push(tok);
    }
    let max_new = match v.get("max_new") {
        Some(raw) => {
            let n = raw
                .as_i64()
                .ok_or_else(|| format!("line {idx}: invalid max_new"))?;
            if n <= 0 {
                return Err(format!("line {idx}: max_new must be >= 1, got {n}"));
            }
            n as u64
        }
        None => default_max_new,
    };
    Ok(SpecRequest {
        id,
        prompt,
        max_new,
    })
}

// TODO(rusty-bends-overhaul): Require matched B=2 pairs with no lone/odd/padded
// short remainder, nonempty in-vocab prompts within 4096, and positive max_new.
pub(super) fn validate_requests(reqs: &[SpecRequest]) -> std::result::Result<(), String> {
    if reqs.is_empty() {
        return Err("speculative B=2 batch requires at least 2 requests (got 0)".into());
    }
    if !reqs.len().is_multiple_of(LANES) {
        return Err(format!(
            "speculative B=2 batch requires an even number of requests (matched pairs, no lone/odd/padded remainder), got {}",
            reqs.len()
        ));
    }
    for (idx, req) in reqs.iter().enumerate() {
        if req.prompt.is_empty() || req.prompt.len() > MAX_CTX as usize {
            return Err(format!(
                "request {idx} ({}) prompt length {} outside 1..={MAX_CTX}",
                req.id,
                req.prompt.len()
            ));
        }
        if req.max_new == 0 {
            return Err(format!("request {idx} ({}) requires max_new >= 1", req.id));
        }
        if req.prompt.iter().any(|&t| !(0..VOCAB as i32).contains(&t)) {
            return Err(format!(
                "request {idx} ({}) contains token outside 0..{VOCAB}",
                req.id
            ));
        }
    }
    Ok(())
}
