//! Reads the reference and says how far a result is from it.

use super::*;

pub(super) struct DiffStats {
    pub(super) cos: f64,
    pub(super) max_abs: f32,
    pub(super) rel_l2: f64,
    pub(super) nans: usize,
}

pub(super) fn compare_f32(got: &[f32], want: &[f32]) -> Result<DiffStats, String> {
    if got.len() != want.len() {
        return Err(format!("compare len mismatch: got {} != want {}", got.len(), want.len()));
    }
    let mut dot = 0.0f64;
    let mut ng = 0.0f64;
    let mut nw = 0.0f64;
    let mut diff_sq = 0.0f64;
    let mut max_abs = 0.0f32;
    let mut nans = 0usize;
    for (&g, &w) in got.iter().zip(want) {
        if !g.is_finite() {
            nans += 1;
            continue;
        }
        let d = (g - w).abs();
        max_abs = max_abs.max(d);
        let gf = f64::from(g);
        let wf = f64::from(w);
        dot += gf * wf;
        ng += gf * gf;
        nw += wf * wf;
        diff_sq += (gf - wf) * (gf - wf);
    }
    let cos = if ng > 0.0 && nw > 0.0 { dot / (ng * nw).sqrt() } else { 0.0 };
    let rel_l2 = if nw > 0.0 { (diff_sq / nw).sqrt() } else { diff_sq.sqrt() };
    Ok(DiffStats { cos, max_abs, rel_l2, nans })
}

pub(super) fn top_k_ids(logits: &[f32], k: usize) -> Vec<(i32, f32)> {
    let mut v: Vec<(usize, f32)> = logits.iter().copied().enumerate().collect();
    v.sort_by(|a, b| b.1.total_cmp(&a.1));
    v.into_iter().take(k).map(|(i, s)| (i as i32, s)).collect()
}

pub(in crate::engine::nemochonk::cards::direct_stage) fn read_meta_prompt_tokens(ref_dir: &Path) -> Result<(Vec<i32>, Vec<i32>), String> {
    let raw = std::fs::read_to_string(ref_dir.join("meta.json"))
        .map_err(|e| format!("read {}/meta.json: {e}", ref_dir.display()))?;
    let val = parse_json(&raw).map_err(|e| format!("parse meta.json: {e}"))?;
    let parse_arr = |key: &str| -> Result<Option<Vec<i32>>, String> {
        let Some(JsonValue::Array(items)) = val.get(key) else {
            return Ok(None);
        };
        let mut out = Vec::with_capacity(items.len());
        for v in items {
            match v {
                JsonValue::Int(i) => out.push(*i as i32),
                JsonValue::Float(f) => out.push(*f as i32),
                _ => return Err(format!("non-integer in meta.json.{key}")),
            }
        }
        Ok(Some(out))
    };
    let prompt = parse_arr("prompt_tokens")?.unwrap_or_default();
    if prompt.is_empty() {
        return Err(format!("{}/meta.json missing prompt_tokens", ref_dir.display()));
    }
    let greedy = match parse_arr("generated_tokens")? {
        Some(v) if !v.is_empty() => v,
        _ => match parse_arr("greedy_continuation")? {
            Some(v) if !v.is_empty() => v,
            _ => {
                return Err(format!(
                    "{}/meta.json missing non-empty generated_tokens (refusing empty comparison)",
                    ref_dir.display()
                ));
            }
        },
    };
    Ok((prompt, greedy))
}
