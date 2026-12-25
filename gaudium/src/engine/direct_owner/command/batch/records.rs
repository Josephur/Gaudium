//! Standalone batch records. The offline Sixlet tests compile these same
//! formatters without a device or checkpoint.

pub(super) fn live(lanes: u32, max_ctx: u64, paired: bool, hbm: [u64; 5]) -> String {
    let k = if paired { 3 } else { 0 };
    format!("[q4-batch] live lanes={lanes} max_ctx={max_ctx} draft_k={k} hbm_bytes={hbm:?}")
}

pub(super) fn lane(tag: &str, lane: usize, prompt: usize, generated: usize, times: [f64; 4]) -> String {
    let [ttft, prefill, decode, rate] = times;
    format!(
        "[{tag}-batch] lane={lane} prompt={prompt} generated={generated} ttft_ms={ttft:.3} prefill_tok_s={prefill:.3} decode_ms={decode:.3} decode_tok_s={rate:.3}"
    )
}

pub(super) fn reply(lane: usize, id_json: &str, step: u64, launches: u64, accepted: u64, drafted: u64, eos: bool) -> String {
    format!("[q4-batch] reply lane={lane} launches={launches} draft_acc={accepted}/{drafted} step={step} eos={eos} id={id_json}")
}

pub(super) fn summary(tag: &str, completed: usize, steps: u64, prompt: u64, generated: u64, wall_ms: f64) -> String {
    let seconds = (wall_ms / 1000.).max(1e-6);
    let gen_tps = generated as f64 / seconds;
    let tot_tps = (prompt + generated) as f64 / seconds;
    let per_step = if steps == 0 { 0. } else { wall_ms / steps as f64 };
    format!(
        "[{tag}-batch] DONE: completed={completed} steps={steps} ({per_step:.2} ms/step) prompt_tok={prompt} gen_tok={generated} wall={wall_ms:.1}ms gen_tps={gen_tps:.1} tok/s total_tps={tot_tps:.1} tok/s"
    )
}
