//! Standalone 32-bit CPU reference runner for NemoChonk (Mistral 5).
//!
//! Runs exact `f32` prefill, greedy decode, optional MTP drafting, and optional vision encoding
//! directly from a checkpoint directory and saves `.npy` tensors plus `meta.json` summaries.

use std::fs;
use std::path::{Path, PathBuf};
use std::time::Instant;

use gaudium::engine::nemochonk::reference::dump::{read_npy_f32, write_npy_f32, write_npy_i32};
use gaudium::engine::nemochonk::reference::{
    argmax_f32, topk_logits, BlockTrace, CpuRefModel, CpuRefState,
};
use gaudium::json::quote_json;

struct PromptArg {
    name: String,
    tokens: Vec<i32>,
}

struct VisionArg {
    name: String,
    npy_path: PathBuf,
    height: usize,
    width: usize,
}

fn save_block_traces(
    dir: &Path,
    prefix: &str,
    t_count: usize,
    dim: usize,
    num_streams: usize,
    top_k_exp: usize,
    blocks: &[BlockTrace],
) -> Result<(), String> {
    for b in blocks {
        let bp = format!("{prefix}_block_{:02}", b.block_idx);
        write_npy_f32(
            &dir.join(format!("{bp}_streams_out.npy")),
            &[t_count, num_streams, dim],
            &b.streams_out,
        )?;
        write_npy_f32(
            &dir.join(format!("{bp}_mixer_out.npy")),
            &[t_count, dim],
            &b.mixer_out,
        )?;
        if let Some(ffn) = &b.ffn_out {
            write_npy_f32(&dir.join(format!("{bp}_ffn_out.npy")), &[t_count, dim], ffn)?;
        }
        if let Some(routed) = &b.routed_out {
            write_npy_f32(
                &dir.join(format!("{bp}_routed_out.npy")),
                &[t_count, dim],
                routed,
            )?;
        }
        if let Some(shared) = &b.shared_out {
            write_npy_f32(
                &dir.join(format!("{bp}_shared_out.npy")),
                &[t_count, dim],
                shared,
            )?;
        }
        if let Some(ri) = &b.router_indices {
            write_npy_i32(
                &dir.join(format!("{bp}_router_indices.npy")),
                &[t_count, top_k_exp],
                ri,
            )?;
        }
        if let Some(rw) = &b.router_weights {
            write_npy_f32(
                &dir.join(format!("{bp}_router_weights.npy")),
                &[t_count, top_k_exp],
                rw,
            )?;
        }
        if let Some(sc) = &b.indexer_scores {
            write_npy_f32(
                &dir.join(format!("{bp}_indexer_scores.npy")),
                &[t_count, b.total_seq_len],
                sc,
            )?;
        }
        if let Some(sp) = &b.sparse_indices {
            write_npy_i32(
                &dir.join(format!("{bp}_sparse_indices.npy")),
                &[t_count, b.sparse_k_eff],
                sp,
            )?;
        }
    }
    Ok(())
}

fn format_topk_json(pairs: &[(usize, f32)]) -> String {
    let items: Vec<String> = pairs
        .iter()
        .map(|&(id, v)| format!("[{id},{v:.6}]"))
        .collect();
    format!("[{}]", items.join(","))
}

fn main() -> Result<(), String> {
    let args: Vec<String> = std::env::args().collect();
    let mut model_dir: Option<PathBuf> = None;
    let mut out_dir: Option<PathBuf> = None;
    let mut prompts: Vec<PromptArg> = Vec::new();
    let mut visions: Vec<VisionArg> = Vec::new();
    let mut max_new_tokens: usize = 16;
    let mut dump_decode_steps: usize = 2;
    let mut threads: usize = 24;
    let mut run_mtp = false;
    let mut fp8_kv = false;

    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--model-dir" => {
                i += 1;
                model_dir = Some(PathBuf::from(args.get(i).ok_or("--model-dir needs value")?));
            }
            "--out-dir" => {
                i += 1;
                out_dir = Some(PathBuf::from(args.get(i).ok_or("--out-dir needs value")?));
            }
            "--prompt" => {
                i += 1;
                let raw = args.get(i).ok_or("--prompt needs name=id1,id2,...")?;
                let (name, ids_s) = raw
                    .split_once('=')
                    .ok_or("--prompt format: name=id1,id2,...")?;
                let tokens: Vec<i32> = ids_s
                    .split(',')
                    .filter(|s| !s.is_empty())
                    .map(|s| s.trim().parse::<i32>().map_err(|e| format!("bad id {s}: {e}")))
                    .collect::<Result<_, _>>()?;
                prompts.push(PromptArg {
                    name: name.to_owned(),
                    tokens,
                });
            }
            "--vision" => {
                i += 1;
                let raw = args.get(i).ok_or("--vision needs name=path.npy:HxW")?;
                let (name, rest) = raw
                    .split_once('=')
                    .ok_or("--vision format: name=path.npy:HxW")?;
                let (path_s, hw) = rest
                    .rsplit_once(':')
                    .ok_or("--vision format: name=path.npy:HxW")?;
                let (hs, ws) = hw.split_once('x').ok_or("--vision HxW")?;
                visions.push(VisionArg {
                    name: name.to_owned(),
                    npy_path: PathBuf::from(path_s),
                    height: hs.parse().map_err(|_| "bad H")?,
                    width: ws.parse().map_err(|_| "bad W")?,
                });
            }
            "--max-new-tokens" => {
                i += 1;
                max_new_tokens = args.get(i).ok_or("--max-new-tokens")?.parse().map_err(|_| "bad int")?;
            }
            "--dump-decode-steps" => {
                i += 1;
                dump_decode_steps = args.get(i).ok_or("--dump-decode-steps")?.parse().map_err(|_| "bad int")?;
            }
            "--threads" => {
                i += 1;
                threads = args.get(i).ok_or("--threads")?.parse().map_err(|_| "bad int")?;
            }
            "--mtp" => {
                run_mtp = true;
            }
            "--fp8-kv" => {
                fp8_kv = true;
            }
            other => return Err(format!("unknown argument {other}")),
        }
        i += 1;
    }

    let model_dir = model_dir.ok_or("missing --model-dir")?;
    let out_dir = out_dir.ok_or("missing --out-dir")?;
    fs::create_dir_all(&out_dir).map_err(|e| format!("mkdir {}: {e}", out_dir.display()))?;

    let t0 = Instant::now();
    eprintln!(
        "[nemo-ref] opening {} (threads={threads}, fp8_kv={fp8_kv})...",
        model_dir.display()
    );
    let model = CpuRefModel::open(&model_dir, threads)?.with_fp8_kv_cache(fp8_kv);
    let dim = model.spec.dim as usize;
    let num_streams = model.spec.wide_residual.num_residuals as usize;
    let top_k_exp = model.spec.moe.num_experts_per_tok as usize;
    let vocab = model.spec.vocab_size as usize;
    eprintln!(
        "[nemo-ref] loaded spec in {:.2}s: dim={dim}, blocks={} ({} GDP, {} MQA, {} dense, {} MoE), shards={}",
        t0.elapsed().as_secs_f64(),
        model.spec.num_blocks,
        model.spec.num_gdp_blocks(),
        model.spec.num_sparse_mqa_blocks(),
        model.spec.num_dense_ffn_blocks(),
        model.spec.num_moe_blocks(),
        model.spec.shards.len(),
    );

    // Run text prompts.
    for p in &prompts {
        let p_dir = out_dir.join(&p.name);
        fs::create_dir_all(&p_dir).map_err(|e| format!("mkdir {}: {e}", p_dir.display()))?;
        let pt0 = Instant::now();
        eprintln!(
            "[nemo-ref] prompt {:?}: {} tokens, max_new={max_new_tokens}, mtp={run_mtp}",
            p.name,
            p.tokens.len()
        );

        let mut state = CpuRefState::new(&model.spec)?;
        let pre = model.forward_tokens(&p.tokens, &mut state, true, false)?;
        let pre_sec = pt0.elapsed().as_secs_f64();
        let t_len = p.tokens.len();

        write_npy_f32(&p_dir.join("prefill_embed.npy"), &[t_len, dim], &pre.embed)?;
        write_npy_f32(
            &p_dir.join("prefill_final_hidden.npy"),
            &[t_len, dim],
            &pre.final_hidden,
        )?;
        write_npy_f32(&p_dir.join("prefill_last_logits.npy"), &[vocab], &pre.logits)?;
        save_block_traces(
            &p_dir,
            "prefill",
            t_len,
            dim,
            num_streams,
            top_k_exp,
            &pre.blocks,
        )?;

        let first_tok = argmax_f32(&pre.logits) as i32;
        let pre_top16 = topk_logits(&pre.logits, 16);
        eprintln!(
            "[nemo-ref]   prefill done in {pre_sec:.2}s -> first_tok={first_tok} (top1={:.4})",
            pre_top16[0].1
        );

        // Optional MTP draft right after prefill (cloned state so MTP does not alter trunk).
        let mut mtp_meta_items = Vec::new();
        if run_mtp && model.spec.mtp.is_some() {
            let mt0 = Instant::now();
            let mtp_traces = model.forward_mtp_draft(
                &p.tokens,
                &pre.final_hidden,
                first_tok,
                &pre.final_hidden[(t_len - 1) * dim..t_len * dim],
                &mut state,
            )?;
            eprintln!(
                "[nemo-ref]   MTP depth={} done in {:.2}s -> drafts={:?}",
                mtp_traces.len(),
                mt0.elapsed().as_secs_f64(),
                mtp_traces.iter().map(|m| m.predicted_token).collect::<Vec<_>>()
            );
            for m in &mtp_traces {
                let d = m.depth_idx;
                write_npy_f32(&p_dir.join(format!("mtp_d{d}_hidden.npy")), &[dim], &m.hidden_out)?;
                write_npy_i32(
                    &p_dir.join(format!("mtp_d{d}_router_indices.npy")),
                    &[top_k_exp],
                    &m.router_indices,
                )?;
                write_npy_f32(
                    &p_dir.join(format!("mtp_d{d}_router_weights.npy")),
                    &[top_k_exp],
                    &m.router_weights,
                )?;
                write_npy_i32(
                    &p_dir.join(format!("mtp_d{d}_sparse_indices.npy")),
                    &[m.sparse_indices.len()],
                    &m.sparse_indices,
                )?;
                write_npy_f32(&p_dir.join(format!("mtp_d{d}_logits.npy")), &[vocab], &m.logits)?;
                let top8 = topk_logits(&m.logits, 8);
                mtp_meta_items.push(format!(
                    "{{\"depth\":{d},\"input_token\":{},\"predicted_token\":{},\"top8\":{}}}",
                    m.input_token,
                    m.predicted_token,
                    format_topk_json(&top8)
                ));
            }
        }

        // Greedy continuation decode steps.
        let mut generated = vec![first_tok];
        let mut step_top16_json = vec![format_topk_json(&pre_top16)];
        let mut cur_tok = first_tok;
        for step in 0..max_new_tokens.saturating_sub(1) {
            if cur_tok == 2 {
                // Mistral </s> EOS token id = 2
                break;
            }
            let record = step < dump_decode_steps;
            let st0 = Instant::now();
            let tr = model.forward_tokens(&[cur_tok], &mut state, record, false)?;
            let next_tok = argmax_f32(&tr.logits) as i32;
            let top16 = topk_logits(&tr.logits, 16);
            eprintln!(
                "[nemo-ref]   decode step {step:02} (in={cur_tok}) -> out={next_tok} (top1={:.4}) in {:.2}s",
                top16[0].1,
                st0.elapsed().as_secs_f64()
            );
            if record {
                write_npy_f32(
                    &p_dir.join(format!("decode_{step:02}_final_hidden.npy")),
                    &[1, dim],
                    &tr.final_hidden,
                )?;
                write_npy_f32(
                    &p_dir.join(format!("decode_{step:02}_logits.npy")),
                    &[vocab],
                    &tr.logits,
                )?;
                save_block_traces(
                    &p_dir,
                    &format!("decode_{step:02}"),
                    1,
                    dim,
                    num_streams,
                    top_k_exp,
                    &tr.blocks,
                )?;
            }
            generated.push(next_tok);
            step_top16_json.push(format_topk_json(&top16));
            cur_tok = next_tok;
        }

        let prompt_ids_s: Vec<String> = p.tokens.iter().map(|x| x.to_string()).collect();
        let gen_ids_s: Vec<String> = generated.iter().map(|x| x.to_string()).collect();
        let meta = format!(
            "{{\n  \"name\": {},\n  \"dim\": {dim},\n  \"num_blocks\": {},\n  \"num_residuals\": {num_streams},\n  \"vocab_size\": {vocab},\n  \"fp8_kv_cache\": {fp8_kv},\n  \"prompt_tokens\": [{}],\n  \"generated_tokens\": [{}],\n  \"dump_decode_steps\": {dump_decode_steps},\n  \"step_top16\": [{}],\n  \"mtp\": [{}],\n  \"elapsed_sec\": {:.3}\n}}\n",
            quote_json(&p.name),
            model.spec.num_blocks,
            prompt_ids_s.join(", "),
            gen_ids_s.join(", "),
            step_top16_json.join(", "),
            mtp_meta_items.join(", "),
            pt0.elapsed().as_secs_f64()
        );
        fs::write(p_dir.join("meta.json"), meta)
            .map_err(|e| format!("write meta.json: {e}"))?;
    }

    // Optional vision reference runs.
    if !visions.is_empty() {
        let v_dir = out_dir.join("vision");
        fs::create_dir_all(&v_dir).map_err(|e| format!("mkdir {}: {e}", v_dir.display()))?;
        for va in &visions {
            let vt0 = Instant::now();
            let arr = read_npy_f32(&va.npy_path)?;
            eprintln!(
                "[nemo-ref] vision {:?}: {}x{} ({} floats)...",
                va.name,
                va.height,
                va.width,
                arr.data.len()
            );
            let tr = model.forward_vision(&[(&arr.data, va.height, va.width)], true)?;
            let (rm, cm) = tr.merged_grids[0];
            write_npy_f32(
                &v_dir.join(format!("{}_emb.npy", va.name)),
                &[rm * cm, dim],
                &tr.embeddings[0],
            )?;
            if let Some(vit) = &tr.vit_out {
                let vh = model.spec.vision.as_ref().unwrap().hidden_size as usize;
                let hp = va.height / (model.spec.vision.as_ref().unwrap().patch_size as usize);
                let wp = va.width / (model.spec.vision.as_ref().unwrap().patch_size as usize);
                write_npy_f32(
                    &v_dir.join(format!("{}_vit.npy", va.name)),
                    &[hp * wp, vh],
                    vit,
                )?;
            }
            eprintln!(
                "[nemo-ref]   vision {:?} done in {:.2}s -> merged={}x{} ({} tokens)",
                va.name,
                vt0.elapsed().as_secs_f64(),
                rm,
                cm,
                rm * cm
            );
        }
    }

    eprintln!(
        "[nemo-ref] all done in {:.2}s",
        t0.elapsed().as_secs_f64()
    );
    Ok(())
}
