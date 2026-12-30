//! `--g4-direct-check`: the smallest card check of a Gemma 4 Direct load. One sliding layer and
//! one global layer run on the embedding of a short prompt, as a prompt tile and as decode steps,
//! against a host reference computed in f32 from the checkpoint's own weights in their natural
//! order (rounded to bf16 where the card stores bf16); so do a layer of each kind without keys of
//! its own. A prompt whose tiles leave those out must end in the bits of one whose tiles do not. Then the whole model generates greedily.
use super::engine::admit;
use super::plan::{prompt_layers, Layout, CHUNK, TILE};
#[cfg(test)]
use super::{kernels::Bind, program::Emit};
use super::program::{groups, units, Prog, Unit};
use super::runtime::{Beside, Builder, Probe, Resident};
use crate::engine::direct_close::{all, both};
use crate::engine::direct_load::WeightFiles;
use crate::engine::direct_owner::Owner;
use crate::engine::shared::lease::Lease;
use g2cf_exec::arena::Span;
use g2cf_exec::runtime::dag::PreparedDag;
use crate::engine::gemma4::G4Dims;
use crate::engine::gemma4_packer::ple_scales;
use crate::engine::EngineConfig;
use crate::fp8::{bf16_to_f32, f32_to_bf16_rne};
use crate::model_spec::ModelSpec;
use crate::safetensors::SafetensorsStore;
use std::path::Path;
use std::time::Instant;

type Reply<T> = std::result::Result<T, String>;

/// Decode steps the check runs after the tile.
const STEPS: usize = 4;
/// Prompt rows of the tile.
const ROWS: usize = 40;
/// The relative RMS error a layer may show against the reference.
pub(crate) const BOUND: f64 = 3e-2;

fn r(x: f32) -> f32 {
    bf16_to_f32(f32_to_bf16_rne(x))
}

fn bf16s(raw: &[u8]) -> Vec<f32> {
    raw.as_chunks::<2>().0.iter().map(|&b| bf16_to_f32(u16::from_le_bytes(b))).collect()
}

/// A checkpoint tensor's bf16 bytes.
struct Weights<'a> {
    store: &'a SafetensorsStore,
    prefix: &'a str,
}

impl<'a> Weights<'a> {
    fn raw(&self, name: &str) -> Reply<&'a [u8]> {
        let full = format!("{}{name}", self.prefix);
        let t = self.store.get(&full).map_err(|e| format!("{full}: {e}"))?;
        if t.dtype != "BF16" {
            return Err(format!("{full} is {}, not BF16", t.dtype));
        }
        self.store.tensor_bytes(&full).map_err(|e| format!("{full}: {e}"))?.ok_or_else(|| format!("{full} is not mapped"))
    }

    fn vec(&self, name: &str) -> Reply<Vec<f32>> {
        Ok(bf16s(self.raw(name)?))
    }
}

/// `y[t][j] = bf16(sum_i x[t][i] W[j][i])` for a bf16 matrix `W [n][k]`, rows split over threads.
fn matmul(x: &[Vec<f32>], w: &[u8], n: usize, k: usize) -> Reply<Vec<Vec<f32>>> {
    if w.len() != n * k * 2 || x.iter().any(|row| row.len() != k) {
        return Err(format!("reference product {n}x{k} with {} bytes", w.len()));
    }
    let threads = std::thread::available_parallelism().map_or(4, |n| n.get()).min(32);
    let per = n.div_ceil(threads);
    let cols: Vec<Vec<Vec<f32>>> = crate::threads::scope_result(|s| {
        let hs: Vec<_> = (0..threads)
            .map(|t| {
                let (j0, j1) = (t * per, ((t + 1) * per).min(n));
                s.spawn(move || {
                    let mut out = vec![Vec::with_capacity(j1.saturating_sub(j0)); x.len()];
                    let mut wrow = vec![0f32; k];
                    for j in j0..j1 {
                        for (i, b) in w[j * k * 2..(j + 1) * k * 2].as_chunks::<2>().0.iter().enumerate() {
                            wrow[i] = bf16_to_f32(u16::from_le_bytes(*b));
                        }
                        for (row, o) in x.iter().zip(out.iter_mut()) {
                            o.push(r(row.iter().zip(&wrow).map(|(a, b)| a * b).sum()));
                        }
                    }
                    out
                })
            })
            .collect();
        hs.into_iter().map(|h| {
            let cols = crate::threads::wait_or_unwind(h)?;
            Ok::<_, String>(cols)
        }).collect()
    })?;
    Ok((0..x.len()).map(|t| cols.iter().flat_map(|c| c[t].iter().copied()).collect()).collect())
}

/// `x (mean x^2 + eps)^-1/2 w` in f32 (no weight: `w` empty).
fn norm(x: &[f32], w: &[f32]) -> Vec<f32> {
    let ms = x.iter().map(|v| v * v).sum::<f32>() / x.len() as f32;
    let s = (ms + 1e-6).powf(-0.5);
    x.iter().enumerate().map(|(i, v)| v * s * w.get(i).copied().unwrap_or(1.0)).collect()
}

/// Rotates the leading `pairs` channel pairs of one head (`i` with `i + dh/2`).
fn rope(x: &mut [f32], pos: usize, pairs: usize, theta: f64) {
    let dh = x.len();
    let half = dh / 2;
    for i in 0..pairs.min(half) {
        let a = pos as f64 * theta.powf(-2.0 * i as f64 / dh as f64);
        let (c, s) = (a.cos() as f32, a.sin() as f32);
        let (x0, x1) = (x[i], x[i + half]);
        x[i] = x0 * c - x1 * s;
        x[i + half] = x1 * c + x0 * s;
    }
}

fn gelu(x: f32) -> f32 {
    let y = (2.0f32 / std::f32::consts::PI).sqrt() * (x + 0.044715 * x * x * x);
    0.5 * x * (1.0 + y.tanh())
}

/// The bf16 embedding rows of `ids`, scaled by `sqrt(hid)`.
fn embed(w: &Weights<'_>, d: &G4Dims, ids: &[u32]) -> Reply<Vec<Vec<f32>>> {
    let table = w.raw("embed_tokens.weight")?;
    let hid = d.hid as usize;
    let scale = r((d.hid as f32).sqrt());
    Ok(ids.iter().map(|&id| bf16s(&table[id as usize * hid * 2..(id as usize + 1) * hid * 2]).into_iter().map(|v| r(v * scale)).collect()).collect())
}

/// Layer `l`'s per-layer input of each row of the pass input `x`, on a model that has them.
fn per_layer(w: &Weights<'_>, d: &G4Dims, l: usize, ids: &[u32], x: &[Vec<f32>]) -> Reply<Vec<Vec<f32>>> {
    if d.ple == 0 {
        return Ok(Vec::new());
    }
    let (ple, hid, wide) = (d.ple as usize, d.hid as usize, d.n_layers * d.ple as usize);
    let [ps, ts, mix] = ple_scales(d).map(r);
    let block = l * ple..(l + 1) * ple;
    let proj = w.raw("per_layer_model_projection.weight")?.get(block.start * hid * 2..block.end * hid * 2).ok_or("a short per-layer projection")?;
    let (proj, norm_w, table) = (matmul(x, proj, ple, hid)?, w.vec("per_layer_projection_norm.weight")?, w.raw("embed_tokens_per_layer.weight")?);
    let own = |id: u32| (id as usize * wide + block.start) * 2..(id as usize * wide + block.end) * 2;
    ids.iter()
        .zip(&proj)
        .map(|(&id, p)| {
            let n = norm(&p.iter().map(|v| r(v * ps)).collect::<Vec<_>>(), &norm_w);
            let own = bf16s(table.get(own(id)).ok_or("a token past the per-layer table")?);
            Ok(n.into_iter().zip(own).map(|(a, b)| r(r(r(a) + r(b * ts)) * mix)).collect())
        })
        .collect()
}

/// One decoder layer over positions `0..x.len()` (causal; sliding layers see the last window).
/// `own`: the rows' per-layer inputs, on a model that has them.
fn reference_layer(w: &Weights<'_>, d: &G4Dims, l: usize, x: &[Vec<f32>], own: &[Vec<f32>]) -> Reply<Vec<Vec<f32>>> {
    let hid = d.hid as usize;
    let glob = d.is_global(l);
    let (nkv, dh) = d.heads(glob);
    let (nkv, dh, nh) = (nkv as usize, dh as usize, d.nh as usize);
    let gq = nh / nkv;
    let (pairs, theta) = if glob { (d.g_pairs as usize, d.g_theta) } else { (d.s_pairs as usize, d.s_theta) };
    let lp = format!("layers.{l}.");
    let ap = format!("{lp}self_attn.");
    let inter = d.layer_inter(l) as usize;
    let input = |l: usize| -> Reply<Vec<Vec<f32>>> {
        let w_in = w.vec(&format!("layers.{l}.input_layernorm.weight"))?;
        Ok(x.iter().map(|row| norm(row, &w_in).into_iter().map(r).collect()).collect())
    };
    // The keys and values of a layer without its own are those its source made of the same rows.
    let src = d.kv_source(l);
    let (h, hs, sp) = (input(l)?, input(src)?, format!("layers.{src}.self_attn."));
    let q = matmul(&h, w.raw(&format!("{ap}q_proj.weight"))?, nh * dh, hid)?;
    let k = matmul(&hs, w.raw(&format!("{sp}k_proj.weight"))?, nkv * dh, hid)?;
    let v = if glob && d.keqv { k.clone() } else { matmul(&hs, w.raw(&format!("{sp}v_proj.weight"))?, nkv * dh, hid)? };
    let (qw, kw) = (w.vec(&format!("{ap}q_norm.weight"))?, w.vec(&format!("{sp}k_norm.weight"))?);
    let heads = |rows: &[Vec<f32>], n: usize, wt: Option<&[f32]>, rot: bool| -> Vec<Vec<Vec<f32>>> {
        rows.iter()
            .enumerate()
            .map(|(p, row)| {
                (0..n)
                    .map(|hd| {
                        let mut y = norm(&row[hd * dh..(hd + 1) * dh], wt.unwrap_or(&[]));
                        if rot {
                            rope(&mut y, p, pairs, theta);
                        }
                        y.into_iter().map(r).collect()
                    })
                    .collect()
            })
            .collect()
    };
    let (qh, kh, vh) = (heads(&q, nh, Some(&qw), true), heads(&k, nkv, Some(&kw), true), heads(&v, nkv, None, false));
    let t = x.len();
    let mut core = vec![vec![0f32; nh * dh]; t];
    for p in 0..t {
        for hd in 0..nh {
            let g = hd / gq;
            let lo = if glob { 0 } else { (p + 1).saturating_sub(d.window as usize) };
            let s: Vec<f32> = (lo..=p).map(|j| qh[p][hd].iter().zip(&kh[j][g]).map(|(a, b)| a * b).sum()).collect();
            let m = s.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let e: Vec<f32> = s.iter().map(|v| (v - m).exp()).collect();
            let sum: f32 = e.iter().sum();
            for (j, ej) in (lo..=p).zip(&e) {
                let pj = r(*ej);
                for c in 0..dh {
                    core[p][hd * dh + c] += pj * vh[j][g][c];
                }
            }
            for c in 0..dh {
                core[p][hd * dh + c] = r(core[p][hd * dh + c] / sum);
            }
        }
    }
    let o = matmul(&core, w.raw(&format!("{ap}o_proj.weight"))?, hid, nh * dh)?;
    let (w_pa, w_post, w_pf) = (
        w.vec(&format!("{lp}post_attention_layernorm.weight"))?,
        w.vec(&format!("{lp}pre_feedforward_layernorm.weight"))?,
        w.vec(&format!("{lp}post_feedforward_layernorm.weight"))?,
    );
    let x1: Vec<Vec<f32>> = x.iter().zip(&o).map(|(xr, or)| xr.iter().zip(norm(or, &w_pa)).map(|(a, b)| r(a + r(b))).collect()).collect();
    let h2: Vec<Vec<f32>> = x1.iter().map(|row| norm(row, &w_post).into_iter().map(r).collect()).collect();
    let g = matmul(&h2, w.raw(&format!("{lp}mlp.gate_proj.weight"))?, inter, hid)?;
    let u = matmul(&h2, w.raw(&format!("{lp}mlp.up_proj.weight"))?, inter, hid)?;
    let m: Vec<Vec<f32>> = g.iter().zip(&u).map(|(gr, ur)| gr.iter().zip(ur).map(|(a, b)| r(r(gelu(*a)) * b)).collect()).collect();
    let mo = matmul(&m, w.raw(&format!("{lp}mlp.down_proj.weight"))?, hid, inter)?;
    let ls = w.vec(&format!("{lp}layer_scalar"))?.first().copied().ok_or("empty layer scalar")?;
    let end = |x: &[Vec<f32>], y: &[Vec<f32>], w: &[f32], s: f32| -> Vec<Vec<f32>> {
        x.iter().zip(y).map(|(xr, yr)| xr.iter().zip(norm(yr, w)).map(|(a, b)| r(r(a + r(b)) * s)).collect()).collect()
    };
    if own.is_empty() {
        return Ok(end(&x1, &mo, &w_pf, ls));
    }
    let ple = d.ple as usize;
    let xs = end(&x1, &mo, &w_pf, 1.0);
    let g = matmul(&xs, w.raw(&format!("{lp}per_layer_input_gate.weight"))?, ple, hid)?;
    let m: Vec<Vec<f32>> = g.iter().zip(own).map(|(gr, pr)| gr.iter().zip(pr).map(|(a, b)| r(r(gelu(*a)) * b)).collect()).collect();
    let po = matmul(&m, w.raw(&format!("{lp}per_layer_projection.weight"))?, hid, ple)?;
    Ok(end(&xs, &po, &w.vec(&format!("{lp}post_per_layer_input_norm.weight"))?, ls))
}

/// Relative RMS and largest absolute error of card rows against reference rows.
fn compare(card: &[Vec<f32>], want: &[Vec<f32>]) -> (f64, f64) {
    let (mut num, mut den, mut max) = (0f64, 0f64, 0f64);
    for (a, b) in card.iter().zip(want) {
        for (x, y) in a.iter().zip(b) {
            let e = f64::from(x - y);
            num += e * e;
            den += f64::from(*y) * f64::from(*y);
            max = max.max(e.abs());
        }
    }
    ((num / den.max(1e-30)).sqrt(), max)
}

/// The residual stream behind `layer` in the check's program of a tile, or of a step: a step's layers
/// each leave theirs in a buffer of their own.
// TODO(proof #1217): it is what the last operation of that program (or of the tail behind
// the tile's) writes.
fn stream_behind(l: &Layout, layer: usize, step: bool) -> Span {
    if step { l.step[layer].x[1] } else { l.tile[0].x[1] }
}

/// Rows `0..n` of a pass's residual stream `x`, the hidden channels only.
fn rows_of(res: &mut Resident, x: Span, n: usize) -> Reply<Vec<Vec<f32>>> {
    let (hp, hid) = (res.layout.hp as usize, res.layout.d.hid as usize);
    let raw = res.read(x, (n * hp * 2) as u64).map_err(|e| e.to_string())?;
    Ok(raw.chunks(hp * 2).map(|row| bf16s(&row[..hid * 2])).collect())
}

/// Runs the check and then a greedy generation of `max_new` tokens; prints one line per result.
pub fn check(cfg: &EngineConfig, h6: &Path, prompt: &[i32], max_new: u64) -> Reply<()> {
    crate::engine::direct_hbm::check_in_process_placement(cfg)?;
    let card = crate::engine::direct_hbm::limit_for(cfg)?;
    let adm = admit(cfg, Some(card), false)?;
    adm.report.log_plan();
    if prompt.is_empty() {
        return Err("the check needs a prompt".into());
    }
    let d = adm.d.clone();
    let layers = checked(&d)?;
    let rows = prompt.len().min(ROWS);
    let ids: Vec<u32> = prompt.iter().cycle().take(rows + STEPS).map(|&t| t as u32).collect();
    if ids.iter().any(|&t| u64::from(t) >= d.vocab) {
        return Err("prompt ids beyond the vocabulary".into());
    }
    adm.check_host([])?;
    crate::signals::register_direct()?;
    let files = WeightFiles::open(&cfg.model_dir, [])?;
    let owner = Owner::open(&cfg.model_dir, 1, &adm.report, None)?;
    let mut res = Resident::open(&adm.spec, &d, &cfg.model_dir, &files, &cfg.kernels_dir, h6, adm.ctx, Beside { bytes: adm.beside_bytes(), fp8: adm.fp8.as_ref(), suppress: adm.suppress.clone(), ..Default::default() }, &owner.live, &owner.lease).map_err(|e| format!("Gemma 4 Direct load: {e}"))?;
    println!("[g4-direct-check] loaded ctx {} cmd_pages {} free_pages {}", adm.ctx, res.pages.0, res.pages.1);
    let ran = run(&mut res, &owner, (cfg, &files.model), &adm.spec, &d, &ids, rows, &layers, prompt, max_new, &adm.eos);
    let closed = res.close();
    owner.live.set_phase("idle", "closed");
    finish_check(ran, closed)
}

fn finish_check(ran: Reply<()>, closed: super::runtime::Result<()>) -> Reply<()> {
    both(ran, closed.map_err(|e| format!("close: {e}"))).map_err(|e| e.to_string())
}

/// Releases every temporary probe after the run or a partial preparation.
pub(super) fn finish_probes<T, P>(
    ran: super::runtime::Result<T>,
    probes: Vec<(P, Vec<String>)>,
    mut release: impl FnMut(P) -> super::runtime::Result<()>,
) -> super::runtime::Result<T> {
    both(ran, all(probes.into_iter().map(|(probe, _)| release(probe))))
}

/// The layers the check runs alone: a sliding and a global one with keys of their own, and on a model
/// with shared-key layers, one of each kind that reads the keys the first two just wrote.
pub(super) fn checked(d: &G4Dims) -> Reply<Vec<usize>> {
    let own = prompt_layers(d);
    let first = |from: usize, glob: bool| (from..d.n_layers).find(|&l| d.is_global(l) == glob).ok_or("a model without one of its layer kinds");
    if own == d.n_layers {
        return Ok(vec![first(0, false)?, first(0, true)?]);
    }
    let shared = [first(own, false)?, first(own, true)?];
    Ok(shared.iter().map(|&l| d.kv_source(l)).chain(shared).collect())
}

/// The check's own programs: a tile and a step of each of `layers` on the embedding of its rows. The
/// tile of a global layer with keys ends in front of the load's merge and tail programs.
pub(super) fn probes(layers: &[usize]) -> Vec<(String, Builder<'static>)> {
    let mut out: Vec<(String, Builder<'static>)> = Vec::new();
    for &layer in layers {
        out.push((format!("check tile layer {layer}"), Box::new(move |e, p: &mut Prog, b| {
            let a = &e.l.tile[0];
            e.embed(p, b, layer, a, TILE)?;
            if e.l.d.is_global(layer) && layer < prompt_layers(&e.l.d) {
                e.pre(p, b, layer, a, TILE)?;
                return e.chunk_run(p, b, layer, a, TILE, 0, 1);
            }
            e.whole_layer(p, b, layer, 1)
        })));
        out.push((format!("check step layer {layer}"), Box::new(move |e, p: &mut Prog, b| {
            let a = &e.l.step[layer];
            e.embed(p, b, layer, a, 1)?;
            e.pre(p, b, layer, a, 1)?;
            if e.l.d.is_global(layer) {
                e.chunks(p, b, layer, a, 1, 0, 1)?;
                e.merge(p, b, layer, a, 1, 1)?;
            } else {
                e.ring(p, b, layer, a, 1)?;
            }
            e.post(p, b, layer, a, e.l.fin, 1)
        })));
    }
    out
}

/// The chunks the check's longest prompt reaches into.
fn tail_chunks(l: &Layout) -> u32 {
    l.chunks().min(2)
}

/// What a tile would run behind its last program if it left no layer out, over so many chunks: every
/// row through the shared-key layers, and the readout of row `sel`. One set of programs a chunk count.
pub(super) fn whole_tail(d: &G4Dims, chunks: u32) -> Vec<(String, Builder<'static>)> {
    let mut out: Vec<(String, Builder<'static>)> = Vec::new();
    for nch in 1..=chunks {
        for layer in prompt_layers(d)..d.n_layers {
            out.push((format!("check whole tile layer {layer} over {nch} chunks"), Box::new(move |e, p: &mut Prog, b| e.whole_layer(p, b, layer, nch))));
        }
        out.push(("check whole tile readout".into(), Box::new(move |e, p: &mut Prog, b| {
            e.select(p, b, &e.l.tile[0], TILE)?;
            e.readout(p, b, 1, e.l.tile[0].flow.ids)
        })));
    }
    out
}

/// On a model whose tiles leave layers out: the logits a prompt ends with, and the normed row its first
/// drafts start from, are bit for bit those of a tile that runs every layer for every row. The
/// prompts end in tiles of one row to a whole one, past a chunk, and behind a prefix that ends
/// inside a tile.
fn check_tail(res: &mut Resident, cfg: &EngineConfig, d: &G4Dims, prompt: &[u32], lease: &Lease) -> Reply<Vec<String>> {
    let mut failed = Vec::new();
    if prompt_layers(d) == d.n_layers {
        return Ok(failed);
    }
    let e = |e: Box<dyn std::error::Error>| e.to_string();
    let (tile, chunks) = (TILE as usize, tail_chunks(&res.layout));
    let progs = res.probes(&cfg.kernels_dir, whole_tail(d, chunks)).map_err(e)?;
    let each = progs.len() / chunks as usize;
    // (rows of the prefix, rows of the prompt)
    let mut cases = vec![(0, 1), (0, 2), (0, 40), (0, tile - 1), (0, tile), (0, tile + 1), (0, 2 * tile), (0, 3 * tile + 1), (700, 701), (700, 1300)];
    if chunks > 1 {
        cases.extend([(0, CHUNK as usize), (0, CHUNK as usize + 1), (CHUNK as usize - 100, CHUNK as usize + 300)]);
    }
    // (the whole tile's programs go on from the buffers of one)
    res.short_tiles = false;
    let mut run = || -> Reply<()> {
        for &(prefix, n) in &cases {
            let ids: Vec<u32> = prompt.iter().copied().cycle().take(n).collect();
            if prefix > 0 {
                res.prefill(&ids[..prefix], false, lease).map_err(e)?;
            }
            let mut at = prefix;
            while at < n {
                at = res.prompt_tiles(&ids, &Default::default(), at, false, lease).map_err(e)?;
            }
            let row = u64::from(res.layout.hp) * 2;
            let end = |res: &mut Resident| -> Reply<(Vec<u8>, Vec<u8>, u32)> { Ok((res.logits(0).map_err(e)?, res.read(res.layout.fin, row).map_err(e)?, res.token().map_err(e)?)) };
            let short = end(res)?;
            let set = (n - 1) / CHUNK as usize * each;
            let seq: Vec<Probe<'_>> = progs[set..set + each].iter().map(|p| Probe::Own(&p.0)).collect();
            res.run_probe(&seq, lease).map_err(e)?;
            let whole = end(res)?;
            let nan = bf16s(&whole.0).iter().any(|v| v.is_nan());
            let same = short == whole && !nan;
            println!("[g4-direct-check] prompt of {n} behind {prefix}: last row alone and whole tile {} (token {} and {})", if same { "identical PASS" } else { "differ FAIL" }, short.2, whole.2);
            if !same {
                failed.push(format!("last row of {n} behind {prefix}"));
            }
        }
        Ok(())
    };
    let ran = run();
    res.short_tiles = true;
    finish_probes(ran.map(|()| failed).map_err(Into::into), progs, |p| res.release(p)).map_err(e)
}

/// The logits behind a prompt whose rest runs on a tile of fewer rows, and those of the step after it,
/// are bit for bit those behind whole tiles. The rests begin at the start, behind the first chunk,
/// in the middle and in the last chunk of the load; each is timed alone, the best of three, with
/// whole tiles and with the shorter ones, two tiles in turn and side by side. The second of two
/// tiles may write over sliding rows the first one reads, so those runs begin with the prefix, and
/// stay near the start.
fn check_short(res: &mut Resident, prompt: &[u32], lease: &Lease) -> Reply<Vec<String>> {
    let e = |e: Box<dyn std::error::Error>| e.to_string();
    let mut failed = Vec::new();
    let (tile, chunks) = (TILE as usize, res.layout.chunks() as usize);
    let mut before: Vec<usize> = [0, 1, chunks / 2, chunks - 1].map(|c| c * CHUNK as usize).into();
    before.dedup();
    for past in before {
        let ids: Vec<u32> = prompt.iter().copied().cycle().take(past + 2 * tile).collect();
        if past > 0 {
            res.prefill(&ids[..past], true, lease).map_err(e)?;
        }
        for rest in [38, 128, 129, 256, 257, tile + 38, tile + 128, tile + 256] {
            if rest > tile && past > CHUNK as usize {
                continue;
            }
            let ids = &ids[..past + rest];
            let mut runs = Vec::new();
            for (short, paired) in [(false, false), (true, false), (false, true), (true, true)] {
                if paired && rest <= tile {
                    continue;
                }
                res.short_tiles = short;
                // (the step behind the prompt reads every key and value the tiles left)
                let mut read = || -> Result<_, Box<dyn std::error::Error>> {
                    if rest > tile && past > 0 {
                        res.prefill(&ids[..past], true, lease)?;
                    }
                    let (t0, mut at) = (Instant::now(), past);
                    while at < ids.len() {
                        at = res.prompt_tiles(ids, &Default::default(), at, paired, lease)?;
                    }
                    let token = res.token()?;
                    let (ms, end) = (t0.elapsed().as_secs_f64() * 1e3, res.logits(0)?);
                    res.step(ids.len() as u32, lease)?;
                    Ok((ms, (end, res.logits(0)?, token)))
                };
                let all = (0..3).map(|_| read()).collect::<Result<Vec<_>, _>>();
                res.short_tiles = true;
                runs.extend(all.map_err(e)?);
            }
            let same = runs.iter().all(|r| r.1 == runs[0].1) && !bf16s(&runs[0].1 .0).iter().any(|v| v.is_nan());
            let best: Vec<String> = runs.chunks(3).map(|r| format!("{:.2}", r.iter().map(|r| r.0).fold(f64::MAX, f64::min))).collect();
            println!(
                "[g4-direct-check] {rest} rows behind {past}: whole tiles, shorter last tile, and both with pairs: {} ms; logits {}",
                best.join(", "),
                if same { "identical PASS" } else { "differ FAIL" }
            );
            if !same {
                failed.push(format!("a shorter tile, {rest} rows behind {past}"));
            }
        }
    }
    Ok(failed)
}

/// Times the check's programs, a tile's chunk and a step's outer programs once each with queue
/// markers, and prints every dispatch with the operations it ran.
fn trace(res: &mut Resident, lease: &Lease, progs: &[(PreparedDag, Vec<String>)]) {
    let last = groups(&res.layout.d).len() - 1;
    let front = units(&res.layout.d).iter().position(|u| matches!(u, Unit::Front { .. })).unwrap_or(1);
    let named = |i: usize| (Probe::Own(&progs[i].0), Some(&progs[i].1));
    let runs = [
        ("step sliding layer", named(1)),
        ("step global layer", named(3)),
        ("tile sliding layer", named(0)),
        ("tile global front", named(2)),
        ("two tiles, sliding layers", (Probe::Pair(2), None)),
        ("two tiles, global front beside sliding layer", (Probe::Pair(front), None)),
        ("two tiles, global tail beside its front", (Probe::Pair(front + 1), None)),
        ("tile run of 1 chunk", (Probe::Run(1), None)),
        ("tile run of 4 chunks", (Probe::Run(4), None)),
        ("step first program", (Probe::Step(0), None)),
        ("step last program", (Probe::Step(last), None)),
    ];
    // Every key of the first chunks is visible from here, as to most tiles of a long prompt.
    if let Err(e) = res.inputs(&[], (res.layout.chunks() - 1) * CHUNK) {
        println!("[g4-direct-trace] no inputs: {e}");
    }
    for (what, (probe, labels)) in runs {
        match res.trace(&probe, lease) {
            Ok((split, steps)) => {
                println!("[g4-direct-trace] {what}: {split}");
                for s in steps {
                    let ops: Vec<&str> = s.nodes.iter().map(|&n| labels.and_then(|l| l.get(n)).map_or("", |l| l.as_str())).collect();
                    println!(
                        "[g4-direct-trace] {what} {} {:.2}..{:.2} ({:.2} us) nodes {:?} {ops:?}",
                        s.engine,
                        s.start as f64 / 50.0,
                        s.end as f64 / 50.0,
                        s.end.saturating_sub(s.start) as f64 / 50.0,
                        s.nodes
                    );
                }
            }
            Err(e) => println!("[g4-direct-trace] {what}: no trace: {e}"),
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn run(res: &mut Resident, owner: &Owner, (cfg, store): (&EngineConfig, &SafetensorsStore), spec: &ModelSpec, d: &G4Dims, ids: &[u32], rows: usize, layers: &[usize], prompt: &[i32], max_new: u64, eos: &[i32]) -> Reply<()> {
    let lease = &owner.lease;
    let progs = res.probes(&cfg.kernels_dir, probes(layers)).map_err(|e| e.to_string())?;
    let measured = (|| -> Reply<Vec<(usize, Vec<Vec<f32>>, Vec<Vec<f32>>)>> {
        let mut out = Vec::new();
        for (i, &layer) in layers.iter().enumerate() {
            let (mut tile_seq, step_seq) = (vec![Probe::Own(&progs[2 * i].0)], [Probe::Own(&progs[2 * i + 1].0)]);
            if let Some(tail) = units(d).iter().position(|&u| u == Unit::Tail { layer }) {
                tile_seq.extend([Probe::TileMerge(1), Probe::Unit(tail)]);
            }
            res.inputs(&ids[..rows], 0).map_err(|e| e.to_string())?;
            res.run_probe(&tile_seq, lease).map_err(|e| format!("tile of layer {layer}: {e}"))?;
            let tile = rows_of(res, stream_behind(&res.layout, layer, false), rows)?;
            let mut steps = Vec::new();
            for i in 0..STEPS {
                let pos = rows + i;
                res.inputs(&ids[pos..=pos], pos as u32).map_err(|e| e.to_string())?;
                res.run_probe(&step_seq, lease).map_err(|e| format!("step {i} of layer {layer}: {e}"))?;
                steps.extend(rows_of(res, stream_behind(&res.layout, layer, true), 1)?);
            }
            out.push((layer, tile, steps));
        }
        Ok(out)
    })();
    if measured.is_ok() {
        trace(res, lease, &progs);
    }
    let measured = finish_probes(measured.map_err(Into::into), progs, |p| res.release(p)).map_err(|e| e.to_string())?;
    let w = Weights { store, prefix: &spec.text_prefix };
    let x = embed(&w, d, ids)?;
    let mut failed = Vec::new();
    for (layer, tile, steps) in measured {
        let t0 = Instant::now();
        let want = reference_layer(&w, d, layer, &x, &per_layer(&w, d, layer, ids, &x)?)?;
        let kind = if d.is_global(layer) { "global" } else { "sliding" };
        let (rel, max) = compare(&tile, &want[..rows]);
        let verdict = if rel <= BOUND { "PASS" } else { "FAIL" };
        println!("[g4-direct-check] layer {layer} ({kind}) tile of {rows} rows: rel_rms {rel:.3e} max_abs {max:.3e} {verdict} (reference {:.1} s)", t0.elapsed().as_secs_f64());
        if rel > BOUND {
            failed.push(format!("layer {layer} tile"));
        }
        for (i, row) in steps.iter().enumerate() {
            let (rel, max) = compare(std::slice::from_ref(row), &want[rows + i..=rows + i]);
            let verdict = if rel <= BOUND { "PASS" } else { "FAIL" };
            println!("[g4-direct-check] layer {layer} ({kind}) step at {}: rel_rms {rel:.3e} max_abs {max:.3e} {verdict}", rows + i);
            if rel > BOUND {
                failed.push(format!("layer {layer} step {i}"));
            }
        }
    }
    let prompt: Vec<u32> = prompt.iter().map(|&t| t as u32).collect();
    failed.extend(check_tail(res, cfg, d, &prompt, lease)?);
    failed.extend(check_short(res, &prompt, lease)?);
    // Two tiles at once only reorder the work of each alone: the logits agree in every bit. The
    // lengths end in the second tile of a pair and in a tile of its own, past the first chunk
    // where the load has more.
    let past = if res.layout.chunks() > 1 { CHUNK as usize } else { 0 };
    for n in [past + 2 * TILE as usize - 60, past + 2 * TILE as usize + 60] {
        let long: Vec<u32> = prompt.iter().copied().cycle().take(n).collect();
        let mut read = |paired: bool| -> Reply<(Vec<u8>, f64)> {
            let pf = res.prefill(&long, paired, lease).map_err(|e| format!("prompt of {n} (paired {paired}): {e}"))?;
            Ok((res.logits(0).map_err(|e| e.to_string())?, pf.ms))
        };
        let ((alone, ms1), (pairs, ms2)) = (read(false)?, read(true)?);
        let same = alone == pairs;
        println!("[g4-direct-check] prompt of {n}: tiles alone {ms1:.1} ms, in pairs {ms2:.1} ms, logits {}", if same { "identical PASS" } else { "differ FAIL" });
        if !same {
            failed.push(format!("paired tiles over {n} tokens"));
        }
    }
    // The whole model, greedy, from position 0.
    let max_new = (max_new as usize).clamp(1, (res.layout.ctx as usize).saturating_sub(prompt.len()));
    let t0 = Instant::now();
    let pf = res.prefill(&prompt, true, lease).map_err(|e| format!("prompt: {e}"))?;
    let mut tok = res.token().map_err(|e| e.to_string())?;
    let ttft = t0.elapsed().as_secs_f64() * 1e3;
    let mut out = vec![tok];
    let t1 = Instant::now();
    let mut pos = prompt.len() as u32;
    while out.len() < max_new && !eos.contains(&(tok as i32)) {
        res.step(pos, lease).map_err(|e| format!("decode position {pos}: {e}"))?;
        tok = res.token().map_err(|e| e.to_string())?;
        out.push(tok);
        pos += 1;
    }
    let steps = out.len() - 1;
    let ms = t1.elapsed().as_secs_f64() * 1e3;
    println!("[g4-direct-check] greedy tokens {out:?}");
    println!(
        "[g4-direct-check] prompt {} tokens in {} tiles: {:.1} ms ({:.0} tok/s), TTFT {ttft:.1} ms; {steps} steps in {ms:.1} ms ({:.2} ms/step, {:.1} tok/s)",
        prompt.len(),
        pf.tiles,
        pf.ms,
        prompt.len() as f64 / (pf.ms / 1e3),
        if steps > 0 { ms / steps as f64 } else { 0.0 },
        if steps > 0 { steps as f64 / (ms / 1e3) } else { 0.0 }
    );
    if failed.is_empty() {
        println!("[g4-direct-check] PASS");
        Ok(())
    } else {
        Err(format!("Gemma 4 Direct check failed: {}", failed.join(", ")))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cleanup_errors_from_temporary_gemma_probes() {
        let finish = |ran, fail_release| {
            let mut released = Vec::new();
            let programs = (0..3).map(|id| (id, Vec::new())).collect();
            let result = finish_probes(ran, programs, |id| {
                released.push(id);
                match (fail_release, id) {
                    (true, 0) => Err("release first probe".into()),
                    (true, 2) => Err("release last probe".into()),
                    _ => Ok(()),
                }
            });
            assert_eq!(released, [0, 1, 2]);
            result.map_err(|e| e.to_string())
        };
        assert_eq!(finish(Ok(42), false), Ok(42));
        assert_eq!(finish(Err("run probe".into()), false), Err("run probe".into()));
        assert_eq!(finish(Ok(42), true), Err("release first probe; then release last probe".into()));
        assert_eq!(
            finish(Err("prepare next probe".into()), true),
            Err("prepare next probe; then release first probe; then release last probe".into())
        );
    }

    #[test]
    fn cleanup_errors_from_running_and_closing_the_gemma_check() {
        assert_eq!(finish_check(Ok(()), Ok(())), Ok(()));
        assert_eq!(finish_check(Err("layer mismatch".into()), Ok(())), Err("layer mismatch".into()));
        assert_eq!(finish_check(Ok(()), Err("DMA did not drain".into())), Err("close: DMA did not drain".into()));
        assert_eq!(
            finish_check(Err("layer mismatch".into()), Err("DMA did not drain".into())),
            Err("layer mismatch; then close: DMA did not drain".into())
        );
    }

    #[test]
    fn rope_turns_only_the_leading_pairs() {
        let mut x: Vec<f32> = (0..8).map(|i| i as f32 + 1.0).collect();
        let before = x.clone();
        rope(&mut x, 3, 2, 10_000.0);
        assert_ne!(x[0], before[0]);
        assert_ne!(x[1], before[1]);
        assert_eq!((x[2], x[3], x[6], x[7]), (before[2], before[3], before[6], before[7]));
        let mut y = before.clone();
        rope(&mut y, 0, 4, 10_000.0);
        assert_eq!(y, before);
    }

    /// The check reads a layer's rows where the last operation of its program leaves them.
    #[test]
    fn the_check_reads_what_its_programs_write() {
        use crate::engine::gemma4::tests::{b12, e2b, e4b};
        for spec in [e2b(), e4b(), b12()] {
            let d = super::super::plan::dims(&spec).unwrap();
            let l = Layout::plan(&d, 8192, &super::super::plan::Extra::default()).unwrap();
            let k = super::super::kernels::Kernels::dry();
            let e = Emit::new(&k, &l);
            let layers = checked(&d).unwrap();
            for (i, (what, build)) in probes(&layers).into_iter().enumerate() {
                let (layer, step) = (layers[i / 2], i % 2 == 1);
                let mut p = Prog::default();
                build(&e, &mut p, Bind::Host(&[])).unwrap();
                if !step && d.is_global(layer) && layer < prompt_layers(&d) {
                    // the load's own program ends this layer
                    let a = &l.tile[0];
                    e.post(&mut p, Bind::Host(&[]), layer, a, e.input(layer + 1, a), TILE).unwrap();
                }
                let x = stream_behind(&l, layer, step).address();
                assert!(p.last_writes().iter().any(|w| w.start == x), "{what} of {} layers", d.n_layers);
            }
        }
    }

    #[test]
    fn the_reference_product_matches_a_plain_loop() {
        let (n, k) = (37, 64);
        let w: Vec<u8> = (0..n * k).flat_map(|i| f32_to_bf16_rne(((i * 7) % 13) as f32 * 0.25 - 1.0).to_le_bytes()).collect();
        let x = vec![(0..k).map(|i| (i % 5) as f32 - 2.0).collect::<Vec<f32>>(); 3];
        let y = matmul(&x, &w, n, k).unwrap();
        let wf = bf16s(&w);
        for t in 0..3 {
            for j in 0..n {
                let want = r((0..k).map(|i| x[t][i] * wf[j * k + i]).sum());
                assert_eq!(y[t][j], want);
            }
        }
    }

    #[test]
    fn norm_and_compare_behave() {
        let y = norm(&[3.0, 4.0], &[]);
        let rms = ((9.0f32 + 16.0) / 2.0 + 1e-6).sqrt();
        assert!((y[0] - 3.0 / rms).abs() < 1e-6);
        let (rel, max) = compare(&[vec![1.0, 2.0]], &[vec![1.0, 2.0]]);
        assert_eq!((rel, max), (0.0, 0.0));
    }

    #[test]
    fn check_refuses_pci_placement_and_requires_physical_card() {
        use crate::engine::direct_hbm::{with_test_probes, TestFixture, TEST_CARD_BYTES};

        const G: u64 = 1 << 30;
        let unequal = TestFixture::from_cards(
            &[("01:00.0", 0, Some(TEST_CARD_BYTES)), ("02:00.0", 1, Some(48 * G))],
            Ok(Some(std::path::PathBuf::from("/dev/accel/accel_controlD0"))),
        );
        with_test_probes(unequal, || {
            let mut cfg = EngineConfig::new("model".into(), "kernels".into());
            cfg.cards = Some("02:00.0".into());
            let err = check(&cfg, Path::new("h6"), &[1, 2], 4).unwrap_err();
            assert!(
                err.contains("GAUDIUM_CARDS") && err.contains("02:00.0"),
                "in-process Gemma check must refuse PCI placement before planning: {err}"
            );
        });

        let cardless = TestFixture::from_cards(&[], Ok(None));
        with_test_probes(cardless, || {
            let mut cfg = EngineConfig::new("model".into(), "kernels".into());
            cfg.cards = None;
            cfg.hbm_limit_bytes = Some(48 * G);
            let err = check(&cfg, Path::new("h6"), &[1, 2], 4).unwrap_err();
            assert!(
                err.contains("no card is on this machine"),
                "live Gemma check must require a physical card: {err}"
            );
        });
    }
}
