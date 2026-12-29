//! Measurement of the half-layer tile recipes on the card (`--prefill halfprobe=<launches>`): a
//! child module of `engine::qwen3`.
//!
//! After a request has prefilled (so the tile buffers, the states and the caches hold real rows),
//! every half-layer form is launched `n` times back to back and timed between two stream
//! synchronisations: the first half of a DeltaNet layer and of an attention layer alone, the
//! second half alone, and both as two independent bodies of one recipe in each node order. The
//! question it answers is how much of two bodies' device time the card overlaps.
//!
//! The probe overwrites the tile buffers and the first layers' states, so the engine must not
//! serve another request afterwards (the CLI runs it after its last request).

use super::prefill::{
    apply_seq_order, build_attn_tile_graph, build_half_graph, build_lin_tile_graph, FirstHalf,
    TileForm, Weave,
};
use super::*;

/// One recipe of the probe: (label, first half, second half, node order, compiler settings, whole
/// layer in one body, recipe name suffix).
type Case = (String, Option<FirstHalf>, bool, Weave, Vec<(String, String)>, bool, String, Option<String>);

/// The probe's recipes for this model and tile form. Graph-compiler settings to try on the
/// DeltaNet forms come from `GAUDIUM_HALFPROBE_GC`: sets separated by `;`, each a `,`-separated
/// list of `NAME=value`.
fn cases(spec: &ModelSpec, form: &TileForm) -> (Vec<Case>, Vec<(&'static str, FirstHalf)>) {
    let has_lin = (0..spec.n_layers as usize).any(|l| !spec.is_full_attention_layer(l));
    let has_attn = (0..spec.n_layers as usize).any(|l| spec.is_full_attention_layer(l));
    let gc_sets: Vec<Vec<(String, String)>> = std::env::var("GAUDIUM_HALFPROBE_GC")
        .unwrap_or_default()
        .split(';')
        .map(|set| {
            set.split(',')
                .filter_map(|kv| kv.trim().split_once('='))
                .map(|(k, v)| (k.trim().to_string(), v.trim().to_string()))
                .collect::<Vec<_>>()
        })
        .filter(|s| !s.is_empty())
        .collect();

    let mut all: Vec<Case> = Vec::new();
    all.push(("second half alone".into(), None, true, Weave::Cost, Vec::new(), false, String::new(), None));
    let mut firsts: Vec<(&'static str, FirstHalf)> = Vec::new();
    if has_lin && form.mme {
        firsts.push(("DeltaNet", FirstHalf::Lin));
    }
    // KV chunks the attention forms read (`GAUDIUM_HALFPROBE_NCH`, default 1): more than one
    // needs a prompt that has filled that many chunks
    let nch = std::env::var("GAUDIUM_HALFPROBE_NCH")
        .ok()
        .and_then(|v| v.parse::<u64>().ok())
        .filter(|&n| n >= 1)
        .unwrap_or(1);
    if has_attn && form.fastexp {
        firsts.push(("attention", FirstHalf::Attn(nch)));
    }
    for (name, f) in &firsts {
        all.push((
            format!("{name} first half alone"),
            Some(*f),
            false,
            Weave::Cost,
            Vec::new(),
            false,
            String::new(),
            None,
        ));
        for (wn, w) in [
            ("cost-ordered", Weave::Cost),
            ("second body first", Weave::SecondFirst),
            ("first body first", Weave::FirstFirst),
        ] {
            all.push((
                format!("{name} first half + second half, {wn}"),
                Some(*f),
                true,
                w,
                Vec::new(),
                false,
                String::new(),
                None,
            ));
        }
    }
    // explicit two-body orders: `GAUDIUM_HALFPROBE_SEQS_LIN` / `_ATTN` hold `name=seq;name=seq`
    // (see `apply_seq_order`)
    for (name, f) in &firsts {
        let var = match f {
            FirstHalf::Lin => "GAUDIUM_HALFPROBE_SEQS_LIN",
            FirstHalf::Attn(_) => "GAUDIUM_HALFPROBE_SEQS_ATTN",
        };
        for item in std::env::var(var).unwrap_or_default().split(';') {
            if let Some((tag, seq)) = item.trim().split_once('=') {
                all.push((
                    format!("{name} first half + second half, order {tag}"),
                    Some(*f),
                    true,
                    Weave::SecondFirst,
                    Vec::new(),
                    false,
                    format!("_s{tag}"),
                    Some(seq.to_string()),
                ));
            }
        }
    }
    // whole layers of each kind, then every compiler-setting set on the whole layers and on the
    // second half (the MLP), which both layer kinds share
    let mut wholes: Vec<(&'static str, FirstHalf)> = Vec::new();
    if has_lin && form.mme {
        wholes.push(("DeltaNet", FirstHalf::Lin));
    }
    if has_attn && form.fastexp {
        wholes.push(("attention", FirstHalf::Attn(nch)));
    }
    for (name, f) in &wholes {
        all.push((format!("{name} whole layer"), Some(*f), true, Weave::Cost, Vec::new(), true, String::new(), None));
    }
    for (i, set) in gc_sets.iter().enumerate() {
        let tag: Vec<String> = set.iter().map(|(k, v)| format!("{k}={v}")).collect();
        let tag = tag.join(",");
        for (name, f) in &wholes {
            all.push((
                format!("{name} whole layer [{tag}]"),
                Some(*f),
                true,
                Weave::Cost,
                set.clone(),
                true,
                format!("_gc{i}"),
                None,
            ));
        }
        for (name, f) in &firsts {
            all.push((
                format!("{name} first half + second half, cost-ordered [{tag}]"),
                Some(*f),
                true,
                Weave::Cost,
                set.clone(),
                false,
                format!("_gc{i}"),
                None,
            ));
        }
        all.push((
            format!("second half alone [{tag}]"),
            None,
            true,
            Weave::Cost,
            set.clone(),
            false,
            format!("_gc{i}"),
            None,
        ));
    }
    (all, firsts)
}

/// The graph of one case.
#[allow(clippy::too_many_arguments)]
fn case_graph(
    case: &Case,
    spec: &ModelSpec,
    t: u64,
    max_ctx: u64,
    form: &TileForm,
    elf_hashes: &[(String, String)],
    elf_tile: &[(String, String)],
) -> GraphBuilder {
    let (_, first, second, weave, gc, whole, sfx, seq) = case;
    let mut gb = if *whole {
        match first {
            Some(FirstHalf::Attn(nch)) => {
                let mut g = build_attn_tile_graph(spec, t, max_ctx, *nch, form, elf_hashes, elf_tile);
                g.set_recipe_name(format!("g_qwen_probe_attn_T{t}{sfx}"));
                g
            }
            _ => {
                let mut g = build_lin_tile_graph(spec, t, form, elf_hashes, elf_tile);
                g.set_recipe_name(format!("g_qwen_probe_lin_T{t}{sfx}"));
                g
            }
        }
    } else {
        let mut g =
            build_half_graph(spec, t, max_ctx, *first, *second, *weave, form, elf_hashes, elf_tile);
        if !sfx.is_empty() {
            let name = format!("{}{sfx}", g.recipe_name());
            g.set_recipe_name(name);
        }
        g
    };
    for (k, v) in gc {
        gb.set_gc_setting(k.clone(), v.clone());
    }
    if let Some(seq) = seq {
        if let Err(e) = apply_seq_order(&mut gb, seq) {
            eprintln!("[halfprobe] {}: {e}", gb.recipe_name());
        }
    }
    gb
}

/// Compiles every probe recipe WITHOUT the card and without the recipe cache (so the compiler
/// really runs and writes whatever its own dump and log settings ask for), and prints each one's
/// node count and workspace. Used by `--build-cache --prefill halfprobe=<n>`.
#[allow(clippy::too_many_arguments)]
pub(super) fn compile_only(
    spec: &ModelSpec,
    t: u64,
    max_ctx: u64,
    form: &TileForm,
    elf_hashes: &[(String, String)],
    elf_tile: &[(String, String)],
    api: &Arc<SynapseApi>,
    driver_version: &str,
) -> Result<(), String> {
    let (all, _) = cases(spec, form);
    let cache = RecipeCache::disabled();
    eprintln!("[halfprobe] compile only: tile {t} rows, {} recipes, recipe cache off", all.len());
    for case in &all {
        let gb = case_graph(case, spec, t, max_ctx, form, elf_hashes, elf_tile);
        let nodes = gb.node_count();
        let t0 = Instant::now();
        let r = gb
            .compile(Arc::clone(api), &cache, driver_version)
            .map_err(|e| format!("halfprobe: compile {}: {e}", gb.recipe_name()))?;
        eprintln!(
            "[halfprobe] compiled {} ({}): {nodes} nodes, workspace {:.2} MiB, {:.2}s",
            r.name,
            case.0,
            r.ws_size as f64 / (1024.0 * 1024.0),
            t0.elapsed().as_secs_f64()
        );
    }
    Ok(())
}

