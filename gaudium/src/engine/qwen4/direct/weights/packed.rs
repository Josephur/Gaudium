//! Load one full-K, Kn matrix per checkpoint projection. The short HC
//! injection has its own matrix. Both projection outputs then have the
//! exact row pitch their consumers read, without overlapping N strips.
use super::super::planner::{copied, RowsBindings, RowsPlan};
use super::super::values;
use super::*;
use crate::engine::direct_fp8::{self, Derived};
use std::collections::BTreeSet;

/// A matrix or a bank of them: BF16 in Kn order, FP8 codes in Nk order for a
/// dense product and in Kn order for a routed expert bank.
pub(in super::super) type Matrix = Bank;

/// What a converted FP8 load reads besides the checkpoint: the activation
/// scale table and the shared converter cache. Empty for a BF16 load.
#[derive(Clone, Debug, Default)]
pub(in crate::engine::qwen4) struct Fp8Source {
    pub act: BTreeMap<String, crate::fp8::ActScale>,
    pub cache: Option<std::path::PathBuf>,
}

/// Whether every matrix `p` multiplies by is one of `banks`, in the same form. A prompt tile uses
/// fewer of them than a step that predicts tokens.
// TODO(rusty-bends-overhaul): no width reads a matrix the load does not hold, or in another form.
pub(in super::super) fn uses_only(p: &RowsPlan, banks: &BTreeMap<String, Matrix>) -> Result<bool> {
    let own = catalog(p)?;
    Ok(if p.prompt_only { own.iter().all(|(name, m)| banks.get(name) == Some(m)) } else { own == *banks })
}

// TODO(rusty-bends-overhaul): each logical projection consumes one complete
// contiguous Kn bank with the same extent for every target width.
pub(in super::super) fn catalog(p: &RowsPlan) -> Result<BTreeMap<String, Matrix>> {
    let mut map = BTreeMap::new();
    let mut add = |name: &str, k: u64, n: u64, count: usize, code: usize| -> Result<()> {
        let matrix = Matrix {
            k: usize::try_from(k)?,
            n: usize::try_from(n)?,
            count,
            code,
        };
        if map.insert(name.to_string(), matrix).is_some() {
            return Err(format!("duplicate weight use {name}").into());
        }
        Ok(())
    };
    for d in &p.dense {
        let name = &d.operands[1];
        if let Some(prefix) = name.strip_suffix("_W_dn_inj") {
            if (d.shape.k, d.shape.n) != (8192, 260) || !prefix.ends_with("_ahc") {
                return Err("unknown HC packing".into());
            }
            add(&format!("{prefix}_W_dn"), 8192, 256, 1, 2)?;
            add(&format!("{prefix}_W_inj"), 8192, 4, 1, 2)?;
        } else {
            let code = if d.shape.operands == "bf16" { 2 } else { 1 };
            add(name, d.shape.k, d.shape.n, 1, code)?;
        }
    }
    for l in 0..p.expert_layers() {
        let code = if p.layout.fp8_experts(l) { 1 } else { 2 };
        add(&format!("L{l}_EW12"), 2048, 1024, 256, code)?;
        add(&format!("L{l}_EW3"), 512, 2048, 256, code)?;
    }
    let all: BTreeMap<_, _> = p.layout.weights_iter().collect();
    for (n, m) in &map {
        let bytes = all
            .get(n.as_str())
            .ok_or_else(|| format!("missing matrix {n}"))?;
        if m.bytes() != Some(*bytes as usize) {
            return Err(format!("wrong matrix size {n}: {bytes} vs {m:?}").into());
        }
    }
    Ok(map)
}

#[allow(clippy::too_many_arguments)]
pub(in super::super) fn upload(
    plan: &RowsPlan,
    b: &RowsBindings<'_>,
    store: &SafetensorsStore,
    spec: &ModelSpec,
    session: &mut DagSession,
    hbm: ResidentBuffer,
    lease: &Lease,
    live: &crate::live_report::LiveReporter,
) -> Result<()> {
    upload_with(plan, b, store, spec, &Fp8Source::default(), session, hbm, lease, live)
}

// TODO(rusty-bends-overhaul): every derived constant comes from the scale
// tensors its node names, and its bytes equal its planned bank.
/// The derived FP8 constants of a plan, keyed by their Direct names.
fn derived(p: &RowsPlan) -> Result<BTreeMap<String, Derived>> {
    let mut out = BTreeMap::new();
    for n in p.graph.node_io_views() {
        if let Some((name, _, d)) = Derived::of_node(&n)? {
            if out.insert(name.clone(), d.clone()).is_some_and(|old| old != d) {
                return Err(format!("different scale sources for {name}").into());
            }
        }
    }
    Ok(out)
}

/// Upload a plan's model bytes. A converted FP8 plan reads its codes and
/// scales from the shared converter and derives the Direct scale vectors.
#[allow(clippy::too_many_arguments)]
pub(in super::super) fn upload_with(
    plan: &RowsPlan,
    b: &RowsBindings<'_>,
    store: &SafetensorsStore,
    spec: &ModelSpec,
    fp8: &Fp8Source,
    session: &mut DagSession,
    hbm: ResidentBuffer,
    lease: &Lease,
    live: &crate::live_report::LiveReporter,
) -> Result<()> {
    let total = Card { session, buffers: &[hbm], lease: Some(lease), live }.load(|link| {
        each_weight(plan, store, spec, fp8, |_| true, |name| Ok(b.bank(name)?), link)
    })?;
    eprintln!("ROWPACK complete bytes={total}");
    Ok(())
}
/// Produce every model weight of a plan in its device byte order, layer by
/// layer, each at the span `place` gives for its name. `keep` selects the names
/// (all of them for an upload). Returns the bytes produced.
// TODO(rusty-bends-overhaul): every weight of the layout is produced once,
// with exactly its planned bytes, and no planned matrix is left unbound.
#[allow(clippy::too_many_arguments)]
pub(in super::super) fn each_weight(
    plan: &RowsPlan,
    store: &SafetensorsStore,
    spec: &ModelSpec,
    fp8: &Fp8Source,
    keep: impl Fn(&str) -> bool,
    place: impl Fn(&str) -> Result<Span>,
    link: &Link,
) -> Result<u64> {
    check_store(store, spec)?;
    if spec.fp8_weights && fp8.act.is_empty() {
        return Err("FP8 Direct weights need the activation scale table".into());
    }
    let sizes: BTreeMap<&str, u64> = plan.layout.weights_iter().collect();
    let mut matrices = catalog(plan)?;
    let constants = derived(plan)?;
    let mut experts = BTreeMap::new();
    for (name, m) in &matrices {
        if m.count == 256 && m.code == 2 && keep(name) {
            experts.insert(name.clone(), expert_bank(store, spec, name)?);
        }
    }
    let ext = ExtPacker::new(store, spec, fp8.act.clone(), fp8.cache.clone());
    let mut packer = Qwen4Packer::new(store, spec);
    packer.base.ext = Some(&ext);
    let mut scales = BTreeMap::new();
    for (name, d) in &constants {
        if !keep(name) {
            continue;
        }
        for src in d.sources() {
            if !scales.contains_key(src) {
                let data = packer.pack_weight(src)?;
                scales.insert(src.to_owned(), direct_fp8::scales(&data).map_err(|e| format!("{src}: {e}"))?);
            }
        }
    }
    let (cos, sin) = packer.build_rope_tables(plan.max_ctx as usize);
    let exponents = values::exponents(store, spec)?;
    let codes: BTreeSet<String> = matrices.iter().filter(|(_, m)| m.code == 1).map(|(name, _)| name.clone()).collect();
    let mut names: Vec<_> = sizes.keys().copied().collect();
    names.sort_unstable_by_key(|name| split_layer(name).map(|(l, _)| l));
    let mut visited = BTreeSet::new();
    let mut total = 0u64;
    link.pool(|pool| {
        let mut previous = None;
        for name in names {
            let m = matrices.remove(name);
            if !keep(name) {
                continue;
            }
            let layer = split_layer(name).map(|(l, _)| l);
            if layer != previous {
                for s in 0..store.shard_count() {
                    store.drop_shard_cache(s);
                }
                previous = layer;
                if layer.is_some_and(|l| l % 8 == 0) {
                    eprintln!("ROWPACK layer={layer:?} packed={total}");
                }
            }
            let data = match name {
                "sp_parent" | "sp_depth" => crate::engine::qwen4::chain_table(name, sizes[name]).into(),
                "rope_c" => Source::from(&cos[..]),
                "rope_s" => Source::from(&sin[..]),
                _ if m.is_some_and(|m| m.count == 256 && m.code == 2) => {
                    match experts.remove(name).ok_or("missing expert bank")? {
                        Some(bank) => Source::mapped(bank),
                        None => packer.pack_weight(name)?.into(),
                    }
                }
                "W_lm" | "embed_table" => vocabulary(name, packer.pack_weight(name)?)?,
                _ if name.strip_suffix("#t").is_some_and(|w| w.ends_with("hc_W_inj")) => {
                    // The checkpoint has the weights of a stream together, as this bank does.
                    packer.pack_weight(name.trim_end_matches("#t"))?.into()
                }
                _ => match constants.get(name) {
                    Some(d) => d.bytes(|k| {
                        scales.get(k).map(Vec::as_slice).ok_or_else(|| format!("missing scale {k}"))
                    })?.into(),
                    None => packer.pack_weight(copied(name).unwrap_or(name))?.into(),
                },
            };
            let data = values::rescale(name, data, &exponents, |matrix| codes.contains(matrix))?;
            let bytes = data.bytes().len() as u64;
            if bytes != sizes[name] {
                return Err(format!("incorrect {name} length {bytes} vs {}", sizes[name]).into());
            }
            let dst = place(name)?;
            if !visited.insert(dst.address()) || dst.bytes() != bytes {
                return Err(format!("invalid weight owner of {name}").into());
            }
            match m {
                Some(m) if m.code == 2 => pool.pack_kn(name, dst, data, m, super::super::finite_piece)?,
                // The codes of an expert bank, transposed for the routed products.
                Some(m) if m.count > 1 => pool.pack_kn(name, dst, data, m, |_| Ok(()))?,
                // Those of a dense product are already in their device rows, as is a copy by rows.
                _ => super::place(pool, name, dst, data, name == "embed_table" || copied(name).is_some())?,
            }
            total += bytes;
        }
        Ok(())
    })?;
    if !matrices.is_empty() || !experts.is_empty() {
        return Err("unbound matrix".into());
    }
    Ok(total)
}
