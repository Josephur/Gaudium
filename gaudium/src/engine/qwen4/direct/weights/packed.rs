//! Load one full-K, Kn matrix per checkpoint projection. The short HC
//! injection has its own matrix. Both projection outputs then have the
//! exact row pitch their consumers read, without overlapping N strips.
use super::super::planner::{RowsBindings, RowsPlan};
use super::*;
use crate::engine::direct_fp8::{self, Derived};
use std::collections::BTreeSet;

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(in super::super) struct Matrix {
    pub k: usize,
    pub n: usize,
    pub count: usize,
    /// Bytes per element: 2 for a BF16 Kn matrix, 1 for FP8 codes (Nk
    /// for a dense product, Kn for a routed expert bank).
    pub code: usize,
}
impl Matrix {
    fn bytes(self) -> Option<usize> {
        self.k
            .checked_mul(self.n)?
            .checked_mul(self.code)?
            .checked_mul(self.count)
    }
    pub(in super::super) const fn fp8(self) -> bool {
        self.code == 1
    }
}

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
    let code = if p.layout.fp8_experts() { 1 } else { 2 };
    for l in 0..p.expert_layers() {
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

// Bound transposition workspace even for the 248320-column head. A stripe
// contains whole K rows in the destination. Each batch of eight vocabulary
// elements is read just once per stripe, with the final strip kept short.
// TODO(rusty-bends-overhaul): every source element (n,k) goes to (k,n) once.
fn stripes(
    src: &[u8],
    tmp: &mut [u8],
    k: usize,
    n: usize,
    mut emit: impl FnMut(usize, &[u8]) -> Result<()>,
) -> Result<()> {
    if k == 0
        || n == 0
        || (Matrix { k, n, count: 1, code: 2 }).bytes() != Some(src.len())
        || tmp.len() < n * 2
    {
        return Err("invalid packed matrix size".into());
    }
    if src.len() <= tmp.len() {
        if n.is_multiple_of(8) {
            let dst = &mut tmp[..src.len()];
            transpose(src, dst, k, n)?;
            return emit(0, dst);
        }
        return emit(0, &super::super::transpose_bf16(src, k * 2, n * 2));
    }
    let step = (tmp.len() / (n * 2)).min(k);
    let input = src.as_chunks::<2>().0;
    for k0 in (0..k).step_by(step) {
        let rows = (k - k0).min(step);
        let out = &mut tmp[..rows * n * 2];
        let dst = out.as_chunks_mut::<2>().0;
        for n0 in (0..n).step_by(8) {
            let size = (n - n0).min(8);
            if size == 8 {
                let group: [_; 8] = std::array::from_fn(|i| &input[(n0 + i) * k + k0..][..rows]);
                for (j, row) in dst.chunks_exact_mut(n).enumerate() {
                    let values: [_; 8] = std::array::from_fn(|i| group[i][j]);
                    row[n0..n0 + 8].copy_from_slice(&values);
                }
            } else {
                for j in 0..rows {
                    for i in 0..size {
                        dst[j * n + n0 + i] = input[(n0 + i) * k + k0 + j];
                    }
                }
            }
        }
        emit(k0 * n * 2, out)?;
    }
    Ok(())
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
    lease.verify()?;
    let mut progress = live.weight_upload();
    let mut tmp = vec![0u8; CHUNK];
    let mut visited = BTreeSet::new();
    let total = each_weight(plan, store, spec, fp8, |_| true, |name, m, data, mapped| {
        let bank = b.bank(name)?;
        if !visited.insert(bank.address()) || !hbm.span().contains(bank) || bank.bytes() != data.len() as u64 {
            return Err("invalid weight owner".into());
        }
        let mut cursor = 0;
        let mut write = |start: usize, piece: &[u8]| -> Result<()> {
            let part = bank.subspan(start as u64, piece.len() as u64)?;
            if start != cursor || piece.is_empty() || piece.len() > CHUNK {
                return Err("invalid transfer coverage".into());
            }
            cursor += piece.len();
            if m.is_some_and(|m| !m.fp8()) || name == "embed_table" {
                super::super::finite(&[piece]).map_err(|e| format!("{name}: {e}"))?;
            }
            let off = part.address() - hbm.address();
            lease.before_program()?;
            session
                .upload_range(hbm, off, piece)
                .map_err(|e| format!("upload {name} at {off}: {e}"))?;
            progress.completed(piece.len());
            let n = piece.len().min(CACHE_LINE as usize);
            for pos in [0, piece.len() - n] {
                if (start == 0 && pos == 0) || (start + pos + n == data.len() && data.len() > n) {
                    if session.download_range(hbm, off + pos as u64, n as u64)? != piece[pos..][..n]
                    {
                        return Err(format!("{name} readback failed at {}", off + pos as u64).into());
                    }
                }
            }
            Ok(())
        };
        // FP8 codes are already in their device rows.
        if let Some(m) = m.filter(|m| !m.fp8()) {
            let size = data.len() / m.count;
            for (i, source) in data.chunks_exact(size).enumerate() {
                stripes(source, &mut tmp, m.k, m.n, |pos, bytes| {
                    write(i * size + pos, bytes)
                })?;
                if mapped {
                    advise_dontneed(source);
                }
            }
        } else {
            for (i, source) in data.chunks(CHUNK).enumerate() {
                write(i * CHUNK, source)?;
                if mapped {
                    advise_dontneed(source);
                }
            }
        }
        if cursor != data.len() {
            return Err("incomplete weight upload".into());
        }
        Ok(())
    })?;
    eprintln!("ROWPACK complete bytes={total} banks={}", visited.len());
    Ok(())
}
/// Produce every model weight of a plan in its device byte order, layer by
/// layer: `f(name, matrix, bytes, mapped)`. `keep` selects the names (all of
/// them for an upload). Returns the bytes produced.
// TODO(rusty-bends-overhaul): every weight of the layout is produced once,
// with exactly its planned bytes, and no planned matrix is left unbound.
#[allow(clippy::too_many_arguments)]
pub(in super::super) fn each_weight(
    plan: &RowsPlan,
    store: &SafetensorsStore,
    spec: &ModelSpec,
    fp8: &Fp8Source,
    keep: impl Fn(&str) -> bool,
    mut f: impl FnMut(&str, Option<Matrix>, &[u8], bool) -> Result<()>,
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
        if m.count == 256 && !m.fp8() && keep(name) {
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
    let mut names: Vec<_> = sizes.keys().copied().collect();
    names.sort_unstable_by_key(|name| split_layer(name).map(|(l, _)| l));
    let mut previous = None;
    let mut total = 0u64;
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
                eprintln!("ROWPACK layer={layer:?} loaded={total}");
            }
        }
        let data: Cow<'_, [u8]> = match name {
            "sp_parent" | "sp_depth" => {
                Cow::Owned(crate::engine::qwen4::chain_table(name, sizes[name]))
            }
            "rope_c" => Cow::Borrowed(&cos),
            "rope_s" => Cow::Borrowed(&sin),
            _ if m.is_some_and(|m| m.count == 256 && !m.fp8()) => {
                Cow::Borrowed(experts.remove(name).ok_or("missing expert bank")?)
            }
            _ => match constants.get(name) {
                Some(d) => Cow::Owned(d.bytes(|k| {
                    scales.get(k).map(Vec::as_slice).ok_or_else(|| format!("missing scale {k}"))
                })?),
                None => packer.pack_weight(name)?,
            },
        };
        let data = match m {
            Some(m) if m.fp8() && m.count > 1 => Cow::Owned(kn_codes(&data, m)?),
            _ => data,
        };
        if data.len() as u64 != sizes[name] {
            return Err(
                format!("incorrect {name} length {} vs {}", data.len(), sizes[name]).into(),
            );
        }
        let mapped = matches!(name, "W_lm" | "embed_table") || m.is_some_and(|m| m.count == 256 && !m.fp8());
        if mapped {
            if !matches!(data, Cow::Borrowed(_)) {
                return Err(format!("expected mapped {name}").into());
            }
            advise_sequential(&data);
        }
        f(name, m, &data, mapped)?;
        total += data.len() as u64;
    }
    if !matrices.is_empty() || !experts.is_empty() {
        return Err("unbound matrix".into());
    }
    Ok(total)
}

/// Transpose the FP8 codes of an expert bank from the converter's N rows of
/// K to the K rows of N the routed products read.
// TODO(rusty-bends-overhaul): a bijection inside each expert: code (n, k) of
// expert e moves to (k, n) of the same expert, and the extent is unchanged.
fn kn_codes(src: &[u8], m: Matrix) -> Result<Vec<u8>> {
    const TILE: usize = 64;
    let size = m.k * m.n;
    if !m.fp8() || size == 0 || Some(src.len()) != m.bytes() {
        return Err("incorrect FP8 expert bank".into());
    }
    let mut out = vec![0u8; src.len()];
    let workers = std::thread::available_parallelism().map_or(1, |n| n.get()).min(16);
    let share = m.count.div_ceil(workers) * size;
    std::thread::scope(|scope| {
        for (src, out) in src.chunks(share).zip(out.chunks_mut(share)) {
            scope.spawn(move || {
                for (src, out) in src.chunks_exact(size).zip(out.chunks_exact_mut(size)) {
                    for n0 in (0..m.n).step_by(TILE) {
                        for k0 in (0..m.k).step_by(TILE) {
                            for n in n0..(n0 + TILE).min(m.n) {
                                for k in k0..(k0 + TILE).min(m.k) {
                                    out[k * m.n + n] = src[n * m.k + k];
                                }
                            }
                        }
                    }
                }
            });
        }
    });
    Ok(out)
}

#[cfg(test)]
mod tests {
    #[test]
    fn expert_codes_transpose_inside_each_expert() {
        for (k, n, count) in [(2048, 1024, 3), (512, 2048, 2), (7, 130, 40), (65, 64, 1)] {
            let m = Matrix { k, n, count, code: 1 };
            let src: Vec<u8> = (0..k * n * count).map(|i| ((i * 31) ^ (i / 239)) as u8).collect();
            let out = kn_codes(&src, m).unwrap();
            for e in 0..count {
                for (i, j) in [(0, 0), (k - 1, 0), (0, n - 1), (k - 1, n - 1), (k / 2, n / 3)] {
                    assert_eq!(out[e * k * n + i * n + j], src[e * k * n + j * k + i]);
                }
            }
            let back = kn_codes(&out, Matrix { k: n, n: k, ..m }).unwrap();
            assert_eq!(back, src);
            assert!(kn_codes(&src[1..], m).is_err());
        }
        let bf16 = Matrix { k: 2, n: 2, count: 1, code: 2 };
        assert!(kn_codes(&[0; 8], bf16).is_err());
    }

    use super::*;
    #[test]
    fn complete_kn_across_k_stripes_and_n_edges() {
        for (k, n) in [
            (64, 1),
            (8192, 4),
            (64, 7),
            (128, 8),
            (7, 13),
            (19, 31),
            (128, 256),
            (8, 248320),
        ] {
            let input: Vec<u8> = (0..2 * k * n)
                .map(|i| ((i * 31) ^ (i / 239)) as u8)
                .collect();
            let expected = super::super::super::transpose_bf16(&input, 2 * k, 2 * n);
            for width in [1, 3, 128] {
                let mut tmp = vec![0; 2 * n * width.min(k)];
                let mut output = vec![];
                stripes(&input, &mut tmp, k, n, |start, data| {
                    assert_eq!(start, output.len());
                    output.extend_from_slice(data);
                    Ok(())
                })
                .unwrap();
                assert_eq!(output, expected);
            }
        }
    }
}
