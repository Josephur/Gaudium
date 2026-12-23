//! Load one full-K, Kn matrix per checkpoint projection. The short HC
//! injection has its own matrix. Both projection outputs then have the
//! exact row pitch their consumers read, without overlapping N strips.
use super::super::planner::{RowsBindings, RowsPlan};
use super::*;
use std::collections::BTreeSet;

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(in super::super) struct Matrix {
    pub k: usize,
    pub n: usize,
    pub count: usize,
}
impl Matrix {
    fn bytes(self) -> Option<usize> {
        self.k
            .checked_mul(self.n)?
            .checked_mul(2)?
            .checked_mul(self.count)
    }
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
    let mut add = |name: &str, k: u64, n: u64, count: usize| -> Result<()> {
        let matrix = Matrix {
            k: usize::try_from(k)?,
            n: usize::try_from(n)?,
            count,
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
            add(&format!("{prefix}_W_dn"), 8192, 256, 1)?;
            add(&format!("{prefix}_W_inj"), 8192, 4, 1)?;
        } else {
            add(name, d.shape.k, d.shape.n, 1)?;
        }
    }
    for l in 0..p.expert_layers() {
        add(&format!("L{l}_EW12"), 2048, 1024, 256)?;
        add(&format!("L{l}_EW3"), 512, 2048, 256)?;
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
        || (Matrix { k, n, count: 1 }).bytes() != Some(src.len())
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
    lease.verify()?;
    check_store(store, spec)?;
    let mut progress = live.weight_upload();
    let mut matrices = catalog(plan)?;
    let mut experts = BTreeMap::new();
    for (name, m) in &matrices {
        if m.count == 256 {
            experts.insert(name.clone(), expert_bank(store, spec, name)?);
        }
    }
    let ext = ExtPacker::new(store, spec, Default::default(), None);
    let mut packer = Qwen4Packer::new(store, spec);
    packer.base.ext = Some(&ext);
    let (cos, sin) = packer.build_rope_tables(plan.max_ctx as usize);
    let mut tmp = vec![0u8; CHUNK];
    let mut names: Vec<_> = plan.layout.weights_iter().map(|p| p.0).collect();
    names.sort_unstable_by_key(|name| split_layer(name).map(|(l, _)| l));
    let mut previous = None;
    let mut visited = BTreeSet::new();
    let mut total = 0u64;
    for name in names {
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
        let bank = b.bank(name)?;
        if !visited.insert(bank.address()) || !hbm.span().contains(bank) {
            return Err("invalid weight owner".into());
        }
        let m = matrices.remove(name);
        let data: Cow<'_, [u8]> = match name {
            "sp_parent" | "sp_depth" => {
                Cow::Owned(crate::engine::qwen4::chain_table(name, bank.bytes()))
            }
            "rope_c" => Cow::Borrowed(&cos),
            "rope_s" => Cow::Borrowed(&sin),
            _ if m.is_some_and(|m| m.count == 256) => {
                Cow::Borrowed(experts.remove(name).ok_or("missing expert bank")?)
            }
            _ => packer.pack_weight(name)?,
        };
        if data.len() as u64 != bank.bytes() {
            return Err(
                format!("incorrect {name} length {} vs {}", data.len(), bank.bytes()).into(),
            );
        }
        let mapped = matches!(name, "W_lm" | "embed_table") || m.is_some_and(|m| m.count == 256);
        if mapped {
            if !matches!(data, Cow::Borrowed(_)) {
                return Err(format!("expected mapped {name}").into());
            }
            advise_sequential(&data);
        }
        let mut cursor = 0;
        let mut write = |start: usize, piece: &[u8]| -> Result<()> {
            let part = bank.subspan(start as u64, piece.len() as u64)?;
            if start != cursor || piece.is_empty() || piece.len() > CHUNK {
                return Err("invalid transfer coverage".into());
            }
            cursor += piece.len();
            if m.is_some() || name == "embed_table" {
                super::super::finite(&[piece]).map_err(|e| format!("{name}: {e}"))?;
            }
            let off = part.address() - hbm.address();
            lease.verify()?;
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
        if let Some(m) = m {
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
        total += cursor as u64;
    }
    if !matrices.is_empty() || !experts.is_empty() {
        return Err("unbound matrix".into());
    }
    eprintln!("ROWPACK complete bytes={total} banks={}", visited.len());
    Ok(())
}
#[cfg(test)]
mod tests {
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
