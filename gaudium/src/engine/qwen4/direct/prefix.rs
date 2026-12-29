//! Local, explicit decode comparison across two exclusive card owners. Carry
//! only live prompt state. The second process computes the head, including the
//! first prediction. Files contain private user activations and require trust.
use super::{
    super::{Q4Plan, KV_CHUNK},
    resident::Result,
};
use crate::graph::GraphBuilder;
use crate::synapse::recipe_cache::{sha256_hex, Sha256};
use std::{
    fs::{self, DirBuilder, File, OpenOptions},
    io::{Read, Write},
    os::unix::fs::{DirBuilderExt, MetadataExt, OpenOptionsExt},
    path::{Path, PathBuf},
};

const MAGIC: &[u8; 8] = b"GQ4PF01\0";
/// The mark of a file with the chunk states of Direct. Wave keeps the recurrence in another form,
/// so neither engine finds a file of the other.
const CHUNK_MAGIC: &[u8; 8] = b"GQ4PF02\0";
pub(in super::super) const RESIDUAL: &str = "L39_R_out";
const LAST_BYTES: usize = 4 * 2048 * 2;

#[derive(Clone, Copy)]
enum Kind {
    /// A state with two sides, of which a step reads one and writes the other.
    State,
    /// The chunk state of the recurrence, updated in place: all of it.
    Chunk,
    Last,
    K,
    V,
    Index,
    Block,
}

struct Field {
    name: String,
    kind: Kind,
    bytes: usize,
}

// A V tile interleaves the first and second groups of 64 rows. Even the
// first few tokens can therefore use rows beyond the logical prompt length.
// Mirrors attn_prep_gaudi2.c and qsa_gather_gaudi2.c.
fn v_row(row: usize) -> usize {
    (row & !127) + 2 * (row & 63) + ((row & 127) >> 6)
}

impl Field {
    /// Number of heads, per-head allocation, live rows and row width in bytes.
    fn geometry(&self, prompt: usize) -> (usize, usize, usize, usize) {
        let (heads, rows, width) = match self.kind {
            Kind::State | Kind::Chunk | Kind::Last => (1, 1, self.bytes),
            Kind::K | Kind::V => (2, prompt, 512),
            Kind::Index => (1, prompt, 256),
            Kind::Block => (1, prompt / 4, 256),
        };
        (heads, self.bytes / heads, rows, width)
    }

    fn packed_size(&self, prompt: usize) -> usize {
        let (heads, _, rows, width) = self.geometry(prompt);
        heads * rows * width
    }

    // TODO(rusty-bends-overhaul): Each live logical row maps injectively within
    // the head's allocation. No inactive slot is exported or reused.
    fn pack(
        &self,
        prompt: usize,
        out: &mut Vec<u8>,
        mut read: impl FnMut(usize, &mut [u8]) -> Result<()>,
    ) -> Result<()> {
        let (heads, stride, rows, width) = self.geometry(prompt);
        if rows == 0 {
            return Ok(());
        }
        for head in 0..heads {
            if matches!(self.kind, Kind::V) {
                let mut buf = vec![0; rows.next_multiple_of(128) * width];
                read(head * stride, &mut buf)?;
                for row in 0..rows {
                    let offset = v_row(row) * width;
                    out.extend_from_slice(&buf[offset..offset + width]);
                }
            } else {
                let start = out.len();
                out.resize(start + rows * width, 0);
                read(head * stride, &mut out[start..])?;
            }
        }
        Ok(())
    }

    fn unpack(&self, prompt: usize, packed: &[u8]) -> Vec<u8> {
        let (heads, stride, rows, width) = self.geometry(prompt);
        let mut out = vec![0; self.bytes];
        for head in 0..heads {
            for row in 0..rows {
                let src = (head * rows + row) * width;
                let index = if matches!(self.kind, Kind::V) {
                    v_row(row)
                } else {
                    row
                };
                let dst = head * stride + index * width;
                out[dst..dst + width].copy_from_slice(&packed[src..src + width]);
            }
        }
        out
    }

    fn validate(&self, raw: &[u8]) -> Result<()> {
        if matches!(self.kind, Kind::State | Kind::Chunk) {
            if raw
                .as_chunks::<4>()
                .0
                .iter()
                .any(|b| !f32::from_le_bytes(*b).is_finite())
            {
                return Err(format!("nonfinite prefill state {}", self.name).into());
            }
        } else {
            super::finite(&[raw])?;
        }
        Ok(())
    }
}

// Identity of this local checkpoint, including the targets of shard symlinks.
// This detects accidental reuse after a checkpoint change. The caller owns
// both the model directory and the archive.
fn identity(dir: &Path) -> Result<Sha256> {
    let mut paths = Vec::new();
    for item in fs::read_dir(dir)? {
        let path = item?.path();
        if matches!(
            path.extension().and_then(|s| s.to_str()),
            Some("safetensors" | "json")
        ) {
            paths.push(path);
        }
    }
    paths.sort();
    let mut h = Sha256::new();
    h.update(MAGIC);
    for path in paths {
        let md = path.metadata()?;
        if !md.is_file() {
            return Err("expected a regular checkpoint file".into());
        }
        h.update(
            path.file_name()
                .ok_or("missing checkpoint filename")?
                .as_encoded_bytes(),
        );
        h.update(&[0]);
        for n in [
            md.dev(),
            md.ino(),
            md.len(),
            md.mtime() as u64,
            md.mtime_nsec() as u64,
        ] {
            h.update(&n.to_le_bytes());
        }
    }
    Ok(h)
}

pub(in super::super) struct Archive {
    dir: PathBuf,
    checkpoint: Sha256,
    magic: &'static [u8; 8],
    fields: Vec<Field>,
}

impl Archive {
    // TODO(rusty-bends-overhaul): Both prompt parities map every restored
    // field to its own complete span, separate from the normalization
    // output and weights needed by the read-only first prediction.
    pub(super) fn check_bindings(&self, view: &super::planner::Bindings<'_>) -> Result<()> {
        for odd in [false, true] {
            let output = view.tensor("F_xn", odd)?;
            let weight = view.tensor("F_hc_norm_w", odd)?;
            if output.bytes() != LAST_BYTES as u64 || output.overlaps(weight) {
                return Err("invalid restored normalization layout".into());
            }
            let mut live = vec![output, weight];
            for f in &self.fields {
                let span = view.tensor(&f.name, odd)?;
                let other = view.tensor(&f.name, !odd)?;
                let pair_ok = match f.kind {
                    Kind::State => !span.overlaps(other),
                    _ => span == other,
                };
                if !pair_ok
                    || span.bytes() != f.bytes as u64
                    || live.iter().any(|&s| s.overlaps(span))
                {
                    return Err(format!("invalid prefill binding for {}", f.name).into());
                }
                live.push(span);
            }
        }
        Ok(())
    }

    // TODO(rusty-bends-overhaul): Only the local graph defines names, order,
    // extents and types. No address, shape or length is supplied by the file.
    pub(in super::super) fn open(
        dir: &Path,
        model: &Path,
        graph: &GraphBuilder,
        create: bool,
    ) -> Result<Self> {
        let mut p = Q4Plan::default();
        p.add_model_graph(graph);
        let magic = match (p.pairs.len(), p.states.len(), p.kv.len()) {
            (61, 0, 40) => MAGIC,
            (31, 90, 40) => CHUNK_MAGIC,
            _ => return Err("unexpected prefill state layout".into()),
        };
        let mut fields = vec![Field {
            name: RESIDUAL.into(),
            kind: Kind::Last,
            bytes: LAST_BYTES,
        }];
        for (name, bytes) in p.pairs {
            let expected = match name.rsplit('_').next() {
                Some("ps") => 294_912,
                Some("cs") => 98_304,
                Some("S") => 2_097_152,
                _ => return Err(format!("unsupported state {name}").into()),
            };
            if bytes != expected {
                return Err(format!("unexpected state extent {name}").into());
            }
            fields.push(Field {
                name: format!("{name}_in"),
                kind: Kind::State,
                bytes: bytes as usize,
            });
        }
        for (name, bytes) in p.states {
            let expected = match name.rsplit('_').next() {
                Some("gs") => 4_194_304,
                Some("gk") => 2_097_152,
                Some("gd") => 3_145_728,
                _ => return Err(format!("unsupported state {name}").into()),
            };
            if bytes != expected {
                return Err(format!("unexpected state extent {name}").into());
            }
            fields.push(Field { name, kind: Kind::Chunk, bytes: bytes as usize });
        }
        for (name, bytes) in p.kv {
            let (kind, expected) = match name.rsplit('_').next() {
                Some("kcache") => (Kind::K, 2 * KV_CHUNK * 512),
                Some("vcache") => (Kind::V, 2 * KV_CHUNK * 512),
                Some("ikcache") => (Kind::Index, KV_CHUNK * 256),
                Some("ibcache") => (Kind::Block, KV_CHUNK / 4 * 256),
                _ => return Err(format!("unsupported cache {name}").into()),
            };
            if bytes != expected {
                return Err(format!("unexpected cache extent {name}").into());
            }
            fields.push(Field {
                name,
                kind,
                bytes: bytes as usize,
            });
        }
        let checkpoint = identity(model)?;
        if create {
            DirBuilder::new().mode(0o700).create(dir)?;
        } else if !dir.is_dir() {
            return Err("missing local prefill directory".into());
        }
        Ok(Self {
            dir: dir.to_owned(),
            checkpoint,
            magic,
            fields,
        })
    }

    fn layout(&self, prompt: &[i32]) -> Result<(PathBuf, Vec<u8>, usize)> {
        if prompt.is_empty()
            || prompt.len() > KV_CHUNK as usize
            || prompt.iter().any(|id| !(0..248_320).contains(id))
        {
            return Err("invalid prompt for archived prefill".into());
        }
        let mut key = self.checkpoint.clone();
        for id in prompt {
            key.update(&id.to_le_bytes());
        }
        let mut header = self.magic.to_vec();
        header.extend_from_slice(&key.finalize());
        let path = self.dir.join(sha256_hex(&header));
        let size = self
            .fields
            .iter()
            .map(|f| f.packed_size(prompt.len()))
            .sum::<usize>();
        Ok((path, header, size))
    }

    /// A Wave address and a Direct binding describe the same logical field.
    /// Only packed live rows enter the private, checkpoint-bound file.
    pub(super) fn save_state(
        &self,
        prompt: &[i32],
        mut read: impl FnMut(&str, usize, &mut [u8]) -> Result<()>,
    ) -> Result<()> {
        let (path, mut data, size) = self.layout(prompt)?;
        data.reserve_exact(size + 32);
        for f in &self.fields {
            let start = data.len();
            f.pack(prompt.len(), &mut data, |offset, dst| {
                read(&f.name, offset, dst)
            })?;
            f.validate(&data[start..])?;
        }
        if data.len() != self.magic.len() + 32 + size {
            return Err("incomplete prefill export".into());
        }
        let mut digest = Sha256::new();
        digest.update(&data);
        data.extend_from_slice(&digest.clone().finalize());
        let mut file = OpenOptions::new()
            .write(true)
            .create_new(true)
            .mode(0o600)
            .open(path)?;
        file.write_all(&data)?;
        file.sync_all()?;
        crate::log_behind!(
            "[gaudium] saved private prefill for {} tokens ({size} state bytes)",
            prompt.len()
        );
        crate::log_behind!("[gaudium] qwen4 prefill sha256: {}", digest.finalize_hex());
        Ok(())
    }

    pub(super) fn restore(
        &self,
        prompt: &[i32],
        mut upload: impl FnMut(&str, &[u8]) -> Result<()>,
    ) -> Result<()> {
        let (path, header, size) = self.layout(prompt)?;
        let expected = header.len() + size + 32;
        let file = File::open(path)
            .map_err(|e| format!("open prefill of this engine for this checkpoint and prompt: {e}"))?;
        let md = file.metadata()?;
        if !md.is_file() || md.len() != expected as u64 {
            return Err("wrong prefill archive extent".into());
        }
        let mut data = Vec::with_capacity(expected);
        file.take(expected as u64 + 1).read_to_end(&mut data)?;
        if data.len() != expected || !data.starts_with(&header) {
            return Err("wrong checkpoint, prompt or prefill version".into());
        }
        let (payload, checksum) = data.split_at(expected - 32);
        let mut digest = Sha256::new();
        digest.update(payload);
        if digest.clone().finalize() != checksum {
            return Err("prefill checksum mismatch".into());
        }
        // Validate all values before the first state transfer.
        let mut pos = header.len();
        for f in &self.fields {
            let end = pos + f.packed_size(prompt.len());
            f.validate(&payload[pos..end])?;
            pos = end;
        }
        pos = header.len();
        for f in &self.fields {
            let end = pos + f.packed_size(prompt.len());
            upload(&f.name, &f.unpack(prompt.len(), &payload[pos..end]))?;
            pos = end;
        }
        crate::log_behind!(
            "[gaudium] restored {} prompt tokens from {size} private state bytes",
            prompt.len()
        );
        crate::log_behind!("[gaudium] qwen4 prefill sha256: {}", digest.finalize_hex());
        Ok(())
    }
}

#[cfg(test)]
mod tests;
