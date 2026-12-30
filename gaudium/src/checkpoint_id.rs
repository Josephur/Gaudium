//! The identity of a checkpoint folder, for files that hold what its weights computed or became:
//! saved prompts and packed weights. It notices weights changed in place, by their file time.
//! (The learning files of DFusion bind a checkpoint by [`crate::dfusion`]'s own digest, which has
//! no file times and must stay as it is.)
use crate::{safetensors::indexed_shards, synapse::recipe_cache::Sha256};
use std::{
    fs::{self, File, Metadata},
    io::{Error, Read, Result, Seek, SeekFrom},
    path::Path,
    time::UNIX_EPOCH,
};

/// Largest configuration, index or shard header read in full.
const MAX_TEXT: u64 = 64 << 20;
/// Bytes read at the start, the middle and the end of a shard's weights.
const SAMPLE: usize = 64 << 10;
const INDEX: &str = "model.safetensors.index.json";

/// Adds the checkpoint in `dir` to `h`: its configuration, its index, and every weight file a load
/// may open: those the index names, in folders below it too, and those beside them that it does not
/// name (a drafter's own file). Links are followed. Of each file its name, length and modification
/// time in nanoseconds count, and its text or, of a shard, the header and three samples.
///
/// Not noticed: bytes changed between the samples by a writer that sets the old file time again.
// TODO(rusty-bends-overhaul): two folders with equal digests have equal names, lengths, file times,
// headers and samples of every weight file a load opens.
pub(crate) fn hash_checkpoint(h: &mut Sha256, dir: &Path) -> Result<()> {
    if crate::gguf::looks_like_gguf(dir) {
        return hash_gguf(h, dir);
    }
    hash_checkpoint_files(h, dir, "config.json", INDEX)
}

/// Adds a GGUF checkpoint (single file or split shards) to `h`: every shard's name, length,
/// modification time, full header up to `data_start` (bounded by `MAX_TEXT`), and three samples
/// of its tensor data section.
fn hash_gguf(h: &mut Sha256, path: &Path) -> Result<()> {
    let g = crate::gguf::Gguf::open(path).map_err(|e| at(path, e))?;
    h.update_str("gguf-checkpoint-v1");
    h.update_u64(g.files.len() as u64);
    let mut buf = vec![0; SAMPLE];
    for shard in &g.files {
        let name = shard
            .path
            .file_name()
            .map(|n| n.to_string_lossy().into_owned())
            .unwrap_or_default();
        let mut f = File::open(&shard.path).map_err(|e| at(&shard.path, e))?;
        let meta = f.metadata().map_err(|e| at(&shard.path, e))?;
        let len = meta.len();
        h.update_str(&name);
        h.update_u64(len);
        hash_time(h, &meta)?;
        let header = shard.data_start.min(len).min(MAX_TEXT);
        h.update_u64(header);
        hash_run(h, &mut f, &mut buf, header)?;
        let start = shard.data_start.min(len);
        let weights = len - start;
        let sample = SAMPLE as u64;
        if weights <= 3 * sample {
            f.seek(SeekFrom::Start(start))?;
            hash_run(h, &mut f, &mut buf, weights)?;
        } else {
            for from in [start, start + (weights - sample) / 2, len - sample] {
                f.seek(SeekFrom::Start(from))?;
                h.update_u64(from);
                hash_run(h, &mut f, &mut buf, sample)?;
            }
        }
    }
    Ok(())
}

/// Use the same config and shard manifest as the loader, including consolidated checkpoints.
pub(crate) fn hash_checkpoint_files(h: &mut Sha256, dir: &Path, config: &str, index: &str) -> Result<()> {
    hash_text(h, &dir.join(config))?;
    let index = dir.join(index);
    let mut named = Vec::new();
    match File::open(&index) {
        Ok(f) => {
            h.update_u64(1);
            let text = hash_open_text(h, f, &index)?;
            named = shards_in(&index, &text)?;
        }
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => h.update_u64(0),
        Err(e) => return Err(at(&index, e)),
    }
    let beside = shards_beside(dir, &named)?;
    if named.is_empty() && beside.is_empty() {
        return Err(Error::other("no weight shards"));
    }
    // (without an index the files beside the configuration are all there is)
    for group in [named, beside].iter().filter(|g| !g.is_empty()) {
        h.update_u64(group.len() as u64);
        for name in group {
            let path = dir.join(name);
            hash_shard(h, name, &path).map_err(|e| at(&path, e))?;
        }
    }
    Ok(())
}

/// The weight files the index `text` names, sorted.
fn shards_in(index: &Path, text: &[u8]) -> Result<Vec<String>> {
    let mut named = indexed_shards(text).map_err(|e| at(index, e))?;
    named.sort();
    Ok(named)
}

/// The weight files in `dir` that are not among `named`, sorted.
fn shards_beside(dir: &Path, named: &[String]) -> Result<Vec<String>> {
    let mut beside = Vec::new();
    for entry in fs::read_dir(dir)? {
        let name = entry?.file_name().to_string_lossy().into_owned();
        if name.ends_with(".safetensors") && named.binary_search(&name).is_err() {
            beside.push(name);
        }
    }
    beside.sort();
    Ok(beside)
}

/// The files of the checkpoint in `dir` that [`hash_checkpoint`] takes, for a person: a line each with the
/// length, the modification time and the name.
pub(crate) fn describe(dir: &Path) -> Result<String> {
    if crate::gguf::looks_like_gguf(dir) {
        let g = crate::gguf::Gguf::open(dir).map_err(|e| at(dir, e))?;
        let mut out = String::new();
        for shard in &g.files {
            let m = fs::metadata(&shard.path).map_err(|e| at(&shard.path, e))?;
            let secs = m.modified()?.duration_since(UNIX_EPOCH).map_or(0, |d| d.as_secs());
            let name = shard
                .path
                .file_name()
                .map(|n| n.to_string_lossy().into_owned())
                .unwrap_or_else(|| shard.path.display().to_string());
            out.push_str(&format!("{:>14}  {}  {name}\n", m.len(), crate::server::rfc3339(secs)));
        }
        return Ok(out);
    }
    let index = dir.join(INDEX);
    let (mut names, mut named) = (vec!["config.json".to_owned()], Vec::new());
    if let Ok(f) = File::open(&index) {
        named = shards_in(&index, &hash_open_text(&mut Sha256::new(), f, &index)?)?;
        names.push(INDEX.into());
    }
    names.extend(shards_beside(dir, &named)?);
    names.extend(named);
    let line = |name: String| {
        let path = dir.join(&name);
        let m = fs::metadata(&path).map_err(|e| at(&path, e))?;
        let secs = m.modified()?.duration_since(UNIX_EPOCH).map_or(0, |d| d.as_secs());
        Ok(format!("{:>14}  {}  {name}\n", m.len(), crate::server::rfc3339(secs)))
    };
    names.into_iter().map(line).collect()
}

fn at(path: &Path, e: impl std::fmt::Display) -> Error {
    Error::other(format!("{}: {e}", path.display()))
}

fn hash_time(h: &mut Sha256, meta: &Metadata) -> Result<()> {
    let (after, d) = match meta.modified()?.duration_since(UNIX_EPOCH) {
        Ok(d) => (1, d),
        Err(e) => (0, e.duration()),
    };
    for n in [after, d.as_secs(), d.subsec_nanos().into()] {
        h.update_u64(n);
    }
    Ok(())
}

pub(crate) fn hash_text(h: &mut Sha256, path: &Path) -> Result<Vec<u8>> {
    hash_open_text(h, File::open(path).map_err(|e| at(path, e))?, path)
}

fn hash_open_text(h: &mut Sha256, f: File, path: &Path) -> Result<Vec<u8>> {
    let meta = f.metadata().map_err(|e| at(path, e))?;
    if meta.len() > MAX_TEXT {
        return Err(at(path, format!("{} bytes, over the {MAX_TEXT} a checkpoint's text may have", meta.len())));
    }
    let mut text = Vec::with_capacity(meta.len() as usize);
    f.take(MAX_TEXT).read_to_end(&mut text).map_err(|e| at(path, e))?;
    hash_time(h, &meta)?;
    h.update_u64(text.len() as u64);
    h.update(&text);
    Ok(text)
}

/// The next `n` bytes of `f`.
fn hash_run(h: &mut Sha256, f: &mut File, buf: &mut [u8], mut n: u64) -> Result<()> {
    while n > 0 {
        let part = n.min(buf.len() as u64) as usize;
        f.read_exact(&mut buf[..part])?;
        h.update(&buf[..part]);
        n -= part as u64;
    }
    Ok(())
}

pub(crate) fn hash_shard(h: &mut Sha256, name: &str, path: &Path) -> Result<()> {
    let mut f = File::open(path)?;
    let meta = f.metadata()?;
    let len = meta.len();
    h.update_str(name);
    h.update_u64(len);
    hash_time(h, &meta)?;
    let mut buf = vec![0; SAMPLE];
    // The header: names, types, shapes and places of the tensors.
    let mut start = 0;
    if len >= 8 {
        let mut n = [0; 8];
        f.read_exact(&mut n)?;
        h.update(&n);
        let header = u64::from_le_bytes(n);
        if (1..=MAX_TEXT).contains(&header) && 8 + header <= len {
            hash_run(h, &mut f, &mut buf, header)?;
            start = 8 + header;
        }
    }
    let (weights, sample) = (len - start, SAMPLE as u64);
    if weights <= 3 * sample {
        f.seek(SeekFrom::Start(start))?;
        return hash_run(h, &mut f, &mut buf, weights);
    }
    for from in [start, start + (weights - sample) / 2, len - sample] {
        f.seek(SeekFrom::Start(from))?;
        h.update_u64(from);
        hash_run(h, &mut f, &mut buf, sample)?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::{path::PathBuf, time::Duration};

    /// A folder of a test, gone with it.
    struct Folder(PathBuf);

    impl Drop for Folder {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    impl Folder {
        /// A checkpoint whose index names one shard, in a folder below it.
        fn indexed(name: &str) -> Self {
            let dir = std::env::temp_dir()
                .join(format!("gaudium-checkpoint-id-{}-{name}", std::process::id()));
            let _ = fs::remove_dir_all(&dir);
            fs::create_dir_all(dir.join("shards")).unwrap();
            fs::write(dir.join("config.json"), "{}").unwrap();
            fs::write(dir.join(INDEX), r#"{"weight_map":{"a":"shards/one.safetensors"}}"#).unwrap();
            fs::write(dir.join("shards/one.safetensors"), shard()).unwrap();
            Self(dir)
        }
        fn id(&self) -> String {
            let mut h = Sha256::new();
            hash_checkpoint(&mut h, &self.0).unwrap();
            h.finalize_hex()
        }
        /// Writes `file` in place with `change`, and sets its old time again, `later` on.
        fn rewrite(&self, file: &str, later: Duration, change: impl FnOnce(&mut Vec<u8>)) {
            let path = self.0.join(file);
            let time = fs::metadata(&path).unwrap().modified().unwrap();
            let mut bytes = fs::read(&path).unwrap();
            change(&mut bytes);
            fs::write(&path, bytes).unwrap();
            let f = File::options().write(true).open(&path).unwrap();
            f.set_modified(time + later).unwrap();
        }
    }

    const HEADER: &[u8] = br#"{"a":{"dtype":"BF16","shape":[524288],"data_offsets":[0,1048576]}}"#;

    /// A shard whose three samples leave most of it out.
    fn shard() -> Vec<u8> {
        let mut out = (HEADER.len() as u64).to_le_bytes().to_vec();
        out.extend(HEADER);
        out.resize(out.len() + (1 << 20), 7);
        out
    }

    const SHARD: &str = "shards/one.safetensors";
    const SAME: Duration = Duration::ZERO;

    #[test]
    fn nemochonk_consolidated_index_and_params_bind_the_nested_shards() {
        let d = Folder::indexed("consolidated");
        let index = "consolidated.safetensors.index.json";
        fs::rename(d.0.join(INDEX), d.0.join(index)).unwrap();
        fs::rename(d.0.join("config.json"), d.0.join("params.json")).unwrap();
        let key = || {
            let mut h = Sha256::new();
            hash_checkpoint_files(&mut h, &d.0, "params.json", index).unwrap();
            h.finalize_hex()
        };
        let first = key();
        d.rewrite(SHARD, SAME, |v| *v.last_mut().unwrap() ^= 1);
        let second = key();
        assert_ne!(first, second);
        d.rewrite("params.json", SAME, |v| v.push(b' '));
        assert_ne!(second, key());
    }

    #[test]
    fn weights_changed_in_place_change_the_identity_of_their_checkpoint() {
        let d = Folder::indexed("place");
        let id = d.id();
        assert_eq!(d.id(), id, "nothing changed");
        // the file time alone
        d.rewrite(SHARD, Duration::from_micros(1), |_| ());
        let later = d.id();
        assert_ne!(later, id);
        // each sample and the header, under the old time and length
        let start = 8 + HEADER.len();
        let mut last = later;
        for at in [start - 3, start, start + (1 << 19), start + (1 << 20) - 1] {
            d.rewrite(SHARD, SAME, |b| b[at] ^= 1);
            let id = d.id();
            assert_ne!(id, last, "byte {at}");
            last = id;
        }
        // between the samples only the file time tells
        d.rewrite(SHARD, SAME, |b| b[start + (1 << 18)] ^= 1);
        assert_eq!(d.id(), last);
        for file in ["config.json", INDEX] {
            d.rewrite(file, SAME, |b| b.push(b' '));
            let id = d.id();
            assert_ne!(id, last, "{file}");
            last = id;
        }
    }

    #[test]
    fn a_checkpoint_is_every_file_a_load_may_open() {
        let d = Folder::indexed("files");
        let named = d.id();
        // a drafter's own file beside those the index names
        fs::write(d.0.join("mtp.safetensors"), shard()).unwrap();
        let both = d.id();
        assert_ne!(both, named);
        d.rewrite("mtp.safetensors", Duration::from_secs(1), |_| ());
        assert_ne!(d.id(), both);
        fs::remove_file(d.0.join("mtp.safetensors")).unwrap();
        assert_eq!(d.id(), named);
        // what a person reads has the same files
        let text = describe(&d.0).unwrap();
        let names: Vec<_> = text.lines().map(|l| l.rsplit(' ').next().unwrap()).collect();
        assert_eq!(names, ["config.json", INDEX, SHARD], "{text}");
        assert!(text.lines().all(|l| l.contains("Z  ")) && text.contains(&format!(" {}  ", shard().len())), "{text}");
        // a shard that is a link: what it leads to counts
        let (one, blob) = (d.0.join(SHARD), d.0.join("shards/blob"));
        fs::rename(&one, &blob).unwrap();
        std::os::unix::fs::symlink("blob", &one).unwrap();
        assert_eq!(d.id(), named);
        d.rewrite("shards/blob", Duration::from_secs(1), |_| ());
        assert_ne!(d.id(), named);
        // no index: the shards beside the configuration; neither: no checkpoint
        fs::remove_file(d.0.join(INDEX)).unwrap();
        let none = hash_checkpoint(&mut Sha256::new(), &d.0).unwrap_err().to_string();
        assert_eq!(none, "no weight shards");
        fs::write(d.0.join("model.safetensors"), shard()).unwrap();
        assert_ne!(d.id(), named);
        // an index that names a missing file
        fs::write(d.0.join(INDEX), r#"{"weight_map":{"a":"gone.safetensors"}}"#).unwrap();
        let gone = hash_checkpoint(&mut Sha256::new(), &d.0).unwrap_err().to_string();
        assert!(gone.contains("gone.safetensors"), "{gone}");
    }
}
