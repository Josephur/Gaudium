//! What a DFusion checkpoint belongs to: the target, its tokenizer and the drafter, by digest and in words.

use super::wire::{Reader, Writer};
use crate::dfusion::{curriculum::LabelCheck, model::Backend};
use crate::sha256::Sha256;
use std::{
    fs::{self, File},
    io::{Read, Seek, SeekFrom},
    path::Path,
};

/// What a load must have for a file to fit it, in words a person can act on. The digest of the
/// [`Binding`] decides; this says why it refused, and what to load instead.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Needs {
    /// The format of the target's weights, by its name on the page. LBF16 counts as BF16.
    pub weights: String,
    /// The format of the cached keys.
    pub keys: String,
    /// The folder name of the drafter's checkpoint; empty without one.
    pub drafter: String,
}

impl Needs {
    const LONGEST: usize = 128;
    /// The most [`write`](Self::write) appends.
    pub const MAX_BYTES: usize = 3 * (8 + Self::LONGEST);

    fn fields(&self) -> [&String; 3] {
        [&self.weights, &self.keys, &self.drafter]
    }

    // TODO(proof #1217): what is written is at most MAX_BYTES and is read back unchanged.
    pub(super) fn writable(&self) -> bool {
        self.fields().iter().all(|s| s.len() <= Self::LONGEST)
    }

    pub(super) fn write(&self, w: &mut Writer) {
        self.fields().iter().for_each(|s| w.bytes(s.as_bytes()));
    }

    pub(super) fn read(r: &mut Reader) -> Result<Self, String> {
        let mut next = || {
            let text = std::str::from_utf8(r.bytes()?).map_err(|_| "invalid DFusion requirement")?;
            if text.len() > Self::LONGEST || text.chars().any(char::is_control) {
                return Err("invalid DFusion requirement".to_string());
            }
            Ok(text.to_string())
        };
        Ok(Self { weights: next()?, keys: next()?, drafter: next()? })
    }

    /// The parts in which `self` differs from `other`, in words; every part without another.
    pub(crate) fn beside(&self, other: Option<&Self>) -> String {
        let differs = |f: fn(&Self) -> &String| other.is_none_or(|o| f(o) != f(self));
        let mut all = Vec::new();
        if differs(|n| &n.weights) {
            use crate::engine::load_formats::Weights;
            let label = Weights::ALL.into_iter().find(|w| w.word() == self.weights).map(Weights::label);
            all.push(format!("{} weights", label.unwrap_or(&self.weights)));
        }
        if differs(|n| &n.keys) {
            all.push(format!("{} cache keys", self.keys.to_uppercase()));
        }
        if differs(|n| &n.drafter) {
            all.push(if self.drafter.is_empty() { "no drafter".into() } else { format!("the drafter {}", self.drafter) });
        }
        all.join(", ")
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Binding {
    pub kind: Backend,
    pub vocab: u32,
    pub digest: [u8; 32],
    /// `None` in a file of the first versions.
    pub needs: Option<Needs>,
}
impl Binding {
    // TODO(proof #1217): the digest alone decides which load a file fits, never its words.
    pub(crate) fn fits(&self, load: &Self) -> bool {
        (self.kind, self.vocab, self.digest) == (load.kind, load.vocab, load.digest)
    }

    pub(crate) fn new(
        model: &Path,
        draft: Option<&Path>,
        kind: Backend,
        vocab: u32,
        precision: &str,
    ) -> Result<Self, String> {
        let mut h = Sha256::new();
        h.update_str("DFusion head v1");
        h.update_str(kind.id());
        h.update_u64(vocab as u64);
        h.update_str(precision);
        for (i, dir) in std::iter::once(model).chain(draft).enumerate() {
            h.update_u64(i as u64);
            fingerprint(dir, &mut h, i == 0)
                .map_err(|e| format!("DFusion fingerprint {}: {e}", dir.display()))?;
        }
        Ok(Self {
            kind,
            vocab,
            digest: h.finalize(),
            needs: None,
        })
    }
}

/// The files in `dir` that say how a target's text becomes tokens.
pub(in crate::dfusion) fn tokenizer_files(dir: &Path) -> std::io::Result<Vec<String>> {
    use crate::tokenizer::{tiktoken, tokenizer_file_of_dir, TokenizerFile};
    // Keep the v1 digest unchanged for ordinary tokenizer.json models.
    // A rank table also depends on its selected special-token dictionary.
    match tokenizer_file_of_dir(dir) {
        Some(TokenizerFile::Json(path)) | Some(TokenizerFile::Tekken(path)) => Ok(vec![path
            .strip_prefix(dir)
            .map_err(std::io::Error::other)?
            .to_string_lossy()
            .into_owned()]),
        Some(TokenizerFile::Tiktoken(_)) => {
            let dictionary = tiktoken::config_of_dir(dir).map(|(name, _)| name.into());
            Ok(std::iter::once(tiktoken::TIKTOKEN_FILE.into()).chain(dictionary).collect())
        }
        None => Err(std::io::Error::other("no tokenizer for the target model")),
    }
}

// A portable, bounded identity check. Read configs and tokenizer in full, the
// shard manifest and representative ranges of every shard. Not an integrity
// proof for the model files themselves. Moving a model leaves its ID intact.
/// The file in `dir` that describes the checkpoint (`config.json`, else `params.json` for
/// NemoChonk checkpoints). Checkpoints with a `config.json` always hash `"config.json"` so their
/// existing fingerprints stay unchanged.
fn config_file(dir: &Path) -> &'static str {
    if dir.join("config.json").is_file() || !dir.join("params.json").is_file() {
        "config.json"
    } else {
        "params.json"
    }
}

pub(in crate::dfusion) fn fingerprint(dir: &Path, h: &mut Sha256, target: bool) -> std::io::Result<()> {
    let mut files = vec![config_file(dir).to_owned()];
    if target {
        files.extend(tokenizer_files(dir)?);
    }
    let mut shards = Vec::new();
    for entry in fs::read_dir(dir)? {
        let name = entry?.file_name();
        let Some(s) = name.to_str() else { continue };
        if s.ends_with(".safetensors") || s.ends_with(".safetensors.index.json") {
            shards.push(s.to_owned())
        }
    }
    if !shards.iter().any(|s| s.ends_with(".safetensors")) {
        return Err(std::io::Error::other("no weight shards"));
    }
    shards.sort();
    let mut block = vec![0u8; 65536];
    for name in files.into_iter().chain(shards) {
        let mut f = File::open(dir.join(&name))?;
        let len = f.metadata()?.len();
        h.update_str(&name);
        h.update_u64(len);
        if name.ends_with(".safetensors") && len > 4 * block.len() as u64 {
            for offset in [0, len / 3, len / 3 * 2, len - block.len() as u64] {
                f.seek(SeekFrom::Start(offset))?;
                f.read_exact(&mut block)?;
                h.update(&block);
            }
        } else {
            loop {
                let n = f.read(&mut block)?;
                if n == 0 {
                    break;
                }
                h.update(&block[..n]);
            }
        }
    }
    Ok(())
}

#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct Stats {
    pub trained: u64,
    pub accepted: u64,
    pub proposed: u64,
    pub requests: u64,
    pub validation: Option<f64>,
    pub speed: Option<f64>,
    pub bypass: bool,
    pub candidate: Option<f64>,
    pub candidate_speed: Option<f64>,
    pub labels: LabelCheck,
}
impl Stats {
    pub fn observe(&mut self, accepted: u64, proposed: u64) {
        self.accepted = self.accepted.saturating_add(accepted);
        self.proposed = self.proposed.saturating_add(proposed);
        self.requests = self.requests.saturating_add(1);
    }
}
