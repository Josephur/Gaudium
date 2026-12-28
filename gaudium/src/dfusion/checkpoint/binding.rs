use crate::dfusion::{curriculum::LabelCheck, model::Backend};
use crate::synapse::recipe_cache::Sha256;
use std::{
    fs::{self, File},
    io::{Read, Seek, SeekFrom},
    path::Path,
};

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Binding {
    pub kind: Backend,
    pub vocab: u32,
    pub digest: [u8; 32],
}
impl Binding {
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
pub(in crate::dfusion) fn fingerprint(dir: &Path, h: &mut Sha256, target: bool) -> std::io::Result<()> {
    let mut files = vec!["config.json".to_owned()];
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
