//! The lookup tables of a load on several cards: one copy in the server's memory, read by all of them.
use super::super::ple_storage::direct_prefix_reserve;
use crate::engine::{direct_host, host_table::{Owner, Share}, qwen4_ple::direct_ple_requested_bytes, qwen4_ple_ram::ResidentTable};
use crate::engine::shared::config::Qwen3Config as EngineConfig;
use crate::safetensors::SafetensorsStore;
use std::sync::Arc;

struct Tables {
    kept: Vec<Arc<ResidentTable>>,
    share: Arc<Share>,
}

impl Owner for Tables {
    fn share(&self) -> Arc<Share> {
        Arc::clone(&self.share)
    }

    fn loaded(&mut self) -> Result<(), String> {
        self.kept.iter().for_each(|t| t.begin());
        Ok(())
    }
}

/// The tables the cards of `cfg` read, if this model has some that go to memory. Refused before any card is
/// opened if they were asked for and do not fit.
// TODO(rusty-bends-overhaul): the tables of a group are counted once, and its cards' prompts share what is left.
pub(crate) fn tables(cfg: &EngineConfig) -> Result<Option<Box<dyn Owner>>, String> {
    let spec = crate::engine::model_spec(&cfg.model_dir)?;
    let bytes = direct_ple_requested_bytes(&cfg.model_dir, cfg.ple_tier);
    if !crate::engine::mme_moe::v2_model(&spec) || bytes == 0 {
        return Ok(None);
    }
    let tier = cfg.ple_tier.unwrap_or_default();
    let store = SafetensorsStore::open(&cfg.model_dir).map_err(|e| format!("open safetensors: {e}"))?;
    let ple = super::multi::batch::open_ple(&cfg.model_dir, &store, &spec)?;
    let (kept, prompts) = match ple.kept_for_cards() {
        // (another alias of this checkpoint has them in memory: they are counted already)
        Some(kept) => (kept, None),
        None => {
            let (fits, prompts) = direct_host::share(cfg.host_cache.as_ref(), bytes);
            if !fits && tier.is_auto() {
                (Vec::new(), Some(prompts))
            } else {
                let reserve = direct_prefix_reserve(cfg).map(|n| n.min(prompts));
                (ple.keep_for_cards(tier, reserve)?, Some(prompts))
            }
        }
    };
    let places = kept.iter().filter_map(|t| t.place()).collect();
    Ok(Some(Box::new(Tables { kept, share: Arc::new(Share { places, prompts }) })))
}
