//! A single externally leased Qwen4 owner behind the ordinary HTTP server.
//! All requests use the same admission, tokenizer, queue and response code.
use super::{GenEngine, Qwen3Config, ServerConfig, KV_CHUNK};
use crate::engine::fp8_graph::WeightPrecision;
use std::path::PathBuf;

pub(super) struct Direct {
    h6: PathBuf,
    nic: Option<PathBuf>,
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    options: crate::engine::qwen4::direct::Options,
    pub(super) resident_bytes: u64,
}

impl Direct {
    pub(super) fn load(&self, cfg: &Qwen3Config) -> Result<Box<dyn GenEngine>, String> {
        #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
        {
            crate::engine::qwen4::direct::load_with_profile(
                cfg,
                &self.h6,
                None,
                self.options,
                None,
                self.nic.as_deref(),
            )
        }
        #[cfg(not(all(target_os = "linux", target_arch = "x86_64")))]
        {
            let _ = (cfg, &self.h6, &self.nic);
            Err("--q4-direct requires Linux x86-64".into())
        }
    }
}

// Keep endpoint options shared. A hardware, model or recipe switch needs
// explicit support before a Direct process may accept it.
fn allowed(flag: &str) -> bool {
    matches!(
        flag,
        "--serve"
            | "--q4-direct"
            | "--q4-direct-g2r1"
            | "--q4-direct-plan"
            | "--q4-direct-nic"
            | "--host"
            | "--port"
            | "--model"
            | "--kernels"
            | "--ui-dir"
            | "--max-ctx"
            | "--model-ctx"
            | "--parallel"
            | "--precision"
            | "--no-cache"
            | "--no-vision"
            | "--lazy"
            | "--verbose"
            | "--idle-park"
            | "--api-key"
            | "--loop-guard"
            | "--response-store"
            | "--response-store-mb"
            | "--max-choices"
            | "--tls-cert"
            | "--tls-key"
            | "--tls-http"
            | "--hsts-max-age"
            | "--a2ui"
            | "--a2ui-prompt"
            | "--effort-levels"
            | "--debug-endpoints"
            | "--mcp-proxy"
            | "--mcp-proxy-allow"
            | "--mcp-proxy-allow-private"
            | "--mcp-proxy-ca"
            | "--mcp-proxy-max-mb"
            | "--mcp-proxy-timeout"
            | "--server-name"
            | "--pdf-max-mb"
            | "--pdf-max-pages"
            | "--pdf-max-inflate-mb"
            | "--pdf-max-heap-mb"
            | "--pdf-max-docs"
            | "--pdf-max-forms"
            | "--pdf-max-work"
            | "--files-dir"
            | "--files-quota-gb"
            | "--files-max-mb"
            | "--files-max-count"
    )
}

/// Run a single Qwen4 text server inside an existing external card lease.
pub fn run_direct_server(
    mut cfg: ServerConfig,
    flags: &[&str],
    h6: PathBuf,
    nic: Option<PathBuf>,
    reader: Option<&str>,
    schedule: Option<&str>,
) -> Result<(), String> {
    if !cfg!(all(target_os = "linux", target_arch = "x86_64")) {
        return Err("--q4-direct requires Linux x86-64".into());
    }
    if let Some(flag) = flags.iter().find(|f| !allowed(f)) {
        return Err(format!("--serve --q4-direct does not support {flag}"));
    }
    let [model] = cfg.models.as_slice() else {
        return Err("--serve --q4-direct requires one Qwen4-35B-A3B model".into());
    };
    if cfg.max_ctx != KV_CHUNK
        || cfg.parallel != 1
        || cfg.card_queue.is_some()
        || cfg.mock_engine.is_some()
        || cfg.ghost_drafts
        || cfg.turn_prefill
        || cfg.embeddings
        || cfg.per_model.iter().any(|(id, opts)| {
            id != &model.id
                || opts.parallel.is_some_and(|n| n != 1)
                || opts.max_ctx.is_some_and(|n| n != KV_CHUNK)
                || opts.own_mtp
                || opts.draft_model.is_some()
                || !matches!(
                    opts.precision,
                    None | Some(WeightPrecision::Bf16 | WeightPrecision::Auto)
                )
        })
    {
        return Err(
            "--serve --q4-direct requires BF16, K=0, one lane, context 4096 and an external lease"
                .into(),
        );
    }
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    let options = crate::engine::qwen4::direct::Options::parse(reader, schedule)?;
    #[cfg(not(all(target_os = "linux", target_arch = "x86_64")))]
    let _ = (reader, schedule);
    if !h6.is_file()
        || nic
            .as_ref()
            .is_some_and(|p| !p.is_absolute() || !p.is_dir())
    {
        return Err(
            "--serve --q4-direct needs an H6 file and an absolute directory for any NIC profile"
                .into(),
        );
    }
    let mut spec = crate::engine::model_spec(&model.dir)?;
    if !crate::engine::mme_moe::v2_model(&spec) || spec.fp8_quantized {
        return Err("--serve --q4-direct requires the Qwen4-35B-A3B BF16 checkpoint".into());
    }
    spec.moe_routed = true;
    let owner = Direct {
        h6,
        nic,
        #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
        options,
        #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
        resident_bytes: options.serving_bytes(&spec)?,
        #[cfg(not(all(target_os = "linux", target_arch = "x86_64")))]
        resident_bytes: 0,
    };
    cfg.vision = false;
    // Even opening the codec library maps libSynapse.so. Direct text
    // serving must not initialize the hardware video decoder.
    cfg.vdec.mode = crate::verified::VdecMode::VdecModeCpu;
    cfg.vdec.hbm_bps = 0;
    cfg.no_cache = true;
    cfg.cache_ram_bytes = Some(0);
    cfg.recipe_preparation = super::RecipePreparation::OnDemand;
    super::run_server_with(cfg, Some(owner))
}

#[cfg(test)]
mod tests {
    #[test]
    fn direct_options_reject_unwired_modes() {
        for f in [
            "--mock-engine",
            "--cache-dir",
            "--turn-prefill",
            "--card-queue",
            "--vision-host",
            "--draft-model",
            "--kv-cache",
            "--prefix-cache",
            "--profile-steps",
            "--xray",
            "--new-feature",
        ] {
            assert!(!super::allowed(f), "{f}");
        }
        for f in [
            "--model",
            "--q4-direct",
            "--q4-direct-nic",
            "--q4-direct-plan",
            "--q4-direct-g2r1",
            "--tls-cert",
            "--api-key",
            "--a2ui",
            "--mcp-proxy",
            "--no-vision",
        ] {
            assert!(super::allowed(f), "{f}");
        }
    }
}
