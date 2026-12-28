//! Safe Rust Shell wrappers around the build-time verified Bend 2 core (`verified/*.bend`).

pub use gaudium_base::core::*;
pub mod inkling2;

pub mod vision {
    pub use gaudium_base::core::vision::*;
    use crate::model_spec::ModelFamily;
    use crate::verified::{vis_drafter_ok, VisDrafter};

/// Whether a model of `family` decoded with the drafter `kind` (`None`: plain decode; else the
/// server's drafter kinds `dspine`, `dflash2`, `mtp`) may be loaded with its vision tower. The
/// kind and the family name the drafter (a Qwen model's `mtp` is its own MTP head, a Gemma 4
/// model's is its `-assistant` checkpoint, Inkling 2's is its block drafter over the target's
/// hidden states); the verified `vis_drafter_ok` decides. A pairing not listed here is
/// [`VisDrafter::VdOther`], which never runs with images. The server reads the kind off the
/// drafter's directory name, so `dspine` names the DSpine drafter only for the family it was
/// validated on.
pub fn drafter_runs_with_vision(kind: Option<&str>, family: ModelFamily) -> bool {
    use ModelFamily as F;
    vis_drafter_ok(match (kind, family) {
        (None, _) => VisDrafter::VdNone,
        // The seed consumes only generated token IDs. Image rows remain
        // private to the target's host-vision prefill.
        (Some("dfusion"), F::Qwen35Dense | F::Qwen4Moe | F::MuseGlimmer) => VisDrafter::VdNone,
        (Some("dflash2"), F::MuseGlimmer) => VisDrafter::VdBlock,
        // the kind is read off the drafter's directory name, so "dspine" is also what any other
        // drafter checkpoint is called: only the family DSpine passed the suite on counts as it
        (Some("dspine"), F::Qwen35Dense) => VisDrafter::VdDSpine,
        (Some("dflash2"), F::Qwen35Dense) => VisDrafter::VdBlock,
        (Some("mtp"), F::Qwen35Dense) => VisDrafter::VdMtp,
        (Some("mtp"), F::Qwen35Moe) => VisDrafter::VdMtpMoe,
        (Some("dflash2"), F::Qwen35Moe) => VisDrafter::VdBlockMoe,
        (Some("dflash2"), F::Qwen4Moe) => VisDrafter::VdBlockQwen4,
        (Some("mtp"), F::Qwen4Moe) => VisDrafter::VdMtpQwen4,
        (Some("dflash2+mtpgate"), F::Qwen4Moe) => VisDrafter::VdBlockMtpQwen4,
        (Some("mtp"), F::Inkling2) => VisDrafter::VdStates,
        (Some("mtp"), F::NemoChonk) => VisDrafter::VdStates,
        (Some("dflash2"), F::NemoChonk) => VisDrafter::VdBlock,
        (Some("dspine"), F::NemoChonk) => VisDrafter::VdDSpine,
        (Some("mtp"), F::Gemma4) => VisDrafter::VdAssistant,
        _ => VisDrafter::VdOther,
    })
}

    #[cfg(test)]
    mod drafter_tests {
        use super::*;

    #[test]
    fn only_validated_drafters_run_with_the_tower() {
        use ModelFamily as F;
        // today's validated set (token-identical to K=0 with images on the card): plain decode,
        // DSpine, a dense or mixture-of-experts Qwen model's DFlash2 drafter and own MTP head,
        // Inkling 2's own drafter, and Gemma 4's -assistant drafter (the server's "mtp" kind for
        // that family)
        for f in [
            F::Qwen3,
            F::Qwen35Dense,
            F::Qwen35Moe,
            F::Qwen4Moe,
            F::Gemma4,
            F::Inkling2,
        ] {
            assert!(drafter_runs_with_vision(None, f));
            assert!(!drafter_runs_with_vision(Some("something new"), f));
        }
        for family in [F::Qwen35Dense, F::Qwen4Moe, F::MuseGlimmer] {
            assert!(drafter_runs_with_vision(Some("dfusion"), family));
        }
        assert!(drafter_runs_with_vision(Some("dflash2"), F::MuseGlimmer));
        assert!(drafter_runs_with_vision(Some("dspine"), F::Qwen35Dense));
        // a drafter directory named neither *dflash* nor *-assistant is called "dspine" by the
        // server; for another family it is not the DSpine drafter that passed the suite
        for f in [F::Qwen3, F::Qwen35Moe, F::Qwen4Moe, F::Gemma4, F::Inkling2] {
            assert!(!drafter_runs_with_vision(Some("dspine"), f), "{f:?}");
        }
        assert!(drafter_runs_with_vision(Some("dflash2"), F::Qwen35Dense));
        assert!(drafter_runs_with_vision(Some("mtp"), F::Qwen35Dense));
        assert!(drafter_runs_with_vision(Some("mtp"), F::Inkling2));
        assert!(drafter_runs_with_vision(Some("mtp"), F::Gemma4));
        assert!(drafter_runs_with_vision(Some("mtp"), F::Qwen35Moe));
        assert!(drafter_runs_with_vision(Some("dflash2"), F::Qwen35Moe));
        assert!(drafter_runs_with_vision(Some("dflash2"), F::Qwen4Moe));
        assert!(drafter_runs_with_vision(Some("mtp"), F::Qwen4Moe));
        assert!(drafter_runs_with_vision(Some("dflash2+mtpgate"), F::Qwen4Moe));
        for f in [F::Qwen3, F::Qwen35Dense, F::Qwen35Moe, F::Gemma4, F::Inkling2] {
            assert!(!drafter_runs_with_vision(Some("dflash2+mtpgate"), f), "{f:?}");
        }
        // a Gemma 4 block drafter embeds prompt rows of its own and is not implemented with images
        assert!(!drafter_runs_with_vision(Some("dflash2"), F::Gemma4));
        assert!(!drafter_runs_with_vision(Some("dflash2"), F::Inkling2));
    }
    }
}
