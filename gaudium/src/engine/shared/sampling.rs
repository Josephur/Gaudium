//! The sampler settings of a request: refused before a load when unusable, and in the form the card reads.

use super::gen_params::Qwen3GenParams;
use crate::sampler::{DevSampleParams, SampleParams};

/// Device form of a request's sampler settings.
pub(crate) fn dev_params(params: &Qwen3GenParams, vocab: u64) -> DevSampleParams {
    SampleParams {
        temperature: params.temperature,
        top_k: params.top_k,
        top_p: params.top_p,
        min_p: params.min_p,
        seed: params.seed,
        coupled: params.coupled,
        draft_trunc: params.draft_trunc,
    }
    .to_dev(vocab)
}

/// Reject unusable sampler settings before loading the model or starting a
/// request. The BF16 logits readout uses the same sampler as Wave.
pub fn validate_sampler(p: &Qwen3GenParams) -> Result<(), String> {
    if !p.temperature.is_finite()
        || p.temperature < 0.0
        || (p.temperature > 0.0 && !p.temperature.recip().is_finite())
        || !(0.0..=1.0).contains(&p.top_p)
        || !(0.0..=1.0).contains(&p.min_p)
    {
        return Err("invalid Direct sampler temperature, top_p or min_p".into());
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn request_parameters_map_to_the_device_form() {
        let p = Qwen3GenParams {
            temperature: 0.5,
            top_k: 20,
            top_p: 0.95,
            min_p: 0.0,
            seed: 0x1_0000_0002,
            coupled: false,
            ..Qwen3GenParams::default()
        };
        let d = dev_params(&p, 248_320);
        assert_eq!(d.f[0], 2.0);
        assert_eq!(d.f[1], crate::sampler::DELTA / 2.0);
        assert_eq!(d.i[0], 20);
        assert_eq!((d.i[1], d.i[2]), (2, 1));
        assert_eq!(d.i[3], crate::sampler::F_TOPP | crate::sampler::F_DTRUNC);
        let c = dev_params(&Qwen3GenParams { coupled: true, ..p }, 248_320);
        assert_ne!(c.i[3] & crate::sampler::F_COUPLED, 0);
    }
}
