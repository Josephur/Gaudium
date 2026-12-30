//! Reads and checks the configuration files of an image pipeline, and its time schedule.

use super::*;
use crate::json::{parse_json, JsonValue as J};
use crate::model_spec::ModelSpec;
use crate::vision::VisionSpec;

pub(super) fn read(dir: &Path, name: &str) -> Result<J> {
    let p = dir.join(name);
    let s = std::fs::read_to_string(&p).map_err(|e| format!("{}: {e}", p.display()))?;
    parse_json(&s).map_err(|e| format!("{name}: {e}"))
}

fn check(j: &J, fields: &str) -> Result<()> {
    let expected = parse_json(fields).map_err(err)?;
    for (key, v) in expected.as_object().unwrap() {
        if j.get(key) != Some(v) {
            return Err(format!(
                "unsupported Qwen-Image component: expected {key}={}",
                v.dump()
            ));
        }
    }
    Ok(())
}

pub(super) struct Config {
    pub text: ModelSpec,
    pub vision: VisionSpec,
    pub layers: usize,
    pub mean: Vec<f32>,
    pub std: Vec<f32>,
    pub schedule: Schedule,
}

pub(super) enum Schedule {
    Saved(Vec<f32>),
    Dynamic {
        base: f64,
        slope: f64,
        terminal: f64,
    },
}

fn number(j: &J, key: &str) -> Result<f64> {
    j.get(key)
        .and_then(J::as_f64)
        .filter(|x| x.is_finite())
        .ok_or_else(|| format!("invalid {key}"))
}

fn vector(j: &J, key: &str) -> Result<Vec<f32>> {
    j.get(key)
        .and_then(J::as_array)
        .ok_or_else(|| format!("missing {key}"))?
        .iter()
        .map(|x| {
            x.as_f64()
                .map(|x| x as f32)
                .filter(|f| f.is_finite())
                .ok_or_else(|| format!("invalid {key}"))
        })
        .collect()
}

impl Schedule {
    pub fn parse(index: &J, s: &J) -> Result<Self> {
        check(
            s,
            r#"{"_class_name":"FlowMatchEulerDiscreteScheduler","shift":1.0,"num_train_timesteps":1000,"invert_sigmas":false,"stochastic_sampling":false,"use_beta_sigmas":false,"use_exponential_sigmas":false,"use_karras_sigmas":false}"#,
        )?;
        if index.get("sample_sigmas").is_some() {
            check(s, r#"{"use_dynamic_shifting":false,"shift_terminal":null}"#)?;
            let grid = vector(index, "sample_sigmas")?;
            if grid.len() != 8
                || grid[0] != 1.
                || grid.windows(2).any(|p| p[1] <= 0. || p[1] >= p[0])
            {
                return Err("invalid Turbo sample_sigmas".into());
            }
            return Ok(Self::Saved(grid));
        }
        check(
            s,
            r#"{"use_dynamic_shifting":true,"time_shift_type":"exponential"}"#,
        )?;
        let lo = number(s, "base_image_seq_len")?;
        let hi = number(s, "max_image_seq_len")?;
        let a = number(s, "base_shift")?;
        let b = number(s, "max_shift")?;
        let terminal = number(s, "shift_terminal")?;
        if !(lo > 0. && hi > lo && b >= a && terminal > 0. && terminal < 1.) {
            return Err("invalid flow schedule".into());
        }
        let slope = (b - a) / (hi - lo);
        Ok(Self::Dynamic {
            base: a - lo * slope,
            slope,
            terminal,
        })
    }

    pub fn steps(&self) -> usize {
        match self {
            Self::Saved(v) => v.len(),
            Self::Dynamic { .. } => 40,
        }
    }

    // TODO(rusty-bends-overhaul): every accepted schedule descends strictly from one to zero, once.
    pub fn grid(&self, tokens: usize, steps: Option<usize>) -> Result<Vec<f32>> {
        let n = steps.unwrap_or(self.steps());
        let mut grid = match self {
            Self::Saved(g) if n == g.len() => g.clone(),
            Self::Saved(_) => return Err("Turbo requires its saved eight steps".into()),
            Self::Dynamic {
                base,
                slope,
                terminal,
            } if (2..=200).contains(&n) => {
                let e = (base + slope * tokens as f64).exp();
                let sigma = |i: usize| e / (e + i as f64 / (n - i) as f64);
                let stretch = (1. - terminal) / (1. - sigma(n - 1));
                (0..n)
                    .map(|i| (1. - (1. - sigma(i)) * stretch) as f32)
                    .collect()
            }
            _ => return Err("steps must be 2 through 200".into()),
        };
        grid.push(0.);
        if grid.windows(2).any(|p| !p[0].is_finite() || p[0] <= p[1]) {
            return Err("degenerate flow schedule".into());
        }
        Ok(grid)
    }
}

const DIT_LAYOUT: &str = r#"{"_class_name":"QwenImage21Transformer2DModel","num_layers":32,"attention_head_dim":128,"num_attention_heads":32,"context_in_dim":4096,"in_channels":64,"out_channels":64,"patch_size":1,"mlp_ratio":3,"axes_dims_rope":[16,56,56],"causal_condition":true,"eps":1e-6}"#;

impl Config {
    pub fn load(dir: &Path) -> Result<Self> {
        let index = read(dir, "model_index.json")?;
        check(&index, r#"{"_class_name":"QwenImage21Pipeline"}"#)?;
        for (name, class) in [
            ("processor", "Qwen3VLProcessor"),
            ("text_encoder", "Qwen3VLForConditionalGeneration"),
            ("transformer", "QwenImage21Transformer2DModel"),
            ("scheduler", "FlowMatchEulerDiscreteScheduler"),
            ("vae", "AutoencoderKLQwenImage21"),
        ] {
            if index
                .get(name)
                .and_then(J::as_array)
                .and_then(|a| a.get(1))
                .and_then(J::as_str)
                != Some(class)
            {
                return Err(format!("expected {class} for {name}"));
            }
        }
        let t = read(dir, "text_encoder/config.json")?;
        let text = ModelSpec::from_config_json(&t.dump()).map_err(err)?;
        text.validate().map_err(err)?;
        crate::engine::embed::validate_encoder_geometry(&text)?;
        check(
            &t,
            r#"{"architectures":["Qwen3VLForConditionalGeneration"],"model_type":"qwen3_vl"}"#,
        )?;
        let tc = t.get("text_config").ok_or("missing text_config")?;
        check(
            tc,
            r#"{"attention_bias":false,"hidden_act":"silu","hidden_size":4096,"num_hidden_layers":36,"intermediate_size":12288,"max_position_embeddings":262144,"rms_norm_eps":1e-6,"vocab_size":151936,"rope_theta":5000000}"#,
        )?;
        check(
            tc.get("rope_scaling").ok_or("missing M-RoPE")?,
            r#"{"mrope_interleaved":true,"mrope_section":[24,20,20],"rope_type":"default"}"#,
        )?;
        let processor = if dir.join("processor/processor_config.json").is_file() {
            read(dir, "processor/processor_config.json")?
                .get("image_processor")
                .cloned()
                .ok_or("missing image_processor")?
        } else {
            read(dir, "processor/preprocessor_config.json")?
        };
        check(
            &processor,
            r#"{"do_convert_rgb":true,"resample":3,"rescale_factor":0.00392156862745098,"image_mean":[0.5,0.5,0.5],"image_std":[0.5,0.5,0.5],"do_normalize":true,"do_rescale":true,"do_resize":true,"merge_size":2,"patch_size":16,"temporal_patch_size":2}"#,
        )?;
        let vision = VisionSpec::from_json(&t.dump(), Some(&processor.dump()))?;
        if vision.min_pixels != 65536 || vision.max_pixels != 16_777_216 {
            return Err("unsupported image processor size limits".into());
        }
        check(
            t.get("vision_config").ok_or("missing vision_config")?,
            r#"{"depth":27,"in_channels":3,"hidden_act":"gelu_pytorch_tanh","patch_size":16,"temporal_patch_size":2,"spatial_merge_size":2,"hidden_size":1152,"num_heads":16,"intermediate_size":4304,"out_hidden_size":4096,"deepstack_visual_indexes":[8,16,24],"num_position_embeddings":2304}"#,
        )?;
        let d = read(dir, "transformer/config.json")?;
        check(&d, DIT_LAYOUT)?;
        let v = read(dir, "vae/config.json")?;
        check(
            &v,
            r#"{"_class_name":"AutoencoderKLQwenImage21","in_channels":4,"out_channels":4,"z_dim":64,"base_dim":96,"decoder_base_dim":144,"dim_mult":[1,2,4,8,8],"num_res_blocks":2,"is_residual":true,"scale_factor_spatial":16,"temperal_downsample":[false,true,true,true],"patch_size":null,"attn_scales":[]}"#,
        )?;
        let mean = vector(&v, "latents_mean")?;
        let std = vector(&v, "latents_std")?;
        if mean.len() != Z || std.len() != Z || std.iter().any(|v| *v <= 0.) {
            return Err("invalid RGBA latent statistics".into());
        }
        let schedule = Schedule::parse(&index, &read(dir, "scheduler/scheduler_config.json")?)?;
        Ok(Self {
            text,
            vision,
            layers: number(&d, "num_layers")? as usize,
            mean,
            std,
            schedule,
        })
    }
}

#[test]
fn schedules_follow_the_pipeline() {
    let wrong = parse_json(&DIT_LAYOUT.replace("[16,56,56]", "[24,20,20]")).unwrap();
    assert!(check(&wrong, DIT_LAYOUT).is_err());
    let common = r#""_class_name":"FlowMatchEulerDiscreteScheduler","shift":1.0,"num_train_timesteps":1000,"invert_sigmas":false,"stochastic_sampling":false,"use_beta_sigmas":false,"use_exponential_sigmas":false,"use_karras_sigmas":false"#;
    let base=parse_json(&format!(r#"{{{common},"use_dynamic_shifting":true,"base_shift":0.5,"max_shift":0.9,"base_image_seq_len":256,"max_image_seq_len":8192,"time_shift_type":"exponential","shift_terminal":0.02}}"#)).unwrap();
    let grid = Schedule::parse(&J::Null, &base)
        .unwrap()
        .grid(4096, None)
        .unwrap();
    assert_eq!(
        (grid.len(), grid[0], grid[39], grid[40]),
        (41, 1., 0.02, 0.)
    );
    let turbo = parse_json(&format!(
        r#"{{{common},"use_dynamic_shifting":false,"shift_terminal":null}}"#
    ))
    .unwrap();
    let index = parse_json(
        r#"{"sample_sigmas":[1.0,0.978453,0.95418,0.926626,0.89508,0.845148,0.704534,0.414568]}"#,
    )
    .unwrap();
    let fixed = Schedule::parse(&index, &turbo).unwrap();
    assert_eq!(fixed.grid(256, None).unwrap()[7..], [0.414568, 0.]);
    assert!(fixed.grid(256, Some(40)).is_err());
    assert!(Schedule::parse(&index, &base).is_err());
    assert!(Schedule::parse(&J::Null, &turbo).is_err());
}
