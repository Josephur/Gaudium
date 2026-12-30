//! Host checks of the Gemma 4 image path (no card).

use super::*;
use crate::vision::preprocess::RgbImage;

/// `config.json` of a tower size reduced to the fields the image path reads (the 31B's tower).
pub(crate) const TOWER_31B: &str = r#"{
  "architectures": ["Gemma4ForConditionalGeneration"],
  "model_type": "gemma4",
  "image_token_id": 258880, "boi_token_id": 255999, "eoi_token_id": 258882, "video_token_id": 258884,
  "vision_soft_tokens_per_image": 280,
  "text_config": {"hidden_size": 5376, "pad_token_id": 0, "use_bidirectional_attention": "vision"},
  "vision_config": {
    "model_type": "gemma4_vision", "hidden_size": 1152, "intermediate_size": 4304,
    "num_hidden_layers": 27, "num_attention_heads": 16, "num_key_value_heads": 16, "head_dim": 72,
    "patch_size": 16, "pooling_kernel_size": 3, "position_embedding_size": 10240,
    "rms_norm_eps": 1e-06, "rope_parameters": {"rope_theta": 100.0, "rope_type": "default"},
    "standardize": true, "use_clipped_linears": false, "hidden_activation": "gelu_pytorch_tanh",
    "attention_bias": false, "default_output_length": 280
  }
}"#;

/// The small sizes' tower (E2B: clamped linears, no standardisation).
pub(crate) const TOWER_E2B: &str = r#"{
  "model_type": "gemma4",
  "image_token_id": 258880, "boi_token_id": 255999, "eoi_token_id": 258882,
  "text_config": {"hidden_size": 1536},
  "vision_config": {
    "model_type": "gemma4_vision", "hidden_size": 768, "intermediate_size": 3072,
    "num_hidden_layers": 16, "num_attention_heads": 12, "num_key_value_heads": 12, "head_dim": 64,
    "patch_size": 16, "pooling_kernel_size": 3, "position_embedding_size": 10240,
    "rope_parameters": {"rope_theta": 100.0}, "standardize": false, "use_clipped_linears": true
  }
}"#;

/// The 12B's encoder-free embedder.
pub(crate) const UNIFIED_12B: &str = r#"{
  "architectures": ["Gemma4UnifiedForConditionalGeneration"],
  "model_type": "gemma4_unified",
  "image_token_id": 258880, "boi_token_id": 255999, "eoi_token_id": 258882, "video_token_id": 258884,
  "text_config": {"hidden_size": 3840},
  "vision_config": {
    "model_type": "gemma4_unified_vision", "mm_embed_dim": 3840, "mm_posemb_size": 1120,
    "model_patch_size": 48, "num_soft_tokens": 280, "output_proj_dims": 3840,
    "patch_size": 16, "pooling_kernel_size": 3, "rms_norm_eps": 1e-06
  }
}"#;

const PROCESSOR: &str = r#"{"image_processor": {"do_normalize": false, "do_rescale": true,
  "max_soft_tokens": 280, "patch_size": 16, "pooling_kernel_size": 3, "resample": 3,
  "rescale_factor": 0.00392156862745098}}"#;

fn spec(cfg: &str) -> VisionSpec {
    vision_spec(cfg, Some(PROCESSOR), None).unwrap()
}

#[test]
fn the_count_of_layers_is_bounded() {
    crate::model_spec::assert_layers_bounded(TOWER_31B, r#""num_hidden_layers": 27"#, |t| {
        G4vDims::from_config_json(t).map(|d| d.layers)
    });
}

#[test]
fn the_two_image_paths_parse() {
    let s = spec(TOWER_31B);
    assert_eq!(s.processor, ImageProcessor::Gemma4 { merged: false });
    assert_eq!((s.image_block.as_str(), s.image_text.as_str()), ("<|image|>", "<|image><|image|><image|>"));
    assert_eq!((s.patch, s.merge, s.resize_factor(), s.patches_per_token()), (16, 3, 48, 9));
    assert_eq!(soft_budget(&s), 280);
    assert_eq!(s.video_token_id, -1);
    let d = G4vDims::from_config_json(TOWER_31B).unwrap();
    assert_eq!((d.kind, d.hid, d.nh, d.dh, d.layers, d.out), (G4vKind::Tower, 1152, 16, 72, 27, 5376));
    assert!(d.standardize && !d.clipped);
    assert_eq!(d.row_len(), 768);
    let e = G4vDims::from_config_json(TOWER_E2B).unwrap();
    assert!(e.clipped && !e.standardize);
    let u = G4vDims::from_config_json(UNIFIED_12B).unwrap();
    assert_eq!((u.kind, u.hid, u.row_len(), u.npos), (G4vKind::Unified, 3840, 6912, 1120));
    assert_eq!(spec(UNIFIED_12B).row_len(), 6912);
    assert!(is_gemma4_vision(TOWER_31B) && is_gemma4_vision(UNIFIED_12B));
    // a normalising processor or another resampler is refused, not run differently
    assert!(vision_spec(TOWER_31B, Some(r#"{"image_processor": {"do_normalize": true}}"#), None).is_err());
    assert!(vision_spec(TOWER_31B, Some(r#"{"image_processor": {"resample": 2}}"#), None).is_err());
    let grouped = TOWER_31B.replace("\"num_key_value_heads\": 16", "\"num_key_value_heads\": 4");
    assert!(G4vDims::from_config_json(&grouped).is_err());
    // the unified embedder's merged patch and projection must agree with its graph
    for bad in [
        UNIFIED_12B.replace("\"model_patch_size\": 48", "\"model_patch_size\": 32"),
        UNIFIED_12B.replace("\"output_proj_dims\": 3840", "\"output_proj_dims\": 2560"),
    ] {
        assert!(G4vDims::from_config_json(&bad).is_err());
    }
    let unstated = UNIFIED_12B
        .replace("\"model_patch_size\": 48, ", "")
        .replace("\"output_proj_dims\": 3840, ", "");
    assert!(G4vDims::from_config_json(&unstated).is_ok());
}

#[test]
fn the_host_processor_takes_one_rgb_frame_and_a_budget_of_a_token() {
    // today's processor: one frame per patch, 3 channels, at least one 48x48 square of budget
    let s = spec(TOWER_31B);
    assert!(s.validate().is_ok());
    let side = s.resize_factor();
    for (what, v) in [
        ("two frames", VisionSpec { temporal: 2, ..s.clone() }),
        ("one channel", VisionSpec { in_channels: 1, ..s.clone() }),
        ("no patch", VisionSpec { patch: 0, ..s.clone() }),
        ("no pooling", VisionSpec { merge: 0, ..s.clone() }),
        ("a budget below one token", VisionSpec { max_pixels: side * side - 1, ..s.clone() }),
        ("sizes that overflow", VisionSpec { patch: 1 << 40, merge: 1 << 30, ..s.clone() }),
    ] {
        assert!(v.validate().is_err(), "{what}");
    }
    assert!(VisionSpec { max_pixels: side * side, ..s.clone() }.validate().is_ok());
}

/// Resized sizes the reference processor gave for the fixed image set (patch grids from its
/// dumps), and the edge cases of its rule.
#[test]
fn target_sizes_match_the_reference_processor() {
    let s = spec(TOWER_31B);
    for ((w, h), (gh, gw)) in [
        ((672, 448), (39, 60)),
        ((256, 256), (48, 48)),
        ((448, 320), (42, 57)),
        ((1770, 1180), (39, 60)),
        ((17, 13), (42, 57)),
        ((1000, 10), (3, 501)),
        ((203, 301), (60, 39)),
    ] {
        let (rh, rw) = target_size(w, h, &s).unwrap();
        assert_eq!((rh / 16, rw / 16), (gh, gw), "{w}x{h}");
        assert!(image_tokens(rh, rw, &s) <= 280);
    }
    // a strip too thin for one square on its short side: one square, the long side by the ratio
    let (rh, rw) = target_size(100_000, 10, &s).unwrap();
    assert_eq!(rh, 48);
    assert_eq!(rw, 280 * 48);
    assert!(target_size(0, 10, &s).is_err());
    // a lower budget (a smaller planned tower) shrinks the image with it
    let mut small = s.clone();
    small.max_pixels = 70 * 48 * 48;
    let (rh, rw) = target_size(672, 448, &small).unwrap();
    assert!(image_tokens(rh, rw, &small) <= 70);
}

/// The server's media path of both Gemma 4 image paths: any shape fits the planned tower, and an
/// image over a limit leaves a note where the template put its placeholder.
#[test]
fn the_server_path_fits_any_image_or_leaves_a_note() {
    use crate::core::vision::MediaLimits;
    use crate::vision::media::{base64_encode, MediaRef, RequestMedia, VisionServe};
    let ppm = |w: usize, h: usize| {
        let mut f = format!("P6\n{w} {h}\n255\n").into_bytes();
        f.resize(f.len() + w * h * 3, 7);
        MediaRef::Image(format!("data:image/x-portable-pixmap;base64,{}", base64_encode(&f)).into())
    };
    for cfg in [TOWER_31B, UNIFIED_12B] {
        for tower in [70 * 9u64, 280 * 9, 4095] {
            let serve = VisionServe::new(spec(cfg), tower, 16_384, MediaLimits::default()).unwrap();
            for (w, h) in [(1288, 728), (728, 1288), (4000, 3000), (40_000, 1), (20, 20)] {
                let refs = [ppm(w, h)];
                let sized = RequestMedia::prepare(&refs, &serve, false).unwrap();
                let c = sized.counts();
                assert!(c.images == 1 && c.tokens <= tower / 9, "{w}x{h} in {tower}: {c:?}");
                if tower == 70 * 9 {
                    assert!(sized.matches_pixels(&RequestMedia::prepare(&refs, &serve, true).unwrap()));
                }
            }
        }
        let limits = MediaLimits { max_pixels: 1000, ..MediaLimits::default() };
        let serve = VisionServe::new(spec(cfg), 280 * 9, 16_384, limits).unwrap();
        let m = RequestMedia::prepare(&[ppm(64, 64)], &serve, true).unwrap();
        let text = m.expand_text("a<|image|>b").unwrap();
        assert!(text.starts_with("a[Image 1 is not shown: ") && text.ends_with("]b"), "{text}");
    }
}

#[test]
fn the_position_tables_refuse_grids_past_their_rows() {
    // a table of 4 rows per axis: a grid of 4 columns or rows fits, a fifth is refused on
    // either axis (a fifth column of the tower's table would read the rows axis)
    let (npos, hid) = (4usize, 2usize);
    let tower: Vec<u16> = (0..2 * npos * hid).map(|v| v as u16).collect();
    assert!(tower_positions(&tower, npos, hid, 3, npos, 1).is_ok());
    assert!(tower_positions(&tower, npos, hid, npos, 3, 1).is_ok());
    assert!(tower_positions(&tower, npos, hid, 3, npos + 1, 1).is_err());
    assert!(tower_positions(&tower, npos, hid, npos + 1, 3, 1).is_err());
    let merged: Vec<u16> = (0..npos * 2 * hid).map(|v| v as u16).collect();
    assert!(merged_positions(&merged, npos, hid, 3, npos).is_ok());
    assert!(merged_positions(&merged, npos, hid, npos, 3).is_ok());
    assert!(merged_positions(&merged, npos, hid, 3, npos + 1).is_err());
    assert!(merged_positions(&merged, npos, hid, npos + 1, 3).is_err());
}

#[test]
fn the_rotary_tables_follow_the_reference_axial_layout() {
    // the reference's layout, built the way it builds it: the head's dh / 4 axial frequencies
    // f[i / 2] = theta^(-i / (dh / 2)) for even i < dh / 2, times the patch's axis-0 position
    // (its column) and its axis-1 position (its row), concatenated [a0, a0, a1, a1] over the head
    let d = G4vDims::from_config_json(TOWER_31B).unwrap();
    let (gh, gw) = (6, 9);
    let [cs, sn] = tower_pairs(&d, gh, gw);
    let (dh, bf) = (d.dh as usize, crate::fp8::bf16_to_f32);
    let (spatial, quart) = (dh / 2, dh / 4);
    let inv: Vec<f32> = (0..spatial)
        .step_by(2)
        .map(|i| 1.0f32 / (d.theta as f32).powf(i as f32 / spatial as f32))
        .collect();
    let order = pooling_order(gh, gw, d.pool as usize);
    assert_eq!(cs.len(), order.len() * spatial);
    for (p, &(y, x)) in order.iter().enumerate() {
        let a0: Vec<f32> = inv.iter().map(|f| x as f32 * f).collect();
        let a1: Vec<f32> = inv.iter().map(|f| y as f32 * f).collect();
        let ang: Vec<f32> = [&a0, &a0, &a1, &a1].into_iter().flatten().copied().collect();
        assert_eq!(ang.len(), dh);
        // channels k and k + dh / 4 of either half of the head are one pair
        for (i, k) in (0..quart).chain(spatial..spatial + quart).enumerate() {
            assert_eq!(ang[k], ang[k + quart]);
            let at = p * spatial + i;
            assert_eq!(cs[at], bf(crate::fp8::f32_to_bf16_rne(ang[k].cos())), "patch {p} pair {i}");
            assert_eq!(sn[at], bf(crate::fp8::f32_to_bf16_rne(ang[k].sin())), "patch {p} pair {i}");
        }
    }
}

#[test]
fn pooling_order_is_a_permutation_of_whole_blocks() {
    for (gh, gw) in [(3, 3), (39, 60), (48, 48), (3, 501), (60, 39)] {
        let o = pooling_order(gh, gw, 3);
        assert_eq!(o.len(), gh * gw);
        let mut seen = vec![false; gh * gw];
        for (i, &(y, x)) in o.iter().enumerate() {
            assert!(!seen[y * gw + x]);
            seen[y * gw + x] = true;
            // the 9 patches of output token i / 9 are one 3 x 3 block, blocks in reading order
            let blk = i / 9;
            assert_eq!((y / 3, x / 3), (blk / (gw / 3), blk % (gw / 3)));
            // and the row is recovered from the patch's position
            let row = crate::decisions::g4v_pool_row(y as u64, x as u64, (gw / 3) as u64, 3);
            assert_eq!(row, i as u64);
        }
    }
}

#[test]
fn prepared_rows_hold_one_token_per_square() {
    let s = spec(TOWER_31B);
    let img = RgbImage::from_raw(96, 48, (0..96 * 48 * 3).map(|i| (i % 251) as u8).collect()).unwrap();
    let p = prepare_image(&img, &s).unwrap();
    assert_eq!(p.n_tokens() as u64, image_tokens(p.height, p.width, &s));
    assert_eq!(p.pixels.len(), p.n_patches() * 768);
    // value of byte v at the tower's input: bf16(2 (v / 255 - 0.5)); byte 0 is exactly -1
    let (_, _, f) = pixel_rows_f32(&img, &s).unwrap();
    assert_eq!(f.len(), p.pixels.len());
    let u = spec(UNIFIED_12B);
    let pu = prepare_image(&img, &u).unwrap();
    assert_eq!(pu.row_len, 6912);
    assert_eq!(pu.pixels.len(), pu.n_tokens() * 6912);
}

/// Checks the host processor against reference dumps (`make_gemma4_refs.py`): set
/// `GAUDIUM_G4V_REF_DIR` to a dump directory and `GAUDIUM_G4V_MODEL` to its model directory;
/// run with `--ignored`. The processor's pixel rows must match bit for bit.
#[test]
#[ignore = "needs GAUDIUM_G4V_REF_DIR and GAUDIUM_G4V_MODEL"]
fn reference_pixel_rows_match_bit_for_bit() {
    let dir = std::path::PathBuf::from(std::env::var("GAUDIUM_G4V_REF_DIR").expect("GAUDIUM_G4V_REF_DIR"));
    let model = std::path::PathBuf::from(std::env::var("GAUDIUM_G4V_MODEL").expect("GAUDIUM_G4V_MODEL"));
    let vs = VisionSpec::from_model_dir(&model).unwrap();
    let mut checked = 0;
    for entry in std::fs::read_dir(&dir).unwrap() {
        let path = entry.unwrap().path();
        if path.extension().and_then(|e| e.to_str()) != Some("ppm") {
            continue;
        }
        let stem = path.file_stem().unwrap().to_string_lossy().into_owned();
        let rec = crate::json::parse_json(&std::fs::read_to_string(dir.join(format!("{stem}.json"))).unwrap()).unwrap();
        let img = RgbImage::load_ppm(&path).unwrap();
        let (gh, gw, rows) = pixel_rows_f32(&img, &vs).unwrap();
        let want = std::fs::read(dir.join(format!("{stem}.pix.f32"))).unwrap();
        let got: Vec<u8> = rows.iter().flat_map(|v| v.to_le_bytes()).collect();
        assert_eq!(got.len(), want.len(), "{stem}: row bytes");
        let diff = got.chunks(4).zip(want.chunks(4)).filter(|(a, b)| a != b).count();
        assert_eq!(diff, 0, "{stem}: {diff} values differ from the reference");
        let tokens = rec.get("soft_tokens").and_then(JsonValue::as_u64).unwrap();
        let p = prepare_image(&img, &vs).unwrap();
        assert_eq!(p.n_tokens() as u64, tokens, "{stem}: soft tokens ({gh} x {gw} patches)");
        checked += 1;
    }
    assert!(checked > 0, "no reference records in {}", dir.display());
}

#[test]
fn the_video_settings_come_from_the_processor_file() {
    let read = |vp: &str| vision_spec(TOWER_31B, Some(&format!(r#"{{"video_processor": {vp}}}"#)), None);
    let v = read(r#"{"num_frames": 32, "max_soft_tokens": 70}"#).unwrap().video.unwrap();
    assert_eq!((v.max_frames, v.max_pixels, v.spread), (32, 32 * 70 * 48 * 48, FrameSpread::PartStarts));
    let v = read(r#"{"num_frames": 16, "max_soft_tokens": 140}"#).unwrap().video.unwrap();
    assert_eq!((v.max_frames, v.max_pixels), (16, 16 * 140 * 48 * 48));
    // a processor that works differently is refused, not run differently
    for bad in [
        r#"{"num_frames": 0}"#,
        r#"{"resample": 2}"#,
        r#"{"patch_size": 14}"#,
        r#"{"do_sample_frames": false}"#,
        r#"{"image_mean": [0.5, 0.5, 0.5]}"#,
    ] {
        assert!(read(bad).is_err(), "{bad}");
    }
}
