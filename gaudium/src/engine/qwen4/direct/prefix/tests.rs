use super::*;
use crate::engine::qwen4::{direct::planner::DecodePlan, tests::spec_35b};

#[test]
fn step_prefill_requires_one_persistent_final_row_in_the_wave_plan() -> Result<()> {
    use crate::engine::qwen4::{EngineConfig, Q4LoadGraphs, Q4LoadMode};
    let spec = spec_35b();
    let mut graphs = Q4LoadGraphs::build(
        &spec,
        &[2],
        Some((&[2], 2048)),
        64,
        4096,
        1,
        true,
        false,
        false,
        false,
        true,
        Q4LoadMode::Plain,
        &[],
        &[RESIDUAL.into()],
    )?;
    let mut cfg = EngineConfig::new(PathBuf::new(), PathBuf::new());
    cfg.q4_step_prefill = true;
    let open = |cfg: &EngineConfig| WavePrefill::open(cfg, &graphs.step_g, &graphs.plan);
    assert!(matches!(open(&cfg)?, WavePrefill::Steps(None)));
    cfg.q4_resume_prefill = Some(PathBuf::new());
    assert!(open(&cfg).is_err());
    cfg.q4_resume_prefill = None;
    cfg.prefill = Some("tile=1".into());
    assert!(open(&cfg).is_err());
    assert!(check_step_residual(&graphs.head_g, &graphs.plan).is_err());
    *graphs.plan.scratch.get_mut(RESIDUAL).unwrap() -= 1;
    assert!(check_step_residual(&graphs.step_g, &graphs.plan).is_err());
    Ok(())
}

#[test]
fn only_live_rows_are_transferred_in_logical_order() {
    let mut v: Vec<_> = (0..4096).map(v_row).collect();
    v.sort_unstable();
    assert!(v.into_iter().eq(0..4096));
    assert_eq!(
        [0, 1, 63, 64, 127, 128, 129].map(v_row),
        [0, 2, 126, 1, 127, 128, 130]
    );
    for (kind, heads, width, capacity) in [
        (Kind::K, 2, 512, 4096),
        (Kind::V, 2, 512, 4096),
        (Kind::Index, 1, 256, 4096),
        (Kind::Block, 1, 256, 1024),
    ] {
        let f = Field {
            name: "cache".into(),
            kind,
            bytes: heads * width * capacity,
        };
        for count in [1, 3, 4, 63, 64, 65, 127, 128, 129, 3805, 4096] {
            let rows = if matches!(kind, Kind::Block) {
                count / 4
            } else {
                count
            };
            let mut expected = vec![0; f.bytes];
            let mut logical = Vec::new();
            for head in 0..heads {
                for row in 0..rows {
                    let index = if matches!(kind, Kind::V) {
                        v_row(row)
                    } else {
                        row
                    };
                    let start = (head * capacity + index) * width;
                    let value = (head * capacity + row + 1) as u16;
                    expected[start..start + 2].copy_from_slice(&value.to_le_bytes());
                    logical.extend_from_slice(&expected[start..start + width]);
                }
            }
            let mut raw = Vec::new();
            f.pack(count, &mut raw, |start, dst| {
                dst.copy_from_slice(&expected[start..start + dst.len()]);
                Ok(())
            })
            .unwrap();
            assert_eq!(raw.len(), f.packed_size(count));
            assert!(raw == logical);
            assert!(f.unpack(count, &raw) == expected);
        }
    }
}

fn private_dir(test: &str) -> PathBuf {
    std::env::temp_dir().join(format!("gaudium-q4-prefix-{test}-{}", std::process::id()))
}

#[test]
fn wave_restore_validates_capacity_parity_and_exclusive_destinations() -> Result<()> {
    let dir = private_dir("wave");
    fs::create_dir(&dir)?;
    fs::write(dir.join("config.json"), b"{}")?;
    let graph = crate::engine::qwen4::graphs::build_q4_decode_step_graph_mode(&spec_35b(), 4096, 1, true, true, &[]);
    let archive = Archive::open(&dir.join("saved"), &dir, &graph, true)?;
    let mut plan = Q4Plan::default();
    plan.add_model_graph(&graph);
    assert!(archive.check_wave_plan(&plan).is_err());
    plan.scratch.insert("R_in".into(), LAST_BYTES as u64);
    archive.check_wave_plan(&plan)?;
    let mut small = plan.clone();
    *small.kv.values_mut().next().unwrap() -= 1;
    assert!(archive.check_wave_plan(&small).is_err());
    let mut small = plan.clone();
    *small.pairs.values_mut().next().unwrap() -= 1;
    assert!(archive.check_wave_plan(&small).is_err());

    let mut next = 0x1000_0000_0000u64;
    let mut addrs = Addrs::assign(&plan, &mut |_, bytes| {
        let base = next;
        next += bytes.next_multiple_of(128);
        Ok(base)
    })?;
    let even = archive.wave_targets(&addrs, false)?;
    let odd = archive.wave_targets(&addrs, true)?;
    assert_eq!((even.len(), archive.magic), (102, MAGIC));
    assert_eq!(even[RESIDUAL], addrs.scratch("R_in")?);
    assert_eq!(even[RESIDUAL], odd[RESIDUAL]);
    for (name, pair) in &addrs.pairs {
        let key = format!("{name}_in");
        assert_eq!(even[key.as_str()], pair[0]);
        assert_eq!(odd[key.as_str()], pair[1]);
    }
    for name in addrs.kv.keys() {
        assert_eq!(even[name.as_str()], odd[name.as_str()]);
    }
    let a = addrs.pairs.values().next().unwrap()[0];
    for bad in [a, 0, a + 3, u64::MAX - 127] {
        addrs.scratch.insert("R_in".into(), bad);
        assert!(archive.wave_targets(&addrs, false).is_err());
        assert!(archive.wave_targets(&addrs, true).is_err());
    }
    addrs.scratch.remove("R_in");
    assert!(archive.wave_targets(&addrs, false).is_err());
    fs::remove_dir_all(dir)?;
    Ok(())
}

#[test]
fn archive_is_bound_to_prompt_checkpoint_and_actual_state_views() {
    let dir = private_dir("model");
    let (plan, graph) = DecodePlan::resident(&spec_35b()).unwrap();
    let model = dir.join("model");
    let saved = dir.join("saved");
    fs::create_dir(&dir).unwrap();
    fs::create_dir(&model).unwrap();
    fs::write(model.join("config.json"), b"{}").unwrap();
    let archive = Archive::open(&saved, &model, &graph, true).unwrap();
    assert!(Archive::open(&saved, &model, &graph, true).is_err());
    let hbm = g2cf_exec::arena::Arena::hbm(0x1001_6000_0000_0000, plan.storage.bytes())
        .unwrap()
        .backing();
    let view = plan.bind_storage(hbm).unwrap();
    archive.check_bindings(&view).unwrap();
    assert_eq!((archive.fields.len(), archive.magic), (162, CHUNK_MAGIC));
    for field in &archive.fields {
        let even = view.tensor(&field.name, false).unwrap();
        let odd = view.tensor(&field.name, true).unwrap();
        assert_eq!(even == odd, !matches!(field.kind, Kind::State));
        assert_eq!(even.bytes(), field.bytes as u64);
        assert_eq!(odd.bytes(), even.bytes());
        assert!(!["logits", "tokens", "ids", "cursor"].contains(&field.name.as_str()));
    }
    for input in [&[][..], &[-1], &[248_320], &vec![0; 4097]] {
        assert!(archive.layout(input).is_err());
    }
    let prompt = [1, 2, 3, 4];
    let key = archive.layout(&prompt).unwrap();
    assert_ne!(key, archive.layout(&[1, 2, 3, 5]).unwrap());
    assert_eq!(
        key,
        Archive::open(&saved, &model, &graph, false)
            .unwrap()
            .layout(&prompt)
            .unwrap()
    );
    fs::write(model.join("config.json"), b"{ }").unwrap();
    assert_ne!(
        key,
        Archive::open(&saved, &model, &graph, false)
            .unwrap()
            .layout(&prompt)
            .unwrap()
    );
    fs::remove_dir_all(dir).unwrap();
}

#[test]
fn token_resume_preserves_every_live_field_through_the_separate_head() -> Result<()> {
    let dir = private_dir("token");
    fs::create_dir(&dir)?;
    fs::write(dir.join("config.json"), b"{}")?;
    let (plan, graph) = DecodePlan::token(&spec_35b())?;
    let mut archive = Archive::open(&dir.join("saved"), &dir, &graph, true)?;
    let hbm = g2cf_exec::arena::Arena::hbm(0x1001_6000_0000_0000, plan.storage.bytes())?.backing();
    let view = plan.bind_storage(hbm)?;
    assert_eq!((archive.fields.len(), archive.magic), (162, CHUNK_MAGIC));
    archive.check_bindings(&view)?;
    let last = &mut archive.fields[0];
    assert_eq!(last.name, RESIDUAL);
    last.bytes -= 2;
    assert!(archive.check_bindings(&view).is_err());
    archive.fields[0].bytes = LAST_BYTES;
    for name in ["F_xn", "F_hc_norm_w"] {
        archive.fields[0].name = name.into();
        assert!(archive.check_bindings(&view).is_err());
    }
    archive.fields[0].name = RESIDUAL.into();
    archive.fields[1].kind = Kind::Last;
    assert!(archive.check_bindings(&view).is_err());
    archive.fields[1].kind = Kind::State;
    archive.check_bindings(&view)?;
    archive.fields[2].name = archive.fields[1].name.clone();
    archive.fields[2].bytes = archive.fields[1].bytes;
    assert!(archive.check_bindings(&view).is_err());
    fs::remove_dir_all(dir)?;
    Ok(())
}

#[test]
fn malformed_or_nonfinite_state_never_reaches_an_upload() {
    let dir = private_dir("checks");
    fs::create_dir(&dir).unwrap();
    let archive = Archive {
        dir: dir.clone(),
        checkpoint: Sha256::new(),
        magic: MAGIC,
        fields: vec![
            Field {
                name: "row".into(),
                kind: Kind::Last,
                bytes: 2,
            },
            Field {
                name: "state".into(),
                kind: Kind::State,
                bytes: 4,
            },
        ],
    };
    let prompt = [1, 2, 3];
    let (path, header, _) = archive.layout(&prompt).unwrap();
    let encode = |row: u16, state: f32| {
        let mut data = header.clone();
        data.extend(row.to_le_bytes());
        data.extend(state.to_le_bytes());
        let mut digest = Sha256::new();
        digest.update(&data);
        data.extend(digest.finalize());
        data
    };
    let good = encode(0x3f80, 1.0);
    let save = |state: f32| {
        archive.save_state(&prompt, |name, offset, dst| {
            assert_eq!(offset, 0);
            match name {
                "row" => dst.copy_from_slice(&0x3f80u16.to_le_bytes()),
                "state" => dst.copy_from_slice(&state.to_le_bytes()),
                _ => panic!("unexpected field"),
            }
            Ok(())
        })
    };
    assert!(save(f32::NAN).is_err());
    assert!(!path.exists());
    assert!(archive
        .save_state(&prompt, |_, _, _| Err("read failed".into()))
        .is_err());
    assert!(!path.exists());
    save(1.0).unwrap();
    assert!(save(2.0).is_err());
    assert_eq!(fs::read(&path).unwrap(), good);
    assert_eq!(fs::metadata(&path).unwrap().mode() & 0o777, 0o600);
    let mut bad_header = good.clone();
    bad_header[0] ^= 1;
    let mut bad_state = good.clone();
    bad_state[header.len()] ^= 1;
    for data in [
        bad_header,
        bad_state,
        good[1..].to_vec(),
        [good.as_slice(), &[0]].concat(),
        encode(0x7fc0, 1.0),
        encode(0x3f80, f32::INFINITY),
    ] {
        fs::write(&path, data).unwrap();
        assert!(archive
            .restore(&prompt, |_, _| panic!("unvalidated upload"))
            .is_err());
    }
    fs::write(&path, good).unwrap();
    let mut total = 0;
    archive
        .restore(&prompt, |_, bytes| {
            total += bytes.len();
            Ok(())
        })
        .unwrap();
    assert_eq!(total, 6);
    fs::remove_dir_all(dir).unwrap();
}
