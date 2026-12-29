//! Exercise the real two-phase restore and route planner with host fixtures.
use super::embed_http_tests::build_embed_harness;
use crate::model_spec::ModelFamily;
use crate::server::direct::{DirectAliases, DirectDefaults, Selection};
use crate::server::registry::{add_with, restore_from_with};
use crate::server::ModelRunOptions;
use std::fs;

#[test]
fn saved_qwen4_keeps_its_own_profile_through_overrides_and_preflight() {
    let harness = build_embed_harness(&[("stock", false, None)], 65536, 64, 1, vec![], None);
    let mut base = harness.h.state.cfg.clone();
    base.mock_engine = None;
    let root = &base.models[0].dir;
    let q4 = root.join("q4");
    crate::engine::qwen4::direct::fp8_request(&q4);
    fs::copy(root.join("tokenizer.json"), q4.join("tokenizer.json")).unwrap();
    fs::write(q4.join("model.safetensors"), b"").unwrap();
    fs::write(root.join("roots"), root.to_str().unwrap()).unwrap();
    let h6 = root.join("common.h6");
    fs::write(&h6, b"unauthenticated").unwrap();
    let nic = root.join("reports");
    fs::create_dir(&nic).unwrap();
    let line = format!(
        r#"{{"id":"saved","path":"{}","draft":"","context":4096,"parallel":2}}"#,
        q4.display()
    );
    let formats = r#"{"id":"saved","formats":{"weights":"bf16","keys":"bf16","values":"fp8","drafter":"none","draft":null}}"#;
    let saved = format!("{line}\n{{\"id\":\"saved\",\"context\":16384}}\n{formats}\n");
    fs::write(root.join("active"), &saved).unwrap();

    let ids = ["stock".to_string()];
    for mixed in [false, true] {
        let mut cfg = base.clone();
        let mut owners = std::array::from_fn(|_| None);
        if mixed {
            owners[0] = Some(DirectAliases {
                ids: &ids,
                h6: h6.clone(),
                profile: Some(root.clone()),
            });
        } else {
            cfg.models.clear();
        }
        let defaults = DirectDefaults {
            h6: Some(h6.clone()),
            q4_nic: Some(nic.clone()),
            stock_nic: mixed.then(|| root.clone()),
            ..Default::default()
        };
        // The one-lane override permits Reports/token during binding. Its full
        // verifier needs built kernels, so exercise admission with two lanes below.
        let mut single = cfg.clone();
        single.per_model.push((
            "saved".into(),
            ModelRunOptions {
                parallel: Some(1),
                ..Default::default()
            },
        ));
        let mut token =
            Selection::from_owners(&owners, defaults.clone(), Some("reports"), Some("token"));
        let entry = crate::json::parse_json(&line).unwrap();
        add_with(&mut single, root, &entry, Some(&mut token), false).unwrap();
        token.check_restored_targets(|_| None).unwrap();
        let expected = Some((ModelFamily::Qwen4Moe, h6.clone(), Some(nic.clone())));
        assert_eq!(token.owner_for("saved"), expected);

        let mut sel = Selection::from_owners(&owners, defaults, None, None);
        assert!(sel.check_restored_targets(|_| None).is_err());
        assert_eq!(restore_from_with(&mut cfg, root, Some(&mut sel)), Ok(false));
        sel.check_restored_targets(|_| None).unwrap();
        assert_eq!(sel.owner_for("saved"), expected);
        if mixed {
            assert_eq!(
                sel.owner_for("stock"),
                Some((ModelFamily::Qwen35Dense, h6.clone(), Some(root.clone())))
            );
        }
        let own = &cfg
            .per_model
            .iter()
            .find(|(id, _)| id == "saved")
            .unwrap()
            .1;
        assert_eq!(own.max_ctx, Some(16384));
        assert_eq!(own.kv_fp8_values, Some(true));
        // Reaching H6 authentication proves the profile made it to the live worker preflight.
        let err = sel
            .admit_added_with_preflight(&cfg, "saved", &q4, None, Some(&|| panic!("bare lanes")))
            .unwrap_err();
        assert!(err.contains("invalid Direct H6 extent"), "{err}");
        sel.remove_alias("saved");
        assert!(sel.check_restored_targets(|_| None).is_err());
    }
}
