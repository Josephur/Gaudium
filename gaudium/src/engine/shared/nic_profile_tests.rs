//! Tests of the private firmware folder and of the checks before it is used.

use super::*;
use crate::engine::insight::direct::profile::WORDS;
use g2cf_exec::firmware::{Layout, NicDiscovery, Source};

#[test]
fn a_routed_copy_only_changes_the_command_area() {
    for nic in Release::ALL {
        assert!(!routed_copy_matches((MmeImage::Compact, nic), (MmeImage::Compact, nic), true));
    }
    for mme in [MmeImage::Reports, MmeImage::SramB] {
        for nic in Release::ALL {
            let named = (mme, nic);
            assert!(!routed_copy_matches(named, named, false));
            for other in [MmeImage::Reports, MmeImage::SramB, MmeImage::Compact] {
                for image in Release::ALL {
                    assert_eq!(routed_copy_matches(named, (other, image), true), mme == other && nic == image);
                }
            }
        }
    }
}

#[test]
fn a_dropped_copy_takes_its_links_and_not_what_they_name() -> Result<()> {
    let nanos = std::time::UNIX_EPOCH.elapsed()?.as_nanos();
    let dir = std::env::temp_dir().join(format!("gaudium-wide-test-{}-{nanos:x}", std::process::id()));
    let (stock, copy) = (dir.join("stock"), dir.join("copy"));
    std::fs::create_dir_all(&stock)?;
    std::fs::write(stock.join("a.bin"), "stock")?;
    let wide = Wide::within(PrivateDir::create_locked(copy.clone())?);
    let probe = std::fs::OpenOptions::new().read(true).write(true).open(copy.join(".lock"))?;
    assert!(matches!(probe.try_lock(), Err(std::fs::TryLockError::WouldBlock)));
    drop(probe);
    std::fs::create_dir_all(wide.root().join("images"))?;
    std::os::unix::fs::symlink(stock.join("a.bin"), wide.root().join("images/a.bin"))?;
    std::os::unix::fs::symlink(&stock, wide.root().join("images/all"))?;
    drop(wide);
    assert!(copy.symlink_metadata().is_err());
    assert_eq!(std::fs::read_to_string(stock.join("a.bin"))?, "stock");
    Ok(std::fs::remove_dir_all(&dir)?)
}

#[test]
fn a_plain_copy_holds_the_images_and_the_wide_patch_its_worker_is_started_on() -> Result<()> {
    use crate::engine::direct_owner::{wide_commands_of, wide_environment, CommandArea};
    let nanos = std::time::UNIX_EPOCH.elapsed()?.as_nanos();
    let dir = std::env::temp_dir().join(format!("gaudium-plain-test-{}-{nanos:x}", std::process::id()));
    let (stock, images) = (dir.join("stock"), dir.join("profile/images"));
    std::fs::create_dir_all(&stock)?;
    std::fs::create_dir_all(&images)?;
    std::fs::write(stock.join("a.bin"), "stock")?;
    std::fs::write(images.join("mme.bin"), "own")?;
    std::os::unix::fs::symlink(stock.join("a.bin"), images.join("a.bin"))?;
    std::os::unix::fs::symlink("mme.bin", images.join("b.bin"))?;
    let patch = g2cf_exec::runtime::dag_override(MmeImage::Reports, true);
    assert_ne!(patch, g2cf_exec::runtime::dag_override(MmeImage::Reports, false));
    let sram_b_patch = g2cf_exec::runtime::dag_override(MmeImage::SramB, true);
    assert_ne!(sram_b_patch, g2cf_exec::runtime::dag_override(MmeImage::SramB, false));
    let copy = Wide::plain(&images, patch)?;
    let root = copy.root().to_path_buf();
    assert_eq!(std::fs::read(root.join(WIDE_PATCH))?, patch);
    assert!(!root.join("images/mme.bin").symlink_metadata()?.file_type().is_symlink());
    for (name, holds) in [("mme.bin", "own"), ("a.bin", "stock"), ("b.bin", "own")] {
        assert_eq!(std::fs::read_to_string(root.join("images").join(name))?, holds, "{name}");
    }
    assert_eq!(std::fs::read_link(root.join("images/a.bin"))?, stock.join("a.bin"));
    // The worker started on the copy finds the 96 MiB more by the two names it is given.
    let mut cmd = gaudium_base::process::Command::new("worker");
    wide_environment(&mut cmd, &root);
    let named = |name: &str| cmd.get_envs().find(|(k, _)| *k == name).and_then(|(_, v)| v).map(PathBuf::from);
    let (config, bin) = (named("SCAL_CFG_OVERRIDE_PATH"), named("HABANA_SCAL_BIN_PATH"));
    assert_eq!(wide_commands_of(config.as_deref(), bin.as_deref()), CommandArea::WIDE);
    drop(copy);
    assert!(root.symlink_metadata().is_err());
    assert_eq!(std::fs::read_to_string(stock.join("a.bin"))?, "stock");
    assert_eq!(std::fs::read_to_string(images.join("mme.bin"))?, "own");
    // A profile without the Reports image of this release gets no copy.
    assert!(Wide::of_reports(&dir.join("profile")).is_err());
    Ok(std::fs::remove_dir_all(&dir)?)
}

#[test]
fn release_pins_constrain_the_cluster_and_each_discovery_field() -> Result<()> {
    for release in [Release::RadarProbes, Release::FiveRoles, Release::Observer] {
        let mut hash = release.hash()?;
        assert_eq!(Release::identify(hash)?, release);
        hash[31] ^= 1;
        assert!(Release::identify(hash).is_err());
        assert_eq!(NAME, format!("{}.bin", fw::IMAGE_NAME));
        for mme in [MmeImage::Compact, MmeImage::Reports, MmeImage::SramB] {
            let selected = release.select(mme)?;
            assert_eq!(selected.layout(), Layout::FullSram);
            let nic = selected.image(Role::NicScaleUp)?;
            assert_eq!(nic.sha256(), release.hash()?);
            assert_eq!(
                nic.nic_discovery(),
                Some(NicDiscovery {
                    words: 16,
                    heartbeat_word: 3
                })
            );
            assert_eq!(nic.zero_kind_arc_word(), Some(7));
            let tag = nic.guarded_tag().unwrap();
            assert_eq!(tag.offset as u64 + 0x2c + fw::DCCM_BYTES, fw::IMAGE_TAG_OFF);
            assert_eq!(tag.marker, fw::IMAGE_TAG_WORD);
            for role in Role::ALL {
                let item = selected.image(role)?;
                match role {
                    Role::NicScaleUp => assert!(matches!(item.source(), Source::External(_))),
                    Role::Mme => {
                        assert_eq!(item, Overrides::new(Base::G2cfDag(mme)).image(role)?);
                        assert_eq!(item.filename(), mme_file()?.filename());
                        assert_eq!(item.size(), mme_file()?.size());
                    }
                    _ => assert_eq!(item.source(), Source::Stock),
                }
            }
        }
    }
    Ok(())
}

#[test]
fn an_image_of_another_release_is_refused_with_the_reason() {
    let path = Path::new("/r/profiles/q4/images/eng_g2cf_mme.bin");
    let said = identify(path, &[0; 64]).unwrap_err().to_string();
    let wanted = mme_file().unwrap().sha256();
    let wanted: String = wanted[..4].iter().map(|b| format!("{b:02x}")).collect();
    for part in [path.to_str().unwrap(), "from another release", "f5a5fd42", &wanted, "--q4-nic-profile stage"] {
        assert!(said.contains(part), "{said}");
    }
}

#[test]
fn both_observations_must_be_clean_and_consistent() -> Result<()> {
    for release in [Release::RadarProbes, Release::FiveRoles, Release::Observer] {
        let mut active = Vec::new();
        for arc in 45..=68 {
            let role = release.role(arc)?;
            if role != 0 {
                active.push((arc, role));
            }
            let mut a = [0; WORDS];
            a[..9].copy_from_slice(&[fw::MAGIC, 1, 2, u32::MAX, 18, 4, 0x10000, arc, role]);
            let mut b = a;
            b[3] = 0;
            b[4] = 19;
            release.validate(arc, &a, &b)?;
            assert!(release.validate(arc, &a, &a).is_err());
            assert!(release.validate(arc, &a[..15], &b).is_err());
            for i in (0..WORDS).filter(|&i| i != 3 && i != 4) {
                let mut corrupt = a;
                corrupt[i] ^= 1;
                assert!(
                    release.validate(arc, &corrupt, &b).is_err(),
                    "first word {i}"
                );
                corrupt = b;
                corrupt[i] ^= 1;
                assert!(
                    release.validate(arc, &a, &corrupt).is_err(),
                    "second word {i}"
                );
            }
        }
        let mut expected = vec![(45, 1), (46, 2)];
        if release != Release::RadarProbes {
            expected.extend([(47, 4), (48, 5)]);
            if release == Release::Observer {
                expected.push((49, 6));
            }
            expected.push((68, 3));
        }
        assert_eq!(active, expected);
        assert!(release.role(44).is_err() && release.role(69).is_err());
    }
    Ok(())
}

#[test]
fn a_nic_profile_does_not_relax_the_mme_gate() {
    for reader in [Reader::Compact, Reader::G2r1Reports, Reader::G2r1Parallel] {
        assert_eq!(
            check_reader(reader, MmeImage::Compact).is_ok(),
            reader == Reader::Compact
        );
        assert_eq!(
            check_reader(reader, MmeImage::Reports).is_ok(),
            reader != Reader::Compact
        );
        assert_eq!(
            check_reader(reader, MmeImage::SramB).is_ok(),
            reader != Reader::Compact
        );
    }
}

#[test]
fn transfer_checks_both_edges_without_aliasing_segments() {
    let mut values = std::collections::HashSet::new();
    for i in 0..4 {
        let [head, tail] = sentinels(i);
        assert_eq!(head.0, 0);
        assert!(head.0 + head.1.len() as u64 <= tail.0);
        assert_eq!(tail.0 + tail.1.len() as u64, SEGMENT);
        assert!(values.insert(head.1));
        assert!(values.insert(tail.1));
    }
}
