//! Tests of the check of a staged firmware profile.

use super::*;
use g2cf_exec::firmware::{Base, MmeImage, Overrides, Role};
use std::path::PathBuf;

struct Dir(PathBuf);

impl Dir {
    /// A profile directory whose patch and matrix engine image are what is given.
    fn with(label: &str, patch: Option<&str>, image: Option<Vec<u8>>) -> Self {
        let root = std::env::temp_dir().join(format!("gaudium-lanes-profile-{label}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(root.join("images")).unwrap();
        if let Some(patch) = patch {
            std::fs::write(root.join("config.json"), patch).unwrap();
        }
        if let Some(image) = image {
            std::fs::write(root.join("images").join(reports().filename()), image).unwrap();
        }
        Self(root)
    }
}

impl Drop for Dir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn reports() -> g2cf_exec::firmware::Image {
    Overrides::new(Base::G2cfDag(MmeImage::Reports)).image(Role::Mme).unwrap()
}

#[test]
fn lanes_are_refused_a_staged_profile_that_their_open_would_refuse() {
    let refused = |root: &Path| check_lanes(Firmware::Staged(root.into()), preflight_worker).unwrap_err().to_string();
    let missing = Path::new("/nonexistent/gaudium-lanes-profile");
    let empty = Dir::with("empty", None, None);
    let short = Dir::with("short", Some("{}"), Some(vec![0; 16]));
    let foreign = Dir::with("foreign", Some("{}"), Some(vec![0; reports().size()]));
    for (root, why) in [
        (missing, "No such file"),
        (empty.0.as_path(), "No such file"),
        (short.0.as_path(), "wrong image size"),
        (foreign.0.as_path(), "from another release"),
    ] {
        let said = refused(root);
        for part in ["--q4-direct-nic", root.to_str().unwrap(), why] {
            assert!(said.contains(part), "{part}: {said}");
        }
    }
}

/// The images are vendor files and no part of the source, so the check itself stands for a valid
/// directory here. `tests/firmware_selection.rs` has a real one.
#[test]
fn lanes_take_a_staged_profile_only_from_its_check() {
    let root = Path::new("/p");
    let mut read = Vec::new();
    check_lanes(Firmware::Staged(root.into()), |p| Ok(read.push(p.to_owned()))).unwrap();
    assert_eq!(read, [root]);
    for chosen in [Firmware::Reports, Firmware::Compact] {
        check_lanes(chosen, |_| panic!("no directory was named")).unwrap();
    }
}
