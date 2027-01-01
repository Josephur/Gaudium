//! Where the stock engine firmware is installed, and private directories of this process.

use std::path::{Path, PathBuf};

/// Default installed directory of stock engine firmware images.
pub const STOCK_DIR: &str = "/opt/habanalabs/engines_fw";

/// Creates a brand-new `0700` private directory under `root` with an unguessable nonce.
pub fn private_dir(root: &Path, prefix: &str, flag: &str) -> Result<PathBuf, String> {
    use std::os::unix::fs::DirBuilderExt;
    let mut last = String::new();
    for _ in 0..8 {
        let mut nonce = [0u8; 8];
        std::fs::File::open("/dev/urandom")
            .and_then(|mut f| std::io::Read::read_exact(&mut f, &mut nonce))
            .map_err(|e| format!("{flag}: read /dev/urandom: {e}"))?;
        let dir = root.join(format!(
            "{prefix}{}-{:016x}",
            std::process::id(),
            u64::from_le_bytes(nonce)
        ));
        match std::fs::DirBuilder::new().mode(0o700).create(&dir) {
            Ok(()) => return Ok(dir),
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => {
                last = format!("{} exists", dir.display())
            }
            Err(e) => return Err(format!("{flag}: create {}: {e}", dir.display())),
        }
    }
    Err(format!(
        "{flag}: no new private directory under {}: {last}",
        root.display()
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_private_directory_is_new_and_ours_only() {
        use std::os::unix::fs::PermissionsExt;
        let root = std::env::temp_dir().join(format!("gaudium-private-test-{}", std::process::id()));
        std::fs::create_dir_all(&root).unwrap();
        let [a, b] = [0; 2].map(|_| private_dir(&root, "gaudium-", "test").unwrap());
        assert_ne!(a, b, "two calls never share a directory");
        assert_eq!(std::fs::metadata(&a).unwrap().permissions().mode() & 0o777, 0o700);
        std::fs::remove_dir_all(&root).unwrap();
    }
}
