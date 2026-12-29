//! Short, private Unix listener paths for the workers that connect by name.

use std::{
    os::unix::net::UnixListener,
    path::{Path, PathBuf},
};

pub(crate) struct WorkerSockets(PathBuf);

impl WorkerSockets {
    pub(crate) fn new() -> Result<Self, String> {
        // TODO(rusty-bends-overhaul): the fixed root, bounded PID/nonce and numeric
        // rank leave room for the trailing NUL in Linux's 108-byte sun_path.
        crate::synapse::scal_fw::private_dir(Path::new("/tmp"), "gdw-", "worker sockets").map(Self)
    }

    pub(crate) fn bind(&self, rank: usize) -> Result<(UnixListener, PathBuf), String> {
        let path = self.0.join(format!("w{rank}.sock"));
        let listener =
            UnixListener::bind(&path).map_err(|e| format!("bind {}: {e}", path.display()))?;
        Ok((listener, path))
    }
}

impl Drop for WorkerSockets {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::{
        os::unix::{fs::PermissionsExt, net::UnixStream},
        process::Command,
    };

    #[test]
    fn worker_sockets_bind_with_a_long_temporary_parent() -> Result<(), Box<dyn std::error::Error>>
    {
        const CHILD: &str = "GAUDIUM_TEST_LONG_WORKER_TMPDIR";
        if std::env::var_os(CHILD).is_some() {
            let long_parent = std::env::temp_dir();
            assert!(long_parent.is_dir());
            assert!(long_parent.as_os_str().as_encoded_bytes().len() > 108);
            assert!(UnixListener::bind(long_parent.join("w0.sock")).is_err());

            let sockets = WorkerSockets::new()?;
            let (listener, path) = sockets.bind(usize::MAX)?;
            let _client = UnixStream::connect(path)?;
            listener.accept()?;
            return Ok(());
        }

        let fixture = WorkerSockets::new()?;
        let long_parent = fixture.0.join("long".repeat(40));
        std::fs::create_dir(&long_parent)?;
        let result = Command::new(std::env::current_exe()?)
            .args(["--exact", "engine::multi_card::worker_sockets::tests::worker_sockets_bind_with_a_long_temporary_parent"])
            .env(CHILD, "1")
            .env("TMPDIR", long_parent)
            .output()?;
        let stdout = String::from_utf8_lossy(&result.stdout);
        assert!(
            result.status.success() && stdout.contains("1 passed"),
            "{stdout}{}",
            String::from_utf8_lossy(&result.stderr)
        );
        Ok(())
    }

    #[test]
    fn worker_socket_directories_are_private_isolated_and_cleaned() -> Result<(), String> {
        let first = WorkerSockets::new()?;
        let (_listener, first_path) = first.bind(0)?;
        let mut other_path = PathBuf::new();
        let mut bind_twice = || -> Result<(), String> {
            let other = WorkerSockets::new()?;
            let (_listener, path) = other.bind(0)?;
            other_path = path;
            assert_ne!(first_path, other_path);
            let mode = std::fs::metadata(&other.0)
                .map_err(|e| e.to_string())?
                .permissions()
                .mode();
            assert_eq!(mode & 0o077, 0);
            other.bind(0)?;
            Ok(())
        };

        assert!(bind_twice().is_err());
        assert!(!other_path.as_os_str().is_empty());
        assert!(!other_path.exists());
        assert!(first_path.exists());
        drop(first);
        assert!(!first_path.exists());
        Ok(())
    }
}
