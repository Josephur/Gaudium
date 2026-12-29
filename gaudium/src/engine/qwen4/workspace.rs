//! Inspect cached recipes in an isolated host process. Synapse needs graph
//! settings before it starts, even when the parent is a Direct-only server.
use super::{CompileSession, GraphBuilder, KernelEnv, RecipeCache, SynapseApi};
use gaudium_base::process::{Command, Stdio};
use std::io::{self, Read, Write};
use std::os::fd::{AsFd, OwnedFd};
use std::os::unix::net::UnixStream;
use std::sync::Arc;

pub const WORKER: &str = "__gaudium_recipe_workspace";

/// Only the driver version and recipe names cross as strings. Fingerprints
/// are always 64 hex bytes. Keep both sides bounded even on a broken frame.
fn send_text(socket: &mut UnixStream, text: &str) -> io::Result<()> {
    let len = u16::try_from(text.len()).map_err(io::Error::other)?;
    socket.write_all(&len.to_le_bytes())?;
    socket.write_all(text.as_bytes())
}

fn receive_text(socket: &mut UnixStream) -> io::Result<String> {
    let mut len = [0; 2];
    socket.read_exact(&mut len)?;
    let mut bytes = vec![0; u16::from_le_bytes(len) as usize];
    socket.read_exact(&mut bytes)?;
    String::from_utf8(bytes).map_err(io::Error::other)
}

fn request<'a>(
    mut socket: UnixStream,
    graphs: impl Iterator<Item = &'a GraphBuilder>,
) -> io::Result<u64> {
    let mut ready = [0];
    socket.read_exact(&mut ready)?;
    match ready {
        [0] => return Ok(0), // Synapse unavailable, as on a CPU host
        [1] => {}
        _ => return Err(io::Error::other("invalid workspace probe reply")),
    }
    let driver = receive_text(&mut socket)?;
    for graph in graphs {
        if graph.validate_build().is_ok() {
            send_text(&mut socket, graph.recipe_name())?;
            socket.write_all(graph.fingerprint(&driver).as_bytes())?;
        }
    }
    send_text(&mut socket, "")?;
    let mut bytes = [0; 8];
    socket.read_exact(&mut bytes)?;
    Ok(u64::from_le_bytes(bytes))
}

// TODO(rusty-bends-overhaul): only a complete reply from a successful child can lower the workspace to the minimum.
pub(super) fn inspect<'a>(
    cache: &RecipeCache,
    kernels: &KernelEnv,
    graphs: impl Iterator<Item = &'a GraphBuilder>,
) -> io::Result<u64> {
    let Some(root) = cache.root() else {
        return Ok(0);
    };
    if !root.is_dir() || crate::synapse::placement::dir().is_some() {
        return Ok(0);
    }
    let (parent, child) = UnixStream::pair()?;
    let mut command = Command::new("/proc/self/exe");
    #[cfg(not(test))]
    command.arg(WORKER);
    #[cfg(test)]
    tests::select_worker(&mut command);
    command.env("GAUDIUM_RECIPE_CACHE", root);
    kernels.configure_probe(&mut command);
    let mut process = command.stdin(Stdio::from(OwnedFd::from(child))).spawn()?;
    drop(command);
    let answer = request(parent, graphs);
    let status = process.wait()?;
    if !status.success() {
        return Err(io::Error::other(format!(
            "recipe workspace probe: {status}"
        )));
    }
    answer
}

// TODO(rusty-bends-overhaul): only single-component cache keys with full fingerprints reach verified, read-only lookup.
fn reply(
    mut socket: UnixStream,
    driver: &str,
    mut lookup: impl FnMut(&str, &str) -> Option<u64>,
) -> io::Result<()> {
    socket.write_all(&[1])?;
    send_text(&mut socket, driver)?;
    let mut largest = 0u64;
    loop {
        let name = receive_text(&mut socket)?;
        if name.is_empty() {
            return socket.write_all(&largest.to_le_bytes());
        }
        let mut fp = [0; 64];
        socket.read_exact(&mut fp)?;
        if name.contains(['/', '\0']) || !fp.iter().all(u8::is_ascii_hexdigit) {
            return Err(io::Error::other("invalid workspace cache key"));
        }
        let fp = std::str::from_utf8(&fp).map_err(io::Error::other)?;
        if let Some(bytes) = lookup(&name, fp) {
            largest = largest.max(bytes);
        }
    }
}

/// The worker has no device, graph compiler or model loader.
pub fn serve() -> io::Result<()> {
    let mut socket = UnixStream::from(io::stdin().as_fd().try_clone_to_owned()?);
    let root = std::env::var_os("GAUDIUM_RECIPE_CACHE")
        .ok_or_else(|| io::Error::other("missing recipe cache"))?;
    let cache = RecipeCache::at_dir(root);
    let Ok(api) = SynapseApi::load_default() else {
        return socket.write_all(&[0]);
    };
    let api = Arc::new(api);
    let driver = api.driver_version().unwrap_or_else(|_| "unknown".into());
    let Ok(_session) = CompileSession::open(Arc::clone(&api)) else {
        return socket.write_all(&[0]);
    };
    reply(socket, &driver, |name, fp| {
        GraphBuilder::cached_workspace(&api, &cache, name, fp)
            .ok()
            .flatten()
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    pub(super) fn select_worker(command: &mut Command) {
        command
            .args([
                "--exact",
                "engine::qwen4::workspace::tests::probe_child",
                "--nocapture",
            ])
            .env("WORKSPACE_TEST_CHILD", "1");
    }

    #[test]
    fn probe_child() {
        if std::env::var_os("WORKSPACE_TEST_CHILD").is_none() {
            let (parent, mut worker) = UnixStream::pair().unwrap();
            worker.write_all(&[0]).unwrap();
            assert_eq!(request(parent, std::iter::empty()).unwrap(), 0);
            return;
        }
        let root = std::path::PathBuf::from(std::env::var_os("GAUDIUM_RECIPE_CACHE").unwrap());
        if !root.join("test-workspace").exists() {
            return serve().unwrap();
        }
        assert!(std::env::var("GC_KERNEL_PATH")
            .unwrap()
            .contains("libgaudium_tpc.so"));
        assert!(std::env::var_os(&crate::kernels::all_elf_mappings()[0].0).is_some());
        let socket = UnixStream::from(io::stdin().as_fd().try_clone_to_owned().unwrap());
        reply(socket, "cpu-test", |name, _| {
            name.starts_with("g_q4_head").then_some(256 << 30)
        })
        .unwrap();
    }

    #[test]
    fn workspace_uses_the_driver_fingerprint_and_largest_verified_hit() {
        let (client, server) = UnixStream::pair().unwrap();
        let child = std::thread::spawn(move || {
            reply(server, "driver", |name, fp| {
                assert_eq!(GraphBuilder::new(name).fingerprint("driver"), fp);
                match name {
                    "large" => Some(777),
                    "small" => Some(111),
                    "miss" => None,
                    _ => panic!("unexpected recipe"),
                }
            })
        });
        let graphs = ["large", "miss", "small"].map(GraphBuilder::new);
        assert_eq!(request(client, graphs.iter()).unwrap(), 777);
        child.join().unwrap().unwrap();
    }

    #[test]
    fn workspace_rejects_incomplete_replies_and_invalid_cache_keys() {
        let (client, mut server) = UnixStream::pair().unwrap();
        server.write_all(&[1, 4]).unwrap();
        drop(server);
        assert!(request(client, std::iter::empty()).is_err());
        for (name, byte) in [("../recipe", b'a'), ("recipe", b'z')] {
            let (mut client, server) = UnixStream::pair().unwrap();
            send_text(&mut client, name).unwrap();
            client.write_all(&[byte; 64]).unwrap();
            assert!(reply(server, "v", |_, _| panic!("bad key reached the cache")).is_err());
        }
    }
}
