use std::net::SocketAddr;
use std::path::Path;
use std::process::Child;

/// The address the server bound before announcing that it was ready.
fn listening_addr(log: &str) -> Option<SocketAddr> {
    log.lines().find_map(|line| {
        let (addr, _) = line.strip_prefix("[server] listening on http://")?.split_once('/')?;
        let addr: SocketAddr = addr.parse().ok()?;
        (addr.port() != 0).then_some(addr)
    })
}

/// Waits until `child` writes its `[server] listening on http://...` line to `log`
/// (`Ok(addr)`), or exits before listening (`Err(status_and_log)`). No wall-clock guess.
pub(crate) fn wait_for_listening(child: &mut Child, log: &Path) -> Result<SocketAddr, String> {
    loop {
        let text = std::fs::read_to_string(log).unwrap_or_default();
        if let Some(addr) = listening_addr(&text) {
            return Ok(addr);
        }
        if let Some(status) = child.try_wait().unwrap() {
            let text = std::fs::read_to_string(log).unwrap_or_default();
            if let Some(addr) = listening_addr(&text) {
                return Ok(addr);
            }
            return Err(format!("server exited early ({status}): {text}"));
        }
        std::thread::sleep(std::time::Duration::from_millis(20));
    }
}
