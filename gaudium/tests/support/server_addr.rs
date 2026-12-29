use std::net::SocketAddr;

/// The address the server bound before announcing that it was ready.
pub(crate) fn listening_addr(log: &str) -> Option<SocketAddr> {
    log.lines().find_map(|line| {
        let (addr, _) = line.strip_prefix("[server] listening on http://")?.split_once('/')?;
        let addr: SocketAddr = addr.parse().ok()?;
        (addr.port() != 0).then_some(addr)
    })
}
