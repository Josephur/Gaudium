//! `--nic-selftest <image>` on a Direct session: the checks of [`crate::nic::selftest`] without a model.
//!
//! The command stages the image beside the stock ones in a private folder and starts itself again on that folder,
//! because a process reads its images once. The second process takes the card as every Direct load does, confirms
//! the image, the number and the role of each NIC core before it sends anything, runs the checks and closes the card.
use super::{stock, VerifiedArcs};
use crate::{
    engine::{direct_close::both, direct_owner, shared::{lease::Lease, private_dir::PrivateDir}},
    live_report::LiveReporter,
    nic::{
        cores::DirectLink,
        layout as fw,
        selftest::{buffers, check, Memory, Places},
    },
};
use g2cf_exec::runtime::dag::{DagSession, ResidentBuffer};
use std::path::Path;

/// The second process of the command, with the folder of its images.
pub const WORKER: &str = "--nic-selftest-worker";
const ALIGN: u64 = 4096;

/// The test's one buffer on the card, and the grant to use it.
struct Card<'a>(&'a mut DagSession, ResidentBuffer, &'a Lease);

impl Card<'_> {
    fn offset(&self, addr: u64) -> Result<u64, String> {
        addr.checked_sub(self.1.address()).ok_or_else(|| format!("{addr:#x} lies before the test's buffer"))
    }
}

impl Memory for Card<'_> {
    // (no request is on its way when this is asked: the checks wait for each)
    fn may_go_on(&mut self) -> Result<(), String> {
        self.2.before_program()
    }
    fn write(&mut self, bytes: &[u8], addr: u64) -> Result<(), String> {
        self.may_go_on()?;
        let at = self.offset(addr)?;
        self.0.upload_range(self.1, at, bytes).map_err(|e| e.to_string())
    }
    fn read(&mut self, addr: u64, out: &mut [u8]) -> Result<(), String> {
        self.may_go_on()?;
        let at = self.offset(addr)?;
        out.copy_from_slice(&self.0.download_range(self.1, at, out.len() as u64).map_err(|e| e.to_string())?);
        Ok(())
    }
}

/// Where the buffers of `sizes` lie in one that starts at `base`, and the bytes they take together.
// TODO(proof #1217): the buffers lie one behind the other, each at a whole page.
fn place(base: u64, sizes: &[(&str, u64); 6]) -> Option<(Places, u64)> {
    let mut at = [0; 6];
    let mut end = base;
    for (addr, (_, bytes)) in at.iter_mut().zip(sizes) {
        *addr = end;
        end = end.checked_add(*bytes)?.checked_next_multiple_of(ALIGN)?;
    }
    Some((at, end - base))
}

/// The command: checks and stages `image`, then runs the checks in a process on it.
pub fn run(image: &str) -> Result<(), String> {
    let folder = PrivateDir::new("gaudium-nic-selftest-").map_err(|e| format!("a folder for the images: {e}"))?;
    let root = folder.path().join("profile");
    let name = root.to_str().ok_or("the folder for temporary files has a name that is no text")?;
    stock::nic_profile(&["stage".into(), image.into(), name.into()])?;
    let mut worker = crate::child_program::command()?;
    direct_owner::profile_environment(&mut worker, &root);
    let ended = worker.arg(WORKER).arg(&root).status().map_err(|e| format!("start the self-test: {e}"))?;
    if ended.success() { Ok(()) } else { Err(format!("the process on the card ended with {ended}")) }
}

/// The process on the card, started on the images in `root`.
pub fn serve(root: &Path) -> Result<(), String> {
    // (the grant outlives the session, and the reporter its close)
    let (_exclusive, lease) = direct_owner::acquire(None)?;
    let live = LiveReporter::for_active_device(Path::new("nic-selftest"));
    live.set_phase("loading", "NIC core self-test");
    let most = place(0, &buffers(true)).ok_or("the test's buffers overflow")?.1;
    let config = direct_owner::stock_config(most)?;
    let arcs = VerifiedArcs::default();
    let offers = [stock::whole_arena(false).map_err(|e| e.to_string())?];
    let mut session = stock::open(root, config.hbm_bytes, &offers, &lease, &arcs).map_err(|e| e.to_string())?;
    let ran = on_cores(&mut session, &lease, &arcs, most);
    let closed = session.close().map_err(|e| format!("close the card: {e}"));
    live.set_phase("idle", "closed");
    both(ran, closed).map_err(|e| e.to_string())?;
    println!("NIC SELFTEST PASS");
    Ok(())
}

/// The checks on the open card. Every core is stopped again before this returns, also behind an error.
fn on_cores(session: &mut DagSession, lease: &Lease, arcs: &VerifiedArcs, bytes: u64) -> Result<(), String> {
    let scans = arcs.take_with_watchdog()?;
    let fd = crate::synapse::flight_recorder::find_device_fd().ok_or("the self-test needs exactly one open accelerator")?;
    let buffer = session.alloc_hbm_aligned(bytes, ALIGN).map_err(|e| e.to_string())?;
    let (at, _) = place(buffer.address(), &buffers(scans)).ok_or("the test's buffers overflow")?;
    // (an open sends a ping; a link that is open stops its core when it is dropped)
    let link = |arc, role| {
        lease.before_program()?;
        DirectLink::open(fd, arc, role)
    };
    let mut radar = link(fw::ARC_RADAR, fw::ROLE_RADAR)?;
    let mut probes = link(fw::ARC_PROBES, fw::ROLE_PROBES)?;
    let mut watchdog = scans.then(|| link(fw::ARC_WATCHDOG, fw::ROLE_WATCHDOG)).transpose()?;
    let ran = check(&mut Card(session, buffer, lease), &at, &mut radar.0, &mut probes.0, watchdog.as_mut().map(|w| &mut w.0));
    let stopped = [Some(&mut radar), Some(&mut probes), watchdog.as_mut()].into_iter().flatten().map(DirectLink::close);
    both(ran, crate::engine::direct_close::all(stopped)).map_err(|e| e.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_buffers_lie_apart_at_whole_pages() {
        for scans in [false, true] {
            let sizes = buffers(scans);
            let (at, bytes) = place(7 * ALIGN, &sizes).unwrap();
            for i in 0..6 {
                assert_eq!(at[i] % ALIGN, 0);
                assert!(at[i] + sizes[i].1 <= at.get(i + 1).copied().unwrap_or(7 * ALIGN + bytes));
            }
            assert!(bytes <= place(0, &buffers(true)).unwrap().1, "the plan of the open covers both");
        }
        assert!(place(u64::MAX - ALIGN, &buffers(false)).is_none());
    }

    #[test]
    fn every_copy_and_every_open_asks_first_whether_to_go_on() {
        let code = include_str!("selftest.rs").split_once("#[cfg(test)]").unwrap().0;
        for (work, question) in [
            (".upload_range(", "self.may_go_on()?;"),
            (".download_range(", "self.may_go_on()?;"),
            ("DirectLink::open(", "lease.before_program()?;"),
        ] {
            assert_eq!(code.matches(work).count(), 1, "{work}");
            let (before, _) = code.split_once(work).unwrap();
            let body = before.rsplit_once(" {\n").unwrap().1;
            assert_eq!(body.lines().next().unwrap().trim(), question, "{work}");
        }
    }

    #[test]
    fn an_image_of_another_kind_is_refused_before_a_process_starts() {
        let file = std::env::temp_dir().join(format!("gaudium-no-image-{}", std::process::id()));
        std::fs::write(&file, b"no image").unwrap();
        assert!(run(file.to_str().unwrap()).unwrap_err().contains("wrong worker length"));
        std::fs::remove_file(&file).unwrap();
    }
}
