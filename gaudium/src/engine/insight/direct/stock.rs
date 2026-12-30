//! A guarded NIC image beside stock compute firmware: the profile every
//! Direct owner on the stock MME opens for its taps. No model is named here.
use super::{
    profile::{Release, VerifiedArcs, NAME},
    DirectPlan,
};
use crate::{
    engine::shared::{lease::Lease, nic_profile::Wide, session_size},
    nic::{layout as fw, options, start::check_image},
    synapse::scal_fw::STOCK_DIR,
};
use g2cf_exec::{
    firmware::{Deployment, Plan, Role},
    runtime::{
        custom,
        dag::{CommandFootprint, DagSession, StockCommandPlan},
    },
};
use g2cf_proto::crypto::sha256;
use std::{fs::File, io::Read, path::Path};

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

fn read(path: &Path, len: usize) -> std::io::Result<Vec<u8>> {
    let mut data = vec![];
    File::open(path)?
        .take(len as u64 + 1)
        .read_to_end(&mut data)?;
    if data.len() != len {
        return Err(std::io::Error::other("wrong worker length"));
    }
    Ok(data)
}

/// `wide`: with 224 MiB for commands instead of 128 ([`widened`]).
fn profile(path: &Path, wide: bool) -> Result<(Plan, Release)> {
    let nic = read(path, fw::IMAGE_BYTES as usize)?;
    check_image(&nic)?;
    let id = Release::identify(sha256(&nic))?;
    id.check_requested()?;
    let mut selection = id.stock_mme()?;
    selection.set_wide_shared(wide);
    let plan = selection.verify(|role, name| {
        if role == Role::NicScaleUp {
            return Ok(nic.clone());
        }
        let image = selection.image(role).map_err(std::io::Error::other)?;
        read(&Path::new(STOCK_DIR).join(name), image.size())
    })?;
    Ok((plan, id))
}

/// The profile staged at `root`, and whether it is the wide one, which its patch tells. Every other
/// patch counts as the common one, which the check of the folder then refuses.
// TODO(rusty-bends-overhaul): a profile is wide exactly if the patch the session opens on is.
fn staged(root: &Path) -> Result<(Plan, Release, bool)> {
    let image = root.join("images").join(NAME);
    let patch = std::fs::read(root.join("config.json")).unwrap_or_default();
    let (plan, id) = profile(&image, false)?;
    if patch != plan.patch_json().as_bytes() {
        let (plan, id) = profile(&image, true)?;
        if patch == plan.patch_json().as_bytes() {
            return Ok((plan, id, true));
        }
    }
    Ok((plan, id, false))
}

/// A copy of the common profile at `root` whose sessions have 224 MiB for commands.
pub(crate) fn widened(root: &Path) -> Result<Wide> {
    preflight(root)?;
    Wide::staged(&profile(&root.join("images").join(NAME), true)?.0)
}

/// Whether the profile at `root` is a [`widened`] one.
pub(crate) fn is_wide(root: &Path) -> Result<bool> {
    Ok(staged(root)?.2)
}

/// The one offer of an owner that sizes no command plan of its own: the largest command arena of a
/// stock session, on a [`widened`] profile (`wide`) or without one.
// TODO(rusty-bends-overhaul): the plan's arena equals the untapped session's, and the wide one is
// offered only for a session whose patch gives it.
pub(crate) fn whole_arena(wide: bool) -> Result<StockCommandPlan> {
    let new = if wide { StockCommandPlan::new_wide } else { StockCommandPlan::new };
    let pool = session_size::profile(false, wide).limits();
    let plan = new(CommandFootprint { command_pages: (pool.commands / 4096) as usize, kernel_windows: 0 }, pool.hbm_shared)?;
    if plan.shared_bytes() != pool.commands {
        return Err("stock command arena size changed".into());
    }
    Ok(plan)
}

/// The deployment of `plan` at `root`, on which this process was started.
fn active<'a>(plan: &'a Plan, root: &Path) -> Result<Deployment<'a>> {
    let active = plan.check_deployment(root, Path::new(STOCK_DIR))?;
    if custom::dag_preflight(&active)?.is_some() {
        return Err("expected the stock MME".into());
    }
    Ok(active)
}

/// Everything [`open`] asks of the profile at `root` before it takes the card, for a load in this process.
// TODO(rusty-bends-overhaul): a profile that passes here passes every check of [`open`] ahead of the card.
pub(crate) fn preflight_active(root: &Path) -> Result<()> {
    active(&staged(root)?.0, root).map(drop)
}

/// Open the staged profile at `root` with one of `offers`, under `lease`.
// TODO(rusty-bends-overhaul): no command reaches a NIC core whose image,
// physical ID and role were not confirmed twice at this open.
pub(crate) fn open(
    root: &Path,
    hbm_bytes: u64,
    offers: &[StockCommandPlan],
    lease: &Lease,
    verified: &VerifiedArcs,
) -> Result<DagSession> {
    let (plan, release, _) = staged(root)?;
    let active = active(&plan, root)?;
    lease.verify()?;
    // SAFETY: The process owns one leased context. Only our pinned scale-up
    // image differs. It boots idle and keeps the stock status protocol.
    // A physical ID and role must be confirmed twice before any commands.
    let session = unsafe {
        custom::open_stock_dag_planned(&active, hbm_bytes, offers, |entry| {
            if entry.image.sha256() != release.hash()? {
                return Err("NIC image changed".into());
            }
            verified.confirmed(&entry)?;
            Ok(())
        })?
    };
    eprintln!("DSNIC verified {release:?} on stock MME");
    Ok(crate::engine::direct_hbm::on_its_card(session)?)
}

/// The readers of `plan` need the staged profile, which `flag` gives. A profile
/// without planned readers stays idle: a same-firmware control run, or a model
/// beside others whose features were all declined (no probes named for it, or
/// its calibration gave none), each with its recorded reason. One profile serves
/// every model of a server, so such a model must not stop the others from starting.
pub(crate) fn require_profile(plan: Option<&DirectPlan>, profile: bool, flag: &str) -> std::result::Result<(), String> {
    needs_profile(&plan.map_or_else(Vec::new, DirectPlan::asked), profile, &format!("add {flag} <dir>"))
}

/// The readers of a load that routes experts. Its worker opens on the images of one folder, and the
/// readers' own must be in it beside the one that routes (`nic`). Without it the model is served
/// without readers beside other models, which the log and `/props` say, and refused alone
/// ([`options::leave_off`]).
// TODO(rusty-bends-overhaul): no load plans a reader whose image its worker does not have.
pub(crate) fn on_routed_images(plan: Option<DirectPlan>, nic: bool) -> std::result::Result<Option<DirectPlan>, String> {
    const ADD: &str = "add --direct-nic <dir> and name a folder with this engine's MME image and the NIC image (a --q4-direct-nic profile) in GAUDIUM_DIRECT_ROUTED_PROFILE";
    let Some(plan) = plan else { return Ok(None) };
    let asked = plan.asked();
    match needs_profile(&asked, nic, ADD) {
        Ok(()) => Ok(Some(plan)),
        Err(why) => options::leave_off(plan.model().family, &asked, &why).map(|()| None),
    }
}

/// `asked`: the options that asked for the readers; `add`: what gives them their profile.
// TODO(rusty-bends-overhaul): no load that plans a reader starts without a
// profile, and the refusal names every option it is for and the one to add.
fn needs_profile(asked: &[&str], profile: bool, add: &str) -> std::result::Result<(), String> {
    let (options, need, them) = match asked {
        _ if profile => return Ok(()),
        [] => return Ok(()),
        [one] => (one.to_string(), "needs", "it"),
        [rest @ .., last] => (format!("{} and {last}", rest.join(", ")), "need", "them"),
    };
    Err(format!("{options} {need} a staged NIC profile: {add}, or leave {them} out"))
}

pub(crate) fn preflight(root: &Path) -> std::result::Result<(), String> {
    let (plan, _) = profile(&root.join("images").join(NAME), false).map_err(|e| e.to_string())?;
    plan.check_deployment(root, Path::new(STOCK_DIR))
        .map_err(|e| e.to_string())?;
    Ok(())
}

/// Build or verify a private, process-local stock compute profile.
pub(crate) fn nic_profile(args: &[String]) -> std::result::Result<(), String> {
    match args {
        [op, src, dest] if op == "stage" => {
            let (plan, release) = profile(Path::new(src), false).map_err(|e| e.to_string())?;
            plan.stage(Path::new(dest), Path::new(STOCK_DIR))
                .map_err(|e| e.to_string())?;
            preflight(Path::new(dest))?;
            eprintln!("[gaudium] staged stock MME, guarded NIC {release:?}");
            Ok(())
        }
        [op, dest] if op == "preflight" => preflight(Path::new(dest)),
        _ => Err("use --q3-nic-profile stage <nic> <dir> or preflight <dir>".into()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_profile_may_stay_idle_but_planned_taps_never_run_without_one() {
        let of = |asked: &[&str], profile| needs_profile(asked, profile, "add --direct-nic <dir>");
        let all = ["--context-radar", "--mind-reader", "--observatory"];
        for (asked, names, them) in [
            (&all[..1], "--context-radar needs", "it"),
            (&all[..2], "--context-radar and --mind-reader need", "them"),
            (&all, "--context-radar, --mind-reader and --observatory need", "them"),
        ] {
            let refusal = format!("{names} a staged NIC profile: add --direct-nic <dir>, or leave {them} out");
            assert_eq!((of(asked, false), of(asked, true)), (Err(refusal), Ok(())));
        }
        assert_eq!((of(&[], true), of(&[], false)), (Ok(()), Ok(())));
        assert_eq!((require_profile(None, true, ""), require_profile(None, false, "")), (Ok(()), Ok(())));
    }

    #[test]
    fn the_whole_arena_offer_is_the_untapped_sessions_arena() {
        let [plan, wide] = [false, true].map(|wide| whole_arena(wide).unwrap());
        assert_eq!((plan.shared_bytes(), plan.allocation_bytes()), ((128 << 20) - 2 * 4096, 128 << 20));
        assert_eq!((wide.shared_bytes(), wide.allocation_bytes()), ((224 << 20) - 2 * 4096, 224 << 20));
        assert_eq!(wide.shared_bytes() - plan.shared_bytes(), crate::engine::direct_owner::CommandArea::WIDE);
    }
}
