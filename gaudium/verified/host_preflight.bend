# Verified Host Preflight Core
# Formally specifies and proves the Gaudi 2 host-readiness and pre-open admission rules:
#   - Kernel version + IOMMU passthrough assessment (kernel >= threshold without identity domain
#     or `iommu=pt` warns; confirmed identity domain or older kernel passes)
#   - Pre-open `/dev/accel/accel*` holder admission (any other process in uninterruptible D state
#     always blocks device open; non-D holders warn busy without hard-blocking retry)
#   - `/dev/infiniband/uverbs*` accessibility check (skipped under `--no-comm-layer`; flags
#     missing or inaccessible uverbs when the communication layer is enabled)
#   - PCS link stability (`pcs_link_toggles`) check (skipped under `--no-comm-layer`; warns when
#     inspected ports exceed the caller's toggle threshold)
#   - Combined preflight verdict (D-state block dominates; any warning prevents Pass)

import Base
import nat_lemmas.bend as L
import lemmas.bend as G

# ============================================================================
# 1. Kernel Version & IOMMU Passthrough Assessment
# ============================================================================

type HpIommuDomain is Data:
  HpDomIdentity{}
  HpDomTranslated{}
  HpDomUnknown{}

type HpIommuVerdict is Data:
  HpIommuOk{}
  HpIommuWarnTranslated{}
  HpIommuWarnMissingPt{}

# True when kernel version (major, minor) is at least (req_major, req_minor).
def hp_version_ge(+major: Nat, +minor: Nat, +req_major: Nat, +req_minor: Nat) -> Bool:
  Bool.or(
    Nat.is_lt(req_major, major),
    Bool.and(Nat.is_eq(major, req_major), Nat.is_le(req_minor, minor)))

def hp_iommu_check_if(ge: Bool, domain: HpIommuDomain, cmdline_pt: Bool) -> HpIommuVerdict:
  match ge:
    case False{}:
      HpIommuOk{}
    case True{}:
      match domain:
        case HpDomTranslated{}:
          HpIommuWarnTranslated{}
        case HpDomIdentity{}:
          HpIommuOk{}
        case HpDomUnknown{}:
          match cmdline_pt:
            case True{}:
              HpIommuOk{}
            case False{}:
              HpIommuWarnMissingPt{}

# Assess IOMMU passthrough readiness for kernel (major, minor) against required version
# (req_major, req_minor), whether `/proc/cmdline` enables passthrough (`iommu=pt`), and the
# observed sysfs IOMMU domain type.
def hp_iommu_check(
  +major: Nat,
  +minor: Nat,
  +req_major: Nat,
  +req_minor: Nat,
  cmdline_pt: Bool,
  domain: HpIommuDomain,
) -> HpIommuVerdict:
  hp_iommu_check_if(hp_version_ge(major, minor, req_major, req_minor), domain, cmdline_pt)

def hp_iommu_warns(v: HpIommuVerdict) -> Bool:
  match v:
    case HpIommuOk{}:
      False{}
    case HpIommuWarnTranslated{}:
      True{}
    case HpIommuWarnMissingPt{}:
      True{}

# Helper lemmas for hp_version_ge (erased before Rust codegen).
def hp_ge_same_major(+req_maj: Nat, +req_min: Nat, +d: Nat) -> {hp_version_ge(req_maj, Nat.add(req_min, d), req_maj, req_min) == True{} : Bool}:
  %Equal.sym(Bool, Nat.is_eq(req_maj, req_maj), True{}, G.g_nat_eq_refl(req_maj)) : {Bool.or(Nat.is_lt(req_maj, req_maj), Bool.and(_, Nat.is_le(req_min, Nat.add(req_min, d)))) == True{} : Bool}
  %Equal.sym(Bool, Nat.is_le(req_min, Nat.add(req_min, d)), True{}, L.nat_add_le_r(req_min, d)) : {Bool.or(Nat.is_lt(req_maj, req_maj), _) == True{} : Bool}
  G.g_bool_or_true_r(Nat.is_lt(req_maj, req_maj))

def hp_ge_higher_major(+req_maj: Nat, +d: Nat, +minor: Nat, +req_min: Nat) -> {hp_version_ge(Nat.add(req_maj, 1n+d), minor, req_maj, req_min) == True{} : Bool}:
  %Equal.sym(Bool, Nat.is_lt(req_maj, Nat.add(req_maj, 1n+d)), True{}, G.g_nat_lt_add_succ(req_maj, d)) : {Bool.or(_, Bool.and(Nat.is_eq(Nat.add(req_maj, 1n+d), req_maj), Nat.is_le(req_min, minor))) == True{} : Bool}
  {==}

def hp_ge_lower_major(+maj: Nat, +d: Nat, +minor: Nat, +req_min: Nat) -> {hp_version_ge(maj, minor, Nat.add(maj, 1n+d), req_min) == False{} : Bool}:
  %Equal.sym(Bool, Nat.is_lt(Nat.add(maj, 1n+d), maj), False{}, G.g_nat_lt_add_r_false(maj, 1n+d)) : {Bool.or(_, Bool.and(Nat.is_eq(maj, Nat.add(maj, 1n+d)), Nat.is_le(req_min, minor))) == False{} : Bool}
  %Equal.sym(Bool, Nat.is_eq(maj, Nat.add(maj, 1n+d)), False{}, G.g_nat_eq_succ_add_false(maj, d)) : {Bool.and(_, Nat.is_le(req_min, minor)) == False{} : Bool}
  {==}

def hp_ge_lower_minor(+req_maj: Nat, +minor: Nat, +d: Nat) -> {hp_version_ge(req_maj, minor, req_maj, Nat.add(minor, 1n+d)) == False{} : Bool}:
  %Equal.sym(Bool, Nat.is_lt(req_maj, req_maj), False{}, G.g_nat_lt_irrefl(req_maj)) : {Bool.or(_, Bool.and(Nat.is_eq(req_maj, req_maj), Nat.is_le(Nat.add(minor, 1n+d), minor))) == False{} : Bool}
  %Equal.sym(Bool, Nat.is_le(Nat.add(minor, 1n+d), minor), False{}, G.g_nat_le_add_succ_false(minor, d)) : {Bool.and(Nat.is_eq(req_maj, req_maj), _) == False{} : Bool}
  G.g_bool_and_false_r(Nat.is_eq(req_maj, req_maj))

# promise: on a kernel with the required major version and a minor at or above required, an active translated IOMMU domain always warns even if cmdline requests passthrough
# harm: host-resident PMMU page tables on Gaudi 2 can corrupt memory or degrade H2D DMA when the active IOMMU domain is translated
# catches: trusting cmdline_pt over an observed HpDomTranslated domain in hp_iommu_check_if
law hp_iommu_translated_warns_same_major:
  for +req_maj: Nat
  for +req_min: Nat
  for +d: Nat
  for +cmdline_pt: Bool
  {hp_iommu_warns(hp_iommu_check(req_maj, Nat.add(req_min, d), req_maj, req_min, cmdline_pt, HpDomTranslated{})) == True{} : Bool}

def hp_iommu_translated_warns_same_major(req_maj, req_min, d, cmdline_pt):
  %Equal.sym(Bool, hp_version_ge(req_maj, Nat.add(req_min, d), req_maj, req_min), True{}, hp_ge_same_major(req_maj, req_min, d)) : {hp_iommu_warns(hp_iommu_check_if(_, HpDomTranslated{}, cmdline_pt)) == True{} : Bool}
  {==}

# promise: any kernel with a strictly higher major version than required still warns on a translated IOMMU domain regardless of minor version
# harm: kernel 7.0+ hosts would bypass the 6.8+ IOMMU check if minor version were compared independently of major version
# catches: comparing minor >= req_minor even when major > req_major in hp_version_ge
law hp_iommu_translated_warns_higher_major:
  for +req_maj: Nat
  for +req_min: Nat
  for +d: Nat
  for +minor: Nat
  for +cmdline_pt: Bool
  {hp_iommu_warns(hp_iommu_check(Nat.add(req_maj, 1n+d), minor, req_maj, req_min, cmdline_pt, HpDomTranslated{})) == True{} : Bool}

def hp_iommu_translated_warns_higher_major(req_maj, req_min, d, minor, cmdline_pt):
  %Equal.sym(Bool, hp_version_ge(Nat.add(req_maj, 1n+d), minor, req_maj, req_min), True{}, hp_ge_higher_major(req_maj, d, minor, req_min)) : {hp_iommu_warns(hp_iommu_check_if(_, HpDomTranslated{}, cmdline_pt)) == True{} : Bool}
  {==}

# promise: on a kernel with the required major version and a minor at or above required, an unknown sysfs domain without iommu=pt on cmdline always warns
# harm: containers or hosts lacking sysfs IOMMU visibility would silently start without passthrough on kernel 6.8+
# catches: returning HpIommuOk for HpDomUnknown when cmdline_pt is False
law hp_iommu_missing_pt_warns_same_major:
  for +req_maj: Nat
  for +req_min: Nat
  for +d: Nat
  {hp_iommu_warns(hp_iommu_check(req_maj, Nat.add(req_min, d), req_maj, req_min, False{}, HpDomUnknown{})) == True{} : Bool}

def hp_iommu_missing_pt_warns_same_major(req_maj, req_min, d):
  %Equal.sym(Bool, hp_version_ge(req_maj, Nat.add(req_min, d), req_maj, req_min), True{}, hp_ge_same_major(req_maj, req_min, d)) : {hp_iommu_warns(hp_iommu_check_if(_, HpDomUnknown{}, False{})) == True{} : Bool}
  {==}

# promise: any kernel with a strictly higher major version than required still warns when sysfs domain is unknown and iommu=pt is absent
# harm: kernel 7.0+ containers lacking sysfs IOMMU visibility would bypass the 6.8+ missing-iommu=pt warning
# catches: comparing minor >= req_minor even when major > req_major in hp_version_ge
law hp_iommu_missing_pt_warns_higher_major:
  for +req_maj: Nat
  for +req_min: Nat
  for +d: Nat
  for +minor: Nat
  {hp_iommu_warns(hp_iommu_check(Nat.add(req_maj, 1n+d), minor, req_maj, req_min, False{}, HpDomUnknown{})) == True{} : Bool}

def hp_iommu_missing_pt_warns_higher_major(req_maj, req_min, d, minor):
  %Equal.sym(Bool, hp_version_ge(Nat.add(req_maj, 1n+d), minor, req_maj, req_min), True{}, hp_ge_higher_major(req_maj, d, minor, req_min)) : {hp_iommu_warns(hp_iommu_check_if(_, HpDomUnknown{}, False{})) == True{} : Bool}
  {==}

def hp_iommu_identity_if_ok(ge: Bool, cmdline_pt: Bool) -> {hp_iommu_warns(hp_iommu_check_if(ge, HpDomIdentity{}, cmdline_pt)) == False{} : Bool}:
  match ge:
    case False{}: {==}
    case True{}: {==}

# promise: a confirmed identity IOMMU domain never warns regardless of kernel version or cmdline flags
# harm: properly configured passthrough hosts (including kernel-default passthrough) would emit false warnings
# catches: ignoring HpDomIdentity and requiring cmdline_pt even when sysfs confirms identity
law hp_iommu_identity_never_warns:
  for +maj: Nat
  for +min: Nat
  for +req_maj: Nat
  for +req_min: Nat
  for +cmdline_pt: Bool
  {hp_iommu_warns(hp_iommu_check(maj, min, req_maj, req_min, cmdline_pt, HpDomIdentity{})) == False{} : Bool}

def hp_iommu_identity_never_warns(maj, min, req_maj, req_min, cmdline_pt):
  hp_iommu_identity_if_ok(hp_version_ge(maj, min, req_maj, req_min), cmdline_pt)

def hp_iommu_unknown_pt_if_ok(ge: Bool) -> {hp_iommu_warns(hp_iommu_check_if(ge, HpDomUnknown{}, True{})) == False{} : Bool}:
  match ge:
    case False{}: {==}
    case True{}: {==}

# promise: when sysfs IOMMU domain is unknown and /proc/cmdline enables iommu=pt, preflight never warns
# harm: containers without sysfs IOMMU group visibility that boot with iommu=pt would emit false warnings
# catches: ignoring cmdline_pt (treating it as False) for HpDomUnknown in hp_iommu_check
law hp_iommu_cmdline_pt_unknown_ok:
  for +maj: Nat
  for +min: Nat
  for +req_maj: Nat
  for +req_min: Nat
  {hp_iommu_warns(hp_iommu_check(maj, min, req_maj, req_min, True{}, HpDomUnknown{})) == False{} : Bool}

def hp_iommu_cmdline_pt_unknown_ok(maj, min, req_maj, req_min):
  hp_iommu_unknown_pt_if_ok(hp_version_ge(maj, min, req_maj, req_min))

# promise: a kernel with a strictly lower major version than required never triggers the kernel-gated IOMMU warning
# harm: older LTS kernels below the requirement would emit spurious warnings
# catches: dropping the version gate in hp_iommu_check_if
law hp_iommu_old_major_never_warns:
  for +maj: Nat
  for +min: Nat
  for +d: Nat
  for +req_min: Nat
  for +cmdline_pt: Bool
  for +dom: HpIommuDomain
  {hp_iommu_warns(hp_iommu_check(maj, min, Nat.add(maj, 1n+d), req_min, cmdline_pt, dom)) == False{} : Bool}

def hp_iommu_old_major_never_warns(maj, min, d, req_min, cmdline_pt, dom):
  %Equal.sym(Bool, hp_version_ge(maj, min, Nat.add(maj, 1n+d), req_min), False{}, hp_ge_lower_major(maj, d, min, req_min)) : {hp_iommu_warns(hp_iommu_check_if(_, dom, cmdline_pt)) == False{} : Bool}
  {==}

# promise: a kernel with the required major version and a strictly lower minor version never triggers the kernel-gated IOMMU warning
# harm: kernels such as 6.6 LTS would emit spurious 6.8+ warnings
# catches: matching major == req_major without checking minor >= req_minor in hp_version_ge
law hp_iommu_old_minor_never_warns:
  for +req_maj: Nat
  for +min: Nat
  for +d: Nat
  for +cmdline_pt: Bool
  for +dom: HpIommuDomain
  {hp_iommu_warns(hp_iommu_check(req_maj, min, req_maj, Nat.add(min, 1n+d), cmdline_pt, dom)) == False{} : Bool}

def hp_iommu_old_minor_never_warns(req_maj, min, d, cmdline_pt, dom):
  %Equal.sym(Bool, hp_version_ge(req_maj, min, req_maj, Nat.add(min, 1n+d)), False{}, hp_ge_lower_minor(req_maj, min, d)) : {hp_iommu_warns(hp_iommu_check_if(_, dom, cmdline_pt)) == False{} : Bool}
  {==}

# ============================================================================
# 2. Pre-open /dev/accel/accel* Holder Admission
# ============================================================================

type HpAccelVerdict is Data:
  HpAccelClear{}
  HpAccelBusy{}
  HpAccelWedgedDState{}

# Decide whether opening `/dev/accel/accel*` may proceed given the number of other processes
# currently holding a compute accel fd in uninterruptible D state vs any other live state.
def hp_accel_admit(+d_state_holders: Nat, +active_holders: Nat) -> HpAccelVerdict:
  match d_state_holders:
    case 0n:
      match active_holders:
        case 0n:
          HpAccelClear{}
        case 1n+_:
          HpAccelBusy{}
    case 1n+_:
      HpAccelWedgedDState{}

def hp_accel_blocks(v: HpAccelVerdict) -> Bool:
  match v:
    case HpAccelWedgedDState{}:
      True{}
    case _:
      False{}

def hp_accel_warns(v: HpAccelVerdict) -> Bool:
  match v:
    case HpAccelBusy{}:
      True{}
    case _:
      False{}

# promise: any other process in uninterruptible D state holding /dev/accel/accel* always blocks opening the device
# harm: opening a wedged card causes silent -EBUSY loops, hangs, or crashes both openers
# catches: checking active_holders before d_state_holders or downgrading D-state holders to Busy
law hp_dstate_always_blocks:
  for +d: Nat
  for +active: Nat
  {hp_accel_blocks(hp_accel_admit(1n+d, active)) == True{} : Bool}

def hp_dstate_always_blocks(d, active):
  {==}

# promise: when no process holds /dev/accel/accel* in D state, preflight never hard-blocks opening the device
# harm: normal startup or transient handover between processes would be falsely rejected
# catches: blocking when active_holders > 0 or blocking unconditionally in hp_accel_admit
law hp_no_dstate_never_blocks:
  for +active: Nat
  {hp_accel_blocks(hp_accel_admit(0n, active)) == False{} : Bool}

def hp_no_dstate_never_blocks(active):
  match active:
    case 0n: {==}
    case 1n+_: {==}

# promise: a live non-D holder of /dev/accel/accel* is always reported as a busy warning
# harm: concurrent single-card openers would not receive a preflight warning naming the current holder
# catches: returning HpAccelClear when active_holders > 0 and d_state_holders == 0
law hp_active_holder_warns_busy:
  for +a: Nat
  {hp_accel_warns(hp_accel_admit(0n, 1n+a)) == True{} : Bool}

def hp_active_holder_warns_busy(a):
  {==}

# promise: when zero other processes hold /dev/accel/accel*, preflight neither blocks nor warns busy
# harm: an idle card would report spurious busy warnings or refuse startup
# catches: returning HpAccelBusy when both d_state_holders and active_holders are 0 in hp_accel_admit
law hp_clear_holders_never_warns:
  {Bool.or(hp_accel_blocks(hp_accel_admit(0n, 0n)), hp_accel_warns(hp_accel_admit(0n, 0n))) == False{} : Bool}

def hp_clear_holders_never_warns():
  {==}

# ============================================================================
# 3. /dev/infiniband/uverbs* Accessibility Check
# ============================================================================

type HpUverbsVerdict is Data:
  HpUverbsNotNeeded{}
  HpUverbsOk{}
  HpUverbsMissing{}
  HpUverbsInaccessible{}

# Assess `/dev/infiniband/uverbs*` availability given whether `--no-comm-layer` is active, how many
# uverbs device nodes exist, and how many are readable and writable by this process.
def hp_uverbs_check(comm_layer_off: Bool, +present: Nat, +accessible: Nat) -> HpUverbsVerdict:
  match comm_layer_off:
    case True{}:
      HpUverbsNotNeeded{}
    case False{}:
      match present:
        case 0n:
          HpUverbsMissing{}
        case 1n+_:
          match accessible:
            case 0n:
              HpUverbsInaccessible{}
            case 1n+_:
              HpUverbsOk{}

def hp_uverbs_needs_attention(v: HpUverbsVerdict) -> Bool:
  match v:
    case HpUverbsMissing{}:
      True{}
    case HpUverbsInaccessible{}:
      True{}
    case _:
      False{}

# promise: with --no-comm-layer active, missing or inaccessible uverbs devices never trigger an attention flag
# harm: single-card containers using --no-comm-layer without /dev/infiniband would receive false warnings
# catches: ignoring comm_layer_off and checking uverbs even when the communication layer is disabled
law hp_uverbs_no_comm_never_flags:
  for +present: Nat
  for +accessible: Nat
  {hp_uverbs_needs_attention(hp_uverbs_check(True{}, present, accessible)) == False{} : Bool}

def hp_uverbs_no_comm_never_flags(present, accessible):
  {==}

# promise: with the communication layer enabled, zero uverbs nodes always triggers an attention flag
# harm: containers missing /dev/infiniband/uverbs* would fail synDeviceAcquire without explaining why
# catches: checking only accessible without verifying present > 0 in hp_uverbs_check
law hp_uverbs_missing_flagged:
  for +accessible: Nat
  {hp_uverbs_needs_attention(hp_uverbs_check(False{}, 0n, accessible)) == True{} : Bool}

def hp_uverbs_missing_flagged(accessible):
  {==}

# promise: with the communication layer enabled, present uverbs nodes that are all inaccessible always trigger an attention flag
# harm: permission or cgroup device-allowlist errors on /dev/infiniband/uverbs* would go undiagnosed
# catches: checking device presence alone and ignoring uverbs accessibility
law hp_uverbs_inaccessible_flagged:
  for +p: Nat
  {hp_uverbs_needs_attention(hp_uverbs_check(False{}, 1n+p, 0n)) == True{} : Bool}

def hp_uverbs_inaccessible_flagged(p):
  {==}

# promise: with the communication layer enabled, at least one present and accessible uverbs node passes cleanly
# harm: healthy scale-out or default-mode hosts would always report a uverbs problem
# catches: unconditionally flagging uverbs whenever comm_layer_off is False
law hp_uverbs_accessible_ok:
  for +p: Nat
  for +a: Nat
  {hp_uverbs_needs_attention(hp_uverbs_check(False{}, 1n+p, 1n+a)) == False{} : Bool}

def hp_uverbs_accessible_ok(p, a):
  {==}

# ============================================================================
# 4. PCS Link Stability Counter Check
# ============================================================================

type HpPcsVerdict is Data:
  HpPcsSkipped{}
  HpPcsNoPorts{}
  HpPcsStable{}
  HpPcsFlapping{}

def hp_pcs_threshold(over: Bool) -> HpPcsVerdict:
  match over:
    case True{}:
      HpPcsFlapping{}
    case False{}:
      HpPcsStable{}

# Assess NIC PCS link stability from the number of inspected `hbl_*` ports, the maximum
# `pcs_link_toggles` counter observed across them, and the caller's warning threshold.
def hp_pcs_check(
  comm_layer_off: Bool,
  +ports_inspected: Nat,
  +max_toggles: Nat,
  +warn_threshold: Nat,
) -> HpPcsVerdict:
  match comm_layer_off:
    case True{}:
      HpPcsSkipped{}
    case False{}:
      match ports_inspected:
        case 0n:
          HpPcsNoPorts{}
        case 1n+_:
          hp_pcs_threshold(Nat.is_lt(warn_threshold, max_toggles))

def hp_pcs_warns(v: HpPcsVerdict) -> Bool:
  match v:
    case HpPcsFlapping{}:
      True{}
    case _:
      False{}

# promise: with --no-comm-layer active, PCS link toggle counters never trigger a warning
# harm: single-card hosts with unattached NIC ports polling in the background would emit false warnings
# catches: ignoring comm_layer_off in hp_pcs_check
law hp_pcs_no_comm_never_warns:
  for +ports: Nat
  for +toggles: Nat
  for +thr: Nat
  {hp_pcs_warns(hp_pcs_check(True{}, ports, toggles, thr)) == False{} : Bool}

def hp_pcs_no_comm_never_warns(ports, toggles, thr):
  {==}

# promise: with the communication layer enabled and inspected ports present, a toggle count strictly above warn_threshold always warns
# harm: flapping scale-out NIC links would be missed before launching distributed workloads
# catches: inverting the threshold comparison or ignoring max_toggles in hp_pcs_check
law hp_pcs_above_threshold_warns:
  for +p: Nat
  for +thr: Nat
  for +excess: Nat
  {hp_pcs_warns(hp_pcs_check(False{}, 1n+p, Nat.add(thr, 1n+excess), thr)) == True{} : Bool}

def hp_pcs_above_threshold_warns(p, thr, excess):
  %Equal.sym(Bool, Nat.is_lt(thr, Nat.add(thr, 1n+excess)), True{}, G.g_nat_lt_add_succ(thr, excess)) : {hp_pcs_warns(hp_pcs_threshold(_)) == True{} : Bool}
  {==}

# promise: with the communication layer enabled and inspected ports present, a toggle count at or below warn_threshold never warns
# harm: stable ports with zero (or allowed) toggles would trigger false flapping warnings
# catches: using <= instead of < on warn_threshold vs max_toggles in hp_pcs_check
law hp_pcs_within_threshold_stable:
  for +p: Nat
  for +toggles: Nat
  for +slack: Nat
  {hp_pcs_warns(hp_pcs_check(False{}, 1n+p, toggles, Nat.add(toggles, slack))) == False{} : Bool}

def hp_pcs_within_threshold_stable(p, toggles, slack):
  %Equal.sym(Bool, Nat.is_lt(Nat.add(toggles, slack), toggles), False{}, G.g_nat_lt_add_r_false(toggles, slack)) : {hp_pcs_warns(hp_pcs_threshold(_)) == False{} : Bool}
  {==}

# promise: when zero NIC ports were inspected, PCS health never warns of link flapping
# harm: hosts without hbl_* sysfs counters or startup runs that skip PCS polling would falsely warn
# catches: omitting the ports_inspected == 0 guard in hp_pcs_check
law hp_pcs_zero_ports_never_warns:
  for +comm_off: Bool
  for +toggles: Nat
  for +thr: Nat
  {hp_pcs_warns(hp_pcs_check(comm_off, 0n, toggles, thr)) == False{} : Bool}

def hp_pcs_zero_ports_never_warns(comm_off, toggles, thr):
  match comm_off:
    case True{}: {==}
    case False{}: {==}

# ============================================================================
# 5. Combined Overall Preflight Verdict
# ============================================================================

type HpOverall is Data:
  HpPass{}
  HpWarn{}
  HpBlock{}

def hp_overall_if(block: Bool, warn: Bool) -> HpOverall:
  match block:
    case True{}:
      HpBlock{}
    case False{}:
      match warn:
        case True{}:
          HpWarn{}
        case False{}:
          HpPass{}

def hp_overall(
  +accel: HpAccelVerdict,
  +iommu: HpIommuVerdict,
  +uverbs: HpUverbsVerdict,
  +pcs: HpPcsVerdict,
) -> HpOverall:
  hp_overall_if(
    hp_accel_blocks(accel),
    Bool.or(
      Bool.or(hp_accel_warns(accel), hp_iommu_warns(iommu)),
      Bool.or(hp_uverbs_needs_attention(uverbs), hp_pcs_warns(pcs))))

def hp_overall_blocks(o: HpOverall) -> Bool:
  match o:
    case HpBlock{}:
      True{}
    case _:
      False{}

def hp_overall_passes(o: HpOverall) -> Bool:
  match o:
    case HpPass{}:
      True{}
    case _:
      False{}

# promise: a wedged D-state accel holder always makes the overall preflight verdict block regardless of other checks
# harm: clean IOMMU or uverbs checks could mask a wedged card and let device open proceed into a hang
# catches: checking warnings before hp_accel_blocks or omitting hp_accel_blocks in hp_overall
law hp_overall_dstate_always_blocks:
  for +iommu: HpIommuVerdict
  for +uverbs: HpUverbsVerdict
  for +pcs: HpPcsVerdict
  {hp_overall_blocks(hp_overall(HpAccelWedgedDState{}, iommu, uverbs, pcs)) == True{} : Bool}

def hp_overall_dstate_always_blocks(iommu, uverbs, pcs):
  {==}

def hp_overall_if_false_no_block(w: Bool) -> {hp_overall_blocks(hp_overall_if(False{}, w)) == False{} : Bool}:
  match w:
    case True{}: {==}
    case False{}: {==}

# promise: without a wedged D-state accel holder, warnings never escalate into a hard block
# harm: advisory IOMMU, uverbs, busy-holder, or PCS warnings would block hosts that can still open the device
# catches: escalating hp_iommu_warns or hp_uverbs_needs_attention into HpBlock in hp_overall
law hp_overall_no_dstate_never_blocks:
  for +busy: Bool
  for +iommu: HpIommuVerdict
  for +uverbs: HpUverbsVerdict
  for +pcs: HpPcsVerdict
  {hp_overall_blocks(hp_overall(Bool.pick(HpAccelVerdict, busy, HpAccelBusy{}, HpAccelClear{}), iommu, uverbs, pcs)) == False{} : Bool}

def hp_overall_no_dstate_never_blocks(busy, iommu, uverbs, pcs):
  match busy:
    case True{}:
      {==}
    case False{}:
      hp_overall_if_false_no_block(Bool.or(hp_iommu_warns(iommu), Bool.or(hp_uverbs_needs_attention(uverbs), hp_pcs_warns(pcs))))

# promise: when all four preflight checks are clean (including HpPcsNoPorts and independent uverbs/PCS clean states), the overall verdict passes
# harm: healthy hosts (including default startup where PCS polling is skipped as HpPcsNoPorts) would report spurious warnings or blocks
# catches: treating HpPcsNoPorts as a warning or returning HpWarn in hp_overall_if
law hp_overall_clean_passes:
  for +uverbs_ok: Bool
  for +pcs_skip: Bool
  for +pcs_no_ports: Bool
  {hp_overall_passes(hp_overall(HpAccelClear{}, HpIommuOk{}, Bool.pick(HpUverbsVerdict, uverbs_ok, HpUverbsOk{}, HpUverbsNotNeeded{}), Bool.pick(HpPcsVerdict, pcs_skip, HpPcsSkipped{}, Bool.pick(HpPcsVerdict, pcs_no_ports, HpPcsNoPorts{}, HpPcsStable{})))) == True{} : Bool}

def hp_overall_clean_passes(uverbs_ok, pcs_skip, pcs_no_ports):
  match uverbs_ok pcs_skip pcs_no_ports:
    case True{} True{} True{}: {==}
    case True{} True{} False{}: {==}
    case True{} False{} True{}: {==}
    case True{} False{} False{}: {==}
    case False{} True{} True{}: {==}
    case False{} True{} False{}: {==}
    case False{} False{} True{}: {==}
    case False{} False{} False{}: {==}

# promise: an IOMMU warning prevents the overall preflight verdict from reporting Pass
# harm: hosts missing iommu=pt or running translated DMA domains on kernel 6.8+ would appear healthy
# catches: dropping hp_iommu_warns from hp_overall
law hp_overall_iommu_warn_never_passes:
  for +accel: HpAccelVerdict
  for +translated: Bool
  for +uverbs: HpUverbsVerdict
  for +pcs: HpPcsVerdict
  {hp_overall_passes(hp_overall(accel, Bool.pick(HpIommuVerdict, translated, HpIommuWarnTranslated{}, HpIommuWarnMissingPt{}), uverbs, pcs)) == False{} : Bool}

def hp_overall_iommu_warn_never_passes(accel, translated, uverbs, pcs):
  match accel translated:
    case HpAccelWedgedDState{} True{}: {==}
    case HpAccelWedgedDState{} False{}: {==}
    case HpAccelBusy{} True{}: {==}
    case HpAccelBusy{} False{}: {==}
    case HpAccelClear{} True{}: {==}
    case HpAccelClear{} False{}: {==}

# promise: a uverbs attention verdict prevents the overall preflight verdict from reporting Pass
# harm: containers missing /dev/infiniband/uverbs* with comm layer on would appear healthy
# catches: dropping hp_uverbs_needs_attention from hp_overall
law hp_overall_uverbs_issue_never_passes:
  for +accel: HpAccelVerdict
  for +iommu: HpIommuVerdict
  for +missing: Bool
  for +pcs: HpPcsVerdict
  {hp_overall_passes(hp_overall(accel, iommu, Bool.pick(HpUverbsVerdict, missing, HpUverbsMissing{}, HpUverbsInaccessible{}), pcs)) == False{} : Bool}

def hp_overall_uverbs_issue_never_passes(accel, iommu, missing, pcs):
  match accel iommu missing:
    case HpAccelWedgedDState{} _ _: {==}
    case HpAccelBusy{} _ _: {==}
    case HpAccelClear{} HpIommuWarnTranslated{} _: {==}
    case HpAccelClear{} HpIommuWarnMissingPt{} _: {==}
    case HpAccelClear{} HpIommuOk{} True{}: {==}
    case HpAccelClear{} HpIommuOk{} False{}: {==}

# promise: a PCS link-flapping warning prevents the overall preflight verdict from reporting Pass
# harm: unstable scale-out NIC links would be hidden behind a passing overall preflight
# catches: dropping hp_pcs_warns from hp_overall
law hp_overall_pcs_warn_never_passes:
  for +accel: HpAccelVerdict
  for +iommu: HpIommuVerdict
  for +uverbs: HpUverbsVerdict
  {hp_overall_passes(hp_overall(accel, iommu, uverbs, HpPcsFlapping{})) == False{} : Bool}

def hp_overall_pcs_warn_never_passes(accel, iommu, uverbs):
  match accel iommu uverbs:
    case HpAccelWedgedDState{} _ _: {==}
    case HpAccelBusy{} _ _: {==}
    case HpAccelClear{} HpIommuWarnTranslated{} _: {==}
    case HpAccelClear{} HpIommuWarnMissingPt{} _: {==}
    case HpAccelClear{} HpIommuOk{} HpUverbsMissing{}: {==}
    case HpAccelClear{} HpIommuOk{} HpUverbsInaccessible{}: {==}
    case HpAccelClear{} HpIommuOk{} HpUverbsOk{}: {==}
    case HpAccelClear{} HpIommuOk{} HpUverbsNotNeeded{}: {==}

# promise: a live busy accel holder prevents the overall preflight verdict from reporting Pass
# harm: running preflight while another process owns the card would report Pass instead of Warn
# catches: dropping hp_accel_warns from hp_overall
law hp_overall_busy_never_passes:
  for +iommu: HpIommuVerdict
  for +uverbs: HpUverbsVerdict
  for +pcs: HpPcsVerdict
  {hp_overall_passes(hp_overall(HpAccelBusy{}, iommu, uverbs, pcs)) == False{} : Bool}

def hp_overall_busy_never_passes(iommu, uverbs, pcs):
  {==}
