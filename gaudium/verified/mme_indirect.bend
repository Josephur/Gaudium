import Base
import nat_lemmas.bend as L
import lemmas.bend as G

# Verified core for Gaudi 2 MME Engine ARC indirect firmware (`--mme-firmware`, ABI
# `G2CF_MME_INDIRECT_V1`): start gating, per-core session lifecycle (including terminal
# `MmeStopped`, `MmeFailed`, and `MmeLost` states plus quiet settlement), 256 MiB HBM2 window
# bounds/alignment/non-overlap checks, activation window validation, and DCORE Sync Manager
# SOB address validation.

# ============================================================================
# 1. Helper lemmas (erased before Rust codegen)
# ============================================================================

# `(n / b) * b <= n` lifted for any `c <= n / b`: `c * b <= n` when `b = 1 + bp`.
def mme_mul_le_of_le_div(+c: Nat, +n: Nat, +bp: Nat, h: {Nat.is_le(c, Nat.div(n, 1n+bp)) == True{} : Bool}) -> {Nat.is_le(Nat.mul(c, 1n+bp), n) == True{} : Bool}:
  L.nat_le_trans(
    Nat.mul(c, 1n+bp),
    Nat.mul(Nat.div(n, 1n+bp), 1n+bp),
    n,
    L.nat_mul_le_mono_r(c, Nat.div(n, 1n+bp), 1n+bp, h),
    L.nat_align_down_le(n, bp)
  )

# `a <= c` implies `a + (c - a) == c`.
def mme_add_sub_cancel_l(+a: Nat, +c: Nat, ha: {Nat.is_le(a, c) == True{} : Bool}) -> {Nat.add(a, Nat.sub(c, a)) == c : Nat}:
  Equal.trans(Nat, Nat.add(a, Nat.sub(c, a)), Nat.add(Nat.sub(c, a), a), c, L.nat_add_comm(a, Nat.sub(c, a)), L.nat_sub_add_cancel(c, a, ha))

# `a <= c` and `b <= c - a` implies `a + b <= c`.
def mme_add_le_of_sub(+a: Nat, +b: Nat, +c: Nat, ha: {Nat.is_le(a, c) == True{} : Bool}, hb: {Nat.is_le(b, Nat.sub(c, a)) == True{} : Bool}) -> {Nat.is_le(Nat.add(a, b), c) == True{} : Bool}:
  L.nat_le_subst_r(
    Nat.add(a, b),
    Nat.add(a, Nat.sub(c, a)),
    c,
    mme_add_sub_cancel_l(a, c, ha),
    L.nat_add_le_mono(a, a, b, Nat.sub(c, a), L.nat_le_refl(a), hb)
  )

# `a <= b` implies `a > b` is False.
def mme_le_gt_false(+a: Nat, +b: Nat, h: {Nat.is_le(a, b) == True{} : Bool}) -> {Nat.is_gt(a, b) == False{} : Bool}:
  match a b:
    case 0n 0n:
      {==}
    case 0n 1n+_:
      {==}
    case 1n+_ 0n:
      L.bool_absurd({True{} == False{} : Bool}, h)
    case 1n+ap 1n+bp:
      mme_le_gt_false(ap, bp, h)

# `a <= b` and `a > b` never hold together.
def mme_le_gt_excl(+a: Nat, +b: Nat) -> {Bool.and(Nat.is_le(a, b), Nat.is_gt(a, b)) == False{} : Bool}:
  match a b:
    case 0n 0n:
      {==}
    case 0n 1n+_:
      {==}
    case 1n+_ 0n:
      {==}
    case 1n+ap 1n+bp:
      mme_le_gt_excl(ap, bp)

# `a < b` and `b <= a` never hold together.
def mme_lt_le_excl(+a: Nat, +b: Nat) -> {Bool.and(Nat.is_lt(a, b), Nat.is_le(b, a)) == False{} : Bool}:
  match a b:
    case 0n 0n:
      {==}
    case 0n 1n+_:
      {==}
    case 1n+_ 0n:
      {==}
    case 1n+ap 1n+bp:
      mme_lt_le_excl(ap, bp)

# `a <= b` and `b < a` never hold together.
def mme_le_lt_excl(+a: Nat, +b: Nat) -> {Bool.and(Nat.is_le(a, b), Nat.is_lt(b, a)) == False{} : Bool}:
  match a b:
    case 0n 0n:
      {==}
    case 0n 1n+_:
      {==}
    case 1n+_ 0n:
      {==}
    case 1n+ap 1n+bp:
      mme_le_lt_excl(ap, bp)

# `a == b` and `a != b` never hold together.
def mme_eq_ne_excl(+a: Nat, +b: Nat) -> {Bool.and(Nat.is_eq(a, b), Nat.is_ne(a, b)) == False{} : Bool}:
  match a b:
    case 0n 0n:
      {==}
    case 0n 1n+_:
      {==}
    case 1n+_ 0n:
      {==}
    case 1n+ap 1n+bp:
      mme_eq_ne_excl(ap, bp)

# A conjunction whose right side excludes `w` excludes `w`.
def mme_and_l(+a: Bool, -b: Bool, -w: Bool, h: {Bool.and(b, w) == False{} : Bool}) -> {Bool.and(Bool.and(a, b), w) == False{} : Bool}:
  match a:
    case False{}:
      {==}
    case True{}:
      h

# A conjunction whose left side excludes `w` excludes `w`.
def mme_and_r(+a: Bool, +b: Bool, -w: Bool, h: {Bool.and(a, w) == False{} : Bool}) -> {Bool.and(Bool.and(a, b), w) == False{} : Bool}:
  match a:
    case False{}:
      {==}
    case True{}:
      match b:
        case False{}:
          {==}
        case True{}:
          h

# `Bool.and(x, False{}) == False{}`.
def mme_and_false_r(x: Bool) -> {Bool.and(x, False{}) == False{} : Bool}:
  match x:
    case True{}: {==}
    case False{}: {==}

# `Bool.or(a, b) == Bool.or(b, a)`.
def mme_or_comm(+a: Bool, +b: Bool) -> {Bool.or(a, b) == Bool.or(b, a) : Bool}:
  match a b:
    case True{} True{}: {==}
    case True{} False{}: {==}
    case False{} True{}: {==}
    case False{} False{}: {==}

# `Bool.or(x, True{}) == True{}`.
def mme_or_true_r(x: Bool) -> {Bool.or(x, True{}) == True{} : Bool}:
  match x:
    case True{}: {==}
    case False{}: {==}

# `a <= b` and `b <= a` and `1 + lp <= a - b` is impossible.
def mme_le_sub_pos(+a: Nat, +b: Nat, +lp: Nat, hab: {Nat.is_le(a, b) == True{} : Bool}, hba: {Nat.is_le(b, a) == True{} : Bool}, hlen: {Nat.is_le(1n+lp, Nat.sub(a, b)) == True{} : Bool}) -> {False{} == True{} : Bool}:
  +eq = L.nat_le_antisym(a, b, hab, hba)
  %L.nat_sub_self(b) : {Nat.is_le(1n+lp, _) == True{} : Bool}
  %eq : {Nat.is_le(1n+lp, Nat.sub(_, b)) == True{} : Bool}
  hlen

# `a <= a + b`.
def mme_le_add_r(+a: Nat, +b: Nat) -> {Nat.is_le(a, Nat.add(a, b)) == True{} : Bool}:
  L.nat_le_subst_r(a, Nat.add(Nat.add(a, b), 0n), Nat.add(a, b), L.nat_add_zero_r(Nat.add(a, b)), L.nat_le_add_add(a, b, 0n))

# `a < a + (1 + d)`.
def mme_lt_add_pos(+a: Nat, +d: Nat) -> {Nat.is_lt(a, Nat.add(a, 1n+d)) == True{} : Bool}:
  match a:
    case 0n:
      {==}
    case 1n+ap:
      mme_lt_add_pos(ap, d)

def mme_align_down_eq(+a: Nat, +bp: Nat, +qa: Nat, eqa: {qa == Nat.div(a, 1n+bp) : Nat}) -> {Nat.is_le(Nat.mul(qa, 1n+bp), a) == True{} : Bool}:
  %Equal.sym(Nat, qa, Nat.div(a, 1n+bp), eqa) : {Nat.is_le(Nat.mul(_, 1n+bp), a) == True{} : Bool}
  L.nat_align_down_le(a, bp)

def mme_div_upper_eq(+b: Nat, +bp: Nat, +qb: Nat, eqb: {qb == Nat.div(b, 1n+bp) : Nat}) -> {Nat.is_lt(b, Nat.mul(1n+qb, 1n+bp)) == True{} : Bool}:
  +hsum = L.nat_add_lt_le_mono(Nat.mod(b, 1n+bp), 1n+bp, Nat.mul(Nat.div(b, 1n+bp), 1n+bp), Nat.mul(Nat.div(b, 1n+bp), 1n+bp), L.nat_mod_lt(b, bp), L.nat_le_refl(Nat.mul(Nat.div(b, 1n+bp), 1n+bp)))
  +hb_lt0 = L.nat_lt_subst_l(Nat.add(Nat.mod(b, 1n+bp), Nat.mul(Nat.div(b, 1n+bp), 1n+bp)), b, Nat.mul(1n+Nat.div(b, 1n+bp), 1n+bp), L.nat_div_mod(b, bp), hsum)
  %Equal.sym(Nat, qb, Nat.div(b, 1n+bp), eqb) : {Nat.is_lt(b, Nat.mul(1n+_, 1n+bp)) == True{} : Bool}
  hb_lt0

def mme_lt_imp_succ_le(+x: Nat, +y: Nat, h: {Nat.is_lt(x, y) == True{} : Bool}) -> {Nat.is_le(1n+x, y) == True{} : Bool}:
  match x y:
    case 0n 0n:
      L.bool_absurd({False{} == True{} : Bool}, h)
    case 0n 1n+yp:
      L.nat_le_zero(yp)
    case 1n+_ 0n:
      L.bool_absurd({False{} == True{} : Bool}, h)
    case 1n+xp 1n+yp:
      mme_lt_imp_succ_le(xp, yp, h)

def mme_div_le_mono.dec(+a: Nat, +b: Nat, +bp: Nat, +qa: Nat, +qb: Nat, +le: Bool, ele: {Nat.is_le(qa, qb) == le : Bool}, h: {Nat.is_le(a, b) == True{} : Bool}, eqa: {qa == Nat.div(a, 1n+bp) : Nat}, eqb: {qb == Nat.div(b, 1n+bp) : Nat}) -> {Nat.is_le(qa, qb) == True{} : Bool}:
  match le:
    case True{}:
      ele
    case False{}:
      +hlt = G.g_nat_not_le_imp_lt(qa, qb, ele)
      +hge = mme_lt_imp_succ_le(qb, qa, hlt)
      +hmul = L.nat_mul_le_mono_r(1n+qb, qa, 1n+bp, hge)
      +hqa_le = mme_align_down_eq(a, bp, qa, eqa)
      +hb_lt = mme_div_upper_eq(b, bp, qb, eqb)
      +hb_lt_a = L.nat_lt_le_trans(b, Nat.mul(1n+qb, 1n+bp), a, hb_lt, L.nat_le_trans(Nat.mul(1n+qb, 1n+bp), Nat.mul(qa, 1n+bp), a, hmul, hqa_le))
      +hc = L.nat_lt_le_false(b, a, hb_lt_a)
      L.bool_absurd({Nat.is_le(qa, qb) == True{} : Bool}, Equal.trans(Bool, False{}, Nat.is_le(a, b), True{}, Equal.sym(Bool, Nat.is_le(a, b), False{}, hc), h))

# `a <= b` implies `a / (1+bp) <= b / (1+bp)`.
def mme_div_le_mono(+a: Nat, +b: Nat, +bp: Nat, h: {Nat.is_le(a, b) == True{} : Bool}) -> {Nat.is_le(Nat.div(a, 1n+bp), Nat.div(b, 1n+bp)) == True{} : Bool}:
  +qa = Nat.div(a, 1n+bp)
  +qb = Nat.div(b, 1n+bp)
  mme_div_le_mono.dec(a, b, bp, qa, qb, Nat.is_le(qa, qb), {==}, h, {==}, {==})

# `c <= (c * (1+ep) + extra) / (1+ep)`.
def mme_le_div_mul_add(+c: Nat, +ep: Nat, +extra: Nat) -> {Nat.is_le(c, Nat.div(Nat.add(Nat.mul(c, 1n+ep), extra), 1n+ep)) == True{} : Bool}:
  +h_le = mme_div_le_mono(Nat.mul(c, 1n+ep), Nat.add(Nat.mul(c, 1n+ep), extra), ep, mme_le_add_r(Nat.mul(c, 1n+ep), extra))
  +ediv = L.nat_div_mul(c, ep)
  %ediv : {Nat.is_le(_, Nat.div(Nat.add(Nat.mul(c, 1n+ep), extra), 1n+ep)) == True{} : Bool}
  h_le

def mme_cong_add_r4(-y: Nat, -z: Nat, e: {y == z : Nat}) -> {Nat.add(4n, y) == Nat.add(4n, z) : Nat}:
  %Equal.sym(Nat, y, z, e) : {Nat.add(4n, _) == Nat.add(4n, z) : Nat}
  {==}

def mme_cong_div4(-x: Nat, -y: Nat, e: {x == y : Nat}) -> {Nat.div(x, 4n) == Nat.div(y, 4n) : Nat}:
  %Equal.sym(Nat, x, y, e) : {Nat.div(_, 4n) == Nat.div(y, 4n) : Nat}
  {==}

# `base <= ((base + 3) / 4) * 4`.
def mme_ceil4_ge(+base: Nat) -> {Nat.is_le(base, Nat.mul(Nat.div(Nat.add(base, 3n), 4n), 4n)) == True{} : Bool}:
  match base:
    case 0n: {==}
    case 1n: {==}
    case 2n: {==}
    case 3n: {==}
    case 1n+1n+1n+1n+bp:
      +ih = mme_ceil4_ge(bp)
      +hadd = L.nat_add_le_mono(4n, 4n, bp, Nat.mul(Nat.div(Nat.add(bp, 3n), 4n), 4n), L.nat_le_refl(4n), ih)
      +ediv = L.nat_div_split(1n+Nat.div(Nat.add(bp, 3n), 4n), Nat.mod(Nat.add(bp, 3n), 4n), 3n, L.nat_mod_lt(Nat.add(bp, 3n), 3n))
      +esum = Equal.trans(
        Nat,
        Nat.add(Nat.mul(1n+Nat.div(Nat.add(bp, 3n), 4n), 4n), Nat.mod(Nat.add(bp, 3n), 4n)),
        Nat.add(4n, Nat.add(Nat.mul(Nat.div(Nat.add(bp, 3n), 4n), 4n), Nat.mod(Nat.add(bp, 3n), 4n))),
        Nat.add(4n, Nat.add(bp, 3n)),
        L.nat_add_assoc(4n, Nat.mul(Nat.div(Nat.add(bp, 3n), 4n), 4n), Nat.mod(Nat.add(bp, 3n), 4n)),
        mme_cong_add_r4(Nat.add(Nat.mul(Nat.div(Nat.add(bp, 3n), 4n), 4n), Nat.mod(Nat.add(bp, 3n), 4n)), Nat.add(bp, 3n), L.nat_div_mod_r(Nat.add(bp, 3n), 3n))
      )
      +ed4 = Equal.trans(
        Nat,
        Nat.div(Nat.add(4n, Nat.add(bp, 3n)), 4n),
        Nat.div(Nat.add(Nat.mul(1n+Nat.div(Nat.add(bp, 3n), 4n), 4n), Nat.mod(Nat.add(bp, 3n), 4n)), 4n),
        1n+Nat.div(Nat.add(bp, 3n), 4n),
        mme_cong_div4(Nat.add(4n, Nat.add(bp, 3n)), Nat.add(Nat.mul(1n+Nat.div(Nat.add(bp, 3n), 4n), 4n), Nat.mod(Nat.add(bp, 3n), 4n)), Equal.sym(Nat, Nat.add(Nat.mul(1n+Nat.div(Nat.add(bp, 3n), 4n), 4n), Nat.mod(Nat.add(bp, 3n), 4n)), Nat.add(4n, Nat.add(bp, 3n)), esum)),
        ediv
      )
      %Equal.sym(Nat, Nat.div(Nat.add(4n, Nat.add(bp, 3n)), 4n), 1n+Nat.div(Nat.add(bp, 3n), 4n), ed4) : {Nat.is_le(Nat.add(4n, bp), Nat.mul(_, 4n)) == True{} : Bool}
      hadd

# ============================================================================
# 2. Starting the firmware
# ============================================================================

type MmeStart is Data:
  MmeRun{}
  MmeBadImage{}

# Whether the MME Engine ARC firmware is staged for a process given `--mme-firmware <image>`.
# Unlike NIC firmware, MME compute ARCs do not participate in the collective-communication
# startup handshake, so only image container validation gates startup.
def mme_start(+image_ok: Bool) -> MmeStart:
  match image_ok:
    case True{}:
      MmeRun{}
    case False{}:
      MmeBadImage{}

def mme_started(s: MmeStart) -> Bool:
  match s:
    case MmeRun{}:
      True{}
    case MmeBadImage{}:
      False{}

# promise: MME firmware starts if and only if the supplied image passes validation
# catches: mme_start returning MmeRun{} when image_ok is False{} or MmeBadImage{} when True{}
law mme_start_iff_image_ok:
  for image_ok: Bool
  {mme_started(mme_start(image_ok)) == image_ok : Bool}

def mme_start_iff_image_ok(image_ok):
  match image_ok:
    case True{}:
      {==}
    case False{}:
      {==}

# ============================================================================
# 3. MME Engine ARC session lifecycle
# ============================================================================

type MmeCore is Data:
  MmeOff{}
  MmePassthrough{}
  MmeActive{}
  MmeStopped{}
  MmeFailed{}
  MmeLost{}

type MmeEvent is Data:
  MmeEvVerified{}
  MmeEvActive{}
  MmeEvPassthrough{}
  MmeEvStop{}
  MmeEvTrouble{}
  MmeEvSilent{}

type MmeAsk is Data:
  MmeAskConfigure{}
  MmeAskRestore{}

# One MME Engine ARC's host session. Starts `MmeOff` until DCCM verification succeeds
# (`MmePassthrough`), toggles between `MmePassthrough` and `MmeActive` on acknowledged mode
# writes, closes admission permanently via `MmeEvStop` only from `MmePassthrough` (entering
# terminal quiet `MmeStopped`), and transitions permanently to `MmeFailed` (refused/faulted) or
# `MmeLost` (timed out waiting for `ack_seq`, core may still be reading device memory).
def mme_core_step(s: MmeCore, e: MmeEvent) -> MmeCore:
  match s e:
    case MmeOff{} MmeEvVerified{}:
      MmePassthrough{}
    case MmeOff{} _:
      MmeOff{}
    case MmePassthrough{} MmeEvActive{}:
      MmeActive{}
    case MmePassthrough{} MmeEvPassthrough{}:
      MmePassthrough{}
    case MmePassthrough{} MmeEvStop{}:
      MmeStopped{}
    case MmePassthrough{} MmeEvTrouble{}:
      MmeFailed{}
    case MmePassthrough{} MmeEvSilent{}:
      MmeLost{}
    case MmePassthrough{} MmeEvVerified{}:
      MmePassthrough{}
    case MmeActive{} MmeEvActive{}:
      MmeActive{}
    case MmeActive{} MmeEvPassthrough{}:
      MmePassthrough{}
    case MmeActive{} MmeEvStop{}:
      MmeActive{}
    case MmeActive{} MmeEvTrouble{}:
      MmeFailed{}
    case MmeActive{} MmeEvSilent{}:
      MmeLost{}
    case MmeActive{} MmeEvVerified{}:
      MmeActive{}
    case MmeStopped{} _:
      MmeStopped{}
    case MmeFailed{} _:
      MmeFailed{}
    case MmeLost{} _:
      MmeLost{}

# Re-checking a silent core during device teardown: `quiet_confirmed` is True ONLY when the host
# observes firmware halt (`STATE_FAULT`), an acknowledged passthrough restore, or a refused config
# from prior passthrough. A late success ACK for an active indirect config is NOT quiet_confirmed.
# Only confirmed quiescence settles `MmeLost` into `MmeFailed`; every other state stays unchanged.
def mme_settle(s: MmeCore, +quiet_confirmed: Bool) -> MmeCore:
  match s:
    case MmeLost{}:
      match quiet_confirmed:
        case True{}:
          MmeFailed{}
        case False{}:
          MmeLost{}
    case MmeOff{}:
      MmeOff{}
    case MmePassthrough{}:
      MmePassthrough{}
    case MmeActive{}:
      MmeActive{}
    case MmeStopped{}:
      MmeStopped{}
    case MmeFailed{}:
      MmeFailed{}

# Whether the host may write a new configuration or passthrough restore to a core in state `s`.
def mme_admits(s: MmeCore, k: MmeAsk) -> Bool:
  match s k:
    case MmePassthrough{} MmeAskConfigure{}:
      True{}
    case MmePassthrough{} MmeAskRestore{}:
      True{}
    case MmeActive{} MmeAskConfigure{}:
      True{}
    case MmeActive{} MmeAskRestore{}:
      True{}
    case MmeOff{} _:
      False{}
    case MmeStopped{} _:
      False{}
    case MmeFailed{} _:
      False{}
    case MmeLost{} _:
      False{}

# Whether the core is guaranteed not to dereference host-managed HBM indirect table/router
# memory, so device teardown may safely free HBM allocations before `synDeviceRelease`.
def mme_quiet(s: MmeCore) -> Bool:
  match s:
    case MmeOff{}:
      True{}
    case MmePassthrough{}:
      True{}
    case MmeStopped{}:
      True{}
    case MmeFailed{}:
      True{}
    case MmeActive{}:
      False{}
    case MmeLost{}:
      False{}

# Whether observed hardware/protocol facts after a timed-out request prove the core is quiet
# (cannot be dereferencing host-managed HBM indirect table/router buffers):
# - `faulted`: firmware halted (`STATE_FAULT`)
# - `ack_matched`: observed `ACK_SEQ == cfg_seq` for the timed-out request
# - `ack_ok`: observed `ACK_STATUS == FAULT_NONE` (accepted, not refused)
# - `pending_active`: the timed-out request was an indirect activation (not a passthrough restore)
# - `was_active`: the core was already in `MmeActive` before the timed-out request
def mme_quiet_evidence(+faulted: Bool, +ack_matched: Bool, +ack_ok: Bool, +pending_active: Bool, +was_active: Bool) -> Bool:
  Bool.or(
    faulted,
    Bool.and(
      ack_matched,
      Bool.or(
        Bool.and(Bool.not(pending_active), ack_ok),
        Bool.and(Bool.not(ack_ok), Bool.not(was_active))
      )
    )
  )

# promise: an unverified MME core admits no host configuration or restore commands
# catches: mme_admits allowing MmeOff{} to accept MmeAskConfigure{} or MmeAskRestore{}
law mme_unverified_refuses_all:
  for k: MmeAsk
  {mme_admits(MmeOff{}, k) == False{} : Bool}

def mme_unverified_refuses_all(k):
  match k:
    case MmeAskConfigure{}: {==}
    case MmeAskRestore{}: {==}

# promise: verifying an unverified core enters MmePassthrough
# catches: mme_core_step transitioning MmeOff{} + MmeEvVerified{} to MmeActive{} or leaving it MmeOff{}
law mme_verified_enters_passthrough:
  {mme_core_step(MmeOff{}, MmeEvVerified{}) == MmePassthrough{} : MmeCore}

def mme_verified_enters_passthrough():
  {==}

# promise: a core in MmePassthrough admits both configuration and restore commands and is quiet
# catches: mme_admits denying MmeAskRestore{} or MmeAskConfigure{} in MmePassthrough{}, or mme_quiet returning False{}
law mme_passthrough_admits_all_and_quiet:
  for k: MmeAsk
  {Bool.and(mme_admits(MmePassthrough{}, k), mme_quiet(MmePassthrough{})) == True{} : Bool}

def mme_passthrough_admits_all_and_quiet(k):
  match k:
    case MmeAskConfigure{}: {==}
    case MmeAskRestore{}: {==}

# promise: an acknowledged passthrough restore from MmePassthrough keeps the core in MmePassthrough
# catches: mme_core_step transitioning MmePassthrough{} + MmeEvPassthrough{} to MmeFailed{} or MmeOff{}
law mme_passthrough_ack_stays_passthrough:
  {mme_core_step(MmePassthrough{}, MmeEvPassthrough{}) == MmePassthrough{} : MmeCore}

def mme_passthrough_ack_stays_passthrough():
  {==}

# promise: MmeFailed is absorbing under every mme_core_step event
# catches: mme_core_step transitioning MmeFailed{} to MmeOff{} or MmePassthrough{}
law mme_failed_stays_failed:
  for e: MmeEvent
  {mme_core_step(MmeFailed{}, e) == MmeFailed{} : MmeCore}

def mme_failed_stays_failed(e):
  match e:
    case MmeEvVerified{}: {==}
    case MmeEvActive{}: {==}
    case MmeEvPassthrough{}: {==}
    case MmeEvStop{}: {==}
    case MmeEvTrouble{}: {==}
    case MmeEvSilent{}: {==}

# promise: MmeStopped is absorbing under every mme_core_step event
# catches: mme_core_step transitioning MmeStopped{} back to MmeOff{} or MmePassthrough{}
law mme_stopped_stays_stopped:
  for e: MmeEvent
  {mme_core_step(MmeStopped{}, e) == MmeStopped{} : MmeCore}

def mme_stopped_stays_stopped(e):
  match e:
    case MmeEvVerified{}: {==}
    case MmeEvActive{}: {==}
    case MmeEvPassthrough{}: {==}
    case MmeEvStop{}: {==}
    case MmeEvTrouble{}: {==}
    case MmeEvSilent{}: {==}

# promise: MmeLost is absorbing under every mme_core_step event
# catches: mme_core_step transitioning MmeLost{} to MmeOff{} or MmePassthrough{}
law mme_lost_stays_lost:
  for e: MmeEvent
  {mme_core_step(MmeLost{}, e) == MmeLost{} : MmeCore}

def mme_lost_stays_lost(e):
  match e:
    case MmeEvVerified{}: {==}
    case MmeEvActive{}: {==}
    case MmeEvPassthrough{}: {==}
    case MmeEvStop{}: {==}
    case MmeEvTrouble{}: {==}
    case MmeEvSilent{}: {==}

# promise: mme_settle never leaves MmeFailed regardless of quiet_confirmed
# catches: mme_settle reopening MmeFailed{} to MmePassthrough{} or MmeOff{}
law mme_settle_failed_stays_failed:
  for +quiet_confirmed: Bool
  {mme_settle(MmeFailed{}, quiet_confirmed) == MmeFailed{} : MmeCore}

def mme_settle_failed_stays_failed(quiet_confirmed):
  match quiet_confirmed:
    case True{}: {==}
    case False{}: {==}

# promise: mme_settle never leaves MmeStopped regardless of quiet_confirmed
# catches: mme_settle reopening MmeStopped{} to MmePassthrough{} or MmeOff{}
law mme_settle_stopped_stays_stopped:
  for +quiet_confirmed: Bool
  {mme_settle(MmeStopped{}, quiet_confirmed) == MmeStopped{} : MmeCore}

def mme_settle_stopped_stays_stopped(quiet_confirmed):
  match quiet_confirmed:
    case True{}: {==}
    case False{}: {==}

# promise: mme_settle never changes MmeActive regardless of quiet_confirmed
# catches: mme_settle silently marking an active core quiet during stop()
law mme_settle_active_stays_active:
  for +quiet_confirmed: Bool
  {mme_settle(MmeActive{}, quiet_confirmed) == MmeActive{} : MmeCore}

def mme_settle_active_stays_active(quiet_confirmed):
  match quiet_confirmed:
    case True{}: {==}
    case False{}: {==}

# promise: MmeFailed refuses every host command and is quiet for HBM teardown
# catches: mme_admits admitting commands on MmeFailed{} or mme_quiet returning False{} for MmeFailed{}
law mme_failed_refuses_and_quiet:
  for k: MmeAsk
  {Bool.or(mme_admits(MmeFailed{}, k), Bool.not(mme_quiet(MmeFailed{}))) == False{} : Bool}

def mme_failed_refuses_and_quiet(k):
  match k:
    case MmeAskConfigure{}: {==}
    case MmeAskRestore{}: {==}

# promise: MmeStopped refuses every host command and is quiet for HBM teardown
# catches: mme_admits admitting commands on MmeStopped{} or mme_quiet returning False{} for MmeStopped{}
law mme_stopped_refuses_and_quiet:
  for k: MmeAsk
  {Bool.or(mme_admits(MmeStopped{}, k), Bool.not(mme_quiet(MmeStopped{}))) == False{} : Bool}

def mme_stopped_refuses_and_quiet(k):
  match k:
    case MmeAskConfigure{}: {==}
    case MmeAskRestore{}: {==}

# promise: MmeLost refuses every host command and is never quiet for HBM teardown
# catches: mme_admits admitting commands on MmeLost{} or mme_quiet returning True{} for MmeLost{}
law mme_lost_refuses_and_unquiet:
  for k: MmeAsk
  {Bool.or(mme_admits(MmeLost{}, k), mme_quiet(MmeLost{})) == False{} : Bool}

def mme_lost_refuses_and_unquiet(k):
  match k:
    case MmeAskConfigure{}: {==}
    case MmeAskRestore{}: {==}

# promise: trouble on a core in passthrough enters terminal MmeFailed
# catches: mme_core_step routing trouble from MmePassthrough{} to MmeOff{}, MmeStopped{}, or staying admitted
law mme_trouble_from_passthrough_enters_failed:
  {mme_core_step(MmePassthrough{}, MmeEvTrouble{}) == MmeFailed{} : MmeCore}

def mme_trouble_from_passthrough_enters_failed():
  {==}

# promise: trouble on an active core enters terminal MmeFailed
# catches: mme_core_step routing trouble from MmeActive{} to MmeOff{}, MmeStopped{}, or staying admitted
law mme_trouble_from_active_enters_failed:
  {mme_core_step(MmeActive{}, MmeEvTrouble{}) == MmeFailed{} : MmeCore}

def mme_trouble_from_active_enters_failed():
  {==}

# promise: a timeout (MmeEvSilent) on any admitted core both revokes admission and marks it unquiet
# catches: mme_core_step leaving a timed-out core in MmeActive or mme_quiet returning True{} for MmeLost
law mme_silent_disables_and_unquiets:
  for +s: MmeCore
  for +k: MmeAsk
  {Bool.and(mme_admits(s, k), Bool.or(mme_admits(mme_core_step(s, MmeEvSilent{}), k), mme_quiet(mme_core_step(s, MmeEvSilent{})))) == False{} : Bool}

def mme_silent_disables_and_unquiets(s, k):
  match s k:
    case MmeOff{} MmeAskConfigure{}: {==}
    case MmeOff{} MmeAskRestore{}: {==}
    case MmePassthrough{} MmeAskConfigure{}: {==}
    case MmePassthrough{} MmeAskRestore{}: {==}
    case MmeActive{} MmeAskConfigure{}: {==}
    case MmeActive{} MmeAskRestore{}: {==}
    case MmeStopped{} MmeAskConfigure{}: {==}
    case MmeStopped{} MmeAskRestore{}: {==}
    case MmeFailed{} MmeAskConfigure{}: {==}
    case MmeFailed{} MmeAskRestore{}: {==}
    case MmeLost{} MmeAskConfigure{}: {==}
    case MmeLost{} MmeAskRestore{}: {==}

# promise: an acknowledged activation from MmePassthrough enters MmeActive
# catches: mme_core_step routing MmePassthrough{} + MmeEvActive{} to MmeLost{} or MmePassthrough{}
law mme_activate_from_passthrough_enters_active:
  {mme_core_step(MmePassthrough{}, MmeEvActive{}) == MmeActive{} : MmeCore}

def mme_activate_from_passthrough_enters_active():
  {==}

# promise: an acknowledged reconfiguration from MmeActive keeps the core in MmeActive
# catches: mme_core_step routing MmeActive{} + MmeEvActive{} to MmeLost{} or MmeFailed{}
law mme_activate_from_active_stays_active:
  {mme_core_step(MmeActive{}, MmeEvActive{}) == MmeActive{} : MmeCore}

def mme_activate_from_active_stays_active():
  {==}

# promise: an active core admits both reconfiguration and passthrough restore while remaining unquiet
# catches: mme_admits denying MmeAskConfigure{} or MmeAskRestore{} in MmeActive{}, or mme_quiet returning True{}
law mme_active_admits_all_and_unquiet:
  for k: MmeAsk
  {Bool.and(mme_admits(MmeActive{}, k), Bool.not(mme_quiet(MmeActive{}))) == True{} : Bool}

def mme_active_admits_all_and_unquiet(k):
  match k:
    case MmeAskConfigure{}: {==}
    case MmeAskRestore{}: {==}

# promise: an active core admits restore, becomes quiet on passthrough ACK, and remains usable for subsequent configuration
# catches: mme_core_step transitioning MmeActive{} to MmeFailed{} on MmeEvPassthrough{} or refusing restore
law mme_active_restore_admitted_quiet_and_reusable:
  {Bool.and(mme_admits(MmeActive{}, MmeAskRestore{}), Bool.and(mme_quiet(mme_core_step(MmeActive{}, MmeEvPassthrough{})), mme_admits(mme_core_step(MmeActive{}, MmeEvPassthrough{}), MmeAskConfigure{}))) == True{} : Bool}

def mme_active_restore_admitted_quiet_and_reusable():
  {==}

# promise: stopping a core in passthrough enters terminal quiet MmeStopped
# catches: mme_core_step transitioning MmePassthrough{} on stop to MmeOff{} or leaving it admitted
law mme_stop_from_passthrough_enters_stopped:
  {mme_core_step(MmePassthrough{}, MmeEvStop{}) == MmeStopped{} : MmeCore}

def mme_stop_from_passthrough_enters_stopped():
  {==}

# promise: stopping an active core without restoring passthrough first stays unquiet even after settlement
# catches: mme_core_step or mme_settle marking MmeActive{} quiet when stop runs without passthrough restore
law mme_stop_from_active_stays_unquiet:
  for +quiet_confirmed: Bool
  {mme_quiet(mme_settle(mme_core_step(MmeActive{}, MmeEvStop{}), quiet_confirmed)) == False{} : Bool}

def mme_stop_from_active_stays_unquiet(quiet_confirmed):
  match quiet_confirmed:
    case True{}: {==}
    case False{}: {==}

# promise: settling a silent core with confirmed quiescence enters terminal MmeFailed
# catches: mme_settle transitioning MmeLost{} to MmeOff{} or MmePassthrough{} when quiet_confirmed is True{}
law mme_settle_lost_confirmed_enters_failed:
  {mme_settle(MmeLost{}, True{}) == MmeFailed{} : MmeCore}

def mme_settle_lost_confirmed_enters_failed():
  {==}

# promise: settling a silent core without confirmed quiescence keeps it in MmeLost
# catches: mme_settle clearing MmeLost{} when quiet_confirmed is False{}
law mme_settle_lost_unconfirmed_stays_lost:
  {mme_settle(MmeLost{}, False{}) == MmeLost{} : MmeCore}

def mme_settle_lost_unconfirmed_stays_lost():
  {==}

# promise: observed firmware halt (STATE_FAULT) always suffices as quiet evidence
# catches: mme_quiet_evidence ignoring faulted or gating faulted behind ack_matched
law mme_quiet_evidence_fault_suffices:
  for +am: Bool
  for +ao: Bool
  for +pa: Bool
  for +wa: Bool
  {mme_quiet_evidence(True{}, am, ao, pa, wa) == True{} : Bool}

def mme_quiet_evidence_fault_suffices(am, ao, pa, wa):
  {==}

# promise: without firmware halt or a matching ACK sequence, quiet evidence is always False
# catches: mme_quiet_evidence returning True{} when faulted is False{} and ack_matched is False{}
law mme_quiet_evidence_no_fault_needs_ack:
  for +ao: Bool
  for +pa: Bool
  for +wa: Bool
  {mme_quiet_evidence(False{}, False{}, ao, pa, wa) == False{} : Bool}

def mme_quiet_evidence_no_fault_needs_ack(ao, pa, wa):
  {==}

# promise: a late successful ACK for an indirect activation never counts as quiet evidence
# catches: mme_quiet_evidence treating any matching ACK with FAULT_NONE as quiet even when pending_active is True{}
law mme_quiet_evidence_late_active_ack_never_quiet:
  for +wa: Bool
  {mme_quiet_evidence(False{}, True{}, True{}, True{}, wa) == False{} : Bool}

def mme_quiet_evidence_late_active_ack_never_quiet(wa):
  match wa:
    case True{}: {==}
    case False{}: {==}

# promise: a refused request (restore or reconfig) from an already-active core never counts as quiet evidence
# catches: mme_quiet_evidence dropping the ack_ok guard for restore or ignoring was_active on refusal
law mme_quiet_evidence_refused_from_active_never_quiet:
  for +pa: Bool
  {mme_quiet_evidence(False{}, True{}, False{}, pa, True{}) == False{} : Bool}

def mme_quiet_evidence_refused_from_active_never_quiet(pa):
  match pa:
    case True{}: {==}
    case False{}: {==}

# promise: a late successful ACK for a passthrough restore proves quiescence
# catches: mme_quiet_evidence rejecting a valid late passthrough restore ACK
law mme_quiet_evidence_passthrough_ack_is_quiet:
  for +wa: Bool
  {mme_quiet_evidence(False{}, True{}, True{}, False{}, wa) == True{} : Bool}

def mme_quiet_evidence_passthrough_ack_is_quiet(wa):
  match wa:
    case True{}: {==}
    case False{}: {==}

# promise: a late refusal when the core was previously in passthrough proves quiescence
# catches: mme_quiet_evidence rejecting a refused configuration when was_active is False{}
law mme_quiet_evidence_refused_from_passthrough_is_quiet:
  for +pa: Bool
  {mme_quiet_evidence(False{}, True{}, False{}, pa, False{}) == True{} : Bool}

def mme_quiet_evidence_refused_from_passthrough_is_quiet(pa):
  match pa:
    case True{}: {==}
    case False{}: {==}

# ============================================================================
# 4. 256 MiB HBM2 window, alignment, non-overlap, activation range & SOB bounds
# ============================================================================

# Overflow-free check that `count` entries of `elem_bytes` starting at byte offset `off` inside a
# window of `win_size` bytes are non-empty, bounded by `max_count`, aligned to `align`, and fit
# completely within `[0, win_size]`. Uses quotient comparison `count <= (win_size - off) / elem_bytes`
# so emitted Rust contains zero checked-growth arithmetic.
def mme_region_in_window(+off: Nat, +count: Nat, +elem_bytes: Nat, +align: Nat, +max_count: Nat, +win_size: Nat) -> Bool:
  Bool.and(
    Bool.and(
      Bool.and(Nat.is_gt(count, 0n), Nat.is_le(count, max_count)),
      Bool.and(Nat.is_gt(elem_bytes, 0n), Nat.is_gt(align, 0n))
    ),
    Bool.and(
      Bool.and(Nat.is_eq(Nat.mod(off, align), 0n), Nat.is_le(off, win_size)),
      Nat.is_le(count, Nat.div(Nat.sub(win_size, off), elem_bytes))
    )
  )

# Overflow-free check that two byte intervals `[a_off, a_off + a_len)` and `[b_off, b_off + b_len)`
# inside the same window do not overlap.
def mme_no_overlap(+a_off: Nat, +a_len: Nat, +b_off: Nat, +b_len: Nat) -> Bool:
  Bool.or(
    Bool.and(Nat.is_le(a_off, b_off), Nat.is_le(a_len, Nat.sub(b_off, a_off))),
    Bool.and(Nat.is_le(b_off, a_off), Nat.is_le(b_len, Nat.sub(a_off, b_off)))
  )

# Check that an activation sequence interception range `[wd_start, wd_end)` is valid
# (`wd_end == 0` means unbounded; otherwise `wd_start < wd_end`).
def mme_wd_window_ok(+wd_start: Nat, +wd_end: Nat) -> Bool:
  Bool.or(Nat.is_eq(wd_end, 0n), Nat.is_lt(wd_start, wd_end))

# Check that a Sync Manager SOB LBU address is 4-byte aligned and falls inside `[base, base + span)`.
def mme_sob_in_range(+addr: Nat, +base: Nat, +span: Nat) -> Bool:
  Bool.and(
    Nat.is_eq(Nat.mod(addr, 4n), 0n),
    Bool.and(Nat.is_le(base, addr), Nat.is_lt(Nat.sub(addr, base), span))
  )

def mme_region_end.core(+off: Nat, +count: Nat, +ep: Nat, +ws: Nat, +b1: Bool, +b2: Bool, e1: {Nat.is_le(off, ws) == b1 : Bool}, e2: {Nat.is_le(count, Nat.div(Nat.sub(ws, off), 1n+ep)) == b2 : Bool}) -> {Bool.and(Bool.and(b1, b2), Nat.is_gt(Nat.add(off, Nat.mul(count, 1n+ep)), ws)) == False{} : Bool}:
  match b1 b2:
    case False{} _:
      {==}
    case True{} False{}:
      {==}
    case True{} True{}:
      +hmul = mme_mul_le_of_le_div(count, Nat.sub(ws, off), ep, e2)
      +hend = mme_add_le_of_sub(off, Nat.mul(count, 1n+ep), ws, e1, hmul)
      %Equal.sym(Bool, Nat.is_gt(Nat.add(off, Nat.mul(count, 1n+ep)), ws), False{}, mme_le_gt_false(Nat.add(off, Nat.mul(count, 1n+ep)), ws, hend)) : {Bool.and(True{}, _) == False{} : Bool}
      {==}

def mme_region_end.mid(+off: Nat, +count: Nat, +ep: Nat, +al: Nat, +ws: Nat, +bmod: Bool) -> {Bool.and(Bool.and(Bool.and(bmod, Nat.is_le(off, ws)), Nat.is_le(count, Nat.div(Nat.sub(ws, off), 1n+ep))), Nat.is_gt(Nat.add(off, Nat.mul(count, 1n+ep)), ws)) == False{} : Bool}:
  match bmod:
    case False{}:
      {==}
    case True{}:
      mme_region_end.core(off, count, ep, ws, Nat.is_le(off, ws), Nat.is_le(count, Nat.div(Nat.sub(ws, off), 1n+ep)), {==}, {==})

# promise: any region accepted by mme_region_in_window ends at or before win_size
# catches: dropping the quotient bound count <= (win_size - off) / elem_bytes
law mme_region_end_within_window:
  for +off: Nat
  for +count: Nat
  for +ep: Nat
  for +al: Nat
  for +mc: Nat
  for +ws: Nat
  {Bool.and(mme_region_in_window(off, count, 1n+ep, al, mc, ws), Nat.is_gt(Nat.add(off, Nat.mul(count, 1n+ep)), ws)) == False{} : Bool}

def mme_region_end_within_window(off, count, ep, al, mc, ws):
  mme_and_l(
    Bool.and(Bool.and(Nat.is_gt(count, 0n), Nat.is_le(count, mc)), Bool.and(Nat.is_gt(1n+ep, 0n), Nat.is_gt(al, 0n))),
    Bool.and(Bool.and(Nat.is_eq(Nat.mod(off, al), 0n), Nat.is_le(off, ws)), Nat.is_le(count, Nat.div(Nat.sub(ws, off), 1n+ep))),
    Nat.is_gt(Nat.add(off, Nat.mul(count, 1n+ep)), ws),
    mme_region_end.mid(off, count, ep, al, ws, Nat.is_eq(Nat.mod(off, al), 0n))
  )

# promise: mme_region_in_window always rejects a zero entry count
# catches: removing the Nat.is_gt(count, 0n) guard
law mme_region_rejects_zero_count:
  for +off: Nat
  for +eb: Nat
  for +al: Nat
  for +mc: Nat
  for +ws: Nat
  {mme_region_in_window(off, 0n, eb, al, mc, ws) == False{} : Bool}

def mme_region_rejects_zero_count(off, eb, al, mc, ws):
  {==}

# promise: mme_region_in_window never accepts a count exceeding max_count
# catches: removing the Nat.is_le(count, max_count) cap
law mme_region_rejects_over_max:
  for +off: Nat
  for +count: Nat
  for +eb: Nat
  for +al: Nat
  for +mc: Nat
  for +ws: Nat
  {Bool.and(mme_region_in_window(off, count, eb, al, mc, ws), Nat.is_gt(count, mc)) == False{} : Bool}

def mme_region_rejects_over_max(off, count, eb, al, mc, ws):
  mme_and_r(
    Bool.and(Bool.and(Nat.is_gt(count, 0n), Nat.is_le(count, mc)), Bool.and(Nat.is_gt(eb, 0n), Nat.is_gt(al, 0n))),
    Bool.and(Bool.and(Nat.is_eq(Nat.mod(off, al), 0n), Nat.is_le(off, ws)), Nat.is_le(count, Nat.div(Nat.sub(ws, off), eb))),
    Nat.is_gt(count, mc),
    mme_and_r(
      Bool.and(Nat.is_gt(count, 0n), Nat.is_le(count, mc)),
      Bool.and(Nat.is_gt(eb, 0n), Nat.is_gt(al, 0n)),
      Nat.is_gt(count, mc),
      mme_and_l(Nat.is_gt(count, 0n), Nat.is_le(count, mc), Nat.is_gt(count, mc), mme_le_gt_excl(count, mc))
    )
  )

# promise: mme_region_in_window never accepts an unaligned offset
# catches: removing the Nat.is_eq(Nat.mod(off, align), 0n) check
law mme_region_requires_alignment:
  for +off: Nat
  for +count: Nat
  for +eb: Nat
  for +ap: Nat
  for +mc: Nat
  for +ws: Nat
  {Bool.and(mme_region_in_window(off, count, eb, 1n+ap, mc, ws), Nat.is_ne(Nat.mod(off, 1n+ap), 0n)) == False{} : Bool}

def mme_region_requires_alignment(off, count, eb, ap, mc, ws):
  mme_and_l(
    Bool.and(Bool.and(Nat.is_gt(count, 0n), Nat.is_le(count, mc)), Bool.and(Nat.is_gt(eb, 0n), Nat.is_gt(1n+ap, 0n))),
    Bool.and(Bool.and(Nat.is_eq(Nat.mod(off, 1n+ap), 0n), Nat.is_le(off, ws)), Nat.is_le(count, Nat.div(Nat.sub(ws, off), eb))),
    Nat.is_ne(Nat.mod(off, 1n+ap), 0n),
    mme_and_r(
      Bool.and(Nat.is_eq(Nat.mod(off, 1n+ap), 0n), Nat.is_le(off, ws)),
      Nat.is_le(count, Nat.div(Nat.sub(ws, off), eb)),
      Nat.is_ne(Nat.mod(off, 1n+ap), 0n),
      mme_and_r(
        Nat.is_eq(Nat.mod(off, 1n+ap), 0n),
        Nat.is_le(off, ws),
        Nat.is_ne(Nat.mod(off, 1n+ap), 0n),
        mme_eq_ne_excl(Nat.mod(off, 1n+ap), 0n)
      )
    )
  )

# promise: any aligned non-empty region within max_count whose end fits inside win_size is accepted
# catches: mme_region_in_window over-restricting offset, count, or slack inside win_size
law mme_region_accepts_valid:
  for +q: Nat
  for +cp: Nat
  for +ep: Nat
  for +ap: Nat
  for +m_extra: Nat
  for +w_extra: Nat
  {mme_region_in_window(Nat.mul(q, 1n+ap), 1n+cp, 1n+ep, 1n+ap, Nat.add(1n+cp, m_extra), Nat.add(Nat.mul(q, 1n+ap), Nat.add(Nat.mul(1n+cp, 1n+ep), w_extra))) == True{} : Bool}

def mme_region_accepts_valid(q, cp, ep, ap, m_extra, w_extra):
  +off = Nat.mul(q, 1n+ap)
  +mc = Nat.add(1n+cp, m_extra)
  +rem = Nat.add(Nat.mul(1n+cp, 1n+ep), w_extra)
  +ws = Nat.add(off, rem)
  %Equal.sym(Bool, Nat.is_le(1n+cp, mc), True{}, mme_le_add_r(1n+cp, m_extra)) : {Bool.and(Bool.and(_, True{}), Bool.and(Bool.and(Nat.is_eq(Nat.mod(off, 1n+ap), 0n), Nat.is_le(off, ws)), Nat.is_le(1n+cp, Nat.div(Nat.sub(ws, off), 1n+ep)))) == True{} : Bool}
  %Equal.sym(Nat, Nat.mod(off, 1n+ap), 0n, L.nat_mod_mul(q, ap)) : {Bool.and(Bool.and(Nat.is_eq(_, 0n), Nat.is_le(off, ws)), Nat.is_le(1n+cp, Nat.div(Nat.sub(ws, off), 1n+ep))) == True{} : Bool}
  %Equal.sym(Bool, Nat.is_le(off, ws), True{}, mme_le_add_r(off, rem)) : {Bool.and(_, Nat.is_le(1n+cp, Nat.div(Nat.sub(ws, off), 1n+ep))) == True{} : Bool}
  %Equal.sym(Nat, Nat.sub(ws, off), rem, L.nat_add_sub_cancel_l(off, rem)) : {Nat.is_le(1n+cp, Nat.div(_, 1n+ep)) == True{} : Bool}
  mme_le_div_mul_add(1n+cp, ep, w_extra)

def mme_no_overlap.dec(
  +a_off: Nat, +a_lp: Nat, +b_off: Nat, +b_lp: Nat,
  +hab: Bool, +hal: Bool, +hba: Bool, +hbl: Bool, +hlt: Bool,
  eab: {Nat.is_le(a_off, b_off) == hab : Bool},
  eal: {Nat.is_le(1n+a_lp, Nat.sub(b_off, a_off)) == hal : Bool},
  eba: {Nat.is_le(b_off, a_off) == hba : Bool},
  ebl: {Nat.is_le(1n+b_lp, Nat.sub(a_off, b_off)) == hbl : Bool},
  elt: {Nat.is_lt(b_off, Nat.add(a_off, 1n+a_lp)) == hlt : Bool}
) -> {Bool.and(Bool.or(Bool.and(hab, hal), Bool.and(hba, hbl)), Bool.and(hab, hlt)) == False{} : Bool}:
  match hab hal hba hbl hlt:
    case False{} _ _ _ _: mme_and_false_r(Bool.and(hba, hbl))
    case True{} _ _ _ False{}: mme_and_false_r(Bool.or(hal, Bool.and(hba, hbl)))
    case True{} True{} _ _ True{}:
      +hend = mme_add_le_of_sub(a_off, 1n+a_lp, b_off, eab, eal)
      +hc = L.nat_lt_le_false(b_off, Nat.add(a_off, 1n+a_lp), elt)
      L.bool_absurd({True{} == False{} : Bool}, Equal.trans(Bool, False{}, Nat.is_le(Nat.add(a_off, 1n+a_lp), b_off), True{}, Equal.sym(Bool, Nat.is_le(Nat.add(a_off, 1n+a_lp), b_off), False{}, hc), hend))
    case True{} False{} False{} _ True{}: {==}
    case True{} False{} True{} False{} True{}: {==}
    case True{} False{} True{} True{} True{}:
      L.bool_absurd({True{} == False{} : Bool}, mme_le_sub_pos(a_off, b_off, b_lp, eab, eba, ebl))

# promise: non-overlapping positive regions never let the second start inside the first
# catches: dropping the length check in mme_no_overlap
law mme_no_overlap_excludes_interior:
  for +a_off: Nat
  for +a_lp: Nat
  for +b_off: Nat
  for +b_lp: Nat
  {Bool.and(mme_no_overlap(a_off, 1n+a_lp, b_off, 1n+b_lp), Bool.and(Nat.is_le(a_off, b_off), Nat.is_lt(b_off, Nat.add(a_off, 1n+a_lp)))) == False{} : Bool}

def mme_no_overlap_excludes_interior(a_off, a_lp, b_off, b_lp):
  mme_no_overlap.dec(
    a_off, a_lp, b_off, b_lp,
    Nat.is_le(a_off, b_off),
    Nat.is_le(1n+a_lp, Nat.sub(b_off, a_off)),
    Nat.is_le(b_off, a_off),
    Nat.is_le(1n+b_lp, Nat.sub(a_off, b_off)),
    Nat.is_lt(b_off, Nat.add(a_off, 1n+a_lp)),
    {==}, {==}, {==}, {==}, {==}
  )

# promise: mme_no_overlap is symmetric in its two intervals (preventing reverse-order overlaps as well)
# catches: mme_no_overlap dropping or weakening the reverse-order clause when b_off <= a_off
law mme_no_overlap_symmetric:
  for +a_off: Nat
  for +a_len: Nat
  for +b_off: Nat
  for +b_len: Nat
  {mme_no_overlap(a_off, a_len, b_off, b_len) == mme_no_overlap(b_off, b_len, a_off, a_len) : Bool}

def mme_no_overlap_symmetric(a_off, a_len, b_off, b_len):
  mme_or_comm(
    Bool.and(Nat.is_le(a_off, b_off), Nat.is_le(a_len, Nat.sub(b_off, a_off))),
    Bool.and(Nat.is_le(b_off, a_off), Nat.is_le(b_len, Nat.sub(a_off, b_off)))
  )

# promise: adjacent or separated regions (second starting at or after first ends) are accepted
# catches: mme_no_overlap returning False{} or rejecting valid separated/adjacent layouts
law mme_no_overlap_accepts_separated:
  for +a_off: Nat
  for +a_len: Nat
  for +gap: Nat
  for +b_len: Nat
  {mme_no_overlap(a_off, a_len, Nat.add(a_off, Nat.add(a_len, gap)), b_len) == True{} : Bool}

def mme_no_overlap_accepts_separated(a_off, a_len, gap, b_len):
  +shift = Nat.add(a_len, gap)
  +b_off = Nat.add(a_off, shift)
  %Equal.sym(Bool, Nat.is_le(a_off, b_off), True{}, mme_le_add_r(a_off, shift)) : {Bool.or(Bool.and(_, Nat.is_le(a_len, Nat.sub(b_off, a_off))), Bool.and(Nat.is_le(b_off, a_off), Nat.is_le(b_len, Nat.sub(a_off, b_off)))) == True{} : Bool}
  %Equal.sym(Nat, Nat.sub(b_off, a_off), shift, L.nat_add_sub_cancel_l(a_off, shift)) : {Bool.or(Nat.is_le(a_len, _), Bool.and(Nat.is_le(b_off, a_off), Nat.is_le(b_len, Nat.sub(a_off, b_off)))) == True{} : Bool}
  %Equal.sym(Bool, Nat.is_le(a_len, shift), True{}, mme_le_add_r(a_len, gap)) : {Bool.or(_, Bool.and(Nat.is_le(b_off, a_off), Nat.is_le(b_len, Nat.sub(a_off, b_off)))) == True{} : Bool}
  {==}

# promise: a bounded activation window rejects wd_end <= wd_start
# catches: changing Nat.is_lt(wd_start, wd_end) to Nat.is_le(wd_start, wd_end)
law mme_wd_window_rejects_empty_or_inverted:
  for +s: Nat
  for +e: Nat
  {Bool.and(mme_wd_window_ok(s, 1n+e), Nat.is_le(1n+e, s)) == False{} : Bool}

def mme_wd_window_rejects_empty_or_inverted(s, e):
  mme_lt_le_excl(s, 1n+e)

# promise: an unbounded activation window (wd_end == 0) is always accepted
# catches: requiring wd_start < wd_end even when wd_end == 0
law mme_wd_window_accepts_unbounded:
  for +s: Nat
  {mme_wd_window_ok(s, 0n) == True{} : Bool}

def mme_wd_window_accepts_unbounded(s):
  {==}

# promise: every non-empty bounded activation window [s, s + 1 + d) is accepted
# catches: mme_wd_window_ok accepting only the unbounded sentinel wd_end == 0
law mme_wd_window_accepts_bounded:
  for +s: Nat
  for +d: Nat
  {mme_wd_window_ok(s, Nat.add(s, 1n+d)) == True{} : Bool}

def mme_wd_window_accepts_bounded(s, d):
  +e = Nat.add(s, 1n+d)
  %Equal.sym(Bool, Nat.is_lt(s, e), True{}, mme_lt_add_pos(s, d)) : {Bool.or(Nat.is_eq(e, 0n), _) == True{} : Bool}
  mme_or_true_r(Nat.is_eq(e, 0n))

# promise: any 4-byte-aligned SOB address inside [base, base + span) is accepted for both aligned and unaligned base
# catches: mme_sob_in_range requiring base to be 4-byte aligned or rejecting interior SOB addresses
law mme_sob_accepts_interior:
  for +base: Nat
  for +q: Nat
  for +extra: Nat
  {mme_sob_in_range(Nat.mul(Nat.add(Nat.div(Nat.add(base, 3n), 4n), q), 4n), base, Nat.add(Nat.sub(Nat.mul(Nat.add(Nat.div(Nat.add(base, 3n), 4n), q), 4n), base), 1n+extra)) == True{} : Bool}

def mme_sob_accepts_interior(base, q, extra):
  +c4 = Nat.div(Nat.add(base, 3n), 4n)
  +qc = Nat.add(c4, q)
  +addr = Nat.mul(qc, 4n)
  +span = Nat.add(Nat.sub(addr, base), 1n+extra)
  +hge = L.nat_le_trans(base, Nat.mul(c4, 4n), addr, mme_ceil4_ge(base), L.nat_mul_le_mono_r(c4, qc, 4n, mme_le_add_r(c4, q)))
  %Equal.sym(Nat, Nat.mod(addr, 4n), 0n, L.nat_mod_mul(qc, 3n)) : {Bool.and(Nat.is_eq(_, 0n), Bool.and(Nat.is_le(base, addr), Nat.is_lt(Nat.sub(addr, base), span))) == True{} : Bool}
  %Equal.sym(Bool, Nat.is_le(base, addr), True{}, hge) : {Bool.and(_, Nat.is_lt(Nat.sub(addr, base), span)) == True{} : Bool}
  mme_lt_add_pos(Nat.sub(addr, base), extra)

# promise: mme_sob_in_range never accepts an address below base
# catches: removing the Nat.is_le(base, addr) lower-bound check
law mme_sob_requires_lower_bound:
  for +addr: Nat
  for +base: Nat
  for +span: Nat
  {Bool.and(mme_sob_in_range(addr, base, span), Nat.is_lt(addr, base)) == False{} : Bool}

def mme_sob_requires_lower_bound(addr, base, span):
  mme_and_l(
    Nat.is_eq(Nat.mod(addr, 4n), 0n),
    Bool.and(Nat.is_le(base, addr), Nat.is_lt(Nat.sub(addr, base), span)),
    Nat.is_lt(addr, base),
    mme_and_r(Nat.is_le(base, addr), Nat.is_lt(Nat.sub(addr, base), span), Nat.is_lt(addr, base), mme_le_lt_excl(base, addr))
  )

# promise: mme_sob_in_range never accepts an address not 4-byte aligned
# catches: removing the Nat.is_eq(Nat.mod(addr, 4n), 0n) word-alignment check
law mme_sob_requires_word_align:
  for +addr: Nat
  for +base: Nat
  for +span: Nat
  {Bool.and(mme_sob_in_range(addr, base, span), Nat.is_ne(Nat.mod(addr, 4n), 0n)) == False{} : Bool}

def mme_sob_requires_word_align(addr, base, span):
  mme_and_r(
    Nat.is_eq(Nat.mod(addr, 4n), 0n),
    Bool.and(Nat.is_le(base, addr), Nat.is_lt(Nat.sub(addr, base), span)),
    Nat.is_ne(Nat.mod(addr, 4n), 0n),
    mme_eq_ne_excl(Nat.mod(addr, 4n), 0n)
  )

def mme_sob_span.core(+addr: Nat, +base: Nat, +span: Nat, +b1: Bool, +b2: Bool, e1: {Nat.is_le(base, addr) == b1 : Bool}, e2: {Nat.is_lt(Nat.sub(addr, base), span) == b2 : Bool}) -> {Bool.and(Bool.and(b1, b2), Nat.is_le(Nat.add(base, span), addr)) == False{} : Bool}:
  match b1 b2:
    case False{} _: {==}
    case True{} False{}: {==}
    case True{} True{}:
      +hsum = L.nat_add_lt_le_mono(Nat.sub(addr, base), span, base, base, e2, L.nat_le_refl(base))
      +hcomm1 = L.nat_add_comm(Nat.sub(addr, base), base)
      +hcomm2 = L.nat_add_comm(span, base)
      +hlt1 = L.nat_lt_subst_l(Nat.add(Nat.sub(addr, base), base), Nat.add(base, Nat.sub(addr, base)), Nat.add(span, base), hcomm1, hsum)
      +hlt2 = L.nat_lt_subst_r(Nat.add(base, Nat.sub(addr, base)), Nat.add(span, base), Nat.add(base, span), hcomm2, hlt1)
      +hlt3 = L.nat_lt_subst_l(Nat.add(base, Nat.sub(addr, base)), addr, Nat.add(base, span), mme_add_sub_cancel_l(base, addr, e1), hlt2)
      %Equal.sym(Bool, Nat.is_le(Nat.add(base, span), addr), False{}, L.nat_lt_le_false(addr, Nat.add(base, span), hlt3)) : {Bool.and(True{}, _) == False{} : Bool}
      {==}

# promise: any accepted SOB LBU address lies strictly below base + span
# catches: dropping the upper bound Nat.is_lt(Nat.sub(addr, base), span)
law mme_sob_within_span:
  for +addr: Nat
  for +base: Nat
  for +span: Nat
  {Bool.and(mme_sob_in_range(addr, base, span), Nat.is_le(Nat.add(base, span), addr)) == False{} : Bool}

def mme_sob_within_span(addr, base, span):
  mme_and_l(
    Nat.is_eq(Nat.mod(addr, 4n), 0n),
    Bool.and(Nat.is_le(base, addr), Nat.is_lt(Nat.sub(addr, base), span)),
    Nat.is_le(Nat.add(base, span), addr),
    mme_sob_span.core(addr, base, span, Nat.is_le(base, addr), Nat.is_lt(Nat.sub(addr, base), span), {==}, {==})
  )
