# The routed-expert slot cache of a mixture-of-experts model (`engine::moe_slots`): how many of a layer's
# experts the card holds when the operator caps the HBM of the routed expert tensors, which layers give up
# slots, and where the prefill finds an expert that is in no slot.
#
# A plan is MsAll (every expert on the card), MsSpill{layers, slots} (the last `layers` trunk layers keep
# `slots` of their experts on the card and all of them in host memory, from which a missing expert is
# copied into a slot while the step waits for it) or MsRefused (the cap or the host memory cannot hold
# the model). The plan is a candidate that is kept only when it passes the checks of `ms_ok`; the laws
# state what every kept plan satisfies. Sizes come from the checkpoint and the operator's flags, so the
# functions that multiply them are `# rusty-bends: total` (None on u64 overflow). Called by
# `engine::moe_slots` (`SlotPlan::new`, `SlotPlan::layer_slots`, `stage_sid`).
# Every law is proved in Bend 2 + Lean (`--verdict`) and erased before Rust emission.

import Base
import nat_lemmas.bend as L

type MsPlan is Data:
  MsAll{}
  MsSpill{layers: Nat, slots: Nat}
  MsRefused{}

# ============================================================================
# 1. Sizes of a plan
# ============================================================================

# Bytes of the routed expert tensors on the card: `n` trunk layers of `ne` experts of `eb` bytes, the
# spilled ones holding `slots` experts each. A refused plan places nothing.
# rusty-bends: total
def ms_device_bytes(+n: Nat, +ne: Nat, +eb: Nat, +p: MsPlan) -> Nat:
  match p:
    case MsAll{}:
      Nat.mul(Nat.mul(n, ne), eb)
    case MsSpill{+ls, +s}:
      Nat.add(Nat.mul(Nat.mul(Nat.sub(n, ls), ne), eb), Nat.mul(Nat.mul(ls, s), eb))
    case MsRefused{}:
      0n

# Bytes of host memory the plan keeps experts in: every expert of every spilled layer.
# rusty-bends: total
def ms_host_bytes(+ne: Nat, +eb: Nat, +p: MsPlan) -> Nat:
  match p:
    case MsAll{}:
      0n
    case MsSpill{+ls, +s}:
      Nat.mul(ls, Nat.mul(ne, eb))
    case MsRefused{}:
      0n

# Slots of trunk layer `l` of `n`: the spilled layers are the last ones.
def ms_pick_slots(spilled: Bool, +s: Nat, +ne: Nat) -> Nat:
  match spilled:
    case True{}:
      s
    case False{}:
      ne

def ms_layer_slots(+p: MsPlan, +l: Nat, +n: Nat, +ne: Nat) -> Nat:
  match p:
    case MsAll{}:
      ne
    case MsSpill{+ls, +s}:
      ms_pick_slots(Nat.is_le(Nat.sub(n, ls), l), s, ne)
    case MsRefused{}:
      ne

# Most distinct experts one gate of a step can need: `k` experts per row, `rows` rows.
# rusty-bends: total
def ms_need(+k: Nat, +rows: Nat) -> Nat:
  Nat.mul(k, rows)

# ============================================================================
# 2. The plan
# ============================================================================

# The checks a plan must pass: it fits the HBM cap, a spilled layer holds what one gate can need (else a step
# could wait for a slot that never comes) and no more slots than experts, and no more spilled layers than
# layers. The host memory needs no check: the candidate spills only as many layers as it holds whole.
def ms_shape_ok(+n: Nat, +ne: Nat, +need: Nat, +p: MsPlan) -> Bool:
  match p:
    case MsAll{}:
      True{}
    case MsSpill{+ls, +s}:
      Bool.and(Bool.and(Nat.is_le(Nat.min(need, ne), s), Nat.is_le(s, ne)), Nat.is_le(ls, n))
    case MsRefused{}:
      True{}

# rusty-bends: total
def ms_ok(+n: Nat, +ne: Nat, +eb: Nat, +budget: Nat, +host: Nat, +need: Nat, +p: MsPlan) -> Bool:
  Bool.and(Nat.is_le(ms_device_bytes(n, ne, eb, p), budget), ms_shape_ok(n, ne, need, p))

def ms_keep(+p: MsPlan, ok: Bool) -> MsPlan:
  match ok:
    case True{}:
      p
    case False{}:
      MsRefused{}

# The even spill over the `ls` layers the host can hold whole: every spilled layer gives up the same number
# of slots, the deficit over the spilled layers rounded up.
# rusty-bends: total
def ms_spread(+n: Nat, +ne: Nat, +eb: Nat, +budget: Nat, +ls: Nat) -> MsPlan:
  +per = Nat.mul(ls, eb)
  +deficit = Nat.sub(Nat.mul(Nat.mul(n, ne), eb), budget)
  MsSpill{ls, Nat.sub(ne, Nat.div(Nat.add(deficit, Nat.sub(per, 1n)), per))}

# rusty-bends: total
def ms_cand_go(+n: Nat, +ne: Nat, +eb: Nat, +budget: Nat, +host: Nat, fits: Bool) -> MsPlan:
  match fits:
    case True{}:
      MsAll{}
    case False{}:
      ms_spread(n, ne, eb, budget, Nat.min(n, Nat.div(host, Nat.mul(ne, eb))))

# rusty-bends: total
def ms_candidate(+n: Nat, +ne: Nat, +eb: Nat, +budget: Nat, +host: Nat) -> MsPlan:
  ms_cand_go(n, ne, eb, budget, host, Nat.is_le(Nat.mul(Nat.mul(n, ne), eb), budget))

# The plan for `n` trunk layers of `ne` experts of `eb` bytes under an HBM cap of `budget` bytes, with
# `host` bytes of host memory for the spilled experts and `need` experts that one gate may need at once.
# rusty-bends: total
def ms_plan(+n: Nat, +ne: Nat, +eb: Nat, +budget: Nat, +host: Nat, +need: Nat) -> MsPlan:
  ms_keep(ms_candidate(n, ne, eb, budget, host), ms_ok(n, ne, eb, budget, host, need, ms_candidate(n, ne, eb, budget, host)))

# ============================================================================
# 3. The prefill's staged experts
# ============================================================================

# Index the prefill's expert-select node reads the `j`-th staged expert of a spilled layer at: the staged
# experts follow the layer's `s` slots.
# rusty-bends: total
def ms_stage_sid(+s: Nat, +j: Nat) -> Nat:
  Nat.add(s, j)

# ============================================================================
# 4. Proof helpers
# ============================================================================

def ms_and_l(a: Bool, -b: Bool, h: {Bool.and(a, b) == True{} : Bool}) -> {a == True{} : Bool}:
  match a:
    case True{}:
      {==}
    case False{}:
      L.bool_absurd({False{} == True{} : Bool}, h)

def ms_and_r(a: Bool, b: Bool, h: {Bool.and(a, b) == True{} : Bool}) -> {b == True{} : Bool}:
  match a:
    case True{}:
      h
    case False{}:
      L.bool_absurd({b == True{} : Bool}, h)

def ms_keep_dev(+n: Nat, +ne: Nat, +eb: Nat, +budget: Nat, +host: Nat, +need: Nat, +p: MsPlan, b: Bool, e: {ms_ok(n, ne, eb, budget, host, need, p) == b : Bool}) -> {Nat.is_le(ms_device_bytes(n, ne, eb, ms_keep(p, b)), budget) == True{} : Bool}:
  match b:
    case True{}:
      ms_and_l(Nat.is_le(ms_device_bytes(n, ne, eb, p), budget), ms_shape_ok(n, ne, need, p), e)
    case False{}:
      L.nat_le_zero(budget)

# `ls <= host / m` keeps `ls * m` within `host` (a layer count against the host memory).
def ms_host_fit(+ls: Nat, +host: Nat, +m: Nat, h: {Nat.is_le(ls, Nat.div(host, m)) == True{} : Bool}) -> {Nat.is_le(Nat.mul(ls, m), host) == True{} : Bool}:
  match m:
    case 0n:
      %Equal.sym(Nat, Nat.mul(ls, 0n), 0n, L.nat_mul_zero_r(ls)) : {Nat.is_le(_, host) == True{} : Bool}
      L.nat_le_zero(host)
    case 1n+mp:
      L.nat_le_trans(Nat.mul(ls, 1n+mp), Nat.mul(Nat.div(host, 1n+mp), 1n+mp), host, L.nat_mul_le_mono_r(ls, Nat.div(host, 1n+mp), 1n+mp, h), L.nat_align_down_le(host, mp))

def ms_cand_host(+n: Nat, +ne: Nat, +eb: Nat, +budget: Nat, +host: Nat, f: Bool) -> {Nat.is_le(ms_host_bytes(ne, eb, ms_cand_go(n, ne, eb, budget, host, f)), host) == True{} : Bool}:
  match f:
    case True{}:
      L.nat_le_zero(host)
    case False{}:
      ms_host_fit(Nat.min(n, Nat.div(host, Nat.mul(ne, eb))), host, Nat.mul(ne, eb), L.nat_min_le_r(n, Nat.div(host, Nat.mul(ne, eb))))

def ms_keep_host(+ne: Nat, +eb: Nat, +host: Nat, +p: MsPlan, b: Bool, h: {Nat.is_le(ms_host_bytes(ne, eb, p), host) == True{} : Bool}) -> {Nat.is_le(ms_host_bytes(ne, eb, ms_keep(p, b)), host) == True{} : Bool}:
  match b:
    case True{}:
      h
    case False{}:
      L.nat_le_zero(host)

# A spilled layer's slots, picked or not, stay within [min(need, ne), ne] once the shape checks hold.
def ms_pick_cover(spilled: Bool, +s: Nat, +ne: Nat, +need: Nat, h: {Nat.is_le(Nat.min(need, ne), s) == True{} : Bool}) -> {Nat.is_le(Nat.min(need, ne), ms_pick_slots(spilled, s, ne)) == True{} : Bool}:
  match spilled:
    case True{}:
      h
    case False{}:
      L.nat_min_le_r(need, ne)

def ms_pick_within(spilled: Bool, +s: Nat, +ne: Nat, h: {Nat.is_le(s, ne) == True{} : Bool}) -> {Nat.is_le(ms_pick_slots(spilled, s, ne), ne) == True{} : Bool}:
  match spilled:
    case True{}:
      h
    case False{}:
      L.nat_le_refl(ne)

def ms_shape_cover(+l: Nat, +n: Nat, +ne: Nat, +need: Nat, +p: MsPlan, h: {ms_shape_ok(n, ne, need, p) == True{} : Bool}) -> {Nat.is_le(Nat.min(need, ne), ms_layer_slots(p, l, n, ne)) == True{} : Bool}:
  match p:
    case MsAll{}:
      L.nat_min_le_r(need, ne)
    case MsSpill{+ls, +s}:
      ms_pick_cover(Nat.is_le(Nat.sub(n, ls), l), s, ne, need, ms_and_l(Nat.is_le(Nat.min(need, ne), s), Nat.is_le(s, ne), ms_and_l(Bool.and(Nat.is_le(Nat.min(need, ne), s), Nat.is_le(s, ne)), Nat.is_le(ls, n), h)))
    case MsRefused{}:
      L.nat_min_le_r(need, ne)

def ms_shape_within(+l: Nat, +n: Nat, +ne: Nat, +need: Nat, +p: MsPlan, h: {ms_shape_ok(n, ne, need, p) == True{} : Bool}) -> {Nat.is_le(ms_layer_slots(p, l, n, ne), ne) == True{} : Bool}:
  match p:
    case MsAll{}:
      L.nat_le_refl(ne)
    case MsSpill{+ls, +s}:
      ms_pick_within(Nat.is_le(Nat.sub(n, ls), l), s, ne, ms_and_r(Nat.is_le(Nat.min(need, ne), s), Nat.is_le(s, ne), ms_and_l(Bool.and(Nat.is_le(Nat.min(need, ne), s), Nat.is_le(s, ne)), Nat.is_le(ls, n), h)))
    case MsRefused{}:
      L.nat_le_refl(ne)

def ms_keep_cover(+l: Nat, +n: Nat, +ne: Nat, +eb: Nat, +budget: Nat, +host: Nat, +need: Nat, +p: MsPlan, b: Bool, e: {ms_ok(n, ne, eb, budget, host, need, p) == b : Bool}) -> {Nat.is_le(Nat.min(need, ne), ms_layer_slots(ms_keep(p, b), l, n, ne)) == True{} : Bool}:
  match b:
    case True{}:
      ms_shape_cover(l, n, ne, need, p, ms_and_r(Nat.is_le(ms_device_bytes(n, ne, eb, p), budget), ms_shape_ok(n, ne, need, p), e))
    case False{}:
      L.nat_min_le_r(need, ne)

def ms_keep_within(+l: Nat, +n: Nat, +ne: Nat, +eb: Nat, +budget: Nat, +host: Nat, +need: Nat, +p: MsPlan, b: Bool, e: {ms_ok(n, ne, eb, budget, host, need, p) == b : Bool}) -> {Nat.is_le(ms_layer_slots(ms_keep(p, b), l, n, ne), ne) == True{} : Bool}:
  match b:
    case True{}:
      ms_shape_within(l, n, ne, need, p, ms_and_r(Nat.is_le(ms_device_bytes(n, ne, eb, p), budget), ms_shape_ok(n, ne, need, p), e))
    case False{}:
      L.nat_le_refl(ne)

def ms_is_all(+p: MsPlan) -> Bool:
  match p:
    case MsAll{}:
      True{}
    case MsSpill{+ls, +s}:
      False{}
    case MsRefused{}:
      False{}

def ms_all_kept(a: Bool, ea: {a == True{} : Bool}) -> {Bool.not(ms_is_all(ms_keep(MsAll{}, Bool.and(a, True{})))) == False{} : Bool}:
  match a:
    case True{}:
      {==}
    case False{}:
      L.bool_absurd({Bool.not(ms_is_all(ms_keep(MsAll{}, Bool.and(False{}, True{})))) == False{} : Bool}, ea)

def ms_fits_all(+n: Nat, +ne: Nat, +eb: Nat, +budget: Nat, +host: Nat, +need: Nat, f: Bool, e: {Nat.is_le(Nat.mul(Nat.mul(n, ne), eb), budget) == f : Bool}) -> {Bool.and(f, Bool.not(ms_is_all(ms_keep(ms_cand_go(n, ne, eb, budget, host, f), ms_ok(n, ne, eb, budget, host, need, ms_cand_go(n, ne, eb, budget, host, f)))))) == False{} : Bool}:
  match f:
    case False{}:
      {==}
    case True{}:
      ms_all_kept(Nat.is_le(Nat.mul(Nat.mul(n, ne), eb), budget), e)

# ============================================================================
# 5. Laws
# ============================================================================

# promise: the experts a plan puts on the card never take more HBM than the cap.
# harm: the load would allocate past the operator's cap and take the HBM it was meant to leave for context.
# catches: the candidate kept when the checks fail (ms_keep returns the plan on False)
law ms_plan_fits_budget:
  for +n: Nat
  for +ne: Nat
  for +eb: Nat
  for +budget: Nat
  for +host: Nat
  for +need: Nat
  {Nat.is_le(ms_device_bytes(n, ne, eb, ms_plan(n, ne, eb, budget, host, need)), budget) == True{} : Bool}

def ms_plan_fits_budget(n, ne, eb, budget, host, need):
  ms_keep_dev(n, ne, eb, budget, host, need, ms_candidate(n, ne, eb, budget, host), ms_ok(n, ne, eb, budget, host, need, ms_candidate(n, ne, eb, budget, host)), {==})

# promise: the experts a plan keeps in host memory never take more than the host memory it was given.
# harm: the load would pin more host memory than the host has and stall or be killed.
# catches: the spill spread over every layer whatever the host holds (ms_cand_go passes n as the layer count)
law ms_plan_fits_host:
  for +n: Nat
  for +ne: Nat
  for +eb: Nat
  for +budget: Nat
  for +host: Nat
  for +need: Nat
  {Nat.is_le(ms_host_bytes(ne, eb, ms_plan(n, ne, eb, budget, host, need)), host) == True{} : Bool}

def ms_plan_fits_host(n, ne, eb, budget, host, need):
  ms_keep_host(ne, eb, host, ms_candidate(n, ne, eb, budget, host), ms_ok(n, ne, eb, budget, host, need, ms_candidate(n, ne, eb, budget, host)), ms_cand_host(n, ne, eb, budget, host, Nat.is_le(Nat.mul(Nat.mul(n, ne), eb), budget)))

# promise: every layer of a plan holds at least the experts one gate can need at once (or all of them).
# harm: a step whose rows route to more experts than the layer has slots would wait at its gate for a slot that never comes.
# catches: the need check dropped from ms_shape_ok
law ms_plan_slots_cover_need:
  for +n: Nat
  for +ne: Nat
  for +eb: Nat
  for +budget: Nat
  for +host: Nat
  for +need: Nat
  for +l: Nat
  {Nat.is_le(Nat.min(need, ne), ms_layer_slots(ms_plan(n, ne, eb, budget, host, need), l, n, ne)) == True{} : Bool}

def ms_plan_slots_cover_need(n, ne, eb, budget, host, need, l):
  ms_keep_cover(l, n, ne, eb, budget, host, need, ms_candidate(n, ne, eb, budget, host), ms_ok(n, ne, eb, budget, host, need, ms_candidate(n, ne, eb, budget, host)), {==})

# promise: no layer of a plan has more slots than experts.
# harm: the stacked expert tensors would be larger than the experts they hold, and the gate would accept slot numbers no expert fills.
# catches: a spilled layer given the spilled-layer count instead of its slots (ms_pick_slots returns ls)
law ms_plan_slots_within:
  for +n: Nat
  for +ne: Nat
  for +eb: Nat
  for +budget: Nat
  for +host: Nat
  for +need: Nat
  for +l: Nat
  {Nat.is_le(ms_layer_slots(ms_plan(n, ne, eb, budget, host, need), l, n, ne), ne) == True{} : Bool}

def ms_plan_slots_within(n, ne, eb, budget, host, need, l):
  ms_keep_within(l, n, ne, eb, budget, host, need, ms_candidate(n, ne, eb, budget, host), ms_ok(n, ne, eb, budget, host, need, ms_candidate(n, ne, eb, budget, host)), {==})

# promise: when every expert fits under the cap, the plan keeps every expert on the card.
# harm: a model that fits would be served with experts in host memory and every step would wait for copies it does not need.
# catches: every load spills (ms_cand_go never proposes MsAll)
law ms_plan_all_when_fits:
  for +n: Nat
  for +ne: Nat
  for +eb: Nat
  for +budget: Nat
  for +host: Nat
  for +need: Nat
  {Bool.and(Nat.is_le(Nat.mul(Nat.mul(n, ne), eb), budget), Bool.not(ms_is_all(ms_plan(n, ne, eb, budget, host, need)))) == False{} : Bool}

def ms_plan_all_when_fits(n, ne, eb, budget, host, need):
  ms_fits_all(n, ne, eb, budget, host, need, Nat.is_le(Nat.mul(Nat.mul(n, ne), eb), budget), {==})

# promise: a staged expert is read at an index past every slot of its layer.
# harm: the prefill would read a slot's expert in place of the staged one and compute the rows with the wrong weights.
# catches: the staged position not offset by the slot count (ms_stage_sid returns j)
law ms_stage_sid_past_slots:
  for +s: Nat
  for +j: Nat
  {Nat.is_le(s, ms_stage_sid(s, j)) == True{} : Bool}

def ms_stage_sid_past_slots(s, j):
  L.nat_add_le_r(s, j)

def ms_stage_within_go(+s: Nat, +j: Nat, +x: Nat, b: Bool, e: {Nat.is_lt(j, x) == b : Bool}) -> {Bool.and(b, Nat.is_le(Nat.add(s, x), Nat.add(s, j))) == False{} : Bool}:
  match b:
    case False{}:
      {==}
    case True{}:
      L.nat_lt_le_false(Nat.add(s, j), Nat.add(s, x), L.nat_add_lt_l(s, j, x, e))

# promise: the j-th of x staged experts is read inside the slots and staged experts the node is given.
# harm: the expert-select node would read past its last expert view.
# catches: the staged position offset by one slot too many (s + j + 1)
law ms_stage_sid_within:
  for +s: Nat
  for +j: Nat
  for +x: Nat
  {Bool.and(Nat.is_lt(j, x), Nat.is_le(Nat.add(s, x), ms_stage_sid(s, j))) == False{} : Bool}

def ms_stage_sid_within(s, j, x):
  ms_stage_within_go(s, j, x, Nat.is_lt(j, x), {==})

# promise: every staged position is read at its own index past the slots, so no two staged experts share a view.
# harm: two staged experts would read the same weights and one of them would compute its rows with the other's.
# catches: the staged index taken as the larger of the slot count and the position (Nat.max(s, j))
law ms_stage_sid_distinct:
  for +s: Nat
  for +j: Nat
  {Nat.sub(ms_stage_sid(s, j), s) == j : Nat}

def ms_stage_sid_distinct(s, j):
  L.nat_add_sub_cancel_l(s, j)
