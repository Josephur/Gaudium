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
import lemmas.bend as G

type MsPlan is Data:
  MsAll{}
  MsSpill{layers: Nat, slots: Nat}
  MsRefused{}

# ============================================================================
# 1. Sizes of a plan
# ============================================================================

# Spilled layers, slots of a spilled layer, and experts the prefill's staging tensors hold (what a spilled
# layer keeps in no slot), of a plan with `ne` experts per layer.
def ms_spill_layers(+p: MsPlan) -> Nat:
  match p:
    case MsAll{}:
      0n
    case MsSpill{+ls, +s}:
      ls
    case MsRefused{}:
      0n

def ms_spill_slots(+p: MsPlan, +ne: Nat) -> Nat:
  match p:
    case MsAll{}:
      ne
    case MsSpill{+ls, +s}:
      s
    case MsRefused{}:
      ne

def ms_stage_count(+p: MsPlan, +ne: Nat) -> Nat:
  match p:
    case MsAll{}:
      0n
    case MsSpill{+ls, +s}:
      Nat.sub(ne, s)
    case MsRefused{}:
      0n

# Bytes of a layout of the routed experts on the card: `n - ls` layers of all `ne` experts, `ls` layers of
# `s` slots, and the staging tensors of `x` experts, every expert `eb` bytes.
# rusty-bends: total
def ms_layout_bytes(+n: Nat, +ne: Nat, +eb: Nat, +ls: Nat, +s: Nat, +x: Nat) -> Nat:
  Nat.add(Nat.add(Nat.mul(Nat.mul(Nat.sub(n, ls), ne), eb), Nat.mul(Nat.mul(ls, s), eb)), Nat.mul(x, eb))

# Bytes of the routed expert tensors a plan puts on the card, staging included. A refused plan places
# nothing.
# rusty-bends: total
def ms_device_bytes(+n: Nat, +ne: Nat, +eb: Nat, +p: MsPlan) -> Nat:
  match p:
    case MsAll{}:
      Nat.mul(Nat.mul(n, ne), eb)
    case MsSpill{+ls, +s}:
      ms_layout_bytes(n, ne, eb, ls, s, Nat.sub(ne, s))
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

# Expert ids a gate block holds after its flag vector: the need in whole 64-lane vectors.
# rusty-bends: total
def ms_gate_ids(+need: Nat) -> Nat:
  Nat.mul(Nat.div(Nat.add(need, 63n), 64n), 64n)

# A gated pass of `t` rows is admitted when the plan was made for passes of at least that many rows.
def ms_pass_ok(+t: Nat, +rows: Nat) -> Bool:
  Nat.is_le(t, rows)

# Byte offset of part `j` of `each` bytes in a buffer of parts laid end to end (a slot or a staged expert of a
# stacked tensor, a layer's experts in the host store, an expert in its layer), and whether part `j` is one of
# the buffer's `x` parts.
# rusty-bends: total
def ms_part_off(+j: Nat, +each: Nat) -> Nat:
  Nat.mul(j, each)

def ms_part_room(+j: Nat, +x: Nat) -> Bool:
  Nat.is_lt(j, x)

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
# of slots, the deficit rounded up. A slot given up saves its expert in every spilled layer but one: the
# staging tensors hold one layer's missing experts (so one spilled layer saves nothing).
# rusty-bends: total
def ms_spread(+n: Nat, +ne: Nat, +eb: Nat, +budget: Nat, +ls: Nat) -> MsPlan:
  +per = Nat.mul(Nat.sub(ls, 1n), eb)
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

# An expert's entry of a spilled layer's prefill table: the slot it is in, the index past the `s` slots it is
# staged at, or nothing.
type MsEntry is Data:
  MsInSlot{slot: Nat}
  MsStaged{sid: Nat}
  MsAbsent{}

def ms_out(+sid: Nat, needed: Bool) -> MsEntry:
  match needed:
    case True{}:
      MsStaged{sid}
    case False{}:
      MsAbsent{}

# The entry of an expert that is in slot `slot` (`held`) or in none, for a prefill whose rows route to it
# (`needed`) or not; `j` experts are staged before it.
# rusty-bends: total
def ms_place(held: Bool, +slot: Nat, needed: Bool, +s: Nat, +j: Nat) -> MsEntry:
  match held:
    case True{}:
      MsInSlot{slot}
    case False{}:
      ms_out(ms_stage_sid(s, j), needed)

# Index the expert-select node reads the entry's expert at, and whether there is one.
def ms_entry_index(e: MsEntry) -> Nat:
  match e:
    case MsInSlot{slot}:
      slot
    case MsStaged{sid}:
      sid
    case MsAbsent{}:
      0n

def ms_entry_absent(e: MsEntry) -> Bool:
  match e:
    case MsInSlot{_}:
      False{}
    case MsStaged{_}:
      False{}
    case MsAbsent{}:
      True{}

# Whether the entry is one `SlotRt::stage_table` copies from the host store before the prefill's pass.
def ms_entry_staged(e: MsEntry) -> Bool:
  match e:
    case MsInSlot{_}:
      False{}
    case MsStaged{_}:
      True{}
    case MsAbsent{}:
      False{}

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

def ms_is_refused(+p: MsPlan) -> Bool:
  match p:
    case MsAll{}:
      False{}
    case MsSpill{+ls, +s}:
      False{}
    case MsRefused{}:
      True{}

# Every expert on the card is the layout of no spilled layer and no staging.
def ms_all_layout(+n: Nat, +ne: Nat, +eb: Nat) -> {Nat.mul(Nat.mul(n, ne), eb) == ms_layout_bytes(n, ne, eb, 0n, ne, 0n) : Nat}:
  %Equal.sym(Nat, Nat.sub(n, 0n), n, L.nat_sub_zero_r(n)) : {Nat.mul(Nat.mul(n, ne), eb) == Nat.add(Nat.add(Nat.mul(Nat.mul(_, ne), eb), 0n), 0n) : Nat}
  %Equal.sym(Nat, Nat.add(Nat.add(Nat.mul(Nat.mul(n, ne), eb), 0n), 0n), Nat.add(Nat.mul(Nat.mul(n, ne), eb), 0n), L.nat_add_zero_r(Nat.add(Nat.mul(Nat.mul(n, ne), eb), 0n))) : {Nat.mul(Nat.mul(n, ne), eb) == _ : Nat}
  %Equal.sym(Nat, Nat.add(Nat.mul(Nat.mul(n, ne), eb), 0n), Nat.mul(Nat.mul(n, ne), eb), L.nat_add_zero_r(Nat.mul(Nat.mul(n, ne), eb))) : {Nat.mul(Nat.mul(n, ne), eb) == _ : Nat}
  {==}

# A plan whose device bytes fit the cap lays out no more than the cap (refused plans excepted).
def ms_layout_fits(+n: Nat, +ne: Nat, +eb: Nat, +budget: Nat, +p: MsPlan, h: {Nat.is_le(ms_device_bytes(n, ne, eb, p), budget) == True{} : Bool}) -> {Bool.and(Bool.not(ms_is_refused(p)), Nat.is_lt(budget, ms_layout_bytes(n, ne, eb, ms_spill_layers(p), ms_spill_slots(p, ne), ms_stage_count(p, ne)))) == False{} : Bool}:
  match p:
    case MsAll{}:
      %ms_all_layout(n, ne, eb) : {Bool.and(True{}, Nat.is_lt(budget, _)) == False{} : Bool}
      L.nat_le_lt_false(budget, Nat.mul(Nat.mul(n, ne), eb), h)
    case MsSpill{+ls, +s}:
      L.nat_le_lt_false(budget, ms_layout_bytes(n, ne, eb, ls, s, Nat.sub(ne, s)), h)
    case MsRefused{}:
      {==}

def ms_keep_layout(+n: Nat, +ne: Nat, +eb: Nat, +budget: Nat, +host: Nat, +need: Nat, +p: MsPlan, b: Bool, e: {ms_ok(n, ne, eb, budget, host, need, p) == b : Bool}) -> {Bool.and(Bool.not(ms_is_refused(ms_keep(p, b))), Nat.is_lt(budget, ms_layout_bytes(n, ne, eb, ms_spill_layers(ms_keep(p, b)), ms_spill_slots(ms_keep(p, b), ne), ms_stage_count(ms_keep(p, b), ne)))) == False{} : Bool}:
  match b:
    case True{}:
      ms_layout_fits(n, ne, eb, budget, p, ms_and_l(Nat.is_le(ms_device_bytes(n, ne, eb, p), budget), ms_shape_ok(n, ne, need, p), e))
    case False{}:
      {==}

# ============================================================================
# 5. Laws
# ============================================================================

# promise: the routed experts a plan lays out on the card (every layer's slots and the prefill's staging) never take more HBM than the cap.
# harm: the load would allocate past the operator's cap and take the HBM it was meant to leave for context.
# catches: the candidate kept when the checks fail (ms_keep returns the plan on False)
law ms_plan_fits_budget:
  for +n: Nat
  for +ne: Nat
  for +eb: Nat
  for +budget: Nat
  for +host: Nat
  for +need: Nat
  {Bool.and(Bool.not(ms_is_refused(ms_plan(n, ne, eb, budget, host, need))), Nat.is_lt(budget, Nat.add(Nat.add(Nat.mul(Nat.mul(Nat.sub(n, ms_spill_layers(ms_plan(n, ne, eb, budget, host, need))), ne), eb), Nat.mul(Nat.mul(ms_spill_layers(ms_plan(n, ne, eb, budget, host, need)), ms_spill_slots(ms_plan(n, ne, eb, budget, host, need), ne)), eb)), Nat.mul(ms_stage_count(ms_plan(n, ne, eb, budget, host, need), ne), eb)))) == False{} : Bool}

def ms_plan_fits_budget(n, ne, eb, budget, host, need):
  ms_keep_layout(n, ne, eb, budget, host, need, ms_candidate(n, ne, eb, budget, host), ms_ok(n, ne, eb, budget, host, need, ms_candidate(n, ne, eb, budget, host)), {==})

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

# promise: an expert the prefill's rows route to always has an entry, in a slot or staged.
# harm: the expert would not be expanded and its rows computed with the weights an earlier layer left there.
# catches: the staged case kept for the experts no row routes to (ms_out's arms swapped)
law ms_place_never_skips:
  for +slot: Nat
  for +s: Nat
  for +j: Nat
  for held: Bool
  {ms_entry_absent(ms_place(held, slot, True{}, s, j)) == False{} : Bool}

def ms_place_never_skips(slot, s, j, held):
  match held:
    case True{}:
      {==}
    case False{}:
      {==}

# promise: an expert in a slot is read from that slot, and one the rows route to that is in none from its own staged position.
# harm: the rows would be computed with another expert's weights.
# catches: the staged index given to an expert that is in a slot (ms_place's arms swapped)
law ms_place_reads_its_own:
  for +slot: Nat
  for +s: Nat
  for +j: Nat
  for needed: Bool
  {Bool.and(Nat.is_eq(ms_entry_index(ms_place(True{}, slot, needed, s, j)), slot), Nat.is_eq(ms_entry_index(ms_place(False{}, slot, True{}, s, j)), ms_stage_sid(s, j))) == True{} : Bool}

def ms_place_reads_its_own(slot, s, j, needed):
  %Equal.sym(Bool, Nat.is_eq(slot, slot), True{}, G.g_nat_eq_refl(slot)) : {Bool.and(_, Nat.is_eq(ms_stage_sid(s, j), ms_stage_sid(s, j))) == True{} : Bool}
  G.g_nat_eq_refl(ms_stage_sid(s, j))

# promise: an expert the prefill's rows route to that is in no slot is staged, so the prefill copies its weights before it reads them.
# harm: the rows would be computed with the codes an earlier layer or pass left at the staged position.
# catches: the staged index returned as a slot's (ms_out returns MsInSlot{sid})
law ms_place_stages_missing:
  for +slot: Nat
  for +s: Nat
  for +j: Nat
  {ms_entry_staged(ms_place(False{}, slot, True{}, s, j)) == True{} : Bool}

def ms_place_stages_missing(slot, s, j):
  {==}

# promise: an expert in a slot is never staged, so it takes no staging position from one that is in none.
# harm: the prefill would copy experts the card already holds, run out of staging positions and be refused although the plan fits.
# catches: an expert in a slot staged as well (ms_place's first arm returns MsStaged{slot})
law ms_place_keeps_resident:
  for +slot: Nat
  for +s: Nat
  for +j: Nat
  for needed: Bool
  {ms_entry_staged(ms_place(True{}, slot, needed, s, j)) == False{} : Bool}

def ms_place_keeps_resident(slot, s, j, needed):
  {==}

def ms_need_go(+k: Nat, +t: Nat, +rows: Nat, b: Bool, e: {Nat.is_le(t, rows) == b : Bool}) -> {Bool.and(b, Nat.is_lt(Nat.mul(k, rows), Nat.mul(k, t))) == False{} : Bool}:
  match b:
    case False{}:
      {==}
    case True{}:
      L.nat_le_lt_false(Nat.mul(k, rows), Nat.mul(k, t), L.nat_mul_le_mono_l(k, t, rows, e))

# promise: the need a plan is made for covers every assignment of a pass no wider than the plan's rows.
# harm: a pass could route to more distinct experts than its layer has slots, and its gate would wait for a slot that never comes.
# catches: the rows dropped from the need (ms_need returns k)
law ms_need_covers_pass:
  for +k: Nat
  for +t: Nat
  for +rows: Nat
  {Bool.and(Nat.is_le(t, rows), Nat.is_lt(ms_need(k, rows), Nat.mul(k, t))) == False{} : Bool}

def ms_need_covers_pass(k, t, rows):
  ms_need_go(k, t, rows, Nat.is_le(t, rows), {==})

# promise: a gate block holds at least the ids of one pass's need.
# harm: the gate would write a pass's ids past the end of its block, into the next layer's.
# catches: the need rounded down to whole vectors (Nat.div(need, 64n) times 64)
law ms_gate_ids_covers:
  for +need: Nat
  {Nat.is_le(need, ms_gate_ids(need)) == True{} : Bool}

def ms_gate_ids_covers(need):
  G.g_nat_ceil_div_covers(need, 63n)

# promise: a gate block's ids are whole 64-lane vectors, as the gate kernel stores them.
# harm: the glue would refuse the gated graph, or the gate's last vector store would run past the block.
# catches: the need kept as it is (ms_gate_ids returns need)
law ms_gate_ids_whole:
  for +need: Nat
  {Nat.mod(ms_gate_ids(need), 64n) == 0n : Nat}

def ms_gate_ids_whole(need):
  L.nat_mod_mul(Nat.div(Nat.add(need, 63n), 64n), 63n)

def ms_pass_go(+k: Nat, +t: Nat, +rows: Nat, b: Bool, e: {Nat.is_le(t, rows) == b : Bool}) -> {Bool.and(b, Nat.is_lt(ms_gate_ids(Nat.mul(k, rows)), Nat.mul(k, t))) == False{} : Bool}:
  match b:
    case False{}:
      {==}
    case True{}:
      L.nat_le_lt_false(ms_gate_ids(Nat.mul(k, rows)), Nat.mul(k, t), L.nat_le_trans(Nat.mul(k, t), Nat.mul(k, rows), ms_gate_ids(Nat.mul(k, rows)), L.nat_mul_le_mono_l(k, t, rows, e), G.g_nat_ceil_div_covers(Nat.mul(k, rows), 63n)))

# promise: an admitted gated pass's expert ids fit the gate block of the plan's need.
# harm: a wider pass would be admitted and its gate would write ids past its block.
# catches: ms_pass_ok admits every width (returns True{})
law ms_pass_fits_block:
  for +k: Nat
  for +t: Nat
  for +rows: Nat
  {Bool.and(ms_pass_ok(t, rows), Nat.is_lt(ms_gate_ids(ms_need(k, rows)), Nat.mul(k, t))) == False{} : Bool}

def ms_pass_fits_block(k, t, rows):
  ms_pass_go(k, t, rows, Nat.is_le(t, rows), {==})

def ms_part_go(+j: Nat, +x: Nat, +each: Nat, b: Bool, e: {Nat.is_lt(j, x) == b : Bool}) -> {Bool.and(b, Nat.is_lt(Nat.mul(x, each), Nat.add(Nat.mul(j, each), each))) == False{} : Bool}:
  match b:
    case False{}:
      {==}
    case True{}:
      +h = L.nat_mul_le_mono_r(1n+j, x, each, G.g_nat_lt_succ_le(j, x, e))
      +h2 = L.nat_le_subst_r(Nat.mul(1n+j, each), Nat.mul(x, each), Nat.mul(x, each), {==}, h)
      %Equal.sym(Nat, Nat.add(Nat.mul(j, each), each), Nat.add(each, Nat.mul(j, each)), L.nat_add_comm(Nat.mul(j, each), each)) : {Nat.is_lt(Nat.mul(x, each), _) == False{} : Bool}
      L.nat_le_lt_false(Nat.mul(x, each), Nat.add(each, Nat.mul(j, each)), h2)

# promise: a part the buffer has room for ends inside the buffer of x parts laid end to end.
# harm: a slot fill, a staged expert or a read from the host store would copy past its buffer.
# catches: the part offset one part too far (Nat.mul(j + 1, each))
law ms_part_off_within:
  for +j: Nat
  for +x: Nat
  for +each: Nat
  {Bool.and(ms_part_room(j, x), Nat.is_lt(Nat.mul(x, each), Nat.add(ms_part_off(j, each), each))) == False{} : Bool}

def ms_part_off_within(j, x, each):
  ms_part_go(j, x, each, Nat.is_lt(j, x), {==})

# The load's own totals of a plan's layout (`SlotPlan::new`): `sum` slots over every layer and `short` layers
# with fewer slots than experts. The load goes on only when they are within what the plan counts, whichever
# layers spill.
def ms_alloc_ok(+sum: Nat, +short: Nat, +p: MsPlan, +n: Nat, +ne: Nat) -> Bool:
  match p:
    case MsAll{}:
      Bool.and(Nat.is_le(sum, Nat.add(Nat.mul(Nat.sub(n, 0n), ne), Nat.mul(0n, ne))), Nat.is_le(short, 0n))
    case MsSpill{+ls, +s}:
      Bool.and(Nat.is_le(sum, Nat.add(Nat.mul(Nat.sub(n, ls), ne), Nat.mul(ls, s))), Nat.is_le(short, ls))
    case MsRefused{}:
      False{}

def ms_alloc_chain(+sum: Nat, +n: Nat, +ne: Nat, +eb: Nat, +budget: Nat, +l: Nat, +s: Nat, +x: Nat, hs: {Nat.is_le(sum, Nat.add(Nat.mul(Nat.sub(n, l), ne), Nat.mul(l, s))) == True{} : Bool}, hl: {Nat.is_lt(budget, Nat.add(Nat.add(Nat.mul(Nat.mul(Nat.sub(n, l), ne), eb), Nat.mul(Nat.mul(l, s), eb)), Nat.mul(x, eb))) == False{} : Bool}) -> {Nat.is_lt(budget, Nat.add(Nat.mul(sum, eb), Nat.mul(x, eb))) == False{} : Bool}:
  +h1 = L.nat_mul_le_mono_r(sum, Nat.add(Nat.mul(Nat.sub(n, l), ne), Nat.mul(l, s)), eb, hs)
  +h2 = L.nat_le_subst_r(Nat.mul(sum, eb), Nat.mul(Nat.add(Nat.mul(Nat.sub(n, l), ne), Nat.mul(l, s)), eb), Nat.add(Nat.mul(Nat.mul(Nat.sub(n, l), ne), eb), Nat.mul(Nat.mul(l, s), eb)), L.nat_mul_add_dist_r(Nat.mul(Nat.sub(n, l), ne), Nat.mul(l, s), eb), h1)
  +h3 = L.nat_add_le_mono(Nat.mul(sum, eb), Nat.add(Nat.mul(Nat.mul(Nat.sub(n, l), ne), eb), Nat.mul(Nat.mul(l, s), eb)), Nat.mul(x, eb), Nat.mul(x, eb), h2, L.nat_le_refl(Nat.mul(x, eb)))
  +h4 = L.nat_not_lt_imp_le(budget, Nat.add(Nat.add(Nat.mul(Nat.mul(Nat.sub(n, l), ne), eb), Nat.mul(Nat.mul(l, s), eb)), Nat.mul(x, eb)), hl)
  L.nat_le_lt_false(budget, Nat.add(Nat.mul(sum, eb), Nat.mul(x, eb)), L.nat_le_trans(Nat.add(Nat.mul(sum, eb), Nat.mul(x, eb)), Nat.add(Nat.add(Nat.mul(Nat.mul(Nat.sub(n, l), ne), eb), Nat.mul(Nat.mul(l, s), eb)), Nat.mul(x, eb)), budget, h3, h4))

def ms_alloc_go(+sum: Nat, +short: Nat, +n: Nat, +ne: Nat, +eb: Nat, +budget: Nat, +p: MsPlan, a: Bool, ea: {ms_alloc_ok(sum, short, p, n, ne) == a : Bool}, hfit: {Bool.and(Bool.not(ms_is_refused(p)), Nat.is_lt(budget, Nat.add(Nat.add(Nat.mul(Nat.mul(Nat.sub(n, ms_spill_layers(p)), ne), eb), Nat.mul(Nat.mul(ms_spill_layers(p), ms_spill_slots(p, ne)), eb)), Nat.mul(ms_stage_count(p, ne), eb)))) == False{} : Bool}) -> {Bool.and(a, Nat.is_lt(budget, Nat.add(Nat.mul(sum, eb), Nat.mul(ms_stage_count(p, ne), eb)))) == False{} : Bool}:
  match p:
    case MsAll{}:
      match a:
        case False{}:
          {==}
        case True{}:
          ms_alloc_chain(sum, n, ne, eb, budget, 0n, ne, 0n, ms_and_l(Nat.is_le(sum, Nat.add(Nat.mul(Nat.sub(n, 0n), ne), Nat.mul(0n, ne))), Nat.is_le(short, 0n), ea), hfit)
    case MsSpill{+ls, +s}:
      match a:
        case False{}:
          {==}
        case True{}:
          ms_alloc_chain(sum, n, ne, eb, budget, ls, s, Nat.sub(ne, s), ms_and_l(Nat.is_le(sum, Nat.add(Nat.mul(Nat.sub(n, ls), ne), Nat.mul(ls, s))), Nat.is_le(short, ls), ea), hfit)
    case MsRefused{}:
      match a:
        case False{}:
          {==}
        case True{}:
          L.bool_absurd({Bool.and(True{}, Nat.is_lt(budget, Nat.add(Nat.mul(sum, eb), Nat.mul(0n, eb)))) == False{} : Bool}, ea)

# promise: a layout the load accepts (its slots over every layer, whichever layers spill, and the staging) takes no more HBM than the cap.
# harm: a placement that gives some layer more slots than the plan counts would allocate past the operator's cap.
# catches: the slot sum not checked (ms_alloc_ok tests only the short layers)
law ms_alloc_fits_budget:
  for +n: Nat
  for +ne: Nat
  for +eb: Nat
  for +budget: Nat
  for +host: Nat
  for +need: Nat
  for +sum: Nat
  for +short: Nat
  {Bool.and(ms_alloc_ok(sum, short, ms_plan(n, ne, eb, budget, host, need), n, ne), Nat.is_lt(budget, Nat.add(Nat.mul(sum, eb), Nat.mul(ms_stage_count(ms_plan(n, ne, eb, budget, host, need), ne), eb)))) == False{} : Bool}

def ms_alloc_fits_budget(n, ne, eb, budget, host, need, sum, short):
  ms_alloc_go(sum, short, n, ne, eb, budget, ms_plan(n, ne, eb, budget, host, need), ms_alloc_ok(sum, short, ms_plan(n, ne, eb, budget, host, need), n, ne), {==}, ms_plan_fits_budget(n, ne, eb, budget, host, need))

def ms_short_go(+sum: Nat, +short: Nat, +n: Nat, +ne: Nat, +p: MsPlan, a: Bool, ea: {ms_alloc_ok(sum, short, p, n, ne) == a : Bool}) -> {Bool.and(a, Nat.is_lt(ms_spill_layers(p), short)) == False{} : Bool}:
  match p:
    case MsAll{}:
      match a:
        case False{}:
          {==}
        case True{}:
          L.nat_le_lt_false(0n, short, ms_and_r(Nat.is_le(sum, Nat.add(Nat.mul(Nat.sub(n, 0n), ne), Nat.mul(0n, ne))), Nat.is_le(short, 0n), ea))
    case MsSpill{+ls, +s}:
      match a:
        case False{}:
          {==}
        case True{}:
          L.nat_le_lt_false(ls, short, ms_and_r(Nat.is_le(sum, Nat.add(Nat.mul(Nat.sub(n, ls), ne), Nat.mul(ls, s))), Nat.is_le(short, ls), ea))
    case MsRefused{}:
      match a:
        case False{}:
          {==}
        case True{}:
          L.bool_absurd({Bool.and(True{}, Nat.is_lt(0n, short)) == False{} : Bool}, ea)

# promise: a layout the load accepts has no more short layers than the host store holds layers, so every short layer's experts are in the store.
# harm: a short layer past the store's last layer would copy its missing experts from past the end of the store.
# catches: the short layers not checked (ms_alloc_ok tests only the slot sum)
law ms_alloc_short_in_store:
  for +sum: Nat
  for +short: Nat
  for +p: MsPlan
  for +n: Nat
  for +ne: Nat
  {Bool.and(ms_alloc_ok(sum, short, p, n, ne), Nat.is_lt(ms_spill_layers(p), short)) == False{} : Bool}

def ms_alloc_short_in_store(sum, short, p, n, ne):
  ms_short_go(sum, short, n, ne, p, ms_alloc_ok(sum, short, p, n, ne), {==})

# promise: consecutive parts of a buffer never overlap: part j ends where part j + 1 starts or before.
# harm: two slots or two staged experts would share bytes, and filling one would overwrite an expert a launch reads.
# catches: every part at the buffer's start (ms_part_off returns 0n)
law ms_part_off_step:
  for +j: Nat
  for +each: Nat
  {Nat.is_lt(ms_part_off(1n+j, each), Nat.add(ms_part_off(j, each), each)) == False{} : Bool}

def ms_part_off_step(j, each):
  %Equal.sym(Nat, Nat.add(Nat.mul(j, each), each), Nat.add(each, Nat.mul(j, each)), L.nat_add_comm(Nat.mul(j, each), each)) : {Nat.is_lt(Nat.add(each, Nat.mul(j, each)), _) == False{} : Bool}
  G.g_nat_lt_irrefl(Nat.add(each, Nat.mul(j, each)))

# ============================================================================
# 6. Companion laws: the load check accepts the plan's own layout, the staging covers what a spilled
#    layer keeps in no slot, and the host store covers every record its index can reach
# ============================================================================

def ms_alloc_accepts_go(+p: MsPlan, +n: Nat, +ne: Nat) -> {ms_alloc_ok(Nat.add(Nat.mul(Nat.sub(n, ms_spill_layers(p)), ne), Nat.mul(ms_spill_layers(p), ms_spill_slots(p, ne))), ms_spill_layers(p), p, n, ne) == Bool.not(ms_is_refused(p)) : Bool}:
  match p:
    case MsAll{}:
      %Equal.sym(Bool, Nat.is_le(Nat.add(Nat.mul(Nat.sub(n, 0n), ne), Nat.mul(0n, ne)), Nat.add(Nat.mul(Nat.sub(n, 0n), ne), Nat.mul(0n, ne))), True{}, L.nat_le_refl(Nat.add(Nat.mul(Nat.sub(n, 0n), ne), Nat.mul(0n, ne)))) : {Bool.and(_, Nat.is_le(0n, 0n)) == True{} : Bool}
      {==}
    case MsSpill{+ls, +s}:
      %Equal.sym(Bool, Nat.is_le(Nat.add(Nat.mul(Nat.sub(n, ls), ne), Nat.mul(ls, s)), Nat.add(Nat.mul(Nat.sub(n, ls), ne), Nat.mul(ls, s))), True{}, L.nat_le_refl(Nat.add(Nat.mul(Nat.sub(n, ls), ne), Nat.mul(ls, s)))) : {Bool.and(_, Nat.is_le(ls, ls)) == True{} : Bool}
      L.nat_le_refl(ls)
    case MsRefused{}:
      {==}

def ms_accept_refused_go(+p: MsPlan, +n: Nat, +ne: Nat, +need: Nat) -> {Bool.and(Bool.not(Bool.not(ms_is_refused(p))), Bool.and(Bool.not(ms_is_refused(p)), ms_shape_ok(n, ne, need, p))) == False{} : Bool}:
  match p:
    case MsAll{}:
      {==}
    case MsSpill{+ls, +s}:
      {==}
    case MsRefused{}:
      {==}

# promise: the load check accepts the layout a plan counts (n - ls whole layers, ls layers of s slots, ls short layers) for every plan that is not refused and passes the plan's shape checks.
# harm: every load that spills would be refused although its layout is the plan's own.
# catches: the slot sum compared with < instead of <= (ms_alloc_ok tests Nat.is_lt(sum, ...))
law ms_alloc_accepts_plan:
  for +p: MsPlan
  for +n: Nat
  for +ne: Nat
  for +need: Nat
  {Bool.and(Bool.not(ms_alloc_ok(Nat.add(Nat.mul(Nat.sub(n, ms_spill_layers(p)), ne), Nat.mul(ms_spill_layers(p), ms_spill_slots(p, ne))), ms_spill_layers(p), p, n, ne)), Bool.and(Bool.not(ms_is_refused(p)), ms_shape_ok(n, ne, need, p))) == False{} : Bool}

def ms_alloc_accepts_plan(p, n, ne, need):
  %Equal.sym(Bool, ms_alloc_ok(Nat.add(Nat.mul(Nat.sub(n, ms_spill_layers(p)), ne), Nat.mul(ms_spill_layers(p), ms_spill_slots(p, ne))), ms_spill_layers(p), p, n, ne), Bool.not(ms_is_refused(p)), ms_alloc_accepts_go(p, n, ne)) : {Bool.and(Bool.not(_), Bool.and(Bool.not(ms_is_refused(p)), ms_shape_ok(n, ne, need, p))) == False{} : Bool}
  ms_accept_refused_go(p, n, ne, need)

# `s + (ne - s)` is never below `ne`: what the slots and the staging hold together.
def ms_slots_stage_go(+s: Nat, +ne: Nat) -> {Nat.is_lt(Nat.add(s, Nat.sub(ne, s)), ne) == False{} : Bool}:
  match s ne:
    case 0n 0n:
      {==}
    case 0n 1n+np:
      G.g_nat_lt_irrefl(np)
    case 1n+sp 0n:
      {==}
    case 1n+sp 1n+np:
      ms_slots_stage_go(sp, np)

# promise: a spilled layer's slots and the prefill's staging tensors together hold at least all of the layer's experts.
# harm: a tile that routes to every expert in no slot would need one staged expert more than the staging tensors hold, and its prefill would fail.
# catches: the staging one expert short (ms_stage_count returns ne - s - 1)
law ms_stage_covers_missing:
  for +p: MsPlan
  for +ne: Nat
  {Nat.is_lt(Nat.add(ms_spill_slots(p, ne), ms_stage_count(p, ne)), ne) == False{} : Bool}

def ms_stage_covers_missing(p, ne):
  match p:
    case MsAll{}:
      %Equal.sym(Nat, Nat.add(ne, 0n), ne, L.nat_add_zero_r(ne)) : {Nat.is_lt(_, ne) == False{} : Bool}
      G.g_nat_lt_irrefl(ne)
    case MsSpill{+ls, +s}:
      ms_slots_stage_go(s, ne)
    case MsRefused{}:
      %Equal.sym(Nat, Nat.add(ne, 0n), ne, L.nat_add_zero_r(ne)) : {Nat.is_lt(_, ne) == False{} : Bool}
      G.g_nat_lt_irrefl(ne)

def ms_le_swap_l(a: Nat, b: Nat, c: Nat, h: {Nat.is_le(Nat.add(a, b), c) == True{} : Bool}) -> {Nat.is_le(Nat.add(b, a), c) == True{} : Bool}:
  %L.nat_add_comm(a, b) : {Nat.is_le(_, c) == True{} : Bool}
  h

def ms_le_subst_l(-x: Nat, -y: Nat, -z: Nat, eq: {x == y : Nat}, h: {Nat.is_le(x, z) == True{} : Bool}) -> {Nat.is_le(y, z) == True{} : Bool}:
  %eq : {Nat.is_le(_, z) == True{} : Bool}
  h

# Record `e` (of `eb` bytes) of layer `li` (of `ne` records) ends inside `ls` layers when `li < ls` and `e < ne`.
def ms_store_rec_go(+ls: Nat, +ne: Nat, +eb: Nat, +li: Nat, +e: Nat, b1: Bool, e1: {Nat.is_lt(li, ls) == b1 : Bool}, b2: Bool, e2: {Nat.is_lt(e, ne) == b2 : Bool}) -> {Bool.and(Bool.and(b1, b2), Nat.is_lt(Nat.mul(ls, Nat.mul(ne, eb)), Nat.add(Nat.add(Nat.mul(li, Nat.mul(ne, eb)), Nat.mul(e, eb)), eb))) == False{} : Bool}:
  match b1:
    case False{}:
      {==}
    case True{}:
      match b2:
        case False{}:
          {==}
        case True{}:
          +lb = Nat.mul(ne, eb)
          +he = ms_le_swap_l(eb, Nat.mul(e, eb), lb, L.nat_mul_le_mono_r(1n+e, ne, eb, G.g_nat_lt_succ_le(e, ne, e2)))
          +hin = L.nat_add_le_mono(Nat.mul(li, lb), Nat.mul(li, lb), Nat.add(Nat.mul(e, eb), eb), lb, L.nat_le_refl(Nat.mul(li, lb)), he)
          +hin2 = ms_le_subst_l(Nat.add(Nat.mul(li, lb), Nat.add(Nat.mul(e, eb), eb)), Nat.add(Nat.add(Nat.mul(li, lb), Nat.mul(e, eb)), eb), Nat.add(Nat.mul(li, lb), lb), Equal.sym(Nat, Nat.add(Nat.add(Nat.mul(li, lb), Nat.mul(e, eb)), eb), Nat.add(Nat.mul(li, lb), Nat.add(Nat.mul(e, eb), eb)), L.nat_add_assoc(Nat.mul(li, lb), Nat.mul(e, eb), eb)), hin)
          +hl = ms_le_swap_l(lb, Nat.mul(li, lb), Nat.mul(ls, lb), L.nat_mul_le_mono_r(1n+li, ls, lb, G.g_nat_lt_succ_le(li, ls, e1)))
          L.nat_le_lt_false(Nat.mul(ls, lb), Nat.add(Nat.add(Nat.mul(li, lb), Nat.mul(e, eb)), eb), L.nat_le_trans(Nat.add(Nat.add(Nat.mul(li, lb), Nat.mul(e, eb)), eb), Nat.add(Nat.mul(li, lb), lb), Nat.mul(ls, lb), hin2, hl))

# promise: every record the host store's index reaches (layer li of the spilled layers, expert e of its ne) ends inside the store a plan sizes.
# harm: a fill or a staged copy of the last spilled layer's experts would read past the end of the host store.
# catches: the store sized for one spilled layer fewer (ms_host_bytes multiplies by ls - 1)
law ms_store_rec_within:
  for +ne: Nat
  for +eb: Nat
  for +p: MsPlan
  for +li: Nat
  for +e: Nat
  {Bool.and(Bool.and(Nat.is_lt(li, ms_spill_layers(p)), Nat.is_lt(e, ne)), Nat.is_lt(ms_host_bytes(ne, eb, p), Nat.add(Nat.add(ms_part_off(li, Nat.mul(ne, eb)), ms_part_off(e, eb)), eb))) == False{} : Bool}

def ms_store_rec_within(ne, eb, p, li, e):
  match p:
    case MsAll{}:
      ms_store_rec_go(0n, ne, eb, li, e, Nat.is_lt(li, 0n), {==}, Nat.is_lt(e, ne), {==})
    case MsSpill{+ls, +s}:
      ms_store_rec_go(ls, ne, eb, li, e, Nat.is_lt(li, ls), {==}, Nat.is_lt(e, ne), {==})
    case MsRefused{}:
      ms_store_rec_go(0n, ne, eb, li, e, Nat.is_lt(li, 0n), {==}, Nat.is_lt(e, ne), {==})
