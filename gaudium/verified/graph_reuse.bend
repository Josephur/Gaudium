# Where the graph compiler may put its own tensors (`synapse/graph.rs::GraphBuilder`).
#
# A recipe's workspace tensors are the graph's declared intermediates and the tensors the compiler
# adds itself (slices, the unscaled sums of an FP8 GEMM, copies). By default the compiler treats
# the buffer of every persistent tensor that a node of the graph writes as free until that node
# runs, and places workspace tensors there instead of in the workspace (its "persistent output
# reuse"). That holds for a tensor its node writes in full. It is wrong for a tensor that keeps
# rows from earlier launches and whose node writes only some of them: a K/V cache, whose prep
# kernel writes the rows of the step and whose earlier rows are the context. A workspace tensor
# placed there overwrites the context, and every later token is computed from it.
#
# So a graph names its kept tensors (`GraphBuilder::mark_kept`), and the rule below decides
# whether the graph compiles with that reuse off. With it off every workspace tensor is in the
# recipe's workspace, whose size the recipe reports and the plan allocates.

import Base
import nat_lemmas.bend as L
import lemmas.bend as G

# Whether a graph compiles with the compiler's persistent-output reuse off.
#   asked: the graph's builder asked for it (`GraphBuilder::set_noreuse`)
#   kept:  the graph's kept tensors (persistent tensors that hold rows from earlier launches which
#          the graph's nodes do not rewrite in full)
def gc_reuse_off(asked: Bool, +kept: Nat) -> Bool:
  Bool.or(asked, Nat.is_gt(kept, 0n))

# promise: a graph that holds a kept tensor compiles with the compiler's persistent-output reuse off, whatever its builder asked for.
# harm: the compiler places a step's attention scores in a K/V cache; the cache's context rows are overwritten and every later token is wrong.
# catches: gc_reuse_off returns `asked` alone (the reuse stays on for a graph with K/V caches whose builder did not ask)
law gc_reuse_off_with_kept:
  for asked: Bool
  for +kp: Nat
  {gc_reuse_off(asked, 1n+kp) == True{} : Bool}

def gc_reuse_off_with_kept(asked, kp):
  match asked:
    case True{}: {==}
    case False{}: {==}

# promise: a graph whose builder asks for the persistent-output reuse to be off compiles with it off, with or without kept tensors.
# harm: a graph that asked because the compiler's own tensors could land in its rings would compile with the reuse on.
# catches: gc_reuse_off returns Nat.is_gt(kept, 0n) alone (the request of a graph without kept tensors ignored)
law gc_reuse_off_when_asked:
  for +kept: Nat
  {gc_reuse_off(True{}, kept) == True{} : Bool}

def gc_reuse_off_when_asked(kept):
  {==}

# The placement guard (`synapse/placement.rs`, `--check-placement`): after a compile it reads the
# compiler's own record of where each tensor landed and refuses the recipe when one of the
# compiler's workspace tensors shares a byte with a kept tensor. Offsets and lengths are bytes in
# the compiler's address space (a section's tensors share the section's high bits).

# Whether the bytes `[t, t + tn)` and `[h, h + hn)` share at least one byte.
def gc_ranges_meet(+t: Nat, +tn: Nat, +h: Nat, +hn: Nat) -> Bool:
  Bool.and(Bool.and(Nat.is_gt(tn, 0n), Nat.is_gt(hn, 0n)), Bool.and(Nat.is_lt(t, Nat.add(h, hn)), Nat.is_lt(h, Nat.add(t, tn))))

# Whether a recipe is refused for a workspace tensor at `[t, t + tn)` and a tensor at
# `[h, h + hn)` that the graph marked as kept (`kept`).
def gc_place_refused(+t: Nat, +tn: Nat, +h: Nat, +hn: Nat, kept: Bool) -> Bool:
  Bool.and(kept, gc_ranges_meet(t, tn, h, hn))

# `h + d < h + 1 + d + e`: a start inside a range lies before its end.
def gr_lt_inside(+h: Nat, +d: Nat, +e: Nat) -> {Nat.is_lt(Nat.add(h, d), Nat.add(h, 1n+Nat.add(d, e))) == True{} : Bool}:
  match h:
    case 0n:
      %Equal.sym(Bool, Nat.is_lt(d, 1n+Nat.add(d, e)), Nat.is_le(d, Nat.add(d, e)), L.nat_lt_succ_eq_le(d, Nat.add(d, e))) : {_ == True{} : Bool}
      L.nat_add_le_r(d, e)
    case 1n+hp:
      gr_lt_inside(hp, d, e)

# `h < h + d + 1 + tn`: a range that starts at or after `h` and is not empty ends after `h`.
def gr_lt_after_start(+h: Nat, +d: Nat, +tn: Nat) -> {Nat.is_lt(h, Nat.add(Nat.add(h, d), 1n+tn)) == True{} : Bool}:
  match h:
    case 0n:
      match d:
        case 0n: {==}
        case 1n+dp: {==}
    case 1n+hp:
      gr_lt_after_start(hp, d, tn)

# promise: a workspace tensor that starts inside a kept tensor is refused, however far past the kept tensor's end it reaches.
# harm: the compiler's scores of one layer sit on the context rows of a later layer's K cache and the recipe is let through.
# catches: the start test made strict (Nat.is_lt(h, t) in place of Nat.is_lt(h, Nat.add(t, tn))), which lets through the scores placed at the very start of a K cache
law gc_place_refused_inside:
  for +h: Nat
  for +d: Nat
  for +e: Nat
  for +tn: Nat
  {gc_place_refused(Nat.add(h, d), 1n+tn, h, 1n+Nat.add(d, e), True{}) == True{} : Bool}

def gc_place_refused_inside(h, d, e, tn):
  G.g_bool_and_tt(Nat.is_lt(Nat.add(h, d), Nat.add(h, 1n+Nat.add(d, e))), Nat.is_lt(h, Nat.add(Nat.add(h, d), 1n+tn)), gr_lt_inside(h, d, e), gr_lt_after_start(h, d, tn))

# promise: a workspace tensor that starts before a kept tensor and reaches into it is refused, however little of it lies inside.
# harm: the compiler's scores start just before a K cache, run into its context rows, and the recipe is let through.
# catches: only a start inside the kept tensor counts (Bool.and(Nat.is_le(h, t), Nat.is_lt(t, Nat.add(h, hn))) as the overlap test), which lets through a tensor that begins before the cache
law gc_place_refused_reaching_in:
  for +t: Nat
  for +d: Nat
  for +e: Nat
  for +hn: Nat
  {gc_place_refused(t, 1n+Nat.add(d, e), Nat.add(t, d), 1n+hn, True{}) == True{} : Bool}

def gc_place_refused_reaching_in(t, d, e, hn):
  G.g_bool_and_tt(Nat.is_lt(t, Nat.add(Nat.add(t, d), 1n+hn)), Nat.is_lt(Nat.add(t, d), Nat.add(t, 1n+Nat.add(d, e))), gr_lt_after_start(t, d, hn), gr_lt_inside(t, d, e))

# promise: a workspace tensor is never refused for a tensor the graph did not mark as kept, wherever it lies.
# harm: a recipe whose compiler tensors reuse a buffer that is written in full (the logits) is refused and the load fails.
# catches: the kept mark ignored (gc_place_refused returns gc_ranges_meet(t, tn, h, hn) alone)
law gc_place_refused_not_kept:
  for +t: Nat
  for +tn: Nat
  for +h: Nat
  for +hn: Nat
  {gc_place_refused(t, tn, h, hn, False{}) == False{} : Bool}

def gc_place_refused_not_kept(t, tn, h, hn):
  {==}

# promise: a workspace tensor of no bytes is never refused, wherever its offset lies.
# harm: an empty tensor the compiler records at an offset inside a K cache fails a recipe that writes nothing there.
# catches: the empty-tensor test of the workspace tensor dropped (Nat.is_ge(tn, 0n) in place of Nat.is_gt(tn, 0n))
law gc_place_refused_empty:
  for +t: Nat
  for +h: Nat
  for +hn: Nat
  for +k: Bool
  {gc_place_refused(t, 0n, h, hn, k) == False{} : Bool}

def gc_place_refused_empty(t, h, hn, k):
  G.g_bool_and_false_r(k)

# promise: nothing is refused for a kept tensor of no bytes.
# harm: a kept tensor recorded with no bytes fails every recipe whose workspace starts at its offset.
# catches: the empty-tensor test of the kept tensor dropped (Nat.is_ge(hn, 0n) in place of Nat.is_gt(hn, 0n))
law gc_place_refused_empty_kept:
  for +t: Nat
  for +tn: Nat
  for +h: Nat
  for +k: Bool
  {gc_place_refused(t, tn, h, 0n, k) == False{} : Bool}

def gc_place_refused_empty_kept(t, tn, h, k):
  %Equal.sym(Bool, Bool.and(Nat.is_gt(tn, 0n), False{}), False{}, G.g_bool_and_false_r(Nat.is_gt(tn, 0n))) : {Bool.and(k, Bool.and(_, Bool.and(Nat.is_lt(t, Nat.add(h, 0n)), Nat.is_lt(h, Nat.add(t, tn))))) == False{} : Bool}
  G.g_bool_and_false_r(k)

# promise: a workspace tensor that starts at or past a kept tensor's end is never refused for it.
# harm: a recipe whose workspace merely follows a K cache is refused and the load fails.
# catches: the end test made inclusive (Nat.is_le(t, Nat.add(h, hn)) in place of Nat.is_lt), which counts the first byte past the end as inside
law gc_place_refused_past_end:
  for +h: Nat
  for +hn: Nat
  for +d: Nat
  for +tn: Nat
  for +k: Bool
  {gc_place_refused(Nat.add(Nat.add(h, hn), d), tn, h, hn, k) == False{} : Bool}

def gc_place_refused_past_end(h, hn, d, tn, k):
  %Equal.sym(Bool, Nat.is_lt(Nat.add(Nat.add(h, hn), d), Nat.add(h, hn)), False{}, G.g_nat_lt_add_r_false(Nat.add(h, hn), d)) : {Bool.and(k, Bool.and(Bool.and(Nat.is_gt(tn, 0n), Nat.is_gt(hn, 0n)), Bool.and(_, Nat.is_lt(h, Nat.add(Nat.add(Nat.add(h, hn), d), tn))))) == False{} : Bool}
  %Equal.sym(Bool, Bool.and(Bool.and(Nat.is_gt(tn, 0n), Nat.is_gt(hn, 0n)), False{}), False{}, G.g_bool_and_false_r(Bool.and(Nat.is_gt(tn, 0n), Nat.is_gt(hn, 0n)))) : {Bool.and(k, _) == False{} : Bool}
  G.g_bool_and_false_r(k)

# promise: a workspace tensor that ends at or before a kept tensor's start is never refused for it.
# harm: a recipe whose workspace merely precedes a K cache is refused and the load fails.
# catches: the start test made inclusive (Nat.is_le(h, Nat.add(t, tn)) in place of Nat.is_lt), which counts a tensor that ends where the kept one starts as inside
law gc_place_refused_before_start:
  for +t: Nat
  for +tn: Nat
  for +d: Nat
  for +hn: Nat
  for +k: Bool
  {gc_place_refused(t, tn, Nat.add(Nat.add(t, tn), d), hn, k) == False{} : Bool}

def gc_place_refused_before_start(t, tn, d, hn, k):
  %Equal.sym(Bool, Nat.is_lt(Nat.add(Nat.add(t, tn), d), Nat.add(t, tn)), False{}, G.g_nat_lt_add_r_false(Nat.add(t, tn), d)) : {Bool.and(k, Bool.and(Bool.and(Nat.is_gt(tn, 0n), Nat.is_gt(hn, 0n)), Bool.and(Nat.is_lt(t, Nat.add(Nat.add(Nat.add(t, tn), d), hn)), _))) == False{} : Bool}
  %Equal.sym(Bool, Bool.and(Nat.is_lt(t, Nat.add(Nat.add(Nat.add(t, tn), d), hn)), False{}), False{}, G.g_bool_and_false_r(Nat.is_lt(t, Nat.add(Nat.add(Nat.add(t, tn), d), hn)))) : {Bool.and(k, Bool.and(Bool.and(Nat.is_gt(tn, 0n), Nat.is_gt(hn, 0n)), _)) == False{} : Bool}
  %Equal.sym(Bool, Bool.and(Bool.and(Nat.is_gt(tn, 0n), Nat.is_gt(hn, 0n)), False{}), False{}, G.g_bool_and_false_r(Bool.and(Nat.is_gt(tn, 0n), Nat.is_gt(hn, 0n)))) : {Bool.and(k, _) == False{} : Bool}
  G.g_bool_and_false_r(k)
