# Heap meter ownership: which count a released block credits, and what a reallocated block is
# charged (`src/heap_meter.rs`).
#
# The PDF reader checks the heap a request and each of its documents hold against their caps
# (`pdf_within`, `pdf_budget_fits` in `pdf_bounds.bend`). The allocator counts that heap per
# thread while a metered task runs, in frames that nest (a request's expansion, and one
# document read inside it). Each block allocated while a frame is on is recorded with the
# serial of the frame on top when it was allocated, and with the bytes it was charged:
#   - a release credits a frame only for a block that frame owns: allocated while it was the
#     top frame, or by a frame started inside it that has ended (serials grow with each start,
#     so a frame owns the serials from its own start up to the start of the frame on top of
#     it). A block allocated before the frame started (a request body parsed before the
#     expansion, an enclosing frame's block) never lowers that frame's count;
#   - a reallocation keeps the block's owner, charges every byte it adds, credits no more than
#     the bytes it removes, and never leaves the block charged for more than its size. A block
#     allocated before any frame started is charged only the bytes added under the meter.
#
# The count itself moves only through these functions too: a charge adds a block's bytes, a
# credit takes a released block's charge off (never below zero), a reallocation rebills the block
# from its old charge to its new one, and a frame that ends folds its count into the enclosing
# one. The PDF reader admits or refuses work on that count (`pdf_within`, `pdf_budget_fits`), so
# the count must hold every byte the frame's blocks were charged. The functions that grow it are
# total: on a count past 64 bits the shell keeps the largest count (`u64::MAX`), which every cap
# refuses, so a hostile document can never panic the allocator. A count at the largest may have
# overflowed, so it stays there (`meter_hold`): no later release brings it back under a cap.
#
# The record of the blocks is a table of slots probed one after another (linear probing), read and
# written through raw pointers in Rust. Every index it touches and every size it takes are
# decided here: the slot a probe starts at (`meter_slot`) and the one it visits next
# (`meter_next`) lie inside the table, a removal moves an entry back only along its own probe run
# (`meter_shifts`), the table grows before an insert would leave it without an empty slot
# (`meter_room`), and the capacity it grows to has room for that insert, is larger than the old
# one and stays within a bound (`meter_grow`). The bytes a grown table is charged are its growth
# (`meter_table_grew`). The thread-local frames, the probe loop itself (at most one pass over the
# table) and the peak (only reported) are allocator code in Rust.

import Base
import lemmas.bend as G
import nat_lemmas.bend as L

# ============================================================================
# 1. Decisions
# ============================================================================

# Whether the frame that started with serial `start` owns a block recorded with serial
# `serial`. `later`: a frame started inside this one is still on, with the serial `next`.
def meter_owns(+start: Nat, +serial: Nat, later: Bool, +next: Nat) -> Bool:
  Bool.and(Nat.is_le(start, serial), Bool.or(Bool.not(later), Nat.is_lt(serial, next)))

# The charge of a block of `old` bytes charged `charge` once it is reallocated to `new` bytes:
# what it was charged that the new size still holds, and every byte added.
def meter_regrow(+charge: Nat, +old: Nat, +new: Nat) -> Nat:
  Nat.add(Nat.min(charge, new), Nat.sub(new, old))

# A frame's count `live` once `n` more bytes are charged to it. `None` past 64 bits.
# rusty-bends: total
def meter_charge(+live: Nat, +n: Nat) -> Nat:
  Nat.add(live, n)

# A frame's count `live` once a released block it was charged `n` for is credited: never below
# zero.
def meter_credit(+live: Nat, +n: Nat) -> Nat:
  Nat.sub(live, n)

# A frame's count `live` once one of its blocks, charged `was`, is charged `now` instead (a
# reallocation, `meter_regrow`): the growth charged, the shrinkage credited. `None` past 64 bits.
# rusty-bends: total
def meter_rebill(+live: Nat, +was: Nat, +now: Nat) -> Nat:
  meter_credit(meter_charge(live, now), was)

# The enclosing frame's count `outer` once the frame inside it ends with the count `inner`: the
# blocks the inner frame kept pass to it. `None` past 64 bits.
# rusty-bends: total
def meter_fold(+outer: Nat, +inner: Nat) -> Nat:
  meter_charge(outer, inner)

# `meter_hold` once it is known whether `live` is below the top.
def meter_hold_at(+below: Bool, live: Nat, next: Nat) -> Nat:
  match below:
    case True{}:
      next
    case False{}:
      live

# The count a frame holds once an update (a charge, a credit, a rebill or a fold) takes it from
# `live` to `next`, `top` being the largest count the shell holds: a count that reached it may
# have overflowed (the true count is unknown), so it stays there.
def meter_hold(+top: Nat, +live: Nat, next: Nat) -> Nat:
  meter_hold_at(Nat.is_lt(live, top), live, next)

# The slot a probe for the hash `h` starts at, in a table of `cap` slots.
def meter_slot(+h: Nat, +cap: Nat) -> Nat:
  Nat.mod(h, cap)

# `meter_next` once it is known whether the slot after `i` is inside the table.
def meter_next_at(+more: Bool, i: Nat) -> Nat:
  match more:
    case True{}:
      Nat.add(i, 1n)
    case False{}:
      0n

# The slot a probe visits after slot `i` of a table of `cap` slots: the next one, and the first
# after the last.
def meter_next(+i: Nat, +cap: Nat) -> Nat:
  meter_next_at(Nat.is_lt(Nat.add(i, 1n), cap), i)

# `meter_gap` once it is known whether `to` lies at or after `from`.
def meter_gap_at(+fwd: Bool, +from: Nat, +to: Nat, +cap: Nat) -> Nat:
  match fwd:
    case True{}:
      Nat.sub(to, from)
    case False{}:
      Nat.add(Nat.sub(cap, from), to)

# The probe steps from slot `from` to slot `to` of a table of `cap` slots (wrapping past the last).
def meter_gap(+from: Nat, +to: Nat, +cap: Nat) -> Nat:
  meter_gap_at(Nat.is_le(from, to), from, to, cap)

# Whether a removal that emptied slot `i` moves the entry found at slot `j` (whose probe starts at
# `home`) back into it: when `i` lies on the entry's probe run from `home` to `j`.
def meter_shifts(+home: Nat, +i: Nat, +j: Nat, +cap: Nat) -> Bool:
  Nat.is_le(meter_gap(i, j, cap), meter_gap(home, j, cap))

# The slots a table needs before it records one more block beside the `len` it holds: those
# blocks, and a quarter of the table left empty so probe runs stay short. `None` past 64 bits.
# rusty-bends: total
def meter_need(+len: Nat) -> Nat:
  Nat.add(Nat.add(len, 1n), 1n+Nat.div(Nat.add(len, 1n), 3n))

# Whether a table of `cap` slots holding `len` blocks records one more without growing first.
# `None` past 64 bits (the shell grows, and the growth is refused).
# rusty-bends: total
def meter_room(+len: Nat, +cap: Nat) -> Bool:
  Nat.is_le(meter_need(len), cap)

# The capacity a table of `cap` slots holding `len` blocks grows to: twice as many slots, at
# least 64, and at least what it needs. `None` past 64 bits (the growth is refused).
# rusty-bends: total
def meter_grow(+len: Nat, +cap: Nat) -> Nat:
  Nat.max(Nat.max(Nat.add(cap, cap), 64n), meter_need(len))

# The bytes a frame is charged when the table of `old` bytes is replaced by one of `new` bytes.
def meter_table_grew(+old: Nat, +new: Nat) -> Nat:
  Nat.sub(new, old)

# ============================================================================
# 2. Helper lemmas (erased before Rust codegen)
# ============================================================================

def meter_and_false_l(a: Bool, -b: Bool, h: {a == False{} : Bool}) -> {Bool.and(a, b) == False{} : Bool}:
  match a:
    case False{}:
      {==}
    case True{}:
      L.bool_absurd_tf({Bool.and(True{}, b) == False{} : Bool}, h)

def meter_and_false_r(a: Bool, -b: Bool, h: {b == False{} : Bool}) -> {Bool.and(a, b) == False{} : Bool}:
  match a:
    case False{}:
      {==}
    case True{}:
      h

# `a <= b` and `b < a` never hold together.
def meter_le_not_lt(+a: Nat, +b: Nat, x: Bool, e: {Nat.is_le(a, b) == x : Bool}) -> {Bool.and(x, Nat.is_lt(b, a)) == False{} : Bool}:
  match x:
    case False{}:
      {==}
    case True{}:
      L.nat_le_lt_false(b, a, e)

# `y + 1 + c < y` never holds.
def meter_succ_add_not_lt(+y: Nat, +c: Nat) -> {Nat.is_lt(1n+Nat.add(y, c), y) == False{} : Bool}:
  match y:
    case 0n:
      {==}
    case 1n+yp:
      meter_succ_add_not_lt(yp, c)

# `min(c, n) + y` is never more than `c + y`.
def meter_min_add_not_over(+c: Nat, +n: Nat, +y: Nat) -> {Nat.is_lt(Nat.add(c, y), Nat.add(Nat.min(c, n), y)) == False{} : Bool}:
  match c n:
    case 0n _:
      G.g_nat_lt_irrefl(y)
    case 1n+cp 0n:
      %L.nat_add_comm(y, cp) : {Nat.is_lt(1n+_, y) == False{} : Bool}
      meter_succ_add_not_lt(y, cp)
    case 1n+cp 1n+np:
      meter_min_add_not_over(cp, np, y)

# `n + (l - n)` is never less than `l`.
def meter_credit_floor(+l: Nat, +n: Nat) -> {Nat.is_lt(Nat.add(n, Nat.sub(l, n)), l) == False{} : Bool}:
  match l n:
    case 0n 0n:
      {==}
    case 0n 1n+np:
      {==}
    case 1n+lp 0n:
      G.g_nat_lt_irrefl(lp)
    case 1n+lp 1n+np:
      meter_credit_floor(lp, np)

# `(w + l + n) - w` is `l + n`.
def meter_rebill_cancel(+w: Nat, +l: Nat, +n: Nat) -> {Nat.sub(Nat.add(Nat.add(w, l), n), w) == Nat.add(l, n) : Nat}:
  match w:
    case 0n:
      L.nat_sub_zero_r(Nat.add(l, n))
    case 1n+wp:
      meter_rebill_cancel(wp, l, n)

# The slot after `i` lies inside a table of `1 + c` slots, whichever way the wrap test came out.
def meter_next_lt(+i: Nat, +c: Nat, b: Bool, eb: {Nat.is_lt(Nat.add(i, 1n), 1n+c) == b : Bool}) -> {Nat.is_lt(meter_next_at(b, i), 1n+c) == True{} : Bool}:
  match b:
    case True{}:
      eb
    case False{}:
      {==}

# The slot after `i` is not `i` when it is inside the table.
def meter_next_moves_at(+i: Nat, b: Bool, eb: {b == True{} : Bool}) -> {Nat.is_eq(meter_next_at(b, i), i) == False{} : Bool}:
  match b:
    case True{}:
      G.g_nat_eq_add_succ_false(i, 0n)
    case False{}:
      L.bool_absurd({Nat.is_eq(meter_next_at(False{}, i), i) == False{} : Bool}, eb)

# `x` is below `1 + k + x`.
def meter_lt_above(+x: Nat, +k: Nat) -> {Nat.is_lt(x, Nat.add(1n+k, x)) == True{} : Bool}:
  L.nat_lt_le_trans(x, 1n+x, Nat.add(1n+k, x), L.nat_lt_succ_self(x), L.nat_add_le_l(k, x))

def meter_le_succ_one(+cp: Nat, h: {Nat.is_le(1n+cp, 1n) == True{} : Bool}) -> {Nat.is_le(1n+cp, 1n) == True{} : Bool}:
  match cp:
    case 0n: {==}
    case 1n+cpp:
      L.bool_absurd({Nat.is_le(1n+1n+cpp, 1n) == True{} : Bool}, h)

# `cap - i` is at most one slot when the table ends at or before the slot after `i`.
def meter_sub_succ_le(+cap: Nat, +i: Nat, h: {Nat.is_le(cap, Nat.add(i, 1n)) == True{} : Bool}) -> {Nat.is_le(Nat.sub(cap, i), 1n) == True{} : Bool}:
  match cap i:
    case 0n _:
      {==}
    case 1n+cp 0n:
      meter_le_succ_one(cp, h)
    case 1n+cp 1n+ip:
      meter_sub_succ_le(cp, ip, h)

def meter_gap_next_wrap(+i: Nat, +c: Nat, hle: {Nat.is_le(1n+c, Nat.add(i, 1n)) == True{} : Bool}) -> {Nat.is_le(meter_gap(i, 0n, 1n+c), 1n) == True{} : Bool}:
  match i:
    case 0n: {==}
    case 1n+ip:
      %Equal.sym(Nat, Nat.add(Nat.sub(1n+c, 1n+ip), 0n), Nat.sub(1n+c, 1n+ip), L.nat_add_zero_r(Nat.sub(1n+c, 1n+ip))) : {Nat.is_le(_, 1n) == True{} : Bool}
      meter_sub_succ_le(1n+c, 1n+ip, hle)

# The gap from slot `i` to the slot a probe visits next is at most one slot, whichever way
# the wrap test came out: the next slot along, or the first slot after the last.
def meter_gap_next_at(+i: Nat, +c: Nat, b: Bool, eb: {Nat.is_lt(Nat.add(i, 1n), 1n+c) == b : Bool}) -> {Nat.is_le(meter_gap(i, meter_next_at(b, i), 1n+c), 1n) == True{} : Bool}:
  match b:
    case True{}:
      %Equal.sym(Bool, Nat.is_le(i, Nat.add(i, 1n)), True{}, L.nat_add_le_r(i, 1n)) : {Nat.is_le(meter_gap_at(_, i, Nat.add(i, 1n), 1n+c), 1n) == True{} : Bool}
      %Equal.sym(Nat, Nat.sub(Nat.add(i, 1n), i), 1n, L.nat_add_sub_cancel_l(i, 1n)) : {Nat.is_le(_, 1n) == True{} : Bool}
      L.nat_le_refl(1n)
    case False{}:
      meter_gap_next_wrap(i, c, L.nat_not_lt_imp_le(Nat.add(i, 1n), 1n+c, eb))


# A need of `a + (1 + d)` slots with `d <= a` and `1 <= a` is at most four times `a`:
# the blocks, and the empty quarter, and room to spare.
def meter_need_le_a(+a: Nat, +d: Nat, hd: {Nat.is_le(d, a) == True{} : Bool}, h1: {Nat.is_le(1n, a) == True{} : Bool}) -> {Nat.is_le(Nat.add(a, Nat.add(1n, d)), Nat.add(Nat.add(a, a), Nat.add(a, a))) == True{} : Bool}:
  +hs = L.nat_add_le_mono(1n, 1n, d, a, L.nat_le_refl(1n), hd)
  +hn = L.nat_add_le_mono(a, a, Nat.add(1n, d), Nat.add(1n, a), L.nat_le_refl(a), hs)
  +hn2 = L.nat_le_subst_r(Nat.add(a, Nat.add(1n, d)), Nat.add(a, Nat.add(1n, a)), 1n+Nat.add(a, a), Equal.sym(Nat, 1n+Nat.add(a, a), Nat.add(a, Nat.add(1n, a)), Equal.sym(Nat, Nat.add(a, Nat.add(1n, a)), 1n+Nat.add(a, a), L.nat_add_succ_r(a, a))), hn)
  +h1s = L.nat_le_trans(1n, a, Nat.add(a, a), h1, L.nat_add_le_r(a, a))
  +hf = L.nat_add_le_mono(1n, Nat.add(a, a), Nat.add(a, a), Nat.add(a, a), h1s, L.nat_le_refl(Nat.add(a, a)))
  L.nat_le_trans(Nat.add(a, Nat.add(1n, d)), 1n+Nat.add(a, a), Nat.add(Nat.add(a, a), Nat.add(a, a)), hn2, hf)

# A table whose need fits keeps a slot empty after the insert.
def meter_room_slot(+l: Nat, +c: Nat, b: Bool, eb: {Nat.is_le(meter_need(l), c) == b : Bool}) -> {Bool.and(b, Nat.is_le(c, Nat.add(l, 1n))) == False{} : Bool}:
  match b:
    case False{}:
      {==}
    case True{}:
      +lt = L.nat_lt_le_trans(Nat.add(l, 1n), meter_need(l), c, G.g_nat_lt_add_succ(Nat.add(l, 1n), Nat.div(Nat.add(l, 1n), 3n)), eb)
      L.nat_lt_le_false(Nat.add(l, 1n), c, lt)

# ============================================================================
# 3. Laws
# ============================================================================

# promise: a frame never owns a block recorded before it started, so releasing memory allocated before the meter (or by an enclosing frame) never lowers its count.
# harm: a request could free its own body's buffers to cancel the heap its documents hold and keep more than its cap.
# catches: the start bound dropped (Nat.is_le(start, serial) replaced by True{})
law meter_owns_earlier_refused:
  for +s: Nat
  for +d: Nat
  for later: Bool
  for +next: Nat
  {meter_owns(Nat.add(s, 1n+d), s, later, next) == False{} : Bool}

def meter_owns_earlier_refused(s, d, later, next):
  meter_and_false_l(Nat.is_le(Nat.add(s, 1n+d), s), Bool.or(Bool.not(later), Nat.is_lt(s, next)), G.g_nat_le_add_succ_false(s, d))

# promise: while a frame started inside another is on, the outer frame never owns a block recorded by the inner one.
# harm: a release inside a document read could credit the request's count for the read's own block and let the two counts drift apart.
# catches: the later frame ignored (Bool.or(Bool.not(later), ...) replaced by True{})
law meter_owns_later_refused:
  for +start: Nat
  for +next: Nat
  for +d: Nat
  {meter_owns(start, Nat.add(next, d), True{}, next) == False{} : Bool}

def meter_owns_later_refused(start, next, d):
  meter_and_false_r(Nat.is_le(start, Nat.add(next, d)), Nat.is_lt(Nat.add(next, d), next), G.g_nat_lt_add_r_false(next, d))

# promise: the top frame owns every block recorded since it started.
# catches: ownership refused for every block (the body replaced by False{})
law meter_owns_own_block:
  for +s: Nat
  for +d: Nat
  for +next: Nat
  {meter_owns(s, Nat.add(s, d), False{}, next) == True{} : Bool}

def meter_owns_own_block(s, d, next):
  G.g_bool_and_tt(Nat.is_le(s, Nat.add(s, d)), True{}, L.nat_add_le_r(s, d), {==})

# promise: a frame with another frame on top of it owns the blocks recorded between its own start and that frame's start.
# catches: the comparison with the next frame's start reversed (Nat.is_lt(serial, next) replaced by Nat.is_lt(next, serial))
law meter_owns_before_next:
  for +s: Nat
  for +d: Nat
  for +e: Nat
  {meter_owns(s, Nat.add(s, d), True{}, Nat.add(Nat.add(s, d), 1n+e)) == True{} : Bool}

def meter_owns_before_next(s, d, e):
  G.g_bool_and_tt(Nat.is_le(s, Nat.add(s, d)), Nat.is_lt(Nat.add(s, d), Nat.add(Nat.add(s, d), 1n+e)), L.nat_add_le_r(s, d), G.g_nat_lt_add_succ(Nat.add(s, d), e))

# promise: a reallocated block is never charged for more bytes than its new size, when it was charged no more than its old size.
# harm: a charge above the block's size would later be credited against blocks the frame still holds.
# catches: growth charged at the new size (Nat.sub(new, old) replaced by new)
law meter_regrow_inside:
  for +c: Nat
  for +o: Nat
  for +n: Nat
  {Bool.and(Nat.is_le(c, o), Nat.is_lt(n, meter_regrow(c, o, n))) == False{} : Bool}

def meter_regrow_inside(c, o, n):
  match c o n:
    case 0n _ _:
      meter_and_false_r(Nat.is_le(0n, o), Nat.is_lt(n, Nat.sub(n, o)), L.nat_le_lt_false(n, Nat.sub(n, o), G.g_nat_sub_le_self(n, o)))
    case 1n+cp 0n _:
      {==}
    case 1n+cp 1n+op 0n:
      G.g_bool_and_false_r(Nat.is_le(cp, op))
    case 1n+cp 1n+op 1n+np:
      meter_regrow_inside(cp, op, np)

# promise: a reallocation charges every byte it adds and credits no more than the bytes it removes (new charge plus bytes removed is at least old charge plus bytes added).
# harm: growing a block under the meter without charging the growth, or shrinking it to credit more than it gave back, would let a document hold heap its count does not show.
# catches: growth not charged (Nat.add(Nat.min(charge, new), Nat.sub(new, old)) replaced by Nat.min(charge, new))
law meter_regrow_charges:
  for +c: Nat
  for +o: Nat
  for +n: Nat
  {Bool.and(Nat.is_le(c, o), Nat.is_lt(Nat.add(meter_regrow(c, o, n), Nat.sub(o, n)), Nat.add(c, Nat.sub(n, o)))) == False{} : Bool}

def meter_regrow_charges(c, o, n):
  match c o n:
    case 0n _ _:
      meter_and_false_r(Nat.is_le(0n, o), Nat.is_lt(Nat.add(Nat.sub(n, o), Nat.sub(o, n)), Nat.sub(n, o)), G.g_nat_lt_add_r_false(Nat.sub(n, o), Nat.sub(o, n)))
    case 1n+cp 0n _:
      {==}
    case 1n+cp 1n+op 0n:
      %Equal.sym(Nat, Nat.add(cp, 0n), cp, L.nat_add_zero_r(cp)) : {Bool.and(Nat.is_le(cp, op), Nat.is_lt(op, _)) == False{} : Bool}
      meter_le_not_lt(cp, op, Nat.is_le(cp, op), {==})
    case 1n+cp 1n+op 1n+np:
      meter_regrow_charges(cp, op, np)

# promise: a reallocation never charges more than the block was charged plus the bytes it adds.
# harm: a block allocated before the meter would be charged its whole size when it grows, and a request refused for memory it never allocated.
# catches: the block charged its whole new size (the body replaced by new)
law meter_regrow_no_overcharge:
  for +c: Nat
  for +o: Nat
  for +n: Nat
  {Nat.is_lt(Nat.add(c, Nat.sub(n, o)), meter_regrow(c, o, n)) == False{} : Bool}

def meter_regrow_no_overcharge(c, o, n):
  meter_min_add_not_over(c, n, Nat.sub(n, o))

# promise: a charge followed by the credit of the same bytes leaves a frame's count as it was.
# harm: a count that drifts on every allocate-and-release pair would refuse a document for heap it gave back, or admit one past its cap.
# catches: the credit subtracts twice (meter_credit returning Nat.sub(Nat.sub(live, n), n))
law meter_charge_credit_conserved:
  for +l: Nat
  for +n: Nat
  {meter_credit(meter_charge(l, n), n) == l : Nat}

def meter_charge_credit_conserved(l, n):
  L.nat_add_sub_cancel_r(l, n)

# promise: a charge never leaves a frame's count below what it held plus the bytes charged.
# harm: an undercounted allocation lets a document hold heap past its cap without being refused.
# catches: add replaced by max (meter_charge returning Nat.max(live, n))
law meter_charge_counts_all:
  for +l: Nat
  for +n: Nat
  {Nat.is_lt(meter_charge(l, n), Nat.add(l, n)) == False{} : Bool}

def meter_charge_counts_all(l, n):
  G.g_nat_lt_irrefl(Nat.add(l, n))

# promise: a credit never raises a frame's count.
# catches: the credit adds (Nat.sub(live, n) replaced by Nat.add(live, n))
law meter_credit_never_raises:
  for +l: Nat
  for +n: Nat
  {Nat.is_lt(l, meter_credit(l, n)) == False{} : Bool}

def meter_credit_never_raises(l, n):
  L.nat_le_lt_false(l, Nat.sub(l, n), G.g_nat_sub_le_self(l, n))

# promise: a credit takes no more than the released block's charge off a frame's count.
# harm: a release that credits more than the block was charged would cancel heap the frame still holds and admit work past its cap.
# catches: the credit subtracts twice (meter_credit returning Nat.sub(Nat.sub(live, n), n))
law meter_credit_at_most_charge:
  for +l: Nat
  for +n: Nat
  {Nat.is_lt(Nat.add(n, meter_credit(l, n)), l) == False{} : Bool}

def meter_credit_at_most_charge(l, n):
  meter_credit_floor(l, n)

# promise: a frame holding a block charged w plus l other bytes holds l plus the block's new charge once the block is rebilled.
# harm: a reallocation that does not charge its growth, or credits more than it shrank, lets a document hold heap its count does not show.
# catches: the shrinkage not credited (meter_rebill returning meter_charge(live, Nat.sub(now, was)))
law meter_rebill_conserved:
  for +w: Nat
  for +l: Nat
  for +n: Nat
  {meter_rebill(Nat.add(w, l), w, n) == Nat.add(l, n) : Nat}

def meter_rebill_conserved(w, l, n):
  meter_rebill_cancel(w, l, n)

# promise: when a frame ends, the enclosing frame's count gains the whole count of the frame that ended.
# harm: the blocks a document read kept would leave the request's count, and the request could hold heap past its cap.
# catches: the fold drops the inner count (meter_fold returning outer)
law meter_fold_keeps_sum:
  for +o: Nat
  for +i: Nat
  {meter_fold(o, i) == Nat.add(o, i) : Nat}

def meter_fold_keeps_sum(o, i):
  {==}

# promise: a count at the largest the shell holds (one that may have overflowed) never falls below it, whatever update follows.
# harm: a count kept at the largest after an overflow would fall under the cap on later releases while the frame holds more than it shows.
# catches: the top ignored (meter_hold returning next)
law meter_hold_keeps_top:
  for +t: Nat
  for +d: Nat
  for x: Nat
  {Nat.is_lt(meter_hold(t, Nat.add(t, d), x), t) == False{} : Bool}

def meter_hold_keeps_top(t, d, x):
  %Equal.sym(Bool, Nat.is_lt(Nat.add(t, d), t), False{}, G.g_nat_lt_add_r_false(t, d)) : {Nat.is_lt(meter_hold_at(_, Nat.add(t, d), x), t) == False{} : Bool}
  G.g_nat_lt_add_r_false(t, d)

# promise: a count held at the largest the shell holds never grows past it, whatever update follows.
# harm: a held count that kept growing would overflow inside the allocator's hook and abort the server.
# catches: a held count still charged (meter_hold returning live + 1 when held)
law meter_hold_top_never_grows:
  for +t: Nat
  for +d: Nat
  for x: Nat
  {Nat.is_le(meter_hold(t, Nat.add(t, d), x), Nat.add(t, d)) == True{} : Bool}

def meter_hold_top_never_grows(t, d, x):
  %Equal.sym(Bool, Nat.is_lt(Nat.add(t, d), t), False{}, G.g_nat_lt_add_r_false(t, d)) : {Nat.is_le(meter_hold_at(_, Nat.add(t, d), x), Nat.add(t, d)) == True{} : Bool}
  L.nat_le_refl(Nat.add(t, d))

# promise: below the largest count the shell holds, an update lands as the charge, credit, rebill or fold computed it.
# harm: a held count below the top would ignore releases and refuse documents for heap they gave back.
# catches: the update dropped (meter_hold returning live)
law meter_hold_below_top:
  for +l: Nat
  for +d: Nat
  for x: Nat
  {meter_hold(Nat.add(l, 1n+d), l, x) == x : Nat}

def meter_hold_below_top(l, d, x):
  %Equal.sym(Bool, Nat.is_lt(l, Nat.add(l, 1n+d)), True{}, G.g_nat_lt_add_succ(l, d)) : {meter_hold_at(_, l, x) == x : Nat}
  {==}

# promise: the slot a probe starts at lies inside the table, for every hash and every nonzero capacity.
# harm: a start slot past the table's end would read and write allocator memory outside it.
# catches: the slot taken modulo one slot more than the table holds (Nat.mod(h, cap) replaced by Nat.mod(h, Nat.add(cap, 1n)))
law meter_slot_in_range:
  for +h: Nat
  for +c: Nat
  {Nat.is_lt(meter_slot(h, 1n+c), 1n+c) == True{} : Bool}

def meter_slot_in_range(h, c):
  L.nat_mod_lt(h, c)

# promise: the slot a probe visits next lies inside the table, from any slot of any nonzero capacity, so every probe run stays inside it.
# harm: a probe stepping past the last slot would read and write allocator memory outside the table.
# catches: the wrap one slot late (Nat.is_lt(Nat.add(i, 1n), cap) replaced by Nat.is_le(Nat.add(i, 1n), cap))
law meter_next_in_range:
  for +i: Nat
  for +c: Nat
  {Nat.is_lt(meter_next(i, 1n+c), 1n+c) == True{} : Bool}

def meter_next_in_range(i, c):
  meter_next_lt(i, c, Nat.is_lt(Nat.add(i, 1n), 1n+c), {==})

# promise: from any slot before the last, a probe moves on to another slot.
# catches: the probe stays put (meter_next returning i)
law meter_next_moves:
  for +i: Nat
  for +c: Nat
  {Nat.is_eq(meter_next(i, Nat.add(Nat.add(i, 1n), 1n+c)), i) == False{} : Bool}

def meter_next_moves(i, c):
  meter_next_moves_at(i, Nat.is_lt(Nat.add(i, 1n), Nat.add(Nat.add(i, 1n), 1n+c)), G.g_nat_lt_add_succ(Nat.add(i, 1n), c))

# promise: a probe steps one slot at a time: the gap from any slot to the slot it visits next is at most one
# harm: a probe that skipped a slot could pass the empty slot a removal relies on, and the backward shift would leave an entry off its probe run
# catches: the probe steps two slots (meter_next_at returning Nat.add(i, 2n) inside the table)
law meter_next_one_step:
  for +i: Nat
  for +c: Nat
  {Nat.is_le(meter_gap(i, meter_next(i, 1n+c), 1n+c), 1n) == True{} : Bool}

def meter_next_one_step(i, c):
  meter_gap_next_at(i, c, Nat.is_lt(Nat.add(i, 1n), 1n+c), {==})

# promise: a removal never moves an entry into a slot before the one its probe starts at, when the entry's probe run does not wrap.
# harm: an entry moved off its probe run is never found again, and its block's release credits nothing.
# catches: the comparison reversed (Nat.is_le(meter_gap(i, j, cap), meter_gap(home, j, cap)) replaced by Nat.is_le(meter_gap(home, j, cap), meter_gap(i, j, cap)))
law meter_shifts_keeps_run_start:
  for +i: Nat
  for +d: Nat
  for +e: Nat
  for +cap: Nat
  {meter_shifts(Nat.add(i, 1n+d), i, Nat.add(Nat.add(i, 1n+d), e), cap) == False{} : Bool}

def meter_shifts_keeps_run_start(i, d, e, cap):
  %Equal.sym(Bool, Nat.is_le(i, Nat.add(Nat.add(i, 1n+d), e)), True{}, L.nat_le_add_add(i, 1n+d, e)) : {Nat.is_le(meter_gap_at(_, i, Nat.add(Nat.add(i, 1n+d), e), cap), meter_gap(Nat.add(i, 1n+d), Nat.add(Nat.add(i, 1n+d), e), cap)) == False{} : Bool}
  %Equal.sym(Bool, Nat.is_le(Nat.add(i, 1n+d), Nat.add(Nat.add(i, 1n+d), e)), True{}, L.nat_add_le_r(Nat.add(i, 1n+d), e)) : {Nat.is_le(Nat.sub(Nat.add(Nat.add(i, 1n+d), e), i), meter_gap_at(_, Nat.add(i, 1n+d), Nat.add(Nat.add(i, 1n+d), e), cap)) == False{} : Bool}
  %Equal.sym(Nat, Nat.sub(Nat.add(Nat.add(i, 1n+d), e), Nat.add(i, 1n+d)), e, L.nat_add_sub_cancel_l(Nat.add(i, 1n+d), e)) : {Nat.is_le(Nat.sub(Nat.add(Nat.add(i, 1n+d), e), i), _) == False{} : Bool}
  %Equal.sym(Nat, Nat.add(Nat.add(i, 1n+d), e), Nat.add(i, Nat.add(1n+d, e)), L.nat_add_assoc(i, 1n+d, e)) : {Nat.is_le(Nat.sub(_, i), e) == False{} : Bool}
  %Equal.sym(Nat, Nat.sub(Nat.add(i, Nat.add(1n+d, e)), i), Nat.add(1n+d, e), L.nat_add_sub_cancel_l(i, Nat.add(1n+d, e))) : {Nat.is_le(_, e) == False{} : Bool}
  L.nat_lt_le_false(e, Nat.add(1n+d, e), meter_lt_above(e, d))

# promise: a removal never moves an entry into a slot past the one it was found at, when the entry's probe run does not wrap.
# harm: an entry moved off its probe run is never found again, and its block's release credits nothing.
# catches: the wrapped gap taken without the wrap (Nat.add(Nat.sub(cap, from), to) replaced by Nat.sub(to, from))
law meter_shifts_keeps_run_end:
  for +h: Nat
  for +d: Nat
  for +e: Nat
  for +f: Nat
  {meter_shifts(h, Nat.add(Nat.add(h, d), 1n+e), Nat.add(h, d), Nat.add(Nat.add(Nat.add(h, d), 1n+e), 1n+f)) == False{} : Bool}

def meter_shifts_keeps_run_end(h, d, e, f):
  %Equal.sym(Bool, Nat.is_le(Nat.add(Nat.add(h, d), 1n+e), Nat.add(h, d)), False{}, G.g_nat_le_add_succ_false(Nat.add(h, d), e)) : {Nat.is_le(meter_gap_at(_, Nat.add(Nat.add(h, d), 1n+e), Nat.add(h, d), Nat.add(Nat.add(Nat.add(h, d), 1n+e), 1n+f)), meter_gap(h, Nat.add(h, d), Nat.add(Nat.add(Nat.add(h, d), 1n+e), 1n+f))) == False{} : Bool}
  %Equal.sym(Bool, Nat.is_le(h, Nat.add(h, d)), True{}, L.nat_add_le_r(h, d)) : {Nat.is_le(Nat.add(Nat.sub(Nat.add(Nat.add(Nat.add(h, d), 1n+e), 1n+f), Nat.add(Nat.add(h, d), 1n+e)), Nat.add(h, d)), meter_gap_at(_, h, Nat.add(h, d), Nat.add(Nat.add(Nat.add(h, d), 1n+e), 1n+f))) == False{} : Bool}
  %Equal.sym(Nat, Nat.sub(Nat.add(h, d), h), d, L.nat_add_sub_cancel_l(h, d)) : {Nat.is_le(Nat.add(Nat.sub(Nat.add(Nat.add(Nat.add(h, d), 1n+e), 1n+f), Nat.add(Nat.add(h, d), 1n+e)), Nat.add(h, d)), _) == False{} : Bool}
  %Equal.sym(Nat, Nat.sub(Nat.add(Nat.add(Nat.add(h, d), 1n+e), 1n+f), Nat.add(Nat.add(h, d), 1n+e)), 1n+f, L.nat_add_sub_cancel_l(Nat.add(Nat.add(h, d), 1n+e), 1n+f)) : {Nat.is_le(Nat.add(_, Nat.add(h, d)), d) == False{} : Bool}
  +lt = L.nat_le_lt_trans(d, Nat.add(h, d), Nat.add(1n+f, Nat.add(h, d)), L.nat_add_le_l(h, d), meter_lt_above(Nat.add(h, d), f))
  L.nat_lt_le_false(d, Nat.add(1n+f, Nat.add(h, d)), lt)

# promise: a removal never moves an entry whose probe run wraps past the table's end into a slot before the one its probe starts at.
# harm: an entry moved off its probe run is never found again, and its block's release credits nothing.
# catches: the wrapped gap added instead of measured (Nat.add(Nat.sub(cap, from), to) replaced by Nat.add(Nat.add(cap, from), to))
law meter_shifts_keeps_wrapped_run:
  for +j: Nat
  for +d: Nat
  for +e: Nat
  for +f: Nat
  {meter_shifts(Nat.add(Nat.add(j, 1n+d), 1n+e), Nat.add(j, 1n+d), j, Nat.add(Nat.add(Nat.add(j, 1n+d), 1n+e), 1n+f)) == False{} : Bool}

def meter_shifts_keeps_wrapped_run(j, d, e, f):
  +hj = L.nat_lt_le_false(j, Nat.add(Nat.add(j, 1n+d), 1n+e), L.nat_lt_le_trans(j, Nat.add(j, 1n+d), Nat.add(Nat.add(j, 1n+d), 1n+e), G.g_nat_lt_add_succ(j, d), L.nat_add_le_r(Nat.add(j, 1n+d), 1n+e)))
  %Equal.sym(Bool, Nat.is_le(Nat.add(j, 1n+d), j), False{}, G.g_nat_le_add_succ_false(j, d)) : {Nat.is_le(meter_gap_at(_, Nat.add(j, 1n+d), j, Nat.add(Nat.add(Nat.add(j, 1n+d), 1n+e), 1n+f)), meter_gap(Nat.add(Nat.add(j, 1n+d), 1n+e), j, Nat.add(Nat.add(Nat.add(j, 1n+d), 1n+e), 1n+f))) == False{} : Bool}
  %Equal.sym(Bool, Nat.is_le(Nat.add(Nat.add(j, 1n+d), 1n+e), j), False{}, hj) : {Nat.is_le(Nat.add(Nat.sub(Nat.add(Nat.add(Nat.add(j, 1n+d), 1n+e), 1n+f), Nat.add(j, 1n+d)), j), meter_gap_at(_, Nat.add(Nat.add(j, 1n+d), 1n+e), j, Nat.add(Nat.add(Nat.add(j, 1n+d), 1n+e), 1n+f))) == False{} : Bool}
  %Equal.sym(Nat, Nat.sub(Nat.add(Nat.add(Nat.add(j, 1n+d), 1n+e), 1n+f), Nat.add(Nat.add(j, 1n+d), 1n+e)), 1n+f, L.nat_add_sub_cancel_l(Nat.add(Nat.add(j, 1n+d), 1n+e), 1n+f)) : {Nat.is_le(Nat.add(Nat.sub(Nat.add(Nat.add(Nat.add(j, 1n+d), 1n+e), 1n+f), Nat.add(j, 1n+d)), j), Nat.add(_, j)) == False{} : Bool}
  %Equal.sym(Nat, Nat.add(Nat.add(Nat.add(j, 1n+d), 1n+e), 1n+f), Nat.add(Nat.add(j, 1n+d), Nat.add(1n+e, 1n+f)), L.nat_add_assoc(Nat.add(j, 1n+d), 1n+e, 1n+f)) : {Nat.is_le(Nat.add(Nat.sub(_, Nat.add(j, 1n+d)), j), Nat.add(1n+f, j)) == False{} : Bool}
  %Equal.sym(Nat, Nat.sub(Nat.add(Nat.add(j, 1n+d), Nat.add(1n+e, 1n+f)), Nat.add(j, 1n+d)), Nat.add(1n+e, 1n+f), L.nat_add_sub_cancel_l(Nat.add(j, 1n+d), Nat.add(1n+e, 1n+f))) : {Nat.is_le(Nat.add(_, j), Nat.add(1n+f, j)) == False{} : Bool}
  +lt = L.nat_lt_subst_r(Nat.add(1n+f, j), Nat.add(1n+e, Nat.add(1n+f, j)), Nat.add(Nat.add(1n+e, 1n+f), j), Equal.sym(Nat, Nat.add(Nat.add(1n+e, 1n+f), j), Nat.add(1n+e, Nat.add(1n+f, j)), L.nat_add_assoc(1n+e, 1n+f, j)), meter_lt_above(Nat.add(1n+f, j), e))
  L.nat_lt_le_false(Nat.add(1n+f, j), Nat.add(Nat.add(1n+e, 1n+f), j), lt)

# promise: a removal moves back an entry whose probe run, not wrapping, passes the slot it emptied.
# catches: the comparison made strict (Nat.is_le replaced by Nat.is_lt in meter_shifts)
law meter_shifts_along_run:
  for +h: Nat
  for +d: Nat
  for +e: Nat
  for +cap: Nat
  {meter_shifts(h, Nat.add(h, d), Nat.add(Nat.add(h, d), 1n+e), cap) == True{} : Bool}

def meter_shifts_along_run(h, d, e, cap):
  %Equal.sym(Bool, Nat.is_le(Nat.add(h, d), Nat.add(Nat.add(h, d), 1n+e)), True{}, L.nat_add_le_r(Nat.add(h, d), 1n+e)) : {Nat.is_le(meter_gap_at(_, Nat.add(h, d), Nat.add(Nat.add(h, d), 1n+e), cap), meter_gap(h, Nat.add(Nat.add(h, d), 1n+e), cap)) == True{} : Bool}
  %Equal.sym(Bool, Nat.is_le(h, Nat.add(Nat.add(h, d), 1n+e)), True{}, L.nat_le_add_add(h, d, 1n+e)) : {Nat.is_le(Nat.sub(Nat.add(Nat.add(h, d), 1n+e), Nat.add(h, d)), meter_gap_at(_, h, Nat.add(Nat.add(h, d), 1n+e), cap)) == True{} : Bool}
  %Equal.sym(Nat, Nat.sub(Nat.add(Nat.add(h, d), 1n+e), Nat.add(h, d)), 1n+e, L.nat_add_sub_cancel_l(Nat.add(h, d), 1n+e)) : {Nat.is_le(_, Nat.sub(Nat.add(Nat.add(h, d), 1n+e), h)) == True{} : Bool}
  %Equal.sym(Nat, Nat.add(Nat.add(h, d), 1n+e), Nat.add(h, Nat.add(d, 1n+e)), L.nat_add_assoc(h, d, 1n+e)) : {Nat.is_le(1n+e, Nat.sub(_, h)) == True{} : Bool}
  %Equal.sym(Nat, Nat.sub(Nat.add(h, Nat.add(d, 1n+e)), h), Nat.add(d, 1n+e), L.nat_add_sub_cancel_l(h, Nat.add(d, 1n+e))) : {Nat.is_le(1n+e, _) == True{} : Bool}
  L.nat_add_le_l(d, 1n+e)

# promise: a removal moves back an entry whose probe run wraps past the table's end and passes the slot it emptied before the end.
# harm: an entry left behind the emptied slot is never found again, and its block's release credits nothing.
# catches: wrapped runs never shifted (meter_shifts returning Bool.and(Nat.is_le(home, i), Nat.is_lt(i, j)))
law meter_shifts_across_end:
  for +i: Nat
  for +d: Nat
  for +e: Nat
  for +f: Nat
  {meter_shifts(Nat.add(Nat.add(i, 1n+d), 1n+e), i, Nat.add(i, 1n+d), Nat.add(Nat.add(Nat.add(i, 1n+d), 1n+e), 1n+f)) == True{} : Bool}

def meter_shifts_across_end(i, d, e, f):
  %Equal.sym(Bool, Nat.is_le(i, Nat.add(i, 1n+d)), True{}, L.nat_add_le_r(i, 1n+d)) : {Nat.is_le(meter_gap_at(_, i, Nat.add(i, 1n+d), Nat.add(Nat.add(Nat.add(i, 1n+d), 1n+e), 1n+f)), meter_gap(Nat.add(Nat.add(i, 1n+d), 1n+e), Nat.add(i, 1n+d), Nat.add(Nat.add(Nat.add(i, 1n+d), 1n+e), 1n+f))) == True{} : Bool}
  %Equal.sym(Bool, Nat.is_le(Nat.add(Nat.add(i, 1n+d), 1n+e), Nat.add(i, 1n+d)), False{}, G.g_nat_le_add_succ_false(Nat.add(i, 1n+d), e)) : {Nat.is_le(Nat.sub(Nat.add(i, 1n+d), i), meter_gap_at(_, Nat.add(Nat.add(i, 1n+d), 1n+e), Nat.add(i, 1n+d), Nat.add(Nat.add(Nat.add(i, 1n+d), 1n+e), 1n+f))) == True{} : Bool}
  %Equal.sym(Nat, Nat.sub(Nat.add(i, 1n+d), i), 1n+d, L.nat_add_sub_cancel_l(i, 1n+d)) : {Nat.is_le(_, Nat.add(Nat.sub(Nat.add(Nat.add(Nat.add(i, 1n+d), 1n+e), 1n+f), Nat.add(Nat.add(i, 1n+d), 1n+e)), Nat.add(i, 1n+d))) == True{} : Bool}
  %Equal.sym(Nat, Nat.sub(Nat.add(Nat.add(Nat.add(i, 1n+d), 1n+e), 1n+f), Nat.add(Nat.add(i, 1n+d), 1n+e)), 1n+f, L.nat_add_sub_cancel_l(Nat.add(Nat.add(i, 1n+d), 1n+e), 1n+f)) : {Nat.is_le(1n+d, Nat.add(_, Nat.add(i, 1n+d))) == True{} : Bool}
  L.nat_le_trans(1n+d, Nat.add(i, 1n+d), Nat.add(1n+f, Nat.add(i, 1n+d)), L.nat_add_le_l(i, 1n+d), L.nat_add_le_l(1n+f, Nat.add(i, 1n+d)))

# promise: a removal moves back an entry found past the table's end whose probe run starts at or before the slot it emptied.
# harm: an entry left behind the emptied slot is never found again, and its block's release credits nothing.
# catches: wrapped runs never shifted (meter_shifts returning Bool.and(Nat.is_le(home, i), Nat.is_lt(i, j)))
law meter_shifts_wrapped_along_run:
  for +j: Nat
  for +d: Nat
  for +e: Nat
  for +f: Nat
  {meter_shifts(Nat.add(j, 1n+d), Nat.add(Nat.add(j, 1n+d), e), j, Nat.add(Nat.add(Nat.add(j, 1n+d), e), 1n+f)) == True{} : Bool}

def meter_shifts_wrapped_along_run(j, d, e, f):
  +hi = L.nat_lt_le_false(j, Nat.add(Nat.add(j, 1n+d), e), L.nat_lt_le_trans(j, Nat.add(j, 1n+d), Nat.add(Nat.add(j, 1n+d), e), G.g_nat_lt_add_succ(j, d), L.nat_add_le_r(Nat.add(j, 1n+d), e)))
  %Equal.sym(Bool, Nat.is_le(Nat.add(Nat.add(j, 1n+d), e), j), False{}, hi) : {Nat.is_le(meter_gap_at(_, Nat.add(Nat.add(j, 1n+d), e), j, Nat.add(Nat.add(Nat.add(j, 1n+d), e), 1n+f)), meter_gap(Nat.add(j, 1n+d), j, Nat.add(Nat.add(Nat.add(j, 1n+d), e), 1n+f))) == True{} : Bool}
  %Equal.sym(Bool, Nat.is_le(Nat.add(j, 1n+d), j), False{}, G.g_nat_le_add_succ_false(j, d)) : {Nat.is_le(Nat.add(Nat.sub(Nat.add(Nat.add(Nat.add(j, 1n+d), e), 1n+f), Nat.add(Nat.add(j, 1n+d), e)), j), meter_gap_at(_, Nat.add(j, 1n+d), j, Nat.add(Nat.add(Nat.add(j, 1n+d), e), 1n+f))) == True{} : Bool}
  %Equal.sym(Nat, Nat.sub(Nat.add(Nat.add(Nat.add(j, 1n+d), e), 1n+f), Nat.add(Nat.add(j, 1n+d), e)), 1n+f, L.nat_add_sub_cancel_l(Nat.add(Nat.add(j, 1n+d), e), 1n+f)) : {Nat.is_le(Nat.add(_, j), Nat.add(Nat.sub(Nat.add(Nat.add(Nat.add(j, 1n+d), e), 1n+f), Nat.add(j, 1n+d)), j)) == True{} : Bool}
  %Equal.sym(Nat, Nat.add(Nat.add(Nat.add(j, 1n+d), e), 1n+f), Nat.add(Nat.add(j, 1n+d), Nat.add(e, 1n+f)), L.nat_add_assoc(Nat.add(j, 1n+d), e, 1n+f)) : {Nat.is_le(Nat.add(1n+f, j), Nat.add(Nat.sub(_, Nat.add(j, 1n+d)), j)) == True{} : Bool}
  %Equal.sym(Nat, Nat.sub(Nat.add(Nat.add(j, 1n+d), Nat.add(e, 1n+f)), Nat.add(j, 1n+d)), Nat.add(e, 1n+f), L.nat_add_sub_cancel_l(Nat.add(j, 1n+d), Nat.add(e, 1n+f))) : {Nat.is_le(Nat.add(1n+f, j), Nat.add(_, j)) == True{} : Bool}
  %Equal.sym(Nat, Nat.add(Nat.add(e, 1n+f), j), Nat.add(e, Nat.add(1n+f, j)), L.nat_add_assoc(e, 1n+f, j)) : {Nat.is_le(Nat.add(1n+f, j), _) == True{} : Bool}
  L.nat_add_le_l(e, Nat.add(1n+f, j))

# promise: a table with room for one more block keeps at least one slot empty after recording it, so every probe for a missing block ends at an empty slot.
# harm: a full table would leave a probe for a block it does not hold with no empty slot to stop at.
# catches: the empty quarter dropped (meter_need returning Nat.add(len, 1n))
law meter_room_leaves_a_slot:
  for +l: Nat
  for +c: Nat
  {Bool.and(meter_room(l, c), Nat.is_le(c, Nat.add(l, 1n))) == False{} : Bool}

def meter_room_leaves_a_slot(l, c):
  meter_room_slot(l, c, Nat.is_le(meter_need(l), c), {==})

# promise: a table of at least the slots it needs has room for one more block.
# catches: room always refused (meter_room returning False{})
law meter_room_granted:
  for +l: Nat
  for +e: Nat
  {meter_room(l, Nat.add(meter_need(l), e)) == True{} : Bool}

def meter_room_granted(l, e):
  L.nat_add_le_r(meter_need(l), e)

# promise: the slots a table needs for one more block are at most four times the blocks it holds plus one (4 * (l + 1), written as adds as in meter_grow_within)
# harm: a need that grew with the square of the blocks would charge a document for slots it never uses and refuse it long before its heap cap
# catches: meter_need returning Nat.mul(Nat.add(len, 1n), Nat.add(len, 1n)) (the need squared)
law meter_need_within:
  for +l: Nat
  {Nat.is_le(meter_need(l), Nat.add(Nat.add(Nat.add(l, 1n), Nat.add(l, 1n)), Nat.add(Nat.add(l, 1n), Nat.add(l, 1n)))) == True{} : Bool}

def meter_need_within(l):
  match l:
    case 0n:
      meter_need_le_a(Nat.add(0n, 1n), Nat.div(Nat.add(0n, 1n), 3n), G.g_nat_div_le(Nat.add(0n, 1n), 2n), {==})
    case 1n+lp:
      meter_need_le_a(Nat.add(1n+lp, 1n), Nat.div(Nat.add(1n+lp, 1n), 3n), G.g_nat_div_le(Nat.add(1n+lp, 1n), 2n), L.nat_le_zero(Nat.add(lp, 1n)))

# promise: a table grown for an insert has room for it.
# harm: a table grown too little would take the insert with no empty slot left.
# catches: the need ignored (meter_grow returning Nat.max(Nat.add(cap, cap), 64n))
law meter_grow_has_room:
  for +l: Nat
  for +c: Nat
  {meter_room(l, meter_grow(l, c)) == True{} : Bool}

def meter_grow_has_room(l, c):
  L.nat_max_ge_r(Nat.max(Nat.add(c, c), 64n), meter_need(l))

# promise: a table that grows ends with more slots than it had.
# catches: the old capacity kept (meter_grow returning Nat.max(cap, meter_need(len)))
law meter_grow_grows:
  for +l: Nat
  for +c: Nat
  {Nat.is_lt(c, meter_grow(l, c)) == True{} : Bool}

def meter_grow_grows(l, c):
  match c:
    case 0n:
      L.nat_lt_le_trans(0n, Nat.max(Nat.add(0n, 0n), 64n), meter_grow(l, 0n), {==}, L.nat_max_ge_l(Nat.max(Nat.add(0n, 0n), 64n), meter_need(l)))
    case 1n+cp:
      +le2 = L.nat_le_trans(Nat.add(1n+cp, 1n+cp), Nat.max(Nat.add(1n+cp, 1n+cp), 64n), meter_grow(l, 1n+cp), L.nat_max_ge_l(Nat.add(1n+cp, 1n+cp), 64n), L.nat_max_ge_l(Nat.max(Nat.add(1n+cp, 1n+cp), 64n), meter_need(l)))
      L.nat_lt_le_trans(1n+cp, Nat.add(1n+cp, 1n+cp), meter_grow(l, 1n+cp), G.g_nat_lt_add_succ(1n+cp, cp), le2)

# promise: a table never grows past four times its old capacity and four times what it needs, plus 4096 slots.
# harm: an unbounded growth would charge a document heap for slots it never uses and refuse it for them.
# catches: growth by sixteen (Nat.add(cap, cap) replaced by Nat.mul(cap, 16n))
law meter_grow_within:
  for +l: Nat
  for +c: Nat
  {Nat.is_le(meter_grow(l, c), Nat.add(Nat.add(Nat.add(Nat.add(c, c), Nat.add(c, c)), Nat.add(Nat.add(meter_need(l), meter_need(l)), Nat.add(meter_need(l), meter_need(l)))), 4096n)) == True{} : Bool}

def meter_grow_within(l, c):
  +a = Nat.add(c, c)
  +a4 = Nat.add(a, a)
  +n = meter_need(l)
  +n2 = Nat.add(n, n)
  +n4 = Nat.add(n2, n2)
  +s = Nat.add(a4, n4)
  +b = Nat.add(s, 4096n)
  +ha = L.nat_le_trans(a, a4, b, L.nat_add_le_r(a, a), L.nat_le_add_add(a4, n4, 4096n))
  +h64 = L.nat_le_trans(64n, 4096n, b, {==}, L.nat_add_le_l(s, 4096n))
  +hn4 = L.nat_le_trans(n4, s, b, L.nat_add_le_l(a4, n4), L.nat_add_le_r(s, 4096n))
  +hn = L.nat_le_trans(n, n2, b, L.nat_add_le_r(n, n), L.nat_le_trans(n2, n4, b, L.nat_add_le_r(n2, n2), hn4))
  G.g_nat_max_le(Nat.max(a, 64n), n, b, G.g_nat_max_le(a, 64n, b, ha, h64), hn)

# promise: the bytes charged for a grown table, with what its old table was charged, cover the new table.
# harm: a table growth charged short would let a document of many small blocks hold heap its count does not show.
# catches: the growth not charged (meter_table_grew returning 0n)
law meter_table_grew_covers:
  for +o: Nat
  for +n: Nat
  {Nat.is_lt(Nat.add(o, meter_table_grew(o, n)), n) == False{} : Bool}

def meter_table_grew_covers(o, n):
  meter_credit_floor(n, o)

# promise: a grown table is charged no more than the bytes it added.
# harm: a table charged for its whole size on every growth would refuse a document for heap it does not hold.
# catches: the new table charged whole (meter_table_grew returning new)
law meter_table_grew_no_overcharge:
  for +o: Nat
  for +n: Nat
  {Nat.is_lt(Nat.sub(n, o), meter_table_grew(o, n)) == False{} : Bool}

def meter_table_grew_no_overcharge(o, n):
  G.g_nat_lt_irrefl(Nat.sub(n, o))
