# Inkling 2 device-memory plan sizing: the bytes of a dense tensor, the buffer the plan gives each
# tensor, and the running totals of a plan and of a whole load. The sizes come from a checkpoint's
# config and the operator's flags, so every function the shell calls is `# rusty-bends: total`: it
# returns `None` on u64 overflow instead of wrapping or panicking, and the shell only words the
# refusal. Called by `engine::inkling2` (`checked_tensor_bytes`, `align256`, `IkPlan::try_build`,
# `try_load_ledger`) and its dense expert graph.
# Every law is proved in Bend 2 + Lean (`--verdict`) and erased before Rust emission.

import Base
import nat_lemmas.bend as L
import lemmas.bend as G
import tensor_bounds.bend as TB

# ============================================================================
# 1. Dense extents and plan buffers
# ============================================================================

# Extent of a dense layout with one more outer dimension: `count` blocks of `each` laid end to end
# (a tensor's bytes one dimension at a time, starting from its element size; a dense expert width
# of `count` experts of `each` columns). Refused on u64 overflow.
# rusty-bends: total
def ikh_stack(+each: Nat, +count: Nat) -> Nat:
  Nat.mul(count, each)

# Unit (bytes) the device arena hands out buffers in.
def ikh_buf_unit() -> Nat:
  256n

# Bytes the plan gives one buffer of `n` bytes: at least one unit (no two buffers of a launch share
# an address), rounded up to a whole number of units. Refused on u64 overflow.
# rusty-bends: total
def ikh_buf_bytes(+n: Nat) -> Nat:
  TB.align_up(Nat.max(n, ikh_buf_unit()), ikh_buf_unit())

# The plan's total so far (`acc`) with one more buffer of `n` bytes, as the plan allocates it.
# Refused on u64 overflow.
# rusty-bends: total
def ikh_plan_add(+acc: Nat, +n: Nat) -> Nat:
  Nat.add(acc, ikh_buf_bytes(n))

# A load's total so far (`acc`) with one more part `b` that is already counted in whole buffers (a
# ledger total, the shared workspace, a ring copy, the headroom). Refused on u64 overflow.
# rusty-bends: total
def ikh_bytes_add(+acc: Nat, +b: Nat) -> Nat:
  Nat.add(acc, b)

# ============================================================================
# 2. Laws
# ============================================================================

# promise: every block of a dense layout, the last one included, ends inside the layout's extent.
# harm: a kernel or an upload writing the last slice of a tensor would run past its buffer into the next one.
# catches: the block count added to the block size instead of multiplying it (count + each)
law ikh_stack_holds_each:
  for +i: Nat
  for +k: Nat
  for +e: Nat
  {Nat.is_le(Nat.mul(1n+i, e), ikh_stack(e, Nat.add(1n+i, k))) == True{} : Bool}

def ikh_stack_holds_each(i, k, e):
  L.nat_mul_le_mono_r(1n+i, Nat.add(1n+i, k), e, L.nat_add_le_r(1n+i, k))

# promise: a dense layout's extent never exceeds its blocks laid end to end.
# harm: the plan would take more HBM than the tensor needs and refuse a configuration that fits.
# catches: one block too many (count + 1 blocks)
law ikh_stack_within:
  for +c: Nat
  for +e: Nat
  {Nat.is_le(ikh_stack(e, c), Nat.mul(c, e)) == True{} : Bool}

def ikh_stack_within(c, e):
  L.nat_le_refl(Nat.mul(c, e))

# promise: the plan gives every buffer at least the bytes it needs.
# harm: a tensor would be bound to a buffer shorter than itself, and its last bytes would land in the next buffer.
# catches: the size rounded down to a whole unit instead of up
law ikh_buf_bytes_holds:
  for +n: Nat
  {Nat.is_le(n, ikh_buf_bytes(n)) == True{} : Bool}

def ikh_buf_bytes_holds(n):
  L.nat_le_trans(n, Nat.max(n, 256n), TB.align_up(Nat.max(n, 256n), 256n), L.nat_max_ge_l(n, 256n), TB.align_up_never_shrinks(Nat.max(n, 256n), 256n))

# promise: every buffer the plan gives has at least one byte, even for an empty tensor.
# harm: an empty tensor would get no bytes and share its address with the next buffer, and a launch binding both would be refused.
# catches: the one-unit floor dropped (an empty tensor's size rounded up to zero)
law ikh_buf_bytes_nonzero:
  for +n: Nat
  {Nat.is_lt(0n, ikh_buf_bytes(n)) == True{} : Bool}

def ikh_buf_bytes_nonzero(n):
  L.nat_lt_le_trans(0n, 256n, TB.align_up(Nat.max(n, 256n), 256n), {==}, L.nat_le_trans(256n, Nat.max(n, 256n), TB.align_up(Nat.max(n, 256n), 256n), L.nat_max_ge_r(n, 256n), TB.align_up_never_shrinks(Nat.max(n, 256n), 256n)))

# promise: every buffer the plan gives is a whole number of arena units, so the buffers after it stay aligned.
# harm: a buffer after an odd-sized one would start off the arena's alignment.
# catches: the size kept as given (the larger of the bytes and one unit, not rounded up)
law ikh_buf_bytes_aligned:
  for +n: Nat
  {Nat.mod(ikh_buf_bytes(n), ikh_buf_unit()) == 0n : Nat}

def ikh_buf_bytes_aligned(n):
  TB.align_up_is_multiple(Nat.max(n, 256n), 255n)

# promise: a buffer the plan gives wastes less than two arena units beyond the bytes it needs.
# harm: every buffer would carry dead bytes and the plan would refuse configurations that fit.
# catches: a whole extra unit added on top of the rounded size
law ikh_buf_bytes_within:
  for +n: Nat
  {Nat.is_lt(ikh_buf_bytes(n), Nat.add(Nat.add(n, ikh_buf_unit()), ikh_buf_unit())) == True{} : Bool}

def ikh_buf_bytes_within(n):
  L.nat_lt_le_trans(
    TB.align_up(Nat.max(n, 256n), 256n),
    Nat.add(Nat.max(n, 256n), 256n),
    Nat.add(Nat.add(n, 256n), 256n),
    TB.align_up_tight(Nat.max(n, 256n), 255n),
    L.nat_add_le_mono(Nat.max(n, 256n), Nat.add(n, 256n), 256n, 256n, G.g_nat_max_le(n, 256n, Nat.add(n, 256n), L.nat_add_le_r(n, 256n), L.nat_add_le_l(n, 256n)), L.nat_le_refl(256n))
  )

# promise: the plan's running total counts everything so far and the whole of the next buffer as the plan allocates it.
# harm: the plan would pass a total smaller than the ledger it records, and the ledger would overflow or the card run out.
# catches: the buffer's bytes added as given, not rounded to the buffer the plan allocates (acc + n)
law ikh_plan_add_holds:
  for +a: Nat
  for +n: Nat
  {Nat.is_le(Nat.add(a, ikh_buf_bytes(n)), ikh_plan_add(a, n)) == True{} : Bool}

def ikh_plan_add_holds(a, n):
  L.nat_le_refl(Nat.add(a, ikh_buf_bytes(n)))

# promise: the plan's running total grows by no more than the next buffer as the plan allocates it.
# harm: the plan would refuse configurations that fit, or report more HBM than it allocates.
# catches: the buffer counted twice
law ikh_plan_add_within:
  for +a: Nat
  for +n: Nat
  {Nat.is_le(ikh_plan_add(a, n), Nat.add(a, ikh_buf_bytes(n))) == True{} : Bool}

def ikh_plan_add_within(a, n):
  L.nat_le_refl(Nat.add(a, ikh_buf_bytes(n)))

# promise: a load's running total counts everything so far and the whole of the next part.
# harm: the load's overflow check would pass a total the ledger cannot hold, and the ledger would overflow.
# catches: the next part dropped (the total so far returned unchanged)
law ikh_bytes_add_holds:
  for +a: Nat
  for +b: Nat
  {Nat.is_le(Nat.add(a, b), ikh_bytes_add(a, b)) == True{} : Bool}

def ikh_bytes_add_holds(a, b):
  L.nat_le_refl(Nat.add(a, b))

# promise: a load's running total grows by no more than the next part.
# harm: the load would be refused for an overflow its ledger does not have.
# catches: the parts multiplied instead of added
law ikh_bytes_add_within:
  for +a: Nat
  for +b: Nat
  {Nat.is_le(ikh_bytes_add(a, b), Nat.add(a, b)) == True{} : Bool}

def ikh_bytes_add_within(a, b):
  L.nat_le_refl(Nat.add(a, b))
