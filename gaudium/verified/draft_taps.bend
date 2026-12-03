# The rows of a drafter's tap buffers that hold no row of the prompt (`engine::spec`, `zero_padded_taps`).
#
# The prefill writes the tapped layers' outputs to the tap buffers of a block drafter. With routed experts
# the layers of a short tile run padded, and the padded rows are computed from uninitialised scratch memory,
# which need not be finite. The drafter's context pass may read every row of the buffers and writes the K / V
# of each into cache slots; the attention masks the slots past the prompt, but a masked slot still takes part
# in the P x V product as 0 times its value, and 0 times a NaN is a NaN. The engine therefore zeroes the
# padded rows after the tile's layers. The two functions are the zeroed byte range of one tap buffer when a
# tile of `rows` rows was written as `tile` rows of `row` bytes.
# Every law is proved in Bend 2 + Lean (`--verdict`) and erased before Rust emission.

import Base
import nat_lemmas.bend as L
import lemmas.bend as G

# First byte of the range: the end of the tile's own rows.
def dt_pad_from(+rows: Nat, +tile: Nat, +row: Nat) -> Nat:
  Nat.mul(Nat.min(rows, tile), row)

# Its bytes: the written rows past the tile's own.
def dt_pad_bytes(+rows: Nat, +tile: Nat, +row: Nat) -> Nat:
  Nat.mul(Nat.sub(tile, rows), row)

def dt_min_add_sub(+a: Nat, +b: Nat) -> {Nat.add(Nat.min(a, b), Nat.sub(b, a)) == b : Nat}:
  match a b:
    case 0n 0n: {==}
    case 0n 1n+bp: {==}
    case 1n+ap 0n: {==}
    case 1n+ap 1n+bp:
      %dt_min_add_sub(ap, bp) : {1n+Nat.add(Nat.min(ap, bp), Nat.sub(bp, ap)) == 1n+_ : Nat}
      {==}

def dt_pad_end(+rows: Nat, +tile: Nat, +row: Nat) -> {Nat.add(dt_pad_from(rows, tile, row), dt_pad_bytes(rows, tile, row)) == Nat.mul(tile, row) : Nat}:
  %L.nat_mul_add_dist_r(Nat.min(rows, tile), Nat.sub(tile, rows), row) : {_ == Nat.mul(tile, row) : Nat}
  %dt_min_add_sub(rows, tile) : {Nat.mul(Nat.add(Nat.min(rows, tile), Nat.sub(tile, rows)), row) == Nat.mul(_, row) : Nat}
  {==}

# promise: Every row written to a tap buffer past the tile's own rows lies in the range that is zeroed.
# catches: the range starts one row late: Nat.mul(Nat.min(Nat.succ(rows), tile), row)
law dt_pad_covers_padded_rows:
  for +rows: Nat for +tile: Nat for +row: Nat
  {Bool.and(Nat.is_le(dt_pad_from(rows, tile, row), Nat.mul(rows, row)), Nat.is_le(Nat.mul(tile, row), Nat.add(dt_pad_from(rows, tile, row), dt_pad_bytes(rows, tile, row)))) == True{} : Bool}

def dt_pad_covers_padded_rows(rows, tile, row):
  G.g_bool_and_tt(
    Nat.is_le(dt_pad_from(rows, tile, row), Nat.mul(rows, row)),
    Nat.is_le(Nat.mul(tile, row), Nat.add(dt_pad_from(rows, tile, row), dt_pad_bytes(rows, tile, row))),
    L.nat_mul_le_mono_r(Nat.min(rows, tile), rows, row, L.nat_min_le_l(rows, tile)),
    L.nat_le_subst_r(
      Nat.mul(tile, row),
      Nat.mul(tile, row),
      Nat.add(dt_pad_from(rows, tile, row), dt_pad_bytes(rows, tile, row)),
      Equal.sym(Nat, Nat.add(dt_pad_from(rows, tile, row), dt_pad_bytes(rows, tile, row)), Nat.mul(tile, row), dt_pad_end(rows, tile, row)),
      L.nat_le_refl(Nat.mul(tile, row))))

# promise: The zeroed range of a tap buffer keeps every one of the tile's own rows and ends with the written rows.
# catches: the bytes of all written rows, from the first padded row on: Nat.mul(tile, row)
law dt_pad_keeps_own_rows:
  for +rows: Nat for +tile: Nat for +row: Nat
  {Bool.and(Nat.is_le(Nat.mul(Nat.min(rows, tile), row), dt_pad_from(rows, tile, row)), Nat.is_le(Nat.add(dt_pad_from(rows, tile, row), dt_pad_bytes(rows, tile, row)), Nat.mul(tile, row))) == True{} : Bool}

def dt_pad_keeps_own_rows(rows, tile, row):
  G.g_bool_and_tt(
    Nat.is_le(Nat.mul(Nat.min(rows, tile), row), dt_pad_from(rows, tile, row)),
    Nat.is_le(Nat.add(dt_pad_from(rows, tile, row), dt_pad_bytes(rows, tile, row)), Nat.mul(tile, row)),
    L.nat_le_refl(Nat.mul(Nat.min(rows, tile), row)),
    L.nat_le_subst_r(
      Nat.add(dt_pad_from(rows, tile, row), dt_pad_bytes(rows, tile, row)),
      Nat.add(dt_pad_from(rows, tile, row), dt_pad_bytes(rows, tile, row)),
      Nat.mul(tile, row),
      dt_pad_end(rows, tile, row),
      L.nat_le_refl(Nat.add(dt_pad_from(rows, tile, row), dt_pad_bytes(rows, tile, row)))))
