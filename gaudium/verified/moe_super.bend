# The buffers of the super-tile prefill of a routed mixture-of-experts model (`engine::moe_rt`): up to `parts`
# tiles run layer by layer, and every buffer holds one part per tile, laid end to end. The load sizes the
# buffers for the widest tile the engine may settle on; a prefill lays its parts out for the tile it runs, which
# is no wider. The prefill tables are parts of one row each, one per spilled layer.
# Every law is proved in Bend 2 + Lean (`--verdict`) and erased before Rust emission.

import Base
import nat_lemmas.bend as L
import lemmas.bend as G

# Bytes of a buffer of `parts` parts of `tile` rows of `width` bytes.
# rusty-bends: total
def msp_bytes(+parts: Nat, +tile: Nat, +width: Nat) -> Nat:
  Nat.mul(parts, Nat.mul(tile, width))

# Where part `t` of `rows` rows of `width` bytes starts in its buffer.
# rusty-bends: total
def msp_off(+t: Nat, +rows: Nat, +width: Nat) -> Nat:
  Nat.mul(t, Nat.mul(rows, width))

# Whether a buffer of `parts` parts sized for `tile` rows has room for part `t` of `rows` rows.
def msp_room(+t: Nat, +parts: Nat, +rows: Nat, +tile: Nat) -> Bool:
  Bool.and(Nat.is_lt(t, parts), Nat.is_le(rows, tile))

# ============================================================================
# Proof helpers
# ============================================================================

def msp_within_go(+t: Nat, +parts: Nat, +rows: Nat, +tile: Nat, +width: Nat, a: Bool, ea: {Nat.is_lt(t, parts) == a : Bool}, b: Bool, eb: {Nat.is_le(rows, tile) == b : Bool}) -> {Bool.and(Bool.and(a, b), Nat.is_lt(Nat.mul(parts, Nat.mul(tile, width)), Nat.add(Nat.mul(t, Nat.mul(rows, width)), Nat.mul(rows, width)))) == False{} : Bool}:
  match a b:
    case False{} _:
      {==}
    case True{} False{}:
      {==}
    case True{} True{}:
      %L.nat_add_comm(Nat.mul(rows, width), Nat.mul(t, Nat.mul(rows, width))) : {Nat.is_lt(Nat.mul(parts, Nat.mul(tile, width)), _) == False{} : Bool}
      L.nat_le_lt_false(Nat.mul(parts, Nat.mul(tile, width)), Nat.mul(1n+t, Nat.mul(rows, width)), L.nat_mul_le_mono(1n+t, parts, Nat.mul(rows, width), Nat.mul(tile, width), G.g_nat_lt_succ_le(t, parts, ea), L.nat_mul_le_mono_r(rows, tile, width, eb)))

def msp_lt_succ_add(t: Nat, +x: Nat) -> {Nat.is_lt(t, Nat.add(1n+t, x)) == True{} : Bool}:
  match t:
    case 0n:
      {==}
    case 1n+tp:
      msp_lt_succ_add(tp, x)

# ============================================================================
# Laws
# ============================================================================

# promise: a part of a tile no wider than the planned one ends inside the buffer the load sized, in every buffer.
# harm: a tile's rows, routing or ids would be written past the buffer, into another tensor of the load.
# catches: the buffer sized for one tile (msp_bytes without the factor parts)
law msp_part_within:
  for +t: Nat
  for +parts: Nat
  for +rows: Nat
  for +tile: Nat
  for +width: Nat
  {Bool.and(msp_room(t, parts, rows, tile), Nat.is_lt(msp_bytes(parts, tile, width), Nat.add(msp_off(t, rows, width), Nat.mul(rows, width)))) == False{} : Bool}

def msp_part_within(t, parts, rows, tile, width):
  msp_within_go(t, parts, rows, tile, width, Nat.is_lt(t, parts), {==}, Nat.is_le(rows, tile), {==})

# promise: consecutive parts never overlap: a tile's part ends where the next tile's part starts or before.
# harm: a tile would overwrite the rows of the tile before it, which a later layer of that tile still reads.
# catches: the parts laid out by rows alone (msp_off without the factor width)
law msp_part_step:
  for +t: Nat
  for +rows: Nat
  for +width: Nat
  {Nat.is_lt(msp_off(1n+t, rows, width), Nat.add(msp_off(t, rows, width), Nat.mul(rows, width))) == False{} : Bool}

def msp_part_step(t, rows, width):
  %L.nat_add_comm(Nat.mul(rows, width), Nat.mul(t, Nat.mul(rows, width))) : {Nat.is_lt(Nat.add(Nat.mul(rows, width), Nat.mul(t, Nat.mul(rows, width))), _) == False{} : Bool}
  G.g_nat_lt_irrefl(Nat.add(Nat.mul(rows, width), Nat.mul(t, Nat.mul(rows, width))))

# promise: every part the load planned is admitted: any tile below the planned count, of any rows up to the planned tile.
# harm: a prompt whose tiles fit the buffers would be refused in the middle of its prefill.
# catches: only a tile of exactly the planned rows admitted (msp_room compares rows with Nat.is_eq)
law msp_room_planned:
  for +t: Nat
  for +x: Nat
  for +rows: Nat
  for +y: Nat
  {Bool.not(msp_room(t, Nat.add(1n+t, x), rows, Nat.add(rows, y))) == False{} : Bool}

def msp_room_planned(t, x, rows, y):
  %Equal.sym(Bool, Nat.is_lt(t, Nat.add(1n+t, x)), True{}, msp_lt_succ_add(t, x)) : {Bool.not(Bool.and(_, Nat.is_le(rows, Nat.add(rows, y)))) == False{} : Bool}
  %Equal.sym(Bool, Nat.is_le(rows, Nat.add(rows, y)), True{}, L.nat_add_le_r(rows, y)) : {Bool.not(Bool.and(True{}, _)) == False{} : Bool}
  {==}

# promise: a buffer ends where the part after its last planned one would start: the load allocates no bytes no part uses.
# harm: the prefill buffers would take HBM the plan needs for context or experts.
# catches: every buffer sized for the planned parts twice (msp_bytes doubled)
law msp_bytes_no_more:
  for +parts: Nat
  for +tile: Nat
  for +width: Nat
  {Nat.is_lt(msp_off(parts, tile, width), msp_bytes(parts, tile, width)) == False{} : Bool}

def msp_bytes_no_more(parts, tile, width):
  G.g_nat_lt_irrefl(Nat.mul(parts, Nat.mul(tile, width)))
