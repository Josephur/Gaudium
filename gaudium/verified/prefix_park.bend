import Base
import nat_lemmas.bend as L
import lemmas.bend as G

# Prefix parking: a few prompts' prefill rows kept in device memory beside the one served lane
# (`--prefix-park-gb`, off by default; `engine/park_tier.rs`).
#
# A request that is about to drop a kept position of the held prompt first copies that prompt's
# rows and the state at the position into a parking slot, device to device. A later request
# whose prompt starts like a parked one gets the rows and the state copied back, and then runs
# as a device hit: the same tiles, on the same rows, from the same state. Nothing here computes
# a row.
#
# A slot is one extent of the parking arena:
#   - the K/V rows of up to `cap_tiles` whole prefill tiles, one run per cache and head, the
#     tiles of a run one after the other (`pk_piece_off`);
#   - the recurrent state at the parked position (`pk_state_off`);
#   - the drafter's context rings, whole (`pk_ring_off`).
# The decisions that can break token identity or memory safety are here: where a piece lies in
# a slot and a slot in the arena, which position is parked and when, which slot is taken,
# which rows a copy may skip, which entry a request may be restored from, and the life of an
# entry. How many slots a load gets is the planner's existing rule (`hbm_grant_prefix_slots`,
# `pc_grant_checked`): the context is planned first and parking takes what is left.

# ============================================================================
# 1. Helper lemmas (erased before Rust codegen)
# ============================================================================

def pk_lt_zero(+s: Nat) -> {Nat.is_lt(s, 0n) == False{} : Bool}:
  L.nat_le_lt_false(s, 0n, L.nat_le_zero(s))

# `(r && q) && l` and `!q` never hold together.
def pk_and3_not(r: Bool, q: Bool, l: Bool) -> {Bool.and(Bool.and(Bool.and(r, q), l), Bool.not(q)) == False{} : Bool}:
  match r q:
    case True{} True{}:
      G.g_bool_and_false_r(l)
    case True{} False{}:
      {==}
    case False{} True{}:
      {==}
    case False{} False{}:
      {==}

# ============================================================================
# 2. The slot and the arena
# ============================================================================

# Bytes of a slot's K/V rows: `runs` runs (one per cache and head) of `cap_tiles` tiles, a
# tile's rows of one run being `piece` bytes.
def pk_kv_bytes(runs: Nat, cap_tiles: Nat, piece: Nat) -> Nat:
  Nat.mul(Nat.mul(runs, cap_tiles), piece)

# Where the recurrent state starts in a slot: after the K/V rows.
def pk_state_off(runs: Nat, cap_tiles: Nat, piece: Nat) -> Nat:
  pk_kv_bytes(runs, cap_tiles, piece)

# Where the drafter's rings start in a slot: after the state.
def pk_ring_off(runs: Nat, cap_tiles: Nat, piece: Nat, state: Nat) -> Nat:
  Nat.add(pk_kv_bytes(runs, cap_tiles, piece), state)

# Bytes of a slot.
def pk_slot_bytes(runs: Nat, cap_tiles: Nat, piece: Nat, state: Nat, ring: Nat) -> Nat:
  Nat.add(Nat.add(pk_kv_bytes(runs, cap_tiles, piece), state), ring)

# The place of tile `t` of run `run` among a slot's pieces.
def pk_piece_idx(run: Nat, t: Nat, cap_tiles: Nat) -> Nat:
  Nat.add(Nat.mul(run, cap_tiles), t)

# Byte offset in a slot of the rows of tile `t` of run `run`.
def pk_piece_off(run: Nat, t: Nat, cap_tiles: Nat, piece: Nat) -> Nat:
  Nat.mul(pk_piece_idx(run, t, cap_tiles), piece)

# Is `(run, t)` a piece of a slot of `runs` runs and `cap_tiles` tiles?
def pk_piece_ok(+run: Nat, +t: Nat, +runs: Nat, +cap_tiles: Nat) -> Bool:
  Bool.and(Nat.is_lt(run, runs), Nat.is_lt(t, cap_tiles))

# Slots an arena of `arena` bytes holds (none when a slot has no bytes).
def pk_slot_count(+arena: Nat, +slot: Nat) -> Nat:
  Nat.div(arena, slot)

# Byte offset of slot `i` in the arena.
def pk_slot_off(i: Nat, +slot: Nat) -> Nat:
  Nat.mul(i, slot)

# ============================================================================
# 3. What is parked, and when
# ============================================================================

# Among the held prompt's kept positions, is the one after `tiles` whole tiles the one to park,
# with `best` tiles chosen so far? One a slot has room for, and the furthest of those.
def pk_park_pick(+tiles: Nat, +cap_tiles: Nat, +best: Nat) -> Bool:
  Bool.and(Nat.is_le(tiles, cap_tiles), Nat.is_lt(best, tiles))

# Does the start of a request park the held prompt? `cap_rows`: rows the request's prompt
# shares with it; `park_rows`: rows up to the position chosen; `parked`: a slot already holds
# those rows and that state. Only when the K/V rows were not zeroed since they were prefilled,
# the request drops the position, and nothing holds it yet. (An engine without parking has no
# tier to ask.)
def pk_must_park(rows_zeroed: Bool, +cap_rows: Nat, +park_rows: Nat, parked: Bool) -> Bool:
  Bool.and(Bool.not(rows_zeroed), Bool.and(Nat.is_lt(cap_rows, park_rows), Bool.not(parked)))

# May a load plan a parking arena? Only an engine with one lane (several lanes keep their
# prefixes in the lanes) that keeps at least one position to resume from.
def pk_may_plan(+lanes: Nat, +kept_positions: Nat) -> Bool:
  Bool.and(Nat.is_le(lanes, 1n), Nat.is_lt(0n, kept_positions))

# May a load plan a single-width parking arena? Requires `pk_may_plan(lanes, kept_positions)`
# and a uniform K/V row width across all cache buffers (`uniform_rows == True{}`).
def pk_may_plan_layout(+lanes: Nat, +kept_positions: Nat, uniform_rows: Bool) -> Bool:
  Bool.and(pk_may_plan(lanes, kept_positions), uniform_rows)

# Does the prompt being parked start with every row a slot's entry holds (`entry_tiles` whole
# tiles), `shared_rows` being the rows the two prompts share? Then the slot is the same
# conversation, further on.
def pk_subsumes(+shared_rows: Nat, +entry_tiles: Nat, +tile: Nat) -> Bool:
  Nat.is_le(entry_tiles, Nat.div(shared_rows, tile))

def pk_save_from(subsumed: Bool, entry_tiles: Nat) -> Nat:
  match subsumed:
    case True{}:
      entry_tiles
    case False{}:
      0n

def pk_save_within(fits: Bool, first: Nat) -> Nat:
  match fits:
    case True{}:
      first
    case False{}:
      0n

# First tile a save into a slot copies, when the prompt's first `park_tiles` tiles are being
# parked: the tiles before it are the entry's own, when the entry can be read, holds no more
# tiles than are being parked, and the prompt starts with all of its rows; else every tile.
def pk_save_first(readable: Bool, +shared_rows: Nat, +entry_tiles: Nat, +tile: Nat, +park_tiles: Nat) -> Nat:
  match readable:
    case False{}:
      0n
    case True{}:
      pk_save_within(Nat.is_le(entry_tiles, park_tiles), pk_save_from(pk_subsumes(shared_rows, entry_tiles, tile), entry_tiles))

# Is this slot a better one to take than the best so far? A free slot before any used one, and
# among used ones the one read or written longest ago (`used`: its last use, a counter).
def pk_victim_better(free: Bool, +used: Nat, best_free: Bool, +best_used: Nat) -> Bool:
  match free best_free:
    case True{} True{}:
      False{}
    case True{} False{}:
      True{}
    case False{} True{}:
      False{}
    case False{} False{}:
      Nat.is_lt(used, best_used)

# May a save take this slot? Not the one the request is about to be restored from (`reserved`).
def pk_slot_may_take(reserved: Bool) -> Bool:
  Bool.not(reserved)

# Is this slot a better one to park into than the best so far? One whose entry the prompt
# continues from further on (`first`: the first tile the save would copy, `pk_save_first`)
# before any other; among equals a free slot, then the one used longest ago
# (`pk_victim_better`).
def pk_slot_better(+first: Nat, free: Bool, +used: Nat, +best_first: Nat, best_free: Bool, +best_used: Nat) -> Bool:
  Bool.or(Nat.is_lt(best_first, first), Bool.and(Nat.is_eq(first, best_first), pk_victim_better(free, used, best_free, best_used)))

# ============================================================================
# 4. What is restored
# ============================================================================

# Is this entry the one a request is restored from, with `best_rows` the furthest resume point
# it has so far (the device's own, or another entry's)? `offer_rows`: where the entry's table
# would resume the request's prompt; `entry_rows`: the rows the entry holds the state after.
# Only an entry that can be read, at the one position it has a state for, and only when that
# is further than what the request already has.
def pk_restore_pick(readable: Bool, +best_rows: Nat, +offer_rows: Nat, +entry_rows: Nat) -> Bool:
  Bool.and(Bool.and(readable, Nat.is_eq(offer_rows, entry_rows)), Nat.is_lt(best_rows, offer_rows))

# First tile a restore copies: the whole tiles before it lie inside the `dev_shared_rows` rows
# the device's held prompt shares with the entry's, so the device holds those rows already.
def pk_restore_from(+dev_shared_rows: Nat, +tile: Nat, +entry_tiles: Nat) -> Nat:
  Nat.min(entry_tiles, Nat.div(dev_shared_rows, tile))

# Is an entry's ring image put back? Only one that exists and whose first valid row lies before
# the resume point (an image that starts there or later holds no row the drafter may read).
def pk_ring_use(has_image: Bool, +image_from: Nat, +resume_rows: Nat) -> Bool:
  Bool.and(has_image, Nat.is_lt(image_from, resume_rows))

# The position a request resumes from without the host tier: the further of what the device's
# own table gives and what a parked entry gives. The host tier restores only what lies past it.
def pk_offer(own_rows: Nat, parked_rows: Nat) -> Nat:
  Nat.max(own_rows, parked_rows)

# ============================================================================
# 5. The life of an entry
# ============================================================================

type PkLife is Data:
  PkFree{}
  PkWriting{}
  PkReady{}
  PkReading{}

type PkEv is Data:
  PkBeginWrite{}
  PkWriteOk{}
  PkWriteFail{}
  PkBeginRead{}
  PkReadOk{}
  PkReadFail{}
  PkDrop{}

# One step of a slot's entry. A copy into the slot starts from a free or a readable entry and
# ends in a readable one only when the copy succeeded; a copy out of it starts and ends at a
# readable one; any copy that failed, and a drop, leave the slot free. An event that does not
# fit the state changes nothing.
def pk_step(life: PkLife, ev: PkEv) -> PkLife:
  match life ev:
    case PkFree{} PkBeginWrite{}:
      PkWriting{}
    case PkReady{} PkBeginWrite{}:
      PkWriting{}
    case PkWriting{} PkWriteOk{}:
      PkReady{}
    case PkWriting{} PkWriteFail{}:
      PkFree{}
    case PkReady{} PkBeginRead{}:
      PkReading{}
    case PkReading{} PkReadOk{}:
      PkReady{}
    case PkReading{} PkReadFail{}:
      PkFree{}
    case PkFree{} PkDrop{}:
      PkFree{}
    case PkWriting{} PkDrop{}:
      PkFree{}
    case PkReady{} PkDrop{}:
      PkFree{}
    case PkReading{} PkDrop{}:
      PkFree{}
    case st _:
      st

# May a request be restored from an entry in this state?
def pk_may_read(life: PkLife) -> Bool:
  match life:
    case PkReady{}:
      True{}
    case _:
      False{}

def pk_is_free(life: PkLife) -> Bool:
  match life:
    case PkFree{}:
      True{}
    case _:
      False{}

def pk_is_begin_write(ev: PkEv) -> Bool:
  match ev:
    case PkBeginWrite{}:
      True{}
    case _:
      False{}

def pk_is_write_ok(ev: PkEv) -> Bool:
  match ev:
    case PkWriteOk{}:
      True{}
    case _:
      False{}

# ============================================================================
# 6. Laws
# ============================================================================

# promise: the recurrent state of a slot never has a byte past the end of the slot.
# harm: the state copy would overwrite the next slot's rows, which a later restore reads as K/V.
# catches: pk_slot_bytes leaves out the state (rows plus rings only)
law pk_state_inside:
  for r: Nat
  for c: Nat
  for p: Nat
  for s: Nat
  for g: Nat
  {Nat.is_le(Nat.add(pk_state_off(r, c, p), s), pk_slot_bytes(r, c, p, s, g)) == True{} : Bool}

def pk_state_inside(r, c, p, s, g):
  L.nat_add_le_r(Nat.add(Nat.mul(Nat.mul(r, c), p), s), g)

# promise: the ring image of a slot never has a byte past the end of the slot.
# harm: the ring copy would overwrite the next slot's rows.
# catches: pk_slot_bytes leaves out the rings (rows plus state only)
law pk_ring_inside:
  for r: Nat
  for c: Nat
  for p: Nat
  for s: Nat
  for g: Nat
  {Nat.is_le(Nat.add(pk_ring_off(r, c, p, s), g), pk_slot_bytes(r, c, p, s, g)) == True{} : Bool}

def pk_ring_inside(r, c, p, s, g):
  L.nat_le_refl(Nat.add(Nat.add(Nat.mul(Nat.mul(r, c), p), s), g))

# promise: the ring image of a slot starts at or after the end of its state.
# harm: a ring image over the state would resume a prefill from the wrong recurrent state.
# catches: pk_ring_off ignores the state (the rings start where the state does)
law pk_ring_after_state:
  for r: Nat
  for c: Nat
  for p: Nat
  for s: Nat
  {Nat.is_le(Nat.add(pk_state_off(r, c, p), s), pk_ring_off(r, c, p, s)) == True{} : Bool}

def pk_ring_after_state(r, c, p, s):
  L.nat_le_refl(Nat.add(Nat.mul(Nat.mul(r, c), p), s))

# promise: the state of a slot starts at or after the end of its K/V rows.
# harm: a state over the last tiles' rows would give a restored request wrong K/V rows.
# catches: pk_state_off is 0 (the state lies over the first rows)
law pk_state_after_rows:
  for r: Nat
  for c: Nat
  for p: Nat
  {Nat.is_le(pk_kv_bytes(r, c, p), pk_state_off(r, c, p)) == True{} : Bool}

def pk_state_after_rows(r, c, p):
  L.nat_le_refl(Nat.mul(Nat.mul(r, c), p))

def pk_piece_inside.dec(+run: Nat, +t: Nat, +runs: Nat, +cp: Nat, +p: Nat, b1: Bool, e1: {b1 == Nat.is_lt(run, runs) : Bool}, b2: Bool, e2: {b2 == Nat.is_lt(t, 1n+cp) : Bool}) -> {Bool.and(Bool.and(b1, b2), Nat.is_lt(Nat.mul(Nat.mul(runs, 1n+cp), p), Nat.add(Nat.mul(Nat.add(Nat.mul(run, 1n+cp), t), p), p))) == False{} : Bool}:
  match b1:
    case False{}:
      {==}
    case True{}:
      match b2:
        case False{}:
          {==}
        case True{}:
          +h1 = Equal.sym(Bool, True{}, Nat.is_lt(run, runs), e1)
          +h2 = Equal.sym(Bool, True{}, Nat.is_lt(t, 1n+cp), e2)
          +lt = L.nat_split_lt(run, t, runs, cp, h1, h2)
          +le1 = G.g_nat_lt_succ_le(Nat.add(Nat.mul(run, 1n+cp), t), Nat.mul(runs, 1n+cp), lt)
          +le2 = L.nat_mul_le_mono_r(1n+Nat.add(Nat.mul(run, 1n+cp), t), Nat.mul(runs, 1n+cp), p, le1)
          %G.g_mul_succ_end(Nat.add(Nat.mul(run, 1n+cp), t), p) : {Nat.is_lt(Nat.mul(Nat.mul(runs, 1n+cp), p), _) == False{} : Bool}
          L.nat_le_lt_false(Nat.mul(Nat.mul(runs, 1n+cp), p), Nat.mul(1n+Nat.add(Nat.mul(run, 1n+cp), t), p), le2)

# promise: a piece of a slot never has a byte past the end of the slot's K/V rows.
# harm: the rows of a late tile would be written over the slot's state, or over the next slot.
# catches: pk_kv_bytes one tile short (Nat.sub(cap_tiles, 1n)), so that a run's last tile ends past the rows
law pk_piece_inside:
  for +run: Nat
  for +t: Nat
  for +runs: Nat
  for +cp: Nat
  for +p: Nat
  {Bool.and(pk_piece_ok(run, t, runs, 1n+cp), Nat.is_lt(pk_kv_bytes(runs, 1n+cp, p), Nat.add(pk_piece_off(run, t, 1n+cp, p), p))) == False{} : Bool}

def pk_piece_inside(run, t, runs, cp, p):
  pk_piece_inside.dec(run, t, runs, cp, p, Nat.is_lt(run, runs), {==}, Nat.is_lt(t, 1n+cp), {==})

def pk_piece_run.dec(+run: Nat, +t: Nat, +cp: Nat, b: Bool, e: {b == Nat.is_lt(t, 1n+cp) : Bool}) -> {Bool.and(b, Nat.is_ne(Nat.div(Nat.add(Nat.mul(run, 1n+cp), t), 1n+cp), run)) == False{} : Bool}:
  match b:
    case False{}:
      {==}
    case True{}:
      %Equal.sym(Nat, Nat.div(Nat.add(Nat.mul(run, 1n+cp), t), 1n+cp), run, L.nat_div_split(run, t, cp, Equal.sym(Bool, True{}, Nat.is_lt(t, 1n+cp), e))) : {Bool.and(True{}, Nat.is_ne(_, run)) == False{} : Bool}
      %Equal.sym(Bool, Nat.is_eq(run, run), True{}, G.g_nat_eq_refl(run)) : {Bool.and(True{}, Bool.not(_)) == False{} : Bool}
      {==}

# promise: the offset of a piece in a slot names its run: two pieces of different runs never start at the same byte.
# harm: two heads' rows written to the same bytes would give a restored request another head's keys.
# catches: pk_piece_idx adds the run instead of multiplying it by the tiles of a run
law pk_piece_run:
  for +run: Nat
  for +t: Nat
  for +cp: Nat
  for +pp: Nat
  {Bool.and(Nat.is_lt(t, 1n+cp), Nat.is_ne(Nat.div(Nat.div(pk_piece_off(run, t, 1n+cp, 1n+pp), 1n+pp), 1n+cp), run)) == False{} : Bool}

def pk_piece_run(run, t, cp, pp):
  %Equal.sym(Nat, Nat.div(Nat.mul(Nat.add(Nat.mul(run, 1n+cp), t), 1n+pp), 1n+pp), Nat.add(Nat.mul(run, 1n+cp), t), L.nat_div_mul(Nat.add(Nat.mul(run, 1n+cp), t), pp)) : {Bool.and(Nat.is_lt(t, 1n+cp), Nat.is_ne(Nat.div(_, 1n+cp), run)) == False{} : Bool}
  pk_piece_run.dec(run, t, cp, Nat.is_lt(t, 1n+cp), {==})

def pk_piece_tile.dec(+run: Nat, +t: Nat, +cp: Nat, b: Bool, e: {b == Nat.is_lt(t, 1n+cp) : Bool}) -> {Bool.and(b, Nat.is_ne(Nat.mod(Nat.add(Nat.mul(run, 1n+cp), t), 1n+cp), t)) == False{} : Bool}:
  match b:
    case False{}:
      {==}
    case True{}:
      %Equal.sym(Nat, Nat.mod(Nat.add(Nat.mul(run, 1n+cp), t), 1n+cp), t, L.nat_mod_split(run, t, cp, Equal.sym(Bool, True{}, Nat.is_lt(t, 1n+cp), e))) : {Bool.and(True{}, Nat.is_ne(_, t)) == False{} : Bool}
      %Equal.sym(Bool, Nat.is_eq(t, t), True{}, G.g_nat_eq_refl(t)) : {Bool.and(True{}, Bool.not(_)) == False{} : Bool}
      {==}

# promise: the offset of a piece in a slot names its tile: two tiles of one run never start at the same byte.
# harm: a tile's rows written over another tile's would give a restored request the wrong positions' rows.
# catches: pk_piece_idx ignores the tile (every tile of a run at the run's first place)
law pk_piece_tile:
  for +run: Nat
  for +t: Nat
  for +cp: Nat
  for +pp: Nat
  {Bool.and(Nat.is_lt(t, 1n+cp), Nat.is_ne(Nat.mod(Nat.div(pk_piece_off(run, t, 1n+cp, 1n+pp), 1n+pp), 1n+cp), t)) == False{} : Bool}

def pk_piece_tile(run, t, cp, pp):
  %Equal.sym(Nat, Nat.div(Nat.mul(Nat.add(Nat.mul(run, 1n+cp), t), 1n+pp), 1n+pp), Nat.add(Nat.mul(run, 1n+cp), t), L.nat_div_mul(Nat.add(Nat.mul(run, 1n+cp), t), pp)) : {Bool.and(Nat.is_lt(t, 1n+cp), Nat.is_ne(Nat.mod(_, 1n+cp), t)) == False{} : Bool}
  pk_piece_tile.dec(run, t, cp, Nat.is_lt(t, 1n+cp), {==})

# promise: the rows of a tile end where the next tile of the same run starts.
# harm: overlapping tiles would corrupt each other's rows; a gap would break the single copy a run of tiles is sent as.
# catches: pk_piece_off is the piece's place, not the place times the piece's size
law pk_piece_next:
  for +run: Nat
  for +t: Nat
  for +c: Nat
  for +p: Nat
  {Nat.add(pk_piece_off(run, t, c, p), p) == pk_piece_off(run, 1n+t, c, p) : Nat}

def pk_piece_next(run, t, c, p):
  %Equal.sym(Nat, Nat.add(Nat.mul(run, c), 1n+t), 1n+Nat.add(Nat.mul(run, c), t), L.nat_add_succ_r(Nat.mul(run, c), t)) : {Nat.add(Nat.mul(Nat.add(Nat.mul(run, c), t), p), p) == Nat.mul(_, p) : Nat}
  Equal.sym(Nat, Nat.add(p, Nat.mul(Nat.add(Nat.mul(run, c), t), p)), Nat.add(Nat.mul(Nat.add(Nat.mul(run, c), t), p), p), G.g_mul_succ_end(Nat.add(Nat.mul(run, c), t), p))

# promise: the slots an arena holds never need more bytes than the arena has.
# harm: the last slot would lie past the planned device allocation.
# catches: the count rounded up (Nat.div(Nat.add(arena, Nat.sub(slot, 1n)), slot))
law pk_slots_within_arena:
  for +a: Nat
  for +sp: Nat
  {Nat.is_lt(a, Nat.mul(pk_slot_count(a, 1n+sp), 1n+sp)) == False{} : Bool}

def pk_slots_within_arena(a, sp):
  L.nat_le_lt_false(a, Nat.mul(Nat.div(a, 1n+sp), 1n+sp), L.nat_align_down_le(a, sp))

# promise: an arena with room for one slot holds at least one.
# catches: the count one short (Nat.sub(Nat.div(arena, slot), 1n)), so that a one-slot arena parks nothing
law pk_arena_holds_one:
  for +sp: Nat
  for +x: Nat
  {Nat.is_le(1n, pk_slot_count(Nat.add(1n+sp, x), 1n+sp)) == True{} : Bool}

def pk_arena_holds_one(sp, x):
  G.g_div_holds_one(sp, x)

def pk_slot_inside.dec(+i: Nat, +a: Nat, +sp: Nat, b: Bool, e: {b == Nat.is_lt(i, Nat.div(a, 1n+sp)) : Bool}) -> {Bool.and(b, Nat.is_lt(a, Nat.add(Nat.mul(i, 1n+sp), 1n+sp))) == False{} : Bool}:
  match b:
    case False{}:
      {==}
    case True{}:
      +lt = Equal.sym(Bool, True{}, Nat.is_lt(i, Nat.div(a, 1n+sp)), e)
      +le1 = G.g_nat_lt_succ_le(i, Nat.div(a, 1n+sp), lt)
      +le2 = L.nat_mul_le_mono_r(1n+i, Nat.div(a, 1n+sp), 1n+sp, le1)
      +le3 = L.nat_le_trans(Nat.mul(1n+i, 1n+sp), Nat.mul(Nat.div(a, 1n+sp), 1n+sp), a, le2, L.nat_align_down_le(a, sp))
      %G.g_mul_succ_end(i, 1n+sp) : {Nat.is_lt(a, _) == False{} : Bool}
      L.nat_le_lt_false(a, Nat.mul(1n+i, 1n+sp), le3)

# promise: a slot the arena holds never has a byte past the end of the arena.
# harm: a save into the last slot would write outside the planned device allocation.
# catches: pk_slot_off counts from 1 (Nat.mul(Nat.add(i, 1n), slot))
law pk_slot_inside:
  for +i: Nat
  for +a: Nat
  for +sp: Nat
  {Bool.and(Nat.is_lt(i, pk_slot_count(a, 1n+sp)), Nat.is_lt(a, Nat.add(pk_slot_off(i, 1n+sp), 1n+sp))) == False{} : Bool}

def pk_slot_inside(i, a, sp):
  pk_slot_inside.dec(i, a, sp, Nat.is_lt(i, Nat.div(a, 1n+sp)), {==})

# promise: a slot ends where the next one starts, so two slots never overlap.
# harm: a save into one slot would overwrite the rows another prompt is restored from.
# catches: pk_slot_off ignores the slot's index (every slot at the same offset)
law pk_slot_next:
  for +i: Nat
  for +s: Nat
  {Nat.add(pk_slot_off(i, s), s) == pk_slot_off(1n+i, s) : Nat}

def pk_slot_next(i, s):
  Equal.sym(Nat, Nat.add(s, Nat.mul(i, s)), Nat.add(Nat.mul(i, s), s), G.g_mul_succ_end(i, s))

# promise: a position that is parked never has more tiles than a slot has room for.
# harm: its last tiles' rows would be written past the slot's K/V rows.
# catches: pk_park_pick compares the tiles with the best so far only (the slot's room is ignored)
law pk_park_within_slot:
  for +t: Nat
  for +c: Nat
  for +b: Nat
  {Bool.and(pk_park_pick(t, c, b), Nat.is_lt(c, t)) == False{} : Bool}

def pk_park_within_slot(t, c, b):
  G.g_and_guard(Nat.is_le(t, c), Nat.is_lt(b, t), Nat.is_lt(c, t), G.g_le_lt_excl(t, c))

# promise: a position never replaces itself as the one chosen.
# harm: the walk over the kept positions would never settle on one.
# catches: pk_park_pick compares with Nat.is_le (the position chosen so far is chosen again)
law pk_park_never_itself:
  for +t: Nat
  for +c: Nat
  {pk_park_pick(t, c, t) == False{} : Bool}

def pk_park_never_itself(t, c):
  %Equal.sym(Bool, Nat.is_lt(t, t), False{}, G.g_nat_lt_irrefl(t)) : {Bool.and(Nat.is_le(t, c), _) == False{} : Bool}
  G.g_bool_and_false_r(Nat.is_le(t, c))

# promise: a kept position that fits a slot is chosen when none was chosen before.
# catches: pk_park_pick refuses every position (constant False), so nothing is ever parked
law pk_park_takes_fitting:
  for +t: Nat
  for +x: Nat
  {pk_park_pick(1n+t, Nat.add(1n+t, x), 0n) == True{} : Bool}

def pk_park_takes_fitting(t, x):
  %Equal.sym(Bool, Nat.is_le(1n+t, Nat.add(1n+t, x)), True{}, L.nat_add_le_r(1n+t, x)) : {Bool.and(_, Nat.is_lt(0n, 1n+t)) == True{} : Bool}
  {==}

# promise: rows that were zeroed since their prefill are never parked.
# harm: a slot would hold zeros as a prompt's K/V rows, and a restore from it would change the output.
# catches: pk_must_park ignores rows_zeroed
law pk_zeroed_never_parked:
  for +c: Nat
  for +p: Nat
  for +k: Bool
  {pk_must_park(True{}, c, p, k) == False{} : Bool}

def pk_zeroed_never_parked(c, p, k):
  {==}

# promise: rows and a state a slot already holds are not parked again.
# catches: pk_must_park ignores parked, so that a conversation takes a second slot and evicts another
law pk_parked_once:
  for +z: Bool
  for +c: Nat
  for +p: Nat
  {pk_must_park(z, c, p, True{}) == False{} : Bool}

def pk_parked_once(z, c, p):
  %Equal.sym(Bool, Bool.and(Nat.is_lt(c, p), False{}), False{}, G.g_bool_and_false_r(Nat.is_lt(c, p))) : {Bool.and(Bool.not(z), _) == False{} : Bool}
  G.g_bool_and_false_r(Bool.not(z))

# promise: some request that drops a position no slot holds, with rows that were not zeroed, is parked.
# catches: pk_must_park is constant False, so that the parking arena is never used
law pk_some_dropped_is_parked:
  for +x: Nat
  {pk_must_park(False{}, 0n, 4096n, False{}) == True{} : Bool}

def pk_some_dropped_is_parked(x):
  {==}

# promise: an engine with several lanes plans no parking arena.
# harm: parking saves and restores the one lane's table; with several lanes it would describe the wrong lane's rows.
# catches: pk_may_plan ignores the lanes
law pk_several_lanes_never_plan:
  for +l: Nat
  for +k: Nat
  {pk_may_plan(1n+1n+l, k) == False{} : Bool}

def pk_several_lanes_never_plan(l, k):
  {==}

# promise: an engine that keeps no position to resume from plans no parking arena.
# harm: device memory would be reserved for slots nothing can ever be restored from.
# catches: pk_may_plan ignores the kept positions
law pk_no_positions_never_plan:
  for +l: Nat
  {pk_may_plan(l, 0n) == False{} : Bool}

def pk_no_positions_never_plan(l):
  G.g_bool_and_false_r(Nat.is_le(l, 1n))

# promise: an engine with one lane that keeps a position may plan a parking arena.
# catches: pk_may_plan is constant False
law pk_one_lane_may_plan:
  for +k: Nat
  {pk_may_plan(1n, 1n+k) == True{} : Bool}

def pk_one_lane_may_plan(k):
  {==}

def pk_save_first_shared.dec(+s: Nat, +e: Nat, +tp: Nat, b: Bool, eq: {b == Nat.is_le(e, Nat.div(s, 1n+tp)) : Bool}) -> {Nat.is_lt(s, Nat.mul(pk_save_from(b, e), 1n+tp)) == False{} : Bool}:
  match b:
    case False{}:
      pk_lt_zero(s)
    case True{}:
      +le1 = Equal.sym(Bool, True{}, Nat.is_le(e, Nat.div(s, 1n+tp)), eq)
      +le2 = L.nat_mul_le_mono_r(e, Nat.div(s, 1n+tp), 1n+tp, le1)
      +le3 = L.nat_le_trans(Nat.mul(e, 1n+tp), Nat.mul(Nat.div(s, 1n+tp), 1n+tp), s, le2, L.nat_align_down_le(s, tp))
      L.nat_le_lt_false(s, Nat.mul(e, 1n+tp), le3)

def pk_save_within_shared.dec(+s: Nat, +e: Nat, +tp: Nat, b1: Bool) -> {Nat.is_lt(s, Nat.mul(pk_save_within(b1, pk_save_from(Nat.is_le(e, Nat.div(s, 1n+tp)), e)), 1n+tp)) == False{} : Bool}:
  match b1:
    case False{}:
      pk_lt_zero(s)
    case True{}:
      pk_save_first_shared.dec(s, e, tp, Nat.is_le(e, Nat.div(s, 1n+tp)), {==})

# promise: the tiles a save leaves in a slot uncopied all lie inside the rows the parked prompt shares with the slot's entry.
# harm: a slot would keep another prompt's rows under the parked prompt's tokens, and a restore from it would change the output.
# catches: pk_save_first skips the entry's tiles whenever the entry can be read (the shared rows are ignored)
law pk_save_skips_shared_only:
  for +r: Bool
  for +s: Nat
  for +e: Nat
  for +tp: Nat
  for +p: Nat
  {Nat.is_lt(s, Nat.mul(pk_save_first(r, s, e, 1n+tp, p), 1n+tp)) == False{} : Bool}

def pk_save_skips_shared_only(r, s, e, tp, p):
  match r:
    case False{}:
      pk_lt_zero(s)
    case True{}:
      pk_save_within_shared.dec(s, e, tp, Nat.is_le(e, p))

def pk_save_within_position.inner(+e: Nat, +p: Nat, le: {Nat.is_le(e, p) == True{} : Bool}, b2: Bool) -> {Nat.is_lt(p, pk_save_from(b2, e)) == False{} : Bool}:
  match b2:
    case False{}:
      pk_lt_zero(p)
    case True{}:
      L.nat_le_lt_false(p, e, le)

def pk_save_within_position.dec(+s: Nat, +e: Nat, +t: Nat, +p: Nat, b1: Bool, e1: {b1 == Nat.is_le(e, p) : Bool}) -> {Nat.is_lt(p, pk_save_within(b1, pk_save_from(Nat.is_le(e, Nat.div(s, t)), e))) == False{} : Bool}:
  match b1:
    case False{}:
      pk_lt_zero(p)
    case True{}:
      pk_save_within_position.inner(e, p, Equal.sym(Bool, True{}, Nat.is_le(e, p), e1), Nat.is_le(e, Nat.div(s, t)))

# promise: a save never starts past the position being parked.
# harm: the slot would be said to hold the parked position with rows of a longer, older entry under it and no state for them.
# catches: pk_save_first ignores park_tiles (an entry that holds more tiles than are being parked is continued)
law pk_save_within_position:
  for +r: Bool
  for +s: Nat
  for +e: Nat
  for +t: Nat
  for +p: Nat
  {Nat.is_lt(p, pk_save_first(r, s, e, t, p)) == False{} : Bool}

def pk_save_within_position(r, s, e, t, p):
  match r:
    case False{}:
      pk_lt_zero(p)
    case True{}:
      pk_save_within_position.dec(s, e, t, p, Nat.is_le(e, p), {==})

# promise: a save into a slot whose entry cannot be read copies every tile.
# harm: tiles of a copy that failed would be taken for the parked prompt's rows.
# catches: pk_save_first ignores readable
law pk_save_unreadable_whole:
  for +s: Nat
  for +e: Nat
  for +t: Nat
  for +p: Nat
  {pk_save_first(False{}, s, e, t, p) == 0n : Nat}

def pk_save_unreadable_whole(s, e, t, p):
  {==}

# promise: some save into the slot of the same conversation leaves tiles the slot holds uncopied.
# catches: pk_save_first is constant 0, so that every turn of a conversation copies all of its rows again
law pk_save_can_continue:
  for +x: Nat
  {Nat.is_le(1n, pk_save_first(True{}, 8n, 4n, 2n, 6n)) == True{} : Bool}

def pk_save_can_continue(x):
  {==}

# promise: a used slot is never taken while a free one was found.
# harm: a parked prompt would be evicted with room left in the arena.
# catches: pk_victim_better compares the last use only (free slots are not preferred)
law pk_free_slot_first:
  for +u: Nat
  for +b: Nat
  {pk_victim_better(False{}, u, True{}, b) == False{} : Bool}

def pk_free_slot_first(u, b):
  {==}

# promise: a free slot is taken before a used one.
# catches: pk_victim_better is constant False, so that only the first slot is ever used
law pk_free_slot_taken:
  for +u: Nat
  for +b: Nat
  {pk_victim_better(True{}, u, False{}, b) == True{} : Bool}

def pk_free_slot_taken(u, b):
  {==}

# promise: a used slot is never a better one to take than itself.
# harm: the walk over the slots would never settle on one.
# catches: pk_victim_better compares the last use with Nat.is_le
law pk_victim_never_itself:
  for +u: Nat
  {pk_victim_better(False{}, u, False{}, u) == False{} : Bool}

def pk_victim_never_itself(u):
  G.g_nat_lt_irrefl(u)

# promise: of two used slots, each is never the better one to take than the other.
# harm: the slot taken would depend on the order the slots are looked at, and could change from one request to the next.
# catches: pk_victim_better is constant True between used slots
law pk_victim_one_way:
  for +u: Nat
  for +b: Nat
  {Bool.and(pk_victim_better(False{}, u, False{}, b), pk_victim_better(False{}, b, False{}, u)) == False{} : Bool}

def pk_victim_one_way(u, b):
  G.g_lt_lt_excl(u, b)

# promise: a save never takes the slot the request is about to be restored from.
# harm: with every slot in use, the prompt that is being asked for would be evicted to park the one it replaces, and prefilled again.
# catches: pk_slot_may_take is constant True
law pk_reserved_slot_kept:
  for +x: Nat
  {pk_slot_may_take(True{}) == False{} : Bool}

def pk_reserved_slot_kept(x):
  {==}

# promise: a save may take any slot the request is not restored from.
# catches: pk_slot_may_take is constant False, so that nothing is ever parked
law pk_other_slot_takable:
  for +x: Nat
  {pk_slot_may_take(False{}) == True{} : Bool}

def pk_other_slot_takable(x):
  {==}

# promise: between two slots that keep the same number of tiles, the eviction order decides.
# harm: a used slot would be evicted with a free one at hand, or the prompt used last before one not asked for.
# catches: pk_slot_better never takes a slot that keeps as many tiles as the best (ties go to the first slot looked at)
law pk_slot_tie_evicts_in_order:
  for +f: Nat
  for +fr: Bool
  for +u: Nat
  for +bfr: Bool
  for +bu: Nat
  {pk_slot_better(f, fr, u, f, bfr, bu) == pk_victim_better(fr, u, bfr, bu) : Bool}

def pk_slot_tie_evicts_in_order(f, fr, u, bfr, bu):
  %Equal.sym(Bool, Nat.is_lt(f, f), False{}, G.g_nat_lt_irrefl(f)) : {Bool.or(_, Bool.and(Nat.is_eq(f, f), pk_victim_better(fr, u, bfr, bu))) == pk_victim_better(fr, u, bfr, bu) : Bool}
  %Equal.sym(Bool, Nat.is_eq(f, f), True{}, G.g_nat_eq_refl(f)) : {Bool.or(False{}, Bool.and(_, pk_victim_better(fr, u, bfr, bu))) == pk_victim_better(fr, u, bfr, bu) : Bool}
  {==}

# promise: a request is never restored from an entry that cannot be read.
# harm: rows of a copy that failed or is in the middle of a write would be taken for a prompt's K/V rows.
# catches: pk_restore_pick ignores readable
law pk_unreadable_never_restored:
  for +b: Nat
  for +o: Nat
  for +e: Nat
  {pk_restore_pick(False{}, b, o, e) == False{} : Bool}

def pk_unreadable_never_restored(b, o, e):
  {==}

# promise: a request is restored from an entry only when that resumes it further than what it already has.
# harm: a restore that gives no more rows would overwrite the device's own rows for nothing, inside the time to first token.
# catches: pk_restore_pick takes any readable entry at its position (the best so far is ignored)
law pk_restore_gives_more:
  for +r: Bool
  for +b: Nat
  for +o: Nat
  for +e: Nat
  {Bool.and(pk_restore_pick(r, b, o, e), Nat.is_le(o, b)) == False{} : Bool}

def pk_restore_gives_more(r, b, o, e):
  G.g_and_tail(Bool.and(r, Nat.is_eq(o, e)), Nat.is_lt(b, o), Nat.is_le(o, b), G.g_lt_le_excl(b, o))

# promise: a request is restored from an entry only at the position the entry holds the state after.
# harm: a prefill resumed at another position would start from a state that is not the state after its rows.
# catches: pk_restore_pick does not compare the offer with the entry's position
law pk_restore_at_parked_state:
  for +r: Bool
  for +b: Nat
  for +o: Nat
  for +e: Nat
  {Bool.and(pk_restore_pick(r, b, o, e), Nat.is_ne(o, e)) == False{} : Bool}

def pk_restore_at_parked_state(r, b, o, e):
  pk_and3_not(r, Nat.is_eq(o, e), Nat.is_lt(b, o))

# promise: some readable entry that resumes a request further than the device does is taken.
# catches: pk_restore_pick is constant False, so that nothing is ever restored
law pk_some_parked_is_restored:
  for +x: Nat
  {pk_restore_pick(True{}, 0n, 4096n, 4096n) == True{} : Bool}

def pk_some_parked_is_restored(x):
  {==}

# promise: the tiles a restore leaves uncopied all lie inside the rows the device's held prompt shares with the entry's.
# harm: rows of another prompt left on the device under the restored prompt's tokens would change the output.
# catches: pk_restore_from skips every tile of the entry (the shared rows are ignored)
law pk_restore_skips_shared_only:
  for +s: Nat
  for +tp: Nat
  for +e: Nat
  {Nat.is_lt(s, Nat.mul(pk_restore_from(s, 1n+tp, e), 1n+tp)) == False{} : Bool}

def pk_restore_skips_shared_only(s, tp, e):
  +le1 = L.nat_min_le_r(e, Nat.div(s, 1n+tp))
  +le2 = L.nat_mul_le_mono_r(Nat.min(e, Nat.div(s, 1n+tp)), Nat.div(s, 1n+tp), 1n+tp, le1)
  +le3 = L.nat_le_trans(Nat.mul(Nat.min(e, Nat.div(s, 1n+tp)), 1n+tp), Nat.mul(Nat.div(s, 1n+tp), 1n+tp), s, le2, L.nat_align_down_le(s, tp))
  L.nat_le_lt_false(s, Nat.mul(Nat.min(e, Nat.div(s, 1n+tp)), 1n+tp), le3)

# promise: a restore never starts past the entry's last tile.
# harm: tiles past the entry's would be read from rows the slot never held.
# catches: pk_restore_from is the shared tiles alone (Nat.div(dev_shared_rows, tile))
law pk_restore_within_entry:
  for +s: Nat
  for +t: Nat
  for +e: Nat
  {Nat.is_le(pk_restore_from(s, t, e), e) == True{} : Bool}

def pk_restore_within_entry(s, t, e):
  L.nat_min_le_l(e, Nat.div(s, t))

# promise: some restore leaves a tile the device still holds uncopied.
# catches: pk_restore_from is constant 0, so that rows the device holds are copied again
law pk_restore_can_skip:
  for +x: Nat
  {Nat.is_le(1n, pk_restore_from(8n, 2n, 4n)) == True{} : Bool}

def pk_restore_can_skip(x):
  {==}

# promise: the position the host tier is told the device resumes from is never before what a parked entry gives.
# harm: the host tier would restore rows from host memory that the card is about to copy back itself, inside the time to first token.
# catches: pk_offer ignores the parked entry (the device's own position alone)
law pk_offer_covers_parked:
  for o: Nat
  for p: Nat
  {Nat.is_le(p, pk_offer(o, p)) == True{} : Bool}

def pk_offer_covers_parked(o, p):
  L.nat_max_ge_r(o, p)

# promise: the position the host tier is told the device resumes from is never before the device's own.
# catches: pk_offer is the parked entry's position alone, so that a request the device resumes further is restored from host memory
law pk_offer_covers_device:
  for o: Nat
  for p: Nat
  {Nat.is_le(o, pk_offer(o, p)) == True{} : Bool}

def pk_offer_covers_device(o, p):
  L.nat_max_ge_l(o, p)

# promise: an entry without a ring image never has one put back.
# harm: ring bytes of another prompt would be given to the drafter as this prompt's context rows.
# catches: pk_ring_use ignores has_image
law pk_no_image_no_ring:
  for +f: Nat
  for +r: Nat
  {pk_ring_use(False{}, f, r) == False{} : Bool}

def pk_no_image_no_ring(f, r):
  {==}

# promise: a ring image with no valid row before the resume point is never put back.
# harm: bytes would be copied that the drafter may not read, and it would be told that rows before the image's first valid one may be read.
# catches: pk_ring_use puts every image back (the resume point is ignored)
law pk_ring_image_serves:
  for +h: Bool
  for +f: Nat
  for +r: Nat
  {Bool.and(pk_ring_use(h, f, r), Nat.is_le(r, f)) == False{} : Bool}

def pk_ring_image_serves(h, f, r):
  G.g_and_tail(h, Nat.is_lt(f, r), Nat.is_le(r, f), G.g_lt_le_excl(f, r))

# promise: some image with a valid row before the resume point is put back.
# catches: pk_ring_use is constant False, so that a restored turn drafts from its own tail only
law pk_some_ring_image_used:
  for +x: Nat
  {pk_ring_use(True{}, 0n, 4096n) == True{} : Bool}

def pk_some_ring_image_used(x):
  {==}

# promise: an entry whose copy into the slot failed can never be read, whatever state it was in before.
# harm: a slot holding part of a copy would be restored from as if it held a prompt's rows.
# catches: PkWriting + PkWriteFail goes to PkReady
law pk_failed_write_never_readable:
  for l: PkLife
  {pk_may_read(pk_step(pk_step(l, PkBeginWrite{}), PkWriteFail{})) == False{} : Bool}

def pk_failed_write_never_readable(l):
  match l:
    case PkFree{}:
      {==}
    case PkWriting{}:
      {==}
    case PkReady{}:
      {==}
    case PkReading{}:
      {==}

# promise: an entry in the middle of a copy into its slot becomes readable only when that copy succeeded.
# harm: a request that arrives during a save would be restored from rows not all written yet.
# catches: PkWriting + PkBeginRead goes to PkReady
law pk_writing_reads_after_ok:
  for ev: PkEv
  {Bool.and(pk_may_read(pk_step(PkWriting{}, ev)), Bool.not(pk_is_write_ok(ev))) == False{} : Bool}

def pk_writing_reads_after_ok(ev):
  match ev:
    case PkBeginWrite{}:
      {==}
    case PkWriteOk{}:
      {==}
    case PkWriteFail{}:
      {==}
    case PkBeginRead{}:
      {==}
    case PkReadOk{}:
      {==}
    case PkReadFail{}:
      {==}
    case PkDrop{}:
      {==}

# promise: a slot in the middle of a copy into it becomes readable within two steps only when one of them is that copy's success.
# harm: a read that "ends" on a slot that was never written whole would make it readable.
# catches: PkWriting + PkBeginRead goes to PkReading (a PkReadOk then makes the slot readable)
law pk_writing_needs_write_ok:
  for e1: PkEv
  for e2: PkEv
  {Bool.and(pk_may_read(pk_step(pk_step(PkWriting{}, e1), e2)), Bool.not(Bool.or(pk_is_write_ok(e1), pk_is_write_ok(e2)))) == False{} : Bool}

def pk_writing_needs_write_ok(e1, e2):
  match e1 e2:
    case PkBeginWrite{} PkBeginWrite{}:
      {==}
    case PkBeginWrite{} PkWriteOk{}:
      {==}
    case PkBeginWrite{} PkWriteFail{}:
      {==}
    case PkBeginWrite{} PkBeginRead{}:
      {==}
    case PkBeginWrite{} PkReadOk{}:
      {==}
    case PkBeginWrite{} PkReadFail{}:
      {==}
    case PkBeginWrite{} PkDrop{}:
      {==}
    case PkWriteOk{} PkBeginWrite{}:
      {==}
    case PkWriteOk{} PkWriteOk{}:
      {==}
    case PkWriteOk{} PkWriteFail{}:
      {==}
    case PkWriteOk{} PkBeginRead{}:
      {==}
    case PkWriteOk{} PkReadOk{}:
      {==}
    case PkWriteOk{} PkReadFail{}:
      {==}
    case PkWriteOk{} PkDrop{}:
      {==}
    case PkWriteFail{} PkBeginWrite{}:
      {==}
    case PkWriteFail{} PkWriteOk{}:
      {==}
    case PkWriteFail{} PkWriteFail{}:
      {==}
    case PkWriteFail{} PkBeginRead{}:
      {==}
    case PkWriteFail{} PkReadOk{}:
      {==}
    case PkWriteFail{} PkReadFail{}:
      {==}
    case PkWriteFail{} PkDrop{}:
      {==}
    case PkBeginRead{} PkBeginWrite{}:
      {==}
    case PkBeginRead{} PkWriteOk{}:
      {==}
    case PkBeginRead{} PkWriteFail{}:
      {==}
    case PkBeginRead{} PkBeginRead{}:
      {==}
    case PkBeginRead{} PkReadOk{}:
      {==}
    case PkBeginRead{} PkReadFail{}:
      {==}
    case PkBeginRead{} PkDrop{}:
      {==}
    case PkReadOk{} PkBeginWrite{}:
      {==}
    case PkReadOk{} PkWriteOk{}:
      {==}
    case PkReadOk{} PkWriteFail{}:
      {==}
    case PkReadOk{} PkBeginRead{}:
      {==}
    case PkReadOk{} PkReadOk{}:
      {==}
    case PkReadOk{} PkReadFail{}:
      {==}
    case PkReadOk{} PkDrop{}:
      {==}
    case PkReadFail{} PkBeginWrite{}:
      {==}
    case PkReadFail{} PkWriteOk{}:
      {==}
    case PkReadFail{} PkWriteFail{}:
      {==}
    case PkReadFail{} PkBeginRead{}:
      {==}
    case PkReadFail{} PkReadOk{}:
      {==}
    case PkReadFail{} PkReadFail{}:
      {==}
    case PkReadFail{} PkDrop{}:
      {==}
    case PkDrop{} PkBeginWrite{}:
      {==}
    case PkDrop{} PkWriteOk{}:
      {==}
    case PkDrop{} PkWriteFail{}:
      {==}
    case PkDrop{} PkBeginRead{}:
      {==}
    case PkDrop{} PkReadOk{}:
      {==}
    case PkDrop{} PkReadFail{}:
      {==}
    case PkDrop{} PkDrop{}:
      {==}

# promise: a free slot never becomes readable in one step.
# harm: a slot nothing was copied into would be restored from.
# catches: PkFree + PkWriteOk goes to PkReady
law pk_free_never_readable:
  for ev: PkEv
  {pk_may_read(pk_step(PkFree{}, ev)) == False{} : Bool}

def pk_free_never_readable(ev):
  match ev:
    case PkBeginWrite{}:
      {==}
    case PkWriteOk{}:
      {==}
    case PkWriteFail{}:
      {==}
    case PkBeginRead{}:
      {==}
    case PkReadOk{}:
      {==}
    case PkReadFail{}:
      {==}
    case PkDrop{}:
      {==}

# promise: an entry whose copy back to the device failed is not read again.
# harm: a slot whose copy stopped part-way may be in use by a transport that is no longer trusted.
# catches: PkReading + PkReadFail goes back to PkReady
law pk_failed_read_frees:
  for l: PkLife
  {pk_may_read(pk_step(pk_step(l, PkBeginRead{}), PkReadFail{})) == False{} : Bool}

def pk_failed_read_frees(l):
  match l:
    case PkFree{}:
      {==}
    case PkWriting{}:
      {==}
    case PkReady{}:
      {==}
    case PkReading{}:
      {==}

# promise: a slot that was written whole can be read, and can be read again after a restore from it.
# catches: PkWriting + PkWriteOk stays PkWriting, so that nothing parked is ever restored
law pk_written_entry_readable:
  for l: PkLife
  {Bool.and(pk_may_read(pk_step(pk_step(PkFree{}, PkBeginWrite{}), PkWriteOk{})), pk_may_read(pk_step(pk_step(PkReady{}, PkBeginRead{}), PkReadOk{}))) == True{} : Bool}

def pk_written_entry_readable(l):
  {==}

# promise: a slot whose copy in or out failed, and a dropped slot, are free: nothing of them is kept.
# harm: a slot left in the middle of a copy could become readable by a later event without being written whole.
# catches: PkWriting + PkWriteFail goes to PkReading (a later PkReadOk then makes the slot readable)
law pk_failed_copy_frees_slot:
  for l: PkLife
  {Bool.and(Bool.and(pk_is_free(pk_step(PkWriting{}, PkWriteFail{})), pk_is_free(pk_step(PkReading{}, PkReadFail{}))), pk_is_free(pk_step(l, PkDrop{}))) == True{} : Bool}

def pk_failed_copy_frees_slot(l):
  match l:
    case PkFree{}:
      {==}
    case PkWriting{}:
      {==}
    case PkReady{}:
      {==}
    case PkReading{}:
      {==}

# promise: a free slot becomes readable in two steps only by a copy into it that starts and succeeds.
# harm: a slot nothing was copied into would be restored from.
# catches: the fallthrough of pk_step returns PkReading for a free slot (a PkReadOk then makes it readable)
law pk_free_needs_whole_write:
  for e1: PkEv
  for e2: PkEv
  {Bool.and(pk_may_read(pk_step(pk_step(PkFree{}, e1), e2)), Bool.not(Bool.and(pk_is_begin_write(e1), pk_is_write_ok(e2)))) == False{} : Bool}

def pk_free_needs_whole_write(e1, e2):
  match e1 e2:
    case PkBeginWrite{} PkBeginWrite{}:
      {==}
    case PkBeginWrite{} PkWriteOk{}:
      {==}
    case PkBeginWrite{} PkWriteFail{}:
      {==}
    case PkBeginWrite{} PkBeginRead{}:
      {==}
    case PkBeginWrite{} PkReadOk{}:
      {==}
    case PkBeginWrite{} PkReadFail{}:
      {==}
    case PkBeginWrite{} PkDrop{}:
      {==}
    case PkWriteOk{} PkBeginWrite{}:
      {==}
    case PkWriteOk{} PkWriteOk{}:
      {==}
    case PkWriteOk{} PkWriteFail{}:
      {==}
    case PkWriteOk{} PkBeginRead{}:
      {==}
    case PkWriteOk{} PkReadOk{}:
      {==}
    case PkWriteOk{} PkReadFail{}:
      {==}
    case PkWriteOk{} PkDrop{}:
      {==}
    case PkWriteFail{} PkBeginWrite{}:
      {==}
    case PkWriteFail{} PkWriteOk{}:
      {==}
    case PkWriteFail{} PkWriteFail{}:
      {==}
    case PkWriteFail{} PkBeginRead{}:
      {==}
    case PkWriteFail{} PkReadOk{}:
      {==}
    case PkWriteFail{} PkReadFail{}:
      {==}
    case PkWriteFail{} PkDrop{}:
      {==}
    case PkBeginRead{} PkBeginWrite{}:
      {==}
    case PkBeginRead{} PkWriteOk{}:
      {==}
    case PkBeginRead{} PkWriteFail{}:
      {==}
    case PkBeginRead{} PkBeginRead{}:
      {==}
    case PkBeginRead{} PkReadOk{}:
      {==}
    case PkBeginRead{} PkReadFail{}:
      {==}
    case PkBeginRead{} PkDrop{}:
      {==}
    case PkReadOk{} PkBeginWrite{}:
      {==}
    case PkReadOk{} PkWriteOk{}:
      {==}
    case PkReadOk{} PkWriteFail{}:
      {==}
    case PkReadOk{} PkBeginRead{}:
      {==}
    case PkReadOk{} PkReadOk{}:
      {==}
    case PkReadOk{} PkReadFail{}:
      {==}
    case PkReadOk{} PkDrop{}:
      {==}
    case PkReadFail{} PkBeginWrite{}:
      {==}
    case PkReadFail{} PkWriteOk{}:
      {==}
    case PkReadFail{} PkWriteFail{}:
      {==}
    case PkReadFail{} PkBeginRead{}:
      {==}
    case PkReadFail{} PkReadOk{}:
      {==}
    case PkReadFail{} PkReadFail{}:
      {==}
    case PkReadFail{} PkDrop{}:
      {==}
    case PkDrop{} PkBeginWrite{}:
      {==}
    case PkDrop{} PkWriteOk{}:
      {==}
    case PkDrop{} PkWriteFail{}:
      {==}
    case PkDrop{} PkBeginRead{}:
      {==}
    case PkDrop{} PkReadOk{}:
      {==}
    case PkDrop{} PkReadFail{}:
      {==}
    case PkDrop{} PkDrop{}:
      {==}

# promise: only the event that makes a slot in the middle of a write readable counts as its success, and only the event that starts a write on a free slot counts as its start.
# harm: a failed write taken for a success would make a slot with part of a copy readable.
# catches: pk_is_write_ok is True for PkWriteFail
law pk_write_events_mean_it:
  for ev: PkEv
  {Bool.or(Bool.and(pk_is_write_ok(ev), Bool.not(pk_may_read(pk_step(PkWriting{}, ev)))), Bool.and(pk_is_begin_write(ev), pk_is_free(pk_step(PkFree{}, ev)))) == False{} : Bool}

def pk_write_events_mean_it(ev):
  match ev:
    case PkBeginWrite{}:
      {==}
    case PkWriteOk{}:
      {==}
    case PkWriteFail{}:
      {==}
    case PkBeginRead{}:
      {==}
    case PkReadOk{}:
      {==}
    case PkReadFail{}:
      {==}
    case PkDrop{}:
      {==}

# promise: a readable entry that is written again, whole, is readable again.
# catches: PkReady + PkBeginWrite goes to PkFree, so that a conversation's next turn can never be parked into its own slot
law pk_rewritten_entry_readable:
  for +x: Nat
  {pk_may_read(pk_step(pk_step(PkReady{}, PkBeginWrite{}), PkWriteOk{})) == True{} : Bool}

def pk_rewritten_entry_readable(x):
  {==}

# promise: a dropped entry can never be read, whatever state it was in.
# harm: an entry dropped because its rows are no longer trusted would be restored from.
# catches: PkReady + PkDrop stays PkReady
law pk_dropped_never_readable:
  for l: PkLife
  {pk_may_read(pk_step(l, PkDrop{})) == False{} : Bool}

def pk_dropped_never_readable(l):
  match l:
    case PkFree{}:
      {==}
    case PkWriting{}:
      {==}
    case PkReady{}:
      {==}
    case PkReading{}:
      {==}

def pk_and_not_l(+a: Bool, +b: Bool) -> {Bool.and(Bool.and(a, b), Bool.not(a)) == False{} : Bool}:
  match a:
    case True{}:
      G.g_bool_and_false_r(b)
    case False{}:
      {==}

# promise: an engine with one lane, uniform cache rows, and at least one kept position may plan a single-width parking arena.
# catches: pk_may_plan_layout always returns False{}
law pk_uniform_one_lane_may_plan:
  for +k: Nat
  {pk_may_plan_layout(1n, 1n+k, True{}) == True{} : Bool}

def pk_uniform_one_lane_may_plan(k):
  {==}

# promise: a load whose K/V caches do not share a uniform row width never plans a single-width parking arena.
# harm: parking a multi-width cache (such as k8v4) under one row width would copy past the narrower V or scale buffers.
# catches: pk_may_plan_layout ignores uniform_rows and returns pk_may_plan(lanes, kept_positions)
law pk_plan_needs_uniform_rows:
  for +l: Nat
  for +k: Nat
  {pk_may_plan_layout(l, k, False{}) == False{} : Bool}

def pk_plan_needs_uniform_rows(l, k):
  G.g_bool_and_false_r(pk_may_plan(l, k))

# promise: a single-width parking plan is never allowed when the base lane and kept-position plan rule refuses it.
# harm: parking could be planned on multi-lane engines or with zero kept positions.
# catches: pk_may_plan_layout returns uniform_rows without checking pk_may_plan
law pk_plan_layout_needs_base:
  for +l: Nat
  for +k: Nat
  for +u: Bool
  {Bool.and(pk_may_plan_layout(l, k, u), Bool.not(pk_may_plan(l, k))) == False{} : Bool}

def pk_plan_layout_needs_base(l, k, u):
  pk_and_not_l(pk_may_plan(l, k), u)
