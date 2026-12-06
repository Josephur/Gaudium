# Lane turns: how the lanes of one engine share the card while a prompt is prefilled.
#
# A prefill runs tile by tile. Between two tiles the lane loop may give the card to the lanes
# that decode, or to another lane that prefills. This file decides:
#   - whose turn it is (a prefill slice, a decode step, or nothing to do), so that a decoding
#     lane steps after every slice and a prefilling lane gets its slice once the decode time it
#     owes is paid;
#   - the decode time owed after a slice, and what a decode step pays of it;
#   - which prefilling lane goes first (one passed over too long, else the one with the fewest
#     tiles left);
#   - when a tile in flight must be drained, when a tile is a prompt's last, and when no decode
#     step may be queued ahead.
#
# The lane lifecycle itself (free, prefill, decode, drain) is `ln_step` in `lanes.bend`: a lane
# stays in its prefill state from admission to its last tile.

import Base
import nat_lemmas.bend as L
import lemmas.bend as G
import lanes.bend as LN

# ============================================================================
# 1. Whose turn it is
# ============================================================================

type LaneTurn is Data:
  LtIdle{}
  LtPrefill{}
  LtDecode{}

def lt_is_idle(t: LaneTurn) -> Bool:
  match t:
    case LtIdle{}:
      True{}
    case _:
      False{}

def lt_is_prefill(t: LaneTurn) -> Bool:
  match t:
    case LtPrefill{}:
      True{}
    case _:
      False{}

def lt_is_decode(t: LaneTurn) -> Bool:
  match t:
    case LtDecode{}:
      True{}
    case _:
      False{}

# The turn while lanes prefill and lanes decode: the decoding lanes step until the decode time
# owed (`owed`) is paid, then a prefilling lane runs a slice.
def lt_turn_shared(+owed: Nat) -> LaneTurn:
  match owed:
    case 0n:
      LtPrefill{}
    case 1n+p:
      LtDecode{}

# The turn with no decode step in flight.
def lt_turn_free(prefilling: Bool, decoding: Bool, +owed: Nat) -> LaneTurn:
  match prefilling decoding:
    case False{} False{}:
      LtIdle{}
    case False{} True{}:
      LtDecode{}
    case True{} False{}:
      LtPrefill{}
    case True{} True{}:
      lt_turn_shared(owed)

# What the lane loop does next. `prefilling`: a lane has prompt tiles left; `decoding`: a lane
# decodes; `ahead`: a decode step queued ahead is in flight (it lands before anything else);
# `owed`: the decode time the decoding lanes are owed before the next prefill slice.
def lt_turn(prefilling: Bool, decoding: Bool, ahead: Bool, +owed: Nat) -> LaneTurn:
  match ahead:
    case True{}:
      LtDecode{}
    case False{}:
      lt_turn_free(prefilling, decoding, owed)

# ============================================================================
# 2. The decode time owed
# ============================================================================

# The share of a slice of `slice` time units the decoding lanes are given: every busy lane the
# same time (`decoding` lanes decode, `prefilling` lanes prefill).
def lt_owed_share(+slice: Nat, +decoding: Nat, +prefilling: Nat) -> Nat:
  Nat.div(Nat.mul(slice, decoding), Nat.max(1n, prefilling))

# The decode time owed after a prefill slice that took `slice`: the lanes' share of it, at least
# one unit (a decoding lane steps after every slice) and at most `cap` (a prefilling lane never
# waits longer than that for its next slice).
# rusty-bends: total
def lt_owed_after_slice(+slice: Nat, +decoding: Nat, +prefilling: Nat, +cap: Nat) -> Nat:
  Nat.max(1n, Nat.min(lt_owed_share(Nat.min(slice, cap), decoding, prefilling), cap))

# The decode time still owed after a decode step that took `step`: a step always pays at least
# one unit, so the debt ends.
def lt_owed_after_step(+owed: Nat, +step: Nat) -> Nat:
  Nat.sub(owed, Nat.max(1n, step))

# ============================================================================
# 3. Which prefilling lane goes first
# ============================================================================

# The slice clock after a slice at clock `c`: the lane that ran the slice is stamped with it,
# and a lane that enters prefill is stamped with the clock as it stands.
def lt_slice_clock(+c: Nat) -> Nat:
  Nat.add(1n, c)

# Has a prefilling lane been passed over too long? `stamp`: the clock at its last slice (or at
# its admission); `now`: the clock; `patience`: the slices of other lanes it may wait through.
def lt_prefill_overdue(+stamp: Nat, +now: Nat, +patience: Nat) -> Bool:
  Nat.is_lt(patience, Nat.sub(now, stamp))

# Between two lanes that are not overdue: the lane with fewer tiles left goes first (a short
# prompt is not held behind a long one, and of two equal prompts the one that started keeps
# going instead of both ending last); between equals, the older stamp.
def lt_prefill_fewer(+a_left: Nat, +a_stamp: Nat, +b_left: Nat, +b_stamp: Nat) -> Bool:
  Bool.or(Nat.is_lt(a_left, b_left), Bool.and(Nat.is_eq(a_left, b_left), Nat.is_lt(a_stamp, b_stamp)))

# Does prefilling lane a go before prefilling lane b? An overdue lane goes before one that is
# not (the starvation bound), and of two overdue lanes the one that waited longer.
def lt_prefill_before(a_over: Bool, b_over: Bool, +a_left: Nat, +a_stamp: Nat, +b_left: Nat, +b_stamp: Nat) -> Bool:
  match a_over b_over:
    case True{} True{}:
      Nat.is_lt(a_stamp, b_stamp)
    case True{} False{}:
      True{}
    case False{} True{}:
      False{}
    case False{} False{}:
      lt_prefill_fewer(a_left, a_stamp, b_left, b_stamp)

# ============================================================================
# 4. A tile in flight, a prompt's last tile, a step queued ahead
# ============================================================================

# Must the prefill tile in flight be drained before the next piece of work? `in_flight`: a tile
# is launched and not synced; `same`: the next work is the next tile of the same lane (its host
# work overlaps the tile on the card). Everything else waits for the tile.
def lt_drain_before(in_flight: Bool, same: Bool) -> Bool:
  Bool.and(in_flight, Bool.not(same))

# Is the next tile of a prefill of `total` tiles, `done` of them run, its last? The readout of
# the prompt's last row and the request's first token follow it in the same slice.
def lt_slice_last(+done: Nat, +total: Nat) -> Bool:
  Nat.is_le(Nat.sub(total, done), 1n)

# Is queueing a decode step ahead held back? While a request waits for a lane (`waiting`), and
# while a lane prefills (`prefilling`): its next tile must not start under a step in flight.
def lt_ahead_held(waiting: Bool, prefilling: Bool) -> Bool:
  Bool.or(waiting, prefilling)

# ============================================================================
# 5. Laws
# ============================================================================

# promise: in the laws of this file, an idle turn means `LtIdle{}`.
# catches: lt_is_idle always `False{}` (every law stated through it would hold for any lt_turn)
law lt_is_idle_names_idle:
  {lt_is_idle(LtIdle{}) == True{} : Bool}

def lt_is_idle_names_idle():
  {==}

# promise: in the laws of this file, a prefill turn means `LtPrefill{}`.
# catches: lt_is_prefill always `False{}` (every law stated through it would hold for any lt_turn)
law lt_is_prefill_names_prefill:
  {lt_is_prefill(LtPrefill{}) == True{} : Bool}

def lt_is_prefill_names_prefill():
  {==}

# promise: in the laws of this file, a decode turn means `LtDecode{}`.
# catches: lt_is_decode always `False{}` (every law stated through it would hold for any lt_turn)
law lt_is_decode_names_decode:
  {lt_is_decode(LtDecode{}) == True{} : Bool}

def lt_is_decode_names_decode():
  {==}

# promise: a prefill slice is only run when a lane has prompt tiles left.
# catches: lt_turn's `False{} True{}` and `True{} False{}` arms swapped (a prefill turn with only decoding lanes)
law lt_turn_prefill_needs_lane:
  for d: Bool
  for a: Bool
  for +o: Nat
  {lt_is_prefill(lt_turn(False{}, d, a, o)) == False{} : Bool}

def lt_turn_prefill_needs_lane(d, a, o):
  match d a:
    case True{} True{}: {==}
    case True{} False{}: {==}
    case False{} True{}: {==}
    case False{} False{}: {==}

# promise: a decode step is only run when a lane decodes or a step queued ahead is in flight.
# catches: lt_turn's `True{} False{}` arm returns `lt_turn_shared(owed)` (a decode turn with no decoding lane while time is owed)
law lt_turn_decode_needs_lane:
  for p: Bool
  for +o: Nat
  {lt_is_decode(lt_turn(p, False{}, False{}, o)) == False{} : Bool}

def lt_turn_decode_needs_lane(p, o):
  match p:
    case True{}: {==}
    case False{}: {==}

# promise: the lane loop never idles while a lane prefills or decodes.
# catches: lt_turn_shared returns `LtIdle{}` while decode time is owed
law lt_turn_busy_never_idle:
  for p: Bool
  for d: Bool
  for a: Bool
  for +o: Nat
  {Bool.and(Bool.or(p, d), lt_is_idle(lt_turn(p, d, a, o))) == False{} : Bool}

def lt_turn_busy_never_idle(p, d, a, o):
  match p d a:
    case False{} False{} True{}: {==}
    case False{} False{} False{}: {==}
    case False{} True{} True{}: {==}
    case False{} True{} False{}: {==}
    case True{} False{} True{}: {==}
    case True{} False{} False{}: {==}
    case True{} True{} True{}: {==}
    case True{} True{} False{}:
      match o:
        case 0n: {==}
        case 1n+op: {==}

# promise: no prefill slice starts while a decode step queued ahead is in flight.
# catches: lt_turn ignores `ahead` (its `True{}` arm decides as its `False{}` arm does)
law lt_turn_lands_ahead:
  for p: Bool
  for d: Bool
  for +o: Nat
  {lt_is_prefill(lt_turn(p, d, True{}, o)) == False{} : Bool}

def lt_turn_lands_ahead(p, d, o):
  {==}

# promise: while decode time is owed, the decoding lanes step before the next prefill slice.
# catches: lt_turn_shared returns `LtPrefill{}` for every `owed` (the debt is ignored)
law lt_turn_owed_goes_to_decode:
  for p: Bool
  for a: Bool
  for +o: Nat
  {lt_turn(p, True{}, a, 1n+o) == LtDecode{} : LaneTurn}

def lt_turn_owed_goes_to_decode(p, a, o):
  match p a:
    case True{} True{}: {==}
    case True{} False{}: {==}
    case False{} True{}: {==}
    case False{} False{}: {==}

# promise: once the decode time owed is paid, a prefilling lane gets the next turn.
# catches: lt_turn_shared returns `LtDecode{}` for every `owed` (a prefilling lane never gets a slice while another decodes)
law lt_turn_paid_goes_to_prefill:
  for d: Bool
  {lt_turn(True{}, d, False{}, 0n) == LtPrefill{} : LaneTurn}

def lt_turn_paid_goes_to_prefill(d):
  match d:
    case True{}: {==}
    case False{}: {==}

def lt_turn_max_one_aux(p: Bool, a: Bool, +x: Nat) -> {lt_turn(p, True{}, a, Nat.max(1n, x)) == LtDecode{} : LaneTurn}:
  match p a:
    case False{} True{}: {==}
    case False{} False{}: {==}
    case True{} True{}: {==}
    case True{} False{}:
      match x:
        case 0n: {==}
        case 1n+xp: {==}

# promise: after every prefill slice, a decoding lane steps before the next slice.
# catches: lt_owed_after_slice without its floor of one unit (`Nat.max(1n, ..)` dropped: a slice shorter than one unit owes nothing)
law lt_decode_follows_slice:
  for p: Bool
  for a: Bool
  for +s: Nat
  for +d: Nat
  for +pf: Nat
  for +c: Nat
  {lt_turn(p, True{}, a, lt_owed_after_slice(s, d, pf, c)) == LtDecode{} : LaneTurn}

def lt_decode_follows_slice(p, a, s, d, pf, c):
  lt_turn_max_one_aux(p, a, Nat.min(lt_owed_share(Nat.min(s, c), d, pf), c))

# promise: the decode time owed after a slice is never less than one unit.
# catches: the floor replaced by zero (`Nat.max(0n, ..)`)
law lt_owed_at_least_one:
  for +s: Nat
  for +d: Nat
  for +pf: Nat
  for +c: Nat
  {Nat.is_le(1n, lt_owed_after_slice(s, d, pf, c)) == True{} : Bool}

def lt_owed_at_least_one(s, d, pf, c):
  L.nat_max_ge_l(1n, Nat.min(lt_owed_share(Nat.min(s, c), d, pf), c))

# promise: the decode time owed after a slice never exceeds the cap (or one unit, when the cap is below it).
# catches: the cap dropped (`Nat.min(share, cap)` replaced by `share`)
law lt_owed_within_cap:
  for +s: Nat
  for +d: Nat
  for +pf: Nat
  for +c: Nat
  {Nat.is_le(lt_owed_after_slice(s, d, pf, c), Nat.max(1n, c)) == True{} : Bool}

def lt_owed_within_cap(s, d, pf, c):
  G.g_nat_max_le(
    1n,
    Nat.min(lt_owed_share(Nat.min(s, c), d, pf), c),
    Nat.max(1n, c),
    L.nat_max_ge_l(1n, c),
    L.nat_le_trans(
      Nat.min(lt_owed_share(Nat.min(s, c), d, pf), c),
      c,
      Nat.max(1n, c),
      L.nat_min_le_r(lt_owed_share(Nat.min(s, c), d, pf), c),
      L.nat_max_ge_r(1n, c)
    )
  )

def lt_sub_succ_lt(+o: Nat, +m: Nat) -> {Nat.is_lt(Nat.sub(1n+o, 1n+m), 1n+o) == True{} : Bool}:
  L.nat_le_lt_trans(Nat.sub(o, m), o, 1n+o, G.g_nat_sub_le_self(o, m), L.nat_lt_succ_self(o))

# promise: every decode step pays some of the decode time owed, so the debt ends and the prefilling lane gets its slice.
# catches: a step shorter than one unit pays nothing (`Nat.max(1n, step)` replaced by `step`)
law lt_owed_step_pays:
  for +o: Nat
  for +s: Nat
  {Nat.is_lt(lt_owed_after_step(1n+o, s), 1n+o) == True{} : Bool}

def lt_owed_step_pays(o, s):
  match s:
    case 0n:
      lt_sub_succ_lt(o, 0n)
    case 1n+sp:
      lt_sub_succ_lt(o, sp)

# promise: a decode step never adds to the decode time owed.
# catches: the step's time added to the debt (`Nat.sub` replaced by `Nat.add`)
law lt_owed_step_never_grows:
  for +o: Nat
  for +s: Nat
  {Nat.is_le(lt_owed_after_step(o, s), o) == True{} : Bool}

def lt_owed_step_never_grows(o, s):
  G.g_nat_sub_le_self(o, Nat.max(1n, s))

def lt_le_sub_add(+o: Nat, +m: Nat) -> {Nat.is_le(o, Nat.add(Nat.sub(o, m), m)) == True{} : Bool}:
  match o m:
    case 0n 0n:
      {==}
    case 0n 1n+mp:
      L.nat_le_zero(Nat.add(Nat.sub(0n, 1n+mp), 1n+mp))
    case 1n+op 0n:
      L.nat_add_le_r(op, 0n)
    case 1n+op 1n+mp:
      %Equal.sym(Nat, Nat.add(Nat.sub(op, mp), 1n+mp), 1n+Nat.add(Nat.sub(op, mp), mp), L.nat_add_succ_r(Nat.sub(op, mp), mp)) : {Nat.is_le(1n+op, _) == True{} : Bool}
      lt_le_sub_add(op, mp)

# promise: a decode step is charged no more than the time it took (one unit at least), so the decoding lanes get the decode time they are owed.
# catches: every step clears the whole debt (lt_owed_after_step returns `0n`: one step per prefill slice, whatever is owed)
law lt_owed_step_charges_its_time:
  for +o: Nat
  for +s: Nat
  {Nat.is_le(o, Nat.add(lt_owed_after_step(o, s), Nat.max(1n, s))) == True{} : Bool}

def lt_owed_step_charges_its_time(o, s):
  lt_le_sub_add(o, Nat.max(1n, s))

def lt_sub_add_le_max(+o: Nat, +s: Nat) -> {Nat.is_le(Nat.add(Nat.sub(o, s), s), Nat.max(o, s)) == True{} : Bool}:
  match o s:
    case 0n 0n:
      {==}
    case 0n 1n+sp:
      L.nat_le_refl(1n+sp)
    case 1n+op 0n:
      %Equal.sym(Nat, Nat.add(op, 0n), op, L.nat_add_zero_r(op)) : {Nat.is_le(_, op) == True{} : Bool}
      L.nat_le_refl(op)
    case 1n+op 1n+sp:
      %Equal.sym(Nat, Nat.add(Nat.sub(op, sp), 1n+sp), 1n+Nat.add(Nat.sub(op, sp), sp), L.nat_add_succ_r(Nat.sub(op, sp), sp)) : {Nat.is_le(_, Nat.max(1n+op, 1n+sp)) == True{} : Bool}
      lt_sub_add_le_max(op, sp)

def lt_sub_one_le_max(+o: Nat) -> {Nat.is_le(Nat.add(Nat.sub(o, 1n), 0n), Nat.max(o, 0n)) == True{} : Bool}:
  %Equal.sym(Nat, Nat.add(Nat.sub(o, 1n), 0n), Nat.sub(o, 1n), L.nat_add_zero_r(Nat.sub(o, 1n))) : {Nat.is_le(_, Nat.max(o, 0n)) == True{} : Bool}
  L.nat_le_trans(Nat.sub(o, 1n), o, Nat.max(o, 0n), G.g_nat_sub_le_self(o, 1n), L.nat_max_ge_l(o, 0n))

# promise: a decode step pays all the time it took, so a prefilling lane gets its next slice after no more decode time than is owed (and one step).
# catches: every step pays one unit whatever it took (`Nat.sub(owed, 1n)`: the debt lasts as many steps as it has units)
law lt_owed_step_pays_its_time:
  for +o: Nat
  for +s: Nat
  {Nat.is_le(Nat.add(lt_owed_after_step(o, s), s), Nat.max(o, s)) == True{} : Bool}

def lt_owed_step_pays_its_time(o, s):
  match s:
    case 0n:
      lt_sub_one_le_max(o)
    case 1n+sp:
      lt_sub_add_le_max(o, 1n+sp)

def lt_fewer_excl(+al: Nat, +as: Nat, +bl: Nat, +bs: Nat) -> {Bool.and(lt_prefill_fewer(al, as, bl, bs), lt_prefill_fewer(bl, bs, al, as)) == False{} : Bool}:
  match al bl:
    case 0n 0n:
      G.g_lt_lt_excl(as, bs)
    case 0n 1n+bp:
      {==}
    case 1n+ap 0n:
      {==}
    case 1n+ap 1n+bp:
      lt_fewer_excl(ap, as, bp, bs)

# promise: of two prefilling lanes, never each goes before the other.
# catches: the order between two overdue lanes made non-strict (`Nat.is_lt` replaced by `Nat.is_le`)
law lt_prefill_order_strict:
  for ao: Bool
  for bo: Bool
  for +al: Nat
  for +as: Nat
  for +bl: Nat
  for +bs: Nat
  {Bool.and(lt_prefill_before(ao, bo, al, as, bl, bs), lt_prefill_before(bo, ao, bl, bs, al, as)) == False{} : Bool}

def lt_prefill_order_strict(ao, bo, al, as, bl, bs):
  match ao bo:
    case True{} True{}:
      G.g_lt_lt_excl(as, bs)
    case True{} False{}:
      {==}
    case False{} True{}:
      {==}
    case False{} False{}:
      lt_fewer_excl(al, as, bl, bs)

# promise: a prefilling lane that was passed over too long goes before every lane that was not, however few tiles the other has left.
# catches: lt_prefill_before ignores `a_over` (its `True{} False{}` arm decides by the tiles left, as its `False{} False{}` arm does)
law lt_overdue_lane_goes_first:
  for +al: Nat
  for +as: Nat
  for +bl: Nat
  for +bs: Nat
  {lt_prefill_before(True{}, False{}, al, as, bl, bs) == True{} : Bool}

def lt_overdue_lane_goes_first(al, as, bl, bs):
  {==}

# promise: of two overdue prefilling lanes, the one passed over longer goes first, so an overdue lane waits only for the lanes that were overdue before it.
# catches: the stamps compared the wrong way round between two overdue lanes (`Nat.is_gt(a_stamp, b_stamp)`)
law lt_overdue_longer_wait_first:
  for +al: Nat
  for +as: Nat
  for +bl: Nat
  for +k: Nat
  {lt_prefill_before(True{}, True{}, al, as, bl, Nat.add(as, 1n+k)) == True{} : Bool}

def lt_overdue_longer_wait_first(al, as, bl, k):
  G.g_nat_lt_add_succ(as, k)

# promise: a prefilling lane is overdue once more slices than its patience ran since its last, so it waits through a bounded number of other lanes' slices.
# catches: the wait measured the wrong way round (`Nat.sub(stamp, now)`: no waiting lane is ever overdue)
law lt_waiting_lane_becomes_overdue:
  for +s: Nat
  for +p: Nat
  for +k: Nat
  {lt_prefill_overdue(s, Nat.add(s, Nat.add(p, 1n+k)), p) == True{} : Bool}

def lt_waiting_lane_becomes_overdue(s, p, k):
  %Equal.sym(Nat, Nat.sub(Nat.add(s, Nat.add(p, 1n+k)), s), Nat.add(p, 1n+k), L.nat_add_sub_cancel_l(s, Nat.add(p, 1n+k))) : {Nat.is_lt(p, _) == True{} : Bool}
  G.g_nat_lt_add_succ(p, k)

def lt_not_lt_zero(+p: Nat) -> {Nat.is_lt(p, 0n) == False{} : Bool}:
  match p:
    case 0n:
      {==}
    case 1n+pp:
      {==}

# promise: the lane whose slice was the last one run is not overdue, so it cannot hold the card against a lane that is.
# catches: lt_prefill_overdue always `True{}` (every lane is overdue, and the lanes take turns whatever they have left)
law lt_latest_lane_not_overdue:
  for +c: Nat
  for +p: Nat
  {lt_prefill_overdue(c, c, p) == False{} : Bool}

def lt_latest_lane_not_overdue(c, p):
  %Equal.sym(Nat, Nat.sub(c, c), 0n, L.nat_sub_self(c)) : {Nat.is_lt(p, _) == False{} : Bool}
  lt_not_lt_zero(p)

# promise: every prefill slice advances the slice clock, so the wait of a passed-over lane grows with each slice of another lane.
# catches: the clock not advanced (`lt_slice_clock(c)` returns `c`: no waiting lane ever becomes overdue)
law lt_slice_clock_advances:
  for +c: Nat
  {Nat.is_lt(c, lt_slice_clock(c)) == True{} : Bool}

def lt_slice_clock_advances(c):
  L.nat_lt_succ_self(c)

# promise: a prefill tile in flight is drained before any other lane's work starts.
# catches: the `Bool.not` dropped (`Bool.and(in_flight, same)`: a decode step starts over another lane's tile)
law lt_other_work_waits_for_tile:
  {lt_drain_before(True{}, False{}) == True{} : Bool}

def lt_other_work_waits_for_tile():
  {==}

# promise: with no prefill tile in flight, nothing is drained.
# catches: the drain decided on `same` alone (`Bool.not(same)`)
law lt_no_drain_without_tile:
  for s: Bool
  {lt_drain_before(False{}, s) == False{} : Bool}

def lt_no_drain_without_tile(s):
  {==}

# promise: a tile is never taken as a prompt's last while two or more tiles remain, so the readout never runs before the whole prompt is in.
# catches: the comparison turned around (`Nat.is_ge(remaining, 1n)`: the first tile of many taken as the last)
law lt_last_tile_not_early:
  for +d: Nat
  for +t: Nat
  {Bool.and(lt_slice_last(d, t), Nat.is_lt(1n, Nat.sub(t, d))) == False{} : Bool}

def lt_last_tile_not_early(d, t):
  G.g_le_lt_excl(Nat.sub(t, d), 1n)

def lt_succ_sub_self(+d: Nat) -> {Nat.is_le(Nat.sub(1n+d, d), 1n) == True{} : Bool}:
  match d:
    case 0n:
      {==}
    case 1n+dp:
      lt_succ_sub_self(dp)

# promise: with one tile left, that tile is taken as the prompt's last, so a lane is never left prefilling with no tile to run.
# catches: off by one (`Nat.is_lt(remaining, 1n)`: the last tile is not taken as the last)
law lt_last_tile_is_last:
  for +d: Nat
  {lt_slice_last(d, 1n+d) == True{} : Bool}

def lt_last_tile_is_last(d):
  lt_succ_sub_self(d)

# promise: no decode step is queued ahead while a lane prefills.
# catches: lt_ahead_held ignores `prefilling` (returns `waiting`)
law lt_no_ahead_while_prefilling:
  for w: Bool
  for s: Bool
  for f: Bool
  {LN.ln_queue_ahead(lt_ahead_held(w, True{}), s, f) == False{} : Bool}

def lt_no_ahead_while_prefilling(w, s, f):
  match w:
    case True{}: {==}
    case False{}: {==}

# promise: no decode step is queued ahead while a request waits for a lane.
# catches: lt_ahead_held ignores `waiting` (returns `prefilling`)
law lt_no_ahead_while_waiting:
  for p: Bool
  for s: Bool
  for f: Bool
  {LN.ln_queue_ahead(lt_ahead_held(True{}, p), s, f) == False{} : Bool}

def lt_no_ahead_while_waiting(p, s, f):
  {==}

# promise: with no request waiting and no lane prefilling, queueing a decode step ahead is not held back.
# catches: lt_ahead_held always `True{}` (no step is ever queued ahead)
law lt_ahead_free_when_alone:
  {lt_ahead_held(False{}, False{}) == False{} : Bool}

def lt_ahead_free_when_alone():
  {==}
