import Base
import nat_lemmas.bend as L
import lemmas.bend as G
import nic_core.bend as N

# The step taps shared by every engine family (`engine/insight/`): the context radar, the mind
# reader, the circuit breaker's scan on the NIC cores and the tap capture, for any model, any
# lane count and any drafter.
#
# The decisions here are:
#   - where a feature runs (`it_use`): the firmware answers on its core and the model's shape
#     fits it. The lane count, the decode loop and the engine family are not reasons;
#   - which rows of a step tensor a core is given for a lane (`it_lane_row_ok`, `it_row`,
#     `it_next_row0`, `it_rows_taken`): a batched step holds every lane's rows in one tensor,
#     slot after slot, and a core is only ever pointed at rows of the lane whose request gets
#     the readout, and at rows under the firmware's index limit;
#   - which buffer of a tapped tensor a batched launch writes (`it_turn_slot`): launches in
#     flight never share one, and every slot is one the plan holds;
#   - where a lane's radar summaries lie in the core's one summary table (`rd_lane_cap`,
#     `rd_lane_chunk`): every lane has its own range, inside the table;
#   - which key rows of a step are final for the radar (`it_final_rows`): a tree step's accepted
#     rows off the spine are still moved by the next step;
#   - whether a model's shape fits the firmware (`rd_shape_ok`, `it_wd_fit`, `it_step_fits`).
# Which request a readout is pushed to is the shell's: every report carries the tap of the
# request whose lane's rows and caches it names, built from one slot index.

# ============================================================================
# 1. Helper lemmas (erased before Rust codegen)
# ============================================================================

# `i < w` and `r + w <= r + i` never hold together.
def it_shift_excl(+r: Nat, +w: Nat, +i: Nat) -> {Bool.and(Nat.is_lt(i, w), Nat.is_le(Nat.add(r, w), Nat.add(r, i))) == False{} : Bool}:
  match r:
    case 0n:
      N.nc_lt_le_excl(i, w)
    case 1n+rp:
      it_shift_excl(rp, w, i)

# `i <= w` and `r + w < r + i` never hold together.
def it_shift_excl_le(+r: Nat, +w: Nat, +i: Nat) -> {Bool.and(Nat.is_le(i, w), Nat.is_lt(Nat.add(r, w), Nat.add(r, i))) == False{} : Bool}:
  match r:
    case 0n:
      N.nc_le_lt_excl(i, w)
    case 1n+rp:
      it_shift_excl_le(rp, w, i)

# `(1 + a) * q <= (1 + l) * q` when `a < 1 + l`.
def it_mul_succ_le(+a: Nat, +lp: Nat, +q: Nat, h: {Nat.is_lt(a, 1n+lp) == True{} : Bool}) -> {Nat.is_le(Nat.mul(1n+a, q), Nat.mul(1n+lp, q)) == True{} : Bool}:
  L.nat_mul_le_mono_r(1n+a, 1n+lp, q, G.g_nat_lt_succ_le(a, 1n+lp, h))

# `(1 + l) * (c / (1 + l)) <= c`.
def it_share_le(+c: Nat, +lp: Nat) -> {Nat.is_le(Nat.mul(1n+lp, Nat.div(c, 1n+lp)), c) == True{} : Bool}:
  %L.nat_mul_comm(Nat.div(c, 1n+lp), 1n+lp) : {Nat.is_le(_, c) == True{} : Bool}
  L.nat_align_down_le(c, lp)

# ============================================================================
# 2. Where a feature runs
# ============================================================================

# Whether a feature that reads a decode step's buffers can run on a load: the firmware answers on
# its core. Nothing else of the engine is a reason: every engine family describes its taps, every
# lane has its own request state, and every decode loop reports its steps (or the request's tap
# says why it cannot).
def it_feature(+cores: Bool) -> N.NcFeature:
  match cores:
    case True{}:
      N.NfOn{}
    case False{}:
      N.NfNoCores{}

# What a load does with a feature it was asked for (`nc_feature_use`): run it where its core
# answers and the model's shape fits; otherwise serve the model without it beside other models,
# and fail the load of a process that serves that model alone.
def it_use(+cores: Bool, +shape: Bool, +several: Bool) -> N.NcFeatureUse:
  N.nc_feature_use(it_feature(cores), shape, several)

# ============================================================================
# 3. Rows of a lane in a step tensor
# ============================================================================

# Row `i` of a lane whose rows start at row `row0` of the step tensor.
def it_row(+row0: Nat, +i: Nat) -> Nat:
  Nat.add(row0, i)

# Where the rows of the slot after a slot of `width` rows at `row0` start (slots lie one after
# the other in a batched step's tensor).
def it_next_row0(+row0: Nat, +width: Nat) -> Nat:
  Nat.add(row0, width)

# Whether row `i` of a lane of `width` rows at `row0` is given to a core: one of the lane's rows,
# and under the firmware's row index limit `limit`.
def it_lane_row_ok(+row0: Nat, +width: Nat, +i: Nat, +limit: Nat) -> Bool:
  Bool.and(Nat.is_lt(i, width), Nat.is_lt(it_row(row0, i), limit))

# How many of a step's `n` accepted rows one request to a core names (the firmware takes at most
# `max_rows`).
def it_rows_taken(+n: Nat, +max_rows: Nat) -> Nat:
  Nat.min(n, max_rows)

# Whether a step of `trows` rows per query head fits a core that reads at most `limit`.
def it_step_fits(+trows: Nat, +limit: Nat) -> Bool:
  Nat.is_le(trows, limit)

# Key rows of a step's `n` accepted rows that hold final keys once the step is collected:
# `in_place` = how many of them, from the first, already lie at their own position (a tree
# step's accepted rows after the first one off the spine lie at tree slots, which the next step
# moves to their positions).
def it_final_rows(+n: Nat, +in_place: Nat) -> Nat:
  Nat.min(n, in_place)

# ============================================================================
# 4. Which buffer a batched launch writes
# ============================================================================

# Whether a launch at turn `t` of its cycle of four is an odd one.
def it_turn_odd(+t: N.NcTurn) -> Bool:
  match t:
    case N.NcTurn0{}:
      False{}
    case N.NcTurn1{}:
      True{}
    case N.NcTurn2{}:
      False{}
    case N.NcTurn3{}:
      True{}

# The buffer of a tapped tensor a batched launch at turn `t` writes (its lanes have state parities
# of their own, so the launch's turn picks the buffer): two buffers in turn where a launch follows
# a collected one, four where two launches are in flight (`ahead`).
def it_turn_slot(+ahead: Bool, +t: N.NcTurn) -> Nat:
  N.nc_tap_slot(it_turn_odd(t), N.nc_launch_second(ahead, t))

# ============================================================================
# 5. Each lane's summaries in the radar's table
# ============================================================================

# Summaries of the core's table of `cap` each of `lanes` lanes keeps.
def rd_lane_cap(+cap: Nat, +lanes: Nat) -> Nat:
  Nat.div(cap, lanes)

# Index in the core's table of summary `c` of lane `lane` (`per` summaries per lane); with `c` the
# count of a lane's summaries, the number of the table's summaries a score of that lane covers.
def rd_lane_chunk(+lane: Nat, +per: Nat, +c: Nat) -> Nat:
  Nat.add(Nat.mul(lane, per), c)

# ============================================================================
# 6. Shapes the firmware takes
# ============================================================================

# The radar's firmware takes a layer of `nkv` kv heads of `dh` channels and `gq` query heads per kv
# head: at most `max_kv` kv heads, at most `max_row` key elements per position, whole groups of
# four channels, and at most `max_gq` query heads per kv head.
def rd_shape_ok(+nkv: Nat, +dh: Nat, +gq: Nat, +max_kv: Nat, +max_row: Nat, +max_gq: Nat) -> Bool:
  Bool.and(Bool.and(Bool.and(Nat.is_gt(nkv, 0n), Nat.is_le(nkv, max_kv)), Bool.and(Nat.is_gt(dh, 0n), Nat.is_le(dh, Nat.div(max_row, nkv)))), Bool.and(Nat.is_eq(Nat.mod(dh, 4n), 0n), Bool.and(Nat.is_gt(gq, 0n), Nat.is_le(gq, max_gq))))

# The watchdog's firmware scans rows of at most `max` elements of a model with layers.
def it_wd_fit(+hidden: Nat, +units: Nat, +max: Nat) -> Bool:
  Bool.and(Bool.and(Nat.is_gt(hidden, 0n), Nat.is_le(hidden, max)), Nat.is_gt(units, 0n))

# ============================================================================
# 7. Laws
# ============================================================================

# promise: a feature runs on a load exactly when its core answers and the model's shape fits it; the lane count, the decode loop and the engine family are never a reason.
# harm: a model that can take a feature would be served without it, or a core that does not answer would be given addresses.
# catches: it_feature ignores the cores (its False{} case returns NfOn{})
law it_use_runs_exactly_when_fit:
  for +c: Bool
  for +s: Bool
  for +v: Bool
  {N.nc_use_runs(it_use(c, s, v)) == Bool.and(c, s) : Bool}

def it_use_runs_exactly_when_fit(c, s, v):
  match c s v:
    case True{} True{} _:
      {==}
    case True{} False{} True{}:
      {==}
    case True{} False{} False{}:
      {==}
    case False{} _ _:
      {==}

# promise: a process that serves one model never serves it with a feature it asked for left off: the load runs the feature or fails.
# harm: an operator who asked for the readouts of the one model would get a server that has none.
# catches: it_use passes True{} for several (every reason leaves the feature off)
law it_use_one_model_never_off:
  for +c: Bool
  for +s: Bool
  {N.nc_use_off(it_use(c, s, False{})) == False{} : Bool}

def it_use_one_model_never_off(c, s):
  match c s:
    case True{} True{}:
      {==}
    case True{} False{}:
      {==}
    case False{} _:
      {==}

# promise: a row given to a core for a lane lies before the next lane's first row.
# harm: a readout would be computed from another lane's rows and shown beside this lane's reply.
# catches: the lane's width ignored (it_lane_row_ok checks only the firmware's limit)
law it_lane_row_inside:
  for +r0: Nat
  for +w: Nat
  for +i: Nat
  for +m: Nat
  {Bool.and(it_lane_row_ok(r0, w, i, m), Nat.is_le(it_next_row0(r0, w), it_row(r0, i))) == False{} : Bool}

def it_lane_row_inside(r0, w, i, m):
  N.nc_and_r(Nat.is_lt(i, w), Nat.is_lt(Nat.add(r0, i), m), Nat.is_le(Nat.add(r0, w), Nat.add(r0, i)), it_shift_excl(r0, w, i))

# promise: a row given to a core for a lane never lies before the lane's first row.
# harm: a readout would be computed from the rows of the lane before it.
# catches: the lane's row offset dropped (it_row gives i)
law it_lane_row_from_start:
  for +r0: Nat
  for +i: Nat
  {Nat.is_lt(it_row(r0, i), r0) == False{} : Bool}

def it_lane_row_from_start(r0, i):
  G.g_nat_lt_add_r_false(r0, i)

# promise: a row given to a core lies under the firmware's row index limit.
# harm: the firmware would refuse the request, and the readout of the step would be lost.
# catches: the limit compared with <= (Nat.is_le(it_row(row0, i), limit))
law it_lane_row_under_limit:
  for +r0: Nat
  for +w: Nat
  for +i: Nat
  for +m: Nat
  {Bool.and(it_lane_row_ok(r0, w, i, m), Nat.is_le(m, it_row(r0, i))) == False{} : Bool}

def it_lane_row_under_limit(r0, w, i, m):
  N.nc_and_l(Nat.is_lt(i, w), Nat.is_lt(Nat.add(r0, i), m), Nat.is_le(m, Nat.add(r0, i)), N.nc_lt_le_excl(Nat.add(r0, i), m))

# promise: a lane's first row is given to a core when it lies under the limit.
# catches: it_lane_row_ok refuses every row (constant False{})
law it_lane_row_first:
  for +r0: Nat
  for +w: Nat
  {it_lane_row_ok(r0, 1n+w, 0n, 1n+r0) == True{} : Bool}

def it_lane_row_first(r0, w):
  %Equal.sym(Nat, Nat.add(r0, 0n), r0, L.nat_add_zero_r(r0)) : {Bool.and(Nat.is_lt(0n, 1n+w), Nat.is_lt(_, 1n+r0)) == True{} : Bool}
  L.nat_lt_succ_self(r0)

# promise: a request to a core never names more rows than the step accepted, nor more than the firmware takes.
# harm: the core would read rows of tokens the reply does not have, or refuse the request.
# catches: the larger count taken (Nat.max)
law it_rows_taken_within:
  for +n: Nat
  for +m: Nat
  {Bool.or(Nat.is_lt(n, it_rows_taken(n, m)), Nat.is_lt(m, it_rows_taken(n, m))) == False{} : Bool}

def it_rows_taken_within(n, m):
  +ha = G.g_le_lt_excl.dec(Nat.min(n, m), n, True{}, Equal.sym(Bool, Nat.is_le(Nat.min(n, m), n), True{}, L.nat_min_le_l(n, m)))
  +hb = G.g_le_lt_excl.dec(Nat.min(n, m), m, True{}, Equal.sym(Bool, Nat.is_le(Nat.min(n, m), m), True{}, L.nat_min_le_r(n, m)))
  %Equal.sym(Bool, Nat.is_lt(n, Nat.min(n, m)), False{}, ha) : {Bool.or(_, Nat.is_lt(m, Nat.min(n, m))) == False{} : Bool}
  hb

# promise: a step with accepted rows names at least one row to a core that takes rows.
# catches: it_rows_taken gives no rows (constant 0n)
law it_rows_taken_some:
  for +n: Nat
  for +m: Nat
  {Nat.is_gt(it_rows_taken(1n+n, 1n+m), 0n) == True{} : Bool}

def it_rows_taken_some(n, m):
  N.nc_min_pos(n, 1n+m, {==})

# promise: a step is given to a core only when its rows per query head are no more than the core reads.
# harm: the core would read the step's query block with a stride it refuses or past the block.
# catches: the limit compared the other way (Nat.is_ge(trows, limit))
law it_step_fits_within:
  for +t: Nat
  for +m: Nat
  {Bool.and(it_step_fits(t, m), Nat.is_lt(m, t)) == False{} : Bool}

def it_step_fits_within(t, m):
  N.nc_le_lt_excl(t, m)

# promise: the key rows counted final after a step are never more than it accepted.
# harm: the radar would summarise key rows the step did not keep.
# catches: the larger count taken (it_final_rows gives Nat.max(n, in_place))
law it_final_rows_within:
  for +n: Nat
  for +k: Nat
  {Nat.is_lt(n, it_final_rows(n, k)) == False{} : Bool}

def it_final_rows_within(n, k):
  G.g_le_lt_excl.dec(Nat.min(n, k), n, True{}, Equal.sym(Bool, Nat.is_le(Nat.min(n, k), n), True{}, L.nat_min_le_l(n, k)))

# promise: a key row the next step still moves to its position is never counted final.
# harm: the radar would summarise a tree row's keys from the slot they leave, which a later step writes.
# catches: the rows in place ignored (it_final_rows gives n)
law it_final_rows_skip_moved:
  for +n: Nat
  for +k: Nat
  {Nat.is_lt(k, it_final_rows(n, k)) == False{} : Bool}

def it_final_rows_skip_moved(n, k):
  G.g_le_lt_excl.dec(Nat.min(n, k), k, True{}, Equal.sym(Bool, Nat.is_le(Nat.min(n, k), k), True{}, L.nat_min_le_r(n, k)))

# promise: a step whose accepted rows all lie in place counts every one of them final.
# catches: it_final_rows counts nothing (constant 0n)
law it_final_rows_all_in_place:
  for +n: Nat
  {Nat.is_le(n, it_final_rows(n, n)) == True{} : Bool}

def it_final_rows_all_in_place(n):
  G.g_nat_le_min(n, n, n, L.nat_le_refl(n), L.nat_le_refl(n))

# promise: a batched launch writes a buffer of its loop's ring.
# harm: a launch would be bound to a buffer the plan does not hold, or the freshness rule would be given a ring the launches do not follow.
# catches: launches that follow a collected one use the second pair too (it_turn_slot passes True{} for ahead)
law it_turn_slot_within:
  for +a: Bool
  for +t: N.NcTurn
  {Nat.is_lt(it_turn_slot(a, t), N.nc_tap_ring(a)) == True{} : Bool}

def it_turn_slot_within(a, t):
  match a t:
    case True{} N.NcTurn0{}:
      {==}
    case True{} N.NcTurn1{}:
      {==}
    case True{} N.NcTurn2{}:
      {==}
    case True{} N.NcTurn3{}:
      {==}
    case False{} N.NcTurn0{}:
      {==}
    case False{} N.NcTurn1{}:
      {==}
    case False{} N.NcTurn2{}:
      {==}
    case False{} N.NcTurn3{}:
      {==}

# promise: two batched launches made one after the other never write the same buffer of a tapped tensor.
# harm: a core reading one launch's rows would read the next launch's, shown as the first one's.
# catches: the turn's parity ignored (it_turn_odd constant False{})
law it_turn_slot_next_apart:
  for +a: Bool
  for +t: N.NcTurn
  {Nat.is_eq(it_turn_slot(a, t), it_turn_slot(a, N.nc_turn_next(t))) == False{} : Bool}

def it_turn_slot_next_apart(a, t):
  match a t:
    case True{} N.NcTurn0{}:
      {==}
    case True{} N.NcTurn1{}:
      {==}
    case True{} N.NcTurn2{}:
      {==}
    case True{} N.NcTurn3{}:
      {==}
    case False{} N.NcTurn0{}:
      {==}
    case False{} N.NcTurn1{}:
      {==}
    case False{} N.NcTurn2{}:
      {==}
    case False{} N.NcTurn3{}:
      {==}

# promise: where two batched launches are in flight, the four launches of a cycle write four different buffers.
# harm: the launch two after a collected one is made at once, and would write the buffer a core is still reading.
# catches: the pair ignored (it_turn_slot passes False{} as the second pair)
law it_turn_slot_ahead_apart:
  for +t: N.NcTurn
  {Bool.or(Nat.is_eq(it_turn_slot(True{}, t), it_turn_slot(True{}, N.nc_turn_next(N.nc_turn_next(t)))), Nat.is_eq(it_turn_slot(True{}, t), it_turn_slot(True{}, N.nc_turn_next(N.nc_turn_next(N.nc_turn_next(t)))))) == False{} : Bool}

def it_turn_slot_ahead_apart(t):
  match t:
    case N.NcTurn0{}:
      {==}
    case N.NcTurn1{}:
      {==}
    case N.NcTurn2{}:
      {==}
    case N.NcTurn3{}:
      {==}

# promise: a lane's summaries, and the count a score of that lane covers, never reach into the next lane's range of the table.
# harm: one lane's minimap would show summaries of another lane's context.
# catches: lanes laid out one summary apart (rd_lane_chunk gives Nat.add(lane, c))
law rd_lane_chunk_below_next:
  for +a: Nat
  for +p: Nat
  for +c: Nat
  {Bool.and(Nat.is_le(c, p), Nat.is_lt(rd_lane_chunk(1n+a, p, 0n), rd_lane_chunk(a, p, c))) == False{} : Bool}

def rd_lane_chunk_below_next(a, p, c):
  %Equal.sym(Nat, Nat.add(Nat.add(p, Nat.mul(a, p)), 0n), Nat.add(p, Nat.mul(a, p)), L.nat_add_zero_r(Nat.add(p, Nat.mul(a, p)))) : {Bool.and(Nat.is_le(c, p), Nat.is_lt(_, Nat.add(Nat.mul(a, p), c))) == False{} : Bool}
  %L.nat_add_comm(Nat.mul(a, p), p) : {Bool.and(Nat.is_le(c, p), Nat.is_lt(_, Nat.add(Nat.mul(a, p), c))) == False{} : Bool}
  it_shift_excl_le(Nat.mul(a, p), p, c)

# promise: a lane's summary index never reaches the next lane's first one.
# harm: two lanes would write the same summary of the table, and each minimap would show the other's context.
# catches: a lane's range one summary longer than its share (rd_lane_chunk gives Nat.add(Nat.mul(lane, per), Nat.add(c, 1n)))
law rd_lane_chunk_apart:
  for +a: Nat
  for +p: Nat
  for +c: Nat
  {Bool.and(Nat.is_lt(c, p), Nat.is_le(rd_lane_chunk(1n+a, p, 0n), rd_lane_chunk(a, p, c))) == False{} : Bool}

def rd_lane_chunk_apart(a, p, c):
  %Equal.sym(Nat, Nat.add(Nat.add(p, Nat.mul(a, p)), 0n), Nat.add(p, Nat.mul(a, p)), L.nat_add_zero_r(Nat.add(p, Nat.mul(a, p)))) : {Bool.and(Nat.is_lt(c, p), Nat.is_le(_, Nat.add(Nat.mul(a, p), c))) == False{} : Bool}
  %L.nat_add_comm(Nat.mul(a, p), p) : {Bool.and(Nat.is_lt(c, p), Nat.is_le(_, Nat.add(Nat.mul(a, p), c))) == False{} : Bool}
  it_shift_excl(Nat.mul(a, p), p, c)

# promise: a lane's summaries never lie before the lane's first one.
# harm: a lane would write into the range of the lane before it.
# catches: the summary's index subtracted (rd_lane_chunk gives Nat.sub(Nat.mul(lane, per), c))
law rd_lane_chunk_from_start:
  for +a: Nat
  for +p: Nat
  for +c: Nat
  {Nat.is_lt(rd_lane_chunk(a, p, c), rd_lane_chunk(a, p, 0n)) == False{} : Bool}

def rd_lane_chunk_from_start(a, p, c):
  %Equal.sym(Nat, Nat.add(Nat.mul(a, p), 0n), Nat.mul(a, p), L.nat_add_zero_r(Nat.mul(a, p))) : {Nat.is_lt(Nat.add(Nat.mul(a, p), c), _) == False{} : Bool}
  G.g_nat_lt_add_r_false(Nat.mul(a, p), c)

# promise: the range of every lane the load has lies inside the core's table.
# harm: the core would be asked for a summary past its table, and refuse it: the radar would stop for every lane.
# catches: every lane given the whole table (rd_lane_cap gives cap)
law rd_lane_last_inside:
  for +a: Nat
  for +lp: Nat
  for +c: Nat
  {Bool.and(Nat.is_lt(a, 1n+lp), Nat.is_lt(c, rd_lane_chunk(1n+a, rd_lane_cap(c, 1n+lp), 0n))) == False{} : Bool}

def rd_lane_last_inside.dec(+a: Nat, +lp: Nat, +c: Nat, b: Bool, e: {b == Nat.is_lt(a, 1n+lp) : Bool}) -> {Bool.and(b, Nat.is_lt(c, Nat.add(Nat.mul(1n+a, Nat.div(c, 1n+lp)), 0n))) == False{} : Bool}:
  match b:
    case False{}:
      {==}
    case True{}:
      +q = Nat.div(c, 1n+lp)
      +h1 = it_mul_succ_le(a, lp, q, Equal.sym(Bool, True{}, Nat.is_lt(a, 1n+lp), e))
      +h2 = L.nat_le_trans(Nat.mul(1n+a, q), Nat.mul(1n+lp, q), c, h1, it_share_le(c, lp))
      %Equal.sym(Nat, Nat.add(Nat.mul(1n+a, q), 0n), Nat.mul(1n+a, q), L.nat_add_zero_r(Nat.mul(1n+a, q))) : {Bool.and(True{}, Nat.is_lt(c, _)) == False{} : Bool}
      G.g_le_lt_excl.dec(Nat.mul(1n+a, q), c, True{}, Equal.sym(Bool, Nat.is_le(Nat.mul(1n+a, q), c), True{}, h2))

def rd_lane_last_inside(a, lp, c):
  rd_lane_last_inside.dec(a, lp, c, Nat.is_lt(a, 1n+lp), {==})

# promise: a table with a summary for every lane gives every lane at least one.
# catches: rd_lane_cap gives every lane nothing (constant 0n)
law rd_lane_cap_some:
  for +k: Nat
  for +lp: Nat
  {Nat.is_gt(rd_lane_cap(Nat.mul(1n+k, 1n+lp), 1n+lp), 0n) == True{} : Bool}

def rd_lane_cap_some(k, lp):
  %Equal.sym(Nat, Nat.div(Nat.mul(1n+k, 1n+lp), 1n+lp), 1n+k, L.nat_div_mul(1n+k, lp)) : {Nat.is_gt(_, 0n) == True{} : Bool}
  {==}

# promise: a radar layer the firmware takes has no more kv heads than the firmware holds.
# harm: the core would sum keys past its per-head accumulators.
# catches: the kv head count unchecked (its comparison dropped from rd_shape_ok)
law rd_shape_kv_within:
  for +k: Nat
  for +d: Nat
  for +g: Nat
  for +mk: Nat
  for +mr: Nat
  for +mg: Nat
  {Bool.and(rd_shape_ok(k, d, g, mk, mr, mg), Nat.is_lt(mk, k)) == False{} : Bool}

def rd_shape_kv_within(k, d, g, mk, mr, mg):
  +ab = Bool.and(Nat.is_gt(k, 0n), Nat.is_le(k, mk))
  +cd = Bool.and(Nat.is_gt(d, 0n), Nat.is_le(d, Nat.div(mr, k)))
  +rest = Bool.and(Nat.is_eq(Nat.mod(d, 4n), 0n), Bool.and(Nat.is_gt(g, 0n), Nat.is_le(g, mg)))
  +x = Nat.is_lt(mk, k)
  +h0 = N.nc_le_lt_excl(k, mk)
  +h1 = N.nc_and_l(Nat.is_gt(k, 0n), Nat.is_le(k, mk), x, h0)
  +h2 = N.nc_and_r(ab, cd, x, h1)
  N.nc_and_r(Bool.and(ab, cd), rest, x, h2)

# promise: a radar layer the firmware takes has no more key elements per position than the firmware reads.
# harm: the core would read a position's keys past its row buffer.
# catches: the per-position element count unchecked (dh compared with max_row instead of max_row / nkv)
law rd_shape_row_within:
  for +kp: Nat
  for +d: Nat
  for +g: Nat
  for +mk: Nat
  for +mr: Nat
  for +mg: Nat
  {Bool.and(rd_shape_ok(1n+kp, d, g, mk, mr, mg), Nat.is_lt(mr, Nat.mul(d, 1n+kp))) == False{} : Bool}

def rd_shape_row_within(kp, d, g, mk, mr, mg):
  +ab = Bool.and(Nat.is_gt(1n+kp, 0n), Nat.is_le(1n+kp, mk))
  +cd = Bool.and(Nat.is_gt(d, 0n), Nat.is_le(d, Nat.div(mr, 1n+kp)))
  +rest = Bool.and(Nat.is_eq(Nat.mod(d, 4n), 0n), Bool.and(Nat.is_gt(g, 0n), Nat.is_le(g, mg)))
  +x = Nat.is_lt(mr, Nat.mul(d, 1n+kp))
  +h0 = G.g_fit_within(d, kp, mr, Nat.is_le(d, Nat.div(mr, 1n+kp)), {==})
  +h1 = N.nc_and_l(Nat.is_gt(d, 0n), Nat.is_le(d, Nat.div(mr, 1n+kp)), x, h0)
  +h2 = N.nc_and_l(ab, cd, x, h1)
  N.nc_and_r(Bool.and(ab, cd), rest, x, h2)

# promise: a radar layer the firmware takes has no more query heads per kv head than the firmware sums.
# harm: the core would read query rows past the ones it was told a kv head has.
# catches: the query head count unchecked (its comparison dropped from rd_shape_ok)
law rd_shape_gq_within:
  for +k: Nat
  for +d: Nat
  for +g: Nat
  for +mk: Nat
  for +mr: Nat
  for +mg: Nat
  {Bool.and(rd_shape_ok(k, d, g, mk, mr, mg), Nat.is_lt(mg, g)) == False{} : Bool}

def rd_shape_gq_within(k, d, g, mk, mr, mg):
  +ab = Bool.and(Nat.is_gt(k, 0n), Nat.is_le(k, mk))
  +cd = Bool.and(Nat.is_gt(d, 0n), Nat.is_le(d, Nat.div(mr, k)))
  +ef = Bool.and(Nat.is_gt(g, 0n), Nat.is_le(g, mg))
  +x = Nat.is_lt(mg, g)
  +h0 = N.nc_le_lt_excl(g, mg)
  +h1 = N.nc_and_l(Nat.is_gt(g, 0n), Nat.is_le(g, mg), x, h0)
  +h2 = N.nc_and_l(Nat.is_eq(Nat.mod(d, 4n), 0n), ef, x, h1)
  N.nc_and_l(Bool.and(ab, cd), Bool.and(Nat.is_eq(Nat.mod(d, 4n), 0n), ef), x, h2)

# promise: a model shape inside every limit is taken.
# catches: rd_shape_ok refuses every shape (constant False{})
law rd_shape_ok_some:
  {rd_shape_ok(1n, 4n, 1n, 1n, 4n, 1n) == True{} : Bool}

def rd_shape_ok_some():
  {==}

# promise: the watchdog is given rows no longer than the firmware scans.
# harm: the core would read past a row into the next one, or refuse every scan.
# catches: the row length unchecked (its comparison dropped from it_wd_fit)
law it_wd_fit_within:
  for +h: Nat
  for +u: Nat
  for +m: Nat
  {Bool.and(it_wd_fit(h, u, m), Nat.is_lt(m, h)) == False{} : Bool}

def it_wd_fit_within(h, u, m):
  +x = Nat.is_lt(m, h)
  +h1 = N.nc_and_l(Nat.is_gt(h, 0n), Nat.is_le(h, m), x, N.nc_le_lt_excl(h, m))
  N.nc_and_r(Bool.and(Nat.is_gt(h, 0n), Nat.is_le(h, m)), Nat.is_gt(u, 0n), x, h1)

# promise: a model whose rows fit the watchdog is scanned.
# catches: it_wd_fit refuses every model (constant False{})
law it_wd_fit_some:
  {it_wd_fit(1n, 1n, 1n) == True{} : Bool}

def it_wd_fit_some():
  {==}
