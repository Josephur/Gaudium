import Base
import nat_lemmas.bend as L
import lemmas.bend as G
import nic_core.bend as N
import kv_cache.bend as KV
import lanes.bend as LN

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
#   - how far the launch clock moves when launches of another kind follow (`it_kind_gap`): buffers
#     picked by parity and by turn, or rings of two and of four, never mix within a ring;
#   - where a lane's radar summaries lie in the core's one summary table (`rd_lane_cap`,
#     `rd_lane_chunk`): every lane has its own range, inside the table;
#   - which key rows of a step are final for the radar (`it_final_rows`): never more than the step
#     accepted, nor than lie in place;
#   - whether a model and a step fit the firmware (`rd_take`, `rd_shape_ok` and `rd_kv_known`,
#     `it_wd_ok` and `it_wd_fit`, `it_probes_take` and `it_probes_ok`, `it_step_give`,
#     `it_step_ok` and `it_step_fits`): every configuration and request the shell sends is one the
#     firmware takes.
# Which request a readout is pushed to is the shell's: every report carries the tap of the
# request whose lane's rows and caches it names, built from one slot index. So is the scan that
# counts a tree step's accepted rows lying in place (`in_place` of `it_final_rows`): its count
# only sets how far the radar's shown context reaches (a display), and the chain verify, whose
# rows always lie in place, passes its accepted count without it.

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

# A conjunct and its negation never hold together: `(a && f) && !f`.
def it_and_not_excl(+a: Bool, +f: Bool) -> {Bool.and(Bool.and(a, f), Bool.not(f)) == False{} : Bool}:
  match f:
    case True{}:
      G.g_bool_and_false_r(Bool.and(a, True{}))
    case False{}:
      N.nc_and_l(a, False{}, True{}, {==})

# The same, for the middle conjunct: `((b && f) && s) && !f`.
def it_mid_excl(+b: Bool, +f: Bool, +s: Bool) -> {Bool.and(Bool.and(Bool.and(b, f), s), Bool.not(f)) == False{} : Bool}:
  match f:
    case True{}:
      G.g_bool_and_false_r(Bool.and(Bool.and(b, True{}), s))
    case False{}:
      N.nc_and_r(Bool.and(b, False{}), s, True{}, N.nc_and_l(b, False{}, True{}, {==}))

# The same, for the first conjunct: `(x && r) && !x`.
def it_first_excl(+x: Bool, +r: Bool) -> {Bool.and(Bool.and(x, r), Bool.not(x)) == False{} : Bool}:
  match x:
    case True{}:
      G.g_bool_and_false_r(Bool.and(True{}, r))
    case False{}:
      {==}

# A conjunct inside the right half and its negation never hold together: `(a && (e && r)) && !e`.
def rd_groups_excl(+a: Bool, +e: Bool, +r: Bool) -> {Bool.and(Bool.and(a, Bool.and(e, r)), Bool.not(e)) == False{} : Bool}:
  match e:
    case True{}:
      G.g_bool_and_false_r(Bool.and(a, Bool.and(True{}, r)))
    case False{}:
      N.nc_and_l(a, Bool.and(False{}, r), True{}, {==})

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

# Whether two flags agree.
def it_bool_same(+a: Bool, +b: Bool) -> Bool:
  match a:
    case True{}:
      b
    case False{}:
      Bool.not(b)

# Whether a launch is of the same kind as the one before it: its buffer picked the same way (by
# the step parity, or by the launch's turn: `turn`) for a loop with as many launches in flight
# (`ahead`). Launches of one kind write the buffers in their own order.
def it_same_kind(+was_turn: Bool, +was_ahead: Bool, +turn: Bool, +ahead: Bool) -> Bool:
  Bool.and(it_bool_same(was_turn, turn), it_bool_same(was_ahead, ahead))

def it_gap_of(+same: Bool) -> Nat:
  match same:
    case True{}:
      0n
    case False{}:
      N.nc_tap_ring(True{})

# How far the launch clock moves before a launch is counted, after a launch of the kind
# (`was_turn`, `was_ahead`): a launch of another kind may write any buffer next, so it moves the
# clock past the ring of every launch before it, and a reader holding one finds it stale
# (`nc_fresh`).
def it_kind_gap(+was_turn: Bool, +was_ahead: Bool, +turn: Bool, +ahead: Bool) -> Nat:
  it_gap_of(it_same_kind(was_turn, was_ahead, turn, ahead))

# Whether a step of `trows` rows per query head can be given to a core that reads at most `limit`:
# it has rows (the firmware refuses a step of none), and it fits.
def it_step_ok(+trows: Nat, +limit: Nat) -> Bool:
  Bool.and(Nat.is_gt(trows, 0n), it_step_fits(trows, limit))

# Whether a step is given to a core with `n` of its rows named: the step fits the core
# (`it_step_ok`) and names a row (the firmware refuses a request that names none).
def it_step_give(+trows: Nat, +n: Nat, +limit: Nat) -> Bool:
  Bool.and(it_step_ok(trows, limit), Nat.is_gt(n, 0n))

# Key rows of a step's `n` accepted rows that hold final keys once the step is collected:
# `in_place` = how many of them, from the first, already lie at their own position (a tree
# step's accepted rows after the first one off the spine lie at tree slots, which the next step
# moves to their positions).
def it_final_rows(+n: Nat, +in_place: Nat) -> Nat:
  Nat.min(n, in_place)

# Whether a step whose first accepted row is at context position `cursor` continues the tokens
# the radar's summaries of its lane were made from (`len` of them, from position 0): it starts
# inside them or right behind them. A step past their end (after steps that gave no readout)
# leaves them as they are: a token put at another position than its own would let `rd_keep`
# keep a summary of text the next prompt does not hold there.
def it_ctx_continues(+len: Nat, +cursor: Nat) -> Bool:
  Nat.is_le(cursor, len)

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

# Whether the watchdog takes a model's hidden rows: BF16 elements (`bf16`), rows it scans
# (`it_wd_fit`), and rows `stride` bytes apart as its firmware reads them: whole words of four
# bytes, no row running into the next, and no stride above two bytes per element of its limit.
def it_wd_ok(+bf16: Bool, +hidden: Nat, +units: Nat, +stride: Nat, +max: Nat) -> Bool:
  Bool.and(Bool.and(bf16, it_wd_fit(hidden, units, max)), Bool.and(Nat.is_eq(Nat.mod(stride, 4n), 0n), Bool.and(Nat.is_le(hidden, Nat.div(stride, 2n)), Nat.is_le(stride, Nat.mul(2n, max)))))

# Whether the mind reader takes probes for a model: BF16 hidden rows (`bf16`), probes made for
# the model (`nc_probes_fit`), and rows `stride` bytes apart as its firmware reads them: whole
# BF16 elements, no row running into the next, and no stride above four bytes per element of its
# limit `max_hidden`.
def it_probes_ok(+bf16: Bool, +file_hidden: Nat, +file_layer: Nat, +hidden: Nat, +units: Nat, +stride: Nat, +max_hidden: Nat) -> Bool:
  Bool.and(Bool.and(bf16, N.nc_probes_fit(file_hidden, file_layer, hidden, units)), Bool.and(Nat.is_eq(Nat.mod(stride, 2n), 0n), Bool.and(Nat.is_le(hidden, Nat.div(stride, 2n)), Nat.is_le(stride, Nat.mul(4n, max_hidden)))))

# Whether the radar's firmware decodes the key elements of a K/V cache of type `d`: BF16, and
# FP8 E4M3 through its table; the packed K8V4 cache it does not.
def rd_kv_known(d: KV.KvDtype) -> Bool:
  match d:
    case KV.KvBf16{}:
      True{}
    case KV.KvFp8{}:
      True{}
    case KV.KvK8v4{}:
      False{}

# Whether the mind reader takes probes for a model: `it_probes_ok`, and a hidden state its
# firmware holds (one element or more, at most `max_hidden`).
def it_probes_take(+bf16: Bool, +file_hidden: Nat, +file_layer: Nat, +hidden: Nat, +units: Nat, +stride: Nat, +max_hidden: Nat) -> Bool:
  Bool.and(it_probes_ok(bf16, file_hidden, file_layer, hidden, units, stride, max_hidden), Bool.and(Nat.is_gt(hidden, 0n), Nat.is_le(hidden, max_hidden)))

# Whether the radar takes a model: its query blocks are in the order the firmware reads
# (`rows_in_order`), the engine gives the firmware the values of its key elements (`kv_known`),
# and the firmware takes its attention shape (`rd_shape_ok`).
def rd_take(+rows_in_order: Bool, +kv_known: Bool, +nkv: Nat, +dh: Nat, +gq: Nat, +max_kv: Nat, +max_row: Nat, +max_gq: Nat) -> Bool:
  Bool.and(Bool.and(rows_in_order, kv_known), rd_shape_ok(nkv, dh, gq, max_kv, max_row, max_gq))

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
  {Bool.and(it_lane_row_ok(r0, w, i, m), Nat.is_le(Nat.add(r0, w), it_row(r0, i))) == False{} : Bool}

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

# promise: a step that starts past the end of the tokens the radar's summaries were made from never extends them.
# harm: a token stored at a position before its own would make the next request keep summaries of text its prompt does not hold there.
# catches: every step extends the tokens (it_ctx_continues constant True{})
law it_ctx_gap_never_extends:
  for +l: Nat
  for +k: Nat
  {it_ctx_continues(l, Nat.add(l, 1n+k)) == False{} : Bool}

def it_ctx_gap_never_extends(l, k):
  G.g_nat_le_add_succ_false(l, k)

# promise: a step that starts right behind the tokens the radar's summaries were made from extends them.
# catches: only a step inside the tokens continues them (it_ctx_continues gives Nat.is_lt(cursor, len))
law it_ctx_next_extends:
  for +l: Nat
  {it_ctx_continues(l, l) == True{} : Bool}

def it_ctx_next_extends(l):
  L.nat_le_refl(l)

# promise: a step that starts inside the tokens the radar's summaries were made from replaces them from its first row on.
# harm: tokens behind the step's first row that the step rewrote would stay in the context, and the next request could keep summaries of text it does not hold there.
# catches: only a step right behind the tokens continues them (it_ctx_continues gives Nat.is_eq(cursor, len))
law it_ctx_inside_continues:
  for +l: Nat
  for +k: Nat
  {it_ctx_continues(Nat.add(Nat.add(l, 1n), k), l) == True{} : Bool}

def it_ctx_inside_continues(l, k):
  L.nat_le_add_add(l, 1n, k)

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
# catches: lanes laid out one summary short of their share (rd_lane_chunk gives Nat.add(Nat.mul(lane, Nat.sub(per, 1n)), c))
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

# promise: beside other models, a model whose shape does not fit a feature is served without it, never refused.
# harm: one model the probes are not for would stop a whole server of several models from starting.
# catches: it_use passes False{} for several (every unfit model fails the load)
law it_use_several_unfit_off:
  {N.nc_use_off(it_use(True{}, False{}, True{})) == True{} : Bool}

def it_use_several_unfit_off():
  {==}

# promise: a feature whose core does not answer is never left off quietly: the load fails, also beside other models.
# harm: a server would start with the readouts silently missing while the firmware is broken.
# catches: it_feature's False{} case returns NfEngine{} (an unanswering core treated as a pending engine)
law it_use_no_cores_refused:
  for +s: Bool
  for +v: Bool
  {N.nc_use_off(it_use(False{}, s, v)) == False{} : Bool}

def it_use_no_cores_refused(s, v):
  match s v:
    case True{} True{}:
      {==}
    case True{} False{}:
      {==}
    case False{} True{}:
      {==}
    case False{} False{}:
      {==}

# promise: two rows of a lane given to a core are two different rows of the step tensor, in the lane's order.
# harm: a readout would be computed from one row read twice instead of the rows the step accepted.
# catches: it_row gives Nat.max(row0, i) (every row below the lane's start read as its first)
law it_lane_rows_apart:
  for +r0: Nat
  for +i: Nat
  for +j: Nat
  {Bool.and(Nat.is_lt(i, j), Nat.is_le(it_row(r0, j), it_row(r0, i))) == False{} : Bool}

def it_lane_rows_apart(r0, i, j):
  it_shift_excl(r0, j, i)

# promise: the next lane's rows start no later than right after this lane's rows (slots lie one after the other).
# harm: a lane's rows would be looked for past where the batched step put them, in the next lane's rows.
# catches: a gap of one row between slots (it_next_row0 gives Nat.add(Nat.add(row0, width), 1n))
law it_next_row0_no_gap:
  for +r0: Nat
  for +w: Nat
  {Nat.is_lt(Nat.add(r0, w), it_next_row0(r0, w)) == False{} : Bool}

def it_next_row0_no_gap(r0, w):
  G.g_nat_lt_irrefl(Nat.add(r0, w))

# promise: a step of exactly as many rows per query head as the core reads is given to the core.
# catches: the limit compared with < (Nat.is_lt(trows, limit))
law it_step_fits_at_limit:
  for +m: Nat
  {it_step_fits(m, m) == True{} : Bool}

def it_step_fits_at_limit(m):
  L.nat_le_refl(m)

# promise: the watchdog is given rows only of a model with a hidden state and with layers.
# harm: the core would be pointed at empty rows and report a scan of nothing as a clean step.
# catches: an empty hidden state accepted (Nat.is_ge(hidden, 0n) in it_wd_fit)
law it_wd_fit_needs_rows:
  for +h: Nat
  for +u: Nat
  for +m: Nat
  {Bool.and(it_wd_fit(h, u, m), Bool.or(Nat.is_eq(h, 0n), Nat.is_eq(u, 0n))) == False{} : Bool}

def it_wd_fit_needs_rows(h, u, m):
  match h u:
    case 0n _:
      {==}
    case 1n+hp 0n:
      N.nc_and_l(Nat.is_le(1n+hp, m), False{}, True{}, {==})
    case 1n+hp 1n+up:
      G.g_bool_and_false_r(it_wd_fit(1n+hp, 1n+up, m))

# promise: a radar layer the firmware takes has kv heads, channels and query heads.
# harm: the core would be configured for an empty head and every score would be zero or a division by zero.
# catches: an empty head accepted (Nat.is_ge(dh, 0n) in rd_shape_ok)
law rd_shape_ok_not_empty:
  for +k: Nat
  for +d: Nat
  for +g: Nat
  for +mk: Nat
  for +mr: Nat
  for +mg: Nat
  {Bool.and(rd_shape_ok(k, d, g, mk, mr, mg), Bool.or(Nat.is_eq(k, 0n), Bool.or(Nat.is_eq(d, 0n), Nat.is_eq(g, 0n)))) == False{} : Bool}

def rd_shape_ok_not_empty(k, d, g, mk, mr, mg):
  match k d g:
    case 0n _ _:
      {==}
    case 1n+kp 0n _:
      +ab = Bool.and(True{}, Nat.is_le(1n+kp, mk))
      +rest = Bool.and(Nat.is_eq(Nat.mod(0n, 4n), 0n), Bool.and(Nat.is_gt(g, 0n), Nat.is_le(g, mg)))
      +h1 = N.nc_and_l(ab, Bool.and(False{}, Nat.is_le(0n, Nat.div(mr, 1n+kp))), True{}, {==})
      N.nc_and_r(Bool.and(ab, Bool.and(False{}, Nat.is_le(0n, Nat.div(mr, 1n+kp)))), rest, True{}, h1)
    case 1n+kp 1n+dp 0n:
      +ab = Bool.and(True{}, Nat.is_le(1n+kp, mk))
      +cd = Bool.and(True{}, Nat.is_le(1n+dp, Nat.div(mr, 1n+kp)))
      +e = Nat.is_eq(Nat.mod(1n+dp, 4n), 0n)
      +h1 = N.nc_and_l(e, Bool.and(False{}, Nat.is_le(0n, mg)), True{}, {==})
      N.nc_and_l(Bool.and(ab, cd), Bool.and(e, Bool.and(False{}, Nat.is_le(0n, mg))), True{}, h1)
    case 1n+kp 1n+dp 1n+gp:
      G.g_bool_and_false_r(rd_shape_ok(1n+kp, 1n+dp, 1n+gp, mk, mr, mg))

# promise: two summaries of one lane lie at two different places of the table, in the lane's order.
# harm: two chunks of a lane's context would share one summary, and the minimap would show one in place of the other.
# catches: rd_lane_chunk gives Nat.max(Nat.mul(lane, per), c) (a lane's first summaries collapse onto one)
law rd_lane_chunks_apart:
  for +a: Nat
  for +p: Nat
  for +c: Nat
  for +e: Nat
  {Bool.and(Nat.is_lt(c, e), Nat.is_le(rd_lane_chunk(a, p, e), rd_lane_chunk(a, p, c))) == False{} : Bool}

def rd_lane_chunks_apart(a, p, c, e):
  it_shift_excl(Nat.mul(a, p), e, c)

# promise: the radar takes only a key width of whole groups of four channels, as its firmware reads them.
# harm: the firmware would refuse the configuration and the radar would be on with no scores.
# catches: the groups-of-four check dropped from rd_shape_ok
law rd_shape_whole_groups:
  for +k: Nat
  for +d: Nat
  for +g: Nat
  for +mk: Nat
  for +mr: Nat
  for +mg: Nat
  {Bool.and(rd_shape_ok(k, d, g, mk, mr, mg), Bool.not(Nat.is_eq(Nat.mod(d, 4n), 0n))) == False{} : Bool}

def rd_shape_whole_groups(k, d, g, mk, mr, mg):
  rd_groups_excl(Bool.and(Bool.and(Nat.is_gt(k, 0n), Nat.is_le(k, mk)), Bool.and(Nat.is_gt(d, 0n), Nat.is_le(d, Nat.div(mr, k)))), Nat.is_eq(Nat.mod(d, 4n), 0n), Bool.and(Nat.is_gt(g, 0n), Nat.is_le(g, mg)))

# promise: an attention shape well inside every firmware limit is taken.
# catches: the kv-head limit compared with Nat.is_eq (only a model with exactly as many kv heads as the firmware's limit is taken)
law rd_shape_ok_inside:
  {rd_shape_ok(2n, 8n, 2n, 4n, 64n, 4n) == True{} : Bool}

def rd_shape_ok_inside():
  {==}

# promise: a hidden state shorter than the watchdog's row limit is scanned.
# catches: the row limit compared with Nat.is_eq (Nat.is_eq(hidden, max))
law it_wd_fit_inside:
  {it_wd_fit(2n, 1n, 4n) == True{} : Bool}

def it_wd_fit_inside():
  {==}

# promise: a step of fewer rows per query head than the core reads is given to the core.
# catches: the limit compared with Nat.is_eq (Nat.is_eq(trows, limit))
law it_step_fits_below:
  for +t: Nat
  for +m: Nat
  {it_step_fits(t, Nat.add(t, m)) == True{} : Bool}

def it_step_fits_below(t, m):
  L.nat_add_le_r(t, m)

# promise: a step with no rows is never given to a core.
# harm: the firmware would refuse the request and the core would be taken out of use.
# catches: the rows check dropped (it_step_ok gives it_step_fits(trows, limit))
law it_step_ok_needs_rows:
  for +m: Nat
  {it_step_ok(0n, m) == False{} : Bool}

def it_step_ok_needs_rows(m):
  {==}

# promise: a step given to a core fits what the core reads.
# harm: the firmware would refuse the request and the core would be taken out of use.
# catches: the firmware's limit dropped (it_step_ok gives Nat.is_gt(trows, 0n))
law it_step_ok_fits:
  for +t: Nat
  for +m: Nat
  {Bool.and(it_step_ok(t, m), Bool.not(it_step_fits(t, m))) == False{} : Bool}

def it_step_ok_fits(t, m):
  it_and_not_excl(Nat.is_gt(t, 0n), it_step_fits(t, m))

# promise: a step of one row or more within the core's limit is given to the core.
# catches: a one-row step refused (it_step_ok checks Nat.is_gt(trows, 1n))
law it_step_ok_some:
  for +t: Nat
  for +m: Nat
  {it_step_ok(1n+t, Nat.add(1n+t, m)) == True{} : Bool}

def it_step_ok_some(t, m):
  N.nc_and_true(Nat.is_gt(1n+t, 0n), Nat.is_le(1n+t, Nat.add(1n+t, m)), {==}, L.nat_add_le_r(1n+t, m))

# promise: the watchdog never scans the hidden rows of a model whose rows are not BF16.
# harm: the firmware would read other elements as BF16 and end requests on values that are not there.
# catches: the element type dropped (it_wd_ok gives True{} in its place)
law it_wd_ok_needs_bf16:
  for +h: Nat
  for +u: Nat
  for +s: Nat
  for +m: Nat
  {it_wd_ok(False{}, h, u, s, m) == False{} : Bool}

def it_wd_ok_needs_bf16(h, u, s, m):
  {==}

# promise: the watchdog takes only rows it scans (it_wd_fit).
# harm: the firmware would refuse the configuration and the watchdog would be on without scanning.
# catches: it_wd_fit dropped (it_wd_ok checks the element type and the stride alone)
law it_wd_ok_fits:
  for +b: Bool
  for +h: Nat
  for +u: Nat
  for +s: Nat
  for +m: Nat
  {Bool.and(it_wd_ok(b, h, u, s, m), Bool.not(it_wd_fit(h, u, m))) == False{} : Bool}

def it_wd_ok_fits(b, h, u, s, m):
  it_mid_excl(b, it_wd_fit(h, u, m), Bool.and(Nat.is_eq(Nat.mod(s, 4n), 0n), Bool.and(Nat.is_le(h, Nat.div(s, 2n)), Nat.is_le(s, Nat.mul(2n, m)))))

# promise: the watchdog takes only rows whose stride its firmware takes: whole words, no row running into the next, within twice its element limit.
# harm: the firmware would refuse the configuration and the watchdog would be on without scanning.
# catches: the stride's whole words dropped (it_wd_ok does not check Nat.mod(stride, 4n))
law it_wd_ok_stride:
  for +b: Bool
  for +h: Nat
  for +u: Nat
  for +s: Nat
  for +m: Nat
  {Bool.and(it_wd_ok(b, h, u, s, m), Bool.not(Bool.and(Nat.is_eq(Nat.mod(s, 4n), 0n), Bool.and(Nat.is_le(h, Nat.div(s, 2n)), Nat.is_le(s, Nat.mul(2n, m)))))) == False{} : Bool}

def it_wd_ok_stride(b, h, u, s, m):
  it_and_not_excl(Bool.and(b, it_wd_fit(h, u, m)), Bool.and(Nat.is_eq(Nat.mod(s, 4n), 0n), Bool.and(Nat.is_le(h, Nat.div(s, 2n)), Nat.is_le(s, Nat.mul(2n, m)))))

# promise: BF16 rows packed one after the other inside the watchdog's limits are scanned.
# catches: a stride of exactly two bytes per element refused (Nat.is_lt(hidden, Nat.div(stride, 2n)))
law it_wd_ok_some:
  {it_wd_ok(True{}, 2n, 1n, 4n, 4n) == True{} : Bool}

def it_wd_ok_some():
  {==}

# promise: the mind reader never reads the hidden rows of a model whose rows are not BF16.
# harm: the probes would be computed from values that are not there and shown as the model's state.
# catches: the element type dropped (it_probes_ok gives True{} in its place)
law it_probes_ok_needs_bf16:
  for +fh: Nat
  for +fl: Nat
  for +h: Nat
  for +u: Nat
  for +s: Nat
  for +m: Nat
  {it_probes_ok(False{}, fh, fl, h, u, s, m) == False{} : Bool}

def it_probes_ok_needs_bf16(fh, fl, h, u, s, m):
  {==}

# promise: the mind reader takes only probes made for the model (nc_probes_fit).
# harm: probes of another model would be shown as this model's state.
# catches: nc_probes_fit dropped (it_probes_ok checks the element type and the stride alone)
law it_probes_ok_fits:
  for +b: Bool
  for +fh: Nat
  for +fl: Nat
  for +h: Nat
  for +u: Nat
  for +s: Nat
  for +m: Nat
  {Bool.and(it_probes_ok(b, fh, fl, h, u, s, m), Bool.not(N.nc_probes_fit(fh, fl, h, u))) == False{} : Bool}

def it_probes_ok_fits(b, fh, fl, h, u, s, m):
  it_mid_excl(b, N.nc_probes_fit(fh, fl, h, u), Bool.and(Nat.is_eq(Nat.mod(s, 2n), 0n), Bool.and(Nat.is_le(h, Nat.div(s, 2n)), Nat.is_le(s, Nat.mul(4n, m)))))

# promise: the mind reader takes only rows whose stride its firmware takes: whole BF16 elements, no row running into the next, within four bytes per element of its limit.
# harm: the firmware would refuse every step and the mind reader would be on with no values.
# catches: the stride limit dropped (it_probes_ok does not check Nat.mul(4n, max_hidden))
law it_probes_ok_stride:
  for +b: Bool
  for +fh: Nat
  for +fl: Nat
  for +h: Nat
  for +u: Nat
  for +s: Nat
  for +m: Nat
  {Bool.and(it_probes_ok(b, fh, fl, h, u, s, m), Bool.not(Bool.and(Nat.is_eq(Nat.mod(s, 2n), 0n), Bool.and(Nat.is_le(h, Nat.div(s, 2n)), Nat.is_le(s, Nat.mul(4n, m)))))) == False{} : Bool}

def it_probes_ok_stride(b, fh, fl, h, u, s, m):
  it_and_not_excl(Bool.and(b, N.nc_probes_fit(fh, fl, h, u)), Bool.and(Nat.is_eq(Nat.mod(s, 2n), 0n), Bool.and(Nat.is_le(h, Nat.div(s, 2n)), Nat.is_le(s, Nat.mul(4n, m)))))

# promise: probes made for a model with BF16 rows packed one after the other are read.
# catches: a stride of exactly two bytes per element refused (Nat.is_lt(hidden, Nat.div(stride, 2n)))
law it_probes_ok_some:
  {it_probes_ok(True{}, 2n, 0n, 2n, 1n, 4n, 2n) == True{} : Bool}

def it_probes_ok_some():
  {==}

# promise: the radar takes a model only when the firmware reads its query blocks' order and the engine gives it the values of its key elements.
# harm: the core would score rows of other heads, or bytes it cannot decode, and the minimap would show noise.
# catches: the query order dropped (rd_take gives Bool.and(kv_known, rd_shape_ok(...)))
law rd_take_needs_order_and_kv:
  for +o: Bool
  for +kv: Bool
  for +k: Nat
  for +d: Nat
  for +g: Nat
  for +mk: Nat
  for +mr: Nat
  for +mg: Nat
  {Bool.and(rd_take(o, kv, k, d, g, mk, mr, mg), Bool.not(Bool.and(o, kv))) == False{} : Bool}

def rd_take_needs_order_and_kv(o, kv, k, d, g, mk, mr, mg):
  it_first_excl(Bool.and(o, kv), rd_shape_ok(k, d, g, mk, mr, mg))

# promise: the radar takes a model only when the firmware takes its attention shape.
# harm: the firmware would refuse the configuration and the radar would be on with no scores.
# catches: the firmware's shape dropped (rd_take gives Bool.and(rows_in_order, kv_known))
law rd_take_shape:
  for +o: Bool
  for +kv: Bool
  for +k: Nat
  for +d: Nat
  for +g: Nat
  for +mk: Nat
  for +mr: Nat
  for +mg: Nat
  {Bool.and(rd_take(o, kv, k, d, g, mk, mr, mg), Bool.not(rd_shape_ok(k, d, g, mk, mr, mg))) == False{} : Bool}

def rd_take_shape(o, kv, k, d, g, mk, mr, mg):
  it_and_not_excl(Bool.and(o, kv), rd_shape_ok(k, d, g, mk, mr, mg))

# promise: a model whose query blocks, key elements and attention shape the firmware takes is given the radar.
# catches: rd_take refuses every model (constant False{})
law rd_take_some:
  {rd_take(True{}, True{}, 2n, 8n, 2n, 4n, 64n, 4n) == True{} : Bool}

def rd_take_some():
  {==}

# promise: BF16 rows of several layers, shorter than the watchdog's limit and padded to the widest stride its firmware takes, are scanned.
# catches: the stride limit taken as twice the limit exclusive (Nat.is_lt(stride, Nat.mul(2n, max)))
law it_wd_ok_inside:
  {it_wd_ok(True{}, 4n, 3n, 16n, 8n) == True{} : Bool}

def it_wd_ok_inside():
  {==}

# promise: probes made for a model of several layers whose rows are padded to the widest stride the mind reader's firmware takes are read.
# catches: the stride limit taken as four elements over the limit (Nat.add(4n, max_hidden))
law it_probes_ok_inside:
  {it_probes_ok(True{}, 3n, 1n, 3n, 3n, 16n, 4n) == True{} : Bool}

def it_probes_ok_inside():
  {==}

# promise: the mind reader takes only probes it_probes_ok takes.
# harm: probes of another model, or rows the firmware refuses, would be read.
# catches: it_probes_ok dropped (it_probes_take checks the hidden size alone)
law it_probes_take_ok:
  for +b: Bool
  for +fh: Nat
  for +fl: Nat
  for +h: Nat
  for +u: Nat
  for +s: Nat
  for +m: Nat
  {Bool.and(it_probes_take(b, fh, fl, h, u, s, m), Bool.not(it_probes_ok(b, fh, fl, h, u, s, m))) == False{} : Bool}

def it_probes_take_ok(b, fh, fl, h, u, s, m):
  it_first_excl(it_probes_ok(b, fh, fl, h, u, s, m), Bool.and(Nat.is_gt(h, 0n), Nat.is_le(h, m)))

# promise: the mind reader takes only a hidden state its firmware holds: one element or more, and no more than its limit.
# harm: the firmware would refuse the configuration and the load would fail instead of serving the model without the readout.
# catches: the firmware's hidden limit dropped (it_probes_take gives it_probes_ok(...))
law it_probes_take_hidden:
  for +b: Bool
  for +fh: Nat
  for +fl: Nat
  for +h: Nat
  for +u: Nat
  for +s: Nat
  for +m: Nat
  {Bool.and(it_probes_take(b, fh, fl, h, u, s, m), Bool.not(Bool.and(Nat.is_gt(h, 0n), Nat.is_le(h, m)))) == False{} : Bool}

def it_probes_take_hidden(b, fh, fl, h, u, s, m):
  it_and_not_excl(it_probes_ok(b, fh, fl, h, u, s, m), Bool.and(Nat.is_gt(h, 0n), Nat.is_le(h, m)))

# promise: probes for a model whose hidden state is under the firmware's limit, with rows it reads, are taken.
# catches: the hidden limit compared with Nat.is_eq (Nat.is_eq(hidden, max_hidden))
law it_probes_take_inside:
  {it_probes_take(True{}, 3n, 1n, 3n, 3n, 16n, 4n) == True{} : Bool}

def it_probes_take_inside():
  {==}

# promise: the radar takes the BF16 and the FP8 E4M3 key elements its firmware decodes.
# catches: BF16 refused (rd_kv_known's KvBf16 case gives False{})
law rd_kv_known_bf16_fp8:
  {Bool.and(rd_kv_known(KV.KvBf16{}), rd_kv_known(KV.KvFp8{})) == True{} : Bool}

def rd_kv_known_bf16_fp8():
  {==}

# promise: a step is given to a core only when it fits the core (it_step_ok).
# harm: the firmware would refuse the request and the core would be taken out of use.
# catches: the step's fit dropped (it_step_give gives Nat.is_gt(n, 0n))
law it_step_give_fits:
  for +t: Nat
  for +n: Nat
  for +m: Nat
  {Bool.and(it_step_give(t, n, m), Bool.not(it_step_ok(t, m))) == False{} : Bool}

def it_step_give_fits(t, n, m):
  it_first_excl(it_step_ok(t, m), Nat.is_gt(n, 0n))

# promise: a request that names no row is never sent to a core.
# harm: the firmware would refuse the request and the core would be taken out of use.
# catches: the count of rows named dropped (it_step_give gives it_step_ok(trows, limit))
law it_step_give_needs_rows:
  for +t: Nat
  for +m: Nat
  {it_step_give(t, 0n, m) == False{} : Bool}

def it_step_give_needs_rows(t, m):
  G.g_bool_and_false_r(it_step_ok(t, m))

# promise: a step that fits a core and names one row or more is given to the core.
# catches: a single named row refused (Nat.is_gt(n, 1n))
law it_step_give_some:
  for +t: Nat
  for +n: Nat
  for +m: Nat
  {it_step_give(1n+t, 1n+n, Nat.add(1n+t, m)) == True{} : Bool}

def it_step_give_some(t, n, m):
  N.nc_and_true(it_step_ok(1n+t, Nat.add(1n+t, m)), Nat.is_gt(1n+n, 0n), N.nc_and_true(Nat.is_gt(1n+t, 0n), Nat.is_le(1n+t, Nat.add(1n+t, m)), {==}, L.nat_add_le_r(1n+t, m)), {==})

# promise: the rows the cores are pointed at for the slot after a slot start where the batched step packs that slot's rows.
# harm: a lane's readout would be computed from rows of the lane beside it, or from no lane's rows.
# catches: the taps given a layout of their own with one row of padding per slot (it_next_row0 gives Nat.add(row0, 1n+width))
law it_next_row0_packs:
  for +r0: Nat
  for +w: Nat
  {it_next_row0(r0, w) == LN.ln_pack_end(r0, w) : Nat}

def it_next_row0_packs(r0, w):
  {==}

# promise: a launch whose buffer is picked by its turn, after one picked by the step parity, moves the launch clock past the earlier launch's ring.
# harm: a reader would take the rows of a buffer the turn-picked launch already rewrote as the parity-picked launch's, and push another step's readout.
# catches: the kinds compared by the ring alone (it_same_kind gives it_bool_same(was_ahead, ahead))
law it_kind_turn_after_parity:
  for +wa: Bool
  for +a: Bool
  {Nat.is_le(N.nc_tap_ring(wa), it_kind_gap(False{}, wa, True{}, a)) == True{} : Bool}

def it_kind_turn_after_parity(wa, a):
  match wa:
    case True{}:
      {==}
    case False{}:
      {==}

# promise: a launch whose buffer is picked by the step parity, after one picked by its turn, moves the launch clock past the earlier launch's ring.
# harm: a reader would take the rows of a buffer the parity-picked launch already rewrote as the turn-picked launch's, and push another step's readout.
# catches: the kinds compared by the ring alone (it_same_kind gives it_bool_same(was_ahead, ahead))
law it_kind_parity_after_turn:
  for +wa: Bool
  for +a: Bool
  {Nat.is_le(N.nc_tap_ring(wa), it_kind_gap(True{}, wa, False{}, a)) == True{} : Bool}

def it_kind_parity_after_turn(wa, a):
  match wa:
    case True{}:
      {==}
    case False{}:
      {==}

# promise: a launch of a loop with another number of launches in flight than the launch before it moves the launch clock past the earlier launch's ring.
# harm: a reader would take the rows of a buffer the new loop already rewrote as the earlier launch's, and push another step's readout.
# catches: a switch to the ring of the launch queued ahead counted as the same kind (it_same_kind gives Bool.or(Bool.not(was_ahead), ahead) in place of it_bool_same(was_ahead, ahead))
law it_kind_ring_switch:
  for +t: Bool
  for +wt: Bool
  for +wa: Bool
  {Nat.is_le(N.nc_tap_ring(wa), it_kind_gap(wt, wa, t, Bool.not(wa))) == True{} : Bool}

def it_kind_ring_switch(t, wt, wa):
  match t:
    case True{}:
      match wt:
        case True{}:
          match wa:
            case True{}:
              {==}
            case False{}:
              {==}
        case False{}:
          match wa:
            case True{}:
              {==}
            case False{}:
              {==}
    case False{}:
      match wt:
        case True{}:
          match wa:
            case True{}:
              {==}
            case False{}:
              {==}
        case False{}:
          match wa:
            case True{}:
              {==}
            case False{}:
              {==}

# promise: a launch of the same kind as the one before it leaves the launch clock where it is, so readouts of launches still in their ring are kept.
# catches: every launch moves the clock (it_kind_gap gives N.nc_tap_ring(True{}))
law it_kind_same_keeps:
  for +t: Bool
  for +a: Bool
  {it_kind_gap(t, a, t, a) == 0n : Nat}

def it_kind_same_keeps(t, a):
  match t:
    case True{}:
      match a:
        case True{}:
          {==}
        case False{}:
          {==}
    case False{}:
      match a:
        case True{}:
          {==}
        case False{}:
          {==}

# promise: the mind reader takes probes for a model whose hidden state is exactly as large as its firmware holds.
# catches: the hidden limit compared with Nat.is_lt (Nat.is_lt(hidden, max_hidden))
law it_probes_take_at_limit:
  {it_probes_take(True{}, 4n, 1n, 4n, 3n, 16n, 4n) == True{} : Bool}

def it_probes_take_at_limit():
  {==}
