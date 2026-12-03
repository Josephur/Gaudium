# Gaudium Verified Core — draft rows of a block drafter's step: prompt-lookup rows, the walk's
# valid rows, the accept cap and the verify area of a step.
#
# A step verifies `t` rows: the root (the last verified token), drafts of the block, and
# prompt-lookup rows (tokens that followed an earlier occurrence of the sequence's last tokens).
# The kernels that lay the rows out run on the card (TPC); what they decide is written here, and
# the Rust shell uses these functions where the host decides (rows of a step, the history the card
# searches, the step width, the accept cap it holds the card to) and in the host twin that checks
# the card's lookup rows step by step (`--draft-lookup-check`).
#
# Nothing here can change a token: a draft row counts only when the target's own token equals
# it. What a wrong answer here can break is memory (a row or a width past the step, the block or
# the context) and the image rule (an image position matched, or proposed as a token).

import Base
import nat_lemmas.bend as L
import tensor_bounds.bend as T
import lemmas.bend as G
import lanes.bend as LN

# ============================================================================
# Proof helpers (erased before Rust codegen)
# ============================================================================

def dl_min_add(a: Nat, x: Nat) -> {Nat.min(a, Nat.add(a, x)) == a : Nat}:
  match a:
    case 0n:
      match x:
        case 0n: {==}
        case 1n+_: {==}
    case 1n+p:
      %dl_min_add(p, x) : {1n+Nat.min(p, Nat.add(p, x)) == 1n+_ : Nat}
      {==}

def dl_add_not_lt(r: Nat, x: Nat) -> {False{} == Nat.is_lt(Nat.add(r, x), r) : Bool}:
  match r:
    case 0n:
      match x:
        case 0n: {==}
        case 1n+_: {==}
    case 1n+p:
      dl_add_not_lt(p, x)

def dl_eq_refl(n: Nat) -> {True{} == Nat.is_eq(n, n) : Bool}:
  match n:
    case 0n: {==}
    case 1n+p:
      dl_eq_refl(p)

def dl_min_sub_le(+v: Nat, +k: Nat) -> {Nat.is_le(Nat.min(Nat.sub(v, 0n), k), v) == True{} : Bool}:
  %L.nat_sub_zero_r(v) : {Nat.is_le(Nat.min(Nat.sub(v, 0n), k), _) == True{} : Bool}
  L.nat_min_le_l(Nat.sub(v, 0n), k)

def dl_or_true_r(b: Bool) -> {Bool.or(b, True{}) == True{} : Bool}:
  match b:
    case True{}: {==}
    case False{}: {==}

def dl_sub_le_add(+t: Nat, +b: Nat, l: Nat, h: {Nat.is_le(Nat.sub(t, b), l) == True{} : Bool}) -> {Nat.is_le(t, Nat.add(b, l)) == True{} : Bool}:
  match t b:
    case 0n 0n:
      L.nat_le_zero(Nat.add(0n, l))
    case 0n 1n+bp:
      L.nat_le_zero(Nat.add(1n+bp, l))
    case 1n+tp 0n:
      h
    case 1n+tp 1n+bp:
      dl_sub_le_add(tp, bp, l, h)

def dl_gt_add_succ(+k: Nat, x: Nat) -> {True{} == Nat.is_gt(Nat.add(k, 1n+x), k) : Bool}:
  match k:
    case 0n: {==}
    case 1n+p:
      dl_gt_add_succ(p, x)

def dl_gt_add_false(+v: Nat, +x: Nat) -> {False{} == Nat.is_gt(v, Nat.add(v, x)) : Bool}:
  match v:
    case 0n:
      match x:
        case 0n: {==}
        case 1n+_: {==}
    case 1n+p:
      dl_gt_add_false(p, x)

# ============================================================================
# 1. Rows of a step
# ============================================================================

# May a step carry a block of `block` rows (the root and its drafts) and `lookup` prompt-lookup
# rows, when the widest step has `max_rows` rows? (Written so no sum is built from the request.)
def ds_step_rows_fit(+block: Nat, lookup: Nat, +max_rows: Nat) -> Bool:
  Bool.and(Nat.is_le(2n, block), Bool.and(Nat.is_le(block, max_rows), Nat.is_le(lookup, Nat.sub(max_rows, block))))

# promise: lookup rows beyond the rows a step has left after its block are refused.
# harm: the step's ids, the state rings and the emitted record are sized for the widest step; a row past them is written outside its buffer.
# catches: the lookup rows compared with max_rows instead of the rows left after the block (Nat.is_le(lookup, max_rows))
law ds_step_rows_over_refused:
  for +b: Nat
  for +m: Nat
  for x: Nat
  {ds_step_rows_fit(b, Nat.add(Nat.sub(m, b), 1n+x), m) == False{} : Bool}

def ds_step_rows_over_refused(b, m, x):
  %T.tn_le_add_succ_false(Nat.sub(m, b), x) : {Bool.and(Nat.is_le(2n, b), Bool.and(Nat.is_le(b, m), _)) == False{} : Bool}
  %Equal.sym(Bool, Bool.and(Nat.is_le(b, m), False{}), False{}, T.tn_bool_and_false_r(Nat.is_le(b, m))) : {Bool.and(Nat.is_le(2n, b), _) == False{} : Bool}
  T.tn_bool_and_false_r(Nat.is_le(2n, b))

# promise: a block with more rows than a step has is refused, with or without lookup rows.
# harm: the block's rows past the step are written outside the step's ids, state rings and emitted record.
# catches: the block's upper bound dropped (Nat.is_le(block, max_rows) removed: with no lookup rows the saturating count of rows left lets any block through)
law ds_step_rows_block_over_refused:
  for +m: Nat
  for +x: Nat
  for l: Nat
  {ds_step_rows_fit(Nat.add(m, 1n+x), l, m) == False{} : Bool}

def ds_step_rows_block_over_refused(m, x, l):
  %T.tn_le_add_succ_false(m, x) : {Bool.and(Nat.is_le(2n, Nat.add(m, 1n+x)), Bool.and(_, Nat.is_le(l, Nat.sub(m, Nat.add(m, 1n+x))))) == False{} : Bool}
  T.tn_bool_and_false_r(Nat.is_le(2n, Nat.add(m, 1n+x)))

# promise: a block of two or more rows with no lookup rows fits a step that has exactly its rows.
# catches: ds_step_rows_fit returns False{} for every request (no drafter configuration loads)
law ds_step_rows_block_alone_fits:
  for +b: Nat
  {ds_step_rows_fit(2n+b, 0n, 2n+b) == True{} : Bool}

def ds_step_rows_block_alone_fits(b):
  %Equal.sym(Bool, Nat.is_le(0n, Nat.sub(2n+b, 2n+b)), True{}, L.nat_le_zero(Nat.sub(2n+b, 2n+b))) : {Bool.and(Nat.is_le(2n, 2n+b), Bool.and(Nat.is_le(2n+b, 2n+b), _)) == True{} : Bool}
  %Equal.sym(Bool, Nat.is_le(b, b), True{}, L.nat_le_refl(b)) : {Bool.and(Nat.is_le(0n, b), Bool.and(_, True{})) == True{} : Bool}
  %Equal.sym(Bool, Nat.is_le(0n, b), True{}, L.nat_le_zero(b)) : {Bool.and(_, Bool.and(True{}, True{})) == True{} : Bool}
  {==}

# promise: a block without a draft (fewer than two rows) is refused.
# harm: the drafter's kernels are built for a root and at least one draft; a shorter block has no chain to verify.
# catches: the block's lower bound dropped (a block of 0 or 1 rows accepted)
law ds_step_rows_block_needs_a_draft:
  for +b: Nat
  for l: Nat
  for +m: Nat
  {ds_step_rows_fit(Nat.min(b, 1n), l, m) == False{} : Bool}

def ds_step_rows_block_needs_a_draft(b, l, m):
  match b:
    case 0n: {==}
    case 1n+p:
      match p:
        case 0n: {==}
        case 1n+_: {==}

# Ids a step hands to the next one: the block's (the root and its drafts), then the lookup rows.
# The Rust shell sizes the step's `next_ids` tensor and the id buffers of the step parities with
# it.
def ds_step_ids(block: Nat, lookup: Nat) -> Nat:
  Nat.add(block, lookup)

def dl_and_l(+a: Bool, +b: Bool, h: {Bool.and(a, b) == True{} : Bool}) -> {a == True{} : Bool}:
  match a:
    case True{}:
      {==}
    case False{}:
      h

def dl_and_r(+a: Bool, +b: Bool, h: {Bool.and(a, b) == True{} : Bool}) -> {b == True{} : Bool}:
  match a:
    case True{}:
      h
    case False{}:
      L.bool_absurd({b == True{} : Bool}, h)

def dl_ids_fit(+b: Nat, +m: Nat, l: Nat, hb: {Nat.is_le(b, m) == True{} : Bool}, hl: {Nat.is_le(l, Nat.sub(m, b)) == True{} : Bool}) -> {Nat.is_le(Nat.add(b, l), m) == True{} : Bool}:
  match b m:
    case 0n 0n:
      hl
    case 0n 1n+mp:
      hl
    case 1n+bp 0n:
      L.bool_absurd({Nat.is_le(Nat.add(1n+bp, l), 0n) == True{} : Bool}, hb)
    case 1n+bp 1n+mp:
      dl_ids_fit(bp, mp, l, hb, hl)

# promise: the ids of a step hold the block and every lookup row after it.
# harm: the tail fills the ids tensor to the tensor's own size; with fewer elements than the block and its lookup rows, a step as wide as both verifies ids no step wrote.
# catches: the lookup rows left out (ds_step_ids returns block)
law ds_step_ids_holds_rows:
  for +b: Nat
  for +l: Nat
  {Nat.is_le(Nat.add(b, l), ds_step_ids(b, l)) == True{} : Bool}

def ds_step_ids_holds_rows(b, l):
  L.nat_le_refl(Nat.add(b, l))

# promise: for an admitted configuration, the ids of a step never exceed the rows of the widest step.
# harm: the state rings and the emitted record are sized for the widest step; ids past it name rows no step has.
# catches: the lookup rows counted twice (Nat.add(block, Nat.add(lookup, lookup)))
law ds_step_ids_within_step:
  for +b: Nat
  for +l: Nat
  for +m: Nat
  for ok: {ds_step_rows_fit(b, l, m) == True{} : Bool}
  {Nat.is_le(ds_step_ids(b, l), m) == True{} : Bool}

def ds_step_ids_within_step(b, l, m, ok):
  +inner = dl_and_r(Nat.is_le(2n, b), Bool.and(Nat.is_le(b, m), Nat.is_le(l, Nat.sub(m, b))), ok)
  dl_ids_fit(b, m, l, dl_and_l(Nat.is_le(b, m), Nat.is_le(l, Nat.sub(m, b)), inner), dl_and_r(Nat.is_le(b, m), Nat.is_le(l, Nat.sub(m, b)), inner))

# May a step of `t` rows be listed for a drafter whose step hands `block` block ids and `lookup`
# lookup ids to the next one? (A step of `t` rows reads `t` ids. Written with a difference, so no
# sum is built from the request.) The Rust shell calls this where a load checks its widest step,
# and where the server keeps the widths of a model that takes no lookup rows inside its block.
def ds_width_in_step(+t: Nat, +block: Nat, lookup: Nat) -> Bool:
  Nat.is_le(Nat.sub(t, block), lookup)

# promise: a listed step never has more rows than the ids a step hands on.
# harm: the rows past the ids verify draft ids no step wrote, in an id tensor sized for the block and its lookup rows.
# catches: one row too many let through (Nat.is_le(Nat.sub(Nat.sub(t, 1n), block), lookup))
law ds_width_in_step_bound:
  for +t: Nat
  for +b: Nat
  for +l: Nat
  for ok: {ds_width_in_step(t, b, l) == True{} : Bool}
  {Nat.is_le(t, Nat.add(b, l)) == True{} : Bool}

def ds_width_in_step_bound(t, b, l, ok):
  dl_sub_le_add(t, b, l, ok)

# promise: a step with exactly the rows of the block and its lookup rows is listed.
# catches: the lookup ids left out (Nat.is_le(t, block)): the step that carries the lookup rows is refused
law ds_width_in_step_takes_all_ids:
  for +b: Nat
  for +l: Nat
  {ds_width_in_step(Nat.add(b, l), b, l) == True{} : Bool}

def ds_width_in_step_takes_all_ids(b, l):
  %Equal.sym(Nat, Nat.sub(Nat.add(b, l), b), l, L.nat_add_sub_cancel_l(b, l)) : {Nat.is_le(_, l) == True{} : Bool}
  L.nat_le_refl(l)

# Rows of a drafted block (the root and its drafts) in a step of `t` rows whose last `lookup` rows
# are lookup rows. The Rust shell calls this where it sizes a chain's drafts (a model's own MTP
# head, which drafts the same number of tokens whatever rows a step verifies), and admits the
# result with `ds_step_rows_fit` and `ds_width_in_step`.
def ds_chain_block(t: Nat, lookup: Nat) -> Nat:
  Nat.sub(t, lookup)

def dl_sub_le(+t: Nat, +r: Nat) -> {Nat.is_le(Nat.sub(t, r), t) == True{} : Bool}:
  match t r:
    case 0n 0n:
      {==}
    case 0n 1n+s:
      {==}
    case 1n+q 0n:
      L.nat_le_refl(q)
    case 1n+q 1n+s:
      L.nat_le_succ_r(Nat.sub(q, s), q, dl_sub_le(q, s))

def dl_sub_succ(+q: Nat, +d: Nat, h: {Nat.is_le(d, q) == True{} : Bool}) -> {Nat.sub(1n+q, d) == 1n+Nat.sub(q, d) : Nat}:
  match q d:
    case 0n 0n:
      {==}
    case 0n 1n+e:
      L.bool_absurd({Nat.sub(1n, 1n+e) == 1n+Nat.sub(0n, 1n+e) : Nat}, h)
    case 1n+p 0n:
      {==}
    case 1n+p 1n+e:
      dl_sub_succ(p, e, h)

def dl_rest_le(+t: Nat, +r: Nat) -> {Nat.is_le(Nat.sub(t, Nat.sub(t, r)), r) == True{} : Bool}:
  match t r:
    case 0n 0n:
      {==}
    case 0n 1n+s:
      {==}
    case 1n+q 0n:
      %Equal.sym(Nat, Nat.sub(q, q), 0n, L.nat_sub_self(q)) : {Nat.is_le(_, 0n) == True{} : Bool}
      {==}
    case 1n+q 1n+s:
      %Equal.sym(Nat, Nat.sub(1n+q, Nat.sub(q, s)), 1n+Nat.sub(q, Nat.sub(q, s)), dl_sub_succ(q, Nat.sub(q, s), dl_sub_le(q, s))) : {Nat.is_le(_, 1n+s) == True{} : Bool}
      dl_rest_le(q, s)

def dl_rest_ge(+t: Nat, +r: Nat, h: {Nat.is_le(1n, Nat.sub(t, r)) == True{} : Bool}) -> {Nat.is_le(r, Nat.sub(t, Nat.sub(t, r))) == True{} : Bool}:
  match t r:
    case 0n 0n:
      {==}
    case 0n 1n+s:
      L.bool_absurd({Nat.is_le(1n+s, 0n) == True{} : Bool}, h)
    case 1n+q 0n:
      L.nat_le_zero(Nat.sub(1n+q, 1n+q))
    case 1n+q 1n+s:
      %Equal.sym(Nat, Nat.sub(1n+q, Nat.sub(q, s)), 1n+Nat.sub(q, Nat.sub(q, s)), dl_sub_succ(q, Nat.sub(q, s), dl_sub_le(q, s))) : {Nat.is_le(1n+s, _) == True{} : Bool}
      dl_rest_ge(q, s, h)

# promise: a step's rows beyond a chain's block are all lookup rows, so every row a step verifies has an id the step before it wrote.
# harm: the row left over verifies a draft id no step wrote, in an id tensor sized for the block and its lookup rows.
# catches: one row too few for the block (Nat.sub(Nat.sub(t, 1n), lookup)): the widest step is wider than the ids
law ds_chain_block_covers_step:
  for +t: Nat
  for +l: Nat
  {ds_width_in_step(t, ds_chain_block(t, l), l) == True{} : Bool}

def ds_chain_block_covers_step(t, l):
  dl_rest_le(t, l)

def dl_ge_one(+b: Nat, h: {Nat.is_le(2n, b) == True{} : Bool}) -> {Nat.is_le(1n, b) == True{} : Bool}:
  match b:
    case 0n:
      h
    case 1n+p:
      L.nat_le_zero(p)

# promise: whenever a chain is left a draft, its block and the lookup rows together are admitted for the step they share.
# harm: the state rings, the emitted record and the id buffers are sized for the widest step; a longer block names rows no step has.
# catches: the lookup rows not taken from the block (ds_chain_block returns t)
law ds_chain_block_fits_step:
  for +t: Nat
  for +l: Nat
  for +ok: {Nat.is_le(2n, ds_chain_block(t, l)) == True{} : Bool}
  {ds_step_rows_fit(ds_chain_block(t, l), l, t) == True{} : Bool}

def ds_chain_block_fits_step(t, l, ok):
  %Equal.sym(Bool, Nat.is_le(l, Nat.sub(t, Nat.sub(t, l))), True{}, dl_rest_ge(t, l, dl_ge_one(Nat.sub(t, l), ok))) : {Bool.and(Nat.is_le(2n, Nat.sub(t, l)), Bool.and(Nat.is_le(Nat.sub(t, l), t), _)) == True{} : Bool}
  %Equal.sym(Bool, Nat.is_le(Nat.sub(t, l), t), True{}, dl_sub_le(t, l)) : {Bool.and(Nat.is_le(2n, Nat.sub(t, l)), Bool.and(_, True{})) == True{} : Bool}
  %Equal.sym(Bool, Nat.is_le(2n, Nat.sub(t, l)), True{}, ok) : {Bool.and(_, True{}) == True{} : Bool}
  {==}

# Drafts the step after a step of `k` drafts may verify, when a full step hands on `full` drafts.
# `one_row_tail`: a step of one row (no draft) still runs the drafter and the lookup tail, so it
# writes the ids and the token history like any other. A drafter whose one-row step writes only the
# next token leaves nothing for the next step to verify, and the history it skipped has a gap no
# later step fills. The Rust shell calls this where a request launches a step that keeps a history.
def ds_chain_left(k: Nat, full: Nat, one_row_tail: Bool) -> Nat:
  match k one_row_tail:
    case 0n True{}:
      full
    case 0n False{}:
      0n
    case 1n+kp tail:
      full

# promise: after a step that wrote no drafts, the next step verifies none.
# harm: the next step verifies draft ids of an older step and searches a token history with rows never written, whose values become embedding indices.
# catches: the one-row step's missing tail ignored (full for every k)
law ds_chain_left_nothing_written:
  for +full: Nat
  {ds_chain_left(0n, full, False{}) == 0n : Nat}

def ds_chain_left_nothing_written(full):
  {==}

# promise: the next step never verifies more drafts than a full step hands on.
# harm: the rows past them verify ids no step wrote.
# catches: one draft too many (1n+full after a step with drafts)
law ds_chain_left_within_full:
  for +k: Nat
  for +full: Nat
  for +tail: Bool
  {Nat.is_le(ds_chain_left(k, full, tail), full) == True{} : Bool}

def ds_chain_left_within_full(k, full, tail):
  match k tail:
    case 0n True{}:
      L.nat_le_refl(full)
    case 0n False{}:
      L.nat_le_zero(full)
    case 1n+kp t:
      L.nat_le_refl(full)

# promise: after a step that wrote drafts, the next step may verify at least one when a full step hands one on.
# catches: the drafts given up after every step (0n for every input): one step decides that no later one speculates
law ds_chain_left_keeps_some:
  for +k: Nat
  for +f: Nat
  for +tail: Bool
  {Nat.is_le(1n, ds_chain_left(1n+k, 1n+f, tail)) == True{} : Bool}

def ds_chain_left_keeps_some(k, f, tail):
  L.nat_le_zero(f)

# promise: after a one-row step that ran the drafter and the lookup tail, the next step may verify at least one draft.
# catches: the tail of a one-row step ignored (0n for every one-row step)
law ds_chain_left_keeps_tail:
  for +f: Nat
  {Nat.is_le(1n, ds_chain_left(0n, 1n+f, True{})) == True{} : Bool}

def ds_chain_left_keeps_tail(f):
  L.nat_le_zero(f)

# Rows a step may have at a cursor: `room` = the context's positions from the cursor on (the
# context's positions minus the cursor), `history` = the step keeps the request's token history
# (it has lookup rows). The history has one element per context position, and the step's tail
# writes the tokens the step confirmed into it: the accepted drafts, then the target's own token
# after the last accepted one, which lies at the cursor plus the step's rows when every draft is
# accepted. So a step with a history leaves one position free. The Rust shell calls this where a
# request chooses the width of the step it launches.
def ds_step_room(room: Nat, history: Bool) -> Nat:
  match history:
    case True{}:
      Nat.sub(room, 1n)
    case False{}:
      room

def dl_room_slot(+tp: Nat, +room: Nat, ok: {Nat.is_le(1n+tp, Nat.sub(room, 1n)) == True{} : Bool}) -> {Nat.is_lt(1n+tp, room) == True{} : Bool}:
  match room:
    case 0n:
      L.bool_absurd({Nat.is_lt(1n+tp, 0n) == True{} : Bool}, ok)
    case 1n+rp:
      match rp:
        case 0n:
          L.bool_absurd({Nat.is_lt(1n+tp, 1n) == True{} : Bool}, ok)
        case 1n+rpp:
          %Equal.sym(Bool, Nat.is_lt(tp, 1n+rpp), Nat.is_le(tp, rpp), L.nat_lt_succ_eq_le(tp, rpp)) : {_ == True{} : Bool}
          ok

# promise: a step is never offered more rows than the context has positions left from its cursor.
# harm: rows past the context write K / V rows past the caches.
# catches: the room of a step without a history grown by one (Nat.add(room, 1n))
law ds_step_room_within:
  for +room: Nat
  for h: Bool
  {Nat.is_le(ds_step_room(room, h), room) == True{} : Bool}

def ds_step_room_within(room, h):
  match h:
    case True{}:
      G.g_nat_sub_le_self(room, 1n)
    case False{}:
      L.nat_le_refl(room)

# promise: a step that keeps the token history has fewer rows than the context has positions left from its cursor.
# harm: the lookup tail writes the token after the step's last row into the history, at the cursor plus the step's rows; with no position left that is one element past the history tensor.
# catches: the history ignored (ds_step_room returns room in both cases): a step that ends at the context boundary and accepts every draft writes past the history
law ds_step_room_keeps_history_slot:
  for +tp: Nat
  for +room: Nat
  for ok: {Nat.is_le(1n+tp, ds_step_room(room, True{})) == True{} : Bool}
  {Nat.is_lt(1n+tp, room) == True{} : Bool}

def ds_step_room_keeps_history_slot(tp, room, ok):
  dl_room_slot(tp, room, ok)

# promise: a step is offered every position of the room but one, with or without a history.
# catches: no room with a history (ds_step_room returns 0n there): a step with lookup rows is never launched
law ds_step_room_keeps_the_rest:
  for +room: Nat
  for h: Bool
  {Nat.is_le(Nat.sub(room, 1n), ds_step_room(room, h)) == True{} : Bool}

def ds_step_room_keeps_the_rest(room, h):
  match h:
    case True{}:
      L.nat_le_refl(Nat.sub(room, 1n))
    case False{}:
      G.g_nat_sub_le_self(room, 1n)

# ============================================================================
# 2. Where the lookup rows start
# ============================================================================

# Where a step's lookup rows start.
type LookupMode is Data:
  LookTail{}
  LookCut{}
  LookRoot{}

# Does the walk trust its whole block? (`vw` = the rows it trusts, the root and the drafts above
# its trust threshold; `k` = the block's drafts. The rows a step computes are a longer prefix:
# `ds_lookup_valid`.)
def ds_walk_whole(+vw: Nat, +k: Nat) -> Bool:
  Nat.is_gt(vw, k)

# promise: a walk that trusts no more rows than the block has drafts does not trust its whole block.
# catches: the root not counted (Nat.is_ge(vw, k)): a block whose last draft the walk did not trust is taken as whole
law ds_walk_whole_needs_every_draft:
  for +v: Nat
  for +x: Nat
  {ds_walk_whole(v, Nat.add(v, x)) == False{} : Bool}

def ds_walk_whole_needs_every_draft(v, x):
  Equal.sym(Bool, False{}, Nat.is_gt(v, Nat.add(v, x)), dl_gt_add_false(v, x))

# promise: a walk that trusts the root and every draft trusts its whole block.
# catches: ds_walk_whole returns False{} for every count (no block is ever whole: the lookup rows after a block are never laid out)
law ds_walk_whole_takes_full_block:
  for +k: Nat
  for x: Nat
  {ds_walk_whole(Nat.add(k, 1n+x), k) == True{} : Bool}

def ds_walk_whole_takes_full_block(k, x):
  Equal.sym(Bool, True{}, Nat.is_gt(Nat.add(k, 1n+x), k), dl_gt_add_succ(k, x))

def ds_lookup_root_if(k: Nat, whole: Bool) -> Nat:
  match whole:
    case True{}:
      k
    case False{}:
      0n

# Drafts of the next block the lookup key includes, and after which the lookup rows start: `k` =
# the block's drafts, `vw` = the rows the walk trusts (the root and the drafts above its trust
# threshold). LookTail: every draft. LookCut: the drafts the walk trusts. LookRoot: none when the
# walk does not trust its whole block (the rows start at the verified token), else every draft.
def ds_lookup_cut(mode: LookupMode, +k: Nat, +vw: Nat) -> Nat:
  match mode:
    case LookTail{}:
      k
    case LookCut{}:
      Nat.min(Nat.sub(vw, 1n), k)
    case LookRoot{}:
      ds_lookup_root_if(k, ds_walk_whole(vw, k))

def dl_root_if_le(+k: Nat, whole: Bool) -> {Nat.is_le(ds_lookup_root_if(k, whole), k) == True{} : Bool}:
  match whole:
    case True{}:
      L.nat_le_refl(k)
    case False{}:
      L.nat_le_zero(k)

# promise: the lookup key never includes more drafts than the block has.
# harm: the kernels index the block's ids with this count; one more reads past the tensor.
# catches: LookCut returns Nat.sub(vw, 1n) without the bound of the block's drafts (a count above the block, as the first step's "every row", reads past the chain)
law ds_lookup_cut_inside_block:
  for mode: LookupMode
  for +k: Nat
  for +vw: Nat
  {Nat.is_le(ds_lookup_cut(mode, k, vw), k) == True{} : Bool}

def ds_lookup_cut_inside_block(mode, k, vw):
  match mode:
    case LookTail{}:
      L.nat_le_refl(k)
    case LookCut{}:
      L.nat_min_le_r(Nat.sub(vw, 1n), k)
    case LookRoot{}:
      dl_root_if_le(k, ds_walk_whole(vw, k))

# promise: the cut mode never keeps a draft the walk did not keep.
# catches: LookCut keeps one draft more (Nat.min(vw, k) or Nat.min(Nat.add(vw, 1n), k)): an untrusted draft stays in front of the lookup rows
law ds_lookup_cut_within_kept:
  for +k: Nat
  for +v: Nat
  {Nat.is_le(ds_lookup_cut(LookCut{}, k, 1n+v), v) == True{} : Bool}

def ds_lookup_cut_within_kept(k, v):
  %L.nat_sub_zero_r(v) : {Nat.is_le(Nat.min(Nat.sub(v, 0n), k), _) == True{} : Bool}
  L.nat_min_le_l(Nat.sub(v, 0n), k)

# promise: the cut mode keeps every draft the walk trusts, when the block has them.
# catches: the cut and root arms of ds_lookup_cut swapped (a cut chain's lookup rows start at the verified token and its trusted drafts are dropped)
law ds_lookup_cut_keeps_trusted:
  for +v: Nat
  for +x: Nat
  {ds_lookup_cut(LookCut{}, Nat.add(v, x), 1n+v) == v : Nat}

def ds_lookup_cut_keeps_trusted(v, x):
  %Equal.sym(Nat, Nat.sub(v, 0n), v, L.nat_sub_zero_r(v)) : {Nat.min(_, Nat.add(v, x)) == v : Nat}
  dl_min_add(v, x)

# promise: with the lookup rows after the block (every run that does not ask for a branch) the key includes every draft, whatever the walk reports.
# catches: LookTail cuts like LookCut (Nat.min(Nat.sub(vw, 1n), k)), moving the rows of runs that never asked for it
law ds_lookup_tail_keeps_block:
  for +k: Nat
  for +vw: Nat
  {ds_lookup_cut(LookTail{}, k, vw) == k : Nat}

def ds_lookup_tail_keeps_block(k, vw):
  {==}

# promise: when the walk does not trust its whole block, the root mode starts the lookup rows at the verified token.
# catches: LookRoot keeps the block once the walk trusts one draft (ds_lookup_root_if(k, Nat.is_gt(vw, 1n))): the rows stay behind drafts the walk did not trust
law ds_lookup_root_starts_at_root:
  for +v: Nat
  for +x: Nat
  {ds_lookup_cut(LookRoot{}, Nat.add(v, x), v) == 0n : Nat}

def ds_lookup_root_starts_at_root(v, x):
  %dl_gt_add_false(v, x) : {ds_lookup_root_if(Nat.add(v, x), _) == 0n : Nat}
  {==}

# promise: when the walk trusts its whole block, the root mode keeps every draft in front of the lookup rows.
# catches: LookRoot returns 0n for every count (the lookup rows replace a block the walk trusted)
law ds_lookup_root_keeps_whole_block:
  for +k: Nat
  for x: Nat
  {ds_lookup_cut(LookRoot{}, k, Nat.add(k, 1n+x)) == k : Nat}

def ds_lookup_root_keeps_whole_block(k, x):
  %dl_gt_add_succ(k, x) : {ds_lookup_root_if(k, _) == k : Nat}
  {==}

def ds_lookup_may(mode: LookupMode, whole: Bool) -> Bool:
  match mode:
    case LookTail{}:
      whole
    case LookCut{}:
      True{}
    case LookRoot{}:
      True{}

def ds_lookup_need(whole: Bool, nmin_t: Nat, nmin_b: Nat) -> Nat:
  match whole:
    case True{}:
      nmin_t
    case False{}:
      nmin_b

# Are the lookup rows laid out? `whole` = the walk kept its whole block, `n` = tokens of the
# match (0 = none), `nmin_t` / `nmin_b` = the tokens a match needs after a whole block / at a cut
# chain, `first_ok` = the first token that followed the match is a real token (not an image
# position).
def ds_lookup_used(mode: LookupMode, +whole: Bool, +n: Nat, nmin_t: Nat, nmin_b: Nat, first_ok: Bool) -> Bool:
  Bool.and(first_ok, Bool.and(ds_lookup_may(mode, whole), Bool.and(Nat.is_lt(0n, n), Nat.is_le(ds_lookup_need(whole, nmin_t, nmin_b), n))))

# promise: lookup rows whose first token would be an image position are never laid out.
# harm: an image position proposed as a draft is gathered as a token embedding and verified as text.
# catches: first_ok ignored (the rows laid out whenever a match exists)
law ds_lookup_image_never_proposed:
  for mode: LookupMode
  for whole: Bool
  for +n: Nat
  for t: Nat
  for b: Nat
  {ds_lookup_used(mode, whole, n, t, b, False{}) == False{} : Bool}

def ds_lookup_image_never_proposed(mode, whole, n, t, b):
  {==}

# promise: after a cut chain, a run that did not ask for a branch lays out no lookup rows.
# catches: the mode ignored after a cut chain (LookTail treated like LookCut)
law ds_lookup_tail_respects_cut:
  for +n: Nat
  for t: Nat
  for b: Nat
  for ok: Bool
  {ds_lookup_used(LookTail{}, False{}, n, t, b, ok) == False{} : Bool}

def ds_lookup_tail_respects_cut(n, t, b, ok):
  T.tn_bool_and_false_r(ok)

# promise: after a whole block, a match of at least the tokens asked for whose continuation is a real token is used, in every mode.
# catches: ds_lookup_used returns False{} for every match (lookup rows are never laid out)
law ds_lookup_long_match_used:
  for mode: LookupMode
  for +t: Nat
  for x: Nat
  for b: Nat
  {ds_lookup_used(mode, True{}, Nat.add(1n+t, x), 1n+t, b, True{}) == True{} : Bool}

def ds_lookup_long_match_used(mode, t, x, b):
  match mode:
    case LookTail{}:
      %Equal.sym(Bool, Nat.is_le(t, Nat.add(t, x)), True{}, L.nat_add_le_r(t, x)) : {Bool.and(True{}, Bool.and(True{}, Bool.and(True{}, _))) == True{} : Bool}
      {==}
    case LookCut{}:
      %Equal.sym(Bool, Nat.is_le(t, Nat.add(t, x)), True{}, L.nat_add_le_r(t, x)) : {Bool.and(True{}, Bool.and(True{}, Bool.and(True{}, _))) == True{} : Bool}
      {==}
    case LookRoot{}:
      %Equal.sym(Bool, Nat.is_le(t, Nat.add(t, x)), True{}, L.nat_add_le_r(t, x)) : {Bool.and(True{}, Bool.and(True{}, Bool.and(True{}, _))) == True{} : Bool}
      {==}

# promise: at a cut chain, the cut mode lays out a match of at least the tokens asked for whose continuation is a real token.
# catches: ds_lookup_may returns whole for every mode (a branch is never taken)
law ds_lookup_cut_match_used:
  for t: Nat
  for +b: Nat
  for x: Nat
  {ds_lookup_used(LookCut{}, False{}, Nat.add(1n+b, x), t, 1n+b, True{}) == True{} : Bool}

def ds_lookup_cut_match_used(t, b, x):
  %Equal.sym(Bool, Nat.is_le(b, Nat.add(b, x)), True{}, L.nat_add_le_r(b, x)) : {Bool.and(True{}, Bool.and(True{}, Bool.and(True{}, _))) == True{} : Bool}
  {==}

# promise: at a cut chain, the root mode lays out a match of at least the tokens asked for whose continuation is a real token.
# catches: ds_lookup_need returns nmin_t at a cut chain (the branch threshold ignored, a longer one applied)
law ds_lookup_root_match_used:
  for t: Nat
  for +b: Nat
  for x: Nat
  {ds_lookup_used(LookRoot{}, False{}, Nat.add(1n+b, x), t, 1n+b, True{}) == True{} : Bool}

def ds_lookup_root_match_used(t, b, x):
  %Equal.sym(Bool, Nat.is_le(b, Nat.add(b, x)), True{}, L.nat_add_le_r(b, x)) : {Bool.and(True{}, Bool.and(True{}, Bool.and(True{}, _))) == True{} : Bool}
  {==}

# promise: after a whole block, a match shorter than the tokens asked for is never used.
# catches: ds_lookup_need returns 0n (any match is used whatever the threshold)
law ds_lookup_short_match_refused:
  for mode: LookupMode
  for +n: Nat
  for x: Nat
  for b: Nat
  for ok: Bool
  {ds_lookup_used(mode, True{}, n, Nat.add(n, 1n+x), b, ok) == False{} : Bool}

def ds_lookup_short_match_refused(mode, n, x, b, ok):
  %T.tn_le_add_succ_false(n, x) : {Bool.and(ok, Bool.and(ds_lookup_may(mode, True{}), Bool.and(Nat.is_lt(0n, n), _))) == False{} : Bool}
  %Equal.sym(Bool, Bool.and(Nat.is_lt(0n, n), False{}), False{}, T.tn_bool_and_false_r(Nat.is_lt(0n, n))) : {Bool.and(ok, Bool.and(ds_lookup_may(mode, True{}), _)) == False{} : Bool}
  %Equal.sym(Bool, Bool.and(ds_lookup_may(mode, True{}), False{}), False{}, T.tn_bool_and_false_r(ds_lookup_may(mode, True{}))) : {Bool.and(ok, _) == False{} : Bool}
  T.tn_bool_and_false_r(ok)

# promise: at a cut chain, a match shorter than the tokens a branch asks for is never used.
# catches: the branch threshold replaced by the whole-block one at a cut chain (ds_lookup_need returns nmin_t), so short matches replace drafts
law ds_lookup_short_branch_refused:
  for mode: LookupMode
  for +n: Nat
  for x: Nat
  for t: Nat
  for ok: Bool
  {ds_lookup_used(mode, False{}, n, t, Nat.add(n, 1n+x), ok) == False{} : Bool}

def ds_lookup_short_branch_refused(mode, n, x, t, ok):
  %T.tn_le_add_succ_false(n, x) : {Bool.and(ok, Bool.and(ds_lookup_may(mode, False{}), Bool.and(Nat.is_lt(0n, n), _))) == False{} : Bool}
  %Equal.sym(Bool, Bool.and(Nat.is_lt(0n, n), False{}), False{}, T.tn_bool_and_false_r(Nat.is_lt(0n, n))) : {Bool.and(ok, Bool.and(ds_lookup_may(mode, False{}), _)) == False{} : Bool}
  %Equal.sym(Bool, Bool.and(ds_lookup_may(mode, False{}), False{}), False{}, T.tn_bool_and_false_r(ds_lookup_may(mode, False{}))) : {Bool.and(ok, _) == False{} : Bool}
  T.tn_bool_and_false_r(ok)

# promise: without a match no lookup rows are laid out.
# harm: the rows would be copied from in front of the history, not from after an earlier occurrence.
# catches: the "a match exists" test loosened to 0 <= n (Nat.is_le(0n, n))
law ds_lookup_no_match_no_rows:
  for mode: LookupMode
  for +whole: Bool
  for t: Nat
  for b: Nat
  for ok: Bool
  {ds_lookup_used(mode, whole, 0n, t, b, ok) == False{} : Bool}

def ds_lookup_no_match_no_rows(mode, whole, t, b, ok):
  %Equal.sym(Bool, Bool.and(ds_lookup_may(mode, whole), False{}), False{}, T.tn_bool_and_false_r(ds_lookup_may(mode, whole))) : {Bool.and(ok, _) == False{} : Bool}
  T.tn_bool_and_false_r(ok)

# Does a match grow by one more token? `key_masked` = the key's token there is an image position
# (below 0 in the history), `same` = the earlier token equals the key's.
def ds_lookup_extends(key_masked: Bool, same: Bool) -> Bool:
  Bool.and(Bool.not(key_masked), same)

# promise: a match never grows over an image position of the key.
# harm: two image spans hold the same pad id; matching them would propose what followed another image.
# catches: the mask test dropped (ds_lookup_extends returns same)
law ds_lookup_no_match_over_image:
  for s: Bool
  {ds_lookup_extends(True{}, s) == False{} : Bool}

def ds_lookup_no_match_over_image(s):
  {==}

# promise: over real tokens a match grows exactly when the tokens are equal.
# catches: ds_lookup_extends returns False{} always (no match longer than one token)
law ds_lookup_match_over_text:
  for s: Bool
  {ds_lookup_extends(False{}, s) == s : Bool}

def ds_lookup_match_over_text(s):
  {==}

# Does the history the card searches hide this prompt token? Image and video positions do.
def ds_lookup_masks(+tok: Nat, image_id: Nat, video_id: Nat) -> Bool:
  Bool.or(Nat.is_eq(tok, image_id), Nat.is_eq(tok, video_id))

# promise: an image position is hidden from the lookup history.
# catches: only the video id is hidden (Nat.is_eq(tok, video_id))
law ds_lookup_masks_image:
  for +i: Nat
  for v: Nat
  {ds_lookup_masks(i, i, v) == True{} : Bool}

def ds_lookup_masks_image(i, v):
  %dl_eq_refl(i) : {Bool.or(_, Nat.is_eq(i, v)) == True{} : Bool}
  {==}

# promise: a video position is hidden from the lookup history.
# catches: only the image id is hidden (Nat.is_eq(tok, image_id))
law ds_lookup_masks_video:
  for i: Nat
  for +v: Nat
  {ds_lookup_masks(v, i, v) == True{} : Bool}

def ds_lookup_masks_video(i, v):
  %dl_eq_refl(v) : {Bool.or(Nat.is_eq(v, i), _) == True{} : Bool}
  dl_or_true_r(Nat.is_eq(v, i))

# promise: a text token is not hidden when neither pad id equals it (shown for token 0).
# catches: ds_lookup_masks returns True{} for every token (the lookup never matches anything)
law ds_lookup_keeps_text:
  for i: Nat
  for v: Nat
  {ds_lookup_masks(0n, 1n+i, 1n+v) == False{} : Bool}

def ds_lookup_keeps_text(i, v):
  {==}

# ============================================================================
# 3. Valid rows of the next step, and what a step may accept
# ============================================================================

# Rows of the next step that are computed and may be accepted, of its `w` rows. With the lookup
# rows used: the root, the `c` drafts kept and the `g` lookup rows laid out. Else the walk's own
# count `vw`, held between the root alone and the block (`k` drafts).
def ds_lookup_valid(used: Bool, +c: Nat, g: Nat, +vw: Nat, +k: Nat, +w: Nat) -> Nat:
  match used:
    case True{}:
      Nat.min(1n+Nat.add(c, g), w)
    case False{}:
      Nat.min(1n+Nat.min(Nat.sub(vw, 1n), k), w)

# promise: the valid rows never exceed the rows of the step.
# harm: the accept would take drafts from rows no step buffer holds.
# catches: the used case returns 1n+Nat.add(c, g) without the bound of the step's rows
law ds_lookup_valid_inside_step:
  for used: Bool
  for +c: Nat
  for g: Nat
  for +vw: Nat
  for +k: Nat
  for +w: Nat
  {Nat.is_le(ds_lookup_valid(used, c, g, vw, k, w), w) == True{} : Bool}

def ds_lookup_valid_inside_step(used, c, g, vw, k, w):
  match used:
    case True{}:
      L.nat_min_le_r(1n+Nat.add(c, g), w)
    case False{}:
      L.nat_min_le_r(1n+Nat.min(Nat.sub(vw, 1n), k), w)

# promise: the root is always a valid row of a step that has a row.
# harm: with no valid row the step computes nothing and the accept has no token to emit.
# catches: the walk's count passed through unclamped (Nat.min(vw, w): a count of 0 leaves no row)
law ds_lookup_valid_has_root:
  for used: Bool
  for +c: Nat
  for g: Nat
  for +vw: Nat
  for +k: Nat
  for +w: Nat
  {Nat.is_le(1n, ds_lookup_valid(used, c, g, vw, k, 1n+w)) == True{} : Bool}

def ds_lookup_valid_has_root(used, c, g, vw, k, w):
  match used:
    case True{}:
      L.nat_le_zero(Nat.min(Nat.add(c, g), w))
    case False{}:
      L.nat_le_zero(Nat.min(Nat.min(Nat.sub(vw, 1n), k), w))

# promise: every lookup row laid out is a valid row when the step has the rows.
# catches: the lookup rows left out of the count (Nat.min(1n+c, w): rows laid out are never verified)
law ds_lookup_valid_counts_rows:
  for +c: Nat
  for g: Nat
  for +vw: Nat
  for +k: Nat
  for x: Nat
  {ds_lookup_valid(True{}, c, g, vw, k, Nat.add(1n+Nat.add(c, g), x)) == 1n+Nat.add(c, g) : Nat}

def ds_lookup_valid_counts_rows(c, g, vw, k, x):
  %dl_min_add(Nat.add(c, g), x) : {1n+Nat.min(Nat.add(c, g), Nat.add(Nat.add(c, g), x)) == 1n+_ : Nat}
  {==}

# promise: without lookup rows, the valid rows never exceed the count the walk gave.
# catches: one row more than the walk kept (1n+Nat.min(Nat.add(vw, 1n), k)): a row the walk did not trust is computed and may be accepted
law ds_lookup_valid_within_walk:
  for +c: Nat
  for g: Nat
  for +v: Nat
  for +k: Nat
  for +w: Nat
  {Nat.is_le(ds_lookup_valid(False{}, c, g, 1n+v, k, w), 1n+v) == True{} : Bool}

def ds_lookup_valid_within_walk(c, g, v, k, w):
  L.nat_le_trans(Nat.min(1n+Nat.min(Nat.sub(v, 0n), k), w), 1n+Nat.min(Nat.sub(v, 0n), k), 1n+v, L.nat_min_le_l(1n+Nat.min(Nat.sub(v, 0n), k), w), dl_min_sub_le(v, k))

# promise: without lookup rows, the valid rows never exceed the rows of the block.
# catches: the bound of the block's drafts dropped (Nat.min(1n+Nat.sub(vw, 1n), w)): a walk count above the block, as the first step's "every row", marks rows past the block valid
law ds_lookup_valid_inside_block:
  for +c: Nat
  for g: Nat
  for +vw: Nat
  for +k: Nat
  for +w: Nat
  {Nat.is_le(ds_lookup_valid(False{}, c, g, vw, k, w), 1n+k) == True{} : Bool}

def ds_lookup_valid_inside_block(c, g, vw, k, w):
  L.nat_le_trans(Nat.min(1n+Nat.min(Nat.sub(vw, 1n), k), w), 1n+Nat.min(Nat.sub(vw, 1n), k), 1n+k, L.nat_min_le_l(1n+Nat.min(Nat.sub(vw, 1n), k), w), L.nat_min_le_r(Nat.sub(vw, 1n), k))

# promise: without lookup rows, every row the walk gave inside the block is a valid row when the step has the rows.
# catches: the root alone returned (Nat.min(1n, w)): no draft of a step without lookup rows is ever computed
law ds_lookup_valid_keeps_walk:
  for +c: Nat
  for g: Nat
  for +v: Nat
  for +x: Nat
  for +y: Nat
  {ds_lookup_valid(False{}, c, g, 1n+v, Nat.add(v, x), Nat.add(1n+v, y)) == 1n+v : Nat}

def ds_lookup_valid_keeps_walk(c, g, v, x, y):
  %Equal.sym(Nat, Nat.sub(v, 0n), v, L.nat_sub_zero_r(v)) : {1n+Nat.min(Nat.min(_, Nat.add(v, x)), Nat.add(v, y)) == 1n+v : Nat}
  %Equal.sym(Nat, Nat.min(v, Nat.add(v, x)), v, dl_min_add(v, x)) : {1n+Nat.min(_, Nat.add(v, y)) == 1n+v : Nat}
  %dl_min_add(v, y) : {1n+Nat.min(v, Nat.add(v, y)) == 1n+_ : Nat}
  {==}

# Most drafts a step of `t` rows may accept when `valid` of its rows were computed.
def ds_accept_cap(+valid: Nat, +t: Nat) -> Nat:
  Nat.min(Nat.sub(valid, 1n), Nat.sub(t, 1n))

# promise: a step never accepts more drafts than it has draft rows.
# harm: the host reads one emitted token per accepted draft from a record sized for the step.
# catches: ds_accept_cap returns Nat.sub(valid, 1n) alone (the "every row" count of a first step exceeds a narrow step)
law ds_accept_cap_inside_step:
  for +valid: Nat
  for +t: Nat
  {Nat.is_le(ds_accept_cap(valid, t), Nat.sub(t, 1n)) == True{} : Bool}

def ds_accept_cap_inside_step(valid, t):
  L.nat_min_le_r(Nat.sub(valid, 1n), Nat.sub(t, 1n))

# promise: a step never accepts a draft from a row that was not computed.
# harm: a row past the valid rows holds no verify result; a draft accepted there is not the target's token.
# catches: ds_accept_cap returns Nat.sub(t, 1n) alone (the valid rows ignored)
law ds_accept_cap_inside_valid:
  for +valid: Nat
  for +t: Nat
  {Nat.is_le(ds_accept_cap(valid, t), Nat.sub(valid, 1n)) == True{} : Bool}

def ds_accept_cap_inside_valid(valid, t):
  L.nat_min_le_l(Nat.sub(valid, 1n), Nat.sub(t, 1n))

# promise: with every row computed, a step that has the rows may accept all of its valid drafts.
# catches: ds_accept_cap returns 0n always (no draft is ever accepted)
law ds_accept_cap_allows_valid:
  for +a: Nat
  for +x: Nat
  {ds_accept_cap(1n+a, Nat.add(1n+a, x)) == a : Nat}

def ds_accept_cap_allows_valid(a, x):
  %Equal.sym(Nat, Nat.sub(a, 0n), a, L.nat_sub_zero_r(a)) : {Nat.min(_, Nat.sub(Nat.add(a, x), 0n)) == a : Nat}
  %Equal.sym(Nat, Nat.sub(Nat.add(a, x), 0n), Nat.add(a, x), L.nat_sub_zero_r(Nat.add(a, x))) : {Nat.min(a, _) == a : Nat}
  dl_min_add(a, x)

# promise: with at least as many rows computed as the step has, a step may accept all of its drafts.
# catches: ds_accept_cap returns 0n when more rows are reported than the step has (Bool.pick(Nat, Nat.is_gt(valid, t), 0n, ...)): the "every row" count of a gated request's first step lets no draft through
law ds_accept_cap_allows_step:
  for +a: Nat
  for +x: Nat
  {ds_accept_cap(Nat.add(1n+a, x), 1n+a) == a : Nat}

def ds_accept_cap_allows_step(a, x):
  %Equal.sym(Nat, Nat.sub(Nat.add(a, x), 0n), Nat.add(a, x), L.nat_sub_zero_r(Nat.add(a, x))) : {Nat.min(_, Nat.sub(a, 0n)) == a : Nat}
  %Equal.sym(Nat, Nat.sub(a, 0n), a, L.nat_sub_zero_r(a)) : {Nat.min(Nat.add(a, x), _) == a : Nat}
  %L.nat_min_comm(a, Nat.add(a, x)) : {_ == a : Nat}
  dl_min_add(a, x)

# ============================================================================
# 4. The verify area: which steps the plan holds buffers for
# ============================================================================

# The attention buffers of a step's verify rows grow with its rows times the KV chunks it reads
# (rows x context positions per layer). The plan holds them for `area` rows x chunks, the area of
# a step of `full_rows` rows over the whole context of `max_chunks` chunks.
def ds_verify_area(full_rows: Nat, max_chunks: Nat) -> Nat:
  Nat.mul(max_chunks, full_rows)

# Does a step of `t` rows over `nch` chunks stay inside the area? The Rust shell calls this where
# it lists the step recipes of a load, where a request chooses a step's width, and before a step
# is compiled on first use. (Written with a division, so no product is built from a request.)
def ds_step_in_area(+t: Nat, nch: Nat, area: Nat) -> Bool:
  Nat.is_le(nch, Nat.div(area, t))

# The largest chunk count a step of `t` rows runs at, of a context of `max_chunks` chunks (0:
# none). The plan sizes the step's buffers at this chunk count.
def ds_area_chunks(+t: Nat, area: Nat, max_chunks: Nat) -> Nat:
  Nat.min(max_chunks, Nat.div(area, t))

# Bytes of the scratch region the prefill tile recipes and the speculative steps share: `prefill`
# = what the widest tile recipe lays out in it, `verify` = the step buffers placed in it (the
# verify rows' attention scores and probabilities). The two never run at the same time and keep
# nothing in it between launches, so the region holds the larger need, not the sum.
def ds_shared_scratch(prefill: Nat, verify: Nat) -> Nat:
  Nat.max(prefill, verify)

# promise: the shared scratch region holds what the prefill tile recipes lay out in it.
# harm: a tile recipe's scratch tensors past the region are written over the next buffer of the arena.
# catches: ds_shared_scratch returns the step buffers' bytes alone (a load whose steps need less than its prefill)
law ds_shared_scratch_holds_prefill:
  for +p: Nat
  for +v: Nat
  {Nat.is_le(p, ds_shared_scratch(p, v)) == True{} : Bool}

def ds_shared_scratch_holds_prefill(p, v):
  L.nat_max_ge_l(p, v)

# promise: the shared scratch region holds the step buffers placed in it.
# harm: a verify row's scores past the region are written over the next buffer of the arena.
# catches: ds_shared_scratch returns the prefill scratch alone (wide steps at a long context need more than a tile)
law ds_shared_scratch_holds_verify:
  for +p: Nat
  for +v: Nat
  {Nat.is_le(v, ds_shared_scratch(p, v)) == True{} : Bool}

def ds_shared_scratch_holds_verify(p, v):
  L.nat_max_ge_r(p, v)

# promise: the shared scratch region is no larger than the larger of its two needs.
# harm: a region sized for both at once gives back the memory the sharing saves, and a context that fits is refused.
# catches: sum replaced max (Nat.add(prefill, verify)): the region sized as if the prefill and the steps ran at the same time
law ds_shared_scratch_no_larger:
  for +p: Nat
  for +v: Nat
  {Nat.is_le(ds_shared_scratch(p, v), Nat.max(p, v)) == True{} : Bool}

def ds_shared_scratch_no_larger(p, v):
  L.nat_le_refl(Nat.max(p, v))

# Layout of the step buffers inside the shared region, in the scheme of the engine's arenas: a
# buffer starts at the previous buffer's end rounded up to the activation arena's allocation unit
# (`ln_arena_unit`, the unit the region itself is allocated with), and takes at least one unit.
# `ds_shared_at`: where the buffer after one that ended at `prev_end` starts (0 for the first).
# `ds_shared_end`: where a buffer of `bytes` at `at` ends. The Rust shell folds the two over the
# shared buffers once (`SpecRuntime::shared_layout`): the plan's need and every buffer's address
# come from that one fold; the need is the last end, rounded up.
def ds_shared_at(prev_end: Nat) -> Nat:
  T.align_up(prev_end, LN.ln_arena_unit())

def ds_shared_end(at: Nat, bytes: Nat) -> Nat:
  Nat.add(at, Nat.max(bytes, LN.ln_arena_unit()))

# May the shared buffers (`need` bytes, the fold above) be laid out in a region of `region` bytes?
def ds_shared_fits(need: Nat, region: Nat) -> Bool:
  Nat.is_le(need, region)

# promise: every shared buffer starts on a multiple of the allocation unit.
# harm: the kernels' vector loads and the arenas' bookkeeping assume unit-aligned buffer addresses.
# catches: ds_shared_at returns the previous end unchanged (a buffer starts wherever the last one stopped)
law ds_shared_at_aligned:
  for +e: Nat
  {Nat.mod(ds_shared_at(e), LN.ln_arena_unit()) == 0n : Nat}

def ds_shared_at_aligned(e):
  T.align_up_is_multiple(e, 255n)

# promise: a shared buffer never starts before the end of the one laid out before it.
# harm: two verify buffers of one step would overlap, and a layer's scores would be read as another's.
# catches: ds_shared_at rounds the previous end DOWN to the unit (the next buffer starts inside the last one)
law ds_shared_at_clears_previous:
  for +e: Nat
  {Nat.is_le(e, ds_shared_at(e)) == True{} : Bool}

def ds_shared_at_clears_previous(e):
  T.align_up_never_shrinks(e, 256n)

# promise: a shared buffer starts less than one allocation unit past the end of the one before it.
# harm: a wider gap between the buffers grows the region for nothing, and the plan with it.
# catches: one more unit added after the rounding (Nat.add(T.align_up(prev_end, LN.ln_arena_unit()), LN.ln_arena_unit()))
law ds_shared_at_within_unit:
  for +e: Nat
  {Nat.is_lt(ds_shared_at(e), Nat.add(e, LN.ln_arena_unit())) == True{} : Bool}

def ds_shared_at_within_unit(e):
  T.align_up_tight(e, 255n)

# promise: the end recorded for a shared buffer lies at or past its last byte.
# harm: the next buffer, and the region's planned need, would stop short of a buffer's bytes.
# catches: ds_shared_end adds one allocation unit whatever the buffer's size (Nat.add(at, 256n))
law ds_shared_end_holds_buffer:
  for +at: Nat
  for +b: Nat
  {Nat.is_le(Nat.add(at, b), ds_shared_end(at, b)) == True{} : Bool}

def ds_shared_end_holds_buffer(at, b):
  L.nat_add_le_mono(at, at, b, Nat.max(b, 256n), L.nat_le_refl(at), L.nat_max_ge_l(b, 256n))

# promise: a shared buffer ends after its own start, also when it has no bytes.
# harm: a buffer of no bytes would get the address of the next one, and a launch refuses two tensors at one address.
# catches: the minimum of one unit dropped (ds_shared_end returns Nat.add(at, bytes))
law ds_shared_end_past_start:
  for +at: Nat
  for +b: Nat
  {Nat.is_lt(at, ds_shared_end(at, b)) == True{} : Bool}

def ds_shared_end_past_start(at, b):
  match b:
    case 0n:
      G.g_nat_lt_add_succ(at, 255n)
    case 1n+bp:
      G.g_nat_lt_add_succ(at, Nat.max(bp, 255n))

# promise: the end recorded for a shared buffer lies at most one allocation unit past its last byte.
# harm: a longer span per buffer grows the region for nothing, and the plan with it.
# catches: one more unit added to every buffer (Nat.add(at, Nat.add(Nat.max(bytes, LN.ln_arena_unit()), LN.ln_arena_unit())))
law ds_shared_end_within_unit:
  for +at: Nat
  for +b: Nat
  {Nat.is_le(ds_shared_end(at, b), Nat.add(at, Nat.add(b, LN.ln_arena_unit()))) == True{} : Bool}

def ds_shared_end_within_unit(at, b):
  L.nat_add_le_mono(at, at, Nat.max(b, 256n), Nat.add(b, 256n), L.nat_le_refl(at), G.g_nat_max_le(b, 256n, Nat.add(b, 256n), L.nat_add_le_r(b, 256n), L.nat_add_le_l(b, 256n)))

# promise: the region the plan sizes for a need always takes that need.
# catches: ds_shared_fits returns False{} for every need (a load with shared buffers never allocates)
law ds_shared_fits_planned_region:
  for +p: Nat
  for +v: Nat
  {ds_shared_fits(v, ds_shared_scratch(p, v)) == True{} : Bool}

def ds_shared_fits_planned_region(p, v):
  L.nat_max_ge_r(p, v)

# May a load keep step buffers in the prefill scratch region? `streams` = the streams the load
# serves from that region; `transient` = its steps are of a form whose shared buffers hold nothing
# a later launch reads (today: the chain steps of a block drafter, whose verify rows write their
# scores and probabilities before they read them). The Rust shell asks before it moves a buffer
# into the region.
def ds_share_allowed(streams: Nat, transient: Bool) -> Bool:
  Bool.and(transient, Nat.is_le(streams, 1n))

# promise: a region shared by the prefill and the steps serves one stream only.
# harm: with two streams a prefill tile of one runs while a step of the other is in flight, and writes its scratch over that step's verify scores.
# catches: the stream count ignored (ds_share_allowed returns transient)
law ds_share_refused_with_streams:
  for +x: Nat
  for t: Bool
  {ds_share_allowed(2n+x, t) == False{} : Bool}

def ds_share_refused_with_streams(x, t):
  T.tn_bool_and_false_r(t)

# promise: buffers that a later launch may read never share the region.
# harm: a prefill tile that runs between two steps writes over a value the second step reads.
# catches: the step form ignored (ds_share_allowed returns Nat.is_le(streams, 1n))
law ds_share_refused_not_transient:
  for s: Nat
  {ds_share_allowed(s, False{}) == False{} : Bool}

def ds_share_refused_not_transient(s):
  {==}

# promise: a load that serves one stream with transient step buffers may share the region.
# catches: ds_share_allowed returns False{} for every load (the option can never be used)
law ds_share_single_stream_allowed:
  for +s: Nat
  {ds_share_allowed(Nat.min(s, 1n), True{}) == True{} : Bool}

def ds_share_single_stream_allowed(s):
  match s:
    case 0n: {==}
    case 1n+p:
      match p:
        case 0n: {==}
        case 1n+_: {==}

# promise: shared buffers that need more than the region has are refused.
# harm: the last buffers would be laid out past the region, over the next allocation of the arena.
# catches: ds_shared_fits returns True{} for every need (the region's size ignored)
law ds_shared_fits_refuses_over:
  for +r: Nat
  for +x: Nat
  {ds_shared_fits(Nat.add(r, 1n+x), r) == False{} : Bool}

def ds_shared_fits_refuses_over(r, x):
  Equal.sym(Bool, False{}, Nat.is_le(Nat.add(r, 1n+x), r), T.tn_le_add_succ_false(r, x))

# promise: a step inside the verify area never has more rows x chunks than the area.
# harm: the plan holds the verify rows' attention buffers for the area; a step past it writes past them.
# catches: the chunk count compared with the area itself instead of the area divided by the rows (Nat.is_le(nch, area))
law ds_step_in_area_bound:
  for +tp: Nat
  for +nch: Nat
  for +area: Nat
  for ok: {ds_step_in_area(1n+tp, nch, area) == True{} : Bool}
  {Nat.is_le(Nat.mul(nch, 1n+tp), area) == True{} : Bool}

def ds_step_in_area_bound(tp, nch, area, ok):
  L.nat_le_trans(Nat.mul(nch, 1n+tp), Nat.mul(Nat.div(area, 1n+tp), 1n+tp), area, L.nat_mul_le_mono_r(nch, Nat.div(area, 1n+tp), 1n+tp, ok), L.nat_align_down_le(area, tp))

# promise: the step of the full-rows width runs over the whole context.
# catches: ds_step_in_area returns False{} for every step (no speculative step is ever launched)
law ds_step_in_area_full_rows:
  for +rp: Nat
  for +m: Nat
  {ds_step_in_area(1n+rp, m, ds_verify_area(1n+rp, m)) == True{} : Bool}

def ds_step_in_area_full_rows(rp, m):
  %Equal.sym(Nat, Nat.div(Nat.mul(m, 1n+rp), 1n+rp), m, L.nat_div_mul(m, rp)) : {Nat.is_le(m, _) == True{} : Bool}
  L.nat_le_refl(m)

# promise: the verify area never exceeds the rows x chunks of the full-rows step over the whole context.
# harm: the plan holds the verify rows' attention buffers for the area; a larger one plans memory the row limit was set to save.
# catches: the area doubled (Nat.mul(max_chunks, Nat.add(full_rows, full_rows))): the row limit lets twice the rows through
law ds_verify_area_within:
  for +r: Nat
  for +m: Nat
  {Nat.is_le(ds_verify_area(r, m), Nat.mul(m, r)) == True{} : Bool}

def ds_verify_area_within(r, m):
  L.nat_le_refl(Nat.mul(m, r))

# promise: a step that runs over some chunk count runs over every smaller one.
# harm: a width's buffers are sized at its largest chunk count; a gap below it would leave a cursor with no step of that width although its buffers exist, and a recipe list with holes.
# catches: ds_step_in_area compares the chunk count for equality with the quotient (only the last chunk count runs)
law ds_step_in_area_prefix:
  for +tp: Nat
  for +nch: Nat
  for +x: Nat
  for +area: Nat
  for ok: {ds_step_in_area(1n+tp, Nat.add(nch, x), area) == True{} : Bool}
  {ds_step_in_area(1n+tp, nch, area) == True{} : Bool}

def ds_step_in_area_prefix(tp, nch, x, area, ok):
  L.nat_le_trans(nch, Nat.add(nch, x), Nat.div(area, 1n+tp), L.nat_add_le_r(nch, x), ok)

# promise: the chunk count a width is sized at is one of the context's.
# harm: a step graph over more chunks than the context has names K / V cache chunks that do not exist.
# catches: ds_area_chunks returns the quotient alone (a narrow step sized past the context's chunks)
law ds_area_chunks_in_context:
  for +t: Nat
  for +area: Nat
  for +max_chunks: Nat
  {Nat.is_le(ds_area_chunks(t, area, max_chunks), max_chunks) == True{} : Bool}

def ds_area_chunks_in_context(t, area, max_chunks):
  L.nat_min_le_l(max_chunks, Nat.div(area, t))

# promise: the chunk count a width is sized at is one the width runs at.
# harm: buffers sized from a step outside the area are larger than the plan's fit check assumed.
# catches: ds_area_chunks returns max_chunks for every width (the widest step sized at the full context)
law ds_area_chunks_in_area:
  for +tp: Nat
  for +area: Nat
  for +max_chunks: Nat
  {ds_step_in_area(1n+tp, ds_area_chunks(1n+tp, area, max_chunks), area) == True{} : Bool}

def ds_area_chunks_in_area(tp, area, max_chunks):
  L.nat_min_le_r(max_chunks, Nat.div(area, 1n+tp))

# promise: every chunk count of the context that a width runs at is at most the chunk count the width is sized at.
# harm: a step admitted over more chunks than its width was sized at binds buffers planned for a smaller step.
# catches: ds_area_chunks returns Nat.min(1n, Nat.min(max_chunks, Nat.div(area, t))) (every width sized at one chunk although it runs over many)
law ds_area_chunks_covers_admitted:
  for +tp: Nat
  for +nch: Nat
  for +area: Nat
  for +max_chunks: Nat
  for inctx: {Nat.is_le(nch, max_chunks) == True{} : Bool}
  for ok: {ds_step_in_area(1n+tp, nch, area) == True{} : Bool}
  {Nat.is_le(nch, ds_area_chunks(1n+tp, area, max_chunks)) == True{} : Bool}

def ds_area_chunks_covers_admitted(tp, nch, area, max_chunks, inctx, ok):
  G.g_nat_le_min(max_chunks, Nat.div(area, 1n+tp), nch, inctx, ok)
