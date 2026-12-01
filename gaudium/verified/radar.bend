import Base
import nat_lemmas.bend as L
import lemmas.bend as G
import nic_core.bend as N

# Context radar (`--context-radar`): how the context is cut into chunks, where a chunk's key rows
# lie in a layer's cache, and which summaries survive from one request to the next.
#
# A NIC core keeps one summary per chunk of `tokens` context positions: the sum of the positions'
# keys, per kv head. A layer's key cache is laid out in cache chunks of `kv_chunk` positions (one
# batch per kv head in each), so a radar chunk must lie inside one cache chunk to be one run of
# rows per head. The decisions are:
#   - which chunk size is taken (`rd_chunk_ok`): it divides the cache chunk, one summary holds its
#     positions, and the context needs no more summaries than the core keeps;
#   - how many chunks cover a run of positions and how many are whole inside it
#     (`rd_chunks_for`, `rd_ready`);
#   - the cache chunk of a radar chunk and its first row there (`rd_per`, `rd_kv_chunk`,
#     `rd_row0`);
#   - how many summaries of the last request are still good for the next (`rd_keep`): those of
#     chunks whose every position holds the same token as before and lies before the first image.
# The byte ranges themselves are `kv_cache.bend`'s (`kv_batch_off`, `kv_range_inside`) and
# `nic_core.bend`'s (`nc_piece_len`, `nc_row_off`).

# ============================================================================
# 1. Rules
# ============================================================================

# Chunks of `tokens` positions that cover `n` positions.
def rd_chunks_for(+n: Nat, +tokens: Nat) -> Nat:
  match tokens:
    case 0n:
      0n
    case 1n+tp:
      Nat.div(Nat.add(n, tp), 1n+tp)

# Whole chunks of `tokens` positions inside the first `valid` positions.
def rd_ready(+valid: Nat, +tokens: Nat) -> Nat:
  Nat.div(valid, tokens)

# A chunk size the radar takes for a context of `max_ctx` positions: not empty, no more
# positions than one summary sums (`max_pos`), a divisor of the cache chunk, and no more chunks
# than the core keeps summaries (`cap`).
def rd_chunk_ok(+tokens: Nat, +max_ctx: Nat, +cap: Nat, +kv_chunk: Nat, +max_pos: Nat) -> Bool:
  Bool.and(Nat.is_gt(tokens, 0n), Bool.and(Nat.is_le(tokens, max_pos), Bool.and(Nat.is_eq(Nat.mod(kv_chunk, tokens), 0n), Nat.is_le(rd_chunks_for(max_ctx, tokens), cap))))

# Chunks the core may summarise, of `ready` chunks that are whole: no more than the summary
# buffer holds (`cap`).
def rd_cap(+ready: Nat, +cap: Nat) -> Nat:
  Nat.min(ready, cap)

# Radar chunks in one cache chunk of `kv_chunk` positions.
def rd_per(+kv_chunk: Nat, +tokens: Nat) -> Nat:
  Nat.div(kv_chunk, tokens)

# The cache chunk that holds radar chunk `c` (`per` radar chunks in each).
def rd_kv_chunk(+c: Nat, +per: Nat) -> Nat:
  Nat.div(c, per)

# First row of radar chunk `c` inside its cache chunk.
def rd_row0(+c: Nat, +per: Nat, +tokens: Nat) -> Nat:
  Nat.mul(Nat.mod(c, per), tokens)

# Summaries kept for the next request: the chunks that lie whole inside the common token prefix
# `lcp` of the two contexts and before the first image position of either (`first_image`), and
# were summarised (`done`).
def rd_keep(+lcp: Nat, +first_image: Nat, +done: Nat, +tokens: Nat) -> Nat:
  Nat.min(done, Nat.div(Nat.min(lcp, first_image), tokens))

# ============================================================================
# 2. Helper lemmas (erased before Rust codegen)
# ============================================================================

def rd_rows_within.dec(+c: Nat, +k: Nat, +tp: Nat, +p: Nat, e: {p == Nat.div(k, 1n+tp) : Nat}) -> {Bool.and(Nat.is_gt(p, 0n), Nat.is_lt(k, Nat.add(Nat.mul(Nat.mod(c, p), 1n+tp), 1n+tp))) == False{} : Bool}:
  match p:
    case 0n:
      {==}
    case 1n+pp:
      +j = Nat.mod(c, 1n+pp)
      +le1 = G.g_nat_lt_succ_le(j, 1n+pp, L.nat_mod_lt(c, pp))
      +le2 = L.nat_mul_le_mono_r(1n+j, 1n+pp, 1n+tp, le1)
      +le3 = L.nat_le_trans(Nat.mul(1n+j, 1n+tp), Nat.mul(1n+pp, 1n+tp), k, le2, N.nc_per_le(k, tp, 1n+pp, e))
      %N.nc_end_eq(j, 1n+tp) : {Nat.is_lt(k, _) == False{} : Bool}
      L.nat_le_lt_false(k, Nat.mul(1n+j, 1n+tp), le3)

# A size that divides `k`: `(k / t) * t` is `k`.
def rd_div_exact(+k: Nat, +tp: Nat, b: Bool, e: {b == Nat.is_eq(Nat.mod(k, 1n+tp), 0n) : Bool}) -> {Bool.and(b, Bool.not(Nat.is_eq(Nat.mul(Nat.div(k, 1n+tp), 1n+tp), k))) == False{} : Bool}:
  match b:
    case False{}:
      {==}
    case True{}:
      +hm = G.g_nat_eq_of_is_eq(Nat.mod(k, 1n+tp), 0n, Equal.sym(Bool, True{}, Nat.is_eq(Nat.mod(k, 1n+tp), 0n), e))
      %L.nat_div_mod_r(k, tp) : {Bool.and(True{}, Bool.not(Nat.is_eq(Nat.mul(Nat.div(k, 1n+tp), 1n+tp), _))) == False{} : Bool}
      %Equal.sym(Nat, Nat.mod(k, 1n+tp), 0n, hm) : {Bool.and(True{}, Bool.not(Nat.is_eq(Nat.mul(Nat.div(k, 1n+tp), 1n+tp), Nat.add(Nat.mul(Nat.div(k, 1n+tp), 1n+tp), _)))) == False{} : Bool}
      %Equal.sym(Nat, Nat.add(Nat.mul(Nat.div(k, 1n+tp), 1n+tp), 0n), Nat.mul(Nat.div(k, 1n+tp), 1n+tp), L.nat_add_zero_r(Nat.mul(Nat.div(k, 1n+tp), 1n+tp))) : {Bool.and(True{}, Bool.not(Nat.is_eq(Nat.mul(Nat.div(k, 1n+tp), 1n+tp), _))) == False{} : Bool}
      %Equal.sym(Bool, Nat.is_eq(Nat.mul(Nat.div(k, 1n+tp), 1n+tp), Nat.mul(Nat.div(k, 1n+tp), 1n+tp)), True{}, G.g_nat_eq_refl(Nat.mul(Nat.div(k, 1n+tp), 1n+tp))) : {Bool.and(True{}, Bool.not(_)) == False{} : Bool}
      {==}

# `keep * tokens <= m` for `keep = min(done, m / tokens)`.
def rd_keep_le(+d: Nat, +m: Nat, +tp: Nat) -> {Nat.is_le(Nat.mul(Nat.min(d, Nat.div(m, 1n+tp)), 1n+tp), m) == True{} : Bool}:
  L.nat_le_trans(Nat.mul(Nat.min(d, Nat.div(m, 1n+tp)), 1n+tp), Nat.mul(Nat.div(m, 1n+tp), 1n+tp), m, L.nat_mul_le_mono_r(Nat.min(d, Nat.div(m, 1n+tp)), Nat.div(m, 1n+tp), 1n+tp, L.nat_min_le_r(d, Nat.div(m, 1n+tp))), L.nat_align_down_le(m, tp))

# ============================================================================
# 3. Laws
# ============================================================================

# promise: the chunks counted for a run of positions cover every position of it.
# harm: the last positions of the context would have no summary slot and their chunk number would lie past the summary buffer.
# catches: the count rounded down (Nat.div(n, tokens))
law rd_chunks_cover:
  for +n: Nat
  for +tp: Nat
  {Nat.is_le(n, Nat.mul(rd_chunks_for(n, 1n+tp), 1n+tp)) == True{} : Bool}

def rd_chunks_cover(n, tp):
  G.g_nat_ceil_div_covers(n, tp)

# promise: the chunks counted for a run of positions are no more than cover it: the count times the chunk size stays below the run plus one chunk.
# harm: the summary buffer would be planned larger than the context needs, or a chunk size that fits would be refused.
# catches: the count padded by the remainder (Nat.add(Nat.div(Nat.add(n, tp), 1n+tp), Nat.mod(n, 1n+tp)))
law rd_chunks_no_more_than_cover:
  for +n: Nat
  for +tp: Nat
  {Nat.is_le(Nat.mul(rd_chunks_for(n, 1n+tp), 1n+tp), Nat.add(n, tp)) == True{} : Bool}

def rd_chunks_no_more_than_cover(n, tp):
  L.nat_align_down_le(Nat.add(n, tp), tp)

# promise: a run that is a whole number of chunks is counted as exactly that many.
# catches: one chunk too many for a full last chunk (Nat.add(Nat.div(n, tokens), 1n))
law rd_chunks_exact_on_multiples:
  for +k: Nat
  for +tp: Nat
  {rd_chunks_for(Nat.mul(k, 1n+tp), 1n+tp) == k : Nat}

def rd_chunks_exact_on_multiples(k, tp):
  L.nat_div_split(k, tp, tp, L.nat_lt_succ_self(tp))

# promise: every chunk counted as ready lies whole inside the valid positions.
# harm: a core would sum key rows the model has not written yet, or rows a rejected draft left behind.
# catches: the count rounded up (rd_chunks_for(valid, tokens))
law rd_ready_within:
  for +v: Nat
  for +tp: Nat
  {Nat.is_le(Nat.mul(rd_ready(v, 1n+tp), 1n+tp), v) == True{} : Bool}

def rd_ready_within(v, tp):
  L.nat_align_down_le(v, tp)

# promise: no whole chunk inside the valid positions is left out of the ready count.
# catches: the count one short (Nat.sub(Nat.div(valid, tokens), 1n))
law rd_ready_complete:
  for +v: Nat
  for +tp: Nat
  {Nat.is_lt(v, Nat.mul(1n+rd_ready(v, 1n+tp), 1n+tp)) == True{} : Bool}

def rd_ready_complete(v, tp):
  L.nat_lt_subst_l(Nat.add(Nat.mul(Nat.div(v, 1n+tp), 1n+tp), Nat.mod(v, 1n+tp)), v, Nat.mul(1n+Nat.div(v, 1n+tp), 1n+tp), L.nat_div_mod_r(v, tp), L.nat_split_lt(Nat.div(v, 1n+tp), Nat.mod(v, 1n+tp), 1n+Nat.div(v, 1n+tp), tp, L.nat_lt_succ_self(Nat.div(v, 1n+tp)), L.nat_mod_lt(v, tp)))

# promise: an accepted chunk size never asks one summary to sum more positions than it holds.
# harm: the core's sums would overflow, or it would refuse every chunk.
# catches: the position limit dropped from rd_chunk_ok
law rd_chunk_ok_within_summary:
  for +t: Nat
  for +m: Nat
  for +c: Nat
  for +k: Nat
  for +p: Nat
  {Bool.and(rd_chunk_ok(t, m, c, k, p), Nat.is_lt(p, t)) == False{} : Bool}

def rd_chunk_ok_within_summary(t, m, c, k, p):
  N.nc_and_l(Nat.is_gt(t, 0n), Bool.and(Nat.is_le(t, p), Bool.and(Nat.is_eq(Nat.mod(k, t), 0n), Nat.is_le(rd_chunks_for(m, t), c))), Nat.is_lt(p, t), N.nc_and_r(Nat.is_le(t, p), Bool.and(Nat.is_eq(Nat.mod(k, t), 0n), Nat.is_le(rd_chunks_for(m, t), c)), Nat.is_lt(p, t), N.nc_le_lt_excl(t, p)))

# promise: with an accepted chunk size the whole context needs no more summaries than the core keeps.
# harm: chunks past the capacity would have nowhere to go; the end of a long context would never light up.
# catches: the capacity check dropped from rd_chunk_ok
law rd_chunk_ok_within_capacity:
  for +t: Nat
  for +m: Nat
  for +c: Nat
  for +k: Nat
  for +p: Nat
  {Bool.and(rd_chunk_ok(t, m, c, k, p), Nat.is_lt(c, rd_chunks_for(m, t))) == False{} : Bool}

def rd_chunk_ok_within_capacity(t, m, c, k, p):
  N.nc_and_l(Nat.is_gt(t, 0n), Bool.and(Nat.is_le(t, p), Bool.and(Nat.is_eq(Nat.mod(k, t), 0n), Nat.is_le(rd_chunks_for(m, t), c))), Nat.is_lt(c, rd_chunks_for(m, t)), N.nc_and_l(Nat.is_le(t, p), Bool.and(Nat.is_eq(Nat.mod(k, t), 0n), Nat.is_le(rd_chunks_for(m, t), c)), Nat.is_lt(c, rd_chunks_for(m, t)), N.nc_and_l(Nat.is_eq(Nat.mod(k, t), 0n), Nat.is_le(rd_chunks_for(m, t), c), Nat.is_lt(c, rd_chunks_for(m, t)), N.nc_le_lt_excl(rd_chunks_for(m, t), c))))

# promise: a chunk size that is not empty is never accepted as empty, and an empty one never is.
# catches: the non-empty check dropped (a size of 0 divides nothing and sums nothing)
law rd_chunk_ok_not_empty:
  for +m: Nat
  for +c: Nat
  for +k: Nat
  for +p: Nat
  {rd_chunk_ok(0n, m, c, k, p) == False{} : Bool}

def rd_chunk_ok_not_empty(m, c, k, p):
  {==}

# promise: a chunk size that divides the cache chunk, fits a summary and needs no more summaries than there are is accepted.
# catches: rd_chunk_ok refuses every size (constant False{})
law rd_chunk_ok_some:
  for +tp: Nat
  for +m: Nat
  for +j: Nat
  for +x: Nat
  for +y: Nat
  {rd_chunk_ok(1n+tp, m, Nat.add(rd_chunks_for(m, 1n+tp), x), Nat.mul(j, 1n+tp), Nat.add(1n+tp, y)) == True{} : Bool}

def rd_chunk_ok_some(tp, m, j, x, y):
  %Equal.sym(Nat, Nat.mod(Nat.mul(j, 1n+tp), 1n+tp), 0n, L.nat_mod_mul(j, tp)) : {Bool.and(Nat.is_le(1n+tp, Nat.add(1n+tp, y)), Bool.and(Nat.is_eq(_, 0n), Nat.is_le(Nat.div(Nat.add(m, tp), 1n+tp), Nat.add(Nat.div(Nat.add(m, tp), 1n+tp), x)))) == True{} : Bool}
  G.g_bool_and_tt(Nat.is_le(1n+tp, Nat.add(1n+tp, y)), Nat.is_le(Nat.div(Nat.add(m, tp), 1n+tp), Nat.add(Nat.div(Nat.add(m, tp), 1n+tp), x)), L.nat_add_le_r(1n+tp, y), L.nat_add_le_r(Nat.div(Nat.add(m, tp), 1n+tp), x))

# promise: an accepted chunk size divides the cache chunk exactly: its chunks in one cache chunk, times the size, are the cache chunk.
# harm: radar chunks would be laid across cache chunks, and a chunk's run of rows would be read from another kv head's batch.
# catches: the divisibility condition dropped from rd_chunk_ok
law rd_chunk_ok_whole_chunks:
  for +tp: Nat
  for +m: Nat
  for +c: Nat
  for +k: Nat
  for +p: Nat
  {Bool.and(rd_chunk_ok(1n+tp, m, c, k, p), Bool.not(Nat.is_eq(Nat.mul(rd_per(k, 1n+tp), 1n+tp), k))) == False{} : Bool}

def rd_chunk_ok_whole_chunks(tp, m, c, k, p):
  N.nc_and_l(Nat.is_gt(1n+tp, 0n), Bool.and(Nat.is_le(1n+tp, p), Bool.and(Nat.is_eq(Nat.mod(k, 1n+tp), 0n), Nat.is_le(rd_chunks_for(m, 1n+tp), c))), Bool.not(Nat.is_eq(Nat.mul(Nat.div(k, 1n+tp), 1n+tp), k)), N.nc_and_l(Nat.is_le(1n+tp, p), Bool.and(Nat.is_eq(Nat.mod(k, 1n+tp), 0n), Nat.is_le(rd_chunks_for(m, 1n+tp), c)), Bool.not(Nat.is_eq(Nat.mul(Nat.div(k, 1n+tp), 1n+tp), k)), N.nc_and_r(Nat.is_eq(Nat.mod(k, 1n+tp), 0n), Nat.is_le(rd_chunks_for(m, 1n+tp), c), Bool.not(Nat.is_eq(Nat.mul(Nat.div(k, 1n+tp), 1n+tp), k)), rd_div_exact(k, tp, Nat.is_eq(Nat.mod(k, 1n+tp), 0n), {==}))))

# promise: the chunks handed to the core for summing are no more than the summary buffer holds, and no more than are ready.
# harm: a summary would be written past the summary buffer, or made of positions that are not written yet.
# catches: the capacity left out (the ready count alone)
law rd_cap_within:
  for +r: Nat
  for +c: Nat
  {Bool.and(Nat.is_le(rd_cap(r, c), c), Nat.is_le(rd_cap(r, c), r)) == True{} : Bool}

def rd_cap_within(r, c):
  G.g_bool_and_tt(Nat.is_le(Nat.min(r, c), c), Nat.is_le(Nat.min(r, c), r), L.nat_min_le_r(r, c), L.nat_min_le_l(r, c))

# promise: the rows of a radar chunk lie inside the cache chunk that holds it.
# harm: a chunk's run of rows would continue into the next kv head's batch, and its summary would mix two heads.
# catches: the first row is the chunk number times the size, not reduced to the cache chunk (Nat.mul(c, tokens))
law rd_rows_within:
  for +c: Nat
  for +k: Nat
  for +tp: Nat
  {Bool.and(Nat.is_gt(rd_per(k, 1n+tp), 0n), Nat.is_lt(k, Nat.add(rd_row0(c, rd_per(k, 1n+tp), 1n+tp), 1n+tp))) == False{} : Bool}

def rd_rows_within(c, k, tp):
  rd_rows_within.dec(c, k, tp, Nat.div(k, 1n+tp), {==})

# promise: a radar chunk's cache chunk and first row give back its first position.
# harm: a summary would be made of other positions than the ones the minimap shows it for.
# catches: the cache chunk rounded up (Nat.div(Nat.add(c, Nat.sub(per, 1n)), per))
law rd_chunk_position_exact:
  for +c: Nat
  for +pp: Nat
  for +t: Nat
  {Nat.add(Nat.mul(rd_kv_chunk(c, 1n+pp), Nat.mul(1n+pp, t)), rd_row0(c, 1n+pp, t)) == Nat.mul(c, t) : Nat}

def rd_chunk_position_exact(c, pp, t):
  %L.nat_mul_assoc(Nat.div(c, 1n+pp), 1n+pp, t) : {Nat.add(_, Nat.mul(Nat.mod(c, 1n+pp), t)) == Nat.mul(c, t) : Nat}
  %L.nat_mul_add_dist_r(Nat.mul(Nat.div(c, 1n+pp), 1n+pp), Nat.mod(c, 1n+pp), t) : {_ == Nat.mul(c, t) : Nat}
  %Equal.sym(Nat, Nat.add(Nat.mul(Nat.div(c, 1n+pp), 1n+pp), Nat.mod(c, 1n+pp)), c, L.nat_div_mod_r(c, pp)) : {Nat.mul(_, t) == Nat.mul(c, t) : Nat}
  {==}

# promise: no more summaries are kept than were made.
# harm: a chunk never summarised would be scored from whatever its row of the buffer holds.
# catches: the made count dropped (Nat.div(Nat.min(lcp, first_image), tokens) alone)
law rd_keep_within_done:
  for +l: Nat
  for +f: Nat
  for +d: Nat
  for +t: Nat
  {Nat.is_le(rd_keep(l, f, d, t), d) == True{} : Bool}

def rd_keep_within_done(l, f, d, t):
  L.nat_min_le_l(d, Nat.div(Nat.min(l, f), t))

# promise: every kept summary's positions hold the same tokens as when it was made.
# harm: the minimap would light up for text that is no longer in the context.
# catches: the kept count rounded up to the chunk that contains the first changed token
law rd_keep_within_prefix:
  for +l: Nat
  for +f: Nat
  for +d: Nat
  for +tp: Nat
  {Nat.is_le(Nat.mul(rd_keep(l, f, d, 1n+tp), 1n+tp), l) == True{} : Bool}

def rd_keep_within_prefix(l, f, d, tp):
  L.nat_le_trans(Nat.mul(Nat.min(d, Nat.div(Nat.min(l, f), 1n+tp)), 1n+tp), Nat.min(l, f), l, rd_keep_le(d, Nat.min(l, f), tp), L.nat_min_le_l(l, f))

# promise: no kept summary covers an image position.
# harm: two images share their placeholder tokens: a summary of the old image's keys would be shown for the new one.
# catches: the image position ignored (Nat.div(lcp, tokens))
law rd_keep_before_images:
  for +l: Nat
  for +f: Nat
  for +d: Nat
  for +tp: Nat
  {Nat.is_le(Nat.mul(rd_keep(l, f, d, 1n+tp), 1n+tp), f) == True{} : Bool}

def rd_keep_before_images(l, f, d, tp):
  L.nat_le_trans(Nat.mul(Nat.min(d, Nat.div(Nat.min(l, f), 1n+tp)), 1n+tp), Nat.min(l, f), f, rd_keep_le(d, Nat.min(l, f), tp), L.nat_min_le_r(l, f))

# promise: when the whole summarised context is unchanged and no image lies in it (the first image position is at or past its end, or there is none), every summary is kept.
# catches: rd_keep keeps nothing unless the first image lies at or past the common prefix (Bool.pick(Nat, Nat.is_le(lcp, first_image), <the body>, 0n))
law rd_keep_all_when_unchanged:
  for +d: Nat
  for +tp: Nat
  for +x: Nat
  for +y: Nat
  {rd_keep(Nat.add(Nat.mul(d, 1n+tp), x), Nat.add(Nat.mul(d, 1n+tp), y), d, 1n+tp) == d : Nat}

def rd_keep_min_self(+a: Nat) -> {Nat.min(a, a) == a : Nat}:
  match a:
    case 0n:
      {==}
    case 1n+ap:
      %rd_keep_min_self(ap) : {1n+Nat.min(ap, ap) == 1n+_ : Nat}
      {==}

def rd_min_le(+a: Nat, +b: Nat, h: {Nat.is_le(a, b) == True{} : Bool}) -> {Nat.min(a, b) == a : Nat}:
  match a b:
    case 0n 0n:
      {==}
    case 0n 1n+_:
      {==}
    case 1n+ap 0n:
      L.bool_absurd({Nat.min(1n+ap, 0n) == 1n+ap : Nat}, h)
    case 1n+ap 1n+bp:
      %rd_min_le(ap, bp, h) : {1n+Nat.min(ap, bp) == 1n+_ : Nat}
      {==}

def rd_min_add_l(+m: Nat, +x: Nat, +y: Nat) -> {Nat.min(Nat.add(m, x), Nat.add(m, y)) == Nat.add(m, Nat.min(x, y)) : Nat}:
  match m:
    case 0n:
      {==}
    case 1n+mp:
      %rd_min_add_l(mp, x, y) : {1n+Nat.min(Nat.add(mp, x), Nat.add(mp, y)) == 1n+_ : Nat}
      {==}

def rd_min_ge(+a: Nat, +b: Nat, h: {Nat.is_le(b, a) == True{} : Bool}) -> {Nat.min(a, b) == b : Nat}:
  match a b:
    case 0n 0n:
      {==}
    case 1n+_ 0n:
      {==}
    case 0n 1n+bp:
      L.bool_absurd({Nat.min(0n, 1n+bp) == 1n+bp : Nat}, h)
    case 1n+ap 1n+bp:
      %rd_min_ge(ap, bp, h) : {1n+Nat.min(ap, bp) == 1n+_ : Nat}
      {==}

def rd_keep_all_when_unchanged(d, tp, x, y):
  %Equal.sym(Nat, Nat.min(Nat.add(Nat.mul(d, 1n+tp), x), Nat.add(Nat.mul(d, 1n+tp), y)), Nat.add(Nat.mul(d, 1n+tp), Nat.min(x, y)), rd_min_add_l(Nat.mul(d, 1n+tp), x, y)) : {Nat.min(d, Nat.div(_, 1n+tp)) == d : Nat}
  rd_min_le(d, Nat.div(Nat.add(Nat.mul(d, 1n+tp), Nat.min(x, y)), 1n+tp), G.g_div_mul_add_ge(d, tp, Nat.min(x, y)))

# promise: every ready chunk is handed to the core while the summary buffer has room for it.
# harm: the radar would say it is on and summarise nothing (or less than is ready), and the minimap would stay dark.
# catches: rd_cap hands nothing over (constant 0n)
law rd_cap_takes_ready:
  for +r: Nat
  for +x: Nat
  {rd_cap(r, Nat.add(r, x)) == r : Nat}

def rd_cap_takes_ready(r, x):
  rd_min_le(r, Nat.add(r, x), N.nc_le_add(r, x))

# promise: when more chunks are ready than the summary buffer holds, the buffer is filled.
# harm: the summaries past some point would never be made, and the minimap would stay dark there.
# catches: rd_cap hands nothing over (constant 0n)
law rd_cap_fills_capacity:
  for +c: Nat
  for +x: Nat
  {rd_cap(Nat.add(c, x), c) == c : Nat}

def rd_cap_fills_capacity(c, x):
  rd_min_ge(Nat.add(c, x), c, N.nc_le_add(c, x))

