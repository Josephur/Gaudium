import Base
import nat_lemmas.bend as L
import lemmas.bend as G

# Direct copies on the card's idle network DMA engines (`--prefix-park-copy edma`, off by
# default; `synapse/net_edma.rs`).
#
# With the runtime's communication layer switched off, nothing uses the scheduler core of the
# network reduction engines. The engine binds one command stream of that scheduler which the
# communication layer never opens, writes linear-copy commands into a ring of its own, and
# counts the engines' completion signals on two sync objects that belong to no pool of the
# runtime. The decisions that can break memory safety or token identity are here:
#   - whether the transport may be opened at all (`ne_may_open`, `ne_outside_pool`,
#     `ne_stream_free`, `ne_geometry_ok`, `ne_signals_ok`);
#   - whether a range may be copied this way (`ne_range_ok`) and how it is cut into commands
#     (`ne_piece`);
#   - where a command lies in the ring, also after the ring wraps (`ne_cmd_slot`,
#     `ne_cmd_off`), and how many commands one submission holds (`ne_batch_cmds`: the signal
#     count stays inside the sync object's counter and the ring is never lapped);
#   - when a submission is complete (`ne_count_done`, `ne_count_over`), which sync object the
#     next one counts on (`ne_next_gen`), and how long a wait may last (`ne_wait_limit_ms`);
#   - the life of the transport (`ne_step`): after a wait that timed out or a count that went
#     wrong nothing is ever submitted again, and while a command may still be running the
#     memory it reads and writes is never freed (`ne_may_free`).
# The command bytes, the library calls and the polling are in Rust with tests.

# ============================================================================
# 1. Helper lemmas (erased before Rust codegen)
# ============================================================================

# `((y && b) && c) && !y` is false.
def ne_and_first_not(y: Bool, b: Bool, c: Bool) -> {Bool.and(Bool.and(Bool.and(y, b), c), Bool.not(y)) == False{} : Bool}:
  match y:
    case True{}:
      G.g_bool_and_false_r(Bool.and(b, c))
    case False{}:
      {==}

# `((o && w) && rest) && !w` is false.
def ne_and_mid_not(o: Bool, w: Bool, rest: Bool) -> {Bool.and(Bool.and(Bool.and(o, w), rest), Bool.not(w)) == False{} : Bool}:
  match o w:
    case True{} True{}:
      G.g_bool_and_false_r(rest)
    case True{} False{}:
      {==}
    case False{} True{}:
      {==}
    case False{} False{}:
      {==}

# `(p && ((s && d) && r)) && !s` is false.
def ne_and_src_not(p: Bool, s: Bool, d: Bool, r: Bool) -> {Bool.and(Bool.and(p, Bool.and(Bool.and(s, d), r)), Bool.not(s)) == False{} : Bool}:
  match p s:
    case True{} True{}:
      G.g_bool_and_false_r(Bool.and(d, r))
    case True{} False{}:
      {==}
    case False{} True{}:
      {==}
    case False{} False{}:
      {==}

# `(p && ((s && d) && r)) && !d` is false.
def ne_and_dst_not(p: Bool, s: Bool, d: Bool, r: Bool) -> {Bool.and(Bool.and(p, Bool.and(Bool.and(s, d), r)), Bool.not(d)) == False{} : Bool}:
  match p s d:
    case True{} True{} True{}:
      G.g_bool_and_false_r(r)
    case True{} True{} False{}:
      {==}
    case True{} False{} True{}:
      {==}
    case True{} False{} False{}:
      {==}
    case False{} True{} True{}:
      {==}
    case False{} True{} False{}:
      {==}
    case False{} False{} True{}:
      {==}
    case False{} False{} False{}:
      {==}

# `(p && (sd && (m && t))) && !t` is false.
def ne_and_last_not(p: Bool, sd: Bool, m: Bool, t: Bool) -> {Bool.and(Bool.and(p, Bool.and(sd, Bool.and(m, t))), Bool.not(t)) == False{} : Bool}:
  match t:
    case True{}:
      G.g_bool_and_false_r(Bool.and(p, Bool.and(sd, Bool.and(m, True{}))))
    case False{}:
      %Equal.sym(Bool, Bool.and(m, False{}), False{}, G.g_bool_and_false_r(m)) : {Bool.and(Bool.and(p, Bool.and(sd, _)), True{}) == False{} : Bool}
      %Equal.sym(Bool, Bool.and(sd, False{}), False{}, G.g_bool_and_false_r(sd)) : {Bool.and(Bool.and(p, _), True{}) == False{} : Bool}
      %Equal.sym(Bool, Bool.and(p, False{}), False{}, G.g_bool_and_false_r(p)) : {Bool.and(_, True{}) == False{} : Bool}
      {==}

# `(p && (sd && (m && t))) && !m` is false.
def ne_and_min_not(p: Bool, sd: Bool, m: Bool, t: Bool) -> {Bool.and(Bool.and(p, Bool.and(sd, Bool.and(m, t))), Bool.not(m)) == False{} : Bool}:
  match p sd m:
    case True{} True{} True{}:
      G.g_bool_and_false_r(t)
    case True{} True{} False{}:
      {==}
    case True{} False{} True{}:
      {==}
    case True{} False{} False{}:
      {==}
    case False{} True{} True{}:
      {==}
    case False{} True{} False{}:
      {==}
    case False{} False{} True{}:
      {==}
    case False{} False{} False{}:
      {==}

def ne_wrap_eq.cong(+q: Nat, +b: Nat, +r: Nat, +n: Nat, e: {Nat.add(Nat.mul(q, b), r) == n : Nat}) -> {Nat.add(b, Nat.add(Nat.mul(q, b), r)) == Nat.add(b, n) : Nat}:
  %e : {Nat.add(b, Nat.add(Nat.mul(q, b), r)) == Nat.add(b, _) : Nat}
  {==}

# ============================================================================
# 2. Opening the transport
# ============================================================================

# Does sync object `idx` lie outside a pool of `size` objects that starts at `base`?
def ne_outside_pool(+idx: Nat, +base: Nat, +size: Nat) -> Bool:
  Bool.or(Nat.is_lt(idx, base), Nat.is_le(Nat.add(base, size), idx))

# May stream `index` be bound? Only one of the scheduler's streams `lo ..= hi`, the ones the
# communication layer never opens, and only while nothing was ever submitted on it (`written`:
# its write index).
def ne_stream_free(+index: Nat, +lo: Nat, +hi: Nat, +written: Nat) -> Bool:
  Bool.and(Bool.and(Nat.is_le(lo, index), Nat.is_le(index, hi)), Nat.is_eq(written, 0n))

# Can commands of `cmd` bytes be laid out in a ring of `ring` bytes whose scheduler reads it in
# blocks of `align` bytes and counts it in units of `quantum` bytes? Commands fill a block
# exactly (none crosses a block's end), blocks fill the ring exactly, a command is a whole
# number of units, and the ring holds more than one command.
def ne_geometry_ok(+ring: Nat, +align: Nat, +cmd: Nat, +quantum: Nat) -> Bool:
  Bool.and(Bool.and(Bool.and(Nat.is_eq(Nat.mod(align, cmd), 0n), Nat.is_eq(Nat.mod(ring, align), 0n)), Nat.is_eq(Nat.mod(cmd, quantum), 0n)), Nat.is_lt(cmd, ring))

# Are the completion signals of one command settled? The three trial copies must each have
# given the same number, and at least one.
def ne_signals_ok(+a: Nat, +b: Nat, +c: Nat) -> Bool:
  Bool.and(Nat.is_gt(a, 0n), Bool.and(Nat.is_eq(a, b), Nat.is_eq(b, c)))

# May the transport be opened? Only with the communication layer off (it owns the engines'
# scheduler otherwise), a ring the commands fit, sync objects that belong to no pool and read
# zero, a stream the communication layer never opens, and the scheduler the stream is expected
# to be on.
def ne_may_open(comm_off: Bool, geometry: Bool, objects_free: Bool, objects_zero: Bool, stream_free: Bool, scheduler: Bool) -> Bool:
  Bool.and(Bool.and(Bool.and(comm_off, geometry), Bool.and(objects_free, objects_zero)), Bool.and(stream_free, scheduler))

# ============================================================================
# 3. Ranges and commands
# ============================================================================

# May `bytes` bytes be copied from `src` to `dst` by these engines? The two ranges do not
# overlap; the size and both addresses are whole `word`s; the size is at least `min_bytes`
# (the smallest size the trial copies settled the signal count for); and the two addresses
# agree above `top` (the command has one field for those bits).
def ne_range_ok(+src: Nat, +dst: Nat, +bytes: Nat, +word: Nat, +min_bytes: Nat, +top: Nat) -> Bool:
  Bool.and(Bool.and(Bool.or(Nat.is_le(Nat.add(src, bytes), dst), Nat.is_le(Nat.add(dst, bytes), src)), Nat.is_eq(Nat.mod(bytes, word), 0n)), Bool.and(Bool.and(Nat.is_eq(Nat.mod(src, word), 0n), Nat.is_eq(Nat.mod(dst, word), 0n)), Bool.and(Nat.is_le(min_bytes, bytes), Nat.is_eq(Nat.div(src, top), Nat.div(dst, top)))))

# Does a range that starts at `start` lie wholly after one that ends at `prev_end`? The ranges of
# one copy are walked in address order: a destination must lie after everything before it, and
# everything must lie after every destination before it.
def ne_apart(+prev_end: Nat, +start: Nat) -> Bool:
  Nat.is_le(prev_end, start)

# Words the next command of a range copies: what is left, and no more than one command takes.
def ne_piece(+left: Nat, +max: Nat) -> Nat:
  Nat.min(left, max)

# Commands a ring of `ring` bytes holds.
def ne_ring_slots(+ring: Nat, +cmd: Nat) -> Nat:
  Nat.div(ring, cmd)

# The ring slot of the n-th command written since the stream was bound.
def ne_cmd_slot(+n: Nat, +slots: Nat) -> Nat:
  Nat.mod(n, slots)

# Byte offset of a slot in the ring.
def ne_cmd_off(slot: Nat, +cmd: Nat) -> Nat:
  Nat.mul(slot, cmd)

# Commands one submission may hold in a ring of `slots`: one less than the ring, so that the
# write index always moves and the scheduler never takes a full ring for an empty one.
def ne_batch_room(slots: Nat) -> Nat:
  match slots:
    case 0n:
      0n
    case 1n+p:
      p

# Commands of the next submission: what is left, no more than the sync object can count
# (`count_max` over `signals` per command), and no more than the ring has room for.
def ne_batch_cmds(+left: Nat, +signals: Nat, +count_max: Nat, +room: Nat) -> Nat:
  Nat.min(left, Nat.min(Nat.div(count_max, signals), room))

# The count a submission of `cmds` commands is complete at.
def ne_batch_target(cmds: Nat, signals: Nat) -> Nat:
  Nat.mul(cmds, signals)

# ============================================================================
# 4. Completion
# ============================================================================

# Is a submission complete? When its sync object reads exactly its target.
def ne_count_done(+seen: Nat, +target: Nat) -> Bool:
  Nat.is_eq(seen, target)

# Did a sync object count more than its submission can have signalled?
def ne_count_over(+seen: Nat, +target: Nat) -> Bool:
  Nat.is_lt(target, seen)

# The sync object the next submission counts on: the other of the two.
def ne_next_gen(gen: Bool) -> Bool:
  Bool.not(gen)

# Milliseconds a submission of `bytes` bytes is waited for before it is called hung.
def ne_wait_limit_ms(+bytes: Nat, +floor_ms: Nat, +bytes_per_ms: Nat) -> Nat:
  Nat.add(floor_ms, Nat.div(bytes, bytes_per_ms))

# ============================================================================
# 5. The life of the transport
# ============================================================================

type NeState is Data:
  NeIdle{}
  NeBusy{}
  NeDeadQuiet{}
  NeDeadLive{}

type NeEv is Data:
  NeSubmit{}
  NeDone{}
  NeTimeout{}
  NeOver{}
  NeFault{}
  NeSuspect{}

# One step. A submission goes out only when nothing is in flight and comes back only by its
# exact count. Anything else ends the transport for good: quietly when nothing was in flight
# (its memory may be freed), and "live" when a command may still be running (its memory must
# stay mapped until the device is released). `NeFault`: a failure that says nothing about a
# command (a refused precondition before anything went out). `NeSuspect`: evidence that a
# command did not behave as counted (a sync object that moved after its submission was taken
# as complete or that does not read zero after its reset, a trial copy whose data is wrong or
# whose signal counts disagree): something may still be running, whatever the state says.
def ne_step(s: NeState, ev: NeEv) -> NeState:
  match s ev:
    case NeIdle{} NeSubmit{}:
      NeBusy{}
    case NeIdle{} NeDone{}:
      NeDeadQuiet{}
    case NeIdle{} NeTimeout{}:
      NeDeadQuiet{}
    case NeIdle{} NeOver{}:
      NeDeadQuiet{}
    case NeIdle{} NeFault{}:
      NeDeadQuiet{}
    case NeIdle{} NeSuspect{}:
      NeDeadLive{}
    case NeBusy{} NeDone{}:
      NeIdle{}
    case NeBusy{} NeSubmit{}:
      NeDeadLive{}
    case NeBusy{} NeTimeout{}:
      NeDeadLive{}
    case NeBusy{} NeOver{}:
      NeDeadLive{}
    case NeBusy{} NeFault{}:
      NeDeadLive{}
    case NeBusy{} NeSuspect{}:
      NeDeadLive{}
    case NeDeadQuiet{} NeSuspect{}:
      NeDeadLive{}
    case st _:
      st

# May a submission go out?
def ne_may_submit(s: NeState) -> Bool:
  match s:
    case NeIdle{}:
      True{}
    case _:
      False{}

# May the memory the commands read and write (the ring, the device buffers) be freed?
def ne_may_free(s: NeState) -> Bool:
  match s:
    case NeIdle{}:
      True{}
    case NeDeadQuiet{}:
      True{}
    case _:
      False{}

def ne_is_dead(s: NeState) -> Bool:
  match s:
    case NeDeadQuiet{}:
      True{}
    case NeDeadLive{}:
      True{}
    case _:
      False{}

def ne_is_done(ev: NeEv) -> Bool:
  match ev:
    case NeDone{}:
      True{}
    case _:
      False{}

# ============================================================================
# 6. Laws
# ============================================================================

# promise: a sync object inside a pool of the runtime is never taken for the transport's own.
# harm: the engines' signals would change a counter the runtime waits on, and its launches would complete early or never.
# catches: ne_outside_pool checks only the pool's first object (Nat.is_ne(idx, base))
law ne_pool_object_never_taken:
  for +i: Nat
  for +b: Nat
  for +s: Nat
  {Bool.and(ne_outside_pool(i, b, s), Bool.and(Nat.is_le(b, i), Nat.is_lt(i, Nat.add(b, s)))) == False{} : Bool}

def ne_pool_object_never_taken(i, b, s):
  G.g_or_and_excl(Nat.is_lt(i, b), Nat.is_le(Nat.add(b, s), i), Nat.is_le(b, i), Nat.is_lt(i, Nat.add(b, s)), G.g_lt_le_excl(i, b), G.g_le_lt_excl(Nat.add(b, s), i))

# promise: a sync object past the end of a pool is outside it.
# catches: ne_outside_pool is constant False, so that the transport can never be opened
law ne_object_past_pool_outside:
  for +b: Nat
  for +s: Nat
  for +x: Nat
  {ne_outside_pool(Nat.add(Nat.add(b, s), x), b, s) == True{} : Bool}

def ne_object_past_pool_outside(b, s, x):
  %Equal.sym(Bool, Nat.is_le(Nat.add(b, s), Nat.add(Nat.add(b, s), x)), True{}, L.nat_add_le_r(Nat.add(b, s), x)) : {Bool.or(Nat.is_lt(Nat.add(Nat.add(b, s), x), b), _) == True{} : Bool}
  G.g_bool_or_true_r(Nat.is_lt(Nat.add(Nat.add(b, s), x), b))

# promise: a sync object before the start of a pool is outside it.
# catches: ne_outside_pool accepts only objects past the end of a pool
law ne_object_before_pool_outside:
  for +i: Nat
  for +x: Nat
  for +s: Nat
  {ne_outside_pool(i, Nat.add(i, 1n+x), s) == True{} : Bool}

def ne_object_before_pool_outside(i, x, s):
  %Equal.sym(Bool, Nat.is_lt(i, Nat.add(i, 1n+x)), True{}, G.g_nat_lt_add_succ(i, x)) : {Bool.or(_, Nat.is_le(Nat.add(Nat.add(i, 1n+x), s), i)) == True{} : Bool}
  {==}

# promise: a stream below the first one the communication layer leaves alone is never bound.
# harm: commands written into a stream the communication layer uses would corrupt its own submissions.
# catches: ne_stream_free checks the upper end only
law ne_stream_not_below:
  for +i: Nat
  for +lo: Nat
  for +hi: Nat
  for +w: Nat
  {Bool.and(ne_stream_free(i, lo, hi, w), Nat.is_lt(i, lo)) == False{} : Bool}

def ne_stream_not_below(i, lo, hi, w):
  G.g_and_guard(Bool.and(Nat.is_le(lo, i), Nat.is_le(i, hi)), Nat.is_eq(w, 0n), Nat.is_lt(i, lo), G.g_and_guard(Nat.is_le(lo, i), Nat.is_le(i, hi), Nat.is_lt(i, lo), G.g_le_lt_excl(lo, i)))

# promise: a stream past the last one the scheduler has is never bound.
# catches: ne_stream_free checks the lower end only
law ne_stream_not_above:
  for +i: Nat
  for +lo: Nat
  for +hi: Nat
  for +w: Nat
  {Bool.and(ne_stream_free(i, lo, hi, w), Nat.is_lt(hi, i)) == False{} : Bool}

def ne_stream_not_above(i, lo, hi, w):
  G.g_and_guard(Bool.and(Nat.is_le(lo, i), Nat.is_le(i, hi)), Nat.is_eq(w, 0n), Nat.is_lt(hi, i), G.g_and_tail(Nat.is_le(lo, i), Nat.is_le(i, hi), Nat.is_lt(hi, i), G.g_le_lt_excl(i, hi)))

# promise: a stream something was submitted on before is never bound.
# harm: its scheduler's read index is not where this transport's first command goes; commands of an earlier owner could run again.
# catches: ne_stream_free ignores the stream's write index
law ne_stream_used_never_bound:
  for +i: Nat
  for +lo: Nat
  for +hi: Nat
  for +w: Nat
  {ne_stream_free(i, lo, hi, 1n+w) == False{} : Bool}

def ne_stream_used_never_bound(i, lo, hi, w):
  G.g_bool_and_false_r(Bool.and(Nat.is_le(lo, i), Nat.is_le(i, hi)))

# promise: an unused stream inside the range the communication layer leaves alone may be bound.
# catches: ne_stream_free is constant False
law ne_stream_inside_free:
  for +lo: Nat
  for +x: Nat
  for +y: Nat
  {ne_stream_free(Nat.add(lo, x), lo, Nat.add(Nat.add(lo, x), y), 0n) == True{} : Bool}

def ne_stream_inside_free(lo, x, y):
  G.g_bool_and_tt(Bool.and(Nat.is_le(lo, Nat.add(lo, x)), Nat.is_le(Nat.add(lo, x), Nat.add(Nat.add(lo, x), y))), True{}, G.g_bool_and_tt(Nat.is_le(lo, Nat.add(lo, x)), Nat.is_le(Nat.add(lo, x), Nat.add(Nat.add(lo, x), y)), L.nat_add_le_r(lo, x), L.nat_add_le_r(Nat.add(lo, x), y)), {==})

# promise: a ring is used only when commands fill a scheduler block exactly.
# harm: a command that crosses a block's end is read by the scheduler as two broken ones.
# catches: ne_geometry_ok does not compare the block with the command size
law ne_geometry_cmd_fills_block:
  for +r: Nat
  for +a: Nat
  for +c: Nat
  for +q: Nat
  {Bool.and(ne_geometry_ok(r, a, c, q), Nat.is_ne(Nat.mod(a, c), 0n)) == False{} : Bool}

def ne_geometry_cmd_fills_block(r, a, c, q):
  G.g_and_guard(Bool.and(Bool.and(Nat.is_eq(Nat.mod(a, c), 0n), Nat.is_eq(Nat.mod(r, a), 0n)), Nat.is_eq(Nat.mod(c, q), 0n)), Nat.is_lt(c, r), Bool.not(Nat.is_eq(Nat.mod(a, c), 0n)), ne_and_first_not(Nat.is_eq(Nat.mod(a, c), 0n), Nat.is_eq(Nat.mod(r, a), 0n), Nat.is_eq(Nat.mod(c, q), 0n)))

# promise: a ring is used only when scheduler blocks fill it exactly.
# harm: the last block would end past the ring, and a command in it past the mapped buffer.
# catches: ne_geometry_ok does not compare the ring with the block size
law ne_geometry_blocks_fill_ring:
  for +r: Nat
  for +a: Nat
  for +c: Nat
  for +q: Nat
  {Bool.and(ne_geometry_ok(r, a, c, q), Nat.is_ne(Nat.mod(r, a), 0n)) == False{} : Bool}

def ne_geometry_blocks_fill_ring(r, a, c, q):
  G.g_and_guard(Bool.and(Bool.and(Nat.is_eq(Nat.mod(a, c), 0n), Nat.is_eq(Nat.mod(r, a), 0n)), Nat.is_eq(Nat.mod(c, q), 0n)), Nat.is_lt(c, r), Bool.not(Nat.is_eq(Nat.mod(r, a), 0n)), G.g_and_guard(Bool.and(Nat.is_eq(Nat.mod(a, c), 0n), Nat.is_eq(Nat.mod(r, a), 0n)), Nat.is_eq(Nat.mod(c, q), 0n), Bool.not(Nat.is_eq(Nat.mod(r, a), 0n)), G.g_and_tail(Nat.is_eq(Nat.mod(a, c), 0n), Nat.is_eq(Nat.mod(r, a), 0n), Bool.not(Nat.is_eq(Nat.mod(r, a), 0n)), G.g_and_not(Nat.is_eq(Nat.mod(r, a), 0n)))))

# promise: a ring is used only when a command is a whole number of the scheduler's units.
# harm: the write index handed to the scheduler would point into the middle of a command.
# catches: ne_geometry_ok does not compare the command with the unit
law ne_geometry_cmd_whole_units:
  for +r: Nat
  for +a: Nat
  for +c: Nat
  for +q: Nat
  {Bool.and(ne_geometry_ok(r, a, c, q), Nat.is_ne(Nat.mod(c, q), 0n)) == False{} : Bool}

def ne_geometry_cmd_whole_units(r, a, c, q):
  G.g_and_guard(Bool.and(Bool.and(Nat.is_eq(Nat.mod(a, c), 0n), Nat.is_eq(Nat.mod(r, a), 0n)), Nat.is_eq(Nat.mod(c, q), 0n)), Nat.is_lt(c, r), Bool.not(Nat.is_eq(Nat.mod(c, q), 0n)), G.g_and_tail(Bool.and(Nat.is_eq(Nat.mod(a, c), 0n), Nat.is_eq(Nat.mod(r, a), 0n)), Nat.is_eq(Nat.mod(c, q), 0n), Bool.not(Nat.is_eq(Nat.mod(c, q), 0n)), G.g_and_not(Nat.is_eq(Nat.mod(c, q), 0n))))

# promise: a ring is used only when it holds more than one command.
# harm: with a one-command ring the write index never moves and the scheduler never sees a submission.
# catches: ne_geometry_ok does not compare the command with the ring size
law ne_geometry_ring_holds_two:
  for +r: Nat
  for +a: Nat
  for +c: Nat
  for +q: Nat
  {Bool.and(ne_geometry_ok(r, a, c, q), Nat.is_le(r, c)) == False{} : Bool}

def ne_geometry_ring_holds_two(r, a, c, q):
  G.g_and_tail(Bool.and(Bool.and(Nat.is_eq(Nat.mod(a, c), 0n), Nat.is_eq(Nat.mod(r, a), 0n)), Nat.is_eq(Nat.mod(c, q), 0n)), Nat.is_lt(c, r), Nat.is_le(r, c), G.g_lt_le_excl(c, r))

# promise: a ring of two blocks of two commands of two units each is accepted.
# catches: ne_geometry_ok is constant False, so that the transport can never be opened
law ne_geometry_accepts_some:
  for +x: Nat
  {ne_geometry_ok(32n, 16n, 8n, 4n) == True{} : Bool}

def ne_geometry_accepts_some(x):
  {==}

# promise: trial copies that gave different signal counts never settle the count.
# harm: a submission would be called complete at a count some command does not reach, or reaches before its data is written.
# catches: ne_signals_ok looks at the first trial only
law ne_signals_first_two_agree:
  for +a: Nat
  for +b: Nat
  for +c: Nat
  {Bool.and(ne_signals_ok(a, b, c), Nat.is_ne(a, b)) == False{} : Bool}

def ne_signals_first_two_agree.go(g: Bool, e1: Bool, e2: Bool) -> {Bool.and(Bool.and(g, Bool.and(e1, e2)), Bool.not(e1)) == False{} : Bool}:
  match g e1:
    case True{} True{}:
      G.g_bool_and_false_r(e2)
    case True{} False{}:
      {==}
    case False{} True{}:
      {==}
    case False{} False{}:
      {==}

def ne_signals_first_two_agree(a, b, c):
  ne_signals_first_two_agree.go(Nat.is_gt(a, 0n), Nat.is_eq(a, b), Nat.is_eq(b, c))

# promise: the last trial copy must agree with the others too.
# catches: ne_signals_ok never looks at the third trial
law ne_signals_last_two_agree:
  for +a: Nat
  for +b: Nat
  for +c: Nat
  {Bool.and(ne_signals_ok(a, b, c), Nat.is_ne(b, c)) == False{} : Bool}

def ne_signals_last_two_agree.go(g: Bool, e1: Bool, e2: Bool) -> {Bool.and(Bool.and(g, Bool.and(e1, e2)), Bool.not(e2)) == False{} : Bool}:
  match g e1 e2:
    case True{} True{} True{}:
      {==}
    case True{} True{} False{}:
      {==}
    case True{} False{} True{}:
      {==}
    case True{} False{} False{}:
      {==}
    case False{} True{} True{}:
      {==}
    case False{} True{} False{}:
      {==}
    case False{} False{} True{}:
      {==}
    case False{} False{} False{}:
      {==}

def ne_signals_last_two_agree(a, b, c):
  ne_signals_last_two_agree.go(Nat.is_gt(a, 0n), Nat.is_eq(a, b), Nat.is_eq(b, c))

# promise: a command that gave no signal at all never settles the count.
# harm: a target of zero is reached before anything was copied.
# catches: ne_signals_ok accepts a count of zero
law ne_signals_never_zero:
  for +b: Nat
  for +c: Nat
  {ne_signals_ok(0n, b, c) == False{} : Bool}

def ne_signals_never_zero(b, c):
  {==}

# promise: three trial copies that each gave the same number of signals, at least one, settle it.
# catches: ne_signals_ok is constant False
law ne_signals_settle:
  for +a: Nat
  {ne_signals_ok(1n+a, 1n+a, 1n+a) == True{} : Bool}

def ne_signals_settle(a):
  %Equal.sym(Bool, Nat.is_eq(a, a), True{}, G.g_nat_eq_refl(a)) : {Bool.and(True{}, Bool.and(_, _)) == True{} : Bool}
  {==}

# promise: the transport is never opened while the communication layer is on.
# harm: the communication layer drives the same scheduler and engines; commands of two owners on them corrupt both.
# catches: ne_may_open ignores comm_off
law ne_open_needs_comm_off:
  for +g: Bool
  for +o: Bool
  for +z: Bool
  for +s: Bool
  for +k: Bool
  {ne_may_open(False{}, g, o, z, s, k) == False{} : Bool}

def ne_open_needs_comm_off(g, o, z, s, k):
  {==}

# promise: the transport is never opened on a ring its commands do not fit.
# harm: a command would cross a block or the end of the ring.
# catches: ne_may_open ignores geometry
law ne_open_needs_geometry:
  for +c: Bool
  for +o: Bool
  for +z: Bool
  for +s: Bool
  for +k: Bool
  {ne_may_open(c, False{}, o, z, s, k) == False{} : Bool}

def ne_open_needs_geometry(c, o, z, s, k):
  match c:
    case True{}:
      {==}
    case False{}:
      {==}

# promise: the transport is never opened on a sync object that belongs to a pool of the runtime.
# harm: the engines would signal on a counter the runtime waits on.
# catches: ne_may_open ignores objects_free
law ne_open_needs_free_objects:
  for +c: Bool
  for +g: Bool
  for +z: Bool
  for +s: Bool
  for +k: Bool
  {ne_may_open(c, g, False{}, z, s, k) == False{} : Bool}

def ne_open_needs_free_objects(c, g, z, s, k):
  match c g:
    case True{} True{}:
      {==}
    case True{} False{}:
      {==}
    case False{} True{}:
      {==}
    case False{} False{}:
      {==}

# promise: the transport is never opened on a sync object that does not read zero.
# harm: someone else may be counting on it, or a command of an earlier process may still signal on it.
# catches: ne_may_open ignores objects_zero
law ne_open_needs_zero_objects:
  for +c: Bool
  for +g: Bool
  for +o: Bool
  for +s: Bool
  for +k: Bool
  {ne_may_open(c, g, o, False{}, s, k) == False{} : Bool}

def ne_open_needs_zero_objects(c, g, o, s, k):
  match c g o:
    case True{} True{} True{}:
      {==}
    case True{} True{} False{}:
      {==}
    case True{} False{} True{}:
      {==}
    case True{} False{} False{}:
      {==}
    case False{} True{} True{}:
      {==}
    case False{} True{} False{}:
      {==}
    case False{} False{} True{}:
      {==}
    case False{} False{} False{}:
      {==}

# promise: the transport is never opened on a stream the communication layer may use.
# harm: two writers of one command stream corrupt each other.
# catches: ne_may_open ignores stream_free
law ne_open_needs_free_stream:
  for +c: Bool
  for +g: Bool
  for +o: Bool
  for +z: Bool
  for +k: Bool
  {ne_may_open(c, g, o, z, False{}, k) == False{} : Bool}

def ne_open_needs_free_stream(c, g, o, z, k):
  match c g o z:
    case True{} True{} True{} True{}:
      {==}
    case True{} True{} True{} False{}:
      {==}
    case True{} True{} False{} True{}:
      {==}
    case True{} True{} False{} False{}:
      {==}
    case True{} False{} True{} True{}:
      {==}
    case True{} False{} True{} False{}:
      {==}
    case True{} False{} False{} True{}:
      {==}
    case True{} False{} False{} False{}:
      {==}
    case False{} True{} True{} True{}:
      {==}
    case False{} True{} True{} False{}:
      {==}
    case False{} True{} False{} True{}:
      {==}
    case False{} True{} False{} False{}:
      {==}
    case False{} False{} True{} True{}:
      {==}
    case False{} False{} True{} False{}:
      {==}
    case False{} False{} False{} True{}:
      {==}
    case False{} False{} False{} False{}:
      {==}

# promise: the transport is never opened on a stream of another scheduler.
# harm: the command opcodes of another scheduler mean something else.
# catches: ne_may_open ignores scheduler
law ne_open_needs_scheduler:
  for +c: Bool
  for +g: Bool
  for +o: Bool
  for +z: Bool
  for +s: Bool
  {ne_may_open(c, g, o, z, s, False{}) == False{} : Bool}

def ne_open_needs_scheduler(c, g, o, z, s):
  match c g o z s:
    case True{} True{} True{} True{} True{}:
      {==}
    case True{} True{} True{} True{} False{}:
      {==}
    case True{} True{} True{} False{} True{}:
      {==}
    case True{} True{} True{} False{} False{}:
      {==}
    case True{} True{} False{} True{} True{}:
      {==}
    case True{} True{} False{} True{} False{}:
      {==}
    case True{} True{} False{} False{} True{}:
      {==}
    case True{} True{} False{} False{} False{}:
      {==}
    case True{} False{} True{} True{} True{}:
      {==}
    case True{} False{} True{} True{} False{}:
      {==}
    case True{} False{} True{} False{} True{}:
      {==}
    case True{} False{} True{} False{} False{}:
      {==}
    case True{} False{} False{} True{} True{}:
      {==}
    case True{} False{} False{} True{} False{}:
      {==}
    case True{} False{} False{} False{} True{}:
      {==}
    case True{} False{} False{} False{} False{}:
      {==}
    case False{} True{} True{} True{} True{}:
      {==}
    case False{} True{} True{} True{} False{}:
      {==}
    case False{} True{} True{} False{} True{}:
      {==}
    case False{} True{} True{} False{} False{}:
      {==}
    case False{} True{} False{} True{} True{}:
      {==}
    case False{} True{} False{} True{} False{}:
      {==}
    case False{} True{} False{} False{} True{}:
      {==}
    case False{} True{} False{} False{} False{}:
      {==}
    case False{} False{} True{} True{} True{}:
      {==}
    case False{} False{} True{} True{} False{}:
      {==}
    case False{} False{} True{} False{} True{}:
      {==}
    case False{} False{} True{} False{} False{}:
      {==}
    case False{} False{} False{} True{} True{}:
      {==}
    case False{} False{} False{} True{} False{}:
      {==}
    case False{} False{} False{} False{} True{}:
      {==}
    case False{} False{} False{} False{} False{}:
      {==}

# promise: with every condition met the transport may be opened.
# catches: ne_may_open is constant False
law ne_open_when_all_hold:
  for +x: Nat
  {ne_may_open(True{}, True{}, True{}, True{}, True{}, True{}) == True{} : Bool}

def ne_open_when_all_hold(x):
  {==}

# promise: a range that overlaps its destination is never copied by these engines.
# harm: the engines split a range among themselves, so an overlapping copy would read bytes another engine already overwrote.
# catches: ne_range_ok does not compare the two ranges (no overlap check)
law ne_range_never_overlaps:
  for +s: Nat
  for +d: Nat
  for +b: Nat
  for +w: Nat
  for +m: Nat
  for +t: Nat
  {Bool.and(ne_range_ok(s, d, b, w, m, t), Bool.and(Nat.is_lt(d, Nat.add(s, b)), Nat.is_lt(s, Nat.add(d, b)))) == False{} : Bool}

def ne_range_never_overlaps(s, d, b, w, m, t):
  G.g_and_guard(Bool.and(Bool.or(Nat.is_le(Nat.add(s, b), d), Nat.is_le(Nat.add(d, b), s)), Nat.is_eq(Nat.mod(b, w), 0n)), Bool.and(Bool.and(Nat.is_eq(Nat.mod(s, w), 0n), Nat.is_eq(Nat.mod(d, w), 0n)), Bool.and(Nat.is_le(m, b), Nat.is_eq(Nat.div(s, t), Nat.div(d, t)))), Bool.and(Nat.is_lt(d, Nat.add(s, b)), Nat.is_lt(s, Nat.add(d, b))), G.g_and_guard(Bool.or(Nat.is_le(Nat.add(s, b), d), Nat.is_le(Nat.add(d, b), s)), Nat.is_eq(Nat.mod(b, w), 0n), Bool.and(Nat.is_lt(d, Nat.add(s, b)), Nat.is_lt(s, Nat.add(d, b))), G.g_or_and_excl(Nat.is_le(Nat.add(s, b), d), Nat.is_le(Nat.add(d, b), s), Nat.is_lt(d, Nat.add(s, b)), Nat.is_lt(s, Nat.add(d, b)), G.g_le_lt_excl(Nat.add(s, b), d), G.g_le_lt_excl(Nat.add(d, b), s))))

# promise: a range whose size is not a whole number of words is never copied by these engines.
# harm: the command copies whole elements; the last bytes of the range would not be copied, or bytes past it would.
# catches: ne_range_ok does not check the size against the word
law ne_range_whole_words:
  for +s: Nat
  for +d: Nat
  for +b: Nat
  for +w: Nat
  for +m: Nat
  for +t: Nat
  {Bool.and(ne_range_ok(s, d, b, w, m, t), Nat.is_ne(Nat.mod(b, w), 0n)) == False{} : Bool}

def ne_range_whole_words(s, d, b, w, m, t):
  ne_and_mid_not(Bool.or(Nat.is_le(Nat.add(s, b), d), Nat.is_le(Nat.add(d, b), s)), Nat.is_eq(Nat.mod(b, w), 0n), Bool.and(Bool.and(Nat.is_eq(Nat.mod(s, w), 0n), Nat.is_eq(Nat.mod(d, w), 0n)), Bool.and(Nat.is_le(m, b), Nat.is_eq(Nat.div(s, t), Nat.div(d, t)))))

# promise: a range whose source is not on a word boundary is never copied by these engines.
# harm: only word-aligned addresses were validated on the card; an unaligned copy is not known to keep every byte.
# catches: ne_range_ok does not check the source address
law ne_range_src_aligned:
  for +s: Nat
  for +d: Nat
  for +b: Nat
  for +w: Nat
  for +m: Nat
  for +t: Nat
  {Bool.and(ne_range_ok(s, d, b, w, m, t), Nat.is_ne(Nat.mod(s, w), 0n)) == False{} : Bool}

def ne_range_src_aligned(s, d, b, w, m, t):
  ne_and_src_not(Bool.and(Bool.or(Nat.is_le(Nat.add(s, b), d), Nat.is_le(Nat.add(d, b), s)), Nat.is_eq(Nat.mod(b, w), 0n)), Nat.is_eq(Nat.mod(s, w), 0n), Nat.is_eq(Nat.mod(d, w), 0n), Bool.and(Nat.is_le(m, b), Nat.is_eq(Nat.div(s, t), Nat.div(d, t))))

# promise: a range whose destination is not on a word boundary is never copied by these engines.
# catches: ne_range_ok does not check the destination address
law ne_range_dst_aligned:
  for +s: Nat
  for +d: Nat
  for +b: Nat
  for +w: Nat
  for +m: Nat
  for +t: Nat
  {Bool.and(ne_range_ok(s, d, b, w, m, t), Nat.is_ne(Nat.mod(d, w), 0n)) == False{} : Bool}

def ne_range_dst_aligned(s, d, b, w, m, t):
  ne_and_dst_not(Bool.and(Bool.or(Nat.is_le(Nat.add(s, b), d), Nat.is_le(Nat.add(d, b), s)), Nat.is_eq(Nat.mod(b, w), 0n)), Nat.is_eq(Nat.mod(s, w), 0n), Nat.is_eq(Nat.mod(d, w), 0n), Bool.and(Nat.is_le(m, b), Nat.is_eq(Nat.div(s, t), Nat.div(d, t))))

# promise: a range smaller than the smallest trial copy is never copied by these engines.
# harm: the signal count was settled from that size up; a smaller command may signal another number of times.
# catches: ne_range_ok does not compare the size with min_bytes
law ne_range_not_smaller_than_trial:
  for +s: Nat
  for +d: Nat
  for +b: Nat
  for +w: Nat
  for +m: Nat
  for +t: Nat
  {Bool.and(ne_range_ok(s, d, b, w, m, t), Bool.not(Nat.is_le(m, b))) == False{} : Bool}

def ne_range_not_smaller_than_trial(s, d, b, w, m, t):
  ne_and_min_not(Bool.and(Bool.or(Nat.is_le(Nat.add(s, b), d), Nat.is_le(Nat.add(d, b), s)), Nat.is_eq(Nat.mod(b, w), 0n)), Bool.and(Nat.is_eq(Nat.mod(s, w), 0n), Nat.is_eq(Nat.mod(d, w), 0n)), Nat.is_le(m, b), Nat.is_eq(Nat.div(s, t), Nat.div(d, t)))

# promise: a range whose two addresses differ above the bits the command carries for the source is never copied by these engines.
# harm: the engines would read from another address than the one asked for.
# catches: ne_range_ok does not compare the high parts of the two addresses
law ne_range_same_high_part:
  for +s: Nat
  for +d: Nat
  for +b: Nat
  for +w: Nat
  for +m: Nat
  for +t: Nat
  {Bool.and(ne_range_ok(s, d, b, w, m, t), Nat.is_ne(Nat.div(s, t), Nat.div(d, t))) == False{} : Bool}

def ne_range_same_high_part(s, d, b, w, m, t):
  ne_and_last_not(Bool.and(Bool.or(Nat.is_le(Nat.add(s, b), d), Nat.is_le(Nat.add(d, b), s)), Nat.is_eq(Nat.mod(b, w), 0n)), Bool.and(Nat.is_eq(Nat.mod(s, w), 0n), Nat.is_eq(Nat.mod(d, w), 0n)), Nat.is_le(m, b), Nat.is_eq(Nat.div(s, t), Nat.div(d, t)))

# promise: a word-aligned range of exactly the smallest trial size whose destination starts where it ends is accepted.
# catches: ne_range_ok is constant False, or refuses a range of exactly the smallest trial size, so that every copy falls back to the ordinary path
law ne_range_accepts_forward:
  for +x: Nat
  {ne_range_ok(0n, 8n, 8n, 4n, 8n, 16n) == True{} : Bool}

def ne_range_accepts_forward(x):
  {==}

# promise: the same range with the destination before the source is accepted too.
# catches: ne_range_ok accepts only a source that lies before its destination, so that copies back to the lane fall back to the ordinary path
law ne_range_accepts_backward:
  for +x: Nat
  {ne_range_ok(8n, 0n, 8n, 4n, 8n, 16n) == True{} : Bool}

def ne_range_accepts_backward(x):
  {==}

# promise: two ranges of one copy that overlap are never taken for apart.
# harm: the engines run the commands of a submission side by side; a destination that overlaps another range of the same copy would be read or written in an order nobody chose.
# catches: ne_apart is constant True
law ne_apart_never_overlaps:
  for +e: Nat
  for +s: Nat
  {Bool.and(ne_apart(e, s), Nat.is_lt(s, e)) == False{} : Bool}

def ne_apart_never_overlaps(e, s):
  G.g_le_lt_excl(e, s)

# promise: a range that starts where the one before ends, or later, is apart from it.
# catches: ne_apart is constant False, so that no copy of more than one range goes to these engines
law ne_apart_when_after:
  for +e: Nat
  for +x: Nat
  {ne_apart(e, Nat.add(e, x)) == True{} : Bool}

def ne_apart_when_after(e, x):
  L.nat_add_le_r(e, x)

# promise: one command never copies more words than a command may.
# harm: the size field of a command is 32 bits; a longer piece would be cut short without notice.
# catches: ne_piece is what is left (the maximum is ignored)
law ne_piece_within_command:
  for +l: Nat
  for +m: Nat
  {Nat.is_le(ne_piece(l, m), m) == True{} : Bool}

def ne_piece_within_command(l, m):
  L.nat_min_le_r(l, m)

# promise: one command never copies more words than its range has left.
# harm: bytes past the end of the destination would be overwritten.
# catches: ne_piece is the maximum (what is left is ignored)
law ne_piece_within_range:
  for +l: Nat
  for +m: Nat
  {Nat.is_le(ne_piece(l, m), l) == True{} : Bool}

def ne_piece_within_range(l, m):
  L.nat_min_le_l(l, m)

# promise: while a range has words left and a command may copy some, the next command copies at least one.
# catches: ne_piece is constant 0, so that cutting a range never ends
law ne_piece_progress:
  for +l: Nat
  for +m: Nat
  {Nat.is_le(1n, ne_piece(1n+l, 1n+m)) == True{} : Bool}

def ne_piece_progress(l, m):
  G.g_nat_le_min(1n+l, 1n+m, 1n, L.nat_le_zero(l), L.nat_le_zero(m))

def ne_cmd_inside_ring.dec(+i: Nat, +a: Nat, +sp: Nat, b: Bool, e: {b == Nat.is_lt(i, Nat.div(a, 1n+sp)) : Bool}) -> {Bool.and(b, Nat.is_lt(a, Nat.add(Nat.mul(i, 1n+sp), 1n+sp))) == False{} : Bool}:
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

# promise: a command in a slot the ring holds never has a byte past the end of the ring.
# harm: command bytes would be written past the buffer mapped for the scheduler.
# catches: ne_ring_slots rounds up (a last slot that does not fit)
law ne_cmd_inside_ring:
  for +i: Nat
  for +r: Nat
  for +cp: Nat
  {Bool.and(Nat.is_lt(i, ne_ring_slots(r, 1n+cp)), Nat.is_lt(r, Nat.add(ne_cmd_off(i, 1n+cp), 1n+cp))) == False{} : Bool}

def ne_cmd_inside_ring(i, r, cp):
  ne_cmd_inside_ring.dec(i, r, cp, Nat.is_lt(i, Nat.div(r, 1n+cp)), {==})

# promise: the ring's slots are never fewer than the commands that fit in it.
# harm: with no slot at all the n-th command would go to slot n, past the end of the ring.
# catches: ne_ring_slots is one short, or 0
law ne_ring_slots_cover_ring:
  for +q: Nat
  for +cp: Nat
  for +x: Nat
  {Nat.is_le(q, ne_ring_slots(Nat.add(Nat.mul(q, 1n+cp), x), 1n+cp)) == True{} : Bool}

def ne_ring_slots_cover_ring(q, cp, x):
  G.g_div_mul_add_ge(q, cp, x)

# promise: the slot of every command written lies inside the ring, however many were written before.
# harm: after the ring wraps, commands would be written past its last slot.
# catches: the slot is the command count itself (no wrap)
law ne_cmd_slot_inside:
  for +n: Nat
  for +sp: Nat
  {Nat.is_lt(ne_cmd_slot(n, 1n+sp), 1n+sp) == True{} : Bool}

def ne_cmd_slot_inside(n, sp):
  L.nat_mod_lt(n, sp)

# promise: a command a whole lap later goes to the same slot, so the write index stays where the scheduler expects it after the ring wraps.
# harm: after the first lap the scheduler would read slots the commands were not written to.
# catches: the slot stops at the last one after the first lap (Nat.min(n, Nat.sub(slots, 1n)))
law ne_cmd_slot_wraps:
  for +n: Nat
  for +sp: Nat
  {ne_cmd_slot(Nat.add(n, 1n+sp), 1n+sp) == ne_cmd_slot(n, 1n+sp) : Nat}

def ne_cmd_slot_wraps(n, sp):
  +b = {1n+sp : Nat}
  +q = Nat.div(n, b)
  +r = Nat.mod(n, b)
  +e1 = L.nat_div_mod_r(n, sp)
  +e2 = Equal.trans(Nat, Nat.add(Nat.add(b, Nat.mul(q, b)), r), Nat.add(b, Nat.add(Nat.mul(q, b), r)), Nat.add(b, n), L.nat_add_assoc(b, Nat.mul(q, b), r), ne_wrap_eq.cong(q, b, r, n, e1))
  +e3 = Equal.trans(Nat, Nat.add(Nat.add(b, Nat.mul(q, b)), r), Nat.add(b, n), Nat.add(n, b), e2, L.nat_add_comm(b, n))
  +m = L.nat_mod_split(1n+q, r, sp, L.nat_mod_lt(n, sp))
  %e3 : {Nat.mod(_, b) == r : Nat}
  m

def ne_cmd_slot_in_order.dec(+n: Nat, +sp: Nat, b: Bool, e: {b == Nat.is_lt(n, 1n+sp) : Bool}) -> {Bool.and(b, Nat.is_ne(Nat.mod(n, 1n+sp), n)) == False{} : Bool}:
  match b:
    case False{}:
      {==}
    case True{}:
      %Equal.sym(Nat, Nat.mod(n, 1n+sp), n, L.nat_mod_small(n, sp, Equal.sym(Bool, True{}, Nat.is_lt(n, 1n+sp), e))) : {Bool.and(True{}, Nat.is_ne(_, n)) == False{} : Bool}
      %Equal.sym(Bool, Nat.is_eq(n, n), True{}, G.g_nat_eq_refl(n)) : {Bool.and(True{}, Bool.not(_)) == False{} : Bool}
      {==}

# promise: until the ring is full, the n-th command goes to slot n: commands lie in the order they were written.
# harm: the scheduler would run commands out of order, or one slot would be written twice in a submission.
# catches: the slot one short (Nat.sub(Nat.mod(n, slots), 1n)), which writes slot 0 twice
law ne_cmd_slot_in_order:
  for +n: Nat
  for +sp: Nat
  {Bool.and(Nat.is_lt(n, 1n+sp), Nat.is_ne(ne_cmd_slot(n, 1n+sp), n)) == False{} : Bool}

def ne_cmd_slot_in_order(n, sp):
  ne_cmd_slot_in_order.dec(n, sp, Nat.is_lt(n, 1n+sp), {==})

# promise: every command starts a whole number of commands into the ring.
# harm: a command at any other offset could cross a scheduler block (commands fill a block exactly only from such offsets).
# catches: ne_cmd_off off by one (Nat.add(Nat.mul(slot, cmd), 1n))
law ne_cmd_aligned:
  for +s: Nat
  for +cp: Nat
  {Nat.mod(ne_cmd_off(s, 1n+cp), 1n+cp) == 0n : Nat}

def ne_cmd_aligned(s, cp):
  L.nat_mod_mul(s, cp)

# promise: a command ends where the next slot starts, so two commands never overlap.
# catches: ne_cmd_off ignores the slot (every command at the same offset)
law ne_cmd_next:
  for +s: Nat
  for +c: Nat
  {Nat.add(ne_cmd_off(s, c), c) == ne_cmd_off(1n+s, c) : Nat}

def ne_cmd_next(s, c):
  Equal.sym(Nat, Nat.add(c, Nat.mul(s, c)), Nat.add(Nat.mul(s, c), c), G.g_mul_succ_end(s, c))

# promise: one submission never holds as many commands as the ring has slots.
# harm: a submission that fills the ring leaves the write index where it was, and the scheduler runs none of it while the engine waits.
# catches: ne_batch_room is the whole ring (slots)
law ne_batch_never_laps:
  for +s: Nat
  {Nat.is_lt(ne_batch_room(1n+s), 1n+s) == True{} : Bool}

def ne_batch_never_laps(s):
  L.nat_lt_succ_self(s)

# promise: a ring of two slots or more has room for a submission.
# catches: ne_batch_room is 0, so that nothing is ever submitted
law ne_batch_room_some:
  for +s: Nat
  {Nat.is_le(1n, ne_batch_room(1n+1n+s)) == True{} : Bool}

def ne_batch_room_some(s):
  L.nat_le_zero(s)

# promise: the count a submission is complete at is every signal of every command in it: the engines signal a fixed number of times per command.
# harm: a target below that is reached while commands are still copying, and the prefill would read rows that are not written yet.
# catches: ne_batch_target counts commands, not signals (the signals per command are ignored)
law ne_target_counts_every_signal:
  for c: Nat
  for s: Nat
  {ne_batch_target(c, s) == Nat.mul(c, s) : Nat}

def ne_target_counts_every_signal(c, s):
  {==}

# promise: the count a submission is complete at never exceeds what the sync object can count.
# harm: the counter would wrap and the submission would never be seen complete, or be seen complete early.
# catches: ne_batch_cmds ignores the counter (what is left and the ring's room only)
law ne_batch_count_fits:
  for +l: Nat
  for +sg: Nat
  for +m: Nat
  for +r: Nat
  {Nat.is_lt(m, ne_batch_target(ne_batch_cmds(l, 1n+sg, m, r), 1n+sg)) == False{} : Bool}

def ne_batch_count_fits(l, sg, m, r):
  +q = Nat.div(m, 1n+sg)
  +le1 = L.nat_le_trans(Nat.min(l, Nat.min(q, r)), Nat.min(q, r), q, L.nat_min_le_r(l, Nat.min(q, r)), L.nat_min_le_l(q, r))
  +le2 = L.nat_mul_le_mono_r(Nat.min(l, Nat.min(q, r)), q, 1n+sg, le1)
  +le3 = L.nat_le_trans(Nat.mul(Nat.min(l, Nat.min(q, r)), 1n+sg), Nat.mul(q, 1n+sg), m, le2, L.nat_align_down_le(m, sg))
  L.nat_le_lt_false(m, Nat.mul(Nat.min(l, Nat.min(q, r)), 1n+sg), le3)

# promise: a submission never holds more commands than the ring has room for.
# harm: commands of one submission would overwrite its own first commands before the scheduler read them.
# catches: ne_batch_cmds ignores the room (what is left and the counter only)
law ne_batch_within_room:
  for +l: Nat
  for +sg: Nat
  for +m: Nat
  for +r: Nat
  {Nat.is_le(ne_batch_cmds(l, sg, m, r), r) == True{} : Bool}

def ne_batch_within_room(l, sg, m, r):
  L.nat_le_trans(Nat.min(l, Nat.min(Nat.div(m, sg), r)), Nat.min(Nat.div(m, sg), r), r, L.nat_min_le_r(l, Nat.min(Nat.div(m, sg), r)), L.nat_min_le_r(Nat.div(m, sg), r))

# promise: a submission never holds more commands than are left.
# harm: commands past the last one would copy ranges nobody asked for.
# catches: ne_batch_cmds ignores what is left
law ne_batch_within_left:
  for +l: Nat
  for +sg: Nat
  for +m: Nat
  for +r: Nat
  {Nat.is_le(ne_batch_cmds(l, sg, m, r), l) == True{} : Bool}

def ne_batch_within_left(l, sg, m, r):
  L.nat_min_le_l(l, Nat.min(Nat.div(m, sg), r))

# promise: with commands left, a counter that can count one command and a ring with room, a submission holds at least one command.
# catches: ne_batch_cmds is constant 0, so that a copy never ends
law ne_batch_progress:
  for +l: Nat
  for +sg: Nat
  for +x: Nat
  for +r: Nat
  {Nat.is_le(1n, ne_batch_cmds(1n+l, 1n+sg, Nat.add(1n+sg, x), 1n+r)) == True{} : Bool}

def ne_batch_progress(l, sg, x, r):
  G.g_nat_le_min(1n+l, Nat.min(Nat.div(Nat.add(1n+sg, x), 1n+sg), 1n+r), 1n, L.nat_le_zero(l), G.g_nat_le_min(Nat.div(Nat.add(1n+sg, x), 1n+sg), 1n+r, 1n, G.g_div_holds_one(sg, x), L.nat_le_zero(r)))

# promise: a submission is complete only when its sync object reads exactly its target.
# harm: a count taken for complete below the target lets the prefill read rows that are not written yet.
# catches: done as soon as the count is at most the target (Nat.is_le(seen, target))
law ne_done_only_at_target:
  for +s: Nat
  for +t: Nat
  {Bool.and(ne_count_done(s, t), Nat.is_ne(s, t)) == False{} : Bool}

def ne_done_only_at_target(s, t):
  G.g_and_not(Nat.is_eq(s, t))

# promise: a sync object that reads its target is complete.
# catches: ne_count_done is constant False, so that every copy times out
law ne_done_at_target:
  for +t: Nat
  {ne_count_done(t, t) == True{} : Bool}

def ne_done_at_target(t):
  G.g_nat_eq_refl(t)

# promise: a count at or below the target is never called too high.
# harm: a submission still in progress would end the transport.
# catches: ne_count_over compares the wrong way round (Nat.is_lt(seen, target))
law ne_over_only_past_target:
  for +s: Nat
  for +t: Nat
  {Bool.and(ne_count_over(s, t), Nat.is_le(s, t)) == False{} : Bool}

def ne_over_only_past_target(s, t):
  G.g_lt_le_excl(t, s)

# promise: a count past the target is called too high.
# harm: signals that are not this submission's would be taken for its completion later.
# catches: ne_count_over is constant False
law ne_over_past_target:
  for +t: Nat
  for +x: Nat
  {ne_count_over(Nat.add(t, 1n+x), t) == True{} : Bool}

def ne_over_past_target(t, x):
  G.g_nat_lt_add_succ(t, x)

# promise: two submissions that follow each other never count on the same sync object.
# harm: a signal of the earlier submission that arrives late would be counted for the later one, which would complete before its data is written.
# catches: ne_next_gen returns the same object
law ne_next_gen_differs:
  for +g: Bool
  {Bool.xor(ne_next_gen(g), g) == True{} : Bool}

def ne_next_gen_differs(g):
  match g:
    case True{}:
      {==}
    case False{}:
      {==}

# promise: a submission is never called hung before the floor has passed.
# harm: a copy that is merely slow would end the transport and fail the request.
# catches: ne_wait_limit_ms leaves out the floor (the size part only, which is 0 for a small copy)
law ne_wait_at_least_floor:
  for +b: Nat
  for +f: Nat
  for +r: Nat
  {Nat.is_le(f, ne_wait_limit_ms(b, f, r)) == True{} : Bool}

def ne_wait_at_least_floor(b, f, r):
  L.nat_add_le_r(f, Nat.div(b, r))

# promise: a dead transport stays dead, whatever happens next.
# harm: a transport that came back after a count went wrong would submit on sync objects that may still be signalled.
# catches: the fallthrough of ne_step returns NeBusy for a dead state (a later completion then makes it idle)
law ne_dead_stays_dead:
  for s: NeState
  for ev: NeEv
  {Bool.and(ne_is_dead(s), Bool.not(ne_is_dead(ne_step(s, ev)))) == False{} : Bool}

def ne_dead_stays_dead(s, ev):
  match s ev:
    case NeIdle{} NeSubmit{}:
      {==}
    case NeIdle{} NeDone{}:
      {==}
    case NeIdle{} NeTimeout{}:
      {==}
    case NeIdle{} NeOver{}:
      {==}
    case NeIdle{} NeFault{}:
      {==}
    case NeIdle{} NeSuspect{}:
      {==}
    case NeBusy{} NeSubmit{}:
      {==}
    case NeBusy{} NeDone{}:
      {==}
    case NeBusy{} NeTimeout{}:
      {==}
    case NeBusy{} NeOver{}:
      {==}
    case NeBusy{} NeFault{}:
      {==}
    case NeBusy{} NeSuspect{}:
      {==}
    case NeDeadQuiet{} NeSubmit{}:
      {==}
    case NeDeadQuiet{} NeDone{}:
      {==}
    case NeDeadQuiet{} NeTimeout{}:
      {==}
    case NeDeadQuiet{} NeOver{}:
      {==}
    case NeDeadQuiet{} NeFault{}:
      {==}
    case NeDeadQuiet{} NeSuspect{}:
      {==}
    case NeDeadLive{} NeSubmit{}:
      {==}
    case NeDeadLive{} NeDone{}:
      {==}
    case NeDeadLive{} NeTimeout{}:
      {==}
    case NeDeadLive{} NeOver{}:
      {==}
    case NeDeadLive{} NeFault{}:
      {==}
    case NeDeadLive{} NeSuspect{}:
      {==}

# promise: a submission in flight that gets anything but its completion ends the transport.
# harm: a transport left busy after a timeout would become usable again when a late completion is seen.
# catches: NeBusy + NeTimeout stays NeBusy
law ne_busy_dies_without_done:
  for ev: NeEv
  {Bool.and(Bool.not(ne_is_done(ev)), Bool.not(ne_is_dead(ne_step(NeBusy{}, ev)))) == False{} : Bool}

def ne_busy_dies_without_done(ev):
  match ev:
    case NeSubmit{}:
      {==}
    case NeDone{}:
      {==}
    case NeTimeout{}:
      {==}
    case NeOver{}:
      {==}
    case NeFault{}:
      {==}
    case NeSuspect{}:
      {==}

# promise: only the event that leaves a busy transport usable counts as a completion.
# harm: a timeout taken for a completion would let the next submission go out while the last may still run.
# catches: ne_is_done is True for NeTimeout
law ne_done_event_completes:
  for ev: NeEv
  {Bool.and(ne_is_done(ev), Bool.not(ne_may_submit(ne_step(NeBusy{}, ev)))) == False{} : Bool}

def ne_done_event_completes(ev):
  match ev:
    case NeSubmit{}:
      {==}
    case NeDone{}:
      {==}
    case NeTimeout{}:
      {==}
    case NeOver{}:
      {==}
    case NeFault{}:
      {==}
    case NeSuspect{}:
      {==}

# promise: once the transport is dead nothing is ever submitted on it again.
# harm: a submission after a count went wrong could complete on signals of the earlier one, and the prefill would read rows that are not written.
# catches: NeDeadQuiet + NeDone goes back to NeIdle
law ne_dead_never_submits:
  for s: NeState
  for ev: NeEv
  {Bool.and(ne_is_dead(s), ne_may_submit(ne_step(s, ev))) == False{} : Bool}

def ne_dead_never_submits(s, ev):
  match s ev:
    case NeIdle{} NeSubmit{}:
      {==}
    case NeIdle{} NeDone{}:
      {==}
    case NeIdle{} NeTimeout{}:
      {==}
    case NeIdle{} NeOver{}:
      {==}
    case NeIdle{} NeFault{}:
      {==}
    case NeIdle{} NeSuspect{}:
      {==}
    case NeBusy{} NeSubmit{}:
      {==}
    case NeBusy{} NeDone{}:
      {==}
    case NeBusy{} NeTimeout{}:
      {==}
    case NeBusy{} NeOver{}:
      {==}
    case NeBusy{} NeFault{}:
      {==}
    case NeBusy{} NeSuspect{}:
      {==}
    case NeDeadQuiet{} NeSubmit{}:
      {==}
    case NeDeadQuiet{} NeDone{}:
      {==}
    case NeDeadQuiet{} NeTimeout{}:
      {==}
    case NeDeadQuiet{} NeOver{}:
      {==}
    case NeDeadQuiet{} NeFault{}:
      {==}
    case NeDeadQuiet{} NeSuspect{}:
      {==}
    case NeDeadLive{} NeSubmit{}:
      {==}
    case NeDeadLive{} NeDone{}:
      {==}
    case NeDeadLive{} NeTimeout{}:
      {==}
    case NeDeadLive{} NeOver{}:
      {==}
    case NeDeadLive{} NeFault{}:
      {==}
    case NeDeadLive{} NeSuspect{}:
      {==}

# promise: a submission may go out only on a transport whose last step was a submission that completed.
# harm: a second submission while one is in flight, or after a timeout, would count on a sync object that is still being signalled.
# catches: NeBusy + NeTimeout goes to NeIdle
law ne_submit_only_after_done:
  for s: NeState
  for ev: NeEv
  {Bool.and(ne_may_submit(ne_step(s, ev)), Bool.not(ne_is_done(ev))) == False{} : Bool}

def ne_submit_only_after_done(s, ev):
  match s ev:
    case NeIdle{} NeSubmit{}:
      {==}
    case NeIdle{} NeDone{}:
      {==}
    case NeIdle{} NeTimeout{}:
      {==}
    case NeIdle{} NeOver{}:
      {==}
    case NeIdle{} NeFault{}:
      {==}
    case NeIdle{} NeSuspect{}:
      {==}
    case NeBusy{} NeSubmit{}:
      {==}
    case NeBusy{} NeDone{}:
      {==}
    case NeBusy{} NeTimeout{}:
      {==}
    case NeBusy{} NeOver{}:
      {==}
    case NeBusy{} NeFault{}:
      {==}
    case NeBusy{} NeSuspect{}:
      {==}
    case NeDeadQuiet{} NeSubmit{}:
      {==}
    case NeDeadQuiet{} NeDone{}:
      {==}
    case NeDeadQuiet{} NeTimeout{}:
      {==}
    case NeDeadQuiet{} NeOver{}:
      {==}
    case NeDeadQuiet{} NeFault{}:
      {==}
    case NeDeadQuiet{} NeSuspect{}:
      {==}
    case NeDeadLive{} NeSubmit{}:
      {==}
    case NeDeadLive{} NeDone{}:
      {==}
    case NeDeadLive{} NeTimeout{}:
      {==}
    case NeDeadLive{} NeOver{}:
      {==}
    case NeDeadLive{} NeFault{}:
      {==}
    case NeDeadLive{} NeSuspect{}:
      {==}

# promise: while a submission is in flight, the memory it reads and writes may be freed only after it completed.
# harm: freeing a buffer a running copy still writes faults the device's memory unit and resets the card.
# catches: NeBusy + NeTimeout goes to NeDeadQuiet
law ne_busy_freed_only_after_done:
  for ev: NeEv
  {Bool.and(ne_may_free(ne_step(NeBusy{}, ev)), Bool.not(ne_is_done(ev))) == False{} : Bool}

def ne_busy_freed_only_after_done(ev):
  match ev:
    case NeSubmit{}:
      {==}
    case NeDone{}:
      {==}
    case NeTimeout{}:
      {==}
    case NeOver{}:
      {==}
    case NeFault{}:
      {==}
    case NeSuspect{}:
      {==}

# promise: a transport that died with a command possibly running never lets its memory be freed, whatever happens next.
# harm: a late completion or a second timeout would be taken as leave to free buffers a copy may still write.
# catches: NeDeadLive + NeDone goes to NeDeadQuiet
law ne_live_dead_never_freed:
  for ev: NeEv
  {ne_may_free(ne_step(NeDeadLive{}, ev)) == False{} : Bool}

def ne_live_dead_never_freed(ev):
  match ev:
    case NeSubmit{}:
      {==}
    case NeDone{}:
      {==}
    case NeTimeout{}:
      {==}
    case NeOver{}:
      {==}
    case NeFault{}:
      {==}
    case NeSuspect{}:
      {==}

# promise: while a submission is in flight, the memory it reads and writes is never freed.
# harm: a device that is dropped in the middle of a copy would free buffers the engines are writing.
# catches: ne_may_free is True for NeBusy
law ne_busy_never_freed:
  for +x: Nat
  {ne_may_free(ne_step(NeIdle{}, NeSubmit{})) == False{} : Bool}

def ne_busy_never_freed(x):
  {==}

# promise: after evidence that a command did not behave as counted, the transport is dead and its memory is never free to release, whatever state it was in.
# harm: a copy that signalled late or wrote wrong bytes may still be running; freeing or reusing device memory under it corrupts rows or faults the card.
# catches: NeIdle + NeSuspect goes to NeBusy (a later completion then makes the transport usable and its memory free again)
law ne_suspect_keeps_memory:
  for s: NeState
  {Bool.or(ne_may_free(ne_step(s, NeSuspect{})), Bool.not(ne_is_dead(ne_step(s, NeSuspect{})))) == False{} : Bool}

def ne_suspect_keeps_memory(s):
  match s:
    case NeIdle{}:
      {==}
    case NeBusy{}:
      {==}
    case NeDeadQuiet{}:
      {==}
    case NeDeadLive{}:
      {==}

# promise: a transport that failed with nothing in flight is dead.
# catches: ne_is_dead is False for NeDeadQuiet (a later completion could then make it idle without any law noticing)
law ne_quiet_is_dead:
  for +x: Nat
  {ne_is_dead(ne_step(NeIdle{}, NeFault{})) == True{} : Bool}

def ne_quiet_is_dead(x):
  {==}

# promise: a submission that completed leaves the transport usable and its memory free to release.
# catches: NeBusy + NeDone goes to NeDeadQuiet, so that the transport copies once
law ne_done_leaves_usable:
  for +x: Nat
  {Bool.and(ne_may_submit(ne_step(ne_step(NeIdle{}, NeSubmit{}), NeDone{})), ne_may_free(ne_step(ne_step(NeIdle{}, NeSubmit{}), NeDone{}))) == True{} : Bool}

def ne_done_leaves_usable(x):
  {==}

# promise: a transport that failed with nothing in flight may release its memory.
# catches: NeIdle + NeFault goes to NeDeadLive, so that a failed open keeps the device from ever freeing its buffers
law ne_quiet_dead_freed:
  for +x: Nat
  {ne_may_free(ne_step(NeIdle{}, NeFault{})) == True{} : Bool}

def ne_quiet_dead_freed(x):
  {==}
