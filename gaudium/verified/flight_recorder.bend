import Base
import nat_lemmas.bend as L
import lemmas.bend as G

# Host-side flight recorder (`--flight-recorder <file>`): bounds of what it reads and writes.
#
# The recorder maps one sync-object block of the device read-only and reads single objects of
# it; it writes what it sees as fixed-size records into a ring inside a file-backed mapping (a
# header, then the ring). Its decisions that can touch memory are here:
#   - which object of a mapped block may be read, and at which byte offset (`fr_obj_offset`,
#     `fr_obj_readable`): an object is read only when its whole word lies inside the block size
#     the driver reported;
#   - how many records the ring holds in its region of the file (`fr_rec_capacity`), whether the
#     ring can be used at all (`fr_ring_usable`), the slot the n-th record goes to
#     (`fr_rec_slot`), and the byte offset of a slot in the file (`fr_rec_offset`, with
#     `fr_file_bytes` the size of the file the shell creates).
# Which objects are worth reading (the runtime's pools), how often, and how a value change is
# turned into a record are telemetry that decides nothing else; they live in Rust with tests.

# ============================================================================
# 1. Helper lemmas (erased before Rust codegen)
# ============================================================================

def fr_lt_not_ge.dec(+a: Nat, +b: Nat, lt: {Nat.is_lt(a, b) == True{} : Bool}, v: Bool, e: {v == Nat.is_le(b, a) : Bool}) -> {Nat.is_le(b, a) == False{} : Bool}:
  match v:
    case False{}:
      Equal.sym(Bool, False{}, Nat.is_le(b, a), e)
    case True{}:
      Empty.absurd({Nat.is_le(b, a) == False{} : Bool}, L.nat_lt_not_le(a, b, lt, Equal.sym(Bool, True{}, Nat.is_le(b, a), e)))

# `a < b` means `b <= a` is false.
def fr_lt_not_ge(+a: Nat, +b: Nat, lt: {Nat.is_lt(a, b) == True{} : Bool}) -> {Nat.is_le(b, a) == False{} : Bool}:
  fr_lt_not_ge.dec(a, b, lt, Nat.is_le(b, a), {==})

def fr_end_eq.cong(+h: Nat, +s: Nat, +q: Nat) -> {Nat.add(h, Nat.add(q, Nat.mul(s, q))) == Nat.add(h, Nat.add(Nat.mul(s, q), q)) : Nat}:
  %L.nat_add_comm(q, Nat.mul(s, q)) : {Nat.add(h, Nat.add(q, Nat.mul(s, q))) == Nat.add(h, _) : Nat}
  {==}

# `h + s * q + q` is `h + (1 + s) * q`.
def fr_end_eq(+h: Nat, +s: Nat, +q: Nat) -> {Nat.add(h, Nat.mul(1n+s, q)) == Nat.add(Nat.add(h, Nat.mul(s, q)), q) : Nat}:
  Equal.trans(Nat, Nat.add(h, Nat.add(q, Nat.mul(s, q))), Nat.add(h, Nat.add(Nat.mul(s, q), q)), Nat.add(Nat.add(h, Nat.mul(s, q)), q), fr_end_eq.cong(h, s, q), Equal.sym(Nat, Nat.add(Nat.add(h, Nat.mul(s, q)), q), Nat.add(h, Nat.add(Nat.mul(s, q), q)), L.nat_add_assoc(h, Nat.mul(s, q), q)))

# ============================================================================
# 2. Rules
# ============================================================================

# `len` bytes starting at `off` lie inside a buffer of `size` bytes.
def fr_span_ok(+off: Nat, +len: Nat, +size: Nat) -> Bool:
  Bool.and(Nat.is_le(off, size), Nat.is_le(len, Nat.sub(size, off)))

# Byte offset of sync object `obj` in its block, objects being `word` bytes each.
def fr_obj_offset(obj: Nat, +word: Nat) -> Nat:
  Nat.mul(obj, word)

# Object `obj` may be read from a mapped block of `size` bytes: its whole word lies inside.
def fr_obj_readable(+obj: Nat, +word: Nat, +size: Nat) -> Bool:
  fr_span_ok(fr_obj_offset(obj, word), word, size)

# Records of `rec` bytes the ring holds in a region of `region` bytes (none when `rec` is 0).
def fr_rec_capacity(+region: Nat, +rec: Nat) -> Nat:
  Nat.div(region, rec)

# A ring of `cap` records can take records.
def fr_ring_usable(+cap: Nat) -> Bool:
  Nat.is_gt(cap, 0n)

# The slot the n-th record written goes to: the ring wraps, the oldest records are overwritten.
def fr_rec_slot(+n: Nat, +cap: Nat) -> Nat:
  Nat.mod(n, cap)

# Size of the record file: a header of `hdr` bytes, then the ring's region.
def fr_file_bytes(hdr: Nat, region: Nat) -> Nat:
  Nat.add(hdr, region)

# Byte offset in the file of ring slot `slot` (records of `rec` bytes after a header of `hdr`).
def fr_rec_offset(hdr: Nat, slot: Nat, +rec: Nat) -> Nat:
  Nat.add(hdr, Nat.mul(slot, rec))

# ============================================================================
# 3. Laws
# ============================================================================

# promise: an object the recorder may read never has a byte of its word past the end of the mapped block.
# harm: a read past the driver's block could fault the process or read another device block.
# catches: fr_obj_readable checks only that the offset is inside the block, not the whole word
law fr_obj_within:
  for +o: Nat
  for +w: Nat
  for +s: Nat
  {Bool.and(fr_obj_readable(o, w, s), Nat.is_lt(s, Nat.add(fr_obj_offset(o, w), w))) == False{} : Bool}

def fr_obj_within(o, w, s):
  G.g_span_fit(Nat.mul(o, w), w, s, Nat.is_le(Nat.mul(o, w), s), {==}, Nat.is_le(w, Nat.sub(s, Nat.mul(o, w))), {==})

# promise: an object of a non-empty word whose word ends inside the block is readable.
# catches: fr_obj_readable refuses every object (constant False), so the recorder never reads anything
law fr_obj_readable_fits:
  for +o: Nat
  for +wp: Nat
  for +x: Nat
  {fr_obj_readable(o, 1n+wp, Nat.add(fr_obj_offset(o, 1n+wp), Nat.add(1n+wp, x))) == True{} : Bool}

def fr_obj_readable_fits(o, wp, x):
  G.g_bool_and_tt(Nat.is_le(Nat.mul(o, 1n+wp), Nat.add(Nat.mul(o, 1n+wp), Nat.add(1n+wp, x))), Nat.is_le(1n+wp, Nat.sub(Nat.add(Nat.mul(o, 1n+wp), Nat.add(1n+wp, x)), Nat.mul(o, 1n+wp))), L.nat_add_le_r(Nat.mul(o, 1n+wp), Nat.add(1n+wp, x)), L.nat_le_subst_r(1n+wp, Nat.add(1n+wp, x), Nat.sub(Nat.add(Nat.mul(o, 1n+wp), Nat.add(1n+wp, x)), Nat.mul(o, 1n+wp)), Equal.sym(Nat, Nat.sub(Nat.add(Nat.mul(o, 1n+wp), Nat.add(1n+wp, x)), Nat.mul(o, 1n+wp)), Nat.add(1n+wp, x), L.nat_add_sub_cancel_l(Nat.mul(o, 1n+wp), Nat.add(1n+wp, x))), L.nat_add_le_r(1n+wp, x)))

# promise: the ring's records together never need more bytes than its region holds.
# harm: the last records would be written past the end of the file mapping.
# catches: capacity rounded up (Nat.div(Nat.add(region, Nat.sub(rec, 1n)), rec)) instead of down
law fr_ring_within:
  for +r: Nat
  for +rp: Nat
  {Nat.is_lt(r, Nat.mul(fr_rec_capacity(r, 1n+rp), 1n+rp)) == False{} : Bool}

def fr_ring_within(r, rp):
  L.nat_le_lt_false(r, Nat.mul(Nat.div(r, 1n+rp), 1n+rp), L.nat_align_down_le(r, rp))

def fr_le1_gt0(+d: Nat, h: {Nat.is_le(1n, d) == True{} : Bool}) -> {Nat.is_gt(d, 0n) == True{} : Bool}:
  match d:
    case 0n:
      L.bool_absurd({Nat.is_gt(0n, 0n) == True{} : Bool}, h)
    case 1n+dp:
      {==}

# promise: a region with room for one record gives a usable ring.
# catches: capacity one short (Nat.sub(Nat.div(region, rec), 1n)), which leaves a one-record region unusable
law fr_ring_holds_one:
  for +rp: Nat
  for +x: Nat
  {fr_ring_usable(fr_rec_capacity(Nat.add(1n+rp, x), 1n+rp)) == True{} : Bool}

def fr_one_fits(+rp: Nat, +x: Nat) -> {Nat.is_le(1n, Nat.div(Nat.add(1n+rp, x), 1n+rp)) == True{} : Bool}:
  %L.nat_add_zero_r(1n+rp) : {Nat.is_le(1n, Nat.div(Nat.add(_, x), 1n+rp)) == True{} : Bool}
  G.g_div_mul_add_ge(1n, rp, x)

def fr_ring_holds_one(rp, x):
  fr_le1_gt0(Nat.div(Nat.add(1n+rp, x), 1n+rp), fr_one_fits(rp, x))

# promise: when the ring is usable, the slot of every record written lies inside the ring.
# harm: a record written past the ring's last slot would land outside the file mapping.
# catches: the slot is the record count itself (no wrap)
law fr_slot_within:
  for +n: Nat
  for +c: Nat
  {Bool.and(fr_ring_usable(c), Nat.is_le(c, fr_rec_slot(n, c))) == False{} : Bool}

def fr_slot_within(n, c):
  match c:
    case 0n:
      {==}
    case 1n+cp:
      fr_lt_not_ge(Nat.mod(n, 1n+cp), 1n+cp, L.nat_mod_lt(n, cp))

# promise: a ring with at least one record is usable.
# catches: fr_ring_usable refuses every ring (constant False), so nothing is ever recorded
law fr_ring_usable_some:
  for +c: Nat
  {fr_ring_usable(1n+c) == True{} : Bool}

def fr_ring_usable_some(c):
  {==}

# promise: a slot inside the ring's capacity has every byte of its record inside the record file.
# harm: a record written at a slot's offset could run past the end of the file mapping.
# catches: fr_file_bytes leaves out the header (the region alone), so the last slots end past the file
law fr_rec_inside:
  for +s: Nat
  for +r: Nat
  for +h: Nat
  for +rp: Nat
  {Bool.and(Nat.is_lt(s, fr_rec_capacity(r, 1n+rp)), Nat.is_lt(fr_file_bytes(h, r), Nat.add(fr_rec_offset(h, s, 1n+rp), 1n+rp))) == False{} : Bool}

def fr_rec_inside.dec(+s: Nat, +r: Nat, +h: Nat, +rp: Nat, b: Bool, e: {b == Nat.is_lt(s, Nat.div(r, 1n+rp)) : Bool}) -> {Bool.and(b, Nat.is_lt(Nat.add(h, r), Nat.add(Nat.add(h, Nat.mul(s, 1n+rp)), 1n+rp))) == False{} : Bool}:
  match b:
    case False{}:
      {==}
    case True{}:
      +lt = Equal.sym(Bool, True{}, Nat.is_lt(s, Nat.div(r, 1n+rp)), e)
      +le1 = G.g_nat_lt_succ_le(s, Nat.div(r, 1n+rp), lt)
      +le2 = L.nat_mul_le_mono_r(1n+s, Nat.div(r, 1n+rp), 1n+rp, le1)
      +le3 = L.nat_le_trans(Nat.mul(1n+s, 1n+rp), Nat.mul(Nat.div(r, 1n+rp), 1n+rp), r, le2, L.nat_align_down_le(r, rp))
      +le4 = L.nat_add_le_mono(h, h, Nat.mul(1n+s, 1n+rp), r, L.nat_le_refl(h), le3)
      %fr_end_eq(h, s, 1n+rp) : {Nat.is_lt(Nat.add(h, r), _) == False{} : Bool}
      L.nat_le_lt_false(Nat.add(h, r), Nat.add(h, Nat.mul(1n+s, 1n+rp)), le4)

def fr_rec_inside(s, r, h, rp):
  fr_rec_inside.dec(s, r, h, rp, Nat.is_lt(s, Nat.div(r, 1n+rp)), {==})

# promise: the byte offset of an object is a whole number of words into the block.
# harm: an unaligned word read of a device register could fault or read two objects at once.
# catches: fr_obj_offset off by one (Nat.add(Nat.mul(obj, word), 1n))
law fr_obj_aligned:
  for +o: Nat
  for +wp: Nat
  {Nat.mod(fr_obj_offset(o, 1n+wp), 1n+wp) == 0n : Nat}

def fr_obj_aligned(o, wp):
  L.nat_mod_mul(o, wp)

# promise: the words of two consecutive objects never overlap.
# catches: fr_obj_offset adds the word size instead of multiplying (Nat.add(obj, word))
law fr_obj_disjoint:
  for +o: Nat
  for +w: Nat
  {Nat.is_le(Nat.add(fr_obj_offset(o, w), w), fr_obj_offset(1n+o, w)) == True{} : Bool}

def fr_obj_disjoint(o, w):
  L.nat_le_subst_r(Nat.add(Nat.mul(o, w), w), Nat.add(Nat.mul(o, w), w), Nat.add(w, Nat.mul(o, w)), L.nat_add_comm(Nat.mul(o, w), w), L.nat_le_refl(Nat.add(Nat.mul(o, w), w)))

# promise: a record never starts inside the file's header.
# harm: records written over the header would destroy the state, count and capacity a reader needs.
# catches: fr_rec_offset leaves out the header (Nat.mul(slot, rec) alone)
law fr_rec_after_header:
  for +h: Nat
  for +s: Nat
  for +r: Nat
  {Nat.is_le(h, fr_rec_offset(h, s, r)) == True{} : Bool}

def fr_rec_after_header(h, s, r):
  L.nat_add_le_r(h, Nat.mul(s, r))

# promise: the records of two consecutive slots never overlap.
# catches: fr_rec_offset ignores the slot (returns the header size for every slot)
law fr_rec_disjoint:
  for +h: Nat
  for +s: Nat
  for +r: Nat
  {Nat.is_le(Nat.add(fr_rec_offset(h, s, r), r), fr_rec_offset(h, 1n+s, r)) == True{} : Bool}

def fr_rec_disjoint(h, s, r):
  L.nat_le_subst_r(Nat.add(Nat.add(h, Nat.mul(s, r)), r), Nat.add(Nat.add(h, Nat.mul(s, r)), r), Nat.add(h, Nat.mul(1n+s, r)), Equal.sym(Nat, Nat.add(h, Nat.mul(1n+s, r)), Nat.add(Nat.add(h, Nat.mul(s, r)), r), fr_end_eq(h, s, r)), L.nat_le_refl(Nat.add(Nat.add(h, Nat.mul(s, r)), r)))

# promise: with a header that is a whole number of records, every record starts on a record boundary.
# harm: a record written at an unaligned offset is an unaligned store of its 8-byte time.
# catches: fr_rec_offset off by one (Nat.add(Nat.add(hdr, Nat.mul(slot, rec)), 1n))
law fr_rec_aligned:
  for +k: Nat
  for +s: Nat
  for +rp: Nat
  {Nat.mod(fr_rec_offset(Nat.mul(k, 1n+rp), s, 1n+rp), 1n+rp) == 0n : Nat}

def fr_rec_aligned(k, s, rp):
  %L.nat_mul_add_dist_r(k, s, 1n+rp) : {Nat.mod(_, 1n+rp) == 0n : Nat}
  L.nat_mod_mul(Nat.add(k, s), rp)

def fr_slot_in_order.dec(+n: Nat, +cp: Nat, b: Bool, e: {b == Nat.is_lt(n, 1n+cp) : Bool}) -> {Bool.and(b, Nat.is_ne(Nat.mod(n, 1n+cp), n)) == False{} : Bool}:
  match b:
    case False{}:
      {==}
    case True{}:
      %Equal.sym(Nat, Nat.mod(n, 1n+cp), n, L.nat_mod_small(n, cp, Equal.sym(Bool, True{}, Nat.is_lt(n, 1n+cp), e))) : {Bool.and(True{}, Nat.is_ne(_, n)) == False{} : Bool}
      %Equal.sym(Bool, Nat.is_eq(n, n), True{}, G.g_nat_eq_refl(n)) : {Bool.and(True{}, Bool.not(_)) == False{} : Bool}
      {==}

# promise: until the ring is full, the n-th record goes to slot n, so the ring keeps records in the order they were written.
# harm: a reader would put the records of a launch out of order, or lose some to a slot used twice.
# catches: the slot one short (Nat.sub(Nat.mod(n, cap), 1n)), which writes slot 0 twice
law fr_slot_in_order:
  for +n: Nat
  for +cp: Nat
  {Bool.and(Nat.is_lt(n, 1n+cp), Nat.is_ne(fr_rec_slot(n, 1n+cp), n)) == False{} : Bool}

def fr_slot_in_order(n, cp):
  fr_slot_in_order.dec(n, cp, Nat.is_lt(n, 1n+cp), {==})

def fr_wrap_eq.cong(+q: Nat, +b: Nat, +r: Nat, +n: Nat, e: {Nat.add(Nat.mul(q, b), r) == n : Nat}) -> {Nat.add(b, Nat.add(Nat.mul(q, b), r)) == Nat.add(b, n) : Nat}:
  %e : {Nat.add(b, Nat.add(Nat.mul(q, b), r)) == Nat.add(b, _) : Nat}
  {==}

# promise: a record a whole lap later goes to the same slot, so the ring keeps its order after it wraps.
# harm: after the first lap records would land in the wrong slots and a reader would put them out of order or lose some.
# catches: the slot stops at the last one after the first lap (Nat.min(n, Nat.sub(cap, 1n)))
law fr_slot_wraps:
  for +n: Nat
  for +cp: Nat
  {fr_rec_slot(Nat.add(n, 1n+cp), 1n+cp) == fr_rec_slot(n, 1n+cp) : Nat}

def fr_slot_wraps(n, cp):
  +b = {1n+cp : Nat}
  +q = Nat.div(n, b)
  +r = Nat.mod(n, b)
  +e1 = L.nat_div_mod_r(n, cp)
  +e2 = Equal.trans(Nat, Nat.add(Nat.add(b, Nat.mul(q, b)), r), Nat.add(b, Nat.add(Nat.mul(q, b), r)), Nat.add(b, n), L.nat_add_assoc(b, Nat.mul(q, b), r), fr_wrap_eq.cong(q, b, r, n, e1))
  +e3 = Equal.trans(Nat, Nat.add(Nat.add(b, Nat.mul(q, b)), r), Nat.add(b, n), Nat.add(n, b), e2, L.nat_add_comm(b, n))
  +m = L.nat_mod_split(1n+q, r, cp, L.nat_mod_lt(n, cp))
  %e3 : {Nat.mod(_, b) == r : Nat}
  m
