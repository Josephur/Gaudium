# Verified eager decode-step chunk selection before HBM sealing.
# Decides which chunk counts `nch` in `1..=top_chunks` are eagerly compiled/loaded at startup
# so HBM planning always observes the first chunk and the top chunk (maximum workspace and
# persistent tensor layout), never selects out-of-range chunks, and covers every valid chunk
# when `compile_all` is set (`--build-cache` / `--compile-only`).

import Base
import nat_lemmas.bend as L
import lemmas.bend as G

def se_and_and_false_l(a: Bool, b: Bool, c: Bool, hb: {b == False{} : Bool}) -> {Bool.and(Bool.and(a, b), c) == False{} : Bool}:
  %Equal.sym(Bool, b, False{}, hb) : {Bool.and(Bool.and(a, _), c) == False{} : Bool}
  %Equal.sym(Bool, Bool.and(a, False{}), False{}, G.g_bool_and_false_r(a)) : {Bool.and(_, c) == False{} : Bool}
  {==}

def se_all_flag(compile_all: Bool, small_all: Bool, +top_chunks: Nat) -> Bool:
  Bool.or(compile_all, Bool.and(small_all, Nat.is_le(top_chunks, 8n)))

def se_chunk_body(+nch: Nat, +top_chunks: Nat, compile_all: Bool, small_all: Bool) -> Bool:
  Bool.or(
    se_all_flag(compile_all, small_all, top_chunks),
    Bool.or(Nat.is_eq(nch, 1n), Nat.is_eq(nch, top_chunks))
  )

def step_chunk_eager(+nch: Nat, +top_chunks: Nat, compile_all: Bool, small_all: Bool) -> Bool:
  Bool.and(
    Bool.and(Nat.is_le(1n, nch), Nat.is_le(nch, top_chunks)),
    se_chunk_body(nch, top_chunks, compile_all, small_all)
  )

# promise: Chunk count 0 is never eagerly selected.
# catches: Drop the lower-bound check Nat.is_le(1n, nch).
law step_eager_zero_refused:
  for +top: Nat for ca: Bool for sa: Bool
  {step_chunk_eager(0n, top, ca, sa) == False{} : Bool}

def step_eager_zero_refused(top, ca, sa):
  {==}

# promise: No chunk count past top_chunks is ever eagerly selected.
# catches: Drop the upper-bound check Nat.is_le(nch, top_chunks).
law step_eager_above_top_refused:
  for +top: Nat for +extra: Nat for ca: Bool for sa: Bool
  {step_chunk_eager(Nat.add(top, 1n+extra), top, ca, sa) == False{} : Bool}

def step_eager_above_top_refused(top, extra, ca, sa):
  +nch = Nat.add(top, 1n+extra)
  se_and_and_false_l(
    Nat.is_le(1n, nch),
    Nat.is_le(nch, top),
    se_chunk_body(nch, top, ca, sa),
    G.g_nat_le_add_succ_false(top, extra)
  )

# promise: Every non-empty chunk range eagerly selects chunk 1.
# catches: Omit Nat.is_eq(nch, 1n) from the eager endpoint set.
law step_eager_includes_first:
  for +rem: Nat for ca: Bool for sa: Bool
  {step_chunk_eager(1n, 1n+rem, ca, sa) == True{} : Bool}

def step_eager_includes_first(rem, ca, sa):
  %Equal.sym(Bool, Nat.is_le(0n, rem), True{}, L.nat_le_zero(rem)) : {Bool.and(_, Bool.or(se_all_flag(ca, sa, 1n+rem), True{})) == True{} : Bool}
  %Equal.sym(Bool, Bool.or(se_all_flag(ca, sa, 1n+rem), True{}), True{}, G.g_bool_or_true_r(se_all_flag(ca, sa, 1n+rem))) : {_ == True{} : Bool}
  {==}

# promise: Every non-empty chunk range eagerly selects its top chunk for HBM workspace and layout planning.
# catches: Omit Nat.is_eq(nch, top_chunks) from the eager endpoint set.
law step_eager_includes_top:
  for +rem: Nat for ca: Bool for sa: Bool
  {step_chunk_eager(1n+rem, 1n+rem, ca, sa) == True{} : Bool}

def step_eager_includes_top(rem, ca, sa):
  %Equal.sym(Bool, Nat.is_le(0n, rem), True{}, L.nat_le_zero(rem)) : {Bool.and(Bool.and(_, Nat.is_le(rem, rem)), Bool.or(se_all_flag(ca, sa, 1n+rem), Bool.or(Nat.is_eq(rem, 0n), Nat.is_eq(rem, rem)))) == True{} : Bool}
  %Equal.sym(Bool, Nat.is_le(rem, rem), True{}, L.nat_le_refl(rem)) : {Bool.and(_, Bool.or(se_all_flag(ca, sa, 1n+rem), Bool.or(Nat.is_eq(rem, 0n), Nat.is_eq(rem, rem)))) == True{} : Bool}
  %Equal.sym(Bool, Nat.is_eq(rem, rem), True{}, G.g_nat_eq_refl(rem)) : {Bool.or(se_all_flag(ca, sa, 1n+rem), Bool.or(Nat.is_eq(rem, 0n), _)) == True{} : Bool}
  %Equal.sym(Bool, Bool.or(Nat.is_eq(rem, 0n), True{}), True{}, G.g_bool_or_true_r(Nat.is_eq(rem, 0n))) : {Bool.or(se_all_flag(ca, sa, 1n+rem), _) == True{} : Bool}
  %Equal.sym(Bool, Bool.or(se_all_flag(ca, sa, 1n+rem), True{}), True{}, G.g_bool_or_true_r(se_all_flag(ca, sa, 1n+rem))) : {_ == True{} : Bool}
  {==}

def se_le_add_r(+a: Nat, +b: Nat) -> {Nat.is_le(a, Nat.add(a, b)) == True{} : Bool}:
  match a:
    case 0n: L.nat_le_zero(b)
    case 1n+ap:
      se_le_add_r(ap, b)

# promise: When compile_all is set, every valid chunk count from 1 to top_chunks is eagerly selected.
# catches: Ignore compile_all so --build-cache skips intermediate chunks.
law step_eager_compile_all_covers_range:
  for +k: Nat for +extra: Nat for sa: Bool
  {step_chunk_eager(1n+k, Nat.add(1n+k, extra), True{}, sa) == True{} : Bool}

def step_eager_compile_all_covers_range(k, extra, sa):
  %Equal.sym(Bool, Nat.is_le(0n, k), True{}, L.nat_le_zero(k)) : {Bool.and(Bool.and(_, Nat.is_le(k, Nat.add(k, extra))), True{}) == True{} : Bool}
  %Equal.sym(Bool, Nat.is_le(k, Nat.add(k, extra)), True{}, se_le_add_r(k, extra)) : {Bool.and(_, True{}) == True{} : Bool}
  {==}
