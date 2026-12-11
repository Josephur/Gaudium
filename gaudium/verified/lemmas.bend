# Shared project proof helpers beyond `nat_lemmas.bend` (AGENTS.md §4 item 6).
# Every definition here returns an equality type (`q=0`) and is erased before Rust codegen.

import Base
import nat_lemmas.bend as L

def g_nat_not_le_imp_lt(+a: Nat, +b: Nat, h: {Nat.is_le(a, b) == False{} : Bool}) -> {Nat.is_lt(b, a) == True{} : Bool}:
  match a b:
    case 0n 0n:
      L.bool_absurd_tf({Nat.is_lt(0n, 0n) == True{} : Bool}, h)
    case 0n 1n+bp:
      L.bool_absurd_tf({Nat.is_lt(1n+bp, 0n) == True{} : Bool}, h)
    case 1n+ap 0n:
      {==}
    case 1n+ap 1n+bp:
      g_nat_not_le_imp_lt(ap, bp, h)

def g_nat_lt_imp_succ_le(+b: Nat, +a: Nat, h: {Nat.is_lt(b, a) == True{} : Bool}) -> {Nat.is_le(Nat.add(b, 1n), a) == True{} : Bool}:
  match b a:
    case 0n 0n:
      L.bool_absurd({Nat.is_le(1n, 0n) == True{} : Bool}, h)
    case 0n 1n+ap:
      L.nat_le_zero(ap)
    case 1n+bp 0n:
      L.bool_absurd({Nat.is_le(Nat.add(1n+bp, 1n), 0n) == True{} : Bool}, h)
    case 1n+bp 1n+ap:
      g_nat_lt_imp_succ_le(bp, ap, h)

def g_nat_ceil_le_r(
  +n: Nat,
  +dp: Nat,
  +q: Nat,
  eqq: {q == Nat.div(Nat.add(n, dp), 1n+dp) : Nat},
  hadd1: {Nat.is_le(Nat.add(Nat.add(Nat.mul(q, 1n+dp), 1n), dp), Nat.add(n, dp)) == True{} : Bool}
) -> {Nat.is_le(Nat.add(Nat.mul(q, 1n+dp), 1n+dp), Nat.add(Nat.mul(q, 1n+dp), Nat.mod(Nat.add(n, dp), 1n+dp))) == True{} : Bool}:
  %L.nat_add_assoc(Nat.mul(q, 1n+dp), 1n, dp) : {Nat.is_le(_, Nat.add(Nat.mul(q, 1n+dp), Nat.mod(Nat.add(n, dp), 1n+dp))) == True{} : Bool}
  %Equal.sym(Nat, q, Nat.div(Nat.add(n, dp), 1n+dp), eqq) : {Nat.is_le(Nat.add(Nat.add(Nat.mul(q, 1n+dp), 1n), dp), Nat.add(Nat.mul(_, 1n+dp), Nat.mod(Nat.add(n, dp), 1n+dp))) == True{} : Bool}
  %Equal.sym(Nat, Nat.add(Nat.mul(Nat.div(Nat.add(n, dp), 1n+dp), 1n+dp), Nat.mod(Nat.add(n, dp), 1n+dp)), Nat.add(n, dp), L.nat_div_mod_r(Nat.add(n, dp), dp)) : {Nat.is_le(Nat.add(Nat.add(Nat.mul(q, 1n+dp), 1n), dp), _) == True{} : Bool}
  hadd1

def g_nat_ceil_le_aux(
  +n: Nat,
  +dp: Nat,
  +q: Nat,
  b: Bool,
  eb: {b == Nat.is_le(n, Nat.mul(q, 1n+dp)) : Bool},
  eqq: {q == Nat.div(Nat.add(n, dp), 1n+dp) : Nat}
) -> {Nat.is_le(n, Nat.mul(q, 1n+dp)) == True{} : Bool}:
  match b:
    case True{}:
      Equal.sym(Bool, True{}, Nat.is_le(n, Nat.mul(q, 1n+dp)), eb)
    case False{}:
      +x = Nat.mul(q, 1n+dp)
      +hlt = g_nat_not_le_imp_lt(n, x, Equal.sym(Bool, False{}, Nat.is_le(n, x), eb))
      +hsle = g_nat_lt_imp_succ_le(x, n, hlt)
      +hadd1 = L.nat_add_le_mono(Nat.add(x, 1n), n, dp, dp, hsle, L.nat_le_refl(dp))
      +hle_bad = g_nat_ceil_le_r(n, dp, q, eqq, hadd1)
      +hlt_bad = L.nat_add_lt_l(x, Nat.mod(Nat.add(n, dp), 1n+dp), 1n+dp, L.nat_mod_lt(Nat.add(n, dp), dp))
      Empty.absurd({Nat.is_le(n, x) == True{} : Bool}, L.nat_lt_not_le(Nat.add(x, Nat.mod(Nat.add(n, dp), 1n+dp)), Nat.add(x, 1n+dp), hlt_bad, hle_bad))

def g_nat_ceil_div_covers(+n: Nat, +dp: Nat) -> {Nat.is_le(n, Nat.mul(Nat.div(Nat.add(n, dp), 1n+dp), 1n+dp)) == True{} : Bool}:
  +q = Nat.div(Nat.add(n, dp), 1n+dp)
  g_nat_ceil_le_aux(n, dp, q, Nat.is_le(n, Nat.mul(q, 1n+dp)), {==}, {==})

def g_nat_le_add_succ_false(+m: Nat, +d: Nat) -> {Nat.is_le(Nat.add(m, 1n+d), m) == False{} : Bool}:
  match m:
    case 0n: {==}
    case 1n+mp:
      g_nat_le_add_succ_false(mp, d)

def g_nat_sub_le_self(+a: Nat, +b: Nat) -> {Nat.is_le(Nat.sub(a, b), a) == True{} : Bool}:
  match a b:
    case 0n _: {==}
    case 1n+ap 0n:
      L.nat_le_refl(1n+ap)
    case 1n+ap 1n+bp:
      L.nat_le_succ_r(Nat.sub(ap, bp), ap, g_nat_sub_le_self(ap, bp))

def g_nat_eq_refl(n: Nat) -> {Nat.is_eq(n, n) == True{} : Bool}:
  match n:
    case 0n: {==}
    case 1n+np:
      g_nat_eq_refl(np)

def g_nat_eq_add_succ_false(+n: Nat, +d: Nat) -> {Nat.is_eq(Nat.add(n, 1n+d), n) == False{} : Bool}:
  match n:
    case 0n: {==}
    case 1n+np:
      g_nat_eq_add_succ_false(np, d)

def g_nat_eq_succ_add_false(+n: Nat, +d: Nat) -> {Nat.is_eq(n, Nat.add(n, 1n+d)) == False{} : Bool}:
  match n:
    case 0n: {==}
    case 1n+np:
      g_nat_eq_succ_add_false(np, d)

def g_bool_and_false_r(b: Bool) -> {Bool.and(b, False{}) == False{} : Bool}:
  match b:
    case True{}: {==}
    case False{}: {==}

def g_bool_or_true_r(b: Bool) -> {Bool.or(b, True{}) == True{} : Bool}:
  match b:
    case True{}: {==}
    case False{}: {==}

# `Nat.max(a, b)` is at most any `c` that both `a` and `b` are at most (least upper bound).
def g_nat_max_le(
  a: Nat,
  b: Nat,
  c: Nat,
  ha: {Nat.is_le(a, c) == True{} : Bool},
  hb: {Nat.is_le(b, c) == True{} : Bool}
) -> {Nat.is_le(Nat.max(a, b), c) == True{} : Bool}:
  match a:
    case 0n:
      hb
    case 1n+ap:
      match b:
        case 0n:
          ha
        case 1n+bp:
          match c:
            case 0n:
              L.bool_absurd({Nat.is_le(Nat.max(1n+ap, 1n+bp), 0n) == True{} : Bool}, ha)
            case 1n+cp:
              g_nat_max_le(ap, bp, cp, ha, hb)

def g_nat_align_up_nz_sum(+x: Nat, +ap: Nat, +rem: Nat, erem: {rem == Nat.mod(x, 1n+ap) : Nat}, h_lt: {Nat.is_lt(rem, 1n+ap) == True{} : Bool}) -> {Nat.add(x, Nat.sub(1n+ap, rem)) == Nat.mul(1n+Nat.div(x, 1n+ap), 1n+ap) : Nat}:
  +q = Nat.div(x, 1n+ap)
  %L.nat_div_mod_r(x, ap) : {Nat.add(_, Nat.sub(1n+ap, rem)) == Nat.mul(1n+q, 1n+ap) : Nat}
  %erem : {Nat.add(Nat.add(Nat.mul(q, 1n+ap), _), Nat.sub(1n+ap, rem)) == Nat.mul(1n+q, 1n+ap) : Nat}
  %Equal.sym(Nat, Nat.add(Nat.add(Nat.mul(q, 1n+ap), rem), Nat.sub(1n+ap, rem)), Nat.add(Nat.mul(q, 1n+ap), Nat.add(rem, Nat.sub(1n+ap, rem))), L.nat_add_assoc(Nat.mul(q, 1n+ap), rem, Nat.sub(1n+ap, rem))) : {_ == Nat.mul(1n+q, 1n+ap) : Nat}
  %L.nat_add_comm(Nat.sub(1n+ap, rem), rem) : {Nat.add(Nat.mul(q, 1n+ap), _) == Nat.mul(1n+q, 1n+ap) : Nat}
  %Equal.sym(Nat, Nat.add(Nat.sub(1n+ap, rem), rem), 1n+ap, L.nat_sub_add_cancel(1n+ap, rem, L.nat_lt_imp_le(rem, 1n+ap, h_lt))) : {Nat.add(Nat.mul(q, 1n+ap), _) == Nat.mul(1n+q, 1n+ap) : Nat}
  L.nat_add_comm(Nat.mul(q, 1n+ap), 1n+ap)

def g_nat_max_one_succ(+x: Nat) -> {Nat.max(1n, 1n+x) == 1n+x : Nat}:
  match x:
    case 0n: {==}
    case 1n+_: {==}

# `Nat.min(a, b)` is at least any `c` that both `a` and `b` are at least (greatest lower bound).
def g_nat_le_min(+a: Nat, +b: Nat, +c: Nat, ha: {Nat.is_le(c, a) == True{} : Bool}, hb: {Nat.is_le(c, b) == True{} : Bool}) -> {Nat.is_le(c, Nat.min(a, b)) == True{} : Bool}:
  match a b:
    case 0n _:
      ha
    case 1n+ap 0n:
      hb
    case 1n+ap 1n+bp:
      match c:
        case 0n:
          {==}
        case 1n+cp:
          g_nat_le_min(ap, bp, cp, ha, hb)

# A proof of `m < 0` proves anything.
def g_nat_lt_zero_absurd(-A: Type, +m: Nat, +h: {Nat.is_lt(m, 0n) == True{} : Bool}) -> A:
  match m:
    case 0n:
      L.bool_absurd(A, h)
    case 1n+mp:
      L.bool_absurd(A, h)

# `Nat.is_eq(a, b)` is True only when `a == b`.
def g_nat_eq_of_is_eq(+a: Nat, +b: Nat, +h: {Nat.is_eq(a, b) == True{} : Bool}) -> {a == b : Nat}:
  match a b:
    case 0n 0n:
      {==}
    case 0n 1n+bp:
      L.bool_absurd({0n == 1n+bp : Nat}, h)
    case 1n+ap 0n:
      L.bool_absurd({1n+ap == 0n : Nat}, h)
    case 1n+ap 1n+bp:
      %g_nat_eq_of_is_eq(ap, bp, h) : {1n+ap == 1n+_ : Nat}
      {==}

# `a + e < a` never holds.
def g_nat_lt_add_r_false(+a: Nat, e: Nat) -> {Nat.is_lt(Nat.add(a, e), a) == False{} : Bool}:
  match a:
    case 0n:
      match e:
        case 0n: {==}
        case 1n+_: {==}
    case 1n+ap:
      g_nat_lt_add_r_false(ap, e)

# `n < n + 1 + d` always holds.
def g_nat_lt_add_succ(+n: Nat, d: Nat) -> {Nat.is_lt(n, Nat.add(n, 1n+d)) == True{} : Bool}:
  match n:
    case 0n: {==}
    case 1n+np:
      g_nat_lt_add_succ(np, d)

# `n < n` never holds.
def g_nat_lt_irrefl(+n: Nat) -> {Nat.is_lt(n, n) == False{} : Bool}:
  match n:
    case 0n: {==}
    case 1n+np:
      g_nat_lt_irrefl(np)

# `min(b, k) <= min(b, k + j)`: the smaller of b and k grows with k.
def g_nat_min_le_mono_r(+b: Nat, +k: Nat, j: Nat) -> {Nat.is_le(Nat.min(b, k), Nat.min(b, Nat.add(k, j))) == True{} : Bool}:
  match b k:
    case 0n _:
      L.nat_le_zero(0n)
    case 1n+bp 0n:
      L.nat_le_zero(Nat.min(1n+bp, j))
    case 1n+bp 1n+kp:
      g_nat_min_le_mono_r(bp, kp, j)

# `off <= size` and `len <= size - off` keep `off + len` within `size` (a span check).
def g_span_fit(+o: Nat, +l: Nat, +s: Nat, b1: Bool, e1: {Nat.is_le(o, s) == b1 : Bool}, b2: Bool, e2: {Nat.is_le(l, Nat.sub(s, o)) == b2 : Bool}) -> {Bool.and(Bool.and(b1, b2), Nat.is_lt(s, Nat.add(o, l))) == False{} : Bool}:
  match b1:
    case False{}:
      {==}
    case True{}:
      match b2:
        case False{}:
          {==}
        case True{}:
          L.nat_le_lt_false(s, Nat.add(o, l), L.nat_le_subst_r(Nat.add(o, l), Nat.add(o, Nat.sub(s, o)), s, Equal.trans(Nat, Nat.add(o, Nat.sub(s, o)), Nat.add(Nat.sub(s, o), o), s, L.nat_add_comm(o, Nat.sub(s, o)), L.nat_sub_add_cancel(s, o, e1)), L.nat_add_le_mono(o, o, l, Nat.sub(s, o), L.nat_le_refl(o), e2)))

# `n <= a / (1 + ep)` keeps `n * (1 + ep)` within `a` (a count check against a quotient).
def g_fit_within(+n: Nat, +ep: Nat, +a: Nat, b: Bool, e: {Nat.is_le(n, Nat.div(a, 1n+ep)) == b : Bool}) -> {Bool.and(b, Nat.is_lt(a, Nat.mul(n, 1n+ep))) == False{} : Bool}:
  match b:
    case False{}:
      {==}
    case True{}:
      L.nat_le_lt_false(a, Nat.mul(n, 1n+ep), L.nat_le_trans(Nat.mul(n, 1n+ep), Nat.mul(Nat.div(a, 1n+ep), 1n+ep), a, L.nat_mul_le_mono_r(n, Nat.div(a, 1n+ep), 1n+ep, e), L.nat_le_subst_r(Nat.mul(Nat.div(a, 1n+ep), 1n+ep), Nat.add(Nat.mul(Nat.div(a, 1n+ep), 1n+ep), Nat.mod(a, 1n+ep)), a, L.nat_div_mod_r(a, ep), L.nat_add_le_r(Nat.mul(Nat.div(a, 1n+ep), 1n+ep), Nat.mod(a, 1n+ep)))))

# Two true conditions make a true conjunction.
def g_bool_and_tt(a: Bool, -b: Bool, ea: {a == True{} : Bool}, eb: {b == True{} : Bool}) -> {Bool.and(a, b) == True{} : Bool}:
  match a:
    case True{}:
      eb
    case False{}:
      L.bool_absurd({Bool.and(False{}, b) == True{} : Bool}, ea)

# `k < n` gives `k + 1 <= n`, with the successor written as a constructor.
def g_nat_lt_succ_le(+k: Nat, +n: Nat, h: {Nat.is_lt(k, n) == True{} : Bool}) -> {Nat.is_le(1n+k, n) == True{} : Bool}:
  match k n:
    case 0n 0n:
      L.bool_absurd({Nat.is_le(1n, 0n) == True{} : Bool}, h)
    case 0n 1n+np:
      L.nat_le_zero(np)
    case 1n+kp 0n:
      L.bool_absurd({Nat.is_le(1n+1n+kp, 0n) == True{} : Bool}, h)
    case 1n+kp 1n+np:
      g_nat_lt_succ_le(kp, np, h)

def g_div_mul_add_ge.dec(+n: Nat, +bp: Nat, +r: Nat, b: Bool, eb: {b == Nat.is_lt(Nat.div(Nat.add(Nat.mul(n, 1n+bp), r), 1n+bp), n) : Bool}) -> {Nat.is_le(n, Nat.div(Nat.add(Nat.mul(n, 1n+bp), r), 1n+bp)) == True{} : Bool}:
  match b:
    case False{}:
      L.nat_not_lt_imp_le(Nat.div(Nat.add(Nat.mul(n, 1n+bp), r), 1n+bp), n, Equal.sym(Bool, False{}, Nat.is_lt(Nat.div(Nat.add(Nat.mul(n, 1n+bp), r), 1n+bp), n), eb))
    case True{}:
      +lt = L.nat_split_lt(Nat.div(Nat.add(Nat.mul(n, 1n+bp), r), 1n+bp), Nat.mod(Nat.add(Nat.mul(n, 1n+bp), r), 1n+bp), n, bp, Equal.sym(Bool, True{}, Nat.is_lt(Nat.div(Nat.add(Nat.mul(n, 1n+bp), r), 1n+bp), n), eb), L.nat_mod_lt(Nat.add(Nat.mul(n, 1n+bp), r), bp))
      +lt2 = L.nat_lt_subst_l(Nat.add(Nat.mul(Nat.div(Nat.add(Nat.mul(n, 1n+bp), r), 1n+bp), 1n+bp), Nat.mod(Nat.add(Nat.mul(n, 1n+bp), r), 1n+bp)), Nat.add(Nat.mul(n, 1n+bp), r), Nat.mul(n, 1n+bp), L.nat_div_mod_r(Nat.add(Nat.mul(n, 1n+bp), r), bp), lt)
      Empty.absurd({Nat.is_le(n, Nat.div(Nat.add(Nat.mul(n, 1n+bp), r), 1n+bp)) == True{} : Bool}, L.nat_lt_not_le(Nat.add(Nat.mul(n, 1n+bp), r), Nat.mul(n, 1n+bp), lt2, L.nat_add_le_r(Nat.mul(n, 1n+bp), r)))

# `n * (1 + bp) + r` divided by `1 + bp` is at least `n`: a quotient keeps every whole count.
def g_div_mul_add_ge(+n: Nat, +bp: Nat, +r: Nat) -> {Nat.is_le(n, Nat.div(Nat.add(Nat.mul(n, 1n+bp), r), 1n+bp)) == True{} : Bool}:
  g_div_mul_add_ge.dec(n, bp, r, Nat.is_lt(Nat.div(Nat.add(Nat.mul(n, 1n+bp), r), 1n+bp), n), {==})

# A quotient never exceeds its dividend: `Nat.div(a, 1 + bp) <= a`.
def g_nat_div_le(+a: Nat, +bp: Nat) -> {Nat.is_le(Nat.div(a, 1n+bp), a) == True{} : Bool}:
  +q = Nat.div(a, 1n+bp)
  +hq = L.nat_le_subst_r(q, Nat.add(q, Nat.mul(q, bp)), Nat.mul(q, 1n+bp), Equal.sym(Nat, Nat.mul(q, 1n+bp), Nat.add(q, Nat.mul(q, bp)), L.nat_mul_succ_r(q, bp)), L.nat_add_le_r(q, Nat.mul(q, bp)))
  L.nat_le_trans(q, Nat.mul(q, 1n+bp), a, hq, L.nat_align_down_le(a, bp))

# `k + x < k + y` gives `x < y`: adding the same amount in front keeps no other order.
def g_nat_lt_add_cancel_l(+k: Nat, x: Nat, y: Nat, h: {Nat.is_lt(Nat.add(k, x), Nat.add(k, y)) == True{} : Bool}) -> {Nat.is_lt(x, y) == True{} : Bool}:
  match k:
    case 0n:
      h
    case 1n+kp:
      g_nat_lt_add_cancel_l(kp, x, y, h)

# `a <= c` and `c < a` never hold together.
def g_le_lt_excl.dec(+a: Nat, +c: Nat, b: Bool, e: {b == Nat.is_le(a, c) : Bool}) -> {Bool.and(b, Nat.is_lt(c, a)) == False{} : Bool}:
  match b:
    case False{}:
      {==}
    case True{}:
      L.nat_le_lt_false(c, a, Equal.sym(Bool, True{}, Nat.is_le(a, c), e))

def g_le_lt_excl(+a: Nat, +c: Nat) -> {Bool.and(Nat.is_le(a, c), Nat.is_lt(c, a)) == False{} : Bool}:
  g_le_lt_excl.dec(a, c, Nat.is_le(a, c), {==})

# `a < c` and `c <= a` never hold together.
def g_lt_le_excl.dec(+a: Nat, +c: Nat, b: Bool, e: {b == Nat.is_lt(a, c) : Bool}) -> {Bool.and(b, Nat.is_le(c, a)) == False{} : Bool}:
  match b:
    case False{}:
      {==}
    case True{}:
      L.nat_lt_le_false(a, c, Equal.sym(Bool, True{}, Nat.is_lt(a, c), e))

def g_lt_le_excl(+a: Nat, +c: Nat) -> {Bool.and(Nat.is_lt(a, c), Nat.is_le(c, a)) == False{} : Bool}:
  g_lt_le_excl.dec(a, c, Nat.is_lt(a, c), {==})

# A condition between a guard and what it excludes changes nothing: `b && y` false keeps
# `(b && x) && y` false.
def g_and_guard(b: Bool, x: Bool, y: Bool, hy: {Bool.and(b, y) == False{} : Bool}) -> {Bool.and(Bool.and(b, x), y) == False{} : Bool}:
  match b:
    case False{}:
      {==}
    case True{}:
      %Equal.sym(Bool, y, False{}, hy) : {Bool.and(x, _) == False{} : Bool}
      g_bool_and_false_r(x)

# A condition in front of two that exclude each other changes nothing: `y1 && y2` false keeps
# `(x && y1) && y2` false.
def g_and_tail(x: Bool, y1: Bool, y2: Bool, h: {Bool.and(y1, y2) == False{} : Bool}) -> {Bool.and(Bool.and(x, y1), y2) == False{} : Bool}:
  match x:
    case False{}:
      {==}
    case True{}:
      h

# `x * q + q` is `(1 + x) * q`.
def g_mul_succ_end(+x: Nat, +q: Nat) -> {Nat.add(q, Nat.mul(x, q)) == Nat.add(Nat.mul(x, q), q) : Nat}:
  L.nat_add_comm(q, Nat.mul(x, q))

# A dividend of at least one divisor has a quotient of at least one.
def g_div_holds_one(+sp: Nat, +x: Nat) -> {Nat.is_le(1n, Nat.div(Nat.add(1n+sp, x), 1n+sp)) == True{} : Bool}:
  %L.nat_add_zero_r(1n+sp) : {Nat.is_le(1n, Nat.div(Nat.add(_, x), 1n+sp)) == True{} : Bool}
  g_div_mul_add_ge(1n, sp, x)

# `(a || b) && (x && y)` is false when `a` excludes `x` and `b` excludes `y`.
def g_or_and_excl(a: Bool, b: Bool, x: Bool, y: Bool, ha: {Bool.and(a, x) == False{} : Bool}, hb: {Bool.and(b, y) == False{} : Bool}) -> {Bool.and(Bool.or(a, b), Bool.and(x, y)) == False{} : Bool}:
  match a b:
    case True{} True{}:
      %Equal.sym(Bool, x, False{}, ha) : {Bool.and(_, y) == False{} : Bool}
      {==}
    case True{} False{}:
      %Equal.sym(Bool, x, False{}, ha) : {Bool.and(_, y) == False{} : Bool}
      {==}
    case False{} True{}:
      %Equal.sym(Bool, y, False{}, hb) : {Bool.and(x, _) == False{} : Bool}
      g_bool_and_false_r(x)
    case False{} False{}:
      {==}

# `q` and `!q` never hold together.
def g_and_not(q: Bool) -> {Bool.and(q, Bool.not(q)) == False{} : Bool}:
  match q:
    case True{}:
      {==}
    case False{}:
      {==}

# `a < c` and `c < a` never hold together.
def g_lt_lt_excl.dec(+a: Nat, +c: Nat, b: Bool, e: {b == Nat.is_lt(a, c) : Bool}) -> {Bool.and(b, Nat.is_lt(c, a)) == False{} : Bool}:
  match b:
    case False{}:
      {==}
    case True{}:
      L.nat_le_lt_false(c, a, L.nat_lt_imp_le(a, c, Equal.sym(Bool, True{}, Nat.is_lt(a, c), e)))

def g_lt_lt_excl(+a: Nat, +c: Nat) -> {Bool.and(Nat.is_lt(a, c), Nat.is_lt(c, a)) == False{} : Bool}:
  g_lt_lt_excl.dec(a, c, Nat.is_lt(a, c), {==})

# `a == c` and `a < c` never hold together.
def g_eq_lt_excl.dec(+a: Nat, +c: Nat, b: Bool, e: {b == Nat.is_eq(a, c) : Bool}) -> {Bool.and(b, Nat.is_lt(a, c)) == False{} : Bool}:
  match b:
    case False{}:
      {==}
    case True{}:
      %Equal.sym(Nat, a, c, g_nat_eq_of_is_eq(a, c, Equal.sym(Bool, True{}, Nat.is_eq(a, c), e))) : {Nat.is_lt(_, c) == False{} : Bool}
      g_nat_lt_irrefl(c)

def g_eq_lt_excl(+a: Nat, +c: Nat) -> {Bool.and(Nat.is_eq(a, c), Nat.is_lt(a, c)) == False{} : Bool}:
  g_eq_lt_excl.dec(a, c, Nat.is_eq(a, c), {==})

# `(a || b) && y` is false when `a` and `b` each exclude `y`.
def g_or_excl(a: Bool, b: Bool, y: Bool, ha: {Bool.and(a, y) == False{} : Bool}, hb: {Bool.and(b, y) == False{} : Bool}) -> {Bool.and(Bool.or(a, b), y) == False{} : Bool}:
  match a b:
    case True{} True{}:
      ha
    case True{} False{}:
      ha
    case False{} True{}:
      hb
    case False{} False{}:
      {==}

# `(a && b) => a` in boolean implication form.
def g_and_imp_l(+a: Bool, b: Bool) -> {Bool.or(Bool.not(Bool.and(a, b)), a) == True{} : Bool}:
  match a:
    case True{}:
      match b:
        case True{}: {==}
        case False{}: {==}
    case False{}: {==}

# If `b => c`, then `(a && b) => c`.
def g_and_imp_r(a: Bool, b: Bool, c: Bool, h: {Bool.or(Bool.not(b), c) == True{} : Bool}) -> {Bool.or(Bool.not(Bool.and(a, b)), c) == True{} : Bool}:
  match a:
    case True{}: h
    case False{}: {==}

# If `a => p` and `a => q`, then `a => (p && q)`.
def g_imp_both(+a: Bool, +p: Bool, q: Bool, hp: {Bool.or(Bool.not(a), p) == True{} : Bool}, hq: {Bool.or(Bool.not(a), q) == True{} : Bool}) -> {Bool.or(Bool.not(a), Bool.and(p, q)) == True{} : Bool}:
  match a:
    case False{}: {==}
    case True{}:
      match p:
        case False{}:
          L.bool_absurd({Bool.and(False{}, q) == True{} : Bool}, hp)
        case True{}:
          hq

# Reflexivity of boolean implication: `a => a`.
def g_imp_refl(+a: Bool) -> {Bool.or(Bool.not(a), a) == True{} : Bool}:
  match a:
    case True{}: {==}
    case False{}: {==}

# Any positive natural number divides itself evenly: `(1 + ap) % (1 + ap) == 0`.
def g_mod_self(+ap: Nat) -> {Nat.mod(1n+ap, 1n+ap) == 0n : Nat}:
  +h = L.nat_mod_mul(1n, ap)
  %L.nat_add_zero_r(1n+ap) : {Nat.mod(_, 1n+ap) == 0n : Nat}
  h
