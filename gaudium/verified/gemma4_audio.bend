# Slice — Verified Gemma 4 Audio Encoder Geometry
# Formally specifies and proves the shapes and indices of the audio encoder of the Gemma 4 E
# sizes on the card, and where its rows land in the decoder's feature buffer:
#
# - the subsampling stages are two 3 x 3 convolutions with stride 2 and one position of padding
#   before each axis; output o of an axis reads input positions 2o - 1, 2o, 2o + 1 (taps k = 0,
#   1, 2), and a tap outside the axis reads zero;
# - stage 1 has one input channel: the host hands its nine taps per output position over as rows;
#   stage 2 gathers the nine neighbour rows of stage 1's output through an index table the host
#   makes, where a neighbour outside the clip points at a zero row behind the clip's rows: the
#   gather reads device memory at those indices, so every index must stay inside that buffer;
# - a clip runs in recipes of `rows` soft tokens, its own count rounded up to a bucket (fewer
#   recipes to compile) and capped by what the plan holds; the recipe writes `rows` columns of the
#   feature buffer, the clip's tokens and the bucket's padding behind them;
# - a clip's columns start behind the soft tokens of the prompt's earlier images and clips, where
#   the decoder's rows read them.
# Bucket, caps and channel counts are the shell's (configuration and flags); the laws hold for
# any of them.

import Base
import nat_lemmas.bend as L
import lemmas.bend as G
import inkling2_vision.bend as IV

# ============================================================================
# 1. Stage lengths
# ============================================================================

# Outputs of a stride-2 convolution with kernel 3 and one position of padding over `len` inputs:
# ceil(len / 2) (the model's geometry: frames of stage 1, mel bins of either stage).
def g4a_half(+len: Nat) -> Nat:
  Nat.div(Nat.add(len, 1n), 2n)

# promise: a stage's outputs cover every input: two inputs per output, none left out.
# harm: the last frame or mel bin of a stage is dropped, and the encoder hears a shorter clip than the model's own processor.
# catches: g4a_half returns Nat.div(len, 2n) (rounded down), so an odd count loses its last position
law g4a_half_covers:
  for +n: Nat
  {Nat.is_le(n, Nat.mul(g4a_half(n), 2n)) == True{} : Bool}

def g4a_half_covers(n):
  G.g_nat_ceil_div_covers(n, 1n)

# promise: a stage makes no output without an input under its centre tap: at most one more than half the inputs.
# harm: the stage's buffers are sized for positions the clip does not have, and the index table points past the clip's rows.
# catches: g4a_half returns Nat.div(Nat.add(len, 2n), 2n), so an even count gets one output too many
law g4a_half_tight:
  for +n: Nat
  {Nat.is_le(Nat.mul(g4a_half(n), 2n), Nat.add(n, 1n)) == True{} : Bool}

def g4a_half_tight(n):
  %L.nat_div_mod_r(Nat.add(n, 1n), 1n) : {Nat.is_le(Nat.mul(Nat.div(Nat.add(n, 1n), 2n), 2n), _) == True{} : Bool}
  L.nat_add_le_r(Nat.mul(Nat.div(Nat.add(n, 1n), 2n), 2n), Nat.mod(Nat.add(n, 1n), 2n))

# ============================================================================
# 2. Convolution taps
# ============================================================================

# One less than `s` (0 for 0).
def g4a_prev(+s: Nat) -> Nat:
  match s:
    case 0n:
      0n
    case 1n+p:
      p

# The input position plus one that tap `k` of output `o` reads (0 is the padding before the axis).
def g4a_tap(+o: Nat, +k: Nat) -> Nat:
  Nat.add(Nat.mul(o, 2n), k)

# Whether shifted position `s` lies inside an axis of `len` positions: 1 <= s <= len.
def g4a_in_range(+s: Nat, +len: Nat) -> Bool:
  Bool.and(Nat.is_lt(0n, s), Nat.is_le(s, len))

# Whether tap `k` of output `o` reads a position inside an axis of `len` positions (else it reads
# zero, as the convolution's padding and the frames after the clip are).
def g4a_tap_in(+o: Nat, +k: Nat, +len: Nat) -> Bool:
  g4a_in_range(g4a_tap(o, k), len)

def g4a_in_range_inside(+s: Nat, +len: Nat) -> {Bool.and(g4a_in_range(s, len), Bool.or(Nat.is_eq(s, 0n), Nat.is_lt(len, s))) == False{} : Bool}:
  match s:
    case 0n:
      {==}
    case 1n+sp:
      G.g_le_lt_excl(1n+sp, len)

# promise: a tap counted as inside the axis reads a real position: never the padding before it, never a position at or past its end.
# harm: the host reads a mel value past the clip's frames, or the index table names a stage-1 row the clip does not have.
# catches: g4a_in_range tests Nat.is_le(s, Nat.add(len, 1n)), so the tap one past the end of the axis is read
law g4a_tap_in_inside:
  for +o: Nat
  for +k: Nat
  for +l: Nat
  {Bool.and(g4a_tap_in(o, k, l), Bool.or(Nat.is_eq(g4a_tap(o, k), 0n), Nat.is_lt(l, g4a_tap(o, k)))) == False{} : Bool}

def g4a_tap_in_inside(o, k, l):
  g4a_in_range_inside(g4a_tap(o, k), l)

# a <= b or b < a.
def g4a_le_or_lt(+a: Nat, +b: Nat) -> {Bool.or(Nat.is_le(a, b), Nat.is_lt(b, a)) == True{} : Bool}:
  match a b:
    case 0n 0n:
      {==}
    case 0n 1n+bp:
      {==}
    case 1n+ap 0n:
      {==}
    case 1n+ap 1n+bp:
      g4a_le_or_lt(ap, bp)

def g4a_in_range_complete(+s: Nat, +len: Nat) -> {Bool.or(g4a_in_range(s, len), Bool.or(Nat.is_eq(s, 0n), Nat.is_lt(len, s))) == True{} : Bool}:
  match s:
    case 0n:
      {==}
    case 1n+sp:
      g4a_le_or_lt(1n+sp, len)

# promise: every tap that lies inside the axis is read: only the padding and positions past the end read zero.
# harm: real mel values or stage-1 rows are replaced by zeros, and the encoder hears a damaged clip.
# catches: g4a_in_range returns False{}, so every tap reads zero
law g4a_tap_in_complete:
  for +o: Nat
  for +k: Nat
  for +l: Nat
  {Bool.or(g4a_tap_in(o, k, l), Bool.or(Nat.is_eq(g4a_tap(o, k), 0n), Nat.is_lt(l, g4a_tap(o, k)))) == True{} : Bool}

def g4a_tap_in_complete(o, k, l):
  g4a_in_range_complete(g4a_tap(o, k), l)

# ============================================================================
# 3. The stage-2 gather table
# ============================================================================

# Rows of stage 1's output that a recipe of `rows` soft tokens holds for its positions: 2 rows
# stage-1 frames of `f0n` bins each. The zero row the gather reads outside the clip is the row
# behind them (this index); the buffer holds one more row.
def g4a_zero_row(+rows: Nat, +f0n: Nat) -> Nat:
  Nat.mul(Nat.mul(rows, 2n), f0n)

# promise: a recipe holds no more stage-1 rows than two frames of bins a soft token, the zero row behind them.
# harm: the tap table and stage 1's output hold rows no frame fills, and every clip's recipe grows with them.
# catches: g4a_zero_row returns Nat.mul(Nat.mul(rows, 3n), f0n), so a recipe holds three stage-1 frames a soft token
law g4a_zero_row_tight:
  for +rows: Nat
  for +f: Nat
  {Nat.is_le(g4a_zero_row(rows, f), Nat.mul(Nat.mul(rows, 2n), f)) == True{} : Bool}

def g4a_zero_row_tight(rows, f):
  L.nat_le_refl(Nat.mul(Nat.mul(rows, 2n), f))

# Whether a clip of `t0v` stage-1 frames fits a recipe of `rows` soft tokens (2 rows stage-1
# frames).
def g4a_clip_ok(+t0v: Nat, +rows: Nat) -> Bool:
  Nat.is_le(t0v, Nat.mul(rows, 2n))

def g4a_clip_rows.dec(+t: Nat, +n: Nat, +f: Nat, c: Bool, e: {c == g4a_clip_ok(t, n) : Bool}) -> {Bool.and(c, Nat.is_lt(g4a_zero_row(n, f), Nat.mul(t, f))) == False{} : Bool}:
  match c:
    case False{}:
      {==}
    case True{}:
      L.nat_le_lt_false(g4a_zero_row(n, f), Nat.mul(t, f), L.nat_mul_le_mono_r(t, Nat.mul(n, 2n), f, Equal.sym(Bool, True{}, g4a_clip_ok(t, n), e)))

# promise: a clip the recipe takes has all its stage-1 rows in front of the zero row, inside the stage-1 buffer.
# harm: a clip longer than its recipe gets stage-1 rows past the buffer, and the gather reads memory the plan gave to something else.
# catches: g4a_clip_ok tests Nat.is_le(t0v, Nat.mul(rows, 4n)), so a clip of twice the recipe's frames is taken
law g4a_clip_rows_inside:
  for +t: Nat
  for +n: Nat
  for +f: Nat
  {Bool.and(g4a_clip_ok(t, n), Nat.is_lt(g4a_zero_row(n, f), Nat.mul(t, f))) == False{} : Bool}

def g4a_clip_rows_inside(t, n, f):
  g4a_clip_rows.dec(t, n, f, g4a_clip_ok(t, n), {==})

def g4a_clip_takes.dec(+t: Nat, +n: Nat, c: Bool, e: {c == Nat.is_lt(Nat.mul(n, 2n), t) : Bool}) -> {Bool.or(c, g4a_clip_ok(t, n)) == True{} : Bool}:
  match c:
    case True{}:
      {==}
    case False{}:
      L.nat_not_lt_imp_le(Nat.mul(n, 2n), t, Equal.sym(Bool, False{}, Nat.is_lt(Nat.mul(n, 2n), t), e))

# promise: a clip whose stage-1 frames fit the recipe's positions is taken.
# harm: a clip that fits is refused, or runs in a larger recipe than it needs.
# catches: g4a_clip_ok tests Nat.is_lt(t0v, Nat.mul(rows, 2n)), so a clip that fills its recipe exactly is refused
law g4a_clip_ok_takes:
  for +t: Nat
  for +n: Nat
  {Bool.or(Nat.is_lt(Nat.mul(n, 2n), t), g4a_clip_ok(t, n)) == True{} : Bool}

def g4a_clip_ok_takes(t, n):
  g4a_clip_takes.dec(t, n, Nat.is_lt(Nat.mul(n, 2n), t), {==})

# The row of stage 1's output (and of the host's tap rows) that holds position (t0, f0): rows in
# time order, `f0n` bins each.
def g4a_s1_row(+t0: Nat, +f0: Nat, +f0n: Nat) -> Nat:
  Nat.add(Nat.mul(t0, f0n), f0)

def g4a_s1_row_in.go(+f0n: Nat, +t0: Nat, +f0: Nat, +t0v: Nat, a: Bool, ea: {a == Nat.is_lt(t0, t0v) : Bool}, b: Bool, eb: {b == Nat.is_lt(f0, f0n) : Bool}, e: {True{} == Bool.and(a, b) : Bool}) -> {Nat.is_le(Nat.mul(t0v, f0n), g4a_s1_row(t0, f0, f0n)) == False{} : Bool}:
  match f0n:
    case 0n:
      match a:
        case False{}:
          L.bool_absurd_tf({Nat.is_le(Nat.mul(t0v, 0n), g4a_s1_row(t0, f0, 0n)) == False{} : Bool}, e)
        case True{}:
          match b:
            case False{}:
              L.bool_absurd_tf({Nat.is_le(Nat.mul(t0v, 0n), g4a_s1_row(t0, f0, 0n)) == False{} : Bool}, e)
            case True{}:
              G.g_nat_lt_zero_absurd({Nat.is_le(Nat.mul(t0v, 0n), g4a_s1_row(t0, f0, 0n)) == False{} : Bool}, f0, Equal.sym(Bool, True{}, Nat.is_lt(f0, 0n), eb))
    case 1n+fp:
      match a:
        case False{}:
          L.bool_absurd_tf({Nat.is_le(Nat.mul(t0v, 1n+fp), g4a_s1_row(t0, f0, 1n+fp)) == False{} : Bool}, e)
        case True{}:
          match b:
            case False{}:
              L.bool_absurd_tf({Nat.is_le(Nat.mul(t0v, 1n+fp), g4a_s1_row(t0, f0, 1n+fp)) == False{} : Bool}, e)
            case True{}:
              L.nat_lt_le_false(g4a_s1_row(t0, f0, 1n+fp), Nat.mul(t0v, 1n+fp), L.nat_split_lt(t0, f0, t0v, fp, Equal.sym(Bool, True{}, Nat.is_lt(t0, t0v), ea), Equal.sym(Bool, True{}, Nat.is_lt(f0, 1n+fp), eb)))

def g4a_s1_row_in.dec(+t0: Nat, +f0: Nat, +t0v: Nat, +f0n: Nat, c: Bool, e: {c == Bool.and(Nat.is_lt(t0, t0v), Nat.is_lt(f0, f0n)) : Bool}) -> {Bool.and(c, Nat.is_le(Nat.mul(t0v, f0n), g4a_s1_row(t0, f0, f0n))) == False{} : Bool}:
  match c:
    case False{}:
      {==}
    case True{}:
      g4a_s1_row_in.go(f0n, t0, f0, t0v, Nat.is_lt(t0, t0v), {==}, Nat.is_lt(f0, f0n), {==}, e)

# promise: a stage-1 position of the clip has its row in front of the clip's last row, never on the zero row behind them.
# harm: the host's tap rows overwrite the zero row, and every out-of-clip neighbour of stage 2 reads sound instead of silence.
# catches: g4a_s1_row returns Nat.add(Nat.mul(t0, Nat.add(f0n, 1n)), f0), so rows of f0n + 1 bins run past the clip's rows
law g4a_s1_row_inside:
  for +t0: Nat
  for +f0: Nat
  for +t0v: Nat
  for +f0n: Nat
  {Bool.and(Bool.and(Nat.is_lt(t0, t0v), Nat.is_lt(f0, f0n)), Nat.is_le(Nat.mul(t0v, f0n), g4a_s1_row(t0, f0, f0n))) == False{} : Bool}

def g4a_s1_row_inside(t0, f0, t0v, f0n):
  g4a_s1_row_in.dec(t0, f0, t0v, f0n, Bool.and(Nat.is_lt(t0, t0v), Nat.is_lt(f0, f0n)), {==})

def g4a_rows_same(+t0: Nat, +f0: Nat, +t1: Nat, +f1: Nat, et: {t0 == t1 : Nat}, ef: {f0 == f1 : Nat}) -> {Bool.and(Nat.is_eq(t0, t1), Nat.is_eq(f0, f1)) == True{} : Bool}:
  %et : {Bool.and(Nat.is_eq(t0, _), Nat.is_eq(f0, f1)) == True{} : Bool}
  %ef : {Bool.and(Nat.is_eq(t0, t0), Nat.is_eq(f0, _)) == True{} : Bool}
  %Equal.sym(Bool, Nat.is_eq(t0, t0), True{}, G.g_nat_eq_refl(t0)) : {Bool.and(_, Nat.is_eq(f0, f0)) == True{} : Bool}
  G.g_nat_eq_refl(f0)

def g4a_s1_distinct.go(+fn: Nat, +t0: Nat, +f0: Nat, +t1: Nat, +f1: Nat, a: Bool, ea: {a == Nat.is_lt(f0, fn) : Bool}, b: Bool, eb: {b == Nat.is_lt(f1, fn) : Bool}, q: Bool, eq: {q == Nat.is_eq(g4a_s1_row(t0, f0, fn), g4a_s1_row(t1, f1, fn)) : Bool}, e: {True{} == Bool.and(Bool.and(a, b), q) : Bool}) -> {Bool.and(Nat.is_eq(t0, t1), Nat.is_eq(f0, f1)) == True{} : Bool}:
  match fn:
    case 0n:
      match a:
        case False{}:
          L.bool_absurd_tf({Bool.and(Nat.is_eq(t0, t1), Nat.is_eq(f0, f1)) == True{} : Bool}, e)
        case True{}:
          G.g_nat_lt_zero_absurd({Bool.and(Nat.is_eq(t0, t1), Nat.is_eq(f0, f1)) == True{} : Bool}, f0, Equal.sym(Bool, True{}, Nat.is_lt(f0, 0n), ea))
    case 1n+fp:
      match a:
        case False{}:
          L.bool_absurd_tf({Bool.and(Nat.is_eq(t0, t1), Nat.is_eq(f0, f1)) == True{} : Bool}, e)
        case True{}:
          match b:
            case False{}:
              L.bool_absurd_tf({Bool.and(Nat.is_eq(t0, t1), Nat.is_eq(f0, f1)) == True{} : Bool}, e)
            case True{}:
              match q:
                case False{}:
                  L.bool_absurd_tf({Bool.and(Nat.is_eq(t0, t1), Nat.is_eq(f0, f1)) == True{} : Bool}, e)
                case True{}:
                  +h0 = Equal.sym(Bool, True{}, Nat.is_lt(f0, 1n+fp), ea)
                  +h1 = Equal.sym(Bool, True{}, Nat.is_lt(f1, 1n+fp), eb)
                  +er = G.g_nat_eq_of_is_eq(g4a_s1_row(t0, f0, 1n+fp), g4a_s1_row(t1, f1, 1n+fp), Equal.sym(Bool, True{}, Nat.is_eq(g4a_s1_row(t0, f0, 1n+fp), g4a_s1_row(t1, f1, 1n+fp)), eq))
                  g4a_rows_same(t0, f0, t1, f1, L.nat_split_unique_q(t0, f0, t1, f1, fp, h0, h1, er), L.nat_split_unique_r(t0, f0, t1, f1, fp, h0, h1, er))

def g4a_s1_distinct.dec(+fn: Nat, +t0: Nat, +f0: Nat, +t1: Nat, +f1: Nat, c: Bool, e: {c == Bool.and(Bool.and(Nat.is_lt(f0, fn), Nat.is_lt(f1, fn)), Nat.is_eq(g4a_s1_row(t0, f0, fn), g4a_s1_row(t1, f1, fn))) : Bool}) -> {Bool.or(Bool.not(c), Bool.and(Nat.is_eq(t0, t1), Nat.is_eq(f0, f1))) == True{} : Bool}:
  match c:
    case False{}:
      {==}
    case True{}:
      g4a_s1_distinct.go(fn, t0, f0, t1, f1, Nat.is_lt(f0, fn), {==}, Nat.is_lt(f1, fn), {==}, Nat.is_eq(g4a_s1_row(t0, f0, fn), g4a_s1_row(t1, f1, fn)), {==}, e)

# promise: two stage-1 positions with bins inside the stage hold different rows: no row of the stage-1 buffer serves two positions.
# harm: two positions' taps land in one row, one overwrites the other, and the gather reads the wrong frame's values.
# catches: g4a_s1_row returns Nat.add(t0, f0) (the frame's stride dropped), so frame 1 bin 0 and frame 0 bin 1 share a row
law g4a_s1_row_distinct:
  for +t0: Nat
  for +f0: Nat
  for +t1: Nat
  for +f1: Nat
  for +fn: Nat
  {Bool.or(Bool.not(Bool.and(Bool.and(Nat.is_lt(f0, fn), Nat.is_lt(f1, fn)), Nat.is_eq(g4a_s1_row(t0, f0, fn), g4a_s1_row(t1, f1, fn)))), Bool.and(Nat.is_eq(t0, t1), Nat.is_eq(f0, f1))) == True{} : Bool}

def g4a_s1_row_distinct(t0, f0, t1, f1, fn):
  g4a_s1_distinct.dec(fn, t0, f0, t1, f1, Bool.and(Bool.and(Nat.is_lt(f0, fn), Nat.is_lt(f1, fn)), Nat.is_eq(g4a_s1_row(t0, f0, fn), g4a_s1_row(t1, f1, fn))), {==})

# Positions of stage 2 in a recipe of `rows` soft tokens, `f1n` bins each: the rows of the gather
# table (row g4a_s1_row(t1, f1, f1n) for position (t1, f1)) and of stage 2's output.
def g4a_s2_positions(+rows: Nat, +f1n: Nat) -> Nat:
  Nat.mul(rows, f1n)

def g4a_s2_cover.dec(+t: Nat, +f: Nat, +rows: Nat, +fn: Nat, c: Bool, e: {c == Bool.and(Nat.is_lt(t, rows), Nat.is_lt(f, fn)) : Bool}) -> {Bool.and(c, Nat.is_le(g4a_s2_positions(rows, fn), g4a_s1_row(t, f, fn))) == False{} : Bool}:
  g4a_s1_row_in.dec(t, f, rows, fn, c, e)

# promise: every stage-2 position of a recipe has its row of the gather table and of stage 2's output inside the buffers sized for the recipe.
# harm: the host writes gather indices past the table, or the second stage's output runs past its planned buffer.
# catches: g4a_s2_positions returns Nat.mul(g4a_prev(rows), f1n), so the last soft token's positions have no rows
law g4a_s2_positions_cover:
  for +t: Nat
  for +f: Nat
  for +rows: Nat
  for +fn: Nat
  {Bool.and(Bool.and(Nat.is_lt(t, rows), Nat.is_lt(f, fn)), Nat.is_le(g4a_s2_positions(rows, fn), g4a_s1_row(t, f, fn))) == False{} : Bool}

def g4a_s2_positions_cover(t, f, rows, fn):
  g4a_s2_cover.dec(t, f, rows, fn, Bool.and(Nat.is_lt(t, rows), Nat.is_lt(f, fn)), {==})

# promise: a recipe has no more stage-2 positions than its soft tokens have bins, and a soft token's input row has no more values than its bins have channels.
# harm: the gather table and stage 2's output hold rows no position fills, and the input width disagrees with the checkpoint's first linear layer.
# catches: g4a_s2_positions returns Nat.mul(Nat.succ(rows), f1n), so a recipe gets one soft token's positions too many
law g4a_s2_positions_tight:
  for +rows: Nat
  for +fn: Nat
  {Nat.is_le(g4a_s2_positions(rows, fn), Nat.mul(rows, fn)) == True{} : Bool}

def g4a_s2_positions_tight(rows, fn):
  L.nat_le_refl(Nat.mul(rows, fn))

# Values of stage 1's tap table: `k` taps for every stage-1 row and for the zero row behind them
# (index `zero`). Tap c of row r is value g4a_s1_row(r, c, k).
def g4a_tap_vals(+zero: Nat, +k: Nat) -> Nat:
  g4a_s2_positions(1n+zero, k)

# promise: every tap of every stage-1 row, the zero row included, has its value inside the tap table.
# harm: the host writes taps past the table, or the card reads the zero row past the uploaded buffer.
# catches: g4a_tap_vals returns g4a_s2_positions(zero, k), so the zero row has no values
law g4a_tap_vals_cover:
  for +r: Nat
  for +c: Nat
  for +zero: Nat
  for +k: Nat
  {Bool.and(Bool.and(Nat.is_lt(r, 1n+zero), Nat.is_lt(c, k)), Nat.is_le(g4a_tap_vals(zero, k), g4a_s1_row(r, c, k))) == False{} : Bool}

def g4a_tap_vals_cover(r, c, zero, k):
  g4a_s2_cover.dec(r, c, 1n+zero, k, Bool.and(Nat.is_lt(r, 1n+zero), Nat.is_lt(c, k)), {==})

# promise: the tap table holds the taps of the stage-1 rows and the one zero row, and nothing behind them.
# harm: the table is uploaded past the planned buffer of its recipe.
# catches: g4a_tap_vals returns g4a_s2_positions(2n+zero, k), so the table holds a second zero row
law g4a_tap_vals_tight:
  for +zero: Nat
  for +k: Nat
  {Nat.is_le(g4a_tap_vals(zero, k), Nat.mul(1n+zero, k)) == True{} : Bool}

def g4a_tap_vals_tight(zero, k):
  L.nat_le_refl(Nat.mul(1n+zero, k))

# The stage-1 row of an in-clip neighbour: (2 t1 + a - 1) f0n + (2 f1 + b - 1).
def g4a_nb_real(+t1: Nat, +f1: Nat, +a: Nat, +b: Nat, +f0n: Nat) -> Nat:
  g4a_s1_row(g4a_prev(g4a_tap(t1, a)), g4a_prev(g4a_tap(f1, b)), f0n)

def g4a_nb_pick(it: Bool, ib: Bool, real: Nat, zero: Nat) -> Nat:
  match it:
    case True{}:
      match ib:
        case True{}:
          real
        case False{}:
          zero
    case False{}:
      zero

# The stage-1 row that stage-2 position (t1, f1) gathers as its neighbour (a, b) (taps 0..2 of
# time and mel bin) in a clip of `t0v` stage-1 frames of `f0n` bins: the neighbour's own row when
# it lies inside the clip, else the zero row `zero`.
def g4a_nb_row(+t1: Nat, +f1: Nat, +a: Nat, +b: Nat, +t0v: Nat, +f0n: Nat, +zero: Nat) -> Nat:
  g4a_nb_pick(g4a_tap_in(t1, a, t0v), g4a_tap_in(f1, b, f0n), g4a_nb_real(t1, f1, a, b, f0n), zero)

# 1 + k <= n gives k < n.
def g4a_succ_le_lt(+k: Nat, +n: Nat, h: {Nat.is_le(1n+k, n) == True{} : Bool}) -> {Nat.is_lt(k, n) == True{} : Bool}:
  match k n:
    case 0n 0n:
      L.bool_absurd({Nat.is_lt(0n, 0n) == True{} : Bool}, h)
    case 0n 1n+np:
      {==}
    case 1n+kp 0n:
      L.bool_absurd({Nat.is_lt(1n+kp, 0n) == True{} : Bool}, h)
    case 1n+kp 1n+np:
      g4a_succ_le_lt(kp, np, h)

# s in range of len gives s - 1 < len.
def g4a_in_range_lt(+s: Nat, +len: Nat, h: {g4a_in_range(s, len) == True{} : Bool}) -> {Nat.is_lt(g4a_prev(s), len) == True{} : Bool}:
  match s:
    case 0n:
      L.bool_absurd({Nat.is_lt(0n, len) == True{} : Bool}, h)
    case 1n+sp:
      g4a_succ_le_lt(sp, len, h)

# An in-clip neighbour's row lies below t0v * f0n.
def g4a_nb_real_lt(+s1: Nat, +s2: Nat, +t0v: Nat, +f0n: Nat, h1: {g4a_in_range(s1, t0v) == True{} : Bool}, h2: {g4a_in_range(s2, f0n) == True{} : Bool}) -> {Nat.is_lt(Nat.add(Nat.mul(g4a_prev(s1), f0n), g4a_prev(s2)), Nat.mul(t0v, f0n)) == True{} : Bool}:
  match f0n:
    case 0n:
      G.g_nat_lt_zero_absurd({Nat.is_lt(Nat.add(Nat.mul(g4a_prev(s1), 0n), g4a_prev(s2)), Nat.mul(t0v, 0n)) == True{} : Bool}, g4a_prev(s2), g4a_in_range_lt(s2, 0n, h2))
    case 1n+fp:
      L.nat_split_lt(g4a_prev(s1), g4a_prev(s2), t0v, fp, g4a_in_range_lt(s1, t0v, h1), g4a_in_range_lt(s2, 1n+fp, h2))

# x < p and not z < p give x <= z.
def g4a_below_zero.dec(+x: Nat, +p: Nat, +z: Nat, h: {Nat.is_lt(x, p) == True{} : Bool}, c: Bool, e: {c == Nat.is_lt(z, p) : Bool}) -> {Bool.or(c, Nat.is_le(x, z)) == True{} : Bool}:
  match c:
    case True{}:
      {==}
    case False{}:
      L.nat_le_trans(x, p, z, L.nat_lt_imp_le(x, p, h), L.nat_not_lt_imp_le(z, p, Equal.sym(Bool, False{}, Nat.is_lt(z, p), e)))

def g4a_nb_within.dec(+s1: Nat, +s2: Nat, +t0v: Nat, +f0n: Nat, +z: Nat, c1: Bool, e1: {c1 == g4a_in_range(s1, t0v) : Bool}, c2: Bool, e2: {c2 == g4a_in_range(s2, f0n) : Bool}) -> {Bool.or(Nat.is_lt(z, Nat.mul(t0v, f0n)), Nat.is_le(g4a_nb_pick(c1, c2, Nat.add(Nat.mul(g4a_prev(s1), f0n), g4a_prev(s2)), z), z)) == True{} : Bool}:
  match c1:
    case False{}:
      %Equal.sym(Bool, Nat.is_le(z, z), True{}, L.nat_le_refl(z)) : {Bool.or(Nat.is_lt(z, Nat.mul(t0v, f0n)), _) == True{} : Bool}
      G.g_bool_or_true_r(Nat.is_lt(z, Nat.mul(t0v, f0n)))
    case True{}:
      match c2:
        case False{}:
          %Equal.sym(Bool, Nat.is_le(z, z), True{}, L.nat_le_refl(z)) : {Bool.or(Nat.is_lt(z, Nat.mul(t0v, f0n)), _) == True{} : Bool}
          G.g_bool_or_true_r(Nat.is_lt(z, Nat.mul(t0v, f0n)))
        case True{}:
          g4a_below_zero.dec(Nat.add(Nat.mul(g4a_prev(s1), f0n), g4a_prev(s2)), Nat.mul(t0v, f0n), z, g4a_nb_real_lt(s1, s2, t0v, f0n, Equal.sym(Bool, True{}, g4a_in_range(s1, t0v), e1), Equal.sym(Bool, True{}, g4a_in_range(s2, f0n), e2)), Nat.is_lt(z, Nat.mul(t0v, f0n)), {==})

# promise: every index of the stage-2 gather table stays inside the stage-1 buffer (its rows and the zero row behind them) whenever the clip's rows fit in front of the zero row.
# harm: the device gather reads past the stage-1 buffer into memory the plan gave to another tensor, and the encoder's rows are garbage.
# catches: g4a_nb_pick returns Nat.add(zero, 1n) for an out-of-clip neighbour, one row past the buffer
law g4a_nb_row_within:
  for +t1: Nat
  for +f1: Nat
  for +a: Nat
  for +b: Nat
  for +t0v: Nat
  for +f0n: Nat
  for +z: Nat
  {Bool.or(Nat.is_lt(z, Nat.mul(t0v, f0n)), Nat.is_le(g4a_nb_row(t1, f1, a, b, t0v, f0n, z), z)) == True{} : Bool}

def g4a_nb_row_within(t1, f1, a, b, t0v, f0n, z):
  g4a_nb_within.dec(g4a_tap(t1, a), g4a_tap(f1, b), t0v, f0n, z, g4a_tap_in(t1, a, t0v), {==}, g4a_tap_in(f1, b, f0n), {==})

def g4a_nb_real_row.dec(+s1: Nat, +s2: Nat, +t0v: Nat, +f0n: Nat, +z: Nat, c1: Bool, e1: {c1 == g4a_in_range(s1, t0v) : Bool}, c2: Bool, e2: {c2 == g4a_in_range(s2, f0n) : Bool}) -> {Bool.and(Bool.and(c1, c2), Nat.is_le(Nat.mul(t0v, f0n), g4a_nb_pick(c1, c2, Nat.add(Nat.mul(g4a_prev(s1), f0n), g4a_prev(s2)), z))) == False{} : Bool}:
  match c1:
    case False{}:
      {==}
    case True{}:
      match c2:
        case False{}:
          {==}
        case True{}:
          L.nat_lt_le_false(Nat.add(Nat.mul(g4a_prev(s1), f0n), g4a_prev(s2)), Nat.mul(t0v, f0n), g4a_nb_real_lt(s1, s2, t0v, f0n, Equal.sym(Bool, True{}, g4a_in_range(s1, t0v), e1), Equal.sym(Bool, True{}, g4a_in_range(s2, f0n), e2)))

# promise: a neighbour inside the clip gathers one of the clip's own stage-1 rows, never the zero row or a row behind the clip.
# harm: the encoder's second stage sees zeros (or padding rows) where the clip has sound, and the model hears silence or garbage.
# catches: g4a_nb_pick returns zero for every neighbour, so the second stage reads only the zero row
law g4a_nb_row_real:
  for +t1: Nat
  for +f1: Nat
  for +a: Nat
  for +b: Nat
  for +t0v: Nat
  for +f0n: Nat
  for +z: Nat
  {Bool.and(Bool.and(g4a_tap_in(t1, a, t0v), g4a_tap_in(f1, b, f0n)), Nat.is_le(Nat.mul(t0v, f0n), g4a_nb_row(t1, f1, a, b, t0v, f0n, z))) == False{} : Bool}

def g4a_nb_row_real(t1, f1, a, b, t0v, f0n, z):
  g4a_nb_real_row.dec(g4a_tap(t1, a), g4a_tap(f1, b), t0v, f0n, z, g4a_tap_in(t1, a, t0v), {==}, g4a_tap_in(f1, b, f0n), {==})

def g4a_nb_reads.dec(c1: Bool, c2: Bool, +real: Nat, +z: Nat) -> {Bool.or(Bool.not(Bool.and(c1, c2)), Nat.is_eq(g4a_nb_pick(c1, c2, real, z), real)) == True{} : Bool}:
  match c1:
    case False{}:
      {==}
    case True{}:
      match c2:
        case False{}:
          {==}
        case True{}:
          G.g_nat_eq_refl(real)

# promise: a neighbour inside the clip gathers exactly the stage-1 row the host filled for that position (time 2 t1 + a - 1, bin 2 f1 + b - 1).
# harm: the second stage combines the wrong neighbours (a shifted or mirrored convolution), and the encoder hears a distorted clip.
# catches: g4a_nb_real swaps the axes (g4a_s1_row(g4a_prev(g4a_tap(f1, b)), g4a_prev(g4a_tap(t1, a)), f0n)), so bins are read as frames
law g4a_nb_row_reads_its_row:
  for +t1: Nat
  for +f1: Nat
  for +a: Nat
  for +b: Nat
  for +t0v: Nat
  for +f0n: Nat
  for +z: Nat
  {Bool.or(Bool.not(Bool.and(g4a_in_range(Nat.add(Nat.mul(t1, 2n), a), t0v), g4a_in_range(Nat.add(Nat.mul(f1, 2n), b), f0n))), Nat.is_eq(g4a_nb_row(t1, f1, a, b, t0v, f0n, z), g4a_s1_row(g4a_prev(Nat.add(Nat.mul(t1, 2n), a)), g4a_prev(Nat.add(Nat.mul(f1, 2n), b)), f0n))) == True{} : Bool}

def g4a_nb_row_reads_its_row(t1, f1, a, b, t0v, f0n, z):
  g4a_nb_reads.dec(g4a_tap_in(t1, a, t0v), g4a_tap_in(f1, b, f0n), g4a_s1_row(g4a_prev(Nat.add(Nat.mul(t1, 2n), a)), g4a_prev(Nat.add(Nat.mul(f1, 2n), b)), f0n), z)

def g4a_nb_out.dec(c1: Bool, c2: Bool, +real: Nat, +z: Nat) -> {Bool.or(Bool.and(c1, c2), Nat.is_eq(g4a_nb_pick(c1, c2, real, z), z)) == True{} : Bool}:
  match c1:
    case False{}:
      G.g_nat_eq_refl(z)
    case True{}:
      match c2:
        case False{}:
          G.g_nat_eq_refl(z)
        case True{}:
          {==}

# promise: a neighbour outside the clip gathers exactly the zero row: the convolution's padding and the frames after the clip read silence.
# harm: out-of-clip neighbours read a real stage-1 row (sound where the clip has none), or a row past the zero row.
# catches: g4a_nb_pick returns 0n for an out-of-clip neighbour, so padding reads the clip's first stage-1 row
law g4a_nb_row_outside:
  for +t1: Nat
  for +f1: Nat
  for +a: Nat
  for +b: Nat
  for +t0v: Nat
  for +f0n: Nat
  for +z: Nat
  {Bool.or(Bool.and(g4a_tap_in(t1, a, t0v), g4a_tap_in(f1, b, f0n)), Nat.is_eq(g4a_nb_row(t1, f1, a, b, t0v, f0n, z), z)) == True{} : Bool}

def g4a_nb_row_outside(t1, f1, a, b, t0v, f0n, z):
  g4a_nb_out.dec(g4a_tap_in(t1, a, t0v), g4a_tap_in(f1, b, f0n), g4a_nb_real(t1, f1, a, b, f0n), z)

# ============================================================================
# 4. Recipe rows of a clip
# ============================================================================

# `n` rounded up to a whole number of buckets of `b` (0 for a bucket of 0).
def g4a_round_up(+n: Nat, +b: Nat) -> Nat:
  Nat.mul(Nat.div(Nat.add(n, g4a_prev(b)), b), b)

# Soft tokens of the recipes a clip of `n` tokens runs in: its count rounded up to the bucket `b`,
# at most `max` (the largest recipe the plan holds). Refused on overflow (the counts come from
# flags and the model's processor configuration).
# rusty-bends: total
def g4a_recipe_rows(+n: Nat, +b: Nat, +max: Nat) -> Nat:
  Nat.min(g4a_round_up(n, b), max)

# promise: a clip never runs in a recipe larger than the plan holds.
# harm: the clip's recipe has tensors larger than the buffers planned for them, and its launches write past them.
# catches: g4a_recipe_rows returns g4a_round_up(n, b) (the cap ignored), so a clip near the cap rounds past the plan
law g4a_recipe_rows_within:
  for +n: Nat
  for +b: Nat
  for +m: Nat
  {Nat.is_le(g4a_recipe_rows(n, b, m), m) == True{} : Bool}

def g4a_recipe_rows_within(n, b, m):
  L.nat_min_le_r(g4a_round_up(n, b), m)

def g4a_rows_cover.dec(+n: Nat, +bp: Nat, +m: Nat, c: Bool, e: {c == Nat.is_lt(m, n) : Bool}) -> {Bool.or(c, Nat.is_le(n, g4a_recipe_rows(n, 1n+bp, m))) == True{} : Bool}:
  match c:
    case True{}:
      {==}
    case False{}:
      G.g_nat_le_min(g4a_round_up(n, 1n+bp), m, n, G.g_nat_ceil_div_covers(n, bp), L.nat_not_lt_imp_le(m, n, Equal.sym(Bool, False{}, Nat.is_lt(m, n), e)))

# promise: a clip the plan holds runs in a recipe with a row for each of its tokens.
# harm: the clip's last soft tokens are never computed, and the decoder reads stale feature columns at its last placeholder rows.
# catches: g4a_round_up rounds down (Nat.mul(Nat.div(n, b), b)), so a clip that is not a whole number of buckets loses its last tokens
law g4a_recipe_rows_covers:
  for +n: Nat
  for +bp: Nat
  for +m: Nat
  {Bool.or(Nat.is_lt(m, n), Nat.is_le(n, g4a_recipe_rows(n, 1n+bp, m))) == True{} : Bool}

def g4a_recipe_rows_covers(n, bp, m):
  g4a_rows_cover.dec(n, bp, m, Nat.is_lt(m, n), {==})

def g4a_min_l(+a: Nat, +b: Nat, +h: {Nat.is_le(a, b) == True{} : Bool}) -> {Nat.min(a, b) == a : Nat}:
  match a b:
    case 0n _:
      {==}
    case 1n+ap 0n:
      L.bool_absurd({Nat.min(1n+ap, 0n) == 1n+ap : Nat}, h)
    case 1n+ap 1n+bp:
      %Equal.sym(Nat, Nat.min(ap, bp), ap, g4a_min_l(ap, bp, h)) : {1n+_ == 1n+ap : Nat}
      {==}

def g4a_min_r(+a: Nat, +b: Nat, +h: {Nat.is_le(a, b) == False{} : Bool}) -> {Nat.min(a, b) == b : Nat}:
  match a b:
    case 0n 0n:
      {==}
    case 0n 1n+bp:
      L.bool_absurd_tf({0n == 1n+bp : Nat}, h)
    case 1n+ap 0n:
      {==}
    case 1n+ap 1n+bp:
      %Equal.sym(Nat, Nat.min(ap, bp), bp, g4a_min_r(ap, bp, h)) : {1n+_ == 1n+bp : Nat}
      {==}

def g4a_rows_whole.dec(+q: Nat, +bp: Nat, +m: Nat, c: Bool, +e: {c == Nat.is_le(Nat.mul(q, 1n+bp), m) : Bool}) -> {Bool.or(Nat.is_eq(Nat.min(Nat.mul(q, 1n+bp), m), m), Nat.is_eq(Nat.mod(Nat.min(Nat.mul(q, 1n+bp), m), 1n+bp), 0n)) == True{} : Bool}:
  match c:
    case True{}:
      %Equal.sym(Nat, Nat.min(Nat.mul(q, 1n+bp), m), Nat.mul(q, 1n+bp), g4a_min_l(Nat.mul(q, 1n+bp), m, Equal.sym(Bool, True{}, Nat.is_le(Nat.mul(q, 1n+bp), m), e))) : {Bool.or(Nat.is_eq(_, m), Nat.is_eq(Nat.mod(_, 1n+bp), 0n)) == True{} : Bool}
      %Equal.sym(Nat, Nat.mod(Nat.mul(q, 1n+bp), 1n+bp), 0n, L.nat_mod_mul(q, bp)) : {Bool.or(Nat.is_eq(Nat.mul(q, 1n+bp), m), Nat.is_eq(_, 0n)) == True{} : Bool}
      G.g_bool_or_true_r(Nat.is_eq(Nat.mul(q, 1n+bp), m))
    case False{}:
      %Equal.sym(Nat, Nat.min(Nat.mul(q, 1n+bp), m), m, g4a_min_r(Nat.mul(q, 1n+bp), m, Equal.sym(Bool, False{}, Nat.is_le(Nat.mul(q, 1n+bp), m), e))) : {Bool.or(Nat.is_eq(_, m), Nat.is_eq(Nat.mod(_, 1n+bp), 0n)) == True{} : Bool}
      %Equal.sym(Bool, Nat.is_eq(m, m), True{}, G.g_nat_eq_refl(m)) : {Bool.or(_, Nat.is_eq(Nat.mod(m, 1n+bp), 0n)) == True{} : Bool}
      {==}

# promise: a clip's recipe holds a whole number of buckets, or it is the largest one the plan holds.
# harm: a clip runs in a recipe of a length of its own, so each clip length compiles a new recipe and a raw piece of a whole bucket ends past the recipe's rows.
# catches: g4a_round_up returns n (no rounding), so a clip of 9 tokens runs in a recipe of 9 rows
law g4a_recipe_rows_whole:
  for +n: Nat
  for +bp: Nat
  for +m: Nat
  {Bool.or(Nat.is_eq(g4a_recipe_rows(n, 1n+bp, m), m), Nat.is_eq(Nat.mod(g4a_recipe_rows(n, 1n+bp, m), 1n+bp), 0n)) == True{} : Bool}

def g4a_recipe_rows_whole(n, bp, m):
  g4a_rows_whole.dec(Nat.div(Nat.add(n, bp), 1n+bp), bp, m, Nat.is_le(Nat.mul(Nat.div(Nat.add(n, bp), 1n+bp), 1n+bp), m), {==})

# Feature columns behind a clip's tokens that its recipe may write: less than one bucket.
def g4a_pad_cols(+b: Nat) -> Nat:
  g4a_prev(b)

# promise: the feature buffer keeps less than one bucket of columns for the padding behind a clip.
# harm: the padding allowance grows together with the rows a recipe may write behind its clip, and no bound holds either.
# catches: g4a_pad_cols returns b, so the buffer keeps a whole bucket and a recipe may write one row too many
law g4a_pad_cols_tight:
  for +bp: Nat
  {Nat.is_lt(g4a_pad_cols(1n+bp), 1n+bp) == True{} : Bool}

def g4a_pad_cols_tight(bp):
  L.nat_lt_succ_self(bp)

# promise: a clip's recipe writes no more columns behind its tokens than the feature buffer keeps for them (less than one bucket).
# harm: the recipe writes more padding columns behind the clip's tokens than the feature buffer keeps for them.
# catches: g4a_round_up adds a whole bucket (Nat.mul(1n+Nat.div(n, b), b)), so a clip of whole buckets gets an extra bucket of padding
law g4a_recipe_rows_tight:
  for +n: Nat
  for +bp: Nat
  for +m: Nat
  {Nat.is_le(g4a_recipe_rows(n, 1n+bp, m), Nat.add(n, g4a_pad_cols(1n+bp))) == True{} : Bool}

def g4a_recipe_rows_tight(n, bp, m):
  L.nat_le_trans(g4a_recipe_rows(n, 1n+bp, m), g4a_round_up(n, 1n+bp), Nat.add(n, bp), L.nat_min_le_l(g4a_round_up(n, 1n+bp), m), L.nat_align_down_le(Nat.add(n, bp), bp))

# ============================================================================
# 5. Where a clip's rows land
# ============================================================================

# Feature column a clip's encoder writes its first row to, behind the `before` soft tokens of the
# prompt's earlier images and clips.
def g4a_write_col(before: Nat) -> Nat:
  IV.ikv_feat_next(IV.ikv_feat_start(), before)

# promise: the column a clip's encoder writes its r-th row to is the column the decoder reads at the clip's r-th placeholder row.
# harm: a clip's rows are read at another clip's or an image's placeholders, or one column off, and the model hears the wrong sound.
# catches: g4a_write_col skips the zero column twice (ikv_feat_next(Nat.add(ikv_feat_start(), 1n), before)), so every clip lands one column late
law g4a_write_col_reads:
  for before: Nat
  for r: Nat
  {Nat.add(g4a_write_col(before), r) == IV.ikv_feat_row(True{}, Nat.add(before, r)) : Nat}

def g4a_write_col_reads(before, r):
  {==}

# Soft tokens of the longest clip the plan takes: the request's audio budget, at most the clip
# length the model's processor cuts at.
def g4a_clip_cap(+req: Nat, +cut: Nat) -> Nat:
  Nat.min(req, cut)

# promise: the plan never takes a clip longer than the request budget or the processor's cut.
# harm: the encoder is planned (and a clip admitted) past what a request may bring or what the model's processor makes, and the prompt holds more audio than the context budget counted.
# catches: g4a_clip_cap returns req (the processor's cut ignored)
law g4a_clip_cap_within:
  for +r: Nat
  for +c: Nat
  {Bool.and(Nat.is_le(g4a_clip_cap(r, c), r), Nat.is_le(g4a_clip_cap(r, c), c)) == True{} : Bool}

def g4a_clip_cap_within(r, c):
  %Equal.sym(Bool, Nat.is_le(Nat.min(r, c), r), True{}, L.nat_min_le_l(r, c)) : {Bool.and(_, Nat.is_le(Nat.min(r, c), c)) == True{} : Bool}
  L.nat_min_le_r(r, c)

def g4a_cap_cover_go(+n: Nat, +c: Nat) -> {Bool.or(Nat.is_le(n, Nat.min(n, c)), Nat.is_le(c, Nat.min(n, c))) == True{} : Bool}:
  match n c:
    case 0n _:
      {==}
    case 1n+np 0n:
      {==}
    case 1n+np 1n+cp:
      g4a_cap_cover_go(np, cp)

# promise: the plan takes clips up to the request budget, or up to the processor's cut when that is shorter.
# harm: clips the model's processor makes and the budget allows are refused.
# catches: g4a_clip_cap returns Nat.div(Nat.min(req, cut), 2n), so clips longer than half the cut are refused
law g4a_clip_cap_covers:
  for +r: Nat
  for +c: Nat
  {Bool.or(Nat.is_le(r, g4a_clip_cap(r, c)), Nat.is_le(c, g4a_clip_cap(r, c))) == True{} : Bool}

def g4a_clip_cap_covers(r, c):
  g4a_cap_cover_go(r, c)
# Columns of the feature buffer of a request with images and clips: column 0 (what text rows read),
# a column for each of `img` image and `aud` audio soft tokens, then room for the padding columns
# the last recipe writes behind its tokens (`ip` an image's, `ap` a clip's). Refused on overflow:
# every count comes from operator flags.
# rusty-bends: total
def g4a_feat_cols(img: Nat, aud: Nat, ip: Nat, ap: Nat) -> Nat:
  IV.ikv_feat_cols(Nat.add(img, aud), Nat.max(ip, ap))

# promise: the feature buffer holds the zero column, every image and audio soft token a request may bring, and the padding behind the last image's or the last clip's tokens.
# harm: a request within both budgets is refused at its last write, or (were the check missing) a recipe writes past the buffer.
# catches: g4a_feat_cols drops the audio tokens (IV.ikv_feat_cols(img, Nat.max(ip, ap))), so a request with images and clips runs out of columns
law g4a_feat_cols_hold:
  for +i: Nat
  for +a: Nat
  for +ip: Nat
  for +ap: Nat
  {Bool.and(Nat.is_le(Nat.add(1n+Nat.add(i, a), ap), g4a_feat_cols(i, a, ip, ap)), Nat.is_le(Nat.add(1n+Nat.add(i, a), ip), g4a_feat_cols(i, a, ip, ap))) == True{} : Bool}

def g4a_feat_cols_hold(i, a, ip, ap):
  %Equal.sym(Bool, Nat.is_le(Nat.add(1n+Nat.add(i, a), ap), Nat.add(1n+Nat.add(i, a), Nat.max(ip, ap))), True{}, L.nat_add_le_mono(1n+Nat.add(i, a), 1n+Nat.add(i, a), ap, Nat.max(ip, ap), L.nat_le_refl(1n+Nat.add(i, a)), L.nat_max_ge_r(ip, ap))) : {Bool.and(_, Nat.is_le(Nat.add(1n+Nat.add(i, a), ip), Nat.add(1n+Nat.add(i, a), Nat.max(ip, ap)))) == True{} : Bool}
  L.nat_add_le_mono(1n+Nat.add(i, a), 1n+Nat.add(i, a), ip, Nat.max(ip, ap), L.nat_le_refl(1n+Nat.add(i, a)), L.nat_max_ge_l(ip, ap))

def g4a_max_le_add(+a: Nat, +b: Nat) -> {Nat.is_le(Nat.max(a, b), Nat.add(a, b)) == True{} : Bool}:
  match a b:
    case 0n _:
      L.nat_le_refl(b)
    case 1n+ap 0n:
      %L.nat_add_comm(0n, 1n+ap) : {Nat.is_le(1n+ap, _) == True{} : Bool}
      L.nat_le_refl(1n+ap)
    case 1n+ap 1n+bp:
      %Equal.sym(Nat, Nat.add(ap, 1n+bp), 1n+Nat.add(ap, bp), L.nat_add_succ_r(ap, bp)) : {Nat.is_le(Nat.max(ap, bp), _) == True{} : Bool}
      L.nat_le_succ_r(Nat.max(ap, bp), Nat.add(ap, bp), g4a_max_le_add(ap, bp))

# promise: the feature buffer holds at most the zero column, the request's soft tokens and the padding of one image and one clip.
# harm: the buffer grows past what its writes can reach, and card memory the context needs is held by columns nobody writes.
# catches: g4a_feat_cols counts the tokens twice (IV.ikv_feat_cols(Nat.mul(Nat.add(img, aud), 2n), Nat.max(ip, ap)))
law g4a_feat_cols_tight:
  for +i: Nat
  for +a: Nat
  for +ip: Nat
  for +ap: Nat
  {Nat.is_le(g4a_feat_cols(i, a, ip, ap), Nat.add(1n+Nat.add(i, a), Nat.add(ip, ap))) == True{} : Bool}

def g4a_feat_cols_tight(i, a, ip, ap):
  L.nat_add_le_mono(1n+Nat.add(i, a), 1n+Nat.add(i, a), Nat.max(ip, ap), Nat.add(ip, ap), L.nat_le_refl(1n+Nat.add(i, a)), g4a_max_le_add(ip, ap))

# ============================================================================
# 6. The raw form (the 12B): one soft token per frame of samples
# ============================================================================

# Soft tokens of a clip of `n` samples in frames of `spt` samples, the last zero-padded:
# ceil(n / spt) (0 for frames of 0 samples).
def g4a_raw_tokens(+n: Nat, +spt: Nat) -> Nat:
  Nat.div(Nat.add(n, g4a_prev(spt)), spt)

# promise: the raw form's soft tokens cover every sample of the clip.
# harm: the last samples of a clip get no soft token, and the model hears a clip cut short.
# catches: g4a_raw_tokens rounds down (Nat.div(n, spt)), so the zero-padded last frame is dropped
law g4a_raw_tokens_cover:
  for +n: Nat
  for +sp: Nat
  {Nat.is_le(n, Nat.mul(g4a_raw_tokens(n, 1n+sp), 1n+sp)) == True{} : Bool}

def g4a_raw_tokens_cover(n, sp):
  G.g_nat_ceil_div_covers(n, sp)

# promise: the raw form makes no soft token without a sample in its frame: less than one frame of padding.
# harm: the prompt reserves placeholder rows for frames of padding alone, more than the model's processor makes.
# catches: g4a_raw_tokens adds a whole frame (Nat.div(Nat.add(n, spt), spt)), so a clip of whole frames gets an extra token
law g4a_raw_tokens_tight:
  for +n: Nat
  for +sp: Nat
  {Nat.is_le(Nat.mul(g4a_raw_tokens(n, 1n+sp), 1n+sp), Nat.add(n, sp)) == True{} : Bool}

def g4a_raw_tokens_tight(n, sp):
  L.nat_align_down_le(Nat.add(n, sp), sp)

# Rows of the clip that the raw recipe's piece starting at clip row `at` holds: the clip's rows left
# from `at`, at most the recipe's `r` rows (the rest of the piece is zero).
def g4a_piece_have(+t: Nat, +at: Nat, +r: Nat) -> Nat:
  Nat.min(Nat.sub(t, at), r)

def g4a_piece_in.dec(+t: Nat, +a: Nat, +r: Nat, c: Bool, e: {c == Nat.is_lt(t, a) : Bool}) -> {Bool.or(c, Nat.is_le(Nat.add(g4a_piece_have(t, a, r), a), t)) == True{} : Bool}:
  match c:
    case True{}:
      {==}
    case False{}:
      +h = L.nat_not_lt_imp_le(t, a, Equal.sym(Bool, False{}, Nat.is_lt(t, a), e))
      %L.nat_sub_add_cancel(t, a, h) : {Nat.is_le(Nat.add(g4a_piece_have(t, a, r), a), _) == True{} : Bool}
      L.nat_add_le_mono(g4a_piece_have(t, a, r), Nat.sub(t, a), a, a, L.nat_min_le_l(Nat.sub(t, a), r), L.nat_le_refl(a))

# promise: a piece of the raw recipe holds at most its rows, and reads only rows of the clip (none at or past its end).
# harm: the host copies samples past the clip's frames into the piece, or more rows than the recipe's input buffer holds.
# catches: g4a_piece_have returns r (a full piece always), so the last piece reads past the clip
law g4a_piece_have_within:
  for +t: Nat
  for +a: Nat
  for +r: Nat
  {Bool.and(Nat.is_le(g4a_piece_have(t, a, r), r), Bool.or(Nat.is_lt(t, a), Nat.is_le(Nat.add(g4a_piece_have(t, a, r), a), t))) == True{} : Bool}

def g4a_piece_have_within(t, a, r):
  %Equal.sym(Bool, Nat.is_le(g4a_piece_have(t, a, r), r), True{}, L.nat_min_le_r(Nat.sub(t, a), r)) : {Bool.and(_, Bool.or(Nat.is_lt(t, a), Nat.is_le(Nat.add(g4a_piece_have(t, a, r), a), t))) == True{} : Bool}
  g4a_piece_in.dec(t, a, r, Nat.is_lt(t, a), {==})

# promise: a piece takes a full piece of the clip's rows, or every row the clip has left from its start: no sample of the clip is skipped.
# harm: samples in the middle or at the end of a clip are dropped (left zero), and the model hears gaps.
# catches: g4a_piece_have returns Nat.min(Nat.sub(t, at), g4a_prev(r)), so every piece drops one row
law g4a_piece_have_covers:
  for +t: Nat
  for +a: Nat
  for +r: Nat
  {Bool.or(Nat.is_le(Nat.sub(t, a), g4a_piece_have(t, a, r)), Nat.is_le(r, g4a_piece_have(t, a, r))) == True{} : Bool}

def g4a_piece_have_covers(t, a, r):
  g4a_cap_cover_go(Nat.sub(t, a), r)

# Clip row the raw recipe's k-th piece of `r` rows starts at.
def g4a_piece_at(+k: Nat, +r: Nat) -> Nat:
  Nat.mul(k, r)

# promise: the raw recipe's first piece starts at the clip's first row.
# harm: the clip's first rows are never embedded, and the decoder reads stale columns at the clip's first placeholders.
# catches: g4a_piece_at returns Nat.add(Nat.mul(k, r), 1n), so every piece starts one row late
law g4a_piece_at_first:
  for +r: Nat
  {g4a_piece_at(0n, r) == 0n : Nat}

def g4a_piece_at_first(r):
  {==}

# promise: each piece of the raw recipe starts where the previous piece's rows end: pieces neither overlap nor leave rows between them.
# harm: a stride past the piece size skips clip rows (gaps the model hears as silence), a shorter one embeds rows twice and writes past the planned columns.
# catches: g4a_piece_at returns Nat.mul(k, Nat.add(r, r)), a stride of two pieces, so every other piece of the clip is skipped
law g4a_piece_at_abut:
  for +k: Nat
  for +r: Nat
  {Nat.add(g4a_piece_at(k, r), r) == g4a_piece_at(1n+k, r) : Nat}

def g4a_piece_at_abut(k, r):
  L.nat_add_comm(Nat.mul(k, r), r)
