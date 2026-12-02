# Slice — Verified Audio Frames
# Formally specifies and proves the counting of the Gemma 4 audio frontend: how many samples of
# a clip are read, which feature frames hold only real samples, and how many soft tokens the
# prompt reserves for the clip (the rows the audio encoder will write there).
#
# The frontend (the model's feature extractor) prepends half a frame of zeros and cuts a frame
# every `hop` samples; frame i counts only when the last sample of its window, sample
# i * hop + w of the clip (w = the window past the prepended zeros), is a real sample. Two
# stride-2 subsampling stages then keep every fourth frame. A clip is cut to `cap` samples first.
# The window, hop and cap are the shell's constants (the model's processor configuration); the
# laws hold for any of them.

import Base
import nat_lemmas.bend as L
import lemmas.bend as G

# ============================================================================
# 1. Samples read
# ============================================================================

# The samples of a clip of `n` samples that are read: at most `cap`.
def af_samples(+n: Nat, +cap: Nat) -> Nat:
  Nat.min(n, cap)

# promise: no more samples are read than the clip holds or the cap allows.
# harm: the feature pass reads past the end of the decoded clip, or a long clip makes more frames than the encoder plan holds.
# catches: af_samples returns n (the cap ignored), so a clip longer than the cap is read whole
law af_samples_within:
  for +n: Nat
  for +c: Nat
  {Bool.and(Nat.is_le(af_samples(n, c), n), Nat.is_le(af_samples(n, c), c)) == True{} : Bool}

def af_samples_within(n, c):
  %Equal.sym(Bool, Nat.is_le(Nat.min(n, c), n), True{}, L.nat_min_le_l(n, c)) : {Bool.and(_, Nat.is_le(Nat.min(n, c), c)) == True{} : Bool}
  L.nat_min_le_r(n, c)

# The whole clip is read, or the cap is reached.
def af_samples_cover_go(+n: Nat, +c: Nat) -> {Bool.or(Nat.is_le(n, Nat.min(n, c)), Nat.is_le(c, Nat.min(n, c))) == True{} : Bool}:
  match n c:
    case 0n _:
      {==}
    case 1n+np 0n:
      {==}
    case 1n+np 1n+cp:
      af_samples_cover_go(np, cp)

# promise: a clip is read whole unless it is longer than the cap, and then the cap's worth is read.
# harm: the end of a clip is dropped silently, and the model hears less than it was sent.
# catches: af_samples returns Nat.pred(Nat.min(n, cap)), so the last sample of every clip is dropped
law af_samples_covers:
  for +n: Nat
  for +c: Nat
  {Bool.or(Nat.is_le(n, af_samples(n, c)), Nat.is_le(c, af_samples(n, c))) == True{} : Bool}

def af_samples_covers(n, c):
  af_samples_cover_go(n, c)

# The samples a resampler makes from `len` samples at `from` Hz for `to` Hz: the whole clip at the
# new rate (len * to / from, rounded down), at most `cap`. (0 for a rate of 0.)
def af_rate_len(+len: Nat, +from: Nat, +to: Nat) -> Nat:
  Nat.div(Nat.mul(len, to), from)

# promise: the last sample made at the new rate lies inside the clip: (count - 1) * from < len * to.
# harm: output samples are made for times past the end of the clip, from the interpolation's zero padding or past the decoded buffer.
# catches: af_rate_len swaps the rates (len * from / to), so a 48 kHz file makes nine times too many samples
law af_rate_len_inside:
  for +l: Nat
  for +f: Nat
  for +t: Nat
  {Bool.or(Nat.is_eq(f, 0n), Nat.is_lt(Nat.mul(af_rate_len(l, f, t), f), Nat.add(Nat.mul(l, t), f))) == True{} : Bool}

def af_rate_len_inside(l, f, t):
  match f:
    case 0n:
      {==}
    case 1n+fp:
      L.nat_le_lt_trans(Nat.mul(Nat.div(Nat.mul(l, t), 1n+fp), 1n+fp), Nat.mul(l, t), Nat.add(Nat.mul(l, t), 1n+fp), L.nat_align_down_le(Nat.mul(l, t), fp), G.g_nat_lt_add_succ(Nat.mul(l, t), fp))

# promise: the samples made at the new rate fall short of the clip's length by less than one sample.
# harm: the end of a resampled clip is dropped silently.
# catches: af_rate_len returns len (the rates ignored), so a 4 kHz clip keeps a quarter of its samples
law af_rate_len_covers:
  for +l: Nat
  for +f: Nat
  for +t: Nat
  {Bool.or(Nat.is_eq(f, 0n), Nat.is_lt(Nat.mul(l, t), Nat.mul(1n+af_rate_len(l, f, t), f))) == True{} : Bool}

def af_rate_len_covers(l, f, t):
  match f:
    case 0n:
      {==}
    case 1n+fp:
      %L.nat_div_mod_r(Nat.mul(l, t), fp) : {Nat.is_lt(_, Nat.add(1n+fp, Nat.mul(Nat.div(Nat.mul(l, t), 1n+fp), 1n+fp))) == True{} : Bool}
      %L.nat_add_comm(Nat.mul(Nat.div(Nat.mul(l, t), 1n+fp), 1n+fp), 1n+fp) : {Nat.is_lt(Nat.add(Nat.mul(Nat.div(Nat.mul(l, t), 1n+fp), 1n+fp), Nat.mod(Nat.mul(l, t), 1n+fp)), _) == True{} : Bool}
      L.nat_add_lt_l(Nat.mul(Nat.div(Nat.mul(l, t), 1n+fp), 1n+fp), Nat.mod(Nat.mul(l, t), 1n+fp), 1n+fp, L.nat_mod_lt(Nat.mul(l, t), fp))

def af_resampled(+len: Nat, +from: Nat, +to: Nat, +cap: Nat) -> Nat:
  af_samples(af_rate_len(len, from, to), cap)

# promise: a resampler never makes more samples than the clip lasts at the new rate or the cap allows.
# harm: the output buffer is sized past the cap (memory a client controls), or samples are made past the end of the clip.
# catches: af_resampled returns af_rate_len(len, from, to) (the cap ignored), so a long or low-rate file is resampled whole
law af_resampled_within:
  for +l: Nat
  for +f: Nat
  for +t: Nat
  for +c: Nat
  {Bool.and(Nat.is_le(af_resampled(l, f, t, c), af_rate_len(l, f, t)), Nat.is_le(af_resampled(l, f, t, c), c)) == True{} : Bool}

def af_resampled_within(l, f, t, c):
  af_samples_within(af_rate_len(l, f, t), c)

# promise: a resampler makes the whole clip at the new rate unless it is longer than the cap, and then the cap's worth.
# harm: the end of a resampled clip is dropped silently.
# catches: af_resampled returns Nat.pred of the count, so the last sample of every resampled clip is dropped
law af_resampled_covers:
  for +l: Nat
  for +f: Nat
  for +t: Nat
  for +c: Nat
  {Bool.or(Nat.is_le(af_rate_len(l, f, t), af_resampled(l, f, t, c)), Nat.is_le(c, af_resampled(l, f, t, c))) == True{} : Bool}

def af_resampled_covers(l, f, t, c):
  af_samples_covers(af_rate_len(l, f, t), c)

# ============================================================================
# 2. Real frames
# ============================================================================

# Frame i of a clip of `n` read samples holds only real samples: its window's last sample,
# i * hop + w, lies inside the clip.
def af_frame_real(+i: Nat, +n: Nat, +w: Nat, +hop: Nat) -> Bool:
  Nat.is_lt(Nat.add(Nat.mul(i, hop), w), n)

# promise: a frame counted as real never reads a sample at or past the end of the clip.
# harm: the feature pass reads past the decoded samples (garbage or a fault), and the clip's last frame is not what the model's processor makes.
# catches: af_frame_real tests Nat.is_le (i * hop + w <= n), counting a frame whose window ends one sample past the clip
law af_frame_real_inside:
  for +i: Nat
  for +n: Nat
  for +w: Nat
  for +hop: Nat
  {Bool.and(af_frame_real(i, n, w, hop), Nat.is_le(n, Nat.add(Nat.mul(i, hop), w))) == False{} : Bool}

def af_frame_real_inside(i, n, w, hop):
  G.g_lt_le_excl(Nat.add(Nat.mul(i, hop), w), n)

# a < b or b <= a.
def af_lt_or_le(+a: Nat, +b: Nat) -> {Bool.or(Nat.is_lt(a, b), Nat.is_le(b, a)) == True{} : Bool}:
  match a b:
    case 0n 0n:
      {==}
    case 0n 1n+bp:
      {==}
    case 1n+ap 0n:
      {==}
    case 1n+ap 1n+bp:
      af_lt_or_le(ap, bp)

# promise: a frame whose window's last sample lies inside the clip is counted as real.
# harm: the end of a clip (or all of it) gets no frames and no tokens, and the model hears less than it was sent.
# catches: af_frame_real returns False{}, so every clip makes no frames
law af_frame_real_complete:
  for +i: Nat
  for +n: Nat
  for +w: Nat
  for +hop: Nat
  {Bool.or(af_frame_real(i, n, w, hop), Nat.is_le(n, Nat.add(Nat.mul(i, hop), w))) == True{} : Bool}

def af_frame_real_complete(i, n, w, hop):
  af_lt_or_le(Nat.add(Nat.mul(i, hop), w), n)

# ============================================================================
# 3. Soft tokens
# ============================================================================

# Soft tokens of `f` real frames: two stride-2 stages keep frames 0, 4, 8, ...: ceil(f / 4).
def af_tokens(+f: Nat) -> Nat:
  Nat.div(Nat.add(f, 3n), 4n)

# promise: the soft tokens cover every real frame: four frames per token, none left out.
# harm: the prompt reserves fewer placeholder rows than the encoder writes, and the last rows land on the text after the clip.
# catches: af_tokens returns Nat.div(f, 4n) (rounded down), so the last frames of a clip get no token
law af_tokens_cover:
  for +f: Nat
  {Nat.is_le(f, Nat.mul(af_tokens(f), 4n)) == True{} : Bool}

def af_tokens_cover(f):
  G.g_nat_ceil_div_covers(f, 3n)

# promise: no soft token is reserved without a real frame behind it: fewer than four frames per token are left over.
# harm: the prompt holds placeholder rows the encoder never writes, and the model reads stale embedding rows.
# catches: af_tokens returns Nat.div(Nat.add(f, 4n), 4n), so a clip of 0 frames gets one token
law af_tokens_tight:
  for +f: Nat
  {Nat.is_le(Nat.mul(af_tokens(f), 4n), Nat.add(f, 3n)) == True{} : Bool}

def af_tokens_tight(f):
  %L.nat_div_mod_r(Nat.add(f, 3n), 3n) : {Nat.is_le(Nat.mul(Nat.div(Nat.add(f, 3n), 4n), 4n), _) == True{} : Bool}
  L.nat_add_le_r(Nat.mul(Nat.div(Nat.add(f, 3n), 4n), 4n), Nat.mod(Nat.add(f, 3n), 4n))
