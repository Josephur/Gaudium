# Qwen3.5 / 3.8 model given as a GGUF file: where its MTP head comes from.
# A GGUF file of this family may carry the MTP block itself (`nextn_predict_layers` > 0), or the
# converter may have written it into a file of its own (`mtp*.gguf`) beside the model. The Rust
# shell walks the `mtp*.gguf` files beside a model without a head, in name order, and folds each
# through `qgm_step` (from `MmpNone{}`): whether the file carries an MTP block, whether it is of
# the model's architecture, its hidden size and trunk layer count beside the model's, its
# position and its preference rank. The fold is the projector file's first-best-rank rule
# (`mmp_step` of inkling2_mmproj.bend). `qgm_head` then decides the head the model runs with.
# Formally specifies and proves:
#   - A file without an MTP block, of another architecture, or whose hidden size or trunk layer
#     count differs from the model's leaves the choice exactly as it was: it is never chosen
#   - A file that matches always leaves a choice behind, and the choice is always the file just
#     seen or the earlier one (one of the candidates)
#   - A model with its own head always has a head; a model without one has a head exactly when a
#     file was chosen, and then the head is read from that file

import Base
import lemmas.bend as G
import inkling2_vision.bend as IV
import inkling2_mmproj.bend as MP

# ============================================================================
# 1. Types
# ============================================================================

# The MTP head a GGUF model runs with.
type QgHead is Data:
  QgOwn{}              # the block the model's own file carries
  QgFile{index: Nat}   # the block of candidate file `index` (in name order)
  QgNone{}             # none: speculative decoding with an MTP head is refused

# ============================================================================
# 2. Functions called by the Rust shell
# ============================================================================

# Whether a candidate file serves as the model's MTP head: it carries an MTP block (`head`), it
# is of the model's architecture (`arch`), and its hidden size and trunk layer count are the
# model's.
def qgm_matches(head: Bool, arch: Bool, +hid: Nat, +model_hid: Nat, +layers: Nat, +model_layers: Nat) -> Bool:
  Bool.and(head, Bool.and(arch, Bool.and(Nat.is_eq(hid, model_hid), Nat.is_eq(layers, model_layers))))

# One candidate folded into the choice: file `i` of preference rank `rank`.
def qgm_step(head: Bool, arch: Bool, +hid: Nat, +model_hid: Nat, +layers: Nat, +model_layers: Nat, best: MP.MmpPick, +i: Nat, +rank: Nat) -> MP.MmpPick:
  MP.mmp_step(qgm_matches(head, arch, hid, model_hid, layers, model_layers), best, i, rank)

# The head of a model that carries one itself (`own`) or not, with the choice `pick` among the
# candidate files beside it.
def qgm_head(own: Bool, pick: MP.MmpPick) -> QgHead:
  match own:
    case True{}:
      QgOwn{}
    case False{}:
      match pick:
        case MP.MmpNone{}:
          QgNone{}
        case MP.MmpAt{pi, pr}:
          QgFile{pi}

# Whether the model runs with an MTP head.
def qgm_has_head(h: QgHead) -> Bool:
  match h:
    case QgOwn{}:
      True{}
    case QgFile{fi}:
      True{}
    case QgNone{}:
      False{}

# The file the head is read from, or `d` when it is read from no candidate file.
def qgm_file_or(h: QgHead, +d: Nat) -> Nat:
  match h:
    case QgOwn{}:
      d
    case QgFile{fi}:
      fi
    case QgNone{}:
      d

# ============================================================================
# 3. Laws
# ============================================================================

# promise: a file without an MTP block leaves the choice exactly as it was, so it is never chosen as the head
# harm: a trunk-only file or a projector would be read as the MTP block's weights
# catches: the MTP-block check dropped from qgm_matches
law qgm_no_head_keeps:
  for arch: Bool
  for +hid: Nat
  for +model_hid: Nat
  for +layers: Nat
  for +model_layers: Nat
  for best: MP.MmpPick
  for +i: Nat
  for +rank: Nat
  {qgm_step(False{}, arch, hid, model_hid, layers, model_layers, best, i, rank) == best : MP.MmpPick}

def qgm_no_head_keeps(arch, hid, model_hid, layers, model_layers, best, i, rank):
  {==}

# promise: a file of another architecture leaves the choice exactly as it was, so it is never chosen as the head
# harm: the MTP block of another model family would draft for this one
# catches: the architecture check dropped from qgm_matches
law qgm_other_arch_keeps:
  for head: Bool
  for +hid: Nat
  for +model_hid: Nat
  for +layers: Nat
  for +model_layers: Nat
  for best: MP.MmpPick
  for +i: Nat
  for +rank: Nat
  {qgm_step(head, False{}, hid, model_hid, layers, model_layers, best, i, rank) == best : MP.MmpPick}

def qgm_other_arch_keeps(head, hid, model_hid, layers, model_layers, best, i, rank):
  match head:
    case False{}:
      {==}
    case True{}:
      {==}

# promise: a file wider than the model's hidden size leaves the choice exactly as it was, so it is never chosen as the head
# harm: the head would read the model's hidden states with the wrong width
# catches: the hidden-size check dropped from qgm_matches
law qgm_wider_keeps:
  for head: Bool
  for arch: Bool
  for +model_hid: Nat
  for +e: Nat
  for +layers: Nat
  for +model_layers: Nat
  for best: MP.MmpPick
  for +i: Nat
  for +rank: Nat
  {qgm_step(head, arch, Nat.add(1n+model_hid, e), model_hid, layers, model_layers, best, i, rank) == best : MP.MmpPick}

def qgm_wider_keeps(head, arch, model_hid, e, layers, model_layers, best, i, rank):
  match head:
    case False{}:
      {==}
    case True{}:
      match arch:
        case False{}:
          {==}
        case True{}:
          %Equal.sym(Bool, Nat.is_eq(Nat.add(1n+model_hid, e), model_hid), False{}, IV.ikv_over_ne(model_hid, e)) : {MP.mmp_step(Bool.and(_, Nat.is_eq(layers, model_layers)), best, i, rank) == best : MP.MmpPick}
          {==}

# promise: a file narrower than the model's hidden size leaves the choice exactly as it was, so it is never chosen as the head
# harm: the head would read the model's hidden states with the wrong width
# catches: the hidden-size check replaced by hid <= model_hid
law qgm_narrower_keeps:
  for head: Bool
  for arch: Bool
  for +hid: Nat
  for +e: Nat
  for +layers: Nat
  for +model_layers: Nat
  for best: MP.MmpPick
  for +i: Nat
  for +rank: Nat
  {qgm_step(head, arch, hid, Nat.add(1n+hid, e), layers, model_layers, best, i, rank) == best : MP.MmpPick}

def qgm_narrower_keeps(head, arch, hid, e, layers, model_layers, best, i, rank):
  match head:
    case False{}:
      {==}
    case True{}:
      match arch:
        case False{}:
          {==}
        case True{}:
          %Equal.sym(Bool, Nat.is_eq(hid, Nat.add(1n+hid, e)), False{}, IV.ikv_under_ne(hid, e)) : {MP.mmp_step(Bool.and(_, Nat.is_eq(layers, model_layers)), best, i, rank) == best : MP.MmpPick}
          {==}

# promise: a file of more trunk layers than the model's leaves the choice exactly as it was, so it is never chosen as the head
# harm: the head of another model of the family, trained on other hidden states, would draft for this one
# catches: the layer-count check dropped from qgm_matches
law qgm_more_layers_keeps:
  for head: Bool
  for arch: Bool
  for +hid: Nat
  for +model_hid: Nat
  for +model_layers: Nat
  for +e: Nat
  for best: MP.MmpPick
  for +i: Nat
  for +rank: Nat
  {qgm_step(head, arch, hid, model_hid, Nat.add(1n+model_layers, e), model_layers, best, i, rank) == best : MP.MmpPick}

def qgm_more_layers_keeps(head, arch, hid, model_hid, model_layers, e, best, i, rank):
  match head:
    case False{}:
      {==}
    case True{}:
      match arch:
        case False{}:
          {==}
        case True{}:
          %Equal.sym(Bool, Nat.is_eq(Nat.add(1n+model_layers, e), model_layers), False{}, IV.ikv_over_ne(model_layers, e)) : {MP.mmp_step(Bool.and(Nat.is_eq(hid, model_hid), _), best, i, rank) == best : MP.MmpPick}
          %Equal.sym(Bool, Bool.and(Nat.is_eq(hid, model_hid), False{}), False{}, G.g_bool_and_false_r(Nat.is_eq(hid, model_hid))) : {MP.mmp_step(_, best, i, rank) == best : MP.MmpPick}
          {==}

# promise: a file of fewer trunk layers than the model's leaves the choice exactly as it was, so it is never chosen as the head
# harm: the head of another model of the family, trained on other hidden states, would draft for this one
# catches: the layer-count check replaced by layers <= model_layers
law qgm_fewer_layers_keeps:
  for head: Bool
  for arch: Bool
  for +hid: Nat
  for +model_hid: Nat
  for +layers: Nat
  for +e: Nat
  for best: MP.MmpPick
  for +i: Nat
  for +rank: Nat
  {qgm_step(head, arch, hid, model_hid, layers, Nat.add(1n+layers, e), best, i, rank) == best : MP.MmpPick}

def qgm_fewer_layers_keeps(head, arch, hid, model_hid, layers, e, best, i, rank):
  match head:
    case False{}:
      {==}
    case True{}:
      match arch:
        case False{}:
          {==}
        case True{}:
          %Equal.sym(Bool, Nat.is_eq(layers, Nat.add(1n+layers, e)), False{}, IV.ikv_under_ne(layers, e)) : {MP.mmp_step(Bool.and(Nat.is_eq(hid, model_hid), _), best, i, rank) == best : MP.MmpPick}
          %Equal.sym(Bool, Bool.and(Nat.is_eq(hid, model_hid), False{}), False{}, G.g_bool_and_false_r(Nat.is_eq(hid, model_hid))) : {MP.mmp_step(_, best, i, rank) == best : MP.MmpPick}
          {==}

# promise: after a file that matches the model has been seen, some file is always chosen
# harm: a GGUF model with its MTP head in a file beside it would refuse MTP drafting
# catches: qgm_step that never chooses (best returned for every file)
law qgm_match_chooses:
  for +hid: Nat
  for +layers: Nat
  for best: MP.MmpPick
  for +i: Nat
  for +rank: Nat
  {MP.mmp_some(qgm_step(True{}, True{}, hid, hid, layers, layers, best, i, rank)) == True{} : Bool}

def qgm_match_chooses(hid, layers, best, i, rank):
  %Equal.sym(Bool, Nat.is_eq(hid, hid), True{}, MP.mmp_eq_refl(hid)) : {MP.mmp_some(MP.mmp_step(Bool.and(True{}, Bool.and(True{}, Bool.and(_, Nat.is_eq(layers, layers)))), best, i, rank)) == True{} : Bool}
  %Equal.sym(Bool, Nat.is_eq(layers, layers), True{}, MP.mmp_eq_refl(layers)) : {MP.mmp_some(MP.mmp_step(Bool.and(True{}, Bool.and(True{}, Bool.and(True{}, _))), best, i, rank)) == True{} : Bool}
  MP.mmp_match_chooses(best, i, rank)

# promise: the chosen file is always the file just seen or the earlier choice, so it is always one of the candidates
# harm: an index past the candidate list would name no file or another one
# catches: the new file chosen under the index of the one before it
law qgm_choice_is_candidate:
  for head: Bool
  for arch: Bool
  for +hid: Nat
  for +model_hid: Nat
  for +layers: Nat
  for +model_layers: Nat
  for best: MP.MmpPick
  for +i: Nat
  for +rank: Nat
  {MP.mmp_index_from(qgm_step(head, arch, hid, model_hid, layers, model_layers, best, i, rank), best, i) == True{} : Bool}

def qgm_choice_is_candidate(head, arch, hid, model_hid, layers, model_layers, best, i, rank):
  MP.mmp_choice_is_candidate(qgm_matches(head, arch, hid, model_hid, layers, model_layers), best, i, rank)

# promise: a model that carries its own MTP block always runs with a head, whatever lies beside it
# harm: a GGUF model with its head inside would refuse MTP drafting
# catches: the model's own head ignored, the head taken only from a file
law qgm_own_has_head:
  for pick: MP.MmpPick
  {qgm_has_head(qgm_head(True{}, pick)) == True{} : Bool}

def qgm_own_has_head(pick):
  {==}

# promise: a model without its own MTP block and with no file chosen has no head, so MTP drafting is refused rather than run with weights that are not there
# harm: the MTP step would read tensors the store does not hold
# catches: a missing head reported as the model's own
law qgm_nothing_no_head:
  {qgm_has_head(qgm_head(False{}, MP.MmpNone{})) == False{} : Bool}

def qgm_nothing_no_head():
  {==}

# promise: a model without its own MTP block for which a file was chosen has a head, so MTP drafting is not refused
# harm: a GGUF model with its MTP head in a file beside it would refuse MTP drafting
# catches: the chosen file ignored for a model without its own head
law qgm_chosen_file_used:
  for +i: Nat
  for +rank: Nat
  {qgm_has_head(qgm_head(False{}, MP.MmpAt{i, rank})) == True{} : Bool}

def qgm_chosen_file_used(i, rank):
  {==}

# promise: a model without its own MTP block reads its head from the chosen file, and from no other file
# harm: the head would be read from another file than the one the search checked against the model, or from no file while MTP drafting runs
# catches: the chosen file's index off by one
law qgm_file_is_choice:
  for +i: Nat
  for +rank: Nat
  for +d: Nat
  {qgm_file_or(qgm_head(False{}, MP.MmpAt{i, rank}), d) == i : Nat}

def qgm_file_is_choice(i, rank, d):
  {==}

# promise: with no file chosen, the head is never read from a candidate file
# harm: the head would be read from a file the search refused
# catches: no choice read as the first candidate file
law qgm_no_choice_no_file:
  for own: Bool
  for +d: Nat
  {qgm_file_or(qgm_head(own, MP.MmpNone{}), d) == d : Nat}

def qgm_no_choice_no_file(own, d):
  match own:
    case True{}:
      {==}
    case False{}:
      {==}
