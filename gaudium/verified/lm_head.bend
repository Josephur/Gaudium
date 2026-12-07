# Verified readout-matrix (`lm_head`) precision core
# Formally specifies and proves the two decisions of the opt-in FP8 readout matrix:
#   - Whether a load keeps the BF16 readout matrix, replaces it by `fp8_143` codes, or is refused
#     (the request, tied embeddings, the engine family, the trunk's weight precision)
#   - Whether the recipes of a load agree on that one matrix (the K=0 readout, every verify step
#     and every drafter that shares the readout read the same bytes, or the tokens of a
#     speculative step are not those of K=0)

import Base

# ============================================================================
# 1. Which readout matrix a load runs
# ============================================================================

type LmHeadPlan is Data:
  LmHeadBf16{}
  LmHeadFp8{}
  LmHeadRefuseTied{}
  LmHeadRefuseFamily{}
  LmHeadRefuseTrunk{}

# requested: the load asks for the FP8 readout matrix
# tied:      the embedding table is the readout matrix (one BF16 copy serves the token lookup)
# family_ok: this engine family builds the FP8 readout
# trunk_fp8: the trunk's projection and MLP matrices run FP8
def lm_head_plan(requested: Bool, tied: Bool, family_ok: Bool, trunk_fp8: Bool) -> LmHeadPlan:
  match requested:
    case False{}:
      LmHeadBf16{}
    case True{}:
      match tied:
        case True{}:
          LmHeadRefuseTied{}
        case False{}:
          match family_ok:
            case False{}:
              LmHeadRefuseFamily{}
            case True{}:
              Bool.pick(LmHeadPlan, trunk_fp8, LmHeadFp8{}, LmHeadRefuseTrunk{})

# The FP8 codes replace the BF16 readout matrix on the device.
def lm_head_is_fp8(p: LmHeadPlan) -> Bool:
  match p:
    case LmHeadFp8{}:
      True{}
    case _:
      False{}

# The load is refused (it asked for a readout this model or engine cannot run).
def lm_head_refused(p: LmHeadPlan) -> Bool:
  match p:
    case LmHeadRefuseTied{}:
      True{}
    case LmHeadRefuseFamily{}:
      True{}
    case LmHeadRefuseTrunk{}:
      True{}
    case _:
      False{}

# promise: a load that does not ask for the FP8 readout matrix keeps the BF16 one, whatever the model and the trunk's precision are.
# harm: an FP8 trunk would change the readout's numerics without being asked, and the default BF16 head would be gone.
# catches: the unrequested case returning the trunk's precision (Bool.pick(LmHeadPlan, trunk_fp8, LmHeadFp8{}, LmHeadBf16{}))
law lm_head_unrequested_is_bf16:
  for t: Bool
  for f: Bool
  for k: Bool
  {lm_head_plan(False{}, t, f, k) == LmHeadBf16{} : LmHeadPlan}

def lm_head_unrequested_is_bf16(t, f, k):
  {==}

# promise: a load that does not ask for the FP8 readout matrix is never refused by the readout decision.
# harm: a default load could stop at readout selection even though its BF16 matrix is available.
# catches: lm_head_refused returning True{} for LmHeadBf16{}
law lm_head_unrequested_not_refused:
  for t: Bool
  for f: Bool
  for k: Bool
  {lm_head_refused(lm_head_plan(False{}, t, f, k)) == False{} : Bool}

def lm_head_unrequested_not_refused(t, f, k):
  {==}

# promise: a model whose embedding table is its readout matrix never has that matrix replaced by FP8 codes.
# harm: the token lookup would gather FP8 codes as BF16 rows and every hidden state would be garbage.
# catches: the tied case dropped (a tied request falling through to the family and trunk checks)
law lm_head_tied_never_fp8:
  for +r: Bool
  for +f: Bool
  for +k: Bool
  {lm_head_is_fp8(lm_head_plan(r, True{}, f, k)) == False{} : Bool}

def lm_head_tied_never_fp8(r, f, k):
  match r f k:
    case True{} True{} True{}: {==}
    case True{} True{} False{}: {==}
    case True{} False{} True{}: {==}
    case True{} False{} False{}: {==}
    case False{} True{} True{}: {==}
    case False{} True{} False{}: {==}
    case False{} False{} True{}: {==}
    case False{} False{} False{}: {==}

# promise: an engine family that does not build the FP8 readout never plans one.
# harm: the plan would name FP8 codes that no recipe of that family reads, while its graphs still bind the BF16 matrix.
# catches: the family case dropped (an unsupported family falling through to the trunk check)
law lm_head_unsupported_family_never_fp8:
  for +r: Bool
  for +t: Bool
  for +k: Bool
  {lm_head_is_fp8(lm_head_plan(r, t, False{}, k)) == False{} : Bool}

def lm_head_unsupported_family_never_fp8(r, t, k):
  match r t k:
    case True{} True{} True{}: {==}
    case True{} True{} False{}: {==}
    case True{} False{} True{}: {==}
    case True{} False{} False{}: {==}
    case False{} True{} True{}: {==}
    case False{} True{} False{}: {==}
    case False{} False{} True{}: {==}
    case False{} False{} False{}: {==}

# promise: a load that asks for the FP8 readout matrix either runs it or is refused, never run with the BF16 one in silence.
# harm: a benchmark of the FP8 readout would measure the BF16 one and report its numbers as FP8.
# catches: a refusal replaced by LmHeadBf16{} (the tied case returning the default head)
law lm_head_request_never_dropped:
  for +t: Bool
  for +f: Bool
  for +k: Bool
  {Bool.or(lm_head_is_fp8(lm_head_plan(True{}, t, f, k)), lm_head_refused(lm_head_plan(True{}, t, f, k))) == True{} : Bool}

def lm_head_request_never_dropped(t, f, k):
  match t f k:
    case True{} True{} True{}: {==}
    case True{} True{} False{}: {==}
    case True{} False{} True{}: {==}
    case True{} False{} False{}: {==}
    case False{} True{} True{}: {==}
    case False{} True{} False{}: {==}
    case False{} False{} True{}: {==}
    case False{} False{} False{}: {==}

# promise: a refused load never also runs the FP8 readout matrix.
# harm: the engine would report a refusal and build FP8 readout graphs for the same load.
# catches: lm_head_refused returning True{} for LmHeadFp8{}
law lm_head_refusal_never_runs:
  for p: LmHeadPlan
  {Bool.and(lm_head_refused(p), lm_head_is_fp8(p)) == False{} : Bool}

def lm_head_refusal_never_runs(p):
  match p:
    case LmHeadBf16{}: {==}
    case LmHeadFp8{}: {==}
    case LmHeadRefuseTied{}: {==}
    case LmHeadRefuseFamily{}: {==}
    case LmHeadRefuseTrunk{}: {==}

# promise: a request on an untied model of a supported family with an FP8 trunk runs the FP8 readout matrix and is not refused.
# harm: a decision that refuses everything would pass every safety law above and the opt-in could never run.
# catches: lm_head_plan refusing every request (the FP8 arm returning LmHeadRefuseTrunk{})
law lm_head_request_can_run:
  for u: Unit
  {Bool.and(lm_head_is_fp8(lm_head_plan(True{}, False{}, True{}, True{})), Bool.not(lm_head_refused(lm_head_plan(True{}, False{}, True{}, True{})))) == True{} : Bool}

def lm_head_request_can_run(u):
  {==}

# ============================================================================
# 2. One readout matrix per load
# ============================================================================

# fp8:         the load's plan is the FP8 readout matrix (`lm_head_is_fp8`)
# bf16_matrix: a recipe of the load binds the BF16 readout matrix as a device tensor
# codes:       a recipe of the load binds the FP8 codes
def lm_head_set_ok(fp8: Bool, bf16_matrix: Bool, codes: Bool) -> Bool:
  match fp8:
    case True{}:
      Bool.and(Bool.not(bf16_matrix), codes)
    case False{}:
      Bool.not(codes)

# promise: a load that runs the FP8 readout matrix is refused when one of its recipes still binds the BF16 matrix.
# harm: a target readout using W_lm would score with different weights from the FP8 K=0 readout.
# catches: the FP8 arm checking only the codes (Bool.not(bf16_matrix) dropped)
law lm_head_fp8_load_binds_no_bf16_matrix:
  for c: Bool
  {lm_head_set_ok(True{}, True{}, c) == False{} : Bool}

def lm_head_fp8_load_binds_no_bf16_matrix(c):
  match c:
    case True{}: {==}
    case False{}: {==}

# promise: a load that runs the FP8 readout matrix is refused when none of its recipes binds the codes.
# harm: the plan and the log would report an FP8 readout while every recipe reads something else.
# catches: the FP8 arm checking only the BF16 matrix (codes dropped)
law lm_head_fp8_load_binds_codes:
  for m: Bool
  {lm_head_set_ok(True{}, m, False{}) == False{} : Bool}

def lm_head_fp8_load_binds_codes(m):
  match m:
    case True{}: {==}
    case False{}: {==}

# promise: a load that keeps the BF16 readout matrix is refused when one of its recipes binds FP8 codes.
# harm: a default load would read out through FP8 codes in one recipe and through the BF16 matrix in another.
# catches: the BF16 arm accepting every set (True{} in place of Bool.not(codes))
law lm_head_bf16_load_binds_no_codes:
  for m: Bool
  {lm_head_set_ok(False{}, m, True{}) == False{} : Bool}

def lm_head_bf16_load_binds_no_codes(m):
  match m:
    case True{}: {==}
    case False{}: {==}

# promise: the sets a correct load produces are accepted: the codes alone under the FP8 plan, and no codes under the BF16 plan with or without a BF16 matrix (a tied model has none).
# harm: a check that refuses everything would pass the three laws above and no model could load.
# catches: lm_head_set_ok returning False{} for every set
law lm_head_consistent_sets_pass:
  for m: Bool
  {Bool.and(lm_head_set_ok(True{}, False{}, True{}), lm_head_set_ok(False{}, m, False{})) == True{} : Bool}

def lm_head_consistent_sets_pass(m):
  match m:
    case True{}: {==}
    case False{}: {==}
