# Where the graph compiler may put its own tensors (`synapse/graph.rs::GraphBuilder`).
#
# A recipe's workspace tensors are the graph's declared intermediates and the tensors the compiler
# adds itself (slices, the unscaled sums of an FP8 GEMM, copies). By default the compiler treats
# the buffer of every persistent tensor that a node of the graph writes as free until that node
# runs, and places workspace tensors there instead of in the workspace (its "persistent output
# reuse"). That holds for a tensor its node writes in full. It is wrong for a tensor that keeps
# rows from earlier launches and whose node writes only some of them: a K/V cache, whose prep
# kernel writes the rows of the step and whose earlier rows are the context. A workspace tensor
# placed there overwrites the context, and every later token is computed from it.
#
# So a graph names its kept tensors (`GraphBuilder::mark_kept`), and the rule below decides
# whether the graph compiles with that reuse off. With it off every workspace tensor is in the
# recipe's workspace, whose size the recipe reports and the plan allocates.

import Base

# Whether a graph compiles with the compiler's persistent-output reuse off.
#   asked: the graph's builder asked for it (`GraphBuilder::set_noreuse`)
#   kept:  the graph's kept tensors (persistent tensors that hold rows from earlier launches which
#          the graph's nodes do not rewrite in full)
def gc_reuse_off(asked: Bool, +kept: Nat) -> Bool:
  Bool.or(asked, Nat.is_gt(kept, 0n))

# promise: a graph that holds a kept tensor compiles with the compiler's persistent-output reuse off, whatever its builder asked for.
# harm: the compiler places a step's attention scores in a K/V cache; the cache's context rows are overwritten and every later token is wrong.
# catches: gc_reuse_off returns `asked` alone (the reuse stays on for a graph with K/V caches whose builder did not ask)
law gc_reuse_off_with_kept:
  for asked: Bool
  for +kp: Nat
  {gc_reuse_off(asked, 1n+kp) == True{} : Bool}

def gc_reuse_off_with_kept(asked, kp):
  match asked:
    case True{}: {==}
    case False{}: {==}

# promise: a graph whose builder asks for the persistent-output reuse to be off compiles with it off, with or without kept tensors.
# harm: a graph that asked because the compiler's own tensors could land in its rings would compile with the reuse on.
# catches: gc_reuse_off returns Nat.is_gt(kept, 0n) alone (the request of a graph without kept tensors ignored)
law gc_reuse_off_when_asked:
  for +kept: Nat
  {gc_reuse_off(True{}, kept) == True{} : Bool}

def gc_reuse_off_when_asked(kept):
  {==}
