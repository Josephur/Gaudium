import Base
import nat_lemmas.bend as L
import lemmas.bend as G
import attn_groups.bend as A

# Query producers count copies in cache chunks. Each copy holds the same complete
# set of KV heads. Chunk-major groups read disjoint slices. With a shared window
# each group starts at the first copy and reads just its own width.
type PrefillQueryLayout is Data:
  ChunkQueries{copies: Nat}
  WindowQueries{copies: Nat}

def prefill_query_layout(+chunks: Nat, capable: Bool, +groups: Nat) -> PrefillQueryLayout:
  match chunks:
    case 0n: ChunkQueries{0n}
    case 1n+prev:
      match capable:
        case False{}: ChunkQueries{1n+prev}
        case True{}: WindowQueries{Nat.min(1n+prev, A.attn_group_per(1n+prev, groups))}

def prefill_query_copies(layout: PrefillQueryLayout) -> Nat:
  match layout:
    case ChunkQueries{copies}: copies
    case WindowQueries{copies}: copies

# The batch axis flattens complete sets of KV heads in the Q tensor used by prep and GEMM.
def prefill_query_batches(layout: PrefillQueryLayout, +heads: Nat) -> Nat:
  Nat.mul(prefill_query_copies(layout), heads)

# The prep kernel writes every head in each physical copy in the layout.
# Reading the field directly also checks how the planner extracts it.
def prefill_query_written_batches(layout: PrefillQueryLayout, +heads: Nat) -> Nat:
  match layout:
    case ChunkQueries{copies}: Nat.mul(heads, copies)
    case WindowQueries{copies}: Nat.mul(heads, copies)

# promise: The query tensor has one physical batch per KV head in every stored copy.
# catches: Reserve a single head set when the producer writes multiple copies.
law prefill_query_batches_per_copy:
  for layout: PrefillQueryLayout for +heads: Nat
  {prefill_query_batches(layout, heads) == prefill_query_written_batches(layout, heads) : Nat}

def prefill_query_batches_per_copy(layout, heads):
  match layout:
    case ChunkQueries{copies}: L.nat_mul_comm(copies, heads)
    case WindowQueries{copies}: L.nat_mul_comm(copies, heads)

def prefill_query_route_ok(layout: PrefillQueryLayout, capable: Bool, +chunks: Nat) -> Bool:
  match layout:
    case ChunkQueries{copies}: Nat.is_eq(copies, chunks)
    case WindowQueries{_}: Bool.and(capable, Nat.is_gt(chunks, 0n))

# promise: Chunk-major groups retain the complete chunk axis, and a shared window requires a compatible prep and a nonempty cache.
# catches: Select a window for a prep kernel that requires the complete chunk-major query.
law prefill_query_layout_supported:
  for +chunks: Nat for capable: Bool for +groups: Nat
  {prefill_query_route_ok(prefill_query_layout(chunks, capable, groups), capable, chunks) == True{} : Bool}

def prefill_query_layout_supported(chunks, capable, groups):
  match chunks:
    case 0n: {==}
    case 1n+prev:
      match capable:
        case False{}: G.g_nat_eq_refl(1n+prev)
        case True{}: {==}

# promise: Every attention group fits in the query storage and the storage never exceeds the complete chunk axis.
# catches: Reserve one fewer query copy than the widest group of a nonempty cache.
law prefill_query_copies_cover_groups:
  for +chunks: Nat for capable: Bool for +groups: Nat for +g: Nat
  {Bool.and(Nat.is_le(A.attn_group_len(chunks, groups, g), prefill_query_copies(prefill_query_layout(chunks, capable, groups))), Nat.is_le(prefill_query_copies(prefill_query_layout(chunks, capable, groups)), chunks)) == True{} : Bool}

def prefill_query_copies_cover_groups(chunks, capable, groups, g):
  match chunks capable:
    case 0n _: {==}
    case 1n+prev False{}:
      +per = A.attn_group_per(1n+prev, groups)
      +base = A.attn_group_base(1n+prev, groups, g)
      +left = Nat.sub(1n+prev, base)
      +width = Nat.min(per, left)
      +upper = L.nat_le_trans(width, left, 1n+prev, L.nat_min_le_r(per, left), G.g_nat_sub_le_self(1n+prev, base))
      G.g_bool_and_tt(Nat.is_le(width, 1n+prev), Nat.is_le(1n+prev, 1n+prev), upper, L.nat_le_refl(1n+prev))
    case 1n+prev True{}:
      +per = A.attn_group_per(1n+prev, groups)
      +base = A.attn_group_base(1n+prev, groups, g)
      +left = Nat.sub(1n+prev, base)
      +width = Nat.min(per, left)
      +upper = L.nat_le_trans(width, left, 1n+prev, L.nat_min_le_r(per, left), G.g_nat_sub_le_self(1n+prev, base))
      +window = Nat.min(1n+prev, per)
      +covers = G.g_nat_le_min(1n+prev, per, width, upper, L.nat_min_le_l(per, left))
      G.g_bool_and_tt(Nat.is_le(width, window), Nat.is_le(window, 1n+prev), covers, L.nat_min_le_l(1n+prev, per))

type PrefillQueryView is Data:
  NoQueryView{}
  QueryPrefix{suffix: Nat}

def prefill_query_view(+copies: Nat, +group: Nat) -> PrefillQueryView:
  Bool.pick(PrefillQueryView, Nat.is_le(group, copies), QueryPrefix{Nat.sub(copies, group)}, NoQueryView{})

def prefill_query_view_fits(view: PrefillQueryView, +copies: Nat, +group: Nat) -> Bool:
  match view:
    case NoQueryView{}: Bool.not(Nat.is_le(group, copies))
    case QueryPrefix{suffix}: Nat.is_eq(Nat.add(suffix, group), copies)

# promise: A group gets a prefix precisely when it fits, and the group and its unused suffix cover the entire window.
# catches: Use the complete query window as the suffix after a nonempty group.
law prefill_query_prefix_fits:
  for +copies: Nat for +group: Nat
  {prefill_query_view_fits(prefill_query_view(copies, group), copies, group) == True{} : Bool}

def pq_prefix_case(+copies: Nat, +group: Nat, ok: Bool, eq: {Nat.is_le(group, copies) == ok : Bool}) -> {prefill_query_view_fits(Bool.pick(PrefillQueryView, ok, QueryPrefix{Nat.sub(copies, group)}, NoQueryView{}), copies, group) == True{} : Bool}:
  match ok:
    case True{}:
      %Equal.sym(Nat, Nat.add(Nat.sub(copies, group), group), copies, L.nat_sub_add_cancel(copies, group, eq)) : {Nat.is_eq(_, copies) == True{} : Bool}
      G.g_nat_eq_refl(copies)
    case False{}:
      %Equal.sym(Bool, Nat.is_le(group, copies), False{}, eq) : {Bool.not(_) == True{} : Bool}
      {==}

def prefill_query_prefix_fits(copies, group):
  pq_prefix_case(copies, group, Nat.is_le(group, copies), {==})
