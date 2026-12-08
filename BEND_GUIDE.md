# BEND_GUIDE.md — AI Coding Guide for Rust + RustyBends v1 (Real Bend 2 Syntax)

You are working in a Rust project protected by **RustyBends v1** (compile-time Bend 2 proofs).
Nothing from Bend 2 ships in the final runtime binary: all proofs and `q=0` types are checked
during `cargo build` / `cargo check` via `bend <file> --check-only` and `bend <file> --verdict`,
proof `def`s are erased, and only pure verified Rust (`pub enum` ADTs, `match`, and functions)
is emitted into `OUT_DIR/verified.rs`.

## 1. Architecture Rule: "Verified Core, Rust Shell"

- **Put pure invariants, ADTs, state machines & math in `verified/*.bend`**:
  balance/accounting math, order/workflow state machines (`type ... is Data:` + `match`), permission checks (`Bool`), bounds.
- **Put all I/O in `src/*.rs`**:
  HTTP servers, SQL/databases, async tasks, CLI, filesystem, networking.
- **Minimize unit test bloat**:
  Do NOT write dozens of repetitive unit tests for pure logic already proven in `verified/`.
  Write thin Rust integration tests for I/O boundaries only.

## 2. Bend 2 / BendTT Quantities (Required Knowledge)

| Prefix | Quantity | Meaning | Rule |
| :--- | :--- | :--- | :--- |
| `-T: Type` | **Dead (`q=0`)** | Types, motives, proofs | Checked at compile time, **erased before codegen**. Never return in a live body. |
| `x: T` | **Live (`q=1`)** | Affine runtime value | Used **at most once**. |
| `+n: U32` / `type T is Data:` | **Data (`q=2`)** | Duplicable pure data | May be copied/used multiple times. **No lambdas or live calls inside.** |

## 3. Real Bend 2 Syntax Cheat Sheet (Matches `bendlang/bend` 2.0.17+)

```bend
import Base

# 1. Algebraic Data Types use 'is Data:' and curly braces '{}' for constructors/fields
type OrderState is Data:
  Draft{}
  Paid{amount: Nat}
  Shipped{amount: Nat}
  Cancelled{}

# 2. Operators MUST be type-annotated in Bend 2.0.17+: write (a + b : U32), NEVER bare a + b!
#    For Peano Nat math, use Nat.add(bal, amt) / Nat.sub(bal, amt).
def deposit(bal: Nat, amt: Nat) -> Nat:
  Nat.add(bal, amt)

# 3. Pattern matching: match on a variable (never a computed expression); cases use ':' and '{}'
#    Note: Bend 2 has no 'if/else' keyword — match on Bool's True{} / False{} constructors instead.
def cancel_order(s: OrderState) -> OrderState:
  match s:
    case Draft{}:
      Cancelled{}
    case Paid{amt}:
      Cancelled{}
    case Shipped{amt}:
      Shipped{amt}
    case Cancelled{}:
      Cancelled{}

# 4. LAWS & PROOFS:
#    - Promise  = '# promise: <one-sentence English statement>' directly above every law (required for new laws; '# harm:' optional)
#    - Theorem  = 'law <name>: for <var>: <Type> {<lhs> == <rhs> : <Type>}'
#    - Proof    = 'def <name>(<var>):' with the SAME name (erased automatically by rusty-bends-build!)
#    - Refl     = '{==}'
#    - Rewrite  = '%<lemma>(<args>) : {<goal_with_underscore>}'
# promise: depositing zero leaves any existing balance unchanged
# harm: zero-value deposits could corrupt account balances
law deposit_zero:
  for bal: Nat
  {deposit(bal, 0n) == bal : Nat}

def deposit_zero(bal):
  match bal:
    case 0n:
      {==}
    case 1n+p:
      %deposit_zero(p) : {1n+Nat.add(p, 0n) == 1n+_ : Nat}
      {==}

# promise: cancelling an order twice produces the same state as cancelling it once
law cancel_idempotent:
  for s: OrderState
  {cancel_order(cancel_order(s)) == cancel_order(s) : OrderState}

def cancel_idempotent(s):
  match s:
    case Draft{}: {==}
    case Paid{amt}: {==}
    case Shipped{amt}: {==}
    case Cancelled{}: {==}
```

## 4. Supported Bend 2.0.40 `Base` Helpers & Exact Rust Semantics

`rusty-bends-build/src/emit.rs` lowers Bend 2 `Base` stdlib calls directly to zero-overhead Rust:

- **`Nat` arithmetic (checked `u64` on growth, saturating subtraction, total division):**
  - `Nat.add`, `Nat.mul`, `Nat.succ` -> `checked_add` / `checked_mul` (panics with `"rusty-bends: Nat overflow"` on `u64` overflow, so emitted Rust agrees with mathematical `Nat` wherever it returns and never silently saturates past `u64::MAX` into a law-violating state).
  - **List the panic sites:** `RUSTY_BENDS_LIST_PANICS=1 cargo check` prints every checked-growth op as `RustyBends panic [function]: Nat.mul at verified/file.bend:12`, so you can review which functions take untrusted input. Callers that reach such a function through non-total calls are listed too, as `call <callee>`.
  - **Refuse instead of panicking (`# rusty-bends: total`):** put `# rusty-bends: total` in the comment block directly above a `def` and it emits as `Option<T>`, returning `None` on overflow anywhere in its call tree (callees get private `Option` variants; their public versions are unchanged). Callers in other `def`s keep panicking semantics (listed as `call <f>`). Its generated per-law tests still run.
  - **Write limit checks that cannot overflow.** Compare against a quotient instead of building a product from untrusted input:
    ```bend
    # Panics (checked_mul) when w * h overflows u64:
    def fits_area_limit(+w: Nat, +h: Nat, max_area: Nat) -> Bool:
      Bool.and(Bool.and(Nat.is_gt(w, 0n), Nat.is_gt(h, 0n)), Nat.is_le(Nat.mul(w, h), max_area))

    # Never overflows: w > 0, so w * h <= max  <=>  h <= max / w
    def fits_area_limit(+w: Nat, +h: Nat, max_area: Nat) -> Bool:
      Bool.and(Bool.and(Nat.is_gt(w, 0n), Nat.is_gt(h, 0n)), Nat.is_le(h, Nat.div(max_area, w)))
    ```
  - `Nat.sub`, `Nat.pred` -> `saturating_sub` (exact match for Peano `0n - x == 0n`).
  - `Nat.div(a, b)` / `Nat.mod(a, b)` / `Nat.divmod(a, b)` -> total div/mod matching Bend 2 (`Nat.div(a, 0n) == 0n`, `Nat.mod(a, 0n) == a`)
  - `Nat.min`, `Nat.max`
  - `Nat.is_zero` is not in Bend 2.0.40 `Base` (the check fails with `expected : a defined name`): write `Nat.is_eq(x, 0n)`.
  - `Nat.is_le`, `Nat.is_lt`, `Nat.is_ge`, `Nat.is_gt`, `Nat.is_eq`, `Nat.is_ne`
- **`Bool` & `Pair` helpers:**
  - `Bool.and`, `Bool.or`, `Bool.not`, `Bool.xor`, `Bool.is_eq`, `Bool.is_ne`, `Bool.pick`
  - `A & B` pair types -> `(A, B)`, `Pair.fst`, `Pair.snd`
- **Fixed-width integers vs `Nat`:**
  - `(a + b : Nat)` / `(a * b : Nat)` emit **checked** `u64` ops (panicking on `u64` overflow), while `(a - b : Nat)` emits `saturating_sub`.
  - `(a + b : U32)` / `U64` / `I32` / `I64` emit **wrapping** ops (`wrapping_add`, `wrapping_sub`, `wrapping_mul`) matching Bend 2's fixed-width integer semantics.
  - `U32` division and remainder by zero follow Bend: `(a / 0 : U32)` is `0` and `(a % 0 : U32)` is `a`. Bitwise `(a .&. b : U32)`, `.|.`, `.^.` and shifts `(a << n : U32)` / `>>` (with a `Nat` shift amount; 32 or more gives `0`) emit plain Rust bit operators.
  - The successor sugar `1n+x` is always checked `Nat`, even inside a `U32` function.
  - `F32` maps to `f32` (`1.5` -> `1.5_f32`, IEEE `+ - * / %`; ADTs holding an `F32` derive `PartialEq` without `Eq`). String literals become `String::from("..")` and `a ++ b` concatenates.
- **Control flow & patterns:** nested `match`, multi-scrutinee `match a b:`, `case 1n+p:` and nested `case 1n+1n+q:` successor patterns, and multi-line `let` bindings are all supported.
- **Bindings:** Bend 2 bindings `x = e`, `+x = e` (and the legacy `let x = e`) emit Rust `let`s; a dead binding `-x = {e : T}` is erased.
- **Recursive ADTs & built-in `List`:** direct or mutually recursive `type` definitions automatically box cycle-forming fields (`Box<T>`), omit `Copy` (`#[derive(Debug, Clone, PartialEq, Eq)]`) across recursive types and any wrappers containing them, unbox patterns (`*__rb_box` + nested guards), and insert `.clone()` on multi-use non-`Copy` values. Built-in `Base` `List<T>` / `List<&2, T>`, `Nil{}` / `Con{head, tail}`, and list literals `[]` / `[a, b]` emit `pub enum List<T> { Nil, Con(T, Box<List<T>>) }`.
- **Cross-file sibling imports (`import sibling.bend as X`):** files under `verified/` can import sibling `.bend` files (`import base_rules.bend as B`) to share functions, types, laws, and helper lemmas (`B.fn_name(...)`, `B.TypeName`, `B.Ctor{}`). Keep top-level names unique across `verified/*.bend`; the emitter resolves each file's import aliases into the single emitted `verified.rs` module, and `rusty-bends.lock` normalizes aliases so renaming `as B` does not trip `E_LAW_LOCK_TAMPERED`.
- **Bundled `Nat` arithmetic lemma library (`nat_lemmas.bend`):** `rusty-bends-build` ships `rusty_bends_build::lemmas/nat_lemmas.bend` via `rusty_bends_build::NAT_LEMMAS_BEND` and `rusty_bends_build::write_nat_lemmas("verified")` (called in `build.rs` before `verify_and_emit("verified")`, or copied into `verified/`). Import it with `import nat_lemmas.bend as L`. All definitions in `nat_lemmas.bend` are `q=0` proof/type helpers and are erased completely before Rust codegen, covering:
  - **Ex falso / Bool refutation:** `bool_pick_type`, `bool_false_ne_true`, `bool_true_ne_false`, `bool_absurd`, `bool_absurd_tf`.
  - **Order & min/max:** `nat_le_refl`, `nat_le_zero`, `nat_le_succ_r`, `nat_lt_succ_self`, `nat_lt_succ_eq_le`, `nat_lt_imp_le`, `nat_not_lt_imp_le`, `nat_le_subst_r`, `nat_lt_subst_r`, `nat_lt_subst_l`, `nat_le_trans`, `nat_lt_trans`, `nat_lt_le_trans`, `nat_le_lt_trans`, `nat_lt_not_le`, `nat_lt_le_false`, `nat_le_lt_false`, `nat_le_antisym`, `nat_le_add_add`, `nat_add_not_lt_l`, `nat_min_le_l`, `nat_min_le_r`, `nat_max_ge_l`, `nat_max_ge_r`, `nat_min_comm`, `nat_max_comm`.
  - **Addition & subtraction:** `nat_add_zero_r`, `nat_add_succ_r`, `nat_add_comm`, `nat_add_assoc`, `nat_add_le_l`, `nat_add_le_r`, `nat_add_lt_l`, `nat_add_le_mono`, `nat_add_lt_le_mono`, `nat_sub_zero_r`, `nat_sub_self`, `nat_add_sub_cancel_l`, `nat_add_sub_cancel_r`, `nat_add_cancel_l`, `nat_sub_add_cancel`, `nat_sub_lt`.
  - **Multiplication:** `nat_mul_zero_r`, `nat_mul_one_r`, `nat_mul_succ_r`, `nat_mul_comm`, `nat_mul_add_dist_r`, `nat_mul_add_dist_l`, `nat_mul_assoc`, `nat_mul_le_mono_r`, `nat_mul_le_mono_l`, `nat_mul_le_mono`.
  - **Division, modulo & alignment (`b = 1n+bp > 0`):** `nat_mod_lt(a, bp)` (`a % (1n+bp) < 1n+bp`), `nat_div_mod(a, bp)` (`a % (1n+bp) + (a / (1n+bp)) * (1n+bp) == a`), `nat_div_mod_r(a, bp)` (`(a / (1n+bp)) * (1n+bp) + a % (1n+bp) == a`), `nat_div_lt_of_lt_mul(a, n, bp, h)` (`a < n * (1n+bp) -> a / (1n+bp) < n`), `nat_div_lt_of_lt_mul_l(a, n, bp, h)` (`a < (1n+bp) * n -> a / (1n+bp) < n`), `nat_split_unique_q(q1, r1, q2, r2, bp, h1, h2, e)` (`q1 * b + r1 == q2 * b + r2` with `r1, r2 < b` gives `q1 == q2`), `nat_split_unique_r(q1, r1, q2, r2, bp, h1, h2, e)` (`r1 == r2`), `nat_div_split(q, r, bp, h)` (`(q * b + r) / b == q`), `nat_mod_split(q, r, bp, h)` (`(q * b + r) % b == r`), `nat_div_small(a, bp, h)` (`a < b -> a / b == 0`), `nat_mod_small(a, bp, h)` (`a < b -> a % b == a`), `nat_eq_of_div_mod(a, c, bp, hq, hr)` (equal quotient and remainder give `a == c`), `nat_split_lt(q, r, n, bp, hq, hr)` (`q < n, r < b -> q * b + r < n * b`), `nat_mod_mul(q, bp)` (`(q * b) % b == 0`), `nat_div_mul(q, bp)` (`(q * b) / b == q`), and `nat_align_down_le(a, bp)` (`(a / b) * b <= a`).
- **Gaudium: lemmas beyond the library.** `nat_lemmas.bend` is rewritten by `build.rs` on every build, so never edit it. A lemma that a second Gaudium file needs and the library lacks goes in `gaudium/verified/lemmas.bend` (`import lemmas.bend as G`), not in a file-local copy under a new prefix. The `kv_wv_row` laws in `kv_cache.bend` show the pattern: the bound and the injectivity of a permutation inside fixed-size blocks, proved with the split lemmas above instead of evaluating every value (the `--verdict` kernel runs out of fuel on long evaluations).
- **Generated per-law Rust tests:** every `law` also emits a `#[cfg(test)]` Rust test into `OUT_DIR/verified.rs` (run automatically by `cargo test`) that checks the emitted functions across small values, `u64::MAX - 1`, `u64::MAX`, ADT constructors, and deterministic PRNG samples (skipping only checked `Nat` overflow panics).
- **Counterexample vs proof-failure diagnosis:** when `bend --check-only` fails on a law, `rusty-bends-build` evaluates the emitted Rust on concrete inputs first and reports `[E_LAW_FALSE]` with aligned `lhs`/`rhs` values if the law is false, or notes `"no counterexample up to ...: the law may be true; the proof is what failed"` if no counterexample exists.
- **Mutation checking before sealing (`E_LAW_VACUOUS`):** every unlocked/new law is checked against small mutants of the live functions in its dependency cone (`True{}`/`False{}` swap, `Nat.is_le`/`Nat.is_lt` swap, `Nat.add`/`Nat.sub` swap, `Bool.and`/`Bool.or` operand drop, returning a constructor argument unchanged, swapping match arms) and fails with `[E_LAW_VACUOUS]` if it catches none. Bound and safety laws are covered too: `NatBound` pushes a `Nat` result past a bound (`+ 1n`, `- 1n`, `0n`), `SiblingCtor` replaces a returned constructor with its sibling constructors, `BoolConst` replaces a `Bool` variable with `True{}` / `False{}`, and `FlipCmp` loosens comparisons (`Nat.is_le` <-> `Nat.is_ge`, `Nat.is_lt` <-> `Nat.is_gt`). `ReturnCtor` replaces a returned variable or function call (e.g. a fallthrough `case st _: st`) with each constructor of the return type, `NatLit` changes `Nat` literals (`k` -> `0n`, `k + 1`, `k - 1`, at most 8 sites per function), and `NatAddMaxMin` swaps `Nat.add` (or `(a + b : Nat)`) with `Nat.max` / `Nat.min` and vice versa. Each reported mutant ends with its operator, e.g. `caught by f: result -> Nat.add(result, 1n) [NatBound]`. Run `RUSTY_BENDS_MUTATE=all cargo check` to report one summary line for every law (new and locked) without failing on locked laws, or `RUSTY_BENDS_MUTATE=report cargo check` to evaluate every generated mutant of every law, print per-mutant `caught`/`survived` lines (noting any budget/site-cap drops), and write the report to `OUT_DIR/rusty-bends-mutants.txt`.
  - **What the build's check does not show.** Without `RUSTY_BENDS_MUTATE`, the check stops at the first mutant a new law catches and names only that one, so passing it does not mean the law refuses the wrong bodies that matter. `RUSTY_BENDS_MUTATE=report` lists every mutant of every law as `caught` or `survived`; a survivor is a wrong body the law still allows. Name the wrong body the law rules out in a `# catches:` line and show it failing (rule 5 below).
- **Unevaluable new laws (`E_LAW_UNCHECKED`):** a new law the checker cannot evaluate (`exs`, a `where` refinement, an unparsable clause, or a goal without `==`) fails the build, naming the reason and the supported forms. If it truly cannot be sampled, add `# unchecked: <why>` in the comment block directly above `law <name>:`; the marker is stored in `rusty-bends.lock` and shown as `[unchecked: <why>]` by the law listing. Locked laws only warn.
- **Mutants that do not compile (`E_MUTANT_BUILD`):** a mutant the generated Rust cannot build was never tested, so it never counts as a survivor. The build stops with `[E_MUTANT_BUILD]`, naming the mutant and the first rustc error; that is a RustyBends bug to report, not a weak law.
- **What the mutation checker mutates:** arm bodies of single-line `match` lines (never patterns or scrutinees), spaced infix operators only (`(a + b : U32)`, never `<<`, `List<&2, Nat>`, or `1n+x`), `Nat.mod` <-> `Nat.div`, `Bool.and` <-> `Bool.or`, dropped `Bool.not`, and bare fixed-width literals (`7` -> `8` / `6`). Match arms are swapped only when every name their bodies use keeps its meaning and type. Parameters, binders, and law variables named like a function do not pull that function into a law's cone.
- **Names that are Rust keywords:** any Bend name may be used, including ones Rust reserves (`as`, `in`, `fn`, `ref`, `mut`, `dyn`, `loop`, `move`, `self`, `crate`, `super`, ...). The emitted Rust spells them `r#as`, `r#in`, ... and, where Rust allows no raw form, `__rb_self`, `__rb_crate`, `__rb_super`, `__rb_Self`. Call them from Rust by those names, e.g. `verified::r#loop(2, 3)`.
- **Only checked code in `verified/` (`E_UNCHECKED_DEF`, `E_BEND_NO_VERDICT`):** `@unsafe` defs, `def f?(..)`, and foreign defs whose body is `import "file.c"` / `import "file.js"` are rejected, since Bend reads only their types. A Bend run counts as passing only when it exits 0 *and* prints `ALL PROOFS CHECK` with no `SOME PROOFS FAIL`. Files holding equality lemmas (`def l(..) -> {a == b : T}`) get the `--verdict` cross-check even without a `law`, and `BEND_VERDICT=require` runs it on every file. `bend.pin` matches on version boundaries: `2.0.4` accepts `2.0.4` but not `2.0.40`; `2.0.` or `2.0` accepts any `2.0.x`.
- **One flat, self-contained `verified/` (`E_IMPORT_OUTSIDE_VERIFIED`, `E_NAME_COLLISION`, `E_LAW_DUPLICATE`):** imports may name only `Base` or `.bend` files inside `verified/` (no `../`, absolute, or BendHub paths), so the lock, the checker, and the emitted Rust read the same code. Every `def`, `type`, and `law` name must be unique across files (a law and its proof `def` share a name in one file), because all files emit into one Rust module.

## 5. Mandatory Rules for AI Agents

1. **Always type-annotate operators (Bend 2.0.17+).** Write `(a + b : U32)` (wrapping) or `Nat.add(a, b)` / `(a + b : Nat)` (checked `Nat` add) — never bare `a + b`.
2. **Use real Bend 2 `law` + proof `def` syntax.** Never invent `proof foo: refl`; write `law foo: for x: T {lhs == rhs : T}` paired with `def foo(x): ... {==}`. Helper lemmas returning `{lhs == rhs : T}` are also erased automatically.
3. **Run `cargo check` after every edit.** Cargo runs `build.rs` -> `rusty_bends_build::verify_and_emit("verified")`.
4. **NEVER delete, comment out, or weaken laws in `verified/`.**
   `rusty-bends.lock` uses an AST/token canonicalizer (safe across whitespace/comment edits, strict on law changes) and fails with `E_LAW_LOCK_TAMPERED`. Use `RUSTY_BENDS_UPDATE_LAWS=<name>[,<name>...]` to seal specific reviewed laws, `=comments` to refresh comment lines alone without sealing, or `=1` to rewrite the whole lock; every lock write prints what was sealed, re-accepted, removed, or reworded.
5. **Every new law MUST have a plain-English `# promise:` comment directly above `law <name>:`** (`# harm:` is optional). Missing promises on new laws fail with `E_LAW_NO_PROMISE` (locked laws warn if missing). Promises are stored in `rusty-bends.lock` outside the law hash, so improving `# promise:` wording is reported in build output without tripping `E_LAW_LOCK_TAMPERED`. The lock keeps the old wording until `RUSTY_BENDS_UPDATE_LAWS=comments` (or a named or full update) rewrites those lines; in Gaudium, rewording a sealed law's comments needs the user's OK (`AGENTS.md` section 5). Run `RUSTY_BENDS_LIST_LAWS=1 cargo check` or `cargo run -p rusty-bends-build --bin rusty-bends-laws -- verified` to print every law as `name: promise`, and `RUSTY_BENDS_LIST_COVERAGE=1 cargo check` (or `rusty-bends-laws --coverage verified`) to check which emitted functions no law reaches and which laws name only functions never called by Rust sources.
   - **Also give every new law a `# catches:` line** in the same comment block: one plausible wrong version of the code that the law refuses, such as `# catches: sum replaced by max`. Show it: change the code to that body in a scratch copy, and `cargo check` must fail with `E_LAW_FALSE` and a concrete input. "No counterexample" means the law still holds for that body. RustyBends ignores the line and keeps it out of the lock, so it can be added to a sealed law too. `gaudium/tests/law_comments.rs` checks that new laws carry it.
   - **State the law through the function the Rust shell calls**, not through a proof helper or a restatement written for the law. Bound both sides of a size or a count where there are two.
6. **Lean `--verdict` kernel cross-check**: `rusty-bends-build` always runs `bend <file> --check-only` (which checks all laws and proofs). By default (`BEND_VERDICT=auto`), it also runs `--verdict` whenever Lean (`~/.elan/bin/lean`) or `$BENDTT` is installed, and skips `--verdict` with a warning otherwise. Set `BEND_VERDICT=require` in CI to enforce Lean cross-checking, or `BEND_VERDICT=off` to disable it. The incremental build cache records the `rusty-bends-build` source hash, verdict status (`ran`/`skipped`/`off`), CLI flags, and Bend binary/version, so updating `rusty-bends-build` or switching from `off` or `skipped` to `require` re-runs verification; set `RUSTY_BENDS_NO_CACHE=1` to bypass the build and mutation caches unconditionally. A failed build drops the cache stamp, so reverting a bad edit re-verifies instead of reusing the blocked `verified.rs`.
7. **Pin Bend 2 if upstream drifts**: uncomment the version prefix (e.g. `2.0.`) in `bend.pin` or set `BEND_PIN_VERSION`.
