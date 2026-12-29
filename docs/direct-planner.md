# The Direct planner as a host program

`gaudium/rattle/planner` builds the shared Direct planning code as a program that answers one request a line. Rust and OpenRattle compile the same files. The engine is unchanged: it plans with the same three files, compiled by Rust as before, and no served path starts this program.

See [OpenRattle builds and proofs](rattle.md) for the pinned compiler and for what each kind of build proves.

## One implementation

| File of `gaudium/rattle/planner/src` | What it is |
|---|---|
| `direct_prompt.rs`, `direct_order.rs`, `priority.rs` | Links to `gaudium/src/engine/direct_prompt.rs`, `direct_order.rs` and `direct_schedule/priority.rs`. Prompt tiles, predecessors and chains, priority order and places. |
| `protocol.rs` | The words of a request and of its answer. It plans nothing. |
| `main.rs` | Reads lines, prints answers. |
| `bounds.rt` | Contracts on what an answer must hold, with their proofs in `proofs/` and their statements in `specs/`. Only OpenRattle reads it. |

A change of the engine's planner is a change of this program, with no second copy to keep in step. The links need a file system and a Git checkout with symbolic links.

## Requests and answers

```text
tile  WIDTH CAPACITY PAIRED TAIL AT LEN LIMIT CUT TOGETHER     the next submission of a prompt
walk  WIDTH CAPACITY PAIRED TAIL AT LEN LIMIT CUT TOGETHER     each submission up to its end
order N {READS WRITES {FROM TO}..}.. EDGES {BEFORE AFTER}..     the predecessors of each operation
bound N {READS WRITES {FROM TO}..}.. EDGES {BEFORE AFTER}..     predecessors held to MAX_WAITS
issue WEIGHTS N {MATRIX BYTES WAITS {BEFORE}..}..              the order to issue them in
place N {MATRIX BYTES WAITS {BEFORE}..}.. M {OPERATION}..      the places of a given order
plan  WEIGHTS N {MATRIX BYTES READS WRITES {FROM TO}..}.. GROUPS {FROM TO}.. EDGES {BEFORE AFTER}..
```

Numbers are decimal. `PAIRED` and `MATRIX` are 0 or 1. `TAIL` is `shift` or `smaller`. `WEIGHTS` is `critical` or six signed numbers. `CUT` is one of `end`, `stay`, `over`, `zero`, `most`, `grid G`, `less K`, and `TOGETHER` one of `yes`, `no`, `even G`, `long R`: they stand for the cut and the pairing rules a family gives the planner, and some exist to be refused.

```console
$ cargo run --locked --example direct_planner
tile 32 90 1 shift 32 76 64 end yes
tile 32-64 58-76 read 1:17
walk 16 64 0 shift 0 53 16 end yes
walk 0-16 read - | 16-32 read - | 32-48 read - | 48-53 read 0:4 | none
order 3 0 1 0 8 1 0 0 8 0 1 0 8 0
order [] [0] [1]
place 2 0 0 0 0 0 1 0 2 1 0
place order 1,0 refused: invalid issue at 0, source 1
```

The first asks for the submission at row 32 of a 76-row prompt on a load of two 32-row tiles: the tiles 32 to 64 and 58 to 76, and the row to read is row 17 of the second. The third has a write of bytes 0 to 8, a read of them and a second write: the read waits for the first write, and the second write for the read.

A request the planner refuses gets the planner's own message after `refused:`. A line that is no request gets `bad request`. A `walk` writes up to 4,096 submissions and ends with `more` only where the planner has another one. `over` cuts one row past the end, which the planner refuses. Where the end is the largest number there is no such row, and the cut makes no progress instead, refused likewise.

A graph request may have 8,192 operations and 65,536 edges (control edges with those of its groups' chains, or the predecessors of its works). The planner keeps one bit for each pair of operations, 8 MiB at that size, and one edge for each operation of each group. A request with more gets `too large: N operations, at most 8192` or `too large: N edges, at most 65536` before the planner sees it, and the next line is answered as any other. The lists of an answer may have 65,536 predecessors in all, since a short request can have a long answer: 4,096 writers and as many readers of all they wrote take 112 KB and would get 16 million. The program finds this with the planner itself. It asks about the first operations before it asks about all, adds at most 1,048,576 predecessors beside the control edges with each step, and answers `too large: more than 65536 predecessors` once they are too many. A graph of up to 1,448 operations takes one call. A longer one is scanned again from its start with each step: 8,192 operations with bytes take 33 calls and 586 million pairs of operations, up to a few seconds, even where the answer has no predecessor. A wrong control edge comes before the length of the answer: the planner sees the whole list first, and its message names the first wrong one. The count is judged where it is read, so a line past the budget is too large whatever follows the count. A load the planner cannot have (a width of 0, or one above the capacity) ends the program with the planner's assertion, as it ends the engine's load.

## Builds and what each one shows

| Command | Result | Proof |
|---|---|---|
| `cargo build --locked --example direct_planner` | The program, compiled by Rust. | None. |
| `tools/rattle/planner build OUT` | The program, compiled by OpenRattle with `rattle build --unproved`. `OUT.unproved` has the same bytes and `OUT.rattle-link.json` the digests, so `tools/rattle/verify --inspect-binary OUT --provenance OUT.rattle-link.json` reads it as what it is. | None: a skipped-proof binary. |
| `tools/rattle/planner check [PROGRAM]` | Every answer of `PROGRAM` to the requests of `gaudium/tests/direct_planner.rs` equals Rust's. Without `PROGRAM` it builds one first. | None. It compares outputs. |
| `tools/rattle/planner prove [LOG]` | `tools/rattle/prove` on the target `//:direct_planner`. | The library theorem. It emits no binary. |
| Bazel target `//:direct_planner.program` | The proved program. | Its verdict. |
| Bazel test `//:direct_planner_test` | The `#[test]` functions of the three engine files, compiled by OpenRattle and run. | The verdict of the test program. |

`tools/rattle/planner` needs `RATTLE_HOME`, and `prove` also `RATTLE_PROOFS`, as the tools of [rattle.md](rattle.md) do. `tools/rattle/prove` reads the theorem of a library, so the last two rows are built with Bazel directly, with the options that tool passes.

The ordinary test suite needs no OpenRattle. `gaudium/tests/direct_planner.rs` sends 48,347 fixed and generated requests through the engine's files and pins a digest of the answers, so a change of what the planner answers fails there first. The requests cover every cursor of every prompt at four widths up to a capacity of 68 rows, loads at the ends of the numbers, each cut and pairing rule, ties under each weight, each kind of refusal and which of several the planner names, empty and reversed byte ranges, 64 and 65 independent predecessors with the planner's chains and without, `bound` wait-limit repairs (exact 64, over-limit contiguous and noncontiguous fan-ins, duplicate and invalid control edges, multi-stage cascades and interlocking shared-target joins), walks of 4,095, 4,096 and 4,097 submissions, a cut past the largest number, and graphs and answers at and past the budget with a request after each.

## What is proved

The contracts are in `bounds.rt`. The native program passes each answer through them before it prints it, and prints `refused by the proved bounds` where one fails. On the test's requests none does.

| Check | Proved | Statement |
|---|---|---|
| `tile_holds` | sound and complete | A tile `start..end` holds the cursor (`start <= at < end`), ends inside the prompt (`end <= len`) and inside its own room (`end <= start + width`), and its padded writes end inside the load (`start + width <= capacity`). |
| `pair_holds` | sound and complete | A pair of tiles is within the limit of rows. |
| `read_holds` | sound and complete | The row to read is the last row of the prompt and lies inside the last tile. |
| `waits_hold` | sound | Each predecessor of an operation stands before it, and they ascend with none twice. Nothing about how many there are. |
| `bounded_waits_hold` | sound | Each predecessor of an operation stands before it, they ascend with none twice, and there are at most 64 (`direct_order::MAX_WAITS`). |
| `places_hold` | sound | The places undo the order: each operation is issued once. |
| `edges_hold` | sound | Each dependency goes from a lower place to a higher one. |

Each check also ends for every input and never panics. The statements are about whole numbers, so a sum that leaves the machine's numbers makes a check say `false`.

For the files without contracts, the engine's three and the program's own, OpenRattle proves what it proves of any code in its Rust dialect: that it is safe. Such code may still panic, run forever or give a wrong answer.

## An answer is not yet a program

The lists of `order` and `plan` are the planner's own, of operations as the request names them (unexpanded). The planner keeps every conflict that no other kept one implies. It does not hold a list to the 64 predecessors that one packet can name (`direct_order::MAX_WAITS`): 65 independent writers before one reader give a list of 65, and `waits_hold` passes it, since it is about order and not about length. The planner makes chains only for a group that the request names (`GROUPS` of `plan`, or the same edges as control edges of `order`), and the reader then waits for the last 64.

`bound` uses `direct_order::bounded_predecessors` to limit the number of waits. Before printing each list of unexpanded predecessors, the OpenRattle program calls `bounded_waits_hold`. Its proof says that any list the check accepts has at most 64 entries, in strictly increasing order, all earlier than the operation. The comparison tests check that 64 agrees with `direct_order::MAX_WAITS`.

A family applies its own rule to the lists afterwards, and that rule stays where it is:

- NemoChonk calls the shared `direct_order::bounded_predecessors` after family-specific access extraction.
- Inkling turns each predecessor into its device nodes, up to 8 for an operation with many products, and refuses a node that waits for more than 64 of them (`inkling2/direct/program.rs`). So its bound is on the expanded list: a list of 9 wide operations can be refused, and one of 64 single nodes passes.

Anything that takes an answer of this program as a program must do the same.

## What is not proved

- That the planner computes the right plan. Its files carry no contract. Nothing proves that `predecessors` orders every conflict or keeps only direct edges, that `bounded_predecessors` terminates or preserves dependencies during reduction, that `issue` picks by priority and breaks ties as it does, or that `Plan` makes the fewest tiles.
- That the program applies the checks to the right numbers. `protocol.rs` is ordinary code.
- That the lists from `order` and `plan` fit a packet, or that the waits still fit after a family expands operations into device nodes.
- That the program ends, or that it fits its stack and memory. The budgets bound the planner's table and its lists. The rest of the memory grows with the length of the line, which has no bound, and the time with the ranges of its operations and with the repeated scans of a long graph (see above). The test runs the program within 384 MiB of address space, of which an OpenRattle program reserves 256 MiB at its start.
- Anything about the engine as Rust compiles it. The proofs are about OpenRattle's reading of the files. The comparison of answers links the two, on the requests of the test and no others.
- The compiler itself, the pinned library's own proofs and the Bazel rules are trusted.

## Where the two compilers differ

- A panic ends the native program with an illegal instruction after the message. Rust's ends with status 101.
- OpenRattle panics on every overflow. A Rust release build wraps. No request that fits in memory reaches an overflow in the three files. `chains` adds 64 to the start of a group, which could overflow only for a group that starts within 64 of the largest number: the program refuses a group outside the operations as `bad request`, and in the engine a group is a range of a list.

## Limits

No card ran this program, and nothing on a card depends on it. The engine does not call the native program. Use it to check a tile plan or an order off card, and to compare the two compilers. Using it in a load needs the engine's consumers qualified separately.
