# Regression gate

`tools/gate/gate.py` checks, on the card, that the served methods still give the tokens they
must (AGENTS.md section 7): every speculative run token-identical to the engine's own
non-speculative K=0 run, greedy and sampled with a fixed seed, and the K=0 streams themselves
equal to the golden streams this engine wrote before. It is run **by hand**, under the card lock
of the site, never from a scheduled or push-triggered job; the hosted CI only runs its card-free
tests.

## What it runs

The rows are in `tools/gate/gate.json`; each row is one engine process, one after another.

| Kind | What a row does | Passes when |
|---|---|---|
| `generate` | `gaudium --generate --compare-k0 --dump-tokens` with the row's model and method: every prompt of the row under every sampling (greedy and `0.7:20:0.95:0:7`), each run right after its own K=0 reference on the same engine | every run is identical to its K=0 reference (or forks exactly at a listed known tie whose fork trace is in the log), its stream equals the golden stream of the row's golden key, a `--sample-check` row reports no mismatch, and the engine exits 0 |
| `vision` | `gaudium --vision-suite gaudium/tests/vision_suite/suite.json` for the row's suite rows ([docs/vision-suite.md](vision-suite.md)) | the suite passes |
| `lanes` | a `gaudium --serve --parallel N` on a free local port, then `tools/lanes_check.py`: references one request at a time, then the same requests side by side | every concurrent stream equals its reference |

The default **quick** set (a few minutes): Qwen3-8B with DSpine,
Qwen3.8-27B with FP8 weights and DSpine (with prefix reuse between its requests: one prompt
starts like the one before it), and the vision suite's row of that served configuration.
**`--full`** adds Qwen3.8-27B BF16 with DSpine and DFlash2, the FP8 K/V cache
with DSpine, a `--sample-check` row (the card's sampling replayed bit for bit on the host),
Gemma 4 E2B with its assistant drafter, the whole vision suite, and lanes. A row whose
drafter or table is not on the host (its `requires`) is skipped and says so. Rows whose method
is not yet ported to Direct (such as the Qwen3.8-27B MTP chain pending Direct checkpoint MTP,
`#784`) carry a `"deferred"` reason and are reported visibly as `DEFERRED` during `--full`
rather than spawning a guaranteed-failing process; selecting only deferred rows with `--only`
exits with an actionable error before creating `--out`.

## Running it

```bash
# print the exact Direct commands first, without opening the card
tools/gate/gate.py --models <models dir> --kernels <kernel build dir> --h6 <H6 file> \
    --gaudium <gaudium binary> --dry-run [--full]
# then the card run (nothing else may hold the card; GAUDIUM_H6 may replace --h6)
tools/gate/gate.py --models <models dir> --kernels <kernel build dir> --h6 <H6 file> \
    --gaudium <gaudium binary> [--full] [--only <row name prefix>] [--out <dir>]
```

Direct engines compile no Synapse recipes, so `--build-cache` is retired and refused with an error.
Model names and `{models}` in the rows resolve in `--models`. It prints each row's command and
verdict, and writes `report.json`, each row's prompts, engine log and output under `--out`
(default `gate-out/<UTC time>/`). `--list` lists the rows, `--dry-run` prints the commands,
and options after `--` go to every engine process. The exit status is 0 only when every
selected row passed or was skipped. An engine that outlives `--timeout`, or is running when the gate is
cancelled (Ctrl-C, SIGTERM), gets SIGTERM and the gate waits for it to drain its launches and exit;
it never sends SIGKILL, and if the engine is still running 300 s later the gate stops and leaves it.

## Sweep of the opt-in FP8 readout matrix

`tools/gate/lm_head_fp8.json` holds, in the same row format, the exactness rows of
`--lm-head fp8` / `fp8-amax` ([lm-head-fp8.md](lm-head-fp8.md)): DSpine and
DFlash2 on Qwen3.8-27B, DFlash2 on the routed Qwen3.6 MoE, and lanes (with the Qwen MTP chain
rows marked deferred pending `#784`). It is
not part of the standing gate: run it with `--config tools/gate/lm_head_fp8.json`. The sweep checks against its committed
FP8-head golden streams and against the `K=0` reference of every run.

## Golden streams

`tools/gate/golden/<key>.json` holds, per golden key (one model configuration: weights, K/V
cache and their precision), the K=0 token stream of every prompt and sampling. Several rows share
a key: every method of one configuration must give the same stream. They are written by this
engine, never by another stack:

```bash
tools/gate/gate.py ... --write-golden [--only <row>]
```

`--write-golden` takes a stream only from a run that was identical to its K=0 reference. A
golden change is a change of the engine's K=0 output (a kernel, a graph, a template or the
numerics changed): write it again only when that change is intended, and say so in the pull
request with the old and new first differing index the gate printed.

## Known ties

`tools/gate/known_ties.json` lists traced numerical near-ties: a run of a row, prompt and
sampling that may differ from K=0 first at one generated index, accepted only when the engine's
fork trace for that index is in the log. An entry needs a note with the margin and the run that
found it. It exists for the opt-in modes of AGENTS.md section 7 (a default method never forks);
never add one to get a failing method through.

## Its own tests

`python3 -m unittest discover -s tools/gate -p 'test_*.py'` runs the gate against a fake engine
(golden write and check, a changed K=0 stream, a fork with and without a listed tie, missing
reports, a crash, `--sample-check`, skips, a dry run) and checks the tracked rows, ties and
golden files. The hosted CI runs it.
