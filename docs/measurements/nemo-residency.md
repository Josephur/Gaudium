# Command storage on a NemoChonk stage

Run one Direct model load with `GAUDIUM_NEMO_PROFILE=1`. Keep the complete server log through a clean shutdown. Record the actual command area, plan, loaded formats, prompt lengths, reuse, drafts and user count alongside it. Submit two distinct batches to check that the second one can reuse the first batch's programs.

```sh
python3 -B tools/bench/nemo_residency.py server.log --stages 4 --expect compact --require-pool
```

Use `--expect static` for the static control or `--expect mixed` when both kinds of wide V2 programs must execute on every stage. Omit the expectation to inspect the actual paths. The count for short static programs is separate. A nonzero status indicates a failed check or an invalid capture. Read the problems on each stage before interpreting timing.

Use `--expect compact` when every executed wide tile must be routed. Automatic prompt routing can leave the ordinary 32-row switch off. In that case check the stage's routing scope, the 64-row controller capability and the corresponding builds. The checker accepts a 4,096-row build under `auto_wide_read` and a 1,024-row build when `v2_narrow_h64=true` in either automatic read scope. Prewarming a routed tile alone cannot pass an execution check.

Each stage reports the following.

- `expert_builds` records a successfully bound ordinary expert group before insertion, including prewarm groups. The record includes the physical slot height, live expert width, wave count, actual dispatch and command capacity at build time. Later kernel windows can shrink the pool. A replacement can coexist with its predecessor. Never sum these observations as a resident set. Both on-demand cache builds and uncached builds have `warm=false`. Check cache misses and evictions separately. Packed expert builds are outside this series, so `--require-pool` will reject a resident set consisting only of packed experts.
- `cache_total` adds the pages charged to the five caches at close. `unaccounted_pages` compares that number with the difference between actual use before and after releasing them. The allocator counts shared owners once. Other session allocations can remain live. A nonzero difference needs investigation.
- `min_observed_free` is the least free space in the available observations. `min_observed_extent` is the smallest observed largest contiguous run of free table records. A fragmented table can fail to fit a group even if the total number of free entries appears sufficient.
- `warm_keys` counts successful prompt prewarm keys. The warm charge alone cannot establish residency. Check failed builds, later eviction, route counts and the final release.

Older logs can show thrashing or an unexpected fallback without the two pool snapshots. They cannot establish a release balance. Use `--require-pool` to reject those logs. The observations do not cover every intermediate allocation. Keep allocation, rollback and device bounds checks in force.
