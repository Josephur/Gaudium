# Replaying one Flash prefill block

Use an isolated diagnostic load with a known prompt. A capture belongs to the first matching work seen on the selected stage. Another request on the same load can supply that work. Keep the files private, including maps and activation bundles. A drained diagnostic changes timing. Use a fresh ordinary load for measurement.

## Select a tile

Set `GAUDIUM_NEMO_SERVED_ROUTE_CAPTURE=rank=0,block=13,rows=4096,pos=0,out=/path/to/fresh-dir` before the four-stage load. Check the actual block ranges at startup. Stage and block numbers start at zero. The block must use V2 experts. The optional `rows` filter matches the physical tile size. `pos` selects the logical start. `tile` counts matching occurrences starting at zero, after those filters. Omit `tile` for the first match.

The default diagnostic writes a census. Add `mode=full` for the route map and `inputs=1` as well to save the BF16 streams that make it replayable. The optional `max_bytes` limit covers the activation file including its header and defaults to 512 MiB. Label an experiment with `experiment=name`. Use a new directory for each run. Existing files are never overwritten. Unset the variable to disable capture.

The hook runs after the selected complete expert sequence on the cached prompt path and before the next use of its buffers. It cannot observe writing, verification, a paired overlap plan or an unrelated uncached observer path. Inspect the stage's `served_route_capture` record and require all expected files. A prompt with no matching tile produces no capture. Check valid and physical row counts separately. A full dump without inputs has no usable activation digests for replay.

## Replay on one card

Close and drain the serving load. Use the same checkpoint, formats, kernel set, compatible authenticated controllers and slot height. Replace the sample block, rows and height with the captured values. On a separately granted card run the following with the diagnostic release.

```sh
gaudium --nc-direct-check \
    "v2-route-census:flash=$model,blocks=13,rows=4096,slot_h=64,dispatch=static,mode=counts,replay=$stem.route.json,inputs=$stem.act.bin,out=$fresh" \
    "$kernels" "$model" "$h6"
```

Repeat with `dispatch=compact` in a fresh directory. Check the actual dispatch, routing weights and IDs, verification record, output hash and exit status. A compact request alone does not establish which program ran. The saved post-mixer stream occupies the mixer digest field of the original census schema, distinguished by `input_source=served_prefill_pm`. A checkpoint fingerprint covers the layout, index, configuration and expert metadata. Keep the actual model files fixed as well.
