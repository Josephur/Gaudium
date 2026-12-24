# A2UI 1.0 test data

Taken from <https://github.com/a2ui-project/a2ui> at commit `c2e13e5a6018f0a4305a808212bcfe155e8262e0`
(2026-12-23), Apache-2.0 (`LICENSE`). Used by `ui/test/a2ui-schema.mjs` and `ui/test/a2ui-spec.test.mjs` only; the
server and the page never read it.

- `schema/`: the seven JSON schemas of `specification/v1_0` and its basic catalog (content unchanged).
- `examples.json`: the basic catalog's example interfaces, one entry per file.
- `cases.json`: the conformance cases that apply to protocol 1.0 and to what this page does, by subject.

Changed from the originals: the cases are converted from YAML to JSON, reduced to that subset and grouped; the
examples are joined into one file; indentation and descriptions that the tests do not use are removed.
