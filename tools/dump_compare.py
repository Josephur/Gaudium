#!/usr/bin/env python3
"""Compare two step dumps tensor by tensor: a reference (the graph-compiler path's
`GAUDIUM_IK_DUMP`) against a Direct one (`--ik2-direct-batch --dump`, which also writes
`dtypes.tsv`, the element type of every file).

  dump_compare.py <reference-dir> <direct-dir> [--top 40] [--all]

For each file both dumps hold, in the Direct manifest's order: identical, or the element type,
count, number of differing elements, the largest absolute difference and the relative L2 error.
Files that only one side holds, or of different sizes, are listed apart. Exit status 1 when any
common file differs. Needs numpy; CPU only.
"""
import argparse
import os
import sys

import numpy as np

KINDS = {
    "Bf16": ("bf16", 2),
    "Float": ("f32", 4),
    "Int32": ("i32", 4),
    "Int8": ("i8", 1),
    "Uint8": ("u8", 1),
    "Fp8_143": ("u8", 1),
}


def values(raw, kind):
    if kind == "bf16":
        return (np.frombuffer(raw, dtype=np.uint16).astype(np.uint32) << 16).view(np.float32)
    if kind == "f32":
        return np.frombuffer(raw, dtype=np.float32)
    if kind == "i32":
        return np.frombuffer(raw, dtype=np.int32)
    if kind == "i8":
        return np.frombuffer(raw, dtype=np.int8)
    return np.frombuffer(raw, dtype=np.uint8)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("reference")
    ap.add_argument("direct")
    ap.add_argument("--top", type=int, default=40, help="differing files to print (default 40)")
    ap.add_argument("--all", action="store_true", help="print identical files too")
    a = ap.parse_args()
    manifest = os.path.join(a.direct, "dtypes.tsv")
    order = []
    with open(manifest) as f:
        for line in f:
            name, _, dtype = line.rstrip("\n").partition("\t")
            order.append((name, dtype))
    ref = {n[:-4] for n in os.listdir(a.reference) if n.endswith(".bin")}
    names = {n for n, _ in order}
    same, differ, apart = 0, [], []
    for name, dtype in order:
        if name not in ref:
            apart.append(f"{name}: only in {a.direct}")
            continue
        x = open(os.path.join(a.reference, name + ".bin"), "rb").read()
        y = open(os.path.join(a.direct, name + ".bin"), "rb").read()
        if len(x) != len(y):
            apart.append(f"{name}: {len(x)} bytes against {len(y)}")
            continue
        if x == y:
            same += 1
            if a.all:
                print(f"{name}: identical ({len(x)} bytes)")
            continue
        kind, width = KINDS.get(dtype, ("u8", 1))
        if len(x) % width:
            kind = "u8"
        u, v = values(x, kind).astype(np.float64), values(y, kind).astype(np.float64)
        bad = np.count_nonzero(~((u == v) | (np.isnan(u) & np.isnan(v))))
        finite = np.isfinite(u) & np.isfinite(v)
        d = np.abs(u[finite] - v[finite])
        rel = np.linalg.norm(u[finite] - v[finite]) / max(np.linalg.norm(u[finite]), 1e-30)
        nan = int(np.count_nonzero(np.isnan(v))) if kind in ("bf16", "f32") else 0
        differ.append((name, kind, u.size, bad, float(d.max()) if d.size else float("nan"), rel, nan))
    print(f"{same} identical, {len(differ)} differ, {len(apart)} not comparable")
    for name, kind, n, bad, dmax, rel, nan in differ[: a.top]:
        print(f"{name} [{kind} x{n}]: {bad} differ, max |d| {dmax:.4g}, rel L2 {rel:.3g}" + (f", {nan} NaN in direct" if nan else ""))
    if len(differ) > a.top:
        print(f"... {len(differ) - a.top} more")
    for line in apart:
        print(line)
    only_ref = sorted(ref - names)
    if only_ref:
        print(f"{len(only_ref)} files only in {a.reference}: {', '.join(only_ref[:20])}")
    sys.exit(1 if differ else 0)


if __name__ == "__main__":
    main()
