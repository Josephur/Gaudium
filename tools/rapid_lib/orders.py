"""Compile a locally authored scheduling function into data, with no executable on the card host."""
from contextlib import contextmanager, ExitStack
from copy import deepcopy
from functools import cache, partial
import hashlib
import json
import os
from pathlib import Path
import runpy
import tempfile

from . import captures, placement


def sha(data):
    return hashlib.sha384(data).hexdigest()


def graphs(path):
    meta, body = captures.unpack(Path(path))
    if meta:
        captures.check(meta,"graphs",{})
    result = {}
    for line in body.splitlines():
        digest, instances, text = line.split("\t")
        if sha(text.encode()) != digest or digest in result or int(instances) <= 0:
            raise ValueError("bad or duplicated shape in graph capture")
        nodes = []
        for op in text.split(";"):
            if not op or op[0] not in "MV":
                raise ValueError("invalid graph operation")
            size, *after = map(int, op[1:].split(","))
            if size < 0 or any(not 0 <= i < len(nodes) for i in after) or len(set(after)) != len(after):
                raise ValueError("bad predecessor in capture")
            nodes.append(dict(engine="matrix" if op[0] == "M" else "vector", bytes=size, after=after))
        result[digest] = nodes
    if not result:
        raise ValueError("the capture has no supported graphs")
    return result


@contextmanager
def validation(check=None):
    """Share one lazy planner connection across all orders of a preparation."""
    if check is not None:
        yield check
        return
    program = os.environ.get("GAUDIUM_DIRECT_PLANNER")
    if program is None:
        yield _validate
        return
    path = Path(program).absolute()
    with ExitStack() as stack:
        @cache
        def client():
            return stack.enter_context(placement.connect(path))

        yield partial(_validate, client=client)


def validate(nodes, order):
    with validation() as check:
        check(nodes, order)


def _validate(nodes, order, client=None):
    # A bad permutation anywhere takes precedence over the first bad edge.
    n = len(nodes)
    error = "return every original index exactly once in a list"
    if not isinstance(order, list) or len(order) != n:
        raise ValueError(error)
    at = [None] * n
    for i, op in enumerate(order):
        if type(op) is not int or not 0 <= op < n or at[op] is not None:
            raise ValueError(error)
        at[op] = i

    # The first operation in issue order with an unmet wait, and that wait.
    unmet = next(((op, prior) for op in order for prior in nodes[op]["after"]
                  if not 0 <= prior < n or at[prior] >= at[op]), None)
    if unmet:
        error = "operation {} needs {} first".format(*unmet)

    # Python-only clients and graphs outside the wire format end here. A reply repeats
    # the order but not the edges, so the planner has to agree with the edges above.
    if (client is not None and n <= placement.OPERATIONS
            and sum(len(node["after"]) for node in nodes) <= placement.EDGES):
        try:
            refused = placement.place(client(), nodes, order, at)
        except (OSError, ValueError) as exc:
            if unmet:
                raise ValueError(f"{error}. {exc}") from exc
            raise
        expected = unmet[0] if unmet else None
        if refused != expected:
            said = "no unmet dependency" if refused is None else f"an unmet dependency of operation {refused}"
            raise ValueError((f"{error}. " if unmet else "") + f"The Direct planner disagrees and reports {said}")
    if unmet:
        raise ValueError(error)


def read(obj, base, check=None):
    keys = {"source", "source_sha256", "graphs", "file", "pin"}
    if not isinstance(obj, dict) or set(obj) != keys or not all(isinstance(v, str) for v in obj.values()):
        raise ValueError("use tools/rapid order to compile your scheduler")
    src = base / obj["source"]
    if hashlib.sha256(src.read_bytes()).hexdigest() != obj["source_sha256"]:
        raise ValueError("planner source changed. Rebuild with tools/rapid order")
    catalog = graphs(base / obj["graphs"])
    if (base / obj["file"]).stat().st_size > 4 << 20:
        raise ValueError("order file too large")
    blob = (base / obj["file"]).read_bytes()
    if not 0 < len(blob) <= 4 << 20 or sha(blob) != obj["pin"]:
        raise ValueError("order file is empty, oversized or changed")
    with validation(check) as check:
        seen = set()
        for line in blob.decode().splitlines():
            key, seq = line.split("\t")
            if key not in catalog or key in seen:
                raise ValueError("stale or duplicate graph key")
            columns=list(map(int, seq.split(",")))
            check(catalog[key], columns)
            if columns == list(range(len(columns))):
                raise ValueError("order file contains a no-op. Use tools/rapid order to regenerate it")
            seen.add(key)
    return obj["pin"], blob


def build(args):
    """Run only trusted local scripts explicitly named by the caller."""
    capture = Path(args.graphs).resolve()
    catalog = graphs(capture)
    out = Path(args.out).resolve()
    if out.exists():
        raise ValueError(f"{out} already exists. Choose a fresh destination")
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        dest = Path(tmp)/"orders"
        _write(args, capture, catalog, dest)
        dest.rename(out)
    print(f"Use --variants {out/'variants.json'} at the same phase, width and prefix.")


def _write(args, capture, catalog, dest):
    with validation() as check:
        dest.mkdir()
        (dest/"graphs.tsv").write_bytes(capture.read_bytes())
        variants = []
        distinct = {}
        for script in args.planners:
            src = Path(script).resolve()
            saved = dest / f"planner-{len(variants)+1:02}.py"
            saved.write_bytes(src.read_bytes())
            code = runpy.run_path(str(saved),run_name="rapid_planner")
            choices = code.get("planners", {src.stem:code.get("order")})
            if not isinstance(choices,dict) or not choices or not all(callable(f) for f in choices.values()):
                raise ValueError(f"{script} needs def order(nodes) or a planners dictionary of functions")
            for name, fn in choices.items():
                if not isinstance(name, str) or not name.isascii() or not name.replace("-","").replace("_","").isalnum():
                    raise ValueError("use short alphanumeric planner names")
                if any(x["id"]==name for x in variants):
                    raise ValueError(f"repeated planner name {name}")
                lines = []
                for key, nodes in catalog.items():
                    seq = fn(deepcopy(nodes))
                    if seq is None:
                        continue
                    check(nodes,seq)
                    if seq != list(range(len(nodes))):
                        lines.append(key+"\t"+",".join(map(str,seq))+"\n")
                if not lines:
                    raise ValueError(f"{name} changes no captured order")
                blob = "".join(sorted(lines)).encode()
                pin = sha(blob)
                if pin in distinct:
                    raise ValueError(f"{name} gives exactly the same orders as {distinct[pin]}")
                distinct[pin] = name
                data = dest/f"plan-{len(variants)+1:02}.order"
                data.write_bytes(blob)
                config = dict(graphs="graphs.tsv", file=data.name, source=saved.name,
                              pin=pin, source_sha256=hashlib.sha256(saved.read_bytes()).hexdigest())
                variants.append(dict(id=name, orders=config))
                print(f"{name}  changed {len(lines)}/{len(catalog)} distinct graph shapes")
        if len(variants) > 64:
            raise ValueError("maximum 64 planners per batch")
        (dest/"variants.json").write_text(json.dumps(variants,indent=2)+"\n")
