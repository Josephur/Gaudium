"""The JSON editing surface and bounded, non-executable runner input."""
import hashlib
import itertools
import math
import json
from pathlib import Path
import re
import struct

from . import captures, formats, orders
from .results import describe_control

FEATURES = ("matrix", "depth", "fanout", "bytes", "position", "locality")
LIMIT = 64
NAME = re.compile(r"[a-zA-Z0-9][a-zA-Z0-9._-]{0,79}")
# Interleave substantially different policies before exploring combinations.
DIRECTIONS = (
    ("matrix-first", (128, 0, 0, 0, 0, 0)),
    ("vector-first", (-128, 0, 0, 0, 0, 0)),
    ("critical", (0, 1, 0, 0, 0, 0)),
    ("unlock", (0, 0, 1, 0, 0, 0)),
    ("alternate", (0, 0, 0, 0, 0, -64)),
    ("group", (0, 0, 0, 0, 0, 64)),
    ("large", (0, 0, 0, 1, 0, 0)),
    ("late", (0, 0, 0, 0, 1, 0)),
    ("critical-matrix", (1, 32, 1, 0, 0, 0)),
    ("critical-vector", (-1, 32, 1, 0, 0, 0)),
    ("depth-last", (0, -1, 0, 0, 0, 0)),
    ("critical-group", (0, 1, 2, 0, 0, 32)),
    ("unlock-last", (0, 0, -1, 0, 0, 0)),
    ("matrix-late", (256, 0, 0, 0, 1, 0)),
    ("vector-late", (-256, 0, 0, 0, 1, 0)),
    ("critical-alternate", (0, 2, 1, 0, 0, -32)),
    ("fanout-group", (0, 1, 32, 0, 0, 8)),
    ("short", (0, 0, 0, -1, 0, 0)),
    ("small-matrix", (256, 0, 0, -1, 0, 0)),
    ("alternate-late", (0, 0, 0, 0, 1, -256)),
)


# Default context and alignment for native Direct runners.
DIRECT = {"muse": (8192,1024), "gemma4": (4096,4096),
          "inkling2": (4096,4096), "qwen3": (8192,1024), "qwen4": (4096,1024)}
# Keep checkpoint identity in captures even when two models use one adapter.
ADAPTER = {name:name for name in DIRECT}
ADAPTER.update({"gemma4-e4b":"gemma4", "gemma4-12b":"gemma4", "gemma4-31b":"gemma4",
                "qwen3.6":"qwen3", "qwen3.8":"qwen3", "holo4-27b":"qwen3", "holo4-35b":"qwen3"})
# The longest context each checkpoint is rated for. The engine's check of the actual load still decides.
RATED = {"nano": 1 << 20, "flash": 1 << 20, "muse": 1 << 20, "inkling2": 1 << 20, "qwen4": 1 << 20,
         "qwen3": 40960, "qwen3.6": 262144, "qwen3.8": 262144, "holo4-27b": 262144, "holo4-35b": 262144,
         "gemma4": 131072, "gemma4-e4b": 131072, "gemma4-12b": 262144, "gemma4-31b": 262144}
# Default context, maximum context, alignment.
DIRECT = {name:(DIRECT[family][0], RATED[name], DIRECT[family][1]) for name,family in ADAPTER.items()}
MODELS = ("nano", "flash", *DIRECT)
# A replay fills the context in blocks of this many positions: several tiles of a long prompt.
BLOCK = 4096
# Tokens a replay generates at the end of every block, unless --generate says otherwise. Only they run the decode step.
# The rest of the block is read as one stretch of a prompt, which the engine cuts into its own tiles.
GENERATE = 32
# Blocks of one window, and the context depths the windows lie around. The runners use the same rule.
WINDOW = 2
LADDER = (8192, 32768, 65536, 131072, 249856, 524288)
# Models whose runner can continue from a position the control kept. With the others every candidate fills the whole context.
WINDOWS = ("nano", "flash", "qwen3", "qwen3.6", "qwen3.8", "holo4-27b", "holo4-35b", "qwen4")
# The longest replay of each checkpoint that ran to its end on a card.
# Evidence, not a limit: the plan says when a replay goes beyond it. The guide lists the sessions. Update both together.
REPLAYED = {"nano": 1 << 20, "flash": 8192, "gemma4": 131072, "gemma4-e4b": 131072, "gemma4-12b": 262144, "gemma4-31b": 262144,
            "muse": 262144, "inkling2": 262144, "qwen3": 40960, "qwen3.6": 8192, "qwen3.8": 262144, "qwen4": 1 << 20}
# Prefill replays are long and steady. Decode replays are short and noisy, and cost little to repeat.
SAMPLES = {"prefill": 5, "decode": 7}
# Recorded single-card screens: these separated from the control most often, per phase.
# `late` nearly always makes a distinct program, so a two-candidate smoke test measures something.
FIRST = {"prefill": ("vector-first", "late", "alternate", "group", "unlock", "large"),
         "decode": ("critical-alternate", "late", "critical-group", "critical-vector", "fanout-group", "group")}


# What a baseline may name. Everything it leaves out stays as the engine resolved it for the session.
BASELINE = {"prefill": ("tile", "pipeline", "chain", "time"), "decode": ("time",)}


def default_cards(model):
    return 4 if model == "flash" else 1


def default_model(cards):
    return "flash" if (cards or 1) >= 4 else "nano"


def default_rows(phase, model):
    if phase == "decode":
        return 1
    return 32 if model == "qwen4" else 1024


def default_prefix(phase, model):
    if phase == "prefill":
        return 0
    return 32 if model == "qwen4" else 1024


def baseline_option(text):
    """Read --baseline: JSON text, a JSON file, or `none` for the engine's own program."""
    if text is None or isinstance(text, dict):
        return check_baseline(text or {})
    if text.strip() in ("none", "default"):
        return {}
    raw = text if text.lstrip().startswith("{") else Path(text).read_text()
    return check_baseline(json.loads(raw, object_pairs_hook=unique))


def check_baseline(obj):
    exact(obj, tuple(BASELINE))
    for phase, part in obj.items():
        exact(part, BASELINE[phase])
        for key in ("chain", "time"):
            if key in part and type(part[key]) is not bool:
                raise ValueError(f"baseline {phase} {key} must be true or false")
    return {phase: dict(part) for phase, part in obj.items() if part}


def effective(item, control, phase, rows, cards):
    """Tile, tiles in flight, chain and time of a candidate. What it leaves out comes from the control.
    A switch the control leaves out too is None: the runner takes what the engine resolved."""
    control = control or {}
    width = min(rows, 1024)
    tile = bounded("tile", item.get("tile", control.get("tile", width)), 1, width)
    if phase == "prefill" and (tile % 32 or rows % tile):
        raise ValueError(f"tile must be a multiple of 32 dividing {rows}")
    limit = min(cards, rows // tile)
    wanted = item.get("pipeline", control.get("pipeline", limit))
    # A control tuned for full tiles still applies when a candidate cuts smaller ones.
    depth = bounded("pipeline", wanted if "pipeline" in item else min(wanted, limit), 1, limit)
    if any(key in item and type(item[key]) is not bool for key in ("chain", "time")):
        raise ValueError("chain and time need true or false")
    return tile, depth, limit, [item.get(key, control.get(key)) for key in ("chain", "time")]


def columns(flags, direct=False):
    """Chain, merge and time of a plan line. The engine lost the merge. Its column now says `-` in a line
    whose `-` for chain or time means the engine's own setting. The single-card runners know 0 and 1 only."""
    if direct:
        if any(flags):
            raise ValueError("this model takes no chain or time")
        return ["0", "0", "0"]
    chain, time = ("-" if f is None else str(int(f)) for f in flags)
    return [chain, "-", time]


def control_line(control, phase, rows, prefix, cards):
    """The plan line of a baseline, or None when the control is the engine's own program."""
    if not control:
        return None
    tile, depth, limit, flags = effective({}, control, phase, rows, cards)
    if tile == min(rows, 1024) and depth == limit and flags == [None, None]:
        return None
    parts = ["control", phase, prefix, rows, tile, *columns(flags), "0,0,0,0,0,0", "-", "-", "-"]
    if depth != limit:
        parts.append(depth)
    return "\t".join(map(str, parts))


def defaults(phase, rows, count, cards=1, model=None, control=None, switches=True, allow_chain=True):
    control = (control or {}) if model not in DIRECT else {}
    base = effective({}, control, phase, rows, cards)
    # A replay takes no switch candidates, and the single-card runners know none.
    switches = switches and model not in DIRECT

    def raw():
        # Of each on and off pair one may be the control's own program. The runner names it a duplicate
        # and does not time it. The other one measures what the engine's choice is worth.
        if phase == "prefill" and switches and allow_chain:
            yield {"id": "plain", "chain": False}
            yield {"id": "chain", "chain": True}
        if switches:
            yield {"id": "time", "time": True}
            yield {"id": "listed", "time": False}
        if phase == "prefill" and switches:
            for depth in range(1,min(cards,rows//1024)):
                yield {"id":f"pipeline-{depth}", "pipeline":depth}
            width = min(rows,1024)
            # Smaller tiles pay off by overlapping cards. On one card every recorded trial was slower.
            for size in (width // 2, width // 4, width // 8) if cards > 1 else ():
                if size >= 32 and size % 32 == 0 and rows % size == 0:
                    yield {"id": f"tile-{size}", "tile": size}
        # Same-engine branches can make engine-first policies identical to control.
        directions = DIRECTIONS
        if model in DIRECT:
            first = FIRST[phase]
            directions = sorted(DIRECTIONS, key=lambda d: first.index(d[0]) if d[0] in first else len(first))
        for name, weights in directions:
            yield {"id": name, "priority": dict(zip(FEATURES, weights))}
        for depth, locality, matrix in itertools.product((1, 8, -4, 16), (0, -16, 16), (-8, 8, -64, 64)):
            yield {"id": f"mix-{depth}-{locality}-{matrix}",
                   "priority": {"depth": depth, "matrix": matrix, "locality": locality, "fanout": 3}}

    def generate():
        # Against a baseline some stock ideas are the control itself or each other.
        seen = {(base[0], base[1], tuple(base[3]), None)}
        for item in raw():
            tile, depth, _, flags = effective(item, control, phase, rows, cards)
            key = (tile, depth, tuple(flags), json.dumps(item.get("priority"), sort_keys=True) if "priority" in item else None)
            if key not in seen:
                seen.add(key)
                yield item
    return list(itertools.islice(generate(), bounded("count", count, 1, LIMIT)))


def bounded(name, value, low, high):
    if type(value) is not int or not low <= value <= high:
        raise ValueError(f"{name} must be an integer in {low}..{high}")
    return value


def exact(obj, allowed):
    if not isinstance(obj, dict):
        raise ValueError("expected a JSON object")
    extra = obj.keys() - set(allowed)
    if extra:
        raise ValueError(f"unknown field {sorted(extra)[0]!r}. Allowed fields are {', '.join(allowed)}")


def unique(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON field {key!r}")
        result[key] = value
    return result


def replay_rows(text, context):
    """Positions --replay fills. `max` is the whole context."""
    if text == "max":
        return context // BLOCK * BLOCK
    if not re.fullmatch("[0-9]{1,7}", str(text)):
        raise ValueError("--replay takes a number of tokens, in multiples of 4096, or max")
    return int(text)


def replay_work(args, phase, model):
    """Tokens to generate in each block for one phase of a replay, and the blocks of a window (0: no windows)."""
    generate = GENERATE if args.generate is None else args.generate
    bounded("generate", generate, 1 if phase == "decode" else 0, 512)
    return generate, 0 if getattr(args, "full", False) or model not in WINDOWS else WINDOW


def ladder(blocks):
    """Block counts at which a replay of `blocks` blocks closes a speed segment."""
    return [d // BLOCK for d in LADDER if d // BLOCK < blocks] + [blocks]


def windows(blocks, window):
    """The stretches of blocks a candidate replays: all of them, or the first blocks, the blocks
    around every depth of the ladder and the last blocks."""
    if not window:
        return [(0, blocks)]
    spans = [(0, min(window, blocks))]
    for end in ladder(blocks):
        first = max(blocks - window, 0) if end == blocks else end - min(window // 2, end)
        span = (first, min(first + window, blocks))
        if span[0] <= spans[-1][1]:
            spans[-1] = (spans[-1][0], max(spans[-1][1], span[1]))
        else:
            spans.append(span)
    return spans


def repeats(blocks, window):
    """The stretches the control repeats after a candidate."""
    return windows(blocks, window) if window else [(0, min(2, blocks))]


def stretches(spans):
    return ",".join(f"{a}-{b}" for a, b in spans)


def replay_context(args, model):
    """The smallest context of the model that holds a replay, or its rated maximum for `max`."""
    rated, step = RATED.get(model, 1 << 20), DIRECT.get(model, (0, 0, 1024))[2]
    if args.replay == "max":
        return rated
    need = replay_rows(args.replay, rated)
    context = max(-(-need // step) * step, DIRECT.get(model, (8192,))[0])
    if context > rated:
        raise ValueError(f"this replay fills {need} positions, {model} is rated for {rated}. Use --replay max or fewer tokens")
    return context


def validate_work(phase, rows, prefix, context, generate=None):
    bounded("context", context, 1024, 1 << 20)
    bounded("prefix", prefix, 0, context)
    if context % 1024 or prefix % 32:
        raise ValueError("context must be a multiple of 1024 and prefix a multiple of 32")
    if generate is not None:
        if phase not in ("prefill", "decode"):
            raise ValueError("choose prefill or decode")
        if bounded("replay", rows, BLOCK, 1 << 20) % BLOCK or prefix:
            raise ValueError("a replay fills whole blocks of 4096 positions from position zero. Use a multiple of 4096")
        if rows > context:
            raise ValueError(f"this replay fills {rows} positions, context is {context}. Increase --context, or use --replay max")
        return
    if phase == "prefill":
        if bounded("prefill rows", rows, 32, 8192) % 32 or (rows > 1024 and rows % 1024):
            raise ValueError("use 32-row steps through 1024, then whole 1024-row tiles through 8192")
    elif phase == "decode":
        bounded("decode rows", rows, 1, 16)
    else:
        raise ValueError("choose prefill or decode")
    if prefix + rows > context:
        raise ValueError(f"need at least {prefix+rows} tokens. Increase --context to a multiple of 1024")


def elf_text_section(blob):
    return elf_section(blob, ".text")


def elf_section(blob, wanted):
    """Return raw bytes of the unique SHT_PROGBITS section with this name from a bounded little-endian ELF."""
    if (not 64 <= len(blob) <= 2 << 20 or blob[:4] != b"\x7fELF" or blob[4] not in (1, 2)
            or blob[5:7] != b"\x01\x01"):
        raise ValueError("expected a bounded little-endian ELF kernel object")
    big = blob[4] == 2
    off, = struct.unpack_from("<Q" if big else "<I", blob, 40 if big else 32)
    size, count, names = struct.unpack_from("<HHH", blob, 58 if big else 46)
    if size != (64 if big else 40) or not 0 < names < count or off + size * count > len(blob):
        raise ValueError("invalid kernel section table")

    def section(i):
        at = off + i * size
        name, kind = struct.unpack_from("<II", blob, at)
        start, length = struct.unpack_from("<QQ" if big else "<II", blob, at + (24 if big else 16))
        if start + length > len(blob):
            raise ValueError("kernel section outside file")
        return name, kind, blob[start:start+length]
    strings = section(names)[2]
    label = wanted.encode() + b"\0"
    found = []
    for i in range(count):
        name, kind = struct.unpack_from("<II", blob, off + i * size)
        if strings[name:name+len(label)] == label and kind == 1:
            found.append(section(i)[2])
    if len(found) != 1:
        raise ValueError(f"expected exactly one {wanted} section, found {len(found)}")
    return found[0]


def stale_s0(text):
    """Where a load or store takes S0 right behind a load-unit move into it, or None.

    The card then sees S0 as it was before the move and the simulator does not show it. This is
    the rule of stale_s0 in gaudium/tests/direct_kernel_sources.rs.
    """
    moved = False
    for at in range(0, len(text) - 31, 32):
        lo, hi = (int.from_bytes(text[i:i+16], "little") for i in (at, at + 16))
        # One instruction of an arithmetic and a memory half, or two of a half each.
        if lo & 1 == 0:
            halves = [0] if lo >> 2 & 63 == 0x22 else [hi]
        else:
            halves = [half if half & 3 == 3 else 0 for half in (lo, hi)]
        for half in halves:
            if moved and 0x40 in (half >> 2 & 255, half >> 45 & 255):
                return at
            moved = half >> 18 & 31 == 5 and half >> 10 & 255 == 0x40
    return None


def machine_text(blob):
    """Identify actual TPC instructions. Metadata and paths do not make distinct kernels."""
    text = elf_text_section(blob)
    size = len(text)
    if size == 0:
        raise ValueError(".text section is empty")
    if size > 65536:
        raise ValueError(f".text is {size:,} bytes ({size - 65536:,} bytes over the 64 KiB / 65,536 B limit; must be < 65,536 B)")
    if size == 65536:
        raise ValueError(".text is 65,536 bytes (at the 64 KiB / 65,536 B cap; must be strictly < 65,536 B, trim at least 32 B)")
    if size % 32:
        raise ValueError(f".text size {size:,} bytes is not a multiple of 32-byte TPC instruction bundles")
    at = stale_s0(text)
    if at is not None:
        raise ValueError(f".text reads S0 at {at:#x} right behind a load-unit move into it, where the card still has "
                         "the old value. Use another register or put an instruction between them")
    return text


def kernel_files(obj, base):
    exact(obj, ("target", "object", "pin", "source", "build", "source_sha256"))
    target = obj.get("target", "")
    if not isinstance(target, str) or not NAME.fullmatch(target) or not target.endswith(".o"):
        raise ValueError("kernel target must be a single .o filename")
    if not all(isinstance(obj.get(k), str) and obj[k] for k in ("object", "source", "pin", "build", "source_sha256")):
        raise ValueError("use tools/rapid kernel to record source, build, object and the expected text pin")
    # The review reconstructs the source diff against this committed engine path.
    # Validate here so plan, prepare-only and live batches reject the same bad record.
    fields = obj["build"].split(maxsplit=3)
    if (len(fields) != 4 or not re.fullmatch(r"[0-9a-f]{40}(?:[0-9a-f]{24})?", fields[0])
            or not re.fullmatch(r"kernels/tpc/[\w.]+\.[cs]", fields[1])
            or fields[2] != "tpc-clang"):
        raise ValueError(f"{target} needs a build record with the full engine commit, kernels/tpc/FILE.c or .s "
                         f"and tpc-clang command. Regenerate with tools/rapid kernel {target} SOURCE.c --out DIR")
    path = base / obj["object"]
    if path.stat().st_size > 2 << 20:
        raise ValueError("object larger than 2 MiB")
    blob = path.read_bytes()
    pin = hashlib.sha384(machine_text(blob)).hexdigest()
    if pin != obj["pin"]:
        raise ValueError(f"{target} .text differs from the reviewed pin. Rebuild the kernel manifest")
    source = base / obj["source"]
    if not source.is_file() or source.stat().st_size > 2 << 20:
        raise ValueError("missing or oversized kernel source")
    if hashlib.sha256(source.read_bytes()).hexdigest() != obj["source_sha256"]:
        raise ValueError(f"{source} changed after compilation. Rebuild the manifest")
    return target, pin, blob


def replacements(item):
    if "kernel" in item and "kernels" in item:
        raise ValueError("use either kernel or kernels")
    if "kernel" in item:
        return [item["kernel"]]
    if "kernels" in item:
        if not isinstance(item["kernels"], list) or not 1 <= len(item["kernels"]) <= 16:
            raise ValueError("kernels must have 1..16 entries")
        return item["kernels"]
    return []


def record(item, phase, rows, prefix, base, objects, cards, control=None, direct=False, generate=None,
           check_order=None):
    exact(item, ("id", "tile", "pipeline", "chain", "time", "priority", "kernel", "kernels", "orders"))
    name = item.get("id", "")
    if not isinstance(name, str) or not NAME.fullmatch(name) or name == "control":
        raise ValueError("each variant needs a short, unique id. 'control' is reserved")
    if generate is not None and set(item).intersection(("tile", "pipeline", "chain", "time")):
        raise ValueError(f"{name}: a replay takes priority, orders and kernel candidates. Remove tile, pipeline, chain and time")
    if phase == "decode" and set(item).intersection(("chain","tile","pipeline")):
        raise ValueError(f"{name} uses prefill options on decode. Remove chain, tile and pipeline")
    try:
        tile, depth, limit, flags = effective(item, control, phase, rows, cards)
        same = effective({}, control, phase, rows, cards)
    except ValueError as exc:
        raise ValueError(f"{name}: {exc}") from exc
    priority = item.get("priority", {})
    exact(priority, FEATURES)
    weights = [bounded(key, priority.get(key, 0), -1024, 1024) for key in FEATURES]
    # Positive scalar multiples have identical scores, including every tie.
    divisor = math.gcd(*weights) or 1
    weights = [value // divisor for value in weights]
    if weights == [0,0,0,0,-1,0]:
        raise ValueError("negative position alone preserves every original index. Pick a different priority")
    target = pin = "-"
    order_pin = "-"
    if "orders" in item:
        if set(item).intersection(("chain", "time", "tile", "pipeline")):
            raise ValueError("a captured schedule needs the control it was captured from. Remove time, chain, tile and pipeline")
        if any(weights):
            raise ValueError("choose explicit orders or priority weights for each candidate")
        order_pin, blob = orders.read(item["orders"], base, check_order)
        objects[order_pin + ".order"] = blob
    changes = {}
    for k in replacements(item):
        filename, digest, blob = kernel_files(k, base)
        if filename in changes:
            raise ValueError(f"{name} repeats target {filename}")
        changes[filename] = digest
        objects[digest + ".o"] = blob
    if changes:
        target = ",".join(sorted(changes))
        pin = ",".join(changes[x] for x in sorted(changes))
    elif not (any(weights) or (tile, depth, flags) != (same[0], same[1], same[3]) or "orders" in item):
        raise ValueError(f"{name} makes no change. Rapid inserts the control itself")
    parts = [name, phase, prefix, rows, tile, *columns(flags, direct), ",".join(map(str, weights)), target, pin, order_pin]
    if generate is not None:
        # A replay line: its last column is the number of tokens generated in each block and the blocks of a window.
        parts[1] = "replay-" + phase
        parts.append("%d:%d" % generate)
    elif depth != limit:
        parts.append(depth)
    return "\t".join(map(str, parts))


def compile_batch(items, phase, rows, prefix, base, context, cards=1, control=None, direct=False, generate=None,
                  check_order=None):
    validate_work(phase, rows, prefix, context, generate)
    if not isinstance(items, list) or not 1 <= len(items) <= LIMIT:
        raise ValueError(f"expected a JSON list of 1..{LIMIT} variants")
    with orders.validation(check_order) as check:
        records, names, seen, objects = [], set(), {}, {}
        for index,item in enumerate(items,1):
            label = item.get("id") if isinstance(item,dict) else None
            try:
                line = record(item, phase, rows, prefix, base, objects, cards, control, direct, generate, check)
            except (ValueError,OSError) as exc:
                raise ValueError(f"{phase} variant {index} ({label or 'missing id'}): {exc}") from exc
            name, body = line.split("\t", 1)
            if name in names:
                raise ValueError(f"repeated id {name}")
            if body in seen:
                raise ValueError(f"{name} duplicates {seen[body]}. Change the schedule or machine code")
            names.add(name)
            seen[body] = name
            records.append(line)
    return records, objects


def count_images(seen, records):
    for record in records:
        targets, pins = record.split("\t")[9:11]
        seen.update((target,pin) for target,pin in zip(targets.split(","),pins.split(","),strict=True) if pin != "-")
    if len(seen) > LIMIT:
        raise ValueError("more than 64 distinct kernel images across this session. Try a smaller list or a fresh session")


def check_addition(existing, incoming):
    """Reject a full-session overflow without sending it to the resident runner."""
    images, schedules = set(), {}
    for root in (existing, incoming):
        for plan in root.glob("round-*/plan"):
            count_images(images,plan.read_text().splitlines())
        for path in root.glob("round-*/*.order"):
            schedules[path.name]=path.stat().st_size
    if sum(schedules.values()) > 32 << 20:
        raise ValueError("over 32 MiB of distinct orders across this session. Try a smaller list or a fresh session")


def prepare(args, folder):
    """Materialize each batch exactly once. A session can contain both phases."""
    bounded("cards", args.cards, 1, 8)
    model = getattr(args, "model", None)
    if model in DIRECT:
        _, cap, step = DIRECT[model]
        if args.cards != 1 or args.kv != "bf16" or str(args.reserve_mib) not in ("auto","0") or getattr(args,"engine",None):
            raise ValueError(f"{model} requires one card, BF16 KV, no extra reserve and the installed engine")
        if args.context % step or not step <= args.context <= cap:
            raise ValueError(f"{model} needs --context in multiples of {step} through {cap}")
        args.reserve_mib = "0"
    fmt_spec = getattr(args, "formats", None)
    if fmt_spec is None:
        fmt_spec = formats.extract(args, model, direct_models=DIRECT, live=False)
        args.formats = fmt_spec
    if args.samples is not None:
        bounded("samples", args.samples, 2, 20)
    bounded("wait", args.wait, 0, 120)
    bounded("repeat", args.repeat, 1, 8)
    if args.reserve_mib != "auto":
        if not re.fullmatch("[0-9]{1,5}",str(args.reserve_mib)):
            raise ValueError("--reserve-mib must be auto or an integer in 0..98304")
        bounded("reserve-mib", int(args.reserve_mib), 0, 98304)
    if (args.prefill or args.decode) and (args.phase != "both" or not args.prefill or not args.decode):
        raise ValueError("use both with --prefill JSON and --decode JSON. For one phase use --variants JSON")
    if (args.variants or args.prefill or args.decode) and args.count is not None:
        raise ValueError("custom lists already specify the count. Remove --count")
    if args.phase == "both" and (args.variants or args.rows is not None or args.prefix is not None):
        raise ValueError("use both --prefill JSON --decode JSON for custom lists, or one phase for custom rows or prefix")
    served = baseline_option(getattr(args, "baseline", None))
    if served and model in DIRECT:
        raise ValueError(f"{model} takes its control from the engine. Remove --baseline")
    replay = getattr(args, "replay", None)
    if replay is None and (getattr(args, "generate", None) is not None or getattr(args, "full", False)):
        raise ValueError("--generate and --full belong to a replay. Add --replay TOKENS or --replay max")
    if replay is not None and (args.rows is not None or args.prefix is not None or args.samples is not None or served):
        raise ValueError("a replay reads the stream from position zero, once per candidate, against the engine's own program. "
                         "Remove --rows, --prefix, --samples and --baseline")
    with orders.validation() as check:
        rounds, archive = _rounds(args, model, served, replay, check)
    _save(args, folder, rounds)
    return archive


def _rounds(args, model, served, replay, check):
    rounds, archive, distinct = [], [], set()
    phases = ("prefill", "decode") if args.phase == "both" else (args.phase,)
    for phase in phases:
        prefill = phase == "prefill"
        length = 32 if model == "qwen4" else 1024
        rows = args.rows if args.rows is not None else (length if prefill else 1)
        prefix = args.prefix if args.prefix is not None else (0 if prefill else length)
        generate = None
        if replay is not None:
            generate = replay_work(args, phase, model)
            rows, prefix = replay_rows(replay, args.context), 0
            validate_work(phase, rows, prefix, args.context, generate)
        base = Path.cwd()
        files = getattr(args,phase) or args.variants
        if files:
            items = []
            for filename in files:
                path = Path(filename).resolve()
                if path.stat().st_size > 4 << 20:
                    raise ValueError(f"{path.name} exceeds 4 MiB")
                part=json.loads(path.read_text(), object_pairs_hook=unique)
                if not isinstance(part,list) or not part:
                    raise ValueError(f"{path.name} must contain a non-empty JSON list")
                # Each contributing agent's objects stay relative to their source manifest.
                for item in part:
                    if not isinstance(item,dict):
                        raise ValueError(f"{path.name} contains a non-object candidate")
                    for entry in replacements(item)+([item["orders"]] if "orders" in item else []):
                        if not isinstance(entry,dict):
                            raise ValueError(f"{path.name} needs a full object or order manifest")
                        for key in ("object","source","graphs","file"):
                            if isinstance(entry.get(key),str) and entry[key]:
                                entry[key]=str((path.parent/entry[key]).resolve())
                items.extend(part)
        else:
            # A candidate that fills the whole context costs as much as the control: two by default.
            # In windows a candidate costs seconds.
            usual = 20 if generate is None else 6 if generate[1] else 2
            allow_chain = formats.allows_chain(getattr(args, "formats", None))
            items = defaults(phase, rows, usual if args.count is None else args.count, args.cards, model, served.get(phase),
                             generate is None, allow_chain=allow_chain)
        if model in DIRECT:
            if generate is None and ((prefill and prefix) or (not prefill and (rows != 1 or not prefix))):
                raise ValueError("use prefill from zero or a single decode row after a positive prefix")
            for item in items:
                exact(item, ("id", "priority", "orders", "kernel", "kernels"))
        records, objects = compile_batch(items, phase, rows, prefix, base, args.context, args.cards,
                                         served.get(phase), model in DIRECT, generate, check)
        control = control_line(served.get(phase), phase, rows, prefix, args.cards)
        kind = phase if generate is None else "replay-" + phase
        count_images(distinct,records)
        settings = None
        for item in items:
            if "orders" in item:
                o = item["orders"]
                identity,_ = captures.unpack(base / o["graphs"])
                if identity or args.cmd!="plan":
                    captures.check(identity,"graphs",dict(phase=kind,rows=rows,prefix=prefix,context=args.context,
                                                          kv=args.kv,cards=args.cards,model=args.model))
                    captures.check_control(identity, control)
                    if model not in DIRECT:
                        settings = captures.same_settings(identity, settings, getattr(args, "resolved", None))
                archive.append({"id":item["id"],"pin":o["pin"],"capture":identity,"source":(base / o["source"]).read_text(),
                                "orders":(base / o["file"]).read_text()})
            for k in replacements(item):
                archive.append({"id": item["id"], "target": k["target"], "pin": k["pin"],
                                "source": (base / k["source"]).read_text(), "build": k["build"]})
        for repeat in range(args.repeat):
            # A replay runs once per arm and has no sample count.
            samples = None if generate is not None else args.samples or SAMPLES[phase]
            rounds.append((list(reversed(records)) if repeat % 2 else records, objects, samples, control, settings))
    return rounds, archive


def _save(args, folder, rounds):
    if folder.exists():
        raise ValueError(f"{folder} already exists. Choose a new --out to keep the earlier run")
    folder.mkdir(parents=True, exist_ok=False)
    for i, (records, objects, samples, control, settings) in enumerate(rounds, 1):
        dest = folder / f"round-{i:03d}"
        dest.mkdir()
        (dest / "plan").write_text("\n".join(records) + "\n")
        if control:
            # The runner measures against this program in place of the engine's own.
            (dest / "baseline").write_text(control + "\n")
        if settings:
            # The runner refuses these orders on an engine that resolved other settings.
            (dest / "capture").write_text(settings + "\n")
        # Each round names its own sample count. A runner without that feature uses the session's.
        if samples:
            (dest / "samples").write_text(f"{samples}\n")
        for pin, blob in objects.items():
            (dest / pin).write_bytes(blob)
    (folder / "session").write_text(f"rapid2 {len(rounds)} {args.samples or SAMPLES['prefill']} {args.wait} {args.reserve_mib} {args.context} {args.kv} {args.cards}\n")
    fmt_spec = getattr(args, "formats", None)
    if fmt_spec:
        (folder / "formats").write_text(formats.render(fmt_spec))


def replay_reach(model, rows):
    """What to know about a replay longer than any that ran on a card for this model, or None."""
    done = REPLAYED.get(model, 0)
    if rows <= done:
        return None
    text = (f"NOT RUN ON A CARD AT THIS LENGTH. The longest replay of {model} that ran to its end filled {done:,} positions."
            if done else f"NO REPLAY OF {model} HAS RUN ON A CARD.")
    return text + " Take the first session at this length as a test of the tool, and file what fails as an issue."
