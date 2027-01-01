"""Client helpers for open-ended Rapid live card sessions (#1312)."""
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import shlex
import socket
import subprocess
import tempfile

from . import kernels, orders, plans, promote

MIN_RELOAD_WAIT_S = 30
MAX_CONSECUTIVE_FAILURES = 3
YIELD_EXIT_CODES = (75, 143)
MAX_REPLY_BYTES = 256 * 1024


def wire_request(payload):
    """Return a compact wire-safe copy of a live request for the 64 KiB Unix socket."""
    if not isinstance(payload, dict) or not payload.get("kernels"):
        return payload
    out = dict(payload)
    out["kernels"] = [
        {"target": k["target"], "path": k["path"], "pin": k["pin"]}
        for k in payload["kernels"]
    ]
    return out


def send(sock_path, payload, timeout=300.0):
    """Send one compact JSON line to a live Unix socket and read one JSON line reply."""
    data = (json.dumps(wire_request(payload), separators=(",", ":")) + "\n").encode("utf-8")
    if len(data) > 64 * 1024:
        raise ValueError("live request exceeds 64 KiB")
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as conn:
        conn.settimeout(timeout)
        conn.connect(str(sock_path))
        conn.sendall(data)
        conn.shutdown(socket.SHUT_WR)
        chunks = []
        total = 0
        while True:
            part = conn.recv(4096)
            if not part:
                break
            total += len(part)
            if total > MAX_REPLY_BYTES:
                raise ValueError("live reply exceeded 256 KiB")
            chunks.append(part)
            if b"\n" in part:
                break
    raw = b"".join(chunks).decode("utf-8", errors="replace").strip()
    if not raw:
        raise ValueError("live session closed without a reply")
    return json.loads(raw.splitlines()[0])


def parse_priority(raw):
    if raw is None:
        return None
    obj = json.loads(raw) if isinstance(raw, str) else raw
    plans.exact(obj, plans.FEATURES)
    return {k: plans.bounded(k, obj[k], -1024, 1024) for k in obj}


def resolve_live_start(model=None, cards=None, context=None, kv="bf16", reserve_mib="auto", idle=900):
    """Resolve and validate live-session load settings for all Direct models and 1..8 cards."""
    eff_cards = cards if cards is not None else plans.default_cards(model)
    eff_model = model.lower() if isinstance(model, str) and model else plans.default_model(eff_cards)
    if eff_model not in plans.MODELS:
        raise ValueError(f"unknown Rapid model {eff_model!r}. Choose from {', '.join(plans.MODELS)}")
    plans.bounded("cards", eff_cards, 1, 8)
    plans.bounded("idle", idle, 1, 900)
    if kv not in ("bf16", "fp8"):
        raise ValueError("KV format must be bf16 or fp8")
    if eff_model in plans.DIRECT:
        default_ctx, cap, step = plans.DIRECT[eff_model]
        if eff_cards != 1:
            raise ValueError(
                f"{eff_model} runs whole on one card (rapid-family); multi-card live sessions "
                "require a pipeline-parallel NemoChonk model (nano, flash)"
            )
        if kv != "bf16":
            raise ValueError(f"{eff_model} live mode requires BF16 KV (--kv bf16)")
        if str(reserve_mib) not in ("auto", "0"):
            raise ValueError(f"{eff_model} live mode takes no extra HBM reserve (--reserve-mib 0 or auto)")
        eff_reserve = "0"
        eff_context = default_ctx if context is None else context
        if type(eff_context) is not int or eff_context % step or not step <= eff_context <= cap:
            raise ValueError(f"{eff_model} needs --context in multiples of {step} through {cap}")
        return dict(
            model=eff_model,
            cards=1,
            context=eff_context,
            kv="bf16",
            reserve_mib=eff_reserve,
            idle=idle,
            runner="rapid-family",
            family=plans.ADAPTER[eff_model],
        )
    eff_context = 8192 if context is None else context
    plans.bounded("context", eff_context, 1024, 1 << 20)
    if eff_context % 1024:
        raise ValueError("context must be a multiple of 1024")
    if str(reserve_mib) == "auto":
        eff_reserve = "auto"
    else:
        if not re.fullmatch("[0-9]{1,5}", str(reserve_mib)):
            raise ValueError("--reserve-mib must be auto or an integer in 0..98304")
        eff_reserve = str(plans.bounded("reserve-mib", int(reserve_mib), 0, 98304))
    return dict(
        model=eff_model,
        cards=eff_cards,
        context=eff_context,
        kv=kv,
        reserve_mib=eff_reserve,
        idle=idle,
        runner="rapid-stage",
        family="nemochonk",
    )


def build_workload_request(phase, prefix=None, rows=None, tile=None, pipeline=None, chain=None, time=None,
                           samples=None, control_every=5, prompt_path=None, context=1 << 20):
    if phase not in ("prefill", "decode"):
        raise ValueError("phase must be prefill or decode")
    if prefix is None:
        prefix = 1024 if phase == "decode" else 0
    if rows is None:
        rows = 1 if phase == "decode" else 1024
    plans.validate_work(phase, rows, prefix, context)
    if tile is not None:
        if phase == "decode":
            if tile != rows:
                raise ValueError(f"decode workload tile must equal rows ({rows})")
        else:
            plans.bounded("tile", tile, 1, min(rows, 1024))
            if tile % 32 or rows % tile:
                raise ValueError(f"tile must be a multiple of 32 dividing {rows}")
    if phase == "decode" and chain is not None:
        raise ValueError("decode workload takes no chain flag")
    if phase == "decode" and pipeline is not None:
        raise ValueError("decode workload takes no pipeline depth")
    if pipeline is not None:
        eff_tile = tile if tile is not None else min(rows, 1024)
        max_pipe = min(8, rows // eff_tile)
        plans.bounded("pipeline", pipeline, 1, max_pipe)
    if samples is not None:
        plans.bounded("samples", samples, 2, 20)
    plans.bounded("control_every", control_every, 1, 20)
    req = {
        "cmd": "workload",
        "phase": phase,
        "prefix": prefix,
        "rows": rows,
        "control_every": control_every,
    }
    if tile is not None:
        req["tile"] = tile
    if pipeline is not None:
        req["pipeline"] = pipeline
    if chain is not None:
        req["chain"] = bool(chain)
    if time is not None:
        req["time"] = bool(time)
    if samples is not None:
        req["samples"] = samples
    if prompt_path is not None:
        req["prompt_path"] = str(prompt_path)
    return req


def build_control_request(samples=None):
    """Build a live control request with optional bounded sample count override (#1408)."""
    req = {"cmd": "control"}
    if samples is not None:
        req["samples"] = plans.bounded("samples", samples, 2, 20)
    return req


def build_try_request(name, tile=None, pipeline=None, chain=None, time=None, priority=None,
                      order_path=None, order_sha384=None, kernel_specs=None,
                      samples=None, force=False, force_control=False):
    if not isinstance(name, str) or not plans.NAME.fullmatch(name) or name == "control":
        raise ValueError("each try needs a short id matching [a-zA-Z0-9][a-zA-Z0-9._-]{0,79}; 'control' is reserved")
    req = {"cmd": "try", "id": name}
    if tile is not None:
        req["tile"] = plans.bounded("tile", tile, 1, 1024)
    if pipeline is not None:
        req["pipeline"] = plans.bounded("pipeline", pipeline, 1, 8)
    if chain is not None:
        req["chain"] = bool(chain)
    if time is not None:
        req["time"] = bool(time)
    pri = parse_priority(priority)
    if pri:
        req["priority"] = pri
    if order_path is not None or order_sha384 is not None:
        if not (order_path and order_sha384):
            raise ValueError("provide both order_path and order_sha384")
        if pri and any(pri.values()):
            raise ValueError("choose either priority weights or an explicit --order file, not both")
        req["order_path"] = str(order_path)
        req["order_sha384"] = str(order_sha384)
    if kernel_specs:
        if len(kernel_specs) > 16:
            raise ValueError("at most 16 replacement kernels per try")
        req["kernels"] = list(kernel_specs)
    if samples is not None:
        req["samples"] = plans.bounded("samples", samples, 2, 20)
    if force:
        req["force"] = True
    if force_control:
        req["force_control"] = True
    return req


def prepare_order(order_file, check_order=None):
    """Validate a raw .order TSV file (and sibling graphs.tsv when present) and return (order_sha384, absolute_path)."""
    p = Path(order_file).resolve()
    if not p.is_file():
        raise ValueError(f"order file not found: {p}")
    size = p.stat().st_size
    if size == 0 or size > 4 << 20:
        raise ValueError("order file is empty or exceeds 4 MiB")
    blob = p.read_bytes()
    catalog = None
    sibling_graphs = p.parent / "graphs.tsv"
    if sibling_graphs.is_file():
        catalog = orders.graphs(sibling_graphs)
    seen = set()
    with orders.validation(check_order) as check:
        for line in blob.decode("utf-8").splitlines():
            if not line.strip():
                continue
            parts = line.split("\t")
            if len(parts) != 2:
                raise ValueError("malformed order line; expected KEY<tab>INDICES")
            key, seq = parts
            if key in seen:
                raise ValueError(f"duplicate graph key {key}")
            cols = list(map(int, seq.split(",")))
            if catalog is not None:
                if key not in catalog:
                    raise ValueError(f"unknown graph key {key} for sibling graphs.tsv")
                check(catalog[key], cols)
            elif sorted(cols) != list(range(len(cols))):
                raise ValueError("order line must be a permutation of 0..N-1")
            seen.add(key)
    if not seen:
        raise ValueError("order file contains no graph schedules")
    return orders.sha(blob), str(p)


def compile_kernel(tree, rev, target, source, out_dir, compiler=None, defines=()):
    """Compile one edited TPC .c or .s source for live replacement and return its kernel descriptor."""
    if not plans.NAME.fullmatch(target) or not target.endswith(".o"):
        raise ValueError("choose a target ending in .o from tools/rapid kernels")
    src_path = Path(source).resolve()
    content = kernels.read_source(src_path)
    out = Path(out_dir).resolve()
    out.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out) as tmp:
        root = Path(tmp)
        with subprocess.Popen(["git", "-C", str(tree), "archive", rev, "kernels"], stdout=subprocess.PIPE) as archive:
            subprocess.run(["tar", "-xf", "-", "-C", str(root)], stdin=archive.stdout, check=True)
            if archive.wait():
                raise ValueError("could not export kernel sources")
        _, cmd = kernels.place(root, target, src_path.suffix, content)
        tmp_obj = root / target
        pin = kernels.compile_one(compiler, root, kernels.with_defines(cmd, defines), tmp_obj)
        # Sources that differ only in comments share a pin but not an object, which holds its source.
        blob = tmp_obj.read_bytes()
        dest_obj = out / f"{pin}-{hashlib.sha256(blob).hexdigest()}.o"
        if not dest_obj.exists():
            fd, tmp_name = tempfile.mkstemp(prefix=f".{pin}.", suffix=".tmp", dir=str(out))
            try:
                with os.fdopen(fd, "wb") as tmp_file:
                    tmp_file.write(blob)
                os.replace(tmp_name, dest_obj)
            except BaseException:
                Path(tmp_name).unlink(missing_ok=True)
                raise
        obj_blob = dest_obj.read_bytes()
        text_bytes = len(plans.machine_text(obj_blob))
    entry = {
        "target": target,
        "path": str(dest_obj),
        "pin": pin,
        "source": str(src_path),
        "source_sha256": hashlib.sha256(content).hexdigest(),
        "object_sha256": hashlib.sha256(obj_blob).hexdigest(),
        "text_bytes": text_bytes,
    }
    if defines:
        entry["defines"] = list(defines)
    return entry


def parse_kernel_arg(spec):
    """Accept TARGET:PATH or TARGET=PATH for C, assembly and object files."""
    parts = re.split("[:=]", spec, maxsplit=1)
    if len(parts) != 2:
        raise ValueError(f"expected TARGET:PATH or TARGET=PATH for --kernel, got {spec!r}")
    target, path = parts
    if not plans.NAME.fullmatch(target) or not target.endswith(".o"):
        raise ValueError(f"invalid kernel target {target!r}")
    p = Path(path).resolve()
    if not p.is_file():
        raise ValueError(f"kernel file not found: {p}")
    return target, p


def precompiled_kernel(target, obj_path):
    """Verify a precompiled .o ELF and return its live kernel descriptor."""
    resolved = Path(obj_path).resolve()
    blob = resolved.read_bytes()
    text = plans.machine_text(blob)
    pin = hashlib.sha384(text).hexdigest()
    return {
        "target": target,
        "path": str(resolved),
        "pin": pin,
        "object_sha256": hashlib.sha256(blob).hexdigest(),
        "text_bytes": len(text),
    }


def kernel_provenance(kernel_specs):
    """Build structured ledger provenance entries for replacement kernels (#1406)."""
    items = []
    for k in kernel_specs:
        obj_path = str(k.get("object") or k.get("path") or "")
        obj_sha256 = k.get("object_sha256")
        text_bytes = k.get("text_bytes")
        pin = k.get("text_sha384") or k.get("pin")
        if obj_path and (obj_sha256 is None or text_bytes is None or pin is None):
            p = Path(obj_path)
            if p.is_file():
                blob = p.read_bytes()
                if obj_sha256 is None:
                    obj_sha256 = hashlib.sha256(blob).hexdigest()
                if text_bytes is None or pin is None:
                    text = plans.machine_text(blob)
                    if text_bytes is None:
                        text_bytes = len(text)
                    if pin is None:
                        pin = hashlib.sha384(text).hexdigest()
        rec = {
            "target": str(k["target"]),
            "object": obj_path,
            "object_sha256": obj_sha256,
            "text_sha384": pin,
            "text_bytes": text_bytes,
        }
        if k.get("source"):
            rec["source"] = str(k["source"])
        if k.get("source_sha256"):
            rec["source_sha256"] = str(k["source_sha256"])
        if k.get("defines"):
            rec["defines"] = list(k["defines"])
        items.append(rec)
    return items


def enrich_ledger_entry(reply, request):
    """Attach local kernel/order provenance from a live try request to its reply record (#1406)."""
    if not isinstance(reply, dict) or not isinstance(request, dict):
        return reply
    if request.get("cmd") != "try":
        return reply
    out = dict(reply)
    if request.get("kernels"):
        out["kernels"] = kernel_provenance(request["kernels"])
    if request.get("order_path") and request.get("order_sha384"):
        out["order"] = {
            "path": str(request["order_path"]),
            "sha384": str(request["order_sha384"]),
        }
    return out


def append_ledger(ledger_path, record):
    """Append one compact JSON record to a live ledger under an exclusive file lock."""
    ledger = Path(ledger_path)
    ledger.parent.mkdir(parents=True, exist_ok=True)
    lock_path = ledger.with_suffix(ledger.suffix + ".lock")
    line = json.dumps(record, separators=(",", ":")) + "\n"
    with lock_path.open("a") as lock_file:
        fcntl.flock(lock_file, fcntl.LOCK_EX)
        with ledger.open("a", encoding="utf-8") as f:
            f.write(line)
            f.flush()


_ASM_LABEL_RE = re.compile(r"^\s*([.\w$]+):\s*(?://.*)?$")
_ASM_LOOP_RE = re.compile(r"\bloop\b[^;\n]*,\s*([.\w$]+)")
_ASM_JMPR_RE = re.compile(r"\bjmpr\s+([.\w$]+)")
_ASM_VLM_OP_RE = re.compile(r"\b(ld_l_v|st_l_v)\b(.*)$")
_ASM_KV_MOD_RE = re.compile(r"\b[A-Za-z_]\w*=\S+")
_ASM_IMM_TOKEN_RE = re.compile(r"^(?:0x([0-9a-fA-F]+)|(\d+))$")
_ASM_SCALAR_REG_RE = re.compile(r"^%?S\d+$")


def _parse_vlm_slot(slot):
    """Classify one ld_l_v/st_l_v VLIW slot: immediate byte offset vs register-addressed (#1447)."""
    m = _ASM_VLM_OP_RE.search(slot)
    if not m:
        return None
    op = m.group(1)
    # Strip key=value instruction modifiers such as auto_inc=1 or mmio=1 before reading operands.
    rest = _ASM_KV_MOD_RE.sub("", m.group(2))
    imm = None
    reg = False
    for part in rest.split(","):
        for tok in part.strip().split():
            tok = tok.strip("()")
            if not tok or tok.startswith(("SP", "%SP", "V", "%V", "VP", "%VP", "A", "%A")):
                continue
            im = _ASM_IMM_TOKEN_RE.match(tok)
            if im:
                imm = int(im.group(1), 16) if im.group(1) else int(im.group(2))
            elif _ASM_SCALAR_REG_RE.match(tok):
                reg = True
    return op, imm, reg


def analyze_assembly(asm_text, diagnostics=""):
    """Audit tpc-clang -S assembly for VLM traffic, NOPs, set_indx, loop depth, and Small-VLM errors."""
    lines = asm_text.splitlines()
    code_lines = []
    open_loops = []
    max_loop_depth = 0
    loop_latch_jump = False
    st_l_v = 0
    ld_l_v = 0
    vlm_imm_ops = 0
    vlm_reg_ops = 0
    max_vlm_imm_offset = None
    for raw in lines:
        line = raw.split("//", 1)[0].strip()
        if not line:
            continue
        lm = _ASM_LABEL_RE.match(line)
        if lm:
            lbl = lm.group(1)
            while open_loops and open_loops[-1] == lbl:
                open_loops.pop()
            if lbl in open_loops:
                idx = len(open_loops) - 1 - open_loops[::-1].index(lbl)
                open_loops = open_loops[:idx]
            continue
        if line.startswith("."):
            continue
        code_lines.append(line)
        for m in _ASM_LOOP_RE.finditer(line):
            open_loops.append(m.group(1))
            if len(open_loops) > max_loop_depth:
                max_loop_depth = len(open_loops)
        if len(open_loops) >= 2:
            for m in _ASM_JMPR_RE.finditer(line):
                if m.group(1) in open_loops:
                    loop_latch_jump = True
        for slot in line.split(";"):
            parsed = _parse_vlm_slot(slot.strip())
            if parsed is None:
                continue
            op, imm, reg = parsed
            if op == "st_l_v":
                st_l_v += 1
            else:
                ld_l_v += 1
            if imm is not None:
                vlm_imm_ops += 1
                if max_vlm_imm_offset is None or imm > max_vlm_imm_offset:
                    max_vlm_imm_offset = imm
            elif reg:
                vlm_reg_ops += 1
    body = "\n".join(code_lines)
    set_indx = len(re.findall(r"\bset_indx\b", body))
    nops = len(re.findall(r"\bnop\b", body, re.IGNORECASE))
    lut_ops = len(re.findall(r"\b(?:lookup|calc_fp_special)\b", body))
    small_vlm_error = bool(re.search(
        r"Detect Small VLM size usage|only 16384 is available|exceeds.*vlm|small[\s_-]*vlm",
        diagnostics,
        re.IGNORECASE,
    ))
    lut_cache_warning = bool(re.search(r"LUT cache|TPCLutCacheCounter", diagnostics, re.IGNORECASE))
    return dict(
        asm_lines=len(lines),
        bundle_lines=len(code_lines),
        st_l_v=st_l_v,
        ld_l_v=ld_l_v,
        vlm_ops=st_l_v + ld_l_v,
        vlm_imm_ops=vlm_imm_ops,
        vlm_reg_ops=vlm_reg_ops,
        set_indx=set_indx,
        nops=nops,
        lut_ops=lut_ops,
        max_loop_depth=max_loop_depth,
        loop_latch_jump=loop_latch_jump,
        max_vlm_imm_offset=max_vlm_imm_offset,
        small_vlm_error=small_vlm_error,
        lut_cache_warning=lut_cache_warning,
    )


def resolve_asm_save_paths(targets, save_asm):
    """Resolve distinct --save-asm output paths for one or more checked targets without overwriting (#1446)."""
    if not save_asm:
        return [None] * len(targets)
    dest = Path(save_asm)
    single_file = (
        not dest.is_dir()
        and not str(save_asm).endswith(os.sep)
        and dest.suffix == ".s"
    )
    if len(targets) > 1 and (single_file or dest.is_file()):
        raise ValueError(
            f"--save-asm {save_asm!r} points to a single file, but {len(targets)} kernels were requested; "
            "pass a directory path so each kernel assembly is saved separately"
        )
    if len(targets) == 1 and single_file:
        return [dest]
    if dest.is_file():
        raise ValueError(f"--save-asm directory path is an existing file: {dest}")
    totals = {}
    for t in targets:
        totals[t] = totals.get(t, 0) + 1
    seen = {}
    out = []
    for t in targets:
        stem = t.removesuffix(".o")
        if totals[t] > 1:
            idx = seen.get(t, 0) + 1
            seen[t] = idx
            out.append(dest / f"{stem}-{idx}.s")
        else:
            out.append(dest / f"{stem}.s")
    return out


def _run_tpc_step(compiler, root, cmd, output):
    args = ([str(compiler), str(root / "kernels/tpc"), str(output), *cmd]
            if compiler else [*cmd, "-o", str(output)])
    proc = subprocess.run(
        args,
        cwd=None if compiler else root / "kernels/tpc",
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        errors="replace",
    )
    return proc.returncode, proc.stdout or ""


def check_kernel(tree, rev, target, source, compiler=None, defines=(), save_asm=None):
    """Compile a candidate .c or .s TPC kernel off card with the engine's own flags and audit it (#1405)."""
    if not plans.NAME.fullmatch(target) or not target.endswith(".o"):
        raise ValueError("choose a target ending in .o from tools/rapid kernels")
    src_path = Path(source).resolve()
    content = kernels.read_source(src_path)
    source_sha256 = hashlib.sha256(content).hexdigest()
    warnings, errors = [], []
    saved_asm_path = None
    with tempfile.TemporaryDirectory(prefix="rapid-live-check-") as tmp:
        root = Path(tmp)
        with subprocess.Popen(["git", "-C", str(tree), "archive", rev, "kernels"], stdout=subprocess.PIPE) as archive:
            subprocess.run(["tar", "-xf", "-", "-C", str(root)], stdin=archive.stdout, check=True)
            if archive.wait():
                raise ValueError("could not export kernel sources")
        _, cmd = kernels.place(root, target, src_path.suffix, content)
        full_cmd = kernels.with_defines(cmd, defines)
        assembly = src_path.suffix == ".s"
        rc_s, diag_s, asm_text = 0, "", ""
        if assembly:
            # The source is the assembly. Audit it as written and assemble it once.
            asm_text = content.decode("utf-8", errors="replace")
            if save_asm:
                warnings.append("--save-asm wrote nothing for this kernel, its source is the assembly")
            if re.search(r"^\s*\.(?:macro|rept|irpc?)\b", asm_text, re.MULTILINE):
                warnings.append("the counts and the loop depth are those of the source before macros and repeats expand")
        else:
            asm_cmd = ["-S" if a == "-c" else a for a in full_cmd]
            asm_out = root / (target + ".s")
            rc_s, diag_s = _run_tpc_step(compiler, root, asm_cmd, asm_out)
            asm_text = asm_out.read_text(errors="replace") if asm_out.is_file() else ""
        if save_asm and asm_text and not assembly:
            dest = resolve_asm_save_paths([target], save_asm)[0]
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_text(asm_text, encoding="utf-8")
            saved_asm_path = str(dest)
        stats = analyze_assembly(asm_text, diag_s)
        text_bytes = None
        pin = None
        obj_sha256 = None
        diag_c = ""
        if rc_s != 0 or not (assembly or asm_out.is_file()):
            errors.append(f"tpc-clang -S failed (exit {rc_s})")
        else:
            obj_out = root / target
            rc_c, diag_c = _run_tpc_step(compiler, root, full_cmd, obj_out)
            if diag_c:
                stats = analyze_assembly(asm_text, diag_s + "\n" + diag_c)
            if rc_c != 0 or not obj_out.is_file():
                errors.append(f"tpc-clang {'-cc1as' if assembly else '-c'} failed (exit {rc_c})")
            else:
                blob = obj_out.read_bytes()
                obj_sha256 = hashlib.sha256(blob).hexdigest()
                gap = kernels.source_gap(blob, content) if assembly else None
                if gap:
                    warnings.append(kernels.promotion_warning(gap, cmd[-1]))
                try:
                    text_bytes = len(plans.elf_text_section(blob))
                except ValueError:
                    text_bytes = None
                try:
                    pin = hashlib.sha384(plans.machine_text(blob)).hexdigest()
                except ValueError as exc:
                    errors.append(str(exc))
    combined_diag = "\n".join(x for x in (diag_s.strip(), diag_c.strip()) if x)
    if stats["small_vlm_error"]:
        errors.append(
            "Small VLM (16 KiB) limit triggered: any SFU LUT intrinsic (e.g. v_rsqrt_f32 / v_reciprocal_f32) "
            "caps VLM at 16,384 B (not 80 KiB); keep __local__ buffers + spills <= 16 KiB or use a table-free approximation"
        )
    if assembly and stats["lut_ops"] and stats["vlm_ops"]:
        warnings.append("this source uses SFU lookup tables and vector local memory. The assembler does not check the "
                        "16,384 B limit that then holds, count the bytes yourself")
    if stats["max_loop_depth"] >= 4:
        warnings.append(
            f"hardware loop nesting depth is {stats['max_loop_depth']} (>= 4): Gaudi 2 4-deep loop nests "
            "(especially with conditional jmpr to loop latch) can trigger silicon TPC0_ECC_DERR (#1321); flatten to <= 3 (prefer <= 2)"
        )
    elif stats["loop_latch_jump"]:
        warnings.append("conditional jmpr targets an enclosing hardware loop latch; audit control flow carefully (#1321)")
    if stats["lut_cache_warning"]:
        warnings.append("compiler reported SFU LUT cache contention; batch LUT uses rather than alternating tables")
    text_limit = 65536
    text_headroom = (text_limit - text_bytes) if text_bytes is not None else None
    text_over = max(0, text_bytes - text_limit) if text_bytes is not None else None
    return {
        "ok": not errors,
        "target": target,
        "source": str(src_path),
        "source_sha256": source_sha256,
        "recipe": shlex.join(full_cmd),
        "saved_asm": saved_asm_path,
        "text_bytes": text_bytes,
        "text_limit": text_limit,
        "text_headroom_bytes": text_headroom,
        "text_over_bytes": text_over,
        "pin": pin,
        "object_sha256": obj_sha256,
        **stats,
        "warnings": warnings,
        "errors": errors,
        "diagnostics_tail": combined_diag.splitlines()[-15:] if combined_diag else [],
    }


def format_check_report(report):
    """Render one kernel check_kernel() result concisely for terminal inspection."""
    status = "OK" if report["ok"] else "FAIL"
    tb = report.get("text_bytes")
    if tb is None:
        size_s = ".text=n/a"
    elif tb < report["text_limit"]:
        size_s = f".text={tb:,} B ({report['text_limit'] - tb:,} B headroom)"
    elif tb == report["text_limit"]:
        size_s = f".text={tb:,} B (AT 64 KiB cap; trim >= 32 B)"
    else:
        size_s = f".text={tb:,} B (+{tb - report['text_limit']:,} B OVER 64 KiB)"
    vlm_imm = f" vlm_imm_off={report['max_vlm_imm_offset']}" if report.get("max_vlm_imm_offset") is not None else ""
    vlm_kind = f" (imm={report['vlm_imm_ops']} reg={report['vlm_reg_ops']})" if report.get("vlm_ops", 0) else ""
    lines = [
        f"[{status}] {report['target']} ({Path(report['source']).name})  {size_s}  "
        f"st_l_v={report['st_l_v']} ld_l_v={report['ld_l_v']}{vlm_kind} set_indx={report['set_indx']} "
        f"nop={report['nops']} lines={report['asm_lines']} loop_depth={report['max_loop_depth']}{vlm_imm}"
    ]
    if report.get("saved_asm"):
        lines.append(f"  ASM:  {report['saved_asm']}")
    for w in report.get("warnings", ()):
        lines.append(f"  WARN: {w}")
    for e in report.get("errors", ()):
        lines.append(f"  ERR:  {e}")
    if not report["ok"] and report.get("diagnostics_tail"):
        lines.append("  Compiler diagnostics (tail):")
        for dl in report["diagnostics_tail"][-8:]:
            lines.append(f"    {dl}")
    return "\n".join(lines)


class ReloadPolicy:
    """Enforce queue-safe reload discipline after clean yields on an open-ended card grant."""

    def __init__(self, min_wait_s=MIN_RELOAD_WAIT_S, max_failures=MAX_CONSECUTIVE_FAILURES):
        self.min_wait_s = max(int(min_wait_s), MIN_RELOAD_WAIT_S)
        self.max_failures = max(int(max_failures), 1)
        self.consecutive_failures = 0
        self.reloads = 0
        self.total_load_s = 0.0
        self.total_prefix_fill_s = 0.0
        self.total_tries = 0
        self.total_wall_s = 0.0

    def record_session(self, exit_code, health_passed, load_s=0.0, prefix_fill_s=0.0, tries=0, wall_s=0.0):
        """Record one finished card grant and return (should_reload, wait_s, reason)."""
        self.total_load_s += max(0.0, float(load_s))
        self.total_prefix_fill_s += max(0.0, float(prefix_fill_s))
        self.total_tries += max(0, int(tries))
        self.total_wall_s += max(0.0, float(wall_s))
        if not health_passed:
            self.consecutive_failures += 1
            return False, 0, "health check did not pass; stopping immediately (alert queue owner)"
        if exit_code == 0:
            self.consecutive_failures = 0
            return False, 0, "session ended cleanly"
        if exit_code in YIELD_EXIT_CODES:
            self.consecutive_failures = 0
            self.reloads += 1
            return True, self.min_wait_s, f"clean yield (exit {exit_code}); reloading after {self.min_wait_s}s"
        self.consecutive_failures += 1
        if self.consecutive_failures >= self.max_failures:
            return False, 0, f"stopped after {self.consecutive_failures} consecutive failed starts"
        return True, self.min_wait_s, f"start failed (exit {exit_code}); retry {self.consecutive_failures}/{self.max_failures} after {self.min_wait_s}s"

    def effective_tries_per_hour(self):
        if self.total_tries == 0 or self.total_wall_s <= 0.0:
            return 0.0
        return round(self.total_tries * 3600.0 / self.total_wall_s, 2)


def update_top20(ledger_path, top20_path, session_label="", limit=20):
    """Rebuild the human-readable current Top-20 Markdown table atomically from a live ledger."""
    ledger = Path(ledger_path)
    out = Path(top20_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    lock_path = out.with_suffix(out.suffix + ".lock")
    with lock_path.open("a") as lock_file:
        fcntl.flock(lock_file, fcntl.LOCK_EX)
        return _write_top20_locked(ledger, out, session_label=session_label, limit=limit)


def _write_top20_locked(ledger, out, session_label="", limit=20):
    by_sig = {}
    wl_ctrl_ms = {}
    wl_max_drift = {}
    counts = dict(tries=0, exact=0, duplicates=0, wrong=0, refused=0, controls=0)
    last_rate = 0.0
    last_slots = None
    last_workload = ""
    cur_wl_key = None
    if ledger.is_file():
        for raw in ledger.read_text(errors="replace").splitlines():
            raw = raw.strip()
            if not raw:
                continue
            try:
                rec = json.loads(raw)
            except ValueError:
                continue
            cmd = rec.get("cmd")
            if rec.get("code_slots_left") is not None:
                last_slots = rec["code_slots_left"]
            if rec.get("effective_tries_per_hour") is not None:
                last_rate = float(rec["effective_tries_per_hour"])
            status = str(rec.get("status") or "")
            if cmd == "workload" and rec.get("ok"):
                wl = rec.get("workload") or {}
                if wl:
                    cur_wl_key = (wl.get("phase", ""), wl.get("prefix", 0), wl.get("rows", 0))
                    last_workload = f"{wl.get('phase','')} prefix={wl.get('prefix',0)} rows={wl.get('rows',0)}"
                    cms = rec.get("control_ms") or wl.get("control_ms")
                    if cms and float(cms) > 0:
                        wl_ctrl_ms.setdefault(cur_wl_key, []).append(float(cms))
            elif cmd == "control" and rec.get("ok"):
                counts["controls"] += 1
                if cur_wl_key is not None:
                    cms = rec.get("control_ms")
                    if cms and float(cms) > 0:
                        wl_ctrl_ms.setdefault(cur_wl_key, []).append(float(cms))
                    dp = abs(float(rec.get("drift_pct") or 0.0))
                    wl_max_drift[cur_wl_key] = max(wl_max_drift.get(cur_wl_key, 0.0), dp)
            elif cmd == "try" or (cmd is None and not rec.get("ok") and status == "code-budget-full"):
                if not rec.get("ok") and status == "yielding":
                    continue
                counts["tries"] += 1
                phase = rec.get("phase") or ""
                prefix = rec.get("prefix", 0)
                rows = rec.get("rows", 0)
                wkey = (phase, prefix, rows)
                if rec.get("control_ms") and float(rec["control_ms"]) > 0:
                    if rec.get("control_checked") or wkey not in wl_ctrl_ms:
                        wl_ctrl_ms.setdefault(wkey, []).append(float(rec["control_ms"]))
                dp = abs(float(rec.get("drift_pct") or 0.0))
                wl_max_drift[wkey] = max(wl_max_drift.get(wkey, 0.0), dp)
                if not rec.get("ok"):
                    counts["refused"] += 1
                elif status == "ok" and rec.get("exact"):
                    counts["exact"] += 1
                    sig = str(rec.get("signature") or rec.get("id") or counts["tries"])
                    key = (phase, prefix, rows, sig)
                    prev = by_sig.get(key)
                    if prev is None or float(rec.get("delta_pct", -1e9)) > float(prev.get("delta_pct", -1e9)):
                        by_sig[key] = rec
                elif status.startswith("duplicate-"):
                    counts["duplicates"] += 1
                else:
                    counts["wrong"] += 1
    wl_drift_span = {}
    for wkey, vals in wl_ctrl_ms.items():
        span = ((max(vals) - min(vals)) / min(vals) * 100.0) if len(vals) >= 2 and min(vals) > 0 else 0.0
        wl_drift_span[wkey] = max(span, wl_max_drift.get(wkey, 0.0))
    ranked = sorted(
        by_sig.values(),
        key=lambda r: (float(r.get("delta_pct", -1e9)), float(r.get("compute_delta_pct", -1e9))),
        reverse=True,
    )[:limit]
    lines = [
        f"# Rapid Live — Current Best {limit}" + (f" ({session_label})" if session_label else ""),
        "",
        (
            f"- **Distinct exact programs:** {len(by_sig)} | **Total tries:** {counts['tries']} "
            f"(exact={counts['exact']}, duplicates={counts['duplicates']}, wrong={counts['wrong']}, refused={counts['refused']})"
        ),
        (
            f"- **Active workload:** {last_workload or 'none'} | **Effective rate:** {last_rate:.1f} tries/hr | "
            f"**Code slots left:** {last_slots if last_slots is not None else 'n/a'}"
        ),
        "",
        "| Rank | Workload | ID | Program Hash | What Changed | Time (ms) | Control (ms) | Gain (%) | Compute Gain (%) | Drift (%) | Signal |",
        "|---:|---|---|---|---|---:|---:|---:|---:|---:|---|",
    ]
    above_drift = []
    for rank, r in enumerate(ranked, 1):
        wkey = (r.get("phase") or "", r.get("prefix", 0), r.get("rows", 0))
        wl = f"{wkey[0]} p={wkey[1]} r={wkey[2]}".strip()
        sig = str(r.get("signature") or "")[:12]
        chg = str(r.get("change") or r.get("id") or "").replace("|", "/")
        delta = float(r.get("delta_pct", 0.0))
        row_drift = abs(float(r.get("drift_pct", 0.0)))
        eff_drift = max(row_drift, wl_drift_span.get(wkey, 0.0))
        n_ctrl = len(wl_ctrl_ms.get(wkey, ()))
        if delta <= 0.0:
            signal = "tie" if abs(delta) < 0.005 else "slower"
        elif r.get("unstable") or (eff_drift > 0.0 and delta <= eff_drift):
            signal = f"<= drift ({eff_drift:.1f}%)"
        elif n_ctrl < 2:
            signal = "needs repeat (1 ctrl)"
        else:
            signal = "above drift — confirm & promote"
            above_drift.append(r)
        lines.append(
            f"| {rank} | {wl} | `{r.get('id','')}` | `{sig}` | {chg} | "
            f"{float(r.get('med_ms',0)):.3f} | {float(r.get('control_ms',0)):.3f} | "
            f"{delta:+.2f}% | {float(r.get('compute_delta_pct',0)):+.2f}% | "
            f"{row_drift:.2f}% | {signal} |"
        )
    if not ranked:
        lines.append("| — | — | — | — | No exact candidates measured yet | — | — | — | — | — | — |")
    if above_drift:
        lines.append("")
        lines.append(promote.promotion_steps_markdown(above_drift, session_id=session_label))
    body = "\n".join(lines) + "\n"
    fd, tmp_name = tempfile.mkstemp(prefix=f".{out.name}.", suffix=".tmp", dir=str(out.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as tmp_file:
            tmp_file.write(body)
        os.replace(tmp_name, out)
    except BaseException:
        Path(tmp_name).unlink(missing_ok=True)
        raise
    return out


def above_drift_leaders(ledger_path):
    """Return exact above-drift leaders from a live JSONL ledger, ranked fastest first (#1407)."""
    ledger = Path(ledger_path)
    by_sig = {}
    wl_ctrl_ms = {}
    wl_max_drift = {}
    cur_wl_key = None
    for rec in promote.read_ledger(ledger):
        cmd = rec.get("cmd")
        status = str(rec.get("status") or "")
        if cmd == "workload" and rec.get("ok"):
            wl = rec.get("workload") or {}
            if wl:
                cur_wl_key = (wl.get("phase", ""), wl.get("prefix", 0), wl.get("rows", 0))
                cms = rec.get("control_ms") or wl.get("control_ms")
                if cms and float(cms) > 0:
                    wl_ctrl_ms.setdefault(cur_wl_key, []).append(float(cms))
        elif cmd == "control" and rec.get("ok") and cur_wl_key is not None:
            cms = rec.get("control_ms")
            if cms and float(cms) > 0:
                wl_ctrl_ms.setdefault(cur_wl_key, []).append(float(cms))
            dp = abs(float(rec.get("drift_pct") or 0.0))
            wl_max_drift[cur_wl_key] = max(wl_max_drift.get(cur_wl_key, 0.0), dp)
        elif cmd == "try":
            wkey = (rec.get("phase") or "", rec.get("prefix", 0), rec.get("rows", 0))
            if rec.get("control_ms") and float(rec["control_ms"]) > 0:
                if rec.get("control_checked") or wkey not in wl_ctrl_ms:
                    wl_ctrl_ms.setdefault(wkey, []).append(float(rec["control_ms"]))
            dp = abs(float(rec.get("drift_pct") or 0.0))
            wl_max_drift[wkey] = max(wl_max_drift.get(wkey, 0.0), dp)
            if rec.get("ok") and status == "ok" and rec.get("exact"):
                sig = str(rec.get("signature") or rec.get("id") or "")
                key = (*wkey, sig)
                prev = by_sig.get(key)
                if prev is None or float(rec.get("delta_pct", -1e9)) > float(prev.get("delta_pct", -1e9)):
                    by_sig[key] = rec
    wl_drift_span = {}
    for wkey, vals in wl_ctrl_ms.items():
        span = ((max(vals) - min(vals)) / min(vals) * 100.0) if len(vals) >= 2 and min(vals) > 0 else 0.0
        wl_drift_span[wkey] = max(span, wl_max_drift.get(wkey, 0.0))
    leaders = []
    for r in sorted(
        by_sig.values(),
        key=lambda x: (float(x.get("delta_pct", -1e9)), float(x.get("compute_delta_pct", -1e9))),
        reverse=True,
    ):
        wkey = (r.get("phase") or "", r.get("prefix", 0), r.get("rows", 0))
        delta = float(r.get("delta_pct", 0.0))
        eff_drift = max(abs(float(r.get("drift_pct", 0.0))), wl_drift_span.get(wkey, 0.0))
        if delta > 0.0 and not r.get("unstable") and (eff_drift == 0.0 or delta > eff_drift) and len(wl_ctrl_ms.get(wkey, ())) >= 2:
            leaders.append(r)
    return leaders


def stop_promotion_summary(ledger_path, session_id=""):
    """Build concise stop-time promotion guidance (leaders + guide text) for exact above-drift winners."""
    leaders = above_drift_leaders(ledger_path)
    if not leaders:
        return [], ""
    compact = [
        {
            "id": r.get("id"),
            "seq": r.get("seq"),
            "phase": r.get("phase"),
            "prefix": r.get("prefix"),
            "rows": r.get("rows"),
            "delta_pct": r.get("delta_pct"),
            "compute_delta_pct": r.get("compute_delta_pct"),
            "change": r.get("change"),
        }
        for r in leaders[:5]
    ]
    return compact, promote.promotion_steps_markdown(leaders, session_id=session_id)
