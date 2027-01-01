"""Promote and export verified Rapid live kernel winners to a Gaudium worktree (#1407)."""
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile

from . import kernels, plans, sequences

SESSION_RE = re.compile(r"^rapid-[0-9]{12}-[0-9a-f]{6}$")
HEX64_RE = re.compile(r"^[0-9a-f]{64}$")
HEX96_RE = re.compile(r"^[0-9a-f]{96}$")
OBJ_LITERAL_RE = re.compile(r'"([a-zA-Z0-9_.-]+_gaudi2\.o)"')
PIN_LITERAL_RE = re.compile(r'"([0-9a-f]{96})"')
CONST_STR_RE = re.compile(
    r'(?:pub(?:\([^)]*\))?\s+)?const\s+([A-Z][A-Z0-9_]*)\s*:\s*&str\s*=\s*"([a-zA-Z0-9_.-]+_gaudi2\.o)"\s*;'
)
CONST_PIN_DECL_RE = re.compile(
    r'(?:pub(?:\([^)]*\))?\s+)?const\s+([A-Z][A-Z0-9_]*)\s*:\s*(?:&str|\[u8;\s*48\])\s*=\s*([^;]+);',
    re.DOTALL,
)
CONST_SPEC_DECL_RE = re.compile(
    r'(?:pub(?:\([^)]*\))?\s+)?const\s+([A-Z][A-Z0-9_]*)\s*:\s*KernelSpec[^=]*=\s*KernelSpec\s*\{'
)
CONST_ARRAY_OBJ_RE = re.compile(
    r'(?:pub(?:\([^)]*\))?\s+)?const\s+([A-Z][A-Z0-9_]*)\s*:\s*\[&str;\s*\d+\]\s*=\s*\[([^\]]+)\]\s*;',
    re.DOTALL,
)
CONST_ARRAY_PIN_RE = re.compile(
    r'(?:pub(?:\([^)]*\))?\s+)?const\s+([A-Z][A-Z0-9_]*)\s*:\s*\[\[u8;\s*48\];\s*\d+\]\s*=\s*\[([^\]]+)\]\s*;',
    re.DOTALL,
)
ENUM_OBJ_RE = re.compile(r'Self::([A-Za-z0-9_]+)\s*=>\s*"([a-zA-Z0-9_.-]+_gaudi2\.o)"')
ENUM_PIN_RE = re.compile(r'Self::([A-Za-z0-9_]+)\s*=>\s*[^,\n}]*"([0-9a-f]{96})"')
ARR_INDEX_RE = re.compile(r'^([A-Z][A-Z0-9_]*)\s*\[\s*(\d+)\s*\]$')
LET_READ_OBJ_RE = re.compile(r'let\s+([a-z_][a-z0-9_]*)\s*=\s*[^;]*?"([a-zA-Z0-9_.-]+_gaudi2\.o)"[^;]*;')
AUTH_ELF_VAR_RE = re.compile(r'\.authenticate\s*\(\s*Elf::elf\s*\(\s*&([a-z_][a-z0-9_]*)\s*,')

RAW_NAME_RE = re.compile(r'(?<![\w"])r#(?=[A-Za-z_])')
# Character and string literals, to look at code without what it says in quotes.
QUOTED_RE = re.compile(r"""'(?:\\.|[^\\'])'|"(?:\\.|[^"\\])*\"""", re.DOTALL)
PIN_ARRAY_TYPE_RE = re.compile(r"\[\s*\[\s*u8\s*;\s*48\s*\]\s*;\s*(\d+)\s*\]")

MODEL_FAMILIES = {
    "gemma4",
    "inkling2",
    "muse_glimmer",
    "nemochonk",
    "qwen3",
    "qwen4",
    "qwen_image",
}


def find_ledger(target):
    """Resolve a live session directory or JSONL ledger file path to its ledger Path."""
    p = Path(target)
    if p.is_file():
        return p.resolve()
    if p.is_dir():
        for rel in ("client-ledger.jsonl", "out/ledger.jsonl", "ledger.jsonl"):
            cand = p / rel
            if cand.is_file():
                return cand.resolve()
        raise ValueError(f"no live ledger found under {p} (expected client-ledger.jsonl or out/ledger.jsonl)")
    raise ValueError(f"live ledger or session directory not found: {target}")


def read_ledger(ledger_path):
    """Read all valid JSON objects from a live JSONL ledger."""
    p = Path(ledger_path)
    if not p.is_file():
        return []
    rows = []
    for raw in p.read_text(encoding="utf-8", errors="replace").splitlines():
        raw = raw.strip()
        if not raw:
            continue
        try:
            obj = json.loads(raw)
        except ValueError:
            continue
        if isinstance(obj, dict):
            rows.append(obj)
    return rows


def lookup_try(ledger_path, selector):
    """Find a live try record by integer seq (e.g. '12' or '#12') or candidate id string."""
    rows = read_ledger(ledger_path)
    sel = str(selector).strip()
    if not sel:
        raise ValueError("provide a try sequence number or candidate id")
    want_seq = None
    if sel.startswith("#") and sel[1:].isdigit():
        want_seq = int(sel[1:])
    elif sel.isdigit():
        want_seq = int(sel)
    matched_seq = None
    matched_id = None
    for rec in rows:
        is_try = rec.get("cmd") == "try" or (rec.get("cmd") is None and rec.get("id") and rec.get("seq") is not None)
        if not is_try:
            continue
        if want_seq is not None and rec.get("seq") == want_seq:
            matched_seq = rec
        if str(rec.get("id") or "") == sel:
            matched_id = rec
    if matched_seq is not None:
        return matched_seq
    if matched_id is not None:
        return matched_id
    raise ValueError(f"no try matching {selector!r} found in {ledger_path}")


def verified_kernels(entry, *, force=False, require_sources=False):
    """Verify try exactness and every kernel's required object SHA-256, .text SHA-384 pin, .text size, and source SHA-256."""
    ok = bool(entry.get("ok"))
    exact = bool(entry.get("exact"))
    status = str(entry.get("status") or "")
    if not force and not (ok and exact and status == "ok"):
        raise ValueError(
            f"try {entry.get('id')!r} (seq={entry.get('seq')}) is not a verified exact ok result "
            f"(ok={ok}, exact={exact}, status={status!r}); pass --force only for debugging"
        )
    raw_kernels = entry.get("kernels")
    if not raw_kernels:
        raise ValueError(
            f"try {entry.get('id')!r} (seq={entry.get('seq')}) has no recorded kernel provenance "
            "('kernels' array missing from ledger entry)"
        )
    checked = []
    seen_targets = set()
    for item in raw_kernels:
        target = str(item.get("target") or "")
        if not target or not plans.NAME.fullmatch(target) or not target.endswith(".o"):
            raise ValueError(f"invalid kernel target in ledger: {target!r}")
        if target in seen_targets:
            raise ValueError(f"duplicate kernel target in ledger: {target}")
        seen_targets.add(target)
        obj_str = str(item.get("object") or item.get("path") or "")
        if not obj_str:
            raise ValueError(f"kernel {target} has no recorded object path in ledger")
        obj_path = Path(obj_str)
        if not obj_path.is_file():
            raise ValueError(f"kernel object for {target} not found: {obj_path}")
        rec_obj_sha = str(item.get("object_sha256") or "").strip().lower()
        if not HEX64_RE.fullmatch(rec_obj_sha):
            raise ValueError(f"kernel {target} is missing recorded object_sha256 provenance in ledger")
        rec_pin = str(item.get("text_sha384") or item.get("pin") or "").strip().lower()
        if not HEX96_RE.fullmatch(rec_pin):
            raise ValueError(f"kernel {target} is missing recorded text_sha384 pin provenance in ledger")
        rec_bytes = item.get("text_bytes")
        if rec_bytes is None or isinstance(rec_bytes, bool):
            raise ValueError(f"kernel {target} is missing recorded text_bytes provenance in ledger")
        try:
            expected_bytes = int(rec_bytes)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"kernel {target} has invalid recorded text_bytes in ledger: {rec_bytes!r}") from exc
        if expected_bytes <= 0:
            raise ValueError(f"kernel {target} has invalid recorded text_bytes in ledger: {expected_bytes}")

        blob = obj_path.read_bytes()
        actual_obj_sha = hashlib.sha256(blob).hexdigest()
        if actual_obj_sha != rec_obj_sha:
            raise ValueError(
                f"object SHA-256 mismatch for {target} ({obj_path}): "
                f"expected {rec_obj_sha[:12]}, got {actual_obj_sha[:12]}"
            )
        text = plans.machine_text(blob)
        actual_pin = hashlib.sha384(text).hexdigest()
        if actual_pin != rec_pin:
            raise ValueError(
                f".text SHA-384 pin mismatch for {target} ({obj_path}): "
                f"expected {rec_pin[:12]}, got {actual_pin[:12]}"
            )
        if len(text) != expected_bytes:
            raise ValueError(
                f".text size mismatch for {target}: expected {expected_bytes} B, got {len(text)} B"
            )
        src_str = item.get("source")
        src_sha = str(item.get("source_sha256") or "").strip().lower() or None
        src_path = None
        if src_str:
            cand = Path(src_str)
            if cand.is_file():
                actual_src_sha = hashlib.sha256(cand.read_bytes()).hexdigest()
                if not force:
                    if not src_sha or not HEX64_RE.fullmatch(src_sha):
                        raise ValueError(f"kernel {target} is missing recorded source_sha256 provenance in ledger")
                    if actual_src_sha != src_sha:
                        raise ValueError(
                            f"source file for {target} ({cand}) changed since the try ran "
                            f"(expected sha256 {src_sha[:12]}, now {actual_src_sha[:12]}); "
                            "restore the winning source or pass --force"
                        )
                src_path = cand
                src_sha = actual_src_sha
            elif require_sources:
                raise ValueError(f"recorded source file for {target} not found: {cand}")
        elif require_sources:
            raise ValueError(
                f"kernel {target} was tried as a precompiled .o without a recorded source; "
                "re-run with the .c or .s source so promote can copy it into kernels/tpc/"
            )
        checked.append({
            "target": target,
            "object": obj_path,
            "object_sha256": actual_obj_sha,
            "text_sha384": actual_pin,
            "text_bytes": len(text),
            "source": src_path,
            "source_sha256": src_sha,
            "defines": list(item.get("defines") or ()),
        })
    return checked


def _plan_export_source_names(items):
    """Reserve a strictly unique filename under sources/ for every exported source before copying."""
    used = set()
    assigned = []
    for k in items:
        if k["source"] is None:
            assigned.append(None)
            continue
        base = k["source"].name
        if base not in used:
            cand = base
        else:
            stem = k["target"].removesuffix(".o")
            cand = f"{stem}{k['source'].suffix}"
            idx = 2
            while cand in used:
                cand = f"{stem}-{idx}{k['source'].suffix}"
                idx += 1
        used.add(cand)
        assigned.append(cand)
    return assigned


def export_kernels(ledger_path, selector, out_dir, *, force=False, session_id=""):
    """Export verified winning kernel objects, sources, SHA256SUMS, and MANIFEST.md (#1407)."""
    ledger = find_ledger(ledger_path)
    entry = lookup_try(ledger, selector)
    items = verified_kernels(entry, force=force, require_sources=False)
    planned_src_names = _plan_export_source_names(items)
    out = Path(out_dir).resolve()
    if out.exists() and any(out.iterdir()) and not force:
        raise ValueError(f"output directory already exists and is not empty: {out} (pass --force to overwrite)")
    out.mkdir(parents=True, exist_ok=True)
    sid = session_id or str(entry.get("session") or ledger.parent.name)
    sums = []
    exported = []
    sources_dir = out / "sources"
    for k, src_dest_name in zip(items, planned_src_names):
        dest_o = out / k["target"]
        shutil.copy2(k["object"], dest_o)
        sums.append((k["object_sha256"], k["target"]))
        copied_src = None
        if k["source"] is not None and src_dest_name is not None:
            sources_dir.mkdir(parents=True, exist_ok=True)
            dest_c = sources_dir / src_dest_name
            shutil.copy2(k["source"], dest_c)
            copied_src = f"sources/{src_dest_name}"
            sums.append((k["source_sha256"], copied_src))
        exported.append({
            "target": k["target"],
            "object": str(dest_o),
            "object_sha256": k["object_sha256"],
            "text_sha384": k["text_sha384"],
            "text_bytes": k["text_bytes"],
            "source": str(k["source"]) if k["source"] else None,
            "exported_source": copied_src,
            "source_sha256": k["source_sha256"],
            "defines": k["defines"],
        })
    sums.sort(key=lambda pair: pair[1])
    sha_path = out / "SHA256SUMS"
    sha_path.write_text("".join(f"{digest}  {rel}\n" for digest, rel in sums), encoding="utf-8")
    seq_label = entry.get("seq")
    manifest_lines = [
        f"# Rapid Live Kernel Export — `{entry.get('id', selector)}` (seq {seq_label})",
        "",
        f"- **Session:** `{sid}`",
        f"- **Workload:** `{entry.get('phase', '')}` prefix={entry.get('prefix', '')} rows={entry.get('rows', '')}",
        (
            f"- **Result:** exact={entry.get('exact')} status=`{entry.get('status')}` "
            f"med={float(entry.get('med_ms', 0.0)):.3f} ms control={float(entry.get('control_ms', 0.0)):.3f} ms "
            f"gain={float(entry.get('delta_pct', 0.0)):+.2f}% compute={float(entry.get('compute_delta_pct', 0.0)):+.2f}%"
        ),
        f"- **Program Hash:** `{entry.get('signature', '')}`",
        "",
        "> **Pin authentication rule:** Exported `.o` objects from a live session cannot be laid over `--kernels` "
        "of an already-built release because the engine refuses any object whose `.text` SHA-384 differs from its "
        "Rust pin. Promote the sources into a worktree (`tools/rapid live promote`), update pins and "
        "`kernels/tpc/direct_sources.txt`, and build a staged binary (`g2r stage <worktree> --quick`).",
        "",
        "| Target | .text (B) | .text SHA-384 Pin | Object SHA-256 | Source |",
        "|---|---:|---|---|---|",
    ]
    for e in exported:
        src_col = f"`{e['exported_source']}`" if e["exported_source"] else "*(precompiled .o only)*"
        if e["source"] and e["source"].endswith(".s"):
            gap = kernels.source_gap(Path(e["object"]).read_bytes(), Path(e["source"]).read_bytes())
            if gap:
                src_col += f" (**cannot be promoted:** {gap})"
        if e["defines"]:
            src_col += f" (`{' '.join(e['defines'])}`)"
        manifest_lines.append(
            f"| `{e['target']}` | {e['text_bytes']:,} | `{e['text_sha384']}` | `{e['object_sha256'][:16]}` | {src_col} |"
        )
    manifest_path = out / "MANIFEST.md"
    manifest_path.write_text("\n".join(manifest_lines) + "\n", encoding="utf-8")
    return {
        "ok": True,
        "session": sid,
        "seq": seq_label,
        "id": entry.get("id"),
        "out_dir": str(out),
        "manifest": str(manifest_path),
        "sha256sums": str(sha_path),
        "kernels": exported,
    }


def family_for_engine_rel(rel_path):
    """Map a path relative to gaudium/src/engine/ to its model family or shared module label."""
    parts = Path(rel_path).parts
    if not parts:
        return "engine"
    top = parts[0]
    if top in MODEL_FAMILIES:
        return top
    return f"shared ({Path(top).stem})"


def parse_direct_sources(worktree):
    """Read kernels/tpc/direct_sources.txt -> (obj_to_source, source_to_objs)."""
    ds_path = Path(worktree) / "kernels/tpc/direct_sources.txt"
    if not ds_path.is_file():
        raise ValueError(f"not a Gaudium worktree (missing {ds_path})")
    obj_to_source = {}
    source_to_objs = {}
    for line in ds_path.read_text(encoding="utf-8").splitlines():
        parts = line.split()
        if len(parts) == 3 and parts[0] == "object":
            obj, src = parts[1], parts[2]
            obj_to_source[obj] = src
            source_to_objs.setdefault(src, []).append(obj)
    for objs in source_to_objs.values():
        objs.sort()
    return obj_to_source, source_to_objs


def _strip_comments_preserve_offsets(src):
    """Replace Rust // and nested /* */ comments with spaces, preserving all character offsets."""
    out = list(src)
    n = len(src)
    i = 0
    in_str = False
    while i < n:
        c = src[i]
        if in_str:
            if c == "\\" and i + 1 < n:
                i += 2
                continue
            if c == '"':
                in_str = False
            i += 1
            continue
        if c == '"':
            in_str = True
            i += 1
            continue
        if c == "/" and i + 1 < n and src[i + 1] == "/":
            j = i
            while j < n and src[j] != "\n":
                out[j] = " "
                j += 1
            i = j
            continue
        if c == "/" and i + 1 < n and src[i + 1] == "*":
            depth = 1
            out[i] = out[i + 1] = " "
            j = i + 2
            while j < n and depth > 0:
                if src[j] == "/" and j + 1 < n and src[j + 1] == "*":
                    depth += 1
                    out[j] = out[j + 1] = " "
                    j += 2
                elif src[j] == "*" and j + 1 < n and src[j + 1] == "/":
                    depth -= 1
                    out[j] = out[j + 1] = " "
                    j += 2
                else:
                    if src[j] != "\n":
                        out[j] = " "
                    j += 1
            i = j
            continue
        i += 1
    return "".join(out)


def _has_top_level_semi(inner):
    """Return True if inner contains a semicolon at nesting depth 0 (outside strings and nested blocks)."""
    depth = 0
    in_str = False
    i = 0
    n = len(inner)
    while i < n:
        c = inner[i]
        if in_str:
            if c == "\\" and i + 1 < n:
                i += 2
                continue
            if c == '"':
                in_str = False
        else:
            if c == '"':
                in_str = True
            elif c in "([{":
                depth += 1
            elif c in ")]}":
                depth -= 1
            elif c == ";" and depth == 0:
                return True
        i += 1
    return False


def _find_enclosing(text, pos, open_ch, close_ch):
    """Return (start, end) of the innermost balanced open_ch..close_ch containing pos, or None."""
    depth = 0
    i = pos - 1
    in_str = False
    start = None
    while i >= 0:
        c = text[i]
        if c == '"':
            bs = 0
            k = i - 1
            while k >= 0 and text[k] == "\\":
                bs += 1
                k -= 1
            if bs % 2 == 0:
                in_str = not in_str
        elif not in_str:
            if c == close_ch:
                depth += 1
            elif c == open_ch:
                if depth == 0:
                    start = i
                    break
                depth -= 1
        i -= 1
    if start is None:
        return None
    depth = 0
    in_str = False
    j = start
    n = len(text)
    while j < n:
        c = text[j]
        if in_str:
            if c == "\\" and j + 1 < n:
                j += 2
                continue
            if c == '"':
                in_str = False
        else:
            if c == '"':
                in_str = True
            elif c == open_ch:
                depth += 1
            elif c == close_ch:
                depth -= 1
                if depth == 0:
                    return (start, j + 1)
        j += 1
    return None


def _split_top_level_commas(inner):
    """Split inner by top-level commas, returning [(start, end, slice_text), ...]."""
    parts = []
    depth = 0
    in_str = False
    start = 0
    i = 0
    n = len(inner)
    while i < n:
        c = inner[i]
        if in_str:
            if c == "\\" and i + 1 < n:
                i += 2
                continue
            if c == '"':
                in_str = False
        else:
            if c == '"':
                in_str = True
            elif c in "([{":
                depth += 1
            elif c in ")]}":
                depth -= 1
            elif c == "," and depth == 0:
                parts.append((start, i, inner[start:i]))
                start = i + 1
        i += 1
    parts.append((start, n, inner[start:n]))
    return parts


def _resolve_obj_expr(expr, file_objs, file_arrs, mod_obj_consts):
    e = expr.strip()
    m = OBJ_LITERAL_RE.fullmatch(e)
    if m:
        return m.group(1)
    if e in file_objs:
        return file_objs[e]
    if file_arrs:
        am = ARR_INDEX_RE.fullmatch(e)
        if am and am.group(1) in file_arrs:
            idx = int(am.group(2))
            arr = file_arrs[am.group(1)]
            if 0 <= idx < len(arr):
                return arr[idx]
    if "::" in e:
        tail = "::".join(e.split("::")[-2:])
        if tail in mod_obj_consts and len(mod_obj_consts[tail]) == 1:
            return next(iter(mod_obj_consts[tail]))
    return None


def _find_obj_in_enclosing(txt, pos, fobjs, farrs, mod_obj_consts, max_depth=4):
    """Walk outward from pos across balanced (...) and {...} to find its exact syntactic object binding."""
    cur = pos
    for _ in range(max_depth):
        enc_p = _find_enclosing(txt, cur, "(", ")")
        enc_b = _find_enclosing(txt, cur, "{", "}")
        chosen, kind = None, None
        if enc_p and enc_b:
            chosen, kind = (enc_p, "paren") if enc_p[0] > enc_b[0] else (enc_b, "brace")
        elif enc_p:
            chosen, kind = enc_p, "paren"
        elif enc_b:
            chosen, kind = enc_b, "brace"
        else:
            break
        inner = txt[chosen[0] + 1:chosen[1] - 1]
        if _has_top_level_semi(inner):
            break
        if kind == "paren":
            args = _split_top_level_commas(inner)
            rel_pos = pos - (chosen[0] + 1)
            idx = next((i for i, (s, e, _) in enumerate(args) if s <= rel_pos < e), None)
            if idx is not None and idx > 0:
                objs_before = [_resolve_obj_expr(a[2], fobjs, farrs, mod_obj_consts) for a in args[:idx]]
                objs_before = [o for o in objs_before if o]
                if objs_before:
                    return objs_before[-1], "paren"
        else:
            for _, _, field in _split_top_level_commas(inner):
                fm = re.match(r"\s*(?:file|object|name)\s*:\s*(.+)$", field.strip(), re.DOTALL)
                if fm:
                    o = _resolve_obj_expr(fm.group(1), fobjs, farrs, mod_obj_consts)
                    if o:
                        return o, "struct"
        cur = chosen[0]
    return None, None


def _call_argument(txt, pos):
    """Return (start of the call's parenthesis, arguments, index of the one at pos) for the innermost (...) around pos."""
    enc = _find_enclosing(txt, pos, "(", ")")
    if not enc:
        return None
    args = _split_top_level_commas(txt[enc[0] + 1:enc[1] - 1])
    rel = pos - (enc[0] + 1)
    idx = next((i for i, (s, e, _) in enumerate(args) if s <= rel < e), None)
    if idx is None:
        return None
    return enc[0], [a[2].strip() for a in args if a[2].strip()], idx


def _only_function(txt, name):
    """Return (parameters, body span) of the module-level function `name`, or None.

    Every other mention of the name must be a plain call. A second definition, a local variable,
    an import or a path could make a call reach another function.
    """
    found = None
    for m in re.finditer(rf"\b{re.escape(name)}\b", txt):
        before = txt[:m.start()].rstrip()
        if not re.match(r"\s*\(", txt[m.end():]) or before.endswith((":", ".")):
            return None
        if re.search(r"\bfn$", before):
            if found is not None:
                return None
            found = m.end()
    if found is None or _find_enclosing(txt, found, "{", "}"):
        return None
    params = _find_enclosing(txt, txt.index("(", found) + 1, "(", ")")
    opening = txt.find("{", params[1]) if params else -1
    body = _find_enclosing(txt, opening + 1, "{", "}") if opening >= 0 else None
    if not body or _has_top_level_semi(txt[params[1]:opening]):
        return None
    return [a[2].strip() for a in _split_top_level_commas(txt[params[0] + 1:params[1] - 1]) if a[2].strip()], body


def _plain_names(src):
    """Write `r#name` as `  name`. Rust takes both as the same name, and every offset stays."""
    return RAW_NAME_RE.sub("  ", src)


def _leaves_module_scope(txt, pos):
    """True when a block around pos is an inner module or has a glob import, so that a plain name may mean another item."""
    while True:
        enc = _find_enclosing(txt, pos, "{", "}")
        if not enc:
            return False
        if re.search(r"\bmod\s+\w+\s*$", txt[:enc[0]]) or re.search(r"\buse\b[^;]*\*", txt[enc[0]:enc[1]]):
            return True
        pos = enc[0]


def _operand_object(txt, expr, fobjs):
    """Object an operand names for certain: a file literal, or a constant of this file that nothing in it can hide.

    The constant must be declared once, at module level. Every other mention must be a whole argument of a
    call or stand in a format string. An import or a second item of that name could be what the operand means.
    """
    name = expr.strip()
    if m := OBJ_LITERAL_RE.fullmatch(name):
        return m.group(1)
    if name not in fobjs:
        return None
    declared = 0
    for m in re.finditer(rf"\b{re.escape(name)}\b", txt):
        before = txt[:m.start()]
        if re.search(r"\bconst\s+$", before):
            if _find_enclosing(txt, m.start(), "{", "}"):
                return None
            declared += 1
        elif not (before.endswith("{") and txt[m.end()] in "}:" and not re.search(r"::\s*\{$", before)):
            call = _call_argument(txt, m.start())
            if not call or call[2] >= len(call[1]) or call[1][call[2]] != name or not re.search(r"\w\s*$", txt[:call[0]]):
                return None
    return fobjs[name] if declared == 1 else None


def _used_in_another_file(path, name, clean):
    """True when a file other than `path` may mean this constant. One that declares its own and names no path to it does not."""
    word = re.compile(rf"\b{re.escape(name)}\b")
    own = re.compile(rf"\bconst\s+{re.escape(name)}\b")
    for other, txt in clean.items():
        if other != path and name in txt and word.search(txt):
            if not own.search(txt) or re.search(rf"::\s*{re.escape(name)}\b", txt):
                return True
    return False


def _forwarded_array_objs(path, arr_m, clean, fobjs):
    """Objects of a private pin array that is only handed to one function of its own file, or None (#1501).

    The function takes it as `pins: [[u8; 48]; N]` and uses it only as `pins[i]`, each the argument right after its own object.
    """
    txt = clean[path]
    arr_name = arr_m.group(1)
    elems = [e[2] for e in _split_top_level_commas(arr_m.group(2)) if e[2].strip()]
    if any(len(PIN_LITERAL_RE.findall(e)) != 1 for e in elems):
        return None
    if arr_m.group(0).startswith("pub") or _find_enclosing(txt, arr_m.start(), "{", "}"):
        return None
    if _used_in_another_file(path, arr_name, clean):
        return None
    calls = [m for m in re.finditer(rf"\b{re.escape(arr_name)}\b", txt) if not arr_m.start() <= m.start() < arr_m.end()]
    results = []
    for use in calls:
        call = _call_argument(txt, use.start())
        if not call or call[2] >= len(call[1]) or call[1][call[2]] != arr_name:
            return None
        start, args, idx = call
        fm = re.search(r"(?<![\w:.])([a-z_]\w*)\s*$", txt[:start])
        func = _only_function(txt, fm.group(1)) if fm else None
        if not func or _leaves_module_scope(txt, use.start()):
            return None
        params, body = func
        if re.search(r"\buse\b[^;]*\*", txt[body[0]:body[1]]):
            return None
        if len(params) != len(args) or sum(bool(PIN_ARRAY_TYPE_RE.search(p)) for p in params) != 1:
            return None
        pm = re.fullmatch(rf"([a-z_]\w*)\s*:\s*{PIN_ARRAY_TYPE_RE.pattern}", params[idx])
        if not pm or int(pm.group(2)) != len(elems):
            return None
        by_idx = {}
        for um in re.finditer(rf"\b{re.escape(pm.group(1))}\b", txt[body[0]:body[1]]):
            at = body[0] + um.start()
            pair = _call_argument(txt, at)
            if not pair or not 0 < pair[2] < len(pair[1]) or not re.search(r"\w\s*$", txt[:pair[0]]):
                return None
            im = re.fullmatch(rf"{re.escape(pm.group(1))}\s*\[\s*(\d+)\s*\]", pair[1][pair[2]])
            obj = _operand_object(txt, pair[1][pair[2] - 1], fobjs)
            if not im or not obj or by_idx.setdefault(int(im.group(1)), obj) != obj:
                return None
        if sorted(by_idx) != list(range(len(elems))) or len(set(by_idx.values())) != len(elems):
            return None
        results.append([by_idx[i] for i in range(len(elems))])
    if not results or any(r != results[0] for r in results):
        return None
    return results[0]


def _crate_may_be_another(txt, pos, crate):
    """True when a plain `crate::` at pos may be another module: a glob import can bring one, or an item or import has that name."""
    if re.search(rf"\b(?:as|mod)\s+{crate}\b", txt) or _leaves_module_scope(txt, pos):
        return True
    # Any other mention that does not start a path can bind the name too, such as an argument of a macro that makes a module.
    if re.search(rf"\b{crate}\b(?!\s*::)", QUOTED_RE.sub(" ", txt)):
        return True
    for m in re.finditer(r"\buse\b([^;]*);", txt):
        # Only the first segment of an import is the crate. `shim::name` and `shim::{name}` bind the name.
        if re.search(rf"\b{crate}\b", re.sub(rf"^\s*(?:::\s*)?{crate}\s*::", "", m.group(1))):
            return True
        if "*" in m.group(1) and not _find_enclosing(txt, m.start(), "{", "}"):
            return True
    return False


def _read_object(source, txt, pos, fobjs):
    """Object whose file `source` at pos reads: `std::fs::read(dir.join(FILE))`, then only error handling. Otherwise None."""
    head = re.match(r"\s*(::\s*)?std::fs::read\s*\(", source)
    span = _find_enclosing(source, head.end(), "(", ")") if head else None
    if not span or (not head.group(1) and _crate_may_be_another(txt, pos, "std")):
        return None
    path = re.fullmatch(r"\s*&?\s*[a-z_]\w*(?:\.[a-z_]\w*)*\s*\.\s*join\s*\((.+)\)[\s,]*", source[span[0] + 1:span[1] - 1], re.DOTALL)
    rest = source[span[1]:]
    while rest.strip():
        step = re.match(r"\s*(?:\?|\.\s*unwrap\s*\(\s*\)|(\.\s*(?:map_err|expect)\s*\())", rest)
        end = step and (_find_enclosing(rest, step.end(), "(", ")") if step.group(1) else step.span())
        if not end:
            return None
        rest = rest[end[1]:]
    return _operand_object(txt, path.group(1).strip().removesuffix(","), fobjs) if path else None


def _calls_our_admit(txt, start):
    """True when the call whose parenthesis is at `start` surely reaches `direct_abi::admit_object`."""
    fm = re.search(r"\b((?:\w+\s*::\s*)*)admit_object\s*$", txt[:start])
    if not fm or txt[:fm.start()].rstrip().endswith((":", ".")):
        return False
    if fm.group(1):
        return re.sub(r"\s", "", fm.group(1)) == "crate::engine::direct_abi::"
    imports = list(re.finditer(r"\buse\s+crate::engine::direct_abi::(?:admit_object|\{[^{};]*\badmit_object\b[^{};]*\})\s*;", txt))
    for m in re.finditer(r"\badmit_object\b", txt):
        if any(i.start() < m.start() < i.end() for i in imports):
            if re.search(r"\bas\s+$", txt[:m.start()]) or re.match(r"\s+as\b", txt[m.end():]):
                return False
        elif not re.match(r"\s*\(", txt[m.end():]) or re.search(r"\bfn\s+$", txt[:m.start()]):
            return False
    blocks = [_find_enclosing(txt, i.start(), "{", "}") for i in imports]
    return any(b is None or b[0] < start < b[1] for b in blocks) and not _leaves_module_scope(txt, start)


def _admitted_spec_obj(txt, spec_end, block, vname, fobjs):
    """Object that `admit_object(FILE, spec, &bytes, ..)` checks against a local KernelSpec, or None (#1501).

    Every later mention of the spec must be such a call for the same object. The bytes must be an unchanged
    local of the same block, read from that object's file.
    """
    found = set()
    for use in re.finditer(rf"\b{re.escape(vname)}\b", txt[spec_end:block[1]]):
        call = _call_argument(txt, spec_end + use.start())
        if not call or call[2] != 1 or len(call[1]) < 3 or call[1][1] != vname or not _calls_our_admit(txt, call[0]):
            return None
        start, args, _ = call
        obj = _operand_object(txt, args[0], fobjs)
        bm = re.fullmatch(r"&\s*([a-z_]\w*)", args[2])
        if not obj or not bm:
            return None
        before = txt[block[0]:start]
        read = re.search(rf"\blet\s+{bm.group(1)}\s*(?::[^=;]+)?=([^;]*);", before)
        if not read or len(re.findall(rf"\b{bm.group(1)}\b", before)) != 1:
            return None
        pos = block[0] + read.start()
        if _find_enclosing(txt, pos, "{", "}") != block or _read_object(read.group(1), txt, pos, fobjs) != obj:
            return None
        found.add(obj)
    return next(iter(found)) if len(found) == 1 else None


def _is_sequence_digest(path, name, clean):
    """True when the pin constant `name` is surely a digest over the texts of several kernels, and so the pin of none (#1513).

    The only form that counts: a private constant whose one use refuses a sequence, `if found != NAME {.. return Err(..`,
    right behind `let found = g2cf_proto::crypto::sha384(&buffer);`. The buffer is a new local that takes nothing
    but text digests, in a loop, and counts.
    """
    txt = clean[path]
    mentions = list(re.finditer(rf"\b{re.escape(name)}\b", txt))
    if len(mentions) != 2 or _used_in_another_file(path, name, clean):
        return False
    declared, used = mentions
    if (not re.search(r"(?:^|[;}\]])\s*const\s+$", txt[:declared.start()]) or _find_enclosing(txt, declared.start(), "{", "}")
            or not re.match(r"\s*:\s*\[u8;\s*48\]\s*=\s*(?:\w+::)*pin\s*\(\s*\"[0-9a-f]{96}\"\s*,?\s*\)\s*;", txt[declared.end():])):
        return False
    check = re.search(r"\blet\s+([a-z_]\w*)\s*=\s*g2cf_proto::crypto::sha384\s*\(\s*&\s*([a-z_]\w*)\s*\)\s*;\s*"
                      r"if\s+\1\s*!=\s*$", txt[:used.start()])
    opening = re.match(r"\s*\{", txt[used.end():])
    body = _find_enclosing(txt, used.start(), "{", "}")
    if not check or not opening or not body or _crate_may_be_another(txt, check.start(), "g2cf_proto"):
        return False
    refusal = _find_enclosing(txt, used.end() + opening.end(), "{", "}")
    if not refusal or not re.search(r"\breturn\s+Err\s*\([^;]*;\s*\}$", txt[refusal[0]:refusal[1]]):
        return False
    buffer = re.escape(check.group(2))
    uses = [body[0] + m.start() for m in re.finditer(rf"\b{buffer}\b", txt[body[0]:check.start()])]
    if (not uses or not re.search(r"\blet\s+mut\s+$", txt[body[0]:uses[0]]) or _find_enclosing(txt, uses[0], "{", "}") != body
            or not re.match(rf"{buffer}\s*=\s*Vec::new\(\)\s*;", txt[uses[0]:])):
        return False
    texts = 0
    for pos in uses[1:]:
        added = re.match(rf"{buffer}\s*\.\s*extend_from_slice\s*\(\s*&\s*[a-z_]\w*(?:\.[a-z_]\w*)*\.(text_sha384|to_le_bytes\(\))\s*\)\s*;",
                         txt[pos:])
        loop = _find_enclosing(txt, pos, "{", "}")
        if not added or not re.search(r"\bfor\s[^{};]*\sin\s[^{};]*$", txt[:loop[0]]):
            return False
        texts += added.group(1) == "text_sha384"
    return texts > 0


def scan_engine_pins(worktree):
    """Scan gaudium/src/engine/**/*.rs using exact syntactic bindings to map each kernel target to exact pin edit sites (#1452)."""
    wt = Path(worktree).resolve()
    engine_dir = wt / "gaudium/src/engine"
    if not engine_dir.is_dir():
        raise ValueError(f"not a Gaudium worktree (missing {engine_dir})")
    obj_to_source, source_to_objs = parse_direct_sources(wt)
    rs_files = sorted(engine_dir.rglob("*.rs"))
    clean = {p: _plain_names(_strip_comments_preserve_offsets(p.read_text(encoding="utf-8", errors="replace"))) for p in rs_files}

    file_obj_consts = {}
    file_arr_objs = {}
    mod_obj_consts = {}
    for p, txt in clean.items():
        objs = {}
        dup_objs = set()
        for k, v in CONST_STR_RE.findall(txt):
            if k in objs and objs[k] != v:
                dup_objs.add(k)
            else:
                objs[k] = v
        for k in dup_objs:
            objs.pop(k, None)
        file_obj_consts[p] = objs
        stem = p.stem
        for k, v in objs.items():
            mod_obj_consts.setdefault(f"{stem}::{k}", set()).add(v)

    for p, txt in clean.items():
        fobjs = file_obj_consts[p]
        arrs = {}
        dup_arrs = set()
        for am in CONST_ARRAY_OBJ_RE.finditer(txt):
            elems = [
                _resolve_obj_expr(part[2], fobjs, None, mod_obj_consts)
                for part in _split_top_level_commas(am.group(2))
                if part[2].strip()
            ]
            if elems and all(elems):
                aname = am.group(1)
                if aname in arrs:
                    dup_arrs.add(aname)
                else:
                    arrs[aname] = elems
        for aname in dup_arrs:
            arrs.pop(aname, None)
        file_arr_objs[p] = arrs

    file_pin_consts = {}
    file_pin_aliases = {}
    for p, txt in clean.items():
        pconsts = {}
        dup_pconsts = set()
        aliases = {}
        for cm in CONST_PIN_DECL_RE.finditer(txt):
            cname = cm.group(1)
            body = cm.group(2)
            pms = list(PIN_LITERAL_RE.finditer(body))
            if len(pms) == 1:
                ps = cm.start(2) + pms[0].start()
                pe = cm.start(2) + pms[0].end()
                if cname in pconsts:
                    dup_pconsts.add(cname)
                else:
                    pconsts[cname] = (ps, pe, pms[0].group(1))
            else:
                am = re.fullmatch(r"(?:[a-z0-9_:]+::)?pin\s*\(\s*([A-Z][A-Z0-9_]*)\s*\)", body.strip())
                if am:
                    aliases[cname] = am.group(1)
        for cname in dup_pconsts:
            pconsts.pop(cname, None)
        file_pin_consts[p] = pconsts
        file_pin_aliases[p] = aliases

    dir_files = {}
    for p in rs_files:
        dir_files.setdefault(p.parent, []).append(p)

    def _related_files(p):
        related = list(dir_files.get(p.parent, [p]))
        parent_mod = p.parent.with_suffix(".rs")
        if parent_mod in clean and parent_mod not in related:
            related.append(parent_mod)
        child_dir = p.with_suffix("")
        for cp in dir_files.get(child_dir, ()):
            if cp not in related:
                related.append(cp)
        return related

    def _const_uses(target_p, cname, span_start, search_files):
        uses = set()
        names = {cname}
        for alias, orig in file_pin_aliases[target_p].items():
            if orig == cname:
                names.add(alias)
        for sp in search_files:
            stxt = clean[sp]
            sfobjs = file_obj_consts[sp]
            sfarrs = file_arr_objs[sp]
            enum_objs = dict(ENUM_OBJ_RE.findall(stxt))
            for nm in names:
                if sp != target_p and nm in file_pin_consts[sp]:
                    continue
                for um in re.finditer(rf"\b{re.escape(nm)}\b", stxt):
                    if sp == target_p and um.start() < span_start and stxt[um.end():span_start].count(";") == 0:
                        continue
                    if sp == target_p and re.match(r"\s*:\s*(?:&str|\[u8;\s*48\])\s*=", stxt[um.end():um.end() + 40]):
                        continue
                    obj, _ = _find_obj_in_enclosing(stxt, um.start(), sfobjs, sfarrs, mod_obj_consts, max_depth=4)
                    if obj:
                        uses.add(obj)
                        continue
                    enc_b = _find_enclosing(stxt, um.start(), "{", "}")
                    if enc_b:
                        before = stxt[max(0, enc_b[0] - 80):enc_b[0]]
                        em = re.search(r"Self::([A-Za-z0-9_]+)\s*=>\s*KernelSpec\s*$", before)
                        if em and em.group(1) in enum_objs:
                            uses.add(enum_objs[em.group(1)])
        return uses

    obj_to_sites = {}
    pin_to_files = {}
    ambiguous_consts = []
    unbound_pins = []
    sequence_digests = []

    for p, txt in clean.items():
        wt_rel = str(p.relative_to(wt))
        eng_rel = str(p.relative_to(engine_dir))
        fobjs = file_obj_consts[p]
        farrs = file_arr_objs[p]
        pconsts = file_pin_consts[p]
        pin_const_by_span = {(ps, pe): cname for cname, (ps, pe, _) in pconsts.items()}

        arr_pin_map = {}
        for am in CONST_ARRAY_PIN_RE.finditer(txt):
            arr_name = am.group(1)
            body = am.group(2)
            pms = list(PIN_LITERAL_RE.finditer(body))
            n_pins = len(pms)
            if not n_pins:
                continue
            by_idx = {}
            idx_ambiguous = False

            def _record_arr_idx(idx, obj):
                nonlocal idx_ambiguous
                if 0 <= idx < n_pins:
                    objs = by_idx.setdefault(idx, set())
                    objs.add(obj)
                    if len(objs) > 1:
                        idx_ambiguous = True

            # 1. Direct indexed uses PIN_ARR[i] paired with an object in an enclosing call/struct.
            #    Forwarded pin arrays passed to helper functions (e.g. `helper(PIN_ARR)`) are
            #    resolved in step 3 only, and otherwise remain unbound so preflight refuses
            #    automatic edits when they could affect a promoted target (#1452).
            for im in re.finditer(rf"\b{re.escape(arr_name)}\s*\[\s*(\d+)\s*\]", txt):
                o, _ = _find_obj_in_enclosing(txt, im.start(), fobjs, farrs, mod_obj_consts, max_depth=4)
                if o:
                    _record_arr_idx(int(im.group(1)), o)

            if not idx_ambiguous and len(by_idx) == n_pins and all(i in by_idx and len(by_idx[i]) == 1 for i in range(n_pins)):
                for i, pm in enumerate(pms):
                    arr_pin_map[(am.start(2) + pm.start(), am.start(2) + pm.end())] = next(iter(by_idx[i]))
                continue

            # 2. Parallel array indexed by the SAME index variable in the SAME enclosing expression/function:
            #    e.g. `let spec = KernelSpec { text_sha384: TEXTS[kind], ... }; Program { file: FILES[kind], spec, ... }`
            #    or `Program { file: FILES[i], pin: TEXTS[i] }` / `call(FILES[i], TEXTS[i])`.
            paired_obj_arrays = set()
            for idx_m in re.finditer(rf"\b{re.escape(arr_name)}\s*\[\s*([a-z_][a-z0-9_]*)\s*\]", txt):
                idx_var = idx_m.group(1)
                enc_b = _find_enclosing(txt, idx_m.start(), "{", "}")
                enc_p = _find_enclosing(txt, idx_m.start(), "(", ")")
                search_windows = []
                if enc_p and not _has_top_level_semi(txt[enc_p[0] + 1:enc_p[1] - 1]):
                    search_windows.append(txt[enc_p[0] + 1:enc_p[1] - 1])
                if enc_b:
                    inner_b = txt[enc_b[0] + 1:enc_b[1] - 1]
                    if not _has_top_level_semi(inner_b):
                        search_windows.append(inner_b)
                    before = txt[max(0, enc_b[0] - 60):enc_b[0]]
                    lm = re.search(r"\blet\s+([a-z_][a-z0-9_]*)\s*=\s*KernelSpec\s*$", before)
                    if lm:
                        vname = lm.group(1)
                        enc_fn = _find_enclosing(txt, enc_b[0], "{", "}")
                        if enc_fn:
                            fn_tail = txt[enc_b[1]:enc_fn[1]]
                            for pm2 in re.finditer(rf"file\s*:\s*([A-Z][A-Z0-9_]*)\s*\[\s*{re.escape(idx_var)}\s*\][^{{}}]*\b{re.escape(vname)}\b", fn_tail):
                                aname = pm2.group(1)
                                if aname in farrs and len(farrs[aname]) == n_pins:
                                    paired_obj_arrays.add(aname)
                for win in search_windows:
                    for oa_m in re.finditer(rf"\b([A-Z][A-Z0-9_]*)\s*\[\s*{re.escape(idx_var)}\s*\]", win):
                        aname = oa_m.group(1)
                        if aname != arr_name and aname in farrs and len(farrs[aname]) == n_pins:
                            paired_obj_arrays.add(aname)
            if not idx_ambiguous and len(paired_obj_arrays) == 1:
                chosen_arr = farrs[next(iter(paired_obj_arrays))]
                for obj, pm in zip(chosen_arr, pms):
                    arr_pin_map[(am.start(2) + pm.start(), am.start(2) + pm.end())] = obj
            elif len(paired_obj_arrays) > 1 or idx_ambiguous:
                all_objs = sorted(
                    {o for a in paired_obj_arrays for o in farrs[a]}
                    | {o for s in by_idx.values() for o in s}
                )
                ambiguous_consts.append({
                    "file": wt_rel,
                    "const": arr_name,
                    "pin": pms[0].group(1),
                    "pins": sorted({pm.group(1) for pm in pms}),
                    "objects": all_objs,
                })
            elif not by_idx:
                # 3. The whole array handed to one function that pairs each element with its object.
                forwarded = _forwarded_array_objs(p, am, clean, fobjs)
                for obj, pm in zip(forwarded or (), pms):
                    arr_pin_map[(am.start(2) + pm.start(), am.start(2) + pm.end())] = obj

        enum_objs = dict(ENUM_OBJ_RE.findall(txt))
        enum_pin_map = {}
        for em in ENUM_PIN_RE.finditer(txt):
            var = em.group(1)
            if var in enum_objs:
                pm = PIN_LITERAL_RE.search(em.group(0))
                if pm:
                    enum_pin_map[(em.start() + pm.start(), em.start() + pm.end())] = enum_objs[var]

        spec_pin_map = {}
        for sm in CONST_SPEC_DECL_RE.finditer(txt):
            sname = sm.group(1)
            enc_b = _find_enclosing(txt, sm.end(), "{", "}")
            if not enc_b:
                continue
            pms = list(PIN_LITERAL_RE.finditer(txt, enc_b[0], enc_b[1]))
            if len(pms) == 1:
                stem = sname[:-5] if sname.endswith("_SPEC") else ("" if sname == "SPEC" else sname)
                cands = set()
                for k in (f"{stem}_FILE" if stem else "FILE", stem):
                    if k and k in fobjs:
                        cands.add(fobjs[k])
                if len(cands) == 1:
                    spec_pin_map[(pms[0].start(), pms[0].end())] = next(iter(cands))

        read_vars = dict(LET_READ_OBJ_RE.findall(txt))
        related = _related_files(p)
        file_referenced_objs = set(OBJ_LITERAL_RE.findall(txt))
        for qual_m in re.finditer(r"\b([a-z_][a-z0-9_]*::[A-Z][A-Z0-9_]*)\b", txt):
            qkey = qual_m.group(1)
            if qkey in mod_obj_consts:
                file_referenced_objs.update(mod_obj_consts[qkey])
        file_ref_sorted = sorted(file_referenced_objs)

        for pm in PIN_LITERAL_RE.finditer(txt):
            span = (pm.start(), pm.end())
            phex = pm.group(1)
            obj, kind = None, None
            if span in pin_const_by_span and _is_sequence_digest(p, pin_const_by_span[span], clean):
                sequence_digests.append({"file": wt_rel, "const": pin_const_by_span[span], "pin": phex})
                continue
            if span in enum_pin_map:
                obj, kind = enum_pin_map[span], "enum"
            elif span in arr_pin_map:
                obj, kind = arr_pin_map[span], "array"
            elif span in spec_pin_map:
                obj, kind = spec_pin_map[span], "const-spec"
            elif span in pin_const_by_span:
                cname = pin_const_by_span[span]
                uses = _const_uses(p, cname, span[0], related)
                if len(uses) > 1:
                    ambiguous_consts.append({
                        "file": wt_rel,
                        "const": cname,
                        "pin": phex,
                        "pins": [phex],
                        "objects": sorted(uses),
                    })
                    unbound_pins.append({
                        "file": wt_rel,
                        "start": span[0],
                        "end": span[1],
                        "pin": phex,
                        "file_objects": file_ref_sorted,
                    })
                    continue
                if len(uses) == 1:
                    obj, kind = next(iter(uses)), f"const-use:{cname}"
                else:
                    cands = set()
                    for suffix in (
                        "_TEXT_SHA384_HEX",
                        "_TEXT_SHA384",
                        "_SHA384_HEX",
                        "_SHA384",
                        "_TEXT_PIN",
                        "_PIN",
                        "_TEXT",
                    ):
                        if cname.endswith(suffix):
                            stem = cname[:-len(suffix)]
                            for k in (stem, stem + "_FILE", stem + "_KERNEL_FILE", stem + "_OBJ"):
                                if k in fobjs:
                                    cands.add(fobjs[k])
                    if cname in ("PIN", "TEXT", "TEXT_PIN", "TEXT_SHA384"):
                        for k in ("FILE", "OBJ"):
                            if k in fobjs:
                                cands.add(fobjs[k])
                    if len(cands) == 1:
                        obj, kind = next(iter(cands)), f"const-stem:{cname}"
            if obj is None:
                obj, kind = _find_obj_in_enclosing(txt, span[0], fobjs, farrs, mod_obj_consts, max_depth=4)
            if obj is None:
                enc_b = _find_enclosing(txt, span[0], "{", "}")
                if enc_b:
                    after = txt[enc_b[1]:enc_b[1] + 120]
                    am = AUTH_ELF_VAR_RE.match(after.lstrip())
                    if am and am.group(1) in read_vars:
                        obj, kind = read_vars[am.group(1)], "auth-elf-var"
                    else:
                        before = txt[max(0, enc_b[0] - 60):enc_b[0]]
                        lm = re.search(r"\blet\s+([a-z_][a-z0-9_]*)\s*=\s*KernelSpec\s*$", before)
                        if lm:
                            vname = lm.group(1)
                            enc_fn = _find_enclosing(txt, enc_b[0], "{", "}")
                            if enc_fn:
                                fn_body = txt[enc_b[1]:enc_fn[1]]
                                pm2 = re.search(rf"file\s*:\s*([^,\n}}]+)[^{{}}]*\b{re.escape(vname)}\b", fn_body)
                                if pm2:
                                    o = _resolve_obj_expr(pm2.group(1), fobjs, farrs, mod_obj_consts)
                                    if o:
                                        obj, kind = o, "let-spec"
                                else:
                                    o = _admitted_spec_obj(txt, enc_b[1], enc_fn, vname, fobjs)
                                    if o:
                                        obj, kind = o, "admit-spec"
            if obj is not None:
                obj_to_sites.setdefault(obj, []).append({
                    "file": wt_rel,
                    "engine_rel": eng_rel,
                    "start": span[0],
                    "end": span[1],
                    "pin": phex,
                    "kind": kind,
                })
                pin_to_files.setdefault(phex, set()).add(eng_rel)
            else:
                unbound_pins.append({
                    "file": wt_rel,
                    "start": span[0],
                    "end": span[1],
                    "pin": phex,
                    "file_objects": file_ref_sorted,
                })

    for sites in obj_to_sites.values():
        sites.sort(key=lambda s: (s["file"], s["start"]))
    obj_to_pins = {k: sorted({s["pin"] for s in v}) for k, v in obj_to_sites.items()}
    for digest in sequence_digests:
        digest["members"] = sequences.members(digest["file"], digest["const"], digest["pin"], obj_to_pins)
    return {
        "obj_to_source": obj_to_source,
        "source_to_objs": source_to_objs,
        "obj_to_sites": obj_to_sites,
        "obj_to_pins": obj_to_pins,
        "pin_to_files": {k: sorted(v) for k, v in pin_to_files.items()},
        "ambiguous_consts": ambiguous_consts,
        "unbound_pins": unbound_pins,
        "sequence_digests": sequence_digests,
        "unrecognized_sequences": sequences.unrecognized(sequence_digests),
    }


def _only_digests_changed(repo, base, commit):
    """True when gaudium/ holds the same files as at `base`, but for the digits of 96-digit digests. `commit` None is the worktree."""
    names = kernels.adapter.git(repo, "diff", "--no-renames", "--name-status", "-z", base, *([commit] if commit else []),
                                "--", "gaudium").decode().split("\0")[:-1]
    for status, name in zip(names[::2], names[1::2]):
        if status != "M" or not name.endswith(".rs"):
            return False
        old = kernels.adapter.git(repo, "show", f"{base}:{name}").decode(errors="replace")
        new = (kernels.adapter.git(repo, "show", f"{commit}:{name}").decode(errors="replace") if commit
               else (Path(repo) / name).read_bytes().decode(errors="replace"))
        if PIN_LITERAL_RE.sub('""', old) != PIN_LITERAL_RE.sub('""', new):
            return False
    return True


def sequence_members(repo, scan, commit=None):
    """Kernels of each sequence digest in `scan`, for those where they are certain (#1513).

    The value in this tree proves nothing about its graph, which may have changed with the value left behind. On main the
    suite holds the value to the graph. So the kernels are those of the last common commit with origin/main, and only as
    long as nothing in the engine but digests differs from it. `scan` is that of `commit`, or of the worktree.
    """
    if not scan["sequence_digests"]:
        return {}
    try:
        base = kernels.adapter.git(repo, "merge-base", "refs/remotes/origin/main", commit or "HEAD").decode().strip()
        if not _only_digests_changed(repo, base, commit):
            return {}
        found = scan["sequence_digests"]
        if any(d["members"] is None or f'"{d["pin"]}"' not in kernels.adapter.git(repo, "show", f"{base}:{d['file']}").decode()
               for d in found):
            found = kernels.pin_scan(repo, base, tempfile.gettempdir())["sequence_digests"]
    except (OSError, ValueError, subprocess.CalledProcessError):
        return {}
    return {(d["file"], d["const"]): d["members"] for d in found}


def _atomic_write(path, content):
    p = Path(path)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{p.name}.", suffix=".tmp", dir=str(p.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(content)
        os.replace(tmp_name, p)
    except BaseException:
        Path(tmp_name).unlink(missing_ok=True)
        raise


def plan_direct_sources(worktree, planned_sources=None):
    """Compute and validate the full kernels/tpc/direct_sources.txt content in memory before writing any file."""
    wt = Path(worktree).resolve()
    tpc_dir = wt / "kernels/tpc"
    obj_to_source, _ = parse_direct_sources(wt)
    overrides = planned_sources or {}
    open_files = list(obj_to_source.values())
    seen = set()
    source_lines = set()
    while open_files:
        name = open_files.pop()
        if name in seen:
            continue
        seen.add(name)
        if name in overrides:
            src_file = Path(overrides[name]["source"])
            if not src_file.is_file():
                raise ValueError(f"planned source file missing: {src_file}")
            raw = src_file.read_bytes()
        else:
            src_file = tpc_dir / name
            if not src_file.is_file():
                raise ValueError(f"direct_sources.txt references missing file: {src_file}")
            raw = src_file.read_bytes()
        source_lines.add(f"source {hashlib.sha256(raw).hexdigest()} {name}")
        for line in raw.decode("utf-8", errors="replace").splitlines():
            stripped = line.lstrip()
            if stripped.startswith('#include "'):
                rest = stripped[len('#include "'):]
                if '"' in rest:
                    open_files.append(rest.split('"', 1)[0])
    obj_lines = [f"object {obj} {src}" for obj, src in sorted(obj_to_source.items())]
    all_lines = obj_lines + sorted(source_lines)
    return "\n".join(all_lines) + "\n"


def update_direct_sources(worktree):
    """Recompute source SHA-256 lines in kernels/tpc/direct_sources.txt matching direct_kernel_sources.rs."""
    wt = Path(worktree).resolve()
    ds_path = wt / "kernels/tpc/direct_sources.txt"
    _atomic_write(ds_path, plan_direct_sources(wt))
    return ds_path


def refuse_uncertain_pins(scan, targets, pins=()):
    """Refuse when a pin the scan could not tie to one kernel may belong to one of these targets.

    A promotion and `rapid changes` both ask this. One site that matches says nothing about another that cannot be read.
    `pins` are further digests that count as pins of these targets, for a revision that may bind none of them readably.
    """
    all_moved = set(targets)
    moved_old_pins = {
        site["pin"]
        for target in all_moved
        for site in scan["obj_to_sites"].get(target, ())
    } | set(pins)
    ambiguous = scan.get("ambiguous_consts") or []
    for entry in ambiguous:
        entry_objs = set(entry.get("objects") or ())
        entry_pins = set(entry.get("pins") or (entry["pin"],))
        hit = sorted(entry_objs & all_moved)
        if hit:
            raise ValueError(
                f"refusing ambiguous pin constant {entry['const']} in {entry['file']} "
                f"shared across objects {entry['objects']} (affects {hit})"
            )
        if not entry_objs or (entry_pins & moved_old_pins):
            raise ValueError(
                f"refusing potentially incomplete promotion: ambiguous pin constant {entry['const']} "
                f"in {entry['file']} cannot be resolved cleanly"
            )
    for digest in scan.get("sequence_digests") or ():
        if digest["pin"] in moved_old_pins:
            raise ValueError(f"refusing pin update: {digest['const']} in {digest['file']} is a digest over a kernel sequence "
                             "and holds the same value as a moved kernel pin")
    for ub in scan.get("unbound_pins") or ():
        if ub["pin"] in moved_old_pins:
            raise ValueError(
                f"refusing partial pin update: unbound/forwarded pin {ub['pin'][:12]} "
                f"in {ub['file']} matches a moved kernel pin; use live export-kernels and update pins manually"
            )
        hit_objs = sorted(set(ub.get("file_objects") or ()) & all_moved)
        if hit_objs:
            raise ValueError(
                f"refusing automatic pin edit: unresolved/forwarded pin {ub['pin'][:12]} in {ub['file']} "
                f"cannot be proved disjoint from moved target(s) {hit_objs}; use live export-kernels and update pins manually"
            )
    for lost in scan.get("unrecognized_sequences") or ():
        hit_objs = sorted(set(lost["objects"]) & all_moved)
        if hit_objs:
            raise ValueError(
                f"refusing automatic pin edit: the digest {lost['const']} over a kernel sequence was not recognized in {lost['file']}, "
                f"and {hit_objs} was in it; update tools/rapid_lib/sequences.py to the engine, or update pins manually"
            )


def plan_pin_edits(worktree, scan, target_new_pins, *, moved_targets=None):
    """Validate and plan exact-site Rust pin replacements before writing any file (#1452)."""
    wt = Path(worktree).resolve()
    refuse_uncertain_pins(scan, set(target_new_pins) | set(moved_targets or ()))

    file_cache = {}
    planned = []
    by_span = {}
    for target, new_pin in sorted(target_new_pins.items()):
        if not HEX96_RE.fullmatch(new_pin):
            raise ValueError(f"invalid replacement pin for {target}: {new_pin!r}")
        for site in scan["obj_to_sites"].get(target, ()):
            rel = site["file"]
            if rel not in file_cache:
                file_cache[rel] = (wt / rel).read_text(encoding="utf-8", errors="replace")
            text = file_cache[rel]
            start, end = site["start"], site["end"]
            expected = f'"{site["pin"]}"'
            actual = text[start:end]
            if actual != expected:
                raise ValueError(
                    f"preflight pin slice mismatch in {rel} for {target}: expected {expected}, found {actual!r}"
                )
            if site["pin"] == new_pin:
                continue
            key = (rel, start, end)
            prev = by_span.get(key)
            if prev is not None and prev["new_pin"] != new_pin:
                raise ValueError(
                    f"conflicting pin edits at {rel}[{start}:{end}]: "
                    f"{prev['target']} ({prev['new_pin'][:12]}) vs {target} ({new_pin[:12]})"
                )
            if prev is None:
                edit = {
                    "target": target,
                    "file": rel,
                    "start": start,
                    "end": end,
                    "old_pin": site["pin"],
                    "new_pin": new_pin,
                }
                by_span[key] = edit
                planned.append(edit)

    # Verify zero partial overlaps between planned edits in the same file.
    by_file = {}
    for edit in planned:
        by_file.setdefault(edit["file"], []).append(edit)
    for rel, edits in by_file.items():
        edits.sort(key=lambda e: (e["start"], e["end"]))
        for a, b in zip(edits, edits[1:]):
            if b["start"] < a["end"]:
                raise ValueError(f"overlapping pin edit spans in {rel}: {a['target']} vs {b['target']}")

    # Verify no planned edit touches any site bound to an unmoved object.
    for obj, sites in scan["obj_to_sites"].items():
        if obj in target_new_pins:
            continue
        for site in sites:
            for edit in by_file.get(site["file"], ()):
                if edit["start"] < site["end"] and site["start"] < edit["end"]:
                    raise ValueError(
                        f"preflight refused edit for {edit['target']} in {site['file']}: "
                        f"overlaps unmoved object {obj} binding"
                    )
    return planned


def _apply_pin_edits(worktree, planned):
    """Apply preflighted exact-site pin edits atomically in reverse offset order per file."""
    wt = Path(worktree).resolve()
    by_file = {}
    for edit in planned:
        by_file.setdefault(edit["file"], []).append(edit)
    updated_files = []
    for rel in sorted(by_file):
        p = wt / rel
        text = p.read_text(encoding="utf-8", errors="replace")
        edits = sorted(by_file[rel], key=lambda e: e["start"], reverse=True)
        for edit in edits:
            expected = f'"{edit["old_pin"]}"'
            actual = text[edit["start"]:edit["end"]]
            if actual != expected:
                raise ValueError(f"pin slice changed before write in {rel}: expected {expected}, found {actual!r}")
            text = text[:edit["start"]] + f'"{edit["new_pin"]}"' + text[edit["end"]:]
        _atomic_write(p, text)
        updated_files.append(rel)
    return updated_files


def _stage_kernels_for_sibling_build(wt, planned_sources, tmp_root):
    """Copy worktree kernels/ into tmp_root and overlay winning sources without touching wt."""
    dst_kernels = Path(tmp_root) / "kernels"
    shutil.copytree(
        Path(wt) / "kernels",
        dst_kernels,
        ignore=shutil.ignore_patterns("obj", "build", "*.o", "*.log", "sim"),
    )
    for canonical_src, info in planned_sources.items():
        shutil.copy2(info["source"], dst_kernels / "tpc" / canonical_src)


def promote_try(ledger_path, selector, worktree, *, compiler=None, force=False, session_id=""):
    """Copy winning .c or .s sources into worktree, update exact Rust .text pin sites + direct_sources.txt, and list affected families (#1407)."""
    ledger = find_ledger(ledger_path)
    entry = lookup_try(ledger, selector)
    items = verified_kernels(entry, force=force, require_sources=True)
    wt = Path(worktree).resolve()
    scan = scan_engine_pins(wt)
    obj_to_source = scan["obj_to_source"]
    source_to_objs = scan["source_to_objs"]
    obj_to_sites = scan["obj_to_sites"]
    obj_to_pins = scan["obj_to_pins"]

    # Check source consistency before building siblings or writing anything to the worktree.
    planned_sources = {}
    for k in items:
        target = k["target"]
        canonical_src = obj_to_source.get(target)
        if not canonical_src:
            raise ValueError(f"target {target} is not listed in {wt / 'kernels/tpc/direct_sources.txt'}")
        if k["source"].suffix != Path(canonical_src).suffix:
            raise ValueError(
                f"{target} is built from {canonical_src} and the winning source is {k['source'].name}. "
                f"Promote does not change the language of a kernel. Add the source as kernels/tpc/{Path(target).stem}"
                f"{k['source'].suffix}, change the rule of {target} in kernels/tpc/kernels.mk, then update its Rust pin "
                f"to {k['text_sha384']} and refresh direct_sources.txt with the direct_kernel_sources test"
            )
        if k["source"].suffix == ".s":
            # --force does not lift this. The pin check of the engine refuses such an object after the promotion.
            gap = kernels.source_gap(Path(k["object"]).read_bytes(), k["source"].read_bytes())
            if gap:
                raise ValueError(
                    f"refusing to promote {target}: {gap} ({k['source'].name}). The source must end with .section .source and "
                    f'.incbin "{canonical_src}", and the try must have run with exactly this file'
                )
        prev = planned_sources.get(canonical_src)
        if prev is not None and prev["source_sha256"] != k["source_sha256"]:
            raise ValueError(
                f"conflicting source versions for {canonical_src}: "
                f"{prev['target']} ({prev['source_sha256'][:12]}) vs {target} ({k['source_sha256'][:12]})"
            )
        planned_sources[canonical_src] = {
            "target": target,
            "source": k["source"],
            "source_sha256": k["source_sha256"],
        }

    warnings = []
    promoted_targets = {k["target"] for k in items}
    target_new_pins = {}
    promoted_records = []

    for k in items:
        target = k["target"]
        new_pin = k["text_sha384"]
        canonical_src = obj_to_source[target]
        if k["defines"]:
            warnings.append(
                f"{target} was compiled with extra defines {' '.join(k['defines'])}; "
                "ensure kernels/Makefile builds with the same flags before staging"
            )
        sites = obj_to_sites.get(target, [])
        old_pins = obj_to_pins.get(target, [])
        affected_eng = sorted({s["engine_rel"] for s in sites})
        families = sorted({family_for_engine_rel(f) for f in affected_eng})
        if not sites:
            warnings.append(f"could not locate existing Rust pin for {target}; update its 96-hex pin manually")
        else:
            target_new_pins[target] = new_pin
        promoted_records.append({
            "target": target,
            "canonical_source": f"kernels/tpc/{canonical_src}",
            "old_pins": old_pins,
            "new_pin": new_pin,
            "text_bytes": k["text_bytes"],
            "families": families,
            "pin_files": [f"gaudium/src/engine/{f}" for f in affected_eng],
            "updated_files": [],
        })

    # Rebuild any sibling .o targets in an isolated temp tree before mutating the worktree.
    sibling_records = []
    have_compiler = bool(compiler) or bool(shutil.which("tpc-clang"))
    sibling_list = [
        (canonical_src, sib)
        for canonical_src in sorted(planned_sources)
        for sib in source_to_objs.get(canonical_src, ())
        if sib not in promoted_targets
    ]
    if sibling_list:
        if have_compiler and any(obj_to_sites.get(sib) for _, sib in sibling_list):
            with tempfile.TemporaryDirectory(prefix="rapid-promote-sib-") as tmp:
                _stage_kernels_for_sibling_build(wt, planned_sources, tmp)
                tmp_root = Path(tmp)
                for canonical_src, sib in sibling_list:
                    sites = obj_to_sites.get(sib, [])
                    sib_eng = sorted({s["engine_rel"] for s in sites})
                    sib_families = sorted({family_for_engine_rel(f) for f in sib_eng})
                    rec = {
                        "target": sib,
                        "canonical_source": f"kernels/tpc/{canonical_src}",
                        "families": sib_families,
                        "pin_files": [f"gaudium/src/engine/{f}" for f in sib_eng],
                        "updated": False,
                        "new_pin": None,
                        "updated_files": [],
                    }
                    if sites:
                        try:
                            _, cmd = kernels.command(tmp_root, sib)
                            sib_obj = tmp_root / sib
                            sib_new_pin = kernels.compile_one(compiler, tmp_root, cmd, sib_obj)
                            target_new_pins[sib] = sib_new_pin
                            rec["updated"] = True
                            rec["new_pin"] = sib_new_pin
                        except (ValueError, OSError, Exception) as exc:
                            warnings.append(
                                f"sibling object {sib} (from {canonical_src}, families: {', '.join(sib_families) or 'unknown'}) "
                                f"could not be rebuilt automatically ({exc}); rebuild kernels and update its pin"
                            )
                    else:
                        warnings.append(
                            f"sibling object {sib} also builds from {canonical_src} "
                            f"(families: {', '.join(sib_families) or 'unknown'}) — rebuild kernels and update its pin"
                        )
                    sibling_records.append(rec)
        else:
            for canonical_src, sib in sibling_list:
                sites = obj_to_sites.get(sib, [])
                sib_eng = sorted({s["engine_rel"] for s in sites})
                sib_families = sorted({family_for_engine_rel(f) for f in sib_eng})
                sibling_records.append({
                    "target": sib,
                    "canonical_source": f"kernels/tpc/{canonical_src}",
                    "families": sib_families,
                    "pin_files": [f"gaudium/src/engine/{f}" for f in sib_eng],
                    "updated": False,
                    "new_pin": None,
                    "updated_files": [],
                })
                warnings.append(
                    f"sibling object {sib} also builds from {canonical_src} "
                    f"(families: {', '.join(sib_families) or 'unknown'}) — rebuild kernels and update its pin"
                )

    # Preflight EVERY proposed Rust edit (including every sibling sharing an edited source)
    # and the full direct_sources.txt manifest BEFORE modifying any file (#1452, #1458).
    all_affected_targets = set(promoted_targets) | {sib for _, sib in sibling_list}
    planned_edits = plan_pin_edits(wt, scan, target_new_pins, moved_targets=all_affected_targets)
    direct_sources_body = plan_direct_sources(wt, planned_sources)

    # A digest over a whole sequence is no pin to replace. A sibling that was not rebuilt may have moved too.
    moved = {t for t in all_affected_targets if t not in target_new_pins or obj_to_pins[t] != [target_new_pins[t]]}
    sequence_reviews = sequences.reviews(scan, moved, sequence_members(wt, scan))

    # Apply edits only after all preflight checks pass.
    copied_sources = []
    for canonical_src, info in sorted(planned_sources.items()):
        dest = wt / "kernels/tpc" / canonical_src
        shutil.copy2(info["source"], dest)
        copied_sources.append(f"kernels/tpc/{canonical_src}")

    updated_rust_files = _apply_pin_edits(wt, planned_edits)
    updated_by_target = {}
    for edit in planned_edits:
        updated_by_target.setdefault(edit["target"], set()).add(edit["file"])
    for rec in promoted_records:
        rec["updated_files"] = sorted(updated_by_target.get(rec["target"], ()))
    for rec in sibling_records:
        rec["updated_files"] = sorted(updated_by_target.get(rec["target"], ()))

    _atomic_write(wt / "kernels/tpc/direct_sources.txt", direct_sources_body)
    sid = session_id or str(entry.get("session") or ledger.parent.name)
    all_families = sorted({
        fam
        for r in (*promoted_records, *sibling_records)
        for fam in r["families"]
    })
    return {
        "ok": True,
        "session": sid,
        "seq": entry.get("seq"),
        "id": entry.get("id"),
        "worktree": str(wt),
        "worktree_name": wt.name,
        "copied_sources": copied_sources,
        "updated_rust_files": updated_rust_files,
        "direct_sources_updated": "kernels/tpc/direct_sources.txt",
        "kernels": promoted_records,
        "siblings": sibling_records,
        "affected_families": all_families,
        "sequence_reviews": sequence_reviews,
        "warnings": warnings,
        "next_commands": next_commands_for_worktree(wt.name, all_families, sequence_reviews),
    }


def next_commands_for_worktree(wt_name, affected_families=(), sequence_reviews=()):
    """Return concrete shell steps to verify and land a promoted kernel worktree."""
    extra_fam = [f for f in affected_families if f != "nemochonk"]
    fam_note = (
        f"Also verify token equality on shared families: {', '.join(extra_fam)}."
        if extra_fam else "All promoted kernels are NemoChonk-only."
    )
    return [
        *(f"0. Before the build: {sequences.review_text(r)}." for r in sequence_reviews),
        f"1. Rebuild kernels and stage the worktree binary (never lay live .o files over an existing release's --kernels): g2r stage {wt_name} --quick (or rebuild kernels + tools/rattle/native)",
        f"2. Run full-model token verification against control in every format that loads these kernels (FP8 and BF16, without and with drafts). {fam_note}",
        f"3. Commit on a branch, open an issue and draft PR (AGENTS.md §9).",
        f"4. Run the full-model AGENTS.md §5 ladder (8K, 32K, 64K, 128K, 250K, and model max) in both orders (control vs candidate).",
        f"5. Run exact-head host and native verification (cargo test --locked, tools/check-native, tools/hygiene.sh, or g2r test {wt_name} --commit && g2r native-check {wt_name}).",
        f"6. Obtain review and merge once all checks pass.",
    ]


def format_promote_report(rep):
    """Render a concise terminal summary of promote_try()."""
    lines = [
        f"Promoted try `{rep['id']}` (seq {rep['seq']}) from {rep['session']} into {rep['worktree']}",
        f"  Copied sources: {', '.join(rep['copied_sources'])}",
        f"  Updated Rust pin files ({len(rep['updated_rust_files'])}): "
        + (", ".join(rep["updated_rust_files"]) or "none"),
        f"  Updated {rep['direct_sources_updated']}",
        "  Pinned by model families:",
    ]
    for k in rep["kernels"]:
        fams = ", ".join(k["families"]) or "none found"
        lines.append(
            f"    - {k['target']} ({k['text_bytes']:,} B, pin {k['new_pin'][:12]}): "
            f"{len(k['families'])} family/module(s) — {fams}"
        )
    if rep["siblings"]:
        lines.append("  Sibling objects sharing the edited source:")
        for s in rep["siblings"]:
            state = f"updated pin {s['new_pin'][:12]}" if s["updated"] else "NEEDS REBUILD + PIN UPDATE"
            fams = ", ".join(s["families"]) or "unknown"
            lines.append(f"    - {s['target']} ({s['canonical_source']}): {state} ({fams})")
    for r in rep["sequence_reviews"]:
        lines.append(f"  REVIEW BY HAND: {r['const']} in {r['file']} ({', '.join(r['targets'])}). See step 0")
    for w in rep["warnings"]:
        lines.append(f"  WARN: {w}")
    lines.append("  Next steps to main:")
    for cmd in rep["next_commands"]:
        lines.append(f"    {cmd}")
    return "\n".join(lines)


def promotion_steps_markdown(leaders, session_id="<SID>"):
    """Render the concrete winner-to-main promotion path for live-top20.md and live stop (#1407)."""
    if not leaders:
        return ""
    lead = leaders[0]
    sid = session_id or lead.get("session") or "<SID>"
    seq = lead.get("seq")
    sel = str(seq) if seq is not None else str(lead.get("id") or "<seq>")
    cid = str(lead.get("id") or sel)
    phase = str(lead.get("phase") or "prefill")
    prefix = int(lead.get("prefix", 0) or 0)
    rows = int(lead.get("rows", 1024) or 1024)
    has_kernels = bool(lead.get("kernels")) or "kernel=" in str(lead.get("change") or "")
    lines = [
        "## Next Steps: Lead Confirmed Win(s) to `main`",
        "",
        "Above-drift exact leader(s): "
        + ", ".join(
            f"`{r.get('id')}` (seq={r.get('seq', '?')}, {float(r.get('delta_pct', 0.0)):+.2f}% wall, "
            f"{float(r.get('compute_delta_pct', 0.0)):+.2f}% compute)"
            for r in leaders[:5]
        ),
        "",
        "1. **Confirm twice with a fresh control** (reversed order + held-out prompt):",
        f"   - `tools/rapid live control {sid}`",
        f"   - `tools/rapid live try {sid} --id {cid}-r1 ... --force --force-control`",
        f"   - Switch to a held-out prompt (`tools/rapid live workload {sid} {phase} --prefix {prefix} --rows {rows} --prompt-path <heldout.txt>`) and repeat.",
    ]
    if has_kernels:
        lines.extend([
            "2. **Export & promote winning kernels into a clean worktree** (live `.o` files cannot be laid over `--kernels` of a finished release; the engine refuses any `.text` pin mismatch):",
            f"   - `tools/rapid live export-kernels {sid} {sel} <export-dir>`",
            f"   - `tools/rapid live promote {sid} {sel} <worktree>`",
            "3. **Build staged release & check full-model token equality** in every format that loads the changed kernels (FP8 and BF16, without and with drafts):",
            "   - `g2r stage <worktree> --quick`",
        ])
    else:
        lines.extend([
            "2. **Implement the winning schedule/switch in a clean worktree** and build a staged binary (`g2r stage <worktree> --quick`).",
            "3. **Check full-model token equality** against control in every affected format (without and with drafts).",
        ])
    lines.extend([
        "4. **Open an issue and draft PR** on the worktree branch (`AGENTS.md` §9).",
        "5. **Run the full-model `AGENTS.md` §5 ladder** (`8K`, `32K`, `64K`, `128K`, `250K`, and model max) in both orders (control vs candidate).",
        "6. **Run the host and native suite** (`cargo test --locked`, `tools/check-native`, `tools/hygiene.sh`), obtain review, and merge.",
    ])
    return "\n".join(lines)
