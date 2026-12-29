"""Shared OpenRattle BEP, verdict sibling, standalone theorem, and prove-mode checkers.

Reused by both `tools/rattle/prove` and `tools/rattle/verify` so that library theorems,
proved standalone verdict binaries, and proved test runs are checked by the same fail-closed
rules and kept strictly separate in reports.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shlex
import sys
import tempfile
from pathlib import Path
from typing import Any
from urllib.parse import unquote, urlparse

from theorem import logic_axioms, parse_checked_library_proof, parse_theorem

EXPECTED_COMPILER_LABEL = "@rattle//:bootstrapped"
PROVE_MODES = ("library", "program", "test")
SCHEMA_VERSION = 3
HEX64_RE = re.compile(r"^[0-9a-f]{64}$")

# Closed allowlist of (link_mode, proof_status) claims. Each names the ELF layouts it allows, the
# sibling file that must be byte-identical to the executable, and the siblings that contradict it.
PROVENANCE_RULES: dict[tuple[str, str], dict[str, Any]] = {
    ("rattle link --unproved --image", "unproved_mixed_host_link"): {
        "allowed_layouts": {"joined_rattle_image"},
        "allowed_asm_selections": {"reference_body_only"},
        "joined_image": True,
        "identical_sibling": None,
        "forbidden_siblings": (".verdict", ".verdict.axioms", ".unproved"),
    },
    ("rattle build --unproved", "skipped_proof_binary"): {
        "allowed_layouts": {"no_rattle_sections", "rattle_sections_without_imports"},
        "allowed_asm_selections": {"reference_body_only"},
        "joined_image": False,
        "identical_sibling": ".unproved",
        "forbidden_siblings": (".verdict", ".verdict.axioms", ".unjoined"),
    },
    ("rattle verdict", "proved_verdict_binary"): {
        "allowed_layouts": {"no_rattle_sections", "rattle_sections_without_imports"},
        "allowed_asm_selections": {"verified_x86_64_v3_asm", "reference_body_only"},
        "joined_image": False,
        "identical_sibling": ".verdict",
        "forbidden_siblings": (".unproved", ".unjoined"),
    },
}
PROVENANCE_RULES[("rattle build --unproved (proved = False)", "skipped_proof_binary")] = (
    PROVENANCE_RULES[("rattle build --unproved", "skipped_proof_binary")]
)

_TEST_OK_RE = re.compile(r"^ok      (\S+)$")
_TEST_FAILED_RE = re.compile(r"^FAILED  (\S+): ")
_TEST_IGNORED_RE = re.compile(r"^ignored (\S+)$")
_TEST_SUMMARY_RE = re.compile(r"^(\d+) passed, (\d+) failed$")
_TEST_OUTPUT_HEADER_RE = re.compile(r"^==================== Test output for (\S+):$")
_TEST_OUTPUT_END_LINE = "=" * 80
_COMPILER_FLAG_PREFIXES = (
    "--@rattle//bazel:rattle=",
    "--@@rattle+//bazel:rattle=",
)
_COMPILER_FLAG_NAMES = (
    "--@rattle//bazel:rattle",
    "--@@rattle+//bazel:rattle",
)


def _extract_command_line_flags(
    tokens: list[str],
    compiler_flags: list[str],
    output_group_flags: list[str],
    all_flags: list[str],
) -> None:
    """Extract compiler, output_groups, and build-control flags from a Bazel argv list."""
    i = 0
    while i < len(tokens):
        opt = tokens[i]
        if not isinstance(opt, str):
            i += 1
            continue
        all_flags.append(opt)
        matched_compiler = False
        for prefix in _COMPILER_FLAG_PREFIXES:
            if opt.startswith(prefix):
                compiler_flags.append(opt.split("=", 1)[1])
                matched_compiler = True
                break
        if not matched_compiler and opt in _COMPILER_FLAG_NAMES and i + 1 < len(tokens):
            nxt = tokens[i + 1]
            if isinstance(nxt, str):
                compiler_flags.append(nxt)
            i += 2
            continue
        if opt.startswith("--output_groups="):
            output_group_flags.append(opt.split("=", 1)[1])
        elif opt == "--output_groups" and i + 1 < len(tokens):
            nxt = tokens[i + 1]
            if isinstance(nxt, str):
                output_group_flags.append(nxt)
            i += 2
            continue
        i += 1


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_workspace_inputs(root: Path, *, include_c: bool = False) -> str:
    h = hashlib.sha256()
    exts = {".rt", ".rs", ".antt", ".bzl", ".bazel"} | ({".c", ".h"} if include_c else set())
    names = {
        "BUILD.bazel",
        "MODULE.bazel",
        "MODULE.bazel.lock",
        "BUILD",
        "WORKSPACE",
        "WORKSPACE.bazel",
        ".bazelrc",
        ".bazelversion",
    }
    bazel_convenience = {
        "bazel-bin",
        "bazel-out",
        "bazel-testlogs",
        f"bazel-{root.resolve().name}",
    }
    files: list[Path] = []
    for p in root.rglob("*"):
        if not p.is_file():
            continue
        rel = p.relative_to(root)
        if ".git" in rel.parts:
            continue
        if rel.parts[0] in bazel_convenience and (root / rel.parts[0]).is_symlink():
            continue
        if p.suffix in exts or p.name in names:
            files.append(rel)
    files.sort()
    for rel in files:
        digest = sha256_file(root / rel)
        h.update(f"{digest}  {rel.as_posix()}\n".encode("utf-8"))
    return h.hexdigest()


def normalize_label(label: str) -> str:
    lbl = label.strip()
    if lbl.startswith("@@//"):
        lbl = lbl[2:]
    elif lbl.startswith("@//"):
        lbl = lbl[1:]
    if ":" not in lbl and lbl.startswith("//"):
        pkg = lbl[2:]
        if pkg:
            lbl = f"//{pkg}:{pkg.rsplit('/', 1)[-1]}"
    return lbl


def target_pkg_and_name(label: str) -> tuple[str, str]:
    norm = normalize_label(label)
    if not norm.startswith("//") or ":" not in norm:
        raise ValueError(f"unsupported target label format: {label!r}")
    pkg, name = norm[2:].split(":", 1)
    if not name:
        raise ValueError(f"unsupported target label format: {label!r}")
    return pkg, name


def crate_name_for_target(target_name: str) -> str:
    """Match OpenRattle `proofs.bzl:crate_name`: helper targets add a dot suffix."""
    return target_name.partition(".")[0]


def identifier_for_target(target_name: str) -> str:
    """Match OpenRattle `rules.bzl:_identifier`: dots become underscores."""
    return target_name.replace(".", "_")


def uri_to_path(uri: str) -> Path | None:
    if not uri:
        return None
    if uri.startswith("file://"):
        return Path(unquote(urlparse(uri).path))
    if uri.startswith("/"):
        return Path(uri)
    return None


def _record_bep_file_meta(
    registry: dict[Path, dict[str, Any]],
    entry: dict[str, Any],
    source: str,
) -> Path | None:
    """Record a Bazel BEP File's optional sha256 digest and byte length, flagging conflicts."""
    if not isinstance(entry, dict):
        return None
    path = uri_to_path(entry.get("uri", ""))
    if path is None:
        return None
    key = path.resolve()
    raw_digest = entry.get("digest")
    digest: str | None = None
    digest_invalid = False
    if isinstance(raw_digest, str) and raw_digest:
        if HEX64_RE.match(raw_digest):
            digest = raw_digest
        else:
            digest_invalid = True
    raw_length = entry.get("length")
    length: int | None = None
    length_invalid = False
    if raw_length is not None and raw_length != "":
        try:
            parsed_len = int(raw_length)
            if parsed_len < 0:
                length_invalid = True
            else:
                length = parsed_len
        except (TypeError, ValueError):
            length_invalid = True

    rec = registry.setdefault(
        key,
        {
            "digest": None,
            "length": None,
            "sources": [],
            "conflicts": [],
        },
    )
    if source not in rec["sources"]:
        rec["sources"].append(source)
    if digest_invalid:
        rec["conflicts"].append(f"invalid BEP digest {raw_digest!r} from {source}")
    elif digest is not None:
        if rec["digest"] is not None and rec["digest"] != digest:
            rec["conflicts"].append(
                f"conflicting BEP digests for {path.name}: {rec['digest']} vs {digest}"
            )
        else:
            rec["digest"] = digest
    if length_invalid:
        rec["conflicts"].append(f"invalid BEP length {raw_length!r} from {source}")
    elif length is not None:
        if rec["length"] is not None and rec["length"] != length:
            rec["conflicts"].append(
                f"conflicting BEP lengths for {path.name}: {rec['length']} vs {length}"
            )
        else:
            rec["length"] = length
    return path


def check_bep_file_binding(
    path: Path,
    bep_info: dict[str, Any],
    label: str,
    *,
    actual_sha256: str | None = None,
    actual_size: int | None = None,
    require_bep_digest: bool = False,
    secondary_binding: str | None = None,
) -> dict[str, Any]:
    """Bind an on-disk artifact to any digest/length recorded for it in BEP."""
    if actual_sha256 is None or actual_size is None:
        if not path.is_file():
            raise RuntimeError(f"{label}: expected artifact {path.name} is missing")
        raw = path.read_bytes()
        actual_size = len(raw)
        actual_sha = sha256_bytes(raw)
    else:
        actual_sha = actual_sha256
    meta = bep_info.get("file_metadata", {}).get(path.resolve())
    exp_len: int | None = None
    exp_digest: str | None = None
    if meta is not None:
        if meta.get("conflicts"):
            raise RuntimeError(f"{label}: {'; '.join(meta['conflicts'])}")
        exp_len = meta.get("length")
        if exp_len is not None and actual_size != exp_len:
            raise RuntimeError(
                f"{label}: on-disk {path.name} size {actual_size} does not match BEP length {exp_len} "
                "(artifact may have been modified after Bazel exited)"
            )
        exp_digest = meta.get("digest")
        if exp_digest is not None and actual_sha != exp_digest:
            raise RuntimeError(
                f"{label}: on-disk {path.name} sha256 {actual_sha} does not match BEP digest "
                f"{exp_digest} (artifact may have been modified after Bazel exited)"
            )
    bep_digest_verified = exp_digest is not None
    bep_length_verified = exp_len is not None
    if require_bep_digest and (not bep_digest_verified or not bep_length_verified):
        raise RuntimeError(
            f"{label}: BEP did not record required digest and length for {path.name}; "
            "cannot bind primary target output to this Bazel invocation"
        )
    if bep_digest_verified:
        binding_mechanism = "bep_digest"
        invocation_bound = True
    elif secondary_binding is not None:
        binding_mechanism = secondary_binding
        invocation_bound = True
    else:
        binding_mechanism = "on_disk_checked_no_bep_digest"
        invocation_bound = False
    return {
        "bep_digest_verified": bep_digest_verified,
        "bep_length_verified": bep_length_verified,
        "invocation_bound": invocation_bound,
        "binding_mechanism": binding_mechanism,
    }


def parse_bep_file(bep_path: Path, want_label: str) -> dict[str, Any]:
    """Parse Bazel --build_event_json_file for target outputs, flags, actions, and test events."""
    events: list[dict[str, Any]] = []
    for raw in bep_path.read_text(encoding="utf-8", errors="replace").splitlines():
        raw = raw.strip()
        if not raw:
            continue
        events.append(json.loads(raw))

    named_sets: dict[str, dict[str, Any]] = {}
    file_metadata: dict[Path, dict[str, Any]] = {}
    target_configured_events: list[dict[str, Any]] = []
    target_completed_events: list[dict[str, Any]] = []
    compiler_flags_by_source: dict[str, list[str]] = {}
    output_group_flags: list[str] = []
    cmd_line_flags: list[str] = []
    failed_actions: list[dict[str, Any]] = []
    executed_actions: list[dict[str, Any]] = []
    test_results: list[dict[str, Any]] = []
    test_summaries: list[dict[str, Any]] = []
    build_finished: dict[str, Any] | None = None
    runner_counts: dict[str, int] | None = None
    want_norm = normalize_label(want_label)

    for ev in events:
        ev_id = ev.get("id", {})
        if "namedSet" in ev_id and "namedSetOfFiles" in ev:
            named_sets[ev_id["namedSet"]["id"]] = ev["namedSetOfFiles"]
            for f in ev["namedSetOfFiles"].get("files", []):
                _record_bep_file_meta(file_metadata, f, "namedSetOfFiles")
        if "unstructuredCommandLine" in ev:
            args = ev["unstructuredCommandLine"].get("args", [])
            if isinstance(args, list):
                _extract_command_line_flags(
                    args,
                    compiler_flags_by_source.setdefault("unstructuredCommandLine", []),
                    output_group_flags,
                    cmd_line_flags,
                )
        if "optionsParsed" in ev:
            for field in ("cmdLine", "explicitCmdLine"):
                opts = ev["optionsParsed"].get(field, [])
                if isinstance(opts, list) and opts:
                    _extract_command_line_flags(
                        opts,
                        compiler_flags_by_source.setdefault(f"optionsParsed:{field}", []),
                        output_group_flags,
                        cmd_line_flags,
                    )
        if "structuredCommandLine" in ev:
            scl = ev["structuredCommandLine"]
            label = scl.get("commandLineLabel") or ev_id.get("structuredCommandLine", {}).get(
                "commandLineLabel", ""
            )
            if label in ("", "original", "canonical"):
                tokens: list[str] = []
                for sec in scl.get("sections", []):
                    for opt in sec.get("optionList", {}).get("option", []):
                        cf = opt.get("combinedForm")
                        if isinstance(cf, str) and cf:
                            tokens.append(cf)
                    for chunk in sec.get("chunkList", {}).get("chunk", []):
                        if isinstance(chunk, str) and chunk:
                            tokens.append(chunk)
                _extract_command_line_flags(
                    tokens,
                    compiler_flags_by_source.setdefault(f"structuredCommandLine:{label or 'default'}", []),
                    output_group_flags,
                    cmd_line_flags,
                )
        if "targetConfigured" in ev_id and "configured" in ev:
            lbl = normalize_label(ev_id["targetConfigured"].get("label", ""))
            if lbl == want_norm:
                target_configured_events.append(ev["configured"])
        if "targetCompleted" in ev_id and "completed" in ev:
            lbl = normalize_label(ev_id["targetCompleted"].get("label", ""))
            if lbl == want_norm:
                target_completed_events.append(ev["completed"])
                for f in ev["completed"].get("importantOutput", []):
                    _record_bep_file_meta(file_metadata, f, "targetCompleted.importantOutput")
        if "action" in ev:
            act = ev["action"]
            stderr_obj = act.get("stderr", {}) if isinstance(act.get("stderr"), dict) else {}
            stdout_obj = act.get("stdout", {}) if isinstance(act.get("stdout"), dict) else {}
            act_info = {
                "type": act.get("type", ""),
                "label": normalize_label(act.get("label", "")),
                "success": bool(act.get("success", False)),
                "exit_code": act.get("exitCode", 0),
                "stderr_uri": stderr_obj.get("uri", ""),
                "stderr_contents": stderr_obj.get("contents", ""),
                "stdout_uri": stdout_obj.get("uri", ""),
            }
            if act_info["success"] and isinstance(act.get("primaryOutput"), dict):
                _record_bep_file_meta(
                    file_metadata, act["primaryOutput"], f"action:{act_info['type'] or 'unknown'}"
                )
            executed_actions.append(act_info)
            if not act_info["success"]:
                failed_actions.append(act_info)
        if "testResult" in ev_id and "testResult" in ev:
            lbl = normalize_label(ev_id["testResult"].get("label", ""))
            if lbl == want_norm:
                tr = ev["testResult"]
                outputs: dict[str, Path] = {}
                output_digests: dict[str, str] = {}
                for item in tr.get("testActionOutput", []):
                    name = item.get("name", "")
                    path = _record_bep_file_meta(file_metadata, item, "testResult.testActionOutput")
                    if name and path is not None:
                        outputs[name] = path
                        digest = item.get("digest", "")
                        if isinstance(digest, str) and digest:
                            output_digests[name] = digest
                exec_info = tr.get("executionInfo", {})
                cached_remotely = (
                    bool(exec_info.get("cachedRemotely", False))
                    if isinstance(exec_info, dict)
                    else False
                )
                test_results.append(
                    {
                        "run": ev_id["testResult"].get("run"),
                        "shard": ev_id["testResult"].get("shard"),
                        "attempt": ev_id["testResult"].get("attempt"),
                        "status": tr.get("status", ""),
                        "cached_locally": bool(tr.get("cachedLocally", False)),
                        "cached_remotely": cached_remotely,
                        "outputs": outputs,
                        "output_digests": output_digests,
                    }
                )
        if "testSummary" in ev_id and "testSummary" in ev:
            lbl = normalize_label(ev_id["testSummary"].get("label", ""))
            if lbl == want_norm:
                ts = ev["testSummary"]
                passed_paths = [
                    p
                    for item in ts.get("passed", [])
                    if (p := _record_bep_file_meta(file_metadata, item, "testSummary.passed")) is not None
                ]
                failed_paths = [
                    p
                    for item in ts.get("failed", [])
                    if (p := _record_bep_file_meta(file_metadata, item, "testSummary.failed")) is not None
                ]
                test_summaries.append(
                    {
                        "overall_status": ts.get("overallStatus", ""),
                        "total_run_count": ts.get("totalRunCount", 0),
                        "run_count": ts.get("runCount", 0),
                        "attempt_count": ts.get("attemptCount", 0),
                        "passed": passed_paths,
                        "failed": failed_paths,
                    }
                )
        if "buildFinished" in ev_id and "finished" in ev:
            fin = ev["finished"]
            exit_info = fin.get("exitCode", {})
            build_finished = {
                "overall_success": bool(fin.get("overallSuccess", False)),
                "exit_code": exit_info.get("code") if isinstance(exit_info, dict) else None,
            }
        if "buildMetrics" in ev:
            action_summary = ev["buildMetrics"].get("actionSummary", {})
            if isinstance(action_summary, dict) and isinstance(action_summary.get("runnerCount"), list):
                counts: dict[str, int] = {}
                for entry in action_summary["runnerCount"]:
                    if isinstance(entry, dict) and isinstance(entry.get("name"), str):
                        counts[entry["name"]] = int(entry.get("count", 0))
                runner_counts = counts

    def collect_fileset(set_id: str, seen: set[str]) -> list[Path]:
        if set_id in seen or set_id not in named_sets:
            return []
        seen.add(set_id)
        node = named_sets[set_id]
        out: list[Path] = []
        for f in node.get("files", []):
            p = uri_to_path(f.get("uri", ""))
            if p is not None:
                out.append(p)
        for child in node.get("fileSets", []):
            cid = child.get("id")
            if cid:
                out.extend(collect_fileset(cid, seen))
        return out

    target_files: list[Path] = []
    for completed in target_completed_events:
        for f in completed.get("importantOutput", []):
            p = uri_to_path(f.get("uri", ""))
            if p is not None:
                target_files.append(p)
        seen: set[str] = set()
        for og in completed.get("outputGroup", []):
            for fs in og.get("fileSets", []):
                fid = fs.get("id")
                if fid:
                    target_files.extend(collect_fileset(fid, seen))

    compiler_flags = [
        vals[-1]
        for vals in compiler_flags_by_source.values()
        if vals
    ]
    target_kinds = sorted(
        {cfg["targetKind"] for cfg in target_configured_events if isinstance(cfg.get("targetKind"), str)}
    )
    return {
        "target_configured": bool(target_configured_events),
        "target_kind": target_kinds[0] if len(target_kinds) == 1 else None,
        "target_kinds": target_kinds,
        "target_completed": bool(target_completed_events),
        "target_success": bool(target_completed_events)
        and all(bool(ev.get("success", False)) for ev in target_completed_events),
        "target_files": list(dict.fromkeys(target_files)),
        "file_metadata": file_metadata,
        "compiler_flags": compiler_flags,
        "compiler_flags_by_source": {k: v for k, v in compiler_flags_by_source.items() if v},
        "output_group_flags": output_group_flags,
        "cmd_line_flags": cmd_line_flags,
        "executed_actions": executed_actions,
        "failed_actions": failed_actions,
        "test_results": test_results,
        "test_summary": test_summaries[0] if len(test_summaries) == 1 else None,
        "test_summaries": test_summaries,
        "build_finished": build_finished,
        "runner_counts": runner_counts,
        "disk_cache_hits": (
            runner_counts.get("disk cache hit", 0) if runner_counts is not None else None
        ),
    }


def select_exact_target_file(files: list[Path], target: str, filename: str) -> Path:
    pkg, _ = target_pkg_and_name(target)
    matches: list[Path] = []
    for p in files:
        if p.name != filename:
            continue
        posix = p.as_posix()
        if "/external/" in posix:
            continue
        if pkg:
            if not posix.endswith(f"/{pkg}/{filename}"):
                continue
        else:
            if not posix.endswith(f"/bin/{filename}"):
                continue
        matches.append(p)
    if len(matches) == 0:
        raise RuntimeError(f"target {target} produced no non-external {filename} in BEP")
    if len(matches) > 1:
        raise RuntimeError(f"ambiguous {filename} outputs for target {target}: {len(matches)}")
    return matches[0]


def resolve_bazel_bin_root(artifact_path: Path, target: str) -> Path:
    """Derive the Bazel `.../bin` output root from an exact target artifact path."""
    pkg, _ = target_pkg_and_name(target)
    root = artifact_path.parent
    if pkg:
        parts = [part for part in pkg.split("/") if part]
        for expected in reversed(parts):
            if root.name != expected:
                raise RuntimeError(
                    f"artifact {artifact_path} does not lie under package {pkg!r}"
                )
            root = root.parent
    if root.name != "bin":
        raise RuntimeError(f"artifact {artifact_path} does not lie under a Bazel bin directory")
    return root


def read_checked_logic_hashes(bin_root: Path) -> dict[str, Any]:
    """Read Bazel's generated `@rattle//bazel:logic.hashes` and refuse axioms or missing files."""
    path = bin_root / "external" / "rattle+" / "bazel" / "logic.hashes"
    if not path.is_file():
        raise RuntimeError(
            f"missing or empty checked logic list {path.relative_to(bin_root).as_posix()} "
            "under Bazel bin root; cannot verify theorem logic list"
        )
    data = path.read_bytes()
    if not data:
        raise RuntimeError(
            f"missing or empty checked logic list {path.relative_to(bin_root).as_posix()} "
            "under Bazel bin root; cannot verify theorem logic list"
        )
    axioms = logic_axioms(data, path.name)
    if axioms:
        raise RuntimeError(f"logic list {path.name} unexpectedly accepts axioms: {axioms}")
    return {
        "path": path,
        "source": "@rattle//bazel:logic.hashes",
        "sha256": sha256_bytes(data),
        "size": len(data),
    }


def check_bep_compiler_selection(
    bep_info: dict[str, Any], target: str, expected_compiler_label: str = EXPECTED_COMPILER_LABEL
) -> tuple[bool, list[str]]:
    """Require BEP to record the expected OpenRattle compiler label and refuse proof-skipping flags."""
    reasons: list[str] = []
    substituted = False
    flags = bep_info.get("compiler_flags") or []
    if not flags:
        reasons.append(
            f"BEP did not record --@rattle//bazel:rattle={expected_compiler_label} for {target}"
        )
    else:
        for got in flags:
            if got != expected_compiler_label:
                substituted = True
                reasons.append(
                    f"compiler label substituted for {target}: "
                    f"expected {expected_compiler_label}, got {got}"
                )
    if any("code" in og.split(",") for og in bep_info.get("output_group_flags", [])):
        reasons.append(f"refused --output_groups=code for {target} (skips proofs)")
    if any(
        flag == "--nobuild" or flag == "--build=false"
        for flag in bep_info.get("cmd_line_flags", [])
    ):
        reasons.append(f"refused --nobuild for {target} (skips building and proving)")
    return substituted, reasons


def scan_bazel_log_goals_and_errors(log_text: str) -> tuple[int, list[str], list[str]]:
    """Scan a Bazel build/test log for `error:` lines and OpenRattle open `goal` lines."""
    goals = 0
    errors: list[str] = []
    goal_lines: list[str] = []
    for line in log_text.splitlines():
        if m := re.match(r"error: (.*)", line):
            errors.append(m.group(1)[:200])
        if re.match(r"\s+goal ", line):
            goals += 1
            goal_lines.append("    " + line.strip()[:420])
    return goals, goal_lines, errors


def validate_bep_target_completion(
    bep_info: dict[str, Any],
    target: str,
    *,
    expected_rule_kind: str | None = None,
    expected_compiler_label: str = EXPECTED_COMPILER_LABEL,
) -> tuple[bool, list[str]]:
    """Validate BEP completion, zero failed actions, buildFinished, compiler selection, and rule kind."""
    reasons: list[str] = []
    if not bep_info.get("target_success"):
        reasons.append(f"BEP did not record successful completion of target {target}")
    if bep_info.get("failed_actions"):
        reasons.append(
            f"BEP recorded {len(bep_info['failed_actions'])} failed action(s) despite exit 0"
        )
    finished = bep_info.get("build_finished")
    if finished is not None and (
        not finished["overall_success"]
        or (finished["exit_code"] is not None and finished["exit_code"] != 0)
    ):
        reasons.append(f"BEP buildFinished reported unsuccessful build: {finished}")
    substituted, compiler_reasons = check_bep_compiler_selection(
        bep_info, target, expected_compiler_label
    )
    reasons.extend(compiler_reasons)
    observed_kinds = bep_info.get("target_kinds", [])
    if len(observed_kinds) > 1:
        reasons.append(
            f"target {target} reported conflicting Bazel rule kinds: {observed_kinds}"
        )
    elif (
        expected_rule_kind is not None
        and len(observed_kinds) == 1
        and observed_kinds[0] != expected_rule_kind
    ):
        reasons.append(
            f"target {target} has Bazel rule kind {observed_kinds[0]!r} "
            f"(expected {expected_rule_kind!r})"
        )
    return substituted, reasons


def verify_bep_compiler_and_groups(
    bep_info: dict[str, Any],
    target: str,
    expected_compiler_label: str = EXPECTED_COMPILER_LABEL,
    *,
    expected_rule_kind: str | None = None,
) -> None:
    _, reasons = validate_bep_target_completion(
        bep_info,
        target,
        expected_rule_kind=expected_rule_kind,
        expected_compiler_label=expected_compiler_label,
    )
    if reasons:
        raise RuntimeError("; ".join(reasons))


def _bep_records_file(bep_info: dict[str, Any] | None, path: Path) -> bool:
    if not bep_info:
        return False
    resolved = path.resolve()
    file_meta = bep_info.get("file_metadata", {})
    if resolved in file_meta:
        return True
    for p in bep_info.get("target_files", []):
        if p.resolve() == resolved or p.name == path.name:
            return True
    for p in file_meta:
        if p.name == path.name:
            return True
    return False


def check_proof_siblings(
    binary: Path,
    binary_sha: str,
    link_mode: str,
    proof_status: str,
    *,
    bep_info: dict[str, Any] | None = None,
) -> list[str]:
    """Hold a proof claim about an executable to the files that the build leaves beside it.

    A Bazel `rattle_binary` publishes a copy of `<name>.verdict` when it was proved and of
    `<name>.unproved` when its proof was skipped, and `rattle verdict` writes
    `<name>.verdict.axioms` only when the verdict rests on axioms. A claim needs its own
    file, byte for byte, and fails closed on any file that belongs to another claim.
    Returns the evidence that was checked.
    """
    rule = PROVENANCE_RULES[(link_mode, proof_status)]

    def sibling(suffix: str) -> Path:
        return binary.with_name(binary.name + suffix)

    for suffix in rule["forbidden_siblings"]:
        sib = sibling(suffix)
        if _bep_records_file(bep_info, sib):
            raise RuntimeError(
                f"{binary.name} is claimed as {proof_status}, which contradicts "
                f"BEP-recorded sibling {sib.name}"
            )
        if sib.exists() or sib.is_symlink():
            same = sib.is_file() and sha256_file(sib) == binary_sha
            raise RuntimeError(
                f"{binary.name} is claimed as {proof_status}, which contradicts the "
                f"{'matching' if same else 'existing'} sibling {sib.name}"
            )

    evidence: list[str] = []
    suffix = rule["identical_sibling"]
    if suffix is not None:
        sib_path = sibling(suffix)
        if not sib_path.is_file():
            raise RuntimeError(
                f"{binary.name} is claimed as {proof_status}, but its evidence "
                f"{sib_path.name} is missing"
            )
        sib_raw = sib_path.read_bytes()
        if sha256_bytes(sib_raw) != binary_sha:
            raise RuntimeError(
                f"sibling {sib_path.name} digest does not match {binary.name}"
            )
        evidence.append(f"{sib_path.name} is byte-identical to {binary.name}")
    if proof_status == "proved_verdict_binary":
        axioms = sibling(".verdict.axioms")
        axioms_in_bep = _bep_records_file(bep_info, axioms)
        if axioms_in_bep and not axioms.is_file():
            raise RuntimeError(
                f"{binary.name} is claimed as {proof_status}, but BEP recorded {axioms.name} "
                "which is missing on disk (cannot verify axiom-free verdict)"
            )
        if axioms.exists() or axioms.is_symlink():
            if not axioms.is_file():
                raise RuntimeError(
                    f"{binary.name} is claimed as {proof_status}, but {axioms.name} lists axioms"
                )
            axioms_raw = axioms.read_bytes()
            if bep_info is not None:
                check_bep_file_binding(
                    axioms,
                    bep_info,
                    f"{binary.name} axioms",
                    actual_sha256=sha256_bytes(axioms_raw),
                    actual_size=len(axioms_raw),
                    require_bep_digest=axioms_in_bep,
                )
            if axioms_raw.decode("utf-8", errors="replace").strip():
                raise RuntimeError(
                    f"{binary.name} is claimed as {proof_status}, but {axioms.name} lists axioms"
                )
        evidence.append(f"{axioms.name} lists no axioms")
    evidence.extend(
        f"no {sibling(suffix).name}" for suffix in rule["forbidden_siblings"]
    )
    return evidence


def compact_theorem_summary(theorem: dict[str, Any]) -> dict[str, Any]:
    return {
        key: value
        for key, value in theorem.items()
        if key not in (
            "artifact_kind",
            "records",
            "payload_hole_lists",
            "payload_link_claims",
            "file_sha256",
            "file_size",
            "typing_sha256",
            "typing_size",
            "theorem_sha256",
            "theorem_size",
        )
    }


def check_standalone_theorem(
    theorem_file: Path,
    crate_name: str,
    target: str,
    *,
    expected_stamp: str,
    checked_library: dict[str, Any] | None = None,
    expected_logic_sha256: str | None = None,
    logic_source: str | None = None,
) -> dict[str, Any]:
    """The theorem beside a proved executable or test crate: complete, axiom-free, in checked logic.

    It must carry the accepted compiler's stamp and match the logic list of either a checked
    library (`checked_library`) or Bazel's generated logic hashes (`expected_logic_sha256`):
    no checksum covers the logic list of a file, so a standalone theorem alone cannot establish
    which logic it holds in.
    """
    if checked_library is not None:
        want_logic = checked_library["logic_sha256"]
        source_desc = f"checked library {checked_library['target']}"
    elif expected_logic_sha256 is not None:
        want_logic = expected_logic_sha256
        source_desc = logic_source or "checked logic list"
    else:
        raise ValueError(
            f"{target}: standalone theorem check requires checked_library or expected_logic_sha256"
        )

    if not theorem_file.is_file() or theorem_file.stat().st_size == 0:
        raise RuntimeError(f"{target} missing non-empty .theorem artifact beside executable")
    try:
        theorem = parse_theorem(theorem_file, crate_name, expected_stamp=expected_stamp)
    except ValueError as exc:
        raise RuntimeError(f"{target}: {exc}") from None
    if not theorem["sealed_link_theorem"] or theorem["hole_lists"]:
        raise RuntimeError(f"{target} lacks a complete crate link theorem")
    if theorem["payload_link_claims"]:
        raise RuntimeError(
            f"{target}: {theorem_file.name} contains {theorem['payload_link_claims']} unexpected "
            "link-claim declaration(s) in its payload outside the verified interface"
        )
    if theorem["axioms_count"] > 0:
        raise RuntimeError(
            f"{target} unexpectedly contains axioms: "
            f"{theorem['item_axioms'] + theorem['listed_axioms'] + theorem['logic_axioms']}"
        )
    if theorem["logic_sha256"] != want_logic:
        raise RuntimeError(
            f"{target}: logic list of {theorem_file.name} (sha256 {theorem['logic_sha256']}) is not "
            f"the one of the {source_desc} (sha256 {want_logic}); the theorem was made in another "
            "logic or its header was modified"
        )
    return theorem


def check_proved_program_artifacts(
    binary: Path,
    target: str,
    *,
    expected_stamp: str,
    expected_logic_sha256: str,
    logic_source: str,
    crate_name: str | None = None,
    bep_info: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Validate a proved standalone executable's `.verdict`, siblings, and `.theorem`."""
    if not binary.is_file():
        raise RuntimeError(f"{target}: published executable {binary.name} is missing or empty")
    binary_raw = binary.read_bytes()
    if not binary_raw:
        raise RuntimeError(f"{target}: published executable {binary.name} is missing or empty")
    binary_sha = sha256_bytes(binary_raw)
    binary_size = len(binary_raw)
    try:
        proof_evidence = check_proof_siblings(
            binary, binary_sha, "rattle verdict", "proved_verdict_binary", bep_info=bep_info
        )
    except RuntimeError as exc:
        raise RuntimeError(f"{target}: {exc}") from None
    theorem_file = binary.with_name(f"{binary.name}.theorem")
    resolved_crate = crate_name if crate_name is not None else crate_name_for_target(binary.name)
    theorem = check_standalone_theorem(
        theorem_file,
        resolved_crate,
        target,
        expected_stamp=expected_stamp,
        expected_logic_sha256=expected_logic_sha256,
        logic_source=logic_source,
    )
    return {
        "binary_name": binary.name,
        "crate_name": resolved_crate,
        "binary_sha256": binary_sha,
        "binary_size": binary_size,
        "verdict_sha256": binary_sha,
        "verdict_size": binary_size,
        "theorem_sha256": theorem["file_sha256"],
        "theorem_size": theorem["file_size"],
        "proof_evidence": proof_evidence,
        "theorem": compact_theorem_summary(theorem),
    }


def _resolve_under_bin_root(bin_root: Path, rel_path: str, label: str) -> Path:
    candidate = (bin_root / rel_path).resolve()
    root_resolved = bin_root.resolve()
    try:
        candidate.relative_to(root_resolved)
    except ValueError:
        raise RuntimeError(f"{label} escapes Bazel bin root: {rel_path!r}") from None
    return candidate


def _read_runfiles_manifest(manifest_path: Path) -> dict[str, Path]:
    mapping: dict[str, Path] = {}
    for raw in manifest_path.read_text(encoding="utf-8", errors="replace").splitlines():
        raw = raw.strip()
        if not raw:
            continue
        parts = raw.split(" ", 1)
        if len(parts) == 2:
            mapping[parts[0]] = Path(parts[1])
    return mapping


def parse_rattle_test_script(script_path: Path, target: str, bin_root: Path) -> dict[str, Any]:
    """Validate a `rattle_test` runner script and resolve its harnesses and test-list."""
    if not script_path.is_file():
        raise RuntimeError(f"{target}: test runner script {script_path.name} is missing or empty")
    script_raw = script_path.read_bytes()
    if not script_raw:
        raise RuntimeError(f"{target}: test runner script {script_path.name} is missing or empty")
    lines = script_raw.decode("utf-8", errors="replace").splitlines()
    if len(lines) != 2 or lines[0].strip() != "#!/bin/sh":
        raise RuntimeError(
            f"{target}: {script_path.name} is not a generated OpenRattle rattle_test script"
        )
    tokens = shlex.split(lines[1])
    if len(tokens) != 6 or tokens[0] != "exec" or tokens[5] != "$@":
        raise RuntimeError(
            f"{target}: unexpected rattle_test runner command in {script_path.name}: {lines[1]!r}"
        )
    runner_rel, harness_rel, io_harness_rel, test_list_rel = tokens[1:5]
    if not runner_rel.endswith("/bazel/run_tests.sh") and runner_rel != "bazel/run_tests.sh":
        raise RuntimeError(
            f"{target}: test script {script_path.name} does not invoke OpenRattle run_tests.sh "
            f"(got {runner_rel!r})"
        )

    pkg, target_name = target_pkg_and_name(target)
    ident = identifier_for_target(target_name)
    prefix = f"{pkg}/" if pkg else ""
    want_harness_rel = f"{prefix}{ident}_harness"
    want_io_harness_rel = f"{prefix}{ident}_io_harness"
    if harness_rel != want_harness_rel:
        raise RuntimeError(
            f"{target}: test script harness {harness_rel!r} does not match expected "
            f"{want_harness_rel!r}"
        )
    if io_harness_rel != want_io_harness_rel:
        raise RuntimeError(
            f"{target}: test script io_harness {io_harness_rel!r} does not match expected "
            f"{want_io_harness_rel!r}"
        )
    if not test_list_rel.endswith(".tests.test-list"):
        raise RuntimeError(
            f"{target}: test script test-list {test_list_rel!r} does not end with .tests.test-list"
        )

    harness_path = _resolve_under_bin_root(bin_root, harness_rel, f"{target} harness")
    io_harness_path = _resolve_under_bin_root(bin_root, io_harness_rel, f"{target} io_harness")
    test_list_path = _resolve_under_bin_root(bin_root, test_list_rel, f"{target} test-list")

    manifest_path = script_path.with_name(f"{script_path.name}.runfiles_manifest")
    if manifest_path.is_file():
        manifest = _read_runfiles_manifest(manifest_path)
        for rel, resolved, role in (
            (harness_rel, harness_path, "harness"),
            (io_harness_rel, io_harness_path, "io_harness"),
            (test_list_rel, test_list_path, "test-list"),
        ):
            key = f"_main/{rel}"
            if key not in manifest:
                raise RuntimeError(
                    f"{target}: runfiles manifest missing {role} entry {key!r}"
                )
            if manifest[key].resolve() != resolved:
                raise RuntimeError(
                    f"{target}: runfiles manifest {role} path does not match {resolved.name}"
                )

    return {
        "harness": harness_path,
        "io_harness": io_harness_path,
        "test_list": test_list_path,
        "script_sha256": sha256_bytes(script_raw),
        "script_size": len(script_raw),
    }


def parse_rattle_test_list(test_list_path: Path, target: str) -> dict[str, Any]:
    """Parse `<crate>.tests.test-list` lines emitted by `rattle test-list`."""
    if not test_list_path.is_file():
        raise RuntimeError(f"{target}: missing or empty test list {test_list_path.name}")
    raw_bytes = test_list_path.read_bytes()
    if not raw_bytes:
        raise RuntimeError(f"{target}: missing or empty test list {test_list_path.name}")
    run_names: list[str] = []
    ignored_names: list[str] = []
    for lineno, raw in enumerate(
        raw_bytes.decode("utf-8", errors="replace").splitlines(), start=1
    ):
        parts = raw.split()
        if not parts:
            continue
        if len(parts) < 2:
            raise RuntimeError(
                f"{target}: malformed entry at line {lineno} of {test_list_path.name}"
            )
        name = parts[1]
        expected = parts[2] if len(parts) >= 3 else ""
        if expected == "ignored":
            ignored_names.append(name)
        else:
            run_names.append(name)
    if not run_names and not ignored_names:
        raise RuntimeError(f"{target}: test list {test_list_path.name} contains no tests")
    return {
        "expected_run_names": run_names,
        "expected_ignored_names": ignored_names,
        "total_entries": len(run_names) + len(ignored_names),
        "test_list_sha256": sha256_bytes(raw_bytes),
        "test_list_size": len(raw_bytes),
    }


def _strip_bazel_test_log_header(lines: list[str]) -> list[str]:
    """Strip Bazel's 3-line `exec PAGER / Executing tests from ... / ---` test.log preamble."""
    if (
        len(lines) >= 3
        and lines[0].startswith("exec ${PAGER:-")
        and lines[1].startswith("Executing tests from ")
        and set(lines[2].strip()) == {"-"}
        and len(lines[2].strip()) >= 10
    ):
        return lines[3:]
    return lines


def extract_invocation_test_output(log_path: Path, target: str) -> list[str]:
    """Extract the `--test_output=all` block for `target` from the invocation-private Bazel log."""
    want_norm = normalize_label(target)
    lines = log_path.read_text(encoding="utf-8", errors="replace").splitlines()
    blocks: list[list[str]] = []
    i = 0
    while i < len(lines):
        m = _TEST_OUTPUT_HEADER_RE.match(lines[i])
        if m and normalize_label(m.group(1)) == want_norm:
            body: list[str] = []
            i += 1
            closed = False
            while i < len(lines):
                if lines[i] == _TEST_OUTPUT_END_LINE:
                    closed = True
                    break
                body.append(lines[i])
                i += 1
            if not closed:
                raise RuntimeError(
                    f"{target}: truncated Test output block in invocation-private log"
                )
            blocks.append(body)
        i += 1
    if len(blocks) == 0:
        raise RuntimeError(
            f"{target}: invocation-private Bazel log lacks '--test_output=all' block for {want_norm}"
        )
    if len(blocks) > 1:
        raise RuntimeError(
            f"{target}: invocation-private Bazel log contains {len(blocks)} Test output blocks "
            f"for {want_norm}"
        )
    return blocks[0]


def _parse_rattle_test_lines(
    lines: list[str],
    target: str,
    source_label: str,
    test_list_info: dict[str, Any] | None = None,
) -> dict[str, Any]:
    non_empty = [line for line in lines if line.strip()]
    if not non_empty:
        raise RuntimeError(f"{target}: {source_label} is blank")

    passed_names: list[str] = []
    failed_names: list[str] = []
    ignored_names: list[str] = []
    for line in lines:
        if m := _TEST_OK_RE.match(line):
            passed_names.append(m.group(1))
        elif m := _TEST_FAILED_RE.match(line):
            failed_names.append(m.group(1))
        elif m := _TEST_IGNORED_RE.match(line):
            ignored_names.append(m.group(1))

    summary_match = _TEST_SUMMARY_RE.match(non_empty[-1].strip())
    if not summary_match:
        raise RuntimeError(
            f"{target}: {source_label} does not end with OpenRattle summary line "
            f"'<N> passed, <M> failed' (got {non_empty[-1]!r})"
        )
    summary_passed = int(summary_match.group(1))
    summary_failed = int(summary_match.group(2))

    if summary_passed != len(passed_names):
        raise RuntimeError(
            f"{target}: {source_label} summary reports {summary_passed} passed, "
            f"but observed {len(passed_names)} 'ok' lines"
        )
    if summary_failed != len(failed_names):
        raise RuntimeError(
            f"{target}: {source_label} summary reports {summary_failed} failed, "
            f"but observed {len(failed_names)} 'FAILED' lines"
        )
    if summary_failed != 0:
        raise RuntimeError(
            f"{target}: {source_label} reported {summary_failed} failed test(s): {failed_names}"
        )
    if summary_passed == 0:
        raise RuntimeError(
            f"{target}: {source_label} reported 0 passed tests (ignored: {len(ignored_names)})"
        )

    if test_list_info is not None:
        if passed_names != test_list_info["expected_run_names"]:
            raise RuntimeError(
                f"{target}: {source_label} passed tests ({len(passed_names)}) do not match "
                f"test-list non-ignored tests ({len(test_list_info['expected_run_names'])})"
            )
        if ignored_names != test_list_info["expected_ignored_names"]:
            raise RuntimeError(
                f"{target}: {source_label} ignored tests ({len(ignored_names)}) do not match "
                f"test-list ignored tests ({len(test_list_info['expected_ignored_names'])})"
            )

    return {
        "passed_count": summary_passed,
        "failed_count": summary_failed,
        "ignored_count": len(ignored_names),
        "passed_names": passed_names,
        "ignored_names": ignored_names,
    }


def parse_rattle_test_log(
    test_log_path: Path,
    target: str,
    test_list_info: dict[str, Any] | None = None,
    *,
    invocation_log_path: Path | None = None,
    expected_test_log_digest: str | None = None,
) -> dict[str, Any]:
    """Parse Bazel's `test.log`, bind it to the invocation-private log, and cross-check counts."""
    if not test_log_path.is_file():
        raise RuntimeError(f"{target}: missing or empty Bazel test.log")
    raw_bytes = test_log_path.read_bytes()
    if not raw_bytes:
        raise RuntimeError(f"{target}: missing or empty Bazel test.log")
    test_log_sha = sha256_bytes(raw_bytes)
    if expected_test_log_digest is not None and test_log_sha != expected_test_log_digest:
        raise RuntimeError(
            f"{target}: test.log digest {test_log_sha} does not match BEP testActionOutput "
            f"digest {expected_test_log_digest}"
        )
    log_lines = raw_bytes.decode("utf-8", errors="replace").splitlines()
    parsed = _parse_rattle_test_lines(log_lines, target, "test.log", test_list_info=test_list_info)

    invocation_bound = False
    if invocation_log_path is not None:
        private_lines = extract_invocation_test_output(invocation_log_path, target)
        _parse_rattle_test_lines(
            private_lines, target, "invocation test output", test_list_info=test_list_info
        )
        disk_body = _strip_bazel_test_log_header(log_lines)
        if disk_body != private_lines:
            raise RuntimeError(
                f"{target}: on-disk test.log body does not match invocation-private Bazel "
                "test output (test.log may have been modified after execution)"
            )
        invocation_bound = True

    return {
        **parsed,
        "test_log_sha256": test_log_sha,
        "test_log_size": len(raw_bytes),
        "test_log_bound_to_invocation": invocation_bound,
    }


def check_io_harness(
    io_harness: Path,
    target: str,
    *,
    expected_stamp: str,
    expected_logic_sha256: str,
    logic_source: str,
    bep_info: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Validate `<id>_io_harness`: either all-empty (no io tests) or full proved verdict binary."""
    if not io_harness.is_file():
        raise RuntimeError(f"{target}: io_harness {io_harness.name} is missing")
    theorem_file = io_harness.with_name(f"{io_harness.name}.theorem")
    io_raw = io_harness.read_bytes()
    if not io_raw:
        io_sha = sha256_bytes(io_raw)
        try:
            proof_evidence = check_proof_siblings(
                io_harness, io_sha, "rattle verdict", "proved_verdict_binary", bep_info=bep_info
            )
        except RuntimeError as exc:
            raise RuntimeError(f"{target}: {exc}") from None
        if not theorem_file.is_file():
            raise RuntimeError(
                f"{target}: empty io_harness {io_harness.name} must have an empty sibling "
                f"{theorem_file.name}"
            )
        thm_raw = theorem_file.read_bytes()
        if thm_raw:
            raise RuntimeError(
                f"{target}: empty io_harness {io_harness.name} must have an empty sibling "
                f"{theorem_file.name}"
            )
        return {
            "binary_name": io_harness.name,
            "crate_name": io_harness.name,
            "status": "empty_no_io_tests",
            "binary_sha256": io_sha,
            "binary_size": 0,
            "verdict_sha256": io_sha,
            "verdict_size": 0,
            "theorem_sha256": sha256_bytes(thm_raw),
            "theorem_size": 0,
            "proof_evidence": proof_evidence,
            "theorem": None,
        }

    checked = check_proved_program_artifacts(
        io_harness,
        target,
        expected_stamp=expected_stamp,
        expected_logic_sha256=expected_logic_sha256,
        logic_source=logic_source,
        crate_name=io_harness.name,
        bep_info=bep_info,
    )
    return {"status": "proved_verdict_binary", **checked}


def _check_bep_test_execution(
    bep_info: dict[str, Any], target: str, test_list_info: dict[str, Any], *, log_path: Path
) -> dict[str, Any]:
    summaries = bep_info.get("test_summaries", [])
    summary = bep_info.get("test_summary")
    results = bep_info.get("test_results", [])
    if len(summaries) > 1:
        raise RuntimeError(f"{target}: BEP recorded ambiguous multiple testSummary events ({len(summaries)})")
    if summary is None:
        raise RuntimeError(f"{target}: BEP recorded no testSummary (was `bazel test` run?)")
    if summary.get("overall_status") != "PASSED":
        raise RuntimeError(
            f"{target}: BEP testSummary overallStatus is {summary.get('overall_status')!r}, "
            "expected 'PASSED'"
        )
    if summary.get("failed"):
        raise RuntimeError(f"{target}: BEP testSummary lists failed test runs")
    if summary.get("total_run_count", 0) < 1 or not summary.get("passed"):
        raise RuntimeError(f"{target}: BEP testSummary recorded no passing test runs")
    if not results:
        raise RuntimeError(f"{target}: BEP recorded no testResult events for {target}")
    for tr in results:
        if tr.get("status") != "PASSED":
            raise RuntimeError(
                f"{target}: BEP testResult status is {tr.get('status')!r}, expected 'PASSED'"
            )
        if tr.get("cached_locally"):
            raise RuntimeError(
                f"{target}: BEP testResult was served from local cache; "
                "refusing cached test run (require --nocache_test_results)"
            )
        if tr.get("cached_remotely"):
            raise RuntimeError(
                f"{target}: BEP testResult was served from remote/disk cache "
                "(executionInfo.cachedRemotely=true); refusing cached test run"
            )

    log_paths: list[Path] = []
    expected_digests: set[str] = set()
    for tr in results:
        log_out = tr.get("outputs", {}).get("test.log")
        if log_out is None:
            raise RuntimeError(f"{target}: BEP testResult did not record a test.log output")
        log_paths.append(log_out)
        digest = tr.get("output_digests", {}).get("test.log")
        if digest:
            expected_digests.add(digest)
    summary_passed = [p.resolve() for p in summary["passed"]]
    for lp in log_paths:
        if lp.resolve() not in summary_passed:
            raise RuntimeError(
                f"{target}: BEP testResult test.log {lp.name} is not listed in testSummary.passed"
            )
    if len({p.resolve() for p in log_paths}) != 1:
        raise RuntimeError(
            f"{target}: ambiguous test.log outputs across {len(log_paths)} testResult events"
        )
    if len(expected_digests) > 1:
        raise RuntimeError(f"{target}: conflicting test.log digests across testResult events")

    parsed = parse_rattle_test_log(
        log_paths[0],
        target,
        test_list_info=test_list_info,
        invocation_log_path=log_path,
        expected_test_log_digest=next(iter(expected_digests), None),
    )
    test_log_size = parsed.pop("test_log_size")
    test_log_binding = check_bep_file_binding(
        log_paths[0],
        bep_info,
        f"{target} test.log",
        actual_sha256=parsed["test_log_sha256"],
        actual_size=test_log_size,
        secondary_binding="invocation_private_test_output",
    )
    return {
        "overall_status": summary["overall_status"],
        "total_run_count": summary["total_run_count"],
        "attempt_count": summary["attempt_count"],
        "cached_locally": False,
        "cached_remotely": False,
        "test_list_sha256": test_list_info["test_list_sha256"],
        "test_log_bep_binding": test_log_binding,
        **parsed,
    }


def evaluate_prove_run(
    *,
    mode: str,
    log_path: Path,
    bep_path: Path,
    rc: int,
    target: str,
    prove_dir: Path,
    repo_root: Path,
    commit: str,
    compiler_sha: str,
    expected_compiler_label: str,
    compiler_stamp: str,
    workspace_sources_before: str | None = None,
) -> tuple[dict[str, Any], list[str]]:
    """Evaluate a `tools/rattle/prove` run across library, program, or test mode."""
    if mode not in PROVE_MODES:
        raise ValueError(f"unsupported prove mode {mode!r} (expected one of {PROVE_MODES})")

    proof_kind_by_mode = {
        "library": "library_theorem_only",
        "program": "proved_verdict_binary",
        "test": "proved_test_verdict",
    }
    bazel_command = "test" if mode == "test" else "build"
    proof_kind = proof_kind_by_mode[mode]

    goals = 0
    errors: list[str] = []
    goal_lines: list[str] = []
    failure_reasons: list[str] = []
    if not log_path.is_file():
        failure_reasons.append(f"missing Bazel log file: {log_path.name}")
    else:
        goals, goal_lines, errors = scan_bazel_log_goals_and_errors(
            log_path.read_text(encoding="utf-8", errors="replace")
        )

    compiler_substituted = False
    theorem_summary: dict[str, Any] | None = None
    typing_sha: str | None = None
    theorem_sha: str | None = None
    logic_hashes_sha: str | None = None
    binary_name: str | None = None
    binary_sha: str | None = None
    verdict_sha: str | None = None
    proof_evidence: list[str] | None = None
    test_script_sha: str | None = None
    harness_info: dict[str, Any] | None = None
    io_harness_info: dict[str, Any] | None = None
    tested_crate_theorem_sha: str | None = None
    tested_crate_theorem: dict[str, Any] | None = None
    tests_info: dict[str, Any] | None = None
    bep_artifact_bindings: dict[str, dict[str, Any]] = {}

    try:
        _, target_name = target_pkg_and_name(target)
        crate_name = crate_name_for_target(target_name)
    except ValueError as exc:
        target_name, crate_name = "", ""
        failure_reasons.append(str(exc))

    if rc != 0:
        failure_reasons.append(f"bazel exited with status {rc}")
    if goals != 0:
        failure_reasons.append(f"{goals} open goals")

    bep_info: dict[str, Any] | None = None
    if rc == 0:
        if not bep_path.is_file() or bep_path.stat().st_size == 0:
            failure_reasons.append(
                "missing or empty Bazel build event JSON (--build_event_json_file); "
                "cannot verify target outputs"
            )
        else:
            try:
                bep_info = parse_bep_file(bep_path, target)
            except Exception as exc:
                failure_reasons.append(f"failed to parse Bazel build event JSON: {exc}")

    if rc == 0 and bep_info is not None and not failure_reasons:
        expected_rule_kind = {
            "library": "_library rule",
            "program": "_binary rule",
            "test": "_crate_test rule",
        }[mode]
        sub_detected, bep_reasons = validate_bep_target_completion(
            bep_info,
            target,
            expected_rule_kind=expected_rule_kind,
            expected_compiler_label=expected_compiler_label,
        )
        if sub_detected:
            compiler_substituted = True
        for reason in bep_reasons:
            if "has Bazel rule kind" in reason:
                failure_reasons.append(
                    reason.replace(
                        f" (expected {expected_rule_kind!r})",
                        f", incompatible with mode={mode!r} (expected {expected_rule_kind!r})",
                    )
                )
            else:
                failure_reasons.append(reason)

        if not failure_reasons:
            if mode == "library":
                try:
                    typing_file = select_exact_target_file(
                        bep_info["target_files"], target, f"{target_name}.typing"
                    )
                except RuntimeError as exc:
                    failure_reasons.append(f"{exc} (proof may have been skipped)")
                else:
                    theorem_file = typing_file.with_suffix(".theorem")
                    if not typing_file.is_file() or typing_file.stat().st_size == 0:
                        failure_reasons.append(f"target {target_name}.typing is missing or empty")
                    elif not theorem_file.is_file() or theorem_file.stat().st_size == 0:
                        failure_reasons.append(
                            f"target {target_name}.theorem beside {target_name}.typing is missing or empty"
                        )
                    else:
                        cand_logic_sha: str | None = None
                        try:
                            cand_theorem = parse_checked_library_proof(
                                theorem_file, typing_file, crate_name, expected_stamp=compiler_stamp
                            )
                        except ValueError as exc:
                            failure_reasons.append(
                                f"invalid or unbound proof artifacts for {crate_name}: {exc}"
                            )
                        else:
                            cand_typing_sha = cand_theorem["typing_sha256"]
                            cand_typing_size = cand_theorem["typing_size"]
                            cand_theorem_sha = cand_theorem["theorem_sha256"]
                            cand_theorem_size = cand_theorem["theorem_size"]
                            if not cand_theorem["sealed_link_theorem"] or cand_theorem["hole_lists"]:
                                failure_reasons.append(
                                    f"missing or incomplete checked link theorem for {crate_name}"
                                )
                            if cand_theorem["proved_claims"] == 0:
                                failure_reasons.append(
                                    f"theorem for {crate_name} contains 0 proved "
                                    f"Rattle-{crate_name}-crate-link-claims "
                                    f"(other crate claims observed: {cand_theorem['other_crate_claims']})"
                                )
                            if cand_theorem["axioms_count"] > 0:
                                failure_reasons.append(
                                    f"unexpected axioms in {crate_name} theorem: "
                                    f"{cand_theorem['item_axioms'] + cand_theorem['listed_axioms'] + cand_theorem['logic_axioms']}"
                                )
                            try:
                                cand_bindings: dict[str, dict[str, Any]] = {
                                    "typing": check_bep_file_binding(
                                        typing_file,
                                        bep_info,
                                        f"{target} typing",
                                        actual_sha256=cand_typing_sha,
                                        actual_size=cand_typing_size,
                                        require_bep_digest=True,
                                    ),
                                    "theorem": check_bep_file_binding(
                                        theorem_file,
                                        bep_info,
                                        f"{target} theorem",
                                        actual_sha256=cand_theorem_sha,
                                        actual_size=cand_theorem_size,
                                        secondary_binding="interface_and_records_bound_to_bep_typing",
                                    ),
                                }
                                bin_root = resolve_bazel_bin_root(typing_file, target)
                                logic_path = bin_root / "external" / "rattle+" / "bazel" / "logic.hashes"
                                if logic_path.is_file():
                                    logic_info = read_checked_logic_hashes(bin_root)
                                    cand_logic_sha = logic_info["sha256"]
                                    if cand_theorem["logic_sha256"] != cand_logic_sha:
                                        failure_reasons.append(
                                            f"logic list of {theorem_file.name} "
                                            f"(sha256 {cand_theorem['logic_sha256']}) does not match "
                                            f"{logic_info['source']} (sha256 {cand_logic_sha})"
                                        )
                                    else:
                                        cand_bindings["logic_hashes"] = check_bep_file_binding(
                                            logic_info["path"],
                                            bep_info,
                                            f"{target} logic.hashes",
                                            actual_sha256=cand_logic_sha,
                                            actual_size=logic_info["size"],
                                            secondary_binding="cryptographically_bound_to_bep_typing",
                                        )
                            except (RuntimeError, ValueError) as exc:
                                failure_reasons.append(str(exc))
                            if not failure_reasons:
                                typing_sha = cand_typing_sha
                                theorem_sha = cand_theorem_sha
                                logic_hashes_sha = cand_logic_sha
                                theorem_summary = compact_theorem_summary(cand_theorem)
                                bep_artifact_bindings = cand_bindings

            elif mode == "program":
                try:
                    binary = select_exact_target_file(bep_info["target_files"], target, target_name)
                    bin_root = resolve_bazel_bin_root(binary, target)
                    logic_info = read_checked_logic_hashes(bin_root)
                    checked = check_proved_program_artifacts(
                        binary,
                        target,
                        expected_stamp=compiler_stamp,
                        expected_logic_sha256=logic_info["sha256"],
                        logic_source=logic_info["source"],
                        crate_name=crate_name,
                        bep_info=bep_info,
                    )
                    verdict_file = binary.with_name(f"{binary.name}.verdict")
                    theorem_file = binary.with_name(f"{binary.name}.theorem")
                    cand_bindings = {
                        "binary": check_bep_file_binding(
                            binary,
                            bep_info,
                            f"{target} executable",
                            actual_sha256=checked["binary_sha256"],
                            actual_size=checked["binary_size"],
                            require_bep_digest=True,
                        ),
                        "verdict": check_bep_file_binding(
                            verdict_file,
                            bep_info,
                            f"{target} verdict",
                            actual_sha256=checked["verdict_sha256"],
                            actual_size=checked["verdict_size"],
                            secondary_binding="byte_identical_to_bep_binary",
                        ),
                        "theorem": check_bep_file_binding(
                            theorem_file,
                            bep_info,
                            f"{target} theorem",
                            actual_sha256=checked["theorem_sha256"],
                            actual_size=checked["theorem_size"],
                        ),
                        "logic_hashes": check_bep_file_binding(
                            logic_info["path"],
                            bep_info,
                            f"{target} logic.hashes",
                            actual_sha256=logic_info["sha256"],
                            actual_size=logic_info["size"],
                        ),
                    }
                except (RuntimeError, ValueError) as exc:
                    failure_reasons.append(str(exc))
                else:
                    logic_hashes_sha = logic_info["sha256"]
                    binary_name = checked["binary_name"]
                    binary_sha = checked["binary_sha256"]
                    verdict_sha = checked["verdict_sha256"]
                    theorem_sha = checked["theorem_sha256"]
                    proof_evidence = checked["proof_evidence"]
                    theorem_summary = checked["theorem"]
                    bep_artifact_bindings = cand_bindings

            elif mode == "test":
                try:
                    script_path = select_exact_target_file(
                        bep_info["target_files"], target, f"{target_name}.sh"
                    )
                    bin_root = resolve_bazel_bin_root(script_path, target)
                    logic_info = read_checked_logic_hashes(bin_root)
                    paths = parse_rattle_test_script(script_path, target, bin_root)
                    cand_test_script_sha = paths["script_sha256"]
                    cand_test_script_size = paths["script_size"]
                    test_list_info = parse_rattle_test_list(paths["test_list"], target)
                    cand_harness_info = check_proved_program_artifacts(
                        paths["harness"],
                        target,
                        expected_stamp=compiler_stamp,
                        expected_logic_sha256=logic_info["sha256"],
                        logic_source=logic_info["source"],
                        crate_name=paths["harness"].name,
                        bep_info=bep_info,
                    )
                    cand_io_harness_info = check_io_harness(
                        paths["io_harness"],
                        target,
                        expected_stamp=compiler_stamp,
                        expected_logic_sha256=logic_info["sha256"],
                        logic_source=logic_info["source"],
                        bep_info=bep_info,
                    )
                    test_list_stem = paths["test_list"].name.removesuffix(".test-list")
                    tested_crate_name = crate_name_for_target(test_list_stem)
                    linked_theorem_file = paths["test_list"].with_name(
                        f"{test_list_stem}.linked-theorem"
                    )
                    linked_theorem = check_standalone_theorem(
                        linked_theorem_file,
                        tested_crate_name,
                        target,
                        expected_stamp=compiler_stamp,
                        expected_logic_sha256=logic_info["sha256"],
                        logic_source=logic_info["source"],
                    )
                    cand_linked_sha = linked_theorem["file_sha256"]
                    cand_linked_size = linked_theorem["file_size"]
                    cand_linked_summary = compact_theorem_summary(linked_theorem)
                    cand_tests_info = _check_bep_test_execution(
                        bep_info, target, test_list_info, log_path=log_path
                    )
                    harness_binding = check_bep_file_binding(
                        paths["harness"],
                        bep_info,
                        f"{target} harness",
                        actual_sha256=cand_harness_info["binary_sha256"],
                        actual_size=cand_harness_info["binary_size"],
                    )
                    io_harness_binding = check_bep_file_binding(
                        paths["io_harness"],
                        bep_info,
                        f"{target} io_harness",
                        actual_sha256=cand_io_harness_info["binary_sha256"],
                        actual_size=cand_io_harness_info["binary_size"],
                    )
                    cand_bindings = {
                        "test_script": check_bep_file_binding(
                            script_path,
                            bep_info,
                            f"{target} test script",
                            actual_sha256=cand_test_script_sha,
                            actual_size=cand_test_script_size,
                            require_bep_digest=True,
                        ),
                        "test_list": check_bep_file_binding(
                            paths["test_list"],
                            bep_info,
                            f"{target} test-list",
                            actual_sha256=test_list_info["test_list_sha256"],
                            actual_size=test_list_info["test_list_size"],
                        ),
                        "harness": harness_binding,
                        "harness_verdict": check_bep_file_binding(
                            paths["harness"].with_name(f"{paths['harness'].name}.verdict"),
                            bep_info,
                            f"{target} harness verdict",
                            actual_sha256=cand_harness_info["verdict_sha256"],
                            actual_size=cand_harness_info["verdict_size"],
                            secondary_binding=(
                                "byte_identical_to_bep_binary"
                                if harness_binding["bep_digest_verified"]
                                else None
                            ),
                        ),
                        "harness_theorem": check_bep_file_binding(
                            paths["harness"].with_name(f"{paths['harness'].name}.theorem"),
                            bep_info,
                            f"{target} harness theorem",
                            actual_sha256=cand_harness_info["theorem_sha256"],
                            actual_size=cand_harness_info["theorem_size"],
                        ),
                        "io_harness": io_harness_binding,
                        "tested_crate_theorem": check_bep_file_binding(
                            linked_theorem_file,
                            bep_info,
                            f"{target} tested crate linked-theorem",
                            actual_sha256=cand_linked_sha,
                            actual_size=cand_linked_size,
                        ),
                        "logic_hashes": check_bep_file_binding(
                            logic_info["path"],
                            bep_info,
                            f"{target} logic.hashes",
                            actual_sha256=logic_info["sha256"],
                            actual_size=logic_info["size"],
                        ),
                        "test_log": cand_tests_info.pop("test_log_bep_binding"),
                    }
                    if cand_io_harness_info["status"] == "proved_verdict_binary":
                        cand_bindings["io_harness_verdict"] = check_bep_file_binding(
                            paths["io_harness"].with_name(f"{paths['io_harness'].name}.verdict"),
                            bep_info,
                            f"{target} io_harness verdict",
                            actual_sha256=cand_io_harness_info["verdict_sha256"],
                            actual_size=cand_io_harness_info["verdict_size"],
                            secondary_binding=(
                                "byte_identical_to_bep_binary"
                                if io_harness_binding["bep_digest_verified"]
                                else None
                            ),
                        )
                        cand_bindings["io_harness_theorem"] = check_bep_file_binding(
                            paths["io_harness"].with_name(f"{paths['io_harness'].name}.theorem"),
                            bep_info,
                            f"{target} io_harness theorem",
                            actual_sha256=cand_io_harness_info["theorem_sha256"],
                            actual_size=cand_io_harness_info["theorem_size"],
                        )
                    for info_dict in (cand_harness_info, cand_io_harness_info):
                        for size_key in ("binary_size", "verdict_size", "theorem_size"):
                            info_dict.pop(size_key, None)
                except (RuntimeError, ValueError) as exc:
                    failure_reasons.append(str(exc))
                else:
                    logic_hashes_sha = logic_info["sha256"]
                    test_script_sha = cand_test_script_sha
                    harness_info = cand_harness_info
                    io_harness_info = cand_io_harness_info
                    tested_crate_theorem_sha = cand_linked_sha
                    tested_crate_theorem = cand_linked_summary
                    tests_info = cand_tests_info
                    crate_name = tested_crate_name
                    bep_artifact_bindings = cand_bindings

    workspace_sources_after = sha256_workspace_inputs(prove_dir)
    workspace_sources_stable: bool | None = None
    if workspace_sources_before is not None:
        workspace_sources_stable = workspace_sources_before == workspace_sources_after
        if not workspace_sources_stable:
            failure_reasons.append(
                "workspace sources changed during proof run "
                f"(before {workspace_sources_before[:16]}, after {workspace_sources_after[:16]})"
            )
            typing_sha = None
            theorem_sha = None
            logic_hashes_sha = None
            theorem_summary = None
            binary_name = None
            binary_sha = None
            verdict_sha = None
            proof_evidence = None
            test_script_sha = None
            harness_info = None
            io_harness_info = None
            tested_crate_theorem_sha = None
            tested_crate_theorem = None
            tests_info = None
            bep_artifact_bindings = {}

    checks_ok = not failure_reasons
    artifacts_without_bep_digest = sorted(
        name
        for name, binding in bep_artifact_bindings.items()
        if not binding["bep_digest_verified"]
    )
    invocation_bound_artifacts = sorted(
        name
        for name, binding in bep_artifact_bindings.items()
        if binding["invocation_bound"]
    )
    unbound_essential_artifacts = sorted(
        name
        for name, binding in bep_artifact_bindings.items()
        if not binding["invocation_bound"]
    )
    if not checks_ok:
        status = "failed"
        verification_level = "failed"
    elif unbound_essential_artifacts:
        status = "partial"
        verification_level = "partial_unbound_artifacts"
    else:
        status = "passed"
        verification_level = "verified"

    try:
        workspace_rel = prove_dir.resolve().relative_to(repo_root.resolve()).as_posix()
    except ValueError:
        workspace_rel = "<external>"

    is_default_target = (
        status == "passed"
        and mode == "library"
        and workspace_rel == "gaudium/rattle/rt"
        and normalize_label(target) == "//:gaudium_rt"
    )
    open_goals_value: int | None = goals if (goals > 0 or (rc == 0 and log_path.is_file())) else None
    disk_cache_hits = bep_info.get("disk_cache_hits") if bep_info is not None else None
    runner_counts = bep_info.get("runner_counts") if bep_info is not None else None

    primary_binding_key = {"library": "typing", "program": "binary", "test": "test_script"}[mode]
    primary_bep_digest_verified = bool(
        checks_ok
        and bep_artifact_bindings.get(primary_binding_key, {}).get("bep_digest_verified", False)
    )
    reported_proof_kind: str | None = (
        proof_kind
        if status == "passed"
        else (f"partial_{proof_kind}" if status == "partial" else None)
    )
    report: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "mode": mode,
        "requested_mode": mode,
        "bazel_command": bazel_command,
        "proof_kind": reported_proof_kind,
        "requested_proof_kind": proof_kind,
        "verified_proof_kind": proof_kind if status == "passed" else None,
        "verification_level": verification_level,
        "produces_executable": status == "passed" and mode == "program",
        "certifies_unproved_mixed_host_binary": False,
        "workspace_rel": workspace_rel,
        "target": normalize_label(target),
        "target_name": target_name,
        "crate_name": crate_name,
        "is_default_gaudium_rt_target": is_default_target,
        "compiler_label": expected_compiler_label,
        "compiler_substituted": compiler_substituted,
        "status": status,
        "bazel_exit_code": rc,
        "open_goals": open_goals_value,
        "observed_open_goals": goals,
        "errors": errors,
        "failure_reasons": failure_reasons,
        "openrattle_commit": commit,
        "compiler_sha256": compiler_sha,
        "compiler_stamp": compiler_stamp,
        "workspace_sources_sha256": workspace_sources_after,
        "workspace_sources_before_sha256": workspace_sources_before,
        "workspace_sources_stable": workspace_sources_stable,
        "logic_hashes_sha256": logic_hashes_sha,
        "evidence_scope": {
            "artifact_validation": (
                "passed"
                if status == "passed"
                else ("partial" if status == "partial" else "failed")
            ),
            "fresh_action_execution_established": False,
            "fresh_test_execution_established": checks_ok and mode == "test",
            "disk_cache_hits_observed": disk_cache_hits,
            "runner_counts": runner_counts,
            "bep_artifact_bindings": bep_artifact_bindings if checks_ok else None,
            "primary_target_output_bep_digest_verified": primary_bep_digest_verified,
            "all_essential_artifacts_invocation_bound": status == "passed",
            "invocation_bound_artifacts": invocation_bound_artifacts if checks_ok else None,
            "unbound_essential_artifacts": unbound_essential_artifacts if checks_ok else None,
            "all_checked_artifacts_bep_digest_bound": (
                bool(bep_artifact_bindings) and not artifacts_without_bep_digest
                if checks_ok
                else False
            ),
            "artifacts_without_bep_digest": (
                artifacts_without_bep_digest if checks_ok else None
            ),
            "workspace_fingerprint_scope": [
                ".rt",
                ".rs",
                ".antt",
                ".bzl",
                ".bazel",
                "BUILD",
                "BUILD.bazel",
                "MODULE.bazel",
                "MODULE.bazel.lock",
                "WORKSPACE",
                "WORKSPACE.bazel",
                ".bazelrc",
                ".bazelversion",
            ],
            "note": (
                "Requires BEP digest and length for the primary target output and binds sibling "
                "artifacts via BEP digests, cryptographic proof links, byte identity, or "
                "invocation-private test output. Emits status='passed' and verified_proof_kind "
                "only when every essential artifact is invocation-bound; when secondary siblings "
                "lack BEP digests, emits status='partial' with verified_proof_kind=null. "
                "Workspace stability fingerprints sources and Bazel build definitions under "
                "prove_dir only (not external repositories). Shared disk-cache hits reuse "
                "verified action outputs and do not establish fresh prover execution; this check "
                "does not protect against adversarial local processes with write access."
            ),
        },
    }
    if mode == "library":
        report.update(
            {
                "typing_sha256": typing_sha,
                "theorem_sha256": theorem_sha,
                "theorem": theorem_summary,
            }
        )
    elif mode == "program":
        report.update(
            {
                "binary_name": binary_name,
                "binary_sha256": binary_sha,
                "verdict_sha256": verdict_sha,
                "theorem_sha256": theorem_sha,
                "proof_evidence": proof_evidence,
                "theorem": theorem_summary,
            }
        )
    else:
        report.update(
            {
                "test_script_sha256": test_script_sha,
                "harness": harness_info,
                "io_harness": io_harness_info,
                "tested_crate_theorem_sha256": tested_crate_theorem_sha,
                "tested_crate_theorem": tested_crate_theorem,
                "tests": tests_info,
            }
        )

    goals_summary = (
        f"{open_goals_value} open goals"
        if open_goals_value is not None
        else f"open goals not established (bazel exit {rc})"
    )
    output_lines = [*errors, *goal_lines, goals_summary]
    if status == "passed":
        if mode == "library":
            assert theorem_summary is not None
            output_lines.append(
                f"proof_kind={proof_kind} target={normalize_label(target)} crate={crate_name} "
                f"claims={theorem_summary['proved_claims']} axioms={theorem_summary['axioms_count']} "
                f"openrattle={commit[:12]} compiler={compiler_sha[:16]}"
            )
        elif mode == "program":
            assert theorem_summary is not None and binary_sha is not None
            output_lines.append(
                f"proof_kind={proof_kind} target={normalize_label(target)} crate={crate_name} "
                f"binary_sha256={binary_sha} claims={theorem_summary['proved_claims']} "
                f"axioms={theorem_summary['axioms_count']} "
                f"openrattle={commit[:12]} compiler={compiler_sha[:16]}"
            )
        else:
            assert harness_info is not None and tests_info is not None
            output_lines.append(
                f"proof_kind={proof_kind} target={normalize_label(target)} crate={crate_name} "
                f"passed={tests_info['passed_count']} failed={tests_info['failed_count']} "
                f"ignored={tests_info['ignored_count']} "
                f"harness_sha256={harness_info['binary_sha256']} axioms=0 "
                f"openrattle={commit[:12]} compiler={compiler_sha[:16]}"
            )

    elif status == "partial":
        bound_str = ",".join(invocation_bound_artifacts) or "none"
        unbound_str = ",".join(unbound_essential_artifacts) or "none"
        if mode == "program":
            assert theorem_summary is not None and binary_sha is not None
            output_lines.append(
                f"status=partial verification_level={verification_level} verified_proof_kind=none "
                f"requested_proof_kind={proof_kind} target={normalize_label(target)} crate={crate_name} "
                f"binary_sha256={binary_sha} claims={theorem_summary['proved_claims']} "
                f"axioms={theorem_summary['axioms_count']} bound={bound_str} unbound={unbound_str} "
                f"openrattle={commit[:12]} compiler={compiler_sha[:16]}"
            )
        elif mode == "test":
            assert harness_info is not None and tests_info is not None
            output_lines.append(
                f"status=partial verification_level={verification_level} verified_proof_kind=none "
                f"requested_proof_kind={proof_kind} target={normalize_label(target)} crate={crate_name} "
                f"passed={tests_info['passed_count']} failed={tests_info['failed_count']} "
                f"ignored={tests_info['ignored_count']} "
                f"harness_sha256={harness_info['binary_sha256']} axioms=0 "
                f"bound={bound_str} unbound={unbound_str} "
                f"openrattle={commit[:12]} compiler={compiler_sha[:16]}"
            )
        else:
            output_lines.append(
                f"status=partial verification_level={verification_level} verified_proof_kind=none "
                f"requested_proof_kind={proof_kind} target={normalize_label(target)} crate={crate_name} "
                f"bound={bound_str} unbound={unbound_str} "
                f"openrattle={commit[:12]} compiler={compiler_sha[:16]}"
            )

    return report, output_lines


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    if len(args) == 2 and args[0] == "--fingerprint-workspace":
        print(sha256_workspace_inputs(Path(args[1])))
        return 0
    if len(args) not in (12, 13):
        print(
            "usage: verdict.py MODE LOG BEP RC TARGET PROVE_DIR REPO_ROOT "
            "COMMIT COMPILER_SHA COMPILER_LABEL REPORT_PATH COMPILER_STAMP [SOURCES_BEFORE]",
            file=sys.stderr,
        )
        return 2
    (
        mode,
        log_path,
        bep_path,
        rc_str,
        target,
        prove_dir_str,
        repo_root_str,
        commit,
        compiler_sha,
        expected_compiler_label,
        report_path,
        compiler_stamp,
    ) = args[:12]
    sources_before = args[12] if len(args) == 13 and args[12] else None
    rc = int(rc_str)
    if report_path:
        Path(report_path).unlink(missing_ok=True)
    report, output_lines = evaluate_prove_run(
        mode=mode,
        log_path=Path(log_path),
        bep_path=Path(bep_path),
        rc=rc,
        target=target,
        prove_dir=Path(prove_dir_str),
        repo_root=Path(repo_root_str),
        commit=commit,
        compiler_sha=compiler_sha,
        expected_compiler_label=expected_compiler_label,
        compiler_stamp=compiler_stamp,
        workspace_sources_before=sources_before,
    )
    try:
        for line in output_lines:
            sys.stdout.write(line + "\n")
        sys.stdout.flush()
    except OSError as exc:
        print(f"tools/rattle/prove: FAIL: cannot write summary to stdout: {exc}", file=sys.stderr)
        return 1
    if report["status"] == "failed":
        for reason in report["failure_reasons"]:
            print(f"tools/rattle/prove: FAIL: {reason}", file=sys.stderr)
    elif report["status"] == "partial":
        unbound = report["evidence_scope"].get("unbound_essential_artifacts") or []
        print(
            "tools/rattle/prove: PARTIAL: essential artifact(s) checked on disk without BEP digest: "
            + ", ".join(unbound),
            file=sys.stderr,
        )
    if report_path:
        out = Path(report_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        payload = json.dumps(report, indent=2, sort_keys=True) + "\n"
        fd, tmp_name = tempfile.mkstemp(prefix=f".{out.name}.", suffix=".tmp", dir=out.parent)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                fh.write(payload)
            os.replace(tmp_name, out)
        except Exception:
            Path(tmp_name).unlink(missing_ok=True)
            raise
    return 0 if report["status"] in ("passed", "partial") else (rc if rc != 0 else 1)


if __name__ == "__main__":
    raise SystemExit(main())
