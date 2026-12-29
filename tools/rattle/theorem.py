"""Read and validate OpenRattle library proof artifacts (`.theorem` and `.typing`).

Both artifacts are files of the pinned compiler's kind `proof`:

    rattle <16-hex compiler stamp> proof\\n
    <u64 length><link versions><8-byte checksum of the link versions>
    <logic list: one line per library or accepted axiom>\\0
    <payload><8-byte checksum of the payload>
    <interface><u64 length of the interface>

The stamp must be the one of the accepted compiler, which the caller names.
The link versions end with their own checksum. The payload ends with a length
byte and the first 16 bytes of the interface, which tie the two halves
together. The interface carries its own SHA-256 over its table and every block
of its body. This module checks all of these, so a truncated, damaged or
spliced file fails closed, and then tells the two artifacts apart by the
checks that their link records name:

  `.theorem`  the untyped link theorem: it records the checked modules
              `Rattle-<crate>-crate-link` and `-link-claims`, and no typing.
  `.typing`   the typing step's output: it repeats those records and adds one
              for `Rattle-<crate>-crate-typing`, which read the link interface.

No checksum covers the logic list. Its lines are read (an `axiom: NAME` line
counts as an axiom) and its SHA-256 is reported, so that a caller can require
two artifacts to have been made in one logic.

The formats follow `compiler/encoding/src/{file,checksum}.rt`,
`compiler/cli/rattle/src/proofs.rt`, `compiler/backend/link/versions/src/lib.rt`,
`compiler/proving/known-logic/src/lib.rt` and
`compiler/antt-facade/src/interface.rs` of the pinned OpenRattle revision. The
payload's encoded layers are not decoded: records and declarations are found by
their JSON text inside the validated bytes.
"""

from __future__ import annotations

import hashlib
import json
import re
import struct
from pathlib import Path
from typing import Any

HEADER_RE = re.compile(rb"^rattle ([0-9a-f]{16}) proof\n")
TAIL_LENGTH_BYTES = 8
HEAD_CHECKSUM_BYTES = 8
# The payload ends with a 16-byte list (length byte 0x10) of the interface's first bytes.
TIE_BYTES = 16
INTERFACE_NUMBER_BYTES = 16
INTERFACE_HASH_BYTES = 32
INTERFACE_SHARE = 1 << 20
MIN_INTERFACE_BYTES = 2 * INTERFACE_NUMBER_BYTES + INTERFACE_HASH_BYTES

_MASK64 = (1 << 64) - 1
_FOR_WORD = 0xD6B1_4C93_7E25_A8F7
_FOR_STATE = 0x8F3A_D52C_69E4_1B7D
_BLOCK_BYTES = 32

_RECORD_RE = re.compile(rb'\{"checked":\[')
_ITEM_RE = re.compile(rb'\{"axiom":')
_ANY_TYPING_MODULE_RE = re.compile(r"Rattle-.+-crate-typing(?:-.+)?")
_LOGIC_AXIOM = "axiom: "


def _mix(state: int, word: int) -> int:
    mixed = state ^ ((word * _FOR_WORD) & _MASK64)
    return ((((mixed << 29) | (mixed >> 35)) & _MASK64) * _FOR_STATE) & _MASK64


def head_checksum(payload: bytes) -> bytes:
    """The eight bytes with which the pinned compiler ends an encoded payload."""
    whole = len(payload) // _BLOCK_BYTES
    first = second = third = fourth = _FOR_STATE
    words = struct.unpack_from(f"<{whole * 4}Q", payload, 0)
    for at in range(0, len(words), 4):
        first = _mix(first, words[at])
        second = _mix(second, words[at + 1])
        third = _mix(third, words[at + 2])
        fourth = _mix(fourth, words[at + 3])
    rest = payload[whole * _BLOCK_BYTES :]
    last = struct.unpack("<4Q", rest + bytes(_BLOCK_BYTES - len(rest)))
    total = len(payload) & _MASK64
    for lane, word in zip((first, second, third, fourth), last):
        total = _mix(total, _mix(lane, word))
    return struct.pack("<Q", total)


def interface_hash(table: bytes, body: bytes) -> bytes:
    """The SHA-256 that ends an interface: its table, then the hash of each 1 MiB of its body."""
    shares = b"".join(
        hashlib.sha256(body[at : at + INTERFACE_SHARE]).digest()
        for at in range(0, len(body), INTERFACE_SHARE)
    )
    whole = hashlib.sha256()
    for part in (table, shares):
        whole.update(struct.pack("<Q", len(part)))
        whole.update(part)
    return whole.digest()


def _validate_interface(tail: bytes, label: str) -> str:
    """Check the interface's own hash over its table and body. Returns the hash in hexadecimal."""
    numbers = tail[: 2 * INTERFACE_NUMBER_BYTES]
    if len(tail) < MIN_INTERFACE_BYTES or not re.fullmatch(rb"[0-9a-f]{32}", numbers):
        raise ValueError(f"{label}: interface tail has no checksum and length (truncated or corrupt)")
    table_end = 2 * INTERFACE_NUMBER_BYTES + int(numbers[INTERFACE_NUMBER_BYTES:], 16)
    body_end = len(tail) - INTERFACE_HASH_BYTES
    if table_end > body_end:
        raise ValueError(f"{label}: interface table exceeds its tail (truncated or corrupt)")
    stored = tail[body_end:]
    if interface_hash(tail[2 * INTERFACE_NUMBER_BYTES : table_end], tail[table_end:body_end]) != stored:
        raise ValueError(f"{label}: interface hash mismatch (damaged or modified interface tail)")
    return stored.hex()


def logic_axioms(logic: bytes, label: str) -> list[str]:
    """The axioms that a logic list accepts: its lines `axiom: NAME`."""
    try:
        lines = logic.decode("utf-8").split("\n")
    except UnicodeDecodeError:
        raise ValueError(f"{label}: logic list is not text (damaged or modified)") from None
    return sorted({line[len(_LOGIC_AXIOM) :] for line in lines if line.startswith(_LOGIC_AXIOM)})


_logic_axioms = logic_axioms


def validate_proof_envelope(
    data: bytes, path_label: str = "proof artifact", *, expected_stamp: str
) -> dict[str, Any]:
    """Validate the header and its stamp, the version checksum, the footer, the payload
    checksum, the head-to-tail tie and the interface hash."""
    m = HEADER_RE.match(data)
    if not m:
        raise ValueError(f"{path_label}: missing or invalid OpenRattle proof header")
    stamp = m.group(1).decode("ascii")
    if stamp != expected_stamp:
        raise ValueError(
            f"{path_label}: compiler stamp {stamp} is not the accepted compiler's "
            f"{expected_stamp} (made by another compiler, or a modified header)"
        )
    if len(data) < m.end() + TAIL_LENGTH_BYTES:
        raise ValueError(f"{path_label}: proof artifact is too short ({len(data)} bytes)")

    tail_len = struct.unpack("<Q", data[-TAIL_LENGTH_BYTES:])[0]
    head_len = len(data) - TAIL_LENGTH_BYTES - tail_len
    if tail_len < MIN_INTERFACE_BYTES or head_len <= m.end():
        raise ValueError(
            f"{path_label}: tail length {tail_len} does not fit the file ({len(data)} bytes; "
            "truncated or corrupt)"
        )
    head = data[:head_len]
    tail = data[head_len:-TAIL_LENGTH_BYTES]

    # After the header: the link versions with their length, the logic list, a zero byte, the contents.
    versions_at = m.end() + 8
    if head_len < versions_at:
        raise ValueError(f"{path_label}: head has no version list (truncated or corrupt)")
    logic_at = versions_at + struct.unpack_from("<Q", head, m.end())[0]
    if logic_at > head_len or logic_at - versions_at < HEAD_CHECKSUM_BYTES:
        raise ValueError(
            f"{path_label}: link versions do not fit the head (truncated or corrupt)"
        )
    # The versions are an encoded payload of their own, which ends with its checksum.
    versions = head[versions_at:logic_at]
    if head_checksum(versions[:-HEAD_CHECKSUM_BYTES]) != versions[-HEAD_CHECKSUM_BYTES:]:
        raise ValueError(
            f"{path_label}: link version checksum mismatch (damaged or modified proof header)"
        )
    logic_end = head.find(b"\0", logic_at)
    if logic_end < 0:
        raise ValueError(f"{path_label}: head has no logic list (truncated or corrupt)")
    logic = head[logic_at:logic_end]
    contents = head[logic_end + 1 :]
    if len(contents) < 1 + TIE_BYTES + HEAD_CHECKSUM_BYTES:
        raise ValueError(f"{path_label}: head contents are too short (truncated or corrupt)")

    payload = contents[:-HEAD_CHECKSUM_BYTES]
    if head_checksum(payload) != contents[-HEAD_CHECKSUM_BYTES:]:
        raise ValueError(
            f"{path_label}: head checksum mismatch (damaged or modified proof artifact)"
        )
    if payload[-(1 + TIE_BYTES) :] != bytes([TIE_BYTES]) + tail[:TIE_BYTES]:
        raise ValueError(
            f"{path_label}: head-to-tail checksum mismatch (truncated or modified proof artifact)"
        )

    return {
        "stamp": stamp,
        "head": head,
        "payload": payload,
        "tail": tail,
        "head_len": head_len,
        "tail_len": tail_len,
        "tail_sha256": hashlib.sha256(tail).hexdigest(),
        "interface_hash": _validate_interface(tail, path_label),
        "logic_sha256": hashlib.sha256(logic).hexdigest(),
        "logic_axioms": _logic_axioms(logic, path_label),
    }


def _records(payload: bytes, label: str) -> list[dict[str, Any]]:
    """The link records in a payload: what each check checked, read and wrote."""
    decoder = json.JSONDecoder()
    records: list[dict[str, Any]] = []
    for match in _RECORD_RE.finditer(payload):
        end = payload.find(b"\n", match.start())
        line = payload[match.start() : end if end >= 0 else len(payload)]
        try:
            record, _ = decoder.raw_decode(line.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            raise ValueError(f"{label}: unreadable link record at {match.start()}") from None
        if not isinstance(record.get("checked"), list):
            raise ValueError(f"{label}: malformed link record at {match.start()}")
        if record not in records:
            records.append(record)
    return records


def _strings(value: Any) -> list[str]:
    return [item for item in value if isinstance(item, str)] if isinstance(value, list) else []


def parse_theorem(
    path: Path, expected_crate: str, kind: str = "theorem", *, expected_stamp: str
) -> dict[str, Any]:
    """Validate one proof artifact of the given kind and report its claims, axioms and holes.

    `kind` is `theorem` for the untyped link theorem and `typing` for the typing step's output.
    A file of the other kind is refused, so neither can stand in for the other.
    `expected_stamp` is the stamp of the accepted compiler; a file with another is refused.
    """
    if kind not in ("theorem", "typing"):
        raise ValueError(f"unknown proof artifact kind {kind!r}")
    data = path.read_bytes()
    env = validate_proof_envelope(data, path.name, expected_stamp=expected_stamp)
    payload, tail = env["payload"], env["tail"]

    prefix = f"Rattle-{expected_crate}-crate-link"
    typing_module = f"Rattle-{expected_crate}-crate-typing"
    records = _records(payload, path.name)

    link_records = [r for r in records if {prefix, prefix + "-claims"} <= set(_strings(r["checked"]))]
    for record in link_records:
        if record.get("wrote") != env["interface_hash"]:
            raise ValueError(
                f"{path.name}: the link record for {prefix} wrote interface {record.get('wrote')!r}, "
                f"but the file carries {env['interface_hash']}"
            )
    any_typing = sorted(
        {
            module
            for record in records
            for module in _strings(record["checked"])
            if _ANY_TYPING_MODULE_RE.fullmatch(module)
        }
    )
    typing_records = [r for r in records if typing_module in _strings(r["checked"])]
    if kind == "theorem" and any_typing:
        raise ValueError(
            f"{path.name} is a typing artifact (it records the checked module {any_typing[0]}), "
            "not an untyped link theorem"
        )
    if kind == "typing":
        if not typing_records:
            raise ValueError(
                f"{path.name} does not record checked typing module {typing_module}"
            )
        if not any(env["interface_hash"] in _strings(r.get("read")) for r in typing_records):
            raise ValueError(
                f"{path.name}: the typing check for {typing_module} did not read the link "
                f"interface {env['interface_hash']} that the file carries"
            )

    # Large libraries split link claims into numbered submodules.
    own = re.compile(re.escape(prefix) + r"-claims(?:-'\.piece'[0-9]+(?:_[0-9]+)*)?\..+")
    # Declarations are JSON objects in the interface (tail); payload is also scanned for
    # axioms, holes, and any unexpected injected link-claim declarations.
    decoder = json.JSONDecoder()
    claims: set[str] = set()
    others: set[str] = set()
    payload_link_claims: set[str] = set()
    axioms: set[str] = set()
    items = 0
    sealed = False
    for part_name, part in (("payload", payload), ("interface", tail)):
        for match in _ITEM_RE.finditer(part):
            start = match.start()
            width = 1024
            while True:
                chunk = part[start : start + width]
                try:
                    item, _ = decoder.raw_decode(chunk.decode(errors="replace"))
                    break
                except json.JSONDecodeError:
                    if len(chunk) < width or width >= 1 << 23:
                        raise ValueError(
                            f"{path.name}: unreadable theorem declaration at {start}"
                        ) from None
                    width *= 2
            if part_name == "interface":
                items += 1
            if item["axiom"] is not False:
                axioms.add(str(item["kernel"]))
                continue
            if item["kind"] != "def":
                continue
            kernel = item["kernel"]
            symbol = kernel.get("def", "")
            if part_name == "interface":
                if kernel == {"sealed": prefix + ".theorem"} and item["name"] == "theorem":
                    sealed = True
                if own.fullmatch(symbol):
                    claims.add(symbol)
                elif "-crate-link-claims" in symbol:
                    others.add(symbol)
            else:
                if own.fullmatch(symbol) or "-crate-link-claims" in symbol:
                    payload_link_claims.add(symbol)

    listed: set[str] = set()
    holes = {"payload": 0, "interface": 0}
    for name, part in (("payload", payload), ("interface", tail)):
        listed.update(
            row.decode(errors="replace")
            for row in re.findall(rb"^--@ axioms (.*)$", part, re.M)
            if row != b"[]"
        )
        holes[name] = sum(row != b"[]" for row in re.findall(rb"^--@ holes (.*)$", part, re.M))

    return {
        "expected_crate": expected_crate,
        "artifact_kind": kind,
        "file_sha256": hashlib.sha256(data).hexdigest(),
        "file_size": len(data),
        "header_stamp": env["stamp"],
        "envelope_complete": True,
        "head_checksum_valid": True,
        "interface_hash_valid": True,
        "interface_hash": env["interface_hash"],
        "logic_sha256": env["logic_sha256"],
        "head_bytes": env["head_len"],
        "tail_bytes": env["tail_len"],
        "interface_tail_sha256": env["tail_sha256"],
        "link_records": len(link_records),
        "records": records,
        "total_items": items,
        "sealed_link_theorem": sealed and bool(link_records),
        "typing_module_checked": bool(typing_records),
        "proved_claims": len(claims),
        "other_crate_claims": len(others),
        "other_crate_claim_samples": sorted(others)[:5],
        "payload_link_claims": len(payload_link_claims),
        "item_axioms": sorted(axioms),
        "listed_axioms": sorted(listed),
        "logic_axioms": env["logic_axioms"],
        "axioms_count": len(axioms) + len(listed) + len(env["logic_axioms"]),
        "hole_lists": holes["payload"] + holes["interface"],
        "payload_hole_lists": holes["payload"],
    }


def parse_checked_library_proof(
    theorem_path: Path,
    typing_path: Path,
    expected_crate: str,
    *,
    expected_stamp: str,
) -> dict[str, Any]:
    """Validate a library's `.theorem` and `.typing` as two distinct artifacts of one proof."""
    thm = parse_theorem(theorem_path, expected_crate, kind="theorem", expected_stamp=expected_stamp)
    typ = parse_theorem(typing_path, expected_crate, kind="typing", expected_stamp=expected_stamp)

    if thm["logic_sha256"] != typ["logic_sha256"]:
        raise ValueError(
            f"logic list mismatch between {theorem_path.name} and {typing_path.name}; "
            "the two artifacts were not made in one logic"
        )
    if thm["interface_tail_sha256"] != typ["interface_tail_sha256"]:
        raise ValueError(
            f"interface tail mismatch between {theorem_path.name} and {typing_path.name}; "
            "typing artifact does not correspond to theorem artifact"
        )
    if not thm["link_records"]:
        raise ValueError(
            f"{theorem_path.name} has no record of the checked module "
            f"Rattle-{expected_crate}-crate-link"
        )
    if thm["payload_link_claims"]:
        raise ValueError(
            f"{theorem_path.name} contains {thm['payload_link_claims']} unexpected link-claim "
            "declaration(s) in its payload outside the verified interface"
        )
    if any(r not in typ["records"] for r in thm["records"]):
        raise ValueError(
            f"{typing_path.name} does not repeat the link records of {theorem_path.name}; "
            "typing artifact was not checked from this theorem"
        )
    if not typ["sealed_link_theorem"] or typ["hole_lists"]:
        raise ValueError(f"{typing_path.name} has missing or incomplete checked link theorem")

    # Source all reported claim counts and interface metadata from the BEP-bound `.typing`
    # artifact's verified interface; combine axioms/holes across both artifacts so neither can
    # hide an axiom or open hole.
    axioms = sorted(set(thm["item_axioms"]) | set(typ["item_axioms"]))
    listed = sorted(set(thm["listed_axioms"]) | set(typ["listed_axioms"]))
    excluded = ("artifact_kind", "records", "payload_hole_lists", "payload_link_claims", "file_sha256", "file_size")
    summary = {key: value for key, value in typ.items() if key not in excluded}
    return {
        **summary,
        "head_bytes": thm["head_bytes"],
        "tail_bytes": typ["tail_bytes"],
        "item_axioms": axioms,
        "listed_axioms": listed,
        "axioms_count": len(axioms) + len(listed) + len(typ["logic_axioms"]),
        "hole_lists": thm["hole_lists"] + typ["payload_hole_lists"],
        "typing_module_checked": True,
        "typing_bound_to_theorem": True,
        "theorem_and_typing_distinct": True,
        "typing_head_bytes": typ["head_bytes"],
        "typing_tail_bytes": typ["tail_bytes"],
        "typing_sha256": typ["file_sha256"],
        "typing_size": typ["file_size"],
        "theorem_sha256": thm["file_sha256"],
        "theorem_size": thm["file_size"],
    }
