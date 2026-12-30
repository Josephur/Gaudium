"""Living Gaudi 2 hardware facts reader and concurrent-safe appender (#1378)."""
from datetime import date as _date
import fcntl
import os
from pathlib import Path
import re
import stat
import tempfile

CATEGORIES = ("hardware", "tpc-isa", "compiler", "memory", "scheduling", "correctness")
STATES = ("verified", "suspected", "disproved")
EVIDENCE = ("A", "B", "C", "D")
FIELDS = ("Category", "State", "Evidence", "Date", "Fact", "What to do", "Numbers", "Source")

HEADING = re.compile(r"^### \[G2-(\d{3,})\] (.+)$")
DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
FIELD_RE = re.compile(r"^- \*\*([A-Za-z ]+):\*\* (.*)$")


def default_path(repo_root):
    return Path(repo_root) / "docs/gaudi2-facts.md"


def _lock_path(target):
    resolved = Path(target).resolve()
    return resolved.parent / f".{resolved.name}.lock"


def _clean_single_line(name, value):
    if not isinstance(value, str):
        raise ValueError(f"{name} must be text")
    cleaned = " ".join(value.replace("\r", " ").replace("\n", " ").split())
    if not cleaned:
        raise ValueError(f"{name} must not be empty")
    if len(cleaned) > 2000:
        raise ValueError(f"{name} must be at most 2000 characters")
    return cleaned


def parse_entries(text):
    """Parse structured `### [G2-NNN] Title` entries from a facts markdown document."""
    entries = []
    current = None
    for raw in text.splitlines():
        m = HEADING.match(raw)
        if m:
            if current is not None:
                entries.append(current)
            current = {
                "num": int(m.group(1)),
                "id": f"G2-{int(m.group(1)):03d}",
                "title": m.group(2).strip(),
            }
            continue
        if current is None:
            continue
        fm = FIELD_RE.match(raw)
        if fm:
            key = fm.group(1).strip()
            if key in FIELDS:
                current[key.lower().replace(" ", "_")] = fm.group(2).strip()
    if current is not None:
        entries.append(current)
    return entries


def load_entries(path):
    p = Path(path)
    if not p.is_file():
        return []
    return parse_entries(p.read_text(encoding="utf-8"))


def format_entry(num, title, category, state, evidence, when, fact, guidance, numbers, source):
    eid = f"G2-{num:03d}"
    return (
        f"### [{eid}] {title}\n"
        f"- **Category:** {category}\n"
        f"- **State:** {state}\n"
        f"- **Evidence:** {evidence}\n"
        f"- **Date:** {when}\n"
        f"- **Fact:** {fact}\n"
        f"- **What to do:** {guidance}\n"
        f"- **Numbers:** {numbers}\n"
        f"- **Source:** {source}\n"
    )


def validate_entry(title, fact, guidance, numbers, evidence, source, state,
                   category="hardware", when=None):
    title = _clean_single_line("title", title)
    fact = _clean_single_line("fact", fact)
    guidance = _clean_single_line("guidance", guidance)
    numbers = _clean_single_line("numbers", numbers)
    source = _clean_single_line("source", source)
    if category not in CATEGORIES:
        raise ValueError(f"category must be one of {', '.join(CATEGORIES)}, not {category!r}")
    if state not in STATES:
        raise ValueError(f"state must be one of {', '.join(STATES)}, not {state!r}")
    evidence = str(evidence).strip().upper()
    if evidence not in EVIDENCE:
        raise ValueError(f"evidence must be one of {', '.join(EVIDENCE)}, not {evidence!r}")
    if state == "verified" and evidence == "D":
        raise ValueError(
            "an inference (evidence D) cannot be entered as verified; use --state suspected or provide evidence A, B, or C"
        )
    if when is None:
        when = _date.today().isoformat()
    else:
        when = str(when).strip()
        if not DATE_RE.fullmatch(when):
            raise ValueError("date must be YYYY-MM-DD")
    return dict(
        title=title, category=category, state=state, evidence=evidence,
        date=when, fact=fact, what_to_do=guidance, numbers=numbers, source=source,
    )


def append_entry(path, title, fact, guidance, numbers, evidence, source, state,
                 category="hardware", when=None):
    """Append one validated hardware fact under an exclusive file lock with atomic replace."""
    entry = validate_entry(title, fact, guidance, numbers, evidence, source, state,
                           category=category, when=when)
    target = Path(path).resolve()
    target.parent.mkdir(parents=True, exist_ok=True)
    lock_file = _lock_path(target)
    with lock_file.open("a") as lf:
        fcntl.flock(lf, fcntl.LOCK_EX)
        existing = target.read_text(encoding="utf-8") if target.is_file() else (
            "# Gaudi 2 (HL-225) Living Hardware Facts\n\n---\n"
        )
        entries = parse_entries(existing)
        next_num = max((e["num"] for e in entries), default=0) + 1
        block = format_entry(
            next_num, entry["title"], entry["category"], entry["state"], entry["evidence"],
            entry["date"], entry["fact"], entry["what_to_do"], entry["numbers"], entry["source"],
        )
        sep = "\n" if existing.endswith("\n\n") else ("\n\n" if existing.endswith("\n") else "\n\n")
        if existing.endswith("---\n"):
            sep = "\n"
        updated = existing + sep + block
        mode = stat.S_IMODE(target.stat().st_mode) if target.is_file() else 0o644
        fd, tmp_name = tempfile.mkstemp(prefix=f".{target.name}.", suffix=".tmp", dir=str(target.parent))
        try:
            os.fchmod(fd, mode)
            with os.fdopen(fd, "w", encoding="utf-8") as tmp:
                tmp.write(updated)
            os.replace(tmp_name, target)
        except BaseException:
            Path(tmp_name).unlink(missing_ok=True)
            raise
    entry["num"] = next_num
    entry["id"] = f"G2-{next_num:03d}"
    return entry


def render_summary(entries):
    lines = []
    for e in entries:
        lines.append(
            f"[{e['id']}] ({e.get('state','?')}, evidence {e.get('evidence','?')}, {e.get('date','?')}) "
            f"{e['title']} — {e.get('what_to_do', e.get('fact', ''))}"
        )
    return "\n".join(lines)


def startup_banner(path, recent=5):
    """Compact startup banner showing the facts file path and its newest entries."""
    p = Path(path)
    entries = load_entries(p)
    lines = [f"Gaudi 2 hardware facts: {p} ({len(entries)} entries; read with `tools/rapid facts`, extend with `tools/rapid facts add`)"]
    if entries and recent > 0:
        lines.append(f"Newest {min(len(entries), recent)} entries:")
        for e in entries[-recent:]:
            lines.append(
                f"  - [{e['id']}] ({e.get('state','?')}, {e.get('evidence','?')}, {e.get('date','?')}) {e['title']}"
            )
    return "\n".join(lines)
