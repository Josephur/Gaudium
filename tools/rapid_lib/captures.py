"""Identify which control, placement and workload produced a saved graph or kernel list."""
import hashlib
import json
from pathlib import Path
import re

HEADER = "#rapid-capture-v1\t"
KEYS = ("engine", "model", "cards", "context", "kv", "phase", "prefix", "rows")


def unpack(path):
    path = Path(path)
    if path.stat().st_size > 16 << 20:
        raise ValueError("capture exceeds 16 MiB")
    raw = path.read_text()
    if not raw.startswith(HEADER):
        return None, raw
    header, _, body = raw.partition("\n")
    info = json.loads(header.removeprefix(HEADER))
    if (not isinstance(info, dict) or set(info) - {"control", "settings"} != set(KEYS) | {"digest", "kind"}
            or hashlib.sha384(body.encode()).hexdigest() != info["digest"]):
        raise ValueError("damaged capture header or data. Pull a fresh control capture")
    return info, body


def tag(path, identity, kind, batch=None):
    """Called by the queue adapter on a verified, local control capture. `batch` is its round from
    `results.parse`, which knows the control."""
    path = Path(path)
    if kind not in ("graphs", "kernels"):
        raise ValueError("unknown capture type")
    previous, body = unpack(path)
    meta = {k: identity[k] for k in KEYS}
    # Graphs fit only the control they came from: the digest of its baseline, if one was given, and
    # the engine settings behind everything a baseline does not name.
    meta.update({k: v for k, v in (("control", (batch or {}).get("baseline")),
                                   ("settings", (batch or {}).get("resolved"))) if v})
    meta.update(kind=kind, digest=hashlib.sha384(body.encode()).hexdigest())
    if previous:
        if any(previous[k] != meta[k] for k in previous.keys() & meta.keys()):
            raise ValueError("capture identity changed")
        if not meta.keys() - previous.keys():
            return
        meta = {**previous, **meta}
    temp = path.with_suffix(path.suffix + ".part")
    temp.write_text(HEADER + json.dumps(meta, sort_keys=True) + "\n" + body)
    temp.replace(path)


def check(info, kind, expected):
    if not info:
        raise ValueError("capture has no workload identity. Get a fresh capture with Rapid status or a completed run")
    for key, value in dict(expected, kind=kind).items():
        if info.get(key) != value:
            raise ValueError(f"capture {key} is {info.get(key)!r}, requested {value!r}. Use a matching control capture")


def check_control(info, line):
    """An order is a rearrangement of one control's graphs. Another control has other graphs."""
    wanted = hashlib.sha384((line + "\n").encode()).hexdigest() if line else None
    had = (info or {}).get("control")
    if had != wanted:
        own = "the engine's own program"
        made = "another baseline" if had and wanted else "a baseline" if had else own
        raise ValueError(f"capture was made with {made} as control, this batch uses {'a baseline' if wanted else own}. "
                         "Capture the graphs again in a session with this control")


def facts(settings):
    """Engine settings as a dictionary, without what changes only when a program is built."""
    return {k: v for k, v in (item.split("=", 1) for item in settings.split("\t")) if k != "prewarm"}


# TODO(proof #1217): every order of a round comes from one control, under engine settings the runner can compare.
def same_settings(info, others, session=None):
    """The engine settings the captures of one round share. `session` names a loaded engine's, if known."""
    own = info.get("settings")
    if not own:
        raise ValueError("capture does not name the engine settings of its control. Capture the graphs again with the current runner")
    for other, what in ((others, "the round's other captures"), (session, "the loaded session")):
        if other and facts(other) != facts(own):
            a, b = facts(own), facts(other)
            keys = sorted(k for k in a.keys() | b.keys() if a.get(k) != b.get(k))
            raise ValueError(f"capture was made with other engine settings than {what} ({', '.join(keys)}). Capture the graphs again")
    return own


def active(path, engine):
    info, body = unpack(path)
    check(info, "kernels", {"engine": engine})
    pins = {}
    for record in body.splitlines():
        name, count, pin = record.split("\t")
        if (name in pins or not name.endswith(".o") or int(count) <= 0
                or not re.fullmatch("[a-f0-9]{96}", pin)):
            raise ValueError("invalid control kernel list")
        pins[name] = pin
    if not pins:
        raise ValueError("no kernel binds recorded for this control")
    return pins
