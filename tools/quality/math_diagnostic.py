"""Separate cap diagnostic for chat_screen's six math tasks. Never change the original scores."""
import re
from pathlib import Path

import chat_screen
from check_serving import token_arrays

REPLAY = 256
EXTENDED = 1024


def request(fields, cap):
    if fields["max_tokens"] != REPLAY:
        raise ValueError("the original math budget changed")
    return dict(fields, max_tokens=cap, gaudium_return_tokens=True)


def cases(cap):
    if cap not in (REPLAY, EXTENDED):
        raise ValueError("unexpected diagnostic cap")
    for name, fields, want in chat_screen.cases():
        if name.startswith("math-"):
            yield name, request(fields, cap), want


def run(base, alias, folder):
    """Replay the control for token evidence, then run the same prompts with a longer cap."""
    folder = Path(folder)
    folder.mkdir()
    for cap in (REPLAY, EXTENDED):
        chat_screen.run(base, alias, folder / str(cap), requests=cases(cap))


def grade(choice, want):
    """Separate the original rubric from a conservative reading of a completed final line."""
    message = choice["message"]
    reason = choice["finish_reason"]
    if reason not in ("stop", "length") or message.get("tool_calls") or not message.get("content"):
        raise ValueError("expected a text answer")
    last = message["content"].strip().split("\n")[-1]
    strict = chat_screen.passed("math", want, choice)
    literal = re.fullmatch(r"ANSWER=-?[0-9]+", last) is not None
    # Only take a terminal integer in an answer line or a direct conclusion.
    # Intermediate arithmetic, ambiguous prose and unfinished answers need review.
    answer = re.fullmatch(r"ANSWER\s*=\s*(-?[0-9]+|-?[0-9]{1,3}(?:,[0-9]{3})+)", last)
    if not answer:
        answer = re.search(
            r"\b(?:answer|solution|result|sum|remainder|total)\b[^.?!]*?\bis\s+(?:x\s*=\s*)?(-?[0-9]+)\.?$",
            last, re.I,
        )
    if not answer and last.count(r"\boxed") == 1:
        answer = re.search(r"\\boxed\{(-?[0-9]+)\}\s*(?:\\\]|\\\)|\$\$?)?\.?$", last)
    value = int(answer[1].replace(",", "")) if answer and reason == "stop" else None
    return {"truncated": reason == "length", "literal_format": literal, "strict": strict, "value": value,
            "numeric": None if value is None else value == want, "last_line": last}


def verify(original, control, extended, want):
    """The old archive has visible text. The two diagnostic requests also have token IDs."""
    old, short, long = [r["choices"][0] for r in (original, control, extended)]
    if len({r["usage"]["prompt_tokens"] for r in (original, control, extended)}) != 1:
        raise ValueError("different prompt lengths")
    if (old != short or original["usage"]["completion_tokens"] != control["usage"]["completion_tokens"]):
        raise ValueError("replay differs from archived choice or length")
    short_ids, = token_arrays(control)
    long_ids, = token_arrays(extended)
    for choice, ids, cap in ((short, short_ids, REPLAY), (long, long_ids, EXTENDED)):
        if len(ids) > cap or (choice["finish_reason"] == "length" and len(ids) != cap):
            raise ValueError("invalid completion length")
    if short_ids != long_ids[:len(short_ids)] or not long["message"]["content"].startswith(old["message"]["content"]):
        raise ValueError("extended answer changed the prefix")
    if short["finish_reason"] == "stop" and (short != long or short_ids != long_ids):
        raise ValueError("a completed reply changed")
    return {"original": grade(old, want), "extended": grade(long, want), "matched_tokens": len(short_ids),
            "completion_tokens": len(long_ids), "expected": want}


def compare(alias, originals, diagnostics):
    """Use the original and new archive directories keyed by the same format names."""
    if len(originals) < 2 or originals.keys() != diagnostics.keys():
        raise ValueError("need matching formats")
    folders = [Path(p).resolve() for p in [*originals.values(), *diagnostics.values()]]
    if len(set(folders)) != len(folders):
        raise ValueError("each archive needs a separate directory")
    results = {mode: {} for mode in originals}
    for name, fields, want in chat_screen.cases():
        if not name.startswith("math-"):
            continue
        lengths = set()
        for mode, folder in originals.items():
            old = chat_screen.read_reply(folder, name, fields, alias)
            lengths.add(old["usage"]["prompt_tokens"])
            new = [chat_screen.read_reply(Path(diagnostics[mode]) / str(cap), name,
                                          request(fields, cap), alias)
                   for cap in (REPLAY, EXTENDED)]
            results[mode][name] = verify(old, *new, want)
        if len(lengths) != 1:
            raise ValueError(f"{name}: different prompt lengths across formats")
    return results
