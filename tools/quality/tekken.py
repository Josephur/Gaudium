"""The chat form of a Mistral Tekken checkpoint (NemoChonk) for the quality tools, as token ids.

Such a checkpoint has `tekken.json` and `params.json`, and no `tokenizer_config.json`, `config.json` or chat template.
The engine builds its prompts itself (gaudium/src/model_text/mistral_chat.rs), and this gives the same ids:

    <s> [AVAILABLE_TOOLS]..[/AVAILABLE_TOOLS] [MODEL_SETTINGS]{"reasoning_effort": "low"}[/MODEL_SETTINGS] [INST]..[/INST]

Control tokens are placed by their id. All other text is data, which must not turn into a control token.
"""
import functools
import json
import os
import re

OFF = "low"     # what the engine's --no-think asks for: the model has no level without reasoning


class Tekken:
    def __init__(self, path):
        with open(path, encoding="utf-8") as f:
            d = json.load(f)
        self.controls = d["config"]["default_num_special_tokens"]   # ids below are control tokens
        self.ids = {t["token_str"]: t["rank"] for t in d["special_tokens"]}
        self.efforts = d.get("model_settings_builder", {}).get("reasoning_effort", {}).get("values", ["low", "high", "max"])

    def id(self, name):
        if name not in self.ids:
            raise SystemExit(f"quality: tekken.json has no control token {name}")
        return self.ids[name]

    def check_data(self, ids):
        """`gaudium --tokenize` reads control tokens in a text. The engine does not where the text is a message."""
        bad = sorted({i for i in ids if i < self.controls})
        if bad:
            names = {v: k for k, v in self.ids.items()}
            raise SystemExit(f"quality: a text holds the control token {names.get(bad[0], bad[0])}; take a text without it")
        return ids

    def turn(self, encode, ask, tools=None, effort=OFF):
        """The ids before and after the text `ask` of a one-message conversation, and those of `ask`."""
        if effort not in self.efforts:
            raise SystemExit(f"quality: this checkpoint has no reasoning effort {effort!r}, it has {self.efforts}")
        head = [self.id("<s>")]
        if tools:
            listed = [{"type": t.get("type", "function"), "function": {"name": t["function"]["name"], "description": t["function"].get("description") or "",
                                                                       "parameters": t["function"].get("parameters") or {}}} for t in tools]
            head += [self.id("[AVAILABLE_TOOLS]")] + encode(json.dumps(listed, ensure_ascii=False)) + [self.id("[/AVAILABLE_TOOLS]")]
        head += [self.id("[MODEL_SETTINGS]")] + encode(json.dumps({"reasoning_effort": effort})) + [self.id("[/MODEL_SETTINGS]"), self.id("[INST]")]
        return head, encode(ask) if ask else [], [self.id("[/INST]")]

    def answer(self, ids):
        """A reply without its reasoning and end token. Empty when the reasoning never ended."""
        start, end = self.id("[THINK]"), self.id("[/THINK]")
        if end in ids:
            ids = ids[len(ids) - ids[::-1].index(end):]
        if start in ids:
            return []
        return [i for i in ids if i != self.id("</s>")]


@functools.lru_cache(maxsize=None)
def _read(path):
    return Tekken(path)


def of(model_dir):
    """The Tekken form of a checkpoint, None where the engine takes another tokenizer first."""
    if any(os.path.isfile(os.path.join(model_dir, f)) for f in ("tokenizer.json", "tiktoken.model")):
        return None
    path = os.path.join(model_dir, "tekken.json")
    return _read(path) if os.path.isfile(path) else None


def call(text):
    """(name, arguments) of a reply's only tool call, None without exactly one."""
    calls = text.split("[TOOL_CALLS]")[1:]
    m = re.fullmatch(r"\s*([\w.-]+)\s*\[ARGS\](.*)", calls[0], re.S) if len(calls) == 1 else None
    try:
        args = json.loads(m.group(2)) if m else None
    except ValueError:
        return None
    return (m.group(1), args) if isinstance(args, dict) else None
