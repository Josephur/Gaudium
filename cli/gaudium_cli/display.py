"""Terminal output for a single completion and inline attachment previews."""

import base64
import binascii
import os
import sys
import unicodedata

ESC = "\x1b"


def safe_text(value: str) -> str:
    """Keep printable text, tabs and LF. Discard terminal controls and lone surrogates."""
    return "".join(
        c for c in value
        if c in "\t\n" or (unicodedata.category(c) not in ("Cc", "Cs")
                             and unicodedata.bidirectional(c) not in {
                                 "RLO", "LRO", "RLE", "LRE", "PDF", "LRI", "RLI", "FSI", "PDI"
                             })
    )


def _label(value):
    return " ".join(safe_text(value).split())


def _columns(out):
    if hasattr(out, "columns"):
        return out.columns
    try:
        return max(2, os.get_terminal_size(out.fileno()).columns or 80)
    except (OSError, ValueError):
        return 80


def _cells(c):
    # Use a conservative width for ambiguous and joined glyphs when drawing the
    # erasable suffix. Overestimates leave space at the right of the terminal.
    if c.isascii():
        return 1
    if unicodedata.combining(c):
        return 0
    return 2


def _kitty(out, mode):
    if not out.isatty() or mode == "text":
        return False
    term = os.environ.get("TERM", "")
    if os.environ.get("TMUX") or os.environ.get("STY") or term.startswith(("tmux", "screen")):
        return False  # a multiplexer needs a different transmission mechanism
    return mode == "kitty" or term in ("xterm-kitty", "xterm-ghostty") or (
        os.environ.get("TERM_PROGRAM", "").lower() in ("kitty", "ghostty")
    )


def _graphic(out, data, params):
    encoded = base64.standard_b64encode(data).decode("ascii")
    for start in range(0, len(encoded), 4096):
        piece = encoded[start:start + 4096]
        more = int(start + len(piece) < len(encoded))
        header = ("a=T,t=d," + params + ",") if start == 0 else ""
        out.write(f"{ESC}_G{header}q=2,m={more};{piece}{ESC}\\")
    out.write("\r\n")
    out.flush()


def _line(out, text):
    if hasattr(out, "writeline"):
        out.writeline(text)
    else:
        print(text, file=out)


def preview_image(png: bytes, label: str, *, graphics="auto", out=None):
    """Show an attachment label and its caller-generated, size-limited PNG."""
    out = sys.stdout if out is None else out
    _line(out, f"Image  {_label(label)}")
    out.flush()
    if png and _kitty(out, graphics):
        _graphic(out, png, "f=100")


def _dict(value):
    return value if isinstance(value, dict) else {}


def _count(value):
    return max(0, value) if type(value) is int else 0


def _bands(heat, limit):
    count = min(limit, len(heat))
    return [max(heat[i * len(heat) // count:(i + 1) * len(heat) // count])
            for i in range(count)]


class Display:
    """One segment of a turn. Ghosts only occupy uncommitted space on its last row."""

    def __init__(self, out=None, *, graphics="auto", reasoning=False, props=None, radar=False, probes=False):
        self.out = sys.stdout if out is None else out
        self.layout_revision = getattr(self.out, "layout_revision", None)
        self.set_draft = getattr(self.out, "set_draft", None)
        self.tty = self.out.isatty()
        self.effects = self.tty and os.environ.get("TERM") != "dumb"
        self.graphics = graphics
        self.reasoning = reasoning
        self.in_reasoning = False
        # Ghost packets carry no channel. Wait for a visible delta to establish
        # that their preview belongs in the user's transcript.
        self.preview_visible = False
        self.cells = 0
        self.wrote = False
        self.pending = []
        self.overlay = False
        self.solid = self.faded = self.steps = 0
        self.show_radar = radar
        self.show_probes = probes
        self.heat = b""
        self.probe_row = []
        self.probe_token = -1
        self.probes = _dict(_dict(_dict(props).get("insight")).get("mind_reader")).get("probes")
        self.finished = False

    def _clear(self):
        revision = getattr(self.out, "layout_revision", None)
        if revision != self.layout_revision:
            # The layout settled the old line and removed its preview before
            # moving the transcript cursor to the resized viewport.
            self.layout_revision = revision
            self.cells = 0
            self.overlay = False
        if self.overlay:
            self.out.write(ESC + "[K")
            self.overlay = False

    def _text(self, value):
        text = safe_text(value)
        if not text:
            return
        self.wrote = True
        if not self.effects:
            self.out.write(text)
            return
        width = _columns(self.out) - 1
        pieces = []
        for c in text:
            if c == "\n":
                pieces.append("\n")
                self.cells = 0
                continue
            for visible in " " * (8 - self.cells % 8) if c == "\t" else c:
                n = _cells(visible)
                if self.cells and self.cells + n > width:
                    pieces.append("\n")
                    self.cells = 0
                pieces.append(visible)
                self.cells += n
        self.out.write("".join(pieces))

    def _ghost(self, member):
        settle = member.get("settle")
        if self.pending and isinstance(settle, dict):
            kept = min(len(self.pending), _count(settle.get("solid")))
            self.solid += kept
            self.faded += min(len(self.pending) - kept, _count(settle.get("faded")))
            self.steps += 1
            self.pending = []
        tokens = _dict(member.get("draft")).get("tokens")
        if isinstance(tokens, list):
            self.pending = [t for t in tokens if isinstance(t, str)]

    def _draw_draft(self, draft):
        # Reserve the last cell so even a long draft cannot wrap into scrollback.
        room = _columns(self.out) - self.cells - 1
        tail = []
        for c in draft:
            room -= _cells(c)
            if room < 0:
                break
            tail.append(c)
        if tail:
            self.out.write(ESC + "7" + ESC + "[2m" + "".join(tail) + ESC + "[0m" + ESC + "8")
            self.overlay = True

    def _insight(self, member):
        radar = _dict(member.get("radar"))
        heat = radar.get("heat")
        if self.show_radar and isinstance(heat, str):
            try:
                decoded = base64.b64decode(heat, validate=True)
                if len(decoded) == radar.get("n"):
                    self.heat = decoded
            except (ValueError, binascii.Error):
                pass
        frames = member.get("probes")
        if self.show_probes and isinstance(frames, list):
            for frame in frames:
                rows = _dict(frame).get("v")
                start = _dict(frame).get("from")
                if type(start) is not int or start < 0 or not isinstance(rows, list):
                    continue
                for i, row in enumerate(rows, start):
                    if i >= self.probe_token and isinstance(row, list) and row:
                        self.probe_token, self.probe_row = i, row

    def chunk(self, chunk):
        self._clear()
        choices = chunk.get("choices")
        choice = _dict(choices[0]) if isinstance(choices, list) and choices else {}
        delta = _dict(choice.get("delta") or choice.get("message"))
        reason = delta.get("reasoning_content")
        if isinstance(reason, str) and reason:
            self.preview_visible = self.reasoning
        if delta.get("tool_calls"):
            self.preview_visible = False
        if self.tty and self.reasoning and isinstance(reason, str) and reason:
            if not self.in_reasoning:
                self._text("Reasoning\n")
                self.in_reasoning = True
            self._text(reason)
        content = delta.get("content")
        if isinstance(content, str) and content:
            self.preview_visible = True
            if self.in_reasoning:
                self._text("\nAnswer\n")
                self.in_reasoning = False
            self._text(content)
        if self.effects:
            self._ghost(_dict(chunk.get("gaudium_ghost")))
            draft = ""
            if self.pending and self.preview_visible:
                draft = safe_text("".join(self.pending)).replace("\n", "↵").replace("\t", " ")
            handled = self.set_draft(draft) if self.set_draft else False
            if draft and not handled:
                self._draw_draft(draft)
        if self.tty:
            self._insight(_dict(chunk.get("gaudium_insight")))
        self.out.flush()

    def _show_radar(self):
        values = _bands(self.heat, min(60, _columns(self.out) - 1))
        _line(self.out, f"Context radar  ·  {len(self.heat)} chunks  ·  peak heat per band")
        if _kitty(self.out, self.graphics):
            # Paint whole terminal cells so zoom and DPI changes keep band edges sharp.
            cells = [f"{ESC}[48;2;{26 + v * 224 // 255};{44 + v * 144 // 255};{60 + v * 21 // 255}m "
                     for v in values]
            self.out.write("".join(cells) + ESC + "[0m\n")
        else:
            shades = " .:-=+*#%@"
            _line(self.out, "".join(shades[v * (len(shades) - 1) // 255] for v in values))

    def finish(self, completed=True):
        if self.finished:
            return
        self.finished = True
        self._clear()
        if self.set_draft:
            self.set_draft("")
        if self.tty and self.wrote:
            print(file=self.out)
        if completed and self.tty:
            if self.steps:
                _line(self.out, f"Ghost drafts  ·  {self.solid} kept  ·  {self.faded} faded  ·  "
                      f"{self.steps} settled steps")
            if self.heat:
                self._show_radar()
            labels = []
            for i, v in enumerate(self.probe_row):
                if type(v) not in (float, int):
                    continue
                probe = self.probes[i] if isinstance(self.probes, list) and i < len(self.probes) else {}
                name = _dict(probe).get("title") or _dict(probe).get("name")
                label = _label(name) if isinstance(name, str) else f"probe {i + 1}"
                labels.append(f"{label} {v:.2f}")
            if labels:
                _line(self.out, f"Probe scores  ·  token {self.probe_token + 1}  ·  " + "  ·  ".join(labels))
        self.out.flush()
