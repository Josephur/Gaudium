"""Keep session information alongside the native terminal transcript."""

import os
import sys

from prompt_toolkit.data_structures import Size
from prompt_toolkit.utils import get_cwidth

from .display import safe_text


def _clip(text, width):
    text = " ".join(safe_text(str(text)).split())
    if get_cwidth(text) <= width:
        return text
    kept = []
    cells = 1
    for c in text:
        cells += get_cwidth(c)
        if cells > width:
            break
        kept.append(c)
    return "".join(kept) + "…"


class _Transcript:
    def __init__(self, sidebar):
        self.sidebar = sidebar

    def isatty(self):
        return self.sidebar.terminal.isatty()

    def fileno(self):
        return self.sidebar.terminal.fileno()

    @property
    def columns(self):
        self.sidebar.sync_size()
        return self.sidebar.left_width

    def write(self, text):
        bar = self.sidebar
        bar.sync_size()
        # A scroll must move only chat into the terminal's native scrollback.
        # EL also reaches the right edge of the physical terminal.
        if "\n" in text or "\x1b[K" in text or "\x1b_G" in text:
            bar.erase()
        return bar.terminal.write(text)

    def flush(self):
        self.sidebar.refresh()
        self.sidebar.terminal.flush()

    def writeline(self, text):
        bar = self.sidebar
        bar.sync_size()
        if not bar.active:
            self.write(text + "\n")
            return
        width = bar.left_width - 1
        pieces = []
        cells = 0
        for c in safe_text(text).expandtabs(4):
            if c == "\n":
                cells = 0
            else:
                n = get_cwidth(c)
                if cells + n > width:
                    pieces.append("\n")
                    cells = 0
                cells += n
            pieces.append(c)
        self.write("".join(pieces) + "\n")


class Sidebar:
    """A wide-screen rail. The callback yields (section title, list of text lines)."""

    def __init__(self, rows_callback, out=None):
        self.rows = rows_callback
        self.terminal = sys.stdout if out is None else out
        self.out = _Transcript(self)
        self.size = (0, 0)
        self.left_width = 80
        self.active = False
        self.started = False
        self.painted = ()
        self.editor = self.original_size = None

    def start(self):
        self.started = True
        self.sync_size()
        self.refresh()

    def sync_size(self):
        if not self.started or not self.terminal.isatty():
            return
        try:
            size = os.get_terminal_size(self.terminal.fileno())
        except (ValueError, OSError):
            return
        if self.size == size:
            return
        cols, rows = size
        wide = cols >= 96 and rows >= 12 and os.environ.get("TERM") != "dumb"
        old_cols = self.size[0]
        was_wide = self.active
        if old_cols == cols:
            self.erase()  # changing height doesn't reflow the transcript
        else:
            self.painted = ()
        self.active = wide
        self.size = size
        self.left_width = cols - min(43, cols // 3) if wide else cols or 80
        if (wide or was_wide) and (old_cols != cols or wide != was_wide):
            # Keep the previous viewport in native scrollback. It may contain the
            # shell command at startup or reflowed conversation after a resize.
            self.terminal.write("\r\n" * rows + "\x1b[H")

    def _at(self, row):
        return f"\x1b[{row};{self.left_width + 1}H"

    def erase(self):
        if self.painted:
            self.terminal.write("\x1b7" + "".join(
                self._at(i) + "\x1b[K" for i in range(1, len(self.painted) + 1)
            ) + "\x1b8")
            self.painted = ()

    def refresh(self, *_):
        self.sync_size()
        if not self.active:
            return
        cols, height = self.size
        width = cols - self.left_width - 5
        rule = "\x1b[38;5;239m│\x1b[0m  "
        headings = "\x1b[1;38;5;80m"
        body = "\x1b[38;5;252m"
        sections = list(self.rows())[:height]
        # Keep every section in view when one list (such as Tasks) grows long.
        # Use spare rows for detail, sharing them between the larger sections.
        gap = int(height >= 3 * len(sections) - 1)
        available = height - len(sections) - max(0, len(sections) - 1) * gap
        counts = [0] * len(sections)
        while available > 0:
            grew = False
            for i, (_, values) in enumerate(sections):
                if counts[i] < len(values):
                    counts[i] += 1
                    available -= 1
                    grew = True
                    if available == 0:
                        break
            if not grew:
                break
        rows = []
        for (heading, values), shown in zip(sections, counts):
            if rows and gap:
                rows.append(rule)
            hidden = len(values) - shown
            label = f"{heading}  (+{hidden})" if hidden else heading
            rows.append(rule + headings + _clip(label, width) + "\x1b[0m")
            rows.extend(rule + body + _clip(value, width) + "\x1b[0m" for value in values[:shown])
        updates = []
        for i in range(max(len(self.painted), len(rows))):
            line = rows[i] if i < len(rows) else ""
            if i >= len(self.painted) or self.painted[i] != line:
                updates.append(self._at(i + 1) + "\x1b[K" + line)
        if updates:
            self.terminal.write("\x1b7" + "".join(updates) + "\x1b8")
            self.terminal.flush()
        self.painted = tuple(rows)

    def notice(self, text):
        self.out.writeline(safe_text(str(text)))
        self.out.flush()

    def _before_render(self, _app):
        self.sync_size()
        self.erase()
        self.terminal.flush()

    def bind(self, editor):
        self.editor = editor
        output = editor.app.output
        self.original_size = output.get_size

        def prompt_size():
            self.sync_size()
            full = self.original_size()
            return Size(rows=full.rows, columns=self.left_width - 1) if self.active else full

        output.get_size = prompt_size
        editor.app.before_render += self._before_render
        editor.app.after_render += self.refresh

    def close(self):
        self.sync_size()
        self.erase()
        if self.editor:
            self.editor.app.before_render -= self._before_render
            self.editor.app.after_render -= self.refresh
            self.editor.app.output.get_size = self.original_size
            self.editor = None
        self.started = self.active = False
        self.terminal.flush()
