"""Keep session information alongside the native terminal transcript."""

import os
import sys

from prompt_toolkit.data_structures import Size
from prompt_toolkit.renderer import CPR_Support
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

    @property
    def layout_revision(self):
        self.sidebar.sync_size()
        return self.sidebar.revision

    def set_draft(self, text):
        self.sidebar.sync_size()
        if not self.sidebar.pinned:
            return False
        self.sidebar.set_draft(text)
        return True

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
    """A persistent composer with an optional wide-screen session rail."""

    def __init__(self, rows_callback, out=None, *, show_sidebar=True, footer=None):
        self.rows = rows_callback
        self.show_sidebar = show_sidebar
        self.footer = footer
        self.pinned = False
        self.activity = ""
        self.draft = ""
        self.footer_rows = 0
        self.transcript_end = 0
        self.editing = False
        self.editor_top = None
        self.input_widths = [1]
        self.status_width = self.draft_width = 0
        self.terminal = sys.stdout if out is None else out
        self.out = _Transcript(self)
        self.size = (0, 0)
        self.revision = 0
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
        was_pinned = self.pinned
        old_cols, old_rows = self.size
        # A width change can reflow the old rail. Its previous coordinates
        # are no longer safe erase targets for the transcript.
        if cols == old_cols:
            self.erase()
        else:
            self.painted = ()
        self.revision += 1
        self.pinned = cols >= 12 and rows >= 5 and os.environ.get("TERM") != "dumb"
        self.active = self.pinned and self.show_sidebar and cols >= 96 and rows >= 12
        self.size = size
        self.left_width = cols - min(43, cols // 3) if self.active else cols or 80
        # Leave room for two rules and the status line even when the editor is
        # only one row tall. Its spare rows double as the draft preview area.
        self.footer_rows = min(8, max(5, rows // 4 + 2), max(0, rows - 1))
        self.transcript_end = rows - self.footer_rows
        self.editor_top = None
        if was_pinned:
            # The terminal relocated the real cursor when it reflowed. Clear
            # ghosts after that cursor before any cursor-addressing command.
            # Claim blank rows at the bottom rather than overwriting confirmed
            # text at the old bottom margin (including a partial final line).
            self.terminal.write("\x1b[J")
            if cols and rows <= old_rows:
                # Resizing can wrap both old rules and the text between them.
                # Clear those cells before scrolling to make room for the new
                # frame, or the stale prompt gets copied into scrollback.
                widths = [old_cols - 1, *self.input_widths, old_cols - 1, self.status_width]
                if self.draft_width:
                    widths.insert(0, self.draft_width)
                reflows = os.environ.get("TERM", "") in {"xterm-kitty", "xterm-ghostty"} or (
                    os.environ.get("TERM_PROGRAM", "").lower() in {"kitty", "ghostty"}
                )
                height = (sum(max(1, (w + cols - 1) // cols) for w in widths)
                          if reflows else len(widths))
                self.terminal.write(f"\x1b[{max(1, rows - height + 1)};1H\x1b[J")
            self.draft = ""
            self.draft_width = 0
            self.terminal.write(f"\x1b[r\x1b[{rows};1H" + "\r\n" * (self.footer_rows + 1))
        if self.pinned:
            if not was_pinned:
                # Move the invoking shell's viewport into normal scrollback.
                self.terminal.write("\r\n" * rows)
            # Keep transcript line feeds inside their own scroll region. The
            # editor occupies the rows below it and cannot scroll a reply away.
            end = self.transcript_end
            self.terminal.write(f"\x1b[1;{end}r\x1b[{end + 1};1H\x1b[J\x1b[{end};1H")
            self._draw_frame()
        self.terminal.flush()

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
        cols, _ = self.size
        height = self.transcript_end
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

    def _status_row(self):
        cols, rows = self.size
        context = self.footer() if self.footer else ""
        if self.activity:
            mode = context.partition(" · ")[0]
            context = f"{self.activity} · {mode}" if mode and cols >= 80 else self.activity
        label = _clip(context, cols - 1)
        primary, divider, detail = label.partition(" · ")
        self.status_width = get_cwidth(label)
        return (f"\x1b[{rows};1H\x1b[2K\x1b[38;5;80m{primary}"
                f"\x1b[38;5;247m{divider}{detail}\x1b[0m")

    def _draw_frame(self):
        cols, rows = self.size
        first_input = self.editor_top or rows - 2
        rule = "\x1b[38;5;243m" + "─" * (cols - 1) + "\x1b[0m"
        parts = ["\x1b7", f"\x1b[{first_input - 1};1H{rule}"]
        if not self.editing:
            hint = _clip("Reply in progress · Ctrl-C to interrupt", cols - 3) if self.activity else ""
            self.input_widths = [2 + get_cwidth(hint)]
            parts.append(f"\x1b[{rows - 2};1H\x1b[2K\x1b[1;38;5;80m❯ \x1b[0;2m{hint}\x1b[0m")
        parts.extend([f"\x1b[{rows - 1};1H{rule}", self._status_row(), "\x1b8"])
        self.terminal.write("".join(parts))

    def set_draft(self, text):
        if self.draft != text:
            self.draft = text
            if self.pinned and not self.editing and self.footer_rows >= 5:
                label = _clip(f"Draft › {text}", self.left_width - 1) if text else ""
                self.draft_width = get_cwidth(label)
                self.terminal.write(f"\x1b7\x1b[{self.size[1] - 4};1H\x1b[2K\x1b[2m{label}\x1b[0m\x1b8")
                self.terminal.flush()

    def set_activity(self, text):
        was_busy = bool(self.activity)
        self.activity = text
        self.sync_size()
        if self.pinned:
            if was_busy != bool(self.activity):
                self._draw_frame()
            else:
                self.terminal.write("\x1b7" + self._status_row() + "\x1b8")
        self.terminal.flush()

    def _before_render(self, app):
        self.sync_size()
        if not self.pinned or not self.editing:
            return
        # Anchor the editor immediately above the bottom rule. Clip long
        # pastes to a window that follows the editing cursor.
        size = app.output.get_size()
        preferred = app.layout.container.preferred_height(size.columns, size.rows).preferred
        top = self.size[1] - 1 - min(size.rows, max(1, preferred))
        if top != self.editor_top:
            app.renderer.reset()
            self.terminal.write(f"\x1b[{self.transcript_end + 1};1H\x1b[J\x1b[{top};1H")
            self.terminal.flush()
            self.editor_top = top

    def _after_render(self, app):
        self.refresh()
        if self.pinned and self.editing:
            # prompt_toolkit clears to the end of the physical screen when it
            # repaints. Restore the surrounding frame without moving its caret.
            screen = app.renderer.last_rendered_screen
            if screen and self.editor_top:
                self.input_widths = [
                    max((x + cell.width for x, cell in screen.data_buffer[y].items()
                         if cell.char.strip()), default=0)
                    for y in range(self.size[1] - 1 - self.editor_top)
                ]
            self._draw_frame()
            self.terminal.flush()

    def prompt(self, editor, label, **options):
        self.sync_size()
        if not self.pinned:
            return editor.prompt(label, **options)
        self.editing = True
        self.editor_top = None
        try:
            if label == "❯ ":
                label = [("bold fg:ansicyan", label)]
            return editor.prompt(label, **options)
        finally:
            self.editing = False
            self.editor_top = None
            self.sync_size()
            if self.pinned:
                end = self.transcript_end
                self.terminal.write(f"\x1b[{end + 1};1H\x1b[J\x1b[{end};1H")
                self._draw_frame()
                self.terminal.flush()

    def bind(self, editor):
        self.editor = editor
        output = editor.app.output
        self.original_size = output.get_size
        self.original_cpr = editor.app.renderer.cpr_support
        editor.app.renderer.cpr_support = CPR_Support.NOT_SUPPORTED

        def prompt_size():
            self.sync_size()
            if self.pinned:
                return Size(rows=self.footer_rows - 3, columns=self.size[0] - 1)
            return self.original_size()

        output.get_size = prompt_size
        editor.app.before_render += self._before_render
        editor.app.after_render += self._after_render

    def close(self):
        self.sync_size()
        self.erase()
        if self.pinned:
            # Reset margins and return the shell to the row following the reply.
            self.terminal.write(f"\x1b[r\x1b[{self.transcript_end + 1};1H\x1b[J")
        if self.editor:
            self.editor.app.before_render -= self._before_render
            self.editor.app.after_render -= self._after_render
            self.editor.app.output.get_size = self.original_size
            self.editor.app.renderer.cpr_support = self.original_cpr
            self.editor = None
        self.started = self.active = self.pinned = False
        self.terminal.flush()
