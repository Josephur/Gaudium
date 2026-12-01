"""Turn bracketed file drops into attachment events before submitting the prompt."""
from dataclasses import dataclass
from pathlib import Path

from prompt_toolkit import PromptSession
from prompt_toolkit.document import Document
from prompt_toolkit.key_binding import KeyBindings
from prompt_toolkit.keys import Keys

from .images import drop_paths


@dataclass
class Drop:
    paths: list[Path]
    draft: Document


def composer(**session_options):
    keys = KeyBindings()

    @keys.add(Keys.BracketedPaste)
    def paste(event):
        text = event.data.replace("\r\n", "\n").replace("\r", "\n")
        paths = drop_paths(text)
        if paths:
            event.app.exit(result=Drop(paths, event.current_buffer.document))
        else:
            event.current_buffer.insert_text(text)

    return PromptSession(key_bindings=keys, **session_options)
