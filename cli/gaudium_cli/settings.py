"""User preferences shared by terminal sessions."""

import fcntl
import json
import os
from pathlib import Path
from tempfile import mkstemp

DEFAULT_TOOL_ROUNDS = 100


class Settings:
    def __init__(self):
        config = os.getenv("XDG_CONFIG_HOME")
        root = Path(config) if config and Path(config).is_absolute() else Path.home() / ".config"
        self.path = root / "gaudium" / "settings.json"
        self.values = self._read()

    def _read(self):
        try:
            values = json.loads(self.path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            return {}
        except (ValueError, UnicodeError) as exc:
            raise ValueError(f"Cannot read {self.path}: {exc}") from exc
        if (not isinstance(values, dict) or type(values.get("radar", False)) is not bool
                or type(values.get("tool-rounds", DEFAULT_TOOL_ROUNDS)) is not int
                or values.get("tool-rounds", DEFAULT_TOOL_ROUNDS) < 1):
            raise ValueError(f"Invalid preferences in {self.path}")
        return values

    @property
    def radar(self):
        return self.values.get("radar", False)

    @property
    def tool_rounds(self):
        return self.values.get("tool-rounds", DEFAULT_TOOL_ROUNDS)

    def set(self, key, raw):
        if key == "radar" and raw in ("on", "off"):
            value = raw == "on"
        elif key == "tool-rounds" and raw.isascii() and raw.isdecimal() and int(raw) > 0:
            value = int(raw)
        else:
            raise ValueError("Use /settings radar on|off or /settings tool-rounds N (a positive integer)")
        self.path.parent.mkdir(parents=True, exist_ok=True)
        # Two terminals may change different preferences at the same time.
        with self.path.with_suffix(".lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            values = self._read()
            values[key] = value
            fd, temporary = mkstemp(dir=self.path.parent)
            try:
                with os.fdopen(fd, "w", encoding="utf-8") as tmp:
                    json.dump(values, tmp, indent=2)
                    tmp.write("\n")
                os.replace(temporary, self.path)
            finally:
                Path(temporary).unlink(missing_ok=True)
            self.values = values
