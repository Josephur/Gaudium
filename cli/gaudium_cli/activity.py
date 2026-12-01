"""Keep the interactive footer current even when the HTTP stream is silent."""
import threading
import time


def _nonnegative(value):
    return type(value) is int and value >= 0


class ActivityDisplay:
    """Render one round's transcript and footer without interleaving terminal writes."""

    def __init__(self, target, paint, *, reasoning=False):
        self.target = target
        self.paint = paint
        self.show_reasoning = reasoning
        self.stage = "Waiting for server"
        self.progress = ""
        self.generated = 0
        self.started = time.monotonic()
        self.last_tick = self.started
        self.last_label = ""
        self.lock = threading.Lock()
        self.stopped = threading.Event()
        self._paint(self.started)
        self.heartbeat = threading.Thread(target=self._tick, name="gaudium-chat-status", daemon=True)
        self.heartbeat.start()

    def _paint(self, now):
        detail = [self.stage]
        if self.stage == "Processing prompt" and self.progress:
            detail.append(self.progress)
        elif self.generated:
            detail.append(f"{self.generated:,} generated tokens")
        detail.append(f"{int(now - self.started)}s")
        label = " · ".join(detail)
        if self.last_label != label:
            self.paint(label)
            self.last_label = label
        self.last_tick = now

    def _tick(self):
        # The network read remains on the foreground thread, so Ctrl-C interrupts
        # urllib directly. A heartbeat can only paint between complete display writes.
        while not self.stopped.wait(1):
            with self.lock:
                if not self.stopped.is_set():
                    self._paint(time.monotonic())

    def review_checklist(self):
        with self.lock:
            self.stage = "Reviewing checklist"
            self._paint(time.monotonic())

    def _update(self, chunk):
        choices = chunk.get("choices")
        choice = choices[0] if isinstance(choices, list) and choices else None
        delta = choice.get("delta") if isinstance(choice, dict) else None
        timing = chunk.get("timings")
        count = timing.get("predicted_n") if isinstance(timing, dict) else None
        if _nonnegative(count):
            self.generated = max(self.generated, count)

        if isinstance(delta, dict):
            if delta.get("tool_calls"):
                self.stage = "Receiving tool call"
                return
            if delta.get("content"):
                self.stage = "Receiving answer"
                return
            if delta.get("reasoning_content"):
                self.stage = "Thinking" if self.show_reasoning else "Thinking (reasoning hidden)"
                return

        if self.stage not in {"Waiting for server", "Waiting for output", "Processing prompt"}:
            return
        progress = chunk.get("prompt_progress")
        if self.generated:
            self.stage = "Generating"
        elif isinstance(progress, dict):
            self.stage = "Processing prompt"
            processed, total = progress.get("processed"), progress.get("total")
            if _nonnegative(processed) and _nonnegative(total):
                self.progress = f"{processed:,}/{total:,} tokens"
                cache = progress.get("cache")
                if _nonnegative(cache) and cache:
                    self.progress += f" ({cache:,} reused)"
        elif self.stage == "Waiting for server":
            self.stage = "Waiting for output"

    def chunk(self, chunk):
        with self.lock:
            previous = self.stage
            self._update(chunk)
            self.target.chunk(chunk)
            now = time.monotonic()
            # Flush changes of phase immediately. Cap count-only updates for fast streams.
            if previous != self.stage or now - self.last_tick >= 0.2:
                self._paint(now)

    def finish(self, completed=True):
        if self.stopped.is_set():
            return
        self.stopped.set()
        self.heartbeat.join()
        try:
            self.target.finish(completed=completed)
        finally:
            self.paint("")
