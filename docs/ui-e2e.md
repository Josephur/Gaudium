# Web UI end-to-end checks (no card)

`ui/e2e/run.mjs` drives the Web UI in a real headless Chromium against the real server, with no card:

```bash
cargo build --release --bin gaudium
node ui/e2e/run.mjs --gaudium target/release/gaudium --model-dir <Qwen3.5 / 3.8 checkpoint>
```

It starts `gaudium --serve --mock-engine --mock-speed 40` (the card-free stand-in engine, which reads only
the model's `config.json`, tokenizer, chat template and image settings; see `gaudium --help`), serving the
checkpoint as two models (`--model`, default `Qwen3.8-27B`, and `<model>-alt`), on a free
loopback port with this checkout's `ui/`, and a headless Chromium with a throwaway profile. The browser is
driven over the DevTools protocol on a pipe (`--remote-debugging-pipe`), so no Node package is needed.
Chromium is taken from `--chrome`, else `$CHROME`, else the newest one in the Playwright cache
(`~/.cache/ms-playwright`). Both processes are stopped at the end, the server with SIGTERM.

Checks, in one browser session:

1. the page loads and the composer names the model;
2. the **Engine & Model** dialog keeps unavailable options visible, refuses an unknown model path, and
   asks before discarding an edit;
3. the built-in `get_datetime` call waits for approval, runs on **Run**, and the mock's next reply quotes its result;
4. after turning the built-in tool off and reloading, **New chat** opens an empty chat;
5. a message is answered: the reply's Markdown is rendered (heading, list, code block) and its reasoning
   block, closed once the reply ends, shows the reasoning when opened;
6. with **Thinking** off the reply has no reasoning block;
7. **Stop** ends a streaming reply before its end, and the next message is answered;
8. an image attached through the file input reaches the engine (the reply counts one image) and shows in the user message;
9. after a reload both chats are listed and open with their messages;
10. the **Engine & Model** dialog switches to the second model (`<model>-alt`, a second alias of the same
    checkpoint): the server's engine holds it, the composer names it, and a new chat with it is answered;
11. the Direct observatory replays its recorded hardware captures without a card;
12. no script error or `console.error` on the page.

A failed check saves a screenshot; the scratch directory (server log, screenshots) is kept when a check
fails or with `--keep`. Exit status 0 when every check passed.

## The model screen (no binary, no model, no card)

`node ui/e2e/setup.mjs` runs the page against a small stand-in server of its own, in about 15 s. It can load
slowly, start loads of somebody else and go away behind a 502. It checks, for an address that may change
the server and for one that may not: no choice in **Engine & Model** posts anything but reads or changes the
engine; the set context and the model's maximum are two numbers; the screen closes during a load and the
header follows it; a load started elsewhere is named as such; the button offers no second load of what runs;
an outage keeps the choice and ends by itself. `--shots <folder>` keeps pictures of the states.

## The microphone recorder (needs an audio model on the card)

The mock engine takes no audio, so the recorder has its own script, against a running server whose model
takes audio clips (Gemma 4 E2B / E4B with `--model-vision`):

```bash
node ui/e2e/recorder.mjs --base https://127.0.0.1:8090 --insecure --model <id> \
  --wav speech.wav --expect "words of the clip"
```

Chromium's fake microphone plays `--wav` (PCM WAV; the clip should be speech whose words are known). The
script records it with the composer's recorder, attaches the recording, and sends it with a request to
transcribe it. It checks that the page sent one 16 kHz mono 16-bit WAV about as long as the clip, and
that the reply holds every word of `--expect` (compared without case and punctuation).
`--insecure` accepts a self-signed certificate; browsers give a page the microphone only over HTTPS or on
the loopback address.
