# Web UI end-to-end checks (no card)

`ui/e2e/run.mjs` drives the Web UI in a real headless Chromium against the real server, with no card:

```bash
cargo build --release --bin gaudium
node ui/e2e/run.mjs --gaudium target/release/gaudium --model-dir <Qwen3.5 / 3.8 checkpoint>
```

It starts `gaudium --serve --mock-engine --mock-speed 40` (the card-free stand-in engine, which reads only
the model's `config.json`, tokenizer, chat template and image settings; see `gaudium --help`) on a free
loopback port with this checkout's `ui/`, and a headless Chromium with a throwaway profile. The browser is
driven over the DevTools protocol on a pipe (`--remote-debugging-pipe`), so no Node package is needed.
Chromium is taken from `--chrome`, else `$CHROME`, else the newest one in the Playwright cache
(`~/.cache/ms-playwright`). Both processes are stopped at the end, the server with SIGTERM.

Checks, in one browser session:

1. the page loads and the composer names the model;
2. the built-in `get_datetime` call waits for approval, runs on **Run**, and the mock's next reply quotes its result;
3. after turning the built-in tool off and reloading, **New chat** opens an empty chat;
4. a message is answered: the reply's Markdown is rendered (heading, list, code block) and its reasoning
   block, closed once the reply ends, shows the reasoning when opened;
5. with **Thinking** off the reply has no reasoning block;
6. **Stop** ends a streaming reply before its end, and the next message is answered;
7. an image attached through the file input reaches the engine (the reply counts one image) and shows in the user message;
8. after a reload both chats are listed and open with their messages;
9. no script error or `console.error` on the page.

A failed check saves a screenshot; the scratch directory (server log, screenshots) is kept when a check
fails or with `--keep`. Exit status 0 when every check passed.
