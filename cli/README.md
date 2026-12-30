# Gaudium Chat

An interactive terminal for Gaudium. Watch speculative tokens appear after the cursor, drop a picture into a conversation, or work with the model on files in your current directory.

## Start a session

On Linux or macOS with Python 3.11 or newer, install the client from the repository root and point it at a running Gaudium server. The client machine needs no accelerator or engine SDK.

```sh
python3 -m venv .venv
.venv/bin/pip install ./cli
.venv/bin/gaudium-chat
```

The default endpoint is `http://localhost:8090`. Set `--url` or `GAUDIUM_CHAT_URL` for another endpoint, including its HTTPS scheme when applicable. Use `GAUDIUM_API_KEY` for an authenticated server, or select another token variable with `--api-key-env VAR`. Private CA certificates can be supplied with `SSL_CERT_FILE`. Run `gaudium-chat --models` to list served model IDs and select one with `--model ID`.

```sh
gaudium-chat 'Explain speculative decoding in two sentences.'
gaudium-chat --image diagram.png 'What connects the two blocks?'
git diff | gaudium-chat
```

Output redirected to a file or pipe contains the confirmed answer. Type `/help` for session commands and `--help` for the complete command-line reference.

## Save and resume

Interactive chats save automatically. Start with `gaudium-chat`, then use `gaudium-chat --resume` the next time you open a terminal. This opens the most recently saved session and shows the latest exchange. To work on several things independently:

```sh
gaudium-chat --session release-notes     # start a named session
gaudium-chat --sessions                  # list saved IDs and titles, even offline
gaudium-chat --resume release-notes      # return to that session
```

Use `/todos` for the restored checklist and `/history` for the active branch's transcript. Each session keeps its branches, active branch, confirmed messages and tool results, task IDs and checkmarks, active skill instructions, queued images and token counters. If a reply was interrupted, `/continue` resumes from the last saved message. An interrupted tool call can appear with its outcome marked unknown. Check its effect before requesting it again.

Data lives on this computer in `$XDG_STATE_HOME/gaudium/sessions` (default `~/.local/state/gaudium/sessions`). The private database contains the conversation, including attached images and any text returned by tools. A resumed session uses the directory you launch it from, or the directory selected for that invocation with `--workspace DIR`. Server, LSP and MCP options also apply to the current invocation. Only one client can write a given session at a time.

Use `--ephemeral` for a chat that stays in memory. One-shot prompts and piped input are ephemeral by default. Add `--session NAME` or `--resume NAME` to include a scripted turn in a saved session.

## Entering a prompt

The two horizontal rules at the bottom enclose the prompt, marked with ❯. Paste a multiline prompt and press Enter to submit it. The frame stays visible during generation and tool approvals. When idle, the line beneath it shows the current mode, model, workspace and conversation branch. The submitted prompt and streamed answer appear in the transcript above. The footer shows elapsed time while waiting for the server, prompt processing progress when reported, and generation activity. During hidden reasoning it shows the phase and generated token count. Use `--show-reasoning` to include reasoning text in the transcript. Ctrl-C interrupts the current request and returns to the composer.

## Images, ghost drafts and the sidebar

Drop a PNG, JPEG, WebP or GIF from a file manager into the prompt. A bracketed paste of local paths or file URLs queues the images immediately and keeps the text you were composing. If your terminal inserts file paths as ordinary text, press Enter on the paths alone or use `/attach PATH`. Inspect the queue with `/images`, clear it with `/detach`, then type a question and press Enter to send. Use repeated `--image FILE` options for scripted requests. The preview is a thumbnail of the first frame. The server receives the original file in an inline image part. The client accepts up to 20 MiB and 40 megapixels per image.

Kitty and Ghostty display thumbnails through the Kitty graphics protocol. The optional radar uses a solid terminal cell for each heat band, so the edges stay sharp when the font size changes. Other terminals and multiplexers get attachment labels and a text heat strip. Use `--graphics text` to select text explicitly, or `--graphics kitty` for an unrecognized compatible terminal. The right sidebar appears in interactive terminals at least 96 columns by 12 rows. It shows the current conversation, the latest request's token use, session checklist, MCP configuration, language server state and files changed by the harness. Use `--no-panel` for a single column.

The client checks the model's `/props` for available readouts. In interactive terminals, visible ghost tokens appear in a labeled draft row and disappear when the step settles. Only confirmed deltas enter the conversation. Use `--no-ghost` to turn off draft previews.

Context radar starts off. Use `/settings radar on` to show the heat strip after a response, and `/settings radar off` to hide it. The setting lives in `$XDG_CONFIG_HOME/gaudium/settings.json` (default `~/.config/gaudium/settings.json`). For one invocation, `--insight` requests both radar and probe scores and `--no-insight` disables both. The server advertises these capabilities when configured with `--ghost-drafts`, `--context-radar` and `--mind-reader`. See [ghost drafts](../docs/ghost-drafts.md) and [context radar](../docs/context-radar.md).

Use `--method` to require a particular active decoding method, `--thinking` or `--no-thinking` for the chat template, `--draft-tokens` (auto, off, a number, or max:3) to set how many tokens the drafter guesses ahead, and `--show-reasoning` to see reasoning in terminal output. Sampling options include `--seed`, `--temperature` and `--max-tokens`.

## Tool modes and limits

Use `/mode` to see the current mode, `/mode plan` to change it, or `--mode NAME` at launch. Each new invocation starts in `default` unless you specify a mode, including when resuming a session.

| Mode | Workspace edits | MCP calls |
| --- | --- | --- |
| `default` | Show the diff and ask | Ask |
| `accept-edits` | Show the diff and apply | Ask |
| `auto` | Show the diff and apply | Run automatically |
| `plan` | Read files and maintain the checklist | Unavailable |

In one-shot and piped runs, calls that require approval are declined. The CLI pauses after **100 tool rounds** per turn by default. A round is one batch of tool calls from the model. Type `/settings tool-rounds 200` to save a different positive limit, or `/settings` to see both preferences. When a turn hits the limit, its last tool results are already checkpointed. Type `/continue` to start a fresh budget from those results.

## Tasks, files and diagnostics

When checklist tools are available, the CLI instructs the agent to plan multi-step work in the shared list, reuse existing items and check each one off after verifying the result. After a workspace or MCP tool runs, the next request includes the open task IDs. If the model finishes its answer with tasks still open, it gets one final checklist review with only the completion tool available. Each check appears in the transcript, and the sidebar shows the number completed. A task changes state when the agent explicitly checks it or you change it yourself. On resumed work the agent is prompted to read the current list, including manual edits made on another branch. Simple questions can be answered directly. You can use the same checklist directly with `/todos`, `/todo add TEXT`, `/todo check ID` and `/todo reopen ID`. Tasks, skills and the workspace are shared across conversation branches. Use `/fork NAME` to try a different approach from the current history, `/switch NAME` to return, and `/branches` to list them.

Start the CLI in your project directory to let the model list files, read UTF-8 text, propose an exact replacement, or create a file in an existing directory. The workspace root appears at startup and in `/status`. Use `--workspace DIR` to select another root or `--no-workspace` to disable the built-in file tools. File reads can enter the prompt sent to the configured model. In the default mode, the client displays a unified diff and asks for confirmation before each write. It checks that the original file still matches the proposal before applying it. Use `/diff` to see tracked Git changes and the most recent proposal. One-shot requests use the same workspace and selected mode.

Pass a trusted TOML file with `--lsp-config FILE` to enable language-aware feedback. Install the language servers you configure on the client machine. Each server starts on the first matching workspace read or save and runs in the workspace directory. For example, with the Python language server and rust-analyzer installed:

```toml
[[server]]
name = "Python"
command = ["pylsp"]
suffixes = [".py", ".pyi"]
language_id = "python"
settings = { pylsp = { plugins = { pyflakes = { enabled = true } } } }

[[server]]
name = "Rust"
command = ["rust-analyzer"]
suffixes = [".rs"]
language_id = "rust"
initialization_options = { checkOnSave = true }
```

The harness speaks LSP over stdio, including initialize, document sync, save notifications and diagnostics. Findings go into the tool result so the agent can correct the file in the same conversation. Later reports for the same saved content are collected between rounds and during a short wait before returning. Use `/diagnostics PATH` to request the latest report yourself. The server command and arguments are taken directly from the explicit config file.

## Skills and MCP tools

A skill is a directory containing a `SKILL.md`. Give it an optional front matter block with `name` and `description` and put its instructions in the body. The CLI searches repeated `--skills-dir DIR` roots first, then the working directory's `.gaudium/skills`, `.agents/skills` and `.claude/skills`, and finally `$XDG_CONFIG_HOME/gaudium/skills` (default `~/.config/gaudium/skills`). The first skill of a given name wins. `/skills` lists discovered skills. `--skill NAME` or `/skill NAME` adds its instructions to the session and `/unskill NAME` removes them.

Connect Streamable HTTP MCP servers through Gaudium's enabled MCP proxy:

```sh
gaudium-chat --mcp docs=https://tools.example.org/mcp --mcp-token-env docs=DOCS_TOKEN
```

Repeat `--mcp NAME=URL` for multiple servers. `--mcp-token-env` is optional and scopes the upstream token to its named server. `/tools` lists discovered tools. The agent sees their schemas, then the terminal shows the proposed arguments and applies the current mode’s approval rules. Results return to the model alongside the conversation. Configure allowed destinations on the server as described in [the proxy guide](../docs/mcp-proxy-https.md).

## Tests

After installing the client into a virtual environment, run `python -m unittest discover -s cli/tests` from the repository root with that environment's interpreter.
