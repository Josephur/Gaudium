"""Entry points for interactive and one-shot Gaudium chat."""
import argparse
import math
import os
import sys
from pathlib import Path

from prompt_toolkit.document import Document

from .activity import ActivityDisplay
from .composer import Drop, composer
from .display import Display, preview_image, safe_text
from .extensions import McpRegistry, default_skill_roots, discover_skills
from .images import drop_paths, load_image, user_message
from .lsp import LspHub
from .modes import MODES, PLAN_INSTRUCTIONS
from .session_state import restore, snapshot
from .sessions import SessionStore
from .settings import Settings
from .sidebar import Sidebar
from .tasks import TaskList
from .toolbox import Toolbox
from .transport import Client
from .turn import run_turn
from .workspace import Workspace

COMMANDS = """/attach PATH    Queue a local image (or drop it into the prompt)
/images         List queued images
/detach         Remove queued images
/skills         List discovered skills
/skill NAME     Activate a skill for this session
/unskill NAME   Remove a skill from the prompt
/tools          List tools from configured MCP servers
/todos          Show the agent's checklist
/todo ACTION    Add TEXT, check ID, or reopen ID
/diff           Show workspace changes and the last proposed edit
/diagnostics P  Show latest language-server diagnostics for a file
/mode [NAME]    Show or change the execution mode
/models         List served model IDs
/settings        Show or change context radar and the tool round limit
/status         Show model, active skills and available readouts
/fork NAME      Continue a copy of this conversation under a new name
/switch NAME    Return to another conversation
/branches       List conversation branches
/history        Show messages from the current branch
/continue       Resume after a tool round or interrupted reply
/help           Show these commands
/quit           Exit"""


def parser():
    p = argparse.ArgumentParser(prog="gaudium-chat", description="Chat with a Gaudium server from your terminal.")
    p.add_argument("prompt", nargs="?", help="send one prompt and exit (also accepts piped stdin)")
    p.add_argument("--url", default=os.getenv("GAUDIUM_CHAT_URL", "http://localhost:8090"),
                   help="Gaudium server URL (GAUDIUM_CHAT_URL, default http://localhost:8090)")
    p.add_argument("--api-key-env", default="GAUDIUM_API_KEY", metavar="VAR",
                   help="read the Gaudium bearer token from VAR (default GAUDIUM_API_KEY)")
    p.add_argument("--model", help="served model ID (defaults to the server's model)")
    p.add_argument("--models", action="store_true", help="list served models and exit")
    p.add_argument("--ghost", action=argparse.BooleanOptionalAction, default=None,
                   help="show speculative drafts as they settle (default on in supported terminals when offered)")
    p.add_argument("--insight", action=argparse.BooleanOptionalAction, default=None,
                   help="request context radar and mind reader for this invocation (default off)")
    p.add_argument("--graphics", choices=["auto", "kitty", "text"], default="auto",
                   help="inline graphics mode (default auto-detect Kitty and Ghostty)")
    p.add_argument("--thinking", action=argparse.BooleanOptionalAction, default=None,
                   help="enable or disable thinking in the model's chat template")
    p.add_argument("--show-reasoning", action="store_true", help="display streamed reasoning in the terminal")
    p.add_argument("--method", help="require the server's active decoding method, e.g. ds-ap")
    p.add_argument("--draft-tokens", metavar="N",
                   help="draft tokens a step may use: auto, off, a number such as 3, or max:3 (default: the server's)")
    p.add_argument("--seed", type=int, help="sampling seed")
    p.add_argument("--temperature", type=float, help="sampling temperature")
    p.add_argument("--max-tokens", type=int, help="response token limit")
    p.add_argument("--image", type=Path, action="append", default=[], help="attach an image, repeatable")
    p.add_argument("--skills-dir", type=Path, action="append", default=[], help="additional skill directory, repeatable")
    p.add_argument("--skill", action="append", default=[], help="activate a discovered skill, repeatable")
    p.add_argument("--mcp", action="append", default=[], metavar="NAME=URL",
                   help="connect an HTTP MCP server through Gaudium's proxy, repeatable")
    p.add_argument("--mcp-token-env", action="append", default=[], metavar="NAME=VAR",
                   help="use a bearer token from VAR for this MCP server, repeatable")
    workspace = p.add_mutually_exclusive_group()
    workspace.add_argument("--workspace", type=Path, metavar="DIR", default=Path("."),
                           help="directory for file reads and reviewed edits (default: current directory)")
    workspace.add_argument("--no-workspace", dest="workspace", action="store_const", const=None,
                           help="disable built-in workspace file tools")
    p.add_argument("--lsp-config", type=Path, metavar="TOML", help="trusted language server commands for this workspace")
    p.add_argument("--mode", choices=MODES, default="default", help="workspace and tool approval mode (default: review writes and MCP calls)")
    p.add_argument("--no-panel", action="store_true", help="disable the right sidebar in wide terminals")
    sessions = p.add_mutually_exclusive_group()
    sessions.add_argument("--session", metavar="NAME", help="start a new named session")
    sessions.add_argument("--resume", metavar="NAME", nargs="?", const="",
                          help="resume a saved session, defaulting to the most recently saved")
    sessions.add_argument("--sessions", action="store_true", help="list saved sessions and exit")
    sessions.add_argument("--ephemeral", action="store_true", help="keep this interactive session in memory only")
    return p


def notice(value):
    print(safe_text(str(value)), file=sys.stderr, flush=True)


class UsageDisplay:
    def __init__(self, target, usage, branch):
        self.target, self.usage, self.branch = target, usage, branch

    def chunk(self, chunk):
        usage = chunk.get("usage") or {}
        timing = chunk.get("timings") or {}
        for key, value in [("prompt_tokens", usage.get("prompt_tokens", timing.get("prompt_n"))),
                           ("completion_tokens", usage.get("completion_tokens", timing.get("predicted_n"))),
                           ("cache", timing.get("cache_n"))]:
            if type(value) is int:
                self.usage.setdefault(self.branch, {})[key] = value
        self.target.chunk(chunk)

    def finish(self, completed=True):
        self.target.finish(completed=completed)


class Chat:
    def __init__(self, args, client, session=None):
        self.session = session
        self.args = args
        self.settings = Settings()
        self.radar = self.settings.radar if args.insight is None else args.insight
        self.mode = args.mode
        self.client = client
        self.props = client.props(args.model)
        self.skills = discover_skills([*args.skills_dir, *default_skill_roots()])
        self.active = {}
        self.registry = McpRegistry(client, args.mcp, token_envs=args.mcp_token_env) if args.mcp else None
        self.hub = LspHub(args.workspace, args.lsp_config) if args.lsp_config else None
        self.workspace = Workspace(args.workspace, self.hub) if args.workspace else None
        self.tasks = TaskList()
        self.panel = None
        self.editor = None
        self.usage = {}
        self.subjects = {}
        self.images = []
        self.branches = {"main": []}
        self.branch = "main"
        if session and session.state is not None:
            restore(self, session.state)
        for name in args.skill:
            self.activate(name)
        if args.skill:
            self.save()

    def save(self):
        if self.session:
            self.session.save(snapshot(self))

    def history(self, *, recent=False):
        messages = self.branches[self.branch]
        if recent:
            # Show the most recent exchange, including tools used in that exchange.
            start = next((i for i in range(len(messages) - 1, -1, -1) if messages[i]["role"] == "user"), 0)
            messages = messages[start:]
        for message in messages:
            role = message["role"]
            content = message.get("content") or ""
            if isinstance(content, list):
                content = " ".join(part.get("text", "[image]") for part in content)
            if role == "tool":
                content = "[tool result]" if recent else content
            elif message.get("tool_calls"):
                names = ", ".join(call["function"]["name"] for call in message["tool_calls"])
                content += f" [requested {names}]"
            if recent and len(content) > 600:
                content = content[:600] + "…  (/history for full text)"
            self.notice(f"{role.capitalize()}  {content}")
        if recent and messages and messages[-1]["role"] in ("tool", "user"):
            self.notice("Reply pending. Use /continue to finish it.")

    def notice(self, text):
        if self.panel:
            self.panel.notice(str(text))
        else:
            notice(text)

    def refresh(self):
        if self.panel:
            self.panel.refresh()

    def prompt(self, label, **options):
        if self.panel:
            return self.panel.prompt(self.editor, label, **options)
        return self.editor.prompt(label, **options)

    def ask(self, prompt):
        value = self.prompt(prompt, placeholder="") if self.editor else input(prompt)
        if self.panel and self.panel.pinned and isinstance(value, str):
            self.notice(prompt + value)
        return value if isinstance(value, str) else ""

    def footer(self):
        model = self.args.model or self.props.get("model_alias") or "server default"
        location = (self.workspace.root.name or str(self.workspace.root)) if self.workspace else "no workspace"
        parts = [f"{self.mode} mode", model, location, self.branch]
        counts = self.usage.get(self.branch)
        if counts:
            tokens = counts.get("prompt_tokens", 0) + counts.get("completion_tokens", 0)
            capacity = self.props.get("default_generation_settings", {}).get("n_ctx")
            parts.append(f"Context {100 * tokens / capacity:.1f}%" if capacity else f"{tokens:,} tokens")
        if self.images:
            parts.append(f"{len(self.images)} attached")
        return "  ·  ".join(parts)

    def panel_rows(self):
        rows = [(self.subjects.get(self.branch, "Conversation"), [self.branch, self.args.model or self.props.get("model_alias") or "server default"])]
        capacity = self.props.get("default_generation_settings", {}).get("n_ctx")
        counts = self.usage.get(self.branch, {})
        context = counts.get("prompt_tokens", 0) + counts.get("completion_tokens", 0)
        usage = []
        if capacity:
            usage.append(f"{capacity:,} token window")
        if counts:
            if capacity:
                usage.append(f"{100 * context / capacity:.1f}% last request")
            usage.extend([f"Input    {counts.get('prompt_tokens', 0):,}", f"Output   {counts.get('completion_tokens', 0):,}"])
            if "cache" in counts:
                usage.append(f"Cached   {counts['cache']:,}")
        rows.append(("Context", usage or ["Awaiting first reply"]))
        total = len(self.tasks.items)
        heading = f"Tasks  {sum(item.done for item in self.tasks.items)}/{total}" if total else "Tasks"
        rows.append((heading, self.tasks.command("").splitlines()))
        rows.append(("MCP", [entry.split("=", 1)[0] for entry in self.args.mcp] or ["No servers configured"]))
        rows.append(("LSP", self.hub.status() if self.hub else ["No servers configured"]))
        if self.workspace:
            rows.append(("Modified files", [f"{path}   +{a} −{d}" for path, (a, d) in self.workspace.changes.items()] or ["No edits this session"]))
        if self.active:
            rows.append(("Skills", list(self.active)))
        return rows

    def output(self):
        return self.panel.out if self.panel else sys.stdout

    def activate(self, name):
        if name not in self.skills:
            raise ValueError(f"Unknown skill {name!r}. Use /skills to see available names.")
        self.active[name] = self.skills[name].load()

    def attach(self, paths, show=True):
        images = [load_image(path) for path in paths]
        self.images.extend(images)
        if images:
            self.save()
        if show:
            for img in images:
                preview_image(img.preview, img.name, graphics=self.args.graphics, out=self.output())

    def features(self):
        insight = self.props.get("insight", {})
        return {
            "ghost": self.props.get("ghost_drafts", {}).get("enabled") is True,
            "radar": insight.get("radar", {}).get("enabled") is True,
            "mind reader": insight.get("mind_reader", {}).get("enabled") is True,
        }

    def send(self, text, *, resume=False, interactive=False):
        if self.panel:
            self.panel.set_activity("Preparing request…")
        try:
            self._send(text, resume, interactive)
        finally:
            if self.panel:
                self.panel.set_activity("")

    def _send(self, text, resume, interactive):
        history = self.branches[self.branch]
        if resume:
            if not history or history[-1]["role"] not in ("tool", "user"):
                raise ValueError("No pending reply to continue")
        else:
            self.subjects.setdefault(self.branch, " ".join(text.split())[:100] or "Image conversation")
            history.append(user_message(text, self.images))
            self.images.clear()
            self.save()
        features = self.features()
        terminal = sys.stdout.isatty()
        a = self.args
        options = {
            "model": a.model,
            "method": a.method, "draft_tokens": a.draft_tokens,
            "thinking": a.thinking,
            "seed": a.seed,
            "temperature": a.temperature,
            "max_tokens": a.max_tokens,
            "ghost": (terminal and features["ghost"]) if a.ghost is None else a.ghost,
            "insight": a.insight is True or (terminal and self.radar and features["radar"]),
        }
        toolbox = Toolbox(self, interactive)
        instructions = [self.tasks.instructions()] if toolbox.checklist_enabled else []
        if self.mode == "plan":
            instructions.append(PLAN_INSTRUCTIONS)
        instructions.extend(self.active.values())
        prefix = [{"role": "system", "content": "\n\n".join(instructions)}] if instructions else []
        messages = prefix + history

        def display():
            target = Display(out=self.output(), graphics=a.graphics, reasoning=a.show_reasoning,
                             props=self.props, radar=self.radar, probes=a.insight is True)
            usage = UsageDisplay(target, self.usage, self.branch)
            if self.panel and self.panel.pinned:
                return ActivityDisplay(usage, self.panel.set_activity, reasoning=a.show_reasoning)
            return usage

        def checkpoint():
            if self.session:
                history[:] = messages[len(prefix):]
                self.save()

        try:
            run_turn(self.client, messages, options, toolbox, toolbox.confirm, display, checkpoint=checkpoint,
                     max_tool_rounds=self.settings.tool_rounds,
                     checklist=self.tasks if toolbox.checklist_enabled else None)
        finally:
            history[:] = messages[len(prefix):]

    def command(self, line):
        cmd, _, arg = line.partition(" ")
        arg = arg.strip()
        if cmd in ("/quit", "/exit"):
            return False
        if cmd == "/help":
            self.notice(COMMANDS)
        elif cmd == "/attach":
            paths = drop_paths(arg)
            if not paths:
                raise ValueError("Use /attach followed by an existing PNG, JPEG, GIF or WebP path")
            self.attach(paths)
        elif cmd == "/images":
            self.notice("\n".join(a.name for a in self.images) or "No queued images")
        elif cmd == "/detach":
            self.images.clear()
            self.notice("Queued images removed")
        elif cmd == "/skills":
            self.notice("\n".join(f"{'*' if n in self.active else ' '} {n}  {s.description}" for n, s in self.skills.items())
                   or "No skills found. Add a SKILL.md under a skill directory.")
        elif cmd == "/skill":
            self.activate(arg)
            self.notice(f"Activated {arg}")
        elif cmd == "/unskill":
            if self.active.pop(arg, None) is None:
                raise ValueError(f"Skill {arg!r} is not active")
            self.notice(f"Removed {arg}")
        elif cmd in ("/todos", "/todo"):
            self.notice(self.tasks.command(arg))
        elif cmd in ("/diff", "/diagnostics"):
            if not self.workspace:
                raise ValueError("Workspace file tools are disabled by --no-workspace")
            self.notice(self.workspace.diff() if cmd == "/diff" else self.workspace.diagnostics(arg))
        elif cmd == "/settings":
            if arg:
                key, _, value = arg.partition(" ")
                self.settings.set(key, value.strip().lower())
                if key == "radar":
                    self.radar = self.settings.radar
            self.notice(f"Context radar  {'on' if self.radar else 'off'}    /settings radar on|off\n"
                        f"Tool rounds per turn  {self.settings.tool_rounds}    /settings tool-rounds N")
        elif cmd == "/mode":
            if arg and arg not in MODES:
                raise ValueError("Choose a mode: " + ", ".join(MODES))
            if arg:
                self.mode = arg
            self.notice(f"Mode  {self.mode}  ·  {MODES[self.mode]}")
            if not arg:
                self.notice("Available modes  " + ", ".join(MODES))
        elif cmd == "/models":
            self.notice("\n".join(self.client.models()))
        elif cmd == "/tools":
            tools = self.registry.tools() if self.registry else []
            self.notice("\n".join(f"{t['function']['name']}  {t['function'].get('description', '')}" for t in tools)
                   or "No MCP tools configured")
        elif cmd == "/status":
            features = ", ".join(k for k, on in self.features().items() if on)
            self.notice(f"Mode  {self.mode}\nModel  {self.args.model or 'server default'}\n"
                        f"Workspace  {self.workspace.root if self.workspace else 'disabled'}\nReadouts offered  {features or 'none'}\n"
                   f"Active skills  {', '.join(self.active) or 'none'}")
        elif cmd == "/history":
            self.history()
        elif cmd == "/branches":
            self.notice("\n".join(f"{'*' if n == self.branch else ' '} {n}" for n in self.branches))
        elif cmd in ("/fork", "/switch"):
            if self.images:
                raise ValueError("Send or /detach queued images before switching conversations")
            if cmd == "/fork":
                if not arg or arg in self.branches:
                    raise ValueError("Choose a new conversation name")
                self.branches[arg] = self.branches[self.branch].copy()
                if self.branch in self.subjects:
                    self.subjects[arg] = self.subjects[self.branch]
                if self.branch in self.usage:
                    self.usage[arg] = self.usage[self.branch].copy()
            elif arg not in self.branches:
                raise ValueError("Unknown conversation. Use /branches to list names.")
            self.branch = arg
        elif cmd == "/continue":
            self.send("", resume=True, interactive=True)
        else:
            raise ValueError("Unknown command. Use /help for commands or // to send a literal slash.")
        if cmd in ("/detach", "/skill", "/unskill", "/todo", "/fork", "/switch"):
            self.save()
        return True

    def repl(self):
        if sys.stdout.isatty():
            self.panel = Sidebar(self.panel_rows, show_sidebar=not self.args.no_panel, footer=self.footer)
            self.panel.start()
        editor = self.editor = composer()
        if self.panel:
            self.panel.bind(editor)
        for img in self.images:
            preview_image(img.preview, img.name, graphics=self.args.graphics, out=self.output())
        draft = Document()
        self.notice("Gaudium  ·  drop an image to attach  ·  /help for commands")
        if self.workspace:
            self.notice(f"Workspace  {self.workspace.root}")
        if self.session:
            self.notice(f"Session  {self.session.name}")
            if self.args.resume is not None:
                self.history(recent=True)
        while True:
            try:
                self.refresh()
                queued = f" +{len(self.images)} image" if self.images else ""
                label = f"{safe_text(self.branch)}{queued} › "
                if self.panel and self.panel.pinned:
                    line = self.prompt("❯ ", default=draft, placeholder=[("fg:ansibrightblack", "Message Gaudium")])
                else:
                    line = self.prompt(label, default=draft)
                draft = Document()
                if isinstance(line, Drop):
                    draft = line.draft
                    self.attach(line.paths)
                    continue
                if self.panel and self.panel.pinned and (line.strip() or self.images):
                    self.notice(label + line)
                paths = drop_paths(line)
                if paths:
                    self.attach(paths)
                elif line.startswith("/") and not line.startswith("//"):
                    if not self.command(line.strip()):
                        return
                elif line.strip() or self.images:
                    self.send(line.removeprefix("/") if line.startswith("//") else line, interactive=True)
            except EOFError:
                return
            except KeyboardInterrupt:
                draft = Document()
                self.notice("Interrupted")
            except (ValueError, RuntimeError, OSError) as exc:
                self.notice(exc)


def main(argv=None):
    p = parser()
    a = p.parse_args(argv)
    if a.max_tokens is not None and a.max_tokens <= 0:
        p.error("--max-tokens must be positive")
    if a.seed is not None and a.seed < 0:
        p.error("--seed must be nonnegative")
    if a.temperature is not None and (not math.isfinite(a.temperature) or a.temperature < 0):
        p.error("--temperature must be a finite nonnegative number")
    if a.mcp_token_env and not a.mcp:
        p.error("--mcp-token-env requires --mcp")
    if a.lsp_config and not a.workspace:
        p.error("--lsp-config cannot be used with --no-workspace")
    chat = None
    session = None
    try:
        if a.sessions:
            rows = SessionStore().list()
            for name, title in rows:
                print(f"{name}  {safe_text(title)}")
            if not rows:
                print("No saved sessions")
            return 0
        client = Client(a.url, os.getenv(a.api_key_env))
        if a.models:
            for model in client.models():
                print(safe_text(model))
            return 0
        prompt = a.prompt
        if prompt is None and not sys.stdin.isatty():
            prompt = sys.stdin.read()
        if prompt is not None and not prompt.strip() and not a.image:
            p.error("supply a prompt or an image")
        if a.resume is not None:
            session = SessionStore().open(a.resume or None, resume=True)
        elif a.session is not None or (prompt is None and not a.ephemeral):
            session = SessionStore().open(a.session)
        chat = Chat(a, client, session)
        if a.session and not a.skill and not a.image and prompt is None:
            chat.save()
        chat.attach([p.expanduser() for p in a.image], show=prompt is not None and sys.stdout.isatty())
        if prompt is None:
            chat.repl()
        else:
            chat.send(prompt)
        return 0
    except KeyboardInterrupt:
        return 130
    except (ValueError, RuntimeError, OSError) as exc:
        notice(exc)
        return 1
    finally:
        if session:
            session.close()
        if chat and chat.panel:
            chat.panel.close()
        if chat and chat.hub:
            chat.hub.close()
        if chat and chat.registry:
            chat.registry.close()
