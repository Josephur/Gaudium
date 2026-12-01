"""Route model calls to the same checklist, workspace and MCP tools shown in the UI."""
import json

from .modes import tool_permission


class Toolbox:
    def __init__(self, chat, interactive):
        self.chat = chat
        self.interactive = interactive
        self.proposal = None
        self.checklist_enabled = interactive or chat.workspace is not None or chat.session is not None

    def tools(self):
        local = self.chat.tasks.tools() if self.checklist_enabled else []
        if self.chat.workspace:
            local.extend(tool for tool in self.chat.workspace.tools()
                         if tool_permission(self.chat.mode, tool["function"]["name"]) != "deny")
        if self.chat.registry and self.chat.mode != "plan":
            local.extend(self.chat.registry.tools())
        return local

    def confirm(self, name, arguments):
        permission = tool_permission(self.chat.mode, name)
        if permission == "deny":
            return False
        if name.startswith("todo_"):
            return True
        if name.startswith("workspace_"):
            self.proposal = self.chat.workspace.prepare(name, arguments)
            if name in {"workspace_list", "workspace_read", "workspace_diagnostics"}:
                return True
            self.chat.notice(self.proposal.summary)
        else:
            self.chat.notice(f"MCP request {name}\n{json.dumps(arguments, indent=2, ensure_ascii=True)}")
        if permission == "allow":
            return True
        if not self.interactive:
            return False
        return self.chat.ask("Run this tool? [y/N] ").strip().lower() in {"y", "yes"}

    def call(self, name, arguments):
        if tool_permission(self.chat.mode, name) == "deny":
            raise ValueError(f"{name} is unavailable in {self.chat.mode} mode")
        if name.startswith("todo_"):
            result = self.chat.tasks.call(name, arguments)
            if name in {"todo_check", "todo_reopen"} and result.startswith("["):
                self.chat.notice(result)
        elif name.startswith("workspace_"):
            result = self.proposal.run()
            if name in {"workspace_create", "workspace_edit", "workspace_diagnostics"}:
                self.chat.notice(result)
        else:
            result = self.chat.registry.call(name, arguments)
        self.chat.refresh()
        return result

    def take_diagnostics(self, wait):
        """Present reports that arrived after the original edit tool returned."""
        workspace = self.chat.workspace
        if workspace is None:
            return []
        reports = workspace.take_diagnostics(wait=wait)
        if reports:
            for path, report in reports:
                self.chat.notice(f"Language server · {path}\n{report}")
            self.chat.refresh()
        return reports
