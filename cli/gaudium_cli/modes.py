"""Execution modes selected by the terminal user for the current process."""

MODES = {
    "default": "Review workspace writes and MCP calls before running them.",
    "plan": "Inspect the workspace and organize the checklist to prepare a plan.",
    "accept-edits": "Apply workspace edits automatically and review MCP calls.",
    "auto": "Run the configured workspace and MCP tools automatically.",
}

PLAN_INSTRUCTIONS = (
    "Plan mode is active. Read the available workspace files, work out a concrete plan, "
    "and present it to the user for review. You can maintain the session checklist. "
    "Leave implementation tasks open until the user switches modes and the work is done."
)

_READ_TOOLS = {"workspace_list", "workspace_read", "workspace_diagnostics"}
_EDIT_TOOLS = {"workspace_create", "workspace_edit"}


def tool_permission(mode, name):
    """Decide whether a tool is allowed, reviewed, or unavailable in this mode."""
    if name.startswith("todo_") or name in _READ_TOOLS:
        return "allow"
    if mode == "plan":
        return "deny"
    if mode == "auto" or (mode == "accept-edits" and name in _EDIT_TOOLS):
        return "allow"
    return "review"
