"""A shared checklist for the model's function calls and the terminal's /todo command."""

from dataclasses import dataclass

from .display import safe_text


@dataclass
class _Item:
    title: str
    done: bool = False


_ACTIONS = {
    "list": "Read the session checklist with stable task IDs and completion states.",
    "add": "Add a task to the session checklist. Returns its stable ID.",
    "check": "Mark a task complete using its stable ID.",
    "reopen": "Mark a task open using its stable ID.",
}


class TaskList:
    def __init__(self):
        self.items = []

    def snapshot(self):
        # The one-based position is the ID exposed by the checklist tools.
        return [{"title": item.title, "done": item.done} for item in self.items]

    def open_ids(self):
        return [i for i, task in enumerate(self.items, 1) if not task.done]

    @classmethod
    def from_snapshot(cls, records):
        if not isinstance(records, list):
            raise ValueError("Invalid saved checklist: expected a list of tasks")  # noqa: TRY004 -- malformed JSON data
        tasks = cls()
        for number, item in enumerate(records, 1):
            if (not isinstance(item, dict) or not isinstance(item.get("title"), str)
                    or not item["title"].strip() or type(item.get("done")) is not bool):
                raise ValueError(f"Invalid saved checklist item {number}: expected a title and completion flag")
            tasks.items.append(_Item(item["title"], item["done"]))
        return tasks

    def instructions(self):
        guidance = (
            "Use the shared task list for work with multiple steps. Before starting the work, "
            "call todo_add for each missing step. You can add independent items in one round. "
            "Reuse existing tasks and follow the user's latest request. As you finish each step, "
            "call todo_check with its ID after verifying the result. Leave blocked or unfinished "
            "steps open and tell the user what remains. Use todo_reopen if a completed step needs "
            "more work. Only checklist tool calls update the sidebar. Answer simple questions directly."
        )
        if self.items:
            guidance += (
                " This session already had tasks at the start of this turn. Before continuing checklist "
                "work, call todo_list once to read the current titles, IDs and completion states. "
                "The user may have edited them or switched branches."
            )
        else:
            guidance += " Use todo_list when you need the current task IDs or status."
        return guidance

    def tools(self):
        tools = []
        for action, description in _ACTIONS.items():
            properties = {}
            if action == "add":
                properties["text"] = {"type": "string", "minLength": 1}
            elif action in ("check", "reopen"):
                properties["id"] = {"type": "integer", "minimum": 1}
            tools.append({"type": "function", "function": {
                "name": f"todo_{action}", "description": description,
                "parameters": {"type": "object", "properties": properties,
                               "required": list(properties), "additionalProperties": False},
            }})
        return tools

    def _line(self, number):
        item = self.items[number - 1]
        return f"[{'x' if item.done else ' '}] {number}  {item.title}"

    def _apply(self, action, args):
        if action == "list":
            if args:
                raise ValueError("Listing tasks takes no arguments")
            return "\n".join(self._line(i) for i in range(1, len(self.items) + 1)) or "No tasks yet."
        if action == "add":
            if args.keys() != {"text"} or not isinstance(args["text"], str):
                raise ValueError("Adding a task requires a text string")
            text = " ".join(safe_text(args["text"]).split())
            if not text:
                raise ValueError("The task needs a title")
            self.items.append(_Item(text))
            return self._line(len(self.items))
        if action in ("check", "reopen"):
            if args.keys() != {"id"} or type(args["id"]) is not int:
                raise ValueError("The task ID must be an integer")
            number = args["id"]
            if not 1 <= number <= len(self.items):
                raise ValueError(f"Unknown task ID {number}")
            self.items[number - 1].done = action == "check"
            return self._line(number)
        raise ValueError("Use /todo add TEXT, /todo check ID, /todo reopen ID or /todos")

    def call(self, name, arguments):
        try:
            if not name.startswith("todo_") or not isinstance(arguments, dict):
                raise ValueError("Expected a checklist tool name and a JSON object")
            return self._apply(name[5:], arguments)
        except ValueError as err:
            # Let the model correct an invalid call without breaking its turn.
            return f"Checklist error: {err}"

    def command(self, action):
        parts = action.split(maxsplit=1)
        if not parts:
            return self._apply("list", {})
        name = parts[0]
        args = {}
        if len(parts) == 2:
            if name == "add":
                args["text"] = parts[1]
            elif name in ("check", "reopen"):
                try:
                    args["id"] = int(parts[1])
                except ValueError:
                    raise ValueError("The task ID must be an integer") from None
            else:
                raise ValueError("Unexpected arguments to the checklist command")
        return self._apply(name, args)
