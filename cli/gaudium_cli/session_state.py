"""Encode and restore the conversation data owned by one terminal session."""

import base64
from copy import deepcopy

from .images import MIME, Attachment
from .tasks import TaskList

_IMAGE_PREFIXES = tuple(f"data:{mime};base64," for mime in MIME.values())


def snapshot(chat):
    """Capture user-visible state without serializing client configuration or live tools."""
    return {
        "title": chat.subjects.get(chat.branch, "Untitled conversation"),
        "branch": chat.branch,
        "branches": deepcopy(chat.branches),
        "subjects": chat.subjects.copy(),
        "usage": deepcopy(chat.usage),
        "tasks": chat.tasks.snapshot(),
        "skills": chat.active.copy(),
        "images": [
            {"name": image.name, "url": image.url, "preview": base64.b64encode(image.preview).decode("ascii")}
            for image in chat.images
        ],
    }


def _string_map(value):
    return isinstance(value, dict) and all(isinstance(k, str) and isinstance(v, str) for k, v in value.items())


def _image_url(value):
    if not isinstance(value, str):
        return False
    return value.startswith(_IMAGE_PREFIXES) and not value.endswith(",")


def _message(message):
    """Check the chat message variants written by user_message and run_turn."""
    if not isinstance(message, dict):
        return False
    role, content = message.get("role"), message.get("content")
    if role == "user" and isinstance(content, list):
        for part in content:
            if not isinstance(part, dict):
                return False
            if part.get("type") == "text" and isinstance(part.get("text"), str):
                continue
            image = part.get("image_url")
            if part.get("type") != "image_url" or not isinstance(image, dict) or not _image_url(image.get("url")):
                return False
        return bool(content)
    if not isinstance(content, str):
        return False
    if role == "user":
        return True
    if role == "tool":
        return isinstance(message.get("tool_call_id"), str)
    if role != "assistant" or not isinstance(message.get("reasoning_content", ""), str):
        return False
    calls = message.get("tool_calls", [])
    if not isinstance(calls, list):
        return False
    for call in calls:
        if not isinstance(call, dict) or call.get("type") != "function" or not isinstance(call.get("id"), str):
            return False
        function = call.get("function")
        if (not isinstance(function, dict) or not isinstance(function.get("name"), str)
                or not isinstance(function.get("arguments"), str)):
            return False
    return True


def _attachment(image):
    if (not isinstance(image, dict) or not isinstance(image.get("name"), str)
            or not _image_url(image.get("url")) or not isinstance(image.get("preview"), str)):
        raise ValueError("Invalid saved attachment: expected a name, inline image and thumbnail")
    try:
        preview = base64.b64decode(image["preview"], validate=True)
    except ValueError as exc:
        raise ValueError("Invalid saved attachment: thumbnail is not base64") from exc
    return Attachment(image["name"], preview, image["url"])


def restore(chat, state):
    """Validate a full checkpoint before replacing anything in an existing Chat."""
    if not isinstance(state, dict) or not isinstance(state.get("title"), str):
        raise ValueError("Invalid saved session: missing conversation title")  # noqa: TRY004 -- malformed JSON data
    branches, branch = state.get("branches"), state.get("branch")
    if not isinstance(branches, dict) or not isinstance(branch, str) or branch not in branches:
        raise ValueError("Invalid saved session: missing active branch")
    for name, messages in branches.items():
        if not isinstance(name, str) or not name or not isinstance(messages, list):
            raise ValueError("Invalid saved session: invalid branch history")
        for index, message in enumerate(messages, 1):
            if not _message(message):
                raise ValueError(f"Invalid saved session: malformed message {index} in branch {name!r}")
    subjects, skills = state.get("subjects"), state.get("skills")
    if not _string_map(subjects) or not subjects.keys() <= branches.keys():
        raise ValueError("Invalid saved session: invalid branch titles")
    if not _string_map(skills):
        raise ValueError("Invalid saved session: invalid active skills")
    usage = state.get("usage")
    if not isinstance(usage, dict) or not usage.keys() <= branches.keys():
        raise ValueError("Invalid saved session: invalid branch usage")
    for counts in usage.values():
        if not isinstance(counts, dict) or not all(type(v) is int for v in counts.values()):
            raise ValueError("Invalid saved session: invalid token counts")
    tasks = TaskList.from_snapshot(state.get("tasks"))
    if not isinstance(state.get("images"), list):
        raise ValueError("Invalid saved session: invalid attachment queue")  # noqa: TRY004 -- malformed JSON data
    images = [_attachment(image) for image in state["images"]]

    chat.branch = branch
    chat.branches = deepcopy(branches)
    chat.subjects = subjects.copy()
    chat.usage = deepcopy(usage)
    chat.tasks = tasks
    chat.active = skills.copy()
    chat.images = images
