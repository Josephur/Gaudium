"""Catch uses of Rust's Unix child-launch extensions in shared production code."""

import re


# ExitStatusExt exists in the pinned stdlib. CommandExt (including pre_exec
# reached through a glob import) belongs at the gaudium-both process boundary.
FORBIDDEN = {"CommandExt", "pre_exec"}
TOKEN = re.compile(
    r'(?P<ignore>//[^\n]*|(?:br|cr|r)(?P<hash>\#*)"(?s:.*?)"(?P=hash)'
    r'|"(?:\\(?s:.)|[^"\\])*"|\'(?:[^\'\\\n]|\\(?:u\{[\da-fA-F_]+\}|x[\da-fA-F]{2}|.))\')'
    r'|(?P<block>/\*)|[A-Za-z_][A-Za-z0-9_]*|[^\s]'
)
COMMENT = re.compile(r"/\*|\*/")
CLOSER = {"(": ")", "[": "]", "{": "}"}
TEST = ["[", "cfg", "(", "test", ")", "]"]


def tokens(source):
    """Yield significant tokens with their offsets in the original source."""
    at = 0
    while match := TOKEN.search(source, at):
        at = match.end()
        if match["block"]:
            depth = 1
            for delimiter in COMMENT.finditer(source, at):
                depth += 1 if delimiter[0] == "/*" else -1
                if depth == 0:
                    at = delimiter.end()
                    break
            else:
                return
        elif not match["ignore"]:
            yield match[0], match.start()


def end_group(words, at):
    """Return the index just after a balanced Rust token group."""
    stack = []
    for index in range(at, len(words)):
        word = words[index]
        if word in CLOSER:
            stack.append(CLOSER[word])
        elif word == stack[-1]:
            stack.pop()
            if not stack:
                return index + 1
    raise ValueError("unclosed Rust token group")


def end_test_item(words, at):
    """Skip a test-only declaration. An attribute on a parameter cannot hide its function."""
    start = at
    while at < len(words):
        word = words[at]
        if words[at:at + 2] == ["#", "["]:
            at = end_group(words, at + 1)
        elif word == "pub":
            at += 1
            if words[at:at + 1] == ["("]:
                at = end_group(words, at)
        elif word in {"async", "unsafe"}:
            at += 1
        else:
            break
    if at == len(words) or words[at] not in {"fn", "mod", "use"}:
        return start
    while at < len(words):
        word = words[at]
        if word == ";":
            return at + 1
        if word == "{":
            return end_group(words, at)
        at = end_group(words, at) if word in ("(", "[") else at + 1
    return at


def violations(source):
    if not any(word in source for word in FORBIDDEN):
        return
    lexed = list(tokens(source))
    words = [word for word, _ in lexed]
    if words[:2 + len(TEST)] == ["#", "!", *TEST]:
        return
    at = 0
    while at < len(words):
        if words[at:at + 1 + len(TEST)] == ["#", *TEST]:
            at = end_test_item(words, at + 1 + len(TEST))
            continue
        if words[at] in FORBIDDEN:
            yield source.count("\n", 0, lexed[at][1]) + 1, words[at]
        at += 1


def check(root):
    engine = root / "gaudium"
    for directory in sorted([engine / "src", *engine.glob("*/src")]):
        if directory == engine / "both" / "src":
            continue
        for path in sorted(directory.rglob("*")):
            if path.suffix in {".rs", ".rt"} and path.is_file():
                for line, name in violations(path.read_text(encoding="utf-8")):
                    yield f"{path.relative_to(root)}:{line}: {name} requires gaudium/both or a cfg(test) item"
