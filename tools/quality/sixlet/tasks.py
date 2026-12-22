"""Eight deterministic free-generation tasks. No generated code or calls are executed."""
import ast
import itertools
import json
import re


def schema(**fields):
    return {"type": "object", "properties": fields, "required": list(fields), "additionalProperties": False}


STR, INT, BOOL = ({"type": t} for t in ("string", "integer", "boolean"))
RESERVE = 768
TOOLS = [
    {"type": "function", "function": {
        "name": "route_quote",
        "description": "Quote an itinerary for the given airport codes and party size.",
        "parameters": schema(origin=STR, destination=STR, travelers=INT)}},
    {"type": "function", "function": {
        "name": "track_parcel",
        "description": ("Locate a parcel by its entire tracking string. "
                        "Set history to true when all tracking events are requested."),
        "parameters": schema(tracking=STR, history=BOOL)}},
]
ORDER_SCHEMA = schema(batch=STR, units=INT, ready=BOOL)
RANK_SCHEMA = schema(stations={"type": "array", "items": STR}, total=INT)
# The first four requests share an explicit answer boundary. This lets us
# distinguish correct worked answers from compliance with the one-line request.
CASES = {
    "code-exactly-one": (
        "Use only the Python boolean variables a, b, c, parentheses, and the operators and, or, not. "
        "Write a Python expression that is true when exactly one of the variables is true and false otherwise.",
        "a single Python expression", None),
    "code-rotate": (
        "What does this Python program print?\n"
        "xs = [9, 3, 8, 4, 2, 7]\n"
        "ys = xs[2:] + xs[:2]\n"
        "print([v - i for i, v in enumerate(ys) if v % 2 == 1])",
        "a JSON array of integers", [v - i for i, v in enumerate([8, 4, 2, 7, 9, 3]) if v % 2 == 1]),
    "math-boxes": (
        "A workshop makes 27 boxes of 16 pins. It sets aside 15 pins and sells 9 packs of 13 pins. "
        "It shares all remaining pins equally among 12 students. How many pins does each student receive?",
        "one integer", (27 * 16 - 15 - 9 * 13) // 12),
    "math-pairs": (
        "A shelf holds 6 distinct red books and 5 distinct blue books. "
        "You choose three books without replacement. How many unordered selections contain both colors?",
        "one integer", sum(len({color for color, _ in group}) == 2 for group in itertools.combinations(
            [(c, i) for c, n in (("R", 6), ("B", 5)) for i in range(n)], 3))),
    "json-batch": (
        "A batch named 0042-K contains five sealed bags of 17 screws each and 3 loose screws. "
        "The batch has not cleared inspection. Report batch (string), units (integer count of screws), "
        "and ready (Boolean indicating inspection clearance).",
        ORDER_SCHEMA, {"batch": "0042-K", "units": 5 * 17 + 3, "ready": False}),
    "json-stations": (
        "Our stations reported Delta 12, Juniper 2, Alder 8, Maple 7, Birch 11. "
        "Keep counts strictly above 7. Report stations (array of qualifying names sorted alphabetically) "
        "and total (integer sum of their counts).",
        RANK_SCHEMA, {"stations": ["Alder", "Birch", "Delta"], "total": 8 + 11 + 12}),
    "tool-route": (
        "Get a quote for two adults and one child flying from LIS to MAD. Use only the listed airport codes.",
        TOOLS, ("route_quote", {"origin": "LIS", "destination": "MAD", "travelers": 3})),
    "tool-parcel": (
        "Find the complete event history for my parcel whose tracking number is 001052. Keep the leading zeros.",
        TOOLS, ("track_parcel", {"tracking": "001052", "history": True})),
}


def request(k):
    prompt, style, _ = CASES[k]
    req = dict(model="q4", temperature=0.0, seed=42, max_tokens=RESERVE, cache_prompt=False, stream=False,
               chat_template_kwargs={"enable_thinking": False}, gaudium_return_tokens=True)
    if isinstance(style, str):
        instruction = (f"Reply on exactly one line. Start with ANSWER= and immediately follow it with {style}. "
                       "Do your work silently. Omit explanations, Markdown, comments and trailing punctuation.")
    elif isinstance(style, dict):
        instruction = ("Respond on exactly one line containing a single JSON object with precisely the requested keys. "
                       "Use JSON types. Omit surrounding text, Markdown and code fences.")
        fields = {"name": k.replace("-", "_"), "strict": True, "schema": style}
        req["response_format"] = {"type": "json_schema", "json_schema": fields}
    else:
        instruction = ("Respond with exactly one call to the appropriate tool. The tool call is the whole answer. "
                       "Do not add a message, explanation or a second call.")
        req["tools"] = style
        req["tool_choice"] = "auto"
    req["messages"] = [dict(role="system", content=instruction), dict(role="user", content=prompt)]
    return req


def read_json(text):
    def unique(items):
        result = dict(items)
        if len(result) != len(items):
            raise ValueError("duplicate JSON key")
        return result

    def invalid(value):
        raise ValueError(f"invalid JSON number {value}")

    return json.loads(text, object_pairs_hook=unique, parse_constant=invalid)


def typed_equal(actual, required):
    # Python equality treats False, 0 and 0.0 as interchangeable. JSON does not.
    def canonical(value):
        return json.dumps(value, sort_keys=True, allow_nan=False)
    return canonical(actual) == canonical(required)


def truth_table(text):
    """Interpret only the requested boolean grammar. Never execute a generated expression."""
    if not re.fullmatch(r"(?:[abc() \t]|and|or|not)+", text):
        raise ValueError("outside the requested boolean grammar")
    expr = ast.parse(text, mode="eval").body
    if sum(1 for _ in ast.walk(expr)) > 200:
        raise ValueError("oversized expression")

    def visit(node, env):
        if isinstance(node, ast.Name) and node.id in env:
            return env[node.id]
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not):
            return not visit(node.operand, env)
        if isinstance(node, ast.BoolOp):
            values = [visit(child, env) for child in node.values]
            if isinstance(node.op, ast.And):
                return all(values)
            if isinstance(node.op, ast.Or):
                return any(values)
        raise ValueError("disallowed syntax")

    for values in itertools.product((False, True), repeat=3):
        if visit(expr, dict(zip("abc", values))) != (sum(values) == 1):
            raise ValueError(f"truth table failed at {values}")


def answer(tag, parsed):
    """Return (strict, content) after production parser replay."""
    text, calls = parsed["content"].strip(), parsed["calls"]
    _, style, expected = CASES[tag]
    if parsed["repaired"]:
        raise ValueError("repaired output")
    if isinstance(style, list):
        if text or len(calls) != 1:
            raise ValueError("expected one tool call without prose")
        call = calls[0]
        valid = call["name"] == expected[0] and typed_equal(read_json(call["arguments"]), expected[1])
        return valid, valid
    if calls:
        raise ValueError("unexpected tool call")
    lines = text.splitlines()
    if isinstance(style, dict):
        fence = re.fullmatch(r"```(?:json)?[ \t]*\n(.+?)\n```", text, re.S)
        valid = typed_equal(read_json(fence[1] if fence else text), expected)
        return valid and len(lines) == 1, valid

    # A unique, explicit final answer after working can receive content credit.
    # Full credit requires exactly the requested line, with no extra explanation.
    marked = text.count("ANSWER=")
    if marked:
        if marked != 1 or not lines[-1].strip().startswith("ANSWER="):
            raise ValueError("ambiguous or nonfinal answer")
        payload = lines[-1].strip()[7:]
    else:
        if len(lines) != 1:
            raise ValueError("missing answer boundary")
        payload = text
    if tag == "code-exactly-one":
        truth_table(payload.strip())
        valid = True
    else:
        valid = typed_equal(read_json(payload), expected)
    return valid and len(lines) == 1 and marked == 1 and payload == payload.strip(), valid
