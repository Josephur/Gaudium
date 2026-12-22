# Constraints on structured replies

Use `response_format.type = "json_schema"` to constrain generation. The grammar
filters tokens before sampling. A partial reply can still end at the token
limit, so check the finish reason before using the result.

For example, this value of `response_format` requires a timestamp and an
ordered pair of a score and a short label.

```json
{
  "type": "json_schema",
  "json_schema": {
    "name": "measurement",
    "strict": true,
    "schema": {
      "type": "object",
      "properties": {
        "at": {"type": "string", "format": "date-time"},
        "result": {
          "type": "array",
          "minItems": 2,
          "prefixItems": [
            {"type": "number", "minimum": 0, "maximum": 1},
            {"type": "string", "minLength": 1, "maxLength": 8}
          ],
          "items": false
        }
      },
      "required": ["at", "result"],
      "additionalProperties": false
    }
  }
}
```

A valid reply is `{"at":"2024-02-29T12:34:56Z","result":[0.8,"clear"]}`.

## What the grammar generates

- Whitespace between JSON tokens is one space or tab, or one newline with at
  most 4 indentation bytes per open object or array plus 4 (see
  [server.md](server.md#3-chat-completions)). Strings keep their whitespace.
- `minimum` and `maximum` are inclusive. `exclusiveMinimum` and
  `exclusiveMaximum` take a number, or `true` beside `minimum` / `maximum` in
  the draft-4 form. Bounded numbers use plain decimal notation with up to 18
  whole and 18 fractional digits. A bounded integer has no decimal point.
  Bounds use the JSON parser's integer or shortest round-trip floating-point
  representation. Numbers without bounds retain exponent support.
- `multipleOf` takes a step of at most 18 fraction digits. The reply writes at
  most as many fraction digits as the step has, and every digit it writes
  still leads to a multiple inside the range. The step's digits, as an integer
  (for an integer, the step reduced to the integers it admits), must be at
  most 65535; a larger one returns an error.
- `minLength` and `maxLength` count Unicode scalar values. A surrogate pair
  written as two JSON escapes counts once. A combining mark counts separately
  from its base letter.
- `format` supports `date`, `time`, `date-time`, `uuid` and `ipv4`. Dates use
  the Gregorian calendar. Times include seconds from 00 to 59, optional
  fractional seconds and a mandatory Z or signed hour and minute offset.
  `uuid` is the 8-4-4-4-12 hexadecimal form; `ipv4` is four decimal octets of
  0 to 255 without leading zeros. A calendar format beside length limits or
  `pattern` must meet them as well (a `date` with `"pattern": "^2026-"`, a
  `time` with `"maxLength": 9`); a combination no value meets returns an
  error, and so does a long `maxLength` on a `time` or `date-time` (its
  fraction makes every length up to the bound a state of the automaton, past
  the automaton limit below). Other formats return an error.
- `pattern` follows ECMA-262 regular expressions, unanchored unless the
  pattern says `^` / `$`, compiled to one automaton with the string's length
  bounds and any other pattern or format on it. Supported: literals, `.`,
  classes and their escapes (`\d \w \s` and negations), groups, alternation,
  the quantifiers `* + ? {n} {n,} {n,m}` (lazy forms too) with counts up to
  1000, and `^` / `$` at the ends. Backreferences, lookaround and word
  boundaries return an error, as does a pattern whose automaton would need
  more than 4096 states or more than 20000 NFA states; the error gives the
  limit. A string held to a pattern carries non-ASCII characters as they are,
  not as `\u` escapes, and never holds the model's tool tags.
- `anyOf` lists alternatives. `oneOf` is accepted when its branches cannot
  both hold for one value: different types, literal sets, number or length
  ranges or formats, or a property both require with values that differ (a
  discriminator `const`). Otherwise it returns an error naming the two
  branches; use `anyOf` when either may hold.
- `allOf` merges its schemas, and `anyOf` / `oneOf` beside other keywords
  distribute over them: types and literals meet, bounds tighten, `multipleOf`
  takes the least common multiple, properties, `required` and patterns join,
  and a property both describe must meet both. A combination with no value
  returns an error; one that expands to more than 256 alternatives or nests
  more than 32 schemas deep does too.
- `additionalProperties` with a schema beside `properties` is accepted: the
  reply writes the listed properties only.
- `prefixItems` constrains positions that are present. Use `minItems` to
  require those positions. `items` describes the remaining elements. Omitting
  it leaves the tail open, and `items: false` closes it.
- `enum` and `const` keep the values that meet the string and number keywords
  beside them; object and array keywords beside a literal of that kind return
  an error, as do keywords beside `$ref`.
- Use explicit types. The compiler rejects contradictory bounds, unsupported
  keywords and unrepresentable ranges before generation. A strict tool that
  writes a bare string in a parameter block cannot apply JSON string
  constraints there and rejects them. JSON-encoded tool arguments use the same
  grammar as structured replies.
- On Muse Glimmer, strict tools hold every `<atem:invoke>` call of the reply
  to its tool's schema. The reasoning, commentary and channel headers around
  the calls stay free. A string value is written bare and cannot hold
  `</atem:parameter>`, `</atem:invoke>` or `<|` (the model's template escapes
  `<|` in the values it renders). A parameter typed as string or null is read
  back as a string. This model holds a JSON `response_format` or strict tools,
  not both in one request; a request with both returns an error.
