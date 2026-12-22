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

- `minimum` and `maximum` are inclusive. Bounded numbers use plain decimal
  notation with up to 18 whole and 18 fractional digits. A bounded integer
  has no decimal point. Bounds use the JSON parser's integer or shortest
  round-trip floating-point representation. Numbers without bounds retain
  exponent support.
- `minLength` and `maxLength` count Unicode scalar values. A surrogate pair
  written as two JSON escapes counts once. A combining mark counts separately
  from its base letter.
- `format` supports `date`, `time` and `date-time`. Dates use the Gregorian
  calendar. Times include seconds from 00 to 59, optional fractional seconds
  and a mandatory Z or signed hour and minute offset. Other formats and
  combinations with nontrivial length limits return an error.
- `prefixItems` constrains positions that are present. Use `minItems` to
  require those positions. `items` describes the remaining elements. Omitting
  it leaves the tail open, and `items: false` closes it.
- Use explicit types. The compiler rejects contradictory bounds, unsupported
  keywords and unrepresentable ranges before generation. The existing
  restrictions on keywords beside `enum`, `const` or `$ref` still apply.
  A strict tool that writes a bare string in a parameter block cannot apply
  JSON string constraints there and rejects them. JSON-encoded tool arguments
  use the same grammar as structured replies.
