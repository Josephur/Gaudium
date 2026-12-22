# Request batches

Start the server with `--batch-dir <dir>` to accept request batches in two
shapes:

- `POST /v1/messages/batches` (Messages API). The body is
  `{"requests":[{"custom_id","params"}]}`, where `params` is a `/v1/messages`
  body. A batch is read with `GET /v1/messages/batches/{id}` and listed with
  `GET /v1/messages/batches` (`limit`, `before_id`, `after_id`). Cancel one
  with `POST .../{id}/cancel`. Once a batch has ended, `GET .../{id}/results`
  returns its results as JSONL and `DELETE .../{id}` removes it.
- `POST /v1/batches` (OpenAI). The body is `{"input_file_id", "endpoint",
  "completion_window": "24h", "metadata"}`. The input is a JSONL file
  uploaded to the Files API (`--files-dir`). Each line is `{"custom_id",
  "method": "POST", "url": <endpoint>, "body"}`. The endpoint is one of
  `/v1/chat/completions`, `/v1/completions`, `/v1/embeddings` and
  `/v1/responses`. Read a batch with `GET /v1/batches/{id}`, list batches with
  `GET /v1/batches` (`limit`, `after`) and cancel one with
  `POST .../{id}/cancel`. When a batch ends, its replies are stored in the
  Files API as the batch's `output_file_id` and its failures as its
  `error_file_id`.

Both shapes feed one queue. Without `--batch-dir`, these paths answer 400.
With an API key, a batch belongs to the key that created it.

## How a batch runs

Each request runs through the same handler as a client request, with the
same fields, limits and refusals. A batch request is never streamed. The
runner takes one request at a time, oldest batch first, and starts it only
when all of these hold:

- its model (`model`, or the resident model when there is none) is resident
  and ready, and not parked;
- no interactive request runs or waits;
- the idle rules (`--idle-park`, or the card queue's `--idle-yield` and
  `--idle-release`) would not give the card back now.

The runner never loads a model and never opens the card. A batch whose model
is not resident waits until an interactive request or the admin loads that
model. Batch requests are not activity for the idle rules, so the card is
still parked or yielded on time while a batch has requests left. A batch
request that is running when an interactive request arrives, or when the idle
rules would give the card back, is cut short and runs again later.

A request whose handler answers 2xx has succeeded. Any other status counts
as errored, and the handler's error body is its result. A batch has 24 hours
to finish; requests still pending after that expire. Cancelling ends every
pending request at once. A running request ends as canceled when the runner
sees the cancel.

## Storage and limits

Each batch has its own directory under `--batch-dir`, holding `meta.json`,
`requests.jsonl` and `results.jsonl`. Each result is appended and synced to
disk. After a restart every batch is read back: a request that was running
runs again, and a result line cut short by the stop is dropped.

| Flag | Default | Bounds |
|---|---|---|
| `--batch-quota-gb` | 8 | the bytes all batches hold together, requests and results |
| `--batch-max-requests` | 10000 | requests in one batch |
| `--batch-max-mb` | 256 | MiB of requests in one batch |
| `--batch-keep-days` | 29 | days an ended batch is kept before it is removed |

A batch past a limit is refused with 413, and the error gives the numbers. A
reply that would not fit in the quota is recorded as an error with status
507 and the bytes in use.
