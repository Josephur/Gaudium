#!/usr/bin/env python3
"""The official OpenAI Python SDK against the server's Responses API, with no card.

    uv run --with openai tools/api_check/openai_responses_check.py --gaudium <bin> --model-dir <dir>
    uv run --with openai tools/api_check/openai_responses_check.py --base-url http://127.0.0.1:8090

With --gaudium the script starts `gaudium --serve --mock-engine` itself on a free loopback port for the
model directory, a Qwen3.5 / 3.8 checkpoint (only its config.json, tokenizer and chat template are read),
and stops it with SIGTERM at the end. With --base-url it checks a server that is already running.

Checks: `responses.input_tokens.count` against `usage.input_tokens` of the same request, for plain input,
for instructions and a function tool, and for a request that continues from a stored response
(`previous_response_id`); the error shape of an unknown previous response.
Exit status 0 when every check passed.
"""

import argparse
import sys

import openai

from mock_server import free_port, start_server, stop

PASSED = 0
FAILED = 0


def check(cond, what, detail=""):
    global PASSED, FAILED
    if cond:
        PASSED += 1
        print(f"  ok   {what}")
    else:
        FAILED += 1
        print(f"  FAIL {what} {detail}")


WEATHER = {
    "type": "function",
    "name": "get_weather",
    "description": "The weather in a city.",
    "parameters": {"type": "object", "properties": {"city": {"type": "string"}}},
}


def run_checks(client, model):
    print("input token counts against the usage of the same request")
    cases = [
        ("plain input", {"input": "Say hello."}),
        ("instructions and a tool", {"input": "What is the weather in Oslo?", "instructions": "Be brief.",
                                     "tools": [WEATHER]}),
    ]
    first = None
    for what, args in cases:
        n = client.responses.input_tokens.count(model=model, **args)
        check(n.object == "response.input_tokens" and n.input_tokens > 0, f"{what}: a count", n)
        r = client.responses.create(model=model, max_output_tokens=64, **args)
        check(n.input_tokens == r.usage.input_tokens, f"{what}: count equals usage.input_tokens",
              f"{n.input_tokens} vs {r.usage.input_tokens}")
        first = first or r

    print("continuing from a stored response")
    args = {"input": "And once more?", "previous_response_id": first.id}
    n = client.responses.input_tokens.count(model=model, **args)
    r = client.responses.create(model=model, max_output_tokens=64, **args)
    check(n.input_tokens == r.usage.input_tokens, "count equals usage.input_tokens",
          f"{n.input_tokens} vs {r.usage.input_tokens}")
    check(n.input_tokens > first.usage.input_tokens, "the stored history is counted",
          f"{n.input_tokens} vs {first.usage.input_tokens}")

    print("errors")
    try:
        client.responses.input_tokens.count(model=model, input="Hi", previous_response_id="resp_missing")
        check(False, "an unknown previous response is refused")
    except openai.APIStatusError as e:
        check(e.status_code in (400, 404) and "resp_missing" in str(e.body), "an unknown previous response is "
              "refused in the Responses error shape", e.body)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gaudium", help="the gaudium binary: start a mock-engine server for the check")
    ap.add_argument("--model-dir", help="with --gaudium: a Qwen3.5 / 3.8 checkpoint directory")
    ap.add_argument("--model", default="Qwen3.8-27B", help="the model id to ask for")
    ap.add_argument("--base-url", help="check a running server instead")
    ap.add_argument("--api-key", default="unused", help="the key for --base-url")
    ap.add_argument("--log", default="openai_responses_check.log", help="the server's log (with --gaudium)")
    a = ap.parse_args()
    procs = []
    try:
        if a.gaudium:
            if not a.model_dir:
                ap.error("--gaudium needs --model-dir")
            port = free_port()
            procs.append(start_server(a.gaudium, a.model_dir, a.model, port, [], open(a.log, "w")))
            base, api_key = f"http://127.0.0.1:{port}", "unused"
        elif a.base_url:
            base, api_key = a.base_url, a.api_key
        else:
            ap.error("give --gaudium and --model-dir, or --base-url")
        client = openai.OpenAI(base_url=f"{base}/v1", api_key=api_key, max_retries=0, timeout=600)
        run_checks(client, a.model)
    finally:
        for p in procs:
            stop(p)
    print(f"{PASSED} passed, {FAILED} failed")
    return 1 if FAILED else 0


if __name__ == "__main__":
    sys.exit(main())
