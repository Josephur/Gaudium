#!/usr/bin/env python3
"""Check on a running server that the vector of a text does not depend on the texts it is read with.

Every text is embedded alone, then together with all others in one request, in several orders, and from
several clients at once, also with other poolings, refused and abandoned requests between them. Each vector
must have the bits of the one read alone. Exit status 1 if one has not.

To compare two loads, such as one parallel slot with 16, write a record of the first (--out one.json) and
check the second against it (--same-as one.json). --rate also measures short texts from 1, 4 and 16 clients.
"""

import argparse
import hashlib
import http.client
import json
import random
import re
import statistics
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from urllib.parse import urlsplit

# both sides of every size at which the place of a text in a shared tile changes, and texts too long for one
LENGTHS = (1, 2, 3, 5, 7, 8, 9, 12, 15, 16, 17, 20, 24, 31, 32, 33, 40, 48, 55, 63, 64, 65, 80, 96, 100, 127, 128, 129, 140,
           160, 190, 192, 193, 220, 255, 256, 257, 300, 320, 383, 384, 385, 420, 511, 512, 513, 700, 1100)


class Refused(RuntimeError):
    """An answer that is no 200; `error`: the error object of its body, {} if it has none."""

    def __init__(self, status, data):
        super().__init__(f"HTTP {status}: {data[:300].decode(errors='replace')}")
        self.status = status
        try:
            error = json.loads(data)["error"]
        except (ValueError, KeyError, TypeError):
            error = None
        self.error = error if isinstance(error, dict) else {}

    def says(self, **want):
        """Whether this is an HTTP 400 whose error has these fields, each of this very JSON type and value."""
        want["code"] = 400
        return self.status == 400 and all(type(self.error.get(k)) is type(v) and self.error[k] == v for k, v in want.items())


class Client:
    def __init__(self, url, model, timeout=300):
        self.url, self.model, self.timeout = urlsplit(url), model, timeout

    def connect(self):
        kind = http.client.HTTPSConnection if self.url.scheme == "https" else http.client.HTTPConnection
        return kind(self.url.netloc, timeout=self.timeout)

    def get(self, path):
        link = self.connect()
        try:
            link.request("GET", self.url.path.rstrip("/") + path)
            return json.loads(link.getresponse().read())
        finally:
            link.close()

    def plan(self):
        """What the server says it loaded: slots and context, formats, and gigabytes of card memory by use."""
        models = [m for m in self.get("/v1/models")["data"] if m["meta"].get("embedding") and self.model in (None, m["id"])]
        if len(models) != 1:
            raise RuntimeError("name one served embedding model with --model")
        info = self.get("/gaudium/engine")["info"]
        if info["model"] != models[0]["id"]:
            raise RuntimeError(f"{info['model']} is loaded, not {models[0]['id']}")
        meta, loaded = models[0]["meta"], info["model_desc"]
        return dict(context=meta["context_budget"], precision=meta["precision"], on_disk=meta.get("weights_on_disk"),
                    formats=loaded["precision"], hbm_gb=loaded.get("hbm_gb"), build=info["build"])

    def abandon(self, text):
        """Sends a request and leaves without its answer."""
        link = self.connect()
        body = dict(input=[text], **({"model": self.model} if self.model else {}))
        link.request("POST", self.url.path.rstrip("/") + "/v1/embeddings", json.dumps(body), {"Content-Type": "application/json"})
        link.close()

    def embed(self, texts, pooling=None):
        """The vectors of these texts (token ids) in one request, as the base64 the server sends."""
        body = dict(input=texts, encoding_format="base64")
        if self.model:
            body["model"] = self.model
        if pooling:
            body["pooling"] = pooling
        link = self.connect()
        try:
            link.request("POST", self.url.path.rstrip("/") + "/v1/embeddings", json.dumps(body), {"Content-Type": "application/json"})
            answer = link.getresponse()
            data = answer.read()
        finally:
            link.close()
        if answer.status != 200:
            raise Refused(answer.status, data)
        rows = json.loads(data)["data"]
        if [r["index"] for r in rows] != list(range(len(texts))) or not all(r["embedding"] for r in rows):
            raise RuntimeError("missing or unordered vectors")
        return [r["embedding"] for r in rows]


def digest(vector):
    return hashlib.sha256(vector.encode()).hexdigest()


def texts_of(lengths, seed, vocab):
    rnd = random.Random(seed)
    return [[rnd.randrange(vocab // 50, vocab) for _ in range(n)] for n in lengths]


def differing(lengths, order, got, alone):
    return sorted({lengths[i] for i, v in zip(order, got) if v != alone[i]})


def check(client, pooling, lengths, orders, clients, seed, vocab):
    """`(the vectors read alone, [(what was compared, vectors, lengths of the texts whose vector differs)])`."""
    rnd = random.Random(seed + 1)
    texts = texts_of(lengths, seed, vocab)
    alone = [client.embed([t], pooling)[0] for t in texts]
    out = []

    def compare(what, order, got):
        out.append((what, len(order), differing(lengths, order, got, alone)))

    every = list(range(len(texts)))
    compare("alone again", every, [client.embed([t], pooling)[0] for t in texts])
    compare("together", every, client.embed(texts, pooling))
    for turn in range(orders):
        order = rnd.sample(every, len(every))
        compare(f"shuffled {turn + 1}", order, client.embed([texts[i] for i in order], pooling))
    order = rnd.sample(every * 2, len(every) * 2)
    with ThreadPoolExecutor(clients) as pool:
        compare(f"{clients} clients", order, [v[0] for v in pool.map(lambda i: client.embed([texts[i]], pooling), order)])
    return alone, out


def check_isolation(client, alone, lengths, clients, seed, vocab):
    """Clients at once with a pooling each, one to three texts a request, and between them requests that are
    refused or abandoned. `alone`: the vectors of every pooling. Returns the vectors compared, the lengths that
    differ and the requests that were refused as they should be."""
    rnd, wrong = random.Random(seed + 2), re.compile(r"'input\[1\]'\[0\] token id -1 is out of vocabulary range 0\.\.[1-9][0-9]*")
    texts, poolings = texts_of(lengths, seed, vocab), list(alone)
    jobs = [(turn, rnd.choice(poolings), rnd.sample(range(len(texts)), rnd.randint(1, min(3, len(texts))))) for turn in range(clients * 8)]

    def run(job):
        turn, pooling, order = job
        if turn % 8 == 3:
            client.abandon(texts[order[0]])
            return 0, [], 0
        if turn % 8 == 7:
            try:
                client.embed([texts[order[0]], [-1]], pooling)
            except Refused as e:
                return 0, [], int(e.says(type="invalid_request_error") and isinstance(why := e.error.get("message"), str) and bool(wrong.fullmatch(why)))
            return 0, [], 0
        got = client.embed([texts[i] for i in order], pooling)
        return len(order), differing(lengths, order, got, alone[pooling]), 0

    with ThreadPoolExecutor(clients) as pool:
        done = list(pool.map(run, jobs))
    return sum(d[0] for d in done), sorted({n for d in done for n in d[1]}), sum(d[2] for d in done), clients


def check_limit(client, limit, read, seed, vocab):
    """What is wrong with the end of a slot of `limit` tokens ("" if nothing), and the server's error: a text of that length was answered,
    `read`, and one token more is refused for just that reason, with both numbers."""
    if not read:
        return f"no text of {limit} tokens was read before", {}
    try:
        client.embed(texts_of([limit + 1], seed, vocab))
    except Refused as e:
        right = e.says(type="exceed_context_size_error", n_prompt_tokens=limit + 1, n_ctx=limit)
        return "" if right else f"{limit + 1} tokens were refused for another reason: {e}", e.error
    return f"{limit + 1} tokens were NOT refused", {}


def rate(client, clients, seed, vocab, tokens=48, requests=160, rounds=5):
    """Texts a second and milliseconds a request, one text of `tokens` tokens in each."""
    texts = texts_of([tokens] * requests, seed + 3, vocab)
    waits = []

    def one(text):
        begin = time.perf_counter()
        client.embed([text])
        waits.append((time.perf_counter() - begin) * 1e3)

    speeds = []
    with ThreadPoolExecutor(clients) as pool:
        list(pool.map(one, texts))
        waits.clear()
        for _ in range(rounds):
            begin = time.perf_counter()
            list(pool.map(one, texts))
            speeds.append(requests / (time.perf_counter() - begin))
    waits.sort()
    return dict(clients=clients, tokens=tokens, requests=requests, texts_per_s=[round(x, 1) for x in speeds],
                median_texts_per_s=round(statistics.median(speeds), 1), median_ms=round(statistics.median(waits), 1),
                p95_ms=round(waits[len(waits) * 95 // 100], 1))


def reference(path, seed, vocab, poolings, lengths, longs):
    """The record of another load, and why it cannot vouch for all these vectors ("" if it can). It may hold more."""
    with open(path) as f:
        other = json.load(f)
    if (other["seed"], other["vocab"]) != (seed, vocab):
        return other, "it is of other texts"
    if other.get("passed") is not True:
        return other, "its own load failed"
    lacks = [f"{p} {n}" for p in poolings for n in lengths if not other["vectors"].get(p, {}).get(str(n))]
    lacks += [f"long {n}" for n in longs if not other["long"].get(str(n), {}).get("vector")]
    return other, "it lacks " + ", ".join(lacks) if lacks else ""


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--url", required=True, help="the server, for example http://127.0.0.1:8080")
    parser.add_argument("--model", help="the served embedding model (default: the server's own choice)")
    parser.add_argument("--pooling", default="last,mean,cls", help="the poolings to check (default: %(default)s)")
    parser.add_argument("--max-tokens", type=int, default=1100, help="leave out longer texts (default: %(default)s)")
    parser.add_argument("--orders", type=int, default=4, help="shuffled requests per pooling (default: %(default)s)")
    parser.add_argument("--clients", type=int, default=12, help="clients at once (default: %(default)s)")
    parser.add_argument("--vocab", type=int, default=50000, help="token ids below this one are used (default: %(default)s)")
    parser.add_argument("--seed", type=int, default=11)
    parser.add_argument("--long", default="", help="also read texts of these lengths, alone and twice; with the length of a slot among them, one token more must be refused")
    parser.add_argument("--slots", type=int, help="the server must have loaded the model with this many parallel slots")
    parser.add_argument("--precision", help="the server must have loaded the weights in this format")
    parser.add_argument("--rate", action="store_true", help="measure short texts from 1, 4 and 16 clients")
    parser.add_argument("--rate-only", action="store_true", help="the measurement without the comparisons")
    parser.add_argument("--out", help="write what was loaded, compared and measured to this file")
    parser.add_argument("--same-as", help="the vectors must have the bits of those in this file of another load, which must hold all of them")
    a = parser.parse_args(argv)
    if a.same_as and a.rate_only:
        parser.error("--same-as compares vectors, which --rate-only does not read")
    poolings, longs = a.pooling.split(","), [int(x) for x in a.long.split(",") if x]
    lengths = [n for n in LENGTHS if n <= a.max_tokens]
    if a.same_as:
        other, why = reference(a.same_as, a.seed, a.vocab, poolings, lengths, longs)
        if why:
            print(f"WRONG REFERENCE {a.same_as}: {why}")
            return 1
    client, bad = Client(a.url, a.model, 900), 0
    record = dict(seed=a.seed, vocab=a.vocab, checks=[], vectors={}, long={}, rates=[])

    def tell(what, count, differ):
        nonlocal bad
        bad += bool(differ) or not count
        record["checks"].append(dict(what=what, vectors=count, differ=differ))
        print(f"{what}: {count} vectors, " + (f"texts of these lengths DIFFER: {differ}" if differ else "all equal"), flush=True)

    if a.slots or a.precision or a.out or a.long:
        client.embed([[a.vocab // 2]])  # (a server that loads on the first request)
        record["plan"] = plan = client.plan()
        print("loaded:", json.dumps(plan), flush=True)
        if a.slots not in (None, plan["context"]["slots"]) or a.precision not in (None, plan["precision"]):
            print(f"WRONG LOAD: asked for {a.slots} slots, {a.precision}")
            return 1
    if not a.rate_only:
        alone = {}
        for pooling in poolings:
            alone[pooling], done = check(client, pooling, lengths, a.orders, a.clients, a.seed, a.vocab)
            record["vectors"][pooling] = {str(n): digest(v) for n, v in zip(lengths, alone[pooling])}
            for what, count, differ in done:
                tell(f"{pooling}, {what}", count, differ)
        count, differ, refused, wanted = check_isolation(client, alone, lengths, a.clients, a.seed, a.vocab)
        tell("poolings mixed, beside refused and abandoned requests", count, differ)
        record["wrong_token"] = dict(sent=wanted, refused=refused)
        bad += refused != wanted
        print(f"a wrong token id: {'only ' if refused != wanted else ''}{refused} of {wanted} requests were refused for it", flush=True)
        for n in longs:
            text, begin = texts_of([n], a.seed, a.vocab), time.perf_counter()
            first = client.embed(text)
            ms = (time.perf_counter() - begin) * 1e3
            record["long"][str(n)] = dict(vector=digest(first[0]), ms=round(ms, 1))
            tell(f"{n} tokens in {ms:.0f} ms, again", 1, [] if client.embed(text) == first else [n])
        if longs:
            limit = record["plan"]["context"]["per_slot"]
            if limit in longs:
                why, error = check_limit(client, limit, str(limit) in record["long"], a.seed, a.vocab)
                bad += bool(why)
                record["limit"] = dict(tokens=limit, passed=not why, error=error)
                print("the end of a slot: " + (f"WRONG, {why}" if why else f"{limit} tokens are read, {limit + 1} are refused as too long"), flush=True)
            else:
                print(f"the end of a slot is NOT CHECKED: --long does not name its {limit} tokens", flush=True)
    if a.rate or a.rate_only:
        for clients in (1, 4, 16):
            record["rates"].append(rate(client, clients, a.seed, a.vocab))
            print("rate:", json.dumps(record["rates"][-1]), flush=True)
    if a.same_as:
        for pooling, mine in record["vectors"].items():
            theirs = other["vectors"][pooling]
            tell(f"{pooling}, against the other load", len(mine), [int(n) for n in mine if mine[n] != theirs[n]])
        if longs:
            mine, theirs = record["long"], other["long"]
            tell("long texts, against the other load", len(mine), [int(n) for n in mine if mine[n]["vector"] != theirs[n]["vector"]])
    record["passed"] = not bad
    if a.out:
        with open(a.out, "w") as f:
            json.dump(record, f, indent=1)
            f.write("\n")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
