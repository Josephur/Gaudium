#!/usr/bin/env python3
"""Check on a running server that the vector of a text does not depend on the texts it is read with.

Every text is embedded alone, then together with all others in one request, in several orders, and from
several clients at once. Each vector must have the bits of the one read alone. Exit status 1 if one has not.
"""

import argparse
import http.client
import json
import random
import sys
from concurrent.futures import ThreadPoolExecutor
from urllib.parse import urlsplit

# both sides of every size at which the place of a text in a shared tile changes, and texts too long for one
LENGTHS = (1, 2, 3, 5, 7, 8, 9, 12, 15, 16, 17, 20, 24, 31, 32, 33, 40, 48, 55, 63, 64, 65, 80, 96, 100, 127, 128, 129, 140,
           160, 190, 192, 193, 220, 255, 256, 257, 300, 320, 383, 384, 385, 420, 511, 512, 513, 700, 1100)


class Client:
    def __init__(self, url, model, timeout=300):
        self.url, self.model, self.timeout = urlsplit(url), model, timeout

    def embed(self, texts, pooling=None):
        """The vectors of these texts (token ids) in one request, as the base64 the server sends."""
        body = dict(input=texts, encoding_format="base64")
        if self.model:
            body["model"] = self.model
        if pooling:
            body["pooling"] = pooling
        kind = http.client.HTTPSConnection if self.url.scheme == "https" else http.client.HTTPConnection
        link = kind(self.url.netloc, timeout=self.timeout)
        try:
            link.request("POST", self.url.path.rstrip("/") + "/v1/embeddings", json.dumps(body), {"Content-Type": "application/json"})
            answer = link.getresponse()
            data = answer.read()
        finally:
            link.close()
        if answer.status != 200:
            raise RuntimeError(f"HTTP {answer.status}: {data[:300].decode(errors='replace')}")
        rows = json.loads(data)["data"]
        if [r["index"] for r in rows] != list(range(len(texts))) or not all(r["embedding"] for r in rows):
            raise RuntimeError("missing or unordered vectors")
        return [r["embedding"] for r in rows]


def check(client, pooling, lengths, orders, clients, seed, vocab):
    """`(what was compared, vectors, lengths of the texts whose vector differs)` for every way of reading them."""
    rnd = random.Random(seed)
    texts = [[rnd.randrange(vocab // 50, vocab) for _ in range(n)] for n in lengths]
    alone = [client.embed([t], pooling)[0] for t in texts]
    out = []

    def compare(what, order, got):
        out.append((what, len(order), sorted({lengths[i] for i, v in zip(order, got) if v != alone[i]})))

    every = list(range(len(texts)))
    compare("alone again", every, [client.embed([t], pooling)[0] for t in texts])
    compare("together", every, client.embed(texts, pooling))
    for turn in range(orders):
        order = rnd.sample(every, len(every))
        compare(f"shuffled {turn + 1}", order, client.embed([texts[i] for i in order], pooling))
    order = rnd.sample(every * 2, len(every) * 2)
    with ThreadPoolExecutor(clients) as pool:
        compare(f"{clients} clients", order, [v[0] for v in pool.map(lambda i: client.embed([texts[i]], pooling), order)])
    return out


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
    a = parser.parse_args(argv)
    client, bad = Client(a.url, a.model), 0
    lengths = [n for n in LENGTHS if n <= a.max_tokens]
    for pooling in a.pooling.split(","):
        for what, count, differ in check(client, pooling, lengths, a.orders, a.clients, a.seed, a.vocab):
            bad += bool(differ)
            print(f"{pooling}, {what}: {count} vectors, " + (f"texts of these lengths DIFFER: {differ}" if differ else "all equal"), flush=True)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
