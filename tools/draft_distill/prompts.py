#!/usr/bin/env python3
"""Prompt generator for on-policy `--tap-capture` self-distillation datasets.

Produces diverse coding, systems, mathematics, reasoning, and technical prose prompts
written as individual `.txt` files for `gaudium --tap-capture <dir> --generate --chat`.
Train and evaluation splits are strictly disjoint.
"""
from __future__ import annotations

import argparse
import os
from typing import List, Optional, Sequence

TRAIN_PROMPTS: List[str] = [
    # Systems & Rust
    "Explain how a slab allocator avoids external fragmentation and write a minimal fixed-size block pool in Rust with safe indices.",
    "Write a Rust implementation of an LRU cache backed by an arena vector and a HashMap without using unsafe pointers, and analyze its time complexity.",
    "Explain memory-mapped file I/O in Linux, page faults, dirty page writeback, and when madvise(MADV_SEQUENTIAL) helps sequential tensor streaming.",
    "Implement a lock-free ring buffer in C11 using atomic_load_explicit and atomic_store_explicit with acquire-release semantics, explaining every memory fence.",
    "Describe how B-trees and LSM-trees differ in write amplification, read amplification, and space amplification, with concrete compaction examples.",
    "Write a Rust parser for a binary TLV (type-length-value) packet format that handles truncated frames cleanly without panicking.",
    "Explain Linux epoll edge-triggered vs level-triggered mode, why non-blocking sockets are required for EPOLLET, and show a minimal C event loop.",
    "Implement a consistent hashing ring with virtual nodes in Python and explain how rebalancing moves only 1/N keys when a node joins.",
    "Explain how virtual memory translation works on x86-64 with 4-level paging, TLB shootdowns, and 2 MiB huge pages.",
    "Write a Rust thread pool with work-stealing deques conceptually, then implement a clean bounded MPMC channel worker pool using std::sync.",
    # Algorithms & Data Structures
    "Implement Dijkstra's shortest path algorithm and A* search in Python, then prove why A* requires an admissible heuristic for optimality.",
    "Write a self-contained Rust implementation of a Fenwick tree (Binary Indexed Tree) supporting point updates and range prefix sums with tests.",
    "Explain Knuth-Morris-Pratt (KMP) string matching, construct the prefix function step-by-step on 'ababcabab', and implement it in Python.",
    "Implement Tarjan's strongly connected components algorithm in Python and trace its execution on a 6-node directed graph.",
    "Explain dynamic programming on trees using the maximum weight independent set problem, with recurrence relations and clean Python code.",
    "Write an iterative bottom-up merge sort in C that uses a single auxiliary buffer and zero recursion.",
    "Explain Bloom filters, derive the optimal number of hash functions k = (m/n) ln 2, and implement a counting Bloom filter in Python.",
    "Implement an AVL tree insertion with LL, RR, LR, and RL rotations in Rust, explaining the balance factor invariant.",
    "Explain suffix arrays and the Kasai LCP construction algorithm, then show how to find the longest repeated substring in O(n log n).",
    "Implement a radix sort for unsigned 64-bit integers in Rust using 8-bit passes and compare its cache behavior with quicksort.",
    # Compilers, Hardware & Numerics
    "Explain IEEE 754 floating-point round-to-nearest-even, subnormal numbers, and why BF16 preserves FP32 dynamic range while trading mantissa precision.",
    "Derive the roofline model for matrix multiplication C = A B on an accelerator with peak BF16 throughput P and HBM bandwidth B, including the arithmetic intensity ridge point.",
    "Explain static single assignment (SSA) form, dominance frontiers, and phi-node placement in an optimizing compiler.",
    "Write a Python reference implementation of online FlashAttention-style tiled softmax showing how running max and sum avoid materializing the N x N score matrix.",
    "Explain rotary positional embeddings (RoPE), derive why the inner product depends only on relative offset (m - n), and implement NeoX half-split RoPE in NumPy.",
    "Describe how grouped-query attention (GQA) reduces KV-cache memory bandwidth during autoregressive decode compared to multi-head attention.",
    "Explain per-channel symmetric quantization vs per-tensor quantization for linear layers, including how power-of-two scales simplify hardware dequantization.",
    "Write a Python implementation of a simple Pratt parser for arithmetic expressions with unary minus, exponentiation, and parentheses.",
    "Explain why speculative decoding with rejection sampling preserves the exact target output distribution even when the draft model is weak.",
    "Derive the Kullback-Leibler divergence D_KL(p || q), prove Gibbs' inequality (D_KL >= 0), and explain why forward KL is mode-covering while reverse KL is mode-seeking.",
    # Mathematics & Probability
    "Prove by induction and by generating functions that the sum of the first n squares is n(n+1)(2n+1)/6.",
    "Explain the spectral theorem for real symmetric matrices and show how singular value decomposition (SVD) gives the optimal low-rank approximation.",
    "Derive Bayes' theorem and work through a concrete multi-stage diagnostic testing example computing posterior odds step-by-step.",
    "Prove that there are infinitely many primes congruent to 3 modulo 4 using a Euclidean-style contradiction argument.",
    "Explain convex optimization, KKT conditions, and strong duality via Slater's condition with a quadratic programming example.",
    "Derive the closed-form solution for ridge regression (L2-regularized least squares) and show why it always yields an invertible matrix.",
    "Explain Markov chains, irreducibility, aperiodicity, detailed balance, and how the Metropolis-Hastings algorithm samples from an unnormalized target density.",
    "Prove Cauchy-Schwarz inequality in an inner product space and apply it to bound the variance of a weighted average.",
    # Python, SQL, Networking & DevOps
    "Write a Python async HTTP/1.1 client using asyncio streams that parses chunked transfer encoding cleanly without third-party libraries.",
    "Explain SQL MVCC (Multi-Version Concurrency Control), snapshot isolation, write skew anomalies, and how serializable snapshot isolation prevents them.",
    "Describe TCP congestion control comparing Reno, CUBIC, and BBR, focusing on how each responds to packet loss versus bandwidth-delay product.",
    "Write a clean Python decorator library implementing exponential backoff with full jitter, configurable retryable exceptions, and structured logging.",
    "Explain TLS 1.3 handshake steps, forward secrecy via ephemeral Diffie-Hellman (ECDHE), and why 0-RTT early data is vulnerable to replay attacks.",
    "Write a Python command-line tool that diffs two JSON files semantically and emits RFC 6902 JSON Patch operations.",
    "Explain Raft consensus: leader election, log replication, safety guarantees, and how term numbers prevent split-brain commits.",
    "Write a SQL schema and recursive CTE query to represent a directed acyclic task dependency graph and compute topological execution order.",
    # Technical Writing & Structured Reasoning
    "Compare actor-model concurrency, communicating sequential processes (CSP), and shared-memory mutexes across fault isolation, backpressure, and debugging.",
    "Design a distributed rate limiter supporting sliding window counters across multiple API gateways, analyzing Redis atomic Lua scripts vs local token buckets.",
    "Explain how git stores commits, trees, blobs, and packfiles, and why rebasing rewrites commit hashes while keeping tree objects identical.",
    "Write a thorough technical postmortem template and walk through a realistic simulated cascading timeout incident in a microservice checkout pipeline.",
    "Explain the CAP theorem and PACELC theorem using concrete database examples, distinguishing network partitions from single-node crashes.",
    "Describe how WebAssembly linear memory, capability-based WASI imports, and sandboxing isolate untrusted plugins in host applications.",
    "Explain zero-copy networking in Linux using sendfile, splice, and io_uring registered buffers, noting where page cache copies still occur.",
    "Write a structured comparison of columnar storage formats (Parquet, Arrow IPC) versus row-oriented storage for analytical aggregations.",
    "Explain how automatic differentiation works in reverse mode (backpropagation) by building a tiny scalar Value autograd engine in Python.",
    "Describe the architecture of a modern JSON validator using SIMD bitmasks to classify structural characters and string escapes in parallel.",
    "Explain why hash tables with open addressing use tombstones or backward-shift deletion, and compare linear probing against Robin Hood probing.",
    "Write a Python implementation of a Trie with prefix search, wildcard '.' matching, and memory usage analysis versus a radix tree.",
    "Explain how garbage collectors combine generational copying collection with concurrent tri-color mark-and-sweep and write barriers.",
    "Derive the discrete Fourier transform (DFT) and implement the iterative Cooley-Tukey radix-2 FFT in Python with bit-reversal permutation.",
]

# Held-out evaluation prompts (strictly disjoint from TRAIN_PROMPTS; matches project non-repetitive suite)
EVAL_PROMPTS: List[str] = [
    "Explain how a Robin Hood open-addressing hash table works and write a complete, clean implementation in Rust with insert, get, and backward-shift delete.",
    "Prove that the square root of 2 is irrational, then generalize the proof to show that the square root of any prime number p is irrational.",
    "Design and implement a lock-free single-producer single-consumer (SPSC) ring buffer in C++20 using std::atomic with acquire-release memory ordering, and explain why relaxed ordering suffices for the producer's own head read.",
    "Write a clean Python implementation of an interval tree supporting interval insertion and all-overlapping-interval queries, and explain why augmenting each node with the subtree maximum endpoint yields O(k + log n) query time.",
]


def write_prompts(out_dir: str, split: str = "train", limit: Optional[int] = None) -> List[str]:
    os.makedirs(out_dir, exist_ok=True)
    src = TRAIN_PROMPTS if split == "train" else EVAL_PROMPTS
    if limit is not None:
        src = src[:limit]
    paths: List[str] = []
    for idx, text in enumerate(src):
        p = os.path.join(out_dir, f"{split}_{idx:03d}.txt")
        with open(p, "w", encoding="utf-8") as fh:
            fh.write(text.strip() + "\n")
        paths.append(p)
    return paths


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Write prompt text files for --tap-capture self-distillation.")
    ap.add_argument("out_dir", help="Destination directory for prompt .txt files")
    ap.add_argument("--split", choices=["train", "eval", "both"], default="train")
    ap.add_argument("--limit", type=int, default=None, help="Optional cap on number of prompts")
    args = ap.parse_args(argv)

    if args.split == "both":
        tr = write_prompts(os.path.join(args.out_dir, "train"), "train", args.limit)
        ev = write_prompts(os.path.join(args.out_dir, "eval"), "eval", args.limit)
        print(f"wrote {len(tr)} train and {len(ev)} eval prompts under {args.out_dir}")
    else:
        ps = write_prompts(args.out_dir, args.split, args.limit)
        print(f"wrote {len(ps)} {args.split} prompts under {args.out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
