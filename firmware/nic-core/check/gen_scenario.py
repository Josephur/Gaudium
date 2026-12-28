#!/usr/bin/env python3
"""gen_scenario.py <radar|probes|watchdog|recorder|patcher|observer|idle> > scenario_<name>.txt

Writes one scenario file for the firmware checks (run_fwcheck.sh under Ghidra's emulator,
run_simcheck.sh under QEMU; the same file for both). A scenario presets registers and memory,
boots the image, sends mailbox requests and states what every answer and every result word must
be. The expected values come from the integer model in this file, written from the firmware's
description (nicfw.h and docs), not from its C source: a difference between the two is a finding.

The scenarios use small shapes (a few heads, short rows) so that every word can be listed; the
firmware takes its shapes from the request, so the code that runs is the code a card runs.
`gaudium/card/src/nic/twin.rs` (the engine's own model of the firmware) is tested against these files.
"""
import random
import struct
import sys

DCCM = 0x80000000
PB = DCCM + 0x600
PARAM = DCCM + 0x1000
RESULT = DCCM + 0x1600
WIN0, WIN1 = 0x60000000, 0x70000000
HS_ADDR = 0xF4A0A2A0
MSB = 0x10016001
OK, R_ARG, R_KIND, R_STATE, R_ROLE = 0, 1, 3, 4, 6
PING, STOP, R_CONFIG, R_CHUNK, R_SCORE, P_CONFIG, P_STEP = 1, 2, 16, 17, 18, 32, 33
W_CONFIG, W_SCAN = 48, 49
O_CONFIG, O_STEP = 80, 81
MAX_WD_ELEMS, WR_NONE = 0x80000, 0xFFFFFFFF
FR_START, FR_READ = 50, 52
FR_SM, FR_RING, FR_READ_MAX, FR_HEAD = 0xF4702000, 128, 31, 4
ACC_MAX_SHIFT, STEP_MAX_SHIFT, X_MAX_SHIFT, EXP_PAD = 12, 5, 3, 8
MAX_CHUNK_POS, DEF_CHUNK_POS, RC_CHUNK_POS, RC_PACKED = 4096, 1024, 9, 10
S_CONFIG, S_CTL, S_STEP = 64, 65, 66
SM_OFF, SM_MANUAL, SM_AUTO = 0, 1, 2
ALPHA_ONE, ALPHA_LIMIT, HOLD_FOREVER, LANE_ALL = 256, 1024, 0xFFFFFFFF, 0xFFFFFFFF
CT_BYTES, CT_MAGIC, CT_SLOT0, CT_SLOT_WORDS, STEER_LANES = 256, 0x52545347, 8, 24, 16
SS_ROWS, SR_HEAD, RESULT_WORDS = 32, 8, 1024

out = []
w = out.append


def u32(x):
    return x & 0xFFFFFFFF


# ---------------------------------------------------------------- the model
def dec16(x, base, maxk):
    """BF16 bits -> (fixed-point value, saturated?)."""
    e, m = (x >> 7) & 0xFF, (x & 0x7F) | 0x80
    if e == 0:
        return 0, 0
    k = e - base
    sat = 0
    if k > maxk:
        v, sat = (0x100 << maxk) - 1, 1
    elif k >= 0:
        v = m << k
    elif k < -8:
        v = 0
    else:
        v = (m + (1 << (-k - 1))) >> (-k)
    return (-v if x & 0x8000 else v), sat


def drop_bits(mag, bits):
    ex = 0
    while (mag >> ex) >> bits:
        ex += 1
    return ex


def round_shift(v, ex, limit):
    if ex:
        v = (v + (1 << (ex - 1))) >> ex          # Python's >> floors, as an arithmetic shift does
    return max(-limit, min(limit, v))


def wrap32(v):
    v &= 0xFFFFFFFF
    return v - (1 << 32) if v & 0x80000000 else v


class Radar:
    def __init__(self, nkv, dh, elem, cap, kbase, gq, hx, lut, pos=0, packed=False):
        """`lut`: the table of the one-byte codes' values, or of the places of packed rows' channels."""
        self.nkv, self.dh, self.elem, self.cap, self.kbase, self.gq, self.hx, self.lut = nkv, dh, elem, cap, kbase, gq, hx, lut
        self.pos, self.packed = pos, packed
        # a summary of more than 1024 positions is decoded a bit coarser per doubling
        self.coarse = next(c for c in range(3) if DEF_CHUNK_POS << c >= pos)
        self.row_bytes = nkv * dh + EXP_PAD
        self.exps = {}                          # chunk -> [ex per head]
        self.rows = {}                          # chunk -> [s8 per head*dh]

    def value(self, code):
        if self.elem == 2:
            return dec16(code, self.kbase + self.coarse, ACC_MAX_SHIFT - self.coarse)
        return round_shift(self.lut[code], self.coarse, (1 << 20) - 1), 0

    def place(self, ch):
        """Where channel `ch` of a head stands in a summary: its own number, or its code's byte."""
        return ch // 256 * 256 + self.lut[ch % 256] if self.packed else ch

    def chunk(self, pieces):
        """pieces: (head, first channel, [codes]), or (head, first byte, [codes], [steps]) of packed rows
        -> (signed bytes of the row, exponents, saturated)."""
        acc = [0] * (self.nkv * self.dh)
        sat = 0
        for head, ch, codes, *steps in pieces:
            if self.packed:
                # whole elements code * step; the step of each row the piece touches
                row = ch // self.dh
                mult = [dec16(x, self.kbase + self.coarse, STEP_MAX_SHIFT - self.coarse) for x in steps[0]]
                assert row == 0 and len(mult) == (ch + len(codes) + self.dh - 1) // self.dh
                sat += sum(s for _, s in mult)
                for i, c in enumerate(codes):
                    acc[head * self.dh + (ch + i) % self.dh] += c * mult[(ch + i) // self.dh][0]
                continue
            for c in codes:
                v, s = self.value(c)
                acc[head * self.dh + ch] += v
                sat += s
                ch = (ch + 1) % self.dh
        assert max(abs(a) for a in acc) <= 1 << 30
        row, exps = [], []
        for g in range(self.nkv):
            a = acc[g * self.dh:(g + 1) * self.dh]
            ex = drop_bits(max(abs(v) for v in a), 7)
            exps.append(ex)
            row += [round_shift(v, ex, 127) for v in a]
        return row, exps, sat

    def score(self, q, trows, rows, chunks):
        """q[g][hl * trows + t] = codes of one query row -> (scores, common exponent, saturated)."""
        acc = [0] * (self.nkv * self.dh)
        sat = 0
        for g in range(self.nkv):
            for hl in range(self.gq):
                for t in rows:
                    for i, c in enumerate(q[g][hl * trows + t]):
                        v, s = self.value(c)
                        acc[g * self.dh + i] += v
                        sat += s
        q12, qex = [], []
        for g in range(self.nkv):
            a = acc[g * self.dh:(g + 1) * self.dh]
            ex = drop_bits(max(abs(v) for v in a), 11)
            qex.append(ex)
            placed = [0] * self.dh
            for i, v in enumerate(a):
                placed[self.place(i)] = round_shift(v, ex, 2047)
            q12 += placed
        es = [self.exps[c][g] + qex[g] + self.hx[g] for c in range(chunks) if c in self.exps for g in range(self.nkv)]
        gmax = max(es) if es else -0x7FFFFFFF
        res = []
        for c in range(chunks):
            if c not in self.exps:
                res.append(0x80000000)
                continue
            s = 0
            for g in range(self.nkv):
                d = sum(q12[g * self.dh + i] * self.rows[c][g * self.dh + i] for i in range(self.dh))
                sh = gmax - (self.exps[c][g] + qex[g] + self.hx[g])
                if sh < 31:
                    s += d >> sh
            res.append(u32(s))
        return res, gmax, sat


def probe_rows(xrows, weights, xbase):
    """-> (products[row][probe], saturated)."""
    res, sat = [], 0
    for x in xrows:
        x12 = []
        for c in x:
            v, s = dec16(c, xbase, X_MAX_SHIFT)
            x12.append(v)
            sat += s
        res.append([wrap32(sum(a * b for a, b in zip(x12, wr))) for wr in weights])
    return res, sat


class Patcher:
    """The patcher of nicfw.h: per layer one direction row; per row and layer the product with the
    row's 12-bit fixed-point values and the sum of their squares / 16; the dose rule of each lane;
    the control table with two slots. reads: the prompt readings, (direction row, threshold) each."""

    def __init__(self, weights, xbase, trigger, on, off, alpha, ramp, hold, lanes, reads=()):
        self.reads = list(reads)
        self.weights, self.xbase, self.trigger = weights, xbase, trigger
        self.on, self.off, self.alpha, self.ramp, self.hold, self.lanes = on, off, alpha, ramp, hold, lanes
        self.lane = [dict(mode=SM_OFF, manual=0, alpha=0, armed=0, left=0, fired=0, rows=0) for _ in range(STEER_LANES)]
        self.live, self.epoch = 0, 0
        self.table = [0] * (CT_BYTES // 4)
        self.table[2], self.table[3] = CT_MAGIC, lanes

    def put_table(self):
        """Every lane's dose into the slot that is not live; then that slot is the live one."""
        other = self.live ^ 1
        self.epoch += 1
        at = CT_SLOT0 + other * CT_SLOT_WORDS
        self.table[at] = self.epoch
        for i, ln in enumerate(self.lane):
            self.table[at + 1 + i] = u32(ln["alpha"])
        self.table[0], self.table[1] = other, self.epoch
        self.live = other

    def ctl(self, lane, mode, dose, begin):
        for ln in (self.lane[:self.lanes] if lane == LANE_ALL else [self.lane[lane]]):
            ln["mode"], ln["manual"] = mode, dose
            if begin:
                ln["armed"] = ln["left"] = ln["fired"] = ln["rows"] = 0
            if mode == SM_MANUAL:
                ln["alpha"] = dose
            elif mode == SM_OFF:
                ln["alpha"] = ln["armed"] = ln["left"] = 0
            else:
                ln["alpha"] = self.alpha if ln["armed"] else 0
        self.put_table()
        return self.epoch

    def rule(self, ln, d, on, off):
        """One row's trigger product through a lane's rule; -> fired?"""
        fired = 0
        if d > on:
            ln["armed"], ln["left"], fired = 1, self.hold, 1
            ln["fired"] += 1
        elif ln["armed"] and d < off:
            if ln["left"] == HOLD_FOREVER:
                pass
            elif ln["left"]:
                ln["left"] -= 1
            else:
                ln["armed"] = 0
        target = self.alpha if ln["armed"] else 0
        if self.ramp == 0:
            ln["alpha"] = target
        elif ln["alpha"] < target:
            ln["alpha"] = min(target, ln["alpha"] + self.ramp)
        elif ln["alpha"] > target:
            ln["alpha"] = max(target, ln["alpha"] - self.ramp)
        return fired

    def step(self, xrows, lane, rule, read=0):
        """xrows[layer][row] = BF16 codes of one hidden row -> (result words, saturated). read: a
        prompt reading's number + 1; the rows are then xrows[0]'s, against that direction alone."""
        weights, trigger, on, off = self.weights, self.trigger, self.on, self.off
        if read:
            (wr, on), trigger = self.reads[read - 1], 0
            weights, off = [wr], on
        layers, rows = len(weights), len(xrows[0])
        cells, sat = [0] * (2 * rows * layers), 0
        for l in range(layers):
            for r in range(rows):
                x12 = []
                for c in xrows[l][r]:
                    v, s = dec16(c, self.xbase, X_MAX_SHIFT)
                    x12.append(v)
                    sat += s
                cells[2 * (r * layers + l)] = u32(sum(a * b for a, b in zip(x12, weights[l])))
                cells[2 * (r * layers + l) + 1] = sum(a * a for a in x12) >> 4
        ln = self.lane[lane]
        before, fired = ln["alpha"], 0
        if rule:
            for r in range(rows):
                ln["rows"] += 1
                if ln["mode"] == SM_AUTO:
                    fired += self.rule(ln, wrap32(cells[2 * (r * layers + trigger)]), on, off)
        if ln["alpha"] != before:
            self.put_table()
        head = [u32(before), u32(ln["alpha"]), ln["armed"], fired, ln["fired"], ln["rows"], self.epoch, 0]
        return head + cells, sat


def wd_scan(rows_data, rows):
    """Non-finite BF16 elements (exponent field all ones) of the listed rows, in the order listed:
    -> (count, first one's position in the list, its element, its bits)."""
    bad, first = 0, (WR_NONE, WR_NONE, 0)
    for i, t in enumerate(rows):
        for e, x in enumerate(rows_data[t]):
            if (x >> 7) & 0xFF == 0xFF:
                if bad == 0:
                    first = (i, e, x)
                bad += 1
    return (bad,) + first
class Recorder:
    """The recorder's machine, per signal set: the highest counts while a launch counts, the first
    counter that goes down starts the reset, and a record when all three are back at zero (bit 0 of
    the flags: they went to zero one after another). Times are not modelled."""

    def __init__(self):
        self.state = {}                         # set -> ("active" | "resetting", mme, tpc, edma, marks reached)
        self.records = []

    def sample(self, s, m, p, e):
        st = self.state.get(s)
        zero = m == 0 and p == 0 and e == 0
        if st is None:
            if not zero:
                self.state[s] = ["active", m, p, e, 0, 0]
                self.marks(s, m)
            return
        if st[0] == "active":
            if m < st[1] or p < st[2] or e < st[3]:
                if zero:
                    self.commit(s, 0)
                else:
                    st[0], st[5] = "resetting", 1
                return
            if m > st[1] or p > st[2] or e > st[3]:
                st[1], st[2], st[3] = m, p, e
                self.marks(s, m)
            return
        if zero:
            self.commit(s, 1)

    def marks(self, s, m):
        st = self.state[s]
        while st[4] < 16 and m >= 64 * (st[4] + 1):
            st[4] += 1

    def commit(self, s, flags):
        st = self.state.pop(s)
        self.records.append((len(self.records) + 1, s, st[1], st[2], st[3], flags | st[5], st[4]))


# ---------------------------------------------------------------- scenario writing
def bf16(f):
    """Nearest-even BF16 bits of a float (for test data only)."""
    b = struct.unpack("<I", struct.pack("<f", f))[0]
    r = (b + 0x7FFF + ((b >> 16) & 1)) >> 16
    return r & 0xFFFF


def put_bytes(addr, data):
    """Memory presets for a run of bytes (whole 32-bit words; the run is padded with zeros)."""
    data = bytes(data) + bytes(-len(data) % 4)
    for i in range(0, len(data), 4):
        w("mem 0x%08x 0x%08x" % (addr + i, struct.unpack_from("<I", data, i)[0]))


def codes_bytes(codes, elem):
    return b"".join(struct.pack("<H", c) for c in codes) if elem == 2 else bytes(codes)


def params(words):
    for i, v in enumerate(words):
        w("mem 0x%08x 0x%08x" % (PARAM + 4 * i, u32(v)))


def poke(i, v):
    w("mem 0x%08x 0x%08x" % (PARAM + 4 * i, u32(v)))


def req(kind, a0, a1, a2, a3, status, extra=None):
    w("reqw %d 0x%x 0x%x 0x%x 0x%x %d%s" % (kind, a0, a1, a2, a3, status, "" if extra is None else " - 0x%x" % u32(extra)))


def expect_words(addr, words):
    for i, v in enumerate(words):
        w("expectmem 0x%08x 0x%x" % (addr + 4 * i, u32(v)))


def expect_bytes(addr, data):
    data = bytes(data)
    assert len(data) % 4 == 0
    for i in range(0, len(data), 4):
        w("expectmem 0x%08x 0x%x" % (addr + i, struct.unpack_from("<I", data, i)[0]))


def header(arc, hs=HS_ADDR):
    for n, v in ((0x80000114, arc), (0x80000300, hs), (0x80000304, 0x52002600), (0x80000308, 0xFC), (0x21, 469),
                 (0x80000160, 0x5), (0x80000164, MSB), (0x80000178, 0), (0x80000168, 0x5), (0x8000016C, MSB), (0x8000017C, 0)):
        w("aux 0x%x 0x%x" % (n, v))
    w("mem 0x%08x 0" % HS_ADDR)


def boot(role, hs_done=True):
    w("## boot and the start acknowledgement")
    w("boot")
    w("expectblk 0x04 1")                        # interface version
    w("expectblk 0xe8 3")                        # what it can do beyond the first image of that version
    w("expectblk 0x20 %d" % role)
    w("expectblk 0x74 %d" % (1 if hs_done else 2))
    w("expectmem 0x%08x %d" % (HS_ADDR, 1 if hs_done else 0))
    w("stores %d" % (1 if hs_done else 0))
    w("loops 20")
    w("mem 0x80000000 0x10000")
    w("loops 5")
    w("expectblk 0x18 0x10000")
    w("req %d 0 %d 1 %d" % (PING, OK, role))


def radar_config_words(r, sum_lo, sum_bytes):
    p = [0] * (32 + 256)
    p[0], p[1], p[2], p[3], p[4], p[5], p[6], p[7], p[8] = sum_lo, MSB, sum_bytes, r.nkv, r.dh, r.elem, r.cap, r.kbase, r.gq
    p[RC_CHUNK_POS], p[RC_PACKED] = r.pos, int(r.packed)
    for g in range(r.nkv):
        p[16 + g] = r.hx[g]
    for i in range(256):
        p[32 + i] = r.lut[i]
    return p


def radar_pass(rng, elem, sum_lo, k_lo, q_lo, tag):
    """One configuration: three chunks (one in two pieces with a channel wrap), then scores."""
    nkv, dh, cap, gq, trows, pos = 2, 8, 4, 2, 3, 4
    # values of the 256 one-byte codes: an arbitrary signed table (the engine supplies the real one)
    lut = [0] * 256
    if elem == 1:
        lut = [rng.randrange(-(1 << 19), 1 << 19) if i % 5 else 0 for i in range(256)]
        lut[7], lut[8] = (1 << 20) - 1, -((1 << 20) - 1)
    r = Radar(nkv, dh, elem, cap, 122, gq, [3, -2], lut)
    w("## radar %s: configuration" % tag)
    params(radar_config_words(r, sum_lo, cap * r.row_bytes))
    req(R_CONFIG, 0, 0, 0, 0, OK)
    w("expectblk 0x24 1")
    w("expectaux 0x8000016c 0x%x" % MSB)
    w("expectaux 0x80000168 0x%x" % (sum_lo >> 28))

    def code():
        if elem == 1:
            return rng.randrange(256)
        # mostly ordinary magnitudes; now and then a tiny, a huge, a zero and an infinity
        x = rng.choice([0.0, 1e-9, 3e4, float("inf"), -float("inf")]) if rng.random() < 0.06 else rng.uniform(-9.0, 9.0) * rng.choice([1.0, 1.0, 0.01, 30.0])
        return bf16(x)

    kbase = WIN0 + (k_lo & 0x0FFFFFFF)
    for chunk in (0, 2, 1):
        w("## radar %s: chunk %d" % (tag, chunk))
        pieces, pwords, at = [], [], 0
        for g in range(nkv):
            codes = [code() for _ in range(pos * dh)]
            # chunk 2: head 1 in two pieces, the second starting in the middle of a row
            cut = [len(codes)] if not (chunk == 2 and g == 1) else [dh + 3, len(codes)]
            lo = 0
            for hi_ in cut:
                part = codes[lo:hi_]
                put_bytes(kbase + at, codes_bytes(part, elem))
                pieces.append((g, lo % dh, part))
                pwords += [u32(k_lo + at), MSB, len(part), g, lo % dh]
                at += (len(part) * elem + 63) & ~63
                lo = hi_
        params(pwords)
        row, exps, sat = r.chunk(pieces)
        r.rows[chunk], r.exps[chunk] = row, exps
        req(R_CHUNK, chunk, len(pieces), 0, 0, OK, sat)
        rb = struct.pack("<%db" % len(row), *row) + bytes(exps) + bytes(EXP_PAD - nkv)
        expect_bytes(WIN1 + (sum_lo & 0x0FFFFFFF) + chunk * r.row_bytes, rb)
    w("## radar %s: scores of chunks 0..3 (chunk 3 has no summary)" % tag)
    q = [[[code() for _ in range(dh)] for _ in range(gq * trows)] for _ in range(nkv)]
    qbytes = b"".join(codes_bytes(row, elem) for g in range(nkv) for row in q[g])
    put_bytes(WIN0 + (q_lo & 0x0FFFFFFF), qbytes)
    for rows in ([2], [0, 2], [1, 0, 2]):
        params([q_lo, MSB] + rows)
        res, gmax, sat = r.score(q, trows, rows, 4)
        req(R_SCORE, 4, len(rows), trows, 0, OK, gmax)
        expect_words(RESULT, res)
    return r, q_lo


def step_code(rng):
    """A packed row's step: mostly of ordinary size, now and then zero, tiny, or above the range."""
    x = rng.choice([0.0, 1e-7, 40.0, float("inf")]) if rng.random() < 0.12 else rng.uniform(0.004, 0.2) * rng.choice([1.0, 1.0, 0.05, 8.0])
    return bf16(x)


def check_summary(r, sum_lo, chunk, row, exps):
    r.rows[chunk], r.exps[chunk] = row, exps
    rb = struct.pack("<%db" % len(row), *row) + bytes(exps) + bytes(EXP_PAD - r.nkv)
    expect_bytes(WIN1 + (sum_lo & 0x0FFFFFFF) + chunk * r.row_bytes, rb)


def check_scores(rng, r, q_lo, trows, picks, chunks):
    """Scores of BF16 query rows against the first `chunks` summaries."""
    q = [[[bf16(rng.uniform(-9.0, 9.0)) for _ in range(r.dh)] for _ in range(r.gq * trows)] for _ in range(r.nkv)]
    put_bytes(WIN0 + (q_lo & 0x0FFFFFFF), b"".join(codes_bytes(row, 2) for g in range(r.nkv) for row in q[g]))
    for rows in picks:
        params([q_lo, MSB] + rows)
        res, gmax, sat = r.score(q, trows, rows, chunks)
        req(R_SCORE, chunks, len(rows), trows, 0, OK, gmax)
        expect_words(RESULT, res)


def radar_long(rng, pos, elem, sum_lo, k_lo, q_lo):
    """Summaries of more than 1024 positions: the 16 pieces of a chunk read one block of rows again and again."""
    nkv, dh, cap, gq, pieces = 1, 4, 3, 1, 16
    lut = [rng.randrange(-(1 << 20) + 1, 1 << 20) for _ in range(256)] if elem == 1 else [0] * 256
    r = Radar(nkv, dh, elem, cap, 122, gq, [1], lut, pos)
    tag = "%s, %d positions" % ("bf16" if elem == 2 else "one-byte", pos)
    w("## radar %s: configuration" % tag)
    params(radar_config_words(r, sum_lo, cap * r.row_bytes))
    req(R_CONFIG, 0, 0, 0, 0, OK)
    each = pos // pieces * dh
    top = 0x7F7F if elem == 2 else max(range(256), key=lambda i: lut[i])
    for chunk, codes in ((0, [bf16(rng.uniform(-300.0, 300.0) * rng.choice([1.0, 0.01])) if elem == 2 else rng.randrange(256) for _ in range(each)]),
                         # every element at the largest value: the sum at its limit, with its sign in channel 1
                         (1, [top | (0x8000 if elem == 2 and i % dh == 1 else 0) for i in range(each)])):
        w("## radar %s: chunk %d, %d pieces of one block" % (tag, chunk, pieces))
        put_bytes(WIN0 + (k_lo & 0x0FFFFFFF), codes_bytes(codes, elem))
        params([k_lo, MSB, each, 0, 0] * pieces)
        row, exps, sat = r.chunk([(0, 0, codes)] * pieces)
        req(R_CHUNK, chunk, pieces, 0, 0, OK, sat)
        check_summary(r, sum_lo, chunk, row, exps)
    poke(2, each + pos % pieces * dh + 1)       # one element more than the summary holds
    req(R_CHUNK, 2, pieces, 0, 0, R_ARG)
    if elem == 2:
        check_scores(rng, r, q_lo, 2, ([0], [1, 0]), 3)


def radar_packed(rng, dh, pos, rows, chunks, gq, trows, picks, sum_lo, k_lo, s_lo, q_lo):
    """Keys of packed 8-bit rows: codes in an order of their own, and a step per row at another address."""
    nkv, cap = 2, 4
    group = min(dh, 256)
    places = list(range(group))
    rng.shuffle(places)
    r = Radar(nkv, dh, 2, cap, 122, gq, [2, -1], places + [0] * (256 - group), pos, True)
    tag = "packed, rows of %d, %d positions" % (dh, pos or DEF_CHUNK_POS)
    w("## radar %s: configuration" % tag)
    params(radar_config_words(r, sum_lo, cap * r.row_bytes))
    req(R_CONFIG, 0, 0, 0, 0, OK)
    w("expectblk 0x24 1")
    for chunk in chunks:
        w("## radar %s: chunk %d" % (tag, chunk))
        pieces, pwords, at, steps_at = [], [], 0, 0
        for g in range(nkv):
            codes = [rng.randrange(-127, 128) for _ in range(rows * dh)]
            if chunk == 1:
                codes[:3] = [-128, 127, -127]
            steps = [step_code(rng) for _ in range(rows)]
            # chunk 2: head 1 in two pieces, the second starting inside a row (whose step both name)
            cut = [len(codes)] if not (chunk == 2 and g == 1) else [2 * dh + 2, len(codes)]
            lo = 0
            for hi_ in cut:
                part, part_steps = codes[lo:hi_], steps[lo // dh:(hi_ + dh - 1) // dh]
                put_bytes(WIN0 + (k_lo & 0x0FFFFFFF) + at, bytes(c & 255 for c in part))
                put_bytes(WIN0 + (s_lo & 0x0FFFFFFF) + steps_at, codes_bytes(part_steps, 2))
                pieces.append((g, lo % dh, part, part_steps))
                pwords += [u32(k_lo + at), MSB, len(part), g, lo % dh, u32(s_lo + steps_at), MSB]
                at += (len(part) + 63) & ~63
                steps_at += (2 * len(part_steps) + 63) & ~63
                lo = hi_
        params(pwords)
        row, exps, sat = r.chunk(pieces)
        req(R_CHUNK, chunk, len(pieces), 0, 0, OK, sat)
        check_summary(r, sum_lo, chunk, row, exps)
    w("## radar %s: scores of chunks 0..3 (chunk 3 has no summary)" % tag)
    check_scores(rng, r, q_lo, trows, picks, 4)
    return r


def radar_packed_long(rng, sum_lo, k_lo, s_lo):
    """One piece of more rows than the core fetches steps for at a time. The rows away from its start, its
    end and the 2048th are zero (memory no line sets)."""
    nkv, dh, rows = 1, 4, 2048 + 37
    r = Radar(nkv, dh, 2, 1, 122, 1, [0], [2, 0, 3, 1] + [0] * 252, 4096, True)
    w("## radar packed: a piece of %d rows" % rows)
    params(radar_config_words(r, sum_lo, r.row_bytes))
    req(R_CONFIG, 0, 0, 0, 0, OK)
    codes, steps = [0] * (rows * dh), [0] * rows
    for first, n in ((0, 4), (1200, 2), (2044, 8), (rows - 5, 4)):
        for i in range(first, first + n):
            codes[i * dh:(i + 1) * dh] = [rng.randrange(-127, 128) for _ in range(dh)]
            steps[i] = bf16(rng.uniform(0.004, 1.9))
        put_bytes(WIN0 + (k_lo & 0x0FFFFFFF) + first * dh, bytes(c & 255 for c in codes[first * dh:(first + n) * dh]))
        put_bytes(WIN0 + (s_lo & 0x0FFFFFFF) + first * 2, codes_bytes(steps[first:first + n], 2))
    # from byte 2 of the first row to byte 1 of the last
    params([k_lo + 2, MSB, len(codes) - 4, 0, 2, s_lo, MSB])
    row, exps, sat = r.chunk([(0, 2, codes[2:-2], steps)])
    req(R_CHUNK, 0, 1, 0, 0, OK, sat)
    check_summary(r, sum_lo, 0, row, exps)


def scenario_radar():
    rng = random.Random(20261130)
    w("# radar core (ARC 45): summaries and scores in both element formats, then every refusal.")
    header(45)
    boot(1)
    w("## requests of the other role are refused")
    req(P_CONFIG, 0, 0, 0, 0, R_ROLE)
    req(P_STEP, 1, 64, 0, 0, R_ROLE)
    w("## work before a configuration is refused")
    req(R_CHUNK, 0, 1, 0, 0, R_STATE)
    req(R_SCORE, 1, 1, 1, 0, R_STATE)
    sum_lo, k_lo, q_lo = 0x70010000, 0x60020000, 0x60040000
    r, _ = radar_pass(rng, 2, sum_lo, k_lo, q_lo, "bf16")
    w("## refusals with a configuration in place")
    params([k_lo, MSB, 8, 0, 0])
    req(R_CHUNK, 4, 1, 0, 0, R_ARG)              # chunk past the capacity
    req(R_CHUNK, 0, 0, 0, 0, R_ARG)              # no piece
    req(R_CHUNK, 0, 17, 0, 0, R_ARG)             # too many pieces
    params([k_lo, MSB, 8, 2, 0])
    req(R_CHUNK, 0, 1, 0, 0, R_ARG)              # head past the heads
    params([k_lo, MSB, 8, 0, 8])
    req(R_CHUNK, 0, 1, 0, 0, R_ARG)              # channel past the row
    params([k_lo, MSB, 0, 0, 0])
    req(R_CHUNK, 0, 1, 0, 0, R_ARG)              # no element
    params([k_lo, MSB, 1024 * 8 + 1, 0, 0])
    req(R_CHUNK, 0, 1, 0, 0, R_ARG)              # more positions than one summary takes
    params([k_lo, 0x10017001, 8, 0, 0])
    req(R_CHUNK, 3, 1, 0, 0, R_ARG)              # address outside the process's device memory
    params([k_lo + 1, MSB, 8, 0, 0])
    req(R_CHUNK, 3, 1, 0, 0, R_ARG)              # odd address
    params([0x6FFFFFF0, MSB, 16, 0, 0])
    req(R_CHUNK, 3, 1, 0, 0, R_ARG)              # crosses the window's end
    params([q_lo, MSB, 3])
    req(R_SCORE, 4, 1, 3, 0, R_ARG)              # row past the step's rows
    req(R_SCORE, 5, 1, 3, 0, R_ARG)              # more chunks than the capacity
    req(R_SCORE, 4, 0, 3, 0, R_ARG)
    req(R_SCORE, 4, 33, 3, 0, R_ARG)
    req(R_SCORE, 4, 1, 65, 0, R_ARG)
    w("## a refused chunk left chunk 3 without a summary; a refused configuration clears the old one")
    good = radar_config_words(r, sum_lo, 4 * r.row_bytes)
    params(good)
    poke(2, 4 * r.row_bytes - 1)
    req(R_CONFIG, 0, 0, 0, 0, R_ARG)             # buffer one byte short
    w("expectblk 0x24 0")
    req(R_SCORE, 1, 1, 3, 0, R_STATE)
    # one bad word at a time: heads, row length, element size, capacity, exponent base, query heads,
    # a head exponent, a table value, and a summary buffer outside the process's device memory
    for field, value in ((2, 4 * r.row_bytes), (3, 0), (3, 9), (4, 6), (4, 1024), (5, 3), (6, 0), (6, 1025), (7, 256), (8, 0), (8, 17),
                         (16, 65), (16, -65), (39, 1 << 20), (39, -(1 << 20)), (1, 0x20016001)):
        poke(field, value)
        if field != 2:
            req(R_CONFIG, 0, 0, 0, 0, R_ARG)
            w("expectblk 0x24 0")
            poke(field, good[field])
    radar_pass(rng, 1, 0x70030000, 0x60060000, 0x60080000, "one-byte")
    for pos, elem in ((2048, 2), (3000, 2), (4096, 1)):
        radar_long(rng, pos, elem, 0x70040000, 0x600A0000, 0x600C0000)
    radar_packed(rng, 8, 0, 5, (0, 2, 1), 2, 3, ([2], [1, 0, 2]), 0x70050000, 0x60100000, 0x60110000, 0x60120000)
    r = radar_packed(rng, 512, 4096, 2, (1,), 1, 1, ([0],), 0x70050000, 0x60140000, 0x60160000, 0x60170000)
    w("## refusals of packed keys")
    for words in ([k_lo, MSB, 512, 0, 0, s, m] for s, m in ((0x60160001, MSB), (0x60160000, 0x10017001), (0x6FFFFFFF, MSB))):
        params(words)                            # steps at an odd address, outside, across the window's end
        req(R_CHUNK, 3, 1, 0, 0, R_ARG)
    params([0x6FFFFF00, MSB, 512, 0, 0, 0x60160000, MSB])
    req(R_CHUNK, 3, 1, 0, 0, R_ARG)              # codes across the window's end
    params([0x60140000, MSB, 1024, 0, 0, 0x6FFFFFFE, MSB])
    req(R_CHUNK, 3, 1, 0, 0, R_ARG)              # two rows, one step left in the window
    good = radar_config_words(r, 0x70050000, 4 * r.row_bytes)
    params(good)
    # packed but not 0 or 1, one-byte queries, rows that end inside a group of places, a place outside, too many positions
    for field, value in ((RC_PACKED, 2), (5, 1), (4, 260), (32 + 200, 256), (32, -1), (RC_CHUNK_POS, 4097)):
        poke(field, value)
        req(R_CONFIG, 0, 0, 0, 0, R_ARG)
        w("expectblk 0x24 0")
        poke(field, good[field])
    req(R_CONFIG, 0, 0, 0, 0, OK)
    w("## a new configuration forgets the summaries")
    params([0x60170000, MSB, 0])
    req(R_SCORE, 1, 1, 1, 0, OK, -0x7FFFFFFF)
    expect_words(RESULT, [0x80000000])
    radar_packed_long(rng, 0x70060000, 0x60180000, 0x601A0000)
    w("## stop: both windows back as the runtime left them")
    req(STOP, 0, 0, 0, 0, OK)
    for n in (0x80000160, 0x80000168):
        w("expectaux 0x%x 0x5" % n)
    for n in (0x80000164, 0x8000016C):
        w("expectaux 0x%x 0x%x" % (n, MSB))
    w("expectblk 0x24 0")
    req(R_SCORE, 1, 1, 3, 0, R_STATE)
    w("req 99 0 %d" % R_KIND)
    w("writes")


def scenario_probes():
    rng = random.Random(20261201)
    w("# probe core (ARC 46): products of weight rows with hidden-state rows, then every refusal.")
    header(46)
    boot(2)
    w("## requests of the other role are refused")
    req(R_CONFIG, 0, 0, 0, 0, R_ROLE)
    req(R_CHUNK, 0, 1, 0, 0, R_ROLE)
    req(R_SCORE, 1, 1, 1, 0, R_ROLE)
    w("## work before a configuration is refused")
    req(P_STEP, 1, 64, 0, 0, R_STATE)
    hidden, probes, xbase, stride = 24, 3, 128, 64
    w_lo, tap_lo = 0x70050000, 0x60070000
    weights = [[rng.randrange(-128, 128) for _ in range(hidden)] for _ in range(probes)]
    weights[1][:4] = [127, -128, 127, -128]
    put_bytes(WIN1 + (w_lo & 0x0FFFFFFF), b"".join(struct.pack("<%db" % hidden, *wr) for wr in weights))
    w("## configuration")
    params([w_lo, MSB, probes * hidden, probes, hidden, xbase])
    req(P_CONFIG, 0, 0, 0, 0, OK)
    w("expectblk 0x24 1")
    w("expectaux 0x8000016c 0x%x" % MSB)

    def code():
        x = rng.choice([0.0, 1e-9, 5e3, -5e3, float("inf")]) if rng.random() < 0.15 else rng.uniform(-12.0, 12.0) * rng.choice([1.0, 0.05, 20.0])
        return bf16(x)

    xrows = [[code() for _ in range(hidden)] for _ in range(6)]
    for t, x in enumerate(xrows):
        put_bytes(WIN0 + (tap_lo & 0x0FFFFFFF) + t * stride, codes_bytes(x, 2))
    for rows in ([0], [5, 1], [3, 2, 4, 0]):
        w("## step rows %s" % rows)
        params([tap_lo, MSB] + rows)
        res, sat = probe_rows([xrows[t] for t in rows], weights, xbase)
        req(P_STEP, len(rows), stride, 0, 0, OK, sat)
        expect_words(RESULT, [v for row in res for v in row])
    w("## refusals")
    params([tap_lo, MSB, 0])
    req(P_STEP, 0, stride, 0, 0, R_ARG)
    req(P_STEP, 33, stride, 0, 0, R_ARG)
    req(P_STEP, 1, stride + 1, 0, 0, R_ARG)      # odd distance between rows
    req(P_STEP, 1, 46, 0, 0, R_ARG)              # rows would overlap
    params([tap_lo, MSB, 64])
    req(P_STEP, 1, stride, 0, 0, R_ARG)          # row past the step's rows
    params([tap_lo, 0x10007001, 0])
    req(P_STEP, 1, stride, 0, 0, R_ARG)          # address outside the process's device memory
    params([0x6FFFFFE0, MSB, 0])
    req(P_STEP, 1, stride, 0, 0, R_ARG)          # crosses the window's end
    good = [w_lo, MSB, probes * hidden, probes, hidden, xbase]
    params(good)
    for field, value in ((3, 0), (3, 17), (4, 0), (4, 8193), (5, 256), (2, probes * hidden - 1), (1, 0x30016001)):
        poke(field, value)
        req(P_CONFIG, 0, 0, 0, 0, R_ARG)
        w("expectblk 0x24 0")
        poke(field, good[field])
    params([tap_lo, MSB, 0])
    req(P_STEP, 1, stride, 0, 0, R_STATE)        # the refused configuration cleared the old one
    w("## stop")
    req(STOP, 0, 0, 0, 0, OK)
    for n in (0x80000160, 0x80000168):
        w("expectaux 0x%x 0x5" % n)
    w("req 0 0 %d" % R_KIND)
    w("writes")


def scenario_watchdog():
    rng = random.Random(20261202)
    w("# watchdog core (ARC 68): non-finite elements in rows of a step's buffer, then every refusal.")
    header(68)
    boot(3)
    w("## requests of the other roles are refused")
    for kind in (R_CONFIG, R_CHUNK, R_SCORE, P_CONFIG, P_STEP):
        req(kind, 0, 1, 1, 0, R_ROLE)
    w("## a scan before a configuration is refused")
    params([0x60070000, MSB, 0])
    req(W_SCAN, 1, 0, 0, 0, R_STATE)
    elems, stride = 37, 80                       # an odd row length: the last element is read alone
    w("## configurations the firmware refuses")
    for a0, a1 in ((0, stride), (MAX_WD_ELEMS + 1, 4 * MAX_WD_ELEMS), (elems, 78), (elems, 72), (elems, 2 * MAX_WD_ELEMS + 4)):
        req(W_CONFIG, a0, a1, 0, 0, R_ARG)
        w("expectblk 0x24 0")
    w("## configuration")
    req(W_CONFIG, elems, stride, 0, 0, OK)
    w("expectblk 0x24 1")
    req(W_CONFIG, MAX_WD_ELEMS, 2 * MAX_WD_ELEMS, 0, 0, OK)   # the largest row the firmware takes
    req(W_CONFIG, elems, stride, 0, 0, OK)

    def finite():
        x = rng.choice([0.0, -0.0, 1e-40, 3.0e38, -3.0e38]) if rng.random() < 0.2 else rng.uniform(-30.0, 30.0)
        return bf16(x)

    data = [[finite() for _ in range(elems)] for _ in range(6)]
    data[2][:4] = [0x7F7F, 0xFF7F, 0x0001, 0x8001]      # largest finite values and denormals
    data[1][0], data[1][5] = 0x7FC0, 0xFF80              # NaN in a word's low half, -Inf in a high half
    data[3][36] = 0x7FC1                                 # NaN in the last, odd element
    data[4][1], data[4][2] = 0xFFFF, 0x7F80              # negative NaN, +Inf
    tap_lo = 0x60070000
    for t, x in enumerate(data):
        put_bytes(WIN0 + (tap_lo & 0x0FFFFFFF) + t * stride, codes_bytes(x, 2) + bytes(stride - 2 * elems))
    for rows in ([0], [2, 5, 0], [1], [5, 3], [4, 1, 3], [3, 3]):
        w("## scan rows %s" % rows)
        params([tap_lo, MSB] + rows)
        bad, row, elem, bits = wd_scan(data, rows)
        req(W_SCAN, len(rows), 0, 0, 0, OK, bad)
        expect_words(RESULT, [bad, row, elem, bits])
    w("## refusals")
    params([tap_lo, MSB, 0])
    req(W_SCAN, 0, 0, 0, 0, R_ARG)               # no row
    req(W_SCAN, 33, 0, 0, 0, R_ARG)              # more rows than a request names
    params([tap_lo, MSB, 64])
    req(W_SCAN, 1, 0, 0, 0, R_ARG)               # row past the step's rows
    params([tap_lo + 2, MSB, 0])
    req(W_SCAN, 1, 0, 0, 0, R_ARG)               # not a whole word
    params([tap_lo, 0x10007001, 0])
    req(W_SCAN, 1, 0, 0, 0, R_ARG)               # address outside the process's device memory
    params([0x6FFFFFE0, MSB, 1])
    req(W_SCAN, 1, 0, 0, 0, R_ARG)               # crosses the window's end
    req(W_CONFIG, 0, stride, 0, 0, R_ARG)
    params([tap_lo, MSB, 0])
    req(W_SCAN, 1, 0, 0, 0, R_STATE)             # the refused configuration cleared the old one
    w("## stop")
    req(STOP, 0, 0, 0, 0, OK)
    for n in (0x80000160, 0x80000168):
        w("expectaux 0x%x 0x5" % n)
    for n in (0x80000164, 0x8000016C):
        w("expectaux 0x%x 0x%x" % (n, MSB))
    w("req 0 0 %d" % R_KIND)
    w("writes")


def scenario_recorder():
    w("# recorder core (ARC 47): one record per launch from the counters of sync manager 3, then every refusal.")
    header(47)
    counters = {}

    def sm(s, off):
        return FR_SM + 0x200 * s + off

    def put(s, m, p, e, rec=None):
        for off, v in ((0x000, m), (0x040, p), (0x140, e)):
            w("mem 0x%08x 0x%x" % (sm(s, off), v))
            counters[(s, off)] = v
        w("loops 40")                            # every set is read at least once (one idle set per pass)
        if rec is not None:
            rec.sample(s, m, p, e)

    for s in range(16):                          # all counters at zero before the start
        for off in (0x000, 0x040, 0x140):
            w("mem 0x%08x 0" % sm(s, off))
    boot(4)
    w("## requests of the other roles are refused")
    for kind in (R_CONFIG, R_CHUNK, R_SCORE, P_CONFIG, P_STEP):
        req(kind, 0, 1, 1, 0, R_ROLE)
    w("## a read before the start is refused; nothing is recorded before the start")
    req(FR_READ, 1, 0, 0, 0, R_STATE)
    put(3, 9, 9, 9)
    put(3, 0, 0, 0)
    req(FR_START, 0, 0, 0, 0, OK, FR_RING)
    w("expectblk 0x24 1")
    w("expectblk 0xd4 0")
    rec = Recorder()

    def read(want, tag):
        w("## read from record %d (%s)" % (want, tag))
        n_written = len(rec.records)
        oldest = max(1, n_written - FR_RING + 1)
        first = max(want if want else 1, oldest)
        n = max(0, min(n_written - first + 1, FR_READ_MAX))
        req(FR_READ, want, 0, 0, 0, OK, n)
        expect_words(RESULT, [n_written, first, n])
        for i in range(n):
            seq, s, m, p, e, flags, reached = rec.records[first - 1 + i]
            base = RESULT + 4 * (FR_HEAD + 32 * i)
            expect_words(base, [seq, s])
            expect_words(base + 4 * 6, [m, p, e])
            expect_words(base + 4 * 10, [flags])
            # the time marks the launch did not reach stay zero
            for k in range(reached, 16):
                w("expectmem 0x%08x 0x0" % (base + 4 * (11 + k)))
            for k in range(27, 32):
                w("expectmem 0x%08x 0x0" % (base + 4 * k))

    w("## a launch on set 1 whose counters go to zero together")
    put(1, 5, 3, 1, rec)
    put(1, 70, 3, 1, rec)
    put(1, 200, 40, 2, rec)
    put(1, 0, 0, 0, rec)
    w("## a launch on set 0 reset counter by counter")
    put(0, 100, 40, 9, rec)
    put(0, 0, 40, 9, rec)
    put(0, 0, 0, 9, rec)
    put(0, 0, 0, 0, rec)
    read(1, "two records")
    read(2, "the second")
    read(3, "none yet")
    w("## two launches at once, one still counting at the read")
    put(15, 64, 1, 0, rec)
    put(7, 1000, 2, 0, rec)
    put(15, 0, 0, 0, rec)
    read(3, "the launch on set 15")
    put(7, 1100, 2, 0, rec)
    put(7, 1100, 0, 0, rec)
    put(7, 0, 0, 0, rec)
    read(0, "every record")
    w("## more launches than one read copies")
    for k in range(34):
        put(k % 16, 64 * (k % 5) + 1, k + 1, 1, rec)
        put(k % 16, 0, 0, 0, rec)
    read(1, "the first 31")
    read(32, "the rest")
    w("## a new start clears the record; stop ends the recording")
    req(FR_START, 0, 0, 0, 0, OK, FR_RING)
    rec = Recorder()
    read(1, "nothing after the start")
    put(2, 7, 7, 7, rec)
    put(2, 0, 0, 0, rec)
    read(1, "one")
    req(STOP, 0, 0, 0, 0, OK)
    w("expectblk 0x24 0")
    req(FR_READ, 1, 0, 0, 0, R_STATE)
    put(2, 5, 5, 5)
    put(2, 0, 0, 0)
    for n in (0x80000160, 0x80000168):
        w("expectaux 0x%x 0x5" % n)
    w("stores 1")
    w("req 0 0 %d" % R_KIND)
    w("writes")


def scenario_patcher():
    rng = random.Random(20261211)
    w("# patcher core (ARC 48): products of steering directions with hidden-state rows, the dose rule,")
    w("# the control table in device memory, then every refusal.")
    header(48)
    boot(5)
    w("## requests of the other roles are refused")
    for kind in (R_CONFIG, R_CHUNK, R_SCORE, P_CONFIG, P_STEP, W_CONFIG, W_SCAN, FR_START, FR_READ):
        req(kind, 0, 1, 1, 0, R_ROLE)
    w("## work before a configuration is refused")
    req(S_STEP, 1, 64, 0, 0, R_STATE)
    req(S_CTL, 0, SM_AUTO, 0, 1, R_STATE)
    layers, hidden, xbase, stride, lanes, trigger = 3, 24, 128, 64, 4, 1
    buf_lo = 0x70050000
    taps = [0x60070000, 0x60090000, 0x600B0000]
    buf = WIN1 + (buf_lo & 0x0FFFFFFF)
    weights = [[rng.randrange(-127, 128) for _ in range(hidden)] for _ in range(layers)]
    weights[0][:4] = [127, -127, 127, -127]
    reads = [[rng.randrange(-127, 128) for _ in range(hidden)] for _ in range(2)]
    # the buffer holds other bytes before the configuration: the core must clear its table
    put_bytes(buf, bytes(rng.randrange(1, 256) for _ in range(CT_BYTES)) + b"".join(struct.pack("<%db" % hidden, *wr) for wr in weights + reads))

    def code():
        x = rng.choice([0.0, 1e-9, 5e3, -5e3, float("inf")]) if rng.random() < 0.1 else rng.uniform(-12.0, 12.0) * rng.choice([1.0, 0.05, 20.0])
        return bf16(x)

    nrows = 8
    data = [[[code() for _ in range(hidden)] for _ in range(nrows)] for _ in range(layers)]
    for l in range(layers):
        for t in range(nrows):
            put_bytes(WIN0 + (taps[l] & 0x0FFFFFFF) + t * stride, codes_bytes(data[l][t], 2))
    # thresholds between the trigger layer's products, so that some rows fire the rule and some release it
    probe = Patcher(weights, xbase, trigger, 0, 0, 0, 0, 0, lanes)
    words, _ = probe.step([[data[l][t] for t in range(nrows)] for l in range(layers)], 0, False)
    prod = [wrap32(words[SR_HEAD + 2 * (t * layers + trigger)]) for t in range(nrows)]
    ds = sorted(prod)
    on, off = (ds[4] + ds[5]) // 2, (ds[1] + ds[2]) // 2
    alpha, ramp, hold = 230, 100, 1
    # a row above THR_ON, one below THR_OFF, one between the two
    hot = next(t for t in range(nrows) if prod[t] > on)
    cold = next(t for t in range(nrows) if prod[t] < off)
    mid = next(t for t in range(nrows) if off <= prod[t] <= on)

    def config_words(p):
        return [buf_lo, MSB, CT_BYTES + (layers + len(p.reads)) * hidden, layers, hidden, xbase, p.trigger, u32(p.on), u32(p.off), u32(p.alpha), p.ramp,
                p.hold, p.lanes, len(p.reads)] + [u32(thr) for _, thr in p.reads]

    def config(p):
        params(config_words(p))
        req(S_CONFIG, 0, 0, 0, 0, OK)
        w("expectblk 0x24 1")
        expect_words(buf, p.table)

    def ctl(p, lane, mode, dose, begin):
        epoch = p.ctl(lane, mode, dose, begin)
        req(S_CTL, lane, mode, u32(dose), 1 if begin else 0, OK, epoch)
        expect_words(buf, p.table)

    def step(p, rows, lane, rule):
        w("## step rows %s of lane %d%s" % (rows, lane, ", through the rule" if rule else ""))
        for l in range(layers):
            poke(2 * l, taps[l])
            poke(2 * l + 1, MSB)
        for i, t in enumerate(rows):
            poke(SS_ROWS + i, t)
        words, sat = p.step([[data[l][t] for t in rows] for l in range(layers)], lane, rule)
        req(S_STEP, len(rows), stride, lane, 1 if rule else 0, OK, sat)
        expect_words(RESULT, words)
        expect_words(buf, p.table)

    w("## configuration: a table of zero doses, slot 0 live")
    p = Patcher(weights, xbase, trigger, on, off, alpha, ramp, hold, lanes)
    config(p)
    w("expectaux 0x8000016c 0x%x" % MSB)
    w("## readings without the rule: every lane is off, the table stays as it is")
    step(p, [0], 0, False)
    step(p, [5, 1], 2, True)                    # a lane that is off counts its rows and keeps a dose of 0
    w("## lane 0 in mode AUTO: the rule fires, ramps, holds and releases")
    ctl(p, 0, SM_AUTO, 0, True)
    step(p, [cold, mid], 0, True)               # nothing fires: the dose stays 0 and the table as it is
    step(p, [hot], 0, True)                     # fires: armed, one ramp step up
    step(p, [mid], 0, True)                     # between the thresholds: stays armed, the hold count untouched
    step(p, [cold], 0, True)                    # below THR_OFF: the hold count goes down, the dose reaches ALPHA
    step(p, [cold], 0, True)                    # the count is used up: released, one ramp step down
    step(p, [mid, mid], 0, True)                # down to 0, never below
    step(p, [hot, cold, cold, cold], 0, True)   # a whole cycle inside one request
    step(p, [hot, hot, cold, hot, mid, cold, cold, hot], 0, True)   # a later firing sets the hold count again
    step(p, [0, 1, 2, 3, 4, 5, 6, 7], 0, True)
    step(p, [1, 3], 0, False)                   # readings alone leave the rule where it is
    w("## lane 1 in mode MANUAL with a negative dose; lane 0 keeps its own")
    ctl(p, 1, SM_MANUAL, -128, True)
    step(p, [4, 2], 1, True)
    ctl(p, 1, SM_MANUAL, 384, False)
    w("## every lane off, then every lane AUTO again without a new request: the counts stay")
    ctl(p, LANE_ALL, SM_OFF, 0, False)
    step(p, [6], 0, True)
    ctl(p, LANE_ALL, SM_AUTO, 0, False)
    step(p, [7, 6, 5, 4], 3, True)
    w("## a rule that latches: no ramp, held for the rest of the request")
    p = Patcher(weights, xbase, 2, on, off, -77, 0, HOLD_FOREVER, lanes)
    probe = Patcher(weights, xbase, 2, 0, 0, 0, 0, 0, lanes)
    words, _ = probe.step([[data[l][t] for t in range(nrows)] for l in range(layers)], 0, False)
    ds = sorted(wrap32(words[SR_HEAD + 2 * (t * layers + 2)]) for t in range(nrows))
    p.on, p.off = (ds[5] + ds[6]) // 2, (ds[5] + ds[6]) // 2
    config(p)
    ctl(p, 3, SM_AUTO, 0, True)
    for rows in ([0, 1, 2, 3], [4, 5, 6, 7], [0, 1, 2, 3, 4, 5, 6, 7]):
        step(p, rows, 3, True)
    ctl(p, 3, SM_AUTO, 0, True)                 # the next request of the lane starts released
    w("## prompt readings: a direction and a threshold of their own, one cell per row of one buffer")

    def read_step(p, read, t, lane, rule):
        w("## prompt reading %d of row %d, lane %d%s" % (read, t, lane, ", through the rule" if rule else ""))
        poke(0, taps[2])
        poke(1, MSB)
        poke(SS_ROWS, t)
        words, sat = p.step([[data[2][t]]], lane, rule, read + 1)
        req(S_STEP, 1, stride, lane, ((read + 1) << 8) | (1 if rule else 0), OK, sat)
        expect_words(RESULT, words)
        expect_words(buf, p.table)

    prods = []
    for wr in reads:
        q = Patcher(weights, xbase, trigger, 0, 0, 0, 0, 0, lanes, [(wr, 0)])
        prods.append([wrap32(q.step([[data[2][t]]], 0, False, 1)[0][SR_HEAD]) for t in range(nrows)])
    mids = [(sorted(d)[3] + sorted(d)[4]) // 2 for d in prods]
    p = Patcher(weights, xbase, trigger, on, off, alpha, 0, HOLD_FOREVER, lanes, [(reads[0], mids[0]), (reads[1], mids[1])])
    config(p)
    for read in range(2):
        for above in (False, True):             # a row below the reading's threshold, then one above it
            t = next(t for t in range(nrows) if (prods[read][t] > mids[read]) == above)
            ctl(p, read, SM_AUTO, 0, True)
            read_step(p, read, t, read, True)
            read_step(p, read, t, read, False)
            step(p, [cold], read, True)         # the rows after it go through the layers' rule as before
    req(S_STEP, 1, stride, 0, 0x300, R_ARG)      # a reading the configuration does not have
    req(S_STEP, 1, stride, 0, 0x102, R_ARG)      # an unknown flag beside a reading
    w("## refusals of a step")
    good_rows = [0]

    def step_params(tap=None, hi=MSB, row=0):
        for l in range(layers):
            poke(2 * l, taps[l] if tap is None else tap)
            poke(2 * l + 1, hi)
        poke(SS_ROWS, row)

    step_params()
    req(S_STEP, 0, stride, 0, 0, R_ARG)          # no row
    req(S_STEP, 33, stride, 0, 0, R_ARG)         # more rows than a request names
    req(S_STEP, 1, stride + 1, 0, 0, R_ARG)      # odd distance between rows
    req(S_STEP, 1, 46, 0, 0, R_ARG)              # rows would overlap
    req(S_STEP, 1, stride, lanes, 0, R_ARG)      # a lane the configuration does not have
    req(S_STEP, 1, stride, 0, 2, R_ARG)          # an unknown flag
    step_params(row=64)
    req(S_STEP, 1, stride, 0, 0, R_ARG)          # row past the step's rows
    step_params(hi=0x10007001)
    req(S_STEP, 1, stride, 0, 0, R_ARG)          # address outside the process's device memory
    step_params(tap=0x6FFFFFE0)
    req(S_STEP, 1, stride, 0, 0, R_ARG)          # crosses the window's end
    w("## refusals of a control request")
    req(S_CTL, 0, 3, 0, 0, R_ARG)                # no such mode
    req(S_CTL, 0, SM_MANUAL, ALPHA_LIMIT + 1, 0, R_ARG)
    req(S_CTL, 0, SM_MANUAL, u32(-ALPHA_LIMIT - 1), 0, R_ARG)
    req(S_CTL, lanes, SM_AUTO, 0, 0, R_ARG)      # a lane the configuration does not have
    req(S_CTL, 0, SM_AUTO, 0, 2, R_ARG)          # an unknown flag
    expect_words(buf, p.table)                   # none of them touched the table
    w("## the largest doses are taken")
    ctl(p, 0, SM_MANUAL, ALPHA_LIMIT, False)
    ctl(p, 0, SM_MANUAL, -ALPHA_LIMIT, False)
    w("## more rows and layers than the result area holds are refused")
    wide = 16
    put_bytes(WIN1 + 0x00060000, bytes(CT_BYTES + wide * 8))
    params([0x70060000, MSB, CT_BYTES + wide * 8, wide, 8, xbase, 0, 0, 0, 0, 0, 0, 1, 0])
    req(S_CONFIG, 0, 0, 0, 0, OK)
    for l in range(wide):
        poke(2 * l, taps[0])
        poke(2 * l + 1, MSB)
    poke(SS_ROWS, 0)
    req(S_STEP, 32, 16, 0, 0, R_ARG)             # 8 + 32 * 16 * 2 words
    w("## configurations the firmware refuses")
    good = config_words(p)
    params(good)
    for field, value in ((3, 0), (3, 17), (4, 0), (4, 8193), (5, 256), (6, layers), (12, 0), (12, 17), (8, u32(p.on + 1)),
                         (9, ALPHA_LIMIT + 1), (9, u32(-ALPHA_LIMIT - 1)), (10, 2 * ALPHA_LIMIT + 1), (2, CT_BYTES + (layers + 2) * hidden - 1), (13, 5), (13, 3),
                         (2, CT_BYTES - 1), (0, buf_lo + 2), (1, 0x30016001)):
        poke(field, value)
        req(S_CONFIG, 0, 0, 0, 0, R_ARG)
        w("expectblk 0x24 0")
        poke(field, good[field])
    step_params()
    req(S_STEP, 1, stride, 0, 0, R_STATE)        # the refused configuration cleared the old one
    req(S_CTL, 0, SM_AUTO, 0, 0, R_STATE)
    w("## stop")
    params(good)
    req(S_CONFIG, 0, 0, 0, 0, OK)
    req(STOP, 0, 0, 0, 0, OK)
    for n in (0x80000160, 0x80000168):
        w("expectaux 0x%x 0x5" % n)
    for n in (0x80000164, 0x8000016C):
        w("expectaux 0x%x 0x%x" % (n, MSB))
    w("req 0 0 %d" % R_KIND)
    w("writes")


def scenario_observer():
    w("# One read-only Direct observer. The check emulates window 0 at the same offset.")
    header(49)
    boot(6)
    req(O_STEP, 1, 0, 0, 0, R_STATE)
    req(W_SCAN, 1, 0, 0, 0, R_ROLE)
    for mode, layers, rows in [(0, 1, 1), (1, 0, 1), (2, 65, 1), (1, 1, 2), (2, 1, 0), (2, 1, 17)]:
        req(O_CONFIG, mode, layers, rows, 0, R_ARG)
    for mode, lo, hi in [(1, 2, MSB), (1, 0xffffffc4, MSB), (1, 0, 0), (2, 4, MSB), (2, 0xffffffe0, MSB | 255)]:
        params([lo, hi])
        req(O_CONFIG, mode, 1, mode, 0, R_ARG)
    req(O_STEP, 1, 0, 0, 0, R_STATE)
    w("## Two distinct K=0 rows, canonical slots in both matrices")
    params([0x50000104, MSB, 0x50000180, MSB])
    req(O_CONFIG, 1, 2, 1, 0, OK)
    params([0, 0])  # edits to the parameters cannot retarget reads
    req(O_STEP, 2, 0, 0, 0, R_ARG)
    req(O_STEP, 1, 1, 0, 0, R_ARG)
    ids = [[0, 255, 1, 7, 128, 211, 39, 9], [33, 77, 88, 40, 0, 22, 8, 19]]
    for offset, row in zip([0x104, 0x180], ids):
        put_bytes(WIN0 + offset, b"".join(struct.pack("<I", i + 65536) for i in row * 2))
    req(O_STEP, 1, 0, 0, 0, OK, 0)
    expect_bytes(RESULT, bytes(ids[0] + ids[1]))
    put_bytes(WIN0 + 0x104 + 32, struct.pack("<I", 65537))
    for offset in (0, 32):
        put_bytes(WIN0 + 0x180 + offset, bytes(4))
    req(O_STEP, 1, 0, 0, 0, OK, 2)
    w("## Dense BF16 peaks, signed inputs, non-finite and an odd sample count")
    params([0x50001000, MSB])
    req(O_CONFIG, 2, 1, 3, 0, OK)
    peaks = [bf16(7), bf16(32), 0x7fc1]
    for r, peak in enumerate(peaks):
        row = [bf16(-1)] * 16
        row[15 - r] = peak | 0x8000
        put_bytes(WIN0 + 0x1000 + r * 10240, codes_bytes(row, 2))
    req(O_STEP, 0, 0, 0, 0, R_ARG)
    req(O_STEP, 4, 0, 0, 0, R_ARG)
    req(O_STEP, 3, 0, 0, 0, OK, 0)
    expect_bytes(RESULT, codes_bytes(peaks + [0], 2))
    req(O_STEP, 1, 0, 0, 0, OK, 0)
    expect_words(RESULT, [peaks[0]])
    req(O_STEP, 1, 1, 0, 0, OK, 0)
    expect_words(RESULT, [peaks[1]])
    for n, first in [(1, 2), (1, 0xffffffff), (2, 1), (3, 1)]:
        req(O_STEP, n, first, 0, 0, R_ARG)
    req(STOP, 0, 0, 0, 0, OK)
    req(O_STEP, 1, 0, 0, 0, R_STATE)
    w("expectaux 0x80000160 0x5")
    w("expectaux 0x80000164 0x%x" % MSB)
    w("stores 1")
    w("writes")


def scenario_idle():
    w("# a core without a role (ARC 52), started with an address that is not a fence register:")
    w("# it writes nothing outside its own data memory and refuses every request but the ping.")
    header(52, hs=0xF4A0A2A4)
    boot(0, hs_done=False)
    for kind in (STOP, R_CONFIG, R_CHUNK, R_SCORE, P_CONFIG, P_STEP, W_CONFIG, W_SCAN, FR_START, FR_READ, S_CONFIG, S_CTL, S_STEP, O_CONFIG, O_STEP):
        req(kind, 0, 1, 1, 0, R_ROLE)
    w("req 3 0 %d" % R_KIND)
    for n in (0x80000160, 0x80000168):
        w("expectaux 0x%x 0x5" % n)
    w("expectblk 0xcc 0")                         # no window register was written
    w("stores 0")
    w("writes")


if __name__ == "__main__":
    {"radar": scenario_radar, "probes": scenario_probes, "watchdog": scenario_watchdog, "recorder": scenario_recorder,
     "patcher": scenario_patcher, "observer": scenario_observer, "idle": scenario_idle}[sys.argv[1]]()
    print("\n".join(out))
