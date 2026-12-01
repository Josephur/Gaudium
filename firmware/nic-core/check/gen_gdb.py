#!/usr/bin/env python3
"""gen_gdb.py <plain disassembly> <scenario file>: writes a gdb script (stdout) that runs the NIC-core firmware
under QEMU's ARCv2 model with the same scenario file the Ghidra check uses.

QEMU has neither the card's own auxiliary registers nor its config space, so the script stops at every
instruction that touches them, supplies the value from the scenario, and steps over it:
  lr rX,[0x8000....]   card aux register, number fixed      -> rX = scenario value
  lr rX,[rY]           card aux register, number in rY      -> rX = scenario value for the number in rY
  st.di rX,[rY]        uncached store (config space)        -> recorded ($st_addr, $st_val, $st_count), not executed
Progress is followed with watchpoints on the control block, so no code address is assumed."""
import re
import sys

PB = 0x80000600
RAM_TOP = 0x80200000
dis, scen = sys.argv[1], sys.argv[2]
sites = []
for line in open(dis):
    m = re.match(r"^\s*([0-9a-f]{8}):\t([0-9a-f ]+?)\s*\t(.*)$", line)
    if not m:
        continue
    addr, nbytes, text = int(m.group(1), 16), len(m.group(2).replace(" ", "")) // 2, m.group(3).split(";")[0].strip()
    t = " ".join(text.split())
    m1 = re.match(r"lr (r\d+),\[0x(8[0-9a-f]{7})\]$", t)
    m2 = re.match(r"lr (r\d+),\[(r\d+)\]$", t)
    m3 = re.match(r"st\.di (r\d+),\[(r\d+)\]$", t)
    m4 = re.match(r"ld\.di (r\d+),\[(r\d+)\]$", t)
    m5 = re.match(r"sr (r\d+),\[0x(8[0-9a-f]{7})\]$", t)
    if m5:   # a write to a card aux register (the window registers) is kept in the same variable its reads use
        sites.append(("srfixed", addr, nbytes, m5.group(1), int(m5.group(2), 16)))
    if m4:
        sites.append(("lddi", addr, nbytes, m4.group(1), m4.group(2)))
    if m1:
        sites.append(("fixed", addr, nbytes, m1.group(1), int(m1.group(2), 16)))
    elif m2:
        sites.append(("var", addr, nbytes, m2.group(1), m2.group(2)))
    elif m3:
        sites.append(("stdi", addr, nbytes, m3.group(1), m3.group(2)))

cmds = []
auxnums = set()
highmem = set()   # addresses above QEMU's RAM (config space): kept in gdb variables
for line in open(scen):
    t = line.strip()
    if not t or (t.startswith("#") and not t.startswith("##")):
        continue
    if t.startswith("##"):
        cmds.append(("say", t[2:].strip()))
        continue
    f = t.split()
    if f[0] == "reqv":
        f = ["req", f[1], f[2]] + f[4:] + ["value=" + f[3]]
    if f[0] == "reqw":   # reqw <kind> <addr> <pad> <arg2> <arg3> <status> [value] [extra]
        f = ["req", f[1], f[2]] + f[6:] + ["value=" + f[3], "arg2=" + f[4], "arg3=" + f[5], "checkval=1"]
    if f[0] == "expectaux":
        auxnums.add(int(f[1], 0))
    cmds.append(tuple(f))
    if f[0] == "aux" and int(f[1], 0) >= 0x80000000:
        auxnums.add(int(f[1], 0))
    if f[0] in ("mem", "expectmem") and int(f[1], 0) >= RAM_TOP:
        highmem.add(int(f[1], 0))
for s in sites:
    if s[0] in ("fixed", "srfixed"):
        auxnums.add(s[4])

o = []
w = o.append
w("set pagination off\nset confirm off\nset $fails = 0\nset $st_count = 0\nset $st_addr = 0\nset $st_val = 0\nset $seq = 0\nset $sr_count = 0")
for n in sorted(auxnums):
    w("set $aux_%08x = 0" % n)
for a in sorted(highmem):
    w("set $hm_%08x = 0" % a)
for s in sites:
    w("break *0x%08x" % s[1])
w("define go\n continue\n set $again = 1\n while $again\n  set $again = 0")
for s in sites:
    w("  if $pc == 0x%08x" % s[1])
    if s[0] == "fixed":
        w("   set $%s = $aux_%08x" % (s[3], s[4]))
    elif s[0] == "srfixed":
        w("   set $aux_%08x = $%s\n   set $sr_count = $sr_count + 1" % (s[4], s[3]))
    elif s[0] == "var":
        w("   set $n = $%s\n   set $v = 0" % s[4])
        for n in sorted(auxnums):
            w("   if $n == 0x%08x\n    set $v = $aux_%08x\n   end" % (n, n))
        w("   set $%s = $v" % s[3])
    elif s[0] == "lddi":
        # a load from above the machine's RAM is answered from the scenario's values; one inside RAM runs natively
        w("   if $%s >= 0x%x\n    set $n = $%s\n    set $v = 0" % (s[4], RAM_TOP, s[4]))
        for a in sorted(highmem):
            w("    if $n == 0x%08x\n     set $v = $hm_%08x\n    end" % (a, a))
        w("    set $%s = $v\n    set $pc = 0x%08x\n   end\n   set $again = 1\n  end" % (s[3], s[1] + s[2]))
        continue
    else:
        # an uncached store above the machine's RAM (config space) is recorded and not executed; one inside RAM
        # (a buffer behind a window) runs natively
        w("   if $%s >= 0x%x" % (s[4], RAM_TOP))
        w("    set $st_addr = $%s\n    set $st_val = $%s\n    set $st_count = $st_count + 1" % (s[4], s[3]))
        for a in sorted(highmem):
            w("    if $st_addr == 0x%08x\n     set $hm_%08x = $st_val\n    end" % (a, a))
        w("    set $pc = 0x%08x\n   end\n   set $again = 1\n  end" % (s[1] + s[2]))
        continue
    w("   set $pc = 0x%08x\n   set $again = 1\n  end" % (s[1] + s[2]))
w("  if $again\n   continue\n  end\n end\nend")
w("define blk\n printf \"  block: magic 0x%%08x version %%d state 0x%%x heartbeat %%d word1 %%d canary_seen 0x%%x arc_num %%d answered %%d | hs: state %%d addr 0x%%08x value 0x%%08x; uncached stores so far %%d (last 0x%%08x <- 0x%%08x)\\n\", "
  "{unsigned int}0x%x, {unsigned int}0x%x, {unsigned int}0x%x, {unsigned int}0x%x, {unsigned int}0x80000004, {unsigned int}0x%x, {unsigned int}0x%x, {unsigned int}0x%x, {unsigned int}0x%x, {unsigned int}0x%x, {unsigned int}0x%x, $st_count, $st_addr, $st_val\nend"
  % (PB, PB + 4, PB + 8, PB + 0xc, PB + 0x18, PB + 0x1c, PB + 0x3c, PB + 0x74, PB + 0x64, PB + 0x70))


def watch_go(addr, ignore=0):
    w("watch *(unsigned int *)0x%08x" % addr)
    w("set $wp = $bpnum")
    if ignore:
        w("ignore $wp %d" % ignore)
    w("go\ndelete $wp")


for c in cmds:
    k = c[0]
    if k == "say":
        w('printf "== %s\\n"' % c[1].replace('"', "'"))
    elif k == "aux":
        n, v = int(c[1], 0), int(c[2], 0)
        if n >= 0x80000000:
            w("set $aux_%08x = 0x%x" % (n, v))
    elif k == "mem":
        a, v = int(c[1], 0), int(c[2], 0)
        if a < RAM_TOP:
            w("set {unsigned int}0x%08x = 0x%x" % (a, v))
        else:
            w("set $hm_%08x = 0x%x" % (a, v))
    elif k == "boot":
        watch_go(PB)
        w('printf "boot: stopped at pc 0x%08x\\n", $pc\nblk')
        w("if {unsigned int}0x%x != 0x43494E47 || {unsigned int}0x%x != 2\n printf \"  FAIL: boot\\n\"\n set $fails = $fails + 1\nend" % (PB, PB + 8))
        w("if {unsigned int}0x80000000 != 0\n printf \"  FAIL: canary word written\\n\"\n set $fails = $fails + 1\nend")
    elif k == "loops":
        n = int(c[1], 0)
        w("set $hb0 = {unsigned int}0x%x" % (PB + 0xc))
        watch_go(PB + 0xc, n - 1)
        w('printf "loops %d: heartbeat %%d -> %%d\\n", $hb0, {unsigned int}0x%x\nblk' % (n, PB + 0xc))
        w("if {unsigned int}0x%x < $hb0 + %d\n printf \"  FAIL: loops\\n\"\n set $fails = $fails + 1\nend" % (PB + 0xc, n))
    elif k == "req":
        vals = [x for x in c if x.startswith("value=")]
        a2 = [x for x in c if x.startswith("arg2=")]
        a3 = [x for x in c if x.startswith("arg3=")]
        checkval = any(x == "checkval=1" for x in c)
        c = tuple(x for x in c if "=" not in x)
        if vals:
            w("set {unsigned int}0x%x = 0x%x" % (PB + 0x4c, int(vals[0][6:], 0)))
        if a2:
            w("set {unsigned int}0x%x = 0x%x" % (PB + 0x7c, int(a2[0][5:], 0)))
        if a3:
            w("set {unsigned int}0x%x = 0x%x" % (PB + 0x80, int(a3[0][5:], 0)))
        kind, addr, want = int(c[1], 0), int(c[2], 0), int(c[3], 0)
        w("set {unsigned int}0x%x = %d\nset {unsigned int}0x%x = 0x%x\nset $seq = $seq + 1\nset {unsigned int}0x%x = $seq" % (PB + 0x44, kind, PB + 0x48, addr, PB + 0x40))
        watch_go(PB + 0x50)
        w('printf "req kind %d addr 0x%08x -> status %%d value 0x%%08x extra 0x%%08x (ack_seq %%d of %%d)", {unsigned int}0x%x, {unsigned int}0x%x, {unsigned int}0x%x, {unsigned int}0x%x, $seq' % (kind, addr, PB + 0x54, PB + 0x58, PB + 0x78, PB + 0x50))
        cond = "{unsigned int}0x%x != %d || {unsigned int}0x%x != $seq" % (PB + 0x54, want, PB + 0x50)
        # expected values are checked only where QEMU does not supply its own (card aux numbers, memory)
        if len(c) > 5:
            cond += " || {unsigned int}0x%x != 0x%x" % (PB + 0x78, int(c[5], 0))
        if len(c) > 4 and c[4] != "-" and (kind == 1 or addr >= 0x80000000 or checkval):
            cond += " || {unsigned int}0x%x != 0x%x" % (PB + 0x58, int(c[4], 0))
        w("if %s\n printf \"  [UNEXPECTED]\\n\"\n set $fails = $fails + 1\nelse\n printf \"  [ok]\\n\"\nend" % cond)
    elif k == "expectmem":
        a, v = int(c[1], 0), int(c[2], 0)
        if a < RAM_TOP:
            w('printf "mem 0x%08x = 0x%%08x (expect 0x%x)\\n", {unsigned int}0x%08x' % (a, v, a))
            w("if {unsigned int}0x%08x != 0x%x\n printf \"  FAIL: memory word\\n\"\n set $fails = $fails + 1\nend" % (a, v))
        else:
            w('printf "config-space word 0x%08x = 0x%%08x (expect 0x%x); uncached stores so far %%d\\n", $hm_%08x, $st_count' % (a, v, a))
            w("if $hm_%08x != 0x%x\n printf \"  FAIL: config-space word\\n\"\n set $fails = $fails + 1\nend" % (a, v))
    elif k == "expectaux":
        n, v = int(c[1], 0), int(c[2], 0)
        w('printf "aux 0x%08x = 0x%%08x (expect 0x%x); card aux writes so far %%d\\n", $aux_%08x, $sr_count' % (n, v, n))
        w("if $aux_%08x != 0x%x\n printf \"  FAIL: aux register\\n\"\n set $fails = $fails + 1\nend" % (n, v))
    elif k == "page":
        pass   # Ghidra only: QEMU's RAM already covers the address
    elif k == "expectblk":
        off, v = int(c[1], 0), int(c[2], 0)
        w('printf "block+0x%02x = 0x%%08x (expect 0x%x)\\n", {unsigned int}0x%x' % (off, v, PB + off))
        w("if {unsigned int}0x%x != 0x%x\n printf \"  FAIL: block word\\n\"\n set $fails = $fails + 1\nend" % (PB + off, v))
    elif k == "stores":
        w('printf "uncached stores so far: %%d (expect %d)\\n", $st_count' % int(c[1], 0))
        w("if $st_count != %d\n printf \"  FAIL: number of uncached stores\\n\"\n set $fails = $fails + 1\nend" % int(c[1], 0))
    elif k == "writes":
        w('printf "uncached stores in the whole run: %d\\n", $st_count')
        w('printf "words around the block and word 1: dccm[0]=0x%x dccm[8]=0x%x dccm[0x5fc]=0x%x dccm[0x678]=0x%x dccm[0x7fc]=0x%x\\n", {unsigned int}0x80000000, {unsigned int}0x80000008, {unsigned int}0x800005fc, {unsigned int}0x80000678, {unsigned int}0x800007fc')
w("if $fails == 0\n printf \"SIMCHECK PASS\\n\"\nelse\n printf \"SIMCHECK FAIL (%d)\\n\", $fails\nend\ndetach\nquit")
print("\n".join(o))
