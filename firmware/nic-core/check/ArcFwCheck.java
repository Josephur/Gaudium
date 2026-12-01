// ArcFwCheck: pre-flight of the Gaudium NIC-core firmware in Ghidra's p-code emulator.
// Layout-independent: it steps the image and watches memory (the control block), never fixed code addresses.
// Arguments: <output dir> <scenario file>
// Scenario file, one command per line (# comments):
//   aux <number> <value>            preset an auxiliary register
//   mem <address> <value>           preset a 32-bit memory word (a page is created around it if needed)
//   boot                            run from the reset vector until the control block is valid
//   loops <n>                       run n more loop passes (heartbeat)
//   req <kind> <a0> <status> [value] [extra]   send one mailbox request; expected status, optional expected results
//   reqw <kind> <a0> <a1> <a2> <a3> <status> [value|-] [extra]   the same with every argument
//   expectmem <address> <value>     check a memory word
//   expectblk <offset> <value>      check a control block word
//   expectaux <number> <value>      check an auxiliary register
//   stores <n>                      (QEMU check only) number of uncached stores so far
//   writes                          list every address written since the start
//@category Gaudium
import java.io.*;
import java.nio.file.*;
import java.util.*;
import ghidra.app.emulator.EmulatorHelper;
import ghidra.app.script.GhidraScript;
import ghidra.program.model.address.*;
import ghidra.program.model.listing.*;
import ghidra.program.model.mem.*;

public class ArcFwCheck extends GhidraScript {
    static final long DCCM = 0x80000000L, PB = 0x80000600L;
    PrintWriter log;
    EmulatorHelper emu;
    AddressSpace ram, aux;
    int fails = 0, byHand = 0;
    long seq = 0, steps = 0;

    Address A(long a) { return ram.getAddress(a & 0xffffffffL); }
    void say(String s) { log.println(s); log.flush(); println(s); }
    void fail(String s) { fails++; say("  FAIL: " + s); }
    long rd(long a) throws Exception { byte[] b = emu.readMemory(A(a), 4); return (b[0] & 0xffL) | ((b[1] & 0xffL) << 8) | ((b[2] & 0xffL) << 16) | ((b[3] & 0xffL) << 24); }
    void wr(AddressSpace sp, long a, long v) { emu.writeMemory(sp.getAddress(a & 0xffffffffL), new byte[] {(byte) v, (byte) (v >> 8), (byte) (v >> 16), (byte) (v >> 24)}); }
    long pc() { return emu.getExecutionAddress().getOffset(); }
    long num(String s) { return Long.decode(s); }

    void ensurePage(long a) throws Exception {
        Memory mem = currentProgram.getMemory();
        long base = a & 0xfffff000L;
        if (mem.getBlock(A(base)) == null) mem.createInitializedBlock("emu_" + Long.toHexString(base), A(base), 0x1000, (byte) 0, monitor, false).setWrite(true);
    }

    // one instruction; the 64-bit pair store / load forms the language module lacks are done by hand
    boolean step() throws Exception {
        steps++;
        if (emu.step(monitor)) return true;
        long at = pc(); byte[] b = emu.readMemory(A(at), 4);
        int w0 = (b[0] & 0xff) | ((b[1] & 0xff) << 8), w1 = (b[2] & 0xff) | ((b[3] & 0xff) << 8);
        if (w0 == 0x1cf8 && w1 == 0xb38e) {            // std.aw r14r15,[sp,-8]
            long sp = emu.readRegister("sp").longValue() - 8;
            wr(ram, sp, emu.readRegister("r14").longValue()); wr(ram, sp + 4, emu.readRegister("r15").longValue());
            emu.writeRegister("sp", sp); emu.writeRegister(emu.getPCRegister(), at + 4); byHand++; return true;
        }
        say("  EMU-STOP at 0x" + Long.toHexString(at) + String.format(" (words %04x %04x): ", w0, w1) + emu.getLastError());
        return false;
    }
    interface Cond { boolean ok() throws Exception; }
    boolean runUntil(Cond c, int maxSteps) throws Exception {
        for (int i = 0; i < maxSteps; ++i) {
            if (c.ok()) return true;
            if (rd(PB + 0x08) == 0xFA17L) { say("  the image took its fault handler: ecr 0x" + Long.toHexString(rd(PB + 0x28)) + " eret 0x" + Long.toHexString(rd(PB + 0x2c))); return false; }
            if (!step()) return false;
        }
        return c.ok();
    }
    String blk() throws Exception {
        return String.format("block: magic 0x%08x version %d state 0x%x heartbeat %d word1 %d timer %d canary_seen 0x%x arc_num %d answered %d | hs: state %d addr 0x%08x value 0x%08x cfg 0x%08x size 0x%x",
            rd(PB), rd(PB + 4), rd(PB + 8), rd(PB + 0xc), rd(DCCM + 4), rd(PB + 0x10), rd(PB + 0x18), rd(PB + 0x1c), rd(PB + 0x3c), rd(PB + 0x74), rd(PB + 0x64), rd(PB + 0x70), rd(PB + 0x68), rd(PB + 0x6c));
    }

    @Override
    public void run() throws Exception {
        String[] args = getScriptArgs();
        Path outDir = Paths.get(args[0]); Files.createDirectories(outDir);
        log = new PrintWriter(new FileWriter(outDir.resolve("fwcheck.log").toFile()));
        ram = currentProgram.getAddressFactory().getDefaultAddressSpace();
        aux = currentProgram.getAddressFactory().getAddressSpace("AUX_REGS_BASE");
        Memory mem = currentProgram.getMemory();
        say("program " + currentProgram.getName() + ", language " + currentProgram.getLanguageID());
        try { MemoryBlock st = mem.getBlock(A(0x80000800L)); if (st != null && !st.isInitialized()) mem.convertToInitialized(st, (byte) 0); } catch (Exception e) { say("note: " + e); }
        for (long[] r : new long[][] {{0x80000000L, 0x800}, {0x80001000L, 0x7000}}) if (mem.getBlock(A(r[0])) == null) mem.createInitializedBlock("emu_" + Long.toHexString(r[0]), A(r[0]), r[1], (byte) 0, monitor, false).setWrite(true);
        List<String> lines = Files.readAllLines(Paths.get(args[1]));
        // pages for every address the scenario names, before the emulator is created
        for (String line : lines) { String[] f = line.trim().split("\\s+"); if (f[0].equals("mem") || f[0].equals("expectmem")) ensurePage(num(f[1]));
            if (f[0].equals("page")) { for (long a = num(f[1]); a < num(f[1]) + num(f[2]); a += 0x1000) ensurePage(a); } }
        emu = new EmulatorHelper(currentProgram);
        emu.enableMemoryWriteTracking(true);
        long reset = rd(0x40000000L);
        say(String.format("reset vector 0x%08x", reset));
        emu.writeRegister(emu.getPCRegister(), reset);
        for (String line : lines) {
            String t = line.trim(); if (t.isEmpty() || t.startsWith("#")) { if (t.startsWith("##")) say("== " + t.substring(2).trim()); continue; }
            String[] f = t.split("\\s+");
            switch (f[0]) {
            case "aux": wr(aux, (num(f[1]) << 2), num(f[2])); break;
            case "mem": wr(ram, num(f[1]), num(f[2])); break;
            case "boot": {
                boolean ok = runUntil(() -> rd(PB) == 0x43494E47L && rd(PB + 8) == 2, 200000);
                say("boot: " + (ok ? "reached the main loop" : "DID NOT reach the main loop") + " after " + steps + " instructions; " + blk());
                if (!ok) fail("boot");
                if (rd(DCCM) != 0) fail("canary word written: 0x" + Long.toHexString(rd(DCCM)));
                break; }
            case "loops": {
                long target = rd(PB + 0xc) + num(f[1]);
                boolean ok = runUntil(() -> rd(PB + 0xc) >= target, 400000);
                say("loops " + f[1] + ": " + (ok ? "ok" : "STOPPED") + "; " + blk());
                if (!ok) fail("loops");
                break; }
            case "stores": break;   // QEMU-only check (number of uncached stores); the write list below covers it here
            case "page": break;
            case "expectaux": { byte[] b = emu.readMemory(aux.getAddress((num(f[1]) << 2) & 0xffffffffL), 4); long v = (b[0] & 0xffL) | ((b[1] & 0xffL) << 8) | ((b[2] & 0xffL) << 16) | ((b[3] & 0xffL) << 24);
                say(String.format("aux 0x%08x = 0x%08x (expect %s)", num(f[1]), v, f[2])); if (v != num(f[2])) fail("aux register"); break; }
            case "reqw":
            case "reqv":
            case "req": {
                if (f[0].equals("reqw")) {   // reqw <kind> <addr> <pad> <arg2> <arg3> <status> [value] [extra]
                    wr(ram, PB + 0x4c, num(f[3])); wr(ram, PB + 0x7c, num(f[4])); wr(ram, PB + 0x80, num(f[5]));
                    String[] g = new String[f.length - 3]; g[0] = "req"; g[1] = f[1]; g[2] = f[2]; System.arraycopy(f, 6, g, 3, f.length - 6); f = g; }
                if (f[0].equals("reqv")) { wr(ram, PB + 0x4c, num(f[3])); String[] g = new String[f.length - 1]; g[0] = "req"; g[1] = f[1]; g[2] = f[2]; System.arraycopy(f, 4, g, 3, f.length - 4); f = g; }
                long kind = num(f[1]), addr = num(f[2]), want = num(f[3]);
                wr(ram, PB + 0x44, kind); wr(ram, PB + 0x48, addr); seq++; wr(ram, PB + 0x40, seq);
                final long s = seq;
                boolean ok = runUntil(() -> rd(PB + 0x50) == s, 3000000);
                long st = rd(PB + 0x54), val = rd(PB + 0x58), ex = rd(PB + 0x78);
                String verdict = !ok ? "NO ANSWER" : st != want ? "UNEXPECTED STATUS (want " + want + ")" : (f.length > 4 && !f[4].equals("-") && val != num(f[4])) ? "UNEXPECTED VALUE (want " + f[4] + ")"
                    : (f.length > 5 && ex != num(f[5])) ? "UNEXPECTED EXTRA (want " + f[5] + ")" : "ok";
                say(String.format("req kind %d addr 0x%08x -> status %d value 0x%08x extra 0x%08x  [%s]", kind, addr, st, val, ex, verdict));
                if (!verdict.equals("ok")) fail("request");
                break; }
            case "tracereq": {
                long kind = num(f[1]), addr = num(f[2]);
                wr(ram, PB + 0x44, kind); wr(ram, PB + 0x48, addr); seq++; wr(ram, PB + 0x40, seq);
                int max = f.length > 3 ? (int) num(f[3]) : 200;
                for (int i = 0; i < max && rd(PB + 0x50) != seq; ++i) {
                    Instruction ins = getInstructionAt(A(pc()));
                    say(String.format("  T %08x %-30s r0=%x r1=%x r2=%x r3=%x r6=%x r12=%x r13=%x r14=%x r15=%x Z%s N%s C%s V%s", pc(), String.valueOf(ins),
                        emu.readRegister("r0").longValue(), emu.readRegister("r1").longValue(), emu.readRegister("r2").longValue(), emu.readRegister("r3").longValue(), emu.readRegister("r6").longValue(),
                        emu.readRegister("r12").longValue(), emu.readRegister("r13").longValue(), emu.readRegister("r14").longValue(), emu.readRegister("r15").longValue(),
                        emu.readRegister("Z"), emu.readRegister("N"), emu.readRegister("C"), emu.readRegister("V")));
                    if (!step()) break;
                }
                say(String.format("  traced req kind %d addr 0x%x -> status %d value 0x%x extra 0x%x", kind, addr, rd(PB + 0x54), rd(PB + 0x58), rd(PB + 0x78)));
                break; }
            case "expectmem": { long v = rd(num(f[1])); say(String.format("mem 0x%08x = 0x%08x (expect %s)", num(f[1]), v, f[2])); if (v != num(f[2])) fail("memory word"); break; }
            case "expectblk": { long v = rd(PB + num(f[1])); say(String.format("block+0x%02x = 0x%08x (expect %s)", num(f[1]), v, f[2])); if (v != num(f[2])) fail("block word"); break; }
            case "writes": {
                AddressSetView ws = emu.getTrackedMemoryWriteSet();
                for (AddressRange r : ws.getAddressRanges()) {
                    String sp = r.getAddressSpace().getName(); if (sp.equals("unique") || sp.equals("register")) continue;
                    say("  wrote " + sp + " " + r.getMinAddress() + " .. " + r.getMaxAddress() + " (" + r.getLength() + " bytes)");
                }
                break; }
            default: say("unknown scenario line: " + t); fails++;
            }
        }
        say("instructions executed " + steps + ", pair stores done by hand " + byHand);
        say(fails == 0 ? "FWCHECK PASS" : "FWCHECK FAIL (" + fails + ")");
        emu.dispose(); log.close();
    }
}
