"""Host-only tests. No queue helper or model is needed."""
import fcntl
import hashlib
import json
import os
from pathlib import Path
import random
import re
import shutil
import struct
import subprocess
import sys
import tempfile
import time
import unittest
from unittest.mock import patch

TOOLS = Path(__file__).resolve().parents[1]
# Git tells a hook, and what it starts, which repository to use. The tests make repositories of their own.
for name in subprocess.check_output(["git", "rev-parse", "--local-env-vars"], text=True).split():
    os.environ.pop(name, None)
sys.path.insert(0, str(TOOLS))
from rapid_lib import adapter, captures, facts, formats, kernels, live, orders, placement, plans, promote, results, scope, sequences


def run(*args, success=True):
    cmd = subprocess.run([sys.executable, TOOLS/"rapid", *map(str,args)], text=True,
                         capture_output=True)
    if (cmd.returncode == 0) != success:
        raise AssertionError(cmd.stdout + cmd.stderr)
    return cmd.stdout if success else cmd.stderr


def elf(bits=32, symbol=b".text", code=b"Z"*64):
    n, width = (52,40) if bits == 32 else (64,64)
    names = b"\0"+symbol+b"\0"
    table = (112 + len(code) + 15) & ~15
    data = bytearray(table+width*3)
    data[:7] = b"\x7fELF" + bytes([1 if bits == 32 else 2, 1, 1])
    struct.pack_into("<I" if bits==32 else "<Q",data,32 if bits==32 else 40,table)
    struct.pack_into("<HHH",data,n-6,width,3,1)
    for index, (start, content) in enumerate([(80,names),(112,code)],1):
        data[start:start+len(content)] = content
        offset = table+index*width
        struct.pack_into("<II",data,offset,index-1,3 if index==1 else 1)
        struct.pack_into("<II" if bits==32 else "<QQ",data,offset+(16 if bits==32 else 24),start,len(content))
    return bytes(data)


def assembled(code, source=None):
    """An object with the sections that tpc-clang -cc1as writes. It holds a source only when the .s file embeds one."""
    parts = [(b"", 0, b""), (b".strtab", 3, b""), (b".text", 1, code), (b".tpc_compiler", 1, b"tpc-clang -cc1as"),
             (b".KernelInfo", 1, b"KERNELINFOBEGIN KERNELINFOEND"), (b".tpc_metadata", 1, bytes(262))]
    if source is not None:
        parts.append((b".source", 1, source))
    parts.append((b".symtab", 2, bytes(32)))
    names = b"".join(name + b"\0" for name, _, _ in parts)
    parts[1] = (b".strtab", 3, names)
    body, table = bytearray(52), b""
    for name, kind, content in parts:
        body += bytes(-len(body) % 16)
        table += struct.pack("<10I", names.index(name + b"\0"), kind, 0, 0, len(body) if kind else 0, len(content), 0, 0, 1, 0)
        body += content
    body += bytes(-len(body) % 16)
    body[:52] = struct.pack("<16sHHIIIIIHHHHHH", b"\x7fELF\x01\x01\x01", 1, 0, 1, 0, 0, len(body), 0, 52, 0, 0, 40, len(parts), 1)
    return bytes(body) + table


def log(status="ok", times="90000,90001", end="100010,100020"):
    a = "a"*96
    b = "b"*96
    return f"""RAPID\tinput\t2048\t{a}\t2\t1\t8192
RAPID\tmemory\t100\t80\t5\t15\t60\t1\t10\t4\t81
RAPID\tloaded\t123\t60\t10000
RAPID\tround\t1\tPrefill\t0\t256\t1
RAPID\tarm\t1\tcontrol\tok\t200\t3\t9\t0\t0\t100000,100030\t{a}
RAPID\tarm\t1\ttrial\t{status}\t210\t3\t9\t2\t0\t{times}\t{b}
RAPID\tarm\t1\tcontrol\tok\t225\t3\t9\t0\t0\t{end}\t{a}
RAPID\tcomplete\t1
RAPID\tclosed
"""


class RapidTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.temp = Path(tmp.name)

    def compile(self, items, phase="prefill", rows=256):
        return plans.compile_batch(items,phase,rows,0,self.temp,8192)

    def test_native_screens_and_unsupported_options(self):
        for model in plans.DIRECT:
            with self.subTest(model=model):
                options = ["--model",model]
                out = run("plan","both",*options,"--count",64)
                self.assertIn("64 prefill",out)
                self.assertIn("64 decode",out)
                items = json.loads(run("init","prefill",*options))
                self.assertEqual(len(items),20)
                self.assertEqual([x["id"] for x in items[:3]],["vector-first","late","alternate"])
                step = json.loads(run("init","decode",*options,"--count",2))
                self.assertEqual([x["id"] for x in step],["critical-alternate","late"])
                self.assertTrue(all(set(x)=={"id","priority"} for x in items))
        bad = self.temp/"bad.json"
        bad.write_text('[{"id":"t","time":true}]')
        for args in (["--cards",2],["--kv","fp8"],["--reserve-mib",32],
                     ["--prefix",32],["--context",2097152],["--context",5000],["--variants",bad]):
            run("plan","prefill","--model","qwen4",*args,success=False)
        run("plan","decode","--model","qwen3","--rows",2,success=False)
        run("plan","prefill","--model","gemma4","--context",1024,success=False)

        # Every single-card DIRECT model accepts `kernel` and `kernels` replacements in timed and replay plans (#1316).
        code_a = b"\x00" * 64
        obj_a = self.temp / "k_a.o"
        obj_a.write_bytes(elf(code=code_a))
        pin_a = hashlib.sha384(code_a).hexdigest()
        src_a = self.temp / "k_a.c"
        src_a.write_text("void main() {}\n")
        sha_a = hashlib.sha256(src_a.read_bytes()).hexdigest()
        code_b = b"\x00" * 96
        obj_b = self.temp / "k_b.o"
        obj_b.write_bytes(elf(code=code_b))
        pin_b = hashlib.sha384(code_b).hexdigest()
        src_b = self.temp / "k_b.c"
        src_b.write_text("void main() { /* b */ }\n")
        sha_b = hashlib.sha256(src_b.read_bytes()).hexdigest()
        rev40 = "a" * 40
        k_variants = self.temp / "direct_kernels.json"
        k_variants.write_text(json.dumps([
            {
                "id": "single-k",
                "kernel": {
                    "target": "rmsnorm_bf16_gaudi2.o",
                    "object": obj_a.name,
                    "pin": pin_a,
                    "source": src_a.name,
                    "source_sha256": sha_a,
                    "build": f"{rev40} kernels/tpc/rmsnorm_bf16_gaudi2.c tpc-clang -march=gaudi2 -c rmsnorm_bf16_gaudi2.c",
                },
            },
            {
                "id": "multi-k",
                "priority": {"matrix": 64},
                "kernels": [
                    {
                        "target": "rmsnorm_bf16_gaudi2.o",
                        "object": obj_a.name,
                        "pin": pin_a,
                        "source": src_a.name,
                        "source_sha256": sha_a,
                        "build": f"{rev40} kernels/tpc/rmsnorm_bf16_gaudi2.c tpc-clang -march=gaudi2 -c rmsnorm_bf16_gaudi2.c",
                    },
                    {
                        "target": "swiglu_bf16_gaudi2.o",
                        "object": obj_b.name,
                        "pin": pin_b,
                        "source": src_b.name,
                        "source_sha256": sha_b,
                        "build": f"{rev40} kernels/tpc/swiglu_bf16_gaudi2.c tpc-clang -march=gaudi2 -c swiglu_bf16_gaudi2.c",
                    },
                ],
            },
        ]))
        for model in ("gemma4", "inkling2", "muse", "qwen3.8", "qwen4"):
            bundle = self.temp / f"bundle_{model}"
            out = run("plan", "prefill", "--model", model, "--variants", k_variants, "--out", bundle)
            self.assertIn("single-k, multi-k", out)
            self.assertTrue((bundle / "round-001" / f"{pin_a}.o").is_file())
            self.assertTrue((bundle / "round-001" / f"{pin_b}.o").is_file())
            rep_out = run("plan", "decode", "--model", model, "--replay", "8192", "--variants", k_variants)
            self.assertIn("single-k, multi-k", rep_out)

    def test_plans_cover_requested_count_even_at_extremes(self):
        for phase, rows in [("decode",1),("decode",16),("prefill",32),("prefill",96),("prefill",1024),("prefill",3072),("prefill",8192)]:
            for n in (1,6,20,64):
                records,_ = self.compile(plans.defaults(phase,rows,n),phase,rows)
                self.assertEqual(len(records),n)
        self.assertEqual(len(json.loads(run("init","prefill","--count",6))),6)
        self.assertIn("20 decode candidates", run("plan","both"))
        help_next=run("next","--help")
        self.assertIn("--variants",help_next)
        self.assertIn("--replay",help_next)
        self.assertNotIn("--prefill",help_next)
        top_help = " ".join(run("--help").split())
        self.assertNotIn("waiting for the current one to finish", top_help)
        self.assertIn("returns immediately", top_help)
        # init --replay matches plan/run default count: 6 on quick-mode models, 2 otherwise.
        self.assertEqual(len(json.loads(run("init","prefill","--model","nano","--replay"))),6)
        self.assertEqual(len(json.loads(run("init","prefill","--model","gemma4","--replay"))),2)
        # Mixed quick + full replay summary keeps whole-context and window verdicts distinct.
        mixed = dict(rounds=[
            dict(index=1,phase="replay-prefill",replay=dict(window=2,blocks=10),candidate_blocks=6,
                 ranking=[dict(id="late",status="ok")]),
            dict(index=2,phase="replay-prefill",replay=dict(window=0,blocks=10),candidate_blocks=10,
                 ranking=[dict(id="vector-first",status="ok")]),
        ])
        summary = results.replay_summary(mixed)
        self.assertIn("Exact against the control: prefill round 2: vector-first.", summary)
        self.assertIn("Exact against the control in the windows: prefill round 1: late.", summary)
        # Session stopped before any round finished names what happened and what to do next.
        stopped = "\n".join([
            "RAPID\tinput\t8192\t" + "a"*96 + "\t3\t1\t8192",
            "RAPID\tgroup\t1\t3",
            "RAPID\tbudget\t0\t100\t80\t5\t15\t60\t1\t10\t4\t81",
            "RAPID\tstage\t0\t500\t0000:00:00.0\t0\t3\t60\t81",
            "RAPID\tloaded\t123\t60\t1000",
            "RAPID\tclosing\tstop",
            "RAPID\tclosed",
        ])
        with self.assertRaisesRegex(ValueError, "stopped before any round finished"):
            results.parse(stopped)
        self.assertNotIn("--decode",help_next)
        for args in (["--count",65],["--count",0],["--prefix",1],["--rows",16],
                     ["--prefix",8192],["--samples",1],["--wait",121],["--reserve-mib",-2]):
            self.assertIn("stopped",run("plan","prefill",*args,success=False))

    def test_bad_manifest_is_not_silently_downgraded(self):
        for edit in (dict(typo=True),dict(tile=100),dict(chain="yes"),dict(priority={"matrix":True}),
                     dict(priority={"unknown":1}),dict(priority={"bytes":5000}),dict(kernels=[]),
                     dict(kernel={"target":"../../oops.o"}),dict()):
            with self.assertRaises(ValueError):
                self.compile([dict(id="trial",**edit)])
        for items in ([{"id":"a","time":True},{"id":"b","time":True}],
                      [{"id":"a","time":True},{"id":"a","chain":True}]):
            with self.assertRaises(ValueError): self.compile(items)
        with self.assertRaises(ValueError): self.compile([dict(id="a",chain=True)],"decode",1)
        with self.assertRaises(ValueError): json.loads('{"id":1,"id":2}',object_pairs_hook=plans.unique)

    def test_pipeline_bounds_and_working_prompt(self):
        p = self.temp/"split.json"
        def trial(**kw):
            p.write_text(json.dumps([dict(id="stream",**kw)]))
        args=["plan","prefill","--variants",p,"--cards",4]
        trial(pipeline=2)
        out=self.temp/"out"
        run(*args,"--rows",4096,"--out",out)
        line=(out/"round-001/plan").read_text().strip().split("\t")
        self.assertEqual(line[3:5],["4096","1024"])
        self.assertEqual(line[12],"2")
        for width in (1024,2048,1536,9216):
            self.assertIn("Rapid stopped",run(*args,"--rows",width,success=False))
        for params in (dict(pipeline=5),dict(pipeline=0),dict(pipeline=4),dict(tile=2048),dict(tile=1024)):
            trial(**params)
            self.assertIn("Rapid stopped",run(*args,"--rows",4096,success=False))
        trial(tile=512,pipeline=1)
        self.assertIn("1 prefill candidates",run(*args,"--rows",1024))
        self.assertIn("prefill options",run("plan","decode","--variants",p,success=False))
        self.assertIn("--prompt {a,b,ab,stream}",run("run","--help"))
        self.assertEqual(results.parse(log(status="unused-kernel",times="-"))["rounds"][0]["verdict"],"FAILED")

    # The runner is compiled from the engine commit, so the commit must carry the runner this client speaks to.
    def test_an_engine_is_refused_unless_it_carries_the_runner_of_this_tool(self):
        tree=self.temp/"engine"; tree.mkdir()
        def commit(files):
            for name,text in files.items():
                (tree/name).parent.mkdir(parents=True,exist_ok=True); (tree/name).write_bytes(text)
            adapter.git(tree,"add","-A")
            adapter.git(tree,"-c","user.name=t","-c","user.email=t@localhost","-c","commit.gpgsign=false","commit","-qm","t")
            return adapter.revision(tree,"HEAD")
        adapter.git(tree,"init","-q")
        runner={adapter.RUNNER/path.name: path.read_bytes() for path in adapter.RUST.glob("*.rs")}
        self.assertIn(adapter.RUNNER/"mod.rs",runner)
        with self.assertRaisesRegex(ValueError,"has no gaudium/Cargo.toml"): adapter.compatible(tree,commit({"README":b"\n"}))
        old=commit({adapter.MANIFEST:b"[features]\nrapid-family = []\n",**runner})
        for check in (adapter.compatible,lambda tree,rev: adapter.export(tree,rev,self.temp)):
            with self.assertRaisesRegex(ValueError,"older than this tool: its engine has no feature rapid-stage"): check(tree,old)
        with self.subTest(cache="warm"):
            # Seed a valid cache entry for the old engine without building it.
            digest = adapter.cache_key(old, target="rapid-stage", mode="cargo")
            dest = self.temp / "cache"
            entry = dest / digest
            entry.mkdir(parents=True)
            binary = b"cached runner"
            (entry / "rapid-stage").write_bytes(binary)
            (entry / "sha256").write_text(hashlib.sha256(binary).hexdigest())
            with self.assertRaisesRegex(ValueError, "its engine has no feature rapid-stage"):
                adapter.build(tree, old, dest, builder="cargo")
        adapter.compatible(tree,commit({adapter.MANIFEST:b"[features]\nrapid-family = []\nrapid-stage = []\n"}))
        with self.assertRaisesRegex(ValueError,r"is not the one of this tool \(mod\.rs\)"):
            adapter.compatible(tree,commit({adapter.RUNNER/"mod.rs":runner[adapter.RUNNER/"mod.rs"]+b"// changed\n"}))
        (tree/adapter.RUNNER/"mod.rs").write_bytes(runner[adapter.RUNNER/"mod.rs"]); (tree/adapter.RUNNER/"rank.rs").unlink()
        with self.assertRaisesRegex(ValueError,r"is not the one of this tool \(rank\.rs\)"): adapter.compatible(tree,commit({}))

    def test_adapter_supports_native_openrattle_and_cargo_fallback(self):
        tree = self.temp / "engine"
        tree.mkdir()
        adapter.git(tree, "init", "-q")

        def commit(files):
            for name, text in files.items():
                path = tree / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(text)
            adapter.git(tree, "add", "-A")
            adapter.git(tree, "-c", "user.name=t", "-c", "user.email=t@localhost",
                        "-c", "commit.gpgsign=false", "commit", "-qm", "t")
            return adapter.revision(tree, "HEAD")

        stage_files = {adapter.RUNNER / path.name: path.read_bytes() for path in adapter.RUST.glob("*.rs")}
        family_file = {adapter.FAMILY_RUNNER: (adapter.ROOT / adapter.FAMILY_RUNNER).read_bytes()}
        manifest = {adapter.MANIFEST: b"[features]\nrapid-family = []\nrapid-stage = []\n"}
        old_rev = commit({**manifest, **stage_files, **family_file})
        driver_src = (
            "#!/usr/bin/env python3\n"
            "import hashlib, json, os, sys\n"
            "from pathlib import Path\n"
            'PROGRAMS = {"rapid-stage": [], "rapid-family": []}\n'
            "target = sys.argv[1]\n"
            "out = Path(os.environ['CARGO_TARGET_DIR']) / 'openrattle' / target\n"
            "out.parent.mkdir(parents=True, exist_ok=True)\n"
            "blob = f'native:{target}:{os.environ.get(\"GAUDIUM_BUILD_COMMIT\", \"\")}'.encode()\n"
            "out.write_bytes(blob)\n"
            "out.chmod(0o755)\n"
            "out.with_suffix('.json').write_text(json.dumps({\n"
            "    'program': target, 'binary_sha256': hashlib.sha256(blob).hexdigest()}))\n"
            "with open(os.environ['STUB_LOG'], 'a') as log:\n"
            "    log.write(' '.join(sys.argv[1:]) + '\\n')\n"
            "print(out)\n"
        ).encode()
        new_rev = commit({adapter.NATIVE_DRIVER: driver_src})
        sdk = self.temp / "sdk"
        sdk.mkdir()
        (sdk / "sdk.json").write_text('{"source_sha256":"s"}\n')
        rattle_home = self.temp / "rattle"
        rattle_home.mkdir()
        stub_log = self.temp / "native.log"
        info = {"source": "a", "compiler": "b", "stdlib": "c", "processor": "x86-64-v3",
                "std_crates": "std", "sdk_json": "d", "cc": "cc 1", "cc_sha256": "e"}

        # Without RATTLE_HOME or SDK, auto falls back to cargo; explicit native refuses.
        with patch.dict(os.environ, {"RATTLE_HOME": "", adapter.SDK_ENV: ""}):
            self.assertEqual(adapter.resolve_builder(tree, new_rev, builder="auto"), ("cargo", None))
            with self.assertRaisesRegex(ValueError, "RATTLE_HOME and --sdk"):
                adapter.resolve_builder(tree, new_rev, builder="native")
        with patch.dict(os.environ, {"RATTLE_HOME": str(rattle_home), adapter.SDK_ENV: str(sdk)}):
            # Older commit without native target falls back in auto, fails in explicit native.
            self.assertEqual(adapter.resolve_builder(tree, old_rev, builder="auto"), ("cargo", None))
            with self.assertRaisesRegex(ValueError, "does not support native OpenRattle builds"):
                adapter.resolve_builder(tree, old_rev, builder="native")
            # Newer commit uses native in auto and explicit native, cargo in explicit cargo.
            self.assertEqual(adapter.resolve_builder(tree, new_rev, builder="auto"), ("native", sdk.resolve()))
            self.assertEqual(adapter.resolve_builder(tree, new_rev, target="rapid-family", builder="native"),
                             ("native", sdk.resolve()))
            self.assertEqual(adapter.resolve_builder(tree, new_rev, builder="cargo"), ("cargo", None))

        # Cache key distinguishes builder mode, target, revision, toolchain and flags.
        k_stage = adapter.cache_key(new_rev, target="rapid-stage", mode="native", native_info=info)
        k_family = adapter.cache_key(new_rev, target="rapid-family", mode="native", native_info=info)
        k_cargo = adapter.cache_key(new_rev, target="rapid-stage", mode="cargo")
        k_other_cc = adapter.cache_key(new_rev, target="rapid-stage", mode="native",
                                       native_info={**info, "cc_sha256": "other"})
        self.assertEqual(len({k_stage, k_family, k_cargo, k_other_cc}), 4)

        # Native build writes executable + manifest, hits cache on repeat, and rebuilds if manifest is damaged.
        dest = self.temp / "runner-cache"
        with patch.dict(os.environ, {"RATTLE_HOME": str(rattle_home), adapter.SDK_ENV: str(sdk),
                                     "STUB_LOG": str(stub_log)}), \
             patch.object(adapter, "_native_toolchain_info", return_value=info):
            for target in adapter.TARGETS:
                exe = adapter.build(tree, new_rev, dest, target=target, builder="auto")
                self.assertEqual(exe.name, target)
                self.assertTrue(exe.with_suffix(".json").is_file())
                again = adapter.build(tree, new_rev, dest, target=target, builder="native")
                self.assertEqual(again, exe)
            self.assertEqual(len(stub_log.read_text().splitlines()), 2)
            # Damaging the manifest forces a clean rebuild rather than trusting a partial cache entry.
            exe.with_suffix(".json").write_text('{"program":"wrong"}')
            adapter.build(tree, new_rev, dest, target="rapid-family", builder="native")
            self.assertEqual(len(stub_log.read_text().splitlines()), 3)

        # Help exposes --build, --sdk and --target on build and --build on run.
        build_help = run("build", "--help")
        for flag in ("--build", "--sdk", "--target"):
            self.assertIn(flag, build_help)
        self.assertIn("--build", run("run", "--help"))
        doctor_help = run("doctor", "--help")
        for flag in ("--target", "--sdk"):
            self.assertIn(flag, doctor_help)

    def test_doctor_checks_both_runners_by_default_and_names_source(self):
        out = run("doctor", "--engine", "HEAD")
        self.assertIn("(--engine): rapid-stage (builder: ", out)
        self.assertIn("rapid-family (builder: ", out)
        stage_only = run("doctor", "--engine", "HEAD", "--target", "rapid-stage")
        self.assertIn("rapid-stage (builder: ", stage_only)
        self.assertNotIn("rapid-family", stage_only)
        family_only = run("doctor", "--engine", "HEAD", "--target", "rapid-family")
        self.assertIn("rapid-family (builder: ", family_only)
        self.assertNotIn("rapid-stage", family_only)

    def test_a_removed_engine_switch_is_not_offered(self):
        with self.assertRaisesRegex(ValueError,"unknown field 'merge'"):
            self.compile([dict(id="old",merge=True)])
        with self.assertRaisesRegex(ValueError,"unknown field 'merge'"):
            plans.check_baseline({"prefill":{"merge":True}})
        for control in (None,{"chain":True,"time":True}):
            for item in plans.defaults("prefill",4096,20,4,"flash",control):
                self.assertNotIn("merge",item)
        self.assertEqual(plans.control_line({"chain":True},"prefill",1024,0,1).split("\t")[5:8],["1","-","-"])

    def test_typo_equivalent_and_no_op_are_explained_before_queueing(self):
        with self.assertRaisesRegex(ValueError,"variant 2 .*oops.*unknown field 'tima'"):
            self.compile([dict(id="ok",time=True),dict(id="oops",tima=True)])
        for field in ("chain","tile"):
            with self.assertRaisesRegex(ValueError,"prefill options on decode"):
                self.compile([dict(id="extra",time=True,**{field:1 if field=="tile" else False})],"decode",1)
        with self.assertRaisesRegex(ValueError,"duplicates first"):
            self.compile([dict(id="first",priority=dict(matrix=1,depth=-1)),
                          dict(id="twin",priority=dict(matrix=12,depth=-12))])
        with self.assertRaisesRegex(ValueError,"negative position"):
            self.compile([dict(id="noop",priority=dict(position=-10))])
        self.assertIn("auto or an integer",run("plan","both","--reserve-mib","lots",success=False))
        self.assertIn("FLASH on 4 card(s)",run("plan","prefill","--model","Flash"))
        for n in (1,2,3,4,8):
            self.assertIn(("NANO" if n < 4 else "FLASH")+f" on {n} card(s)",
                          run("plan","prefill","--cards",n))

    def test_multiple_lists_keep_per_agent_directories_and_phase(self):
        files=[]
        for name,change in (("one",{"chain":True,"time":True}),("two",{"chain":True}),("three",{"time":True})):
            p = self.temp/name/"variants.json"
            p.parent.mkdir()
            p.write_text(json.dumps([dict(id=name,**change)]))
            files.append(p)
        a,b,c=files
        out=self.temp/"combined"
        run("plan","both","--prefill",a,"--prefill",b,"--decode",c,"--repeat",2,"--out",out)
        records=[p.read_text().splitlines() for p in sorted(out.glob("*/plan"))]
        self.assertEqual([[r.split("\t")[0] for r in group] for group in records],
                         [["one","two"],["two","one"],["three"],["three"]])
        self.assertTrue(all("\tdecode\t1024\t1\t" in r for r in records[2]+records[3]))
        self.assertIn("2 prefill candidates",run("plan","prefill","--variants",a,"--variants",b))
        for bad in (["both","--variants",c],["both","--decode",c],["decode","--prefill",a],
                    ["both","--rows",256],["prefill","--variants",a,"--count",3]):
            self.assertIn("Rapid stopped",run("plan",*bad,success=False))

    def test_captures_pin_exact_workload_and_active_kernels(self):
        ident=dict(engine="d"*40,model="nano",cards=1,context=8192,kv="bf16",phase="prefill",prefix=0,rows=1024)
        graph="V0;M128;M1024,0,1"
        cap=self.temp/"graphs.tsv"
        cap.write_text(f"{orders.sha(graph.encode())}\t7\t{graph}\n")
        with self.assertRaisesRegex(ValueError,"no workload identity"):
            captures.check(captures.unpack(cap)[0],"graphs",ident)
        captures.tag(cap,ident,"graphs")
        orphan=self.temp/"orphan"
        run("order",cap,TOOLS/"rapid_lib/example_order.py","--out",orphan)
        self.assertIn("does not name the engine settings",run("plan","prefill","--variants",orphan/"variants.json",success=False))
        # A later look at the same session adds what an earlier one did not know, and changes nothing.
        batch=dict(resolved="fp8=1\tchain=1\tschedule=default\tprewarm=0")
        captures.tag(cap,ident,"graphs",batch)
        prior=cap.read_bytes()
        for again in (batch,None):
            captures.tag(cap,ident,"graphs",again)
        self.assertEqual(prior,cap.read_bytes())
        with self.assertRaisesRegex(ValueError,"identity changed"):
            captures.tag(cap,ident,"graphs",dict(resolved=batch["resolved"].replace("chain=1","chain=0")))
        out=self.temp/"planner"
        run("order",cap,TOOLS/"rapid_lib/example_order.py","--out",out)
        manifest=out/"variants.json"
        args=["plan","prefill","--variants",manifest]
        self.assertIn("1 prefill candidates",run(*args,"--out",self.temp/"bound"))
        self.assertEqual((self.temp/"bound/round-001/capture").read_text(),batch["resolved"]+"\n")
        for key,value in (("cards",4),("model","flash"),("context",4096),("kv","fp8"),("prefix",32),("rows",256)):
            self.assertIn("capture "+key,run(*args,"--"+key,value,*(["--cards",1] if key=="model" else []),success=False))
        self.assertIn("own program as control, this batch uses a baseline",run(*args,"--baseline",'{"prefill":{"chain":true}}',success=False))
        orders_json=json.loads(manifest.read_text())[0]
        for extra in ({"time":True},{"chain":True},{"tile":512},{"priority":{"depth":1}}):
            manifest.write_text(json.dumps([dict(orders_json,**extra)]))
            self.assertIn("Rapid stopped",run(*args,success=False))
        kernels = self.temp/"kernels.tsv"
        kernels.write_text("x.o\t3\t"+"b"*96+"\n")
        captures.tag(kernels,ident,"kernels")
        self.assertEqual(captures.active(kernels,ident["engine"]),{"x.o":"b"*96})
        with self.assertRaisesRegex(ValueError,"engine"):
            captures.active(kernels,"e"*40)
        with self.assertRaisesRegex(ValueError,"kind"):
            captures.active(cap,ident["engine"])
        kernels.write_text(kernels.read_text().replace("x.o","y.o"))
        with self.assertRaisesRegex(ValueError,"damaged"):
            captures.active(kernels,ident["engine"])

    def test_overlapping_leaders_form_a_shortlist(self):
        def report(ns):
            raw=log(times="89980,90010").replace("256\t1\n","256\t2\n")
            new=log(times=ns).splitlines()[5:7]
            extra="\n".join(new).replace("\ttrial\t","\tsecond\t").replace("b"*96,"c"*96)
            return results.parse(raw.replace("RAPID\tcomplete",extra+"\nRAPID\tcomplete"))["rounds"][0]
        close=report("90000,90030")
        self.assertEqual(close["verdict"],"SHORTLIST")
        self.assertIsNone(close["winner"])
        self.assertEqual(set(close["shortlist"]),{"trial","second"})
        self.assertEqual(report("89000,89010")["winner"],"second")

    def test_partial_screen_keeps_timings_but_does_not_promote(self):
        base=log().replace("256\t1\n","256\t2\n")
        extra=log(status="unused-kernel",times="").splitlines()[5:7]
        base=base.replace("RAPID\tcomplete", "\n".join(extra).replace("\ttrial\t","\tunused\t")+"\nRAPID\tcomplete")
        result=results.parse(base)
        self.assertFalse(result["ok"])
        batch=result["rounds"][0]
        self.assertEqual(batch["verdict"],"PARTIAL")
        self.assertIsNone(batch["winner"])
        self.assertEqual(batch["ranking"][0]["verdict"],"lead")
        self.assertEqual(batch["ranking"][1]["status"],"unused-kernel")

    def test_bundle_reverses_with_identical_inputs(self):
        bundle=self.temp/"suite"
        run("plan","both","--repeat",2,"--out",bundle)
        lines=[p.read_text().splitlines() for p in sorted(bundle.glob("*/plan"))]
        self.assertEqual([len(v) for v in lines],[20]*4)
        self.assertEqual(lines[0],lines[1][::-1])
        self.assertEqual(lines[2],lines[3][::-1])
        self.assertIn("already exists",run("plan","decode","--out",bundle,success=False))
        self.assertEqual(len(list(bundle.glob("*/plan"))),4)

    def test_elf_text_not_file_or_source_identity(self):
        self.assertEqual(plans.machine_text(elf(32)),plans.machine_text(elf(64)))
        for bad in (b"",elf(symbol=b"else"),elf(code=b"Z"*31),elf()[:-1]):
            with self.assertRaises(ValueError):plans.machine_text(bad)
        # #1380: 64 KiB .text refusal reports exact byte size and bytes over limit.
        self.assertEqual(len(plans.machine_text(elf(code=b"Z"*65504))), 65504)
        with self.assertRaisesRegex(ValueError, r"65,536 bytes.*trim at least 32 B"):
            plans.machine_text(elf(code=b"Z"*65536))
        with self.assertRaisesRegex(ValueError, r"66,432 bytes.*896 bytes over"):
            plans.machine_text(elf(code=b"Z"*66432))
        with self.assertRaisesRegex(ValueError, r"empty"):
            plans.machine_text(elf(code=b""))
        src, obj = self.temp/"x.c",self.temp/"x.o"
        src.write_bytes(b"source")
        obj.write_bytes(elf())
        k=dict(target="target.o",source="x.c",object="x.o",pin=hashlib.sha384(b"Z"*64).hexdigest(),
               source_sha256=hashlib.sha256(src.read_bytes()).hexdigest(),
               build="a"*40+" kernels/tpc/x.c tpc-clang -march=gaudi2 -c x.c")
        items=[dict(id="a",kernel=k),dict(id="b",kernels=[k,dict(k,target="other.o")])]
        rec,files=self.compile(items)
        self.assertEqual(len(files),1)
        self.assertIn("other.o,target.o",rec[1])
        with self.assertRaises(ValueError):self.compile([dict(id="a",kernels=[k,k])])
        obj.write_bytes(elf(code=b"X"*64))
        with self.assertRaisesRegex(ValueError,"pin"):self.compile(items)
        obj.write_bytes(elf())
        src.write_bytes(b"stale")
        with self.assertRaisesRegex(ValueError,"changed"):self.compile(items)

    def test_bad_build_record_stops_offline_and_before_preflight(self):
        path = self.temp/"ideas.json"
        kernel = dict(target="gate.o", object="gate.o", source="gate.c", source_sha256="a"*64, pin="b"*96)
        for record in ("cd . && tpc-clang -march=gaudi2 -c gate.c", "make",
                       "a"*40+" ../gate.c tpc-clang -c gate.c", "a"*40+" kernels/tpc/gate.c"):
            path.write_text(json.dumps([dict(id="gate", kernel=dict(kernel, build=record))]))
            for cmd in (["plan","prefill"], ["run","prefill","--prepare-only"]):
                error = run(*cmd,"--variants",path,success=False)
                self.assertIn("full engine commit",error)
                self.assertIn("tools/rapid kernel gate.o SOURCE.c --out DIR",error)

    def test_next_counts_only_new_images_and_orders_in_the_whole_session(self):
        before=self.temp/"live"/"round-001"
        after=self.temp/"next"/"round-001"
        before.mkdir(parents=True)
        after.mkdir(parents=True)
        def image(i):
            return "\t"*9+f"k.o\t{i:096x}\t-\n"
        (before/"plan").write_text("".join(image(i) for i in range(64)))
        (after/"plan").write_text(image(64))
        with self.assertRaisesRegex(ValueError,"64 distinct"):
            plans.check_addition(before.parent,after.parent)
        (after/"plan").write_text(image(63))
        for folder in (before,after):
            with (folder/"a.order").open("wb") as f:
                f.truncate(32<<20)
        plans.check_addition(before.parent,after.parent)
        (after/"b.order").write_bytes(b"x")
        with self.assertRaisesRegex(ValueError,"32 MiB"):
            plans.check_addition(before.parent,after.parent)

    def test_local_planner_must_produce_a_legal_order(self):
        graph="V0;M128;M1024,0,1"
        cap=self.temp/"capture"
        cap.write_text(f"{orders.sha(graph.encode())}\t7\t{graph}\n")
        script=TOOLS/"rapid_lib/example_order.py"
        out=self.temp/"plans"
        run("order",cap,script,"--out",out)
        manifest=out/"variants.json"
        bundle=self.temp/"packed"
        run("plan","prefill","--variants",manifest,"--out",bundle)
        files=list(bundle.glob("*/*.order"))
        self.assertEqual(len(files),1)
        self.assertTrue(files[0].read_text().endswith("\t1,0,2\n"))
        self.assertFalse(list(bundle.rglob("*.py")))
        bad=self.temp/"bad.py"
        bad.write_text("def order(nodes): return [2,1,0]")
        self.assertIn("needs",run("order",cap,bad,"--out",self.temp/"fail",success=False))
        for order in ([0,1,1],[1,0], [1,-1,2], [True,0,2]):
            with self.assertRaises(ValueError):orders.validate(next(iter(orders.graphs(cap).values())),order)

    def test_generated_orders_and_refusal_precedence(self):
        # Run this same corpus against the actual planner with GAUDIUM_DIRECT_PLANNER.
        rng = random.Random(873)
        with orders.validation() as check:
            for n in (0, 1, 2, 3, 7, 32, 67, 129):
                for _ in range(32):
                    nodes = [dict(after=rng.sample(range(i), rng.randrange(min(i, 6)+1)))
                             for i in range(n)]
                    seq = rng.sample(range(n), n)
                    seen = set()
                    for op in seq:
                        missing = next((p for p in nodes[op]["after"] if p not in seen), None)
                        if missing is not None:
                            with self.assertRaisesRegex(ValueError, f"^operation {op} needs {missing} first$"):
                                check(nodes, seq)
                            break
                        seen.add(op)
                    else:
                        check(nodes, seq)
                    check(nodes, list(range(n)))
            # Failure at the end of the permutation beats the unmet wait at its start.
            nodes = [dict(after=[]), dict(after=[]), dict(after=[1, 0])]
            for seq in ([2,0,0], [2,1], [2,1,0,3], [2,1,True], [2,1,-1], [2,1,1<<100], (2,1,0)):
                with self.assertRaisesRegex(ValueError, "every original index"):
                    check(nodes, seq)
            with self.assertRaisesRegex(ValueError, "^operation 2 needs 1 first$"):
                check(nodes, [2,0,1])

    def test_placement_protocol_limits_preserve_rapid_inputs(self):
        nodes = [dict(after=[]) for _ in range(8192)]
        # Independent operations can tie and move freely. Fill the entire edge budget.
        for i in range(256, 512):
            nodes[i]["after"] = list(range(256))
        seq = list(range(256)) + list(range(8191,255,-1))
        with orders.validation() as check:
            check(nodes, seq)
            with self.assertRaisesRegex(ValueError, "operation 256 needs 0 first"):
                check(nodes, list(reversed(range(257))) + list(range(257,8192)))
        # Neither excess may be sent to a program that cannot represent it.
        with patch.dict(os.environ, GAUDIUM_DIRECT_PLANNER=str(self.temp/"missing")), orders.validation() as check:
            nodes[512]["after"] = [0]
            check(nodes, seq)
            nodes[512]["after"] = []
            nodes.append(dict(after=[0]))
            check(nodes, seq + [8192])
            with self.assertRaisesRegex(ValueError, "operation 8192 needs 0 first"):
                check(nodes, [8192] + seq)

    def test_order_file_pins_and_first_failure(self):
        cap = self.temp/"graphs.tsv"
        for graph in ("V0,0", "V0;V0,-1", "V0;V0,0,0", "V0;V0,2"):
            cap.write_text(f"{orders.sha(graph.encode())}\t1\t{graph}\n")
            with self.assertRaisesRegex(ValueError, "bad predecessor"):
                orders.graphs(cap)
        graph = "V0;M10;V0,1,0"
        key = orders.sha(graph.encode())
        cap.write_text(f"{key}\t1\t{graph}\n")
        dest = self.temp/"plans"
        run("order", cap, TOOLS/"rapid_lib/example_order.py", "--out", dest)
        item = json.loads((dest/"variants.json").read_text())[0]
        obj = item["orders"]
        file = dest/obj["file"]
        file.write_text(f"{key}\t2,0,1\nwrong\t0\n")
        with self.assertRaisesRegex(ValueError, "empty, oversized or changed"):
            orders.read(obj, dest)
        obj["pin"] = orders.sha(file.read_bytes())
        with self.assertRaisesRegex(ValueError, r"prefill variant 1 .*operation 2 needs 1 first"):
            plans.compile_batch([item, {}], "prefill", 256, 0, dest, 8192)
        file.write_text(f"{key}\t0,1,2\n")
        obj["pin"] = orders.sha(file.read_bytes())
        with self.assertRaisesRegex(ValueError, "no-op"):
            orders.read(obj, dest)
        (dest/obj["source"]).write_text("changed")
        with self.assertRaisesRegex(ValueError, "planner source changed"):
            orders.read(obj, dest)

    def test_one_planner_session_for_order_and_one_for_both_phases(self):
        graphs = ["V0;M1;V0,0,1", "M20;V0;M40,0,1"]
        cap = self.temp/"graphs.tsv"
        cap.write_text("".join(f"{orders.sha(g.encode())}\t1\t{g}\n" for g in graphs))
        log = self.temp/"requests"
        peer = self.temp/"protocol peer"
        peer.write_text(f"""#!{sys.executable}
import sys
with open({str(log)!r}, "a") as log:
    print("start", file=log)
    for line in sys.stdin:
        print(line.strip(), file=log)
        print("place order 1,0,2 at 1,0,2", flush=True)
""")
        peer.chmod(0o700)
        dest = self.temp/"plans"
        with patch.dict(os.environ, GAUDIUM_DIRECT_PLANNER=str(peer)):
            run("order", cap, TOOLS/"rapid_lib/example_order.py", "--out", dest)
            manifest = dest/"variants.json"
            run("plan", "both", "--prefill", manifest, "--decode", manifest, "--repeat", 2)
            run("plan", "both")
        request = "place 3 0 0 0 0 0 0 0 0 2 0 1 3 1 0 2"
        self.assertEqual(log.read_text().splitlines(), ["start"] + [request]*2 + ["start"] + [request]*4)

    def peer(self, body):
        """A stand-in for the Direct planner. The first request is read, `good` answers it."""
        path = self.temp/"peer"
        path.write_text(f"""#!{sys.executable}
import fcntl, os, signal, sys, time
def descendant(own_session=False):
    # The lock is free again when nobody that inherited it is left, reaped or not.
    held = os.open({str(self.temp/"held")!r}, os.O_CREAT | os.O_RDWR)
    fcntl.flock(held, fcntl.LOCK_EX)
    if os.fork() == 0:
        if own_session:
            os.setsid()
        time.sleep(3 if own_session else 120)
        os._exit(0)
def good():
    print("place order 1,0,2 at 1,0,2", flush=True)
sys.stdin.readline()
{body}
""")
        path.chmod(0o700)
        return patch.dict(os.environ, GAUDIUM_DIRECT_PLANNER=str(path))

    def assert_no_descendant(self):
        with open(self.temp/"held") as held:
            end = time.monotonic() + 5
            while True:
                try:
                    return fcntl.flock(held, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    self.assertLess(time.monotonic(), end, "a descendant of the planner is left")
                    time.sleep(0.01)

    def test_failed_planner_never_publishes_or_retries(self):
        graph = "V0;M128;M1024,0,1"
        cap = self.temp/"graphs.tsv"
        cap.write_text(f"{orders.sha(graph.encode())}\t1\t{graph}\n")
        dest = self.temp/"plans"
        cases = [
            (None, "cannot start Direct planner"),
            ("pass", "incomplete Direct planner reply: b''. It exited with status 0"),
            ("sys.exit(7)", "incomplete Direct planner reply: b''. It exited with status 7"),
            ("os.write(1, b'part'); os.kill(os.getpid(), signal.SIGILL)",
             "incomplete Direct planner reply: b'part'. It exited with status -4"),
            ("print('bad request')", "unexpected Direct planner reply: b'bad request\\n'"),
            ("print('x'*90000)", f"oversized Direct planner reply: b'{'x'*200}'... (83968 bytes)"),
            ("print('place order 1,0,2 at 0,1,2')", "unexpected Direct planner reply"),
            ("print('place order 0,1,2 at 1,0,2')", "unexpected Direct planner reply"),
            ("print('place order 1,0,2 refused: invalid issue at 0, source 1')",
             "The Direct planner disagrees and reports an unmet dependency of operation 1"),
            # In one piece with the reply or after it.
            ("good(); print('extra')",
             re.compile(r"(?:extra Direct planner output: b'extra\\n'|unexpected Direct planner reply: b'place order 1,0,2 at 1,0,2\\nextra(?:\\n)?')")),
            # Split extra output after the reply is still collected whole by finish().
            ("good(); time.sleep(0.02); os.write(1, b'ex'); time.sleep(0.02); os.write(1, b'tra\\n')",
             "extra Direct planner output: b'extra\\n'"),
            ("good(); sys.exit(1)", "Direct planner exited with status 1"),
            # The command's own pipes would stay open if this descendant outlived it.
            ("descendant(); print('bad request')", "unexpected Direct planner reply: b'bad request\\n'"),
        ]
        for action, error in cases:
            with self.subTest(action=action), self.peer(action or ""):
                if action is None:
                    (self.temp/"peer").unlink()
                err = run("order", cap, TOOLS/"rapid_lib/example_order.py", "--out", dest, success=False)
                if isinstance(error, re.Pattern):
                    self.assertRegex(err, error)
                else:
                    self.assertIn(error, err)
                self.assertFalse(dest.exists())

    def test_a_failed_planner_preserves_the_first_unmet_dependency(self):
        nodes = [dict(after=[]), dict(after=[0]), dict(after=[1, 0])]
        first = r"^operation 2 needs 1 first\. "
        with patch.dict(os.environ, GAUDIUM_DIRECT_PLANNER=str(self.temp/"missing")), \
                self.assertRaisesRegex(ValueError, first + "cannot start Direct planner"):
            orders.validate(nodes, [2, 1, 0])
        with self.peer("time.sleep(60)"), patch.object(placement, "TIMEOUT", 0.3), \
                self.assertRaisesRegex(ValueError, first + "Direct planner timed out"):
            orders.validate(nodes, [2, 1, 0])

    def test_a_reply_for_another_graph_never_publishes(self):
        # The same order is right for the first graph and wrong for the second, whose
        # request differs only in its edges.
        graphs = ["V0;M1;V0,0,1", "V0;M1,0;V0,0,1"]
        cap = self.temp/"graphs.tsv"
        cap.write_text("".join(f"{orders.sha(g.encode())}\t1\t{g}\n" for g in graphs))
        script = self.temp/"same.py"
        script.write_text("def order(nodes):\n    return [1, 0, 2]\n")
        dest = self.temp/"plans"
        replay = "good()\nfor line in sys.stdin: good()"
        diagnostic = "operation 1 needs 0 first"
        with self.peer(replay):
            err = run("order", cap, script, "--out", dest, success=False)
            self.assertIn(diagnostic + ". The Direct planner disagrees and reports no unmet dependency", err)
            self.assertFalse(dest.exists())
        # The same through a manifest whose pins are all right, as preparation reads it.
        script.write_text("def order(nodes):\n    return None if nodes[1]['after'] else [1, 0, 2]\n")
        run("order", cap, script, "--out", dest)
        item = json.loads((dest/"variants.json").read_text())[0]
        blob = "".join(f"{orders.sha(g.encode())}\t1,0,2\n" for g in graphs).encode()
        (dest/item["orders"]["file"]).write_bytes(blob)
        item["orders"]["pin"] = orders.sha(blob)
        with self.peer(replay), self.assertRaisesRegex(ValueError, diagnostic):
            plans.compile_batch([item], "prefill", 256, 0, dest, 8192)
        with patch.dict(os.environ), self.assertRaisesRegex(ValueError, diagnostic + "$"):
            os.environ.pop("GAUDIUM_DIRECT_PLANNER", None)
            plans.compile_batch([item], "prefill", 256, 0, dest, 8192)
        # A refusal has to name the first unmet operation of this graph too.
        nodes = [dict(after=[]), dict(after=[0]), dict(after=[0, 1])]
        with self.peer("print('place order 2,1,0 refused: invalid issue at 1, source 1', flush=True)"), \
                self.assertRaisesRegex(ValueError, "^operation 2 needs 0 first. .* operation 1$"):
            orders.validate(nodes, [2, 1, 0])

    def test_no_descendant_of_the_planner_outlives_a_preparation(self):
        nodes = [dict(after=[]), dict(after=[]), dict(after=[0, 1])]
        cases = [
            ("descendant(); good()", 10, "exited with status 0 but another process holds"),
            ("descendant(); sys.exit(7)", 10, "exited with status 7 but another process holds"),
            ("descendant(); good(); sys.exit(7)", 10, "exited with status 7 but another process holds"),
            ("descendant(); print('x'*90000)", 10, "oversized"),
            ("descendant(); good(); print('extra')", 10, "extra"),
            ("descendant(); time.sleep(120)", 0.3, "timed out"),
            # It answers, but neither it nor its descendant ends with its input.
            ("descendant(); good(); time.sleep(120)", 0.3, "timed out"),
            ("descendant(); good(); os.close(0); os.close(1); time.sleep(120)", 0.3, "timed out|holds"),
        ]
        for action, limit, error in cases:
            with self.subTest(action=action), self.peer(action), patch.object(placement, "TIMEOUT", limit):
                start = time.monotonic()
                with self.assertRaisesRegex(ValueError, error):
                    orders.validate(nodes, [1, 0, 2])
                self.assertLess(time.monotonic() - start, 5)
                self.assert_no_descendant()
        # One without a hold on the connection is no failure, and is ended all the same.
        with self.peer("good(); os.dup2(2, 0); os.dup2(2, 1); descendant()"):
            orders.validate(nodes, [1, 0, 2])
        self.assert_no_descendant()
        # One in a session of its own is out of reach. It is refused without waiting for it.
        with self.peer("descendant(True); good()"):
            start = time.monotonic()
            with self.assertRaisesRegex(ValueError, "another process holds"):
                orders.validate(nodes, [1, 0, 2])
            self.assertLess(time.monotonic() - start, 2.5)

    def test_a_planner_that_stops_reading_is_bounded(self):
        # The request is larger than the connection holds, so the write has to give up.
        nodes = [dict(after=[] if i < 7936 else list(range(7000, 7256))) for i in range(8192)]
        path = self.temp/"deaf"
        path.write_text(f"#!{sys.executable}\nimport time\ntime.sleep(120)\n")
        path.chmod(0o700)
        with patch.dict(os.environ, GAUDIUM_DIRECT_PLANNER=str(path)), \
                patch.object(placement, "TIMEOUT", 0.3), self.assertRaisesRegex(ValueError, "timed out"):
            orders.validate(nodes, list(range(8192)))

    def test_only_warm_exact_non_noisy_improvements_can_lead(self):
        def first(*a,**kw):
            return results.parse(log(*a,**kw))["rounds"][0]
        self.assertEqual(first()["winner"],"trial")
        self.assertEqual(first(times="98000,98000")["verdict"],"TIE")
        # Both samples beat every control sample by a wide margin. Their own spread does not matter.
        self.assertEqual(first(times="95000,84000")["verdict"],"SCREEN LEADER")
        # A sample inside the control range leaves the order to chance.
        self.assertEqual(first(times="101000,84000")["verdict"],"TIE")
        self.assertEqual(first(end="90000,90000")["verdict"],"UNSTABLE")
        drift=first(end="70000,70000",times="40000,40000")
        self.assertIsNone(drift["winner"])
        self.assertEqual(drift["unstable"],1)
        self.assertTrue(drift["ranking"][0]["drift"])
        self.assertEqual(drift["ranking"][0]["control_ns"],70000)
        self.assertEqual(first(times="200000,200000")["verdict"],"CONTROL")
        for status in ("wrong-token","wrong-state","wrong-logits","nonfinite","cache-miss","unused-kernel"):
            self.assertEqual(first(status,times="")["verdict"],"FAILED")
            self.assertIsNone(first(status,times="")["winner"])
        same = results.parse(log("duplicate-control",times=""))
        self.assertEqual(same["rounds"][0]["verdict"],"DUPLICATES")
        self.assertFalse(same["ok"])
        self.assertEqual(first()["ranking"][0]["warm_us"],210)

    def test_more_samples_never_make_a_real_lead_harder(self):
        self.assertAlmostEqual(results.chance([1,2],[3,4,5,6]),1/15)
        self.assertAlmostEqual(results.chance([1,2,3],[4,5,6,7,8,9]),1/84)
        self.assertGreater(results.chance([5,5],[5,5]),0.5)  # equal timings never look like a lead
        control = [100000+7*i for i in range(7)]
        steady = [90000+5*i for i in range(7)]
        self.assertEqual(results.compare(control,steady,control)["verdict"],"lead")
        # One slow sample among seven used to add its whole range to the bar.
        self.assertEqual(results.compare(control,steady[:6]+[99000],control)["verdict"],"lead")
        self.assertEqual(results.compare(control,[x+3000 for x in control],control)["verdict"],"tie")
        self.assertEqual(results.compare(control,[x*2 for x in control],control)["verdict"],"slower")
        moved = results.compare(control,steady,[x+9000 for x in control])
        self.assertTrue(moved["drift"])
        self.assertEqual(moved["verdict"],"tie")

    def test_stable_compute_can_flag_what_elapsed_time_hides(self):
        def arm(wall, compute):
            return dict(ns=wall, status="ok", workers=[dict(compute_ns=compute)])
        wall = [1000000,1030000,990000]
        before, after = arm(wall,[900000,900100,900200]), arm(wall,[900050,900150,900250])
        trial = arm([995000,1025000,1001000],[890000,890100,890200])
        row = results.classify(before,trial,after,"prefill")
        self.assertEqual(row["verdict"],"tie")
        self.assertEqual(row["compute_pair"]["verdict"],"lead")
        # The same 1.1% is inside decode noise.
        self.assertEqual(results.classify(before,trial,after,"decode")["compute_pair"]["verdict"],"tie")

    def test_a_refused_candidate_keeps_the_round(self):
        raw = log("refused",times="-").replace("210\t3\t9\t2\t0","0\t0\t0\t0\t0")
        arm = "RAPID\tarm\t1\ttrial"
        told = raw.replace(arm,"RAPID\treason\t1\ttrial\tthe SDK refused the reordered program\n"+arm)
        result = results.parse(told)
        self.assertEqual(result["rounds"][0]["verdict"],"FAILED")  # nothing else was measured
        self.assertEqual(result["rounds"][0]["ranking"][0]["reason"],"the SDK refused the reordered program")
        for bad in (raw.replace("0\t0\t0\t0\t0\t-","0\t1\t0\t0\t0\t-"),
                    told.replace("reason\t1\ttrial","reason\t1\tother"),
                    log().replace(arm,"RAPID\treason\t1\ttrial\twhy\n"+arm)):
            with self.assertRaises(ValueError):results.parse(bad)

    def test_a_stopped_session_still_shows_its_finished_rounds(self):
        whole = log().split("RAPID\tclosed")[0]
        second = "RAPID\tround\t2\tPrefill\t0\t256\t1\nRAPID\tarm\t2\tcontrol\tok\t200\t3\t9\t0\t0\t100000,100030\t"+"a"*96+"\n"
        for tail, why in ((second,None),(second+"RAPID\tclosing\terror\nRAPID\tdrained\n","error"),
                          ("RAPID\tclosing\tstop\nRAPID\tdrained\n","stop")):
            with self.assertRaises(ValueError):results.parse(whole+tail)
            kept = results.parse(whole+tail,partial=True)
            self.assertTrue(kept["partial"])
            self.assertFalse(kept["ok"])
            self.assertEqual(len(kept["rounds"]),1)
            self.assertEqual(kept.get("closing"),why)
            self.assertEqual(kept.get("stopped_in_round"),2 if second in tail else None)
            self.assertEqual(kept.get("drained",False),why is not None)
        path = self.temp/"stopped.log"
        path.write_text(whole+second+"RAPID\tclosing\terror\nRAPID\tdrained\n")
        shown = subprocess.run([sys.executable,TOOLS/"rapid","report",path],text=True,capture_output=True)
        self.assertEqual(shown.returncode,1)
        self.assertIn("PARTIAL SESSION",shown.stdout)
        self.assertIn("during round 2",shown.stdout)
        self.assertIn("clean drain",shown.stdout)
        # A clean close after `closing` is an ordinary session. Nothing may follow `closing` but `closed`.
        clean = whole+"RAPID\tclosing\tidle\nRAPID\tclosed\n"
        self.assertTrue(results.parse(clean)["ok"])
        # A runner that ends well behind a stop or an error must not turn the session into a complete one.
        for why in ("stop","error"):
            ended = whole+f"RAPID\tclosing\t{why}\nRAPID\tdrained\nRAPID\tclosed\n"
            with self.assertRaises(ValueError):results.parse(ended)
            kept = results.parse(ended,partial=True)
            self.assertEqual((kept["partial"],kept["ok"],len(kept["rounds"])),(True,False,1))
        with self.assertRaises(ValueError):results.parse(whole+"RAPID\tclosing\tidle\n"+second,partial=True)
        with self.assertRaises(ValueError):results.parse("RAPID\tclosing\tstop\n",partial=True)

    def test_a_round_submitted_too_late_is_named_and_voids_nothing(self):
        bundle = self.temp/"sent"
        for n in (1,2):
            (bundle/f"round-00{n}").mkdir(parents=True)
            (bundle/f"round-00{n}/plan").write_text("trial\tprefill\t0\t256\t256\t0\t0\t1\t0,0,0,0,0,0\t-\t-\t-\n")
        (bundle/"round-003").write_text("")  # the runner's closing mark, never a batch
        result = results.parse(log(),expected=bundle)
        self.assertIn("older client",results.control_note(result,result["rounds"][0]))
        self.assertEqual(result["not_run"],["round-002"])
        self.assertEqual(result["rounds"][0]["winner"],"trial")
        self.assertFalse(result["ok"])

    def test_a_served_control_replaces_the_engine_default(self):
        served = '{"prefill":{"chain":true}}'
        bundle = self.temp/"served"
        shown = run("plan","both","--count",6,"--baseline",served,"--out",bundle)
        self.assertIn("Control as served: 1024-row tiles, chain, the rest as the engine resolved it (baseline given)",shown)
        control = (bundle/"round-001/baseline").read_text()
        self.assertEqual(control,"control\tprefill\t0\t1024\t1024\t1\t-\t-\t0,0,0,0,0,0\t-\t-\t-\n")
        self.assertFalse((bundle/"round-002/baseline").exists())  # nothing to set for decode
        lines = {l.split("\t")[0]:l.split("\t") for l in (bundle/"round-001/plan").read_text().splitlines()}
        self.assertEqual(lines["time"][5:8],["1","-","1"])    # inherits the chain, adds its own change
        self.assertEqual(lines["plain"][5:8],["0","-","-"])   # what the chained grouping is worth
        self.assertNotIn("chain",lines)                        # would be the control itself
        plain = self.temp/"plain"
        run("plan","prefill","--count",3,"--out",plain)
        self.assertFalse((plain/"round-001/baseline").exists())
        self.assertIn("chain",(plain/"round-001/plan").read_text())
        ctl = {"chain":True}
        with self.assertRaisesRegex(ValueError,"makes no change"):
            plans.compile_batch([{"id":"same","chain":True}],"prefill",256,0,self.temp,8192,1,ctl)
        self.assertEqual(plans.compile_batch([{"id":"off","chain":False}],"prefill",256,0,self.temp,8192,1,ctl)[0][0].split("\t")[5],"0")
        self.assertEqual(plans.control_line({"chain":False},"prefill",256,0,1).split("\t")[5:8],["0","-","-"])
        self.assertIsNone(plans.control_line({"tile":256},"prefill",256,0,1))  # what it does anyway
        self.assertEqual(plans.control_line({"pipeline":2},"prefill",4096,0,4).split("\t")[-1],"2")
        for bad in ('{"decode":{"chain":true}}','{"prefill":{"chain":1}}','{"prefill":{"kernel":{}}}','{"both":{}}'):
            self.assertIn("Rapid stopped",run("plan","prefill","--count",1,"--baseline",bad,success=False))
        self.assertIn("takes its control from the engine",run("plan","prefill","--model","gemma4","--count",1,"--baseline",served,success=False))
        # A capture belongs to the control whose graphs it holds.
        captures.check_control({},None)
        pin = hashlib.sha384(control.encode()).hexdigest()
        captures.check_control({"control":pin},control.strip())
        for had, now in (({},control.strip()),({"control":pin},None),({"control":"f"*96},control.strip())):
            with self.assertRaisesRegex(ValueError,"Capture the graphs again"):captures.check_control(had,now)

    def test_a_plan_line_leaves_to_the_engine_what_nobody_named(self):
        flags = lambda change, phase="prefill", rows=256: self.compile([dict(id="t",**change)],phase,rows)[0][0].split("\t")[5:8]
        self.assertEqual(flags(dict(priority={"depth":1})),["-","-","-"])
        self.assertEqual(flags(dict(chain=False)),["0","-","-"])
        self.assertEqual(flags(dict(chain=True,time=False)),["1","-","0"])
        self.assertEqual(flags(dict(time=True),"decode",1),["-","-","1"])
        ids = [x["id"] for x in plans.defaults("prefill",1024,20,1,"nano")]
        self.assertEqual(ids[:4],["plain","chain","time","listed"])
        self.assertEqual([x["id"] for x in plans.defaults("decode",1,3,1,"nano")][:2],["time","listed"])
        # No baseline and "none" are the same control. Neither writes a file.
        plain = []
        for name, extra in (("bare",[]),("none",["--baseline","none"])):
            shown = run("plan","both",*extra,"--out",self.temp/name)
            self.assertIn("Control: the engine's own program",shown)
            self.assertFalse(list((self.temp/name).glob("*/baseline")))
            plain.append([p.read_text() for p in sorted((self.temp/name).glob("*/plan"))])
        self.assertEqual(*plain)
        # The single-card runners know two values and take no switches.
        run("plan","both","--model","qwen3","--out",self.temp/"family")
        for path in (self.temp/"family").glob("*/plan"):
            self.assertTrue(all(l.split("\t")[5:8]==["0","0","0"] for l in path.read_text().splitlines()))

    def test_the_engine_settings_travel_from_the_log_to_the_report_and_the_capture(self):
        line = "fp8=1\texperts=fp8-v2\tchain=1\tschedule=chain-polish-burst\ttile=1024\tsplit-mixer=hoisted(auto)"
        round_line = "RAPID\tround\t1"
        told = log().replace(round_line,f"RAPID\tsettings\t{line}\n{round_line}")
        result = results.parse(told)
        self.assertTrue(result["ok"])
        self.assertEqual("\t".join(f"{k}={v}" for k,v in result["resolved"].items()),line)
        self.assertEqual(result["rounds"][0]["resolved"],line)
        path = self.temp/"new.log"
        path.write_text(told)
        shown = run("report",path)
        self.assertIn("Engine settings: "+line.replace("\t",", ")+"\n",shown)
        self.assertIn("Control: the engine's own program.",shown)
        flash = "RAPID\tformats\texperts=fp8-v2\tkv=bf16\tserved=flash-mtp-wide-tiles\n"
        path.write_text(told.replace("RAPID\tmemory",flash+"RAPID\tmemory"))
        self.assert_flash_round_control(run("report",path))
        path.write_text(log())  # an older runner names neither
        shown = run("report",path)
        self.assertNotIn("Engine settings",shown)
        self.assertNotIn("Control:",shown)
        # Once, after the load, before the first round, and well formed.
        event = f"RAPID\tsettings\t{line}\n"
        for bad in (told.replace(event,event+event), log().replace("RAPID\tloaded",event+"RAPID\tloaded"),
                    log().replace("RAPID\tarm\t1\tcontrol",event+"RAPID\tarm\t1\tcontrol",1),
                    log().replace("RAPID\tclosed",event+"RAPID\tclosed"),
                    *(log().replace(round_line,f"RAPID\tsettings{x}\n{round_line}") for x in ("","\tchain","\tchain=","\ta=1\ta=1","\ta=1 2"))):
            with self.assertRaises(ValueError):results.parse(bad)
        # Orders go only to an engine with the settings of their capture. The runner checks a new load.
        captures.same_settings({"settings":line},None,line+"\tprewarm=0")
        for other in (line.replace("chain=1","chain=0"),line+"\tmoe-sram=1"):
            for args in ((other,None),(None,other)):
                with self.assertRaisesRegex(ValueError,"other engine settings"):captures.same_settings({"settings":line},*args)

    def assert_flash_round_control(self, shown):
        # Check the round itself, independently of the preflight banner.
        notes = [s for s in shown.splitlines() if s.startswith("  The Rapid control omits MTP")]
        self.assertEqual(len(notes),1,shown)
        note = notes[0]
        self.assertIn("128 MiB common area",note)
        self.assertIn("Four-card serving keeps MTP resident",note)
        self.assertIn("from 1,024 to 4,096 rows above 65,536 unread tokens",note)

    def test_a_candidate_equal_to_the_control_is_named_and_not_timed(self):
        raw = log().replace("256\t1\n","256\t2\n")
        extra = log("duplicate-control",times="-").splitlines()[5:7]
        twin = "\n".join(extra).replace("\ttrial\t","\tchain\t").replace("b"*96,"a"*96)
        raw = raw.replace("RAPID\tcomplete",twin+"\nRAPID\tcomplete")
        result = results.parse(raw)
        batch = result["rounds"][0]
        self.assertTrue(result["ok"])
        self.assertEqual((batch["winner"],batch["distinct"],batch["duplicates"]),("trial",1,1))
        path = self.temp/"twin.log"
        path.write_text(raw)
        self.assertIn("same program as the control, not timed",run("report",path))

    def test_reports_tie_the_control_readout_and_lease_to_the_log(self):
        bundle = self.temp/"sent"
        (bundle/"round-001").mkdir(parents=True)
        (bundle/"round-001/plan").write_text("trial\tprefill\t0\t256\t256\t1\t0\t1\t0,0,0,0,0,0\t-\t-\t-\n")
        line = "control\tprefill\t0\t256\t256\t1\t0\t0\t0,0,0,0,0,0\t-\t-\t-\n"
        (bundle/"round-001/baseline").write_text(line)
        pin = hashlib.sha384(line.encode()).hexdigest()
        told = log().replace("256\t1\nRAPID\tarm",f"256\t1\nRAPID\tcontrol\t1\t{pin}\nRAPID\tarm",1)
        told = told.replace("RAPID\tarm\t1\ttrial","RAPID\treadout\t1\ttrial\t700,900\nRAPID\tarm\t1\ttrial")
        told = told.replace("RAPID\tcomplete\t1","RAPID\tcomplete\t1\t41000000")
        result = results.parse(told,expected=bundle)
        batch = result["rounds"][0]
        self.assertEqual((batch["control"],batch["elapsed_us"]),(line.strip(),41000000))
        self.assertEqual(results.control_note(result,batch),"Control as served: 256-row tiles, chain (baseline given).")
        self.assertIn("baseline given",results.control_note({},results.parse(told)["rounds"][0]))
        self.assertEqual(batch["ranking"][0]["readout_ns"],[700,900])
        self.assertNotIn("chained",batch)  # the control is the chained program already
        with self.assertRaisesRegex(ValueError,"not the one this plan names"):results.parse(log(),expected=bundle)
        (bundle/"round-001/baseline").write_text(line.replace("\t1\t0\t0\t0,","\t1\t1\t0\t0,"))
        with self.assertRaisesRegex(ValueError,"not the one this plan names"):results.parse(told,expected=bundle)
        for bad in (told.replace("700,900","700"),told.replace("readout\t1\ttrial","readout\t1\tother"),
                    told.replace(f"RAPID\tcontrol\t1\t{pin}\n","").replace("RAPID\tcomplete",f"RAPID\tcontrol\t1\t{pin}\nRAPID\tcomplete")):
            with self.assertRaises(ValueError):results.parse(bad)
        # A round the lease cannot hold is not started. What ran before stays a clean result.
        start = "RAPID\tround\t2\tPrefill\t0\t256\t1\nRAPID\tarm\t2\tcontrol\tok\t200\t3\t9\t0\t0\t100000,100030\t"+"a"*96+"\n"
        lease = "RAPID\tskipped\t2\t240\t150\nRAPID\tclosing\tlease\nRAPID\tdrained\nRAPID\tclosed\n"
        kept = results.parse(log().replace("RAPID\tclosed\n",start+lease))
        self.assertEqual((len(kept["rounds"]),kept["skipped"],kept.get("partial")),(1,dict(round=2,need_s=240,left_s=150),None))
        first = log().split("RAPID\tarm\t1\ttrial")[0]+"RAPID\tskipped\t1\t240\t150\nRAPID\tclosing\tlease\nRAPID\tdrained\nRAPID\tclosed\n"
        with self.assertRaisesRegex(ValueError,"did not fit the lease"):results.parse(first,partial=True)
        with self.assertRaises(ValueError):results.parse(log().replace("RAPID\tcomplete\t1","RAPID\tskipped\t1\t1\t0"),partial=True)
        path = self.temp/"lease.log"
        path.write_text(log().replace("RAPID\tclosed\n",start+lease))
        shown = subprocess.run([sys.executable,TOOLS/"rapid","report",path],text=True,capture_output=True)
        self.assertIn("NOT STARTED  round 2",shown.stdout)

    def test_a_replay_plan_names_what_it_reads_and_what_it_generates(self):
        out = self.temp/"long"
        text = run("plan","prefill","--model","gemma4","--replay","max","--out",out)
        # 131,072 positions are 32 blocks: 4,064 rows read and 32 tokens generated in each.
        self.assertIn("2 prefill candidates  REPLAY  fills 131,072 positions in 32 blocks of 4,096: reads 130,048 tokens wide, "
                      "generates 32 at the end of every block: 1,024 generated one step at a time, 0.78%. Every candidate fills all of it.",text)
        self.assertIn("Reading a text is not generating it",text)
        self.assertIn("gemma4 has no quick mode yet",text)
        self.assertIn("tools/rapid scope",text)
        self.assertIn("GEMMA4 on 1 card(s), BF16 weights, BF16 KV, 131072 context",text)
        # On NemoChonk the engine chooses the weight formats, and the plan says where to read them.
        self.assertIn("NANO on 1 card(s), weight formats as the engine resolves them (run --prepare-only prints them), BF16 KV,",
                      run("plan","prefill","--model","nano","--count",1))
        lines = [line.split("\t") for line in (out/"round-001/plan").read_text().splitlines()]
        self.assertEqual([line[1:5]+line[11:] for line in lines],[["replay-prefill","0","131072","1024","-","32:0"]]*2)
        self.assertFalse((out/"round-001/samples").exists())
        self.assertEqual((out/"session").read_text().split()[5],"131072")
        # Each checkpoint has its own rated maximum.
        for model, phase, words in (("qwen3","prefill","fills 40,960 positions in 10 blocks of 4,096: reads 40,640"),
                                    ("gemma4-31b","prefill","fills 262,144"),
                                    ("muse","decode","fills 1,048,576 positions in 256 blocks of 4,096: reads 1,040,384 tokens wide, generates 32"),
                                    ("inkling2","prefill","reads 1,040,384"),("flash","prefill","fills 1,048,576")):
            self.assertIn(words,run("plan",phase,"--model",model,"--replay","max","--count",1))
        # A replay longer than any that ran on a card for the model says so before a card is taken.
        self.assertNotIn("ON A CARD",text)
        self.assertIn("NOT RUN ON A CARD AT THIS LENGTH. The longest replay of flash that ran to its end filled 8,192 positions.",
                      run("plan","prefill","--model","flash","--replay",16384))
        self.assertIsNone(plans.replay_reach("flash",8192))
        self.assertIsNone(plans.replay_reach("qwen3.6",8192))
        with patch.dict(plans.REPLAYED, {"flash": 0}):
            self.assertIn("NO REPLAY OF flash HAS RUN ON A CARD.", plans.replay_reach("flash", 8192))
        far = run("plan","both","--model","qwen4","--replay","max","--count",1)
        self.assertIn("fills 1,048,576 positions",far)
        self.assertNotIn("ON A CARD",far)
        far = run("plan","both","--model","muse","--replay","max","--count",1)
        self.assertEqual(far.count("NOT RUN ON A CARD AT THIS LENGTH. The longest replay of muse that ran to its end filled 262,144 positions."),1)
        self.assertTrue(all(0 < rows <= plans.RATED[model] and rows % plans.BLOCK == 0 for model, rows in plans.REPLAYED.items()))
        # A given length takes the smallest context of the model that holds it.
        self.assertIn("8192 context",run("plan","prefill","--model","gemma4","--replay",8192))
        self.assertIn("8192 context",run("plan","prefill","--model","muse","--replay",4096))
        both = run("plan","both","--model","qwen4","--replay",4096)
        self.assertIn("4096 context",both)
        # (Qwen4 has quick mode: six candidates by default)
        self.assertIn("6 decode candidates  REPLAY  fills 4,096 positions in 1 blocks of 4,096: reads 4,064 tokens wide, generates 32 at",both)
        self.assertIn("generates 64 at",run("plan","decode","--model","nano","--replay",4096,"--generate",64))
        # Quick mode where the runner can return to a kept position: six candidates, each in the windows.
        quick = run("plan","prefill","--model","nano","--replay",262144,"--out",self.temp/"quick")
        self.assertIn("6 prefill candidates  REPLAY  fills 262,144 positions in 64 blocks",quick)
        self.assertIn("Quick mode: the control fills all of it once, each candidate replays 13 of the 64 blocks in 5 windows (20%) and generates 416 tokens there.",quick)
        self.assertIn("A fault that shows only outside the windows",quick)
        self.assertEqual((self.temp/"quick/round-001/plan").read_text().splitlines()[0].split("\t")[12],"32:2")
        whole = run("plan","prefill","--model","nano","--replay",262144,"--full")
        self.assertIn("2 prefill candidates",whole)
        self.assertIn("Every candidate fills all of it.",whole)
        self.assertNotIn("outside the windows",whole)
        self.assertIn("the windows cover every block",run("plan","decode","--model","flash","--replay",8192))
        # The client and the runner cut the same windows.
        self.assertEqual(plans.windows(256,2),[(0,3),(7,9),(15,17),(31,33),(60,62),(127,129),(254,256)])
        self.assertEqual(plans.windows(20,2),[(0,3),(7,9),(15,17),(18,20)])
        self.assertEqual((plans.windows(1,2),plans.windows(2,2),plans.windows(5,0)),([(0,1)],[(0,2)],[(0,5)]))
        self.assertEqual((plans.repeats(64,0),plans.repeats(1,0),plans.repeats(20,2)),([(0,2)],[(0,1)],plans.windows(20,2)))
        timed = self.temp/"timed.json"
        timed.write_text('[{"id":"t","time":true}]')
        for args, why in ((["--replay",6000],"multiple of 4096"),(["--replay",2048],"4096"),(["--replay","most"],"or max"),
                          (["--replay","max","--rows",64],"Remove --rows"),(["--replay",8192,"--samples",3],"Remove --rows"),
                          (["--generate",4],"belong to a replay"),(["--full"],"belong to a replay"),(["--replay",2097152],"rated for"),
                          (["--replay",8192,"--context",4096],"--replay max"),(["--replay",8192,"--generate",513],"generate"),
                          (["--replay",8192,"--variants",timed],"priority, orders and kernel")):
            self.assertIn(why,run("plan","prefill","--model","nano",*args,success=False))
        # Only generated tokens run a decode candidate's program.
        self.assertIn("generate",run("plan","decode","--model","qwen3","--replay",8192,"--generate",0,success=False))
        self.assertIn("--replay",run("next","--help"))
        # Only a replay may book more than 25 minutes.
        self.assertIn("12..25",run("run","prefill","--model","nano","--minutes",40,"--prepare-only",success=False))
        self.assertIn("12..90",run("run","prefill","--model","nano","--replay",8192,"--minutes",91,"--prepare-only",success=False))

    def test_the_guide_and_the_tool_state_the_same_scope(self):
        said = run("scope")
        self.assertEqual(said,scope.text())
        for words in ("**Good at.","**Works, with limits.","**Not good at.","**Cannot do.","is not second-class",
                      "`REPLAY EXACT` is not a generation result","models " + ", ".join(plans.WINDOWS)):
            self.assertIn(words,said)
        guide = (TOOLS.parent/"docs/rapid.md").read_text()
        begin, end = "<!-- rapid scope: begin -->\n", "<!-- rapid scope: end -->\n"
        self.assertEqual(guide[guide.index(begin)+len(begin):guide.index(end)],said)
        # The guide points readers to scope before the first command, and carries the exact scope text.
        self.assertLess(guide.index("tools/rapid scope"),guide.index("```sh"))
        self.assertIn("rapid scope",run("--help"))

    def replay_log(self, bundle, arms, generate=2, window=0, kernel=None, expect=True):
        """A runner log of one replay round. Each arm: name, status, its stretches of blocks in run order,
        first wrong position or None."""
        a = "a"*96
        pin = hashlib.sha384((bundle/"round-001/plan").read_bytes()).hexdigest()
        rows = int((bundle/"round-001/plan").read_text().split("\t")[3])
        blocks = rows//4096
        lines = [f"RAPID\tinput\t{rows}\t{a}\t{plans.SAMPLES['prefill']}\t1\t{rows}","RAPID\tscope\tdirect-logits","RAPID\tgroup\t1\t3","RAPID\tformats\tweights=bf16\tkv=bf16",
                 "RAPID\tbudget\t0\t100\t80\t5\t15\t60\t1\t10\t4\t81","RAPID\tstage\t0\t500\t0000:00:00.0\t0\t3\t60\t81",
                 "RAPID\tloaded\t123\t60\t1000","RAPID\tnote\tcontrol\tserving","RAPID\tnote\ttimer\tserving-step",
                 f"RAPID\tround\t1\tReplayPrefill\t0\t{rows}\t{len((bundle/'round-001/plan').read_text().splitlines())}\t{pin}\t1",
                 f"RAPID\twalk\t1\t{blocks}\t4096\t{generate}\t{window}\t{plans.stretches(plans.windows(blocks,window))}\t"
                 f"{plans.stretches(plans.repeats(blocks,window))}"]
        for op, (name, status, spans, wrong) in enumerate(arms, 10):
            sig = hashlib.sha384(f"{name}:{sorted(spans)}".encode()).hexdigest()
            if status == "refused":
                lines += [f"RAPID\treason\t1\t{name}\tno such program", f"RAPID\tworker\t1\t{name}\t0\t500\t{op}\t{sig}\t0\t0\t0\t0\t-",
                          f"RAPID\treadout\t1\t{name}\t-", f"RAPID\tarm\t1\t{name}\trefused\t0\t0\t0\t0\t0\t-\t{hashlib.sha384(sig.encode()).hexdigest()}"]
                continue
            own = sum(z-a for a, z in spans)
            checked, steps = own*(1+generate), own*generate
            exact = status in ("ok","duplicate-control")
            binds = 4 if kernel == name else 0
            lines.append(f"RAPID\tworker\t1\t{name}\t0\t500\t{op}\t{sig}\t3\t9\t{int(name != 'control')}\t{binds}\t-")
            if binds:
                lines.append(f"RAPID\tkernel\t1\t{name}\tgdp_gate_gaudi2.o\t{binds}\t{a}")
            wide = step = 0
            for first, end in spans:
                # A stretch from position zero is reported in two parts where it passes 8,192.
                for x, y in ((first, 2), (2, end)) if first == 0 and end > 2 and window == 0 else ((first, end),):
                    part = (y-x)*800_000_000 - (80_000_000 if name == "late" else 0)
                    lines.append(f"RAPID\tdepth\t1\t{name}\t{x}\t{y}\t{part}\t{(y-x)*generate}\t{(y-x)*generate*8_000_000}")
                    wide, step = wide+part, step+(y-x)*generate*8_000_000
            miss = f"1\t{wrong}\t17\t18" if wrong else "0\t-\t-\t-"
            digest = hashlib.sha384(f"{sorted(spans)}:{exact or name}".encode()).hexdigest()
            near = f"0\t0.000000000\t0.000000000\t{own*2:.6f}\t{own*2:.6f}" if exact else f"5\t0.660000000\t0.200000000\t{own*2.1:.6f}\t{own*2:.6f}"
            lines += [f"RAPID\treplay\t1\t{name}\t{own}\t{own*4096}\t{checked}\t{miss}\t{own-1}\t{own}\t{wide}\t{steps}\t{step}\t5000\t{digest}",
                      f"RAPID\tnear\t1\t{name}\t{near}",
                      f"RAPID\tarm\t1\t{name}\t{status}\t7\t3\t9\t{int(name != 'control')}\t{binds}\t{wide+step}\t{hashlib.sha384(sig.encode()).hexdigest()}"]
        return "\n".join(lines + ["RAPID\tcomplete\t1\t5000000","RAPID\tclosed"]) + "\n"

    def test_a_replay_report_counts_reading_and_generating_apart(self):
        bundle = self.temp/"replay"
        run("plan","prefill","--model","gemma4","--replay",12288,"--generate",2,"--count",2,"--out",bundle)
        ids = [line.split("\t")[0] for line in (bundle/"round-001/plan").read_text().splitlines()]
        self.assertEqual(ids,["vector-first","late"])
        whole, first = [(0,3)], [(0,2)]
        arms = [("control","ok",whole,None),("vector-first","ok",whole,None),("control","ok",first,None),
                ("late","ok",whole,None),("control","ok",first,None)]
        raw = self.replay_log(bundle,arms)
        result = results.parse(raw,expected=bundle)
        batch = result["rounds"][0]
        self.assertTrue(result["ok"])
        self.assertEqual((batch["verdict"],batch["phase"],batch["distinct"]),("REPLAY EXACT","replay-prefill",2))
        # 12,282 read, 6 generated: a replay never reports the text as generated.
        self.assertEqual((batch["read"],batch["generated"],batch["checked"],batch["qualifies_generation"]),(12282,6,9,False))
        self.assertEqual((batch["candidate_blocks"],batch["candidate_checked"]),(3,9))
        path = self.temp/"replay.log"
        path.write_text(raw)
        shown = run("report",path)
        for words in ("Round 1  replay, prefill candidates  REPLAY EXACT",
                      "The control filled 12,288 positions in 3 blocks of 4,096. Read 12,282 tokens wide. Generated 6 one step at a time",
                      "(2 at the end of every block): 0.05%.","Reading a text is not generating it",
                      "It read 5,118 tokens/s and generated at 8.000 ms per token",
                      "its choice was the text's token at 2 of 3 places (after 2 tokens of its own in each block, so a low count is normal; no quality figure)","Each candidate filled the whole context, generated 6 tokens, each fed the control's token, and was compared at 9 positions",
                      "late                       exact  read 5,483 tokens/s (6.67% saved)","against the control's fill",
                      "This is not a generation result","Exact against the control: prefill round 1: vector-first, late.",
                      "the control repeated the first 2 block(s)","Control by context depth   0-8,192: 5,118 tok/s, 8.00 ms/token   8,192-12,288:",
                      "What this result can and cannot show: tools/rapid scope"):
            self.assertIn(words,shown)
        for words in ("SCREEN LEADER","an older runner","Quick mode","THE CONTROL IS NOT THE PROGRAM THE ENGINE SERVES"):
            self.assertNotIn(words,shown)
        # A load the engine itself would serve from its wide command area: the report says whose program the control is.
        path.write_text(raw.replace("\tkv=bf16\n","\tkv=bf16\tserved=wide-tiles\n"))
        shown = run("report",path)
        self.assertIn("THE CONTROL IS NOT THE PROGRAM THE ENGINE SERVES BY ITSELF.",shown)
        self.assertIn("GAUDIUM_NEMO_WIDE_COMMANDS=0",shown)
        self.assertIn("Formats of this load, as the engine resolved them: weights bf16, kv bf16.",shown)
        # Four-card Flash: distinguish Rapid's trunk-only run omitting MTP, served MTP-disabled Flash
        # with resident last-rank MTP in the 128 MiB common area, and eligible active-MTP Flash choosing
        # the 224 MiB wide area at load time (with K=0 requests using the same plan as K=3).
        path.write_text(raw.replace("\tkv=bf16\n","\tkv=bf16\tserved=flash-mtp-wide-tiles\n"))
        shown = run("report",path)
        self.assertIn("RAPID OMITTED THE MTP BLOCK AND RAN TRUNK-ONLY IN THE 128 MIB COMMON COMMAND AREA (1,024-ROW TILES).",shown)
        self.assertIn("always keeps the MTP block resident on the last rank (different last-rank memory and placement inputs)",shown)
        self.assertIn("a K=0 request on that active-MTP load uses the very same plan as K=3",shown)
        self.assert_flash_round_control(shown)
        self.assertNotIn("THE CONTROL IS NOT THE PROGRAM THE ENGINE SERVES BY ITSELF.",shown)
        flash_plan = run("plan","prefill","--model","flash","--count","2")
        self.assertIn("Flash in Rapid omits the MTP block and runs trunk-only in the 128 MiB common command area",flash_plan)
        self.assertIn("keeps MTP resident on the last rank (different last-rank memory and placement inputs)",flash_plan)
        self.assertIn("a K=0 request on that active-MTP load uses the very same plan as K=3",flash_plan)
        # Programs of a candidate that took turns on the card: its time includes preparing them again, so no speed is printed.
        path.write_text(raw.replace("RAPID\tcomplete","RAPID\tnote\ttook-turns\t3\nRAPID\tcomplete"))
        shown = run("report",path)
        self.assertIn("No candidate speed here.",shown)
        self.assertIn("late                       exact at 9 positions",shown)
        self.assertNotIn("% saved",shown)
        self.assertNotIn("Note took-turns",shown)
        self.assertNotIn("    By context depth",shown)
        # A load that fills its command memory: every candidate was built with the control's spare programs, and it is said.
        path.write_text(raw.replace("RAPID\tcomplete","RAPID\tnote\tspare-programs\t-1039\nRAPID\tcomplete"))
        shown = run("report",path)
        self.assertIn("Every candidate was built with the control's spare programs",shown)
        self.assertIn("(1,039 fewer for the last such candidate)",shown)
        self.assertNotIn("Note spare-programs",shown)
        # One wrong token is named with its position and with how far the scores are. The session then fails as a screen.
        wrong = self.replay_log(bundle,[*arms[:3],("late","wrong-tokens",whole,8191),arms[4]])
        result = results.parse(wrong,expected=bundle)
        self.assertEqual((result["ok"],result["rounds"][0]["verdict"]),(False,"REPLAY DIVERGED"))
        path.write_text(wrong)
        shown = subprocess.run([sys.executable,TOOLS/"rapid","report",path],text=True,capture_output=True)
        self.assertEqual(shown.returncode,1)
        for words in ("DIVERGED at position 8,191: the control chose token 17, it chose 18. This candidate only reorders work, so this is a fault.",
                      "Same token at 88.89% of 9 checked positions. Scores differ at 5 of them. KL from the control at least 0.0733 nats",
                      "0.2 at the worst","Perplexity ratio on the text's own next token 1.1052, at 3 places only.",
                      "Exact against the control: prefill round 1: vector-first."):
            self.assertIn(words,shown.stdout)
        same = self.replay_log(bundle,[*arms[:3],("late","same-tokens",whole,None),arms[4]])
        self.assertEqual(results.parse(same,expected=bundle)["rounds"][0]["verdict"],"REPLAY SAME TOKENS")
        refused = self.replay_log(bundle,[*arms[:3],("late","refused",whole,None),arms[4]])
        self.assertEqual(results.parse(refused,expected=bundle)["rounds"][0]["verdict"],"PARTIAL")
        # A candidate that is the control's program again stays exact and is counted once.
        twin = self.replay_log(bundle,[*arms[:3],("late","duplicate-control",whole,None),arms[4]])
        self.assertEqual((results.parse(twin,expected=bundle)["rounds"][0]["verdict"],
                          results.parse(twin,expected=bundle)["rounds"][0]["distinct"]),("REPLAY EXACT",1))
        walk = "\twalk\t1\t3\t4096\t2\t0\t0-3\t0-2"
        self.assertIn(walk,raw)
        for bad in (raw.replace("RAPID"+walk+"\n",""),raw.replace(walk,walk.replace("\t2\t0\t","\t3\t0\t")),
                    raw.replace(walk,walk.replace("\t0-2","\t0-3")),raw.replace(walk,"\twalk\t1\t12\t1024\t2\t2"),
                    raw.replace("ReplayPrefill","Prefill"),raw.replace("\t1\nRAPID\twalk","\t2\nRAPID\twalk"),
                    raw.replace("\treplay\t1\tlate\t3\t12288\t9","\treplay\t1\tlate\t3\t12288\t8"),
                    raw.replace("\tdepth\t1\tlate\t2\t3","\tdepth\t1\tlate\t1\t3"),
                    # The text can agree only where it goes on.
                    raw.replace("\t0\t-\t-\t-\t2\t3\t2240000000","\t0\t-\t-\t-\t4\t3\t2240000000"),
                    # A candidate may not pass with a record that differs from the control's.
                    same.replace("\tsame-tokens\t","\tok\t"),wrong.replace("\twrong-tokens\t","\tok\t"),
                    # Nor with rows of scores that differ, and a row that differs has a distance.
                    raw.replace("\tnear\t1\tlate\t0\t","\tnear\t1\tlate\t1\t"),raw.replace("RAPID\tnear\t1\tlate\t0\t0.000000000\t0.000000000\t6.000000\t6.000000\n",""),
                    same.replace("\tnear\t1\tlate\t5\t0.66","\tnear\t1\tlate\t0\t0.66"),same.replace("\t0.200000000\t","\t0.900000000\t"),
                    # The control's repeats cover the first blocks only, and the record all of them.
                    self.replay_log(bundle,[("control","ok",first,None),*arms[1:]]),
                    self.replay_log(bundle,[*arms[:2],("control","ok",whole,None),*arms[3:]]),
                    self.replay_log(bundle,arms[:3]), self.replay_log(bundle,arms,generate=3)):
            with self.assertRaises(ValueError): results.parse(bad,expected=bundle)

    def test_a_quick_replay_checks_the_windows_and_says_so(self):
        bundle = self.temp/"quick"
        run("plan","prefill","--model","nano","--replay",65536,"--generate",2,"--count",2,"--out",bundle)
        windows = plans.windows(16,2)
        self.assertEqual(windows,[(0,3),(7,9),(14,16)])
        deep = windows[::-1]
        arms = [("control","ok",[(0,16)],None),("matrix-first","ok",deep,None),("control","ok",windows,None),
                ("vector-first","ok",deep,None),("control","ok",windows,None)]
        raw = self.replay_log(bundle,arms,window=2)
        result = results.parse(raw,expected=bundle)
        batch = result["rounds"][0]
        self.assertEqual((result["ok"],batch["verdict"],batch["checked"],batch["candidate_blocks"],batch["candidate_checked"]),
                         (True,"REPLAY EXACT",48,7,21))
        path = self.temp/"quick.log"
        path.write_text(raw)
        shown = run("report",path)
        for words in ("Each candidate replayed 7 of the 16 blocks (0-12,288, 28,672-36,864, 57,344-65,536), deepest first, generated 14 tokens there, each fed the control's token, and was compared at 21 positions.",
                      "A fault that shows only outside the windows","the control repeated the windows with the same answer",
                      "Quick mode prints no candidate speed","Exact against the control in the windows: prefill round 1: matrix-first, vector-first.",
                      "matrix-first               exact at 21 positions\n",
                      "REPLAY EXACT  2 submitted, 2 distinct program(s) replayed","it names no winner",
                      "Formats of this load, as the engine resolved them: weights bf16, kv bf16."):
            self.assertIn(words,shown)
        self.assertNotIn("saved",shown)
        self.assertNotIn("    By context depth",shown)
        self.assertNotIn("ms per generated token",shown)
        # A candidate must cover the windows, the control's repeat too, and a candidate is held against that repeat.
        for bad in (self.replay_log(bundle,[arms[0],("matrix-first","ok",deep[1:],None),*arms[2:]],window=2),
                    self.replay_log(bundle,[*arms[:2],("control","ok",windows[:2],None),*arms[3:]],window=2),
                    self.replay_log(bundle,[arms[0],("matrix-first","ok",[(0,16)],None),*arms[2:]],window=2),
                    raw.replace("\t0-3,7-9,14-16\t0-3,7-9,14-16","\t0-3,7-9\t0-3,7-9"),
                    self.replay_log(bundle,arms,window=0)):
            with self.assertRaises(ValueError): results.parse(bad,expected=bundle)
        # A replaced kernel that is not bit-equal is new arithmetic: its figures are shown, it is neither a fault nor a pass.
        other = [*arms[:3],("vector-first","same-tokens",deep,None),arms[4]]
        changed = results.parse(self.replay_log(bundle,other,window=2,kernel="vector-first"))
        self.assertEqual((changed["ok"],changed["rounds"][0]["verdict"],changed["rounds"][0]["not_exact"]),(True,"REPLAY NOT EXACT",["vector-first"]))
        path.write_text(self.replay_log(bundle,other,window=2,kernel="vector-first"))
        shown = run("report",path)
        for words in ("vector-first               NOT EXACT, new arithmetic.  Same token at 100.00% of 21 checked positions. Scores differ at 5 of them.",
                      "NOT EXACT is neither a fault nor a pass","Not exact, new arithmetic: prefill round 1: vector-first. Their figures are a first screen.",
                      "Replacements bound  gdp_gate_gaudi2.o × 4"):
            self.assertIn(words,shown)
        # The same finding on a candidate that only reorders work stays a fault.
        self.assertEqual(results.parse(self.replay_log(bundle,other,window=2),expected=bundle)["rounds"][0]["verdict"],"REPLAY SAME TOKENS")
        # Before the candidates the control replays the windows once in a candidate's order. The whole fill issues its
        # programs in another order, so only this pass can show that a candidate is the control's own program.
        twin = [arms[0],("control","ok",deep,None),("matrix-first","duplicate-control",deep,None),*arms[2:]]
        raw = self.replay_log(bundle,twin,window=2)
        found = results.parse(raw,expected=bundle)["rounds"][0]
        self.assertEqual((found["verdict"],found["distinct"],found["duplicates"]),("REPLAY EXACT",1,1))
        path.write_text(raw)
        shown = run("report",path)
        for words in ("Before the candidates the control replayed the windows once in a candidate's order, with the same answer. A candidate with the programs of this pass is the control",
                      "matrix-first               same program as the control. Its replay proves nothing new",
                      "Quick mode prints no candidate speed"):
            self.assertIn(words,shown)
        # A candidate that shows the programs of that pass and is still counted as distinct is refused.
        mine, control = (hashlib.sha384(f"{name}:{sorted(deep)}".encode()).hexdigest() for name in ("matrix-first","control"))
        same = self.replay_log(bundle,[twin[0],twin[1],("matrix-first","ok",deep,None),*arms[2:]],window=2)
        self.assertIn(mine,same)
        with self.assertRaisesRegex(ValueError,"duplicate program"):
            results.parse(same.replace(mine,control).replace(hashlib.sha384(mine.encode()).hexdigest(),hashlib.sha384(control.encode()).hexdigest()),expected=bundle)
        # That pass must be exact and cover the windows like a candidate.
        for bad in (self.replay_log(bundle,[twin[0],("control","ok",deep[1:],None),*twin[2:]],window=2),
                    self.replay_log(bundle,[twin[0],("control","same-tokens",deep,None),*twin[2:]],window=2)):
            with self.assertRaises(ValueError): results.parse(bad,expected=bundle)

    def test_a_replay_that_did_not_fit_still_shows_the_controls_fill(self):
        bundle = self.temp/"long"
        run("plan","prefill","--model","gemma4","--replay",12288,"--generate",2,"--count",2,"--out",bundle)
        raw = self.replay_log(bundle,[("control","ok",[(0,3)],None)])
        raw = raw.replace("RAPID\tcomplete\t1\t5000000\n","RAPID\tskipped\t1\t900\t120\nRAPID\tclosing\tlease\nRAPID\tdrained\n")
        result = results.parse(raw,expected=bundle)
        self.assertEqual((result["ok"],result["rounds"],result["skipped"]["need_s"],result["not_run"]),(False,[],900,["round-001"]))
        path = self.temp/"long.log"
        path.write_text(raw)
        cmd = subprocess.run([sys.executable,TOOLS/"rapid","report",str(path)],text=True,capture_output=True)
        self.assertEqual(cmd.returncode,1)
        shown = cmd.stdout
        for words in ("NOT STARTED  round 1: from its own control it needed about 900 s and 120 s were left in the lease.",
                      "The control's fill of 12,288 positions stands: 2 s, 5,118 tokens/s read, 8.000 ms per generated token.",
                      "Control by context depth   0-8,192:","No candidate ran, so there is no result. Exit 1."):
            self.assertIn(words,shown)
        self.assertNotIn("Screen complete",shown)

    def test_each_round_carries_its_sample_count(self):
        bundle = self.temp/"mixed"
        run("plan","both","--count",1,"--out",bundle)
        self.assertEqual([(bundle/f"round-00{n}/samples").read_text() for n in (1,2)],["5\n","7\n"])
        self.assertEqual((bundle/"session").read_text().split()[2],"5")
        fixed = self.temp/"fixed"
        run("plan","decode","--count",1,"--samples",5,"--out",fixed)
        self.assertEqual((fixed/"round-001/samples").read_text(),"5\n")
        self.assertEqual(results.parse(log())["rounds"][0]["samples"],2)
        three = log(times="90000,90001,90002").replace("100000,100030","100000,100030,100031").replace("100010,100020","100010,100020,100021")
        with self.assertRaises(ValueError):results.parse(three)
        self.assertEqual(plans.defaults("prefill",1024,20,1,"nano")[4]["id"],"matrix-first")
        self.assertIn("tile-512",[x["id"] for x in plans.defaults("prefill",1024,20,4,"flash")])

    def test_report_shows_actual_custom_order_coverage(self):
        evidence = "RAPID\torder\t1\ttrial\t2\t2\t" + "e"*96 + "\n"
        trial = "RAPID\tarm\t1\ttrial"
        path = self.temp/"order.log"
        path.write_text(log().replace(trial, evidence + trial))
        self.assertIn("Custom order matched 2/2 graph shapes. Moved 2 operations.", run("report",path))

    def test_compute_drift_is_independent_of_wall_and_other_ranks(self):
        def arm(wall, *times):
            return dict(ns=[wall]*3, status="ok", workers=[dict(compute_ns=[t]*3) for t in times])
        row = results.classify(arm(12422000,10212000), arm(9000000,9000000), arm(11308000,10205000))
        self.assertTrue(row["drift"])
        self.assertNotEqual(row["verdict"], "lead")
        self.assertFalse(row["compute_pair"]["drift"])
        self.assertAlmostEqual(row["compute_saved_pct"], 11.84, places=2)
        row = results.classify(arm(12000,4000,6000), arm(12000,5000,5000), arm(12000,6000,4000))
        self.assertFalse(row["compute_pair"]["drift"])
        self.assertTrue(all(p["drift"] for p in row["compute_by_rank"]))
        self.assertIsNone(results.compute_pair([0], [0], [0])["drift"])

    def test_session_options_in_help(self):
        for args in ([], ["run"], ["next"]):
            help_text = " ".join(run(*args, "--help").split())
            self.assertIn("--minutes 12..25", help_text)
            self.assertIn("--rows, --prefix, --samples, --replay, --generate, --full and --allow-unbound", help_text)

    def test_group_needs_every_worker_and_actual_plan(self):
        for count in (1,2,4,8):
            bundle=self.temp/str(count)
            run("plan","prefill","--cards",count,"--samples",2,"--rows",256,"--count",1,"--out",bundle)
            plan=(bundle/"round-001/plan").read_bytes()
            pin=hashlib.sha384(plan).hexdigest()
            lines=[log().splitlines()[0],f"RAPID\tgroup\t{count}\t{count*3}"]
            for i in range(count):
                lines.append(f"RAPID\tbudget\t{i}\t100\t80\t5\t15\t60\t1\t10\t4\t81")
            for i in range(count):
                lines.append(f"RAPID\tstage\t{i}\t{500+i}\t0000:0{i}:00.0\t{i*3}\t{i*3+3}\t60\t81")
            lines += [f"RAPID\tloaded\t123\t{count*60}\t1000", f"RAPID\tround\t1\tPrefill\t0\t256\t1\t{pin}"]
            for op,name in enumerate(["control","plain","control"],10):
                sigs=[hashlib.sha384(f"{name}:{i}".encode()).hexdigest() for i in range(count)]
                digest=hashlib.sha384("".join(sigs).encode()).hexdigest()
                for i,sig in enumerate(sigs):
                    lines.append(f"RAPID\tworker\t1\t{name}\t{i}\t{500+i}\t{op}\t{sig}\t3\t9\t1\t0\t900,800")
                lines.append(f"RAPID\tarm\t1\t{name}\tok\t5\t{3*count}\t{9*count}\t{count}\t0\t9900,10000\t{digest}")
            lines+=["RAPID\tcomplete\t1","RAPID\tclosed"]
            raw="\n".join(lines)
            result=results.parse(raw,expected=bundle)
            self.assertTrue(result["ok"])
            self.assertEqual(len(result["stages"]),count)
            row = result["rounds"][0]["ranking"][0]
            self.assertEqual(len(row["compute_by_rank"]), count)
            self.assertEqual(row["compute_saved_pct"], 0)
            self.assertFalse(row["compute_pair"]["drift"])
            if count == 1:
                native = raw.replace("RAPID\tgroup", "RAPID\tscope\tdirect-logits\nRAPID\tgroup").replace("900,800","-")
                parsed = results.parse(native,expected=bundle)
                self.assertNotIn("compute_pair",parsed["rounds"][0]["ranking"][0])
                with self.assertRaises(ValueError):
                    results.parse(raw.replace("900,800","-"),expected=bundle)
                drift = raw.rsplit("9900,10000", 1)
                path = self.temp/"worker.log"
                path.write_text("22000,22100".join(drift))
                report = run("report",path)
                self.assertIn("Prompt 2048 tokens",report)
                self.assertIn("unstable controls",report)
                self.assertIn("worker compute",report)
                self.assertNotIn("SCREEN LEADER",report)
            own=results.parse(raw.replace(f"256\t1\t{pin}",f"256\t1\t{pin}\t2"),expected=bundle)
            self.assertEqual(own["rounds"][0]["samples"],2)
            for count_field in ("1","21","3"):
                with self.assertRaises(ValueError):
                    results.parse(raw.replace(f"256\t1\t{pin}",f"256\t1\t{pin}\t{count_field}"),expected=bundle)
            base=result["rounds"][0]["arms"][0]["signature"]
            warm=f"RAPID\twarmup\t1\t100\t{base}\n"
            warmed=raw.replace("RAPID\tworker",warm+"RAPID\tworker",1)
            self.assertTrue(results.parse(warmed,expected=bundle)["ok"])
            for samples in (6,9):
                record=warm.rstrip()+"\t"+",".join(["900"]*samples)+"\n"
                self.assertTrue(results.parse(warmed.replace(warm,record),expected=bundle)["ok"])
            with self.assertRaises(ValueError):
                results.parse(warmed.replace(warm,warm.rstrip()+"\t100\n"),expected=bundle)
            for invalid in (warmed.replace(warm,warm+warm),warmed.replace(warm,warm.replace(base,"e"*96))):
                with self.assertRaises(ValueError):
                    results.parse(invalid,expected=bundle)
            self.assertEqual(result["stages"][-1]["end"],count*3)
            for bad in (raw.replace("\t500\t11\t","\t500\t10\t"),
                        raw.replace("\t500\t11\t","\t502\t11\t"),
                        raw.replace("\tworker\t1\tplain\t0\t","\tworker\t1\tplain\t1\t"),
                        raw.replace(pin,"f"*96),raw.replace("\t0\t3\t60\t81","\t0\t2\t60\t81"),
                        raw.replace("900,800","900"),raw.replace("0000:","wrong-device"),
                        raw.replace("\t500\t0000:", "\t501\t0000:"),
                        raw.replace("\t500\t10\t","\t0\t10\t")):
                with self.assertRaises(ValueError):results.parse(bad,expected=bundle)
        for cards in (0,9):
            self.assertIn("invalid choice",run("plan","prefill","--cards",cards,success=False))

    def test_session_reports_need_matching_queue_receipts(self):
        folder=self.temp/"session"
        out=folder/"out"
        out.mkdir(parents=True)
        (out/"runner.log").write_text(log())
        meta=dict(owner="bench",engine="1"*40,tag="rapid-000000000000-abcd12")
        (folder/"meta.json").write_text(json.dumps(meta))
        self.assertIn("missing final queue",run("report",folder,success=False))
        profile=dict(pid=123,stamp="one",source="engine",owner="bench")
        (out/"live.json").write_text(json.dumps(profile))
        (out/"stamp").write_text("one\n")
        (folder/"queue.log").write_text("Rapid stamp one\nRapid clean grant\n")
        saved=dict(results.parse(log()),stamp="one",profile=profile,**meta)
        (folder/"result.json").write_text(json.dumps(saved))
        self.assertTrue(json.loads(run("report",folder,"--json"))["queue_verified"])
        (out/"live.json").write_text(json.dumps(dict(profile,pid=124)))
        self.assertIn("differs",run("report",folder,success=False))
        (out/"live.json").write_text(json.dumps(profile))
        (folder/"queue.log").write_text("Rapid stamp one\nLIVE_MISSING\nRapid clean grant\n")
        self.assertIn("differs",run("report",folder,success=False))

    def test_incomplete_proof_never_leads(self):
        raw=log()
        for bad in (raw+raw, raw.replace("closed",""),raw.replace("control\tok","control\twrong-token"),
                    raw.replace("90000,90001","1"), raw.replace("b"*96,"a"*96),
                    raw.replace("100\t80","100\t70"),raw+"LIVE_MISSING",raw.replace("complete","interrupted"),
                    raw.replace("trial\tok","trial\twrong").replace("3\t9\t2\t0","3\t9\t2\t1")):
            with self.assertRaises(ValueError):results.parse(bad)
        interim=results.parse(raw.split("RAPID\tclosed")[0],interim=True)
        self.assertFalse(interim["ok"])
        self.assertTrue(interim["interim"])

    def test_pin_evidence_and_execution_order(self):
        bundle=self.temp/"plan"
        d=bundle/"round-001"
        d.mkdir(parents=True)
        pin="c"*96
        data=f"trial\tprefill\t0\t256\t256\t0\t0\t0\t0,0,0,0,0,0\tx.o\t{pin}\t-\n"
        (d/"plan").write_text(data)
        with self.assertRaises(ValueError):results.parse(log(),expected=bundle)
        rec="RAPID\tarm\t1\ttrial"
        raw=log().replace(rec,f"RAPID\tkernel\t1\ttrial\tx.o\t2\t{pin}\n"+rec).replace("9\t2\t0\t90000","9\t2\t2\t90000")
        self.assertTrue(results.parse(raw,expected=bundle)["ok"])
        for bad in (data.replace(pin,"d"*96), data.replace("trial","other"),data.replace("256","1024")):
            (d/"plan").write_text(bad)
            with self.assertRaises(ValueError):results.parse(raw,expected=bundle)

    def test_kernel_subcommand_target_does_not_collide_with_build_runner_target(self):
        # `tools/rapid kernel <target.o> ...` uses positional `target` for the TPC object,
        # which must not be passed as the runner target to adapter.compatible (#1197).
        out = self.temp / "already-exists"
        out.mkdir()
        src = self.temp / "edit.c"
        src.write_text("void main(void) {}\n")
        err = run("kernel", "nc_relu2_gaudi2.o", src, "--engine", "HEAD", "--out", out, success=False)
        self.assertNotIn("unknown Rapid runner target", err)
        self.assertIn("already exists", err)

    def test_deep_prefix_validation_supports_long_context(self):
        plans.validate_work("prefill", 1024, 245760, 262144)
        plans.validate_work("decode", 1, 245760, 262144)
        with self.assertRaises(ValueError):
            plans.validate_work("prefill", 1024, 262144, 262144)
        with self.assertRaises(ValueError):
            plans.validate_work("prefill", 1024, 15, 8192)

    def test_live_socket_protocol_and_fault_isolation(self):
        import socket
        import threading

        sock_path = self.temp / "live.sock"
        seen = []
        stop_evt = threading.Event()

        def serve():
            srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            srv.bind(str(sock_path))
            srv.listen(4)
            srv.settimeout(5.0)
            try:
                while not stop_evt.is_set():
                    try:
                        conn, _ = srv.accept()
                    except socket.timeout:
                        break
                    with conn:
                        line = conn.recv(65536).decode("utf-8").strip()
                        req = json.loads(line)
                        seen.append(req)
                        cmd = req.get("cmd")
                        if cmd == "status":
                            rep = {"ok": True, "state": "ready", "code_slots_left": 1200}
                        elif cmd == "workload":
                            rep = {"ok": True, "cmd": "workload", "prefix_fill_s": 12.3, "code_slots_left": 1200}
                        elif cmd == "try" and req.get("id") == "bad":
                            rep = {"ok": False, "id": "bad", "status": "refused", "exact": False, "session_alive": True}
                        elif cmd == "try":
                            rep = {"ok": True, "id": req["id"], "status": "ok", "exact": True,
                                   "med_ms": 240.0, "control_ms": 250.0, "delta_pct": 4.0,
                                   "session_alive": True, "yield_after": False}
                        elif cmd == "control":
                            rep = {"ok": True, "cmd": "control", "exact": True, "drift_pct": 0.4}
                        elif cmd == "stop":
                            rep = {"ok": True, "cmd": "stop", "status": "stopping"}
                            stop_evt.set()
                        else:
                            rep = {"ok": False, "status": "refused"}
                        conn.sendall((json.dumps(rep) + "\n").encode("utf-8"))
            finally:
                srv.close()

        t = threading.Thread(target=serve, daemon=True)
        t.start()
        for _ in range(50):
            if sock_path.exists():
                break
            time.sleep(0.02)

        st = json.loads(run("live", "status", sock_path))
        self.assertEqual((st["ok"], st["code_slots_left"]), (True, 1200))

        wl = json.loads(run("live", "workload", sock_path, "prefill", "--prefix", "65536", "--rows", "1024", "--samples", "3"))
        self.assertTrue(wl["ok"])
        self.assertEqual(seen[-1]["prefix"], 65536)

        bad_out = subprocess.run([sys.executable, str(TOOLS / "rapid"), "live", "try", str(sock_path),
                                  "--id", "bad", "--chain"], text=True, capture_output=True)
        self.assertEqual(bad_out.returncode, 1)
        self.assertTrue(json.loads(bad_out.stdout)["session_alive"])

        good = json.loads(run("live", "try", sock_path, "--id", "cand-1", "--priority", '{"matrix":128}', "--force"))
        self.assertEqual((good["ok"], good["exact"], good["delta_pct"]), (True, True, 4.0))
        self.assertTrue(seen[-1]["force"])

        ctrl = json.loads(run("live", "control", sock_path))
        self.assertTrue(ctrl["exact"])

        stopped = json.loads(run("live", "stop", sock_path))
        self.assertEqual(stopped["status"], "stopping")
        t.join(timeout=3.0)

    def test_live_reload_policy_enforces_health_gate_and_backoff(self):
        pol = live.ReloadPolicy(min_wait_s=10, max_failures=3)
        self.assertEqual(pol.min_wait_s, 30)  # never shorter than 30s
        ok, wait, _ = pol.record_session(75, True, load_s=54.0, prefix_fill_s=100.0, tries=120, wall_s=500.0)
        self.assertEqual((ok, wait, pol.reloads), (True, 30, 1))
        self.assertGreater(pol.effective_tries_per_hour(), 800.0)
        ok, wait, reason = pol.record_session(75, False, wall_s=60.0)
        self.assertEqual((ok, wait), (False, 0))
        self.assertIn("health", reason)
        ok, wait, _ = pol.record_session(0, True)
        self.assertEqual((ok, wait), (False, 0))
        p2 = live.ReloadPolicy()
        self.assertTrue(p2.record_session(1, True)[0])
        self.assertTrue(p2.record_session(1, True)[0])
        self.assertFalse(p2.record_session(1, True)[0])

    def test_live_prepare_order_validates_raw_order_files(self):
        d = self.temp / "ord"
        d.mkdir()
        body = "M10;V20;M30,0"
        key = orders.sha(body.encode())
        (d / "graphs.tsv").write_text(f"{key}\t1\t{body}\n")
        good = d / "good.order"
        good.write_text(f"{key}\t1,0,2\n")
        pin, path = live.prepare_order(good)
        self.assertEqual((pin, path), (orders.sha(good.read_bytes()), str(good.resolve())))
        bad = d / "bad.order"
        bad.write_text(f"{key}\t2,0,1\n")  # violates dependency 2 after 0
        with self.assertRaisesRegex(ValueError, "needs 0 first"):
            live.prepare_order(bad)
        orphan = self.temp / "standalone.order"
        orphan.write_text(f"{key}\t1,0,2\n")
        self.assertEqual(live.prepare_order(orphan)[0], orders.sha(orphan.read_bytes()))
        not_perm = self.temp / "badperm.order"
        not_perm.write_text(f"{key}\t0,0,1\n")
        with self.assertRaisesRegex(ValueError, "permutation"):
            live.prepare_order(not_perm)

    def test_live_top20_ranks_distinct_exact_programs_and_excludes_wrong_or_dups(self):
        ledger = self.temp / "ledger.jsonl"
        top20 = self.temp / "top20.md"
        rows = [
            {"ok": True, "cmd": "workload", "workload": {"phase": "decode", "prefix": 1024, "rows": 1}, "control_ms": 7.8, "code_slots_left": 1200},
            {"ok": True, "cmd": "try", "id": "slow", "change": "priority(matrix=-64)", "phase": "decode", "prefix": 1024, "rows": 1,
             "status": "ok", "exact": True, "med_ms": 8.0, "control_ms": 7.8, "delta_pct": -2.56, "compute_delta_pct": -2.5,
             "drift_pct": 0.2, "signature": "aaaa111122223333", "effective_tries_per_hour": 600.0, "code_slots_left": 1200},
            {"ok": True, "cmd": "try", "id": "noisy", "change": "order=deadbeef", "phase": "decode", "prefix": 1024, "rows": 1,
             "status": "ok", "exact": True, "med_ms": 7.75, "control_ms": 7.8, "delta_pct": 0.64, "compute_delta_pct": 0.7,
             "drift_pct": 1.5, "control_checked": True, "signature": "dddd111122223333", "effective_tries_per_hour": 620.0, "code_slots_left": 1200},
            {"ok": True, "cmd": "try", "id": "fast", "change": "priority(matrix=128)", "phase": "decode", "prefix": 1024, "rows": 1,
             "status": "ok", "exact": True, "med_ms": 7.2, "control_ms": 7.8, "delta_pct": 7.69, "compute_delta_pct": 7.8,
             "drift_pct": 0.3, "signature": "bbbb111122223333", "effective_tries_per_hour": 650.0, "code_slots_left": 1200},
            {"ok": True, "cmd": "try", "id": "fast-dup", "change": "priority(matrix=128)", "phase": "decode", "prefix": 1024, "rows": 1,
             "status": "duplicate-fast", "exact": True, "med_ms": 0.0, "control_ms": 7.8, "delta_pct": 0.0, "compute_delta_pct": 0.0,
             "drift_pct": 0.3, "signature": "bbbb111122223333", "effective_tries_per_hour": 680.0, "code_slots_left": 1200},
            {"ok": True, "cmd": "try", "id": "wrong", "change": "kernel=bad.o", "phase": "decode", "prefix": 1024, "rows": 1,
             "status": "wrong-score", "exact": False, "med_ms": 6.0, "control_ms": 7.8, "delta_pct": 23.0, "compute_delta_pct": 23.0,
             "drift_pct": 0.1, "signature": "cccc111122223333", "effective_tries_per_hour": 700.0, "code_slots_left": 1199},
        ]
        ledger.write_text("\n".join(json.dumps(r) for r in rows) + "\n")
        live.update_top20(ledger, top20, session_label="rapid-test")
        text = top20.read_text()
        self.assertIn("**Distinct exact programs:** 3", text)
        self.assertIn("duplicates=1, wrong=1", text)
        self.assertNotIn("`wrong`", text)
        self.assertNotIn("`fast-dup`", text)
        self.assertIn("above drift — confirm & promote", text)
        self.assertIn("Next Steps: Lead Confirmed Win(s) to `main`", text)
        self.assertIn("8K", text)
        self.assertIn("250K", text)
        self.assertIn("<= drift (1.5%)", text)
        self.assertIn("| slower |", text)
        self.assertLess(text.index("`fast`"), text.index("`noisy`"))
        self.assertLess(text.index("`noisy`"), text.index("`slow`"))

    def test_live_top20_counts_refused_tries_and_handles_concurrent_refreshes(self):
        import concurrent.futures
        ledger = self.temp / "refused-ledger.jsonl"
        top20 = self.temp / "refused-top20.md"
        # #1354: code-budget-full (with and without cmd) and locally refused tries all count; yielding does not.
        rows = [
            {"ok": False, "cmd": "try", "id": "k-budget", "status": "code-budget-full", "exact": False,
             "reason": "code-budget-full: no free 64 KiB kernel slots", "session_alive": True, "code_slots_left": 0},
            {"ok": False, "id": "k-budget-legacy", "status": "code-budget-full", "exact": False,
             "reason": "code-budget-full: no free 64 KiB kernel slots", "session_alive": True, "code_slots_left": 0},
            {"ok": False, "cmd": "try", "id": "bad-try", "status": "refused", "exact": False,
             "reason": "tile must divide rows", "session_alive": True, "code_slots_left": 0},
            {"ok": False, "cmd": "try", "id": "yielded", "status": "yielding", "exact": False,
             "reason": "queue requested card", "session_alive": True, "code_slots_left": 0},
        ]
        ledger.write_text("\n".join(json.dumps(r) for r in rows) + "\n")
        live.update_top20(ledger, top20, session_label="rapid-refuse")
        text = top20.read_text()
        self.assertIn("**Total tries:** 3 (exact=0, duplicates=0, wrong=0, refused=3)", text)
        self.assertIn("**Code slots left:** 0", text)

        # #1355: simultaneous refreshes never collide on a shared .part path and always reflect latest ledger.
        def refresh(idx):
            live.update_top20(ledger, top20, session_label=f"rapid-r{idx}")
            return top20.read_text()

        with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
            results = list(pool.map(refresh, range(24)))
        self.assertEqual(len(results), 24)
        self.assertTrue(all("refused=3" in body for body in results))
        # Append a newer exact try and confirm concurrent refreshes converge cleanly with no leftover .tmp files.
        with ledger.open("a") as f:
            f.write(json.dumps({
                "ok": True, "cmd": "try", "id": "winner", "change": "order=abcd1234",
                "phase": "prefill", "prefix": 0, "rows": 1024, "status": "ok", "exact": True,
                "med_ms": 240.0, "control_ms": 255.0, "delta_pct": 5.88, "compute_delta_pct": 5.9,
                "drift_pct": 0.1, "signature": "eeee111122223333", "effective_tries_per_hour": 500.0,
                "code_slots_left": 10,
            }) + "\n")
        with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
            list(pool.map(refresh, range(16)))
        final = top20.read_text()
        self.assertIn("`winner`", final)
        self.assertIn("**Total tries:** 4 (exact=1, duplicates=0, wrong=0, refused=3)", final)
        self.assertEqual(list(self.temp.glob("*.tmp")), [])

    def test_per_part_format_options_and_bf16_live_defaults(self):
        import argparse
        # Live sessions default to explicit BF16 (experts=file, zero silent FP8-V2, #1379).
        p = argparse.ArgumentParser()
        formats.add_args(p, live=True)
        ns = p.parse_args([])
        spec = formats.extract(ns, "nano", direct_models=plans.DIRECT, live=True)
        self.assertEqual(spec, {"precision": "bf16"})
        self.assertEqual(formats.render(spec), "precision=bf16\n")
        self.assertFalse(formats.allows_chain(spec))

        # Per-part overrides work cleanly without silent auto-FP8.
        ns = p.parse_args(["--experts", "file", "--dense", "fp8", "--index", "bf16", "--bf16-join", "0"])
        spec = formats.extract(ns, "nano", direct_models=plans.DIRECT, live=True)
        self.assertEqual(spec, {"bf16-join": "0", "dense": "fp8", "experts": "file", "index": "bf16"})
        self.assertFalse(formats.allows_chain(spec))

        ns = p.parse_args(["--experts", "fp8-v2", "--target-head", "fp8", "--index", "fp8"])
        spec = formats.extract(ns, "nano", direct_models=plans.DIRECT, live=True)
        self.assertEqual(spec, {"experts": "fp8-v2", "index": "fp8", "target-head": "fp8"})
        self.assertTrue(formats.allows_chain(spec))

        ns = p.parse_args(["--full-fp8", "--mixers-bf16", "0, 1, 2"])
        spec = formats.extract(ns, "nano", direct_models=plans.DIRECT, live=True)
        self.assertEqual(spec, {"full-fp8": "1", "mixers-bf16": "0,1,2"})
        self.assertTrue(formats.allows_chain(spec))

        ns = p.parse_args(["--precision", "auto"])
        spec = formats.extract(ns, "nano", direct_models=plans.DIRECT, live=True)
        self.assertEqual(spec, {"precision": "auto"})
        self.assertFalse(formats.allows_chain(spec))

        # A named part wins over the precision preset, using the serving rules.
        ns = p.parse_args(["--precision", "bf16", "--experts", "fp8", "--attention", "fp8", "--latent", "bf16"])
        spec = formats.extract(ns, "nano", direct_models=plans.DIRECT, live=False)
        self.assertTrue(formats.allows_chain(spec))
        self.assertEqual(spec, {"precision": "bf16", "experts": "fp8-v2", "attention": "fp8", "latent": "bf16"})

        # Contradictions, drafter flags, lbf16-trunk, and non-NemoChonk FP8 flags are refused off card.
        for bad_args, model in [
            (["--precision", "lbf16"], "nano"),
            (["--lbf16-trunk", "1"], "nano"),
            (["--lbf16-trunk", "speed"], "nano"),
            (["--draft-head", "full-fp8"], "nano"),
            (["--drafter-layers", "fp8"], "nano"),
            (["--drafter-experts", "fp8-v2"], "nano"),
            (["--lbf16-drafter", "1"], "nano"),
            (["--experts", "fp8-v2", "--bf16-join", "1"], "nano"),
            (["--lbf16-head", "1", "--dense", "fp8"], "nano"),
            (["--mixers-bf16", "0,1"], "nano"),
            (["--v2-hbm", "compact", "--experts", "file"], "nano"),
            (["--v2-hbm", "compact", "--stages", "decode"], "nano"),
            (["--precision", "fp8"], "gemma4"),
            (["--experts", "fp8-v2"], "gemma4"),
            (["--index", "bf16"], "qwen3"),
        ]:
            with self.assertRaises(ValueError, msg=f"expected refusal for {model} {bad_args}"):
                formats.extract(p.parse_args(bad_args), model, direct_models=plans.DIRECT, live=False)

        # Batch `plan` writes pinned bundle/formats when specified and suppresses chain candidates on BF16.
        out_bf16 = self.temp / "plan-bf16"
        stdout = run("plan", "prefill", "--model", "nano", "--precision", "bf16", "--index", "bf16", "--count", "4", "--out", out_bf16)
        self.assertIn("precision=bf16", stdout)
        self.assertIn("index=bf16", stdout)
        self.assertEqual((out_bf16 / "formats").read_text(), "index=bf16\nprecision=bf16\n")
        plan_lines = (out_bf16 / "round-001/plan").read_text().splitlines()
        self.assertFalse(any(line.startswith("chain\t") for line in plan_lines))

        # Batch `plan` without format flags writes no bundle/formats (engine default compatibility).
        out_default = self.temp / "plan-default"
        run("plan", "prefill", "--model", "nano", "--count", "4", "--out", out_default)
        self.assertFalse((out_default / "formats").exists())

        # CLI refuses drafter flags and single-card FP8 flags cleanly.
        err = run("plan", "prefill", "--model", "nano", "--draft-head", "full-fp8", success=False)
        self.assertIn("without a drafter", err)
        err = run("plan", "prefill", "--model", "gemma4", "--experts", "fp8-v2", success=False)
        self.assertIn("BF16 weights", err)

    def test_gaudi2_facts_doc_and_cli_concurrent_append(self):
        import concurrent.futures
        # Tracked docs/gaudi2-facts.md parses cleanly with required fields and enforces no verified evidence-D guesses.
        doc = facts.default_path(TOOLS.parent)
        self.assertTrue(doc.is_file())
        entries = facts.load_entries(doc)
        self.assertGreaterEqual(len(entries), 15)
        ids = [e["num"] for e in entries]
        self.assertEqual(ids, list(range(1, len(entries) + 1)))
        for e in entries:
            for field in ("category", "state", "evidence", "date", "fact", "what_to_do", "numbers", "source"):
                self.assertTrue(e.get(field), f"{e['id']} missing {field}")
            self.assertIn(e["state"], facts.STATES)
            self.assertIn(e["evidence"], facts.EVIDENCE)
            self.assertFalse(e["state"] == "verified" and e["evidence"] == "D", f"{e['id']} verified with evidence D")
        # #1321 4-deep loop entry is verified with Tier-A multi-card proof.
        loop_entries = [e for e in entries if "#1321" in e["title"] or "#1321" in e["source"]]
        self.assertTrue(loop_entries and all(e["state"] == "verified" and e["evidence"] == "A" for e in loop_entries))

        # CLI reads, filters, and formats startup banner cleanly.
        full = run("facts")
        self.assertIn("[G2-001]", full)
        recent = run("facts", "--recent", "3")
        self.assertEqual(len(recent.strip().splitlines()), 3)
        for state in facts.STATES:
            with self.subTest(state=state):
                filtered = json.loads(run("facts", "--state", state, "--json"))
                self.assertEqual(filtered, [e for e in entries if e["state"] == state])
        banner = facts.startup_banner(doc, recent=3)
        self.assertIn(str(doc), banner)
        self.assertIn(entries[-1]["id"], banner)

        # CLI add validates rules (rejecting verified + evidence D) and appends safely.
        import stat
        scratch = self.temp / "facts.md"
        err = run("facts", "add", "--path", scratch, "--title", "Guess", "--fact", "Maybe",
                  "--guidance", "Wait", "--numbers", "none", "--evidence", "D", "--source", "guess",
                  "--state", "verified", success=False)
        self.assertIn("evidence D", err)
        sus = run("facts", "add", "--path", scratch, "--title", "Hypothesis", "--fact", "Maybe",
                  "--guidance", "Verify first", "--numbers", "none", "--evidence", "D", "--source", "issue",
                  "--state", "suspected", "--category", "tpc-isa", "--date", "2026-12-30")
        self.assertIn("[G2-001]", sus)
        self.assertEqual(stat.S_IMODE(scratch.stat().st_mode), 0o644)
        scratch.chmod(0o640)
        suspected = json.loads(run("facts", "--path", scratch, "--state", "suspected", "--json"))
        self.assertEqual([e["id"] for e in suspected], ["G2-001"])
        added = run("facts", "add", "--path", scratch, "--title", "Measured rule", "--fact", "Real fact",
                    "--guidance", "Do X", "--numbers", "+3.2%", "--evidence", "A", "--source", "run-1",
                    "--state", "verified", "--category", "scheduling", "--date", "2026-12-30")
        self.assertIn("[G2-002]", added)
        self.assertEqual(stat.S_IMODE(scratch.stat().st_mode), 0o640)
        scratch.chmod(0o644)

        # Concurrent writes from separate processes with distinct TMPDIR values serialize via destination-scoped lock.
        cross = self.temp / "cross-tmpdir-facts.md"
        cross.write_text("# Gaudi 2 (HL-225) Living Hardware Facts\n\n---\n", encoding="utf-8")
        cross.chmod(0o644)
        procs = []
        for idx in range(4):
            td = self.temp / f"tmp-{idx}"
            td.mkdir()
            env = {**os.environ, "TMPDIR": str(td)}
            procs.append(subprocess.Popen(
                [sys.executable, str(TOOLS / "rapid"), "facts", "add", "--path", str(cross),
                 "--title", f"Cross proc {idx}", "--fact", f"Fact {idx}", "--guidance", f"Rule {idx}",
                 "--numbers", f"{idx} ms", "--evidence", "A", "--source", f"issue #{idx + 1}",
                 "--state", "verified", "--category", "hardware", "--date", "2026-12-30"],
                stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=env,
            ))
        outs = [p.communicate() for p in procs]
        for idx, (p, (out, err_out)) in enumerate(zip(procs, outs)):
            self.assertEqual(p.returncode, 0, f"proc {idx} failed: {err_out}")
        cross_entries = facts.load_entries(cross)
        self.assertEqual([e["num"] for e in cross_entries], [1, 2, 3, 4])
        self.assertEqual(stat.S_IMODE(cross.stat().st_mode), 0o644)

        # Concurrent writes from 8 threads never corrupt or duplicate IDs.
        def write_one(i):
            return facts.append_entry(
                scratch,
                title=f"Concurrent fact {i}",
                fact=f"Fact {i}",
                guidance=f"Rule {i}",
                numbers=f"{i} ms",
                evidence="A",
                source=f"run-{i}",
                state="verified",
                category="compiler",
                when="2026-12-30",
            )

        with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
            written = list(pool.map(write_one, range(24)))
        self.assertEqual(len(written), 24)
        parsed = facts.load_entries(scratch)
        self.assertEqual(len(parsed), 26)
        self.assertEqual([e["num"] for e in parsed], list(range(1, 27)))
        # Exercise every filter even when the tracked guide has only verified entries.
        run("facts", "add", "--path", scratch, "--title", "Rejected hypothesis", "--fact", "Guess",
            "--guidance", "Keep the control", "--numbers", "none", "--evidence", "D",
            "--source", "counterexample", "--state", "disproved")
        for state, expected in (("suspected", [1]), ("verified", list(range(2, 27))), ("disproved", [27])):
            with self.subTest(scratch_state=state):
                filtered = json.loads(run("facts", "--path", scratch, "--state", state, "--json"))
                self.assertEqual([e["num"] for e in filtered], expected)
        self.assertEqual(list(self.temp.glob("*.tmp")), [])

    def test_live_kernel_provenance_recorded_in_reply_and_ledger(self):
        import concurrent.futures
        import socket
        import threading

        code = b"P" * 256
        obj_bytes = elf(code=code)
        obj_path = self.temp / "precompiled.o"
        obj_path.write_bytes(obj_bytes)
        expected_pin = hashlib.sha384(code).hexdigest()
        expected_obj_sha = hashlib.sha256(obj_bytes).hexdigest()

        # Precompiled .o descriptor carries object_sha256 and exact .text byte size (#1406).
        pre = live.precompiled_kernel("nc_relu2_gaudi2.o", obj_path)
        self.assertEqual(pre["pin"], expected_pin)
        self.assertEqual(pre["object_sha256"], expected_obj_sha)
        self.assertEqual(pre["text_bytes"], 256)

        # Compiled .c descriptor records source, source_sha256, object_sha256, text_bytes, and defines.
        fake_cc = self.temp / "fake-cc.py"
        fake_cc.write_text(
            "#!/usr/bin/env python3\n"
            "import pathlib, sys\n"
            f"pathlib.Path(sys.argv[2]).write_bytes({obj_bytes!r})\n"
        )
        fake_cc.chmod(0o755)
        edit_c = self.temp / "edit.c"
        edit_bytes = b"void main(void) { /* edited */ }\n"
        edit_c.write_bytes(edit_bytes)
        cache_dir = self.temp / "kcache"
        compiled = live.compile_kernel(
            TOOLS.parent, "HEAD", "nc_relu2_gaudi2.o", edit_c, cache_dir,
            compiler=fake_cc, defines=["-DUNROLL=2"],
        )
        self.assertEqual(compiled["source"], str(edit_c.resolve()))
        self.assertEqual(compiled["source_sha256"], hashlib.sha256(edit_bytes).hexdigest())
        self.assertEqual(compiled["pin"], expected_pin)
        self.assertEqual(compiled["object_sha256"], expected_obj_sha)
        self.assertEqual(compiled["text_bytes"], 256)
        self.assertEqual(compiled["defines"], ["-DUNROLL=2"])

        # Wire request strips client-only metadata without mutating the original request.
        req = live.build_try_request("k-prov", kernel_specs=[compiled])
        wire = live.wire_request(req)
        self.assertEqual(wire["kernels"], [{"target": "nc_relu2_gaudi2.o", "path": compiled["path"], "pin": expected_pin}])
        self.assertIn("source", req["kernels"][0])

        # enrich_ledger_entry attaches structured kernels and order provenance (even on refused tries).
        refused = live.enrich_ledger_entry({"ok": False, "cmd": "try", "id": "k-prov", "status": "refused"}, req)
        self.assertEqual(refused["kernels"], [{
            "target": "nc_relu2_gaudi2.o",
            "object": compiled["path"],
            "object_sha256": expected_obj_sha,
            "text_sha384": expected_pin,
            "text_bytes": 256,
            "source": str(edit_c.resolve()),
            "source_sha256": hashlib.sha256(edit_bytes).hexdigest(),
            "defines": ["-DUNROLL=2"],
        }])

        # End-to-end live try over a local Unix socket keeps wire payload minimal and returns enriched kernels.
        sock_path = self.temp / "prov.sock"
        wire_seen = []
        done = threading.Event()

        def serve():
            srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            srv.bind(str(sock_path))
            srv.listen(2)
            srv.settimeout(5.0)
            try:
                conn, _ = srv.accept()
                with conn:
                    raw = conn.recv(65536).decode("utf-8").strip()
                    wire_seen.append(json.loads(raw))
                    rep = {"ok": True, "cmd": "try", "id": "k-pre", "status": "ok", "exact": True,
                           "med_ms": 200.0, "control_ms": 210.0, "delta_pct": 4.76}
                    conn.sendall((json.dumps(rep) + "\n").encode("utf-8"))
            finally:
                done.set()
                srv.close()

        t = threading.Thread(target=serve, daemon=True)
        t.start()
        for _ in range(50):
            if sock_path.exists():
                break
            time.sleep(0.02)
        out = json.loads(run("live", "try", sock_path, "--id", "k-pre", "--kernel", f"nc_relu2_gaudi2.o:{obj_path}"))
        t.join(timeout=3.0)
        self.assertEqual(wire_seen[0]["kernels"], [{
            "target": "nc_relu2_gaudi2.o",
            "path": str(obj_path.resolve()),
            "pin": expected_pin,
        }])
        self.assertEqual(out["kernels"], [{
            "target": "nc_relu2_gaudi2.o",
            "object": str(obj_path.resolve()),
            "object_sha256": expected_obj_sha,
            "text_sha384": expected_pin,
            "text_bytes": 256,
        }])

        # Concurrent append_ledger writes stay valid JSON lines.
        ledger = self.temp / "concurrent-ledger.jsonl"
        with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool:
            list(pool.map(lambda i: live.append_ledger(ledger, {"seq": i, "kernels": out["kernels"]}), range(24)))
        rows = [json.loads(line) for line in ledger.read_text().splitlines()]
        self.assertEqual(sorted(r["seq"] for r in rows), list(range(24)))

    def test_live_check_audits_assembly_spills_loop_depth_text_size_and_small_vlm(self):
        # 1) Pure assembly audit: VLM imm vs reg ops (#1447), auto_inc modifier ignored, set_indx, nop, 4-deep loop (#1321), Small-VLM.
        sample_asm = """
        .text
        main:
            set_indx I0, b11111, 0x0
            st_l_v 0x200, V1
            ld_l_v V2, 0x400
            st_l_v auto_inc=1 %S14, %V0
            ld_l_v %V0, %S0
            nop
            loop S0, S1, 1, .L1
                loop S2, S3, 1, .L2
                    loop S4, S5, 1, .L3
                        loop S6, S7, 1, .L4
                            jmpr .L3, SP15
                            set_indx I1, b00001, 0x40
                        .L4:
                    .L3:
                .L2:
            .L1:
            halt
        """
        stats = live.analyze_assembly(sample_asm, "error: Detect Small VLM size usage: only 16384 is available")
        self.assertEqual((stats["st_l_v"], stats["ld_l_v"], stats["vlm_ops"]), (2, 2, 4))
        self.assertEqual((stats["vlm_imm_ops"], stats["vlm_reg_ops"]), (2, 2))
        self.assertEqual((stats["set_indx"], stats["nops"]), (2, 1))
        self.assertEqual(stats["max_loop_depth"], 4)
        self.assertTrue(stats["loop_latch_jump"])
        self.assertEqual(stats["max_vlm_imm_offset"], 0x400)
        self.assertTrue(stats["small_vlm_error"])

        # Register-addressed st_l_v auto_inc=1 %S14, %V0 alone reports NO bogus offset 1 and NO false spill label (#1447).
        reg_only = live.analyze_assembly("main:\n st_l_v auto_inc=1 %S14, %V0\n ld_l_v %V0, %S0\n halt\n")
        self.assertEqual((reg_only["st_l_v"], reg_only["ld_l_v"], reg_only["vlm_imm_ops"], reg_only["vlm_reg_ops"]), (1, 1, 0, 2))
        self.assertIsNone(reg_only["max_vlm_imm_offset"])

        # 2) --save-asm refuses single-file path for multiple kernels and disambiguates repeated targets (#1446).
        with self.assertRaisesRegex(ValueError, "single file"):
            live.resolve_asm_save_paths(["a_gaudi2.o", "b_gaudi2.o"], self.temp / "out.s")
        dir_paths = live.resolve_asm_save_paths(["a_gaudi2.o", "a_gaudi2.o", "b_gaudi2.o"], self.temp / "asmdir")
        self.assertEqual([p.name for p in dir_paths], ["a_gaudi2-1.s", "a_gaudi2-2.s", "b_gaudi2.s"])

        # 3) Shared ELF .text discovery handles SHT_NOBITS (.bss) whose extent exceeds file size (#1448).
        code = b"Q" * 128
        names = b"\0.text\0.bss\0.shstrtab\0"
        table = (112 + len(code) + 15) & ~15
        head = struct.pack("<16sHHIQQQIHHHHHH", b"\x7fELF\x02\x01\x01" + bytes(9), 1, 0, 1, 0, 0, table, 0, 64, 0, 0, 64, 4, 3)
        sh = [
            struct.pack("<IIQQQQIIQQ", 0, 0, 0, 0, 0, 0, 0, 0, 0, 0),
            struct.pack("<IIQQQQIIQQ", 1, 1, 6, 0, 112, len(code), 0, 0, 32, 0),
            struct.pack("<IIQQQQIIQQ", 7, 8, 3, 0, 112 + len(code), 8192, 0, 0, 64, 0),  # SHT_NOBITS .bss
            struct.pack("<IIQQQQIIQQ", 12, 3, 0, 0, 64, len(names), 0, 0, 1, 0),
        ]
        nobits_elf = head + names.ljust(48, b"\0") + code + b"\0" * (table - 112 - len(code)) + b"".join(sh)
        self.assertEqual(len(plans.elf_text_section(nobits_elf)), 128)
        self.assertEqual(len(plans.machine_text(nobits_elf)), 128)

        # 4) End-to-end check_kernel with a mock compiler helper: clean pass, over-64KiB failure, Small-VLM failure, SHT_NOBITS.
        mock_cc = self.temp / "mock-compile.py"
        mock_cc.write_text(
            "#!/usr/bin/env python3\n"
            "import os, struct, sys\n"
            "from pathlib import Path\n"
            "src_dir, out_path = Path(sys.argv[1]), Path(sys.argv[2])\n"
            "cmd = sys.argv[3:]\n"
            "mode = os.environ.get('MOCK_MODE', 'ok')\n"
            "if '-S' in cmd:\n"
            "    if mode == 'small_vlm':\n"
            "        print('fatal error: Detect Small VLM size usage: only 16384 is available')\n"
            "        sys.exit(1)\n"
            "    if mode == 'loop4':\n"
            "        Path(out_path).write_text('main:\\n loop S0,S1,1,.L1\\n loop S2,S3,1,.L2\\n loop S4,S5,1,.L3\\n loop S6,S7,1,.L4\\n st_l_v 0x80, %V0\\n .L4:\\n .L3:\\n .L2:\\n .L1:\\n')\n"
            "    else:\n"
            "        Path(out_path).write_text('main:\\n set_indx I0, b11111, 0\\n nop\\n halt\\n')\n"
            "    sys.exit(0)\n"
            "code_len = 66432 if mode == 'big' else 128\n"
            "code = b'Z' * code_len\n"
            "names = b'\\0.text\\0.bss\\0.shstrtab\\0'\n"
            "table = (112 + len(code) + 15) & ~15\n"
            "head = struct.pack('<16sHHIQQQIHHHHHH', b'\\x7fELF\\x02\\x01\\x01'+bytes(9), 1, 0, 1, 0, 0, table, 0, 64, 0, 0, 64, 4, 3)\n"
            "sh = [struct.pack('<IIQQQQIIQQ', 0, 0, 0, 0, 0, 0, 0, 0, 0, 0),\n"
            "      struct.pack('<IIQQQQIIQQ', 1, 1, 6, 0, 112, len(code), 0, 0, 32, 0),\n"
            "      struct.pack('<IIQQQQIIQQ', 7, 8, 3, 0, 112 + len(code), 8192, 0, 0, 64, 0),\n"
            "      struct.pack('<IIQQQQIIQQ', 12, 3, 0, 0, 64, len(names), 0, 0, 1, 0)]\n"
            "blob = head + names.ljust(48, b'\\0') + code + b'\\0'*(table - 112 - len(code)) + b''.join(sh)\n"
            "Path(out_path).write_bytes(blob)\n",
            encoding="utf-8",
        )
        mock_cc.chmod(0o755)
        src = self.temp / "edit.c"
        src.write_text("void main(void) {}\n")
        asm_save = self.temp / "saved-asm"
        with patch.dict(os.environ, {"MOCK_MODE": "ok"}):
            rep = live.check_kernel(TOOLS.parent, "HEAD", "nc_relu2_gaudi2.o", src, compiler=mock_cc, save_asm=asm_save)
        self.assertTrue(rep["ok"])
        self.assertEqual((rep["text_bytes"], rep["text_headroom_bytes"], rep["text_over_bytes"]), (128, 65408, 0))
        self.assertEqual((rep["set_indx"], rep["nops"], rep["vlm_ops"]), (1, 1, 0))
        self.assertTrue((asm_save / "nc_relu2_gaudi2.s").is_file())
        self.assertIn("[OK] nc_relu2_gaudi2.o", live.format_check_report(rep))

        with patch.dict(os.environ, {"MOCK_MODE": "loop4"}):
            rep4 = live.check_kernel(TOOLS.parent, "HEAD", "nc_relu2_gaudi2.o", src, compiler=mock_cc)
        self.assertTrue(rep4["ok"])
        self.assertEqual(rep4["max_loop_depth"], 4)
        self.assertEqual(rep4["max_vlm_imm_offset"], 0x80)
        self.assertTrue(any("#1321" in w for w in rep4["warnings"]))
        self.assertFalse(any("VRF spills" in w for w in rep4["warnings"]))

        with patch.dict(os.environ, {"MOCK_MODE": "big"}):
            rep_big = live.check_kernel(TOOLS.parent, "HEAD", "nc_relu2_gaudi2.o", src, compiler=mock_cc)
        self.assertFalse(rep_big["ok"])
        self.assertEqual((rep_big["text_bytes"], rep_big["text_over_bytes"]), (66432, 896))
        self.assertIn("66,432 bytes (896 bytes over", " ".join(rep_big["errors"]))

        with patch.dict(os.environ, {"MOCK_MODE": "small_vlm"}):
            rep_vlm = live.check_kernel(TOOLS.parent, "HEAD", "nc_relu2_gaudi2.o", src, compiler=mock_cc)
        self.assertFalse(rep_vlm["ok"])
        self.assertTrue(rep_vlm["small_vlm_error"])
        self.assertTrue(any("16,384 B" in e for e in rep_vlm["errors"]))

        # CLI refuses --save-asm file.s with two kernels before running any compiler (#1446).
        cli_err = run("live", "check", f"nc_relu2_gaudi2.o:{src}", f"dsa_idx_stream_score_gaudi2.o:{src}",
                      "--save-asm", self.temp / "single.s", "--engine", "HEAD", success=False)
        self.assertIn("single file", cli_err)

    def test_promote_pin_scanner_exact_sites_and_catalog_integrity(self):
        # 1. Real repository catalog integrity check (#1452).
        real_scan = promote.scan_engine_pins(TOOLS.parent)
        self.assertEqual(real_scan["ambiguous_consts"], [])

        # Verify zero pin literal spans across the checked-in catalog are bound to >1 distinct object.
        span_owners = {}
        for obj, sites in real_scan["obj_to_sites"].items():
            for site in sites:
                key = (site["file"], site["start"], site["end"])
                span_owners.setdefault(key, set()).add(obj)
        shared_spans = {k: sorted(v) for k, v in span_owners.items() if len(v) > 1}
        self.assertEqual(shared_spans, {})

        # Every object of the manifest is tied to exactly one digest (#1501).
        listed, _ = promote.parse_direct_sources(TOOLS.parent)
        self.assertEqual({o: real_scan["obj_to_pins"].get(o) for o in listed
                          if len(real_scan["obj_to_pins"].get(o, ())) != 1}, {})
        # No pin that the scan leaves open stands in the way of a target.
        def refused(target):
            try:
                promote.refuse_uncertain_pins(real_scan, [target])
            except ValueError:
                return True
        self.assertEqual([o for o in listed if refused(o)], [])
        # The digest of the Qwen4 token graph is known, and the order on record still gives its value (#1513). When this
        # fails, the graph or the form of its check changed: update sequences.py with the calls that `visits` returns.
        self.assertEqual([(d["file"], d["const"]) for d in real_scan["sequence_digests"]], list(sequences.RECORDED))
        self.assertEqual(real_scan["unrecognized_sequences"], [])
        self.assertEqual(sum(map(len, sequences.RECORDED.values())), 600)
        inside = real_scan["sequence_digests"][0]["members"]
        self.assertIsNotNone(inside)
        outside = ["moe_act_fp8_gaudi2.o", "direct_embedp_gaudi2.o", "qsa_pack_gaudi2.o", "ga_rmsnorm_gaudi2.o"]
        self.assertFalse(set(inside) & set(outside))
        known = self.recorded(real_scan)
        self.assertEqual(sequences.reviews(real_scan, outside, known), [])
        # One kernel that the file names and one that it does not. Each is named, and only its own pins are planned.
        for target in ("direct_wave_plan_gaudi2.o", "hc_mix_gaudi2.o"):
            review, = sequences.reviews(real_scan, [target, *outside], known)
            self.assertEqual((review["const"], review["targets"], review["members_proven"]), ("VISITS", [target], True))
            planned = promote.plan_pin_edits(TOOLS.parent, real_scan, {target: "f" * 96})
            self.assertEqual([(e["file"], e["start"]) for e in planned],
                             [(s["file"], s["start"]) for s in real_scan["obj_to_sites"][target]])
            self.assertNotIn(review["digest"], {e["old_pin"] for e in planned})
        # The two forms of #1501, compared with the text around each site instead of a digest here.
        def around(target, name):
            sites = [s for s in real_scan["obj_to_sites"][target] if s["file"].endswith(name)]
            self.assertEqual(len(sites), 1, target)
            text = (TOOLS.parent / sites[0]["file"]).read_text()
            return text[:sites[0]["start"]], text[sites[0]["end"]:]
        first, _ = around("direct_shortlist1_gaudi2.o", "qwen4/direct/shortlist.rs")
        second, after = around("direct_shortlist2_gaudi2.o", "qwen4/direct/shortlist.rs")
        self.assertRegex(first, r"const TEXT_PINS: [^=]*= \[\s*super::abi::pin\($")
        self.assertRegex(second[len(first):], r'^"[0-9a-f]{96}"\),\s*super::abi::pin\($')
        self.assertRegex(after, r"^\),\s*\];")
        for target in ("attn_softmax16i_gaudi2.o", "attn128_combinex_gaudi2.o"):
            before, after = around(target, "direct_pages/bench.rs")
            spec = re.findall(r"let (\w+) = KernelSpec \{", before)[-1]
            self.assertRegex(after, rf'^[^;]*;\s*let \w+ = admit_object\("{re.escape(target)}", {spec},')

        # Verify Qwen4 in_place.rs SOFTMAX_TEXT vs PACK_TEXT and direct_experts/group.rs COPY vs GROUP_TRIM.
        qsa_pack_pins = real_scan["obj_to_pins"].get("qsa_pack_gaudi2.o", [])
        qsa_soft_pins = real_scan["obj_to_pins"].get("qsa_flat_softmax_gaudi2.o", [])
        self.assertEqual(len(qsa_pack_pins), 1)
        self.assertEqual(len(qsa_soft_pins), 1)
        self.assertNotEqual(qsa_pack_pins, qsa_soft_pins)
        self.assertEqual(
            [s["kind"] for s in real_scan["obj_to_sites"]["qsa_pack_gaudi2.o"]],
            ["const-use:PACK_TEXT"],
        )
        self.assertEqual(
            [s["kind"] for s in real_scan["obj_to_sites"]["qsa_flat_softmax_gaudi2.o"]],
            ["const-use:SOFTMAX_TEXT"],
        )

        copy_pins = real_scan["obj_to_pins"].get("direct_rows_copy_gaudi2.o", [])
        trim_pins = real_scan["obj_to_pins"].get("direct_rows_group_trim_gaudi2.o", [])
        self.assertEqual(len(copy_pins), 1)
        self.assertEqual(len(trim_pins), 1)
        self.assertNotEqual(copy_pins, trim_pins)

        # Verify ga_rmsnorm_gaudi2.o is pinned across all 5 families.
        ga_sites = real_scan["obj_to_sites"].get("ga_rmsnorm_gaudi2.o", [])
        ga_fams = sorted({promote.family_for_engine_rel(s["engine_rel"]) for s in ga_sites})
        self.assertEqual(ga_fams, ["gemma4", "inkling2", "nemochonk", "qwen3", "qwen4"])

        # Preflight edit plan for one moved object in the real catalog touches ONLY its own sites;
        # all unmoved objects retain their exact pins.
        dummy_pin = "f" * 96
        planned = promote.plan_pin_edits(TOOLS.parent, real_scan, {"qsa_pack_gaudi2.o": dummy_pin})
        self.assertEqual(len(planned), len(real_scan["obj_to_sites"]["qsa_pack_gaudi2.o"]))
        self.assertTrue(all(e["target"] == "qsa_pack_gaudi2.o" for e in planned))
        planned_spans = {(e["file"], e["start"], e["end"]) for e in planned}
        for obj, sites in real_scan["obj_to_sites"].items():
            if obj == "qsa_pack_gaudi2.o":
                continue
            for site in sites:
                self.assertNotIn((site["file"], site["start"], site["end"]), planned_spans)

        # 2. Adjacent declaration, 3-tuple swap table, identical-pin sibling, and ambiguous-const regression (#1452).
        soft_pin = hashlib.sha384(b"soft" * 32).hexdigest()
        pack_pin = hashlib.sha384(b"pack" * 32).hexdigest()
        new_pack_pin = hashlib.sha384(b"pack-new" * 32).hexdigest()
        trim_pin = hashlib.sha384(b"trim" * 32).hexdigest()
        copy_pin = hashlib.sha384(b"copy" * 32).hexdigest()
        to_pin = hashlib.sha384(b"swap-to" * 32).hexdigest()
        shared_pin = hashlib.sha384(b"same-bytes" * 32).hexdigest()
        new_a_pin = hashlib.sha384(b"new-a" * 32).hexdigest()

        wt = self.temp / "wt-adj"
        (wt / "kernels/tpc").mkdir(parents=True)
        (wt / "gaudium/src/engine/qwen4/direct/multi").mkdir(parents=True)
        (wt / "gaudium/src/engine/direct_experts").mkdir(parents=True)
        src_pack = b"void main(void) { /* pack old */ }\n"
        src_a = b"void main(void) { /* a old */ }\n"
        (wt / "kernels/tpc/qsa_pack_gaudi2.c").write_bytes(src_pack)
        (wt / "kernels/tpc/a_gaudi2.c").write_bytes(src_a)
        (wt / "kernels/tpc/direct_sources.txt").write_text(
            "object qsa_pack_gaudi2.o qsa_pack_gaudi2.c\n"
            "object a_gaudi2.o a_gaudi2.c\n"
            f"source {hashlib.sha256(src_pack).hexdigest()} qsa_pack_gaudi2.c\n"
            f"source {hashlib.sha256(src_a).hexdigest()} a_gaudi2.c\n"
        )
        in_place_rs = wt / "gaudium/src/engine/qwen4/direct/multi/in_place.rs"
        in_place_rs.write_text(
            'const SOFTMAX: &str = "qsa_flat_softmax_gaudi2.o";\n'
            'const PACK: &str = "qsa_pack_gaudi2.o";\n'
            f'const SOFTMAX_TEXT: [u8; 48] = abi::pin("{soft_pin}");\n'
            f'const PACK_TEXT: [u8; 48] = abi::pin("{pack_pin}");\n'
            'fn f() {\n'
            '    let _ = program(SOFTMAX, SOFTMAX_TEXT);\n'
            '    let _ = program(PACK, PACK_TEXT);\n'
            '}\n'
        )
        group_rs = wt / "gaudium/src/engine/direct_experts/group.rs"
        group_rs.write_text(
            'const GROUP_TRIM: &str = "direct_rows_group_trim_gaudi2.o";\n'
            'const COPY: &str = "direct_rows_copy_gaudi2.o";\n'
            f'const GROUP_TRIM_TEXT_SHA384: [u8; 48] = pin("{trim_pin}");\n'
            'fn g() {\n'
            '    let _ = (GROUP_TRIM, GROUP_TRIM_TEXT_SHA384);\n'
            '    let _ = Program {\n'
            '        file: COPY,\n'
            f'        spec: KernelSpec {{ text_sha384: pin("{copy_pin}"), validate: |a| {{ let x = a; Ok(()) }} }},\n'
            '    };\n'
            f'    let _ = ("from_obj_gaudi2.o", "to_obj_gaudi2.o", pin("{to_pin}"));\n'
            f'    let _ = ("a_gaudi2.o", pin("{shared_pin}"));\n'
            f'    let _ = ("b_gaudi2.o", pin("{shared_pin}"));\n'
            '}\n'
        )

        scan = promote.scan_engine_pins(wt)
        self.assertEqual(scan["obj_to_pins"]["qsa_pack_gaudi2.o"], [pack_pin])
        self.assertEqual(scan["obj_to_pins"]["qsa_flat_softmax_gaudi2.o"], [soft_pin])
        self.assertEqual(scan["obj_to_pins"]["direct_rows_copy_gaudi2.o"], [copy_pin])
        self.assertEqual(scan["obj_to_pins"]["direct_rows_group_trim_gaudi2.o"], [trim_pin])
        self.assertNotIn("from_obj_gaudi2.o", scan["obj_to_pins"])
        self.assertEqual(scan["obj_to_pins"]["to_obj_gaudi2.o"], [to_pin])

        # Exact-site replacement updates only a_gaudi2.o and qsa_pack_gaudi2.o, keeping b_gaudi2.o and SOFTMAX_TEXT intact.
        edits = promote.plan_pin_edits(wt, scan, {"qsa_pack_gaudi2.o": new_pack_pin, "a_gaudi2.o": new_a_pin})
        promote._apply_pin_edits(wt, edits)
        self.assertIn(f'SOFTMAX_TEXT: [u8; 48] = abi::pin("{soft_pin}")', in_place_rs.read_text())
        self.assertIn(f'PACK_TEXT: [u8; 48] = abi::pin("{new_pack_pin}")', in_place_rs.read_text())
        group_after = group_rs.read_text()
        self.assertIn(f'("a_gaudi2.o", pin("{new_a_pin}"))', group_after)
        self.assertIn(f'("b_gaudi2.o", pin("{shared_pin}"))', group_after)
        self.assertIn(trim_pin, group_after)
        self.assertIn(copy_pin, group_after)

        # Ambiguous shared const causes preflight refusal before any file is written.
        ambig_rs = wt / "gaudium/src/engine/direct_experts/ambig.rs"
        ambig_pin = hashlib.sha384(b"ambig" * 32).hexdigest()
        ambig_rs.write_text(
            f'const SHARED_PIN: [u8; 48] = pin("{ambig_pin}");\n'
            'fn h() {\n'
            '    let _ = ("a_gaudi2.o", SHARED_PIN);\n'
            '    let _ = ("b_gaudi2.o", SHARED_PIN);\n'
            '}\n'
        )
        ambig_scan = promote.scan_engine_pins(wt)
        self.assertEqual(len(ambig_scan["ambiguous_consts"]), 1)
        with self.assertRaisesRegex(ValueError, "ambiguous pin constant SHARED_PIN"):
            promote.plan_pin_edits(wt, ambig_scan, {"a_gaudi2.o": new_pack_pin})
        ambig_rs.unlink()

        # Unrelated same-length filename array must NOT hijack a forwarded pin array (#1452). The one
        # function that receives it decides, and each stage gets its own edit site (#1501).
        s1_pin = hashlib.sha384(b"shortlist1" * 16).hexdigest()
        s2_pin = hashlib.sha384(b"shortlist2" * 16).hexdigest()
        shortlist_rs = wt / "gaudium/src/engine/qwen4/direct/shortlist.rs"
        shortlist_rs.write_text(
            'pub(super) const STAGE1_FILE: &str = "direct_shortlist1_gaudi2.o";\n'
            'pub(super) const STAGE2_FILE: &str = "direct_shortlist2_gaudi2.o";\n'
            'const UNRELATED: [&str; 2] = ["direct_rows_copy_gaudi2.o", "other_unused_gaudi2.o"];\n'
            'const TEXT_PINS: [[u8; 48]; 2] = [\n'
            f'    super::abi::pin("{s1_pin}"),\n'
            f'    super::abi::pin("{s2_pin}"),\n'
            '];\n'
            'fn programs_with_pins(rows: u64, text_pins: [[u8; 48]; 2]) {\n'
            '    let _ = S1_ABI.program(STAGE1_FILE, text_pins[0]);\n'
            '    let _ = S2_ABI.program(STAGE2_FILE, text_pins[1]);\n'
            '}\n'
            'fn auth() {\n'
            '    let _ = programs_with_pins(1, TEXT_PINS);\n'
            '}\n'
        )
        sl_scan = promote.scan_engine_pins(wt)
        self.assertEqual(sl_scan["obj_to_pins"]["direct_rows_copy_gaudi2.o"], [copy_pin])
        self.assertEqual(sl_scan["obj_to_pins"]["direct_shortlist1_gaudi2.o"], [s1_pin])
        self.assertEqual(sl_scan["obj_to_pins"]["direct_shortlist2_gaudi2.o"], [s2_pin])
        self.assertNotIn("other_unused_gaudi2.o", sl_scan["obj_to_pins"])
        planned = promote.plan_pin_edits(wt, sl_scan, {"direct_shortlist2_gaudi2.o": new_pack_pin})
        self.assertEqual([(e["old_pin"], e["file"]) for e in planned],
                         [(s2_pin, "gaudium/src/engine/qwen4/direct/shortlist.rs")])
        # Real checked-in catalog: both stages and the benchmark kernel plan exactly their own sites.
        for target in ("direct_shortlist1_gaudi2.o", "direct_shortlist2_gaudi2.o", "attn_softmax16i_gaudi2.o"):
            planned = promote.plan_pin_edits(TOOLS.parent, real_scan, {target: new_pack_pin})
            self.assertEqual([(e["file"], e["start"]) for e in planned],
                             [(s["file"], s["start"]) for s in real_scan["obj_to_sites"][target]])
        shortlist_rs.unlink()

        # Forwarded pin arrays fail closed across ALL shadowing/scoping patterns (#1452):
        # local `let` shadow, two-parameter helper, duplicate array arg, qualified `mod::`,
        # nested `self::`, `super::`, imported alias (`use ... as ...`), and unqualified ambiguity.
        hot_pin = hashlib.sha384(b"hot-copy" * 16).hexdigest()
        cold_pin = hashlib.sha384(b"cold-sum" * 16).hexdigest()
        two_arr_rs = wt / "gaudium/src/engine/qwen4/direct/two_arr.rs"
        for case_name, rust_src, targets_to_refuse in [
            (
                "local-let-shadow",
                f'const HOT_PINS: [[u8; 48]; 1] = [super::abi::pin("{hot_pin}")];\n'
                'fn build(pins: [[u8; 48]; 1]) { let _ = program("direct_rows_sum_gaudi2.o", pins[0]); }\n'
                'fn build_copy(pins: [[u8; 48]; 1]) { let _ = program("direct_rows_copy_gaudi2.o", pins[0]); }\n'
                'fn run_shadow() { let build = build_copy; build(HOT_PINS); }\n',
                ("direct_rows_copy_gaudi2.o", "direct_rows_sum_gaudi2.o"),
            ),
            (
                "two-param-forwarded",
                f'const HOT_PINS: [[u8; 48]; 1] = [super::abi::pin("{hot_pin}")];\n'
                f'const COLD_PINS: [[u8; 48]; 1] = [super::abi::pin("{cold_pin}")];\n'
                'fn both(hot: [[u8; 48]; 1], cold: [[u8; 48]; 1]) {\n'
                '    let _ = program("direct_rows_copy_gaudi2.o", hot[0]);\n'
                '    let _ = program("direct_rows_sum_gaudi2.o", cold[0]);\n'
                '}\n'
                'fn run_both() { both(HOT_PINS, COLD_PINS); }\n',
                ("direct_rows_copy_gaudi2.o", "direct_rows_sum_gaudi2.o"),
            ),
            (
                "qualified-mod",
                f'const HOT_PINS: [[u8; 48]; 1] = [super::abi::pin("{copy_pin}")];\n'
                'mod hot { pub fn build(pins: [[u8; 48]; 1]) { let _ = program("direct_rows_copy_gaudi2.o", pins[0]); } }\n'
                'mod cold { pub fn build(pins: [[u8; 48]; 1]) { let _ = program("direct_rows_sum_gaudi2.o", pins[0]); } }\n'
                'fn run_mods() { hot::build(HOT_PINS); }\n',
                ("direct_rows_copy_gaudi2.o", "direct_rows_sum_gaudi2.o"),
            ),
            (
                "nested-self",
                f'const TOP_PINS: [[u8; 48]; 1] = [super::abi::pin("{cold_pin}")];\n'
                'fn build(pins: [[u8; 48]; 1]) { let _ = program("direct_rows_sum_gaudi2.o", pins[0]); }\n'
                'mod hot {\n'
                f'    const HOT_PINS: [[u8; 48]; 1] = [super::super::abi::pin("{hot_pin}")];\n'
                '    fn build(pins: [[u8; 48]; 1]) { let _ = program("direct_rows_copy_gaudi2.o", pins[0]); }\n'
                '    fn run_hot() { self::build(HOT_PINS); }\n'
                '}\n'
                'fn run_top() { build(TOP_PINS); }\n',
                ("direct_rows_copy_gaudi2.o", "direct_rows_sum_gaudi2.o"),
            ),
            (
                "super-call",
                'fn build(pins: [[u8; 48]; 1]) { let _ = program("direct_rows_copy_gaudi2.o", pins[0]); }\n'
                'mod inner {\n'
                f'    const SUP_PINS: [[u8; 48]; 1] = [super::super::abi::pin("{copy_pin}")];\n'
                '    fn run_sup() { super::build(SUP_PINS); }\n'
                '}\n',
                ("direct_rows_copy_gaudi2.o",),
            ),
            (
                "imported-alias",
                'use hot::build as run_build;\n'
                f'const ALIAS_PINS: [[u8; 48]; 1] = [super::abi::pin("{copy_pin}")];\n'
                'mod hot { pub fn build(pins: [[u8; 48]; 1]) { let _ = program("direct_rows_copy_gaudi2.o", pins[0]); } }\n'
                'fn run_alias() { run_build(ALIAS_PINS); }\n',
                ("direct_rows_copy_gaudi2.o",),
            ),
        ]:
            with self.subTest(forwarded_case=case_name):
                two_arr_rs.write_text(rust_src)
                sc = promote.scan_engine_pins(wt)
                # Forwarded arrays are never misbound to any object.
                self.assertNotIn(hot_pin, sc["obj_to_pins"].get("direct_rows_sum_gaudi2.o", []))
                for tgt in targets_to_refuse:
                    with self.assertRaisesRegex(ValueError, "unresolved/forwarded pin|partial pin update"):
                        promote.plan_pin_edits(wt, sc, {tgt: new_pack_pin})

        # Unrecognized/unbound duplicate occurrence of a moved kernel's pin in a file without its name
        # MUST also be refused rather than leaving an unbound load site stale (#1452).
        two_arr_rs.write_text(
            f'const MYSTERY_PIN: [u8; 48] = super::abi::pin("{copy_pin}");\n'
        )
        ub_scan = promote.scan_engine_pins(wt)
        with self.assertRaisesRegex(ValueError, "refusing partial pin update"):
            promote.plan_pin_edits(wt, ub_scan, {"direct_rows_copy_gaudi2.o": new_pack_pin})

    def pin_tree(self, **files):
        """A worktree whose engine holds only these Rust files, and what the pin scan finds in it."""
        wt = Path(tempfile.mkdtemp(dir=self.temp))
        engine = wt / "gaudium/src/engine"
        engine.mkdir(parents=True)
        (wt / "kernels/tpc").mkdir(parents=True)
        (wt / "kernels/tpc/direct_sources.txt").write_text(
            "".join(f"object {o}_gaudi2.o {o}_gaudi2.c\n" for o in ("one", "two", "three")))
        for name, text in files.items():
            path = engine / f"{name}.rs"
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text)
        return wt, promote.scan_engine_pins(wt)

    def refuse_all(self, wt, scan, pins):
        """No pin is bound, and moving either object is refused before a write."""
        bound = {p for found in scan["obj_to_pins"].values() for p in found}
        self.assertFalse(bound & set(pins), scan["obj_to_pins"])
        for target in ("one_gaudi2.o", "two_gaudi2.o"):
            with self.assertRaisesRegex(ValueError, "refusing"):
                promote.plan_pin_edits(wt, scan, {target: "f" * 96})

    def test_promote_binds_a_pin_array_handed_to_one_function(self):
        p1, p2 = (hashlib.sha384(x).hexdigest() for x in (b"first", b"second"))
        good = (
            'pub(super) const A_FILE: &str = "one_gaudi2.o";\n'
            'pub(super) const B_FILE: &str = "two_gaudi2.o";\n'
            f'const PINS: [[u8; 48]; 2] = [\n    super::abi::pin("{p1}"),\n    super::abi::pin("{p2}"),\n];\n'
            'pub(super) fn build(\n    rows: u64,\n    pins: [[u8; 48]; 2],\n) -> Result<[Program; 2], String> {\n'
            '    macro_rules! pair { ($t:literal) => {{\n'
            '        const ABI: Signature = signature!(&[1], $t);\n'
            '        [\n'
            '            ABI.program(A_FILE, pins[0], |a, s| ABI.check(a, s)),\n'
            '            ABI.program(B_FILE, pins[1], |a, s| ABI.check(a, s)),\n'
            '        ]\n'
            '    }}; }\n'
            '    Ok(match rows { 1 => pair!(1), _ => pair!(2) })\n'
            '}\n'
            'impl Objects { fn check(&self) { let progs = build(1, PINS)?; } }\n'
            '#[cfg(test)]\nmod tests { fn t() { build(2, test_pins).unwrap(); } }\n'
        )
        one, two = "one_gaudi2.o", "two_gaudi2.o"

        wt, scan = self.pin_tree(pair=good)
        self.assertEqual(scan["obj_to_pins"], {one: [p1], two: [p2]})
        self.assertEqual(scan["unbound_pins"], [])
        # Only the site of the moved stage changes, and its neighbour keeps its pin.
        path = wt / "gaudium/src/engine/pair.rs"
        for target, old in ((one, p1), (two, p2)):
            promote._apply_pin_edits(wt, promote.plan_pin_edits(wt, scan, {target: "e" * 96}))
            self.assertEqual(path.read_text(), good.replace(old, "e" * 96))
            path.write_text(good)

        # Swapped digests or swapped indices bind as the engine would load them, never by position or name.
        swapped = good.replace(p1, "@").replace(p2, p1).replace("@", p2)
        for case in (swapped, good.replace("A_FILE, pins[0]", "A_FILE, pins[1]").replace("B_FILE, pins[1]", "B_FILE, pins[0]")):
            self.assertNotEqual(case, good)
            self.assertEqual(self.pin_tree(pair=case)[1]["obj_to_pins"], {one: [p2], two: [p1]})
        # A wrong digest at one stage stays there. The right one elsewhere in the engine does not count for it.
        wrong = "a" * 96
        _, scan = self.pin_tree(pair=good.replace(p2, wrong), other=f'fn f() {{ load("three_gaudi2.o", pin("{p2}")); }}\n')
        self.assertEqual(scan["obj_to_pins"], {one: [p1], two: [wrong], "three_gaudi2.o": [p2]})

        call = "build(1, PINS)"
        cases = dict(
            swapped_parameter=good.replace("rows: u64,\n    pins: [[u8; 48]; 2]", "pins: [[u8; 48]; 2],\n    rows: u64"),
            second_function=good + 'mod cold { fn build(rows: u64, pins: [[u8; 48]; 2]) { load("three_gaudi2.o", pins[0]); } }\n',
            local_variable=good.replace(f"let progs = {call}", f"let build = other; let progs = {call}"),
            imported_name=good + "use cold::build;\n",
            qualified_call=good.replace(call, "cold::" + call),
            method_call=good.replace(call, "self." + call),
            inner_module=good.replace("impl Objects {", "mod inner {"),
            block_glob=good.replace(f"let progs = {call}", f"use cold::*; let progs = {call}"),
            macro_call=good.replace(call, "build!(1, PINS)"),
            changed_on_the_way=good.replace(call, "build(1, turned(PINS))"),
            also_used_plainly=good + "fn g() { let copy = PINS; }\n",
            same_object_twice=good.replace("B_FILE, pins[1]", "A_FILE, pins[1]"),
            one_index_missing=good.replace("B_FILE, pins[1]", "B_FILE, OTHER"),
            one_index_for_both=good.replace("B_FILE, pins[1]", "B_FILE, pins[0]"),
            two_objects_for_an_index=good.replace("        ]\n", '            ABI.program("three_gaudi2.o", pins[0]),\n        ]\n'),
            variable_index=good.replace("A_FILE, pins[0]", "A_FILE, pins[i]"),
            shadowed_parameter=good.replace("    Ok(match", "    let pins = turned(pins);\n    Ok(match"),
            passed_on=good.replace("    Ok(match", "    again(pins);\n    Ok(match"),
            second_array=good.replace("rows: u64,", "rows: [[u8; 48]; 2],"),
            unknown_object=good.replace("A_FILE, pins[0]", "file, pins[0]"),
            another_length=good.replace("pins: [[u8; 48]; 2]", "pins: [[u8; 48]; 3]"),
            public_array=good.replace("const PINS", "pub(super) const PINS"),
            array_in_a_module=good.replace("const PINS", "mod inner { const PINS").replace("\n];\n", "\n]; }\n"),
            # The operand means what the function sees, not what this file declares under that name.
            import_hides_the_constant=good.replace("    macro_rules!", "    use super::alternate::A_FILE;\n    macro_rules!"),
            import_in_a_list=good.replace("    macro_rules!", "    use super::alternate::{\n        A_FILE\n    };\n    macro_rules!"),
            renamed_import=good.replace("    macro_rules!", "    use super::alternate::X as A_FILE;\n    macro_rules!"),
            import_at_the_macro_call=good.replace("1 => pair!(1)", "1 => { use super::alternate::A_FILE; pair!(1) }"),
            glob_import_in_the_function=good.replace("    macro_rules!", "    use super::alternate::*;\n    macro_rules!"),
            constant_in_the_function=good.replace("    macro_rules!", "    const A_FILE: &str = NAME;\n    macro_rules!"),
            same_constant_twice=good.replace("    macro_rules!", f'    const A_FILE: &str = "{one}";\n    macro_rules!'),
            static_in_the_function=good.replace("    macro_rules!", "    static A_FILE: &str = NAME;\n    macro_rules!"),
            import_from_a_macro=good + "macro_rules! hide { () => { use super::alternate::A_FILE; } }\n",
            constant_of_an_inner_module=good.replace(f'pub(super) const A_FILE: &str = "{one}";',
                                                     f'use super::alternate::A_FILE;\nmod inner {{ const A_FILE: &str = "{one}"; }}'),
            constant_by_path=good.replace("A_FILE, pins[0]", "alternate::A_FILE, pins[0]"),
            object_only_further_out=good.replace("ABI.program(A_FILE, pins[0]", "load(A_FILE, ABI.program(file, pins[0])"),
            pair_in_a_macro=good.replace("ABI.program(A_FILE", "swapped!(A_FILE"),
            # `r#name` is the same name as `name`.
            raw_import=good.replace("    macro_rules!", "    use super::alternate::r#A_FILE;\n    macro_rules!"),
            raw_constant=good.replace("    macro_rules!", "    const r#A_FILE: &str = NAME;\n    macro_rules!"),
            raw_inner_module=good.replace("impl Objects {", "mod r#inner {"),
            raw_qualified_call=good.replace(call, "cold::r#" + call),
            raw_method_call=good.replace(call, "self.r#" + call),
            raw_second_function=good + "mod cold { fn r#build(rows: u64) {} }\n",
            raw_shadowed_parameter=good.replace("    Ok(match", "    let r#pins = turned(pins);\n    Ok(match"),
            raw_use_of_the_array=good + "fn g() { let copy = r#PINS; }\n",
            disagreeing_functions=good + 'fn turn(pins: [[u8; 48]; 2]) { load(B_FILE, pins[0]); load(A_FILE, pins[1]); }\nfn h() { turn(PINS); }\n',
        )
        for name, text in cases.items():
            with self.subTest(name):
                self.assertNotEqual(text, good)
                self.refuse_all(*self.pin_tree(pair=text), (p1, p2))
        # Raw spellings of the right names read the same, and an edit still lands on its own site.
        raw = good.replace("A_FILE, pins[0]", "r#A_FILE, r#pins[0]").replace(call, "r#" + call)
        wt, scan = self.pin_tree(pair=raw)
        self.assertEqual(scan["obj_to_pins"], {one: [p1], two: [p2]})
        promote._apply_pin_edits(wt, promote.plan_pin_edits(wt, scan, {two: "e" * 96}))
        self.assertEqual((wt / "gaudium/src/engine/pair.rs").read_text(), raw.replace(p2, "e" * 96))
        # A child module can use the private array too.
        with self.subTest("used in another file"):
            self.refuse_all(*self.pin_tree(pair=good, child="use super::*;\nfn f() { cold(PINS); }\n"), (p1, p2))
        # An array of the same name in an unrelated file is another array.
        text = f'const PINS: [[u8; 48]; 1] = [pin("{wrong}")];\nfn f() {{ load("three_gaudi2.o", PINS[0]); }}\n'
        self.assertEqual(self.pin_tree(pair=good, other=text)[1]["obj_to_pins"],
                         {one: [p1], two: [p2], "three_gaudi2.o": [wrong]})

    def test_promote_binds_a_local_spec_by_the_object_it_admits(self):
        p1, p2 = (hashlib.sha384(x).hexdigest() for x in (b"first", b"second"))
        one, two = "one_gaudi2.o", "two_gaudi2.o"

        def part(file, name, pin):
            return (f'    let {name}_bytes = std::fs::read(dir.join("{file}"))\n'
                    f'        .map_err(|e| format!("read {file}: {{e}}"))?;\n'
                    f'    let spec_{name} = KernelSpec {{\n        text_sha384: crate::engine::direct_abi::pin(\n'
                    f'            "{pin}",\n        ),\n        scalar_words: 4,\n        validate: |_, _, _| Ok(()),\n    }};\n'
                    f'    let auth_{name} = admit_object("{file}", spec_{name}, &{name}_bytes, None)?;\n')
        good = ("fn bench(dir: &Path) {\n    use crate::engine::direct_abi::admit_object;\n"
                + part(one, "a", p1) + part(two, "b", p2) + "}\n")
        wt, scan = self.pin_tree(bench=good)
        self.assertEqual(scan["obj_to_pins"], {one: [p1], two: [p2]})
        self.assertEqual({s["kind"] for sites in scan["obj_to_sites"].values() for s in sites}, {"admit-spec"})
        promote._apply_pin_edits(wt, promote.plan_pin_edits(wt, scan, {one: "e" * 96}))
        self.assertEqual((wt / "gaudium/src/engine/bench.rs").read_text(), good.replace(p1, "e" * 96))

        # Swapped digests are found at the wrong object, and so is a pair of swapped specs.
        calls = [line for line in good.splitlines(True) if "= admit_object(" in line]
        late = "".join(line for line in good.splitlines(True) if line not in calls).removesuffix("}\n") + "".join(calls) + "}\n"
        self.assertEqual(self.pin_tree(bench=late)[1]["obj_to_pins"], {one: [p1], two: [p2]})
        for case in (good.replace(p1, "@").replace(p2, p1).replace("@", p2),
                     late.replace('.o", spec_a', "@").replace('.o", spec_b', '.o", spec_a').replace("@", '.o", spec_b')):
            self.assertNotIn(case, (good, late))
            self.assertEqual(self.pin_tree(bench=case)[1]["obj_to_pins"], {one: [p2], two: [p1]})
        # Imports from the real `std` change nothing, and the absolute path is `std` whatever is imported.
        for case in ("use std::{fmt, path::Path};\nuse ::std::io;\n" + good,
                     "use super::shim::std;\nuse super::other::*;\n" + good.replace("std::fs::read", "::std::fs::read"),
                     'const NOTE: &str = "std";\n' + good, good.replace("= admit_object(", "= r#admit_object("),
                     good.replace("&a_bytes", "&r#a_bytes")):
            self.assertEqual(self.pin_tree(bench=case)[1]["obj_to_pins"], {one: [p1], two: [p2]})
        # The file by constant and the call by its full path are the same form.
        named = ('const A_FILE: &str = "one_gaudi2.o";\n' + good.replace(f'join("{one}")', "join(A_FILE)")
                 .replace(f'admit_object("{one}"', "crate::engine::direct_abi::admit_object(A_FILE"))
        self.assertEqual(self.pin_tree(bench=named)[1]["obj_to_pins"], {one: [p1], two: [p2]})

        call = f'admit_object("{one}", spec_a, &a_bytes, None)?;\n'
        self.assertIn(call, good)
        cases = dict(
            bytes_of_another_object=good.replace("&a_bytes", "&b_bytes"),
            bytes_read_twice=good.replace(f"    let auth_a = {call}", f"    let a_bytes = other();\n    let auth_a = {call}"),
            bytes_named_only_in_an_error=good.replace(
                f'std::fs::read(dir.join("{one}"))\n        .map_err(|e| format!("read {one}: {{e}}"))?',
                f'std::fs::read(alternate).map_err(|e| std::io::Error::other(format!("{{}}: {{e}}", "{one}")))?'),
            bytes_named_only_in_expect=good.replace(
                f'std::fs::read(dir.join("{one}"))\n        .map_err(|e| format!("read {one}: {{e}}"))?',
                f'std::fs::read(alternate).expect("{one}")'),
            bytes_with_a_fallback=good.replace(f'read(dir.join("{one}"))', f'read(dir.join("{one}")).or_else(|_| std::fs::read(alternate))'),
            bytes_of_a_changed_path=good.replace(f'dir.join("{one}")', f'dir.join("{one}").with_file_name(alternate)'),
            bytes_of_a_chosen_path=good.replace(f'dir.join("{one}")', f'pick(alternate, "{one}")'),
            bytes_of_another_reader=good.replace(f'std::fs::read(dir.join("{one}"))', f'cold::read(dir.join("{one}"))'),
            bytes_changed=good.replace("let a_bytes", "let mut a_bytes").replace(f"    let auth_a = {call}", f"    a_bytes.clear();\n    let auth_a = {call}"),
            bytes_hidden_by_a_raw_name=good.replace(f"    let auth_a = {call}", f"    let r#a_bytes = other();\n    let auth_a = {call}"),
            bytes_hidden_by_a_pattern=good.replace(f"    let auth_a = {call}", f"    let (a_bytes, n) = other();\n    let auth_a = {call}"),
            bytes_of_an_inner_block=good.replace("    let a_bytes", "    {\n    let a_bytes").replace("    let spec_a", "    }\n    let spec_a"),
            bytes_of_two_objects=good.replace(f'read(dir.join("{one}"))', f'pick(dir.join("{one}"), dir.join("{two}"))'),
            bytes_from_elsewhere=good.replace(f'std::fs::read(dir.join("{one}"))', "cached()"),
            two_objects=good.replace(call, call + '    admit_object("three_gaudi2.o", spec_a, &a_bytes, None)?;\n'),
            spec_changed=good.replace(f"    let auth_a = {call}", f"    spec_a.text_sha384 = other();\n    let auth_a = {call}"),
            spec_reused=good.replace(call, call + "    launch(spec_a);\n"),
            spec_wrapped=good.replace("spec_a, &", "turned(spec_a), &"),
            another_function=good.replace(f"let auth_a = {call}", f"let auth_a = other({call[len('admit_object('):]}"),
            another_path=good.replace(f"let auth_a = {call}", f"let auth_a = cold::{call}"),
            method=good.replace(f"let auth_a = {call}", f"let auth_a = self.{call}"),
            unknown_name=good.replace(f'admit_object("{one}"', "admit_object(file"),
            never_admitted=good.replace(f"    let auth_a = {call}", ""),
        )
        for name, text in cases.items():
            with self.subTest(name):
                self.assertNotEqual(text, good)
                wt, scan = self.pin_tree(bench=text)
                self.assertNotIn(p1, [p for found in scan["obj_to_pins"].values() for p in found])
                with self.assertRaisesRegex(ValueError, "refusing"):
                    promote.plan_pin_edits(wt, scan, {one: "f" * 96})
        # A constant in the call or in the path is as uncertain as in a forwarded array.
        for name, text in dict(
                hidden=named.replace("    use crate", "    use super::alternate::A_FILE;\n    use crate", 1),
                hidden_in_the_block=named.replace("    let a_bytes", "    const A_FILE: &str = NAME;\n    let a_bytes"),
                hidden_path=good.replace(f'join("{one}")', "join(A_FILE)").replace(
                    "    use crate", "    use super::alternate::A_FILE;\n    use crate", 1)
                + f'const A_FILE: &str = "{one}";\n').items():
            with self.subTest(name):
                self.assertNotIn(text, (good, named))
                wt, scan = self.pin_tree(bench=text)
                self.assertNotIn(p1, [p for found in scan["obj_to_pins"].values() for p in found])
                with self.assertRaisesRegex(ValueError, "refusing"):
                    promote.plan_pin_edits(wt, scan, {one: "f" * 96})
        # Another function of that name makes every plain call uncertain.
        for name, text in dict(
                imported=good.replace("direct_abi::admit_object", "cold::admit_object"),
                imported_beside=good.replace("direct_abi::admit_object", "{direct_abi::pin, cold::admit_object}"),
                other_direct_abi=good.replace("crate::engine::direct_abi::admit", "super::cold::direct_abi::admit"),
                imported_elsewhere=good.replace("    use crate::engine::direct_abi::admit_object;\n", "")
                + "fn g() { use crate::engine::direct_abi::admit_object; }\n",
                parameter=good.replace("dir: &Path", "dir: &Path, admit_object: F"),
                # `std` is a name like any other. Each of these can make std::fs::read open another file.
                std_imported="use super::shim::std;\n" + good,
                std_in_a_group="use super::shim::{other, std};\n" + good,
                std_in_a_nested_group="use super::{\n    shim::{std},\n    other,\n};\n" + good,
                std_after_a_real_one="use std::{fmt, shim::std};\n" + good,
                std_renamed="use super::shim as std;\n" + good,
                std_module="mod std;\n" + good,
                std_raw_module="mod r#std;\n" + good,
                std_raw_inline_module="mod r#std { pub mod fs {} }\n" + good,
                std_raw_import="use super::shim::r#std;\n" + good,
                std_raw_in_a_group="use super::{shim::{r#std}, other};\n" + good,
                std_raw_rename="use super::shim as r#std;\n" + good,
                std_made_by_a_macro="module!(std);\n" + good,
                raw_import=good.replace("direct_abi::admit_object", "cold::r#admit_object"),
                raw_rename=good.replace("::admit_object;", "::admit_object;\n    use cold::check as r#admit_object;"),
                raw_function=good + "fn r#admit_object() {}\n",
                raw_path=good.replace("= admit_object(", "= cold::r#admit_object("),
                raw_method=good.replace("= admit_object(", "= self.r#admit_object("),
                spaced_path=good.replace("= admit_object(", "= cold:: admit_object("),
                std_from_a_glob="use super::shim::*;\n" + good,
                std_in_the_function=good.replace("    use crate", "    use super::shim::std;\n    use crate", 1),
                std_from_a_glob_in_the_function=good.replace("    use crate", "    use super::shim::*;\n    use crate", 1),
                renamed=good.replace("::admit_object;", "::admit_object;\n    use cold::check as admit_object;"),
                local=good + "fn admit_object() {}\n",
                variable=good.replace("::admit_object;", "::admit_object;\n    let admit_object = other;")).items():
            with self.subTest(name):
                self.assertNotEqual(text, good)
                self.refuse_all(*self.pin_tree(bench=text), (p1, p2))

    GRAPH = "qwen4/direct/graph"
    GRAPH_FILE = f"gaudium/src/engine/{GRAPH}.rs"

    def on_record(self, *launches):
        """Record this order for the digest SEEN of the test graph."""
        return patch.dict(sequences.RECORDED, {(self.GRAPH_FILE, "SEEN"): list(launches)}, clear=True)

    @staticmethod
    def recorded(scan):
        """Who is in each digest when the graph is known to be the one on record."""
        return {(d["file"], d["const"]): d["members"] for d in scan["sequence_digests"]}

    @staticmethod
    def sequence(*launches):
        return hashlib.sha384(b"".join(bytes.fromhex(p) + struct.pack("<I", n) for p, n in launches)).hexdigest()

    @staticmethod
    def graph(digest, names="one_gaudi2.o"):
        """A Rust file that refuses a kernel sequence, in the form of the engine, and names one kernel."""
        return (
            '// Rechecking the placements is up to a person.\n'
            f'const SEEN: [u8; 48] = super::super::abi::pin(\n    "{digest}",\n);\n\n'
            'fn seen(g: &Graph<\'_>) -> Result<()> {\n'
            '    let mut profile = Vec::new();\n'
            '    for name in g.levels.iter().flatten() {\n'
            '        let Some(p) = contract(name) else {\n            continue;\n        };\n'
            '        profile.extend_from_slice(&p.spec.text_sha384);\n'
            '        profile.extend_from_slice(&workers.to_le_bytes());\n'
            '    }\n'
            '    let found = g2cf_proto::crypto::sha384(&profile);\n'
            '    if found != SEEN {\n'
            '        let hex: String = found.iter().map(|b| format!("{b:02x}")).collect();\n'
            '        return Err(format!("unqualified sequence {hex}").into());\n'
            '    }\n    Ok(())\n}\n'
            f'fn publisher(p: &Program) -> bool {{ p.file == "{names}" }}\n')

    def test_a_sequence_digest_is_known_and_never_a_pin(self):
        p1, p2, p3 = (hashlib.sha384(x).hexdigest() for x in (b"1", b"2", b"3"))
        one, two, three = "one_gaudi2.o", "two_gaudi2.o", "three_gaudi2.o"
        pins = "".join(f'fn f{i}() {{ load("{o}", pin("{p}")); }}\n' for i, (o, p) in enumerate(((one, p1), (two, p2), (three, p3))))
        digest = self.sequence((p1, 4), (p2, 1), (p1, 4))
        good = self.graph(digest)
        with self.on_record((one, 4), (two, 1), (one, 4)):
            wt, scan = self.pin_tree(pins=pins, **{self.GRAPH: good})
            self.assertEqual(scan["unbound_pins"], [])
            self.assertEqual(scan["sequence_digests"], [{"file": self.GRAPH_FILE, "const": "SEEN", "pin": digest, "members": [one, two]}])
            self.assertEqual(scan["obj_to_pins"], {one: [p1], two: [p2], three: [p3]})
            # Without git nobody can tell whether the graph is still the one on record.
            self.assertEqual(promote.sequence_members(wt, scan), {})
            # Inside, whether the file names the kernel or not, and outside.
            self.assertEqual(sequences.reviews(scan, [three], self.recorded(scan)), [])
            for target in (one, two):
                review, = sequences.reviews(scan, [target, three], self.recorded(scan))
                self.assertEqual((review["targets"], review["members_proven"]), ([target], True))
                edits = promote.plan_pin_edits(wt, scan, {target: "e" * 96})
                self.assertEqual([e["file"] for e in edits], ["gaudium/src/engine/pins.rs"])
            # The value of the digest at a kernel would be moved with it. That is refused.
            _, same = self.pin_tree(pins=pins.replace(p3, digest), **{self.GRAPH: good})
            with self.assertRaisesRegex(ValueError, "refusing pin update: SEEN"):
                promote.refuse_uncertain_pins(same, [three])
            with self.assertRaisesRegex(ValueError, "refusing pin update: SEEN"):
                promote.refuse_uncertain_pins(scan, [three], [digest])

            # A name that the scan would otherwise take for the pin of a kernel is not one either.
            named = good.replace("SEEN", "TEXT") + f'const FILE: &str = "{one}";\n'
            _, scan = self.pin_tree(pins=pins, **{self.GRAPH: named})
            self.assertEqual([d["const"] for d in scan["sequence_digests"]], ["TEXT"])
            self.assertEqual(scan["obj_to_pins"][one], [p1])

            # Another value, another order, or a pin that cannot be read: nobody is proven to be outside.
            for case, files in dict(
                value={"pins": pins, self.GRAPH: self.graph("a" * 96)},
                order={"pins": pins, self.GRAPH: self.graph(self.sequence((p2, 1), (p1, 4), (p1, 4)))},
                cores={"pins": pins, self.GRAPH: self.graph(self.sequence((p1, 4), (p2, 2), (p1, 4)))},
                moved={"pins": pins.replace(p2, "b" * 96), self.GRAPH: good},
                two_pins={"pins": pins + f'fn g() {{ load("{one}", pin("{"c" * 96}")); }}\n', self.GRAPH: good},
                no_pin={"pins": pins.replace(two, three), self.GRAPH: good},
            ).items():
                with self.subTest(unproven=case):
                    _, unproven = self.pin_tree(**files)
                    self.assertEqual([d["members"] for d in unproven["sequence_digests"]], [None])
                    review, = sequences.reviews(unproven, [three], self.recorded(unproven))
                    self.assertEqual((review["targets"], review["members_proven"]), ([three], False))
                    self.assertIn("may cover three_gaudi2.o", sequences.review_text(review))
        # A digest without a record is still no pin, and covers anybody.
        with patch.dict(sequences.RECORDED, clear=True):
            _, scan = self.pin_tree(pins=pins, **{self.GRAPH: good})
            self.assertEqual(scan["unbound_pins"], [])
            self.assertEqual(sequences.reviews(scan, [three], self.recorded(scan))[0]["members_proven"], False)

        loop = "profile.extend_from_slice(&p.spec.text_sha384);"
        use = "if found != SEEN {"
        hashed = "g2cf_proto::crypto::sha384(&profile)"
        cases = dict(
            public=good.replace("const SEEN", "pub(super) const SEEN"),
            second_use=good + "fn again() { let _ = SEEN; }\n",
            spec_use=good.replace(use, "admit(SEEN); " + use),
            second_constant=good + "fn inner() { const SEEN: [u8; 48] = other(); }\n",
            inner_module="mod inner {\n" + good + "}\n",
            wrapped_value=good.replace("super::super::abi::pin(", "twist("),
            equality=good.replace(use, "if found == SEEN {"),
            wider_condition=good.replace(use, "if strict && found != SEEN {"),
            narrower_condition=good.replace(use, "if found != SEEN && strict {"),
            no_refusal=good.replace("return Err(format!(\"unqualified sequence {hex}\").into());", "warn(hex);"),
            other_value=good.replace(use, "if text != SEEN {"),
            code_between=good.replace("    " + use, "    let found = text;\n    " + use),
            other_hash=good.replace(hashed, "digest(&profile)"),
            hash_of_text=good.replace(hashed, "g2cf_proto::crypto::sha384(&text)"),
            shadowed_crate="use super::shim::g2cf_proto;\n" + good,
            renamed_crate="use super::shim as g2cf_proto;\n" + good,
            glob_import="use super::shim::*;\n" + good,
            raw_bytes=good.replace(loop, "profile.extend_from_slice(&text);"),
            no_text=good.replace(loop, ""),
            one_text=good.replace(loop, "").replace("    let found", f"    {loop}\n    let found"),
            changed_buffer=good.replace("    let found", "    trim(&mut profile);\n    let found"),
            given_buffer=good.replace("let mut profile = Vec::new();", "let mut profile = text.to_vec();"),
        )
        in_bytes = ", ".join(f"0x{b:02x}" for b in bytes.fromhex(digest))
        cases.update(
            byte_array=re.sub(r"super::super::abi::pin\([^)]*\)", f"[{in_bytes}]", good),
            upper_case=good.replace(digest, digest.upper()),
            split_text=good.replace(digest, digest[:48] + "\\\n" + digest[48:]),
            included='const SEEN: [u8; 48] = *include_bytes!("seen.bin");\n' + good[good.index("fn seen"):],
            renamed=good.replace("SEEN", "VIEWED"),
            removed="// nothing left\n",
        )
        with self.on_record((one, 4), (two, 1), (one, 4)):
            for case, text in cases.items():
                with self.subTest(refused=case):
                    self.assertNotEqual(text, good)
                    wt, scan = self.pin_tree(pins=pins, **{self.GRAPH: text})
                    self.assertEqual([d["const"] for d in scan["sequence_digests"]], ["VIEWED"] * (case == "renamed"))
                    self.assertEqual([d["objects"] for d in scan["unrecognized_sequences"]], [[one, two]])
                    # Whoever is not on record may have come in since.
                    review = sequences.reviews(scan, [three], {})[-1]
                    self.assertEqual((review["const"], review["targets"], review["members_proven"]), ("SEEN", [three], False))
                    # The kernel in the file and the one only on record are both refused, never let through unseen.
                    for target in (one, two):
                        with self.assertRaisesRegex(ValueError, "refusing"):
                            promote.plan_pin_edits(wt, scan, {target: "e" * 96})
            self.assertEqual(len(self.pin_tree(pins=pins)[1]["unrecognized_sequences"]), 1)  # the file is gone
            wt, scan = self.pin_tree(pins=pins, other="use super::graph::SEEN;\n", **{self.GRAPH: good})
            self.assertEqual(scan["sequence_digests"], [])
            self.assertEqual(len(scan["unbound_pins"]), 1)

    def main_is(self, repo, message, commit=False):
        """Commit the tree, with fresh pins if `commit`, and let origin/main be there."""
        if commit:
            self.commit(repo, message)
        else:
            for args in (["add", "-A"], ["-c", "user.name=T", "-c", "user.email=t@example.com", "commit", "-qm", message]):
                subprocess.run(["git", "-C", repo, *args], check=True)
        subprocess.run(["git", "-C", repo, "update-ref", "refs/remotes/origin/main", "HEAD"], check=True)
        return adapter.revision(repo, "HEAD")

    def test_promote_names_a_sequence_digest_and_leaves_it_alone(self):
        repo, compiler = self.assembly_repo()
        native, other = self.ASM[:-2] + ".o", "nc_relu2_gaudi2.o"
        old = self.fake_pin((repo / "kernels/tpc" / self.ASM).read_text())
        relu = self.fake_pin((repo / "kernels/tpc/nc_relu2_gaudi2.c").read_text())
        rev = adapter.revision(repo, "HEAD")
        graph = repo / self.GRAPH_FILE
        graph.parent.mkdir(parents=True)
        digest = self.sequence((old, 24), (old, 1))
        text = self.graph(digest, native)

        def tree():
            return {p: p.read_bytes() for p in repo.rglob("*") if p.is_file() and ".git" not in p.parts}

        def win(target, body, name):
            source = self.temp / name
            source.write_text(body)
            spec = live.compile_kernel(repo, rev, target, source, self.temp / "cache", compiler)
            path = self.temp / f"{name}.jsonl"
            path.write_text(json.dumps(live.enrich_ledger_entry(
                dict(ok=True, cmd="try", seq=1, id="win", status="ok", exact=True),
                live.build_try_request("win", kernel_specs=[spec]))) + "\n")
            return path, spec["pin"]
        inside, new = win(native, self.asm("halt", self.ASM), "win.s")
        outside, _ = win(other, "void main(void) { /* edit */ }\n", "win.c")
        same, _ = win(native, "// note\n" + self.asm("nop", self.ASM), "same.s")
        start = self.pin_file.read_text()
        with self.on_record((native, 24), (native, 1)):
            graph.write_text(text)
            self.main_is(repo, "graph")
            before = tree()
            rep = promote.promote_try(outside, "1", repo, compiler=compiler)
            self.assertEqual(rep["sequence_reviews"], [])
            self.assertNotIn("SEEN", promote.format_promote_report(rep))
            for path, body in before.items():
                path.write_bytes(body)
            # The same instructions leave the digest as it is.
            self.assertEqual(promote.promote_try(same, "1", repo, compiler=compiler)["sequence_reviews"], [])
            for path, body in before.items():
                path.write_bytes(body)

            rep = promote.promote_try(inside, "1", repo, compiler=compiler)
            self.assertEqual(rep["sequence_reviews"], [{"file": self.GRAPH_FILE, "const": "SEEN", "digest": digest,
                                                        "targets": [native], "members_proven": True}])
            self.assertEqual(self.pin_file.read_text(), start.replace(old, new))
            self.assertEqual(graph.read_text(), text)
            said = promote.format_promote_report(rep)
            self.assertIn(f"REVIEW BY HAND: SEEN in {self.GRAPH_FILE} ({native})", said)
            self.assertRegex(rep["next_commands"][0], "^0. Before the build: SEEN .*Recheck the placements.*by hand")
            # Nobody renewed the value yet. Only pins have moved since main, so the other kernel is still outside.
            self.assertEqual(promote.promote_try(outside, "1", repo, compiler=compiler)["sequence_reviews"], [])
            for path, body in before.items():
                path.write_bytes(body)

            # The worktree adds the other kernel to the graph and leaves the value behind. The record still gives that value,
            # but not who is in the graph now. The same holds for a change in another engine file, and without main.
            library = graph.with_name("library.rs")
            for change in (lambda: graph.write_text(text + f'const MORE: &str = "{other}";\n'),
                           lambda: (library.write_text("// new\n"), subprocess.run(["git", "-C", repo, "add", "-A"], check=True)),
                           lambda: subprocess.run(["git", "-C", repo, "update-ref", "-d", "refs/remotes/origin/main"], check=True)):
                change()
                self.assertEqual(promote.scan_engine_pins(repo)["sequence_digests"][0]["members"], [native])
                rep = promote.promote_try(outside, "1", repo, compiler=compiler)
                self.assertEqual([(r["targets"], r["members_proven"]) for r in rep["sequence_reviews"]], [([other], False)])
                self.assertIn(f"it may cover {other}", rep["next_commands"][0])
                library.unlink(missing_ok=True)
                for path, body in before.items():
                    path.write_bytes(body)
                subprocess.run(["git", "-C", repo, "add", "-A"], check=True)

            # The same value as bytes leaves nothing for the scan to see. The kernel on record is refused, the other one named.
            as_bytes = "[" + ", ".join(str(b) for b in bytes.fromhex(digest)) + "]"
            graph.write_text(re.sub(r"super::super::abi::pin\([^)]*\)", as_bytes, self.graph(digest, "third_gaudi2.o")))
            left = tree()
            self.assertEqual([promote.scan_engine_pins(repo)[k] for k in ("sequence_digests", "unbound_pins")], [[], []])
            with self.assertRaisesRegex(ValueError, "digest SEEN .*was not recognized"):
                promote.promote_try(inside, "1", repo, compiler=compiler)
            self.assertEqual(tree(), left)
            rep = promote.promote_try(outside, "1", repo, compiler=compiler)
            self.assertEqual([(r["targets"], r["members_proven"]) for r in rep["sequence_reviews"]], [([other], False)])
            for path, body in before.items():
                path.write_bytes(body)

            # A form that is not known is refused before a write, and so is every kernel on record.
            graph.write_text(self.graph(digest, "third_gaudi2.o").replace("if found != SEEN", "if found == SEEN"))
            before = tree()
            with self.assertRaisesRegex(ValueError, "refusing automatic pin edit"):
                promote.promote_try(inside, "1", repo, compiler=compiler)
            self.assertEqual(tree(), before)

        # A sibling that could not be rebuilt may have moved as well.
        table = repo / "kernels/tpc/direct_sources.txt"
        table.write_text("object nc_relu2_twin_gaudi2.o nc_relu2_gaudi2.c\n" + table.read_text())
        twin = "nc_relu2_twin_gaudi2.o"
        self.pin_file.write_text(start + f'fn twin() {{ load("{twin}", pin("{relu}")); }}\n')
        graph.write_text(self.graph(self.sequence((relu, 8)), twin))
        self.main_is(repo, "twin")
        with self.on_record((twin, 8)), patch.object(shutil, "which", return_value=None):
            self.assertEqual(promote.scan_engine_pins(repo)["sequence_digests"][0]["members"], [twin])
            rep = promote.promote_try(outside, "1", repo)
            self.assertEqual([r["targets"] for r in rep["sequence_reviews"]], [[twin]])
            self.assertIn(self.sequence((relu, 8)), graph.read_text())

    def test_changes_names_a_sequence_digest(self):
        import argparse
        import contextlib
        import io
        repo, compiler = self.assembly_repo()
        tpc = repo / "kernels/tpc"
        native = self.ASM[:-2] + ".o"
        old = self.fake_pin((tpc / self.ASM).read_text())
        edited = self.asm("halt", self.ASM)
        new = self.fake_pin(edited)
        graph = repo / self.GRAPH_FILE
        graph.parent.mkdir(parents=True)
        graph.write_text(self.graph(self.sequence((old, 24)), native))
        base = self.main_is(repo, "graph", commit=True)

        def said(name, engine=base):
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                kernels.changes(argparse.Namespace(commit="HEAD", active=None, out=self.temp / name), repo, engine, compiler)
            return out.getvalue()
        with self.on_record((native, 24)):
            # Outside: the value still holds.
            (tpc / "nc_relu2_gaudi2.c").write_text("void main(void) { /* edit */ }\n")
            self.commit(repo, "outside")
            self.assertNotIn("REVIEW", said("outside"))
            subprocess.run(["git", "-C", repo, "reset", "-q", "--hard", base], check=True)
            # The same kernel, but the commit also puts it into the graph and leaves the value behind. The record still gives
            # that value, so only the changed engine file shows that the graph may be another one.
            more = 'const MORE: &str = "nc_relu2_gaudi2.o";\n'
            for case, native_too in (("added", False), ("added-and-moved", True)):
                (tpc / "nc_relu2_gaudi2.c").write_text("void main(void) { /* edit */ }\n")
                if native_too:
                    (tpc / self.ASM).write_text(edited)
                graph.write_text(graph.read_text() + more)
                self.commit(repo, case)
                text = said(case)
                self.assertIn("it may cover " + ", ".join([native] * native_too + ["nc_relu2_gaudi2.o"]) + ".", text)
                subprocess.run(["git", "-C", repo, "reset", "-q", "--hard", base], check=True)
            # The graph changed in an earlier commit of the branch.
            graph.write_text(graph.read_text() + more)
            engine = self.commit(repo, "graph first")
            (tpc / "nc_relu2_gaudi2.c").write_text("void main(void) { /* edit */ }\n")
            self.commit(repo, "kernel next")
            self.assertIn("it may cover nc_relu2_gaudi2.o.", said("earlier"))
            self.assertIn("it may cover nc_relu2_gaudi2.o.", said("earlier-engine", engine))
            subprocess.run(["git", "-C", repo, "reset", "-q", "--hard", base], check=True)
            # The value as bytes. The kernel on record is refused, another one is named.
            as_bytes = "[" + ", ".join(str(b) for b in bytes.fromhex(self.sequence((old, 24)))) + "]"
            for source, body in ((self.ASM, edited), ("nc_relu2_gaudi2.c", "void main(void) { /* edit */ }\n")):
                graph.write_text(re.sub(r"super::super::abi::pin\([^)]*\)", as_bytes, self.graph("0" * 96, "third_gaudi2.o")))
                (tpc / source).write_text(body)
                self.commit(repo, "bytes")
                if source == self.ASM:
                    with self.assertRaisesRegex(ValueError, f"cannot check {native} .*digest SEEN .*was not recognized"):
                        said("bytes")
                    self.assertFalse((self.temp / "bytes").exists())
                else:
                    self.assertIn("it may cover nc_relu2_gaudi2.o.", said("bytes-other"))
                subprocess.run(["git", "-C", repo, "reset", "-q", "--hard", base], check=True)
            # Inside, with the old value: main proves who is in it.
            (tpc / self.ASM).write_text(edited)
            self.commit(repo, "inside")
            text = said("inside")
            self.assertIn(f"REVIEW BY HAND: SEEN in {self.GRAPH_FILE}", text)
            self.assertIn(f"It covers {native}.", text)
            # A renewed value is still named, since only a person can say that the placements were rechecked.
            graph.write_text(self.graph(self.sequence((new, 24)), native))
            subprocess.run(["git", "-C", repo, "-c", "user.name=T", "-c", "user.email=t@example.com", "commit", "-qam", "renewed",
                            "--amend"], check=True)
            self.assertIn(f"It covers {native}.", said("renewed"))

    def test_promote_manifest_failure_leaves_worktree_unmodified_and_export_reserves_unique_names(self):
        # 1. #1458: a winning .c source that #includes a header absent in the target worktree must fail
        #    during preflight BEFORE copying any .c source or modifying any Rust pin or direct_sources.txt.
        old_code = b"M" * 128
        new_code = b"N" * 160
        old_pin = hashlib.sha384(old_code).hexdigest()
        new_pin = hashlib.sha384(new_code).hexdigest()

        wt = self.temp / "wt-preflight"
        (wt / "kernels/tpc").mkdir(parents=True)
        (wt / "gaudium/src/engine/nemochonk/experts").mkdir(parents=True)
        orig_c = b"void main(void) { /* baseline */ }\n"
        orig_c_path = wt / "kernels/tpc/ga_rmsnorm_gaudi2.c"
        orig_c_path.write_bytes(orig_c)
        orig_ds = (
            "object ga_rmsnorm_gaudi2.o ga_rmsnorm_gaudi2.c\n"
            f"source {hashlib.sha256(orig_c).hexdigest()} ga_rmsnorm_gaudi2.c\n"
        )
        orig_ds_path = wt / "kernels/tpc/direct_sources.txt"
        orig_ds_path.write_text(orig_ds)
        orig_rs = f'def("ga_rmsnorm_gaudi2.o", pin("{old_pin}"));\n'
        orig_rs_path = wt / "gaudium/src/engine/nemochonk/experts/direct_kernels.rs"
        orig_rs_path.write_text(orig_rs)

        win_c = self.temp / "win_missing_hdr.c"
        win_c_bytes = b'#include "only_in_trial_build.h"\nvoid main(void) {}\n'
        win_c.write_bytes(win_c_bytes)
        win_obj = self.temp / f"{new_pin}.o"
        win_obj_bytes = elf(code=new_code)
        win_obj.write_bytes(win_obj_bytes)

        bad_ledger = self.temp / "missing-hdr-ledger.jsonl"
        bad_ledger.write_text(json.dumps({
            "ok": True, "cmd": "try", "seq": 1, "id": "win-hdr", "status": "ok", "exact": True,
            "phase": "prefill", "prefix": 0, "rows": 1024, "med_ms": 100.0, "control_ms": 110.0,
            "delta_pct": 9.1, "compute_delta_pct": 9.1, "signature": "1122334455667788",
            "kernels": [{
                "target": "ga_rmsnorm_gaudi2.o",
                "source": str(win_c),
                "source_sha256": hashlib.sha256(win_c_bytes).hexdigest(),
                "object": str(win_obj),
                "object_sha256": hashlib.sha256(win_obj_bytes).hexdigest(),
                "text_sha384": new_pin,
                "text_bytes": len(new_code),
            }],
        }) + "\n")

        err = run("live", "promote", bad_ledger, "1", wt, success=False)
        self.assertIn("only_in_trial_build.h", err)
        # Destination worktree must be completely untouched.
        self.assertEqual(orig_c_path.read_bytes(), orig_c)
        self.assertEqual(orig_rs_path.read_text(), orig_rs)
        self.assertEqual(orig_ds_path.read_text(), orig_ds)

        # 1b. #1452: if an edited .c source builds a sibling .o whose pin is forwarded/unresolved
        #     in another Rust file, promote MUST abort in preflight BEFORE modifying ANY file.
        sib_wt = self.temp / "wt-sib-forwarded"
        (sib_wt / "kernels/tpc").mkdir(parents=True)
        (sib_wt / "gaudium/src/engine/direct_experts").mkdir(parents=True)
        (sib_wt / "gaudium/src/engine/qwen4/direct").mkdir(parents=True)
        sib_orig_c = b"void main(void) { /* shared old */ }\n"
        sib_c_path = sib_wt / "kernels/tpc/shared_gaudi2.c"
        sib_c_path.write_bytes(sib_orig_c)
        sib_orig_ds = (
            "object count_gaudi2.o shared_gaudi2.c\n"
            "object sum_gaudi2.o shared_gaudi2.c\n"
            f"source {hashlib.sha256(sib_orig_c).hexdigest()} shared_gaudi2.c\n"
        )
        sib_ds_path = sib_wt / "kernels/tpc/direct_sources.txt"
        sib_ds_path.write_text(sib_orig_ds)
        count_rs = sib_wt / "gaudium/src/engine/direct_experts/count.rs"
        orig_count_rs = f'def("count_gaudi2.o", pin("{old_pin}"));\n'
        count_rs.write_text(orig_count_rs)
        sum_pin = hashlib.sha384(b"sum-sib" * 16).hexdigest()
        sum_rs = sib_wt / "gaudium/src/engine/qwen4/direct/sum_fwd.rs"
        orig_sum_rs = (
            f'const SUM_PINS: [[u8; 48]; 1] = [super::abi::pin("{sum_pin}")];\n'
            'fn build(p: [[u8; 48]; 1]) { let _ = program("sum_gaudi2.o", p[0]); }\n'
            'fn run() { sums::build(SUM_PINS); }\n'
        )
        sum_rs.write_text(orig_sum_rs)

        shared_win_c = self.temp / "shared_win.c"
        shared_win_bytes = b"void main(void) { /* shared faster */ }\n"
        shared_win_c.write_bytes(shared_win_bytes)
        sib_ledger = self.temp / "sib-fwd-ledger.jsonl"
        sib_ledger.write_text(json.dumps({
            "ok": True, "cmd": "try", "seq": 1, "id": "win-count", "status": "ok", "exact": True,
            "phase": "prefill", "prefix": 0, "rows": 1024, "med_ms": 100.0, "control_ms": 110.0,
            "delta_pct": 9.1, "compute_delta_pct": 9.1, "signature": "9988776655443322",
            "kernels": [{
                "target": "count_gaudi2.o",
                "source": str(shared_win_c),
                "source_sha256": hashlib.sha256(shared_win_bytes).hexdigest(),
                "object": str(win_obj),
                "object_sha256": hashlib.sha256(win_obj_bytes).hexdigest(),
                "text_sha384": new_pin,
                "text_bytes": len(new_code),
            }],
        }) + "\n")
        sib_err = run("live", "promote", sib_ledger, "1", sib_wt, success=False)
        self.assertIn("unresolved/forwarded pin", sib_err)
        self.assertIn("sum_gaudi2.o", sib_err)
        self.assertEqual(sib_c_path.read_bytes(), sib_orig_c)
        self.assertEqual(count_rs.read_text(), orig_count_rs)
        self.assertEqual(sum_rs.read_text(), orig_sum_rs)
        self.assertEqual(sib_ds_path.read_text(), sib_orig_ds)

        # 2. #1459: three inputs named winner.c, direct_rows_place_gaudi2.c, and winner.c
        #    with third target direct_rows_place_gaudi2.o must NOT overwrite any exported file,
        #    and every SHA256SUMS entry must match the file on disk.
        d1, d2, d3 = self.temp / "c1", self.temp / "c2", self.temp / "c3"
        for d in (d1, d2, d3):
            d.mkdir()
        s1 = d1 / "winner.c"
        s2 = d2 / "direct_rows_place_gaudi2.c"
        s3 = d3 / "winner.c"
        s1_bytes = b"void main(void) { /* first winner */ }\n"
        s2_bytes = b"void main(void) { /* second explicit place */ }\n"
        s3_bytes = b"void main(void) { /* third winner targeting place */ }\n"
        s1.write_bytes(s1_bytes)
        s2.write_bytes(s2_bytes)
        s3.write_bytes(s3_bytes)

        specs = []
        for idx, (target, sp, sb) in enumerate([
            ("a_gaudi2.o", s1, s1_bytes),
            ("b_gaudi2.o", s2, s2_bytes),
            ("direct_rows_place_gaudi2.o", s3, s3_bytes),
        ], 1):
            cbytes = bytes([64 + idx]) * 128
            obytes = elf(code=cbytes)
            opath = self.temp / f"k{idx}.o"
            opath.write_bytes(obytes)
            specs.append({
                "target": target,
                "source": str(sp),
                "source_sha256": hashlib.sha256(sb).hexdigest(),
                "object": str(opath),
                "object_sha256": hashlib.sha256(obytes).hexdigest(),
                "text_sha384": hashlib.sha384(cbytes).hexdigest(),
                "text_bytes": len(cbytes),
            })

        exp_ledger = self.temp / "collision-ledger.jsonl"
        exp_ledger.write_text(json.dumps({
            "ok": True, "cmd": "try", "seq": 5, "id": "multi-win", "status": "ok", "exact": True,
            "phase": "prefill", "prefix": 0, "rows": 1024, "med_ms": 100.0, "control_ms": 110.0,
            "delta_pct": 9.1, "compute_delta_pct": 9.1, "signature": "abcdef0123456789",
            "kernels": specs,
        }) + "\n")
        exp_dir = self.temp / "exp-unique"
        rep = json.loads(run("live", "export-kernels", exp_ledger, "5", exp_dir, "--json"))
        exported_src_rels = [k["exported_source"] for k in rep["kernels"]]
        self.assertEqual(len(set(exported_src_rels)), 3)
        self.assertEqual(exported_src_rels, [
            "sources/winner.c",
            "sources/direct_rows_place_gaudi2.c",
            "sources/direct_rows_place_gaudi2-2.c",
        ])
        # Verify EVERY line in SHA256SUMS matches the actual file bytes on disk.
        sum_lines = (exp_dir / "SHA256SUMS").read_text().splitlines()
        self.assertEqual(len(sum_lines), 6)
        seen_paths = set()
        for line in sum_lines:
            digest, rel = line.split("  ", 1)
            self.assertNotIn(rel, seen_paths)
            seen_paths.add(rel)
            actual = hashlib.sha256((exp_dir / rel).read_bytes()).hexdigest()
            self.assertEqual(actual, digest, f"SHA256SUMS mismatch for {rel}")

    def test_live_export_kernels_and_promote_updates_pins_and_lists_families(self):
        import socket
        import threading

        # Build a self-contained mini worktree mirroring shared pins across families + direct_sources.txt.
        old_code = b"A" * 128
        new_code = b"B" * 192
        old_pin = hashlib.sha384(old_code).hexdigest()
        new_pin = hashlib.sha384(new_code).hexdigest()
        sib_old_pin = hashlib.sha384(b"C" * 128).hexdigest()

        wt = self.temp / "wt-promo"
        (wt / "kernels/tpc").mkdir(parents=True)
        (wt / "gaudium/src/engine/nemochonk/experts").mkdir(parents=True)
        (wt / "gaudium/src/engine/gemma4/direct").mkdir(parents=True)
        (wt / "gaudium/src/engine/qwen3/direct").mkdir(parents=True)
        orig_c = b"void main(void) { /* old */ }\n"
        (wt / "kernels/tpc/ga_rmsnorm_gaudi2.c").write_bytes(orig_c)
        (wt / "kernels/tpc/direct_sources.txt").write_text(
            "object ga_rmsnorm_gaudi2.o ga_rmsnorm_gaudi2.c\n"
            "object ga_rmsnorm_pad_gaudi2.o ga_rmsnorm_gaudi2.c\n"
            f"source {hashlib.sha256(orig_c).hexdigest()} ga_rmsnorm_gaudi2.c\n"
        )
        (wt / "gaudium/src/engine/nemochonk/experts/direct_kernels.rs").write_text(
            f'def("ga_rmsnorm_gaudi2.o", pin("{old_pin}"));\n'
        )
        (wt / "gaudium/src/engine/gemma4/direct/audio.rs").write_text(
            f'TableKernel {{ file: "ga_rmsnorm_gaudi2.o", pin: pin("{old_pin}"), }},\n'
            f'TableKernel {{ file: "ga_rmsnorm_pad_gaudi2.o", pin: pin("{sib_old_pin}"), }},\n'
        )
        (wt / "gaudium/src/engine/qwen3/direct/catalog.rs").write_text(
            f'pub(super) const GA_RMSNORM_PIN: [u8; 48] = pin("{old_pin}");\n'
            'signature!("ga_rmsnorm_gaudi2.o", GA_RMSNORM_PIN);\n'
        )

        # Create winning compiled .o and edited .c source, plus a live session ledger.
        new_c_path = self.temp / "win_rmsnorm.c"
        new_c_bytes = b"void main(void) { /* faster */ }\n"
        new_c_path.write_bytes(new_c_bytes)
        new_obj_bytes = elf(code=new_code)
        new_obj_path = self.temp / f"{new_pin}.o"
        new_obj_path.write_bytes(new_obj_bytes)

        sess_dir = self.temp / "rapid-261230040000-abcdef"
        sess_dir.mkdir()
        ledger = sess_dir / "client-ledger.jsonl"
        k_entry = {
            "target": "ga_rmsnorm_gaudi2.o",
            "source": str(new_c_path),
            "source_sha256": hashlib.sha256(new_c_bytes).hexdigest(),
            "object": str(new_obj_path),
            "object_sha256": hashlib.sha256(new_obj_bytes).hexdigest(),
            "text_sha384": new_pin,
            "text_bytes": len(new_code),
        }
        ledger_rows = [
            {"ok": True, "cmd": "workload", "workload": {"phase": "prefill", "prefix": 0, "rows": 1024}, "control_ms": 250.0},
            {"ok": True, "cmd": "control", "control_ms": 250.5, "drift_pct": 0.2},
            {"ok": True, "cmd": "try", "seq": 1, "id": "bad-try", "status": "wrong-score", "exact": False,
             "phase": "prefill", "prefix": 0, "rows": 1024, "med_ms": 230.0, "control_ms": 250.0, "delta_pct": 8.0,
             "kernels": [k_entry]},
            {"ok": True, "cmd": "try", "seq": 2, "id": "win-norm", "status": "ok", "exact": True,
             "phase": "prefill", "prefix": 0, "rows": 1024, "change": "kernel=ga_rmsnorm_gaudi2.o",
             "med_ms": 235.0, "control_ms": 250.0, "delta_pct": 6.0, "compute_delta_pct": 6.2,
             "drift_pct": 0.2, "signature": "feedface12345678", "kernels": [k_entry]},
        ]
        ledger.write_text("\n".join(json.dumps(r) for r in ledger_rows) + "\n")

        # Refuses exporting non-exact try unless --force.
        err = run("live", "export-kernels", sess_dir, "1", self.temp / "bad-exp", success=False)
        self.assertIn("not a verified exact ok result", err)

        # Export requires object_sha256, text_sha384, and text_bytes provenance before claiming verification.
        for missing_key in ("object_sha256", "text_sha384", "text_bytes"):
            incomplete = dict(k_entry)
            incomplete.pop(missing_key)
            bad_ledger = self.temp / f"missing-{missing_key}.jsonl"
            bad_row = dict(ledger_rows[3], kernels=[incomplete])
            bad_ledger.write_text(json.dumps(bad_row) + "\n")
            miss_err = run("live", "export-kernels", bad_ledger, "2", self.temp / f"exp-{missing_key}", success=False)
            self.assertIn(f"missing recorded {missing_key}", miss_err)

        # Export verified winning try by seq and verify MANIFEST.md, SHA256SUMS, .o, and .c.
        exp_dir = self.temp / "exported"
        exp_out = json.loads(run("live", "export-kernels", sess_dir, "2", exp_dir, "--json"))
        self.assertTrue(exp_out["ok"])
        self.assertTrue((exp_dir / "ga_rmsnorm_gaudi2.o").is_file())
        self.assertTrue((exp_dir / "sources/win_rmsnorm.c").is_file())
        sums = (exp_dir / "SHA256SUMS").read_text()
        self.assertIn(k_entry["object_sha256"] + "  ga_rmsnorm_gaudi2.o", sums)
        self.assertIn(k_entry["source_sha256"] + "  sources/win_rmsnorm.c", sums)
        manifest = (exp_dir / "MANIFEST.md").read_text()
        self.assertIn("Pin authentication rule", manifest)
        self.assertIn(new_pin, manifest)

        # Promote winning try into mini worktree: copies .c, updates all 3 family pins, updates direct_sources.txt, flags sibling.
        promo_out = run("live", "promote", sess_dir, "2", wt)
        self.assertIn("3 family/module(s) — gemma4, nemochonk, qwen3", promo_out)
        self.assertIn("ga_rmsnorm_pad_gaudi2.o", promo_out)
        self.assertIn("FP8 and BF16", promo_out)
        self.assertEqual((wt / "kernels/tpc/ga_rmsnorm_gaudi2.c").read_bytes(), new_c_bytes)
        for rel in (
            "gaudium/src/engine/nemochonk/experts/direct_kernels.rs",
            "gaudium/src/engine/gemma4/direct/audio.rs",
            "gaudium/src/engine/qwen3/direct/catalog.rs",
        ):
            content = (wt / rel).read_text()
            self.assertIn(new_pin, content)
            self.assertNotIn(old_pin, content)
        self.assertIn(sib_old_pin, (wt / "gaudium/src/engine/gemma4/direct/audio.rs").read_text())
        ds_after = (wt / "kernels/tpc/direct_sources.txt").read_text()
        self.assertIn(f"source {k_entry['source_sha256']} ga_rmsnorm_gaudi2.c", ds_after)

        # Source tampering after try is caught before promote unless --force.
        new_c_path.write_bytes(b"void main(void) { /* tampered later */ }\n")
        tamper_err = run("live", "promote", sess_dir, "2", wt, success=False)
        self.assertIn("changed since the try ran", tamper_err)

        # live stop over socket keeps stdout 1 JSON line with leaders and prints concrete promotion steps on stderr.
        sock_path = sess_dir / "live.sock"

        def serve_stop():
            srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            srv.bind(str(sock_path))
            srv.listen(2)
            srv.settimeout(5.0)
            try:
                conn, _ = srv.accept()
                with conn:
                    conn.recv(4096)
                    conn.sendall((json.dumps({"ok": True, "cmd": "stop", "status": "stopping", "session": sess_dir.name}) + "\n").encode())
            finally:
                srv.close()

        t = threading.Thread(target=serve_stop, daemon=True)
        t.start()
        for _ in range(50):
            if sock_path.exists():
                break
            time.sleep(0.02)
        stop_cmd = subprocess.run([sys.executable, str(TOOLS / "rapid"), "live", "stop", str(sock_path)], text=True, capture_output=True)
        t.join(timeout=3.0)
        self.assertEqual(stop_cmd.returncode, 0, stop_cmd.stderr)
        stop_json = json.loads(stop_cmd.stdout)
        self.assertEqual(stop_json["leaders"][0]["id"], "win-norm")
        self.assertIn("tools/rapid live promote", stop_cmd.stderr)
        self.assertIn("tools/rapid live export-kernels", stop_cmd.stderr)

        # rapid report prints concrete win-to-main promotion checklist when a screen leader exists.
        lead_log = self.temp / "lead.log"
        lead_log.write_text(log(times="80000,80001"))
        rep_out = run("report", lead_log)
        self.assertIn("Next steps to main", rep_out)
        self.assertIn("8K, 32K, 64K, 128K, 250K", rep_out)
        self.assertIn("direct_sources.txt", rep_out)

    def test_live_session_id_workflow_try_export_promote_and_stop(self):
        import shutil

        # Isolated git checkout with mock .agents/tools/rapid-site and rapid-compile exercising the
        # documented named-session workflow: live try <SID> -> export-kernels <SID> -> promote <SID> -> stop <SID>.
        repo = self.temp / "site-repo"
        repo.mkdir()
        subprocess.run(["git", "init", "-q"], cwd=repo, check=True)
        subprocess.run(["git", "config", "user.name", "Test"], cwd=repo, check=True)
        subprocess.run(["git", "config", "user.email", "test@example.com"], cwd=repo, check=True)
        (repo / "tools").mkdir()
        shutil.copy2(TOOLS / "rapid", repo / "tools/rapid")
        shutil.copytree(TOOLS / "rapid_lib", repo / "tools/rapid_lib")
        (repo / "kernels/tpc").mkdir(parents=True)
        shutil.copy2(TOOLS.parent / "kernels/Makefile", repo / "kernels/Makefile")
        shutil.copy2(TOOLS.parent / "kernels/tpc/kernels.mk", repo / "kernels/tpc/kernels.mk")
        for hdr in (TOOLS.parent / "kernels/tpc").glob("*.h"):
            shutil.copy2(hdr, repo / "kernels/tpc" / hdr.name)
        old_code = b"O" * 128
        new_code = b"N" * 192
        old_pin = hashlib.sha384(old_code).hexdigest()
        new_pin = hashlib.sha384(new_code).hexdigest()
        new_obj = elf(code=new_code)
        orig_c = b"void main(void) { /* baseline */ }\n"
        (repo / "kernels/tpc/ga_rmsnorm_gaudi2.c").write_bytes(orig_c)
        (repo / "kernels/tpc/direct_sources.txt").write_text(
            "object ga_rmsnorm_gaudi2.o ga_rmsnorm_gaudi2.c\n"
            f"source {hashlib.sha256(orig_c).hexdigest()} ga_rmsnorm_gaudi2.c\n"
        )
        (repo / "gaudium/src/engine/nemochonk/experts").mkdir(parents=True)
        (repo / "gaudium/src/engine/nemochonk/experts/direct_kernels.rs").write_text(
            f'def("ga_rmsnorm_gaudi2.o", pin("{old_pin}"));\n'
        )
        subprocess.run(["git", "add", "kernels", "gaudium", "tools"], cwd=repo, check=True)
        subprocess.run(["git", "commit", "-q", "-m", "base"], cwd=repo, check=True)

        sid = "rapid-261230054500-123456"
        sess_dir = self.temp / "sessions" / sid
        sess_dir.mkdir(parents=True)
        ledger = sess_dir / "client-ledger.jsonl"
        ledger.write_text(
            json.dumps({"ok": True, "cmd": "workload", "workload": {"phase": "prefill", "prefix": 0, "rows": 1024}, "control_ms": 250.0}) + "\n"
            + json.dumps({"ok": True, "cmd": "control", "control_ms": 250.4, "drift_pct": 0.16}) + "\n"
        )

        tools_dir = repo / ".agents/tools"
        tools_dir.mkdir(parents=True)
        fake_cc = tools_dir / "rapid-compile"
        fake_cc.write_text(
            "#!/usr/bin/env python3\n"
            "import pathlib, sys\n"
            f"pathlib.Path(sys.argv[2]).write_bytes({new_obj!r})\n"
        )
        fake_cc.chmod(0o755)
        fake_site = tools_dir / "rapid-site"
        fake_site.write_text(
            "#!/usr/bin/env python3\n"
            "import json, pathlib, sys\n"
            f"sys.path.insert(0, {str(repo / 'tools')!r})\n"
            "from rapid_lib import live\n"
            "args = json.loads(sys.argv[3])\n"
            f"sess = pathlib.Path({str(sess_dir)!r})\n"
            "ledger = sess / 'client-ledger.jsonl'\n"
            "cmd = args.get('cmd')\n"
            "if cmd == 'defaults':\n"
            "    print(json.dumps({'engine': 'HEAD'}))\n"
            "elif cmd == 'locate':\n"
            "    print(json.dumps({'folder': str(sess)}))\n"
            "elif cmd == 'live' and args.get('live_cmd') == 'try':\n"
            "    payload = args['payload']\n"
            "    wire = live.wire_request(payload)\n"
            "    assert all(set(k) == {'target', 'path', 'pin'} for k in wire.get('kernels', ())), wire\n"
            "    raw_reply = {\n"
            "        'ok': True, 'cmd': 'try', 'seq': 1, 'id': payload['id'],\n"
            "        'status': 'ok', 'exact': True, 'phase': 'prefill', 'prefix': 0, 'rows': 1024,\n"
            "        'change': 'kernel=ga_rmsnorm_gaudi2.o', 'med_ms': 230.0, 'control_ms': 250.0,\n"
            "        'delta_pct': 8.0, 'compute_delta_pct': 8.1, 'drift_pct': 0.2, 'signature': 'deadbeef00112233',\n"
            "    }\n"
            "    entry = live.enrich_ledger_entry(raw_reply, payload)\n"
            "    live.append_ledger(ledger, entry)\n"
            "    print(json.dumps(entry, separators=(',', ':')))\n"
            "elif cmd == 'live' and args.get('live_cmd') == 'stop':\n"
            "    print(json.dumps({'ok': True, 'cmd': 'stop', 'status': 'stopping', 'session': args['target']}))\n"
            "else:\n"
            "    sys.exit(1)\n"
        )
        fake_site.chmod(0o755)

        def run_repo(*args):
            return subprocess.run(
                [sys.executable, str(repo / "tools/rapid"), *map(str, args)],
                cwd=repo,
                text=True,
                capture_output=True,
                env={**os.environ, "XDG_CACHE_HOME": str(self.temp / "xdg")},
            )

        edit_c = self.temp / "edited_rmsnorm.c"
        edit_c_bytes = b"void main(void) { /* optimized */ }\n"
        edit_c.write_bytes(edit_c_bytes)

        # 1. Named-session live try writes structured kernel provenance into client-ledger.jsonl.
        t_cmd = run_repo("live", "try", sid, "--id", "win-sid", "--kernel", f"ga_rmsnorm_gaudi2.o:{edit_c}")
        self.assertEqual(t_cmd.returncode, 0, t_cmd.stdout + t_cmd.stderr)
        t_rep = json.loads(t_cmd.stdout)
        self.assertEqual(t_rep["kernels"][0]["text_sha384"], new_pin)
        self.assertEqual(t_rep["kernels"][0]["text_bytes"], len(new_code))

        # 2. Named-session export-kernels resolves <SID> via locate and verifies provenance.
        exp_dir = self.temp / "sid-export"
        e_cmd = run_repo("live", "export-kernels", sid, "1", exp_dir, "--json")
        self.assertEqual(e_cmd.returncode, 0, e_cmd.stdout + e_cmd.stderr)
        e_rep = json.loads(e_cmd.stdout)
        self.assertEqual(e_rep["kernels"][0]["text_sha384"], new_pin)
        self.assertTrue((exp_dir / "ga_rmsnorm_gaudi2.o").is_file())

        # 3. Named-session promote updates exact Rust pin site and direct_sources.txt.
        p_cmd = run_repo("live", "promote", sid, "1", repo, "--json")
        self.assertEqual(p_cmd.returncode, 0, p_cmd.stdout + p_cmd.stderr)
        p_rep = json.loads(p_cmd.stdout)
        self.assertEqual(p_rep["updated_rust_files"], ["gaudium/src/engine/nemochonk/experts/direct_kernels.rs"])
        self.assertIn(new_pin, (repo / "gaudium/src/engine/nemochonk/experts/direct_kernels.rs").read_text())
        self.assertIn(hashlib.sha256(edit_c_bytes).hexdigest(), (repo / "kernels/tpc/direct_sources.txt").read_text())

        # 4. Named-session live stop emits adapter JSON on stdout and concrete promotion checklist on stderr.
        s_cmd = run_repo("live", "stop", sid)
        self.assertEqual(s_cmd.returncode, 0, s_cmd.stdout + s_cmd.stderr)
        s_rep = json.loads(s_cmd.stdout)
        self.assertTrue(s_rep["ok"])
        self.assertIn("Next Steps: Lead Confirmed Win(s) to `main`", s_cmd.stderr)
        self.assertIn(f"tools/rapid live export-kernels {sid} 1", s_cmd.stderr)
        self.assertIn(f"tools/rapid live promote {sid} 1", s_cmd.stderr)

    def assembly_repo(self):
        """A committed engine tree with one C and one assembly kernel, and a stand-in for tpc-clang."""
        repo = self.temp / "asm-repo"
        tpc = repo / "kernels/tpc"
        engine = repo / "gaudium/src/engine"
        tpc.mkdir(parents=True)
        engine.mkdir(parents=True)
        for name in ("kernels/Makefile", "kernels/tpc/kernels.mk"):
            (repo / name).write_bytes((TOOLS.parent / name).read_bytes())
        # The rules name headers as prerequisites, which make looks for.
        for hdr in (TOOLS.parent / "kernels/tpc").glob("*.h"):
            (tpc / hdr.name).write_bytes(hdr.read_bytes())
        (tpc / "nc_relu2_gaudi2.c").write_text("void main(void) {}\n")
        (tpc / self.ASM).write_text(self.asm("nop", self.ASM))
        (tpc / "direct_sources.txt").write_text(
            f"object {self.ASM[:-2]}.o {self.ASM}\nobject nc_relu2_gaudi2.o nc_relu2_gaudi2.c\n"
            + "".join(f"source {hashlib.sha256((tpc/n).read_bytes()).hexdigest()} {n}\n"
                      for n in (self.ASM, "nc_relu2_gaudi2.c")))
        # The object's text follows the code of the source that the command names, not its comments.
        compiler = self.temp / "fake-tpc-clang"
        compiler.write_text(
            f"#!{sys.executable}\n"
            "import hashlib, json, pathlib, re, sys\n"
            f"sys.path.insert(0, {str(TOOLS / 'tests')!r})\n"
            "from test_rapid import RapidTest, assembled, elf\n"
            "tpc, out, *cmd = sys.argv[1:]\n"
            f"with open({str(self.temp / 'commands')!r}, 'a') as f: f.write(json.dumps(cmd) + '\\n')\n"
            "names = [a for a in cmd if a.endswith(('.c', '.s'))]\n"
            "assert len(names) == 1 and (names[0][-1] == 's') == (cmd[1] == '-cc1as'), cmd\n"
            "source = (pathlib.Path(tpc) / names[0]).read_bytes()\n"
            "code = RapidTest.fake_code(source.decode())\n"
            "held = re.search(r'^\\s*\\.incbin \"(.+)\"$', source.decode(), re.M)\n"
            "held = (pathlib.Path(tpc) / held[1]).read_bytes() if held else None\n"
            "blob = assembled(code, held) if names[0].endswith('.s') else elf(code=code)\n"
            "pathlib.Path(out).write_bytes(b'NOP' if '-S' in cmd else blob)\n")
        compiler.chmod(0o755)
        self.pin_file = engine / "pins.rs"
        self.commit(repo, "base")
        return repo, compiler

    ASM = "lbf16_4e_asm_pf_gaudi2.s"
    ASSEMBLE = "tpc-clang -cc1as -triple tpc -target-cpu gaudi2 -filetype obj -instr-compress".split()

    @staticmethod
    def asm(body, name):
        return f"\t.text\nmain:\n\t{body}\n.section .source\n\t.incbin \"{name}\"\n"

    @staticmethod
    def fake_code(source):
        return hashlib.sha256(re.sub(r"//.*\n", "", source).encode()).digest() * 2

    @classmethod
    def fake_pin(cls, source):
        return hashlib.sha384(cls.fake_code(source)).hexdigest()

    def commit(self, repo, message, pins=None):
        # One pin for each source as the stand-in compiles it, unless the test binds others.
        made = {p.stem + ".o": self.fake_pin(p.read_text()) for p in sorted((repo / "kernels/tpc").glob("*.[cs]"))}
        self.pin_file.write_text("".join(f'def("{obj}", pin("{pin}"));\n' for obj, pin in {**made, **(pins or {})}.items()))
        git = ["git", "-C", str(repo), "-c", "user.name=Test", "-c", "user.email=test@example.com"]
        if not (repo / ".git").exists():
            subprocess.run([*git, "init", "-q"], check=True)
        subprocess.run([*git, "add", "-A"], check=True)
        subprocess.run([*git, "commit", "-qm", message], check=True)
        return adapter.revision(repo, "HEAD")

    def test_stale_s0_scan_matches_the_engine_check(self):
        # The words of a_read_of_s0_right_behind_a_move_into_it_is_found in gaudium/tests/direct_kernel_sources.rs.
        def word(lo, hi):
            return lo.to_bytes(16, "little") + hi.to_bytes(16, "little")
        move_lo, load_lo = 0x18_0011_0000_0000_00fc, 0x3f_0000_0000_0007_e000_4dbf_9b24
        move_s0, move_s3 = (word(move_lo, hi) for hi in (0x3_e000_0000_0015_0170, 0x3_e000_0000_0015_0d70))
        load_s0, load_s3 = (word(load_lo, hi) for hi in (0x3_e000_0040_0038_1100, 0x3_e000_0040_0038_110c))
        store_s0 = word(0x7_e000_0000_00fc, 0x400_e008_0000_007c_0000)
        idle = word(0x7_e000_0000_00fc, 0x3_e000_0000_007c_0000)
        self.assertEqual(plans.stale_s0(idle + move_s0 + load_s0), 64)
        self.assertEqual(plans.stale_s0(move_s0 + store_s0), 32)
        for good in (move_s3 + load_s3 + idle, move_s0 + idle + load_s0, move_s3 + load_s0 + store_s0):
            self.assertIsNone(plans.stale_s0(good))
            self.assertEqual(plans.machine_text(elf(code=good)), good)
        # Two half instructions in one word, as tpc-clang -instr-compress assembled this pair.
        half_move, half_load = 0x3 | 5 << 18 | 0x40 << 10, 0x3 | 0x40 << 2
        self.assertEqual(plans.stale_s0(word(half_move, half_load)), 0)
        bad = self.temp / "bad.o"
        bad.write_bytes(elf(code=move_s0 + load_s0))
        with self.assertRaisesRegex(ValueError, "reads S0 at 0x20"):
            live.precompiled_kernel("nc_relu2_gaudi2.o", bad)

    def test_assembly_kernels_build_next_to_c(self):
        import argparse
        repo, compiler = self.assembly_repo()
        rev = adapter.revision(repo, "HEAD")
        edit_c, edit_s, native = self.temp / "edit.c", self.temp / "edit.s", self.temp / "native.s"
        edit_c.write_text("void main(void) { /* edit */ }\n")
        # Comments may name what the assembler would not read.
        edit_s.write_text("// #include \"x.h\"\n/* .include \"y\"\n#if 0 */\n" + self.asm("halt", "nc_relu2_gaudi2.s"))
        native.write_text(self.asm("halt", self.ASM))

        def build(target, *sources, sweep=None):
            out = self.temp / f"out{len(list(self.temp.glob('out*')))}"
            kernels.build(argparse.Namespace(target=target, sources=sources, sweep=sweep, out=out), repo, rev, compiler)
            items = json.loads((out / "variants.json").read_text())
            for item in items:
                self.assertEqual(plans.kernel_files(item["kernel"], out)[1], item["kernel"]["pin"])
            return [item["kernel"] for item in items]

        made = build("nc_relu2_gaudi2.o", edit_c, edit_s)
        self.assertEqual([k["source"] for k in made], ["k01.c", "k02.s"])
        self.assertEqual([k["build"].split()[1] for k in made], ["kernels/tpc/nc_relu2_gaudi2.c"] * 2)
        self.assertEqual(made[1]["build"].split()[2:], [*self.ASSEMBLE, "nc_relu2_gaudi2.s"])
        self.assertEqual(made[1]["pin"], self.fake_pin(edit_s.read_text()))
        self.assertEqual(build(self.ASM[:-2] + ".o", native)[0]["build"].split()[1:],
                         ["kernels/tpc/" + self.ASM, *self.ASSEMBLE, self.ASM])
        self.assertEqual(len(build("nc_relu2_gaudi2.o", edit_c)), 1)

        with self.assertRaisesRegex(ValueError, "built from the assembly source"):
            build(self.ASM[:-2] + ".o", edit_c)
        with self.assertRaisesRegex(ValueError, "no -D selectors"):
            build("nc_relu2_gaudi2.o", edit_s, sweep="A=1,2")
        good = edit_s.read_text()
        for line in ('#include "x.h"', " # if 0", '.include "x.s"', 'main2: .incbin "x"', f'.incbin "{self.ASM}"',
                     '.incbin "nc_relu2_gaudi2.s", 4'):
            edit_s.write_text(good + line + "\n")
            with self.subTest(line=line), self.assertRaisesRegex(ValueError, "line 9 of the assembly source"):
                build("nc_relu2_gaudi2.o", edit_s)
        for name in ("edit.S", "edit.asm"):
            (self.temp / name).write_text(good)
            with self.assertRaisesRegex(ValueError, "must be a .c or .s file"):
                build("nc_relu2_gaudi2.o", self.temp / name)

    def test_changes_takes_assembly_edits_and_only_kernel_edits(self):
        import argparse
        repo, compiler = self.assembly_repo()
        rev = adapter.revision(repo, "HEAD")
        tpc = repo / "kernels/tpc"
        out = self.temp / "changed"
        args = argparse.Namespace(commit="HEAD", active=None, out=out)
        (tpc / self.ASM).write_text(self.asm("halt", self.ASM))
        (tpc / "nc_relu2_gaudi2.c").write_text("void main(void) { /* edit */ }\n")
        self.commit(repo, "edit both")
        kernels.changes(args, repo, rev, compiler)
        items = json.loads((out / "variants.json").read_text())
        self.assertEqual([i["id"] for i in items], [self.ASM.removesuffix("_gaudi2.s"), "nc_relu2", "combined"])
        for kernel in items[2]["kernels"]:
            plans.kernel_files(kernel, out)
        self.assertEqual(items[0]["kernel"]["build"].split()[1:12],
                         ["kernels/tpc/" + self.ASM, *self.ASSEMBLE, self.ASM])
        base = adapter.revision(repo, "HEAD")
        args.out = self.temp / "refused"
        (tpc / self.ASM).write_text('#include "x.h"\n' + self.asm("halt", self.ASM))
        self.commit(repo, "needs a header")
        with self.assertRaisesRegex(ValueError, "#include"):
            kernels.changes(args, repo, base, compiler)
        base = adapter.revision(repo, "HEAD")
        (tpc / self.ASM).write_text(self.asm("nop", self.ASM))
        with (tpc / "kernels.mk").open("a") as f:
            f.write("# edit\n")
        self.commit(repo, "recipe too")
        with self.assertRaisesRegex(ValueError, "unchanged headers and recipes"):
            kernels.changes(args, repo, base, compiler)

    def test_changes_checks_the_pin_at_the_target_itself(self):
        import argparse
        repo, compiler = self.assembly_repo()
        tpc = repo / "kernels/tpc"
        native, other = self.ASM[:-2] + ".o", "nc_relu2_gaudi2.o"
        base = adapter.revision(repo, "HEAD")
        old = self.fake_pin((tpc / self.ASM).read_text())
        edited = self.asm("halt", self.ASM)
        new = self.fake_pin(edited)
        args = argparse.Namespace(commit="HEAD", active=None, out=self.temp / "bound")
        # The new digest is in the engine, but at another kernel. The edited one keeps its stale pin.
        (tpc / self.ASM).write_text(edited)
        self.commit(repo, "pin at the wrong target", {native: old, other: new})
        with self.assertRaisesRegex(ValueError, f"{native} did not reproduce its pin.*{new[:16]}.*binds {old[:16]}"):
            kernels.changes(args, repo, base, compiler)
        # A pin that no kernel can be tied to does not count either.
        self.pin_file.write_text(f'const LOST: [u8; 48] = pin("{new}");\n')
        subprocess.run(["git", "-C", repo, "-c", "user.name=T", "-c", "user.email=t@example.com", "commit", "-qam", "unbound",
                        "--amend"], check=True)
        with self.assertRaisesRegex(ValueError, f"can be tied to {native}"):
            kernels.changes(args, repo, base, compiler)
        self.assertFalse(args.out.exists())
        # A site that matches does not clear another one of this target that cannot be read, whatever pin that one holds.
        # live promote refuses the same scan.
        for held in (old, new):
            self.pin_file.write_text(
                f'fn a() {{ load("{native}", pin("{new}")); }}\n'
                'fn b(dir: &Path) {\n    use crate::engine::direct_abi::admit_object;\n'
                f'    let bytes = std::fs::read(dir.join("{native}")).or_else(|_| std::fs::read(alternate))?;\n'
                f'    let spec = KernelSpec {{ text_sha384: pin("{held}"), scalar_words: 1 }};\n'
                f'    admit_object("{native}", spec, &bytes, None)?;\n}}\n')
            subprocess.run(["git", "-C", repo, "-c", "user.name=T", "-c", "user.email=t@example.com", "commit", "-qa",
                            "--amend", "-m", f"unread site with {held[:8]}"], check=True)
            scan = promote.scan_engine_pins(repo)
            self.assertEqual(scan["obj_to_pins"][native], [new])
            with self.assertRaisesRegex(ValueError, "refusing"):
                promote.plan_pin_edits(repo, scan, {native: "e" * 96})
            with self.assertRaisesRegex(ValueError, f"cannot check {native} in .*refusing"):
                kernels.changes(args, repo, base, compiler)
        self.assertFalse(args.out.exists())
        # The original engine had this text at another kernel. For this target it is still a change.
        subprocess.run(["git", "-C", repo, "reset", "-q", "--hard", base], check=True)
        (repo / "note").write_text("x")
        base = self.commit(repo, "text known elsewhere", {other: new})
        (tpc / self.ASM).write_text(edited)
        self.commit(repo, "edit", {other: new})
        kernels.changes(args, repo, base, compiler)
        self.assertEqual([v["kernel"]["pin"] for v in json.loads((args.out / "variants.json").read_text())], [new])
        # Only a comment changed, so this target runs the same text.
        base = adapter.revision(repo, "HEAD")
        (tpc / self.ASM).write_text("// note\n" + edited)
        self.commit(repo, "comment", {other: new})
        args.out = self.temp / "same"
        with self.assertRaisesRegex(ValueError, "no instruction changes"):
            kernels.changes(args, repo, base, compiler)
        # The original engine binds no pin of this target readably, but holds this very text in a site that may be the
        # target's. That is no sign of a change, whether the site names the target or not.
        for lost in ('fn b(dir: &Path) {\n    use crate::engine::direct_abi::admit_object;\n'
                     f'    let bytes = std::fs::read(dir.join("{native}")).or_else(|_| std::fs::read(alternate))?;\n'
                     f'    let spec = KernelSpec {{ text_sha384: pin("{new}"), scalar_words: 1 }};\n'
                     f'    admit_object("{native}", spec, &bytes, None)?;\n}}\n',
                     f'const LOST: [u8; 48] = pin("{new}");\n'):
            (tpc / self.ASM).write_text(edited)
            self.pin_file.write_text(lost)
            subprocess.run(["git", "-C", repo, "-c", "user.name=T", "-c", "user.email=t@example.com", "commit", "-qam",
                            "base that cannot be read"], check=True)
            base = adapter.revision(repo, "HEAD")
            self.assertEqual(promote.scan_engine_pins(repo)["obj_to_pins"], {})
            (tpc / self.ASM).write_text("// note\n" + edited)
            self.commit(repo, "readable pin and a comment")
            with self.assertRaisesRegex(ValueError, f"cannot check {native} in {base[:12]}: refusing"):
                kernels.changes(args, repo, base, compiler)
            self.assertFalse(args.out.exists())

    def test_promote_needs_the_winning_source_inside_an_assembly_object(self):
        import contextlib
        import io
        repo, compiler = self.assembly_repo()
        rev = adapter.revision(repo, "HEAD")
        target = self.ASM[:-2] + ".o"
        cache = self.temp / "cache"
        plain = self.asm("halt", self.ASM)

        def attempt(text, name="win.s"):
            source = self.temp / name
            source.write_text(text)
            said = io.StringIO()
            with contextlib.redirect_stderr(said):
                spec = live.compile_kernel(repo, rev, target, source, cache, compiler)
            return spec, said.getvalue()

        def ledger(spec):
            path = self.temp / "win.jsonl"
            path.write_text(json.dumps(live.enrich_ledger_entry(
                dict(ok=True, cmd="try", seq=1, id="win", status="ok", exact=True),
                live.build_try_request("win", kernel_specs=[spec]))) + "\n")
            return path

        def tree():
            return {p: p.read_bytes() for p in repo.rglob("*") if p.is_file() and ".git" not in p.parts}
        before = tree()

        def refused(spec, reason):
            for force in (False, True):
                with self.assertRaisesRegex(ValueError, f"refusing to promote {target}.*{reason}"):
                    promote.promote_try(ledger(spec), "1", repo, compiler=compiler, force=force)
            self.assertEqual(tree(), before)

        # Without the .source section: built for a test with a warning, never promoted.
        bare, said = attempt("\t.text\nmain:\n\thalt\n", "bare.s")
        self.assertIn("live promote refuses it", said)
        self.assertIn(f'.incbin "{self.ASM}"', said)
        refused(bare, "does not hold its source")
        out = promote.export_kernels(ledger(bare), "1", self.temp / "export")
        self.assertIn("cannot be promoted", Path(out["manifest"]).read_text())

        # Two versions that differ in a comment have one pin and keep an object each.
        first, said = attempt("// first\n" + plain, "first.s")
        self.assertEqual(said, "")
        second, _ = attempt("// second\n" + plain, "second.s")
        self.assertEqual(first["pin"], second["pin"])
        self.assertNotEqual(first["path"], second["path"])
        for spec in (first, second):
            self.assertEqual(plans.elf_section(Path(spec["path"]).read_bytes(), ".source"), Path(spec["source"]).read_bytes())
        self.assertEqual(attempt("// first\n" + plain, "first.s")[0], first)

        # The object of one version with the source of the other, as the shared cache once made it.
        mixed = dict(second, path=first["path"], object_sha256=first["object_sha256"])
        refused(mixed, "differs from the source file")
        # The file changed after the try. --force skips the digest of the ledger, not this.
        Path(first["source"]).write_text("// later\n" + plain)
        with self.assertRaisesRegex(ValueError, "refusing to promote"):
            promote.promote_try(ledger(first), "1", repo, compiler=compiler, force=True)
        self.assertEqual(tree(), before)
        promote.promote_try(ledger(second), "1", repo, compiler=compiler)
        self.assertEqual((repo / "kernels/tpc" / self.ASM).read_bytes(), Path(second["source"]).read_bytes())

    def test_live_assembly_check_try_export_and_promote(self):
        repo, compiler = self.assembly_repo()
        rev = adapter.revision(repo, "HEAD")
        cross, native = self.temp / "cross.s", self.temp / "native.s"
        cross.write_text(self.asm("lookup V1, V2; nop; nop; st_l_v 0x40, V1", "nc_relu2_gaudi2.s"))
        native.write_text(self.asm("halt; nop; nop; nop", self.ASM))
        native_o = self.ASM[:-2] + ".o"

        # The source itself is audited, with one assembler run and no -S.
        report = live.check_kernel(repo, rev, "nc_relu2_gaudi2.o", cross, compiler=compiler, save_asm=self.temp / "asm")
        self.assertTrue(report["ok"], report)
        self.assertEqual((report["nops"], report["st_l_v"], report["saved_asm"]), (2, 1, None))
        self.assertFalse((self.temp / "asm").exists())
        self.assertRegex(" ".join(report["warnings"]), "--save-asm wrote nothing.*16,384 B")
        commands = [json.loads(line) for line in (self.temp / "commands").read_text().splitlines()]
        self.assertEqual(commands, [[*self.ASSEMBLE, "nc_relu2_gaudi2.s"]])
        bare = self.temp / "bare.s"
        bare.write_text("main:\n\t.rept 2\n\tnop\n\t.endr\n")
        warned = " ".join(live.check_kernel(repo, rev, "nc_relu2_gaudi2.o", bare, compiler=compiler)["warnings"])
        self.assertRegex(warned, 'live promote refuses it.*.incbin "nc_relu2_gaudi2.s"')
        self.assertIn("before macros", warned)
        # The compiler writes NOP for C kernels.
        self.assertEqual(live.check_kernel(repo, rev, "nc_relu2_gaudi2.o", repo / "kernels/tpc/nc_relu2_gaudi2.c",
                                           compiler=compiler)["nops"], 1)
        with self.assertRaisesRegex(ValueError, "no -D selectors"):
            live.compile_kernel(repo, rev, "nc_relu2_gaudi2.o", cross, self.temp / "cache", compiler, ["-DA=1"])

        specs = [live.compile_kernel(repo, rev, target, source, self.temp / "cache", compiler)
                 for target, source in ((native_o, native), ("nc_relu2_gaudi2.o", cross))]
        self.assertEqual([s["pin"] for s in specs], [self.fake_pin(p.read_text()) for p in (native, cross)])
        ledger = self.temp / "ledger.jsonl"
        with ledger.open("w") as f:
            for seq, spec in enumerate(specs, 1):
                f.write(json.dumps(live.enrich_ledger_entry(
                    dict(ok=True, cmd="try", seq=seq, id=f"asm-{seq}", status="ok", exact=True),
                    live.build_try_request(f"asm-{seq}", kernel_specs=[spec]))) + "\n")
            both = [dict(specs[0], source=str(native)), dict(specs[1])]
            f.write(json.dumps(dict(ok=True, cmd="try", seq=3, id="both", status="ok", exact=True,
                                    kernels=live.kernel_provenance(both))) + "\n")
        # Two sources with one name keep their language when the export renames the second.
        (self.temp / "other").mkdir()
        same = self.temp / "other/native.s"
        same.write_bytes(cross.read_bytes())
        self.assertEqual(promote._plan_export_source_names(
            [dict(target=native_o, source=native), dict(target="nc_relu2_gaudi2.o", source=same)]),
            ["native.s", "nc_relu2_gaudi2.s"])
        out = promote.export_kernels(ledger, "both", self.temp / "export")
        self.assertEqual([k["exported_source"] for k in out["kernels"]], ["sources/native.s", "sources/cross.s"])

        # A winner in assembly never lands in a .c file, alone or beside a good one.
        def tree():
            return {p: p.read_bytes() for p in repo.rglob("*") if p.is_file() and ".git" not in p.parts}
        before = tree()
        for selector in ("2", "both"):
            for force in (False, True):
                with self.assertRaisesRegex(ValueError, "does not change the language"):
                    promote.promote_try(ledger, selector, repo, compiler=compiler, force=force)
        self.assertEqual(tree(), before)
        promote.promote_try(ledger, "1", repo, compiler=compiler)
        self.assertEqual((repo / "kernels/tpc" / self.ASM).read_bytes(), native.read_bytes())
        self.assertIn(specs[0]["pin"], self.pin_file.read_text())
        self.assertIn(f"source {specs[0]['source_sha256']} {self.ASM}", (repo / "kernels/tpc/direct_sources.txt").read_text())

    def test_live_start_multicard_and_all_models_resolution(self):
        # Default model/card pairing mirrors plan/run: 1..3 -> nano, 4..8 -> flash, flash -> 4 cards.
        d1 = live.resolve_live_start()
        self.assertEqual((d1["model"], d1["cards"], d1["context"], d1["runner"], d1["family"]),
                         ("nano", 1, 8192, "rapid-stage", "nemochonk"))
        d2 = live.resolve_live_start(cards=2)
        self.assertEqual((d2["model"], d2["cards"], d2["runner"]), ("nano", 2, "rapid-stage"))
        d4 = live.resolve_live_start(cards=4)
        self.assertEqual((d4["model"], d4["cards"], d4["runner"]), ("flash", 4, "rapid-stage"))
        fl = live.resolve_live_start(model="flash")
        self.assertEqual((fl["model"], fl["cards"], fl["runner"]), ("flash", 4, "rapid-stage"))
        fl8 = live.resolve_live_start(model="flash", cards=8, context=32768, kv="fp8", reserve_mib="0", idle=300)
        self.assertEqual((fl8["cards"], fl8["context"], fl8["kv"], fl8["reserve_mib"], fl8["idle"]),
                         (8, 32768, "fp8", "0", 300))

        # Every single-card Direct model resolves to rapid-family and refuses unsupported configs off card.
        for model, (default_ctx, cap, step) in plans.DIRECT.items():
            with self.subTest(model=model):
                res = live.resolve_live_start(model=model)
                self.assertEqual(res["model"], model)
                self.assertEqual(res["cards"], 1)
                self.assertEqual(res["context"], default_ctx)
                self.assertEqual(res["kv"], "bf16")
                self.assertEqual(res["reserve_mib"], "0")
                self.assertEqual(res["runner"], "rapid-family")
                self.assertEqual(res["family"], plans.ADAPTER[model])
                with self.assertRaisesRegex(ValueError, "rapid-family"):
                    live.resolve_live_start(model=model, cards=2)
                with self.assertRaisesRegex(ValueError, "BF16 KV"):
                    live.resolve_live_start(model=model, kv="fp8")
                with self.assertRaisesRegex(ValueError, "reserve"):
                    live.resolve_live_start(model=model, reserve_mib="64")
                with self.assertRaisesRegex(ValueError, "--context"):
                    live.resolve_live_start(model=model, context=cap + step)
                with self.assertRaisesRegex(ValueError, "--context"):
                    live.resolve_live_start(model=model, context=step + 1)

        # Invalid NemoChonk and global live start parameters fail off card.
        for bad in (
            dict(model="unknown"),
            dict(cards=0),
            dict(cards=9),
            dict(idle=0),
            dict(idle=901),
            dict(kv="int8"),
            dict(model="nano", context=1000),
            dict(model="nano", reserve_mib="-1"),
            dict(model="nano", reserve_mib="99999"),
        ):
            with self.assertRaises(ValueError):
                live.resolve_live_start(**bad)

        # CLI live start exposes --cards and all models, and refuses invalid combinations before site calls.
        help_start = run("live", "start", "--help")
        self.assertIn("--cards", help_start)
        self.assertIn("holo4-27b", help_start)
        self.assertIn("holo4-35b", help_start)
        err_mc = run("live", "start", "--model", "gemma4", "--cards", "2", success=False)
        self.assertIn("rapid-family", err_mc)
        err_kv = run("live", "start", "--model", "qwen3.8", "--kv", "fp8", success=False)
        self.assertIn("BF16 KV", err_kv)
        err_res = run("live", "start", "--model", "nano", "--reserve-mib", "99999", success=False)
        self.assertIn("reserve-mib", err_res)

    def test_live_pipeline_and_nested_workload_control_ms(self):
        wl = live.build_workload_request("prefill", prefix=0, rows=4096, tile=1024, pipeline=2)
        self.assertEqual(wl["pipeline"], 2)
        with self.assertRaisesRegex(ValueError, "pipeline"):
            live.build_workload_request("prefill", prefix=0, rows=1024, tile=1024, pipeline=2)
        with self.assertRaisesRegex(ValueError, "pipeline"):
            live.build_workload_request("decode", prefix=1024, rows=1, pipeline=2)
        with self.assertRaisesRegex(ValueError, "tile"):
            live.build_workload_request("decode", prefix=1024, rows=1, tile=2)

        tr = live.build_try_request("pipe2", tile=1024, pipeline=2)
        self.assertEqual(tr["pipeline"], 2)
        with self.assertRaisesRegex(ValueError, "either priority weights or an explicit --order"):
            live.build_try_request("both", priority='{"matrix":1}', order_path="/tmp/a.order", order_sha384="a" * 96)

        self.assertIn("--pipeline", run("live", "workload", "--help"))
        self.assertIn("--pipeline", run("live", "try", "--help"))

        # Runner workload responses store control_ms inside nested `workload`; top20 and drift checks must read it.
        ledger = self.temp / "nested-ledger.jsonl"
        entries = [
            {"ok": True, "cmd": "workload", "workload": {"phase": "prefill", "prefix": 0, "rows": 4096, "control_ms": 200.0}},
            {"ok": True, "cmd": "control", "control_ms": 201.0, "drift_pct": 0.5},
            {"ok": True, "cmd": "try", "seq": 1, "id": "pipe2", "status": "ok", "exact": True,
             "phase": "prefill", "prefix": 0, "rows": 4096, "change": "pipeline=2",
             "med_ms": 180.0, "control_ms": 200.0, "delta_pct": 10.0, "compute_delta_pct": 10.0,
             "drift_pct": 0.5, "signature": "1122334455667788"},
        ]
        ledger.write_text("".join(json.dumps(e) + "\n" for e in entries))
        top_md = self.temp / "top20.md"
        live.update_top20(ledger, top_md, session_label="nested-test")
        text = top_md.read_text()
        self.assertIn("200.000", text)
        self.assertIn("pipe2", text)
        self.assertIn("above drift — confirm & promote", text)
        leaders = live.above_drift_leaders(ledger)
        self.assertEqual([x["id"] for x in leaders], ["pipe2"])

    def test_holo4_models_and_init_defaults(self):
        for model in ("holo4-27b", "holo4-35b"):
            with self.subTest(model=model):
                self.assertIn(model, plans.MODELS)
                self.assertIn(model, plans.WINDOWS)
                self.assertEqual(plans.ADAPTER[model], "qwen3")
                self.assertEqual(plans.RATED[model], 262144)
                out = run("plan", "prefill", "--model", model, "--replay", "max")
                self.assertIn(f"NO REPLAY OF {model} HAS RUN ON A CARD", out)
                self.assertIn("262144 context", out)

        # init picks model-aware default cards (flash -> 4) and rows (qwen4 -> 32) and refuses --baseline on DIRECT.
        flash_items = json.loads(run("init", "prefill", "--model", "flash", "--rows", "4096"))
        self.assertTrue(any(item.get("pipeline") == 2 for item in flash_items), flash_items)
        qwen4_items = json.loads(run("init", "prefill", "--model", "qwen4"))
        self.assertEqual(len(qwen4_items), 20)
        err_base = run("init", "prefill", "--model", "gemma4", "--baseline", '{"prefill":{"chain":true}}', success=False)
        self.assertIn("Remove --baseline", err_base)

    def test_cli_ergonomics_orders_str_control_samples_and_try_flags(self):
        import socket
        import threading

        # 1. orders.graphs() and captures.unpack() accept str paths as well as Path (#1408).
        body = "M10;V20,0"
        key = orders.sha(body.encode())
        gfile = self.temp / "graphs.tsv"
        gfile.write_text(f"{key}\t1\t{body}\n")
        self.assertIn(key, orders.graphs(str(gfile)))
        self.assertEqual(captures.unpack(str(gfile))[1], f"{key}\t1\t{body}\n")

        # 2. parse_kernel_arg accepts TARGET=PATH and TARGET:PATH.
        obj = self.temp / "sample.o"
        obj.write_bytes(elf(code=b"K" * 64))
        self.assertEqual(live.parse_kernel_arg(f"nc_relu2_gaudi2.o={obj}"), ("nc_relu2_gaudi2.o", obj.resolve()))
        self.assertEqual(live.parse_kernel_arg(f"nc_relu2_gaudi2.o:{obj}"), ("nc_relu2_gaudi2.o", obj.resolve()))

        # 3. live try with --phase/--prefix/--rows prints actionable hint pointing to live workload.
        for bad_flag in (["--phase", "prefill"], ["--prefix", "65536"], ["--rows", "1024"]):
            err = run("live", "try", self.temp / "unused.sock", "cand-1", *bad_flag, success=False)
            self.assertIn("live workload", err)

        # 4. live control --samples N and live try positional ID + -k TARGET=PATH work over socket.
        sock_path = self.temp / "ergo.sock"
        seen = []
        def serve():
            srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            srv.bind(str(sock_path))
            srv.listen(4)
            srv.settimeout(5.0)
            try:
                for _ in range(2):
                    conn, _ = srv.accept()
                    with conn:
                        req = json.loads(conn.recv(65536).decode("utf-8").strip())
                        seen.append(req)
                        if req.get("cmd") == "control":
                            rep = {"ok": True, "cmd": "control", "exact": True, "samples": req.get("samples", 5)}
                        else:
                            rep = {"ok": True, "cmd": "try", "id": req["id"], "status": "ok", "exact": True}
                        conn.sendall((json.dumps(rep) + "\n").encode("utf-8"))
            finally:
                srv.close()

        t = threading.Thread(target=serve, daemon=True)
        t.start()
        for _ in range(50):
            if sock_path.exists():
                break
            time.sleep(0.02)
        ctrl = json.loads(run("live", "control", sock_path, "--samples", "7"))
        self.assertEqual((ctrl["ok"], ctrl["samples"]), (True, 7))
        self.assertEqual(seen[0], {"cmd": "control", "samples": 7})

        tried = json.loads(run("live", "try", sock_path, "pos-id-1", "-k", f"nc_relu2_gaudi2.o={obj}"))
        t.join(timeout=3.0)
        self.assertEqual((tried["ok"], tried["id"]), (True, "pos-id-1"))
        self.assertEqual(seen[1]["id"], "pos-id-1")
        self.assertEqual(seen[1]["kernels"][0]["target"], "nc_relu2_gaudi2.o")

        # Out-of-range --samples on live control is refused locally.
        self.assertIn("samples", run("live", "control", sock_path, "--samples", "1", success=False))
        # Conflicting positional and --id is refused.
        self.assertIn("conflicting", run("live", "try", sock_path, "a", "--id", "b", success=False))

    def _pack_rapidrec(self, blocks, generate, score_rows, text_ids=None, near=32):
        """Build exact RAPIDREC v1 bytes matching Rust group::record_bytes."""
        import math
        count = blocks * (1 + generate)
        self.assertEqual(len(score_rows), count)
        if text_ids is None:
            text_ids = [1 if (i % (1 + generate) == generate and i + 1 < count) else None for i in range(count)]

        def fold64(scores):
            h = 0x9E3779B97F4A7C15
            for v in scores:
                bits = struct.unpack("<I", struct.pack("<f", float(v)))[0]
                x = ((h ^ bits) * 0x00000100000001B3) & 0xFFFFFFFFFFFFFFFF
                h = ((x << 23) | (x >> (64 - 23))) & 0xFFFFFFFFFFFFFFFF
            return h

        picks, marks, lses, losses, tops = [], [], [], [], []
        for scores, tid in zip(score_rows, text_ids, strict=True):
            f32s = [struct.unpack("<f", struct.pack("<f", float(x)))[0] for x in scores]
            finite = bool(f32s) and all(math.isfinite(x) for x in f32s)
            best_idx = max(range(len(f32s)), key=lambda idx: f32s[idx]) if finite else 0
            picks.append(best_idx)
            marks.append(fold64(f32s))
            if finite:
                m = max(f32s)
                row_lse = m + math.log(sum(math.exp(x - m) for x in f32s))
                row_loss = (row_lse - f32s[tid]) if tid is not None else float("nan")
            else:
                row_lse = float("nan")
                row_loss = float("nan")
            lses.append(row_lse)
            losses.append(row_loss)
            ranked = sorted(enumerate(f32s), key=lambda kv: (-kv[1], kv[0]))[:near] if finite else [(0, float("nan"))]
            padded = ranked + [(0xFFFFFFFF, float("nan"))] * (near - len(ranked))
            tops.append(padded)

        out = bytearray(b"RAPIDREC")
        out += struct.pack("<5I", 1, blocks, generate, near, count)
        out += struct.pack(f"<{count}i", *picks)
        out += struct.pack(f"<{count}Q", *marks)
        out += struct.pack(f"<{count}f", *lses)
        out += struct.pack(f"<{count}f", *losses)
        for row_top in tops:
            for tok_id, sc in row_top:
                out += struct.pack("<If", tok_id, sc)
        return bytes(out)

    def test_cross_build_record_comparison_and_report_against(self):
        import math
        blocks, generate, vocab = 3, 2, 96
        count = blocks * (1 + generate)
        base_rows = [
            [8.0 if v == r + 4 else -0.04 * v + 0.02 * r for v in range(vocab)]
            for r in range(count)
        ]
        raw_base = self._pack_rapidrec(blocks, generate, base_rows)
        rec_base = results.read_record(raw_base)
        self.assertEqual((rec_base["blocks"], rec_base["generate"], rec_base["count"]), (blocks, generate, count))

        # 1. Corrupt RAPIDREC payloads are rejected cleanly.
        with self.assertRaisesRegex(ValueError, "RAPIDREC"):
            results.read_record(b"BADMAGIC" + raw_base[8:])
        bad_ver = bytearray(raw_base)
        struct.pack_into("<I", bad_ver, 8, 2)
        with self.assertRaisesRegex(ValueError, "version"):
            results.read_record(bad_ver)
        with self.assertRaisesRegex(ValueError, "size mismatch"):
            results.read_record(raw_base[:-1])
        bad_loss = bytearray(raw_base)
        struct.pack_into("<f", bad_loss, 28 + 16 * count, float("inf"))
        with self.assertRaisesRegex(ValueError, "infinite loss"):
            results.read_record(bad_loss)
        bad_dup = bytearray(raw_base)
        top_off = 28 + 20 * count
        first_id = struct.unpack_from("<I", bad_dup, top_off)[0]
        struct.pack_into("<I", bad_dup, top_off + 8, first_id)
        with self.assertRaisesRegex(ValueError, "duplicate token id"):
            results.read_record(bad_dup)
        bad_sort = bytearray(raw_base)
        struct.pack_into("<f", bad_sort, top_off + 4, -5.0)
        struct.pack_into("<f", bad_sort, top_off + 12, 5.0)
        with self.assertRaisesRegex(ValueError, "unsorted"):
            results.read_record(bad_sort)

        # Small vocabulary (< near) padding validation.
        raw_small = self._pack_rapidrec(1, 0, [[2.0, 1.0, 0.0, -1.0]])
        rec_small = results.read_record(raw_small)
        self.assertEqual(len(rec_small["rows"][0]["top"]), 4)
        bad_pad = bytearray(raw_small)
        struct.pack_into("<If", bad_pad, 28 + 20 + 5 * 8, 7, 0.0)
        with self.assertRaisesRegex(ValueError, "after padding"):
            results.read_record(bad_pad)

        # 2. Exact, same-tokens, unfed divergence, fed divergence, and Bregman KL lower-bound check.
        same_rows = [list(r) for r in base_rows]
        for v in range(25, vocab):
            same_rows[1][v] -= 0.35
            same_rows[5][v] += 0.25
        raw_same = self._pack_rapidrec(blocks, generate, same_rows)

        unfed_rows = [list(r) for r in base_rows]
        unfed_rows[2][80] = 14.0  # check k == generate == 2 (not fed into decode step)
        raw_unfed = self._pack_rapidrec(blocks, generate, unfed_rows)

        fed_rows = [list(r) for r in base_rows]
        fed_rows[4][85] = 16.0  # block 1, check k == 1 < generate (fed into decode step)
        raw_fed = self._pack_rapidrec(blocks, generate, fed_rows)

        def full_kl(p_sc, q_sc):
            mp, mq = max(p_sc), max(q_sc)
            zp = mp + math.log(sum(math.exp(x - mp) for x in p_sc))
            zq = mq + math.log(sum(math.exp(x - mq) for x in q_sc))
            return sum(math.exp(sp - zp) * ((sp - zp) - (sq - zq)) for sp, sq in zip(p_sc, q_sc, strict=True))

        for cand_rows, raw_cand in ((same_rows, raw_same), (unfed_rows, raw_unfed), (fed_rows, raw_fed)):
            rec_cand = results.read_record(raw_cand)
            for i in range(count):
                bound = results.record_row_divergence(
                    rec_base["rows"][i], rec_base["near"], rec_cand["rows"][i], rec_cand["near"]
                )
                truth = full_kl(base_rows[i], cand_rows[i])
                self.assertGreaterEqual(bound, 0.0)
                self.assertLessEqual(bound, truth + 1e-5)

        # 3. Direct .record CLI comparisons (`tools/rapid compare`).
        f_base = self.temp / "build-a.record"
        f_same = self.temp / "build-same.record"
        f_unfed = self.temp / "build-unfed.record"
        f_fed = self.temp / "build-fed.record"
        f_base.write_bytes(raw_base)
        f_same.write_bytes(raw_same)
        f_unfed.write_bytes(raw_unfed)
        f_fed.write_bytes(raw_fed)

        out_exact = run("compare", f_base, f_base)
        self.assertIn("REPLAY EXACT", out_exact)
        self.assertIn("Records are bit-exact", out_exact)
        j_exact = json.loads(run("compare", f_base, f_base, "--json"))
        self.assertTrue(j_exact["ok"] and j_exact["exact"])
        self.assertEqual(j_exact["rounds"][0]["status"], "ok")

        proc_same = subprocess.run([sys.executable, TOOLS / "rapid", "compare", str(f_base), str(f_same)],
                                   text=True, capture_output=True)
        self.assertEqual(proc_same.returncode, 1)
        self.assertIn("REPLAY SAME TOKENS", proc_same.stdout)
        self.assertIn("Perplexity ratio", proc_same.stdout)
        self.assertIn("Both controls fed identical tokens", proc_same.stdout)

        proc_unfed = subprocess.run([sys.executable, TOOLS / "rapid", "compare", str(f_base), str(f_unfed), "--json"],
                                    text=True, capture_output=True)
        self.assertEqual(proc_unfed.returncode, 1)
        j_unfed = json.loads(proc_unfed.stdout)
        self.assertEqual((j_unfed["rounds"][0]["status"], j_unfed["rounds"][0]["wrong"], j_unfed["rounds"][0]["fed_wrong"]),
                         ("wrong-tokens", 1, 0))

        proc_fed = subprocess.run([sys.executable, TOOLS / "rapid", "compare", str(f_base), str(f_fed)],
                                  text=True, capture_output=True)
        self.assertEqual(proc_fed.returncode, 1)
        self.assertIn("REPLAY DIVERGED", proc_fed.stdout)
        self.assertIn("Generated token trajectory diverged", proc_fed.stdout)
        self.assertIn("Drift by depth", proc_fed.stdout)

        # 4. Full session folder comparisons & `report --against` with cryptographic digest cross-checks.
        bundle = self.temp / "rec-bundle"
        run("plan", "prefill", "--model", "gemma4", "--replay", "12288", "--generate", "2", "--count", "1", "--out", bundle)
        arms = [
            ("control", "ok", [(0, 3)], None),
            ("vector-first", "ok", [(0, 3)], None),
            ("control", "ok", [(0, 2)], None),
        ]

        def make_session_dir(name, raw_rec, *, input_fill="a", control_digest=None):
            sdir = self.temp / name
            (sdir / "out").mkdir(parents=True)
            shutil.copytree(bundle, sdir / "bundle")
            log_text = self.replay_log(bundle, arms, generate=2, window=0, expect=False)
            if input_fill != "a":
                log_text = log_text.replace("RAPID\tinput\t12288\t" + "a" * 96,
                                            "RAPID\tinput\t12288\t" + input_fill * 96, 1)
            rec_digest = control_digest or results.read_record(raw_rec)["digest"]
            old_ctrl_digest = hashlib.sha384(f"{[(0, 3)]}:{True}".encode()).hexdigest()
            log_text = log_text.replace(old_ctrl_digest, rec_digest)
            (sdir / "out/runner.log").write_text(log_text)
            (sdir / "out/replay-001.record").write_bytes(raw_rec)
            return sdir

        sess_a = make_session_dir("sess-build-a", raw_base)
        sess_b_exact = make_session_dir("sess-build-b-exact", raw_base)
        sess_b_drift = make_session_dir("sess-build-b-drift", raw_same)
        sess_other_input = make_session_dir("sess-other-stream", raw_base, input_fill="b")
        sess_tampered = make_session_dir("sess-tampered", raw_same, control_digest=rec_base["digest"])

        cmp_sess = run("compare", sess_a, sess_b_exact)
        self.assertIn("Verified matching token stream", cmp_sess)
        self.assertIn("EXACT at all 9 checked positions", cmp_sess)

        rep_exact = run("report", sess_b_exact, "--against", sess_a)
        self.assertIn("Against reference (replay-001.record", rep_exact)
        self.assertIn("EXACT at all 9 checked positions", rep_exact)
        rep_json = json.loads(run("report", sess_b_exact, "--against", sess_a, "--json"))
        self.assertTrue(rep_json["ok"])
        self.assertEqual(rep_json["against"][0]["status"], "ok")

        proc_rep_drift = subprocess.run(
            [sys.executable, TOOLS / "rapid", "report", str(sess_b_drift), "--against", str(sess_a)],
            text=True, capture_output=True,
        )
        self.assertEqual(proc_rep_drift.returncode, 1)
        self.assertIn("SAME TOKENS, scores not bit-equal", proc_rep_drift.stdout)
        self.assertIn("Control differed from reference record in round 1 (REPLAY SAME TOKENS). Exit 1.", proc_rep_drift.stdout)

        # Different input token streams and tampered .record files are refused (exit 2).
        self.assertIn("different token streams", run("compare", sess_a, sess_other_input, success=False))
        self.assertIn("digest does not match", run("compare", sess_a, sess_tampered, success=False))


if __name__ == "__main__":
    unittest.main()
