"""Host-only tests. No queue helper or model is needed."""
import hashlib
import json
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import unittest

TOOLS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TOOLS))
from rapid_lib import adapter, captures, orders, plans, results


def run(*args, success=True):
    cmd = subprocess.run([sys.executable, TOOLS/"rapid", *map(str,args)], text=True,
                         capture_output=True)
    if (cmd.returncode == 0) != success:
        raise AssertionError(cmd.stdout + cmd.stderr)
    return cmd.stdout if success else cmd.stderr


def elf(bits=32, symbol=b".text", code=b"Z"*64):
    n, width = (52,40) if bits == 32 else (64,64)
    table = 192
    data = bytearray(table+width*3)
    data[:7] = b"\x7fELF" + bytes([1 if bits == 32 else 2, 1, 1])
    struct.pack_into("<I" if bits==32 else "<Q",data,32 if bits==32 else 40,table)
    struct.pack_into("<HHH",data,n-6,width,3,1)
    names = b"\0"+symbol+b"\0"
    for index, (start, content) in enumerate([(80,names),(112,code)],1):
        data[start:start+len(content)] = content
        offset = table+index*width
        struct.pack_into("<II",data,offset,index-1,3 if index==1 else 1)
        struct.pack_into("<II" if bits==32 else "<QQ",data,offset+(16 if bits==32 else 24),start,len(content))
    return bytes(data)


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
                     ["--prefix",32],["--context",16384],["--variants",bad]):
            run("plan","prefill","--model","qwen4",*args,success=False)
        run("plan","decode","--model","qwen3","--rows",2,success=False)
        run("plan","prefill","--model","gemma4","--context",1024,success=False)

    def test_plans_cover_requested_count_even_at_extremes(self):
        for phase, rows in [("decode",1),("decode",16),("prefill",32),("prefill",96),("prefill",1024),("prefill",3072),("prefill",8192)]:
            for n in (1,6,20,64):
                records,_ = self.compile(plans.defaults(phase,rows,n),phase,rows)
                self.assertEqual(len(records),n)
        self.assertEqual(len(json.loads(run("init","prefill","--count",6))),6)
        self.assertIn("20 decode candidates", run("plan","both"))
        help_next=run("next","--help")
        self.assertIn("--variants",help_next)
        self.assertNotIn("--prefill",help_next)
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
        self.assertIn("--prompt {a,b,ab}",run("run","--help"))
        self.assertEqual(results.parse(log(status="unused-kernel",times="-"))["rounds"][0]["verdict"],"FAILED")

    # TODO(rusty-bends-overhaul): a Rapid frame never shares its number with a frame of the engine.
    def test_worker_messages_use_numbers_the_engine_leaves_free(self):
        cmd,reply=adapter.TAGS
        engine="const TAG_CLOSE: u8 = 6;\npub(super) const RTAG_ACK: u8 = 104;\n"
        adapter.check_tags(engine)
        for taken in (f"const TAG_NEW: u8 = {cmd};",f"pub(super) const RTAG_NEW: u8 = {reply};"):
            with self.assertRaisesRegex(ValueError,"now uses worker message number"):
                adapter.check_tags(engine+taken)
        with self.assertRaisesRegex(ValueError,"cannot read"):
            adapter.check_tags("enum Tag { Close = 6 }")

    # The runner shares the engine's scheduler, so an engine from before it is refused, not compiled.
    def test_an_engine_without_the_shared_scheduler_is_refused(self):
        tree=self.temp/"engine"; tree.mkdir()
        def commit(name):
            (tree/name).parent.mkdir(parents=True,exist_ok=True); (tree/name).write_text("\n")
            adapter.git(tree,"add","-A")
            adapter.git(tree,"-c","user.name=t","-c","user.email=t@localhost","-c","commit.gpgsign=false","commit","-qm","t")
            return adapter.revision(tree,"HEAD")
        adapter.git(tree,"init","-q")
        old,new=commit("README"),commit(adapter.SCHEDULER)
        for check in (adapter.check_scheduler,adapter.edits):
            with self.assertRaisesRegex(ValueError,"older than this runner"): check(tree,old)
        adapter.check_scheduler(tree,new)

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

    def test_each_round_carries_its_sample_count(self):
        bundle = self.temp/"mixed"
        run("plan","both","--count",1,"--out",bundle)
        self.assertEqual([(bundle/f"round-00{n}/samples").read_text() for n in (1,2)],["3\n","7\n"])
        self.assertEqual((bundle/"session").read_text().split()[2],"3")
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
            self.assertIn("--rows, --prefix and --samples", help_text)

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


if __name__ == "__main__":
    unittest.main()
