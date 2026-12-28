"""Build a single edited kernel with the engine's own make recipe."""
import hashlib
import json
from pathlib import Path
import re
import shlex
import subprocess
import tempfile
import sys

from . import adapter, captures, plans


def command(root, target):
    """Find the selected source, important when one file builds several kernels."""
    build = root / "obj"
    output = build / "kernels" / target
    lines = subprocess.check_output(["make", "--no-print-directory", "-nB", f"BUILD={build}", str(output)],
                                    cwd=root / "kernels", text=True).splitlines()
    commands = [shlex.split(line.split(" && ", 1)[1]) for line in lines if " && " in line and " -c " in line]
    if len(commands) != 1:
        raise ValueError(f"expected one compiler command for {target}")
    args = commands[0]
    if args[0] != "tpc-clang" or "-march=gaudi2" not in args or args[-2:] != ["-o", str(output)]:
        raise ValueError(f"unexpected compiler recipe for {target}")
    src = args[args.index("-c") + 1]
    if not plans.NAME.fullmatch(src) or not src.endswith(".c"):
        raise ValueError("expected a single TPC source file")
    return src, args[:-2]


def compile_one(compiler, root, cmd, output):
    args = ([str(compiler), str(root / "kernels/tpc"), str(output), *cmd]
            if compiler else [*cmd, "-o", str(output)])
    log = output.with_suffix(".log")
    with log.open("wb") as stream:
        result = subprocess.run(args, cwd=None if compiler else root / "kernels/tpc",
                                stdout=stream, stderr=subprocess.STDOUT)
    if result.returncode != 0 or not output.is_file():
        # Keep the full failure even when the temporary export is removed.
        with tempfile.NamedTemporaryFile(prefix="rapid-compiler-", suffix=".log",
                                         dir=root.parent, delete=False) as saved:
            saved.write(log.read_bytes())
        tail = "\n".join(log.read_text(errors="replace").splitlines()[-10:])
        raise ValueError(f"compiler failed for {output.name}. Full log {saved.name}\n{tail}")
    if log.stat().st_size:
        print(f"{output.name} compiler diagnostics saved in {log.name}", file=sys.stderr)
    else:
        log.unlink()
    return hashlib.sha384(plans.machine_text(output.read_bytes())).hexdigest()


def build(args, tree, rev, compiler):
    if not plans.NAME.fullmatch(args.target) or not args.target.endswith(".o"):
        raise ValueError("choose a target from tools/rapid kernels")
    out = Path(args.out).resolve()
    if out.exists():
        raise ValueError(f"{out} already exists. Choose an empty destination for --out")
    sources = [Path(x).resolve() for x in args.sources]
    defines = [[]]
    if args.sweep:
        if len(sources) != 1 or not re.fullmatch(r"[A-Za-z_]\w*=-?\d+(,-?\d+)*", args.sweep, re.ASCII):
            raise ValueError("--sweep takes one source and a selector like UNROLL=1,2,4")
        key, values = args.sweep.split("=")
        defines = [[f"-D{key}={v}"] for v in values.split(",")]
    plans.bounded("number of kernels", len(sources)*len(defines), 1, plans.LIMIT)
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        root = Path(tmp)
        with subprocess.Popen(["git", "-C", str(tree), "archive", rev, "kernels"], stdout=subprocess.PIPE) as archive:
            subprocess.run(["tar", "-xf", "-", "-C", str(root)], stdin=archive.stdout, check=True)
            if archive.wait():
                raise ValueError("could not export kernel sources")
        src, cmd = command(root, args.target)
        built = root / "edits"
        built.mkdir()
        variants = []
        seen = {}
        for source in sources:
            if not source.is_file() or source.stat().st_size > 2 << 20 or source.suffix != ".c":
                raise ValueError(f"{source} must be a .c file below 2 MiB")
            content = source.read_bytes()
            (root / "kernels/tpc" / src).write_bytes(content)
            for flags in defines:
                name = f"k{len(variants)+1:02d}"
                obj = built / (name + ".o")
                copy = built / (name + ".c")
                copy.write_bytes(content)
                invocation = [*cmd, *flags]
                pin = compile_one(compiler, root, invocation, obj)
                if pin in seen:
                    raise ValueError(f"{name} compiles to the same code as {seen[pin]}. Remove one or change the source")
                seen[pin] = name
                recipe = f"{rev} kernels/tpc/{src} {shlex.join(invocation)}"
                variants.append({"id": name, "kernel": {"target": args.target, "source": copy.name,
                                 "object": obj.name, "pin": pin, "source_sha256": hashlib.sha256(content).hexdigest(), "build": recipe}})
                print(f"{name} {pin[:16]}  {source.name} {' '.join(flags)}")
        (built / "variants.json").write_text(json.dumps(variants, indent=2) + "\n")
        built.rename(out)
    print(f"Review the source and pins in {out}. Then use --variants {out / 'variants.json'}")


def changes(args, tree, rev, compiler):
    """Compile a kernel-only commit and check independent text pins in that commit."""
    commit = adapter.revision(tree, args.commit)
    parent = adapter.revision(tree, commit + "^")
    paths = adapter.git(tree, "diff", "--name-only", parent, commit, "--", "kernels").decode().splitlines()
    edited = {Path(x).name for x in paths if x.startswith("kernels/tpc/") and x.endswith(".c")}
    extra = set(paths) - {"kernels/tpc/" + x for x in edited} - {"kernels/tpc/direct_sources.txt"}
    if extra or not edited:
        raise ValueError("expected TPC .c edits with unchanged headers and recipes. Use kernel for an individual source")
    table = adapter.git(tree, "show", rev + ":kernels/tpc/direct_sources.txt").decode()
    targets = [(f[1],f[2]) for line in table.splitlines()
               if (f := line.split()) and f[0] == "object" and f[2] in edited]
    if {src for _,src in targets} != edited:
        raise ValueError("a changed source has no object in this engine's direct_sources.txt")
    if args.active:
        active = captures.active(Path(args.active),rev)
        for target,_ in targets:
            if target not in active:
                print(f"Skipping {target}. No bind in the selected control")
        targets = [(target,src) for target,src in targets if target in active]
        if not targets:
            raise ValueError("none of these edits ran in the selected control. Choose a different capture or kernel")
        edited = {src for _,src in targets}
    plans.bounded("number of kernels in the change", len(targets), 1, 16)
    out = Path(args.out).resolve()
    if out.exists():
        raise ValueError(f"{out} already exists. Choose a fresh path for --out")
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        root = Path(tmp)
        with subprocess.Popen(["git", "-C", str(tree), "archive", rev, "kernels"], stdout=subprocess.PIPE) as archive:
            subprocess.run(["tar", "-xf", "-", "-C", str(root)], stdin=archive.stdout, check=True)
            if archive.wait():
                raise ValueError("could not export kernel sources")
        saved = root / "compiled"
        saved.mkdir()
        for name in edited:
            path = "kernels/tpc/" + name
            if (root/path).read_bytes() != adapter.git(tree,"show",parent+":"+path):
                raise ValueError(f"{name} had a different base. Rebase the edit or use kernel to test it explicitly")
            content = adapter.git(tree, "show", commit + ":" + path)
            (root/path).write_bytes(content)
            (saved/name).write_bytes(content)
        variants = []
        for target, src in targets:
            name, cmd = command(root, target)
            if name != src:
                raise ValueError(f"kernel recipe mismatch for {target}")
            pin = compile_one(compiler, root, cmd, saved/target)
            if subprocess.run(["git", "-C", str(tree), "grep", "-qF", pin, commit, "--", "gaudium/src/engine"]).returncode:
                raise ValueError(f"{target} did not reproduce a pin in {commit[:12]}. Check the toolchain and flags")
            old = subprocess.run(["git","-C",str(tree),"grep","-qF",pin,rev,"--","gaudium/src/engine"])
            if old.returncode == 0:
                print(f"Unchanged text. Excluding {target}")
                continue
            if old.returncode != 1:
                raise ValueError(f"failed to look up the original pin for {target}")
            info = dict(target=target, source=src, object=target, pin=pin,
                        source_sha256=hashlib.sha256((saved/src).read_bytes()).hexdigest(),
                        build=f"{rev} kernels/tpc/{src} {shlex.join(cmd)} from {commit}")
            variants.append({"id":target.removesuffix("_gaudi2.o"), "kernel":info})
            print(f"{target}  {pin[:16]}  matched {commit[:12]}",flush=True)
        if not variants:
            raise ValueError("no instruction changes")
        if len(variants) > 1:
            variants.append({"id":"combined", "kernels":[v["kernel"] for v in variants]})
        (saved/"variants.json").write_text(json.dumps(variants, indent=2)+"\n")
        saved.rename(out)
    print(f"Built {len(variants)} candidates. Use --variants {out/'variants.json'}")
