"""Build a single edited kernel with the engine's own make recipe."""
import hashlib
import json
from pathlib import Path
import re
import shlex
import subprocess
import tempfile
import sys

from . import adapter, captures, plans, sequences


# The assembler runs no preprocessor. It takes a line that starts with # as a comment, so an
# #include or #if there would vanish without a word.
UNREAD = re.compile(r"(?:^|[;:])[ \t]*(#[ \t]*(?:include|define|undef|if|ifdef|ifndef|elif|else|endif|pragma)\b"
                    r"|\.(?:include|incbin)\b[^\n]*)", re.MULTILINE)
COMMENT = re.compile(r"/\*.*?\*/|//[^\n]*", re.DOTALL)


def read_source(path):
    """Read one edited TPC source, C or assembly."""
    path = Path(path)
    if not path.is_file() or path.stat().st_size > 2 << 20 or path.suffix not in (".c", ".s"):
        raise ValueError(f"{path} must be a .c or .s file below 2 MiB")
    return path.read_bytes()


def one_file(content, name):
    """Refuse assembly that needs another file. The source digest of a manifest covers this one only.

    An assembly kernel may embed itself, as the pin check of the engine reads its source from the object.
    """
    code = COMMENT.sub(lambda m: "\n" * m[0].count("\n") or " ", content.decode("utf-8", errors="replace"))
    for found in UNREAD.finditer(code):
        if re.fullmatch(rf'\.incbin[ \t]+"{re.escape(name)}"\s*', found[1]):
            continue
        line = code.count("\n", 0, found.start(1)) + 1
        raise ValueError(f"line {line} of the assembly source for {name} has {found[1].strip()}. Put everything into one "
                         f'file without preprocessor lines. The only file it may name is itself, .incbin "{name}"')


def source_gap(blob, content):
    """Why the engine's pin check would refuse this assembly object, or None.

    That check (gaudium/tests/direct_kernel_sources.rs) finds the source of an object by its .source section.
    """
    try:
        held = plans.elf_section(blob, ".source")
    except ValueError:
        return "the object does not hold its source in one .source section"
    return None if held == content else "the .source section of the object differs from the source file"


def promotion_warning(gap, name):
    return (f"{gap}. Rapid can test it, but live promote refuses it. "
            f'End the source with .section .source and .incbin "{name}"')


def command(root, target):
    """Find the selected source, important when one file builds several kernels."""
    build = root / "obj"
    output = build / "kernels" / target
    lines = subprocess.check_output(["make", "--no-print-directory", "-nB", f"BUILD={build}", str(output)],
                                    cwd=root / "kernels", text=True).splitlines()
    commands = [shlex.split(line.split(" && ", 1)[1]) for line in lines if " && " in line and (" -c " in line or " -cc1as " in line)]
    if len(commands) != 1:
        raise ValueError(f"expected one compiler command for {target}")
    args = commands[0]
    cmd = args[:-2]
    assembly = cmd[1:2] == ["-cc1as"]
    options = ("-triple tpc", "-target-cpu gaudi2", "-filetype obj") if assembly else ("-march=gaudi2",)
    if (cmd[0] != "tpc-clang" or args[-2:] != ["-o", str(output)]
            or any(f" {option} " not in " ".join(cmd) for option in options)):
        raise ValueError(f"unexpected compiler recipe for {target}")
    src = cmd[-1] if assembly else cmd[cmd.index("-c") + 1]
    if not plans.NAME.fullmatch(src) or not src.endswith(".s" if assembly else ".c"):
        raise ValueError("expected a single TPC source file")
    return src, cmd


def assembler(root):
    """The assembler command of this engine's own .s kernels, without the source name."""
    table = (root / "kernels/tpc/direct_sources.txt").read_text()
    targets = [f[1] for line in table.splitlines() if (f := line.split()) and f[0] == "object" and f[2].endswith(".s")]
    found = {tuple(command(root, target)[1][:-1]) for target in targets}
    if len(found) != 1:
        raise ValueError(f"expected one assembler recipe in this engine's kernels.mk, found {len(found)}. "
                         "Choose an engine revision with a .s kernel")
    return list(found.pop())


def place(root, target, suffix, content):
    """Put an edit into the exported tree. Return the committed source it replaces and its compiler command."""
    src, cmd = command(root, target)
    name = src
    if suffix != Path(src).suffix:
        if suffix != ".s":
            raise ValueError(f"{target} is built from the assembly source {src}. Give a .s file")
        # Hand-scheduled code in the place of a C kernel, with the flags of the engine's assembly kernels.
        name = target.removesuffix(".o") + ".s"
        cmd = [*assembler(root), name]
    if suffix == ".s":
        one_file(content, name)
    (root / "kernels/tpc" / name).write_bytes(content)
    return src, cmd


def with_defines(cmd, defines):
    if defines and cmd[1] == "-cc1as":
        raise ValueError("a .s source takes no -D selectors. Write one file for each version")
    return [*cmd, *defines]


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
    blob = output.read_bytes()
    pin = hashlib.sha384(plans.machine_text(blob)).hexdigest()
    if cmd[1] == "-cc1as":
        gap = source_gap(blob, (root / "kernels/tpc" / cmd[-1]).read_bytes())
        if gap:
            print(f"Warning: {output.name}: {promotion_warning(gap, cmd[-1])}", file=sys.stderr)
    return pin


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
        built = root / "edits"
        built.mkdir()
        variants = []
        seen = {}
        for source in sources:
            content = read_source(source)
            src, cmd = place(root, args.target, source.suffix, content)
            for flags in defines:
                name = f"k{len(variants)+1:02d}"
                obj = built / (name + ".o")
                copy = built / (name + source.suffix)
                copy.write_bytes(content)
                invocation = with_defines(cmd, flags)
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


def pin_scan(tree, rev, parent):
    """What the scan of live promote finds in this revision's engine: the pins of each kernel target, and those it cannot tie."""
    from . import promote  # promote builds sibling kernels with this module
    with tempfile.TemporaryDirectory(dir=parent) as tmp:
        with subprocess.Popen(["git", "-C", str(tree), "archive", rev, "gaudium/src/engine", "kernels/tpc/direct_sources.txt"],
                              stdout=subprocess.PIPE) as archive:
            subprocess.run(["tar", "-xf", "-", "-C", tmp], stdin=archive.stdout, check=True)
            if archive.wait():
                raise ValueError("could not export the engine's kernel pins")
        return promote.scan_engine_pins(tmp)


def bound_pins(scan, target, rev, pin):
    """The pins one revision binds to this target, maybe none. Refuses, as live promote does, when a pin that cannot be
    read may be the target's too, or holds the digest that was just built for it."""
    from . import promote
    try:
        promote.refuse_uncertain_pins(scan, [target], [pin])
    except ValueError as exc:
        raise ValueError(f"cannot check {target} in {rev[:12]}: {exc}") from exc
    return scan["obj_to_pins"].get(target)


def changes(args, tree, rev, compiler):
    """Compile a kernel-only commit and check independent text pins in that commit."""
    commit = adapter.revision(tree, args.commit)
    parent = adapter.revision(tree, commit + "^")
    paths = adapter.git(tree, "diff", "--name-only", parent, commit, "--", "kernels").decode().splitlines()
    edited = {Path(x).name for x in paths if x.startswith("kernels/tpc/") and x.endswith((".c", ".s"))}
    extra = set(paths) - {"kernels/tpc/" + x for x in edited} - {"kernels/tpc/direct_sources.txt"}
    if extra or not edited:
        raise ValueError("expected TPC .c or .s edits with unchanged headers and recipes. Use kernel for an individual source")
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
            read_source(saved/name)
            if name.endswith(".s"):
                one_file(content, name)
        variants = []
        new_scan, old_scan = pin_scan(tree, commit, root), None
        for target, src in targets:
            name, cmd = command(root, target)
            if name != src:
                raise ValueError(f"kernel recipe mismatch for {target}")
            pin = compile_one(compiler, root, cmd, saved/target)
            if not new_scan["obj_to_pins"].get(target):
                raise ValueError(f"no pin in {commit[:12]} can be tied to {target}. Use kernel to test its source, "
                                 "or --active to leave it out")
            bound = bound_pins(new_scan, target, commit, pin)
            if bound != [pin]:
                raise ValueError(f"{target} did not reproduce its pin in {commit[:12]}. Built {pin[:16]}, the engine binds "
                                 f"{', '.join(p[:16] for p in bound)}. Check the pin of this target, the toolchain and flags")
            # The scan of the original engine takes seconds. It is only needed when it names this text at all.
            old = subprocess.run(["git","-C",str(tree),"grep","-qF",pin,rev,"--","gaudium/src/engine"])
            if old.returncode not in (0, 1):
                raise ValueError(f"failed to look up the original pin for {target}")
            if old.returncode == 0:
                old_scan = old_scan or pin_scan(tree, rev, root)
                if bound_pins(old_scan, target, rev, pin) == [pin]:
                    print(f"Unchanged text. Excluding {target}")
                    continue
            info = dict(target=target, source=src, object=target, pin=pin,
                        source_sha256=hashlib.sha256((saved/src).read_bytes()).hexdigest(),
                        build=f"{rev} kernels/tpc/{src} {shlex.join(cmd)} from {commit}")
            variants.append({"id":target.removesuffix("_gaudi2.o"), "kernel":info})
            print(f"{target}  {pin[:16]}  matched {commit[:12]}",flush=True)
        if not variants:
            raise ValueError("no instruction changes")
        # The pins of the commit prove who is in a sequence digest only when its value is up to date.
        if any(d["members"] is None for d in new_scan["sequence_digests"]):
            old_scan = old_scan or pin_scan(tree, rev, root)
        for review in sequences.reviews(new_scan, [v["kernel"]["target"] for v in variants], old_scan):
            print(f"REVIEW BY HAND: {sequences.review_text(review)}")
        if len(variants) > 1:
            variants.append({"id":"combined", "kernels":[v["kernel"] for v in variants]})
        (saved/"variants.json").write_text(json.dumps(variants, indent=2)+"\n")
        saved.rename(out)
    print(f"Built {len(variants)} candidates. Use --variants {out/'variants.json'}")
