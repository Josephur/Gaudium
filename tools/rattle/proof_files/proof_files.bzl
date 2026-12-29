"""An aspect that names the proof files behind a proved program or test as outputs of the build.

Bazel writes the digest and length of a file to its build events only if the file is an output that was
asked for. The files that a verdict or a test rests on are steps on the way, so without this their digests
are missing. It adds no action and changes none: the build makes each of these files anyway.
"""

# By the rule's kind. Every crate can list its tests, but only a tested one is asked to: for a harness, that
# step fails.
_PROOF_FILES = {
    "_binary": (".theorem", ".verdict"),
    "_library": (".linked-theorem", ".test-list"),
}

# The rules' attributes that lead to a test's harnesses, its crate and the list of its logic.
_WAYS = ["harness", "io_harness", "crate", "logic"]

def _proof_files_impl(target, ctx):
    endings = _PROOF_FILES.get(ctx.rule.kind)
    files = [
        file
        for action in (target.actions if endings else [])
        for file in action.outputs.to_list()
        if file.path.endswith(endings)
    ]

    # The published program, which the verdict beside it has to equal.
    if ctx.rule.kind == "_binary":
        files.append(target[DefaultInfo].files_to_run.executable)
    below = [
        found[OutputGroupInfo].proof_files
        for way in _WAYS
        for found in _targets(getattr(ctx.rule.attr, way, None))
        if OutputGroupInfo in found and hasattr(found[OutputGroupInfo], "proof_files")
    ]
    if OutputGroupInfo in target and hasattr(target[OutputGroupInfo], "hashes"):
        below.append(target[OutputGroupInfo].hashes)
    return [OutputGroupInfo(proof_files = depset(files, transitive = below))]

def _targets(value):
    return value if type(value) == "list" else [value] if value else []

proof_files = aspect(implementation = _proof_files_impl, attr_aspects = _WAYS)
