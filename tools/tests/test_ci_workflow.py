"""The public workflows (.github/workflows/, ci.yml and quick.yml): what runs for each event and after a failure, and what the check of the
packed archive accepts. The conditions and the scripts are the workflow's own, read from the files. No card, no network."""

import hashlib
import os
import re
import shutil
import subprocess
import tarfile
import tempfile
import unittest
import zipfile
from pathlib import Path

try:
    import yaml
except ImportError:
    if os.environ.get("CI"):  # on the runner a missing module must not turn these tests off
        raise
    yaml = None

ROOT = Path(__file__).resolve().parents[2]
WORKFLOW = ROOT / ".github/workflows/ci.yml"
QUICK = ROOT / ".github/workflows/quick.yml"
REPO = "owner/engine"
TRUSTED_ONLY = "github.event_name != 'pull_request' || github.event.pull_request.head.repo.full_name == github.repository"


def pull_request(head, draft=False, action="synchronize"):
    return {"event_name": "pull_request", "ref_type": "branch", "repository": REPO,
            "event": {"action": action, "pull_request": {"draft": draft, "head": {"repo": {"full_name": head}}}}}


EVENTS = {
    "pull request": pull_request(REPO),
    "fork pull request": pull_request("someone/engine"),
    "push to main": {"event_name": "push", "ref_type": "branch", "repository": REPO, "event": {}},
    "draft": pull_request(REPO, draft=True),
    "fork draft": pull_request("someone/engine", draft=True),
    "closed pull request": pull_request(REPO, action="closed"),
    "tag": {"event_name": "push", "ref_type": "tag", "repository": REPO, "event": {}},
}
STATUS = ("success", "failure", "cancelled", "always")
TOKEN = re.compile(r"\s*(?:(&&|\|\||==|!=|!|\(|\))|('[^']*')|([A-Za-z_][\w.-]*))")


def runs(condition, contexts, status):
    """Whether GitHub runs a job or step with this `if`, where `status` is what came before it."""
    text = str(condition or "").strip()
    if text.startswith("${{"):
        text = text[3:-2].strip()
    words, at, asks_status = [], 0, False
    while at < len(text):
        token = TOKEN.match(text, at)
        if not token:
            raise ValueError(f"cannot read {text[at:]!r}")
        at = token.end()
        operator, string, name = token.groups()
        if operator:
            words.append({"&&": " and ", "||": " or ", "!": " not "}.get(operator, operator))
        elif string:
            words.append(string)
        elif name in STATUS:
            asks_status = True
            words.append(repr({"always": True}.get(name, name == status)))
            if text[at:at + 2] != "()":
                raise ValueError(f"{name} is a function")
            at += 2
        else:
            value = contexts
            for part in name.split("."):
                value = value.get(part, "") if isinstance(value, dict) else ""
            words.append(repr(value))
    result = bool(eval("".join(words).strip(), {"__builtins__": {}})) if words else True
    return result and (asks_status or status == "success")


def load(workflow=WORKFLOW):
    return yaml.safe_load(workflow.read_text(encoding="utf-8"))


def starts(paths, changed):
    """Whether a `paths` filter starts the workflow for these changed files: of the patterns that match, the last decides."""
    def passes(name):
        verdict = False
        for pattern in paths:
            expression = re.escape(pattern.lstrip("!")).replace(r"\*\*", ".*").replace(r"\*", "[^/]*")
            if re.fullmatch(expression, name):
                verdict = not pattern.startswith("!")
        return verdict
    return any(map(passes, changed))


def label(step):
    return step.get("name") or step.get("uses")


def run_steps(job, github, part=None, fails=None, cancel=None, outputs=None):
    """The labels of the steps that run, in order, when the step `fails` fails or the run is cancelled in `cancel`.
    `outputs` has what a step with an id puts out when it runs."""
    status, done, outcomes = "success", [], {}
    for step in job["steps"]:
        contexts = {"github": github, "steps": outcomes, "matrix": {"part": part or {}}}
        started = runs(step.get("if"), contexts, status)
        outcome = "skipped"
        if started:
            done.append(label(step))
            outcome = "success"
            if label(step) == cancel:
                status = outcome = "cancelled"
            elif label(step) == fails:
                outcome = "failure"
                status = "failure" if status == "success" else status
        if "id" in step:
            outcomes[step["id"]] = {"outcome": outcome, "outputs": (outputs or {}).get(step["id"], {}) if started else {}}
    return done


def run_jobs(jobs, github, fails=()):
    """The result of every job. A job without a status function in its `if` needs all it waits for to succeed."""
    results = {}
    while len(results) < len(jobs):
        for name, job in jobs.items():
            needs = job.get("needs", [])
            needs = [needs] if isinstance(needs, str) else needs
            if name in results or any(n not in results for n in needs):
                continue
            status = "success" if all(results[n] == "success" for n in needs) else "failure"
            started = runs(job.get("if"), {"github": github}, status)
            results[name] = ("failure" if name in fails else "success") if started else "skipped"
    return results


@unittest.skipIf(yaml is None, "needs PyYAML")
class WorkflowTests(unittest.TestCase):
    WHICH = "Which tests the changed files need"
    TRAINING = "Drafter training tests with PyTorch for the CPU"
    VERSION_STEP = 'Version (a release tag must be "v" + the crate version, on a commit of main)'

    def setUp(self):
        self.workflow = load()
        self.jobs = self.workflow["jobs"]
        self.quick = load(QUICK)

    def step(self, job, name):
        found = [s for s in self.jobs[job]["steps"] if label(s) == name]
        self.assertEqual(len(found), 1, name)
        return found[0]

    def test_the_condition_reader(self):
        contexts = {"github": {"a": "x"}}
        for condition, status, expected in [
            (None, "success", True), (None, "failure", False), ("github.a == 'x'", "success", True),
            ("github.a == 'x'", "failure", False), ("github.a != 'x' || github.b == 'y'", "success", False),
            ("always()", "cancelled", True), ("${{ !cancelled() && github.a == 'x' }}", "failure", True),
            ("${{ !cancelled() }}", "cancelled", False), ("failure()", "success", False), ("github.b", "success", False),
        ]:
            with self.subTest(condition=condition, status=status):
                self.assertEqual(runs(condition, contexts, status), expected)
        with self.assertRaises(ValueError):
            runs("contains(github.a, 1)", contexts, "success")

    def test_jobs_of_every_event(self):
        full = {"warnings", "tests", "rapid", "build"}
        for event, github in EVENTS.items():
            with self.subTest(event=event):
                started = {n for n, r in run_jobs(self.jobs, github).items() if r != "skipped"}
                # when every job is skipped, GitHub shows the whole run as skipped and not as passed
                none = "draft" in event or "closed" in event
                # the project's own machines run the long Rust tests of a pull request from this repository
                own = {"tests"} if event == "pull request" else set()
                self.assertEqual(started, set() if none else (full - own) | ({"verify", "release"} if event == "tag" else set()))
                self.assertEqual(run_jobs(self.quick["jobs"], github), {"quick": "success"})

    def test_only_documents_that_no_test_of_the_full_set_reads_go_without_it(self):
        paths = self.workflow[True]["pull_request"]["paths"]
        for changed, full in [
            (["docs/server.md", "docs/measurements/eos-queue/pairs.csv", "README.md", "AGENTS.md"], False),
            (["docs/server.md", "gaudium/src/main.rs"], True), (["docs/reference.md"], True),
            (["gaudium/src/server/a2ui_prompt.md"], True), (["packaging/linux/PACKAGES.md"], True),
            (["THIRD_PARTY_NOTICES.md"], True), ([".github/workflows/ci.yml"], True), (["kernels/Makefile"], True),
        ]:
            with self.subTest(changed=changed):
                self.assertEqual(starts(paths, changed), full)
        # a deleted document must not wait for the full set either: a package without it cannot be built
        copied = re.search(r"^for f in (.+); do cp -a", (ROOT / "packaging/build-packages.sh").read_text(), re.M)[1].split()
        from_archive = re.search(r"-- kernels .*? docs (.+?) \\$", (ROOT / "packaging/package-release.sh").read_text(), re.M)[1].split()
        self.assertLessEqual(set(from_archive), set(copied))
        self.assertIn("README.md", from_archive)
        for name in from_archive:
            self.assertTrue((ROOT / name).is_file(), f"{name} is missing, and the packages need it")
        # A Rust source names a document it reads by a path upwards, a test of the tools from the root.
        sources = [(ROOT / "gaudium", "*.rs", r"\.\./((?:docs/[\w./-]+|README|AGENTS)\.\w+)"),
                   (ROOT / "tools", "test_*.py", r"(?:ROOT|TOOLS\.parent)\s*/\s*\"((?:docs/[\w./-]+|README|AGENTS)\.\w+)\"")]
        read = {}
        for folder, files, pattern in sources:
            for source in folder.rglob(files):
                for name in re.findall(pattern, source.read_text(encoding="utf-8")):
                    read.setdefault(name, source.name)
        self.assertLessEqual({"docs/reference.md", "docs/outstanding-features.md", "docs/rapid.md", "AGENTS.md"}, set(read))
        in_quick = " ".join(s.get("run", "") for s in self.quick["jobs"]["quick"]["steps"])
        for name, source in read.items():  # the short check must run the tool test that reads a changed document
            if source.startswith("test_") and source not in in_quick and (ROOT / "tools/tests" / source).exists():
                self.assertIn("tools", self.needed([name]), f"{source} reads {name}")
        for name, source in read.items():
            with self.subTest(name=name, source=source):
                self.assertTrue(starts(paths, [name]) or source in in_quick)

    def test_release_requires_build_tests_and_archive_verification(self):
        self.assertEqual(set(self.jobs["release"]["needs"]), {"build", "tests", "rapid", "verify"})
        for failed in ("build", "tests", "rapid", "verify"):
            with self.subTest(failed=failed):
                self.assertEqual(run_jobs(self.jobs, EVENTS["tag"], {failed})["release"], "skipped")
        for event in EVENTS.keys() - {"tag"}:
            self.assertEqual(run_jobs(self.jobs, EVENTS[event])["release"], "skipped")

    def test_a_quick_check_runs_after_another_failed(self):
        job = self.quick["jobs"]["quick"]
        every = [label(s) for s in job["steps"]]
        page_steps = ["Node for the page tests", "Page tests"]
        self.assertEqual(every[-5:], [self.WHICH, *page_steps, "Tool tests", self.TRAINING])
        names = every[:-5]
        commands = [s["run"] for s in job["steps"][1:-5]]
        self.assertEqual(commands[:2], ["tools/hygiene.sh --self-test", "tools/hygiene.sh"])
        for part in ("pip\" install ./cli", "unittest discover -s cli/tests", "gaudium-chat\" --help"):
            self.assertIn(part, commands[2])
        self.assertEqual(commands[3:], ["tools/check-native --source-only", "python3 -B -m unittest "
                                        "tools/tests/test_project_layout.py tools/tests/test_ci_workflow.py"])
        self.assertFalse([s for s in job["steps"] if "continue-on-error" in s])
        for event, github in EVENTS.items():
            pull = github["event_name"] == "pull_request"
            for failed in [None] + names[1:]:
                with self.subTest(event=event, failed=failed):
                    self.assertEqual(run_steps(job, github, fails=failed), names + [self.WHICH] * pull)
                    for page in (True, False):
                        for tools, training in ((True, True), (True, False), (False, False)):
                            outputs = {"changed": {"page": "yes" if page else "", "tools": "yes" if tools else "",
                                                   "training": "yes" if training else ""}}
                            more = [self.WHICH] + page_steps * page + ["Tool tests"] * tools + [self.TRAINING] * training
                            self.assertEqual(run_steps(job, github, fails=failed, outputs=outputs), names + (more if pull else []))
            self.assertEqual(run_steps(job, github, fails=names[0]), names[:1])
            self.assertEqual(run_steps(job, github, cancel=names[1]), names[:2])

    def needed(self, changed):
        """What the short check's own script puts out for a pull request that changes these files."""
        script = next(s["run"] for s in self.quick["jobs"]["quick"]["steps"] if label(s) == self.WHICH)
        with tempfile.TemporaryDirectory() as folder:
            git = Path(folder, "git")
            git.write_text('#!/bin/sh\n[ "$*" = "diff --name-only --no-renames HEAD^1 HEAD" ] && cat "$FILES"\n')
            git.chmod(0o755)
            files, output = Path(folder, "files"), Path(folder, "output")
            files.write_text("".join(f"{name}\n" for name in changed))
            output.touch()
            env = {"PATH": f"{folder}:{os.defpath}", "FILES": str(files), "GITHUB_OUTPUT": str(output)}
            subprocess.run(["bash", "--noprofile", "--norc", "-e", "-c", script], env=env, check=True, timeout=30)
            return {line.removesuffix("=yes") for line in output.read_text().splitlines()}

    def test_the_short_check_tests_a_changed_page_and_changed_tools(self):
        for changed, expected in [
            (["ui/js/app.js"], {"page"}), (["tools/rapid"], {"tools"}), (["packaging/engine.py", "gaudium/src/main.rs"], {"tools"}),
            ([".github/workflows/ci.yml"], {"tools"}), (["ui/index.html", "tools/steer/dimmer.py"], {"page", "tools"}),
            (["docs/rapid.md"], {"tools"}), (["tools/draft_distill/models.py"], {"tools", "training"}),
            (["docs/measurements/draft-distill-294/RESULTS.md"], set()), (["docs/server.md", "README.md"], set()), (["gaudium/tools/x", "cli/ui/x"], set()), ([], set()),
        ]:
            with self.subTest(changed=changed):
                self.assertEqual(self.needed(changed), expected)
        # the same tests as the full set runs, folder by folder
        steps = {label(s): s for s in self.quick["jobs"]["quick"]["steps"]}
        full = [s.get("run", "") for s in self.jobs["build"]["steps"]]
        folders = {m for run in full for m in re.findall(r"unittest discover -s tools/([\w/]+) ", run)}
        self.assertEqual(set(re.search(r"for folder in (.+); do", steps["Tool tests"]["run"])[1].split()), folders)
        # and no folder with tests is left out: the search does not enter a folder below that is no package
        with_tests = {p.parent.relative_to(ROOT / "tools").as_posix() for p in (ROOT / "tools").rglob("test_*.py")}
        self.assertEqual(folders, with_tests)
        # tests in tools/tests ask cargo about the crates with --offline
        for script in ("\n".join(full), steps["Tool tests"]["run"]):
            self.assertLess(script.index("cargo fetch --locked"), script.index("-s tools/tests" if "-s tools/tests" in script else "for folder in"))
        # PyTorch is installed in that one step only, into its own environment, and is there before the tests that need it
        training = steps[self.TRAINING]["run"].splitlines()
        self.assertEqual(training[0], 'python3 -m venv "$RUNNER_TEMP/training"')
        for line, part in zip(training[1:], ("/pip\" install -r tools/draft_distill/requirements-test.txt",
                                             "/python\" -c 'import safetensors.torch, torch;",
                                             "/python\" -B -m unittest discover -s tools/draft_distill -p 'test_*.py' -v"), strict=True):
            self.assertTrue(line.startswith('"$RUNNER_TEMP/training/bin' + part), line)
        self.assertFalse([n for n, s in steps.items() if n != self.TRAINING and "requirements-test" in s.get("run", "")])
        self.assertFalse([run for run in full if "requirements-test" in run])
        self.assertEqual((steps["Page tests"]["run"], steps["Page tests"]["working-directory"]), ("node --test test/", "ui"))
        self.assertEqual(steps["actions/checkout@v7"]["with"], {"fetch-depth": 2})
        pinned = self.workflow["env"]["NODE_VERSION"]
        self.assertEqual((steps["Node for the page tests"]["uses"], steps["Node for the page tests"]["with"]),
                         (next(s["uses"] for s in self.jobs["build"]["steps"] if "setup-node" in s.get("uses", "")), {"node-version": pinned}))

    def test_the_rust_tests_that_the_own_suite_leaves_out_still_run(self):
        """Compared on one commit of main: the suite has all tests of the job `tests` but those inside the examples."""
        parts = [p["args"] for p in self.jobs["tests"]["strategy"]["matrix"]["part"]]
        self.assertEqual(parts, ["--lib --bins --examples engine::nemochonk", "--lib --bins --examples -- --skip engine::nemochonk", "--test '*'"])
        notice, examples = "Say where the other Rust tests run", "Tests inside the examples"
        self.assertEqual(self.step("rapid", examples)["run"], "cargo test --locked --examples")
        for event, github in EVENTS.items():
            with self.subTest(event=event):
                done = run_steps(self.jobs["rapid"], github)
                skipped = run_jobs(self.jobs, github)["tests"] == "skipped" and run_jobs(self.jobs, github)["rapid"] != "skipped"
                if skipped:  # nothing may be left out silently
                    self.assertTrue({notice, examples} <= set(done))
                self.assertIn("Rust tests", done)
        self.assertFalse({notice, examples} & set(run_steps(self.jobs["rapid"], EVENTS["push to main"])))
        self.assertFalse({notice, examples} & set(run_steps(self.jobs["rapid"], EVENTS["fork pull request"])))

    def test_build_steps_of_every_event(self):
        job = self.jobs["build"]
        names = [label(s) for s in job["steps"]]
        trusted = [label(s) for s in job["steps"] if s.get("if") == TRUSTED_ONLY]
        notice = "Explain skipped SDK checks for fork pull requests"
        self.assertEqual(len(trusted), 5)
        for event, github in EVENTS.items():
            with self.subTest(event=event):
                skipped = trusted if event.startswith("fork") else [notice]
                self.assertEqual(run_steps(job, github), [n for n in names if n not in skipped])

    def test_the_release_and_its_warnings_check_take_the_release_features(self):
        """Only gaudium/Cargo.toml lists them. tools/rattle/native reads the same list."""
        command, _ = self.step("build", "Release binary")["run"].splitlines()
        self.assertRegex(command, r"^GAUDIUM_BUILD_COMMIT=\S+ packaging/engine\.py build --builder cargo$")
        dry = subprocess.run(["packaging/engine.py", "command", "--builder", "cargo"], cwd=WORKFLOW.parents[2], check=True,
                             capture_output=True, text=True).stdout
        self.assertEqual(dry, "cargo build --release --locked --features release\n")
        self.assertRegex(self.step("warnings", "Optional features")["run"], r" --features release,")

    def test_the_cargo_build_is_named_and_a_tag_publishes_nothing_by_itself(self):
        """The runner has no compiler for the native build, which is the release."""
        for job in self.jobs.values():
            for step in job["steps"]:
                for line in step.get("run", "").splitlines():
                    if re.search(r"packaging/(engine\.py|package-release\.sh)", line):
                        self.assertIn(" --builder cargo", line)
        self.assertIn('artifact="gaudium-$version-linux-x86_64-cargo"', self.step("build", self.VERSION_STEP)["run"])
        creates = [step["run"] for job in self.jobs.values() for step in job["steps"] if "gh release" in step.get("run", "")]
        self.assertEqual(len(creates), 1)
        self.assertRegex(creates[0], r"gh release create .* --draft ")

    def test_the_archive_goes_through_the_artifact_store(self):
        steps = self.jobs["build"]["steps"]
        upload, download, verify, libraries = steps[-4:]
        self.assertRegex(upload["uses"], r"^actions/upload-artifact@")
        self.assertEqual(upload["with"]["if-no-files-found"], "error")
        given = "${{ steps.%s.outputs.%s }}"
        self.assertEqual(download["env"], {"GH_TOKEN": "${{ github.token }}",
                                           "PACKAGE_ID": given % (upload["id"], "artifact-id"),
                                           "PACKAGE_SHA256": given % (upload["id"], "artifact-digest")})
        for step in (verify, libraries):
            self.assertEqual(step["working-directory"], "${{ runner.temp }}/verify")
            self.assertEqual(step["env"], {"ARTIFACT": upload["with"]["name"]})
        self.assertFalse([s for s in steps[-4:] if "if" in s or "continue-on-error" in s])
        for step in steps[:-4]:
            self.assertNotIn("$RUNNER_TEMP/verify", step.get("run", ""))
        # nothing asks for the package by name, which fails when the store does not list it yet (#1456)
        self.assertFalse([s for job in self.jobs.values() for s in job["steps"] if "download-artifact" in s.get("uses", "")])

    def test_a_tag_repeats_the_same_check_on_a_fresh_runner(self):
        job = self.jobs["verify"]
        self.assertEqual(job["needs"], "build")
        download, verify = job["steps"]  # and no checkout
        artifact = "${{ needs.build.outputs.artifact }}"
        self.assertEqual(self.jobs["build"]["outputs"]["artifact"], "${{ steps.version.outputs.artifact }}")
        outputs = self.jobs["build"]["outputs"]
        self.assertEqual({k: outputs[k] for k in ("package-id", "package-sha256")},
                         {"package-id": "${{ steps.upload.outputs.artifact-id }}",
                          "package-sha256": "${{ steps.upload.outputs.artifact-digest }}"})
        for step in (download, self.jobs["release"]["steps"][0]):
            self.assertEqual(step["run"], self.step("build", "Download the package into an empty directory")["run"])
            self.assertEqual(step["env"], {"GH_TOKEN": "${{ github.token }}",
                                           "PACKAGE_ID": "${{ needs.build.outputs.package-id }}",
                                           "PACKAGE_SHA256": "${{ needs.build.outputs.package-sha256 }}"})
        directory = "${{ runner.temp }}/verify"
        self.assertEqual((verify["working-directory"], verify["env"]), (directory, {"ARTIFACT": artifact}))
        self.assertEqual(self.jobs["release"]["steps"][1]["working-directory"], directory)
        script = self.step("build", "Checksum, contents, and the binary runs")["run"]
        self.assertEqual(verify["run"], script)
        for word in ("${{", "sudo", "GITHUB_", "RUNNER_", "../"):
            self.assertNotIn(word, script)

    def test_runners_permissions_and_secrets(self):
        push = {"branches": ["main"], "tags": ["v[0-9]+.[0-9]+.[0-9]+"]}
        self.assertEqual(self.quick[True], {"pull_request": None, "push": push})  # YAML 1.1 reads the key `on` as true
        self.assertEqual(self.workflow[True]["push"], push)
        self.assertEqual(self.workflow[True]["pull_request"]["types"],
                         ["opened", "synchronize", "reopened", "ready_for_review", "closed"])
        self.assertEqual(set(self.workflow[True]), {"pull_request", "push"})
        self.assertNotEqual(self.workflow["name"], self.quick["name"])  # the name is part of the concurrency group
        # closing a merged pull request must reach the group of its running check, and its ref is another one then
        self.assertEqual(self.workflow["concurrency"], self.quick["concurrency"])
        self.assertEqual(self.workflow["concurrency"], {
            "group": "${{ github.workflow }}-${{ github.event.pull_request.number || github.run_id }}",
            "cancel-in-progress": "${{ github.event_name == 'pull_request' }}"})
        for workflow in (self.workflow, self.quick):
            self.assertEqual(workflow["permissions"], {"contents": "read"})
        self.assertFalse(self.jobs.keys() & self.quick["jobs"].keys())
        permissions = {"build": {"contents": "read", "actions": "read"}, "verify": {"actions": "read"},
                       "release": {"contents": "write", "actions": "read"}}
        for name, job in {**self.jobs, **self.quick["jobs"]}.items():
            self.assertEqual(job["runs-on"], "ubuntu-24.04", name)
            self.assertEqual(job.get("permissions"), permissions.get(name), name)
            self.assertNotIn("continue-on-error", job)
            for step in job["steps"]:
                if "secrets." in str(step):
                    self.assertEqual(step.get("if"), TRUSTED_ONLY, label(step))


@unittest.skipIf(yaml is None, "needs PyYAML")
class PackageDownloadTests(unittest.TestCase):
    """The script that takes the package out of the artifact store, run as the runner does, with a stand-in for curl."""

    ID = "18230344080"
    CURL = """#!/bin/bash
printf '%s\\n' "$*" >> "$STORE/calls"
answer=$(sed -n "$(wc -l < "$STORE/calls")p" "$STORE/answers")
while [[ $1 != -o ]]; do shift; done
case $answer in
  200) cp "$STORE/package.zip" "$2" ;;
  cut) head -c 40 "$STORE/package.zip" > "$2"; printf 200; exit 18 ;;
  none) printf 000; exit 6 ;;
  *) echo '{"message": "no package"}' > "$2" ;;
esac
printf '%s' "$answer"
"""

    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.script = {label(s): s for s in load()["jobs"]["build"]["steps"]}["Download the package into an empty directory"]["run"]
        for name, text in (("curl", self.CURL), ("sleep", '#!/bin/sh\necho "$1" >> "$STORE/pauses"\n')):
            (self.root / name).write_text(text)
            (self.root / name).chmod(0o755)
        with zipfile.ZipFile(self.root / "package.zip", "w") as package:
            package.writestr("g.tar.gz", "the archive")
        self.digest = hashlib.sha256((self.root / "package.zip").read_bytes()).hexdigest()

    def download(self, answers, **env):
        """The exit code, the output, how often the store was asked and the pauses. Each call starts on a new runner."""
        shutil.rmtree(self.root / "temp", ignore_errors=True)
        (self.root / "temp").mkdir()
        (self.root / "answers").write_text("".join(f"{a}\n" for a in answers))
        for name in ("calls", "pauses"):
            (self.root / name).write_text("")
        env = {"PATH": f"{self.root}:{os.defpath}", "STORE": str(self.root), "RUNNER_TEMP": str(self.root / "temp"),
               "GITHUB_API_URL": "https://api.example", "GITHUB_REPOSITORY": REPO, "GH_TOKEN": "secret",
               "PACKAGE_ID": self.ID, "PACKAGE_SHA256": self.digest, **env}
        done = subprocess.run(["bash", "--noprofile", "--norc", "-e", "-c", self.script], cwd=self.root, env=env,
                              stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=30)
        self.assertNotIn("secret", done.stdout)
        calls = (self.root / "calls").read_text().splitlines()
        return done.returncode, done.stdout, len(calls), [int(p) for p in (self.root / "pauses").read_text().split()]

    def files(self):
        folder = self.root / "temp/verify"
        return {p.name: p.read_text() for p in folder.iterdir()} if folder.exists() else {}

    def test_the_exact_upload_is_asked_for_once_when_it_is_there(self):
        code, output, calls, pauses = self.download(["200"])
        self.assertEqual((code, calls, pauses), (0, 1, []), output)
        self.assertEqual(self.files(), {"g.tar.gz": "the archive"})  # and nothing of the download itself
        self.assertTrue((self.root / "calls").read_text().endswith(f" https://api.example/repos/{REPO}/actions/artifacts/{self.ID}/zip\n"))

    def test_an_answer_that_can_change_is_asked_for_again(self):
        for answers in (["404", "200"], ["404"] * 5 + ["200"], ["429", "503", "200"], ["none", "200"], ["cut", "200"]):
            with self.subTest(answers=answers):
                code, output, calls, _ = self.download(answers)
                self.assertEqual((code, calls), (0, len(answers)), output)
                self.assertEqual(self.files(), {"g.tar.gz": "the archive"})

    def test_a_package_that_stays_away_fails_after_a_minute(self):
        for answer in ("404", "500", "none", "cut"):
            with self.subTest(answer=answer):
                code, output, calls, pauses = self.download([answer] * 20)
                self.assertEqual((code, calls, pauses), (1, 6, [2, 4, 8, 16, 30]), output)
                self.assertIn(f"::error::artifact {self.ID} cannot be downloaded", output)
                self.assertEqual(self.files(), {})

    def test_a_refusal_and_an_expired_package_fail_at_once(self):
        for answer in ("401", "403", "410", "204"):
            with self.subTest(answer=answer):
                code, output, calls, _ = self.download([answer, "200"])
                self.assertEqual((code, calls), (1, 1), output)
                self.assertEqual(self.files(), {})

    def test_another_or_a_damaged_package_fails_at_once_and_is_not_unpacked(self):
        with zipfile.ZipFile(self.root / "package.zip", "a") as package:  # a sound package, but not the uploaded one
            package.writestr("other", "x")
        for damage in (b"", b"!"):
            with self.subTest(damage=damage):
                with open(self.root / "package.zip", "ab") as file:
                    file.write(damage)
                code, output, calls, _ = self.download(["200", "200"])
                self.assertEqual((code, calls), (1, 1), output)
                self.assertIn("is not the package that was uploaded", output)
                self.assertEqual(self.files(), {})

    def test_an_upload_without_id_or_digest_is_not_asked_for(self):
        for env in ({"PACKAGE_ID": ""}, {"PACKAGE_ID": "1/../2"}, {"PACKAGE_SHA256": ""}, {"PACKAGE_SHA256": "0" * 63}):
            with self.subTest(env=env):
                code, output, calls, _ = self.download(["200"], **env)
                self.assertEqual((code, calls), (1, 0), output)
                self.assertIn("::error::the upload gave no artifact ID and SHA-256", output)

    def test_a_used_directory_fails(self):
        self.script = 'mkdir "$RUNNER_TEMP/verify"\n' + self.script
        code, output, calls, _ = self.download(["200"])
        self.assertNotEqual(code, 0, output)
        self.assertEqual(calls, 0)


@unittest.skipIf(yaml is None, "needs PyYAML")
class ArchiveCheckTests(unittest.TestCase):
    """The scripts of the two checks, run as the runner does, on a small stand-in for the packed files."""

    NAME = "gaudium-0.0.0-linux-x86_64"

    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.dist = self.root / "verify"
        self.dist.mkdir()
        steps = {label(s): s for s in load()["jobs"]["build"]["steps"]}
        self.verify = steps["Checksum, contents, and the binary runs"]["run"]
        self.libraries = steps["The binary needs no library that this job installed"]["run"]

    def checksum(self, name):
        digest = hashlib.sha256((self.dist / name).read_bytes()).hexdigest()
        (self.dist / f"{name}.sha256").write_text(f"{digest}  {name}\n")

    def pack(self, extra=(), without=(), binary="#!/bin/sh\necho engine \"$@\"\n", listed=None):
        """Packs the stand-in with right checksums, except for the files `listed` gives other contents in SHA256SUMS."""
        files = {"bin/gaudium": binary, "kernels/Makefile": "all:\n", **{name: "x" for name in extra}}
        files = {n: t for n, t in files.items() if n not in without}
        sums = {**files, **(listed or {})}
        files["SHA256SUMS"] = "".join(f"{hashlib.sha256(t.encode()).hexdigest()}  {n}\n" for n, t in sums.items())
        tree = self.root / "stage" / self.NAME
        for name, text in files.items():
            path = tree / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text)
            path.chmod(0o755 if name.startswith("bin/") else 0o644)
        with tarfile.open(self.dist / f"{self.NAME}.tar.gz", "w:gz") as archive:
            archive.add(tree, self.NAME)
        for name in ("g.deb", "g.rpm", "g.pkg.tar.zst"):
            (self.dist / name).write_text(name)
        for name in (f"{self.NAME}.tar.gz", "g.deb", "g.rpm", "g.pkg.tar.zst"):
            self.checksum(name)
        (self.dist / "RELEASE_NOTES.md").write_text("the notes\n")

    def run_script(self, script, path=os.defpath):
        env = {"PATH": path, "HOME": str(self.root), "ARTIFACT": self.NAME}
        done = subprocess.run(["bash", "--noprofile", "--norc", "-e", "-c", script], cwd=self.dist, env=env,
                              stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=30)
        return done.returncode, done.stdout

    def test_a_good_archive_passes_from_a_directory_of_its_own(self):
        self.pack()
        code, output = self.run_script(self.verify)
        self.assertEqual(code, 0, output)
        for text in ("engine --version\n", "engine\n", "the notes"):
            self.assertIn(text, output)

    def test_damaged_files_fail(self):
        for name in (f"{self.NAME}.tar.gz", "g.deb", "g.rpm", "g.pkg.tar.zst"):
            with self.subTest(name=name):
                self.pack()
                with open(self.dist / name, "ab") as file:
                    file.write(b"!")
                code, output = self.run_script(self.verify)
                self.assertNotEqual(code, 0, output)
                self.assertIn(f"{name}: FAILED", output)

    def test_missing_files_fail(self):
        names = (f"{self.NAME}.tar.gz", f"{self.NAME}.tar.gz.sha256", "g.deb", "g.rpm.sha256", "RELEASE_NOTES.md")
        for name in names:
            with self.subTest(name=name):
                self.pack()
                (self.dist / name).unlink()
                self.assertNotEqual(self.run_script(self.verify)[0], 0)

    def test_compiled_and_sdk_files_fail(self):
        for name in ("kernels/a.o", "lib/libgaudium_tpc.so", "lib/libx.so.1", "a.recipe", "bin/tpc-clang", "libSynapse.txt"):
            with self.subTest(name=name):
                self.pack(extra=[name])
                code, output = self.run_script(self.verify)
                self.assertEqual(code, 1, output)
                self.assertIn("::error::the archive holds compiled kernels", output)
                (self.root / "stage" / self.NAME / name).unlink()

    def test_wrong_contents_fail(self):
        for case in ({"listed": {"kernels/Makefile": "other"}}, {"without": ["kernels/Makefile"]},
                     {"without": ["bin/gaudium"]}, {"binary": "#!/bin/sh\nexit 3\n"},
                     {"binary": "#!/bin/sh\ntest \"$1\" = --version\n"}):
            with self.subTest(case=case):
                self.setUp()
                self.pack(**case)
                self.assertNotEqual(self.run_script(self.verify)[0], 0)

    def test_libraries_the_engine_may_need(self):
        tools = self.root / "tools"
        tools.mkdir()
        for libraries, passes in ((["libc.so.6", "libm.so.6", "libgcc_s.so.1", "ld-linux-x86-64.so.2"], True),
                                  (["libc.so.6"], True), (["libc.so.6", "libSynapse.so"], False),
                                  (["libssl.so.3", "libc.so.6"], False), ([], False)):
            with self.subTest(libraries=libraries):
                lines = "".join(f" 0x01 (NEEDED)  Shared library: [{name}]\n" for name in libraries)
                (tools / "readelf").write_text(f"#!/bin/sh\ncat <<'END'\nDynamic section:\n{lines} 0x0c (INIT)  0x1000\nEND\n")
                (tools / "readelf").chmod(0o755)
                code, output = self.run_script(self.libraries, f"{tools}:{os.defpath}")
                self.assertEqual(code == 0, passes, output)


if __name__ == "__main__":
    unittest.main()
