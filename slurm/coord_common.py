"""Shared code of the cross-cluster fit pulling (spec sections 3-5): the git layer on the `coord` branch, the tree reader,
schemas, scrubbing, push checks and logging. Used by slurm/coord_broker.py (FarmShare) and slurm/coord_bridge.py (the
remote site). Nothing here decides anything about a fit; the actors do that.

Dec 13 2026: written with the spec at scratchpad/coord/SPEC.md. The design: FarmShare is the only planner; the broker
offers single fits on the `coord` branch, a bridge on the other cluster claims them, and every decision on GitHub state
is a compare-and-swap (fetch, decide on the fresh tree, commit, push without force, decide again if rejected)."""
import hashlib
import json
import os
import re
import socket
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import tetcn as T  # noqa: E402

SCHEMA = 1
ID_RE = re.compile(r"^[0-9a-f]{24}$")
EMAIL_RE = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
PATH_LEAK_RE = re.compile(r"/home/|/scratch/|/oak/|/users/|/share/|/groups/|/tmp/")
NOREPLY_DEFAULT = "AZhanQu@users.noreply.github.com"
MAX_TEXT_SCRUB_BYTES = 2 * 1024 * 1024
DEFAULT_SSH = "ssh -o BatchMode=yes -o ConnectTimeout=30 -o ServerAliveInterval=15 -o ServerAliveCountMax=4"


class FatalSetupError(Exception):
    """A refusal at startup or a clone that is not the one the config names: the process logs FATAL and exits 2."""


class PrivacyBlocked(Exception):
    """A push was refused by the content, path or identity checks (section 5.4). `path` names the blob."""

    def __init__(self, path):
        super().__init__(f"push blocked for {path}")
        self.path = path


class BadEntry(Exception):
    """A tree entry that is not a regular 100644 blob of an acceptable size (symlink, tree, bomb)."""


# --------------------------------------------------------------------------- worker classes (section 5.2)

VERSIONS = [f"v{n}" for n in range(4, 14)]


def worker_classes(kind):
    """The exact class lists of T.worker_loop (preferred plus accepted), for the kind of worker."""
    if kind == "gpu":
        return ["gpu" + v for v in VERSIONS] + ["gpuonly", "gpu", "gpuv2", "gpuv3", "any", "anyv2", "anyv3"]
    return ["cpu" + v for v in VERSIONS] + ["cpu", "cpuv2", "any", "anyv2", "anyv3", "gpu", "gpuv2", "gpuv3"]


LOCAL_CLASSES = frozenset(worker_classes("gpu") + worker_classes("cpu"))


def offer_kind(cls):
    return "gpu" if cls.startswith("gpu") else "cpu"


# --------------------------------------------------------------------------- spec and id (section 5.1)

def clean_spec(spec):
    """What T.enqueue received: the spec without the keys it adds (id, queued_utc)."""
    return {k: v for k, v in spec.items() if k not in ("id", "queued_utc")}


def spec_id(spec):
    """Same rule as slurm/requeue_oom.py: the trial id of a spec, computed the way T.enqueue computes it."""
    return T.trial_id({**clean_spec(spec), "pipeline_version": T.PIPELINE_VERSION})


def comparable(spec):
    """Equality check including tags (they are not hashed), excluding the mutable resources."""
    return {k: v for k, v in spec.items() if k not in ("id", "queued_utc", "resources")}


def is_id(value):
    return isinstance(value, str) and ID_RE.match(value) is not None


# --------------------------------------------------------------------------- encodings

def coord_bytes(value):
    """Coord-branch JSON: json.dumps(value, indent=1, sort_keys=True) as UTF-8."""
    return json.dumps(value, indent=1, sort_keys=True).encode("utf-8")


def result_bytes(value):
    """results/<id>/result.json is compact."""
    return json.dumps(value, separators=(",", ":"), sort_keys=True).encode("utf-8")


def sha256_bytes(data):
    return hashlib.sha256(data).hexdigest()


def sha256_file(path):
    path = Path(path)
    return sha256_bytes(path.read_bytes()) if path.exists() else None


def fixture_sha():
    """sha256 of tests/fixtures/data_signatures.json in the code this process runs."""
    return sha256_file(T.CODE_PATH.parent / "tests" / "fixtures" / "data_signatures.json")


def check_roots(runs_root, data_root, environ=True):
    """Startup refusal (sections 6.1, 7.1): TETCN_RUNS and TETCN_DATA must be set and equal the configured roots.
    environ=False (tests only, where several roots live in one process) checks tetcn's roots alone."""
    for name, value, configured in (("TETCN_RUNS", os.environ.get("TETCN_RUNS"), runs_root),
                                    ("TETCN_DATA", os.environ.get("TETCN_DATA"), data_root)):
        if not environ:
            break
        if not value:
            raise FatalSetupError(f"{name} is unset")
        if Path(value).resolve() != Path(configured).resolve():
            raise FatalSetupError(f"{name} ({value}) differs from the configured root ({configured})")
    if Path(T.RUNS_ROOT).resolve() != Path(runs_root).resolve() or Path(T.DATA_ROOT).resolve() != Path(data_root).resolve():
        raise FatalSetupError("tetcn resolved other roots than the configuration")


# --------------------------------------------------------------------------- scrubbing (section 5.3)

def scrub_result(record, site):
    """The allowlisted result record that goes to GitHub. No error, traceback, pid, platform, code path or slurm field."""
    out = {k: record[k] for k in ("id", "spec", "device", "started_utc", "status", "result", "wall_seconds", "finished_utc")
           if k in record}
    env = record.get("environment") or {}
    out["environment"] = {k: env.get(k) for k in ("python", "code_sha256", "torch", "numpy", "pandas", "cuda_device", "time_utc")}
    out["environment"]["host"] = site
    out["site"] = site
    return out


def scrub_pairs():
    """(literal, replacement) pairs for scrub_text, longest first."""
    host = socket.gethostname()
    values = [(os.environ.get("HOME"), "<HOME>"), (os.environ.get("TETCN_HOME"), "<CODE>"),
              (os.environ.get("TETCN_DATA"), "<DATA>"), (os.environ.get("TETCN_RUNS"), "<RUNS>"),
              (os.environ.get("USER"), "<USER>"), (str(T.RUNS_ROOT), "<RUNS>"), (str(T.DATA_ROOT), "<DATA>"),
              (str(T.CODE_PATH.parent), "<CODE>"), (host, "<HOST>"), (host.split(".")[0], "<HOST>")]
    return sorted([(value, repl) for value, repl in values if value], key=lambda pair: -len(pair[0]))


def scrub_text(text, site):
    """Text for GitHub: the site name in `start on` lines, the private literals replaced, the last 2 MiB kept."""
    text = re.sub(r"start on \S+", f"start on {site}", text)
    for value, replacement in scrub_pairs():
        text = text.replace(value, replacement)
    data = text.encode("utf-8")
    if len(data) > MAX_TEXT_SCRUB_BYTES:
        data = data[-MAX_TEXT_SCRUB_BYTES:]
        text = data.decode("utf-8", errors="replace")
    return text


def private_literals(config):
    """The values a pushed blob must not contain (section 5.4, item 3). Short literals and hex-only ones are skipped."""
    host = socket.gethostname()
    values = [os.environ.get(k) for k in ("USER", "HOME", "TETCN_HOME", "TETCN_DATA", "TETCN_RUNS")]
    values += [str(T.RUNS_ROOT), str(T.DATA_ROOT), host, host.split(".")[0]] + list(config.get("private_words", []))
    return [v for v in values if v and len(v) >= 3 and not re.fullmatch(r"[0-9a-fA-F]+", v)]


def compile_patterns(config):
    return [re.compile(p) for p in config.get("private_patterns", [])]


# --------------------------------------------------------------------------- logging (section 5.5)

class Log:
    """One line per event on stdout, and the same as a JSON line in the actor's events file."""

    def __init__(self, actor, events_path, clock=time.time):
        self.actor, self.events_path, self.clock = actor, Path(events_path), clock
        self.once = set()

    def __call__(self, event, **fields):
        now = self.clock()
        text = " ".join(f"{key}={value}" for key, value in fields.items())
        print(f"{time.strftime('%Y-%m-%d %H:%M:%S %Z', time.localtime(now))} {self.actor} {event}" + (f" {text}" if text else ""),
              flush=True)
        T.append_jsonl(self.events_path, {"t": time.strftime("%Y-%m-%dT%H:%M:%S%z", time.localtime(now)), "actor": self.actor,
                                          "event": event, **fields})

    def once_only(self, key, event, **fields):
        if key not in self.once:
            self.once.add(key)
            self(event, **fields)


# --------------------------------------------------------------------------- policy and push checks (section 5.4)

class Policy:
    """What one actor may push: `path_allowed(path, status)`, its identity, the noreply address, literals and patterns."""

    def __init__(self, path_allowed, name, email, literals, patterns):
        self.path_allowed, self.name, self.email = path_allowed, name, email
        self.literals, self.patterns = literals, patterns


def check_push_allowed(git, policy):
    """Raises PrivacyBlocked(path) when the commit on HEAD may not be pushed: paths, identity, content."""
    branch_ref = git.origin_ref
    listing = git.run("diff", "--name-status", branch_ref, "HEAD")
    if listing.returncode != 0:
        raise PrivacyBlocked("<diff failed>")
    added_or_changed = []
    for line in listing.stdout.decode("utf-8", errors="replace").splitlines():
        fields = line.split("\t")
        status = fields[0][:1]
        if len(fields) != 2 or status not in ("A", "M", "D"):
            raise PrivacyBlocked(line)  # Renames and copies are never produced; refuse them.
        path = fields[1]
        if not policy.path_allowed(path, status):
            raise PrivacyBlocked(path)
        if status in ("A", "M"):
            added_or_changed.append(path)
    identity = git.run("log", "-1", "--format=%an%n%ae%n%cn%n%ce", "HEAD")
    if identity.stdout.decode("utf-8", errors="replace").split("\n")[:4] != [policy.name, policy.email, policy.name, policy.email]:
        raise PrivacyBlocked("<identity>")
    for path in added_or_changed:
        blob = git.run("cat-file", "blob", f"HEAD:{path}")
        text = blob.stdout.decode("utf-8", errors="replace")
        if PATH_LEAK_RE.search(text):
            raise PrivacyBlocked(path)
        for found in EMAIL_RE.findall(text):
            if found.lower() != policy.email.lower():
                raise PrivacyBlocked(path)
        for literal in policy.literals:
            if literal in text:
                raise PrivacyBlocked(path)
        for pattern in policy.patterns:
            if pattern.search(text):
                raise PrivacyBlocked(path)


# --------------------------------------------------------------------------- tree (section 4)

class Tree:
    """A snapshot of origin/<branch>, read from git ls-tree. Decisions read this, never the working tree."""

    def __init__(self, git, commit, entries):
        self.git, self.commit, self.entries = git, commit, entries

    def has(self, path):
        return path in self.entries

    def blob_sha(self, path):
        entry = self.entries.get(path)
        return entry[2] if entry else None

    def read(self, path, max_bytes):
        """bytes of a regular blob, None when absent; BadEntry for a symlink, a tree, or a blob over max_bytes."""
        entry = self.entries.get(path)
        if entry is None:
            return None
        mode, kind, sha, size = entry
        if mode != "100644" or kind != "blob" or size > max_bytes:
            raise BadEntry(f"{path}: mode {mode}, type {kind}, size {size}")
        return self.git.cat_blob(sha)

    def read_json(self, path, max_bytes=262144):
        data = self.read(path, max_bytes)
        if data is None:
            return None
        try:
            return json.loads(data.decode("utf-8"))
        except ValueError as error:
            raise BadEntry(f"{path}: {error}")

    def read_json_safe(self, path, max_bytes=262144):
        """Like read_json, but a malformed, symlinked or oversized file reads as a non-dict (here: {}), so one bad file
        never stops a pass. The file still counts as present (the callers test presence with has())."""
        try:
            value = self.read_json(path, max_bytes)
        except BadEntry:
            return {}
        return value if isinstance(value, dict) else {}

    def paths(self, prefix):
        return sorted(path for path in self.entries if path.startswith(prefix))

    def names(self, prefix):
        """Immediate children under prefix (files and folders), as names."""
        found = set()
        for path in self.entries:
            if path.startswith(prefix):
                found.add(path[len(prefix):].split("/", 1)[0])
        return found

    def ids(self, prefix, suffix=".json"):
        """Ids of the files `<prefix><id><suffix>`. Other names are not ids and are ignored by the callers."""
        found = set()
        for name in self.names(prefix):
            if name.endswith(suffix) and is_id(name[:-len(suffix)]):
                found.add(name[:-len(suffix)])
        return found


# --------------------------------------------------------------------------- the git layer (section 4)

class CoordGit:
    def __init__(self, clone_dir, remote_url, branch, ssh_command, timeout_seconds, user_name, user_email, policy=None,
                 hooks=None, on_fetch=None):
        self.clone_dir = Path(clone_dir)
        self.remote_url, self.branch = remote_url, branch
        self.ssh_command, self.timeout_seconds = ssh_command or DEFAULT_SSH, timeout_seconds
        self.user_name, self.user_email = user_name, user_email
        self.policy, self.hooks, self.on_fetch = policy, hooks or {}, on_fetch
        self.origin_ref = f"origin/{branch}"

    def _call(self, name, *args):
        hook = self.hooks.get(name)
        return hook(*args) if hook else None

    def run(self, *args):
        """git -C clone_dir ...; a timeout or a missing git is a failed command (returncode 124 or 127)."""
        environment = {**os.environ, "GIT_SSH_COMMAND": self.ssh_command, "GIT_TERMINAL_PROMPT": "0", "LC_ALL": "C"}
        try:
            return subprocess.run(["git", "-C", str(self.clone_dir), *args], capture_output=True, timeout=self.timeout_seconds,
                                  env=environment)
        except subprocess.TimeoutExpired:
            return subprocess.CompletedProcess(args, 124, b"", b"timeout")
        except OSError as error:
            return subprocess.CompletedProcess(args, 127, b"", str(error).encode())

    def cat_blob(self, sha):
        result = self.run("cat-file", "blob", sha)
        if result.returncode != 0:
            raise BadEntry(f"blob {sha} unreadable")
        return result.stdout

    def init_clone(self):
        home = Path(os.environ.get("TETCN_HOME", T.CODE_PATH.parent)).resolve()
        target = self.clone_dir.resolve()
        if target == home or home in target.parents or target == home / "pages_repo":
            raise FatalSetupError(f"clone_dir {target} is inside the repository checkout")
        if self.clone_dir.exists():
            probe = subprocess.run(["git", "-C", str(self.clone_dir), "config", "remote.origin.url"], capture_output=True, text=True)
            if probe.stdout.strip() != self.remote_url:
                raise FatalSetupError(f"{self.clone_dir} exists and is not a clone of {self.remote_url}")
        else:
            environment = {**os.environ, "GIT_SSH_COMMAND": self.ssh_command, "GIT_TERMINAL_PROMPT": "0", "LC_ALL": "C"}
            cloned = subprocess.run(["git", "clone", "--single-branch", "--branch", self.branch, "--no-tags", self.remote_url,
                                     str(self.clone_dir)], capture_output=True, timeout=max(self.timeout_seconds, 600),
                                    env=environment)
            if cloned.returncode != 0:
                raise FatalSetupError(f"clone failed: {cloned.stderr.decode(errors='replace')[-300:]}")
        self.guard()
        for key, value in (("user.name", self.user_name), ("user.email", self.user_email), ("core.symlinks", "false"),
                           ("push.default", "nothing")):
            self.run("config", key, value)

    def guard(self):
        """Before every reset or clean: the clone is the configured one, on the configured branch (section 4)."""
        top = self.run("rev-parse", "--show-toplevel")
        if top.returncode != 0 or Path(top.stdout.decode().strip()).resolve() != self.clone_dir.resolve():
            raise FatalSetupError("clone_dir is not the top level of its own clone")
        url = self.run("config", "remote.origin.url")
        if url.stdout.decode().strip() != self.remote_url:
            raise FatalSetupError("remote.origin.url differs from remote_url")
        head = self.run("rev-parse", "--abbrev-ref", "HEAD")
        if head.stdout.decode().strip() != self.branch:
            raise FatalSetupError(f"current branch is not {self.branch}")

    def _fetched(self, ok):
        if self.on_fetch:
            self.on_fetch(ok)

    def sync(self):
        """Fetch origin/<branch>, reset the clone to it, and read the tree. None when GitHub cannot be reached."""
        fetched = self.run("fetch", "--no-tags", "origin", f"+refs/heads/{self.branch}:refs/remotes/origin/{self.branch}")
        if fetched.returncode != 0:
            self._fetched(False)
            return None
        self.guard()
        if self.run("reset", "--hard", self.origin_ref).returncode != 0 or self.run("clean", "-fdx").returncode != 0:
            self._fetched(False)
            return None
        commit = self.run("rev-parse", self.origin_ref)
        listing = self.run("ls-tree", "-r", "-l", "--full-tree", self.origin_ref)
        if commit.returncode != 0 or listing.returncode != 0:
            self._fetched(False)
            return None
        entries = {}
        for line in listing.stdout.decode("utf-8", errors="replace").splitlines():
            meta, _, path = line.partition("\t")
            mode, kind, sha, size = meta.split()
            entries[path] = (mode, kind, sha, int(size) if size.isdigit() else -1)
        self._fetched(True)
        return Tree(self, commit.stdout.decode().strip(), entries)

    def commit(self, changes, message, actor=None):
        """changes: ("write", path, bytes) or ("delete", path). Returns False for an empty commit. Raises PrivacyBlocked
        after resetting the clone to origin when the commit may not be pushed."""
        paths = []
        for change in changes:
            path = change[1]
            full = self.clone_dir / path
            if change[0] == "write":
                full.parent.mkdir(parents=True, exist_ok=True)
                full.write_bytes(change[2])
            else:
                full.unlink(missing_ok=True)
            paths.append(path)
        if not paths:
            return False
        for path in paths:
            self.run("add", "-A", "--", path)
        if self.run("diff", "--cached", "--quiet").returncode == 0:
            return False
        committed = self.run("commit", "-q", "-m", message)
        if committed.returncode != 0:
            self.run("reset", "--hard", self.origin_ref)
            raise FatalSetupError(f"commit failed: {committed.stderr.decode(errors='replace')[-200:]}")
        if self.policy is not None:
            try:
                check_push_allowed(self, self.policy)
            except PrivacyBlocked:
                self.run("reset", "--hard", self.origin_ref)
                raise
        return True

    def push(self):
        """One push of HEAD. Never forced. "ok", "rejected" (someone else pushed first) or "error" (anything else,
        including a timeout: the caller treats the outcome as unknown)."""
        self._call("before_push")
        pushed = self.run("push", "--porcelain", "origin", f"HEAD:refs/heads/{self.branch}")
        text = (pushed.stdout + pushed.stderr).decode("utf-8", errors="replace")
        if pushed.returncode == 0:
            result = "ok"
        elif any(word in text for word in ("[rejected]", "non-fast-forward", "fetch first")):
            result = "rejected"
        else:
            result = "error"
        replaced = self._call("after_push", result)
        return replaced if replaced else result

    def transact(self, decide, actor):
        """The only way an actor pushes. decide(tree) -> (changes, message, after); pure except for reading the tree
        and in-memory or journal state. Returns (status, tree): "ok", "nothing", "unknown", "fetch_failed",
        "rejected_5x" or "privacy_blocked" (with the blocked path in place of the tree)."""
        for _ in range(5):
            tree = self.sync()
            if tree is None:
                return "fetch_failed", None
            changes, message, after = decide(tree)
            if not changes:
                return "nothing", tree
            try:
                self.commit(changes, message, actor)
            except PrivacyBlocked as blocked:
                return "privacy_blocked", blocked.path
            result = self.push()
            if result == "ok":
                if after:
                    after(tree)
                return "ok", tree
            if result == "error":
                return "unknown", tree
        return "rejected_5x", None


def open_git(config, clone_dir, policy, hooks=None, on_fetch=None):
    """A CoordGit from an actor config (section 6.1 / 7.1 keys)."""
    name, email = config.get("git_user_name", "AZhanQu"), config.get("git_user_email", NOREPLY_DEFAULT)
    return CoordGit(clone_dir, config["remote_url"], config.get("branch", "coord"), config.get("ssh_command"),
                    config.get("git_timeout_seconds", 180), name, email, policy=policy, hooks=hooks, on_fetch=on_fetch)


def local_iso(clock_value):
    """Human-readable local time with offset, for events and journals (never compared by any decision)."""
    return time.strftime("%Y-%m-%dT%H:%M:%S%z", time.localtime(clock_value))
