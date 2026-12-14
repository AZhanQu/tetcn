"""Simulation tests of the cross-cluster fit pulling (SPEC section 10): a FarmShare broker, remote bridges, real workers
(T.worker_loop with a fake trial runner), a bare git origin on local disk, and fake clocks. No ssh, no network, no GPU.

Run: .venv/bin/python tests/test_coord.py [--keep]   (prints "ok: N coord checks" and exits 0)
Also collected by pytest: each test_* function is independent of the others (each builds its own world).
The temporary folder comes from the system temp dir (TMPDIR); it is removed unless --keep is given."""
import contextlib
import io
import json
import os
import shutil
import socket
import subprocess
import sys
import tempfile
import time
import traceback
from pathlib import Path

KEEP = "--keep" in sys.argv
REPO = Path(__file__).resolve().parents[1]
TMP = Path(tempfile.mkdtemp(prefix="coordtest_"))
os.environ["TETCN_RUNS"] = str(TMP / "fs")
os.environ["TETCN_DATA"] = str(TMP / "data")
os.environ["GIT_SSH_COMMAND"] = "false"
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "slurm"))
import tetcn as T  # noqa: E402

assert not str(T.RUNS_ROOT).startswith("/scratch") and not str(T.DATA_ROOT).startswith("/scratch")
import coord_common as C  # noqa: E402
import coord_broker as B  # noqa: E402
import coord_bridge as BR  # noqa: E402
import finish_first as F  # noqa: E402

FIXTURE = REPO / "tests" / "fixtures" / "coord_spec_sample.json"
CHECKS = [0]
T.OOM_BACKOFF_SECONDS = 0
FAKE_HOST = socket.gethostname()


def check(condition, message="check failed"):
    CHECKS[0] += 1
    assert condition, message


class Clock:
    def __init__(self, now):
        self.now = now

    def __call__(self):
        return self.now

    def advance(self, seconds):
        self.now += seconds


@contextlib.contextmanager
def use_root(path):
    """Sets tetcn's run root (and nothing else) for the duration of one actor call."""
    saved = T.RUNS_ROOT
    T.RUNS_ROOT = Path(path)
    try:
        yield
    finally:
        T.RUNS_ROOT = saved


def release(actor):
    """Drops a broker's or bridge's process lock, as a process exit would (tests restart actors in one process)."""
    actor.lock_handle.close()


def git(*args, cwd=None):
    return subprocess.run(["git", *args], cwd=cwd, check=True, capture_output=True, text=True,
                          env={**os.environ, "GIT_TERMINAL_PROMPT": "0"}).stdout


class Crash(BaseException):  # A simulated process death: no in-process cleanup (Exception handlers) runs.
    pass


def fake_run_trial(identifier, device_name, threads):
    """Stands in for T.run_trial: writes the same files and registry line, and follows OUTCOMES (ok, failed, oom)."""
    directory = T.trial_dir(identifier)
    spec = T.read_json(directory / "spec.json")
    outcome = OUTCOMES.get(identifier, "ok")
    with (directory / "log.txt").open("a") as stream:
        stream.write(f"{T.utc_now()} start on {FAKE_HOST} device={device_name} threads={threads} code={T.CODE_SHA256[:12]}\n")
    if outcome == "oom":
        earlier = len(list(directory.glob("result.oom.*.json")))
        if earlier < T.OOM_RETRIES:
            T.write_json(directory / f"result.oom.{earlier}.json", {"id": identifier, "status": "oom"})
            return {"status": "oom_retry"}
    record = {"id": identifier, "spec": spec,
              "environment": {"time_utc": T.utc_now(), "host": FAKE_HOST, "pid": os.getpid(), "python": "3.12",
                              "platform": "linux-test", "code_sha256": T.CODE_SHA256, "code_path": str(T.CODE_PATH),
                              "slurm_job_id": "424242", "slurm_array_task": None, "torch": "2.0", "numpy": "1.26",
                              "pandas": "2.2", "cuda_device": None},
              "device": device_name, "started_utc": T.utc_now(),
              "status": "oom" if outcome == "oom" else ("failed" if outcome == "failed" else "ok"),
              "result": {"epochs": 3, "evaluations": {"val": {"metrics": {"capture_balanced_macro_f1": 0.5}}}},
              "wall_seconds": 1.5, "finished_utc": T.utc_now()}
    if record["status"] == "failed":
        record["error"] = f"RuntimeError: broke at {T.trial_dir(identifier)}"
        record["traceback"] = "Traceback ... private"
        record["result"] = {}
    if record["status"] == "oom":
        record["error"] = "CUDA out of memory"
    T.write_json(directory / "result.json", record)
    with (directory / "log.txt").open("a") as stream:
        stream.write(f"{T.utc_now()} finished status={record['status']} in 1.5 s\n")
    summary = {"id": identifier, "kind": spec["kind"], "status": record["status"], "dataset": spec["data"]["dataset"],
               "seconds": 1.5, "host": FAKE_HOST, "device": device_name, "finished_utc": record["finished_utc"],
               "val_capture_balanced_macro_f1": 0.5}
    T.append_jsonl(T.RUNS_ROOT / "registry.jsonl", summary)
    return record


OUTCOMES = {}


def real_cpu_worker(root):
    """The ordinary worker loop of tetcn (claim logic, entry handling), with the trial runner replaced."""
    saved = T.run_trial
    T.run_trial = fake_run_trial
    try:
        with use_root(root):
            T.worker_loop("cpu", 1, idle_exit_minutes=0, deadline_hours=1)
    finally:
        T.run_trial = saved


def spec_for(dataset, variant, budget, context, arm, cls, cpu_hours=0.5, seed=42):
    return {"kind": "fit", "data": {"dataset": dataset, "context": context, "design": "random_windows", "split_index": 3,
                                    "subset": "stack"},
            "model": {"variant": variant, "te_width": 16, "te_layers": 0, "num_heads": 2, "tcn_width": 0, "tcn_blocks": 0,
                      "repeats": 1, "_parameters": 1000},
            "train": {"learning_rates": {"all": 0.01}, "epochs": 2, "batch_size": 128, "micro_batch": 128},
            "seed": seed, "tags": {"stage": "final", "arm": arm, "variant": variant, "budget": budget, "context": context,
                                   "seed": 42, "split": 3},
            "resources": {"device": cls, "cpu_hours": cpu_hours}}


def make_fit(root, dataset, variant, budget, context, arm, cls, prio, cpu_hours=0.5, seed=42):
    """Queues one fit in a run root (as a driver would) and returns its id."""
    with use_root(root):
        return T.enqueue(spec_for(dataset, variant, budget, context, arm, cls, cpu_hours, seed), priority=prio)


def queue_names(root):
    folder = Path(root) / "queue"
    return sorted(os.listdir(folder)) if folder.exists() else []


def entry_of(root, identifier):
    return [name for name in queue_names(root) if name.endswith(f"_{identifier}.json")]


ALL_WORLDS = []  # Every World of the run: each test's history is scanned for private literals (main).


class World:
    """One FarmShare run root (fs), two remote roots (remA, remB), a bare origin with a coord branch, and the actors."""

    def __init__(self):
        ALL_WORLDS.append(self)
        self.tmp = TMP / f"w{len(list(TMP.iterdir()))}_{time.time_ns()}"
        self.fs = self.tmp / "fs"
        self.data = TMP / "data"  # tetcn reads its data root once, from the environment: one folder for all worlds.
        self.data.mkdir(parents=True, exist_ok=True)
        self.origin = self.tmp / "origin.git"
        self.roots = {"fs": self.fs, "remA": self.tmp / "remA", "remB": self.tmp / "remB"}
        for path in (self.fs, self.data, self.roots["remA"], self.roots["remB"]):
            for sub in ("queue", "claims", "workers", "trials", "gpu_roles"):
                (path / sub).mkdir(parents=True, exist_ok=True)
            (path / "registry.jsonl").write_text("")
        for remote in ("remA", "remB"):
            (self.roots[remote] / "coord_bridge").mkdir(exist_ok=True)
        git("init", "-q", "--bare", str(self.origin))
        # A pre-receive hook that rejects every push while the flag file exists (a push failure with fetch still working).
        hook = self.origin / "hooks" / "pre-receive"
        hook.write_text(f"#!/bin/sh\n[ -e '{self.tmp / 'reject_pushes'}' ] && exit 1\nexit 0\n")
        hook.chmod(0o755)
        seed = self.tmp / "seed"
        git("init", "-q", str(seed))
        git("checkout", "-q", "-b", "coord", cwd=seed)
        (seed / "mail").mkdir()
        (seed / "mail" / "README.md").write_text("human mailbox\n")
        git("add", "-A", cwd=seed)
        git("-c", "user.name=seed", "-c", "user.email=seed@example.invalid", "commit", "-q", "-m", "seed", cwd=seed)
        git("push", "-q", str(self.origin), "coord", cwd=seed)
        self.clock = Clock(time.time())
        self.bclock = self.clock  # The broker's clock.
        self.rclock = {"remA": Clock(self.clock.now - 1800), "remB": Clock(self.clock.now - 1800)}  # Its own, 30 min behind.
        self.ff = 0

    def broker_config(self, **overrides):
        config = {"runs_root": str(self.fs), "data_root": str(self.data), "remote_url": str(self.origin), "branch": "coord",
                  "clone_dir": str(self.tmp / "clone_broker"), "ssh_command": "false", "git_timeout_seconds": 60,
                  "git_user_name": "AZhanQu", "git_user_email": "AZhanQu@users.noreply.github.com", "pass_seconds": 120,
                  "confirm_seconds": 120, "claim_future_seconds": 604800, "allowed_builds": [T.CODE_SHA256],
                  "private_words": ["azq"], "private_patterns": ["\\b(rice|rye|oat|wheat|corn)-\\d+\\b"],
                  "max_result_bytes": 16777216, "max_text_bytes": 4194304,
                  "sites": {"sherlock": {"enabled": True, "max_budget": 1000000, "datasets": ["cc25", "tls_year22", "quic22"],
                                         "kinds": ["gpu", "cpu"], "arms": ["network"], "gpu_margin_gb": 4.0, "cpu_job_fraction": 0.75, "buffer": 1,
                                         "offer_ttl_hours": 3, "revoke_after_hours": 12, "orphan_gap_hours": 1,
                                         "not_started_revoke_hours": 24, "site_live_hours": 2, "confirmed_max_minutes": 10}}}
        config.update(overrides)
        return config

    def broker(self, hooks=None, **overrides):
        with use_root(self.fs):
            broker = B.Broker(self.broker_config(**overrides), clock=self.clock, hooks=hooks, environ=False)
            broker.git.init_clone()  # What `coord_broker.py init` does once.
            return broker

    def bridge_config(self, remote, **overrides):
        root = self.roots[remote]
        config = {"site": "sherlock", "runs_root": str(root), "data_root": str(self.data), "remote_url": str(self.origin),
                  "branch": "coord", "clone_dir": str(self.tmp / f"clone_{remote}"), "ssh_command": "false",
                  "git_timeout_seconds": 60, "git_user_name": "AZhanQu",
                  "git_user_email": "AZhanQu@users.noreply.github.com", "pass_seconds": 300, "heartbeat_minutes": 30,
                  "datasets": ["cc25", "tls_year22", "quic22"], "kinds": ["gpu", "cpu"], "max_budget": 1000000,
                  "max_gpu_gb": 11, "gpu_job_hours": 48.0, "cpu_job_hours": 48.0, "gpu_slots": 2, "cpu_slots": 2,
                  "slots_command": "", "start_deadline_hours": 6, "max_starts": 3, "private_words": [],
                  "private_patterns": ["\\bsh\\d\\d-\\d\\dn\\d\\d\\b"], "gpu_margin_gb": 4.0}
        config.update(overrides)
        return config

    def bridge(self, remote="remA", hooks=None, check_data=True, **overrides):
        with use_root(self.roots[remote]):
            bridge = BR.Bridge(self.bridge_config(remote, **overrides), clock=self.rclock[remote], hooks=hooks,
                               check_data=check_data, environ=False)
            bridge.git.init_clone()  # What `coord_bridge.py init` does once.
            return bridge

    def bridge_pass(self, bridge, remote="remA"):
        with use_root(self.roots[remote]):
            bridge.pass_once()

    def broker_pass(self, broker):
        with use_root(self.fs):
            broker.pass_once()

    def ff_beat(self):
        """finish_first's sweep (a real sweep, which also writes coord/finish_first.json)."""
        with use_root(self.fs):
            F.sweep()

    def advance(self, seconds):
        self.clock.advance(seconds)
        for clock in self.rclock.values():
            clock.advance(seconds)

    def origin_files(self, prefix=""):
        clone = self.tmp / "scan"
        if not clone.exists():
            git("clone", "-q", "--single-branch", "--branch", "coord", str(self.origin), str(clone))
        git("fetch", "-q", "origin", "coord", cwd=clone)
        git("reset", "-q", "--hard", "origin/coord", cwd=clone)
        listing = git("ls-tree", "-r", "--name-only", "origin/coord", cwd=clone).splitlines()
        return sorted(path for path in listing if path.startswith(prefix))

    def origin_blob(self, path):
        clone = self.tmp / "scan"
        self.origin_files()
        return git("show", f"origin/coord:{path}", cwd=clone)

    def warm_up(self, broker, bridge, cycles=2):
        """Bridge beats, finish_first sweeps and the broker observes, until both are 'live' and the site has changed."""
        for _ in range(cycles):
            self.broker_pass(broker)
            self.bridge_pass(bridge)
            self.advance(1900)
            self.ff_beat()
            self.broker_pass(broker)
            self.advance(10)
            self.bridge_pass(bridge)


def claimed_fit(seed=1, cls="cpuv7", prio=500, arm="network", dataset="tls_year22", budget=100_000, context=15):
    """A world in which one fit is hidden, offered and claimed by the bridge (remote entry queued, nothing run yet)."""
    world = World()
    with use_root(world.fs):
        identifier = make_fit(world.fs, dataset, "gdn", budget, context, arm, cls, prio, seed=seed)
    broker = world.broker()
    bridge = world.bridge()
    world.warm_up(broker, bridge)
    world.advance(121)
    world.broker_pass(broker)
    world.broker_pass(broker)
    world.bridge_pass(bridge)
    check(entry_of(world.roots["remA"], identifier), "claimed and queued remotely")
    return world, broker, bridge, identifier


def base_record(world, identifier, remote="remA"):
    """A result record as the remote worker writes it (before scrubbing), built from the remote spec."""
    with use_root(world.roots[remote]):
        spec = T.read_json(T.trial_dir(identifier) / "spec.json")
    return {"id": identifier, "spec": spec, "device": "cpu", "status": "ok", "site": "sherlock",
            "environment": {"host": "sherlock", "code_sha256": T.CODE_SHA256, "time_utc": T.utc_now()},
            "result": {"epochs": 2, "evaluations": {"val": {"metrics": {"capture_balanced_macro_f1": 0.4}}}},
            "wall_seconds": 2.0, "started_utc": T.utc_now(), "finished_utc": T.utc_now()}


def push_commit(world, changes, message="tampered probe"):
    """Commits to origin from a scratch clone, bypassing the broker's checks (a hostile or buggy pusher)."""
    clone = world.tmp / "probe"
    if not clone.exists():
        git("clone", "-q", "--single-branch", "--branch", "coord", str(world.origin), str(clone))
    git("fetch", "-q", "origin", "coord", cwd=clone)
    git("reset", "-q", "--hard", "origin/coord", cwd=clone)
    for path, data in changes.items():
        full = clone / path
        if data is None:
            git("rm", "-q", "-f", "--ignore-unmatch", path, cwd=clone)
            continue
        full.parent.mkdir(parents=True, exist_ok=True)
        if isinstance(data, tuple) and data[0] == "symlink":
            if full.exists() or full.is_symlink():
                full.unlink()
            os.symlink(data[1], full)
        else:
            full.write_bytes(data)
    git("add", "-A", cwd=clone)
    git("-c", "user.name=AZhanQu", "-c", "user.email=AZhanQu@users.noreply.github.com", "commit", "-q", "-m", message, cwd=clone)
    git("push", "-q", "origin", "HEAD:refs/heads/coord", cwd=clone)


def history_blobs(world):
    """Every blob reachable from any ref of origin, as text. A leak pushed and deleted later still counts (review)."""
    git_dir = ["--git-dir", str(world.origin)]
    texts = []
    for line in git(*git_dir, "rev-list", "--objects", "--all").splitlines():
        sha = line.split(" ", 1)[0]
        if git(*git_dir, "cat-file", "-t", sha).strip() == "blob":
            texts.append(git(*git_dir, "cat-file", "blob", sha))
    return texts


def history_json(world):
    found = []
    for text in history_blobs(world):
        try:
            found.append(json.loads(text))
        except ValueError:
            pass
    return found


def assert_history_clean(world):
    """No blob in the history of a world holds the test's paths, the host name or a path of the scrubbed roots."""
    for text in history_blobs(world):
        check(str(TMP) not in text and str(world.tmp) not in text, "no test path in a pushed blob")
        check(FAKE_HOST not in text, "no host name in a pushed blob")
        check(not C.PATH_LEAK_RE.search(text), "no path in a pushed blob")


def snapshot_queue(root):
    """Every queue entry of this identifier-agnostic folder set: (folder, name) -> content."""
    found = {}
    for folder in B.RETURNING_FOLDERS:
        directory = Path(root) / folder
        if directory.exists():
            for name in os.listdir(directory):
                found[(folder, name)] = (directory / name).read_bytes()
    return found


def claimed_pool_once(world, broker, bridge, count=2):
    """Offers the fits already hidden (the bridge then claims them on its next pass)."""
    world.advance(121)
    world.broker_pass(broker)
    world.broker_pass(broker)


def hidden_ids(world):
    return sorted(p.stem for p in (world.fs / "coord" / "journal").glob("*.json"))


def test_1_spec_id_fixture():
    spec = T.read_json(FIXTURE)
    check(C.spec_id(spec) == "3d1206e9c105c561f23184aa", "spec_id of the fixture")
    check(T.trial_id(spec) != "3d1206e9c105c561f23184aa", "trial_id of the raw spec differs (id and queued_utc)")


def test_1b_unit_checks():
    for bad in ("../../xx", "ABC", "x" * 24):
        check(not C.is_id(bad), f"not an id: {bad}")
    world = World()
    with use_root(world.fs):
        try:
            B.safe_trial_dir("../../xx")
        except ValueError:
            pass
        else:
            raise AssertionError("containment check did not raise")
    check(C.worker_classes("cpu")[-1] == "gpuv3" and "remote" not in C.LOCAL_CLASSES and "gpusec" not in C.LOCAL_CLASSES,
          "worker classes")
    check("gpuv4" in C.LOCAL_CLASSES and "cpuv13" in C.LOCAL_CLASSES and "gpusmall" not in C.LOCAL_CLASSES, "local classes")


def test_2_normal_flow_end_to_end():
    world = World()
    with use_root(world.fs):
        for i in range(3):
            make_fit(world.fs, "tls_year22", "gdn", 100_000, 15, "network", "cpuv7", 500 + i, seed=i)
        for i in range(2):
            make_fit(world.fs, "tls_year22", "gdn", 100_000, 15, "network", "gpuv3", 510 + i, seed=10 + i)
    broker = world.broker()
    bridge = world.bridge()
    world.broker_pass(broker)  # Nothing hidden before the site has changed at least once.
    check(not hidden_ids(world), "nothing hidden before the site is seen")
    world.bridge_pass(bridge)  # Beats.
    world.advance(1900)
    world.ff_beat()
    world.broker_pass(broker)
    world.advance(10)
    world.bridge_pass(bridge)
    world.ff_beat()
    world.broker_pass(broker)  # Hides up to the slots plus the buffer per kind.
    hidden = hidden_ids(world)
    check(1 <= len(hidden) <= 6, f"hidden fits: {len(hidden)}")
    with use_root(world.fs):
        active = set(T._final_active_ids())
    for identifier in hidden:
        check(identifier in active, "hidden fit is active on FarmShare")
        names = entry_of(world.fs, identifier)
        check(len(names) == 1 and "_remote_" in names[0], "only the remote marker is queued")
        check(os.path.getmtime(world.fs / "claims" / identifier) > time.time() + 6 * 86400, "claim mtime is ahead")
    world.advance(121)
    world.broker_pass(broker)
    world.broker_pass(broker)  # Offers.
    check(world.origin_files("pool/"), "pool files are on origin")
    world.bridge_pass(bridge)
    for _ in range(8):  # Slots free up as results come back: run, push, import, until every fit is closed.
        real_cpu_worker(world.roots["remA"])
        world.bridge_pass(bridge)
        world.broker_pass(broker)
        if not hidden_ids(world) and not world.origin_files("claims/"):
            break
    check(not hidden_ids(world) and world.origin_files("done/"), "every fit finished")
    for identifier in hidden:
        record = T.read_json(world.fs / "trials" / identifier[:2] / identifier / "result.json")
        check(record["site"] == "sherlock" and record["environment"]["host"] == "remote:sherlock", "imported result")
        check((world.fs / "trials" / identifier[:2] / identifier / "log.remote.txt").exists(), "remote log kept")
    check(world.origin_blob("mail/README.md") == "human mailbox\n", "mail untouched")
    check(not world.origin_files("results/"), "no result left on origin after the done commits (review)")
    pushed = [b for b in history_json(world) if isinstance(b, dict) and b.get("id") in hidden and "environment" in b]
    check(pushed, "the pushed results are in the history")
    for record in pushed:  # Review: the environment holds only the allowlist and the site name.
        check(set(record["environment"]) == {"python", "code_sha256", "torch", "numpy", "pandas", "cuda_device", "time_utc", "host"},
              f"environment allowlist: {sorted(record['environment'])}")
    registry = T.read_jsonl(world.fs / "registry.jsonl")
    for identifier in hidden:
        check(sum(1 for r in registry if r.get("id") == identifier and r.get("site") == "sherlock") == 1,
              "one registry line per imported fit")
    check(not any("_remote_" in n for n in queue_names(world.fs)), "no marker left on FarmShare")


def test_3_two_bridges_race():
    world = World()
    with use_root(world.fs):
        for i in range(4):
            make_fit(world.fs, "tls_year22", "gdn", 100_000, 15, "network", "cpuv7", 500 + i, seed=i)
    other = world.bridge("remB")
    state = {"fired": False}

    def rival_pushes_first():
        if not state["fired"]:
            state["fired"] = True
            world.bridge_pass(other, "remB")  # The other bridge's claims land first, so this push is rejected.

    bridge = world.bridge("remA", hooks={"before_push": rival_pushes_first})
    broker = world.broker()
    world.warm_up(broker, bridge)  # Offers
    world.advance(121)
    world.broker_pass(broker)
    world.broker_pass(broker)
    for _ in range(3):
        world.bridge_pass(bridge)
        world.bridge_pass(other, "remB")
    claimed = world.origin_files("claims/")
    ids = [path[len("claims/"):-len(".json")] for path in claimed]
    check(ids and len(ids) == len(set(ids)), "every id claimed once on origin")
    for identifier in ids:
        queued = entry_of(world.roots["remA"], identifier) + entry_of(world.roots["remB"], identifier)
        check(len(queued) == 1, "every claimed id is queued in exactly one remote root")
    owners = {json.loads(world.origin_blob(path))["bridge_instance"] for path in claimed}
    check(owners == {bridge.instance, other.instance}, "both bridges claimed fits, each on its own claims")
    check(state["fired"], "the rival pushed first")


def test_4a_claim_wins_the_race():
    world = World()
    with use_root(world.fs):
        identifier = make_fit(world.fs, "tls_year22", "gdn", 100_000, 15, "network", "cpuv7", 500)
    broker = world.broker()
    bridge = world.bridge()
    world.warm_up(broker, bridge)
    world.advance(121)
    world.broker_pass(broker)
    world.broker_pass(broker)  # Offered.
    world.advance(3 * 3600 + 60)  # Past the offer TTL, but the bridge claims first.
    world.bridge_pass(bridge)
    world.broker_pass(broker)
    check(not world.origin_files("revoked/"), "no withdraw after the claim landed")
    check(broker.journals[identifier]["state"] == "claimed", "fit stays claimed")


def test_4b_withdraw_then_farmshare_runs_it():
    world = World()
    with use_root(world.fs):
        identifier = make_fit(world.fs, "tls_year22", "gdn", 100_000, 15, "network", "cpuv7", 500)
    broker = world.broker()
    bridge = world.bridge()
    world.warm_up(broker, bridge)
    world.advance(121)
    world.broker_pass(broker)
    world.broker_pass(broker)
    check(identifier in hidden_ids(world), "hidden")
    world.advance(3 * 3600 + 60)  # The offer TTL passes with no bridge claim.
    world.broker_pass(broker)
    check(world.origin_files("revoked/"), "withdrawn")
    check(entry_of(world.fs, identifier) and "_remote_" not in entry_of(world.fs, identifier)[0], "original entry back")
    world.bridge_pass(bridge)  # Review: the bridge re-decides after the withdraw and must not claim the fit.
    check(not world.origin_files(f"claims/{identifier}.json"), "bridge did not claim the withdrawn offer")
    check(not entry_of(world.roots["remA"], identifier), "no remote queue entry for the withdrawn offer")
    with use_root(world.fs):
        check(identifier in T._final_active_ids(), "still active on FarmShare (restored entry)")
    real_cpu_worker(world.fs)
    world.broker_pass(broker)
    world.broker_pass(broker)
    check(world.origin_files("done/"), "done after the local run")
    journal = T.read_json(world.fs / "coord" / "closed" / f"{identifier}.json")
    check(journal["farmshare_only"] and journal["outcome"] == "farmshare_result", "farmshare_result outcome")
    with use_root(world.fs):
        check(identifier not in T._final_active_ids(), "not active after its result")
    world.bridge_pass(bridge)  # The bridge never offers it again.
    world.broker_pass(broker)
    check(not any(n == f"pool/{identifier}.json" for n in world.origin_files("pool/")), "never offered again")


def test_5a_late_result_after_revoke():
    """The bridge stops; the broker revokes after 12 h and restores the fit; the restarted bridge pushes the result
    later, and the broker imports it through the late path (imported_late), with nothing run locally."""
    world, broker, bridge, identifier = claimed_fit()
    with use_root(world.roots["remA"]):
        check(T._claim(identifier) is not None, "remote run holds its claim")
    release(bridge)
    for _ in range(14):
        world.advance(3600)
        world.broker_pass(broker)
    check(world.origin_files("revoked/"), "revoked after 12 h of silence")
    check(broker.journals[identifier]["state"] == "restored", "restored")
    check(entry_of(world.fs, identifier) and "_remote_" not in entry_of(world.fs, identifier)[0], "original entry back")
    with use_root(world.roots["remA"]):  # The remote run finishes (its worker writes the record and drops the claim).
        fake_run_trial(identifier, "cpu", 1)
        (T.RUNS_ROOT / "claims" / identifier).unlink()
    bridge = world.bridge()
    world.bridge_pass(bridge)
    check(world.origin_files("results/"), "late result on origin")
    world.broker_pass(broker)
    world.advance(121)
    world.broker_pass(broker)
    world.broker_pass(broker)
    closed = T.read_json(world.fs / "coord" / "closed" / f"{identifier}.json")
    check(closed["outcome"] == "imported_late", f"outcome {closed['outcome']}")
    check(not entry_of(world.fs, identifier), "restored entries deleted")
    check(not os.path.lexists(world.fs / "claims" / identifier), "local claim released")
    real_cpu_worker(world.fs)
    check(not (world.fs / "trials" / identifier[:2] / identifier / "log.txt").exists(), "nothing ran on FarmShare")
    check(T.read_json(world.fs / "trials" / identifier[:2] / identifier / "result.json")["site"] == "sherlock", "late result")


def test_5b_local_worker_holds_claim():
    """A local worker holds the claim while the late result waits: deferred. The local run finishes first and keeps its
    result; the broker then closes the fit as late_discarded and never overwrites the local result."""
    world, broker, bridge, identifier = claimed_fit()
    release(bridge)
    for _ in range(14):
        world.advance(3600)
        world.broker_pass(broker)
    with use_root(world.roots["remA"]):
        fake_run_trial(identifier, "cpu", 1)
    bridge = world.bridge()
    world.bridge_pass(bridge)
    with use_root(world.fs):
        held = T._claim(identifier)  # A local worker takes the claim mid-run.
    check(held is not None, "local worker holds the claim")
    world.broker_pass(broker)
    check(not (world.fs / "trials" / identifier[:2] / identifier / "log.remote.txt").exists(), "late result deferred")
    # Review: a local run longer than the 120 s window keeps its claim; the remote result waits and nothing is overwritten.
    held_bytes = (world.fs / "claims" / identifier).read_bytes()
    world.advance(300)
    for _ in range(3):
        world.broker_pass(broker)
    check(not (world.fs / "trials" / identifier[:2] / identifier / "result.json").exists(), "no result.json while running")
    check(not (world.fs / "trials" / identifier[:2] / identifier / "log.remote.txt").exists(), "still no remote log")
    check((world.fs / "claims" / identifier).read_bytes() == held_bytes, "the local claim is unchanged")
    with use_root(world.fs):
        fake_run_trial(identifier, "cpu", 1)  # The local worker finishes and writes its result.
        (T.RUNS_ROOT / "claims" / identifier).unlink(missing_ok=True)  # Its claim goes with it.
    local_bytes = (world.fs / "trials" / identifier[:2] / identifier / "result.json").read_bytes()
    world.advance(121)
    world.broker_pass(broker)
    world.broker_pass(broker)
    world.broker_pass(broker)
    closed = T.read_json(world.fs / "coord" / "closed" / f"{identifier}.json")
    check(closed["outcome"] == "late_discarded", f"outcome {closed['outcome']}")
    check((world.fs / "trials" / identifier[:2] / identifier / "result.json").read_bytes() == local_bytes,
          "local result unchanged")


def run_until_crash(world, broker, bridge, passes=8):
    """The warm-up sequence of World.warm_up, stopped by a Crash; True when one was raised."""
    try:
        for _ in range(passes):
            world.broker_pass(broker)
            world.bridge_pass(bridge)
            world.advance(1900)
            world.ff_beat()
    except Crash:
        return True
    return False


def test_6_broker_restart_cases():
    # (a) crash after the claim, before the journal: the restart removes the orphan claim; the fit is selectable again.
    world = World()
    with use_root(world.fs):
        identifier = make_fit(world.fs, "tls_year22", "gdn", 100_000, 15, "network", "cpuv7", 500)

    def after_claim(name):
        raise Crash(name)

    broker = world.broker(hooks={"after_claim": after_claim})
    bridge = world.bridge()
    check(run_until_crash(world, broker, bridge), "crash after the claim")
    check(os.path.lexists(world.fs / "claims" / identifier), "claim exists at the crash")
    release(broker)
    broker = world.broker()  # A restart resets the site timers, so the site must be seen again before any hide.
    with use_root(world.fs):
        broker.recover()
    check(not os.path.lexists(world.fs / "claims" / identifier), "orphan claim removed")
    world.warm_up(broker, bridge)
    check(identifier in broker.journals, "selectable again: hidden after the restart")
    release(broker)
    release(bridge)

    # (b) crash mid-hide: the restart puts every original back, removes the marker and the journal.
    world = World()
    with use_root(world.fs):
        identifier = make_fit(world.fs, "tls_year22", "gdn", 100_000, 15, "network", "cpuv7", 500)
        make_fit(world.fs, "tls_year22", "gdn", 100_000, 15, "network", "gpuv3", 501, seed=7)
    before = snapshot_queue(world.fs)

    def mid_hide(name):
        raise Crash(name)

    broker = world.broker(hooks={"mid_hide": mid_hide})
    bridge = world.bridge()
    check(run_until_crash(world, broker, bridge), "crash mid-hide")
    check(any("_remote_" in n for n in queue_names(world.fs)), "a marker exists at the crash")
    crashed_journals = list((world.fs / "coord" / "journal").glob("*.json"))
    check(len(crashed_journals) == 1, "one journal at the crash")
    journal = T.read_json(crashed_journals[0])
    identifier = journal["id"]
    before = {(o["folder"], o["name"]): o["content"] for o in journal["originals"]}
    check(journal["state"] == "hiding" and before, "journal holds the originals while hiding")
    release(broker)
    broker = world.broker()
    with use_root(world.fs):
        broker.recover()
    after = {key: json.loads(value) for key, value in snapshot_queue(world.fs).items() if key[1].endswith(f"_{identifier}.json")}
    check(after == before, "the crashed fit's entries are back: exact names and contents")
    check(not (world.fs / "coord" / "hidden" / identifier).exists(), "hidden folder removed")
    check(not any("_remote_" in name for name in queue_names(world.fs)), "no marker")
    check(not (world.fs / "coord" / "journal" / f"{identifier}.json").exists(), "journal removed")
    release(broker)
    release(bridge)

    # (c) an ambiguous offer push: the next pass sees pool/<id> and moves on, with no second pool commit.
    world = World()
    with use_root(world.fs):
        identifier = make_fit(world.fs, "tls_year22", "gdn", 100_000, 15, "network", "cpuv7", 500)
    state = {"armed": False}
    holder = {}

    def after_push(result):
        if result == "ok" and state["armed"] and "pool/" in git_names(holder["broker"]):
            state["armed"] = False
            return "error"  # The push landed, but the answer is lost (a timeout).
        return None

    broker = world.broker(hooks={"after_push": after_push})
    holder["broker"] = broker
    bridge = world.bridge()
    world.warm_up(broker, bridge)
    world.advance(121)
    if broker.journals[identifier]["state"] == "hidden":
        world.broker_pass(broker)  # Confirmed.
    check(broker.journals[identifier]["state"] == "confirmed", "confirmed before the offer")
    state["armed"] = True
    world.broker_pass(broker)  # The offer goes out with an unknown outcome.
    check(broker.journals[identifier]["state"] == "offered" and broker.journals[identifier].get("offer_unknown"),
          "unknown outcome: offered (never abandoned locally)")
    world.broker_pass(broker)
    check(world.origin_files("pool/"), "pool on origin")
    check(broker.journals[identifier]["state"] == "offered" and not broker.journals[identifier].get("offer_unknown"),
          "the later tree shows the pool file: offer confirmed as landed")
    check(commits_touching(world, f"pool/{identifier}.json") == 1, "exactly one pool commit")
    release(broker)
    release(bridge)

    # (d) a crash after the local write, before the registry: the restart writes the registry line once and pushes done.
    world, broker, bridge, identifier = claimed_fit()
    real_cpu_worker(world.roots["remA"])
    release(bridge)
    bridge = world.bridge()
    world.bridge_pass(bridge)  # Results pushed.

    def after_local(name):
        raise Crash(name)

    release(broker)
    broker = world.broker(hooks={"after_local_import": after_local})
    try:
        world.broker_pass(broker)
        crashed = False
    except Crash:
        crashed = True
    check(crashed, "crash after the local result")
    release(broker)
    broker = world.broker()
    with use_root(world.fs):
        broker.recover()
    for _ in range(3):
        world.broker_pass(broker)
    lines = [r for r in T.read_jsonl(world.fs / "registry.jsonl") if r.get("id") == identifier and r.get("site") == "sherlock"]
    check(len(lines) == 1, "one registry line after the restart")
    check(world.origin_files("done/"), "done pushed")
    closed = T.read_json(world.fs / "coord" / "closed" / f"{identifier}.json")
    check(closed["outcome"] == "imported", f"outcome {closed['outcome']}")
    release(broker)
    release(bridge)


def git_names(broker):
    """Names of the files in the broker's last commit (inside a hook)."""
    return broker.git.run("show", "--name-only", "--format=", "HEAD").stdout.decode()


def commits_touching(world, path):
    clone = world.tmp / "scan"
    world.origin_files()
    return len(git("log", "--format=%H", "--", path, cwd=clone).split())


def test_7_silence_and_orphans():
    """A claimed fit survives 11 h 59 min of silence and is revoked at 12 h; a claim owned by a bridge that is gone is
    revoked as an orphan once another bridge keeps beating the site."""
    world, broker, bridge, identifier = claimed_fit()
    release(bridge)
    # Silence is counted from the broker's own observation of the last change (section 6.2), so the 12 h run from there.
    world.advance(3600)
    world.broker_pass(broker)
    last_seen = max(broker.seen[("claim", identifier)]["last_change"], broker.seen[("site", "sherlock")]["last_change"])
    while world.clock.now < last_seen + 12 * 3600 - 120:
        world.advance(min(3600, last_seen + 12 * 3600 - 120 - world.clock.now))
        world.broker_pass(broker)
    check(not world.origin_files("revoked/"), "no revoke at 11 h 58 min of silence")
    world.advance(240)
    world.broker_pass(broker)
    check(world.origin_files("revoked/"), "revoked at 12 h of silence")
    world, broker, bridge, identifier = claimed_fit(seed=3)
    release(bridge)
    other = world.bridge("remB")  # Another bridge: it beats the site, and does not own this claim.
    for _ in range(14):
        world.advance(3600)
        world.bridge_pass(other, "remB")
        world.broker_pass(broker)
    revoked = [json.loads(world.origin_blob(p)) for p in world.origin_files("revoked/")]
    check(revoked and revoked[0]["reason"] == "orphaned", f"orphan revoke: {revoked}")


def test_7_fetch_outage_does_not_revoke():
    world, broker, bridge, identifier = claimed_fit()
    world.broker_pass(broker)  # Review: the broker has seen the claim before the outage starts.
    check(broker.journals[identifier]["state"] == "claimed", "claim seen before the outage")
    release(bridge)
    hidden_origin = world.origin.with_name("origin.off.git")
    os.rename(world.origin, hidden_origin)
    try:
        for _ in range(13):
            world.advance(3600)
            world.broker_pass(broker)
    finally:
        os.rename(hidden_origin, world.origin)
    world.broker_pass(broker)
    check(not os.path.exists(world.origin.with_name("origin.off.git")), "origin back")
    check(not world.origin_files("revoked/"), "no revoke while GitHub was unreachable")
    check(broker.journals[identifier]["state"] == "claimed", "still claimed after the outage")
    world.advance(11 * 3600)
    world.broker_pass(broker)
    check(not world.origin_files("revoked/"), "no revoke within 12 h of the first good fetch")
    world.advance(3600 + 120)
    world.broker_pass(broker)
    check(world.origin_files("revoked/"), "revoked 12 h after the first good fetch")


def test_8_push_rejected_retry():
    world = World()
    with use_root(world.fs):
        make_fit(world.fs, "tls_year22", "gdn", 100_000, 15, "network", "cpuv7", 500)
    other = world.bridge("remB")
    results = []
    state = {"fired": False}

    def rival_beats_first(*args):
        if not state["fired"]:
            state["fired"] = True
            world.bridge_pass(other, "remB")  # Its heartbeat lands first: the broker's push is rejected.

    broker = world.broker(hooks={"before_push": rival_beats_first,
                                 "after_push": lambda result: results.append(result)})
    bridge = world.bridge()
    world.warm_up(broker, bridge)
    check("rejected" in results and "ok" in results[results.index("rejected"):], f"retried after rejection: {results[:6]}")
    check(world.origin_files("broker/"), "broker config landed after the retry")
    check(world.origin_files("sites/"), "site file present")


def test_9_several_entries_one_fit():
    """One fit with four entries (CPU, GPU, a side-folder GPU entry, and a class that is never offered): all four are
    hidden with one marker; a re-created entry is re-hidden; a revoke returns all of them exactly, with no duplicate."""
    world = World()
    with use_root(world.fs):
        identifier = make_fit(world.fs, "tls_year22", "gdn", 100_000, 15, "network", "cpuv7", 960, seed=9)
        for folder, name in (("queue", f"0960_gpuv7_{identifier}.json"), ("queue", f"0300_gpusec_{identifier}.json"),
                             ("queue_paused_xgboost_20261125", f"0999_gpuv7_{identifier}.json")):
            (world.fs / folder).mkdir(exist_ok=True)
            (world.fs / folder / name).write_text(json.dumps({"id": identifier, "device": name.split("_")[1], "priority": 1}))
    check(len(snapshot_queue(world.fs)) == 4, "four entries before the hide")
    broker = world.broker()
    bridge = world.bridge()
    world.warm_up(broker, bridge)
    check(identifier in hidden_ids(world), "hidden")
    hidden_folder = world.fs / "coord" / "hidden" / identifier
    check(len(list(hidden_folder.iterdir())) == 4, "all four originals hidden")
    markers = queue_names(world.fs)
    check(len(markers) == 1 and markers[0].endswith(f"_remote_{identifier}.json"), f"one marker: {markers}")
    journal = T.read_json(world.fs / "coord" / "journal" / f"{identifier}.json")
    originals = {(o["folder"], o["name"]): o["content"] for o in journal["originals"]}
    check(len(originals) == 4, "journal records the four originals")
    with use_root(world.fs):  # A driver restart re-creates one of them.
        T.write_json(world.fs / "queue" / f"{journal['originals'][0]['name']}" if journal["originals"][0]["folder"] == "queue"
                     else world.fs / "queue" / "0960_gpuv7_stray.json", journal["originals"][0]["content"])
    world.broker_pass(broker)
    check(queue_names(world.fs) == markers, "the stray entry is re-hidden")
    real_cpu_worker(world.fs)
    check(not (world.fs / "trials" / identifier[:2] / identifier / "result.json").exists(), "never run on FarmShare")
    world.advance(121)
    world.broker_pass(broker)
    world.broker_pass(broker)
    check(world.origin_files("pool/"), "offered")
    write_request_for(world, "revoke", identifier)
    world.broker_pass(broker)
    check(world.origin_files("revoked/"), "withdrawn")
    back = {key: json.loads(value) for key, value in snapshot_queue(world.fs).items()}
    check(back == originals, "all four entries back with their exact names and contents, no duplicate")
    check(not any("_remote_" in n for n in queue_names(world.fs)), "no marker left")


def write_request_for(world, command, identifier=None, force=False):
    with use_root(world.fs):
        B.write_request(world.fs, command, identifier, force)


def test_10_finish_first_ignores_remote():
    world = World()
    with use_root(world.fs):
        exported = make_fit(world.fs, "tls_year22", "gdn", 100_000, 15, "network", "cpuv7", 500, seed=30)
        xgb = make_fit(world.fs, "tls_year22", "gdn", 100_000, 15, "with_xgboost", "cpuv7", 500, seed=31)
    for identifier in (exported, xgb):  # Both are exported: a marker in queue/, and the originals gone from queue/.
        for name in list(queue_names(world.fs)):
            if name.endswith(f"_{identifier}.json"):
                (world.fs / "queue" / name).unlink()
        (world.fs / "queue" / f"0500_remote_{identifier}.json").write_text(json.dumps({"id": identifier, "device": "remote"}))
    hold = world.fs / "queue_paused_xgboost_20261125"
    hold.mkdir(exist_ok=True)
    (hold / f"0500_gpuv7_{xgb}.json").write_text(json.dumps({"id": xgb, "device": "gpuv7", "priority": 500}))
    for _ in range(4):
        with use_root(world.fs):
            F.sweep()
    check(f"0500_remote_{exported}.json" in queue_names(world.fs), "network marker keeps its name and folder")
    check(f"0500_remote_{xgb}.json" in queue_names(world.fs), "with-XGBoost marker keeps its name")
    check((hold / f"0500_gpuv7_{xgb}.json").exists(), "the GPU twin of an exported CPU with-XGBoost fit stays held")
    check(json.loads((world.fs / "coord" / "finish_first.json").read_text())["sweeps"] >= 4, "sweeps counted")


def test_11_active_ids_across_states():
    world, broker, bridge, identifier = claimed_fit()
    with use_root(world.fs):
        check(identifier in T._final_active_ids(), "active while claimed")
        check(T._claim(identifier) is None, "a worker cannot take the broker's claim")
    real_cpu_worker(world.roots["remA"])
    release(bridge)
    bridge = world.bridge()
    world.bridge_pass(bridge)
    for _ in range(3):
        world.broker_pass(broker)
    with use_root(world.fs):
        check(identifier not in T._final_active_ids(), "not active after import")
    check((world.fs / "trials" / identifier[:2] / identifier / "result.json").exists(), "result exists")


def test_12_tampered_results_rejected():
    variants = {
        "id_mismatch": lambda r: r.update(id="0" * 24),
        "budget_changed": lambda r: r["spec"]["tags"].update(budget=1_000_000),
        "failed_status": lambda r: r.update(status="failed"),
        "bad_build": lambda r: r["environment"].update(code_sha256="00" * 32),
    }
    for number, (name, change) in enumerate(variants.items()):
        world, broker, bridge, identifier = claimed_fit(seed=50 + number)
        record = base_record(world, identifier)
        change(record)
        push_commit(world, {f"results/{identifier}/result.json": json.dumps(record).encode()}, f"probe {name}")
        world.broker_pass(broker)
        check(broker.journals[identifier].get("result_rejected"), f"{name} rejected")
        world.broker_pass(broker)
        check(world.origin_files("revoked/"), f"{name} revoked")
        check(not (world.fs / "trials" / identifier[:2] / identifier / "result.json").exists(), f"{name}: no local result")
        check(entry_of(world.fs, identifier) and "_remote_" not in entry_of(world.fs, identifier)[0], f"{name}: restored")
        check(any(r.get("event") == "result_rejected" for r in T.read_jsonl(world.fs / "coord" / "events.jsonl")),
              f"{name}: logged")
    world, broker, bridge, identifier = claimed_fit(seed=60)
    push_commit(world, {f"results/{identifier}/result.json": ("symlink", "../../../etc/passwd")}, "probe symlink")
    world.broker_pass(broker)
    check(broker.journals[identifier].get("result_rejected", "").startswith("bad_entry"), "symlink rejected")
    world, broker, bridge, identifier = claimed_fit(seed=61)
    push_commit(world, {f"results/{identifier}/result.json": b"{" + b" " * (17 * 1024 * 1024) + b"}"}, "probe huge")
    world.broker_pass(broker)
    check(broker.journals[identifier].get("result_rejected", "").startswith("bad_entry"), "17 MiB result rejected")
    world, broker, bridge, identifier = claimed_fit(seed=62)
    stranger = "ab" * 12
    record = base_record(world, identifier)
    push_commit(world, {"results/ABC/result.json": b"{}", f"results/{stranger}/result.json": json.dumps(dict(record, id=stranger)).encode()},
                "probe unknown ids")
    world.broker_pass(broker)
    check(not world.origin_files("revoked/"), "unknown ids are ignored")
    check(not (world.fs / "trials" / "AB").exists(), "no folder made for an unknown id")


def test_13_oom_and_failed_are_give_backs():
    world = World()
    with use_root(world.fs):
        oom_id = make_fit(world.fs, "tls_year22", "gdn", 100_000, 15, "network", "cpuv7", 500, seed=1)
        failed_id = make_fit(world.fs, "tls_year22", "gdn", 100_000, 15, "network", "cpuv7", 501, seed=2)
    OUTCOMES[oom_id] = "oom"
    OUTCOMES[failed_id] = "failed"
    broker = world.broker()
    bridge = world.bridge()
    world.warm_up(broker, bridge)
    world.advance(121)
    world.broker_pass(broker)
    world.broker_pass(broker)
    world.bridge_pass(bridge)
    real_cpu_worker(world.roots["remA"])
    world.bridge_pass(bridge)
    check(not world.origin_files(f"results/{oom_id}/") and not world.origin_files(f"results/{failed_id}/"), "no results pushed")
    gives = {p: json.loads(world.origin_blob(p)) for p in world.origin_files("giveback/")}
    check(len(gives) == 2, f"two give-backs: {sorted(gives)}")
    reasons = sorted(g["reason"] for g in gives.values())
    check(reasons == ["failed", "oom"], f"reasons {reasons}")
    for path in gives:
        text = world.origin_blob(path)
        check(str(world.tmp) not in text and "Traceback" not in text and "traceback" not in text, "give-back is scrubbed")
    world.broker_pass(broker)
    world.broker_pass(broker)
    check(entry_of(world.fs, oom_id) and entry_of(world.fs, failed_id), "both restored on FarmShare")
    OUTCOMES.clear()
    real_cpu_worker(world.fs)
    world.broker_pass(broker)
    world.broker_pass(broker)
    for identifier in (oom_id, failed_id):
        closed = T.read_json(world.fs / "coord" / "closed" / f"{identifier}.json")
        check(closed["outcome"] == "farmshare_result", f"{identifier} finished on FarmShare")


def test_14_privacy_block():
    world, broker, bridge, identifier = claimed_fit()
    release(bridge)
    bridge = world.bridge()
    with use_root(world.roots["remA"]):
        fake_run_trial(identifier, "cpu", 1)
        (T.trial_dir(identifier) / "history.csv").write_text("step,path\n1,/home/someone/x\n")
    world.bridge_pass(bridge)
    gives = [json.loads(world.origin_blob(p)) for p in world.origin_files("giveback/")]
    check(gives and gives[0]["reason"] == "privacy_blocked", f"privacy give-back: {gives}")
    check(not world.origin_files(f"results/{identifier}/"), "nothing from the fit reached origin")
    for path in world.origin_files():
        check("/home/" not in world.origin_blob(path) or path == "mail/README.md", "no /home/ on origin")


def test_15_bridge_restart_adopts_claims():
    world, broker, bridge, identifier = claimed_fit()
    release(bridge)
    bridge = world.bridge()
    world.bridge_pass(bridge)
    check(len(entry_of(world.roots["remA"], identifier)) == 1, "one remote entry after the restart")
    real_cpu_worker(world.roots["remA"])
    world.bridge_pass(bridge)
    world.broker_pass(broker)
    world.broker_pass(broker)
    check(sum(1 for r in T.read_jsonl(world.fs / "registry.jsonl") if r.get("id") == identifier and r.get("site")) == 1,
          "one registry line")


def test_16_not_started_gives_back_and_restores():
    world, broker, bridge, identifier = claimed_fit()
    world.rclock["remA"].advance(7 * 3600)  # The remote never starts it (no worker for the class).
    world.bridge_pass(bridge)
    world.bridge_pass(bridge)
    tomb = world.origin_blob(f"claims/{identifier}.json")
    gives = [json.loads(world.origin_blob(p)) for p in world.origin_files("giveback/")]
    check(gives and gives[0]["reason"] == "not_started", f"give-back: {gives}")
    check(not entry_of(world.roots["remA"], identifier), "remote entry removed")
    check((world.roots["remA"] / "claims" / identifier).read_text().startswith("coord-tombstone"), "tombstone")
    world.broker_pass(broker)
    world.broker_pass(broker)
    check(entry_of(world.fs, identifier) and "_remote_" not in entry_of(world.fs, identifier)[0], "restored")
    check(broker.journals[identifier]["farmshare_only"], "farmshare only")
    check(tomb is not None, "claim file kept until done")


def test_17_limits():
    world = World()
    with use_root(world.fs):
        big = make_fit(world.fs, "tls_year22", "gdn", 10_000_000, 15, "network", "gpuv7", 500, seed=5)
        cpu_big = make_fit(world.fs, "tls_year22", "gdn", 100_000, 15, "network", "cpuv7", 500, cpu_hours=40.0, seed=6)
        local_only = make_fit(world.fs, "tls_year22", "gdn", 100_000, 15, "network", "gpusec", 500, seed=8)
        running = make_fit(world.fs, "tls_year22", "gdn", 100_000, 15, "network", "cpuv7", 500, seed=9)
    write_worker_status(world.fs, running)
    broker = world.broker()
    bridge = world.bridge()
    world.warm_up(broker, bridge)
    hidden = hidden_ids(world)
    for identifier in (big, cpu_big, local_only, running):
        check(identifier not in hidden, "never hidden")
    with use_root(world.fs):
        gpu = make_fit(world.fs, "tls_year22", "gdn", 100_000, 15, "network", "gpuv3", 500, seed=12)
    release(bridge)
    release(broker)
    small = world.bridge(max_gpu_gb=3.0)  # Its largest GPU is 3 GB: a GPU fit needs its estimate plus 4 GB.
    broker = world.broker()
    world.warm_up(broker, small)
    check(gpu not in hidden_ids(world), "a GPU fit above the largest GPU is never hidden")


def write_worker_status(root, identifier):
    (Path(root) / "workers" / "testhost_1.json").write_text(json.dumps({"state": "running", "trial": identifier, "kind": "cpu"}))


def test_39_network_only_site_is_never_offered_a_with_xgboost_fit():
    """Dec 13 (user): Sherlock gets network fits only. A with-XGBoost CPU entry in the queue is not hidden or offered; a
    network CPU entry is (the default arms list of a site is ["network"])."""
    world = World()
    with use_root(world.fs):
        xgb = make_fit(world.fs, "tls_year22", "gdn", 100_000, 15, "with_xgboost", "cpuv7", 500, seed=130)
        net = make_fit(world.fs, "tls_year22", "gdn", 100_000, 15, "network", "cpuv7", 501, seed=131)
    broker = world.broker()
    bridge = world.bridge()
    world.warm_up(broker, bridge)
    world.advance(121)
    world.broker_pass(broker)
    world.broker_pass(broker)  # Offers.
    pools = world.origin_files("pool/")
    check(f"pool/{net}.json" in pools, "the network entry is offered")
    check(net in hidden_ids(world), "the network entry is hidden for the offer")
    check(xgb not in hidden_ids(world), "the with-XGBoost entry is not hidden")
    check(f"pool/{xgb}.json" not in pools, "the with-XGBoost entry is never offered")
    check(entry_of(world.fs, xgb), "the with-XGBoost entry stays in FarmShare's queue")
    release(bridge)
    release(broker)


def test_40_site_that_lists_with_xgboost_is_offered_those_fits():
    """The same kind of entry, with the site's arms list naming with_xgboost: that fit is offered."""
    world = World()
    with use_root(world.fs):
        xgb = make_fit(world.fs, "tls_year22", "gdn", 100_000, 15, "with_xgboost", "cpuv7", 500, seed=132)
    site = {**world.broker_config()["sites"]["sherlock"], "arms": ["network", "with_xgboost"]}
    broker = world.broker(sites={"sherlock": site})
    bridge = world.bridge()
    world.warm_up(broker, bridge)
    world.advance(121)
    world.broker_pass(broker)
    world.broker_pass(broker)  # Offers.
    check(f"pool/{xgb}.json" in world.origin_files("pool/"), "the with-XGBoost entry is offered when the site lists it")
    release(bridge)
    release(broker)


def test_41_arms_are_checked_and_applied_per_site():
    """Dec 13 (user): the per-site arms list is part of the config. Known names pass (the default is ["network"]); a misspelt
    name is refused at startup; a with-XGBoost spec is never offered to a site whose list lacks it, whatever the list holds."""
    base = World().broker_config()
    check(B.check_arms(base) is None, "the example config passes")
    check(B.check_arms({"sites": {"sherlock": {}}}) is None, "no arms key: the default applies")
    for bad in (["with-xgboost"], "network", ["network", "xgboost"], None):
        try:
            B.check_arms({"sites": {"sherlock": {"arms": bad}}})
            check(False, f"arms {bad!r} must be refused")
        except C.FatalSetupError:
            pass
    check(B.check_arms({"sites": {"sherlock": {"arms": []}}}) is None, "an empty list is allowed (nothing offered)")
    xgb_spec = {"tags": {"arm": "with_xgboost"}}
    net_spec = {"tags": {"arm": "network"}}
    check(B.arm_offered({}, net_spec) and not B.arm_offered({}, xgb_spec), "default list: network only")
    check(not B.arm_offered({"arms": ["network"]}, xgb_spec), "explicit network-only list refuses with_xgboost")
    check(not B.arm_offered({"arms": []}, net_spec), "empty list offers nothing")
    check(not B.arm_offered({"arms": ["network", "with_xgboost"]}, {"tags": {}}), "a spec without an arm is never offered")


def test_bridge_lock_second_copy_exits():
    world = World()
    bridge = world.bridge()
    try:
        world.bridge()
    except BR.AlreadyRunning:
        pass
    else:
        raise AssertionError("second bridge did not refuse")
    release(bridge)


def test_bench_subprocess():
    result = subprocess.run([sys.executable, str(REPO / "slurm" / "bench" / "test_finish_first_10m.py"), str(REPO)],
                            capture_output=True, text=True, env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"})
    check(result.returncode == 0 and "ok:" in result.stdout, "finish_first 10M bench prints ok")


def claimed_offered(seed=1, **kwargs):
    """claimed_fit, then one broker pass that observes the claim (the journal is 'claimed')."""
    world, broker, bridge, identifier = claimed_fit(seed=seed, **kwargs)
    world.broker_pass(broker)
    check(broker.journals[identifier]["state"] == "claimed", "claim observed")
    return world, broker, bridge, identifier


def test_18_ambiguous_offer_that_landed_is_not_abandoned():
    """Review (duplicates, must-fix): both fits are confirmed; GitHub is down for 10 minutes; the first good pass offers
    them, the push lands but reports an error. The fits must stay offered (never abandoned) and run once, remotely."""
    world = World()
    with use_root(world.fs):
        first = make_fit(world.fs, "tls_year22", "gdn", 100_000, 15, "network", "cpuv7", 500, seed=21)
        second = make_fit(world.fs, "tls_year22", "gdn", 100_000, 15, "network", "cpuv7", 501, seed=22)
    state = {"armed": False}

    def after_push(result):
        if result == "ok" and state["armed"]:
            state["armed"] = False
            return "error"  # The push landed, but the answer was lost.
        return None

    broker = world.broker(hooks={"after_push": after_push})
    bridge = world.bridge()
    world.warm_up(broker, bridge)  # Both fits are confirmed by now and not yet offered.
    check(broker.journals[first]["state"] == "confirmed" and broker.journals[second]["state"] == "confirmed", "both confirmed")
    hidden_origin = world.origin.with_name("origin.off.git")
    os.rename(world.origin, hidden_origin)
    try:
        for _ in range(4):
            world.advance(150)
            world.broker_pass(broker)  # GitHub unreachable: nothing is decided.
    finally:
        os.rename(hidden_origin, world.origin)
    state["armed"] = True
    world.broker_pass(broker)  # Offers go out; the push lands; the answer is an error.
    for identifier in (first, second):
        check(broker.journals[identifier]["state"] == "offered" and broker.journals[identifier].get("offer_unknown"),
              "offered with an unknown outcome")
    check(world.origin_files(f"pool/{first}.json") and world.origin_files(f"pool/{second}.json"), "both pools on origin")
    world.broker_pass(broker)  # The later tree says the offers landed.
    check(not broker.journals[first].get("offer_unknown") and not broker.journals[second].get("offer_unknown"), "landed")
    check(not any(e.get("event") == "abandon" for e in T.read_jsonl(world.fs / "coord" / "events.jsonl")), "never abandoned")
    world.bridge_pass(bridge)
    check(world.origin_files("claims/") and len(world.origin_files("claims/")) == 2, "both claimed remotely")
    for _ in range(8):
        real_cpu_worker(world.roots["remA"])
        world.bridge_pass(bridge)
        world.broker_pass(broker)
        if not world.origin_files("claims/") and not world.origin_files("pool/"):
            break
    for identifier in (first, second):
        closed = T.read_json(world.fs / "coord" / "closed" / f"{identifier}.json")
        check(closed["outcome"] == "imported", f"ran remotely only: {closed['outcome']}")
        lines = [r for r in T.read_jsonl(world.fs / "registry.jsonl") if r.get("id") == identifier]
        check(len(lines) == 1 and lines[0].get("site") == "sherlock", "one registry line, from the remote run")
    release(bridge)
    release(broker)


def test_18b_ambiguous_offer_that_did_not_land_goes_back_to_farmshare():
    """Review: the offer push fails (nothing lands). The next pass's tree shows no pool file, so the fits go back to
    FarmShare, the cooldown keeps them from being re-hidden at once, and no bridge ever claims them."""
    world = World()
    with use_root(world.fs):
        first = make_fit(world.fs, "tls_year22", "gdn", 100_000, 15, "network", "cpuv7", 500, seed=23)
        second = make_fit(world.fs, "tls_year22", "gdn", 100_000, 15, "network", "cpuv7", 501, seed=24)
    state = {"armed": False, "away": False}
    away = world.origin.with_name("origin.gone.git")

    def before_push():
        if state["armed"]:
            state["armed"] = False
            state["away"] = True
            os.rename(world.origin, away)  # The push cannot reach origin: git reports an error.

    def after_push(result):
        if state["away"]:
            state["away"] = False
            os.rename(away, world.origin)
        return None

    broker = world.broker(hooks={"before_push": before_push, "after_push": after_push})
    bridge = world.bridge()
    world.warm_up(broker, bridge)  # Confirmed, not yet offered.
    check(broker.journals[first]["state"] == "confirmed", "confirmed before the offer")
    state["armed"] = True
    world.broker_pass(broker)  # The offer push fails: unknown outcome.
    check(broker.journals[first]["state"] == "offered" and broker.journals[first].get("offer_unknown"), "unknown: offered")
    world.broker_pass(broker)  # The fresh tree has no pool file: the fits are back on FarmShare.
    check(first not in broker.journals and second not in broker.journals, "journals dropped")
    check(not world.origin_files("pool/"), "nothing on origin")
    check(not [n for n in queue_names(world.fs) if "_remote_" in n], "no marker left")
    check(not hidden_ids(world), "not re-hidden during the cooldown")
    world.bridge_pass(bridge)
    check(not world.origin_files("claims/"), "no bridge claim")
    real_cpu_worker(world.fs)
    world.broker_pass(broker)
    for identifier in (first, second):  # Abandoned: no journal, the result is FarmShare's own.
        record = T.read_json(world.fs / "trials" / identifier[:2] / identifier / "result.json")
        check(record.get("site") is None and not (world.fs / "trials" / identifier[:2] / identifier / "log.remote.txt").exists(),
              "ran once, on FarmShare")
    check(any(e.get("event") == "abandon" and e.get("reason") == "offer_not_landed"
              for e in T.read_jsonl(world.fs / "coord" / "events.jsonl")), "abandon reason recorded")
    release(bridge)
    release(broker)


def test_19_restored_gpu_xgboost_fit_is_released_from_the_hold():
    """Review (duplicates and liveness, must-fix): a restored GPU-only with-XGBoost fit, held while a network fit waits,
    is released after the network fit is gone. Before the fix its restored journal kept it in the hold forever."""
    world = World()
    with use_root(world.fs):
        identifier = make_fit(world.fs, "tls_year22", "gdn", 100_000, 15, "with_xgboost", "gpuv7", 999, seed=41)
        for _ in range(4):
            F.sweep()  # Nothing else is queued: the entry leaves the hold (XGBOOST_RELEASE_SWEEPS quiet sweeps).
    check(entry_of(world.fs, identifier), "the GPU with-XGBoost entry is in queue/")
    broker = world.broker(sites={"sherlock": {**world.broker_config()["sites"]["sherlock"], "arms": ["network", "with_xgboost"]}})
    bridge = world.bridge()
    world.warm_up(broker, bridge)
    world.advance(121)
    world.broker_pass(broker)
    world.broker_pass(broker)  # Offered.
    world.bridge_pass(bridge)
    world.broker_pass(broker)  # Claimed by the bridge.
    check(broker.journals[identifier]["state"] == "claimed", "claimed")
    write_request_for(world, "revoke", identifier, force=True)
    world.broker_pass(broker)  # Withdrawn and restored.
    world.bridge_pass(bridge)
    check(broker.journals[identifier]["state"] == "restored", "restored")
    with use_root(world.fs):
        network = make_fit(world.fs, "tls_year22", "gdn", 100_000, 15, "network", "cpuv7", 500, seed=42)
        F.sweep()  # A network fit is queued: the with-XGBoost entry is held.
    check(not entry_of(world.fs, identifier) and (world.fs / F.XGBOOST_HOLD / f"999_gpuv7_{identifier}.json").exists(),
          "held while a network fit waits")
    for name in entry_of(world.fs, network):
        (world.fs / "queue" / name).unlink()  # The network fit has finished.
    for _ in range(4):
        with use_root(world.fs):
            F.sweep()
    check(entry_of(world.fs, identifier) and "queue_paused" not in entry_of(world.fs, identifier)[0],
          "released back into queue/ after the quiet sweeps")
    with use_root(world.fs):
        check(identifier in T._final_active_ids(), "active on FarmShare again")
        check(identifier not in F.remote_journal_ids(world.fs / "coord"), "restored journal is not a remote fit")
    release(bridge)
    release(broker)


def test_20_rejected_result_still_closes_the_fit():
    """Review (should-fix): a rejected result leaves origin's results/ and claims; FarmShare runs the fit; done is written
    and the pool, claims, results and give-backs of the fit are removed."""
    world, broker, bridge, identifier = claimed_offered(seed=70)
    record = base_record(world, identifier)
    record["environment"]["code_sha256"] = "00" * 32  # Not in allowed_builds.
    push_commit(world, {f"results/{identifier}/result.json": json.dumps(record).encode()}, "probe bad build")
    world.broker_pass(broker)
    check(broker.journals[identifier].get("result_rejected") == "build", "rejected")
    world.broker_pass(broker)
    check(world.origin_files("revoked/"), "revoked")
    real_cpu_worker(world.fs)
    world.broker_pass(broker)
    world.broker_pass(broker)
    check(world.origin_files("done/"), "done written for the rejected fit")
    check(not any(world.origin_files(p) for p in (f"claims/{identifier}.json", f"pool/{identifier}.json")), "pool and claim gone")
    check(not world.origin_files(f"results/{identifier}/"), "results gone")
    closed = T.read_json(world.fs / "coord" / "closed" / f"{identifier}.json")
    check(closed["outcome"] == "farmshare_result", f"closed: {closed['outcome']}")
    release(bridge)
    release(broker)


def test_21_revoked_offer_leaves_no_remote_entry():
    """Review (should-fix): a revoke lands while the fit is queued remotely with no worker: the bridge removes the remote
    entry, leaves a tombstone claim and releases the state."""
    world, broker, bridge, identifier = claimed_offered(seed=71)
    write_request_for(world, "revoke", identifier, force=True)
    world.broker_pass(broker)
    check(world.origin_files("revoked/"), "revoked")
    world.bridge_pass(bridge)
    check(not entry_of(world.roots["remA"], identifier), "remote entry removed")
    check((world.roots["remA"] / "claims" / identifier).read_text().startswith("coord-tombstone"), "tombstone claim")
    check(bridge.states[identifier]["phase"] == "released", "released")
    release(bridge)
    release(broker)


def test_22_tombstone_refuses_a_running_remote_attempt():
    """Review: a fresh remote claim (a worker runs the fit) makes tombstone() return 'running' and the entry stays."""
    world, broker, bridge, identifier = claimed_offered(seed=72)
    with use_root(world.roots["remA"]):
        check(T._claim(identifier) is not None, "the remote worker holds its claim")
    with use_root(world.roots["remA"]):
        check(bridge.tombstone(identifier) == "running", "tombstone refuses a fresh claim")
    check(entry_of(world.roots["remA"], identifier), "the remote entry stays")
    release(bridge)
    release(broker)


def test_23_done_removes_the_queued_remote_entry():
    """Review: the fit finishes on FarmShare while the remote entry is still queued (no remote worker): done removes it."""
    world, broker, bridge, identifier = claimed_offered(seed=73)
    release(bridge)
    write_request_for(world, "revoke", identifier, force=True)
    world.broker_pass(broker)
    real_cpu_worker(world.fs)
    world.broker_pass(broker)
    world.broker_pass(broker)
    check(world.origin_files("done/"), "done")
    bridge = world.bridge()
    world.bridge_pass(bridge)
    check(not entry_of(world.roots["remA"], identifier), "remote entry removed at done")
    check((world.roots["remA"] / "claims" / identifier).read_text().startswith("coord-tombstone"), "tombstone claim")
    check(bridge.states[identifier]["phase"] == "closed", "closed")
    release(bridge)
    release(broker)


def test_24_done_while_the_remote_attempt_runs_closes_after_it_stops():
    """Review (should-fix): done arrives while a remote attempt still runs: the fit is 'closing', not closed, and the
    tombstone is retried on later passes until the attempt has stopped."""
    world, broker, bridge, identifier = claimed_offered(seed=74)
    release(bridge)
    with use_root(world.roots["remA"]):
        check(T._claim(identifier) is not None, "the remote attempt runs")
    bridge = world.bridge()
    world.bridge_pass(bridge)
    check(bridge.states[identifier]["phase"] == "running", "running")
    write_request_for(world, "revoke", identifier, force=True)
    world.broker_pass(broker)
    real_cpu_worker(world.fs)
    world.broker_pass(broker)
    world.broker_pass(broker)
    check(world.origin_files("done/"), "done")
    world.bridge_pass(bridge)
    check(bridge.states[identifier]["phase"] == "closing", f"closing: {bridge.states[identifier]['phase']}")
    check(entry_of(world.roots["remA"], identifier), "entry kept while the attempt runs")
    (world.roots["remA"] / "claims" / identifier).unlink()  # The attempt stops (oom retry or time limit).
    world.bridge_pass(bridge)
    check(bridge.states[identifier]["phase"] == "closed", "closed once it stopped")
    check(not entry_of(world.roots["remA"], identifier), "remote entry removed")
    release(bridge)
    release(broker)


def test_25_claim_heartbeat_keeps_a_long_remote_run_alive():
    """Review (should-fix): a remote run of 14 hours with a live bridge is never revoked as orphaned or silent."""
    world, broker, bridge, identifier = claimed_offered(seed=75)
    with use_root(world.roots["remA"]):
        check(T._claim(identifier) is not None, "the remote run holds its claim")
    for _ in range(14):
        world.advance(3600)
        world.bridge_pass(bridge)
        world.broker_pass(broker)
        os.utime(world.roots["remA"] / "claims" / identifier, None)  # The worker refreshes its claim.
    check(not world.origin_files("revoked/"), "no revoke after 14 hours of a healthy bridge")
    check(broker.journals[identifier]["state"] == "claimed", "still claimed")
    release(bridge)
    release(broker)


def test_26_late_import_survives_a_broker_restart():
    """Review (should-fix): a claimed fit whose broker claim was lost gets its late token; after a broker restart the late
    import still happens (the restart sets the late timer for every journal with a late token)."""
    world, broker, bridge, identifier = claimed_offered(seed=80)
    (world.fs / "claims" / identifier).unlink()  # The broker's local claim is lost.
    real_cpu_worker(world.roots["remA"])
    world.bridge_pass(bridge)
    world.broker_pass(broker)
    check(broker.journals[identifier].get("late_token"), "late token saved while claimed")
    release(broker)
    broker = world.broker()
    with use_root(world.fs):
        broker.recover()
    world.advance(121)
    for _ in range(3):
        world.broker_pass(broker)
    closed = T.read_json(world.fs / "coord" / "closed" / f"{identifier}.json")
    check(closed["outcome"] == "imported_late", f"imported after the restart: {closed['outcome']}")
    release(bridge)
    release(broker)


def test_27_worker_claim_defers_the_late_result():
    """Review (should-fix): the broker claim is replaced by a worker claim before the result arrives: the late import waits."""
    world, broker, bridge, identifier = claimed_offered(seed=81)
    real_cpu_worker(world.roots["remA"])
    world.bridge_pass(bridge)
    (world.fs / "claims" / identifier).unlink()
    with use_root(world.fs):
        check(T._claim(identifier) is not None, "a local worker claims it")
    world.advance(121)
    for _ in range(3):
        world.broker_pass(broker)
    check(not (world.fs / "trials" / identifier[:2] / identifier / "result.json").exists(), "no result imported under the worker")
    check(not (world.fs / "trials" / identifier[:2] / identifier / "log.remote.txt").exists(), "no remote log")
    release(bridge)
    release(broker)


def test_28_failed_hide_leaves_no_orphan_claim():
    """Review (should-fix): an exception after the claim and before the journal is saved removes the claim at once; an
    exception after the save is unwound on the next pass. The fit is hidden again on the next pass either way."""
    world = World()
    with use_root(world.fs):
        identifier = make_fit(world.fs, "tls_year22", "gdn", 100_000, 15, "network", "cpuv7", 500, seed=85)
    raised = {"n": 0}

    def after_claim(name):
        if raised["n"] == 0:
            raised["n"] = 1
            raise ValueError("simulated failure before the journal is saved")

    broker = world.broker(hooks={"after_claim": after_claim})
    bridge = world.bridge()
    try:
        world.warm_up(broker, bridge)
    except ValueError:
        pass
    check(raised["n"] == 1, "the failure was raised")
    check(not os.path.lexists(world.fs / "claims" / identifier), "no claim left behind")
    check(identifier not in broker.journals, "no journal")
    check(entry_of(world.fs, identifier) and "_remote_" not in entry_of(world.fs, identifier)[0], "entry still local")
    world.warm_up(broker, bridge)
    check(identifier in hidden_ids(world), "hidden on a later pass")
    release(bridge)
    release(broker)


def test_28b_failed_hide_after_the_save_is_unwound():
    world = World()
    with use_root(world.fs):
        identifier = make_fit(world.fs, "tls_year22", "gdn", 100_000, 15, "network", "cpuv7", 500, seed=86)
    raised = {"n": 0}

    def mid_hide(name):
        if raised["n"] == 0:
            raised["n"] = 1
            raise RuntimeError("simulated failure after the journal is saved")

    broker = world.broker(hooks={"mid_hide": mid_hide})
    bridge = world.bridge()
    try:
        world.warm_up(broker, bridge)
    except RuntimeError:
        pass
    check(raised["n"] == 1, "the failure was raised")
    check(broker.journals[identifier]["state"] == "hiding", "left in hiding")
    world.broker_pass(broker)  # Unwinds the hiding journal first (the fit may be hidden again later in this pass).
    check(any(e.get("event") == "hide_unwound" for e in T.read_jsonl(world.fs / "coord" / "events.jsonl")), "unwound")
    check(not os.path.lexists(world.fs / "claims" / identifier) or identifier in broker.journals, "no orphan claim")
    world.warm_up(broker, bridge)
    check(identifier in hidden_ids(world), "hidden again")
    release(bridge)
    release(broker)


def test_29_error_text_with_a_path_does_not_block_the_bridge():
    """Review (git-ops, must-fix): a give-back whose error names a path outside the scrubbed roots (/oak/) is pushed with the
    error text removed; the bridge's heartbeat keeps going."""
    world, broker, bridge, identifier = claimed_offered(seed=83)
    OUTCOMES[identifier] = "failed"
    with use_root(world.roots["remA"]):
        fake_run_trial(identifier, "cpu", 1)
        path = T.trial_dir(identifier) / "result.json"
        record = T.read_json(path)
        record["error"] = "OSError: [Errno 5] Input/output error: '/oak/stanford/groups/lab/x.npy'"
        T.write_json(path, record)
    OUTCOMES.pop(identifier, None)
    world.bridge_pass(bridge)
    gives = [json.loads(world.origin_blob(p)) for p in world.origin_files("giveback/")]
    check(gives and gives[0]["reason"] == "failed" and gives[0]["error"] == "", f"give-back without the error text: {gives}")
    check(not any("/oak/" in world.origin_blob(p) for p in world.origin_files()), "no /oak/ path on origin")
    before = json.loads(world.origin_blob("sites/sherlock.json"))["beat"]
    world.advance(1900)
    world.bridge_pass(bridge)
    check(json.loads(world.origin_blob("sites/sherlock.json"))["beat"] > before, "heartbeats go on")
    bridge.states[identifier]["error"] = "/oak/x"
    bridge.handle_privacy(f"giveback/{identifier}.json")
    check(bridge.states[identifier]["error"] == "", "a blocked give-back loses its error text")
    release(bridge)
    release(broker)


def test_30_blocked_pool_file_returns_the_fit_to_farmshare():
    """Review (should-fix): the pool file is blocked by the content check: the fit goes back to FarmShare and the rest of
    the broker's work goes on (no halt); FarmShare runs the fit once."""
    world = World()
    spec = spec_for("tls_year22", "gdn", 100_000, 15, "network", "cpuv7")
    spec["tags"]["note"] = "zzqxw-private"
    with use_root(world.fs):
        identifier = T.enqueue(spec, priority=500)
    broker = world.broker(private_words=["zzqxw"])
    bridge = world.bridge()
    world.warm_up(broker, bridge)
    world.advance(121)
    world.broker_pass(broker)  # Confirmed.
    world.broker_pass(broker)  # The offer is blocked.
    check(broker.journals[identifier]["state"] == "restored" and broker.journals[identifier]["farmshare_only"], "restored")
    check(not world.origin_files("pool/"), "nothing blocked reached origin")
    check(entry_of(world.fs, identifier) and "_remote_" not in entry_of(world.fs, identifier)[0], "entry back")
    real_cpu_worker(world.fs)
    world.broker_pass(broker)
    closed = T.read_json(world.fs / "coord" / "closed" / f"{identifier}.json")
    check(closed["outcome"] == "farmshare_result", f"ran on FarmShare once: {closed['outcome']}")
    release(bridge)
    release(broker)


def test_31_malformed_coord_files_do_not_stop_the_passes():
    """Review (should-fix): a malformed claim, pool or site file is treated as absent (or unreadable); no pass_error."""
    world, broker, bridge, identifier = claimed_offered(seed=84)
    push_commit(world, {"claims/aaaaaaaaaaaaaaaaaaaaaaaa.json": b"{not json", "pool/bbbbbbbbbbbbbbbbbbbbbbbb.json": b"{nope"},
                "malformed claim and pool")
    world.bridge_pass(bridge)
    world.broker_pass(broker)
    world.bridge_pass(bridge)
    check(broker.journals[identifier]["state"] == "claimed", "the claimed fit is unaffected")
    push_commit(world, {"sites/sherlock.json": b"{bad"}, "malformed site")
    world.broker_pass(broker)
    world.advance(1900)
    world.bridge_pass(bridge)  # The bridge rewrites its site file.
    events = T.read_jsonl(world.fs / "coord" / "events.jsonl") + T.read_jsonl(world.roots["remA"] / "coord_bridge" / "events.jsonl")
    check(not any(e.get("event") == "pass_error" for e in events), "no pass_error")
    release(bridge)
    release(broker)


def test_32_push_failures_are_logged_and_offers_are_undone():
    """Review (should-fix): the pushes fail while fetches work: ERROR 'cannot push to GitHub' is logged, nothing reaches
    origin, and once pushes work again the fits are offered normally."""
    world = World()
    with use_root(world.fs):
        for i in range(3):
            make_fit(world.fs, "tls_year22", "gdn", 100_000, 15, "network", "cpuv7", 500 + i, seed=90 + i)
    broker = world.broker()
    bridge = world.bridge()
    world.warm_up(broker, bridge)
    flag = world.tmp / "reject_pushes"
    flag.write_text("1")
    world.advance(121)
    for _ in range(4):
        world.broker_pass(broker)
    check(not world.origin_files("pool/"), "no offer reached origin")
    world.advance(3700)  # The cooldowns end; fits are hidden and confirmed again, and their offers fail for 30 minutes.
    world.ff_beat()
    world.broker_pass(broker)
    world.advance(121)
    world.broker_pass(broker)
    world.broker_pass(broker)
    events = T.read_jsonl(world.fs / "coord" / "events.jsonl")
    check(any(e.get("event") == "ERROR" and e.get("msg") == "cannot push to GitHub" for e in events), "ERROR logged")
    check(not world.origin_files("pool/"), "still no offer reached origin")
    flag.unlink()
    for _ in range(12):  # Past the cooldowns (an hour) that the failed offers started.
        world.advance(600)
        world.bridge_pass(bridge)
        world.ff_beat()
        world.broker_pass(broker)
    check(world.origin_files("pool/"), "offers go out again once pushes work")
    release(bridge)
    release(broker)


def test_33_outage_and_stop_offering_return_unoffered_fits():
    """Review (git-ops, must-fix): GitHub trouble longer than 30 minutes sends never-offered fits back to FarmShare, and a
    cooldown keeps them out of the hide for an hour; stop-offering does the same at once and status counts what is held."""
    world = World()
    with use_root(world.fs):
        for i in range(3):
            make_fit(world.fs, "tls_year22", "gdn", 100_000, 15, "network", "cpuv7", 500 + i, seed=95 + i)
    broker = world.broker()
    bridge = world.bridge()
    world.warm_up(broker, bridge)
    check(hidden_ids(world), "hidden before the outage")
    hidden_origin = world.origin.with_name("origin.off.git")
    os.rename(world.origin, hidden_origin)
    try:
        for _ in range(4):
            world.advance(1000)
            world.broker_pass(broker)
    finally:
        os.rename(hidden_origin, world.origin)
    check(not hidden_ids(world), "never-offered fits went back")
    check(not [n for n in queue_names(world.fs) if "_remote_" in n], "no marker left")
    check(any(e.get("event") == "abandon" and e.get("reason") == "outage" for e in T.read_jsonl(world.fs / "coord" / "events.jsonl")),
          "abandoned for the outage")
    world.broker_pass(broker)
    check(not hidden_ids(world), "cooldown: not re-hidden at once")
    world.advance(3700)
    world.bridge_pass(bridge)
    world.ff_beat()
    world.broker_pass(broker)  # Past the cooldown: hides again while offering is on.
    check(hidden_ids(world), "hidden again after the cooldown")
    write_request_for(world, "stop-offering")
    world.broker_pass(broker)  # Never-offered fits go back at once.
    check(not hidden_ids(world) and not [n for n in queue_names(world.fs) if "_remote_" in n], "stop-offering returns them")
    buffer = io.StringIO()
    with use_root(world.fs), contextlib.redirect_stdout(buffer):
        B.status_report(world.broker_config())
    check("fits held by this broker" in buffer.getvalue() and ": 0" in buffer.getvalue(), "status counts what is held")
    release(bridge)
    release(broker)


def test_34_broker_revokes_a_fit_nobody_started():
    """SPEC 10.2-16: the broker's own not_started revoke (the bridge's start deadline is set far away so that it never gives
    the fit back itself)."""
    world, broker, bridge, identifier = claimed_offered(seed=85)
    release(bridge)
    bridge = world.bridge(start_deadline_hours=1000)
    for _ in range(26):
        world.advance(3600)
        world.bridge_pass(bridge)
        world.broker_pass(broker)
        if world.origin_files("revoked/"):
            break
    revoked = [json.loads(world.origin_blob(p)) for p in world.origin_files("revoked/")]
    check(revoked and revoked[0]["reason"] == "not_started", f"revoked as not started: {revoked}")
    release(bridge)
    release(broker)


def test_35_a_site_with_no_slots_is_offered_nothing():
    """The example config (slots 0) must not hold 1 fit of each kind: the buffer applies only to declared slots."""
    world = World()
    with use_root(world.fs):
        for i in range(2):
            make_fit(world.fs, "tls_year22", "gdn", 100_000, 15, "network", "cpuv7", 500 + i, seed=100 + i)
    broker = world.broker()
    bridge = world.bridge(gpu_slots=0, cpu_slots=0)
    world.warm_up(broker, bridge)
    check(not hidden_ids(world) and not world.origin_files("pool/"), "nothing hidden for a site with zero slots")
    release(bridge)
    release(broker)


def test_36_site_records_and_remote_markers_in_finish_first():
    """Review (should-fix): (a) registry lines with a site are not counted for the CPU-time estimate; (b) a network fit on
    another cluster keeps an unrelated GPU with-XGBoost entry held."""
    world = World()
    with use_root(world.fs):
        study = T.RUNS_ROOT / "studies" / "final_tls_year22"
        row_id = "c" * 24
        T.append_jsonl(study / "trials.jsonl", {"id": row_id, "tags": {"stage": "final", "arm": "network", "variant": "gdn",
                                                                       "budget": 100000, "context": 15}})
        for _ in range(19):
            T.append_jsonl(T.RUNS_ROOT / "registry.jsonl", {"id": row_id, "status": "ok", "seconds": 3600, "device": "cpu"})
        for _ in range(5):
            T.append_jsonl(T.RUNS_ROOT / "registry.jsonl", {"id": row_id, "status": "ok", "seconds": 3600, "device": "cpu",
                                                             "site": "sherlock"})
        F._MEASURED.update(at=0.0, hours={})
        check(("tls_year22", "gdn", 100000, 15) not in F.measured_hours(), "site records do not make an estimate")
        T.append_jsonl(T.RUNS_ROOT / "registry.jsonl", {"id": row_id, "status": "ok", "seconds": 3600, "device": "cpu"})
        F._MEASURED.update(at=0.0, hours={})
        check(("tls_year22", "gdn", 100000, 15) in F.measured_hours(), "twenty FarmShare records make one")
        F._MEASURED.update(at=0.0, hours={})
    with use_root(world.fs):
        exported = make_fit(world.fs, "tls_year22", "gdn", 100_000, 15, "network", "cpuv7", 500, seed=90)
        unrelated = make_fit(world.fs, "tls_year22", "gdn", 100_000, 15, "with_xgboost", "gpuv7", 999, seed=91)
    for name in entry_of(world.fs, exported):
        (world.fs / "queue" / name).unlink()
    (world.fs / "queue" / f"0500_remote_{exported}.json").write_text(json.dumps({"id": exported, "device": "remote"}))
    hold = world.fs / F.XGBOOST_HOLD
    hold.mkdir(exist_ok=True)
    for name in entry_of(world.fs, unrelated):
        os.rename(world.fs / "queue" / name, hold / name)
    for _ in range(4):
        with use_root(world.fs):
            F.sweep()
    check(any(n.endswith(f"_{unrelated}.json") for n in os.listdir(hold)), "the unrelated GPU with-XGBoost fit stays held")


def test_37_archived_fits_are_never_offered():
    """SPEC 10.2-17: a fit the re-grid archived is not offered; another fit is."""
    world = World()
    with use_root(world.fs):
        archived = make_fit(world.fs, "tls_year22", "gdn", 100_000, 15, "network", "cpuv7", 500, seed=110)
        live = make_fit(world.fs, "tls_year22", "gdn", 100_000, 15, "network", "cpuv7", 501, seed=111)
    study = world.fs / "studies" / "final_tls_year22"
    study.mkdir(parents=True, exist_ok=True)
    (study / "trials.jsonl").write_text("")
    T.append_jsonl(study / f"trials.{F.OFFGRID_TAG}.jsonl", {"id": archived})
    F._ARCHIVED.update(at=0.0, ids=set())
    broker = world.broker()
    bridge = world.bridge()
    world.warm_up(broker, bridge)
    check(archived not in hidden_ids(world), "the archived fit is not hidden")
    check(live in hidden_ids(world), "the live fit is hidden")
    F._ARCHIVED.update(at=0.0, ids=set())
    release(bridge)
    release(broker)


def test_38_confirm_checks_each_abandon_the_hide():
    """Review (should-fix): during the 120 s window a running worker, growing log.txt, or a replaced claim each makes the
    hide fail (confirm_failed or claim_lost): nothing is offered and the fit is back on FarmShare."""
    for kind in ("worker", "log", "claim"):
        world = World()
        with use_root(world.fs):
            identifier = make_fit(world.fs, "tls_year22", "gdn", 100_000, 15, "network", "cpuv7", 500, seed=120)
        broker = world.broker()
        bridge = world.bridge()
        world.bridge_pass(bridge)
        world.advance(1900)
        world.ff_beat()
        world.broker_pass(broker)
        world.bridge_pass(bridge)
        world.advance(10)
        world.ff_beat()
        world.broker_pass(broker)  # Hidden now; the 120 s confirmation window is open.
        check(broker.journals[identifier]["state"] == "hidden", f"{kind}: hidden, not yet confirmed")
        with use_root(world.fs):
            if kind == "worker":
                write_worker_status(world.fs, identifier)
            elif kind == "log":
                path = T.trial_dir(identifier) / "log.txt"
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text("start on somewhere\n")
            else:
                (world.fs / "claims" / identifier).write_text("coord-broker someone-else\n")
        world.advance(121)
        world.broker_pass(broker)
        world.broker_pass(broker)
        check(not world.origin_files("pool/"), f"{kind}: nothing offered")
        check(identifier not in broker.journals, f"{kind}: no journal")
        check(entry_of(world.fs, identifier) and "_remote_" not in entry_of(world.fs, identifier)[0], f"{kind}: entry back")
        release(bridge)
        release(broker)

TESTS = [test_1_spec_id_fixture, test_1b_unit_checks, test_2_normal_flow_end_to_end, test_3_two_bridges_race,
         test_4a_claim_wins_the_race, test_4b_withdraw_then_farmshare_runs_it, test_5a_late_result_after_revoke,
         test_5b_local_worker_holds_claim, test_6_broker_restart_cases, test_7_silence_and_orphans, test_7_fetch_outage_does_not_revoke,
         test_8_push_rejected_retry, test_9_several_entries_one_fit, test_10_finish_first_ignores_remote,
         test_11_active_ids_across_states, test_12_tampered_results_rejected, test_13_oom_and_failed_are_give_backs,
         test_14_privacy_block, test_15_bridge_restart_adopts_claims, test_16_not_started_gives_back_and_restores,
         test_17_limits, test_18_ambiguous_offer_that_landed_is_not_abandoned,
         test_18b_ambiguous_offer_that_did_not_land_goes_back_to_farmshare, test_19_restored_gpu_xgboost_fit_is_released_from_the_hold,
         test_20_rejected_result_still_closes_the_fit, test_21_revoked_offer_leaves_no_remote_entry,
         test_22_tombstone_refuses_a_running_remote_attempt, test_23_done_removes_the_queued_remote_entry,
         test_24_done_while_the_remote_attempt_runs_closes_after_it_stops, test_25_claim_heartbeat_keeps_a_long_remote_run_alive,
         test_26_late_import_survives_a_broker_restart, test_27_worker_claim_defers_the_late_result,
         test_28_failed_hide_leaves_no_orphan_claim, test_28b_failed_hide_after_the_save_is_unwound,
         test_29_error_text_with_a_path_does_not_block_the_bridge, test_30_blocked_pool_file_returns_the_fit_to_farmshare,
         test_31_malformed_coord_files_do_not_stop_the_passes, test_32_push_failures_are_logged_and_offers_are_undone,
         test_33_outage_and_stop_offering_return_unoffered_fits, test_34_broker_revokes_a_fit_nobody_started,
         test_35_a_site_with_no_slots_is_offered_nothing, test_36_site_records_and_remote_markers_in_finish_first,
         test_37_archived_fits_are_never_offered, test_38_confirm_checks_each_abandon_the_hide,
         test_39_network_only_site_is_never_offered_a_with_xgboost_fit, test_40_site_that_lists_with_xgboost_is_offered_those_fits,
         test_41_arms_are_checked_and_applied_per_site, test_bridge_lock_second_copy_exits, test_bench_subprocess]


def main():
    failures = []
    for test in TESTS:
        first_world = len(ALL_WORLDS)
        try:
            test()
            for world in ALL_WORLDS[first_world:]:  # Review: no private literal in any blob ever pushed, deleted or not.
                assert_history_clean(world)
            print(f"pass {test.__name__}", flush=True)
        except Exception as error:  # Reported with the test name; the run continues.
            failures.append(test.__name__)
            print(f"FAIL {test.__name__}: {type(error).__name__}: {error}", flush=True)
            traceback.print_exc()
    if not KEEP:
        shutil.rmtree(TMP, ignore_errors=True)
    if failures:
        print(f"FAILED {len(failures)} of {len(TESTS)}: {', '.join(failures)}")
        return 1
    print(f"ok: {CHECKS[0]} coord checks")
    return 0


if __name__ == "__main__":
    sys.exit(main())
