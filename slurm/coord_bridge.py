"""Remote bridge of the cross-cluster fit pulling (spec section 7). It runs on the other cluster (Sherlock). It claims single
fits that the FarmShare broker offers on the `coord` branch, queues them in its own run folder through T.enqueue, lets the
ordinary tetcn.py workers run them, and pushes the scrubbed results and give-backs back. It never runs a driver,
finish_first or a keeper that queues work, and it deletes nothing on GitHub.

Run (from the repository root on the remote site; see slurm/coord_bridge.sbatch):
  $PY slurm/coord_bridge.py [--config PATH] init | run [--once] [--max-hours 46] | status
Default config: $TETCN_RUNS/coord_bridge/config.json. Stop claiming: touch $TETCN_RUNS/coord_bridge/stop."""
import argparse
import collections
import fcntl
import json
import os
import subprocess
import sys
import time
import uuid
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
import tetcn as T  # noqa: E402
import coord_common as C  # noqa: E402

PHASES_ACTIVE = ("need_enqueue", "queued", "running")
CLAIM_STATE = {"need_enqueue": "claimed", "queued": "queued", "running": "running", "result_ready": "finished",
               "pushed": "finished", "giveback_ready": "released", "released": "released", "closing": "finished"}
TOMBSTONE = "coord-tombstone"


class AlreadyRunning(Exception):
    pass


def default_config_path():
    return T.RUNS_ROOT / "coord_bridge" / "config.json"


def load_config(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def bridge_path_allowed_for(site):
    """Invariant I5 for the bridge: sites/<own site>.json, claims/, results/ and giveback/. Never a deletion."""
    def allowed(path, status):
        if status not in ("A", "M"):
            return False
        return path == f"sites/{site}.json" or path.startswith(("claims/", "results/", "giveback/"))
    return allowed


class Bridge:
    def __init__(self, config, clock=time.time, hooks=None, check_data=None, environ=True):
        self.cfg = config
        self.site = config["site"]
        self.clock = clock
        self.hooks = hooks or {}
        self.root = Path(config["runs_root"]).resolve()
        C.check_roots(config["runs_root"], config["data_root"], environ)
        self.B = T.RUNS_ROOT / "coord_bridge"
        (self.B / "state").mkdir(parents=True, exist_ok=True)
        self.lock_handle = open(self.B / "bridge.lock", "a+")
        try:
            fcntl.flock(self.lock_handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            C.Log("bridge", self.B / "events.jsonl", clock)("lock_busy", path=str(self.B / "bridge.lock"))
            raise AlreadyRunning(str(self.B / "bridge.lock"))
        instance_path = self.B / "instance"
        if not instance_path.exists():
            instance_path.write_text(uuid.uuid4().hex + "\n")
        self.instance = instance_path.read_text().strip()
        self.log = C.Log("bridge", self.B / "events.jsonl", clock)
        policy = C.Policy(bridge_path_allowed_for(self.site), config.get("git_user_name", "AZhanQu"),
                          config.get("git_user_email", C.NOREPLY_DEFAULT), C.private_literals(config), C.compile_patterns(config))
        self.fetch_ok = True
        self.git = C.open_git(config, config["clone_dir"], policy, hooks=self.hooks, on_fetch=self._on_fetch)
        self.started = clock()
        self.states = {}
        self.queued_since = {}
        self.last_heartbeat_push = None
        self.failures = {"fetch": 0, "push": 0}  # Consecutive passes with a failed fetch, or a push that failed (review fix).
        self.check_data_ok = self._check_data(check_data)
        self.slots = {"gpu": int(config.get("gpu_slots", 0)), "cpu": int(config.get("cpu_slots", 0))}
        self.load_states()

    # ------------------------------------------------------------------ helpers

    def _hook(self, name, *args):
        hook = self.hooks.get(name)
        if hook:
            hook(*args)

    def _on_fetch(self, ok):
        self.fetch_ok = ok

    def _check_data(self, check_data):
        """At every start: tests/check_data.py (exit 0 = the derived data equals the reference). Tests pass a value."""
        if check_data is not None:
            return bool(check_data() if callable(check_data) else check_data)
        try:
            result = subprocess.run([sys.executable, str(T.CODE_PATH.parent / "tests" / "check_data.py")], capture_output=True,
                                    timeout=7200)
            return result.returncode == 0
        except (OSError, subprocess.SubprocessError):
            return False

    def load_states(self):
        self.states = {}
        for path in sorted((self.B / "state").glob("*.json")):
            state = T.read_json(path)
            if state.get("schema", C.SCHEMA) == C.SCHEMA:
                self.states[state["id"]] = state

    def save_state(self, state):
        T.write_json(self.B / "state" / f"{state['id']}.json", state)

    def set_phase(self, state, phase, **fields):
        state["phase"] = phase
        state.update(fields)
        self.save_state(state)

    def read_slots(self):
        command = self.cfg.get("slots_command", "")
        if not command:
            return {"gpu": int(self.cfg.get("gpu_slots", 0)), "cpu": int(self.cfg.get("cpu_slots", 0))}
        try:
            output = subprocess.run(["bash", "-c", command], capture_output=True, text=True, timeout=60).stdout.split()
            gpu, cpu = int(output[0]), int(output[1])
            return {"gpu": gpu, "cpu": cpu}
        except (OSError, ValueError, IndexError, subprocess.SubprocessError):
            self.log("slots_failed")
            return {"gpu": 0, "cpu": 0}

    def count_starts(self, identifier):
        path = T.trial_dir(identifier) / "log.txt"
        if not path.exists():
            return 0
        return sum(1 for line in path.read_text(errors="replace").splitlines() if " start on " in line)

    def running(self, identifier):
        """Within-cluster convention (section 7.5): a fresh remote claim or a worker that reports this trial."""
        claim = T.RUNS_ROOT / "claims" / identifier
        try:
            content = claim.read_text(errors="replace")
            if not content.startswith(TOMBSTONE) and time.time() - claim.stat().st_mtime < T.STALE_CLAIM_SECONDS:
                return True
        except FileNotFoundError:
            pass
        folder = T.RUNS_ROOT / "workers"
        if folder.exists():
            for entry in os.scandir(folder):
                try:
                    status = T.read_json(Path(entry.path))
                except (OSError, ValueError):
                    continue
                if status.get("state") == "running" and status.get("trial") == identifier:
                    return True
        return False

    def has_entry(self, identifier):
        queue = T.RUNS_ROOT / "queue"
        return queue.exists() and any(name.endswith(f"_{identifier}.json") for name in os.listdir(queue))

    def tombstone(self, identifier):
        """Take the fit out of the remote queue for good (section 7.5). Returns "tombstoned" or "running"."""
        claim = T.RUNS_ROOT / "claims" / identifier
        claim.parent.mkdir(parents=True, exist_ok=True)
        try:
            os.close(os.open(claim, os.O_CREAT | os.O_EXCL | os.O_WRONLY))
            got = True
        except FileExistsError:
            try:
                if claim.read_text(errors="replace").startswith(TOMBSTONE):
                    return "tombstoned"
            except FileNotFoundError:
                pass
            got = T._claim(identifier) is not None  # The same take-over rule as the remote workers: only a stale claim.
        if not got:
            return "running"
        claim.write_text(f"{TOMBSTONE} {self.instance}\n")
        future = time.time() + 10 * 365 * 86400
        os.utime(claim, (future, future))
        queue = T.RUNS_ROOT / "queue"
        if queue.exists():
            for name in os.listdir(queue):
                if name.endswith(f"_{identifier}.json"):
                    (queue / name).unlink(missing_ok=True)
        (T.trial_dir(identifier) / "queued").unlink(missing_ok=True)
        return "tombstoned"

    # ------------------------------------------------------------------ enqueue (section 7.4)

    def enqueue(self, state):
        identifier, pool = state["id"], state["pool"]
        now = self.clock()
        spec = dict(pool["spec"])
        spec["resources"] = {**spec.get("resources", {}), "device": pool["class"]}
        if C.spec_id(spec) != identifier:
            self.tombstone(identifier)
            self.set_phase(state, "giveback_ready", reason="enqueue_failed", status="enqueue_failed", error="")
            return
        directory = T.trial_dir(identifier)
        if (directory / "queued").exists() and not self.has_entry(identifier):
            (directory / "queued").unlink()  # A stale marker from an older run.
        try:
            returned = T.enqueue(C.clean_spec(spec), priority=pool["priority"])
        except Exception as error:  # Never let one fit stop the pass.
            self.log("enqueue_error", id=identifier, error=type(error).__name__)
            returned = None
        if returned != identifier:
            self.tombstone(identifier)
            self.set_phase(state, "giveback_ready", reason="enqueue_failed", status="enqueue_failed", error="")
            return
        if (directory / "result.json").exists():
            self.detect_result(state)
        else:
            self.set_phase(state, "queued")
            self.queued_since.setdefault(identifier, now)

    def detect_result(self, state):
        """Phase from a result.json that exists locally (section 7.3, step 1b)."""
        identifier = state["id"]
        try:
            record = T.read_json(T.trial_dir(identifier) / "result.json")
        except (OSError, ValueError):
            return
        status = record.get("status")
        if status in ("ok", "no_valid_epoch"):
            if state["phase"] not in ("pushed", "released", "giveback_ready", "closed"):
                self.set_phase(state, "result_ready")
        else:  # oom, failed: a give-back, never a result (section 7.3). The error is scrubbed, the traceback never sent.
            self.tombstone(identifier)
            self.set_phase(state, "giveback_ready", reason=status, status=status, error=self.safe_error(record.get("error")))

    def safe_error(self, text):
        """The give-back error text as it is pushed: scrubbed, and blank when a path or an address is left in it (review fix:
        a path outside the scrubbed roots, such as /oak/, would block every push of this bridge)."""
        cleaned = C.scrub_text(str(text or ""), self.site)[:500]
        if C.PATH_LEAK_RE.search(cleaned) or C.EMAIL_RE.search(cleaned):
            return ""
        return cleaned

    def note_git_status(self, status):
        if status == "fetch_failed":
            self.failures["fetch"] += 1
        elif status in ("ok", "nothing", "privacy_blocked"):
            self.failures["fetch"] = 0
        if status in ("unknown", "rejected_5x"):
            self.failures["push"] += 1
        elif status == "ok":
            self.failures["push"] = 0
        if self.failures["fetch"] >= 3:
            self.log("ERROR", msg="cannot reach GitHub", failures=self.failures["fetch"])
        if self.failures["push"] >= 3:
            self.log("ERROR", msg="cannot push to GitHub", failures=self.failures["push"])

    # ------------------------------------------------------------------ local scan (step 1)

    def local_scan(self):
        now = self.clock()
        for identifier, state in list(self.states.items()):
            if state["phase"] == "need_enqueue" and state.get("pool"):
                self.enqueue(state)
                continue
            if state["phase"] not in ("queued", "running"):  # Pushed, given back, released and closed fits need nothing here.
                continue
            if (T.trial_dir(identifier) / "result.json").exists():
                self.detect_result(state)
                continue
            if self.running(identifier):
                self.set_phase(state, "running", starts=self.count_starts(identifier))
                continue
            self.set_phase(state, "queued", starts=self.count_starts(identifier))
            self.queued_since.setdefault(identifier, now)
            if now - self.queued_since.get(identifier, now) >= self.cfg.get("start_deadline_hours", 6) * 3600:
                if self.tombstone(identifier) == "tombstoned":
                    self.set_phase(state, "giveback_ready", reason="not_started", status="not_started", error="")
                continue
            if state.get("starts", 0) >= self.cfg.get("max_starts", 3):
                if self.tombstone(identifier) == "tombstoned":
                    self.set_phase(state, "giveback_ready", reason="restarts", status="restarts", error="")

    # ------------------------------------------------------------------ decide (section 7.6)

    def decide(self, tree):
        now = self.clock()
        changes, after_fns, counts = [], [], collections.Counter()
        own = {}
        for identifier in tree.ids("claims/"):
            claim = tree.read_json_safe(f"claims/{identifier}.json")  # Malformed: not ours, the pass goes on.
            if claim.get("bridge_instance") == self.instance:
                own[identifier] = claim
        broker_config = tree.read_json_safe("broker/config.json")
        allowed_builds = broker_config.get("allowed_builds", [])
        fixture_ok = broker_config.get("data_fixture_sha256") == C.fixture_sha()
        accepting = (not (self.B / "stop").exists() and self.check_data_ok and T.CODE_SHA256 in allowed_builds and fixture_ok)

        # Results: the scrubbed record, log and history of every finished fit, once.
        for identifier, state in sorted(self.states.items()):
            if state["phase"] != "result_ready":
                continue
            if tree.has(f"done/{identifier[:2]}/{identifier}.json") or tree.names(f"results/{identifier}/"):
                continue
            result_path = T.trial_dir(identifier) / "result.json"
            data = result_path.read_bytes()
            digest = C.sha256_bytes(data)
            if state.get("pushed_sha256") and state["pushed_sha256"] != digest:
                self.log.once_only(("changed", identifier), "alarm", kind="result_changed_after_push", id=identifier)
                continue
            record = json.loads(data.decode("utf-8"))
            scrubbed = C.scrub_result(record, self.site)
            changes.append(("write", f"results/{identifier}/result.json", C.result_bytes(scrubbed)))
            log_path = T.trial_dir(identifier) / "log.txt"
            if log_path.exists():
                changes.append(("write", f"results/{identifier}/log.txt",
                                C.scrub_text(log_path.read_text(errors="replace"), self.site).encode("utf-8")))
            history_path = T.trial_dir(identifier) / "history.csv"
            if history_path.exists():
                changes.append(("write", f"results/{identifier}/history.csv", history_path.read_bytes()[-4 * 1024 * 1024:]))
            counts["results"] += 1
            after_fns.append(lambda s=state, d=digest: self.set_phase(s, "pushed", pushed_sha256=d))

        # Give-backs.
        for identifier, state in sorted(self.states.items()):
            if state["phase"] != "giveback_ready":
                continue
            if tree.has(f"giveback/{identifier}.json") or tree.has(f"done/{identifier[:2]}/{identifier}.json"):
                continue
            body = {"schema": C.SCHEMA, "id": identifier, "site": self.site, "bridge_instance": self.instance,
                    "reason": state.get("reason"), "status": state.get("status") or state.get("reason"),
                    "error": self.safe_error(state.get("error"))}
            changes.append(("write", f"giveback/{identifier}.json", C.coord_bytes(body)))
            counts["giveback"] += 1
            after_fns.append(lambda s=state: self.set_phase(s, "released"))

        # Heartbeat: the site file and every own claim that is not done.
        heartbeat_due = self.last_heartbeat_push is None or \
            now - self.last_heartbeat_push >= self.cfg.get("heartbeat_minutes", 30) * 60
        if heartbeat_due:
            previous = tree.read_json_safe(f"sites/{self.site}.json")
            beat = (previous.get("beat") if isinstance(previous.get("beat"), int) else 0) + 1
            active = collections.Counter(s["kind"] for s in self.states.values() if s["phase"] in PHASES_ACTIVE)
            site_doc = {"schema": C.SCHEMA, "site": self.site, "bridge_instance": self.instance, "beat": beat,
                        "accepting": accepting, "code_sha256": T.CODE_SHA256, "data_fixture_sha256": C.fixture_sha(),
                        "check_data_ok": self.check_data_ok, "datasets": self.cfg.get("datasets", []),
                        "kinds": self.cfg.get("kinds", []), "classes": self.class_lists(), "max_gpu_gb": self.cfg.get("max_gpu_gb"),
                        "gpu_job_hours": self.cfg.get("gpu_job_hours"), "cpu_job_hours": self.cfg.get("cpu_job_hours"),
                        "max_budget": self.cfg.get("max_budget"), "gpu_slots": self.slots["gpu"], "cpu_slots": self.slots["cpu"],
                        "active": {"gpu": active["gpu"], "cpu": active["cpu"]}}
            changes.append(("write", f"sites/{self.site}.json", C.coord_bytes(site_doc)))
            for identifier, claim in sorted(own.items()):
                state = self.states.get(identifier)
                if state is None or tree.has(f"done/{identifier[:2]}/{identifier}.json"):
                    continue
                claim = dict(claim, beat=int(claim.get("beat", 0)) + 1, state=CLAIM_STATE.get(state["phase"], "claimed"),
                             starts=state.get("starts", 0))
                changes.append(("write", f"claims/{identifier}.json", C.coord_bytes(claim)))
            after_fns.append(lambda: setattr(self, "last_heartbeat_push", now))
            counts["heartbeat"] += 1

        # New claims, only while accepting.
        if accepting:
            active = collections.Counter(s["kind"] for s in self.states.values() if s["phase"] in PHASES_ACTIVE)
            claimed_now = collections.Counter()
            for identifier in sorted(tree.ids("pool/"), key=lambda i: self._pool_order(tree, i)):
                pool = tree.read_json_safe(f"pool/{identifier}.json")
                try:
                    claimable = self._claimable(tree, identifier, pool, active, claimed_now)
                except (TypeError, ValueError, KeyError, AttributeError):
                    claimable = False  # A malformed pool file is not claimed (review fix); the pass goes on.
                if not claimable:
                    continue
                kind = pool["kind"]
                claim = {"schema": C.SCHEMA, "id": identifier, "site": self.site, "bridge_instance": self.instance,
                         "beat": 0, "state": "claimed", "starts": 0}
                changes.append(("write", f"claims/{identifier}.json", C.coord_bytes(claim)))
                claimed_now[kind] += 1
                counts["claim"] += 1
                after_fns.append(lambda i=identifier, p=pool: self._after_claim(i, p))

        if not changes:
            return [], "", None
        message = (f"{self.site}: claim {counts['claim']}, results {counts['results']}, giveback {counts['giveback']}"
                   + (", heartbeat" if counts["heartbeat"] else ""))

        def after(_tree):
            for function in after_fns:
                function()

        return changes, message, after

    def _pool_order(self, tree, identifier):
        pool = tree.read_json_safe(f"pool/{identifier}.json")
        try:
            return (int(pool.get("priority", 10 ** 6)), identifier)
        except (TypeError, ValueError):
            return (10 ** 6, identifier)

    def _claimable(self, tree, identifier, pool, active, claimed_now):
        """Section 7.6, new claims: every condition, then the slot count of this kind."""
        if not isinstance(pool, dict) or pool.get("schema") != C.SCHEMA or pool.get("site") != self.site:
            return False
        kind = pool.get("kind")
        if kind not in self.cfg.get("kinds", []) or pool.get("class") not in C.worker_classes(kind):
            return False
        if pool.get("dataset") not in self.cfg.get("datasets", []):
            return False
        if pool.get("budget") is None or pool["budget"] > self.cfg.get("max_budget", 0):
            return False
        if kind == "gpu" and float(pool.get("gpu_need_gb", 0)) + self.cfg.get("gpu_margin_gb", 4.0) > self.cfg.get("max_gpu_gb", 0):
            return False
        if identifier in self.states or tree.has(f"claims/{identifier}.json") or tree.has(f"done/{identifier[:2]}/{identifier}.json") \
                or tree.has(f"revoked/{identifier[:2]}/{identifier}.json"):
            return False
        return active[kind] + claimed_now[kind] < self.slots[kind]

    def class_lists(self):
        return {"gpu": C.worker_classes("gpu"), "cpu": C.worker_classes("cpu")}

    def _after_claim(self, identifier, pool):
        state = {"id": identifier, "class": pool["class"], "kind": pool["kind"], "priority": pool["priority"],
                 "phase": "need_enqueue", "starts": 0, "reason": None, "pushed_sha256": None, "pool": pool}
        self.states[identifier] = state
        self.save_state(state)
        self.log("claim", id=identifier, site=self.site, kind=pool["kind"], **{"class": pool["class"]}, prio=pool["priority"])
        self.enqueue(state)

    # ------------------------------------------------------------------ follow-ups on the fetched tree (7.7)

    def follow_ups(self, tree):
        # Adopt claims of this instance that have no state (restart, or an ambiguous push).
        for identifier in sorted(tree.ids("claims/")):
            if identifier in self.states:
                continue
            claim = tree.read_json_safe(f"claims/{identifier}.json")
            pool = tree.read_json_safe(f"pool/{identifier}.json")
            if claim.get("bridge_instance") != self.instance or not all(k in pool for k in ("class", "kind", "priority")):
                continue
            state = {"id": identifier, "class": pool["class"], "kind": pool["kind"], "priority": pool["priority"],
                     "phase": "need_enqueue", "starts": 0, "reason": None, "pushed_sha256": None, "pool": pool}
            self.states[identifier] = state
            self.save_state(state)
            self.log("adopt", id=identifier)
            if not self.has_entry(identifier) and not (T.trial_dir(identifier) / "result.json").exists():
                self.enqueue(state)
            else:
                self.detect_result(state)
        for identifier, state in list(self.states.items()):
            if state["phase"] == "closed":
                continue
            if tree.has(f"done/{identifier[:2]}/{identifier}.json"):
                # Review fix: a remote attempt still running (or an entry still queued) is tombstoned first; the fit closes
                # only when that succeeds. Later passes keep trying while the phase is "closing".
                if self.running(identifier) or self.has_entry(identifier):
                    if self.tombstone(identifier) == "running":
                        if state["phase"] != "closing":
                            self.set_phase(state, "closing")
                            self.log("closing", id=identifier)
                        continue
                self.set_phase(state, "closed")
                self.log("closed", id=identifier)
                continue
            if tree.has(f"revoked/{identifier[:2]}/{identifier}.json") and state["phase"] in ("need_enqueue", "queued"):
                outcome = self.tombstone(identifier)
                if outcome == "tombstoned":
                    self.set_phase(state, "released")
                    self.log("released", id=identifier, reason="revoked")
                else:
                    self.set_phase(state, "running")

    # ------------------------------------------------------------------ the pass (7.3)

    def pass_once(self):
        assert str(T.RUNS_ROOT) == str(self.root), "tetcn resolved other roots"
        self.slots = self.read_slots()
        self.local_scan()
        tree = None
        status = None
        for _ in range(3):  # A privacy block turns that result into a give-back, and the pass decides again.
            status, payload = self.git.transact(self.decide, "bridge")
            if status == "privacy_blocked":
                self.handle_privacy(payload)
                continue
            tree = payload if status in ("ok", "nothing", "unknown") else None
            break
        self.note_git_status(status)
        if status in ("unknown", "rejected_5x"):
            self.log(status)
        if status == "ok":
            tree = self.git.sync() or tree
        if tree is not None:
            self.follow_ups(tree)
        self.status_line(tree)

    def handle_privacy(self, path):
        """A blocked blob. A give-back loses its error text and is decided again (review fix); a result becomes a give-back."""
        parts = path.split("/")
        self.log("privacy_blocked", path=path)
        if len(parts) == 2 and parts[0] == "giveback" and parts[1].endswith(".json"):
            state = self.states.get(parts[1][:-5])
            if state is not None:
                self.set_phase(state, state["phase"], error="")
            return
        identifier = parts[1] if len(parts) > 1 and parts[0] == "results" else None
        state = self.states.get(identifier)
        if state is not None:
            self.set_phase(state, "giveback_ready", reason="privacy_blocked", status="privacy_blocked", error="")
            self.tombstone(identifier)

    def status_line(self, tree):
        counts = collections.Counter(s["phase"] for s in self.states.values())
        self.log("status", phases=dict(sorted(counts.items())), slots=self.slots, fetch_ok=self.fetch_ok,
                 commit=(tree.commit[:12] if tree is not None else None), check_data_ok=self.check_data_ok)

    def run(self, once=False, max_hours=46):
        deadline = self.clock() + max_hours * 3600
        while True:
            try:
                self.pass_once()
            except C.FatalSetupError:
                raise
            except Exception as error:  # Logged; the next pass starts from a fresh fetch.
                self.log("pass_error", error=f"{type(error).__name__}: {error}")
            if once or self.clock() >= deadline:
                return
            time.sleep(self.cfg.get("pass_seconds", 300))


def status_report(root):
    """Per-phase counts of this bridge's states. No network."""
    folder = root / "coord_bridge" / "state"
    counts = collections.Counter()
    for path in sorted(folder.glob("*.json")):
        state = T.read_json(path)
        counts[state["phase"]] += 1
    print("phases:", dict(sorted(counts.items())))
    print("stop file:", (root / "coord_bridge" / "stop").exists())


def main(argv=None):
    parser = argparse.ArgumentParser(description="Remote bridge of the cross-cluster fit pulling")
    parser.add_argument("--config", default=str(default_config_path()))
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("init")
    run = sub.add_parser("run")
    run.add_argument("--once", action="store_true")
    run.add_argument("--max-hours", type=float, default=46)
    sub.add_parser("status")
    args = parser.parse_args(argv)
    config = load_config(args.config)
    try:
        C.check_roots(config["runs_root"], config["data_root"])
    except C.FatalSetupError as error:
        print(f"FATAL {error}", flush=True)
        return 2
    if args.command == "status":
        status_report(T.RUNS_ROOT)
        return 0
    if args.command == "init":
        policy = C.Policy(bridge_path_allowed_for(config["site"]), config.get("git_user_name", "AZhanQu"),
                          config.get("git_user_email", C.NOREPLY_DEFAULT), C.private_literals(config), C.compile_patterns(config))
        try:
            C.open_git(config, config["clone_dir"], policy).init_clone()
        except C.FatalSetupError as error:
            print(f"FATAL {error}", flush=True)
            return 2
        print("init ok")
        return 0
    try:
        bridge = Bridge(config)
    except AlreadyRunning:
        print("another bridge holds the lock; exiting", flush=True)
        return 0
    except C.FatalSetupError as error:
        print(f"FATAL {error}", flush=True)
        return 2
    bridge.run(once=args.once, max_hours=args.max_hours)
    return 0


if __name__ == "__main__":
    sys.exit(main())
