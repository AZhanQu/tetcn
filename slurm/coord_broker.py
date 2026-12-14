"""FarmShare broker of the cross-cluster fit pulling (spec section 6). FarmShare stays the only planner: this process takes
single fits out of the local queue, offers them on the `coord` branch of GitHub, and imports their results. A bridge on
the other cluster (slurm/coord_bridge.py) claims them. Everything that GitHub decides is a compare-and-swap through
coord_common.CoordGit.transact; local changes that depend on a coord file happen only after that file is on origin.

Run from the repository root (see SPEC section 6.10):
  .venv/bin/python slurm/coord_broker.py [--config PATH] init | run [--once] | status | stop-offering |
      resume-offering | revoke ID [--force] | recall [--force]
Default config: $TETCN_HOME/logs/drivers/coord_broker.json. TETCN_RUNS and TETCN_DATA must be set and equal the config."""
import argparse
import collections
import contextlib
import fcntl
import json
import os
import sys
import time
import uuid
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
import tetcn as T  # noqa: E402
import coord_common as C  # noqa: E402
import finish_first as FF  # noqa: E402  (the sweep's view of the fits: setting_of, archived_ids)
from filelock import FileLock, Timeout  # noqa: E402

# Folders whose entries can come back into queue/ (section 6.2). Other side folders are never touched.
RETURNING_FOLDERS = ["queue", "queue_paused_xgboost_20261125", "queue_paused_ctx30_20261124", "queue_paused_10m_20261203"]
LOCAL_STATES = ("hidden", "confirmed", "offered", "claimed", "revoke_wanted")
ACTIVE_STATES = ("hiding", "hidden", "confirmed", "offered", "claimed")


class AlreadyRunning(Exception):
    pass


def default_config_path():
    return Path(os.environ.get("TETCN_HOME", T.CODE_PATH.parent)) / "logs" / "drivers" / "coord_broker.json"


def load_config(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


DEFAULT_ARMS = ["network"]  # Dec 13 (user): Sherlock is offered network fits only; a site lists "with_xgboost" to be offered those too.


KNOWN_ARMS = ("network", "with_xgboost")  # The spec tag "arm" values (parts/p10_studies.py).


def check_arms(config):
    """Dec 13: each site's "arms" must be a list of known arms, so a misspelt name cannot silently drop or keep a kind of fit.
    Refused at startup (FATAL, exit 2); an empty list offers that site nothing."""
    for site, scfg in config.get("sites", {}).items():
        arms = scfg.get("arms", DEFAULT_ARMS)
        if not isinstance(arms, list) or not set(arms) <= set(KNOWN_ARMS):
            raise C.FatalSetupError(f"sites.{site}.arms must be a list of {list(KNOWN_ARMS)}, not {arms!r}")


def arm_offered(scfg, spec):
    """True when the fit's arm (spec tags) is in the site's "arms" list (default ["network"]). A spec without an arm is never offered."""
    return (spec.get("tags") or {}).get("arm") in scfg.get("arms", DEFAULT_ARMS)


def broker_path_allowed(path, status):
    """Invariant I5: the broker changes broker/, pool/, revoked/ and done/, and deletes only in pool/, claims/, results/ and
    giveback/. Nothing under mail/."""
    if path.startswith("mail/"):
        return False
    if status in ("A", "M"):
        return path.startswith(("broker/", "pool/", "revoked/", "done/"))
    return path.startswith(("pool/", "claims/", "results/", "giveback/"))


class Broker:
    def __init__(self, config, clock=time.time, hooks=None, check_lock=True, environ=True):
        self.cfg = config
        self.clock = clock
        self.hooks = hooks or {}
        self.root = Path(config["runs_root"]).resolve()
        C.check_roots(config["runs_root"], config["data_root"], environ)
        self.coord = T.RUNS_ROOT / "coord"
        self.coord.mkdir(parents=True, exist_ok=True)
        (self.coord / "journal").mkdir(exist_ok=True)
        (self.coord / "closed").mkdir(exist_ok=True)
        (self.coord / "requests").mkdir(exist_ok=True)
        self.lock_handle = None
        if check_lock:
            self.lock_handle = open(self.coord / "broker.lock", "a+")
            try:
                fcntl.flock(self.lock_handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                C.Log("broker", self.coord / "events.jsonl", clock)("lock_busy", path=str(self.coord / "broker.lock"))
                raise AlreadyRunning(str(self.coord / "broker.lock"))
            self.lock_handle.seek(0)
            self.lock_handle.truncate()
            self.lock_handle.write(f"{os.getpid()} {self.instance_id()}\n")
            self.lock_handle.flush()
        self.log = C.Log("broker", self.coord / "events.jsonl", clock)
        policy = C.Policy(broker_path_allowed, config.get("git_user_name", "AZhanQu"),
                          config.get("git_user_email", C.NOREPLY_DEFAULT), C.private_literals(config), C.compile_patterns(config))
        self.git = C.open_git(config, config["clone_dir"], policy, hooks=self.hooks, on_fetch=self._on_fetch)
        now = clock()
        self.started_at = now
        self.fetch_ok, self.fetch_ok_since = True, now
        self.seen = {}  # key -> {"sha", "last_change", "changes"}
        self.claim_state_since = {}
        self.offered_at, self.hidden_at, self.late_claim_at, self.confirmed_at = {}, {}, {}, {}
        self.journals = {}
        self.requests = {"revoke": {}, "recall": None}
        self.last_tree = None
        # Review fixes (Dec 13): an offer push with an unknown outcome is judged only by a tree fetched after it (pass_no).
        self.pass_no = 0
        self.pending_unknown = {}  # id -> pass number of the pass whose offer push was unknown
        self.offer_ids = []  # ids in the offer changes of the last decide
        self.cooldown = {}  # id -> clock value before which the fit is not hidden again
        self.failures = {"fetch": 0, "push": 0}  # consecutive passes
        self.push_failing_since = None  # clock value of the first failed push since the last good one
        self.trouble_since = None  # first pass of the current GitHub trouble (fetch or push)
        self.load_journals()

    # ------------------------------------------------------------------ small helpers

    def _hook(self, name, *args):
        hook = self.hooks.get(name)
        if hook:
            hook(*args)

    def _on_fetch(self, ok):
        now = self.clock()
        if ok and not self.fetch_ok:
            self.fetch_ok_since = now  # Timers restart from the first good fetch (section 6.2).
        self.fetch_ok = ok

    def instance_id(self):
        path = self.coord / "instance"
        if not path.exists():
            T.write_json(path, {"instance": uuid.uuid4().hex}, indent=1)
        return T.read_json(path)["instance"]

    @property
    def instance(self):
        return self.instance_id()

    def counter(self, name):
        path = self.coord / name
        return int(path.read_text()) if path.exists() else 0

    def save_counter(self, name, value):
        (self.coord / name).write_text(str(value))

    def cfg_site(self, site):
        return self.cfg["sites"][site]

    def silent(self, key):
        """Seconds since the blob under `key` last changed (broker clock), counted only while fetches succeed."""
        entry = self.seen.get(key)
        if entry is None:
            return 0.0
        return self.clock() - max(entry["last_change"], self.fetch_ok_since)

    def observe_value(self, key, sha):
        now = self.clock()
        entry = self.seen.get(key)
        if entry is None:
            self.seen[key] = {"sha": sha, "last_change": now, "changes": 0}
        elif entry["sha"] != sha:
            self.seen[key] = {"sha": sha, "last_change": now, "changes": entry["changes"] + 1}

    @contextlib.contextmanager
    def queue_lock(self, timeout):
        lock = FileLock(str(self.coord / "queue.lock"))
        lock.acquire(timeout=timeout)
        try:
            yield
        finally:
            lock.release()

    def jpath(self, identifier):
        return self.coord / "journal" / f"{identifier}.json"

    def save(self, journal):
        T.write_json(self.jpath(journal["id"]), journal)

    def set_state(self, journal, state, reason=None):
        journal["state"] = state
        if reason is not None:
            journal["reason"] = reason
        journal.setdefault("events", []).append([C.local_iso(self.clock()), state])
        self.save(journal)

    def load_journals(self):
        self.journals = {}
        for path in sorted((self.coord / "journal").glob("*.json")):
            journal = T.read_json(path)
            if journal.get("schema") != C.SCHEMA:
                self.log.once_only(("schema", path.name), "ignored_schema", file=path.name)
                continue
            self.journals[journal["id"]] = journal

    def running_ids(self):
        """Trial ids some local worker reports as running (read once per use)."""
        found = set()
        folder = T.RUNS_ROOT / "workers"
        if folder.exists():
            for entry in os.scandir(folder):
                try:
                    status = T.read_json(Path(entry.path))
                except (OSError, ValueError):
                    continue
                if status.get("state") == "running" and status.get("trial"):
                    found.add(status["trial"])
        return found

    def claim_path(self, identifier):
        return T.RUNS_ROOT / "claims" / identifier

    def read_local_claim(self, identifier):
        try:
            return self.claim_path(identifier).read_text().strip()
        except FileNotFoundError:
            return None

    def future_claim(self, path):
        """A fresh-looking claim for T.worker_loop: its mtime is claim_future_seconds ahead of the clock."""
        future = time.time() + self.cfg.get("claim_future_seconds", 604800)
        os.utime(path, (future, future))

    def on_origin(self, identifier):
        """Review fix (backstop): the last fetched tree shows a pool, claim, revoke or done file for this fit."""
        return self.last_tree is not None and self.occupied(self.last_tree, identifier)

    def in_cooldown(self, identifier):
        return self.cooldown.get(identifier, 0) > self.clock()

    # ------------------------------------------------------------------ startup (section 6.9)

    def recover(self):
        for journal in list(self.journals.values()):
            identifier, state = journal["id"], journal["state"]
            if state == "hiding":  # restore_files takes the queue lock itself (never nest it).
                self.restore_files(journal, quiet=True)
                self.journals.pop(identifier)
                self.jpath(identifier).unlink(missing_ok=True)
                self.log("recover_hiding", id=identifier)
            elif state == "hidden":
                self.hidden_at[identifier] = self.clock()
            elif state == "confirmed":
                self.confirmed_at[identifier] = self.clock()
            if journal.get("late_token"):  # Review fix: any state, so a restart does not stall a late import.
                self.late_claim_at[identifier] = self.clock()
        claims = T.RUNS_ROOT / "claims"
        for path in sorted(claims.iterdir()) if claims.exists() else []:
            if path.name.count(".") or not path.is_file():
                continue
            try:
                content = path.read_text().strip()
            except OSError:
                continue
            if not content.startswith("coord-broker ") or path.name in self.journals:
                continue
            if (T.RUNS_ROOT / "coord" / "hidden" / path.name).exists():
                raise C.FatalSetupError(f"orphan hidden folder for {path.name}")
            path.unlink()
            self.log("orphan_claim_removed", id=path.name)
        self.refresh_claims()

    # ------------------------------------------------------------------ pass (section 6.3)

    def pass_once(self):
        assert str(T.RUNS_ROOT) == str(self.root), "tetcn resolved other roots"
        self.pass_no += 1
        self.process_requests()
        self.refresh_claims()
        self.local_checks()
        self.observe_ff()
        status, payload = self.git.transact(self.decide, "broker")
        self.note_git_status(status)
        if status == "privacy_blocked":
            self.log("privacy_blocked", path=payload)
            self.handle_privacy(payload)  # Review fix: the rest of the pass goes on (no halt on one blocked blob).
            tree = self.git.sync()
        elif status == "ok":
            tree = self.git.sync()  # Section 6.3, step 6: one more fetch sees our own push.
        elif status == "nothing":
            tree = payload
        elif status == "unknown":
            self.log(status)
            tree = payload  # The tree before our push: it cannot yet say whether the offers landed.
            self.mark_unknown_offers()
        else:
            if status == "rejected_5x":
                self.log(status)
            tree = None
        if tree is None:
            self.log("fetch_failed")
            self.abandon_if_trouble()
            self.status_line(None)
            return
        self.last_tree = tree
        self.observe(tree)
        self.confirm_hidden()
        self.abandon_if_trouble()
        if status in ("ok", "nothing") and not self.offering_stopped():  # Review fix: no new hides while pushes fail.
            self.select_and_hide(tree)
        self.status_line(tree)

    def abandon_if_trouble(self):
        """Review fix: GitHub trouble that lasts outage_abandon_minutes sends the never-offered fits back to FarmShare."""
        started = self.trouble_since
        if started is not None and self.clock() - started >= self.cfg.get("outage_abandon_minutes", 30) * 60:
            self.abandon_unpushed("outage")

    def handle_privacy(self, path):
        """Review fix: a blocked pool file takes its fit back (restored, FarmShare only). Other blocked paths are logged."""
        parts = path.split("/")
        if len(parts) == 2 and parts[0] == "pool" and parts[1].endswith(".json") and C.is_id(parts[1][:-5]):
            journal = self.journals.get(parts[1][:-5])
            if journal is not None and journal["state"] == "confirmed":
                self.restore(journal, "privacy_blocked")
                return
        self.log("ERROR", msg="privacy block not handled", path=path)

    def offering_stopped(self):
        return (T.RUNS_ROOT / "coord" / "no_offers").exists()

    def observe_ff(self):
        path = self.coord / "finish_first.json"
        self.observe_value(("ff", "finish_first"), C.sha256_file(path))

    # ------------------------------------------------------------------ requests (section 6.10)

    def process_requests(self):
        folder = self.coord / "requests"
        for path in sorted(folder.glob("*.json")):
            try:
                request = T.read_json(path)
            except ValueError:
                path.unlink()
                continue
            command, identifier, force = request.get("cmd"), request.get("id"), bool(request.get("force"))
            if command == "stop-offering":
                (self.coord / "no_offers").write_text("1")
                self.log("stop_offering")
                self.abandon_unpushed("stop_offering")  # Review fix: never-offered fits run on FarmShare at once.
            elif command == "resume-offering":
                (self.coord / "no_offers").unlink(missing_ok=True)
                self.log("resume_offering")
            elif command == "revoke" and C.is_id(identifier):
                self.requests["revoke"][identifier] = {"force": force}
                self.log("revoke_requested", id=identifier, force=force)
            elif command == "recall":
                ids = {j["id"] for j in self.journals.values() if j["state"] == "offered"}
                if force:
                    ids |= {j["id"] for j in self.journals.values() if j["state"] == "claimed"}
                self.requests["recall"] = {"ids": sorted(ids), "force": force}
                self.log("recall_requested", count=len(ids), force=force)
            path.unlink()
        for identifier in list(self.requests["revoke"]):
            journal = self.journals.get(identifier)
            if journal is None or journal["state"] not in ("offered", "claimed"):
                self.requests["revoke"].pop(identifier)
        recall = self.requests["recall"]
        if recall is not None:
            live = [i for i in recall["ids"] if i in self.journals and self.journals[i]["state"] in ("offered", "claimed")]
            if not live:
                self.requests["recall"] = None
            recall["ids"] = live

    # ------------------------------------------------------------------ claims (step 2)

    def refresh_claims(self):
        for journal in list(self.journals.values()):
            identifier, state = journal["id"], journal["state"]
            if state in ("hiding", "hidden", "confirmed", "offered", "claimed", "revoke_wanted") and journal.get("token"):
                content = self.read_local_claim(identifier)
                if content == journal["token"]:
                    self.future_claim(self.claim_path(identifier))
                else:
                    self.conflict(journal, content)
            if journal.get("late_token") and self.read_local_claim(identifier) == journal["late_token"]:
                self.future_claim(self.claim_path(identifier))

    def conflict(self, journal, content):
        """The broker's claim is not ours any more (section 6.8)."""
        identifier, state = journal["id"], journal["state"]
        self.log("claim_lost", id=identifier, state=state)
        if state in ("hiding", "hidden", "confirmed"):
            self.abandon(journal, "claim_lost")
        elif state == "offered":
            journal["force_withdraw"] = "local_claim_lost"
            self.save(journal)
        # claimed: keep; the first finished result wins through the late path (6.6).

    # ------------------------------------------------------------------ local checks (step 3)

    def local_checks(self):
        for journal in list(self.journals.values()):
            if journal["state"] == "hiding":  # A hide that raised after its journal was saved: put the entries back.
                self.restore_files(journal, quiet=True)
                self.journals.pop(journal["id"], None)
                self.jpath(journal["id"]).unlink(missing_ok=True)
                self.log("hide_unwound", id=journal["id"])
                continue
            if journal["state"] not in LOCAL_STATES:
                continue
            if (T.trial_dir(journal["id"]) / "result.json").exists():
                self.local_finished(journal)
            else:
                self.rehide_strays(journal)

    def rehide_strays(self, journal):
        identifier = journal["id"]
        found = []
        with self.queue_lock(120):
            for folder in RETURNING_FOLDERS:
                directory = T.RUNS_ROOT / folder
                if not directory.exists():
                    continue
                for name in os.listdir(directory):
                    parts = name.split("_", 2)
                    if len(parts) == 3 and parts[2] == f"{identifier}.json" and parts[1] != "remote":
                        found.append((folder, name))
            for folder, name in found:
                destination = T.RUNS_ROOT / "coord" / "hidden" / identifier
                destination.mkdir(parents=True, exist_ok=True)
                content = T.read_json(T.RUNS_ROOT / folder / name)
                journal["originals"].append({"folder": folder, "name": name, "content": content})
                os.rename(T.RUNS_ROOT / folder / name, destination / f"{folder}__{name}")
                self.log("stray_hidden", id=identifier, folder=folder)
        if found:
            self.save(journal)

    # ------------------------------------------------------------------ finish (6.7)

    def local_finished(self, journal):
        """A local result exists for a journal: clean up and mark the fit imported (outcome per section 6.7)."""
        identifier, site = journal["id"], journal["site"]
        record = T.read_json(T.trial_dir(identifier) / "result.json")
        remote = isinstance(record.get("site"), str)
        if remote and not (T.trial_dir(identifier) / f"imported_from_{site}").exists():
            self.register(journal, record)
        if remote:
            outcome = "imported_late" if journal.get("late") else "imported"
        else:
            outcome = "farmshare_result"
        self.cleanup(journal)
        journal["outcome"] = outcome
        self.set_state(journal, "imported")
        self.log("local_finished", id=identifier, outcome=outcome)

    def register(self, journal, record):
        """One registry line per remote result (the marker prevents a second one)."""
        identifier, site = journal["id"], journal["site"]
        spec = record.get("spec") or {}
        summary = {"id": identifier, "kind": spec.get("kind"), "status": record.get("status"),
                   "dataset": (spec.get("data") or {}).get("dataset"), "seconds": round(record.get("wall_seconds", 0), 2),
                   "host": f"remote:{site}", "device": f"remote:{site}:{record.get('device')}",
                   "finished_utc": record.get("finished_utc"), "site": site}
        evaluations = (record.get("result") or {}).get("evaluations") or {}
        if record.get("status") == "ok" and "val" in evaluations:
            summary["val_capture_balanced_macro_f1"] = evaluations["val"]["metrics"]["capture_balanced_macro_f1"]
        T.append_jsonl(T.RUNS_ROOT / "registry.jsonl", summary)
        (T.trial_dir(identifier) / f"imported_from_{site}").write_text("1")

    def cleanup(self, journal):
        """Entries, hidden copies, remote markers and our claim are removed, in that order (section 6.6)."""
        identifier = journal["id"]
        with self.queue_lock(120):
            for folder in RETURNING_FOLDERS:
                directory = T.RUNS_ROOT / folder
                if not directory.exists():
                    continue
                for name in os.listdir(directory):
                    if name.endswith(f"_{identifier}.json") or (name.endswith(f"_remote_{identifier}.json")):
                        (directory / name).unlink(missing_ok=True)
            hidden = T.RUNS_ROOT / "coord" / "hidden" / identifier
            if hidden.exists():
                for name in os.listdir(hidden):
                    (hidden / name).unlink(missing_ok=True)
                hidden.rmdir()
        content = self.read_local_claim(identifier)
        if content is not None and content in (journal.get("token"), journal.get("late_token")):
            self.claim_path(identifier).unlink(missing_ok=True)

    def restore_files(self, journal, quiet=False):
        """Put the fit's original entries back (section 6.7). Runs under the queue lock."""
        identifier = journal["id"]
        with self.queue_lock(120):
            hidden = T.RUNS_ROOT / "coord" / "hidden" / identifier
            if hidden.exists():
                for name in os.listdir(hidden):
                    folder, _, original = name.partition("__")
                    destination = T.RUNS_ROOT / folder / original
                    if destination.exists():
                        (hidden / name).unlink()
                    else:
                        destination.parent.mkdir(parents=True, exist_ok=True)
                        os.rename(hidden / name, destination)
            for original in journal.get("originals", []):  # Fallback only: the hidden copy is gone and the entry is missing.
                destination = T.RUNS_ROOT / original["folder"] / original["name"]
                if not destination.exists():
                    T.write_json(destination, original["content"])
            for folder in RETURNING_FOLDERS:
                directory = T.RUNS_ROOT / folder
                if directory.exists():
                    for name in os.listdir(directory):
                        if name.endswith(f"_remote_{identifier}.json"):
                            (directory / name).unlink(missing_ok=True)
            if hidden.exists():
                for name in os.listdir(hidden):
                    (hidden / name).unlink()
                hidden.rmdir()
        content = self.read_local_claim(identifier)
        if content is not None:
            if content in (journal.get("token"), journal.get("late_token")):
                self.claim_path(identifier).unlink(missing_ok=True)
            elif not quiet:
                self.log("claim_not_ours", id=identifier)

    def restore(self, journal, reason=None):
        identifier = journal["id"]
        if (T.trial_dir(identifier) / "result.json").exists():
            self.local_finished(journal)
            return
        self.restore_files(journal)
        journal["farmshare_only"] = True
        self.set_state(journal, "restored", reason)
        self.log("restore", id=identifier, reason=reason or journal.get("reason"))

    def abandon(self, journal, reason):
        """Puts the fit back on FarmShare and forgets the journal. Refused (returns False) when the last fetched tree shows
        the fit on origin: only the take-back path (revoked/, a compare-and-swap) may end such a fit (review fix)."""
        identifier = journal["id"]
        if self.on_origin(identifier):
            self.log("abandon_refused", id=identifier, reason=reason)
            return False
        self.restore_files(journal, quiet=True)
        self.journals.pop(identifier, None)
        self.jpath(identifier).unlink(missing_ok=True)
        if reason in ("not_offered", "outage", "offer_not_landed", "confirm_failed", "claim_lost"):
            self.cooldown[identifier] = self.clock() + self.cfg.get("cooldown_minutes", 60) * 60
        self.log("abandon", id=identifier, reason=reason)
        return True

    def abandon_unpushed(self, reason):
        """Fits that were never offered (hidden, or confirmed with no offer push attempted) go back to FarmShare now."""
        for journal in list(self.journals.values()):
            if journal["state"] == "hidden" or (journal["state"] == "confirmed" and not journal.get("offer_unknown")):
                self.abandon(journal, reason)

    def note_git_status(self, status):
        """Consecutive fetch and push failures, and the start of the current trouble (review fix: failures are logged)."""
        now = self.clock()
        if status in ("ok", "nothing", "privacy_blocked"):
            self.failures["fetch"] = 0
            if status == "ok":
                self.failures["push"] = 0
        if status == "fetch_failed":
            self.failures["fetch"] += 1
        if status in ("unknown", "rejected_5x"):
            self.failures["push"] += 1
            if self.push_failing_since is None:
                self.push_failing_since = now
        elif status == "ok":
            self.failures["push"] = 0
            self.push_failing_since = None
        if status in ("ok", "nothing", "privacy_blocked"):
            self.trouble_since = None
        elif self.trouble_since is None:
            self.trouble_since = now
        if self.failures["fetch"] >= 3:
            self.log("ERROR", msg="cannot reach GitHub", failures=self.failures["fetch"])
        # Pushes are rare while GitHub refuses them (a fit is offered about once an hour), so the time counts too.
        if self.push_failing_since is not None and (self.failures["push"] >= 3 or now - self.push_failing_since >= 1800):
            self.log("ERROR", msg="cannot push to GitHub", failures=self.failures["push"])

    def mark_unknown_offers(self):
        """An offer push with an unknown outcome: the fits in it become offered (offer_unknown), never abandoned locally.
        Their pool file may be on origin; a later pass's tree decides (observe)."""
        now = self.clock()
        for identifier in self.offer_ids:
            journal = self.journals.get(identifier)
            if journal is None or journal["state"] != "confirmed":
                continue
            journal["offer_unknown"] = True
            self.pending_unknown[identifier] = self.pass_no
            self.offered_at[identifier] = now
            self.set_state(journal, "offered", "offer_unknown")
            self.log("offer_unknown", id=identifier, site=journal["site"])

    # ------------------------------------------------------------------ confirm (6.4.1)

    def confirm_hidden(self):
        now = self.clock()
        running = self.running_ids()
        for journal in list(self.journals.values()):
            identifier = journal["id"]
            if journal["state"] == "hidden" and now - self.hidden_at.get(identifier, now) >= self.cfg.get("confirm_seconds", 120):
                log_path = T.trial_dir(identifier) / "log.txt"
                size = log_path.stat().st_size if log_path.exists() else 0
                ok = (self.read_local_claim(identifier) == journal["token"] and identifier not in running
                      and size == journal.get("log_size_at_hide") and not (T.trial_dir(identifier) / "result.json").exists())
                if ok:
                    self.set_state(journal, "confirmed")
                    self.confirmed_at[identifier] = now
                    self.log("confirmed", id=identifier)
                else:
                    self.abandon(journal, "confirm_failed")
            elif journal["state"] == "confirmed" and now - self.confirmed_at.get(identifier, now) > \
                    self.cfg.get("confirmed_max_minutes", 10) * 60:
                if not (self.coord / "journal" / f"{identifier}.json").exists():
                    continue
                self.abandon(journal, "not_offered")

    # ------------------------------------------------------------------ observe (step 6, section 6.5)

    def observe(self, tree):
        now = self.clock()
        for site in self.cfg["sites"]:
            self.observe_value(("site", site), tree.blob_sha(f"sites/{site}.json"))
        for journal in list(self.journals.values()):
            identifier, site, state = journal["id"], journal["site"], journal["state"]
            if state == "confirmed" and tree.has(f"pool/{identifier}.json"):
                self.set_state(journal, "offered")
                self.offered_at[identifier] = now
                state = "offered"
            if state == "offered" and journal.get("offer_unknown") and self.pending_unknown.get(identifier, -1) < self.pass_no:
                # Review fix: this tree was fetched after the unknown push, so it says whether the pool file landed.
                self.pending_unknown.pop(identifier, None)
                if tree.has(f"pool/{identifier}.json"):
                    journal.pop("offer_unknown", None)
                    self.save(journal)
                    self.log("offer_landed", id=identifier)
                elif not self.occupied(tree, identifier):
                    self.abandon(journal, "offer_not_landed")
                    continue
            if state in ("offered", "claimed", "revoke_wanted"):
                if tree.has(f"claims/{identifier}.json"):
                    claim = tree.read_json_safe(f"claims/{identifier}.json")  # Malformed: present, no site known.
                    if claim.get("site", site) != site:
                        self.log("alarm", kind="foreign_claim", id=identifier)
                    if state == "offered":
                        self.set_state(journal, "claimed")
                        state = "claimed"
                    self.observe_value(("claim", identifier), tree.blob_sha(f"claims/{identifier}.json"))
                    value = claim.get("state")
                    if self.claim_state_since.get(identifier, (None,))[0] != value:
                        self.claim_state_since[identifier] = (value, now)
                if tree.has(f"giveback/{identifier}.json") and not tree.has(f"results/{identifier}/result.json"):
                    giveback = tree.read_json_safe(f"giveback/{identifier}.json")
                    journal["farmshare_only"] = True
                    self.log("giveback", id=identifier, reason=giveback.get("reason"))
                    self.restore(journal, giveback.get("reason"))
                    continue
                if self.revoked(tree, identifier):  # Also after an ambiguous push of a revoke (section 6.5).
                    self.restore(journal, "origin_revoke")
                    continue
            if state in ("offered", "claimed") and tree.has(f"results/{identifier}/result.json") \
                    and not tree.has(f"done/{identifier[:2]}/{identifier}.json"):
                self.import_result(journal, tree)
        for journal in list(self.journals.values()):
            identifier = journal["id"]
            if journal["state"] == "restored" and tree.has(f"results/{identifier}/result.json") \
                    and not tree.has(f"done/{identifier[:2]}/{identifier}.json") and not journal.get("result_rejected"):
                self.late_import(journal, tree)

    # ------------------------------------------------------------------ import (section 6.6)

    def validate(self, journal, tree):
        """A record (dict with its texts) or a rejection reason string. Every check of section 6.6 must pass."""
        identifier = journal["id"]
        if not C.is_id(identifier) or identifier not in self.journals:
            return "unknown_id"
        try:
            raw = tree.read(f"results/{identifier}/result.json", self.cfg.get("max_result_bytes", 16777216))
            log_text = tree.read(f"results/{identifier}/log.txt", self.cfg.get("max_text_bytes", 4194304))
            history = tree.read(f"results/{identifier}/history.csv", self.cfg.get("max_text_bytes", 4194304))
        except C.BadEntry as error:
            return f"bad_entry {error}"
        if raw is None:
            return "missing"
        try:
            record = json.loads(raw.decode("utf-8"))
        except ValueError:
            return "not_json"
        if not isinstance(record, dict) or record.get("id") != identifier:
            return "id_mismatch"
        if record.get("status") not in ("ok", "no_valid_epoch"):
            return "status"
        if not isinstance(record.get("result"), dict) or not isinstance(record.get("wall_seconds"), (int, float)):
            return "shape"
        if record.get("site") != journal["site"]:
            return "site"
        environment = record.get("environment") or {}
        if environment.get("code_sha256") not in self.cfg.get("allowed_builds", []):
            return "build"
        if not isinstance(record.get("spec"), dict) or C.spec_id(record["spec"]) != identifier:
            return "spec_id"
        local = T.read_json(T.trial_dir(identifier) / "spec.json")
        if C.comparable(record["spec"]) != C.comparable(local):
            return "spec_changed"
        try:
            safe_trial_dir(identifier)
        except ValueError:
            return "path"
        return record, log_text, history

    def reject(self, journal, reason, sha):
        journal["result_rejected"] = reason
        self.save(journal)
        self.log.once_only(("reject", journal["id"], sha), "result_rejected", id=journal["id"], reason=reason)

    def import_result(self, journal, tree):
        verdict = self.validate(journal, tree)
        if isinstance(verdict, str):
            self.reject(journal, verdict, tree.blob_sha(f"results/{journal['id']}/result.json"))
            return
        record, log_text, history = verdict
        if self.read_local_claim(journal["id"]) == journal["token"]:
            self.write_result(journal, record, log_text, history)
        else:
            self.late_import(journal, tree)

    def write_result(self, journal, record, log_text, history):
        """Writes the imported result locally (caller holds the claim, or the late path verified it). Section 6.6."""
        identifier, site = journal["id"], journal["site"]
        directory = T.trial_dir(identifier)
        if (directory / "result.json").exists():
            journal["outcome"] = "late_discarded"
            self.cleanup(journal)
            self.set_state(journal, "imported")
            return
        record["spec"] = T.read_json(directory / "spec.json")
        record["environment"] = dict(record.get("environment") or {})
        record["environment"]["host"] = f"remote:{site}"
        record["environment"]["site"] = site
        record["site"] = site
        if log_text is not None:
            tmp = directory / f"log.remote.txt.{uuid.uuid4().hex}.tmp"
            tmp.write_bytes(log_text)
            os.replace(tmp, directory / "log.remote.txt")
        if history is not None:
            target = directory / ("history.remote.csv" if (directory / "history.csv").exists() else "history.csv")
            tmp = directory / f"history.{uuid.uuid4().hex}.tmp"
            tmp.write_bytes(history)
            os.replace(tmp, target)
        pending = directory / f"result.json.{uuid.uuid4().hex}.tmp"
        pending.write_text(json.dumps(T.json_plain(record), indent=2), encoding="utf-8")
        try:
            os.link(pending, directory / "result.json")  # Never replaces an existing result (invariant I3).
        except FileExistsError:
            pending.unlink()
            journal["outcome"] = "late_discarded"
            self.cleanup(journal)
            self.set_state(journal, "imported")
            return
        pending.unlink()
        self._hook("after_local_import", identifier)
        if not (directory / f"imported_from_{site}").exists():
            self.register(journal, record)
        journal["outcome"] = "imported_late" if journal.get("late") else "imported"
        self.cleanup(journal)
        self.set_state(journal, "imported")
        self.log("imported", id=identifier, outcome=journal["outcome"], site=site)

    def late_import(self, journal, tree):
        """The fit's result came after a restore (section 6.6, steps 1-4)."""
        identifier = journal["id"]
        if (T.trial_dir(identifier) / "result.json").exists():
            journal["outcome"] = "late_discarded"
            self.cleanup(journal)
            self.set_state(journal, "imported")
            return
        if journal.get("late_token") is None:
            verdict = self.validate(journal, tree)
            if isinstance(verdict, str):
                self.reject(journal, verdict, tree.blob_sha(f"results/{identifier}/result.json"))
                return
            token = "coord-broker " + uuid.uuid4().hex
            try:
                descriptor = os.open(self.claim_path(identifier), os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
            except FileExistsError:
                self.log.once_only(("late_deferred", identifier), "late_deferred", id=identifier)
                return
            os.write(descriptor, (token + "\n").encode())
            os.fsync(descriptor)
            os.close(descriptor)
            self.future_claim(self.claim_path(identifier))
            journal["late_token"] = token
            self.late_claim_at[identifier] = self.clock()
            self.save(journal)
            return
        now = self.clock()
        content = self.read_local_claim(identifier)
        if content != journal["late_token"]:
            journal["late_token"] = None
            self.save(journal)
            self.log.once_only(("late_deferred", identifier), "late_deferred", id=identifier)
            return
        if now - self.late_claim_at.get(identifier, now) < self.cfg.get("confirm_seconds", 120):
            return
        verdict = self.validate(journal, tree)
        if isinstance(verdict, str):
            self.reject(journal, verdict, tree.blob_sha(f"results/{identifier}/result.json"))
            self.claim_path(identifier).unlink(missing_ok=True)
            journal["late_token"] = None
            self.save(journal)
            return
        record, log_text, history = verdict
        journal["late"] = True
        self.write_result(journal, record, log_text, history)  # Its cleanup removes our claim (the late token).
        content = self.read_local_claim(identifier)
        if content is not None and content != journal.get("late_token"):
            self.log("alarm", kind="possible_overwrite", id=identifier)  # Another claim appeared in the last second.

    # ------------------------------------------------------------------ site eligibility (6.4)

    def site_eligible(self, tree, site):
        scfg = self.cfg["sites"].get(site)
        if not scfg or not scfg.get("enabled", False) or not self.fetch_ok:
            return False
        doc = tree.read_json_safe(f"sites/{site}.json")
        if not isinstance(doc, dict) or doc.get("schema") != C.SCHEMA or doc.get("site") != site:
            return False
        if doc.get("accepting") is not True or doc.get("check_data_ok") is not True:
            return False
        if doc.get("code_sha256") not in self.cfg.get("allowed_builds", []) or doc.get("data_fixture_sha256") != C.fixture_sha():
            return False
        now = self.clock()
        entry = self.seen.get(("site", site))
        if entry is None or entry["changes"] < 1 or now - entry["last_change"] >= scfg.get("site_live_hours", 2) * 3600:
            return False
        ff = self.seen.get(("ff", "finish_first"))
        if ff is None or ff["changes"] < 1 or now - ff["last_change"] >= 30 * 60:
            return False
        return True

    # ------------------------------------------------------------------ decide (6.4)

    def decide(self, tree):
        now = self.clock()
        changes, after_fns, counts = [], [], collections.Counter()
        config_bytes = C.coord_bytes({"schema": C.SCHEMA, "allowed_builds": self.cfg.get("allowed_builds", []),
                                      "data_fixture_sha256": C.fixture_sha(),
                                      "sites": {s: {"max_budget": c.get("max_budget")} for s, c in self.cfg["sites"].items()}})
        try:
            current_config = tree.read("broker/config.json", 65536)
        except C.BadEntry:
            current_config = None  # Unreadable (symlink or size): rewrite it.
        if current_config != config_bytes:
            changes.append(("write", "broker/config.json", config_bytes))
        requests = self.requests

        # b. Offers. self.offer_ids names the fits of this push (mark_unknown_offers uses it after an unknown outcome).
        self.offer_ids = []
        if not self.offering_stopped():
            offer_seq = self.counter("offer_seq") + 1
            for journal in sorted((j for j in self.journals.values() if j["state"] == "confirmed"),
                                  key=lambda j: (j["priority"], j["id"])):
                identifier, site = journal["id"], journal["site"]
                if self.occupied(tree, identifier) or not self.site_eligible(tree, site):
                    continue
                if not arm_offered(self.cfg["sites"].get(site, {}), journal["offer"].get("spec") or {}):
                    continue  # Dec 13: the site's arms list changed after the hide; the confirmed fit goes back to FarmShare.
                offer = dict(journal["offer"], offer_seq=offer_seq, broker_instance=self.instance)
                changes.append(("write", f"pool/{identifier}.json", C.coord_bytes(offer)))
                self.offer_ids.append(identifier)
                counts["offer"] += 1
                after_fns.append(lambda j=journal, n=offer_seq: self._after_offer(j, n))
                offer_seq += 1

        # c. Withdraws of offers no bridge claimed.
        revoke_seq = self.counter("revoke_seq") + 1
        for journal in sorted((j for j in self.journals.values() if j["state"] == "offered"), key=lambda j: j["id"]):
            identifier, site = journal["id"], journal["site"]
            if tree.has(f"claims/{identifier}.json") or self.revoked(tree, identifier):
                continue
            reason = None
            if journal.get("force_withdraw"):
                reason = journal["force_withdraw"]
            elif now - max(self.offered_at.get(identifier, now), self.fetch_ok_since) >= \
                    self.cfg["sites"][site].get("offer_ttl_hours", 3) * 3600:
                reason = "offer_ttl"
            elif not self.site_eligible(tree, site):
                reason = "site_ineligible"
            elif self.offering_stopped():
                reason = "stop_offering"
            elif identifier in requests["revoke"]:
                reason = "manual"
            elif requests["recall"] is not None and identifier in requests["recall"]["ids"]:
                reason = "recall"
            if reason is None:
                continue
            changes.append(("write", f"revoked/{identifier[:2]}/{identifier}.json",
                            C.coord_bytes({"schema": C.SCHEMA, "id": identifier, "site": site, "reason": reason,
                                           "seq": revoke_seq})))
            counts["withdraw"] += 1
            revoke_seq += 1
            after_fns.append(lambda j=journal, r=reason: self._after_revoke(j, r))

        # d. Revokes of claimed fits (12 h rules, section 6.4d).
        for journal in sorted((j for j in self.journals.values() if j["state"] == "claimed"), key=lambda j: j["id"]):
            identifier, site = journal["id"], journal["site"]
            if tree.has(f"results/{identifier}/result.json") or tree.has(f"giveback/{identifier}.json") or self.revoked(tree, identifier):
                continue
            limit = self.cfg["sites"][site].get("revoke_after_hours", 12) * 3600
            claim_key, site_key = ("claim", identifier), ("site", site)
            reason = None
            if self.silent(claim_key) >= limit and self.silent(site_key) >= limit:
                reason = "site_silent"
            elif self.silent(claim_key) >= limit and claim_key in self.seen and site_key in self.seen and \
                    self.seen[site_key]["last_change"] - self.seen[claim_key]["last_change"] >= \
                    self.cfg["sites"][site].get("orphan_gap_hours", 1) * 3600:
                reason = "orphaned"
            else:
                state_value, since = self.claim_state_since.get(identifier, (None, now))
                if state_value == "queued" and now - max(since, self.fetch_ok_since) >= \
                        self.cfg["sites"][site].get("not_started_revoke_hours", 24) * 3600:
                    reason = "not_started"
                elif identifier in requests["revoke"] and requests["revoke"][identifier]["force"]:
                    reason = "manual"
                elif requests["recall"] is not None and requests["recall"]["force"] and identifier in requests["recall"]["ids"]:
                    reason = "recall"
            if reason is None:
                continue
            changes.append(("write", f"revoked/{identifier[:2]}/{identifier}.json",
                            C.coord_bytes({"schema": C.SCHEMA, "id": identifier, "site": site, "reason": reason,
                                           "seq": revoke_seq})))
            counts["revoke"] += 1
            revoke_seq += 1
            after_fns.append(lambda j=journal, r=reason: self._after_revoke(j, r))

        # e. Rejected results.
        for journal in sorted((j for j in self.journals.values() if j.get("result_rejected")), key=lambda j: j["id"]):
            identifier, site = journal["id"], journal["site"]
            if self.revoked(tree, identifier) or journal["state"] not in ("offered", "claimed", "revoke_wanted"):
                continue
            changes.append(("write", f"revoked/{identifier[:2]}/{identifier}.json",
                            C.coord_bytes({"schema": C.SCHEMA, "id": identifier, "site": site, "reason": "result_rejected",
                                           "seq": revoke_seq})))
            counts["revoke"] += 1
            revoke_seq += 1
            after_fns.append(lambda j=journal: self._after_revoke(j, "result_rejected"))

        # f. Done.
        for journal in sorted((j for j in self.journals.values() if self._done_due(j, tree)), key=lambda j: j["id"]):
            identifier, site = journal["id"], journal["site"]
            changes.append(("write", f"done/{identifier[:2]}/{identifier}.json",
                            C.coord_bytes({"schema": C.SCHEMA, "id": identifier, "site": site,
                                           "outcome": journal.get("outcome") or "farmshare_result"})))
            for path in (f"pool/{identifier}.json", f"claims/{identifier}.json", f"giveback/{identifier}.json") + \
                    tuple(tree.paths(f"results/{identifier}/")):
                if tree.has(path):
                    changes.append(("delete", path))
            counts["done"] += 1
            after_fns.append(lambda j=journal: self._after_done(j))

        if not changes:
            return [], "", None
        # Counts only, never ids or paths (section 5.4, item 4).
        message = f"broker: offer {counts['offer']}, withdraw {counts['withdraw']}, revoke {counts['revoke']}, done {counts['done']}"

        def after(_tree):
            for function in after_fns:
                function()
            self.save_counter("revoke_seq", revoke_seq - 1)  # The last sequence number used.

        return changes, message, after

    def occupied(self, tree, identifier):
        return (tree.has(f"pool/{identifier}.json") or tree.has(f"claims/{identifier}.json") or self.revoked(tree, identifier)
                or tree.has(f"done/{identifier[:2]}/{identifier}.json"))

    def revoked(self, tree, identifier):
        return tree.has(f"revoked/{identifier[:2]}/{identifier}.json")

    def _done_due(self, journal, tree):
        identifier = journal["id"]
        if tree.has(f"done/{identifier[:2]}/{identifier}.json"):
            return False
        if journal["state"] == "imported":
            return True
        if journal["state"] == "restored" and (T.trial_dir(identifier) / "result.json").exists():
            # Review fix: a rejected result stays on origin, and the local result still closes the fit.
            return (not tree.has(f"results/{identifier}/result.json")) or bool(journal.get("result_rejected"))
        return False

    def _after_offer(self, journal, offer_seq):
        self.save_counter("offer_seq", offer_seq)
        self.set_state(journal, "offered")
        self.offered_at[journal["id"]] = self.clock()
        self.log("offer", id=journal["id"], site=journal["site"], kind=journal["kind"], **{"class": journal["class"]},
                 prio=journal["priority"], offer_seq=offer_seq)

    def _after_revoke(self, journal, reason):
        identifier = journal["id"]
        self.requests["revoke"].pop(identifier, None)
        self.set_state(journal, "revoke_wanted", reason)
        self.restore(journal, reason)

    def _after_done(self, journal):
        journal["outcome"] = journal.get("outcome") or "farmshare_result"
        self.set_state(journal, "finished")
        self.journals.pop(journal["id"], None)
        self.jpath(journal["id"]).rename(self.coord / "closed" / f"{journal['id']}.json")
        self.log("done", id=journal["id"], outcome=journal.get("outcome"))

    # ------------------------------------------------------------------ selection and hiding (6.4.2)

    def select_and_hide(self, tree):
        running = self.running_ids()
        for site, scfg in self.cfg["sites"].items():
            if not self.site_eligible(tree, site):
                continue
            doc = tree.read_json_safe(f"sites/{site}.json")
            kinds = [k for k in doc.get("kinds", []) if k in scfg.get("kinds", [])]
            outstanding = collections.Counter(j["kind"] for j in self.journals.values()
                                              if j["site"] == site and j["state"] in ACTIVE_STATES)
            # Review fix: the buffer applies only to a kind the site declares slots for (otherwise it hides fits it cannot run).
            free = {k: int(doc.get(f"{k}_slots", 0)) + (int(scfg.get("buffer", 1)) if int(doc.get(f"{k}_slots", 0)) > 0 else 0)
                    - outstanding[k] for k in kinds}
            queue = T.RUNS_ROOT / "queue"
            names = sorted(os.listdir(queue)) if queue.exists() else []
            candidates = []
            for name in names:
                parts = name.split("_", 2)
                if len(parts) == 3 and name.endswith(".json"):
                    candidates.append((parts[0], name, parts[1], parts[2][:-5]))
            candidates.sort()
            for prio, name, cls, identifier in candidates:
                kind = C.offer_kind(cls)
                if self._skip(tree, site, doc, scfg, cls, kind, identifier, free, running):
                    continue
                if self.hide(identifier, cls, int(prio), kind, site):
                    free[kind] -= 1

    def _skip(self, tree, site, doc, scfg, cls, kind, identifier, free, running):
        """True when a candidate must not be hidden (section 6.4.2 rules 1-10)."""
        if cls not in C.LOCAL_CLASSES or free.get(kind, 0) <= 0 or cls not in (doc.get("classes") or {}).get(kind, []):
            return True
        if self.in_cooldown(identifier) or self.occupied(tree, identifier):  # Review fix: never a fit on origin or in cooldown.
            return True
        if (self.coord / "journal" / f"{identifier}.json").exists() or (self.coord / "closed" / f"{identifier}.json").exists():
            return True
        if (T.trial_dir(identifier) / "result.json").exists() or os.path.lexists(self.claim_path(identifier)):
            return True
        if identifier in running:
            return True
        if FF.setting_of(identifier) is None or identifier in FF.archived_ids():  # Only final-experiment fits (rule 6).
            return True
        try:
            spec = T.read_json(T.trial_dir(identifier) / "spec.json")
        except (OSError, ValueError):
            return True
        if C.spec_id(spec) != identifier or spec.get("pipeline_version") != T.PIPELINE_VERSION:
            return True
        if not arm_offered(scfg, spec):  # Dec 13: network fits only, unless the site's arms list says otherwise.
            return True
        tags = spec.get("tags") or {}
        budget, context = tags.get("budget"), tags.get("context")
        if budget is None or budget > min(scfg.get("max_budget", 0), int(doc.get("max_budget", 0))):
            return True
        dataset = (spec.get("data") or {}).get("dataset")
        if dataset not in scfg.get("datasets", []) or dataset not in doc.get("datasets", []):
            return True
        if kind == "gpu":
            if T._fit_need_gb(spec) + scfg.get("gpu_margin_gb", 4.0) > float(doc.get("max_gpu_gb", 0)):
                return True
            if T.tenm_waits(budget, int(context or 0), float(doc.get("gpu_job_hours", 48.0)) - 1.5, T._tenm_hours_pair()):
                return True
        else:
            if T._cpu_hours(identifier) * 1.3 > scfg.get("cpu_job_fraction", 0.75) * float(doc.get("cpu_job_hours", 48.0)):
                return True
        return False

    def hide(self, identifier, cls, prio, kind, site):
        """Take the fit out of FarmShare's reach (section 6.4.2, steps 1-7). False when skipped (lock busy, lost race).
        Review fix: an exception before the journal is saved removes our claim here; one after it leaves a journal in state
        hiding, which local_checks unwinds on the next pass (never a claim of 7 days with no journal)."""
        claim = self.claim_path(identifier)
        lock = FileLock(str(self.coord / "queue.lock"))
        try:
            lock.acquire(timeout=120)
        except Timeout:
            return False
        try:
            token = "coord-broker " + uuid.uuid4().hex
            try:
                descriptor = os.open(claim, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
            except FileExistsError:
                return False
            os.write(descriptor, (token + "\n").encode())
            os.fsync(descriptor)
            os.close(descriptor)
            self.future_claim(claim)
            saved = False
            try:
                self._hook("after_claim", identifier)
                if (T.trial_dir(identifier) / "result.json").exists():
                    claim.unlink(missing_ok=True)
                    return False
                originals = []
                for folder in RETURNING_FOLDERS:
                    directory = T.RUNS_ROOT / folder
                    if directory.exists():
                        for name in sorted(os.listdir(directory)):
                            if name.endswith(f"_{identifier}.json") and name.count("_") >= 2:
                                originals.append({"folder": folder, "name": name, "content": T.read_json(directory / name)})
                spec = T.read_json(T.trial_dir(identifier) / "spec.json")
                clean = C.clean_spec(spec)
                resources = spec.get("resources") or {}
                offer = {"schema": C.SCHEMA, "id": identifier, "site": site, "kind": kind, "class": cls, "priority": prio,
                         "spec": clean, "gpu_need_gb": round(T._fit_need_gb(spec), 2), "cpu_hours": T._cpu_hours(identifier),
                         "dataset": (spec.get("data") or {}).get("dataset"), "budget": (spec.get("tags") or {}).get("budget"),
                         "context": (spec.get("tags") or {}).get("context")}
                offer["cpu_hours"] = resources.get("cpu_hours") or offer["cpu_hours"]
                marker = f"{min([prio] + [int(o['name'].split('_')[0]) for o in originals]):03d}_remote_{identifier}.json"
                journal = {"schema": C.SCHEMA, "id": identifier, "site": site, "kind": kind, "class": cls, "priority": prio,
                           "token": token, "state": "hiding", "reason": None, "farmshare_only": False, "originals": originals,
                           "marker": marker, "log_size_at_hide": self._log_size(identifier), "late_token": None, "outcome": None,
                           "offer": offer, "events": [[C.local_iso(self.clock()), "hiding"]]}
                self.save(journal)
                saved = True
                self.journals[identifier] = journal
                T.write_json(T.RUNS_ROOT / "queue" / marker, {"id": identifier, "device": "remote", "priority": prio, "site": site})
                hidden = T.RUNS_ROOT / "coord" / "hidden" / identifier
                hidden.mkdir(parents=True, exist_ok=True)
                for index, original in enumerate(originals):
                    source = T.RUNS_ROOT / original["folder"] / original["name"]
                    try:
                        os.rename(source, hidden / f"{original['folder']}__{original['name']}")
                    except FileNotFoundError:
                        pass  # Renamed meanwhile by finish_first; rehide_strays catches it next pass.
                    if index == 0:
                        self._hook("mid_hide", identifier)
                self.set_state(journal, "hidden")
                self.hidden_at[identifier] = self.clock()
                self.log("hide", id=identifier, site=site, kind=kind, **{"class": cls}, prio=prio, originals=len(originals))
                return True
            except Exception:
                if not saved and self.read_local_claim(identifier) == token:
                    claim.unlink(missing_ok=True)  # No journal exists, so nothing else would remove this claim.
                raise
        finally:
            lock.release()

    def _log_size(self, identifier):
        path = T.trial_dir(identifier) / "log.txt"
        return path.stat().st_size if path.exists() else 0

    # ------------------------------------------------------------------ status

    def status_line(self, tree):
        counts = collections.Counter(j["state"] for j in self.journals.values())
        beat = None
        for site in self.cfg["sites"]:
            entry = self.seen.get(("site", site))
            if entry:
                beat = round(self.clock() - entry["last_change"])
        self.log("status", states=dict(sorted(counts.items())), site_beat_age_s=beat, fetch_ok=self.fetch_ok,
                 commit=(tree.commit[:12] if tree is not None else None))

    # ------------------------------------------------------------------ loop

    def run(self, once=False):
        self.recover()
        while True:
            try:
                self.pass_once()
            except C.FatalSetupError:  # A clone that is not ours, or another setup fault: stop (exit 2).
                raise
            except Exception as error:  # Logged, and the next pass starts from a fresh fetch.
                self.log("pass_error", error=f"{type(error).__name__}: {error}")
            if once:
                return
            time.sleep(self.cfg.get("pass_seconds", 120))


def safe_trial_dir(identifier):
    """T.trial_dir for an id, refusing anything that would leave trials/ (section 6.6, containment)."""
    if not C.is_id(identifier):
        raise ValueError(f"not a trial id: {identifier!r}")
    base = (T.RUNS_ROOT / "trials").resolve()
    path = T.trial_dir(identifier).resolve()
    if base not in path.parents:
        raise ValueError("trial folder outside trials/")
    return path


def write_request(root, command, identifier=None, force=False):
    folder = root / "coord" / "requests"
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{time.time_ns()}.json"
    T.write_json(path, {"cmd": command, "id": identifier, "force": bool(force)})
    return path


def status_report(config):
    """Journal states, per-site outstanding and the last events. No network, no lock."""
    coord = T.RUNS_ROOT / "coord"
    states = collections.Counter()
    for path in sorted((coord / "journal").glob("*.json")):
        journal = T.read_json(path)
        states[journal["state"]] += 1
        print(f"{journal['id']} {journal['site']} {journal['kind']} {journal['state']} {journal.get('reason') or ''}")
    print("journal states:", dict(sorted(states.items())))
    held = sum(count for state, count in states.items() if state in ACTIVE_STATES + ("revoke_wanted",))
    print("fits held by this broker (hiding, hidden, confirmed, offered, claimed, revoke_wanted):", held)
    print("stop-offering:", (coord / "no_offers").exists())
    events = T.read_jsonl(coord / "events.jsonl")
    for record in events[-10:]:
        print(record.get("t"), record.get("event"), {k: v for k, v in record.items() if k not in ("t", "event", "actor")})


def main(argv=None):
    parser = argparse.ArgumentParser(description="FarmShare broker of the cross-cluster fit pulling")
    parser.add_argument("--config", default=str(default_config_path()))
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("init")
    run = sub.add_parser("run")
    run.add_argument("--once", action="store_true")
    sub.add_parser("status")
    sub.add_parser("stop-offering")
    sub.add_parser("resume-offering")
    revoke = sub.add_parser("revoke")
    revoke.add_argument("id")
    revoke.add_argument("--force", action="store_true")
    recall = sub.add_parser("recall")
    recall.add_argument("--force", action="store_true")
    args = parser.parse_args(argv)
    config = load_config(args.config)
    try:
        C.check_roots(config["runs_root"], config["data_root"])
        check_arms(config)
    except C.FatalSetupError as error:
        print(f"FATAL {error}", flush=True)
        return 2
    if args.command == "status":
        status_report(config)
        return 0
    if args.command in ("stop-offering", "resume-offering"):
        write_request(T.RUNS_ROOT, args.command)
        return 0
    if args.command in ("revoke", "recall"):
        write_request(T.RUNS_ROOT, args.command, getattr(args, "id", None), args.force)
        return 0
    if args.command == "init":
        policy = C.Policy(broker_path_allowed, config.get("git_user_name", "AZhanQu"), config.get("git_user_email", C.NOREPLY_DEFAULT),
                          C.private_literals(config), C.compile_patterns(config))
        try:
            git = C.open_git(config, config["clone_dir"], policy)
            git.init_clone()
        except C.FatalSetupError as error:
            print(f"FATAL {error}", flush=True)
            return 2
        print("init ok")
        return 0
    try:
        broker = Broker(config)
    except AlreadyRunning:
        print("another broker holds the lock; exiting", flush=True)
        return 0
    except C.FatalSetupError as error:
        print(f"FATAL {error}", flush=True)
        return 2
    try:
        broker.run(once=args.once)
    except C.FatalSetupError as error:
        broker.log("FATAL", error=str(error))
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
