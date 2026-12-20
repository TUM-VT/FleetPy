"""Install recurring quiet hours into one freshly prepared, private batch runner."""
from argparse import ArgumentParser
from datetime import datetime, time, timedelta
from hashlib import sha256
import json
from pathlib import Path
import shutil
import sqlite3
from statistics import median
from zoneinfo import ZoneInfo


ZONE = ZoneInfo("Europe/Berlin")
START, STOP = time(7, 30), time(23)
NIGHT_LIMIT = 2
HOUR = 3600
DAY_HOURS = 15.5
ENGINE_SHA256 = "7a33c455769d4db581a949fb32514ef5313107125f3302c8eddd1325ed0eeb79"
CLI_SHA256 = "f4d7dff5d4e06c94c501018df24ae0e72de584e11f2726e4da5296911a427fa1"


def window(now):
    """Use the local calendar for both endpoints, including clock changes."""
    now = now.astimezone(ZONE)
    day = now.date()
    tomorrow = day + timedelta(days=1)
    night = not START <= now.time() < STOP
    pause = datetime.combine(day if now.time() < STOP else tomorrow, STOP, ZONE)
    resume = datetime.combine(day if now.time() < START else tomorrow, START, ZONE)
    return night, pause, resume


def group(job):
    return job["sample_pct"], job["wait"], job["detour"]


def budget(job, history, previous):
    """Estimate slot occupancy for admission only. Never change simulation limits."""
    sample, wait, detour = group(job)
    observed = history.get(group(job), [])
    base = {10: 0.30, 20: 0.65, 50: 3.5}[sample] * HOUR
    estimate = base * (wait / 480) ** 1.65 * (1 + (detour - 40) / 100)
    if len(observed) >= 3:
        estimate = median(observed)
    return max(estimate * 1.15, previous * 1.15) + 60


def keep_overnight(active, jobs):
    """Select existing tokens once. Jobs that have begun terminating cannot return."""
    eligible = []
    for idx, attempt in active.items():
        if attempt.deadline is not None or attempt.proc.poll() is not None:
            continue
        info = attempt.info()
        elapsed = info["elapsed"] / HOUR
        progress = info["progress"] or 0
        projected = elapsed / progress if progress > 0 else 0
        if elapsed >= 12 or (jobs[idx]["sample_pct"] == 50 and elapsed >= 6 and projected > DAY_HOURS):
            eligible.append((elapsed, progress, attempt.token))
    return {token for _, _, token in sorted(eligible, reverse=True)[:NIGHT_LIMIT]}


class DailySchedule:
    """The skill owns attempts, termination, cleanup, and manual controls."""

    def __init__(self, db, root, decode, clock=None):
        self.db = db
        self.root = root
        self.clock = clock or (lambda: datetime.now(ZONE))
        self.jobs, self.history = {}, {}
        self.night_id, self.keep, self.reserved = None, set(), set()
        self.waiting = False
        for idx, spec, state, seconds in db.execute("SELECT id,spec,state,seconds FROM jobs"):
            self.jobs[idx] = decode(spec)
            if state == "done":
                self.finished(idx, state, seconds)

    def finished(self, idx, state, seconds):
        self.reserved.discard(idx)
        if state == "done":
            self.history.setdefault(group(self.jobs[idx]), []).append(seconds)

    def update(self, active, settings):
        night, self.pause, self.resume = window(self.clock())
        if night and self.night_id != self.resume.date():
            self.night_id = self.resume.date()
            self.keep = set() if settings["paused"] else keep_overnight(active, self.jobs)
            self.log("night", active)
        elif not night and self.night_id:
            self.night_id, self.keep = None, set()
            self.log("day", active)
        if settings["paused"]:
            self.keep.clear()

    def log(self, event, active):
        kept = [a.name for a in active.values() if a.token in self.keep]
        with (self.root / "quiet-hours.jsonl").open("a") as out:
            print(json.dumps(dict(time=self.clock().isoformat(), event=event,
                                  active=len(active), retained=kept)), file=out)

    def options(self, attempt, settings):
        if settings["paused"] or not self.night_id or attempt.token in self.keep:
            return settings
        return dict(settings, paused=True, immediate=True)

    def pick(self):
        # Called inside the controller's existing admission transaction.
        now = self.clock().astimezone(ZONE)
        night, pause, _ = window(now)
        if night:
            return None
        remaining = (pause - now).total_seconds()
        rows = self.db.execute(
            "SELECT id,name,seconds FROM jobs WHERE state='queued' "
            "ORDER BY attempts DESC, seconds DESC, id")
        self.waiting = False
        for idx, name, previous in rows:
            expected = budget(self.jobs[idx], self.history, previous or 0)
            if expected > (DAY_HOURS - 1) * HOUR:
                # A job too large for a day must not be deferred indefinitely.
                if now.time() >= time(8, 30) or len(self.reserved) >= NIGHT_LIMIT:
                    self.waiting = True
                    continue
                self.reserved.add(idx)
            elif expected > remaining:
                self.waiting = True
                continue
            self.waiting = False
            return idx, name
        return None

    def describe(self, status, settings):
        if status["state"] in ("failed", "complete"):
            return
        status["timezone"] = ZONE.key
        status["night_limit"] = NIGHT_LIMIT
        if settings["paused"]:
            return
        if self.night_id:
            status["state"] = "overnight" if status["active"] else "paused"
            status["pause_at"] = None
        elif not status["pause_at"]:
            status["pause_at"] = self.pause.isoformat()
        if self.waiting and not status["active"] and not self.night_id:
            status["state"] = "waiting"
        if not status["resume_at"]:
            status["resume_at"] = self.resume.isoformat()


def install(root):
    """Bind the schedule to a checked snapshot, without editing the installed tool."""
    root = Path(root).resolve()
    engine, cli = root / "engine.py", root / "batch.py"
    for path, digest in [(engine, ENGINE_SHA256), (cli, CLI_SHA256)]:
        if path.is_symlink() or sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError(f"Unrecognized batch runner: {path}")
    with sqlite3.connect((root / "queue.sqlite").as_uri() + "?mode=ro", uri=True) as db:
        state = json.loads(db.execute("SELECT value FROM metadata WHERE key='status'").fetchone()[0])
        if state["state"] != "prepared" or (root / "controller.lock").exists():
            raise ValueError("Install only on a fresh prepared batch")

    text = engine.read_text()
    hooks = [
        ("from dashboard import render", "from dashboard import render\nfrom worker import decode_spec\n"
         "from daily_schedule import DailySchedule"),
        ("self.active = {}", "self.active = {}\n        self.hours = DailySchedule(self.db, root, decode_spec)"),
        ("""self.db.execute("SELECT id,name FROM jobs WHERE state='queued' ORDER BY id LIMIT 1").fetchone()""",
         "self.hours.pick()"),
        ("job.poll(settings, self.cfg)", "job.poll(self.hours.options(job, settings), self.cfg)"),
        ("del self.active[idx]", "del self.active[idx]\n            self.hours.finished(idx, state, seconds)"),
        ('if not settings["paused"] and not any(', 'if not self.hours.night_id and not settings["paused"] and not any('),
        ('if last_state != "paused":', 'if last_state != "paused" and (self.active or not self.hours.night_id):'),
        ('time.sleep(0.2 if state != "paused" else 0.5)',
         'time.sleep(0.5 if state == "paused" or self.hours.night_id else 0.2)'),
        ("self.collect(settings)", "self.hours.update(self.active, settings)\n            self.collect(settings)"),
        ('with self.db:\n            write(self.db, "status", s)',
         'self.hours.describe(s, settings)\n        with self.db:\n            write(self.db, "status", s)'),
    ]
    for before, after in hooks:
        if text.count(before) != 1:
            raise ValueError(f"Missing runner hook: {before}")
        text = text.replace(before, after)
    command = cli.read_text().replace("status[key] = settings[key]",
                                      "status[key] = settings[key] or status.get(key)")
    for path, source in ((engine, text), (cli, command)):
        compile(source, str(path), "exec")
    shutil.copyfile(__file__, root / "daily_schedule.py")
    engine.write_text(text)
    cli.write_text(command)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    install(parser.parse_args().run)
