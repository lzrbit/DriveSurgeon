#!/usr/bin/env python3
"""Codex credits guard for wsp-drive (v3, 2026-11-15). Standing rule: never spend purchased Codex credits.

On 2026-11-14 the weekly usage window ran out in the middle of two sessions and about 110 credits were spent, because
the balance was read only before each launch. Every Codex session of this project goes through this guard:

    credits_guard.py check                      exit 0: safe to start a Codex session; exit 3: refuse (reason printed)
    credits_guard.py watch --pid PID --run DIR  per-run watcher (new_run.sh starts it in its own process group). PID is
                                                the agent's group leader (new_run.sh's supervisor, see SUPERVISOR below).
                                                Stops the whole group as soon as credits would be or are being spent, or
                                                when the usage data cannot be verified; stopping the watcher stops the
                                                agent too, and if the watcher dies the supervisor kills the agent group
    credits_guard.py pids --run DIR             pids of codex processes of a run (seal_run.sh uses it)
    credits_guard.py status                     what the guard reads right now

Data: Codex writes one token_count event per model response to $CODEX_HOME/sessions/YYYY/MM/DD/rollout-*.jsonl, with
payload.rate_limits = {primary/secondary: {used_percent, window_minutes, resets_at (epoch s)}, credits: {balance}}.
Limits are per account, so every live session of the account counts (ours or the PI's own).
Within one window and one session file the balance never rises; readings across files lag. A balance fall therefore
counts only between two readings of the same file that are <= 15 min apart and belong to the current window.
Known limits: usage on another device shows up here only with our agent's first response; after an early reset of the
window the last reading stays at 100% until someone uses Codex again, so check refuses (safe direction) until then.
Unverified stops (no data, stale data, guard errors, guard signalled) leave HOLD: check refuses until a person removes it.

v3.1 (2026-11-16 22:30): the PI allowed credits ("codex套餐用完可以用credit"). If ALLOW (JSON {"floor": balance, ...})
exists, an exhausted window and falling credits no longer stop or refuse a session; instead check refuses and watch
stops the agent once a reading shows the balance below the floor. Without a balance reading the old rules apply.
An unreadable ALLOW file counts as absent (old rules). Delete ALLOW to return to "never spend credits".
"""
import argparse
import json
import os
import signal
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

QUOTA_STOP = 100.0       # a window at 100%: further usage draws on purchased credits
NEAR = 99.0              # last reading this high and the next one lacks used%: treat as exhausted
TAIL_BYTES = 1 << 20     # account-level scan reads only the last 1 MB of each session file
LIVE_FILES = 10          # newest live session files used for the account-level reading
USED_RECENT_S = 900      # used% = max over the current window's readings from the last 15 min
FALL_GAP_S = 900         # two readings further apart than this are not compared
SAME_WINDOW_S = 600      # resets_at of one window jitters by 1-3 s
FALL_WINDOW_S = 3600     # a fall this recent means credits are being spent on the account
NO_DATA_S = 180          # agent running this long without a valid usage record of its own -> stop (unverified)
STALE_S = 400            # agent's log written since, but its newest valid usage record older than this -> stop
QUIET_S = 600            # agent alive but its own log not written for this long -> stop (unverified)
ERRORS_MAX = 3           # consecutive failures of the check itself -> stop (unverified)
EVERY_S = 10
TERM_WAIT_S, KILL_WAIT_S = 60, 30
HOLD = Path(os.environ.get("WSPAD_GUARD_HOLD") or Path.home() / "wspad_runs" / "_lanes" / "CREDITS_GUARD_HOLD")  # env: tests only
ALLOW = Path(os.environ.get("WSPAD_GUARD_ALLOW") or Path.home() / "wspad_runs" / "_lanes" / "CREDITS_ALLOWED.json")  # env: tests only


def credit_floor():
    """Balance floor if the PI allowed spending credits (ALLOW file), else None."""
    try:
        f = float(json.loads(ALLOW.read_text())["floor"])
        return f if f > 0 else None
    except (OSError, ValueError, KeyError, TypeError):
        return None

# Agent supervisor (perl), used by new_run.sh as the agent's process-group leader:
#   perl -e "$SUPERVISOR" <watcher pid file> codex <args...>
# It waits (<= 30 s) for the watcher to write its pid, starts codex, and kills its whole group if the watcher vanishes.
SUPERVISOR = r'''use POSIX ":sys_wait_h"; setpgrp(0, 0); my $go = shift @ARGV; my $w = 0;
for (1 .. 60) { if (open(my $f, "<", $go)) { my $l = <$f>; close $f; if (defined $l && $l =~ /^(\d+)/) { $w = $1; last } }
  select(undef, undef, undef, 0.5) }
die "credits watcher not running; codex not started\n" unless $w && kill(0, $w);
my $c = fork(); die "fork: $!\n" unless defined $c;
if ($c == 0) { exec @ARGV or die "exec: $!\n" }
$SIG{TERM} = $SIG{INT} = $SIG{HUP} = sub { kill "TERM", -$$ };
while (1) { my $r = waitpid($c, WNOHANG); exit($? >> 8) if $r == $c;
  unless (kill 0, $w) { kill "KILL", -$$; exit 9 } select(undef, undef, undef, 2) }'''


class Signalled(Exception):
    pass


def now():
    return time.time()


def stamp():
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def codex_home():
    return Path(os.environ.get("CODEX_HOME") or Path.home() / ".codex")


def epoch(ts):
    for fmt in ("%Y-%m-%dT%H:%M:%S.%f%z", "%Y-%m-%dT%H:%M:%S%z"):
        try:
            return datetime.strptime(ts.replace("Z", "+0000"), fmt).timestamp()
        except (AttributeError, ValueError):
            continue
    return None


def find_rl(obj):
    stack = [obj]
    while stack:
        o = stack.pop()
        if isinstance(o, dict):
            rl = o.get("rate_limits")
            if isinstance(rl, dict):
                return rl
            stack.extend(v for v in o.values() if isinstance(v, (dict, list)))
        elif isinstance(o, list):
            stack.extend(o)
    return None


def parse_rl(rl, t_now=None):
    """{'used': highest used% of windows still running (0.0 if every window shown has reset since; None if no window),
    'window': latest resets_at shown (also when past), 'bal': float|None, 'reached': flag}."""
    t_now = now() if t_now is None else t_now
    used, window, any_window = None, None, False
    for name in ("primary", "secondary"):
        w = rl.get(name)
        if not isinstance(w, dict):
            continue
        try:
            u = float(w.get("used_percent"))
        except (TypeError, ValueError):
            continue
        any_window = True
        try:
            r = float(w.get("resets_at")) if w.get("resets_at") is not None else None
        except (TypeError, ValueError):
            r = None
        if r is not None:
            window = r if window is None else max(window, r)
            if t_now >= r:
                continue                  # this window has reset since the reading
        used = u if used is None else max(used, u)
    if used is None and any_window:
        used = 0.0                        # every window shown has reset: a fresh window
    bal = None
    c = rl.get("credits")
    if isinstance(c, dict):
        try:
            bal = float(c.get("balance"))
        except (TypeError, ValueError):
            bal = None
    reached = bool(rl.get("rate_limit_reached_type")) or bool(rl.get("spend_control_reached"))
    if reached:
        used = max(used or 0.0, QUOTA_STOP)
    return {"used": used, "bal": bal, "window": window, "reached": reached}


def valid(p):
    return p["used"] is not None or p["bal"] is not None


class Reader:
    """Incremental reader of one session file: new_records() -> [(epoch, parsed)] for rate_limits records."""
    def __init__(self, path, tail=None):
        self.path, self.pos, self.rest, self.tail = Path(path), None, b"", tail

    def new_records(self, t_now=None):
        out = []
        with open(self.path, "rb") as f:
            size = f.seek(0, 2)
            skip_partial = False
            if self.pos is None:
                self.pos = max(0, size - self.tail) if self.tail else 0
                skip_partial = self.pos > 0
            if size < self.pos:
                self.pos, self.rest = 0, b""
            f.seek(self.pos)
            data = self.rest + f.read()
            self.pos = f.tell()
        lines = data.split(b"\n")
        self.rest = lines.pop()
        if skip_partial and lines:
            lines = lines[1:]
        for raw in lines:
            if b'"rate_limits"' not in raw:
                continue
            try:
                d = json.loads(raw)
            except ValueError:
                continue
            rl = find_rl(d)
            if rl is not None:
                out.append((epoch(d.get("timestamp")), parse_rl(rl, t_now)))
        return out


def mtime(f):
    try:
        return f.stat().st_mtime
    except OSError:
        return 0.0


def live_files(n=LIVE_FILES):
    root = codex_home() / "sessions"
    if not root.exists():
        return []
    return sorted(root.glob("**/rollout-*.jsonl"), key=mtime, reverse=True)[:n]


def same_window(a, b):
    return a is not None and b is not None and abs(a - b) < SAME_WINDOW_S


def account_state(t_now=None):
    """{'used': account used% now (None if unknown), 'newest': newest valid reading (t, parsed, file) or None,
    'window': current window's resets_at, 'falls': [(t, before, after, file)], 'readings': count}."""
    t_now = now() if t_now is None else t_now
    per_file, readings = [], []
    for f in live_files():
        try:
            recs = [(t, p) for t, p in Reader(f, tail=TAIL_BYTES).new_records(t_now) if t is not None and valid(p)]
        except OSError:
            continue
        per_file.append((f, recs))
        readings += [(t, p, f) for t, p in recs]
    windows = [p["window"] for _, p, _ in readings if p["window"] is not None]
    cur = max(windows) if windows else None
    newest = max(readings, key=lambda r: r[0]) if readings else None
    used = None
    recent = [p["used"] for t, p, _ in readings if p["used"] is not None and t >= t_now - USED_RECENT_S
              and (cur is None or p["window"] is None or same_window(p["window"], cur))]
    if recent:
        used = max(recent)
    elif newest is not None and newest[1]["used"] is not None:
        used = newest[1]["used"]
    falls = []
    for f, recs in per_file:
        prev = None
        for t, p in recs:
            if p["bal"] is None:
                continue
            if prev is not None and p["bal"] < prev[1] - 0.01 and t - prev[0] <= FALL_GAP_S and t_now - t < FALL_WINDOW_S:
                both_known = p["window"] is not None and prev[2] is not None
                if not both_known or (same_window(p["window"], prev[2]) and same_window(p["window"], cur)
                                      and t_now < p["window"]):
                    falls.append((t, prev[1], p["bal"], f))
            prev = (t, p["bal"], p["window"])
    return {"used": used, "newest": newest, "window": cur, "falls": falls, "readings": len(readings)}


def account_reason(t_now=None):
    """Why no Codex session may run right now (credits would be or are being spent), else None."""
    t_now = now() if t_now is None else t_now
    s = account_state(t_now)
    floor = credit_floor()
    if floor is not None and s["newest"] is not None and s["newest"][1]["bal"] is not None:
        bal = s["newest"][1]["bal"]
        return f"credit balance {bal} is below the allowed floor {floor}" if bal < floor else None
    if s["falls"]:
        t, a, b, f = s["falls"][-1]
        return f"credits are falling on this account ({a} -> {b} at {datetime.fromtimestamp(t):%m-%d %H:%M}, {f.name})"
    if s["used"] is not None and s["used"] >= QUOTA_STOP:
        age = (t_now - s["newest"][0]) / 60 if s["newest"] else float("nan")
        when = f"; resets {datetime.fromtimestamp(s['window']):%m-%d %H:%M}" if s["window"] else ""
        return f"weekly window exhausted ({s['used']:.0f}%, newest reading {age:.0f} min old{when})"
    return None


def check_reason():
    if HOLD.exists():
        try:
            what = HOLD.read_text().strip()
        except OSError:
            what = "?"
        return f"guard hold after an unverified stop ({what}); delete {HOLD} after checking"
    reason = account_reason()
    if reason:
        return reason
    s = account_state()
    if s["readings"] == 0 and any(now() - mtime(f) < 6 * 3600 for f in live_files()):
        return "recent session logs exist but none has a readable usage record (has the log format changed?)"
    return None


def check():
    reason = check_reason()
    if reason:
        print(f"credits guard: refuse to start a Codex session: {reason}")
        return 3
    s = account_state()
    if s["newest"] is None or now() - s["newest"][0] > 6 * 3600:
        print("credits guard: warning: no usage record from the last 6 h on this Mac; usage elsewhere is seen only "
              "with the agent's first response (the watcher then stops it if the window is exhausted)")
    else:
        print(f"credits guard: ok ({s['used']:.0f}% of the window used, balance {s['newest'][1]['bal']})")
    return 0


# ---------- processes ----------

def ps_lines():
    r = subprocess.run(["ps", "-A", "-o", "pid=,pgid=,command="], capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(f"ps failed: {r.stderr.strip()[:200]}")
    return r.stdout.splitlines()


def codex_procs(run, lines=None):
    """pids of codex processes (npm wrapper or native binary) whose -C/--cd argument is exactly this run's workspace."""
    ws = str(Path(run) / "workspace")
    out = []
    for line in ps_lines() if lines is None else lines:
        parts = line.split(None, 2)
        if len(parts) < 3 or not parts[0].isdigit():
            continue
        toks = parts[2].split()
        prog = toks[:2]
        is_codex = any(t == "codex" or t.endswith("/codex") or t.endswith("/codex.js") for t in prog)
        if not is_codex:
            continue
        if any(toks[i] in ("-C", "--cd") and toks[i + 1] == ws for i in range(len(toks) - 1)):
            out.append(int(parts[0]))
    return [p for p in out if p != os.getpid()]


def group_alive(pgid):
    """True while the group has a member that is not a zombie. The signal probe needs no fork; only when it says the
    group exists is ps asked whether every member is a zombie (if ps cannot run, the group counts as alive)."""
    try:
        os.killpg(pgid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        pass                              # macOS also says EPERM for a group whose members are all zombies
    try:
        r = subprocess.run(["ps", "-A", "-o", "pgid=,stat="], capture_output=True, text=True)
        if r.returncode != 0:
            return True
        return any(l.split()[0] == str(pgid) and not l.split()[1].startswith("Z")
                   for l in r.stdout.splitlines() if len(l.split()) == 2)
    except Exception:
        return True


def cmdline(pid):
    r = subprocess.run(["ps", "-o", "command=", "-p", str(pid)], capture_output=True, text=True)
    return r.stdout.strip()


def safe_log(log, msg):
    try:
        log(msg)
    except Exception:
        pass


def hold(reason):
    try:
        HOLD.parent.mkdir(parents=True, exist_ok=True)
        HOLD.write_text(f"{stamp()} {reason}\n")
    except OSError:
        pass


def stop_run(pgid, run, reason, log=print, marker=True, unverified=False):
    """Stop the agent group `pgid` (fork-free signals) and any codex process still naming the run's workspace.
    Returns True when nothing of it is left."""
    run = Path(run)
    if marker:
        try:
            (run / "STOPPED_BY_GUARD").write_text(f"{stamp()} {reason}\n")
        except OSError:
            pass
    if unverified:
        hold(f"{run.name}: {reason}")

    def strays():
        try:
            return codex_procs(run)
        except Exception:
            return None                   # unknown (ps failed): not counted as gone

    for sig, wait in ((signal.SIGTERM, TERM_WAIT_S), (signal.SIGKILL, KILL_WAIT_S)):
        try:
            os.killpg(pgid, sig)
        except OSError:
            pass
        for p in strays() or []:
            try:
                os.kill(p, sig)
            except OSError:
                pass
        t0 = now()
        while now() - t0 < wait:
            if not group_alive(pgid) and strays() == []:
                safe_log(log, f"{stamp()} stopped the agent ({reason}) with {sig.name}")
                return True
            time.sleep(1)
    safe_log(log, f"{stamp()} WARNING: agent processes still alive after SIGKILL: group {pgid} "
                  f"alive={group_alive(pgid)}, codex pids={strays()}")
    try:
        (run / "GUARD_KILL_FAILED").write_text(f"{stamp()} group {pgid}\n")
    except OSError:
        pass
    return False


def own_session_file(run, since):
    ws = str(Path(run) / "workspace").encode()
    root = codex_home() / "sessions"
    if not root.exists():
        return None
    for f in sorted(root.glob("**/rollout-*.jsonl"), key=mtime, reverse=True)[:50]:
        if mtime(f) < since - 120:
            break
        # 2026-11-23: only a log written after the watcher started (codex starts after it, and a resumed session
        # appends to its old log), so a relaunch in the same workspace path cannot latch onto an aborted run's log
        if mtime(f) < since:
            continue
        try:
            with open(f, "rb") as fh:
                if ws in fh.read(20000):
                    return f
        except OSError:
            continue
    return None


def watch(pid, run, every=EVERY_S, log=print):
    run = Path(run)
    ws = str(run / "workspace")
    for _ in range(50):                   # the supervisor calls setpgrp right after it starts
        try:
            if os.getpgid(pid) == pid:
                break
        except OSError:
            break
        time.sleep(0.1)
    try:
        pgid = os.getpgid(pid)
    except OSError:
        safe_log(log, f"{stamp()} agent pid {pid} is gone before the watcher started; nothing to guard")
        return 0
    cl = cmdline(pid)
    if pgid != pid or "codex" not in cl or f"-C {ws}" not in cl:
        safe_log(log, f"{stamp()} refusing to guard pid {pid}: not a group leader naming {ws} (pgid {pgid}): {cl[:160]!r}")
        return 2

    def on_signal(signum, frame):
        raise Signalled(signal.Signals(signum).name)
    for s in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
        signal.signal(s, on_signal)

    t0 = now()
    try:
        (run / "credits_guard.pid").write_text(f"{os.getpid()}\n")
    except OSError:
        pass
    safe_log(log, f"{stamp()} watching agent pid {pid} (own group {pgid}) for run {run.name}; watcher pid {os.getpid()}")
    own = reader = baseline = last_rec = None
    last_used = None
    last_size, last_growth = None, t0
    errors = gone_rounds = 0
    while True:
        reason, unverified = None, False
        try:
            try:
                procs = codex_procs(run)
                if not group_alive(pgid) and not procs:
                    gone_rounds += 1
                    if gone_rounds >= 2:
                        safe_log(log, f"{stamp()} agent gone; guard exits")
                        return 0
                else:
                    gone_rounds = 0
                if own is None:
                    own = own_session_file(run, t0)
                    if own is not None:
                        reader = Reader(own)
                        safe_log(log, f"{stamp()} agent session log: {own}")
                if reader is not None:
                    size = own.stat().st_size
                    if size != last_size:
                        last_size, last_growth = size, now()
                    for ts, p in reader.new_records():
                        if not valid(p):
                            continue
                        floor = credit_floor()
                        if floor is not None and p["bal"] is not None:
                            if p["bal"] < floor:
                                reason = f"credit balance {p['bal']} is below the allowed floor {floor}"
                            last_rec = ts if ts is not None else last_rec
                            continue
                        if p["bal"] is not None:
                            if baseline is None:
                                baseline = p["bal"]
                                safe_log(log, f"{stamp()} credits baseline {baseline}")
                            elif p["bal"] < baseline - 0.01:
                                reason = f"credits are being consumed by this session ({baseline} -> {p['bal']})"
                        if p["used"] is not None:
                            if p["used"] >= QUOTA_STOP:
                                reason = reason or f"weekly window exhausted ({p['used']:.0f}%) in this session"
                            last_used = p["used"]
                        elif last_used is not None and last_used >= NEAR:
                            reason = reason or f"usage at {last_used:.0f}% and the next reading lacks used% (cannot verify)"
                            unverified = True
                        if ts is not None:
                            last_rec = ts
                    # 2026-11-24: on a resume the reader sees the old records too; count staleness from this watcher's start at the earliest
                    if reason is None and last_rec is not None and mtime(own) - max(last_rec, t0) > STALE_S:
                        reason, unverified = f"no valid usage record for {STALE_S // 60} min while the log keeps growing", True
                    if reason is None and now() - last_growth > QUIET_S:
                        reason, unverified = f"agent alive but its session log silent for {QUIET_S // 60} min", True
                if reason is None and last_rec is None and now() - t0 > NO_DATA_S:
                    reason, unverified = f"no valid usage record of this session after {NO_DATA_S // 60} min", True
                if reason is None:
                    reason = account_reason()
                errors = 0
            except Signalled as s:
                reason, unverified = f"the credits watcher was signalled ({s}); stopping the agent with it", True
            except Exception as e:  # the guard must not die silently
                errors += 1
                safe_log(log, f"{stamp()} guard check failed ({errors}/{ERRORS_MAX}): {e!r}")
                if errors >= ERRORS_MAX:
                    reason, unverified = f"guard check failing repeatedly ({e!r})", True
            if reason:
                safe_log(log, f"{stamp()} STOP: {reason}")
                return 0 if stop_run(pgid, run, reason, log, unverified=unverified) else 1
            time.sleep(every)
        except Signalled as s:              # a signal during sleep or logging
            reason = f"the credits watcher was signalled ({s}); stopping the agent with it"
            safe_log(log, f"{stamp()} STOP: {reason}")
            return 0 if stop_run(pgid, run, reason, log, unverified=True) else 1


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("check")
    sub.add_parser("status")
    sub.add_parser("supervisor")
    p = sub.add_parser("pids")
    p.add_argument("--run", required=True)
    w = sub.add_parser("watch")
    w.add_argument("--pid", type=int, required=True)
    w.add_argument("--run", required=True)
    w.add_argument("--every", type=float, default=EVERY_S)
    a = ap.parse_args()
    if a.cmd == "check":
        return check()
    if a.cmd == "supervisor":
        print(SUPERVISOR)
        return 0
    if a.cmd == "pids":
        print(" ".join(str(x) for x in codex_procs(a.run)))
        return 0
    if a.cmd == "status":
        s = account_state()
        n = s["newest"]
        print(json.dumps({"used_now": s["used"], "window_resets": s["window"] and datetime.fromtimestamp(s["window"]).isoformat(),
                          "newest": n and [datetime.fromtimestamp(n[0]).isoformat(), n[1], n[2].name],
                          "falls": [[datetime.fromtimestamp(t).isoformat(), x, y, f.name] for t, x, y, f in s["falls"]],
                          "hold": HOLD.read_text().strip() if HOLD.exists() else None,
                          "check": check_reason()}, default=str, indent=1))
        return 0
    return watch(a.pid, a.run, a.every, log=lambda m: print(m, flush=True))


if __name__ == "__main__":
    sys.exit(main())
