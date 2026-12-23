"""``bench eval``: the eval pass. The bench's three scripted BenchLab solve tasks (benchlab-solve-mb-10, -mb-11,
-ir-01; they call no model), K runs each, at most C at once, through ``agent-env eval run``.

Where things run is AgentEnv's own config, not a flag of ours: a private temporary copy of your
``.agentenv/config.toml`` with three changes, picked with ``AGENT_ENV_CONFIG`` (AgentEnv's way to choose a config
file) and deleted after the run. The run's folder keeps only the three changes (agentenv-config-changes.toml), so
nothing secret from your config lands in the records:

  [sandbox] default = "<the run's stack>"   desktops on that sandbox
  [sandbox] agent_default = "local"         agents on local Docker
  [runner] AgentEnv's LocalRunner, workers = 128

Your own config.toml is never written. The bench's graders name no sandbox, so they would follow ``default``; the run
keeps them on local Docker (``agentenv_run --pin-local``), as if each grader step said ``"sandbox_type": "local"``.

The eval itself is ``<bundle id>/drums-bench-solve`` in AgentEnv's local store (``agent-env eval create``), made from
the three tasks as your store has them. A task your store doesn't have yet is registered first by running the three
once with your own config (``agent-env run . --task ...``), unmeasured.

Each run's folder: agentenv-config-changes.toml, meta.json, eval.log (AgentEnv's output), timing.jsonl (each
provider create and terminate), db.json (AgentEnv's run records and step journal for this run), out/ (AgentEnv's
per-run context, control tokens removed), trials.jsonl and summary.json.

Definitions: pass = AgentEnv's result line says passed or, where that line is no verdict (PASSED up to 0.9.1683 means
the run completed; 0.9.1714 says "graded, no single headline" for several graders), every grader scored 1. Ready = the task's ``env`` step, from the
run's seed record to the env step's record. Failure classes: setup = failed before the scripted solve began (steps env,
sandbox, box, pack, load, arm); infrastructure = failed at or after it, a crashed grader included; graded = the graders scored it below 1."""

from __future__ import annotations

import datetime
import glob
import json
import os
import re
import shutil
import socket
import sqlite3
import subprocess
import sys
import tempfile
import time
from typing import Optional

from drums_agentenv import compat
from drums_agentenv.bench import SOLVE_TASKS
from drums_agentenv.bench.stats import quantile, wilson

EVAL_NAME = "drums-bench-solve"
LOCAL_RUNNER = "agent_env.runner.local_runner:LocalRunner"
SETUP = ["env", "sandbox", "box", "pack", "load", "arm"]
ORDER = SETUP + ["solve", "disarm", "snapshot", "trial", "grade"]


# the config -----------------------------------------------------------------------------------------------------------
def _toml_key(k: str) -> str:
    return k if re.fullmatch(r"[A-Za-z0-9_-]+", k) else json.dumps(k)


def _toml_value(v) -> str:
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, (int, float)):
        return repr(v)
    if isinstance(v, str):
        return json.dumps(v)
    if isinstance(v, (datetime.date, datetime.time)):
        return v.isoformat()
    if isinstance(v, list):
        return "[" + ", ".join(_toml_value(x) for x in v) + "]"
    if isinstance(v, dict):
        return "{ " + ", ".join(f"{_toml_key(k)} = {_toml_value(x)}" for k, x in v.items()) + " }"
    raise TypeError(f"can't write {type(v).__name__} as TOML")


def to_toml(doc: dict, prefix: str = "") -> str:
    """A TOML document for ``doc``: scalars and inline values first, then each table and array of tables."""
    lines, tables = [], []
    for k, v in doc.items():
        if isinstance(v, dict):
            tables.append((k, v))
        elif isinstance(v, list) and v and all(isinstance(x, dict) for x in v):
            tables.append((k, v))
        else:
            lines.append(f"{_toml_key(k)} = {_toml_value(v)}")
    out = "\n".join(lines) + ("\n" if lines else "")
    for k, v in tables:
        name = f"{prefix}.{_toml_key(k)}" if prefix else _toml_key(k)
        if isinstance(v, dict):
            out += f"\n[{name}]\n" + to_toml(v, name)
        else:
            for item in v:
                out += f"\n[[{name}]]\n" + to_toml(item, name)
    return out


def changes(sandbox: str, workers: int) -> dict:
    """What the run changes in the project's config: desktops on ``sandbox``, agents local, AgentEnv's LocalRunner."""
    return {"sandbox": {"default": sandbox, "agent_default": "local"},
            "runner": {"impl": LOCAL_RUNNER, "config": {"workers": workers}}}


def user_config_path(root: str) -> Optional[str]:
    """The config.toml agent-env uses from the bundle's folder: ``AGENT_ENV_CONFIG`` when it is set, else the nearest
    ``.agentenv/config.toml`` walking up."""
    from pathlib import Path

    from agent_env.config.loader import discover_config_path
    found = discover_config_path(Path(root))
    return str(found) if found else None


def derived_config(user_config: Optional[str], sandbox: str, workers: int) -> tuple[dict, str]:
    """(the config, its TOML): the user's config.toml with desktops on ``sandbox``, agents local and AgentEnv's
    LocalRunner with ``workers`` workers. The user's file is only read."""
    import tomllib

    doc: dict = {}
    if user_config and os.path.isfile(user_config):
        with open(user_config, "rb") as f:
            doc = tomllib.load(f)
    sb = dict(doc.get("sandbox") or {})
    sb.update(changes(sandbox, workers)["sandbox"])
    doc["sandbox"] = sb
    doc["runner"] = changes(sandbox, workers)["runner"]
    text = ("# Written by drums-agentenv bench eval for one run: a copy of the project's config.toml with desktops on "
            f"{sandbox!r},\n# agents on local Docker and AgentEnv's LocalRunner with {workers} workers. Not your "
            "config file; safe to delete.\n" + to_toml(doc))
    return doc, text


# the eval -------------------------------------------------------------------------------------------------------------
def _agent_env(args: list[str], cwd: str, log: str, env: Optional[dict] = None) -> int:
    with open(log, "a") as f:
        f.write(f"$ agent-env {' '.join(args)}\n")
        f.flush()
        return subprocess.run([sys.executable, "-c", "from agent_env.cli import cli; cli()", *args], cwd=cwd,
                              stdout=f, stderr=subprocess.STDOUT, env=env).returncode


def ensure_eval(root: str, bundle_id: str, out: str, say=print) -> str:
    """``<bundle id>/drums-bench-solve`` in AgentEnv's local store, made from the three tasks. Registers the tasks with
    one unmeasured local run first when the store doesn't have them. Returns the eval id."""
    eval_id = f"{bundle_id}/{EVAL_NAME}"
    refs = os.path.join(out, "eval-tasks.json")
    with open(refs, "w") as f:
        json.dump([{"task_id": f"{bundle_id}/{t}"} for t in SOLVE_TASKS], f, indent=1)
    log = os.path.join(out, "prepare.log")
    if _agent_env(["eval", "create", "--id", eval_id, refs], root, log) == 0:
        return eval_id
    say("  The three tasks aren't in AgentEnv's store yet: running each once with your own config to register them "
        "(not measured; a few minutes the first time)")
    run = ["run", "."] + [x for t in SOLVE_TASKS for x in ("--task", t)]
    if _agent_env(run, root, log) != 0:
        raise SystemExit(f"Registering the tasks failed; see {log}")
    if _agent_env(["eval", "create", "--id", eval_id, refs], root, log) != 0:
        raise SystemExit(f"agent-env eval create failed; see {log}")
    return eval_id


# one run --------------------------------------------------------------------------------------------------------------
def _ts(s: str) -> float:
    return datetime.datetime.fromisoformat(s.replace("Z", "+00:00")).timestamp()


def _containers() -> Optional[int]:
    try:
        r = subprocess.run(["docker", "ps", "-q"], capture_output=True, text=True, timeout=30)
        return len(r.stdout.split()) if r.returncode == 0 else None
    except (OSError, subprocess.SubprocessError):
        return None


def _mem_available_mib() -> Optional[int]:
    try:
        with open("/proc/meminfo") as f:
            return int(next(line for line in f if line.startswith("MemAvailable")).split()[1]) // 1024
    except (OSError, StopIteration, ValueError):
        return None


def _local_db() -> str:
    try:
        from agent_env.config.paths import state_root
        root = str(state_root())
    except Exception:  # noqa: BLE001
        root = os.path.join(os.path.expanduser("~"), ".local", "state", "agent-env")
    return os.path.join(root, "document_store", "local.db")


def collect_db(t_start: float, task_ids: set[str]) -> dict:
    """AgentEnv's run records created since ``t_start`` for the eval's tasks, and their step journal."""
    path = _local_db()
    out = {"store": path, "runs": [], "journal": []}
    try:
        c = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
        runs = [json.loads(r[0]) for r in c.execute("select doc from docs_runs")]
        runs = [r for r in runs if r.get("created_at_utc") and _ts(r["created_at_utc"]) >= t_start - 1
                and str(r.get("task_id", "")) in task_ids]
        ids = {r["instance_id"] for r in runs}
        jr = [json.loads(r[0]) for r in c.execute("select doc from docs_task_step_journal")]
        out["runs"] = runs
        out["journal"] = [{k: v for k, v in j.items() if k != "ops"} for j in jr if j.get("instance_id") in ids]
    except Exception as e:  # noqa: BLE001 - the table says the store wasn't read; pass counts still come from eval.log
        out["error"] = f"{type(e).__name__}: {e}"
    return out


def strip_tokens(out_dir: str) -> None:
    """AgentEnv's per-run context names each deploy's control token; remove it before anything leaves this machine."""
    for f in glob.glob(os.path.join(out_dir, "*.json")):
        try:
            with open(f) as fh:
                d = json.load(fh)
        except (OSError, json.JSONDecodeError):
            continue
        for e in d.get("deployed_envs", []) or []:
            if isinstance(e, dict):
                e.pop("control_token", None)
        with open(f, "w") as fh:
            json.dump(d, fh)


def run_once(a, root: str, eval_id: str, config_text: str, out: str) -> dict:
    """One measured run into ``out`` (created; must not exist)."""
    os.makedirs(out, exist_ok=False)
    with open(os.path.join(out, "agentenv-config-changes.toml"), "w") as f:
        f.write("# This run used the project's .agentenv/config.toml with these settings changed (a temporary copy, "
                "chosen with AGENT_ENV_CONFIG and deleted after the run):\n" + to_toml(changes(a.env_sandbox,
                                                                                               a.workers)))
    tmp = tempfile.mkdtemp(prefix="drums-bench-")          # mode 700: the copy may hold what your config holds
    cfg = os.path.join(tmp, "config.toml")
    fd = os.open(cfg, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "w") as f:
        f.write(config_text)
    meta = {"label": os.path.basename(out), "eval_id": eval_id, "k": a.k, "concurrency": a.concurrency,
            "workers": a.workers, "env_sandbox": a.env_sandbox, "host": socket.gethostname(), "bundle": root,
            "containers_before": _containers(), "mem_available_mib_before": _mem_available_mib(),
            "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "t_start": time.time()}
    env = {**os.environ, "AGENT_ENV_CONFIG": cfg}
    args = [sys.executable, "-m", "drums_agentenv.bench.agentenv_run", os.path.join(out, "timing.jsonl"), "--pin-local",
            "--", "eval", "run", "--id", eval_id, "--k", str(a.k), "--max-concurrency", str(a.concurrency),
            "--output-dir", os.path.join(out, "out")]
    try:
        with open(os.path.join(out, "eval.log"), "w") as log:
            rc = subprocess.run(args, cwd=root, env=env, stdout=log, stderr=subprocess.STDOUT).returncode
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    meta["t_end"] = time.time()
    meta["ended_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    meta["rc"] = rc
    meta["wall_s"] = round(meta["t_end"] - meta["t_start"], 2)
    time.sleep(5)
    meta["containers_after"] = _containers()
    bundle_id = eval_id.rsplit("/", 1)[0]
    db = collect_db(meta["t_start"], {f"{bundle_id}/{t}" for t in SOLVE_TASKS})
    meta["runs_recorded"] = len(db["runs"])
    for name, doc in (("meta.json", meta), ("db.json", db)):
        with open(os.path.join(out, name), "w") as f:
            json.dump(doc, f, indent=1 if name == "meta.json" else None)
    strip_tokens(os.path.join(out, "out"))
    s = analyze(out)
    with open(os.path.join(out, "trials.jsonl"), "w") as f:
        for rec in s.pop("trials_detail"):
            f.write(json.dumps(rec) + "\n")
    with open(os.path.join(out, "summary.json"), "w") as f:
        json.dump(s, f, indent=1)
    return s


# analysis -------------------------------------------------------------------------------------------------------------
RESULT = re.compile(r"^[ \t]+\[(\S+?)(?: run (\d+))?\] (\S.*)$", re.M)
SCORE = re.compile(r"^\[(\S+?)(?: run (\d+))?\] score \(verifier_id=([^)]*)\): (\S+)$", re.M)
TOTAL = re.compile(r"^(?:All (\d+) runs completed!|\d+/(\d+) runs completed, )", re.M)


def results(log: str) -> tuple[int, int]:
    """(trials, passed) from ``agent-env eval run``'s output. Its closing line gives the runs ("All N runs completed!"
    or "S/N runs completed, F/N failed."); its indented result lines give each run's result: "PASSED" up to 0.9.1683,
    "passed (grade: 1)" from 0.9.1714, and no " run N" with --k 1. Without a closing line, the result lines count."""
    lines = RESULT.findall(log)
    passed = verdicts(log).count("passed")
    totals = TOTAL.findall(log)
    return (int(next(x for x in totals[-1] if x)) if totals else len(lines)), passed


def verdicts(log: str) -> list[str]:
    """passed, failed (graded, didn't pass), infra (no grade) or unknown (can't be read) for each result line. "PASSED" (up to 0.9.1683: the run
    completed) and "graded, no single headline" (0.9.1714: several graders) say nothing of the grade, so the graders'
    own score lines decide; a "PASSED" with no score line stays passed."""
    scores: dict[tuple[str, str], dict[str, str]] = {}
    for task, run, vid, score in SCORE.findall(log):
        scores.setdefault((task, run), {})[vid] = score
    out = []
    for task, run, text in RESULT.findall(log):
        got = scores.get((task, run))
        if compat.grader_crashed(text):
            out.append("infra")
        elif re.match(r"graded\b", text) or (got and re.match(r"PASSED\b", text)):
            out.append(compat.scores_verdict(got))
        else:
            out.append("passed" if re.match(r"(PASSED|passed)\b", text) else
                       "failed" if re.match(r"(below threshold|scored below 1)\b", text) else "infra")
    return out


def analyze(d: str) -> dict:
    """One run's numbers, from its raw files only."""
    with open(os.path.join(d, "meta.json")) as f:
        meta = json.load(f)
    with open(os.path.join(d, "eval.log"), errors="replace") as f:
        log = f.read()
    n, passed = results(log)
    with open(os.path.join(d, "db.json")) as f:
        db = json.load(f)
    runs = db.get("runs", [])
    jr: dict = {}
    for j in db.get("journal", []):
        jr.setdefault(j["instance_id"], {})[j["step_id"]] = j
    ready, trials = [], []
    for r in runs:
        steps = jr.get(r["instance_id"], {})
        if "__seed__" in steps and "env" in steps and steps["env"]["status"] == "success":
            ready.append(_ts(steps["env"]["recorded_at"]) - _ts(steps["__seed__"]["recorded_at"]))
        bad = [s for s, j in steps.items() if j["status"] not in ("success", "seed")]
        rec = {"instance": r["instance_id"], "task": r.get("task_id"), "error": (r.get("error") or "")[:300]}
        if r.get("error") or bad:
            first = min(bad, key=lambda s: ORDER.index(s) if s in ORDER else 99) if bad else None
            if first is None:
                done = [s for s in ORDER if s in steps and steps[s]["status"] == "success"]
                first = next((s for s in ORDER if s not in done), "?")
            # a grade step that failed crashed or timed out: these graders score a miss 0 and end normally
            rec["fail"] = "setup" if first in SETUP else "infrastructure"
            rec["failing_step"] = first
        trials.append(rec)
    tl = []
    if os.path.exists(os.path.join(d, "timing.jsonl")):
        with open(os.path.join(d, "timing.jsonl")) as f:
            tl = [json.loads(x) for x in f if x.strip()]
    desktop_ids = set()
    for f in glob.glob(os.path.join(d, "out", "*.json")):
        try:
            with open(f) as fh:
                o = json.load(fh)
        except (OSError, json.JSONDecodeError):
            continue
        for e in o.get("deployed_envs", []) or []:
            if isinstance(e, dict) and e.get("sandbox_id"):
                desktop_ids.add(e["sandbox_id"])
    creates = {x["sandbox_id"]: x for x in tl if x["ev"] == "create_container" and x["ok"]}
    terms: dict = {}
    for x in tl:
        if x["ev"] == "terminate":
            terms.setdefault(x["sandbox_id"], []).append(x)
    hours = 0.0
    for s in desktop_ids & set(creates):
        if terms.get(s):
            hours += (max(x["t1"] for x in terms[s]) - creates[s]["t0"]) / 3600
    trial_s = [_ts(r["finished_at_utc"]) - _ts(r["started_at_utc"]) for r in runs
               if r.get("finished_at_utc") and r.get("started_at_utc")]
    fails: dict[str, int] = {}
    for t in trials:
        if "fail" in t:
            fails[t["fail"]] = fails.get(t["fail"], 0) + 1
    if missed := verdicts(log).count("failed"):
        fails["graded"] = missed
    if unread := verdicts(log).count("unknown"):
        fails["couldn't read the result"] = unread
    lo, hi = wilson(passed, n)
    return {"run": meta.get("label"), "env_sandbox": meta.get("env_sandbox"), "host": meta.get("host"),
            "started_utc": meta.get("started_utc"), "ended_utc": meta.get("ended_utc"), "k": meta.get("k"),
            "concurrency": meta.get("concurrency"), "workers": meta.get("workers"), "rc": meta.get("rc"),
            "wall_s": meta.get("wall_s"), "trials": n, "passed": passed,
            "pass_rate": round(passed / n, 4) if n else None, "wilson95": [lo, hi],
            "runs_recorded": len(runs), "failures": fails,
            "store_error": db.get("error"),
            "ready_s_p50": quantile(ready, .5), "ready_s_p95": quantile(ready, .95),
            "trial_s_p50": quantile(trial_s, .5), "trial_s_p95": quantile(trial_s, .95),
            "desktops": len(desktop_ids), "desktops_not_terminated": sum(1 for s in desktop_ids if s in creates and
                                                                         not terms.get(s)),
            "desktop_hours": round(hours, 3),
            "containers_before_after": [meta.get("containers_before"), meta.get("containers_after")],
            "trials_detail": trials}
