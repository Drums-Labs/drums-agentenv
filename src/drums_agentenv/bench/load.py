"""``bench load``: a task-synthesis load, an assumed workload (not anyone's real pipeline). Each rollout creates a
desktop for one of the bench's 60 BenchLab trial configs (Bench v2's 60 BenchLab trials' deploy settings, round
robin), waits for ready, does 10 steps of {screenshot, one scripted input action, 3 s pause standing in for model
time}, then deletes it. N rollouts, C at once, through AgentEnv's env API on the chosen sandbox, not the eval
orchestrator.

``--reset-in-place`` is the separate, labelled row: C desktops, each kept for its worker's rollouts and reset in place
(AgentEnv's env reset, the provider's reset) between them.

A step: ``computer_screenshot`` (the whole screen, as a computer-use agent takes it), then ``computer_click`` on the
desktop background at (1700, 950), away from every app window, then the pause. Each run writes rollouts.jsonl (one
line per rollout, as it ends) and summary.json. Failure classes: setup (before ready: deploy or readiness),
infrastructure (after ready: a step, the delete). None is dropped."""

from __future__ import annotations

import asyncio
import json
import os
import time
import traceback

from drums_agentenv.bench import harness
from drums_agentenv.bench.harness import Desktop, quantile

CLICK_AT = (1700, 950)
ROLLOUT_TIMEOUT_S = 900


def configs(root: str) -> list[tuple[str, dict]]:
    """Bench v2's 60 BenchLab trials (evals/bench-v2-trials.txt without the cdb-g* ones), in the file's order, each with
    its deploy_env settings."""
    with open(os.path.join(root, "evals", "bench-v2-trials.txt")) as f:
        names = [line.strip() for line in f if line.strip() and not line.startswith("cdb-g")]
    out = [(n, harness.task_env_params(os.path.join(root, "tasks", f"{n}.json"))) for n in names]
    if len(out) != 60:
        raise harness.BundleError(f"expected 60 BenchLab configs in {root}/evals/bench-v2-trials.txt, found {len(out)}")
    return out


async def steps(d: Desktop, n: int, pause: float) -> None:
    for _ in range(n):
        shot = await d.call("computer_screenshot")
        if not any(c.get("type") == "image" for c in shot.get("content", [])):
            raise RuntimeError("computer_screenshot returned no image")
        await d.call("computer_click", x=CLICK_AT[0], y=CLICK_AT[1])
        await asyncio.sleep(pause)


async def rollout(i: int, cfg: tuple[str, dict], stack: str, env_id: str, nsteps: int, pause: float, log) -> dict:
    name, params = cfg
    rec = {"i": i, "config": name}
    d = Desktop(stack, params, env_id)
    phase = "setup"
    try:
        await asyncio.wait_for(d.deploy(), ROLLOUT_TIMEOUT_S)
        phase = "infrastructure"
        await d.mcp_init()
        await steps(d, nsteps, pause)
        d.t["steps_done"] = time.time()
    except BaseException as e:  # noqa: BLE001 - every failure is recorded and classed
        rec["fail"] = phase
        rec["error"] = f"{type(e).__name__}: {str(e)[:300]}"
        rec["trace"] = traceback.format_exc()[-1200:]
    try:
        await d.close_any()
    except Exception as e:  # noqa: BLE001
        rec.setdefault("fail", "infrastructure")
        rec["delete_error"] = f"{type(e).__name__}: {str(e)[:300]}"
    rec["t"] = d.t
    log.write(json.dumps(rec) + "\n")
    log.flush()
    return rec


async def run_create(cfgs, stack: str, env_id: str, n: int, conc: int, nsteps: int, pause: float, out: str) -> list:
    sem = asyncio.Semaphore(conc)
    with open(os.path.join(out, "rollouts.jsonl"), "a") as log:
        async def one(i):
            async with sem:
                return await rollout(i, cfgs[i % len(cfgs)], stack, env_id, nsteps, pause, log)
        return list(await asyncio.gather(*(one(i) for i in range(n))))


async def run_reset(cfgs, stack: str, env_id: str, n: int, conc: int, nsteps: int, pause: float, out: str) -> list:
    """The labelled reset-in-place row: worker w keeps one desktop of config w mod 60 and does its share of the n
    rollouts on it, resetting it in place (AgentEnv's env reset, the provider's reset) between rollouts. A rollout's
    'ready' is its create (the worker's first) or its reset; its 'deleted' is the end of the next reset or, for the
    worker's last, its delete."""
    log = open(os.path.join(out, "rollouts.jsonl"), "a")
    share = [n // conc + (1 if w < n % conc else 0) for w in range(conc)]

    async def worker(w):
        recs = []
        name, params = cfgs[w % len(cfgs)]
        d = Desktop(stack, params, env_id)
        i0 = sum(share[:w])
        try:
            await asyncio.wait_for(d.deploy(), ROLLOUT_TIMEOUT_S)
        except BaseException as e:  # noqa: BLE001
            for k in range(share[w]):
                rec = {"i": i0 + k, "config": name, "fail": "setup", "error": f"{type(e).__name__}: {str(e)[:300]}",
                       "t": dict(d.t)}
                log.write(json.dumps(rec) + "\n")
                recs.append(rec)
            await d.close_any()
            return recs
        t_start, t_ready = d.t["create_req"], d.t["ready"]
        for k in range(share[w]):
            rec = {"i": i0 + k, "config": name, "worker": w}
            t = {"create_req": t_start, "ready": t_ready}
            try:
                await d.mcp_init()
                await steps(d, nsteps, pause)
                t["steps_done"] = time.time()
                if k < share[w] - 1:
                    t["delete_req"] = time.time()
                    await d.http.aclose()
                    await d.env.reset(d.deployed)
                    t["deleted"] = time.time()
                    d.attach(d.deployed.environment_url, d.deployed.mcp_url, d.deployed.control_headers)
                    t_start, t_ready = t["delete_req"], t["deleted"]
            except BaseException as e:  # noqa: BLE001
                rec["fail"] = "infrastructure"
                rec["error"] = f"{type(e).__name__}: {str(e)[:300]}"
            if k == share[w] - 1 or "fail" in rec:
                await d.close_any()
                t["delete_req"], t["deleted"] = d.t.get("delete_req"), d.t.get("deleted")
            rec["t"] = t
            log.write(json.dumps(rec) + "\n")
            log.flush()
            recs.append(rec)
            if "fail" in rec:
                for j in range(k + 1, share[w]):
                    r2 = {"i": i0 + j, "config": name, "worker": w, "fail": "infrastructure",
                          "error": "worker's desktop lost", "t": {}}
                    log.write(json.dumps(r2) + "\n")
                    recs.append(r2)
                break
        return recs
    try:
        return [r for rs in await asyncio.gather(*(worker(w) for w in range(conc))) for r in rs]
    finally:
        log.close()


def summarize(recs: list[dict], t0: float, t1: float, a) -> dict:
    ok = [r for r in recs if "fail" not in r]
    roll = [r["t"]["deleted"] - r["t"]["create_req"] for r in ok]
    ready = [r["t"]["ready"] - r["t"]["create_req"] for r in recs if "ready" in r.get("t", {})]
    live = [r["t"]["deleted"] - r["t"]["create_req"] for r in recs
            if r.get("t", {}).get("deleted") and r["t"].get("create_req")]
    fails: dict[str, int] = {}
    for r in recs:
        if "fail" in r:
            fails[r["fail"]] = fails.get(r["fail"], 0) + 1
    wall = t1 - t0
    return {"stack": a.env_sandbox, "mode": "reset-in-place" if a.reset_in_place else "create-delete",
            "n": len(recs), "concurrency": a.concurrency, "steps": a.steps, "pause_s": a.pause,
            "wall_s": round(wall, 1), "rollouts_per_hour": round(len(ok) / (wall / 3600), 1),
            "completed": len(ok), "failures": fails,
            "rollout_s_p50": quantile(roll, .5), "rollout_s_p95": quantile(roll, .95),
            "ready_s_p50": quantile(ready, .5), "ready_s_p95": quantile(ready, .95),
            "desktop_hours": round(sum(live) / 3600, 3)}


def run_once(a, root: str, env_id: str, cfgs, out: str) -> dict:
    """One run into ``out`` (created; must not exist): its rollouts.jsonl, summary.json, and the summary."""
    os.makedirs(out, exist_ok=False)
    meta = {"start_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "host": os.uname().nodename,
            "bundle": root, "env_id": env_id}
    t0 = time.time()
    with harness.routing(env_id):
        fn = run_reset if a.reset_in_place else run_create
        recs = asyncio.run(fn(cfgs, a.env_sandbox, env_id, a.n, a.concurrency, a.steps, a.pause, out))
    t1 = time.time()
    s = {**meta, "end_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "t0": t0, "t1": t1,
         **summarize(recs, t0, t1, a)}
    with open(os.path.join(out, "summary.json"), "w") as f:
        json.dump(s, f, indent=1)
    return s
