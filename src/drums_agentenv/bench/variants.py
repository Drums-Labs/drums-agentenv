"""``bench variants``: IR-01 (seed 517139, foreground) taken to a mid-task state by its first K = 4 scripted steps, then
the 16 variations in variations.json (written before any run), each checked by the task's own verifier. IR-01's values
(name, email, team, seats, resource) come from your copy of the bundle's task pack, not from this package (``load``).

  --arm scratch    16 fresh desktops, each: deploy, K steps, its variation
  --arm fork       one desktop: deploy, K steps, fork into 16; each child: its variation (a provider that can fork)

Every desktop is deployed through AgentEnv's env API on the chosen sandbox and driven through its driver's MCP
endpoint. After its variation a desktop's BenchLab files are read through the data plane and the desktop is deleted;
the verifier (trycua's probes/IR-01/evaluate.py, exactly as the bench's grade.py runs it) runs in one bench grader
container (the bundle's grader.Dockerfile, no network), started before the clock.

Clock: t0 = the first create request (scratch: all 16 at once; fork: the parent). Wall clock to 16 valid variants =
the last valid verdict - t0, reported only when all 16 are valid. Desktop-minutes = the sum over desktops of (deleted
- created): a scratch desktop from its create request, the fork parent from its create request, a child from the fork
request. Each run writes result.json, variants.jsonl and vNN/{state.json, events.jsonl, result.json}."""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
import subprocess
import sys
import time
import traceback
from importlib import resources

from drums_agentenv.bench import harness
from drums_agentenv.bench.harness import Desktop

TASK_NAME = "benchlab-solve-ir-01"
SEED = 517139
GRADER_IMAGE = "drums-bench-grader:ir01"
TITLE = "BenchLab — irmodal"

#: variations.json as shipped: the 16 variants with a placeholder for each of IR-01's values. The values come from
#: trycua's task pack, which has a licence of its own, so they aren't shipped: ``load`` fills them in from your copy.
TEMPLATE = resources.files("drums_agentenv.bench").joinpath("variations.json").read_text(encoding="utf-8")
#: The variants' structure, until ``load`` gives the values (bench's checks do that before a run starts).
VARS = json.loads(TEMPLATE)
FIELDS = ("name", "email", "team", "seats", "resource")
#: SHA-256 of variations.json as written before any run, values included. ``load`` checks the filled-in file
#: against it, so a run uses exactly those 16 variants.
WRITTEN_SHA256 = "2baa33b70b5aff225ecbedfaa5a7391e3271970014df330c7ba8935e0f52be66"


def task_values(root: str) -> dict:
    """IR-01's values for SEED, from the bundle's own copy of trycua's task pack (its ``derive_irmodal``)."""
    common = os.path.join(root, "artifacts", "taskpack", "probes", "_common")
    if not os.path.isfile(os.path.join(common, "benchlab_common.py")):
        raise harness.BundleError(
            f"{root} has no task pack at artifacts/taskpack, and bench variants needs it: it reads IR-01's values and "
            "runs IR-01's own verifier from there. Run python tools/taskpack.py in the bundle's folder, as its README "
            "says, then run this again.")
    code = ("import json, sys; sys.path.append(sys.argv[1]); import benchlab_common as b; "
            "print(json.dumps(b.derive_irmodal(int(sys.argv[2])), ensure_ascii=False))")
    try:
        p = subprocess.run([sys.executable, "-I", "-c", code, common, str(SEED)], capture_output=True, text=True,
                           timeout=60, check=False)
        values = json.loads(p.stdout) if p.returncode == 0 else None
    except (OSError, subprocess.TimeoutExpired, ValueError) as e:
        raise harness.BundleError(f"the bundle's task pack couldn't give IR-01's values: {e}") from None
    if not isinstance(values, dict) or not all(k in values for k in FIELDS):
        raise harness.BundleError("the bundle's task pack couldn't give IR-01's values: "
                                  f"{(p.stderr.strip() or p.stdout.strip())[-300:]}")
    return values


def render(values: dict) -> str:
    """variations.json with IR-01's values in place of its placeholders."""
    text = TEMPLATE.replace('"{{seats_number}}"', str(int(values["seats"])))
    for k in FIELDS:
        text = text.replace("{{" + k + "}}", json.dumps(str(values[k]), ensure_ascii=False)[1:-1])
    return text


def load(root: str) -> dict:
    """The 16 variants with IR-01's values from the bundle at ``root``, checked to be the ones written before any run."""
    values = task_values(root)
    try:
        text = render(values)
    except (KeyError, TypeError, ValueError) as e:
        raise harness.BundleError(f"the bundle's task pack gave IR-01 values bench variants can't use: {e}") from None
    if hashlib.sha256(text.encode("utf-8")).hexdigest() != WRITTEN_SHA256:
        raise harness.BundleError(
            "this bundle's IR-01 values aren't the ones bench variants was written for, so its 16 variants wouldn't "
            "test the same thing. Use the bundle with the task pack it pins (taskpack.lock.toml).")
    return json.loads(text)


def can_fork(stack: str) -> bool:
    from agent_env.providers import build_sandbox_provider
    return callable(getattr(build_sandbox_provider(stack), "fork_sandbox", None))


def grader_up(root: str, out: str) -> str:
    """The bench's grader image, built from the bundle's own Dockerfile, run with no network, the task pack at
    /grade/trycua (as the task's pack step loads it) and this run's folder at /work."""
    ctx = os.path.join(root, "artifacts", "grader")
    subprocess.run(["docker", "build", "-q", "-t", GRADER_IMAGE, "-f", f"{ctx}/grader.Dockerfile", ctx], check=True,
                   stdout=subprocess.DEVNULL)
    name = f"drums-bench-grader-{int(time.time() * 1000)}"
    subprocess.run(["docker", "run", "-d", "--name", name, "--network", "none",
                    "-v", f"{os.path.join(root, 'artifacts', 'taskpack')}:/grade/trycua:ro", "-v", f"{out}:/work",
                    GRADER_IMAGE, "sleep", "infinity"], check=True, stdout=subprocess.DEVNULL)
    return name


async def verify(grader: str, out: str, vid: str, files: dict[str, bytes]) -> dict:
    """trycua's IR-01 evaluator on this variant's BenchLab state and events: grade.py's _lab, in the grader."""
    d = os.path.join(out, vid)
    os.makedirs(d, exist_ok=True)
    for name in ("state.json", "events.jsonl"):
        with open(os.path.join(d, name), "wb") as f:
            f.write(files.get(f".benchlab/{name}", b""))
    p = await asyncio.create_subprocess_exec(
        "docker", "exec", grader, "python3", "/grade/trycua/probes/IR-01/evaluate.py", "--seed", str(SEED),
        "--state", f"/work/{vid}/state.json", "--events", f"/work/{vid}/events.jsonl",
        "--result", f"/work/{vid}/result.json", stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE)
    _, err = await p.communicate()
    if p.returncode not in (0, 1):
        raise RuntimeError(f"evaluator exit {p.returncode}: {err.decode()[-300:]}")
    # the evaluator runs as the grader's root, as in the bench, and its result file is root's: read it from there
    c = await asyncio.create_subprocess_exec("docker", "exec", grader, "cat", f"/work/{vid}/result.json",
                                             stdout=asyncio.subprocess.PIPE)
    raw, _ = await c.communicate()
    with open(os.path.join(d, "verdict.json"), "wb") as f:
        f.write(raw)
    return json.loads(raw)


async def lab_window(d: Desktop) -> dict:
    return await d.window(lambda w: w["app_name"] == "BenchLab" and w["title"] == TITLE, "BenchLab's window")


async def run_steps(d: Desktop, lab: dict, steps: list) -> None:
    for op, name, *value in steps:
        if op == "set":
            await d.act("set_value", lab, name, value=value[0])
        elif op == "click":
            await d.act("click", lab, name)
        elif op == "answer":
            prompt = await d.window(lambda w: w["pid"] == lab["pid"] and w["title"].startswith("Allow BenchLab"),
                                    "the permission prompt")
            await d.act("click", prompt, name)
        else:
            raise ValueError(op)


async def prefix(d: Desktop) -> dict:
    """The K steps: the bundle's scripted IR-01 solve up to the denied prompt (check_benchlab: bring BenchLab to the
    front, then Name, Email, Next, Don't Allow)."""
    await d.mcp_init()
    lab = await lab_window(d)
    await d.call("bring_to_front", pid=lab["pid"], window_id=lab["window_id"])
    await run_steps(d, lab, VARS["prefix"])
    d.t["prefix_done"] = time.time()
    return lab


def judge(v: dict, result: dict) -> dict:
    failed = sorted(k for k, c in result.get("checks", {}).items() if not c.get("passed"))
    return {"passed": bool(result.get("passed")), "failed": failed,
            "valid": bool(result.get("passed")) == v["passed"] and failed == sorted(v["failed"])}


async def finish(d: Desktop, lab: dict, v: dict, grader: str, out: str, rec: dict) -> None:
    """A variant: its steps, its files read, the desktop deleted, the verifier's verdict."""
    rec["phase"] = "infrastructure"
    try:
        await run_steps(d, lab, v["steps"])
        d.t["variation_done"] = time.time()
        files = await d.app_files("benchlab")
        d.t["data_done"] = time.time()
    finally:
        await d.close_any()
    result = await verify(grader, out, v["id"], files)
    rec.update(judge(v, result))
    rec["t_verdict"] = time.time()


async def scratch(stack: str, env_id: str, params: dict, grader: str, out: str) -> dict:
    recs = {v["id"]: {"id": v["id"], "phase": "setup"} for v in VARS["variations"]}

    async def one(v):
        rec = recs[v["id"]]
        d = Desktop(stack, params, env_id)
        try:
            await d.deploy()
            lab = await prefix(d)
            await finish(d, lab, v, grader, out, rec)
        except Exception as e:
            rec["error"] = f"{type(e).__name__}: {str(e)[:400]}"
            rec["trace"] = traceback.format_exc()[-1500:]
            await d.close_any()
        rec["t"] = dict(d.t)

    t0 = time.time()
    await asyncio.gather(*(one(v) for v in VARS["variations"]))
    return summarize(t0, recs, [recs[k]["t"] for k in recs])


async def fork(stack: str, env_id: str, params: dict, grader: str, out: str) -> dict:
    from agent_env.providers import build_sandbox_provider
    recs = {v["id"]: {"id": v["id"], "phase": "setup"} for v in VARS["variations"]}
    parent = Desktop(stack, params, env_id)
    t0 = time.time()
    lives = []
    try:
        await parent.deploy()
        await prefix(parent)
        provider = build_sandbox_provider(stack)
        t_fork = time.time()
        kids = await provider.fork_sandbox(parent.sandbox, len(VARS["variations"]))
        t_forked = time.time()
        parent.t["fork_req"], parent.t["forked"] = t_fork, t_forked
    finally:
        await parent.close_any()
        lives.append(dict(parent.t))
    if len(kids) != len(VARS["variations"]):
        for k in kids:
            await provider.terminate_sandbox(k.sandbox_id)
        raise RuntimeError(f"fork made {len(kids)} children, not {len(VARS['variations'])}")
    port = next(p for p, u in parent.sandbox_urls.items() if parent.url.startswith(u.rstrip("/")))

    async def one(v, kid):
        rec = recs[v["id"]]
        d = Desktop(stack, params, env_id)
        d.t["create_req"], d.t["ready"] = t_fork, t_forked
        url = kid.tunnel_urls[port]
        d.attach(url, parent.mcp_url.replace(parent.url, url, 1), parent.headers)
        d.close_any = lambda: _kill(provider, kid, d)          # a child is a sandbox of its own, not an env deploy
        try:
            await d.mcp_init()
            lab = await lab_window(d)
            await finish(d, lab, v, grader, out, rec)
        except Exception as e:
            rec["error"] = f"{type(e).__name__}: {str(e)[:400]}"
            rec["trace"] = traceback.format_exc()[-1500:]
            await d.close_any()
        rec["t"] = dict(d.t)

    await asyncio.gather(*(one(v, k) for v, k in zip(VARS["variations"], kids)))
    return summarize(t0, recs, lives + [recs[k]["t"] for k in recs], parent=parent.t)


async def _kill(provider, kid, d: Desktop) -> None:
    if "deleted" in d.t:
        return
    d.t["delete_req"] = time.time()
    try:
        if d.http is not None:
            await d.http.aclose()
    finally:
        await provider.terminate_sandbox(kid.sandbox_id)
        d.t["deleted"] = time.time()


def summarize(t0: float, recs: dict, lives: list[dict], parent: dict | None = None) -> dict:
    valid = [r for r in recs.values() if r.get("valid")]
    minutes = sum((t["deleted"] - t["create_req"]) / 60 for t in lives if "deleted" in t and "create_req" in t)
    out = {"t0": t0, "variants": len(recs), "valid": len(valid),
           "wall_to_16_valid_s": round(max(r["t_verdict"] for r in valid) - t0, 2) if len(valid) == len(recs) else None,
           "desktop_minutes": round(minutes, 3), "desktops": len(lives),
           "deleted_all": all("deleted" in t for t in lives),
           "errors": {k: r["error"] for k, r in recs.items() if "error" in r},
           "invalid": {k: {"passed": r.get("passed"), "failed": r.get("failed")} for k, r in recs.items()
                       if "valid" in r and not r["valid"]},
           "failures": classes(recs),
           "records": recs}
    if parent:
        out["parent"] = parent
    return out


def classes(recs: dict) -> dict[str, int]:
    """Each variant that has no verdict, by where it failed: setup (deploy, the K steps, the fork) or infrastructure
    (its variation, its data read, its delete, the verifier). A wrong verdict is not a failure here; it is invalid."""
    out: dict[str, int] = {}
    for r in recs.values():
        if "error" in r:
            out[r.get("phase", "setup")] = out.get(r.get("phase", "setup"), 0) + 1
    return out


def run_once(a, root: str, env_id: str, out: str) -> dict:
    """One run of the chosen arm into ``out`` (created; must not exist). A run that fails as a whole (the grader or
    the fork parent) is recorded with its error and counted, not dropped."""
    if "{{" in json.dumps(VARS):
        raise RuntimeError("bench variants has no IR-01 values: set VARS = load(bundle) first, as bench's checks do")
    os.makedirs(out, exist_ok=False)
    params = harness.task_env_params(os.path.join(root, "tasks", f"{TASK_NAME}.json"))
    meta = {"arm": a.arm, "stack": a.env_sandbox, "start_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "host": os.uname().nodename, "bundle": root, "env_id": env_id}
    grader = None
    try:
        grader = grader_up(root, out)
        with harness.routing(env_id):
            arm = scratch if a.arm == "scratch" else fork
            result = asyncio.run(arm(a.env_sandbox, env_id, params, grader, out))
    except Exception as e:  # noqa: BLE001 - the run is kept, with why it ended
        result = {"variants": len(VARS["variations"]), "valid": 0, "wall_to_16_valid_s": None, "desktop_minutes": None,
                  "deleted_all": None, "errors": {"run": f"{type(e).__name__}: {str(e)[:400]}"},
                  "trace": traceback.format_exc()[-1500:], "invalid": {},
                  "failures": {"setup": len(VARS["variations"])}, "records": {}}
    finally:
        if grader:
            # the evaluator writes each result.json as the grader's root; hand the run's files back to you, then stop it
            subprocess.run(["docker", "exec", grader, "chown", "-R", f"{os.getuid()}:{os.getgid()}", "/work"],
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            subprocess.run(["docker", "rm", "-f", grader], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    meta["end_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    result = {**meta, **result}
    with open(os.path.join(out, "result.json"), "w") as f:
        json.dump(result, f, indent=1)
    with open(os.path.join(out, "variants.jsonl"), "w") as f:
        for rec in result.get("records", {}).values():
            f.write(json.dumps(rec) + "\n")
    return result
