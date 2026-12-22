"""The ``bench`` commands: their arguments, their runs in rounds, and the one table each prints."""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import time
from dataclasses import dataclass
from typing import Callable, Iterable, Optional

from drums_agentenv import __version__, compat
from drums_agentenv.bench import EVAL, GAP_S, LOAD, RUNS
from drums_agentenv.bench.stats import fmt_mr, fmt_of, fmt_rate

DEFAULTS_NOTE = "The defaults are the bench's standard settings."
#: What ``bench all`` runs, in this order.
COMMANDS = ("eval", "load", "variants")
#: Each command's arms, in the order a stack's rows list them.
ARMS = {"eval": ("eval",), "load": ("fresh", "reset-in-place"), "variants": ("fork", "scratch")}
#: Desktops are reset in place on drums only.
RESET_STACK = "drums"
NO_FORK = "no fork on this stack"
CLASSES = ("setup", "infrastructure", "graded")
#: bench's answer to agent-env's option, where a comma means a fallback chain rather than stacks to compare.
ENV_SANDBOX = ("use --stacks with bench, e.g. --stacks drums,local (--env-sandbox is agent-env's option, where a comma "
               "means a fallback chain)")


@dataclass(frozen=True)
class Unit:
    """One stack and arm of a command: what a round runs once."""
    cmd: str
    stack: str
    arm: str

    @property
    def label(self) -> str:
        """Its folder name after the round: r1-drums-fresh, r2-local-scratch, r1-drums (eval)."""
        safe = re.sub(r"[^A-Za-z0-9_.-]", "_", self.stack)
        return safe if self.cmd == "eval" else f"{safe}-{self.arm}"

    @property
    def name(self) -> str:
        """How the order and the progress lines say it."""
        return self.stack if self.cmd == "eval" else f"{self.stack} {self.arm.replace('-', ' ')}"


def plan(cmd: str, stacks: list[str], arms: Optional[list[str]] = None,
         can_fork: Optional[Callable[[str], bool]] = None) -> tuple[list[Unit], list[Unit], dict[Unit, str]]:
    """A command's units in round 1's order, as (rotating, last, not_run).

    Every arm that applies runs unless ``arms`` names a subset. eval: once per stack. load: fresh desktops on every
    stack, and reset in place on drums, last in every round. variants: fork on a stack that can fork, scratch on every
    stack; a fork on a stack that can't is a row of ``not_run``, not an error."""
    want = set(arms or ARMS[cmd])
    rotating: list[Unit] = []
    last: list[Unit] = []
    not_run: dict[Unit, str] = {}
    for stack in stacks:
        for arm in ARMS[cmd]:
            if arm not in want:
                continue
            u = Unit(cmd, stack, arm)
            if arm == "reset-in-place":
                if stack == RESET_STACK:
                    last.append(u)
            elif arm == "fork" and not (can_fork and can_fork(stack)):
                not_run[u] = NO_FORK
            else:
                rotating.append(u)
    return rotating, last, not_run


def rounds(rotating: list[Unit], last: list[Unit], runs: int) -> list[list[Unit]]:
    """Round r runs round 1's order rotated by r-1; ``last`` (the load's reset in place) ends every round."""
    n = len(rotating)
    return [(rotating[r % n:] + rotating[:r % n] + last) if n else list(last) for r in range(runs)]


class Pacer:
    """``--gap-s`` between any two runs, as ours had; nothing before the first."""

    def __init__(self, gap_s: float):
        self.gap_s, self.ran = gap_s, False

    def wait(self) -> None:
        if self.ran and self.gap_s > 0:
            time.sleep(self.gap_s)
        self.ran = True


# checks before anything starts ----------------------------------------------------------------------------------------
def _names(text: str) -> list[str]:
    names = [x.strip() for x in text.split(",")]
    if any(not x for x in names):
        raise argparse.ArgumentTypeError(f"{text!r} has an empty name; list names with commas, e.g. drums,local")
    return list(dict.fromkeys(names))


def _arms(cmd: str) -> Callable[[str], list[str]]:
    def parse(text: str) -> list[str]:
        names = _names(text)
        bad = [x for x in names if x not in ARMS[cmd]]
        if bad:
            raise argparse.ArgumentTypeError(f"{', '.join(bad)}: bench {cmd}'s arms are {' and '.join(ARMS[cmd])}")
        return names
    return parse


class _EnvSandbox(argparse.Action):
    """``--env-sandbox`` given to bench: refused in one line that points to ``--stacks``, before anything starts."""

    def __call__(self, parser, namespace, values, option_string=None):
        parser.exit(2, f"error: {ENV_SANDBOX}\n")


def stack_problems(stacks: list[str]) -> list[str]:
    """What is wrong with each ``--stacks`` name, in plain words: AgentEnv builds each one's provider, which starts
    nothing."""
    from agent_env.providers import build_sandbox_provider

    problems = []
    for stack in stacks:
        try:
            build_sandbox_provider(stack)
        except Exception as e:  # noqa: BLE001 - AgentEnv's message says what is wrong and which names it knows
            detail = str(e).strip().rstrip(".")
            if isinstance(e, ValueError) and detail.startswith("Unknown sandbox backend"):
                hint = " AgentEnv calls local Docker 'local'." if stack.lower() == "docker" else ""
                problems.append(f"--stacks: AgentEnv has no sandbox named {stack!r}.{hint} ({detail}.)")
            else:
                problems.append(f"--stacks: {stack} can't be used here: {detail}.")
    return problems


def docker_needs(cmds: Iterable[str], stacks: list[str]) -> list[str]:
    """Why these commands need this machine's Docker; empty when they don't."""
    cmds = list(cmds)
    why = []
    if "local" in stacks:
        why.append("--stacks lists local, AgentEnv's local Docker")
    if "eval" in cmds:
        why.append("bench eval runs AgentEnv's agents and graders on local Docker")
    if "variants" in cmds:
        why.append("bench variants checks each variant in the bench's grader container on local Docker")
    return why


def docker_problem(timeout_s: float = 30.0) -> Optional[str]:
    """Why this machine's Docker can't be used, in plain words; None when it answers. AgentEnv's local sandbox drives
    the docker command, so this asks the same command for its server's version."""
    try:
        p = subprocess.run(["docker", "version", "--format", "{{.Server.Version}}"], capture_output=True, text=True,
                           timeout=timeout_s)
    except FileNotFoundError:
        return "the docker command isn't installed"
    except subprocess.TimeoutExpired:
        return f"docker didn't answer within {timeout_s:g} s"
    if p.returncode != 0 or not p.stdout.strip():
        why = next((x.strip() for x in reversed(p.stderr.splitlines()) if x.strip()), f"exit {p.returncode}")
        return f"docker can't reach its daemon: {why[:300]}"
    return None


def _no_fork(stack: str) -> bool:
    return False


def _nothing(cmd: str, arms: Optional[list[str]], not_run: dict[Unit, str]) -> str:
    picked = ",".join(arms or ARMS[cmd])
    if cmd == "load":
        return (f"--arm {picked} leaves nothing to run: desktops reset in place on drums only, and --stacks "
                "doesn't list drums")
    return f"--arm {picked} leaves nothing to run: {', '.join(u.stack for u in not_run)} can't fork a running desktop"


# arguments ------------------------------------------------------------------------------------------------------------
def add_parser(sub) -> None:
    b = sub.add_parser("bench", help="measurements on your machine: all, eval, load, variants",
                       description="Run the bench's measurements on AgentEnv sandboxes: every stack you "
                                   "list, every arm, in rounds, then one table. " + DEFAULTS_NOTE)
    bs = b.add_subparsers(dest="bench_cmd", required=True)

    def common(p):
        p.add_argument("--stacks", type=_names, default="drums", metavar="NAMES",
                       help="the stacks to compare, where the desktops run: AgentEnv sandbox names, comma-separated, "
                            "e.g. drums,local (local is AgentEnv's local Docker), or any your .agentenv/config.toml "
                            "declares. Each one runs and gets its own rows (default: drums)")
        p.add_argument("--env-sandbox", action=_EnvSandbox, nargs="?", default=argparse.SUPPRESS,
                       help=argparse.SUPPRESS)
        p.add_argument("--bundle", default=".", metavar="PATH",
                       help="the Cua Driver Bench bundle folder (default: this folder)")
        p.add_argument("--runs", type=int, default=RUNS,
                       help="rounds: each runs every stack and arm once, round r in round 1's order rotated by r-1; "
                            "tables show median [min-max] over the runs (default 1)")
        p.add_argument("--gap-s", type=float, default=GAP_S, help="pause between runs (default 60 s)")
        p.add_argument("--out", metavar="DIR", help="where the runs' records go (default: ~/drums-bench/<command>-"
                                                    "<stacks>-<time>)")

    def load_opts(p, concurrency: bool = True):
        p.add_argument("--n", type=int, default=LOAD["n"], help=f"rollouts per run (default {LOAD['n']})")
        if concurrency:
            p.add_argument("--concurrency", type=int, default=LOAD["concurrency"],
                           help=f"rollouts at once (default {LOAD['concurrency']})")
        p.add_argument("--steps", type=int, default=LOAD["steps"], help=f"steps per rollout (default {LOAD['steps']})")
        p.add_argument("--pause", type=float, default=LOAD["pause"],
                       help=f"seconds after each step, standing in for model time (default {LOAD['pause']:g})")

    def eval_opts(p, concurrency: bool = True):
        p.add_argument("--k", type=int, default=EVAL["k"], help=f"runs per task (default {EVAL['k']})")
        if concurrency:
            p.add_argument("--concurrency", type=int, default=EVAL["concurrency"],
                           help=f"runs at once (default {EVAL['concurrency']})")
        p.add_argument("--workers", type=int, default=EVAL["workers"],
                       help=f"AgentEnv LocalRunner workers (default {EVAL['workers']})")

    al = bs.add_parser("all", help="eval, then load, then variants, and one table with every row",
                       description="bench eval, then bench load, then bench variants, with the same options and every "
                                   "arm on every stack listed, then one table with every row. "
                                   + DEFAULTS_NOTE)
    common(al)
    al.add_argument("--concurrency", type=int, default=None,
                    help=f"eval runs and load rollouts at once (default {EVAL['concurrency']} for the eval pass, "
                         f"{LOAD['concurrency']} for the load)")
    eval_opts(al, concurrency=False)
    load_opts(al, concurrency=False)

    ev = bs.add_parser("eval", help="the eval pass: the three scripted BenchLab solve tasks through agent-env eval run",
                       description="The bench's three scripted BenchLab solve tasks (no model), K runs each, at most "
                                   "C at once, through agent-env eval run, once per stack listed, with agents and "
                                   "graders on local Docker. Your .agentenv/config.toml is read, never written: each "
                                   "run uses a copy with the sandbox and runner settings (AGENT_ENV_CONFIG). "
                                   + DEFAULTS_NOTE)
    common(ev)
    eval_opts(ev)

    lo = bs.add_parser("load", help="many short rollouts: create a desktop, 10 steps, delete",
                       description="A task-synthesis load (an assumed workload): each rollout creates a desktop for "
                                   "one of the bench's 60 BenchLab configs, waits for ready, does 10 steps of "
                                   "{screenshot, one scripted input, 3 s pause}, then deletes it, on every stack "
                                   "listed. Then the same on drums with one desktop per worker, reset in place "
                                   "between rollouts. " + DEFAULTS_NOTE)
    common(lo)
    load_opts(lo)
    lo.add_argument("--arm", type=_arms("load"), metavar="ARMS",
                    help="only these arms, comma-separated: fresh (a new desktop per rollout, every stack) and "
                         "reset-in-place (one desktop per worker, reset between rollouts, drums only) (default: both)")

    va = bs.add_parser("variants", help="one task state taken to 16 variants, each checked by the task's verifier",
                       description="IR-01 taken to a mid-task state by its first 4 scripted steps, then 16 "
                                   "variations, each checked by the task's own verifier in the bench's grader "
                                   "container (local Docker). fork: one desktop forked into 16, on a stack that can "
                                   "fork, like drums. scratch: 16 fresh desktops, on every stack. Both run by "
                                   "default. " + DEFAULTS_NOTE)
    common(va)
    va.add_argument("--arm", type=_arms("variants"), metavar="ARMS",
                    help="only these arms, comma-separated: fork and scratch (default: both)")


def _out_dir(a) -> str:
    if a.out:
        return os.path.abspath(os.path.expanduser(a.out))
    stamp = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    safe = "-".join(re.sub(r"[^A-Za-z0-9_]", "_", s) for s in a.stacks)
    return os.path.join(os.path.expanduser("~"), "drums-bench", f"{a.bench_cmd}-{safe}-{stamp}")


def _settings(a) -> dict:
    return {k: v for k, v in vars(a).items() if k not in ("cmd", "bench_cmd", "passthrough", "url", "token", "config",
                                                          "out")}


def _command_args(a, cmd: str) -> argparse.Namespace:
    """The options as one command reads them; under bench all, an unset --concurrency is that command's default."""
    ca = argparse.Namespace(**vars(a))
    if getattr(ca, "concurrency", None) is None:
        ca.concurrency = (LOAD if cmd == "load" else EVAL)["concurrency"]
    return ca


def _unit_args(a, u: Unit) -> argparse.Namespace:
    """The settings one unit's run reads: its command's, with its stack and arm."""
    return argparse.Namespace(**{**vars(a), "env_sandbox": u.stack, "arm": u.arm,
                                 "reset_in_place": u.arm == "reset-in-place"})


def _write(path: str, text: str) -> None:
    with open(path, "w") as f:
        f.write(text)


def _write_json(path: str, doc) -> None:
    _write(path, json.dumps(doc, indent=1))


# run ------------------------------------------------------------------------------------------------------------------
def run(a) -> int:
    """``drums-agentenv bench ...``: check everything, print the order, run the rounds, write and print the table."""
    from drums_agentenv.bench import harness

    for name in ("runs", "n", "concurrency", "steps", "k", "workers"):
        value = getattr(a, name, None)
        if value is not None and value < 1:
            print(f"error: --{name} must be at least 1", file=sys.stderr)
            return 2
    if a.gap_s < 0:
        print("error: --gap-s can't be negative", file=sys.stderr)
        return 2
    status, line = compat.agentenv_status(compat.agentenv_version())
    if status in ("missing", "too_old"):
        print(f"error: {line}", file=sys.stderr)
        return 1
    try:
        root = harness.bundle_path(a.bundle)
        harness.id_root(root)
    except harness.BundleError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    out = _out_dir(a)     # before the chdir: a relative --out is relative to where you ran the command
    os.chdir(root)        # AgentEnv finds the project's config (and its sandbox names) from here, as agent-env does
    stacks = a.stacks
    problems = stack_problems(stacks)
    if problems:
        for p in problems:
            print(f"error: {p}", file=sys.stderr)
        return 1
    cmds = list(COMMANDS) if a.bench_cmd == "all" else [a.bench_cmd]
    needs = docker_needs(cmds, stacks)
    why = docker_problem() if needs else None
    if why:
        drop = " Or drop local from --stacks." if needs == docker_needs([], stacks) else ""
        print(f"error: Docker isn't reachable on this machine ({why}), and this run needs it: {'; '.join(needs)}. "
              f"Start Docker, or check that you can run docker ps, then run the command again.{drop}", file=sys.stderr)
        return 1
    forks = _no_fork
    if "variants" in cmds:
        from drums_agentenv.bench import variants
        forks = variants.can_fork
        try:
            variants.VARS = variants.load(root)     # IR-01's values, from the bundle's own task pack
        except harness.BundleError as e:
            print(f"error: {e}", file=sys.stderr)
            return 1
    plans: dict[str, tuple[list[list[Unit]], dict[Unit, str]]] = {}
    for c in cmds:
        arms = getattr(a, "arm", None)
        rotating, last, not_run = plan(c, stacks, arms, forks)
        if not rotating and not last:
            print(f"error: {_nothing(c, arms, not_run)}", file=sys.stderr)
            return 1
        plans[c] = (rounds(rotating, last, a.runs), not_run)

    os.makedirs(out, exist_ok=True)
    print(f"drums-agentenv {__version__} bench {a.bench_cmd}: desktops on {', '.join(stacks)}; bundle {root}")
    if status == "untested":
        print(f"  note: {line}")
    print(f"  records: {out}")
    print(f"  order: {_count(a.runs, 'round')}, {a.gap_s:g} s between runs; round r runs round 1's order rotated by "
          f"r-1" + ("; reset in place stays last" if any(u.arm == "reset-in-place" for c in cmds
                                                          for units in plans[c][0] for u in units) else ""))
    for c in cmds:
        order, not_run = plans[c]
        for r, units in enumerate(order, 1):
            print(f"    {c} round {r}: {', '.join(u.name for u in units)}")
        for u, reason in not_run.items():
            print(f"    {c}: {u.name}: {reason}")
    sys.stdout.flush()
    top = {"command": f"bench {a.bench_cmd}", "drums_agentenv": __version__, "agentenv": compat.agentenv_version(),
           "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "stacks": stacks, "bundle": root,
           "settings": _settings(a),
           "order": {c: [[u.label for u in units] for units in plans[c][0]] for c in cmds},
           "not_run": {c: {u.label: reason for u, reason in plans[c][1].items()} for c in cmds}}
    if a.bench_cmd == "all":
        _write_json(os.path.join(out, "summary.json"), {**top, "commands": {c: os.path.join(out, c) for c in cmds}})

    folders = {c: os.path.join(out, c) if a.bench_cmd == "all" else out for c in cmds}
    runners = {}
    try:
        for c in cmds:          # every check and preparation before the first measured run
            os.makedirs(folders[c], exist_ok=True)
            runners[c] = SETUP[c](_command_args(a, c), root, folders[c])
    except harness.BundleError as e:
        sys.stdout.flush()
        print(f"error: {e}", file=sys.stderr)
        return 1
    pacer = Pacer(a.gap_s)
    done: dict[str, dict[Unit, list[dict]]] = {}
    tables: dict[str, str] = {}
    for c in cmds:
        order, not_run = plans[c]
        ca = _command_args(a, c)
        done[c] = _run_rounds(c, ca, root, folders[c], order, not_run, runners[c], pacer)
        tables[c] = TABLES[c](ca, stacks, done[c], not_run)
        _write(os.path.join(folders[c], "table.md"), tables[c] + "\n")
    if a.bench_cmd == "all":
        table = all_table(a, stacks, done)
        _write(os.path.join(out, "table.md"), table + "\n")
        ended = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        _write_json(os.path.join(out, "summary.json"),
                    {**top, "commands": {c: os.path.join(out, c) for c in cmds}, "ended_utc": ended})
    else:
        table = tables[a.bench_cmd]
    print()
    print(table)
    print(f"\nRecords, summary.json and table.md: {out}")
    return 0


def _run_rounds(c: str, ca, root: str, out: str, order: list[list[Unit]], not_run: dict[Unit, str],
                one: Callable[[Unit, str], dict], pacer: Pacer) -> dict[Unit, list[dict]]:
    """Every round of one command, in order; its summary.json is rewritten after each run."""
    results: dict[Unit, list[dict]] = {}
    summary = {"command": f"bench {c}", "drums_agentenv": __version__, "agentenv": compat.agentenv_version(),
               "stacks": ca.stacks, "bundle": root, "settings": _settings(ca),
               "order": [[u.label for u in units] for units in order],
               "not_run": {u.label: reason for u, reason in not_run.items()}, "runs": []}
    _write_json(os.path.join(out, "summary.json"), summary)
    total, i = sum(len(units) for units in order), 0
    for r, units in enumerate(order, 1):
        for u in units:
            i += 1
            pacer.wait()
            d = os.path.join(out, f"r{r}-{u.label}")
            print(f"  {c} {i}/{total}, round {r}: {u.name} ...", flush=True)
            s = {**one(u, d), "round": r, "unit": u.label, "stack": u.stack, "arm": u.arm, "folder": d}
            results.setdefault(u, []).append(s)
            summary["runs"].append(s)
            _write_json(os.path.join(out, "summary.json"), summary)
            print(f"  {c} {i}/{total}, round {r}: {u.name}: {PROGRESS[c](s)}", flush=True)
    return results


def _setup_load(a, root: str, out: str) -> Callable[[Unit, str], dict]:
    import asyncio

    from drums_agentenv.bench import harness, load

    env_id = harness.desktop_env_id(root)
    with harness.routing(env_id):
        asyncio.run(harness.check_env(env_id))
    cfgs = load.configs(root)
    print(f"  load: {_count(a.n, 'rollout')} per run, {a.concurrency} at once, {a.steps} steps with {a.pause:g} s "
          "pauses", flush=True)
    return lambda u, d: load.run_once(_unit_args(a, u), root, env_id, cfgs, d)


def _setup_variants(a, root: str, out: str) -> Callable[[Unit, str], dict]:
    import asyncio

    from drums_agentenv.bench import harness, variants

    env_id = harness.desktop_env_id(root)
    with harness.routing(env_id):
        asyncio.run(harness.check_env(env_id))
    print("  variants: IR-01 to its 4th step, then 16 variants, each checked by the task's verifier", flush=True)

    def one(u: Unit, d: str) -> dict:
        r = variants.run_once(_unit_args(a, u), root, env_id, d)
        return {k: v for k, v in r.items() if k != "records"}      # each variant's record is in its variants.jsonl
    return one


def _setup_eval(a, root: str, out: str) -> Callable[[Unit, str], dict]:
    from drums_agentenv.bench import evalpass, harness

    bundle_id = harness.id_root(root)
    print(f"  eval: {_count(a.k, 'run')} of each of 3 scripted tasks = {3 * a.k:,} trials per run, {a.concurrency:,} "
          f"at once, {a.workers:,} runner workers")
    base = evalpass.user_config_path(root)
    print(f"  AgentEnv config: {base or 'none (AgentEnv defaults)'}, read, not written; each run uses a temporary copy "
          f"with its stack's desktops, agents on 'local' and LocalRunner with {a.workers} workers", flush=True)
    eval_id = evalpass.ensure_eval(root, bundle_id, out)
    texts: dict[str, str] = {}

    def one(u: Unit, d: str) -> dict:
        if u.stack not in texts:
            texts[u.stack] = evalpass.derived_config(base, u.stack, a.workers)[1]
        return evalpass.run_once(_unit_args(a, u), root, eval_id, texts[u.stack], d)
    return one


SETUP = {"eval": _setup_eval, "load": _setup_load, "variants": _setup_variants}

def _n(x, nd: int = 0) -> str:
    """A count or a rate with thousands separators, as the tables print them; anything else as it is."""
    return f"{x:,.{nd}f}" if isinstance(x, (int, float)) and not isinstance(x, bool) else str(x)


PROGRESS: dict[str, Callable[[dict], str]] = {
    "load": lambda s: (f"{_n(s['completed'])}/{_n(s['n'])} completed, {_n(s['rollouts_per_hour'])} rollouts/h, "
                       f"failures {s['failures'] or 'none'}"),
    "variants": lambda s: (f"{s['valid']}/{s['variants']} valid, wall to 16 valid "
                           f"{s['wall_to_16_valid_s'] if s['wall_to_16_valid_s'] is not None else '-'} s, "
                           f"errors {len(s['errors'])}"),
    "eval": lambda s: (f"{_n(s['passed'])}/{_n(s['trials'])} passed in {_n(s['wall_s'])} s, "
                       f"failures {s['failures'] or 'none'}" + (f", agent-env exit {s['rc']}" if s.get("rc") else "")),
}


# tables ---------------------------------------------------------------------------------------------------------------
def _count(n: int, word: str) -> str:
    return f"{n:,} {word}{'' if n == 1 else 's'}"


def _merge(dicts: Iterable[dict]) -> dict[str, int]:
    out: dict[str, int] = {}
    for d in dicts:
        for k, v in (d or {}).items():
            out[k] = out.get(k, 0) + v
    return out


def _failed(total: int, fails: dict[str, int], failed: Optional[int] = None) -> str:
    """'k of n' and the classes: every failure counted, none dropped."""
    k = sum(fails.values()) if failed is None else failed
    parts = [f"{fails[c]:,} {c}" for c in sorted(fails, key=lambda c: (CLASSES.index(c) if c in CLASSES else 9, c))
             if fails[c]]
    if k > sum(fails.values()):
        parts.append(f"{k - sum(fails.values()):,} unclassed")
    return f"{k:,} of {total:,}" + (f" ({', '.join(parts)})" if parts else "")


def _rows(cmd: str, stacks: list[str], results: dict[Unit, list[dict]], not_run: dict[Unit, str]) -> list[Unit]:
    """A row per stack and arm that ran or can't run, stack by stack in the order listed."""
    return [Unit(cmd, s, arm) for s in stacks for arm in ARMS[cmd]
            if Unit(cmd, s, arm) in results or Unit(cmd, s, arm) in not_run]


def _wall16(runs: list[dict], unit: str = "") -> str:
    """Wall to 16 valid over the runs; a run without 16 valid verdicts is said, not dropped."""
    walls = [r["wall_to_16_valid_s"] for r in runs]
    short = sum(1 for w in walls if w is None)
    if short == len(walls):
        return "no run with 16 valid"
    text = fmt_mr(walls, 1, unit=unit)
    return text + (f" ({short} of {len(runs)} runs without 16 valid)" if short else "")


def load_table(a, stacks: list[str], results: dict[Unit, list[dict]], not_run: Optional[dict] = None) -> str:
    head = ("| Desktops on | Arm | Runs | Rollouts/hour | Rollout p50 / p95, s | Ready p50 / p95, s | "
            "Failed rollouts | Desktop-hours |")
    rows = [head, "|---|---|---|---|---|---|---|---|"]
    for u in _rows("load", stacks, results, {}):
        runs = results[u]
        rows.append(f"| {u.stack} | {u.arm.replace('-', ' ')} | {len(runs)} | "
                    f"{fmt_mr([r['rollouts_per_hour'] for r in runs], 0, thousands=True)} | "
                    f"{fmt_mr([r['rollout_s_p50'] for r in runs])} / {fmt_mr([r['rollout_s_p95'] for r in runs])} | "
                    f"{fmt_mr([r['ready_s_p50'] for r in runs], 2)} / {fmt_mr([r['ready_s_p95'] for r in runs], 2)} | "
                    f"{_failed(sum(r['n'] for r in runs), _merge(r['failures'] for r in runs))} | "
                    f"{fmt_mr([r['desktop_hours'] for r in runs], 2)} |")
    note = (f"{_count(a.n, 'rollout')} per run, {a.concurrency} at once, {a.steps} steps with {a.pause:g} s pauses. "
            "fresh: a new desktop per rollout. reset in place: one desktop per worker, reset between its rollouts. "
            "Several runs: median [min–max] of the runs' values. Failed rollouts: all of them over all runs, by "
            "class: setup = before the desktop was ready, infrastructure = after.")
    return "\n".join(rows + ["", note])


def variants_table(a, stacks: list[str], results: dict[Unit, list[dict]], not_run: dict[Unit, str]) -> str:
    head = ("| Desktops on | Arm | Runs | Wall to 16 valid, s | Valid | Desktop-minutes | Failed variants | "
            "Invalid verdicts |")
    rows = [head, "|---|---|---|---|---|---|---|---|"]
    for u in _rows("variants", stacks, results, not_run):
        if u in not_run:
            rows.append(f"| {u.stack} | {u.arm} | 0 | {not_run[u]} | - | - | - | - |")
            continue
        runs = results[u]
        total = sum(r["variants"] for r in runs)
        rows.append(f"| {u.stack} | {u.arm} | {len(runs)} | {_wall16(runs)} | "
                    f"{sum(r['valid'] for r in runs):,} of {total:,} | "
                    f"{fmt_mr([r['desktop_minutes'] for r in runs], 2)} | "
                    f"{_failed(total, _merge(r['failures'] for r in runs))} | "
                    f"{sum(len(r.get('invalid') or {}) for r in runs)} |")
    note = ("fork: one desktop taken to the state, forked into 16. scratch: 16 fresh desktops, each replaying the "
            "4 steps. Wall to 16 valid: from the first create request to the last valid verdict. Several runs: "
            "median [min–max]; Valid and Failed count every variant of every run.")
    return "\n".join(rows + ["", note])


def eval_table(a, stacks: list[str], results: dict[Unit, list[dict]], not_run: Optional[dict] = None) -> str:
    head = ("| Desktops on | Runs | Wall, s | Passed (Wilson 95%) | Ready p50 / p95, s | Trial p50, s | "
            "Failed trials | Desktop-hours |")
    rows = [head, "|---|---|---|---|---|---|---|---|"]
    errors = []
    for u in _rows("eval", stacks, results, {}):
        runs = results[u]
        passed, trials = sum(r["passed"] for r in runs), sum(r["trials"] for r in runs)
        rows.append(f"| {u.stack} | {len(runs)} | {fmt_mr([r['wall_s'] for r in runs])} | {fmt_rate(passed, trials)} | "
                    f"{fmt_mr([r['ready_s_p50'] for r in runs], 2)} / {fmt_mr([r['ready_s_p95'] for r in runs], 2)} | "
                    f"{fmt_mr([r['trial_s_p50'] for r in runs])} | "
                    f"{_failed(trials, _merge(r['failures'] for r in runs), trials - passed)} | "
                    f"{fmt_mr([r['desktop_hours'] for r in runs], 2)} |")
        errors += [f"r{r.get('round', '?')}-{u.label} (exit {r['rc']})" for r in runs if r.get("rc")]
    note = (f"{_count(a.k, 'run')} per task, 3 tasks, {a.concurrency} at once; agents and graders on local Docker. "
            "Wall: the whole agent-env eval run, end to end. Ready: the env step, from the run's start to a ready "
            "desktop. Several runs: median [min–max]; Passed and Failed pool them.")
    if errors:
        note += f" agent-env eval run ended with an error in {', '.join(errors)}: see that run's eval.log."
    return "\n".join(rows + ["", note])


TABLES = {"eval": eval_table, "load": load_table, "variants": variants_table}


def all_table(a, stacks: list[str], done: dict[str, dict[Unit, list[dict]]]) -> str:
    """bench all's table: a column per stack."""
    def runs(cmd: str, stack: str, arm: str) -> list[dict]:
        return done.get(cmd, {}).get(Unit(cmd, stack, arm), [])

    def ev(f):
        return lambda s: f(runs("eval", s, "eval")) if runs("eval", s, "eval") else "-"

    def fresh(f):
        return lambda s: f(runs("load", s, "fresh")) if runs("load", s, "fresh") else "-"

    def passed(rs):
        p, n = sum(r["passed"] for r in rs), sum(r["trials"] for r in rs)
        fails = _merge(r["failures"] for r in rs)
        return fmt_of(p, n) + (f"; failed: {_failed(n, fails, n - p)}" if n - p else "")

    def reset(s):
        rs = runs("load", s, "reset-in-place")
        if not rs:
            return "-"
        fails = _merge(r["failures"] for r in rs)
        text = fmt_mr([r["rollouts_per_hour"] for r in rs], 0, thousands=True)
        return text + (f"; failed: {_failed(sum(r['n'] for r in rs), fails)}" if fails else "")

    def variants(s):
        parts = [f"{arm} {_wall16(runs('variants', s, arm), ' s')}" for arm in ARMS["variants"]
                 if runs("variants", s, arm)]
        return ", ".join(parts) or "-"

    load_conc = a.concurrency or LOAD["concurrency"]
    eval_conc = a.concurrency or EVAL["concurrency"]
    lines = [
        (f"Eval pass: end to end per {3 * a.k:,} trials",
         ev(lambda rs: fmt_mr([r["wall_s"] for r in rs], 0, unit=" s", thousands=True))),
        ("Eval pass: desktop ready, median", ev(lambda rs: fmt_mr([r["ready_s_p50"] for r in rs], 1, unit=" s"))),
        ("Eval pass: trials passed (95% interval)", ev(passed)),
        ("Synthesis load: rollouts per hour",
         fresh(lambda rs: fmt_mr([r["rollouts_per_hour"] for r in rs], 0, thousands=True))),
        ("Synthesis load: desktop ready, median",
         fresh(lambda rs: fmt_mr([r["ready_s_p50"] for r in rs], 1, unit=" s"))),
        ("Synthesis load: rollouts failed",
         fresh(lambda rs: _failed(sum(r["n"] for r in rs), _merge(r["failures"] for r in rs)))),
        ("Synthesis load, reusing desktops (reset in place): rollouts per hour", reset),
        ("16 verified variants from a mid-task state", variants),
    ]
    rows = ["| | " + " | ".join(stacks) + " |", "|---" * (len(stacks) + 1) + "|"]
    rows += [f"| {label} | " + " | ".join(f(s) for s in stacks) + " |" for label, f in lines]
    note = (f"Per run: {_count(3 * a.k, 'eval trial')} ({a.k:,} per task, {eval_conc} at once), "
            f"{_count(a.n, 'load rollout')} ({load_conc} at once, {a.steps} steps with {a.pause:g} s pauses), 16 "
            f"variants. {_count(a.runs, 'round')}"
            + ("; median [min–max] over the rounds, and passed and failed pool them. " if a.runs > 1 else ". ")
            + "Reset in place runs on drums only; fork runs on a stack that can fork; scratch is 16 fresh desktops. "
            "Every row and failure class of each command: eval/table.md, load/table.md, variants/table.md.")
    return "\n".join(rows + ["", note])


def parse_for_tests(argv: list[str]) -> argparse.Namespace:
    """The bench arguments as main() parses them (tests use this)."""
    ap = argparse.ArgumentParser(prog="drums-agentenv")
    sub = ap.add_subparsers(dest="cmd", required=True)
    add_parser(sub)
    return ap.parse_args(argv)
