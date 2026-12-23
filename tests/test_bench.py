"""bench all, eval, load and variants: their defaults, checks, rounds, config, analysis and tables. No network, no
Docker, no live run."""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
import re
import tomllib
from importlib import resources
from types import SimpleNamespace

import pytest

from drums_agentenv import cli
from drums_agentenv.bench import EVAL, LOAD, SOLVE_TASKS, evalpass, harness, load, stats, variants
from drums_agentenv.bench import cli as bench_cli

#: variations.json as shipped: the 16 variants written before any run, with placeholders for IR-01's values.
TEMPLATE_SHA256 = "0b12433ec7f29ffdec94"
#: The same file as written, values included: bench checks the filled-in file against it before a run.
WRITTEN_SHA256 = "2baa33b70b5aff225ecb"


def parse(*argv):
    return bench_cli.parse_for_tests(["bench", *argv])


# defaults -------------------------------------------------------------------------------------------------------------
def test_load_defaults():
    a = parse("load")
    assert (a.n, a.concurrency, a.steps, a.pause) == (2000, 100, 10, 3.0)
    assert (a.stacks, a.bundle, a.runs, a.gap_s, a.arm) == (["drums"], ".", 1, 60.0, None)
    assert LOAD == {"n": 2000, "concurrency": 100, "steps": 10, "pause": 3.0}


def test_variants_eval_and_all_defaults():
    assert parse("variants").arm is None
    e = parse("eval")
    assert (e.k, e.concurrency, e.workers) == (334, 100, 128)
    assert EVAL == {"k": 334, "concurrency": 100, "workers": 128}
    assert SOLVE_TASKS == ("benchlab-solve-mb-10", "benchlab-solve-mb-11", "benchlab-solve-ir-01")
    al = parse("all")
    assert (al.k, al.workers, al.n, al.steps, al.pause, al.runs, al.gap_s) == (334, 128, 2000, 10, 3.0, 1, 60.0)
    assert al.concurrency is None and not hasattr(al, "arm")
    assert bench_cli._command_args(al, "load").concurrency == 100 == bench_cli._command_args(al, "eval").concurrency
    assert bench_cli._command_args(parse("all", "--concurrency", "7"), "eval").concurrency == 7


def test_quick_look_overrides():
    a = parse("load", "--n", "20", "--concurrency", "5", "--stacks", "local", "--runs", "3", "--bundle", "/b")
    assert (a.n, a.concurrency, a.stacks, a.runs, a.bundle) == (20, 5, ["local"], 3, "/b")


def test_stacks_takes_a_comma_list(capsys):
    assert parse("all", "--stacks", "drums,local").stacks == ["drums", "local"]
    assert parse("load", "--stacks", " drums , local,drums").stacks == ["drums", "local"]
    for bad in ("drums,", ",local", "drums,,local", ""):
        with pytest.raises(SystemExit):
            parse("load", "--stacks", bad)
    assert "has an empty name" in capsys.readouterr().err


def test_env_sandbox_is_refused_in_one_line_that_points_to_stacks(capsys):
    """agent-env's --env-sandbox means a fallback chain; bench refuses it while parsing, before anything starts."""
    for argv in (("load", "--env-sandbox", "drums,local"), ("all", "--env-sandbox=drums"), ("eval", "--env-sandbox"),
                 ("variants", "--stacks", "drums", "--env-sandbox", "local"), ("load", "--env", "local")):
        with pytest.raises(SystemExit) as e:
            parse(*argv)
        out, err = capsys.readouterr()
        assert e.value.code == 2 and out == "" and err == f"error: {bench_cli.ENV_SANDBOX}\n"
    assert "--stacks drums,local" in bench_cli.ENV_SANDBOX and "fallback chain" in bench_cli.ENV_SANDBOX


def test_env_sandbox_stops_the_real_command_before_anything_starts(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    root = bundle(tmp_path)
    calls = fake_runs(monkeypatch)
    try:
        rc = cli.main(["bench", "all", "--bundle", root, "--env-sandbox", "drums,local", "--out", str(tmp_path / "o")])
    except SystemExit as e:
        rc = e.code
    out, err = capsys.readouterr()
    assert rc == 2 and calls == [] and not (tmp_path / "o").exists() and out == ""
    assert err.count("\n") == 1 and "use --stacks with bench, e.g. --stacks drums,local" in err


def test_help_shows_stacks_and_not_env_sandbox(capsys):
    for c in ("all", "eval", "load", "variants"):
        with pytest.raises(SystemExit):
            parse(c, "--help")
        out = capsys.readouterr().out
        assert "--stacks NAMES" in out and "--env-sandbox" not in out and "fallback" not in out


def test_arm_takes_a_comma_list_and_the_old_single_arm_forms_are_gone(capsys):
    assert parse("variants", "--arm", "scratch").arm == ["scratch"]
    assert parse("load", "--arm", "reset-in-place,fresh").arm == ["reset-in-place", "fresh"]
    for argv in (("load", "--reset-in-place"), ("variants", "--arm", "both"), ("eval", "--arm", "eval"),
                 ("all", "--arm", "fork")):
        with pytest.raises(SystemExit):
            parse(*argv)
    capsys.readouterr()
    with pytest.raises(SystemExit):
        parse("load", "--arm", "fork")
    assert "bench load's arms are fresh and reset-in-place" in capsys.readouterr().err


def test_help_names_no_other_vendor_and_says_where_the_defaults_come_from(capsys):
    texts = []
    for sub in ([], ["all"], ["eval"], ["load"], ["variants"]):
        with pytest.raises(SystemExit):
            bench_cli.parse_for_tests(["bench", *sub, "--help"])
        texts.append(capsys.readouterr().out)
    for t in texts:
        assert "modal" not in t.lower() and "prime" not in t.lower()
    assert all("the bench's standard settings" in " ".join(t.split()) for t in texts)


def test_main_dispatches_bench_and_refuses_a_folder_that_is_not_the_bundle(tmp_path, capsys):
    assert cli.main(["bench", "load", "--bundle", str(tmp_path), "--out", str(tmp_path / "o")]) == 1
    assert "not the Cua Driver Bench bundle" in capsys.readouterr().err


def test_main_refuses_a_bundle_agentenv_cant_read_before_anything(tmp_path, capsys):
    root = bundle(tmp_path)
    os.remove(os.path.join(root, "envs", "desktop-benchlab", "Dockerfile"))
    assert cli.main(["bench", "all", "--bundle", root, "--out", str(tmp_path / "o")]) == 1
    assert "AgentEnv can't read the bundle at" in capsys.readouterr().err and not (tmp_path / "o").exists()


def test_main_refuses_counts_below_one(tmp_path, capsys):
    assert cli.main(["bench", "load", "--n", "0", "--bundle", str(tmp_path)]) == 2
    assert "--n must be at least 1" in capsys.readouterr().err


# which arms run, in which order ---------------------------------------------------------------------------------------
def labels(units):
    return [u.label for u in units]


def test_every_arm_that_applies_runs_by_default_and_arm_picks_a_subset():
    forks = {"drums"}.__contains__
    rot, last, not_run = bench_cli.plan("load", ["drums", "local"])
    assert labels(rot) == ["drums-fresh", "local-fresh"] and labels(last) == ["drums-reset-in-place"]
    assert not_run == {}
    rot, last, not_run = bench_cli.plan("variants", ["drums", "local"], None, forks)
    assert labels(rot) == ["drums-fork", "drums-scratch", "local-scratch"] and last == []
    assert {u.label: why for u, why in not_run.items()} == {"local-fork": "no fork on this stack"}
    rot, last, not_run = bench_cli.plan("eval", ["drums", "local"])
    assert labels(rot) == ["drums", "local"] and last == [] and not_run == {}
    rot, last, _ = bench_cli.plan("load", ["drums", "local"], ["fresh"])
    assert labels(rot) == ["drums-fresh", "local-fresh"] and last == []
    rot, last, _ = bench_cli.plan("load", ["local", "drums"], ["reset-in-place"])
    assert rot == [] and labels(last) == ["drums-reset-in-place"]
    rot, last, _ = bench_cli.plan("load", ["local"], ["reset-in-place"])      # reset in place: drums only
    assert rot == last == []
    rot, _, not_run = bench_cli.plan("variants", ["drums", "local"], ["scratch"], forks)
    assert labels(rot) == ["drums-scratch", "local-scratch"] and not_run == {}


def test_rounds_rotate_the_first_rounds_order_and_reset_in_place_stays_last():
    rot, last, _ = bench_cli.plan("load", ["drums", "local", "other"])
    assert [labels(r) for r in bench_cli.rounds(rot, last, 3)] == [
        ["drums-fresh", "local-fresh", "other-fresh", "drums-reset-in-place"],
        ["local-fresh", "other-fresh", "drums-fresh", "drums-reset-in-place"],
        ["other-fresh", "drums-fresh", "local-fresh", "drums-reset-in-place"]]
    rot, last, _ = bench_cli.plan("variants", ["drums", "local", "other"], None, {"drums"}.__contains__)
    assert [labels(r) for r in bench_cli.rounds(rot, last, 3)] == [
        ["drums-fork", "drums-scratch", "local-scratch", "other-scratch"],
        ["drums-scratch", "local-scratch", "other-scratch", "drums-fork"],
        ["local-scratch", "other-scratch", "drums-fork", "drums-scratch"]]
    rot, last, _ = bench_cli.plan("eval", ["drums", "local"])
    assert [labels(r) for r in bench_cli.rounds(rot, last, 3)] == [["drums", "local"], ["local", "drums"],
                                                                   ["drums", "local"]]
    rot, last, _ = bench_cli.plan("load", ["local", "drums"], ["reset-in-place"])
    assert [labels(r) for r in bench_cli.rounds(rot, last, 2)] == [["drums-reset-in-place"]] * 2


# checks before anything starts ----------------------------------------------------------------------------------------
FAKE = {"load": {"n": 20, "completed": 20, "failures": {}, "rollouts_per_hour": 1000.0, "rollout_s_p50": 30.0,
                 "rollout_s_p95": 40.0, "ready_s_p50": 1.5, "ready_s_p95": 3.0, "desktop_hours": 0.2},
        "variants": {"variants": 16, "valid": 16, "wall_to_16_valid_s": 4.5, "desktop_minutes": 1.0, "failures": {},
                     "invalid": {}, "errors": {}},
        "eval": {"trials": 6, "passed": 6, "wall_s": 43.0, "ready_s_p50": 1.4, "ready_s_p95": 2.0, "trial_s_p50": 30.0,
                 "failures": {}, "desktop_hours": 0.05, "rc": 0}}


def fake_runs(monkeypatch, forks=("drums",), docker=None):
    """bench's checks and runs with nothing started: each command's setup and runs are recorded, not run."""
    calls = []

    def setup(cmd):
        def f(a, root, out):
            calls.append(("setup", cmd, {k: getattr(a, k, None) for k in ("n", "k", "concurrency", "steps")}))

            def one(u, d):
                calls.append(("run", cmd, u.label, os.path.basename(d)))
                n = sum(1 for c in calls if c[0] == "run" and c[1] == cmd and c[2] == u.label)
                vary = {"load": "rollouts_per_hour", "variants": "wall_to_16_valid_s", "eval": "wall_s"}[cmd]
                return {**FAKE[cmd], vary: FAKE[cmd][vary] + n - 1}
            return one
        return f

    monkeypatch.setattr(bench_cli, "SETUP", {c: setup(c) for c in bench_cli.COMMANDS})
    monkeypatch.setattr(bench_cli, "docker_problem", lambda: docker)
    monkeypatch.setattr(bench_cli, "stack_problems", lambda stacks: [])
    monkeypatch.setattr(variants, "can_fork", lambda stack: stack in forks)
    monkeypatch.setattr(variants, "load", lambda root: variants.VARS)
    return calls


def test_unknown_stack_names_are_refused_before_anything_starts(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    root = bundle(tmp_path)
    calls = fake_runs(monkeypatch)
    monkeypatch.undo()                       # the real name check; nothing else may run
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(bench_cli, "SETUP", {c: None for c in bench_cli.COMMANDS})
    rc = cli.main(["bench", "load", "--bundle", root, "--stacks", "local,docker,nosuch", "--out",
                   str(tmp_path / "o")])
    err = capsys.readouterr().err
    assert rc == 1 and calls == [] and not (tmp_path / "o").exists()
    assert "--stacks: AgentEnv has no sandbox named 'docker'. AgentEnv calls local Docker 'local'." in err
    assert "AgentEnv has no sandbox named 'nosuch'. (" in err and "local'" not in err.split("'nosuch'")[1][:3]
    assert "named 'local'" not in err


def test_local_without_docker_stops_before_anything_starts(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    root = bundle(tmp_path)
    calls = fake_runs(monkeypatch, docker="docker can't reach its daemon: Cannot connect to the Docker daemon")
    rc = cli.main(["bench", "load", "--bundle", root, "--stacks", "drums,local", "--out", str(tmp_path / "o")])
    err = capsys.readouterr().err
    assert rc == 1 and calls == [] and not (tmp_path / "o").exists()
    assert "Docker isn't reachable on this machine (docker can't reach its daemon" in err
    assert "--stacks lists local" in err and "drop local from --stacks" in err
    assert cli.main(["bench", "eval", "--bundle", root, "--out", str(tmp_path / "o")]) == 1
    assert "agents and graders on local Docker" in capsys.readouterr().err and calls == []


def test_which_commands_need_docker():
    assert bench_cli.docker_needs(["load"], ["drums"]) == []
    assert bench_cli.docker_needs(["load"], ["drums", "local"]) == [
        "--stacks lists local, AgentEnv's local Docker"]
    assert len(bench_cli.docker_needs(["eval"], ["drums"])) == len(bench_cli.docker_needs(["variants"], ["drums"])) == 1
    assert len(bench_cli.docker_needs(bench_cli.COMMANDS, ["drums", "local"])) == 3


def test_docker_problem_says_why_in_plain_words(tmp_path, monkeypatch):
    bin_ = tmp_path / "bin"
    bin_.mkdir()
    monkeypatch.setenv("PATH", str(bin_))
    assert bench_cli.docker_problem() == "the docker command isn't installed"
    docker = bin_ / "docker"
    docker.write_text("#!/bin/sh\necho 'Cannot connect to the Docker daemon. Is the docker daemon running?' >&2\n"
                      "exit 1\n")
    docker.chmod(0o755)
    assert bench_cli.docker_problem() == ("docker can't reach its daemon: Cannot connect to the Docker daemon. Is the "
                                          "docker daemon running?")
    docker.write_text("#!/bin/sh\necho 27.3.1\n")
    assert bench_cli.docker_problem() is None


def test_an_arm_that_leaves_nothing_to_run_is_refused_in_plain_words(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    root = bundle(tmp_path)
    calls = fake_runs(monkeypatch)
    assert cli.main(["bench", "load", "--bundle", root, "--stacks", "local", "--arm", "reset-in-place"]) == 1
    assert "reset in place on drums only" in capsys.readouterr().err
    assert cli.main(["bench", "variants", "--bundle", root, "--stacks", "local", "--arm", "fork"]) == 1
    assert "local can't fork a running desktop" in capsys.readouterr().err
    assert calls == []


# the runs: rounds, gap, order, records --------------------------------------------------------------------------------
def test_runs_go_in_rounds_with_the_gap_and_the_order_is_printed_and_recorded(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    root = bundle(tmp_path)
    calls = fake_runs(monkeypatch)
    sleeps = []
    monkeypatch.setattr(bench_cli.time, "sleep", sleeps.append)
    out = tmp_path / "o"
    assert cli.main(["bench", "load", "--bundle", root, "--stacks", "drums,local", "--runs", "2", "--out",
                     str(out)]) == 0
    order = [["drums-fresh", "local-fresh", "drums-reset-in-place"], ["local-fresh", "drums-fresh",
                                                                       "drums-reset-in-place"]]
    assert [c[2] for c in calls if c[0] == "run"] == order[0] + order[1]
    assert [c[3] for c in calls if c[0] == "run"] == [f"r{r}-{u}" for r in (1, 2) for u in order[r - 1]]
    assert sleeps == [60.0] * 5
    printed = capsys.readouterr().out
    assert printed.index("load round 1: drums fresh, local fresh, drums reset in place") < printed.index("load 1/6")
    assert "load round 2: local fresh, drums fresh, drums reset in place" in printed
    s = json.loads((out / "summary.json").read_text())
    assert s["order"] == order and [r["unit"] for r in s["runs"]] == order[0] + order[1]
    assert [r["round"] for r in s["runs"]] == [1, 1, 1, 2, 2, 2]
    table = (out / "table.md").read_text()
    assert table.count("\n| ") == 3 and printed.count("\n|---") == 1
    for row in ("| drums | fresh | 2 | 1,000 [1,000–1,001] |", "| drums | reset in place | 2 |",
                "| local | fresh | 2 |"):
        assert row in table
    assert table.index("| drums | reset in place") < table.index("| local | fresh")


def test_variants_show_no_fork_on_a_stack_that_cant_fork(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    root = bundle(tmp_path)
    calls = fake_runs(monkeypatch)
    monkeypatch.setattr(bench_cli.time, "sleep", lambda s: None)
    assert cli.main(["bench", "variants", "--bundle", root, "--stacks", "drums,local", "--out",
                     str(tmp_path / "o")]) == 0
    assert [c[2] for c in calls if c[0] == "run"] == ["drums-fork", "drums-scratch", "local-scratch"]
    printed = capsys.readouterr().out
    assert "variants: local fork: no fork on this stack" in printed
    assert "| local | fork | 0 | no fork on this stack | - | - | - | - |" in printed
    s = json.loads((tmp_path / "o" / "summary.json").read_text())
    assert s["not_run"] == {"local-fork": "no fork on this stack"}


ALL_ROWS = ["Eval pass: end to end per 6 trials", "Eval pass: desktop ready, median",
               "Eval pass: trials passed (95% interval)", "Synthesis load: rollouts per hour",
               "Synthesis load: desktop ready, median", "Synthesis load: rollouts failed",
               "Synthesis load, reusing desktops (reset in place): rollouts per hour",
               "16 verified variants from a mid-task state"]


def test_bench_all_runs_eval_then_load_then_variants_and_prints_one_table(tmp_path, monkeypatch,
                                                                                          capsys):
    monkeypatch.chdir(tmp_path)
    root = bundle(tmp_path)
    calls = fake_runs(monkeypatch)
    sleeps = []
    monkeypatch.setattr(bench_cli.time, "sleep", sleeps.append)
    out = tmp_path / "o"
    assert cli.main(["bench", "all", "--bundle", root, "--stacks", "drums,local", "--runs", "2", "--n", "20",
                     "--k", "2", "--concurrency", "10", "--gap-s", "5", "--out", str(out)]) == 0
    setups = [c for c in calls if c[0] == "setup"]
    assert [c[1] for c in setups] == ["eval", "load", "variants"]
    assert all(c[2] == {"n": 20, "k": 2, "concurrency": 10, "steps": 10} for c in setups)
    assert calls.index(setups[-1]) < min(i for i, c in enumerate(calls) if c[0] == "run")   # every check first
    runs = [c[1] for c in calls if c[0] == "run"]
    assert runs == ["eval"] * 4 + ["load"] * 6 + ["variants"] * 6 and sleeps == [5.0] * 15
    printed = capsys.readouterr().out
    assert printed.count("\n|---") == 1
    table = (out / "table.md").read_text()
    lines = table.splitlines()
    assert lines[0] == "| | drums | local |" and [x.split(" | ")[0][2:] for x in lines[2:10]] == ALL_ROWS
    row = {x.split(" | ")[0][2:]: x.split(" | ")[1:] for x in lines[2:10]}
    assert row["Eval pass: end to end per 6 trials"] == ["44 s [43–44]", "44 s [43–44] |"]     # median 43.5
    assert row["Eval pass: trials passed (95% interval)"][0] == "12 of 12 (75.75–100%)"
    assert row["Synthesis load: rollouts per hour"][0] == "1,000 [1,000–1,001]"
    assert row["Synthesis load: rollouts failed"] == ["0 of 40", "0 of 40 |"]
    assert row["Synthesis load, reusing desktops (reset in place): rollouts per hour"] == ["1,000 [1,000–1,001]", "- |"]
    assert row["16 verified variants from a mid-task state"] == ["fork 5.0 s [4.5–5.5], scratch 5.0 s [4.5–5.5]",
                                                                "scratch 5.0 s [4.5–5.5] |"]
    s = json.loads((out / "summary.json").read_text())
    assert s["order"]["load"][1] == ["local-fresh", "drums-fresh", "drums-reset-in-place"]
    assert s["not_run"]["variants"] == {"local-fork": "no fork on this stack"}
    for c in ("eval", "load", "variants"):
        assert (out / c / "table.md").exists() and json.loads((out / c / "summary.json").read_text())["runs"]


# the registered inputs -----------------------------------------------------------------------------------------------
def test_variations_ship_unchanged_and_without_the_task_values():
    raw = resources.files("drums_agentenv.bench").joinpath("variations.json").read_bytes()
    assert hashlib.sha256(raw).hexdigest().startswith(TEMPLATE_SHA256)
    assert variants.WRITTEN_SHA256.startswith(WRITTEN_SHA256)
    assert sorted(set(re.findall(r"\{\{(\w+)\}\}", raw.decode()))) == sorted([*variants.FIELDS, "seats_number"])
    assert len(variants.VARS["variations"]) == 16 and len(variants.VARS["prefix"]) == 4
    assert sum(v["passed"] for v in variants.VARS["variations"]) == 8


IR01 = {"name": "Ada Example", "email": "ada.example@example.com", "team": "Ops", "seats": 7, "resource": "Files"}


def task_pack(root: str, values: dict = IR01) -> str:
    common = os.path.join(root, "artifacts", "taskpack", "probes", "_common")
    os.makedirs(common)
    with open(os.path.join(common, "benchlab_common.py"), "w") as f:
        f.write(f"def derive_irmodal(seed):\n    assert seed == {variants.SEED}\n    return {values!r}\n")
    return root


def test_variants_take_ir01s_values_from_the_bundle_and_check_them(tmp_path, monkeypatch):
    root = task_pack(bundle(tmp_path))
    monkeypatch.setattr(variants, "WRITTEN_SHA256", hashlib.sha256(variants.render(IR01).encode()).hexdigest())
    v = variants.load(root)
    assert v["prefix"][:2] == [["set", "Name", "Ada Example"], ["set", "Email", "ada.example@example.com"]]
    assert v["expected_values"]["seats"] == 7 and v["expected_values"]["resource"] == "Files"
    assert v["variations"][0]["steps"][:2] == [["set", "Team", "Ops"], ["set", "Seats", "7"]]
    assert "{{" not in json.dumps(v)
    with pytest.raises(RuntimeError, match="no IR-01 values"):
        variants.run_once(SimpleNamespace(arm="scratch", env_sandbox="local"), root, "env", str(tmp_path / "r"))
    assert not (tmp_path / "r").exists()


def test_variants_refuse_a_bundle_whose_ir01_values_differ(tmp_path):
    root = task_pack(bundle(tmp_path))
    with pytest.raises(harness.BundleError, match="aren't the ones bench variants was written for"):
        variants.load(root)


def test_variants_stop_before_anything_starts_without_the_task_pack(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    root = bundle(tmp_path)
    real_load = variants.load
    calls = fake_runs(monkeypatch)
    monkeypatch.setattr(variants, "load", real_load)
    rc = cli.main(["bench", "variants", "--bundle", root, "--out", str(tmp_path / "o")])
    err = capsys.readouterr().err
    assert rc == 1 and calls == [] and not (tmp_path / "o").exists()
    assert "has no task pack at artifacts/taskpack" in err


def bundle(tmp_path, trials=60):
    root = tmp_path / "cdb"
    for d in ("tasks", "evals", "envs/desktop-benchlab"):
        (root / d).mkdir(parents=True)
    (root / "bundle.toml").write_text('requires = ["agentenv-framework>=0.9.1497"]\n')
    (root / "envs" / "desktop-benchlab" / "Dockerfile").write_text("FROM scratch\n")
    names = [f"ir-0{1 + i % 4}-r{1 + i % 5}-{'foreground' if i % 2 else 'background'}-{i}" for i in range(trials)]
    (root / "evals" / "bench-v2-trials.txt").write_text("\n".join(["cdb-g02-foreground"] * 5 + names) + "\n")
    for i, n in enumerate(names):
        (root / "tasks" / f"{n}.json").write_text(json.dumps([
            {"type": "deploy_env", "id": "env", "env_params": {"app_settings": {"benchlab": {"seed": i}}}},
            {"type": "deploy_sandbox", "id": "sandbox"}]))
    return str(root)


def test_load_reads_the_60_benchlab_configs_in_order(tmp_path):
    root = bundle(tmp_path)
    assert harness.bundle_path(root) == root
    cfgs = load.configs(root)
    assert len(cfgs) == 60 and cfgs[0][1] == {"app_settings": {"benchlab": {"seed": 0}}}
    with pytest.raises(SystemExit):
        load.configs(bundle(tmp_path / "x", trials=59))


# load's summary -------------------------------------------------------------------------------------------------------
def rec(i, create, ready=None, deleted=None, fail=None):
    t = {"create_req": create}
    if ready is not None:
        t["ready"] = ready
    if deleted is not None:
        t["deleted"] = deleted
    return {"i": i, "t": t, **({"fail": fail} if fail else {})}


def test_load_summary_counts_every_failure_and_measures_only_completed_rollouts():
    a = SimpleNamespace(env_sandbox="drums", reset_in_place=False, concurrency=2, steps=10, pause=3.0)
    t = 1.8e9          # unix times, as a run records them
    recs = [rec(0, t, t + 2, t + 34), rec(1, t, t + 3, t + 40), rec(2, t, fail="setup"),
            rec(3, t, t + 1, t + 5, fail="infrastructure")]
    s = load.summarize(recs, t, t + 3600.0, a)
    assert s["n"] == 4 and s["completed"] == 2
    assert s["failures"] == {"setup": 1, "infrastructure": 1}
    assert s["rollouts_per_hour"] == 2.0
    assert (s["rollout_s_p50"], s["rollout_s_p95"]) == (34, 40)
    assert s["ready_s_p50"] == 2 and s["desktop_hours"] == round((34 + 40 + 5) / 3600, 3)


# variants -------------------------------------------------------------------------------------------------------------
def test_variant_verdicts_and_failure_classes():
    v = {"passed": False, "failed": ["fields_submitted"]}
    assert variants.judge(v, {"passed": False, "checks": {"fields_submitted": {"passed": False},
                                                         "submitted_once": {"passed": True}}})["valid"]
    assert not variants.judge(v, {"passed": True, "checks": {}})["valid"]
    recs = {"V01": {"phase": "setup", "error": "x"}, "V02": {"phase": "infrastructure", "error": "y"},
            "V03": {"phase": "infrastructure", "valid": False}, "V04": {"valid": True}}
    assert variants.classes(recs) == {"setup": 1, "infrastructure": 1}
    s = variants.summarize(0.0, {"V01": {"valid": True, "t_verdict": 5.5}}, [{"create_req": 0.0, "deleted": 60.0}])
    assert s["wall_to_16_valid_s"] == 5.5 and s["desktop_minutes"] == 1.0 and s["deleted_all"]


# eval: config -------------------------------------------------------------------------------------------------------
def test_toml_writer_round_trips():
    doc = {"a": 1, "b": "x\"y", "c": [1, 2], "d": {"e": True, "f": {"g": 1.5, "h": {"i": "j"}}},
           "arr": [{"k": 1}, {"k": 2}], "dotted.key": {"x": "y"}}
    assert tomllib.loads(evalpass.to_toml(doc)) == doc


def test_derived_config_moves_only_desktops_and_never_writes_the_users_file(tmp_path):
    user = tmp_path / "config.toml"
    user.write_text('[sandbox]\ndefault = "local"\n\n[sandbox.providers.drums.config]\ntoken = "env:DRUMS_TOKEN"\n\n'
                    '[model]\nbase_url = "http://127.0.0.1:4000"\n\n[runner]\nimpl = "x:Y"\n')
    before = user.read_bytes()
    doc, text = evalpass.derived_config(str(user), "drums", 128)
    assert user.read_bytes() == before
    got = tomllib.loads(text)
    assert got == doc
    assert got["sandbox"]["default"] == "drums" and got["sandbox"]["agent_default"] == "local"
    assert got["sandbox"]["providers"]["drums"]["config"]["token"] == "env:DRUMS_TOKEN"
    assert got["model"] == {"base_url": "http://127.0.0.1:4000"}
    assert got["runner"] == {"impl": "agent_env.runner.local_runner:LocalRunner", "config": {"workers": 128}}
    _, text2 = evalpass.derived_config(str(tmp_path / "none.toml"), "local", 64)
    assert tomllib.loads(text2)["sandbox"] == {"default": "local", "agent_default": "local"}


def test_eval_run_keeps_the_config_copy_private_and_temporary(tmp_path, monkeypatch):
    seen = {}

    def fake_run(args, cwd, env, stdout, stderr):
        cfg = env["AGENT_ENV_CONFIG"]
        seen.update(path=cfg, mode=os.stat(cfg).st_mode & 0o777, text=open(cfg).read(), args=args, cwd=cwd)
        stdout.write("Results:\n  [@local/~/cdb/benchlab-solve-mb-10] PASSED\n")
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(evalpass.subprocess, "run", fake_run)
    monkeypatch.setattr(evalpass, "collect_db", lambda t, ids: {"runs": [], "journal": []})
    monkeypatch.setattr(evalpass, "_containers", lambda: 0)
    monkeypatch.setattr(evalpass.time, "sleep", lambda s: None)
    a = SimpleNamespace(k=1, concurrency=100, workers=128, env_sandbox="drums")
    _, text = evalpass.derived_config(None, "drums", 128)
    text += 'secret_value = "do-not-copy"\n'
    out = tmp_path / "run-1"
    s = evalpass.run_once(a, str(tmp_path), "@local/~/cdb/drums-bench-solve", text, str(out))
    assert seen["mode"] == 0o600 and "do-not-copy" in seen["text"] and not os.path.exists(seen["path"])
    assert "--pin-local" in seen["args"] and seen["args"][seen["args"].index("--k") + 1] == "1"
    for f in out.rglob("*"):
        if f.is_file():
            assert "do-not-copy" not in f.read_text(errors="replace"), f
    assert tomllib.loads((out / "agentenv-config-changes.toml").read_text()) == evalpass.changes("drums", 128)
    assert (s["trials"], s["passed"]) == (1, 1)


# eval: analysis -----------------------------------------------------------------------------------------------------
def j(inst, step, status, at):
    return {"instance_id": inst, "step_id": step, "status": status, "recorded_at": at}


def run_dir(tmp_path):
    d = tmp_path / "run-1"
    (d / "out").mkdir(parents=True)
    (d / "meta.json").write_text(json.dumps({"label": "run-1", "env_sandbox": "drums", "k": 2, "concurrency": 100,
                                             "workers": 128, "wall_s": 61.5, "rc": 0}))
    (d / "eval.log").write_text("\n".join([
        "[@local/~/cdb/benchlab-solve-mb-10 run 1] score (verifier_id=grade): 1.0", "Results:",
        "  [@local/~/cdb/benchlab-solve-mb-10 run 1] PASSED", "  [@local/~/cdb/benchlab-solve-mb-10 run 2] PASSED",
        "  [@local/~/cdb/benchlab-solve-ir-01 run 2] PASSED", "  [@local/~/cdb/benchlab-solve-mb-11 run 1] FAILED",
        "  [@local/~/cdb/benchlab-solve-mb-11 run 2] FAILED", "  [@local/~/cdb/benchlab-solve-ir-01 run 1] FAILED",
        "", "3/6 runs completed, 3/6 failed."]))
    t = "2026-12-21T10:00:0{}Z"
    runs = [{"instance_id": f"i{n}", "task_id": "@local/~/cdb/benchlab-solve-mb-10",
             "started_at_utc": t.format(0), "finished_at_utc": t.format(9)} for n in range(6)]
    runs[2]["error"] = "env failed"
    journal = []
    for n in range(6):
        journal.append(j(f"i{n}", "__seed__", "seed", t.format(0)))
        journal.append(j(f"i{n}", "env", "failed" if n == 2 else "success", t.format(2 + n % 2)))
    journal.append(j("i3", "solve", "failed", t.format(5)))
    journal.append(j("i4", "grade", "failed", t.format(6)))
    (d / "db.json").write_text(json.dumps({"runs": runs, "journal": journal}))
    (d / "timing.jsonl").write_text("\n".join(json.dumps(x) for x in [
        {"ev": "create_container", "sandbox_id": "s1", "ok": True, "t0": 0.0, "t1": 2.0},
        {"ev": "terminate", "sandbox_id": "s1", "ok": True, "t0": 3590.0, "t1": 3600.0},
        {"ev": "create_container", "sandbox_id": "grader", "ok": True, "t0": 0.0, "t1": 1.0}]))
    (d / "out" / "x.json").write_text(json.dumps({"deployed_envs": [{"sandbox_id": "s1", "control_token": "SECRET"}]}))
    return str(d)


def test_eval_analysis_classes_and_counts(tmp_path):
    s = evalpass.analyze(run_dir(tmp_path))
    assert (s["trials"], s["passed"]) == (6, 3)
    assert s["failures"] == {"setup": 1, "infrastructure": 2}         # i4's grader crashed
    assert s["ready_s_p50"] == 3.0 and s["desktops"] == 1 and s["desktop_hours"] == 1.0
    lo, hi = s["wilson95"]
    assert 0.18 < lo < 0.19 and 0.81 < hi < 0.82
    detail = {t["instance"]: t for t in s["trials_detail"]}
    assert detail["i2"]["failing_step"] == "env" and detail["i3"]["failing_step"] == "solve"


def test_eval_result_lines_with_one_run_per_task(tmp_path):
    d = run_dir(tmp_path)
    with open(os.path.join(d, "eval.log"), "w") as f:
        f.write("[@local/~/cdb/benchlab-solve-mb-10] Run COMPLETED\nResults:\n"
                "  [@local/~/cdb/benchlab-solve-mb-10] PASSED\n  [@local/~/cdb/benchlab-solve-mb-11] FAILED\n"
                "  [@local/~/cdb/benchlab-solve-ir-01] PASSED\n")
    s = evalpass.analyze(d)
    assert (s["trials"], s["passed"]) == (3, 2)


def test_eval_result_lines_of_agentenv_0_9_1714():
    log = "\n".join([
        "[@local/~/cdb/benchlab-solve-mb-10 run 1] passed (grade: 1)",       # progress lines, not results
        "", "[@local/~/cdb/benchlab-solve-mb-10 run 2] passed (grade: 1)", "Results:",
        "  [@local/~/cdb/benchlab-solve-mb-10 run 1] passed (grade: 1)",
        "  [@local/~/cdb/benchlab-solve-mb-10 run 2] below threshold (grade: 0); failed: fields_submitted",
        "  [@local/~/cdb/benchlab-solve-mb-11 run 1] ungraded: infra_environment (the environment didn't deploy)",
        "", "2/3 runs completed, 1/3 failed."])
    assert evalpass.results(log) == (3, 1)
    assert evalpass.results("Results:\n  [t run 1] passed (grade: 1)\n\nAll 1 runs completed!\n") == (1, 1)
    assert evalpass.results("  [t run 1] PASSED\n  [t run 2] PASSED\n") == (2, 2)      # no closing line: count lines


def test_eval_reads_the_scores_where_the_result_line_is_no_verdict(tmp_path):
    score = "[t run {}] score (verifier_id={}): {}"
    # up to 0.9.1683, PASSED means the run completed
    old = "\n".join([score.format(1, "grade", 1.0), score.format(2, "grade", 0.0), "Results:", "  [t run 1] PASSED",
                     "  [t run 2] PASSED", "", "All 2 runs completed!"])
    assert evalpass.results(old) == (2, 1)
    log = "\n".join([score.format(1, "a", 1.0), score.format(1, "b", 1.0), score.format(2, "a", 1.0),
                     score.format(2, "b", 0.0), "Results:", "  [t run 1] graded, no single headline (a: 1, b: 1)",
                     "  [t run 2] graded, no single headline (a: 1, b: 0)",
                     "  [t run 3] graded, no single headline (a: 1, b: 1)", "", "All 3 runs completed!"])
    assert evalpass.verdicts(log) == ["passed", "failed", "unknown"]
    crashed = "ungraded: verifier_failed (the grader failed, so the agent wasn't scored) at step 'grade': RuntimeError"
    assert evalpass.verdicts(f"  [t run 1] {crashed}\n  [t run 2] below threshold (grade: 0)") == ["infra", "failed"]
    d = run_dir(tmp_path)
    with open(os.path.join(d, "eval.log"), "w") as f:
        f.write(log)
    fails = evalpass.analyze(d)["failures"]
    assert fails["couldn't read the result"] == 1 and fails["graded"] == 1


def test_control_tokens_are_removed(tmp_path):
    d = run_dir(tmp_path)
    evalpass.strip_tokens(os.path.join(d, "out"))
    text = open(os.path.join(d, "out", "x.json")).read()
    assert "SECRET" not in text and "control_token" not in text and "s1" in text


# tables -------------------------------------------------------------------------------------------------------------
def test_tables_have_a_row_per_stack_and_arm_with_median_min_max_and_every_failure():
    U = bench_cli.Unit
    a = SimpleNamespace(n=2000, concurrency=100, steps=10, pause=3.0, k=334)
    lr = [{"n": 2000, "rollouts_per_hour": x, "rollout_s_p50": 30.0, "rollout_s_p95": 40.0, "ready_s_p50": 3.0,
           "ready_s_p95": 10.0, "failures": f, "desktop_hours": 20.0}
          for x, f in ((5000.0, {}), (4800.0, {"setup": 1}), (5200.0, {"infrastructure": 2}))]
    t = bench_cli.load_table(a, ["drums", "local"], {U("load", "local", "fresh"): lr[:1],
                                                     U("load", "drums", "fresh"): lr,
                                                     U("load", "drums", "reset-in-place"): lr[:2]})
    assert "| drums | fresh | 3 | 5,000 [4,800–5,200] |" in t and "| 3 of 6,000 (1 setup, 2 infrastructure) |" in t
    assert "| local | fresh | 1 | 5,000 |" in t and "| 0 of 2,000 |" in t
    assert t.index("| drums | fresh") < t.index("| drums | reset in place") < t.index("| local | fresh")
    ev = [{"wall_s": 1500.0, "passed": 1001, "trials": 1002, "ready_s_p50": 8.0, "ready_s_p95": 12.0,
           "trial_s_p50": 30.0, "failures": {"graded": 1}, "desktop_hours": 9.0, "rc": 0, "round": 1},
          {"wall_s": 1504.0, "passed": 1000, "trials": 1002, "ready_s_p50": 8.2, "ready_s_p95": 12.0,
           "trial_s_p50": 30.0, "failures": {"setup": 1}, "desktop_hours": 9.0, "rc": 1, "round": 2}]
    t = bench_cli.eval_table(a, ["drums"], {U("eval", "drums", "eval"): ev})
    assert "| drums | 2 | 1502.0 [1500.0–1504.0] | 2001/2004 (" in t
    assert "| 3 of 2,004 (1 setup, 1 graded, 1 unclassed) |" in t and "error in r2-drums (exit 1)" in t
    v = [{"wall_to_16_valid_s": 5.5, "variants": 16, "valid": 16, "desktop_minutes": 3.0, "failures": {},
          "invalid": {}},
         {"wall_to_16_valid_s": None, "variants": 16, "valid": 15, "desktop_minutes": 3.0, "failures": {"setup": 1},
          "invalid": {}}]
    t = bench_cli.variants_table(a, ["drums", "local"], {U("variants", "drums", "fork"): v},
                                 {U("variants", "local", "fork"): bench_cli.NO_FORK})
    assert "| drums | fork | 2 | 5.5 (1 of 2 runs without 16 valid) | 31 of 32 |" in t and "| 1 of 32 (1 setup) |" in t
    assert "| local | fork | 0 | no fork on this stack |" in t


def test_eval_table_names_a_run_agent_env_ended_with_an_error():
    U = bench_cli.Unit
    r = {"wall_s": 30.0, "passed": 3, "trials": 3, "ready_s_p50": 8.0, "ready_s_p95": 9.0, "trial_s_p50": 26.0,
         "failures": {}, "desktop_hours": 0.02}
    t = bench_cli.eval_table(SimpleNamespace(k=1, concurrency=100), ["local"],
                             {U("eval", "local", "eval"): [{**r, "round": 1, "rc": 0}, {**r, "round": 2, "rc": 2}]})
    assert "1 run per task" in t and "error in r2-local (exit 2)" in t


def test_relative_out_is_from_where_you_ran_it(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    a = parse("load", "--out", "mine", "--bundle", "/elsewhere")
    assert bench_cli._out_dir(a) == str(tmp_path.resolve() / "mine") or bench_cli._out_dir(a) == str(tmp_path / "mine")
    d = bench_cli._out_dir(parse("all", "--stacks", "drums,local"))
    assert os.path.basename(d).startswith("all-drums-local-")


def test_stats():
    lo, hi = stats.wilson(3006, 3006)
    assert hi == 1.0 and 0.9987 < lo < 0.9988
    assert stats.quantile([5, 1, 3, 2, 4], .5) == 3 and stats.quantile([], .5) is None
    assert stats.med_range([3, None, 1, 2]) == (2, 1, 3)
    assert stats.fmt_mr([None, None]) == "-"
    assert stats.fmt_mr([1501.0, 1500.0, 1505.0], 0, unit=" s", thousands=True) == "1,501 s [1,500–1,505]"
    assert stats.fmt_mr([8.5], 1, unit=" s") == "8.5 s"
    assert stats.fmt_of(3006, 3006) == "3,006 of 3,006 (99.87–100%)" and stats.fmt_of(0, 0) == "0 of 0"


# AgentEnv: what the harness and eval runner use is there --------------------------------------------------------------
def test_the_agentenv_api_the_bench_uses_is_there():
    from agent_env.bundle.parse import parse_bundle  # noqa: F401
    from agent_env.config.loader import ENV_CONFIG_PATH
    from agent_env.env.env import Env
    from agent_env.env.gateway import GatewayMode
    from agent_env.providers import build_sandbox_provider  # noqa: F401
    from agent_env.runner.local_runner import LocalRunner  # noqa: F401
    from agent_env.store.routing import namespace_routing, run_scope  # noqa: F401
    from agent_env.task_step.task_steps.deploy_sandbox import DeploySandboxTaskStep

    assert ENV_CONFIG_PATH == "AGENT_ENV_CONFIG"
    assert GatewayMode.PERFORMANCE
    assert all(hasattr(Env, m) for m in ("get", "deploy", "run_env_params", "reset", "close"))
    assert hasattr(DeploySandboxTaskStep, "execute")


def test_pin_local_sets_only_unset_grader_sandboxes(monkeypatch):
    from agent_env.task_step.task_steps.deploy_sandbox import DeploySandboxTaskStep

    from drums_agentenv.bench import agentenv_run

    seen = []

    async def stub(self, context):
        seen.append(self.sandbox_type)
        return context

    monkeypatch.setattr(DeploySandboxTaskStep, "execute", stub)
    agentenv_run.pin_local_sandboxes()
    for preset in (None, "", "other"):
        step = SimpleNamespace(sandbox_type=preset)
        asyncio.run(DeploySandboxTaskStep.execute(step, "ctx"))
    assert seen == ["local", "local", "other"]


def test_counts_print_with_thousands_separators(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(harness, "id_root", lambda root: "@local/bundle")
    monkeypatch.setattr(evalpass, "user_config_path", lambda root: None)
    monkeypatch.setattr(evalpass, "ensure_eval", lambda root, bundle_id, out: "@local/bundle/eval")
    bench_cli._setup_eval(SimpleNamespace(k=334, concurrency=100, workers=128), str(tmp_path), str(tmp_path))
    assert "334 runs of each of 3 scripted tasks = 1,002 trials per run, 100 at once" in capsys.readouterr().out
    assert bench_cli.PROGRESS["eval"]({"passed": 1002, "trials": 1002, "wall_s": 1500.4, "failures": {}}) == (
        "1,002/1,002 passed in 1,500 s, failures none")
    assert bench_cli.PROGRESS["load"]({"completed": 2000, "n": 2000, "rollouts_per_hour": 5000.2, "failures": {}}) == (
        "2,000/2,000 completed, 5,000 rollouts/h, failures none")
    assert bench_cli.PROGRESS["load"]({"completed": None, "n": 20, "rollouts_per_hour": 0.0, "failures": {}}) == (
        "None/20 completed, 0 rollouts/h, failures none")
