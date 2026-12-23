"""quickstart, doctor and compare against FakeDrums: no network, no Docker, no live AgentEnv run."""

from __future__ import annotations

import io
import json
import os
import subprocess
import sys
import textwrap

import httpx
import pytest

sys.path.insert(0, os.path.dirname(__file__))

from fake_drums import FakeDrums  # noqa: E402

from drums_agentenv import AsyncDrums, cli, credentials, reach  # noqa: E402

ENV_10 = {"ENVIRONMENT_NAME": "desktop-benchlab", "AGENTENV_SETTING_RESOLUTION": "1920x1080",
          "AGENTENV_APP_SETTINGS": json.dumps({"benchlab": {"seed": 10}})}
ENV_11 = {**ENV_10, "AGENTENV_APP_SETTINGS": json.dumps({"benchlab": {"seed": 11}})}


def task(env_id, seed=None, model=False):
    steps = [{"type": "deploy_env", "id": "env", "env_id": env_id,
              "env_params": {"app_settings": {"benchlab": {"seed": seed}}} if seed is not None else {}}]
    steps.append({"type": "prompt_agent", "id": "task", "prompt": "go"} if model else
                 {"type": "run_code", "id": "solve", "code": "true"})
    return steps


@pytest.fixture
def project(tmp_path):
    (tmp_path / "envs" / "desktop-benchlab").mkdir(parents=True)
    (tmp_path / "envs" / "desktop-benchlab" / "env.toml").write_text('type = "computer"\n')
    (tmp_path / "tasks").mkdir()
    for name, steps in {"benchlab-solve-mb-10": task("desktop-benchlab", 10),
                        "mb-11-r1-foreground": task("desktop-benchlab", 11, model=True),
                        "mb-12-r1-foreground": task("desktop-benchlab", 12, model=True),
                        "no-desktop": [{"type": "run_code", "id": "x", "code": "true"}]}.items():
        (tmp_path / "tasks" / f"{name}.json").write_text(json.dumps(steps))
    return tmp_path


@pytest.fixture
def fake(monkeypatch):
    f = FakeDrums(templates=("bl-10", "bl-11"), extra_ports=((27500, 18766), (28000, 5001)))
    f.edge = {"port_url": "http://127.0.0.1:{host_port}", "templates": {"agentenv-computers": ["bl-10", "bl-11"]},
              "template_env": {"bl-10": ENV_10, "bl-11": ENV_11}, "port_map": {"18765": 18766}}
    f.templates_list = [{"id": "bl-10"}, {"id": "bl-11"}]
    real_handle = f.handle

    async def handle(request):
        if request.url.path == "/v1/health":
            return httpx.Response(200, json={"version": "0.4.3"})
        if request.url.path == "/v1/checkpoints":
            return httpx.Response(200, json=f.templates_list)
        return await real_handle(request)
    f.handle = handle
    monkeypatch.setattr(cli, "AsyncDrums", lambda url, token, **kw: AsyncDrums(
        url, token, transport=httpx.MockTransport(handle), retries=1, busy_wait_s=kw.get("busy_wait_s", 0.2)))
    real_client = httpx.AsyncClient
    card = httpx.MockTransport(lambda r: httpx.Response(200, json={"name": "computer"}))
    monkeypatch.setattr(httpx, "AsyncClient", lambda *a, **kw: real_client(*a, **{"transport": card, **kw}))
    monkeypatch.setenv("DRUMS_TOKEN", "drums_pk_test")
    monkeypatch.setenv("DRUMS_URL", "https://drums.example.com")
    monkeypatch.delenv("DRUMS_CONTAINER_REACH", raising=False)
    monkeypatch.setattr(reach, "_mode", "auto")
    return f


class Docker:
    """``docker`` on PATH: ``docker info`` answers with ``info_rc``, the container check with ``rc``; every other
    command runs for real."""

    def __init__(self, monkeypatch, kind="engine", rc=0, stderr="", info_rc=0, info_stderr=""):
        self.cmds = []
        real_run, real_which = subprocess.run, cli.shutil.which
        monkeypatch.setattr(reach, "docker_kind", lambda: kind)
        monkeypatch.setattr(reach, "bridge_gateway", lambda: "172.17.0.1")
        self.exposed = []
        monkeypatch.setattr(reach.RELAY, "expose", lambda listen, port, **kw: self.exposed.append((listen, port)))
        monkeypatch.setattr(reach.RELAY, "release", lambda port: None)
        monkeypatch.setattr(cli.shutil, "which", lambda n: "/usr/bin/docker" if n == "docker" else real_which(n))

        def run(cmd, *a, **kw):
            if cmd[:2] == ["docker", "info"]:
                return subprocess.CompletedProcess(cmd, info_rc, "27.3.1\n" if info_rc == 0 else "", info_stderr)
            if cmd and cmd[0] == "docker":
                self.cmds.append(cmd)
                return subprocess.CompletedProcess(cmd, rc, "", stderr)
            return real_run(cmd, *a, **kw)
        monkeypatch.setattr(subprocess, "run", run)


def run_cli(*argv) -> int:
    return cli.main(list(argv))


# parsing a run's result -------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("out,kind", [
    ("Completed step [3/3]\npassed (grade: 1)\nTask completed!", "passed"),
    ("below threshold (grade: 0, needs 1); failed: window", "failed"),
    ("ungraded: infra_environment (the environment didn't deploy) at step 'env': TimeoutError", "infra"),
    ("ungraded: task_error (the task's own step failed; fix the task)", "failed"),
    ("failed at step 'env': RuntimeError: x", "infra"),
    ("failed at step 'task': claude CLI timed out", "failed"),
    ("[run 2] passed (grade: 1)", "passed"),
    ("Traceback ...\nConfigError: needs url", "unknown"),
])
def test_outcome_of_reads_agent_envs_result_line(out, kind):
    assert cli.outcome_of(out)[0] == kind


def test_classify_prefers_the_recorded_result():
    ev = [{"ev": "result", "result": "ungraded", "cause": "infra_agent_setup"}]
    assert cli._classify(ev, "", 1)[0] == "infra"
    assert cli._classify([{"ev": "result", "result": "below_threshold", "cause": "none"}], "", 0)[0] == "failed"
    assert cli._classify([], "no result line at all", 1)[0] == "infra"


# which tasks are ready ---------------------------------------------------------------------------------------------------
def test_tasks_are_ready_when_a_template_bakes_in_their_env_and_app_settings(project):
    tasks, problem = cli.project_tasks(str(project))
    assert problem is None and len(tasks) == 4
    ready, missing, none = cli.match_tasks(tasks, {"bl-10": ENV_10, "bl-11": ENV_11}, ["bl-10", "bl-11"])
    assert sorted(t["name"] for t in ready) == ["benchlab-solve-mb-10", "mb-11-r1-foreground"]
    assert [t["name"] for t in missing] == ["mb-12-r1-foreground"] and "seed\": 12" in missing[0]["why"]
    assert [t["name"] for t in none] == ["no-desktop"]
    assert all(t["id"].endswith("/" + t["name"]) and t["id"].startswith("@local/") for t in tasks)
    assert {t["name"]: t["scripted"] for t in ready} == {"benchlab-solve-mb-10": True, "mb-11-r1-foreground": False}
    # a template that is out of date (not in the usable list) doesn't count
    ready, _, _ = cli.match_tasks(tasks, {"bl-10": ENV_10, "bl-11": ENV_11}, ["bl-11"])
    assert [t["name"] for t in ready] == ["mb-11-r1-foreground"]


def test_not_a_bundle_says_where_to_run(tmp_path):
    tasks, problem = cli.project_tasks(str(tmp_path))
    assert tasks == [] and "--project" in problem


# this machine ----------------------------------------------------------------------------------------------------------
def test_machine_checks_pass_here(capsys):
    r = cli.Report()
    assert cli.check_machine(r) and r.failed == 0
    assert "drums provider registered" in capsys.readouterr().out


def test_old_python_is_refused_with_what_to_do(capsys):
    r = cli.Report()
    assert not cli.check_machine(r, python=(3, 11, 3))
    out = capsys.readouterr().out
    assert "FAIL  Python 3.11.3" in out and "3.11.4 or later" in out and "venv" in out


def test_missing_agentenv_says_where_to_install(monkeypatch, capsys):
    monkeypatch.setitem(sys.modules, "agent_env", None)
    r = cli.Report()
    assert not cli.check_machine(r)
    out = capsys.readouterr().out
    assert "FAIL  AgentEnv (agentenv-framework)" in out and "pip install agentenv-framework==0.9.1714" in out


def test_agent_env_on_path_from_another_python_is_caught(monkeypatch, tmp_path, capsys):
    other = tmp_path / "bin"
    other.mkdir()
    py = other / "python"
    py.write_text("#!/bin/sh\nexit 1\n")          # a Python without drums-agentenv
    py.chmod(0o755)
    script = other / "agent-env"
    script.write_text(f"#!{py}\n")
    script.chmod(0o755)
    monkeypatch.setenv("PATH", f"{other}{os.pathsep}{os.environ['PATH']}")
    r = cli.Report()
    assert not cli.check_machine(r)
    assert f"{py} -m pip install drums-agentenv" in capsys.readouterr().out


def test_the_sh_trampoline_pip_writes_for_paths_with_spaces_is_read(tmp_path):
    script = tmp_path / "agent-env"
    script.write_text("#!/bin/sh\n'''exec' '/opt/my envs/aenv/bin/python' \"$0\" \"$@\"\n' '''\nimport sys\n")
    assert cli._interpreter_of(str(script)) == "/opt/my envs/aenv/bin/python"
    plain = tmp_path / "agent-env2"
    plain.write_text("#!/bin/sh -e\n")
    assert cli._interpreter_of(str(plain)) == "/bin/sh"


def test_agent_env_from_this_venv_passes(monkeypatch, capsys):
    monkeypatch.setenv("PATH", f"{os.path.dirname(sys.executable)}{os.pathsep}{os.environ['PATH']}")
    r = cli.Report()
    assert cli.check_machine(r) and r.failed == 0
    assert "ok    agent-env command" in capsys.readouterr().out


# doctor ----------------------------------------------------------------------------------------------------------------
def test_doctor_checks_the_agent_container_through_the_relay(fake, monkeypatch, capsys):
    d = Docker(monkeypatch, kind="engine")
    assert run_cli("doctor") == 0
    out = capsys.readouterr().out
    assert "ok    agent container reaches the desktop  relayed from the Docker bridge (172.17.0.1)" in out
    cmd = d.cmds[0]
    assert "--entrypoint" in cmd and cmd[-1].startswith("http://host.docker.internal:")
    assert cmd[-1].endswith("/.well-known/agent-env.json")
    assert d.exposed and d.exposed[0][0] == "172.17.0.1"
    assert all(s["state"] == "destroyed" for s in fake.slots.values())


def test_doctor_passes_when_some_mapped_templates_belong_to_another_image(fake, monkeypatch, capsys):
    # one computer image per host: templates of the other images stay listed, marked stale, until a switch
    Docker(monkeypatch, kind="engine")
    fake.edge["templates"]["agentenv-computers-g02"] = ["g02-a"]
    fake.templates_list = [{"id": "bl-10"}, {"id": "bl-11"}, {"id": "g02-a", "stale": True}]
    assert run_cli("doctor") == 0
    out = capsys.readouterr().out
    assert "FAIL" not in out
    assert "warn  templates of another image  g02-a" in out
    fake.edge["templates"]["agentenv-computers-g03"] = ["g03-a"]          # mapped and not on the host at all
    assert run_cli("doctor") == 1
    assert "the host is missing 1 template(s) the endpoint lists (g03-a)" in capsys.readouterr().out


def test_doctor_names_the_firewall_when_the_relay_gets_no_answer(fake, monkeypatch, capsys):
    Docker(monkeypatch, kind="engine", rc=7, stderr="curl: (28) Connection timed out")
    assert run_cli("doctor") == 1
    out = capsys.readouterr().out
    assert "FAIL  agent container reaches the desktop" in out and "iptables -I INPUT -i docker0" in out


def test_doctor_on_docker_desktop_only_rewrites(fake, monkeypatch, capsys):
    d = Docker(monkeypatch, kind="desktop")
    assert run_cli("doctor") == 0
    assert "as host.docker.internal" in capsys.readouterr().out
    assert d.exposed == [] and "--add-host" not in d.cmds[0] or sys.platform.startswith("linux")


def test_doctor_without_docker_warns_and_passes(fake, monkeypatch, capsys):
    real_which = cli.shutil.which
    monkeypatch.setattr(cli.shutil, "which", lambda n: None if n == "docker" else real_which(n))
    assert run_cli("doctor") == 0
    assert "warn  agent container reaches the desktop  no docker here" in capsys.readouterr().out


def test_doctor_with_a_missing_probe_image_warns(fake, monkeypatch, capsys):
    Docker(monkeypatch, rc=125, stderr="Unable to find image 'curlimages/curl:8.11.1' locally\nerror pulling")
    assert run_cli("doctor") == 0
    assert "--probe-image" in capsys.readouterr().out


def test_bad_key_says_what_to_do(monkeypatch, capsys):
    monkeypatch.setattr(cli, "AsyncDrums", lambda url, token, **kw: AsyncDrums(
        url, token, transport=httpx.MockTransport(lambda r: httpx.Response(401, json={})), retries=1))
    monkeypatch.setenv("DRUMS_TOKEN", "bad")
    assert run_cli("doctor", "--url", "https://drums.example.com") == 1
    out = capsys.readouterr().out
    assert "FAIL  key accepted" in out and "Run `drums-agentenv login` again" in out and "bad" not in out


def test_no_templates_is_a_failure_for_quickstart(fake, monkeypatch, project, capsys):
    Docker(monkeypatch)
    fake.templates_list = []
    assert run_cli("quickstart", "--project", str(project)) == 1
    out = capsys.readouterr().out
    assert "FAIL  templates" in out and "the endpoint has no templates yet" in out


# login: the key, then doctor's checks ----------------------------------------------------------------------------------
def test_login_saves_the_key_then_makes_doctors_checks(fake, monkeypatch, capsys):
    Docker(monkeypatch, kind="engine")
    monkeypatch.setattr(sys, "stdin", io.StringIO(""))           # not a terminal: the key comes from DRUMS_TOKEN
    assert run_cli("login") == 0
    out = capsys.readouterr().out
    for line in ("this machine", "ok    Docker 27.3.1  running", "the Drums host https://drums.example.com",
                 "ok    endpoint answers, key accepted", "ok    saved for this user", "ok    templates  2: bl-10, bl-11",
                 "ok    create a desktop from bl-10", "ok    agent container reaches the desktop", "ok    reset in place",
                 "all checks passed", "next: from your project folder, agent-env task run --id TASK --env-sandbox drums"):
        assert line in out, line
    assert out.index("saved for this user") < out.index("create a desktop")
    assert "FAIL" not in out and "drums_pk_test" not in out
    assert credentials.load() == {"url": "https://drums.example.com", "token": "drums_pk_test"}
    assert all(s["state"] == "destroyed" for s in fake.slots.values())


def test_login_keeps_the_key_when_a_check_fails_and_says_to_run_doctor(fake, monkeypatch, capsys):
    Docker(monkeypatch, kind=None, info_rc=1, info_stderr="Cannot connect to the Docker daemon at "
           "unix:///var/run/docker.sock. Is the docker daemon running?")
    monkeypatch.setattr(sys, "stdin", io.StringIO(""))
    assert run_cli("login") == 1
    out = capsys.readouterr().out
    assert "FAIL  Docker" in out and "sudo systemctl start docker" in out
    assert "1 check(s) failed. Your key is saved: do what each FAIL says, then run drums-agentenv doctor" in out
    assert credentials.load()["token"] == "drums_pk_test"
    assert run_cli("doctor") == 1                                  # doctor makes the same checks, with the saved key
    assert "FAIL  Docker" in capsys.readouterr().out


def test_login_says_the_host_has_no_templates_yet(fake, monkeypatch, capsys):
    Docker(monkeypatch)
    fake.templates_list, fake.edge["templates"], fake.edge["template_env"] = [], {}, {}    # before the first push-image
    monkeypatch.setattr(sys, "stdin", io.StringIO(""))
    assert run_cli("login") == 0
    out = capsys.readouterr().out
    assert "warn  templates  none yet" in out and "create a desktop" not in out and "all checks passed" in out


# quickstart ------------------------------------------------------------------------------------------------------------
def test_quickstart_lists_ready_tasks_and_needs_no_config(fake, monkeypatch, project, capsys):
    Docker(monkeypatch)
    assert run_cli("quickstart", "--project", str(project), "--no-run") == 0
    out = capsys.readouterr().out
    assert "ready on this host: 2 of 4 task(s)" in out
    assert "/benchlab-solve-mb-10" in out and "/mb-12-r1-foreground: no template bakes in desktop-benchlab" in out
    assert "ok    project config  nothing to add" in out
    assert not (project / ".agentenv" / "config.toml").exists()


def test_quickstart_writes_the_config_and_runs_a_scripted_task(fake, monkeypatch, project, capsys):
    d = Docker(monkeypatch)
    real_run = subprocess.run
    ran = []

    def run(cmd, *a, **kw):
        if "task" in cmd and "run" in cmd:
            ran.append((cmd, kw.get("cwd")))
            return subprocess.CompletedProcess(cmd, 0, "Completed step [2/2]: run_code\npassed (solve: 1)\n", "")
        return real_run(cmd, *a, **kw)
    monkeypatch.setattr(subprocess, "run", run)
    d.cmds = []
    assert run_cli("quickstart", "--project", str(project), "--write-config") == 0
    out = capsys.readouterr().out
    assert "added the drums endpoint" in out
    cfg = (project / ".agentenv" / "config.toml").read_text()
    assert 'url = "https://drums.example.com"' in cfg and "token =" not in cfg
    cmd, cwd = ran[0]
    assert cmd[cmd.index("--id") + 1].endswith("/benchlab-solve-mb-10") and cmd[-2:] == ["--env-sandbox", "drums"]
    assert cwd == str(project)
    assert "ok    PASS @local/" in out and "all checks passed" in out


def test_quickstart_explains_a_task_missing_from_the_store(fake, monkeypatch, project, capsys):
    Docker(monkeypatch)
    (project / ".agentenv").mkdir()
    (project / ".agentenv" / "config.toml").write_text(
        '[sandbox.providers.drums.config]\nurl = "https://drums.example.com"\ntoken = "env:DRUMS_TOKEN"\n')
    real_run = subprocess.run

    def run(cmd, *a, **kw):
        if "task" in cmd and "run" in cmd:
            return subprocess.CompletedProcess(cmd, 1, "", "Error: task @local/x/benchlab-solve-mb-10 not found\n")
        return real_run(cmd, *a, **kw)
    monkeypatch.setattr(subprocess, "run", run)
    assert run_cli("quickstart", "--project", str(project)) == 0          # not a Drums failure: a warning
    out = capsys.readouterr().out
    assert "FAIL" not in out and "warn  no task ran end to end" in out
    assert "agent-env run . --task benchlab-solve-mb-10" in out and "checks passed; no task ran end to end" in out
    assert run_cli("quickstart", "--project", str(project), "--task", "@local/x/benchlab-solve-mb-10") == 1
    assert "FAIL" in capsys.readouterr().out                               # the task you named: a failure


def test_quickstart_runs_the_next_scripted_task_when_one_isnt_in_the_store(fake, monkeypatch, project, capsys):
    Docker(monkeypatch)
    (project / "tasks" / "benchlab-solve-mb-11.json").write_text(json.dumps(task("desktop-benchlab", 11)))
    real_run = subprocess.run
    ran = []

    def run(cmd, *a, **kw):
        if "task" in cmd and "run" in cmd:
            ran.append(cmd[cmd.index("--id") + 1])
            if ran[-1].endswith("benchlab-solve-mb-10"):
                return subprocess.CompletedProcess(cmd, 1, "", f"Error: Task {ran[-1]} not found\n")
            return subprocess.CompletedProcess(cmd, 0, "Run COMPLETED\npassed (grade: 1)\n", "")
        return real_run(cmd, *a, **kw)
    monkeypatch.setattr(subprocess, "run", run)
    assert run_cli("quickstart", "--project", str(project)) == 0
    out = capsys.readouterr().out
    assert [x.rsplit("/", 1)[-1] for x in ran] == ["benchlab-solve-mb-10", "benchlab-solve-mb-11"]
    assert "not in your AgentEnv store: it hasn't run on this machine yet" in out
    assert "ok    PASS @local/" in out and "benchlab-solve-mb-11" in out and "FAIL" not in out


# compare ---------------------------------------------------------------------------------------------------------------
FAKE_AGENT_ENV = textwrap.dedent("""\
    # stands in for `python -m drums_agentenv.timed FILE task run --id ID --env-sandbox P ...`
    import json, sys
    args = sys.argv[1:]
    if args[:2] == ["-m", "agent_env.cli"]:          # compare's store check: agent-env task get --id ID
        assert args[2:4] == ["task", "get"], args
        tid = args[args.index("--id") + 1]
        if tid.endswith({unstored!r}):
            print(f"Error: Task {{tid}} not found", file=sys.stderr)
            sys.exit(1)
        print("{{}}")
        sys.exit(0)
    assert args[:2] == ["-m", "drums_agentenv.timed"], args
    tf, rest = args[2], args[3:]
    tid, prov = rest[rest.index("--id") + 1], rest[rest.index("--env-sandbox") + 1]
    infra = prov == "local" and tid.endswith("mb-11-r1-foreground")
    check = tid.endswith({ungraded!r})                # a task no step grades: AgentEnv says unscored
    with open(tf, "a") as f:
        f.write(json.dumps({{"ev": "deploy_env", "secs": 30.0 if prov == "local" else 1.0, "ok": not infra}}) + "\\n")
        f.write(json.dumps({{"ev": "result", "result": "ungraded" if infra or check else "passed",
                            "cause": "infra_environment" if infra else "none"}}) + "\\n")
    print("ungraded: infra_environment" if infra else "unscored: no step grades this task" if check else
          "passed (solve: 1)")
    sys.exit(1 if infra else 0)
    """)


def test_compare_runs_both_providers_and_prints_the_table(fake, monkeypatch, project, tmp_path, capsys):
    script = tmp_path / "fake_agent_env.py"
    script.write_text(FAKE_AGENT_ENV.format(unstored="(none)", ungraded="(none)"))
    exe = tmp_path / "fake-python"
    exe.write_text(f'#!/bin/sh\nexec "{sys.executable}" "{script}" "$@"\n')     # the venv path may have spaces
    exe.chmod(0o755)
    monkeypatch.setattr(sys, "executable", str(exe))
    out_dir = tmp_path / "cmp"
    assert run_cli("compare", "--project", str(project), "--ready", "5", "--out", str(out_dir),
                   "--", "--agent-model", "m") == 0
    out = capsys.readouterr().out
    rows = {line.split("  ")[1].strip(): line for line in out.splitlines() if line.startswith("  ")
            and len(line.split("  ")) > 2}
    assert "local Docker" in out and "Drums" in out
    assert "1/2" in rows["passed"] and "2/2" in rows["passed"]
    assert rows["infra failures"].split()[-2:] == ["1", "0"]
    assert rows["desktop ready p50"].split()[-4:] == ["30.0", "s", "1.0", "s"]
    summary = json.loads((out_dir / "summary.json").read_text())
    assert summary["passthrough"] == ["--agent-model", "m"]
    assert [r["provider"] for r in summary["summary"]] == ["local", "drums"]


def fake_agent_env(monkeypatch, tmp_path, unstored="(none)", ungraded="(none)"):
    script = tmp_path / "fake_agent_env.py"
    script.write_text(FAKE_AGENT_ENV.format(unstored=unstored, ungraded=ungraded))
    exe = tmp_path / "fake-python"
    exe.write_text(f'#!/bin/sh\nexec "{sys.executable}" "{script}" "$@"\n')
    exe.chmod(0o755)
    monkeypatch.setattr(sys, "executable", str(exe))


def test_compare_ready_takes_only_tasks_in_the_store(fake, monkeypatch, project, tmp_path, capsys):
    fake_agent_env(monkeypatch, tmp_path, unstored="benchlab-solve-mb-10")
    out_dir = tmp_path / "cmp"
    assert run_cli("compare", "--project", str(project), "--ready", "5", "--out", str(out_dir)) == 0
    out = capsys.readouterr().out
    assert "skipped 1 ready task(s) not in your AgentEnv store yet" in out
    assert "agent-env run . --task benchlab-solve-mb-10" in out
    summary = json.loads((out_dir / "summary.json").read_text())
    assert [t.rsplit("/", 1)[-1] for t in summary["tasks"]] == ["mb-11-r1-foreground"]


def test_compare_stops_on_a_named_task_not_in_the_store(fake, monkeypatch, project, tmp_path):
    fake_agent_env(monkeypatch, tmp_path, unstored="benchlab-solve-mb-10")
    tid = f"@local/{project}/benchlab-solve-mb-10"
    with pytest.raises(SystemExit, match="Not in your AgentEnv store yet: .*benchlab-solve-mb-10.*run it once on local "
                                         "Docker"):
        run_cli("compare", "--project", str(project), tid)


def test_compare_takes_graded_tasks_first_and_counts_unscored_ones_apart(fake, monkeypatch, project, tmp_path,
                                                                          capsys):
    graded = task("desktop-benchlab", 11) + [{"type": "run_container_unit_tests_verifier", "id": "grade",
                                               "sandbox_name": "grader", "container_name": "grade",
                                               "command": "true", "reward_path": "/r.txt"}]
    (project / "tasks" / "benchlab-solve-mb-11.json").write_text(json.dumps(graded))
    fake_agent_env(monkeypatch, tmp_path, ungraded="benchlab-solve-mb-10")
    out_dir = tmp_path / "cmp"
    assert run_cli("compare", "--project", str(project), "--ready", "2", "--scripted", "--out", str(out_dir)) == 0
    out = capsys.readouterr().out
    summary = json.loads((out_dir / "summary.json").read_text())
    assert [t.rsplit("/", 1)[-1] for t in summary["tasks"]] == ["benchlab-solve-mb-11", "benchlab-solve-mb-10"]
    rows = {line.split("  ")[1].strip(): line for line in out.splitlines() if line.startswith("  ")
            and len(line.split("  ")) > 2}
    assert rows["passed"].split()[-2:] == ["1/2", "1/2"]
    assert rows["graded, not passed"].split()[-2:] == ["0", "0"]
    assert rows["no grader (unscored)"].split()[-2:] == ["1", "1"]
    assert "no grader: the run went to the end, and no step of the task grades it" in out


def test_quickstart_says_a_task_with_no_grader_ran_but_has_no_pass_or_fail(fake, monkeypatch, project, capsys):
    Docker(monkeypatch)
    real_run = subprocess.run

    def run(cmd, *a, **kw):
        if "task" in cmd and "run" in cmd:
            return subprocess.CompletedProcess(cmd, 0, "Run COMPLETED\nunscored: no step grades this task\n", "")
        return real_run(cmd, *a, **kw)
    monkeypatch.setattr(subprocess, "run", run)
    assert run_cli("quickstart", "--project", str(project)) == 0
    out = capsys.readouterr().out
    assert "ran end to end on Drums; no step of this task grades it, so it has no pass or fail" in out
    assert "FAIL" not in out


def test_compare_needs_tasks(fake, project):
    with pytest.raises(SystemExit, match="Name the tasks"):
        run_cli("compare", "--project", str(project))


def test_timed_finds_its_hook_points_in_this_agentenv(tmp_path):
    tf = tmp_path / "t.jsonl"
    p = subprocess.run([sys.executable, "-m", "drums_agentenv.timed", str(tf), "task", "run", "--help"],
                       capture_output=True, text=True, timeout=120)
    assert p.returncode == 0 and "--env-sandbox" in p.stdout
    missing = [json.loads(line)["what"] for line in (tf.read_text().splitlines() if tf.exists() else [])
               if json.loads(line).get("ev") == "hook_missing"]
    try:                                  # AgentEnv before 0.9.1714 has no result_line: compare reads the output then
        import agent_env.task.result_line  # noqa: F401
        assert missing == []
    except ImportError:
        assert missing == ["result"]


def test_compares_started_in_the_same_second_get_their_own_folders(tmp_path):
    from drums_agentenv import cli
    a = cli.new_compare_dir(str(tmp_path), stamp="20261217-190000")
    b = cli.new_compare_dir(str(tmp_path), stamp="20261217-190000")
    assert a != b and os.path.isdir(a) and os.path.isdir(b)
    assert os.path.basename(a) == "drums-compare-20261217-190000"
    assert os.path.basename(b).startswith("drums-compare-20261217-190000-")


# every failure, in plain words with the next step ------------------------------------------------------------------------
def test_doctor_says_docker_is_not_running(fake, monkeypatch, capsys):
    Docker(monkeypatch, kind=None, info_rc=1, info_stderr="Cannot connect to the Docker daemon at "
           "unix:///var/run/docker.sock. Is the docker daemon running?")
    assert run_cli("doctor") == 1
    out = capsys.readouterr().out
    assert "FAIL  Docker" in out and "installed but not running" in out and "sudo systemctl start docker" in out
    assert "warn  agent container reaches the desktop  not checked: Docker isn't answering here" in out


def test_doctor_says_this_user_may_not_use_docker(fake, monkeypatch, capsys):
    Docker(monkeypatch, kind=None, info_rc=1, info_stderr="permission denied while trying to connect to the Docker "
           "daemon socket at unix:///var/run/docker.sock")
    assert run_cli("doctor") == 1
    assert "sudo usermod -aG docker $USER" in capsys.readouterr().out


def test_doctor_says_when_agent_containers_cant_reach_the_endpoint(fake, monkeypatch, capsys):
    fake.edge["port_url"] = "https://drums.example.com/p/s3cret/{host_port}"
    Docker(monkeypatch, kind="engine", rc=7,
           stderr="curl: (28) Failed to connect to drums.example.com port 443 after 10002 ms: Timeout was reached")
    assert run_cli("doctor") == 1
    out = capsys.readouterr().out
    assert "FAIL  agent container reaches the desktop" in out
    assert "A container on this machine can't reach drums.example.com:443" in out
    assert "Allow containers' outbound HTTPS to drums.example.com" in out


def test_doctor_says_the_host_may_be_stopped(monkeypatch, capsys):
    def refuse(request):
        raise httpx.ConnectError("[Errno 111] Connection refused")
    monkeypatch.setattr(cli, "AsyncDrums", lambda url, token, **kw: AsyncDrums(
        url, token, transport=httpx.MockTransport(refuse), retries=0))
    monkeypatch.setenv("DRUMS_TOKEN", "drums_pk_test")
    assert run_cli("doctor", "--url", "https://drums.example.com") == 1
    out = capsys.readouterr().out
    assert "FAIL  reach the Drums host" in out and "The host may be stopped: ask your Drums contact to start it" in out


def test_doctor_says_the_host_is_full(fake, monkeypatch, capsys):
    Docker(monkeypatch)
    fake.full = True
    assert run_cli("doctor", "--busy-wait-s", "0.2") == 1
    out = capsys.readouterr().out
    assert "FAIL  create a desktop from bl-10" in out and "The Drums host is full" in out and "a lower --k" in out


@pytest.mark.parametrize("version,line", [
    ("0.9.1800", "warn  AgentEnv 0.9.1800 is untested"),
    ("0.9.1400", "FAIL  AgentEnv 0.9.1400"),
    ("0.9.1714", "ok    AgentEnv 0.9.1714  drums provider registered; a tested version"),
])
def test_doctor_names_the_agentenv_version_and_whether_it_was_tested(fake, monkeypatch, capsys, version, line):
    import importlib.metadata
    real = importlib.metadata.version
    monkeypatch.setattr(importlib.metadata, "version", lambda n: version if n == "agentenv-framework" else real(n))
    Docker(monkeypatch)
    rc = run_cli("doctor", "--no-desktop")
    out = capsys.readouterr().out
    assert line in out
    assert rc == (1 if version == "0.9.1400" else 0)
    if version == "0.9.1400":
        assert "pip install agentenv-framework==0.9.1714" in out


def test_quickstart_puts_tasks_for_computers_the_host_doesnt_serve_aside(fake, monkeypatch, project, capsys):
    (project / "envs" / "desktop-s02").mkdir()
    (project / "envs" / "desktop-s02" / "env.toml").write_text('type = "computer"\n')
    (project / "tasks" / "cdb-g02-calc.json").write_text(json.dumps(task("desktop-s02", model=True)))
    Docker(monkeypatch)
    assert run_cli("quickstart", "--project", str(project), "--no-run") == 0
    out = capsys.readouterr().out
    assert "not on this host: 1 task(s) need a computer it doesn't serve: desktop-s02 (1)" in out
    assert "agent-env task run --id TASK-ID --env-sandbox local" in out
    assert "ok    computers this host serves  desktop-benchlab" in out


# a run's result in each tested AgentEnv version's words (the parsing: tests/test_outcome.py) --------------------------
def agentenv_output(name: str) -> str:
    with open(os.path.join(os.path.dirname(__file__), "fixtures", "agentenv", f"{name}.txt")) as f:
        return f.read()


def ran(monkeypatch, rc: int, out: str):
    real = subprocess.run

    def run(cmd, *a, **kw):
        if "task" in cmd and "run" in cmd:
            return subprocess.CompletedProcess(cmd, rc, out, "")
        return real(cmd, *a, **kw)
    monkeypatch.setattr(subprocess, "run", run)


@pytest.mark.parametrize("name", ["0.9.1497-pass", "0.9.1683-pass", "0.9.1683-pass-drums", "0.9.1714-pass"])
def test_quickstart_passes_a_passing_run_on_every_tested_version(fake, monkeypatch, project, capsys, name):
    Docker(monkeypatch)
    ran(monkeypatch, 0, agentenv_output(name))
    assert run_cli("quickstart", "--project", str(project)) == 0
    out = capsys.readouterr().out
    assert "ok    PASS @local/" in out and "(passed (grade: 1))" in out and "FAIL" not in out


def test_quickstart_says_plainly_when_it_cant_read_the_result(fake, monkeypatch, project, capsys):
    Docker(monkeypatch)
    ran(monkeypatch, 0, "Run done, all good\nTask completed!\n")
    assert run_cli("quickstart", "--project", str(project)) == 0
    out = capsys.readouterr().out
    assert "FAIL" not in out
    assert "warn" in out and "can't read the result" in out and "doesn't mean the task failed" in out
    assert "Task completed!" in out


def test_quickstart_fails_a_run_that_exited_without_a_result(fake, monkeypatch, project, capsys):
    Docker(monkeypatch)
    ran(monkeypatch, 1, "Traceback (most recent call last):\nConfigError: needs url\n")
    assert run_cli("quickstart", "--project", str(project)) == 1
    out = capsys.readouterr().out
    assert "FAIL" in out and "agent-env exited 1 before the run had a result" in out


def test_compare_counts_an_unreadable_result_apart():
    assert cli._classify([], "Run done, all good\nTask completed!", 0)[0] == "unread"
    assert cli._classify([], agentenv_output("0.9.1683-pass-drums"), 0)[0] == "passed"
    assert cli._classify([], agentenv_output("0.9.1683-infra"), 1)[0] == "infra"
    rows = [cli.summarize({"provider": "drums", "wall_s": 1.0, "trials": [
        {"outcome": "unread", "desktop_ready_s": [], "unmeasured": []},
        {"outcome": "passed", "desktop_ready_s": [], "unmeasured": []}]})]
    assert rows[0]["unread"] == 1 and rows[0]["infra"] == 0
    assert "couldn't read the result" in cli.table(rows)


def test_quickstart_passes_a_run_whose_two_graders_scored_1(fake, monkeypatch, project, capsys):
    Docker(monkeypatch)
    ran(monkeypatch, 0, agentenv_output("0.9.1714-two-graders-pass"))
    assert run_cli("quickstart", "--project", str(project)) == 0
    out = capsys.readouterr().out
    assert "ok    PASS @local/" in out and "FAIL" not in out
