"""A run's result read from `agent-env task run` output, in the words each tested AgentEnv version prints.

tests/fixtures/agentenv holds real output of `agent-env task run --id @local/~/cdb/benchlab-solve-mb-10` (Cua Driver
Bench), captured on Linux on 2026-12-21: VERSION-pass on local Docker, VERSION-k2 with --k 2 on local Docker,
VERSION-infra on Drums with the host unreachable, and 0.9.1683-pass-drums on a Drums host (its port URL replaced).
0.9.1714 prints a result line ("passed (grade: 1)"); 0.9.1497 and 0.9.1683 end a run with "Run COMPLETED" or
"Run FAILED: ..." after each grader's "score (verifier_id=grade): 1.0".
"""

from __future__ import annotations

import os

import pytest

from drums_agentenv import cli, compat

FIXTURES = os.path.join(os.path.dirname(__file__), "fixtures", "agentenv")
VERSIONS = compat.TESTED_AGENTENV


def output(name: str) -> str:
    with open(os.path.join(FIXTURES, f"{name}.txt")) as f:
        return f.read()


def graded_0(text: str, run: str = "") -> str:
    """The same output with the grader's score 0 for one run ("" for a single run), as each version prints it."""
    return (text.replace(f"{run}score (verifier_id=grade): 1.0", f"{run}score (verifier_id=grade): 0.0")
                .replace(f"{run}passed (grade: 1)", f"{run}scored below 1 (grade: 0)"))


def test_every_tested_version_has_its_output_here():
    for version in VERSIONS:
        for case in ("pass", "k2", "infra"):
            assert os.path.exists(os.path.join(FIXTURES, f"{version}-{case}.txt")), f"{version}-{case}"


@pytest.mark.parametrize("version", VERSIONS)
def test_a_passing_run_reads_passed(version):
    kind, line = cli.outcome_of(output(f"{version}-pass"))
    assert kind == "passed", line
    assert "grade: 1" in line


@pytest.mark.parametrize("version", VERSIONS)
def test_two_passing_runs_read_passed(version):
    assert cli.outcome_of(output(f"{version}-k2"))[0] == "passed"


@pytest.mark.parametrize("version", VERSIONS)
def test_a_run_graded_0_reads_failed(version):
    kind, line = cli.outcome_of(graded_0(output(f"{version}-pass")))
    assert kind == "failed", line
    assert "below 1" in line


@pytest.mark.parametrize("version", VERSIONS)
@pytest.mark.parametrize("which", ["[run 1] ", "[run 2] "])
def test_one_of_two_runs_graded_0_reads_failed(version, which):
    text = graded_0(output(f"{version}-k2"), which)
    assert text != output(f"{version}-k2")
    assert cli.outcome_of(text)[0] == "failed"


@pytest.mark.parametrize("version", VERSIONS)
def test_a_desktop_that_never_came_up_reads_infra_with_the_reason(version):
    kind, line = cli.outcome_of(output(f"{version}-infra"))
    assert kind == "infra", line
    assert "Can't reach the Drums host" in line


def test_the_drums_run_on_0_9_1683_that_read_as_no_result_now_reads_passed():
    kind, line = cli.outcome_of(output("0.9.1683-pass-drums"))
    assert (kind, line) == ("passed", "passed (grade: 1)")


@pytest.mark.parametrize("version", VERSIONS)
def test_output_cut_off_before_the_run_ended_is_unknown(version):
    text = output(f"{version}-pass")
    cut = text[:text.index("Completed step [11/11]")]
    assert cli.outcome_of(cut) == ("unknown", "")


@pytest.mark.parametrize("text,kind", [
    ("Completed step [11/11]: run_container_unit_tests_verifier (id=grade)\nRun CANCELED\nTask cancelled.", "cancelled"),
    ("Failed step [7/11]: prompt_agent (id=task)\nRun FAILED: claude CLI timed out", "failed"),
    ("Failed step [1/11]: deploy_env (id=env)\nRun FAILED: TimeoutError", "infra"),
    ("Run FAILED: the run raised", "infra"),
    ("Completed step [3/3]: run_code (id=solve)\nRun COMPLETED\nTask completed!", "unscored"),   # no grader
    ("score (verifier_id=a): 1.0\nscore (verifier_id=b): 0.5\nRun COMPLETED", "failed"),
    ("score (verifier_id=a): 1\nscore (verifier_id=b): 1.0\nRun COMPLETED", "passed"),
])
def test_the_run_end_before_0_9_1714(text, kind):
    assert cli.outcome_of(text)[0] == kind


def test_a_task_no_step_grades_reads_unscored_not_failed():
    # 0.9.1714 prints this for a check task (run_code steps only); it is neither a pass nor a failure
    text = ("Completed step [3/3]: run_code (id=check)\nunscored: no step grades this task\n")
    assert cli.outcome_of(text) == ("unscored", "unscored: no step grades this task")


def test_compare_reads_the_unscored_result_event():
    events = [{"ev": "result", "result": "ungraded", "cause": "none"}]
    assert cli._classify(events, "unscored: no step grades this task\n", 0)[0] == "unscored"
    infra = [{"ev": "result", "result": "ungraded", "cause": "infra_environment"}]
    assert cli._classify(infra, "", 1)[0] == "infra"
