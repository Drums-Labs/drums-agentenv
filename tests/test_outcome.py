"""A run's result read from `agent-env task run` output, in the words each tested AgentEnv version prints.

tests/fixtures/agentenv holds real output of `agent-env task run --id @local/~/cdb/benchlab-solve-mb-10` (Cua Driver
Bench), captured on Linux on 2026-12-21: VERSION-pass on local Docker, VERSION-k2 with --k 2 on local Docker,
VERSION-infra on Drums with the host unreachable, and 0.9.1683-pass-drums on a Drums host (its port URL replaced).
0.9.1714-two-graders-pass and -fail are the step, score and result lines of two real model runs with two graders each, and
VERSION-grader-crash those of a small task on local Docker whose grader runs past its time limit (2026-12-23).
0.9.1714 prints a result line ("passed (grade: 1)"); 0.9.1497 and 0.9.1683 end a run with "Run COMPLETED" or
"Run FAILED: ..." after each grader's "score (verifier_id=grade): 1.0".
"""

from __future__ import annotations

import os

import pytest

from drums_agentenv import cli, compat, timed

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


# several graders and no headline ---------------------------------------------------------------------------------------
def two_graders(version: str, case: str) -> str:
    """The real 0.9.1714 lines; for earlier versions, ended the way they end a run, with no result line."""
    text = output(f"0.9.1714-two-graders-{case}")
    if version == "0.9.1714":
        return text
    return "\n".join("Run COMPLETED" if x.startswith("graded, ") else x for x in text.splitlines())


def stored(**scores) -> list[dict]:
    return [timed.result_event({"result": "graded", "cause": "none", "cause_step": None, "scores": scores})]


@pytest.mark.parametrize("version", VERSIONS)
@pytest.mark.parametrize("case,kind", [("pass", "passed"), ("fail", "failed")])
def test_two_graders_and_no_headline_are_read_from_their_scores(version, case, kind):
    text = two_graders(version, case)
    assert cli.outcome_of(text)[0] == kind
    assert cli._classify([], text, 0)[0] == kind


@pytest.mark.parametrize("case,grade,kind", [("pass", 1.0, "passed"), ("fail", 0.0, "failed")])
def test_compare_reads_two_graders_as_0_9_1714_reports_them(case, grade, kind):
    text = two_graders("0.9.1714", case)
    # what 0.3.1 recorded for these runs: no scores, so the score lines decide
    assert cli._classify([{"ev": "result", "result": "graded", "cause": "none"}], text, 0)[0] == kind
    assert cli._classify(stored(gui_only=1.0, grade=grade), text, 0)[0] == kind


def test_the_stored_scores_decide_not_the_sentence():
    line = "graded, no single headline (gui_only: 1, grade: 1)"
    assert cli._classify(stored(gui_only=1.0, grade=0.4), line, 0)[0] == "failed"


@pytest.mark.parametrize("result,scores,text", [
    (None, {}, "graded, no single headline (a: 1, b: 1)"),                             # no score but the sentence's
    ("graded", {}, "graded, no single headline"),
    ("graded", {"a": None, "b": 1.0}, "graded, no single headline (b: 1)"),
    ("a_new_word", {"a": 1.0}, "a new word (a: 1)"),
])
def test_a_result_that_cant_be_read_is_never_not_passed(result, scores, text):
    events = [{"ev": "result", "result": result, "cause": "none", "scores": scores}] if result else []
    kind, line = cli._classify(events, text, 0)
    assert kind == "unread" and "couldn't read the result" in line


@pytest.mark.parametrize("version", VERSIONS)
def test_a_grader_that_crashes_is_an_infra_failure(version):
    # real output: a task on local Docker whose grader runs past its time limit
    text = output(f"{version}-grader-crash")
    assert cli.outcome_of(text)[0] == "infra"
    events = [] if version != "0.9.1714" else [
        timed.result_event({"result": "ungraded", "cause": "verifier_failed", "cause_step": "grade", "scores": {}})]
    kind, line = cli._classify(events, text, 1)
    assert kind == "infra" and "timed out" in line


def test_one_of_two_graders_crashing_is_an_infra_failure():
    line = "graded, no single headline (a: 1); flagged: b (verifier_failed)"
    assert cli._classify(stored(a=1.0), line, 0)[0] == "infra"


def test_the_worst_of_several_runs_with_two_graders():
    run = "[run {n}] score (verifier_id=a): 1.0\n[run {n}] score (verifier_id=b): {b}\n" \
          "[run {n}] graded, no single headline (a: 1, b: {b})\n"
    assert cli.outcome_of(run.format(n=1, b=1) + run.format(n=2, b=1))[0] == "passed"
    assert cli.outcome_of(run.format(n=1, b=1) + run.format(n=2, b=0))[0] == "failed"
