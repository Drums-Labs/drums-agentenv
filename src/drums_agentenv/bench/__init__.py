"""``drums-agentenv bench``: measurements on your own machine, on any AgentEnv sandboxes.

  drums-agentenv bench all         eval, then load, then variants, and one table with every row
  drums-agentenv bench eval        the three scripted BenchLab solve tasks through ``agent-env eval run``
  drums-agentenv bench load        many short rollouts: create a desktop, 10 steps (screenshot, one input, 3 s), delete
  drums-agentenv bench variants    one task state taken to 16 variants, each checked by the task's own verifier

Each takes ``--stacks NAMES`` (the stacks to compare, by AgentEnv sandbox name, comma-separated: ``drums``, ``local``
or any in your config) and ``--bundle PATH`` (the Cua Driver Bench bundle; default: this folder), and runs every arm on
every stack listed, in rounds (``--runs``), round r in round 1's order rotated by r-1. ``--arm`` picks a subset of
load's and variants' arms. ``--env-sandbox`` is agent-env's option, where a comma means a fallback chain; bench
refuses it and points to ``--stacks``. The defaults are below. Every run writes its raw
records and the command writes ``summary.json`` and ``table.md`` next to them, then prints the table.
"""

#: The bench's standard settings. The CLI's defaults come from here and nowhere else.
LOAD = {"n": 2000, "concurrency": 100, "steps": 10, "pause": 3.0}
EVAL = {"k": 334, "concurrency": 100, "workers": 128}
RUNS = 1
GAP_S = 60.0

#: The bench's desktop and the three scripted tasks the eval pass runs.
DESKTOP_ENV = "desktop-benchlab"
SOLVE_TASKS = ("benchlab-solve-mb-10", "benchlab-solve-mb-11", "benchlab-solve-ir-01")
