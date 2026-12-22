"""``python -m drums_agentenv.timed FILE AGENT-ENV-ARGS...``: run agent-env's own CLI in this process, and append to
FILE (JSON lines) how long each ``deploy_env`` step took and how the run ended. ``drums-agentenv compare`` runs every
trial through it, on local Docker and on Drums alike, so both are measured the same way.

  {"ev": "deploy_env", "secs": 9.13, "ok": true}       the env step: from its start until the computer is ready
  {"ev": "result", "result": "passed", "cause": "none"} the run's stored result, as agent-env prints it

Nothing else changes: the run is agent-env's, with its arguments and its config. If a hook point is missing in this
version of AgentEnv, a ``hook_missing`` line says so and the run goes on unmeasured.
"""

from __future__ import annotations

import json
import os
import sys
import time
from collections.abc import Mapping


def main() -> None:
    path, args = sys.argv[1], sys.argv[2:]

    def record(**kw) -> None:
        with open(path, "a") as f:
            f.write(json.dumps({"pid": os.getpid(), "t": time.time(), **kw}) + "\n")

    try:
        from agent_env.task_step.task_steps.deploy_env import DeployEnvTaskStep

        original = DeployEnvTaskStep.execute

        async def execute(self, context):
            t0, ok = time.monotonic(), False
            try:
                out = await original(self, context)
                ok = True
                return out
            finally:
                record(ev="deploy_env", secs=round(time.monotonic() - t0, 3), ok=ok)

        DeployEnvTaskStep.execute = execute
    except Exception as e:  # noqa: BLE001
        record(ev="hook_missing", what="deploy_env", error=f"{type(e).__name__}: {e}")

    try:
        from agent_env.task import result_line

        stored = result_line.stored

        def stored_and_recorded(task, instance):
            entries = getattr(instance, "result", None) or []
            if entries and isinstance(entries[-1], Mapping):
                e = entries[-1]
                record(ev="result", result=str(e.get("result")), cause=e.get("cause"), cause_step=e.get("cause_step"))
            return stored(task, instance)

        result_line.stored = stored_and_recorded
    except Exception as e:  # noqa: BLE001
        record(ev="hook_missing", what="result", error=f"{type(e).__name__}: {e}")

    from agent_env.cli import cli

    sys.argv = ["agent-env", *args]
    cli()


if __name__ == "__main__":
    main()
