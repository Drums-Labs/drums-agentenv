"""``python -m drums_agentenv.bench.agentenv_run TIMING_FILE [--pin-local] -- AGENT-ENV-ARGS...``: run agent-env's own
CLI in this process, with two additions and nothing else changed.

- Timing: every sandbox a provider creates or terminates (AgentEnv's local Docker and Modal providers, and the Drums
  provider) appends one JSON line to TIMING_FILE: ``{"ev": "create_container" | "create_vm" | "terminate", "provider",
  "sandbox_id", "t0", "t1", "ok", "pid"}``. ``create_vm`` calls made inside a ``create_container`` are not recorded
  separately. The wrapped call is awaited exactly as before.
- ``--pin-local``: a ``deploy_sandbox`` step that names no sandbox (the bench's graders) runs on local Docker, as if
  its task said ``"sandbox_type": "local"``. With ``[sandbox] default`` set to another sandbox, that keeps the graders
  on this machine while the desktops move. Steps that name a sandbox, and every other step, are untouched.
"""

from __future__ import annotations

import contextvars
import functools
import json
import os
import sys
import time

_inside = contextvars.ContextVar("drums_bench_timing_inside", default=False)


def install_timing(path: str) -> list[str]:
    """Wrap the providers' create and terminate calls. Returns the providers it could not wrap (absent here)."""

    def write(rec: dict) -> None:
        rec["pid"] = os.getpid()
        with open(path, "a") as f:
            f.write(json.dumps(rec) + "\n")

    def wrap_create(cls, name: str) -> None:
        orig = getattr(cls, name, None)
        if orig is None or getattr(orig, "_drums_timed", False):
            return

        @functools.wraps(orig)
        async def timed(self, *a, **kw):
            if _inside.get():
                return await orig(self, *a, **kw)
            tok = _inside.set(True)
            t0, ok, sid = time.time(), False, None
            try:
                sb = await orig(self, *a, **kw)
                ok, sid = True, getattr(sb, "sandbox_id", None)
                return sb
            finally:
                _inside.reset(tok)
                write({"ev": name, "provider": cls.__name__, "sandbox_id": sid, "t0": t0, "t1": time.time(), "ok": ok,
                       "image": str(kw.get("image_name", ""))[-80:]})
        timed._drums_timed = True
        setattr(cls, name, timed)

    def wrap_terminate(cls) -> None:
        orig = cls.terminate
        if getattr(orig, "_drums_timed", False):
            return

        @functools.wraps(orig)
        async def timed(self, *a, **kw):
            t0, ok = time.time(), False
            try:
                r = await orig(self, *a, **kw)
                ok = True
                return r
            finally:
                write({"ev": "terminate", "provider": cls.__name__, "sandbox_id": getattr(self, "sandbox_id", None),
                       "t0": t0, "t1": time.time(), "ok": ok})
        timed._drums_timed = True
        cls.terminate = timed

    missing = []
    try:
        from agent_env.providers.sandbox_providers.local_docker.provider import LocalSandbox, LocalSandboxProvider
        for m in ("create_container", "create_vm"):
            wrap_create(LocalSandboxProvider, m)
        wrap_terminate(LocalSandbox)
    except Exception:  # noqa: BLE001
        missing.append("local")
    try:
        from drums_agentenv.provider import DrumsSandbox, DrumsSandboxProvider
        wrap_create(DrumsSandboxProvider, "create_container")
        wrap_terminate(DrumsSandbox)
    except Exception:  # noqa: BLE001
        missing.append("drums")
    try:
        from agent_env.providers.sandbox_providers.modal_sandbox import ModalSandbox, ModalSandboxProvider
        wrap_create(ModalSandboxProvider, "create_container")
        wrap_terminate(ModalSandbox)
    except Exception:  # noqa: BLE001
        missing.append("modal")
    return missing


def pin_local_sandboxes() -> None:
    """``deploy_sandbox`` steps that name no sandbox run on ``local``. Raises if this AgentEnv has no such step."""
    from agent_env.task_step.task_steps.deploy_sandbox import DeploySandboxTaskStep

    orig = DeploySandboxTaskStep.execute
    if getattr(orig, "_drums_pinned", False):
        return

    @functools.wraps(orig)
    async def execute(self, context):
        if not self.sandbox_type:
            self.sandbox_type = "local"
        return await orig(self, context)
    execute._drums_pinned = True
    DeploySandboxTaskStep.execute = execute


def main() -> None:
    argv = sys.argv[1:]
    if "--" not in argv or not argv or argv[0] == "--":
        sys.exit("usage: python -m drums_agentenv.bench.agentenv_run TIMING_FILE [--pin-local] -- AGENT-ENV-ARGS...")
    k = argv.index("--")
    own, args = argv[:k], argv[k + 1:]
    install_timing(own[0])
    if "--pin-local" in own[1:]:
        pin_local_sandboxes()
    from agent_env.cli import cli

    sys.argv = ["agent-env", *args]
    cli()


if __name__ == "__main__":
    main()
