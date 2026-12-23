"""Which AgentEnv (``agentenv-framework``) versions this provider was tested with, and what to say about the one here."""

from __future__ import annotations

import importlib.metadata
import re
from typing import Optional

#: Every version the provider's tests and checks ran against. The first is the oldest it supports.
TESTED_AGENTENV = ("0.9.1497", "0.9.1683", "0.9.1714")
MIN_AGENTENV = TESTED_AGENTENV[0]
RECOMMENDED_AGENTENV = TESTED_AGENTENV[-1]


def _key(version: str) -> Optional[tuple[int, ...]]:
    m = re.match(r"^(\d+)\.(\d+)\.(\d+)", version or "")
    return tuple(int(x) for x in m.groups()) if m else None


def agentenv_version() -> Optional[str]:
    try:
        return importlib.metadata.version("agentenv-framework")
    except importlib.metadata.PackageNotFoundError:
        return None


def agentenv_status(version: Optional[str]) -> tuple[str, str]:
    """(``tested`` | ``untested`` | ``too_old`` | ``missing``, one plain sentence for doctor to print)."""
    tested = ", ".join(TESTED_AGENTENV)
    if version is None:
        return "missing", "AgentEnv (agentenv-framework) is not installed in this Python"
    if version in TESTED_AGENTENV:
        return "tested", f"AgentEnv {version}: a version this provider was tested with"
    key, floor = _key(version), _key(MIN_AGENTENV)
    if key is not None and key < floor:
        return "too_old", (f"AgentEnv {version} is older than this provider supports ({MIN_AGENTENV} or later). "
                           f"Install a tested version: pip install agentenv-framework=={RECOMMENDED_AGENTENV}")
    return "untested", (f"AgentEnv {version} is not a version this provider was tested with ({tested}). It may "
                        f"work. If a run fails, install a tested one (pip install "
                        f"agentenv-framework=={RECOMMENDED_AGENTENV}) and try again")


def scores_verdict(scores: Optional[dict]) -> str:
    """passed when every grader scored at least 1, failed when one scored less, unknown when there is no score or one
    can't be read."""
    try:
        values = [float(v) for v in (scores or {}).values()]
    except (TypeError, ValueError):
        return "unknown"
    if any(v < 1 for v in values):
        return "failed"
    return "passed" if values and all(v >= 1 for v in values) else "unknown"


_GRADER_CRASHED = re.compile(r"^(\[run \d+\] )?(ungraded: verifier_failed\b|graded\b.*\(verifier_failed\))")


def grader_crashed(line: str) -> bool:
    """Whether 0.9.1714's result line says a grader the result needs crashed or timed out, and so gave no grade."""
    return bool(_GRADER_CRASHED.match(line))
