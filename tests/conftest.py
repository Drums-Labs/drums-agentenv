"""Every test runs as a user with no Drums login, no DRUMS_* variables, no Docker and a plain PATH, and writes nothing
to the real home folder."""

from __future__ import annotations

import os
import shutil

import pytest


@pytest.fixture(autouse=True)
def isolated(monkeypatch, tmp_path_factory):
    home = tmp_path_factory.mktemp("home")
    monkeypatch.setenv("XDG_CONFIG_HOME", str(home / ".config"))
    for name in ("DRUMS_URL", "DRUMS_TOKEN", "DRUMS_CONTAINER_REACH"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("PATH", os.pathsep.join(p for p in ("/usr/bin", "/bin") if os.path.isdir(p)))
    from drums_agentenv import client, provider
    monkeypatch.setattr(provider, "DEFAULT_CAPTURE_DIR", str(home / ".drums" / "envs"))
    monkeypatch.setattr(client, "_full_said", {})          # each test starts with no "host is full" said yet
    real_which = shutil.which
    monkeypatch.setattr(shutil, "which", lambda name, *a, **kw: None if name == "docker" else real_which(name, *a, **kw))
    return home
