"""drums-agentenv login, and where the provider and the CLI find the endpoint and key: no network."""

from __future__ import annotations

import argparse
import asyncio
import io
import json
import os
import stat
import sys

import pytest

sys.path.insert(0, os.path.dirname(__file__))

from fake_drums import FakeDrums  # noqa: E402

from agent_env.config.errors import ConfigError  # noqa: E402
from drums_agentenv import AsyncDrums, cli, credentials  # noqa: E402
from drums_agentenv.provider import DrumsSandboxProvider  # noqa: E402

URL = "https://drums.example.com"
KEY = "drums_pk_0123456789abcdef"


@pytest.fixture
def endpoint(monkeypatch):
    fake = FakeDrums(keys={KEY})
    fake.edge = {"templates": {}, "port_url": URL + "/p/s3cret/{host_port}"}
    monkeypatch.setattr(cli, "AsyncDrums", lambda url, token, **kw: AsyncDrums(
        url, token, transport=fake.transport(), retries=1))
    return fake


class Terminal(io.StringIO):
    def isatty(self):
        return True


def test_login_reads_the_key_from_stdin_checks_it_and_saves_it_for_this_user_only(endpoint, monkeypatch, capsys,
                                                                                    isolated):
    monkeypatch.setattr(sys, "stdin", io.StringIO(KEY + "\n"))
    assert cli.main(["login", "--no-checks", "--url", "drums.example.com/"]) == 0
    out, err = capsys.readouterr()
    path = credentials.path()
    assert path == str(isolated / ".config" / "drums-agentenv" / "credentials.json")     # XDG_CONFIG_HOME
    with open(path) as f:
        assert json.load(f) == {"url": URL, "token": KEY}
    assert stat.S_IMODE(os.stat(path).st_mode) == 0o600
    assert stat.S_IMODE(os.stat(os.path.dirname(path)).st_mode) == 0o700
    assert f"the Drums host {URL}" in out and "ok    endpoint answers, key accepted" in out
    assert "next: drums-agentenv doctor" in out
    assert "AgentEnv" in out                                       # the AgentEnv version line
    assert KEY not in out + err
    assert ("GET", "/v1/health") in endpoint.calls
    assert not any(path.startswith("/v1/slots") for _, path in endpoint.calls)      # --no-checks: no desktop


def test_login_at_a_terminal_asks_without_echo(endpoint, monkeypatch, capsys):
    monkeypatch.setattr(sys, "stdin", Terminal())
    asked = []
    monkeypatch.setattr(cli.getpass, "getpass", lambda prompt: asked.append(prompt) or KEY)
    monkeypatch.setattr("builtins.input", lambda prompt: "drums.example.com")
    monkeypatch.setenv("DRUMS_TOKEN", "drums_pk_other")
    assert cli.main(["login", "--no-checks"]) == 0
    out = capsys.readouterr().out
    assert asked and credentials.load() == {"url": URL, "token": KEY}
    assert "DRUMS_TOKEN  is set in this shell and wins over the saved key" in out and KEY not in out


def _tokens_sent(endpoint, monkeypatch) -> list:
    """Every key login hands to a client for the host, in order."""
    sent = []
    monkeypatch.setattr(cli, "AsyncDrums", lambda url, token, **kw: sent.append(token) or AsyncDrums(
        url, token, transport=endpoint.transport(), retries=1))
    return sent


def test_login_at_a_terminal_asks_again_when_nothing_was_pasted(endpoint, monkeypatch, capsys):
    monkeypatch.setattr(sys, "stdin", Terminal())
    pastes = iter(["", "  ", KEY])
    asked = []
    monkeypatch.setattr(cli.getpass, "getpass", lambda prompt: asked.append(prompt) or next(pastes))
    sent = _tokens_sent(endpoint, monkeypatch)
    assert cli.main(["login", "--no-checks", "--url", URL]) == 0
    err = capsys.readouterr().err
    assert len(asked) == 3 and all("drums_sk_" in p and "drums_pk_" not in p for p in asked)
    assert err.count("No key entered. Paste your key and press Enter.") == 2
    assert sent == [KEY] and credentials.load() == {"url": URL, "token": KEY}


def test_login_at_a_terminal_stops_after_three_empty_pastes_and_sends_nothing(endpoint, monkeypatch, capsys):
    monkeypatch.setattr(sys, "stdin", Terminal())
    asked = []
    monkeypatch.setattr(cli.getpass, "getpass", lambda prompt: asked.append(prompt) or "")
    sent = _tokens_sent(endpoint, monkeypatch)
    assert cli.main(["login", "--url", URL]) == 1
    err = capsys.readouterr().err
    assert len(asked) == 3 and sent == [] and endpoint.calls == []
    assert "No key given: run drums-agentenv login again and paste your key at the prompt." in err
    assert err.count("Paste your key and press Enter.") == 2          # not after the last try
    assert "API keys page at console.drums.run" in err and "drums_sk_" in err
    assert not os.path.exists(credentials.path())


def test_login_at_a_terminal_refuses_a_pasted_command_without_sending_it(endpoint, monkeypatch, capsys):
    monkeypatch.setattr(sys, "stdin", Terminal())
    pastes = iter(["source ~/venv/bin/activate", KEY])
    monkeypatch.setattr(cli.getpass, "getpass", lambda prompt: next(pastes))
    sent = _tokens_sent(endpoint, monkeypatch)
    assert cli.main(["login", "--no-checks", "--url", URL]) == 0
    out, err = capsys.readouterr()
    assert "That isn't a Drums key: it has spaces in it. Paste your key and press Enter." in err
    assert sent == [KEY] and "source ~/venv" not in out + err


@pytest.mark.parametrize("drums_token", [None, "", "  "])
def test_login_without_a_terminal_and_no_key_says_how_to_give_one(endpoint, monkeypatch, capsys, drums_token):
    monkeypatch.setattr(sys, "stdin", io.StringIO(""))
    if drums_token is not None:
        monkeypatch.setenv("DRUMS_TOKEN", drums_token)
    sent = _tokens_sent(endpoint, monkeypatch)
    assert cli.main(["login", "--url", URL]) == 1
    err = capsys.readouterr().err
    assert "No key given: set DRUMS_TOKEN, or pipe it in: drums-agentenv login --url URL < keyfile." in err
    assert "Make one on the API keys page at console.drums.run (it starts with drums_sk_)." in err
    assert "refused" not in err and sent == [] and endpoint.calls == []


def test_login_without_a_terminal_refuses_a_value_with_spaces(endpoint, monkeypatch, capsys):
    monkeypatch.setattr(sys, "stdin", io.StringIO("not a key\n"))
    sent = _tokens_sent(endpoint, monkeypatch)
    assert cli.main(["login", "--url", URL]) == 1
    err = capsys.readouterr().err
    assert "That isn't a Drums key: it has spaces in it. Nothing was sent to the host." in err
    assert sent == [] and endpoint.calls == [] and "not a key" not in err


def test_login_takes_drums_token_when_not_at_a_terminal(endpoint, monkeypatch):
    monkeypatch.setattr(sys, "stdin", io.StringIO(""))
    monkeypatch.setenv("DRUMS_TOKEN", KEY)
    assert cli.main(["login", "--no-checks", "--url", URL]) == 0
    assert credentials.load()["token"] == KEY


def test_login_with_a_wrong_key_saves_nothing_and_says_what_to_do(endpoint, monkeypatch, capsys):
    monkeypatch.setattr(sys, "stdin", io.StringIO("drums_pk_wrong\n"))
    assert cli.main(["login", "--url", URL]) == 1
    out = capsys.readouterr().out
    assert "FAIL  key accepted" in out and "Run `drums-agentenv login` again" in out and "nothing was saved" in out
    assert "drums_sk_ key" in out and "API keys page at console.drums.run" in out and "drums_pk_ key" not in out
    assert "this machine" in out and "create a desktop" not in out           # the machine checks ran; no desktop
    assert "drums_pk_wrong" not in out
    assert not os.path.exists(credentials.path())


def test_login_without_an_endpoint_says_how_to_give_it(endpoint, monkeypatch, capsys):
    monkeypatch.setattr(sys, "stdin", io.StringIO(KEY + "\n"))
    assert cli.main(["login"]) == 1
    assert "drums-agentenv login --url URL" in capsys.readouterr().err


def test_logout_forgets_the_saved_login(capsys):
    credentials.save(URL, KEY)
    assert cli.main(["logout"]) == 0 and not os.path.exists(credentials.path())
    assert "forgot the saved login" in capsys.readouterr().out


# where the endpoint and key come from ---------------------------------------------------------------------------------
def test_the_provider_with_no_config_section_uses_the_saved_login():
    credentials.save(URL, KEY)
    p = DrumsSandboxProvider.from_config()           # what AgentEnv passes when the project has no drums section
    assert (p._url, p._token) == (URL, KEY)


def test_agentenv_builds_the_drums_provider_from_the_saved_login(tmp_path, monkeypatch):
    from agent_env.config import runtime
    from agent_env.providers.sandbox_providers.sandbox_provider import build_sandbox_provider
    (tmp_path / ".agentenv").mkdir()
    (tmp_path / ".agentenv" / "config.toml").write_text("")      # a project with no [sandbox.providers.drums]
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("AGENT_ENV_CONFIG", raising=False)
    credentials.save(URL, KEY)
    runtime.reset_config()
    try:
        p = build_sandbox_provider("drums")
    finally:
        runtime.reset_config()
    assert isinstance(p, DrumsSandboxProvider) and (p._url, p._token) == (URL, KEY)


def test_nothing_anywhere_says_to_log_in():
    with pytest.raises(ConfigError, match="run `drums-agentenv login`"):
        DrumsSandboxProvider.from_config()
    with pytest.raises(credentials.NoCredentials, match="DRUMS_URL and DRUMS_TOKEN"):
        AsyncDrums()


def test_environment_variables_win_over_the_saved_login(monkeypatch):
    credentials.save(URL, KEY)
    monkeypatch.setenv("DRUMS_TOKEN", "drums_pk_from_env")
    p = DrumsSandboxProvider.from_config()
    assert (p._url, p._token) == (URL, "drums_pk_from_env")
    monkeypatch.setenv("DRUMS_URL", "https://other.example.com")
    assert DrumsSandboxProvider.from_config()._url == "https://other.example.com"


def test_one_environment_block_is_enough(monkeypatch):
    monkeypatch.setenv("DRUMS_URL", URL)
    monkeypatch.setenv("DRUMS_TOKEN", KEY)
    p = DrumsSandboxProvider.from_config()
    assert (p._url, p._token) == (URL, KEY) and AsyncDrums().url == URL


def test_the_project_config_wins_over_everything(monkeypatch):
    credentials.save(URL, KEY)
    monkeypatch.setenv("DRUMS_URL", "https://env.example.com")
    monkeypatch.setenv("DRUMS_TOKEN", "drums_pk_env")
    p = DrumsSandboxProvider.from_config(url="https://config.example.com", token="drums_pk_config")
    assert (p._url, p._token) == ("https://config.example.com", "drums_pk_config")


def test_a_saved_key_is_never_sent_to_another_endpoint(monkeypatch):
    credentials.save(URL, KEY)
    monkeypatch.setenv("DRUMS_URL", "https://other.example.com")
    with pytest.raises(ConfigError, match="The saved Drums key is for https://drums.example.com, not "
                                          "https://other.example.com"):
        DrumsSandboxProvider.from_config()


def test_the_cli_uses_the_saved_login_and_says_so(endpoint, monkeypatch, capsys):
    credentials.save(URL, KEY)
    assert cli.main(["templates"]) == 0
    assert endpoint.auth_seen == {f"Bearer {KEY}"}
    args = argparse.Namespace(url=None, token=None, config="none.toml")
    url, token, where = cli.resolve(args)
    assert (url, token) == (URL, KEY) and where.startswith("the saved login (")


def test_a_project_token_reference_to_an_unset_variable_says_what_to_do(monkeypatch, tmp_path):
    cfg = tmp_path / "config.toml"
    cfg.write_text('[sandbox.providers.drums.config]\nurl = "https://drums.example.com"\ntoken = "env:MY_KEY"\n')
    args = argparse.Namespace(url=None, token=None, config=str(cfg))
    with pytest.raises(SystemExit, match="MY_KEY is not set in this shell"):
        cli.resolve(args)


def test_an_unreadable_saved_login_says_to_log_in_again():
    os.makedirs(os.path.dirname(credentials.path()), exist_ok=True)
    with open(credentials.path(), "w") as f:
        f.write("{not json")
    with pytest.raises(credentials.NoCredentials, match="drums-agentenv login"):
        credentials.resolve()


def test_doctor_warns_when_the_saved_login_is_readable_by_others(endpoint, monkeypatch, capsys):
    credentials.save(URL, KEY)
    os.chmod(credentials.path(), 0o644)
    cli.main(["doctor", "--no-desktop", "--no-container"])
    assert "is readable by other users: chmod 600" in capsys.readouterr().out


def test_a_refused_key_from_the_provider_says_to_log_in_again():
    fake = FakeDrums(keys={KEY})
    p = DrumsSandboxProvider(api=AsyncDrums(URL, "drums_pk_wrong", transport=fake.transport(), retries=1),
                             templates={"agentenv-ubuntu-24.04": "osworld-ubuntu"})
    with pytest.raises(Exception) as e:
        asyncio.run(p.create_container(image_name="registry.example.com/agentenv-ubuntu-24.04:x", port=5000, env={}))
    assert "Run `drums-agentenv login` again" in str(e.value) and "drums_pk_wrong" not in str(e.value)
