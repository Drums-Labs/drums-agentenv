"""Unit tests: the provider and client against FakeDrums, no network."""

from __future__ import annotations

import json
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(__file__))

from fake_drums import FakeDrums  # noqa: E402

from agent_env.config.errors import ConfigError  # noqa: E402
from agent_env.providers.sandbox_providers.sandbox import (  # noqa: E402
    NetworkMode,
    NetworkPolicy,
    NetworkPolicyUnsupportedError,
)
from agent_env.providers.sandbox_providers.sandbox_provider import SandboxNotFoundError  # noqa: E402
from drums_agentenv import AsyncDrums, Desktop, create_many  # noqa: E402
from drums_agentenv.provider import DrumsSandbox, DrumsSandboxProvider  # noqa: E402

IMAGE = "registry.example.com/agentenv-ubuntu-24.04:src-abc"


def make(fake: FakeDrums, **kw) -> DrumsSandboxProvider:
    api = AsyncDrums("http://drums.example.com", "t0ken-for-tests", transport=fake.transport(), retries=3)
    kw.setdefault("templates", {"agentenv-ubuntu-24.04": "osworld-ubuntu"})
    return DrumsSandboxProvider(api=api, **kw)


async def test_create_container_maps_image_and_fills_tunnels():
    fake = FakeDrums()
    p = make(fake)
    sb = await p.create_container(image_name=IMAGE, port=5000, env={})
    assert isinstance(sb, DrumsSandbox) and sb.type == "drums" and sb.mode == "container"
    assert sb.tunnel_urls[5000] == f"http://127.0.0.1:{fake.slots[sb.sandbox_id]['port']}"
    assert set(sb.tunnel_urls) == {5000, 9222, 8080}
    assert fake.auth_seen == {"Bearer t0ken-for-tests"}


async def test_unmapped_image_is_refused_not_approximated():
    p = make(FakeDrums())
    with pytest.raises(ValueError, match="no template"):
        await p.create_container(image_name="some/other:image", port=5000, env={})


async def test_port_the_template_does_not_forward_is_refused_and_desktop_deleted():
    fake = FakeDrums()
    p = make(fake)
    with pytest.raises(ValueError, match="forwards ports"):
        await p.create_container(image_name=IMAGE, port=7777, env={})
    assert all(s["state"] == "destroyed" for s in fake.slots.values())


async def test_desktop_that_fails_its_gates_is_deleted_before_raising():
    fake = FakeDrums(fail_creates=1)
    p = make(fake)
    with pytest.raises(RuntimeError, match="came up down"):
        await p.create_container(image_name=IMAGE, port=5000, env={})
    assert [s["state"] for s in fake.slots.values()] == ["destroyed"]


async def test_get_sandbox_from_a_fresh_provider_restores_ports_and_policy():
    fake = FakeDrums()
    sb = await make(fake).create_container(image_name=IMAGE, port=5000, env={})
    again = await make(fake).get_sandbox(sb.sandbox_id)
    assert again.tunnel_urls == sb.tunnel_urls
    assert again.network_policy.closed


async def test_gone_desktop_raises_not_found_and_terminate_is_idempotent():
    fake = FakeDrums()
    p = make(fake)
    sb = await p.create_container(image_name=IMAGE, port=5000, env={})
    await sb.terminate()
    await sb.terminate()
    await p.terminate_sandbox(sb.sandbox_id)
    await p.terminate_sandbox("never-existed")
    with pytest.raises(SandboxNotFoundError):
        await p.get_sandbox(sb.sandbox_id)
    with pytest.raises(SandboxNotFoundError):
        await p.get_sandbox("never-existed")


async def test_reset_container_is_a_drums_reset_in_place():
    fake = FakeDrums()
    p = make(fake)
    sb = await p.create_container(image_name=IMAGE, port=5000, env={})
    urls = dict(sb.tunnel_urls)
    await sb.write_file_from_text("dirty", "state.txt")
    await p.reset_container(sb, image_name=IMAGE, port=5000, env={})
    assert sb.tunnel_urls == urls and fake.slots[sb.sandbox_id]["episode"] == 2
    code, out, _ = await sb.exec_with_output("ls")
    assert code == 0 and "state.txt" not in out


async def test_exec_returns_exit_code_and_output():
    p = make(FakeDrums())
    sb = await p.create_container(image_name=IMAGE, port=5000, env={})
    assert await sb.exec_with_output("sh", "-c", "echo out; echo err >&2; exit 3") == (3, "out\n", "err\n")


async def test_files_round_trip_including_large_binary():
    p = make(FakeDrums())
    sb = await p.create_container(image_name=IMAGE, port=5000, env={})
    data = os.urandom(700 * 1024)  # several chunks
    await sb.desktop.write_file("sub/dir/blob.bin", data)
    assert await sb.desktop.read_file("sub/dir/blob.bin") == data
    await sb.write_file_from_text("héllo", "t.txt")
    assert (await sb.desktop.read_file("t.txt")).decode() == "héllo"


async def test_network_policy_only_closed_is_supported():
    p = make(FakeDrums())
    assert p.supports_network_policy(NetworkPolicy(mode=NetworkMode.ALLOWLIST))
    assert not p.supports_network_policy(NetworkPolicy())
    assert not p.supports_network_policy(NetworkPolicy(mode=NetworkMode.ALLOWLIST, allow_hosts=("a.example.com",)))
    with pytest.raises(NetworkPolicyUnsupportedError):
        await p.create_container(image_name=IMAGE, port=5000, env={}, network_policy=NetworkPolicy())


async def test_fork_returns_independent_sandboxes():
    fake = FakeDrums()
    p = make(fake)
    sb = await p.create_container(image_name=IMAGE, port=5000, env={})
    kids = await p.fork_sandbox(sb, 3)
    assert len({k.sandbox_id for k in kids} | {sb.sandbox_id}) == 4
    assert all(5000 in k.tunnel_urls for k in kids)


async def test_parallel_creation_runs_concurrently_and_is_bounded():
    fake = FakeDrums(create_delay=0.05)
    api = AsyncDrums("http://drums.example.com", "x", transport=fake.transport(), max_concurrency=8)
    ok, errors = await create_many(api, 20)
    assert len(ok) == 20 and not errors
    assert 2 <= fake.max_in_flight <= 8


async def test_overloaded_host_is_retried():
    fake = FakeDrums(overload_first=2)
    p = make(fake)
    sb = await p.create_container(image_name=IMAGE, port=5000, env={})
    assert sb.sandbox_id in fake.slots
    assert [c for c in fake.calls if c == ("POST", "/v1/slots")].__len__() == 3


async def test_desktop_handle_screenshot_and_act():
    fake = FakeDrums()
    api = AsyncDrums("http://drums.example.com", "x", transport=fake.transport())
    d = await Desktop.create(api)
    assert (await d.screenshot()).startswith(b"\x89PNG")
    assert (await d.act("pyautogui.click(1, 2)"))["result"]["returncode"] == 0
    assert d.ready and d.valid


def test_from_config_validates():
    with pytest.raises(ConfigError, match="unknown"):
        DrumsSandboxProvider.from_config(url="drums.example.com", token="t", bogus=1)
    with pytest.raises(ConfigError, match="drums-agentenv login"):
        DrumsSandboxProvider.from_config(url="drums.example.com")
    with pytest.raises(ConfigError, match="templates"):
        DrumsSandboxProvider.from_config(url="drums.example.com", token="t", templates={"a": 1})
    with pytest.raises(ConfigError, match="port_url"):
        DrumsSandboxProvider.from_config(url="drums.example.com", token="t", port_url="http://drums.example.com/")
    p = DrumsSandboxProvider.from_config(url="drums.example.com", token="t", templates={"a": "b"},
                                         port_url="https://drums.example.com/v1/slots/{id}/ports/{port}")
    assert p.template_for("a") == "b"


# bring your own image: templates matched on the environment they bake in, the root exec channel -----------------------
BYO = "localhost:5000/agentenv-computers:f48408d1a6f9"
ENV_A = {"ENVIRONMENT_NAME": "desktop-benchlab", "AGENTENV_SETTING_RESOLUTION": "1920x1080",
         "AGENTENV_APP_SETTINGS": '{"benchlab": {"seed": 1}}'}


def make_byo(fake: FakeDrums, **kw) -> DrumsSandboxProvider:
    return make(fake, templates={"agentenv-computers": ["benchlab-a", "benchlab-b"]},
                template_env={"benchlab-a": ENV_A, "benchlab-b": {**ENV_A, "AGENTENV_APP_SETTINGS": '{"benchlab": {"seed": 2}}'}},
                **kw)


async def test_template_is_chosen_by_its_baked_environment_and_per_deploy_token_is_ignored():
    fake = FakeDrums(templates=("benchlab-a", "benchlab-b"))
    p = make_byo(fake)
    env_b = {**ENV_A, "AGENTENV_APP_SETTINGS": '{"benchlab": {"seed": 2}}', "AGENTENV_CONTROL_TOKEN_SHA256": "ab" * 32}
    assert p.template_for(BYO, {**ENV_A, "AGENTENV_CONTROL_TOKEN_SHA256": "cd" * 32}) == "benchlab-a"
    sb = await p.create_container(image_name=BYO, port=5000, env=env_b)
    assert sb.desktop.template == "benchlab-b"


async def test_environment_no_template_bakes_is_refused():
    p = make_byo(FakeDrums(templates=("benchlab-a", "benchlab-b")))
    with pytest.raises(ValueError, match="none of its templates was made with this deploy's settings"):
        await p.create_container(image_name=BYO, port=5000, env={**ENV_A, "AGENTENV_SETTING_TIMEZONE": "UTC"})


async def test_root_exec_port_is_kept_from_agentenv_and_used_for_exec():
    fake = FakeDrums(extra_ports=((27500, 5001), (30000, 18765)))
    p = make(fake, root_exec_port=5001, root_exec_token="r" * 43)
    sb = await p.create_container(image_name=IMAGE, port=18765, env={})
    assert set(sb.tunnel_urls) == {5000, 18765}               # the root channel is never a tunnel AgentEnv sees
    assert sb._root_exec[1] == "r" * 43 and sb._root_exec[0].endswith(str(fake.slots[sb.sandbox_id]["extra_ports"][0][0]))


def test_root_exec_settings_go_together():
    with pytest.raises(ConfigError, match="go together"):
        DrumsSandboxProvider.from_config(url="http://drums.example.com", token="t", root_exec_port=5001)


async def test_control_proxy_port_and_deploy_token_admitted_after_create_and_reset(monkeypatch, tmp_path):
    import hashlib
    fake = FakeDrums(extra_ports=((27500, 5001), (30000, 18766)))
    p = make(fake, root_exec_port=5001, root_exec_token="r" * 43, port_map={"18765": 18766},
             control_digest_path="/run/drums-control/sha256", capture_env_dir=str(tmp_path))
    ran = []

    async def as_root(self, command):
        ran.append(command)
        from drums_agentenv.desktop import CommandResult
        return CommandResult((0, "", ""))
    monkeypatch.setattr("drums_agentenv.provider.DrumsSandbox._exec_as_root", as_root)
    env = {"AGENTENV_CONTROL_TOKEN_SHA256": hashlib.sha256(b"tok").hexdigest(), "ENVIRONMENT_NAME": "e"}
    sb = await p.create_container(image_name=IMAGE, port=18765, env=env)
    assert set(sb.tunnel_urls) == {5000, 18765} and sb.tunnel_urls[18765].endswith(
        str(fake.slots[sb.sandbox_id]["extra_ports"][1][0]))
    assert len(ran) == 1 and hashlib.sha256(b"tok").hexdigest() in ran[0][-1] and "/run/drums-control/sha256" in ran[0][-1]
    await p.reset_container(sb, image_name=IMAGE, port=18765, env=env)
    assert len(ran) == 2
    captured = [json.loads(f.read_text()) for f in tmp_path.glob("env-*.json")]
    assert captured == [{"image": IMAGE, "env": {"ENVIRONMENT_NAME": "e"}}]     # the token's digest is never recorded
    with pytest.raises(ValueError, match="sha256"):
        await p.create_container(image_name=IMAGE, port=18765, env={"AGENTENV_CONTROL_TOKEN_SHA256": "x; rm -rf /"})


def test_control_digest_path_needs_the_root_channel_and_a_plain_path():
    with pytest.raises(ValueError, match="root exec"):
        DrumsSandboxProvider(url="http://drums.example.com", token="t", control_digest_path="/run/x")
    with pytest.raises(ValueError, match="plain absolute"):
        DrumsSandboxProvider(url="http://drums.example.com", token="t", root_exec_port=5001, root_exec_token="r" * 43,
                             control_digest_path="/run/x; true")


async def test_endpoint_settings_come_from_the_edge_and_local_config_wins():
    fake = FakeDrums(templates=("bench-1",), extra_ports=((27500, 18766),))
    fake.edge = {"port_url": "https://drums.example.com/p/s3cret/{host_port}", "templates": {"agentenv-computers": ["bench-1"]},
                 "port_map": {"18765": 18766}, "guest_port": 5000}
    api = AsyncDrums("https://drums.example.com", "k", transport=fake.transport(), retries=1)
    p = DrumsSandboxProvider(api=api)
    sb = await p.create_container(image_name="localhost:5000/agentenv-computers:abc@sha256:00", port=18765, env={})
    assert sb.tunnel_urls[18765] == f"https://drums.example.com/p/s3cret/{fake.slots[sb.sandbox_id]['extra_ports'][0][0]}"
    local = DrumsSandboxProvider(api=AsyncDrums("https://drums.example.com", "k", transport=fake.transport(), retries=1),
                                 port_url="http://10.0.0.1:{host_port}")
    sb2 = await local.create_container(image_name="agentenv-computers", port=18765, env={})
    assert sb2.tunnel_urls[18765].startswith("http://10.0.0.1:")


async def test_no_edge_keeps_local_defaults():
    p = make(FakeDrums())
    await p.ready()
    assert p._port_url == "http://127.0.0.1:{host_port}"


async def test_missing_template_records_the_environment_and_says_what_to_run(tmp_path):
    p = make(FakeDrums(), capture_env_dir=str(tmp_path))
    env = {"ENVIRONMENT_NAME": "desktop-x", "AGENTENV_CONTROL_TOKEN": "per-deploy"}
    with pytest.raises(ValueError) as e:
        await p.create_container(image_name="unknown-image", port=5000, env=env)
    assert "drums-agentenv push-image" in str(e.value) and str(tmp_path) in str(e.value)
    files = list(tmp_path.glob("env-*.json"))
    assert len(files) == 1
    doc = json.loads(files[0].read_text())
    assert doc == {"image": "unknown-image", "env": {"ENVIRONMENT_NAME": "desktop-x"}}   # never the control token


async def test_a_refused_key_says_what_to_do():
    from drums_agentenv.client import DrumsAPIError
    import httpx
    api = AsyncDrums("https://drums.example.com", "bad", transport=httpx.MockTransport(lambda r: httpx.Response(401, json={})))
    with pytest.raises(DrumsAPIError) as e:
        await api.health()
    assert "DRUMS_TOKEN" in str(e.value)


def test_drums_never_pulls_so_any_registry_is_accepted():
    assert DrumsSandboxProvider.CONTAINER_ACCEPTS.problem(object(), on_this_machine=False) is None


def test_provider_passes_agentenvs_pull_check_but_the_class_and_sandboxes_do_not_claim_this_machine():
    p = make(FakeDrums())
    assert p.ON_THIS_MACHINE is True
    assert DrumsSandboxProvider.ON_THIS_MACHINE is False and DrumsSandbox.ON_THIS_MACHINE is False
    assert make(FakeDrums(), on_this_machine=False).ON_THIS_MACHINE is False
