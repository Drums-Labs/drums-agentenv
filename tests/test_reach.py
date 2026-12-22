"""Port URLs for AgentEnv's agent container: loopback rewritten (and relayed on Docker Engine), everything else as is."""

from __future__ import annotations

import asyncio
import os
import socket
import sys

import pytest

sys.path.insert(0, os.path.dirname(__file__))

from fake_drums import FakeDrums  # noqa: E402

from agent_env.config.errors import ConfigError  # noqa: E402
from agent_env.providers.sandbox_providers.sandbox_provider import reachable_url  # noqa: E402
from drums_agentenv import AsyncDrums, reach  # noqa: E402
from drums_agentenv.provider import DrumsSandboxProvider  # noqa: E402

IMAGE = "registry.example.com/agentenv-ubuntu-24.04:src-abc"


class SpyRelay:
    def __init__(self):
        self.exposed: list[tuple[str, int]] = []
        self.released: list[int] = []

    def expose(self, listen, port, **_):
        self.exposed.append((listen, port))
        return port

    def release(self, port):
        self.released.append(port)


@pytest.fixture(autouse=True)
def clean(monkeypatch):
    monkeypatch.delenv("DRUMS_CONTAINER_REACH", raising=False)
    monkeypatch.setattr(reach, "_mode", "auto")
    reach._owners.clear()
    yield
    reach._owners.clear()


def docker(monkeypatch, kind, gateway="172.17.0.1"):
    monkeypatch.setattr(reach, "docker_kind", lambda: kind)
    monkeypatch.setattr(reach, "bridge_gateway", lambda: gateway)
    spy = SpyRelay()
    monkeypatch.setattr(reach, "RELAY", spy)
    return spy


def make(fake: FakeDrums, **kw) -> DrumsSandboxProvider:
    api = AsyncDrums("http://drums.example.com", "k", transport=fake.transport(), retries=1)
    kw.setdefault("templates", {"agentenv-ubuntu-24.04": "osworld-ubuntu"})
    return DrumsSandboxProvider(api=api, **kw)


async def test_docker_desktop_gets_host_docker_internal_and_no_relay(monkeypatch):
    spy = docker(monkeypatch, "desktop")
    fake = FakeDrums()
    sb = await make(fake).create_container(image_name=IMAGE, port=5000, env={})
    port = fake.slots[sb.sandbox_id]["port"]
    mcp = sb.tunnel_urls[5000] + "/mcp"
    assert reachable_url(mcp, from_sandbox_type="drums", to_sandbox_type="local") == \
        f"http://host.docker.internal:{port}/mcp"
    assert spy.exposed == []


async def test_docker_engine_on_linux_relays_the_port_from_the_bridge_and_stops_at_delete(monkeypatch):
    spy = docker(monkeypatch, "engine", "172.18.0.1")
    fake = FakeDrums()
    p = make(fake)
    sb = await p.create_container(image_name=IMAGE, port=5000, env={})
    port = fake.slots[sb.sandbox_id]["port"]
    url = reachable_url(sb.tunnel_urls[5000] + "/mcp", from_sandbox_type="drums", to_sandbox_type="local")
    assert url == f"http://host.docker.internal:{port}/mcp"
    assert spy.exposed == [("172.18.0.1", port)]
    await sb.terminate()
    assert port in spy.released
    assert fake.slots[sb.sandbox_id]["state"] == "destroyed"


async def test_terminate_by_id_also_stops_the_relays(monkeypatch):
    spy = docker(monkeypatch, "engine")
    fake = FakeDrums()
    p = make(fake)
    sb = await p.create_container(image_name=IMAGE, port=5000, env={})
    ports = {fake.slots[sb.sandbox_id]["port"], *(h for h, _ in fake.slots[sb.sandbox_id]["extra_ports"])}
    await p.terminate_sandbox(sb.sandbox_id)
    assert set(spy.released) == ports


async def test_edge_https_urls_are_left_alone(monkeypatch):
    spy = docker(monkeypatch, "engine")
    fake = FakeDrums(templates=("bench-1",), extra_ports=((27500, 18766),))
    fake.edge = {"port_url": "https://drums.example.com/p/s3cret/{host_port}", "templates": {"agentenv-computers": ["bench-1"]},
                 "port_map": {"18765": 18766}}
    p = DrumsSandboxProvider(api=AsyncDrums("https://drums.example.com", "k", transport=fake.transport(), retries=1))
    sb = await p.create_container(image_name="agentenv-computers", port=18765, env={})
    url = sb.tunnel_urls[18765] + "/mcp"
    assert reachable_url(url, from_sandbox_type="drums", to_sandbox_type="local") == url
    assert spy.exposed == []


def test_an_agent_on_this_machine_or_on_a_remote_provider_keeps_the_url(monkeypatch):
    spy = docker(monkeypatch, "engine")
    url = "http://127.0.0.1:30184/mcp"
    assert reachable_url(url, from_sandbox_type="drums", to_sandbox_type=None) == url
    assert reachable_url(url, from_sandbox_type="drums", to_sandbox_type="drums") == url
    assert reachable_url(url, from_sandbox_type="drums", to_sandbox_type="modal") == url
    assert spy.exposed == []


@pytest.mark.parametrize("host", ["127.0.0.1", "localhost", "0.0.0.0", "[::1]"])
def test_every_loopback_spelling_is_rewritten(monkeypatch, host):
    docker(monkeypatch, "desktop")
    assert reach.container_url(f"http://{host}:30184/x?y=1") == "http://host.docker.internal:30184/x?y=1"


def test_off_and_rewrite_modes(monkeypatch):
    spy = docker(monkeypatch, "engine")
    monkeypatch.setenv("DRUMS_CONTAINER_REACH", "off")
    assert reach.container_url("http://127.0.0.1:30184") == "http://127.0.0.1:30184"
    monkeypatch.setenv("DRUMS_CONTAINER_REACH", "rewrite")
    assert reach.container_url("http://127.0.0.1:30184") == "http://host.docker.internal:30184"
    assert spy.exposed == []


def test_provider_setting_picks_the_mode_and_is_validated(monkeypatch):
    spy = docker(monkeypatch, "engine")
    DrumsSandboxProvider(url="http://drums.example.com", token="t", container_reach="off")
    assert reach.container_url("http://127.0.0.1:30184") == "http://127.0.0.1:30184"
    with pytest.raises(ConfigError, match="container_reach"):
        DrumsSandboxProvider.from_config(url="http://drums.example.com", token="t", container_reach="dnat")
    assert spy.exposed == []


def test_no_bridge_gateway_falls_back_to_rewrite(monkeypatch):
    spy = docker(monkeypatch, "engine", gateway=None)
    assert reach.container_url("http://127.0.0.1:30184") == "http://host.docker.internal:30184"
    assert spy.exposed == []


# the relay itself, over real sockets -----------------------------------------------------------------------------------
async def _http_server():
    async def handle(reader, writer):
        await reader.readuntil(b"\r\n\r\n")
        body = b'{"name":"driver"}' * 2000           # larger than one read
        writer.write(b"HTTP/1.1 200 OK\r\nContent-Length: %d\r\nConnection: close\r\n\r\n" % len(body) + body)
        await writer.drain()
        writer.close()
    return await asyncio.start_server(handle, "127.0.0.1", 0)


async def _get(port: int) -> bytes:
    r, w = await asyncio.open_connection("127.0.0.1", port)
    w.write(b"GET /.well-known/agent-env.json HTTP/1.1\r\nHost: x\r\n\r\n")
    await w.drain()
    data = await r.read()
    w.close()
    return data


async def test_relay_carries_a_request_and_stops_on_release():
    server = await _http_server()
    target = server.sockets[0].getsockname()[1]
    relay = reach.Relay()
    listen = relay.expose("127.0.0.1", target, listen_port=0)
    assert listen != target and relay.exposed(target)
    data = await _get(listen)
    assert data.startswith(b"HTTP/1.1 200") and data.endswith(b'{"name":"driver"}')
    assert relay.expose("127.0.0.1", target, listen_port=0) == listen      # idempotent: no second listener
    relay.release(target)
    await asyncio.sleep(0.1)
    with pytest.raises(OSError):
        await _get(listen)
    server.close()


def test_relay_on_a_port_already_served_there_is_left_alone():
    taken = socket.socket()
    taken.bind(("127.0.0.1", 0))
    taken.listen()
    port = taken.getsockname()[1]
    relay = reach.Relay()
    assert relay.expose("127.0.0.1", port) == port
    assert relay.exposed(port) and port not in relay._servers
    taken.close()
