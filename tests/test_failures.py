"""Each way a run on Drums can fail, and the plain message it gets: FakeDrums, no network."""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import os
import subprocess
import sys
import time

import httpx
import pytest

sys.path.insert(0, os.path.dirname(__file__))

from fake_drums import FakeDrums  # noqa: E402

from agent_env.config.errors import ConfigError  # noqa: E402
from drums_agentenv import AsyncDrums, client, compat, provider  # noqa: E402
from drums_agentenv.client import DrumsAPIError, DrumsUnreachable, HostFull  # noqa: E402
from drums_agentenv.provider import DrumsSandboxProvider, NotServed  # noqa: E402

URL = "https://drums.example.com"
# what AgentEnv composes the BenchLab computer as: the hash differs between AgentEnv versions and machines
BENCHLAB_REF = "localhost:5000/agentenv-computers:" + "a" * 64
OTHER_REF = "localhost:5000/agentenv-computers:" + "b" * 64
APPS = {"benchlab": {"mode": "hover", "seed": 5}, "bench-sentinel": {"condition": "foreground"}}
BENCHLAB = {"ENVIRONMENT_NAME": "desktop-benchlab", "AGENTENV_SETTING_RESOLUTION": "1920x1080",
            "AGENTENV_SETTING_TIMEZONE": "America/Chicago", "AGENTENV_APP_SETTINGS": json.dumps(APPS)}


def host(fake: FakeDrums, **kw) -> DrumsSandboxProvider:
    """A provider for a host that serves desktop-benchlab only, mapped as the host's edge maps it: the exact refs, and
    the bare name that maps any composed computer."""
    fake.templates |= {"bl-5"}
    fake.edge = {"templates": {BENCHLAB_REF: ["bl-5"], "agentenv-computers": ["bl-5"]},
                 "template_env": {"bl-5": BENCHLAB}, "port_url": "http://127.0.0.1:{host_port}"}
    return DrumsSandboxProvider(api=AsyncDrums(URL, "k", transport=fake.transport(), retries=1, busy_wait_s=0.3),
                                **kw)


# G02-G04: a computer this host doesn't serve ---------------------------------------------------------------------------
@pytest.mark.parametrize("image", [OTHER_REF, BENCHLAB_REF, "registry.example.com/not-mapped:1"])
async def test_a_computer_the_host_doesnt_serve_fails_fast_and_names_what_it_serves(image, tmp_path):
    fake = FakeDrums(templates=())
    p = host(fake, capture_env_dir=str(tmp_path))
    env = {**BENCHLAB, "ENVIRONMENT_NAME": "desktop-s02", "AGENTENV_APP_SETTINGS": '{"calc": {}}'}
    with pytest.raises(NotServed) as e:
        await p.create_container(image_name=image, port=5000, env=env)
    msg = str(e.value)
    assert "doesn't serve the computer this task needs (desktop-s02)" in msg
    assert "it serves desktop-benchlab" in msg and "--env-sandbox local" in msg
    assert "push-image" not in msg and "Recorded" not in msg
    assert list(tmp_path.iterdir()) == []                                   # nothing recorded for it
    assert ("POST", "/v1/slots") not in fake.calls                          # no desktop was asked for


async def test_a_served_computer_with_other_settings_keeps_the_bring_your_own_advice(tmp_path):
    p = host(FakeDrums(templates=()), capture_env_dir=str(tmp_path))
    env = {**BENCHLAB, "AGENTENV_APP_SETTINGS": json.dumps({**APPS, "benchlab": {"mode": "hover", "seed": 6}})}
    with pytest.raises(provider.NoTemplate) as e:
        await p.create_container(image_name=OTHER_REF, port=5000, env=env)
    assert not isinstance(e.value, NotServed)
    assert "serves desktop-benchlab, but none of its templates was made with this deploy's settings" in str(e.value)
    assert "AGENTENV_APP_SETTINGS=" in str(e.value) and "drums-agentenv push-image" in str(e.value)
    assert len(list(tmp_path.glob("env-*.json"))) == 1


async def test_app_settings_match_whatever_their_key_order(caplog):
    fake = FakeDrums(templates=(), extra_ports=((27500, 18765),))
    p = host(fake)
    reordered = {"bench-sentinel": {"condition": "foreground"}, "benchlab": {"seed": 5, "mode": "hover"}}
    env = {**BENCHLAB, "AGENTENV_APP_SETTINGS": json.dumps(reordered, indent=1), "AGENTENV_CONTROL_TOKEN": "t"}
    with caplog.at_level(logging.INFO, logger="drums_agentenv.provider"):
        sb = await p.create_container(image_name=OTHER_REF, port=18765, env=env)
        await p.create_container(image_name=OTHER_REF, port=18765, env=env)
    assert sb.desktop.template == "bl-5"
    noted = [r for r in caplog.records if "runs its own build of agentenv-computers" in r.getMessage()]
    assert len(noted) == 1 and noted[0].levelno == logging.INFO      # informational, once
    await p.create_container(image_name=BENCHLAB_REF, port=18765, env=env)
    assert len([r for r in caplog.records if "runs its own build" in r.getMessage()]) == 1


# image or template missing -------------------------------------------------------------------------------------------
async def test_an_image_with_no_template_is_named():
    fake = FakeDrums()
    p = DrumsSandboxProvider(api=AsyncDrums(URL, "k", transport=fake.transport(), retries=1),
                             templates={"agentenv-ubuntu-24.04": "osworld-ubuntu"})
    with pytest.raises(provider.NoTemplate, match="This Drums host has no template for the image some/other:1 "
                                                   r"\(it has templates for: agentenv-ubuntu-24.04\)"):
        await p.create_container(image_name="some/other:1", port=5000, env={})


async def test_a_template_the_endpoint_maps_but_the_host_lacks_says_who_to_ask():
    fake = FakeDrums(templates=("something-else",))
    p = DrumsSandboxProvider(api=AsyncDrums(URL, "k", transport=fake.transport(), retries=1),
                             templates={"agentenv-ubuntu-24.04": "osworld-ubuntu"})
    with pytest.raises(DrumsAPIError) as e:
        await p.create_container(image_name="registry.example.com/agentenv-ubuntu-24.04:1", port=5000, env={})
    assert e.value.status == 404 and str(e.value).startswith("The host has no such template")
    assert "ask your Drums contact" in str(e.value)


# capacity --------------------------------------------------------------------------------------------------------------
async def test_a_full_host_is_retried_for_a_bounded_time_then_explained():
    fake = FakeDrums()
    api = AsyncDrums(URL, "k", transport=fake.transport(), retries=8, busy_wait_s=1.2)
    for _ in range(3):
        await api.create("osworld-ubuntu")
    fake.full = True
    t0 = time.monotonic()
    with pytest.raises(HostFull) as e:
        await api.create("osworld-ubuntu")
    took = time.monotonic() - t0
    msg = str(e.value)
    assert 1.2 <= took < 3.0
    assert sum(1 for c in fake.calls if c == ("POST", "/v1/slots")) > 3 + 1           # retried, then stopped
    assert msg.startswith("The Drums host is full: it refused a new desktop (not enough free memory for another "
                          "desktop) and was still full after 1 s of retries.")
    assert "It is running 3 desktops now, about as many as it holds." in msg
    assert "a lower --k on agent-env task run, or --max-concurrency on agent-env eval run" in msg
    assert "wait for running tasks to finish" in msg
    assert e.value.status == 429 and e.value.running == 3


def full_lines(caplog) -> list[logging.LogRecord]:
    return [r for r in caplog.records if "host is full" in r.getMessage()]


async def test_a_burst_the_host_clears_in_seconds_says_nothing(caplog):
    """drumsd sets memory aside for each create in flight, so a burst of 100 creates can be refused for a second or two
    on a host with room to spare. AgentEnv builds a provider, and so a client, for each deploy that names its sandbox
    (--env-sandbox drums): 100 clients here, at the real 15 s before the line."""
    assert client.FULL_SAY_AFTER_S == 15.0
    fake = FakeDrums(full_for=1.0)
    clients = [AsyncDrums(URL, "k", transport=fake.transport()) for _ in range(100)]
    got = await asyncio.gather(*(c.create("osworld-ubuntu") for c in clients))
    assert [g["state"] for g in got] == ["ready"] * 100
    assert fake.refused >= 100                             # each create was refused, then let in
    assert full_lines(caplog) == []


async def test_a_host_still_full_says_so_once_refusals_reach_the_mark(caplog, monkeypatch):
    monkeypatch.setattr(client, "FULL_SAY_AFTER_S", 0.5)  # 15 s in use
    fake = FakeDrums()
    api = AsyncDrums(URL, "k", transport=fake.transport(), busy_wait_s=120)
    for _ in range(3):
        await api.create("osworld-ubuntu")
    fake.full = True
    t0 = time.time()
    task = asyncio.ensure_future(api.create("osworld-ubuntu"))
    for _ in range(100):
        await asyncio.sleep(0.02)
        if full_lines(caplog):
            break
    task.cancel()
    with contextlib.suppress(asyncio.CancelledError):
        await task
    said = full_lines(caplog)
    assert [r.getMessage() for r in said] == [
        "Drums: the host is full (3 desktops running): waiting up to 2 min for a free slot"]
    assert said[0].levelname == "WARNING"
    assert 0.5 <= said[0].created - t0 < 0.8              # not with the first refusal: once they reach the mark


async def test_a_host_still_full_says_so_on_time_between_backed_off_retries(caplog, monkeypatch):
    """With no Retry-After, retries back off (about 1, 2, 4, 8 s, up to 15 s, each 0.5 to 1.5 times that). A retry is
    made when the refusals reach the mark, so the line comes then, not at the next backed-off retry."""
    monkeypatch.setattr(client, "FULL_SAY_AFTER_S", 1.0)  # 15 s in use
    monkeypatch.setattr(client.random, "random", lambda: 0.999)   # the longest backoff: the first retry at 1.5 s
    fake = FakeDrums(full=True, retry_after=None)
    api = AsyncDrums(URL, "k", transport=fake.transport(), busy_wait_s=120)
    t0 = time.time()
    task = asyncio.ensure_future(api.create("osworld-ubuntu"))
    for _ in range(150):
        await asyncio.sleep(0.02)
        if full_lines(caplog):
            break
    task.cancel()
    with contextlib.suppress(asyncio.CancelledError):
        await task
    said = full_lines(caplog)
    assert [r.getMessage() for r in said] == ["Drums: the host is full: waiting up to 2 min for a free slot"]
    assert 1.0 <= said[0].created - t0 < 1.3


async def test_a_full_host_says_it_once_for_parallel_creates(caplog, monkeypatch):
    monkeypatch.setattr(client, "FULL_SAY_AFTER_S", 0.3)  # 15 s in use
    fake = FakeDrums(full=True)
    api = AsyncDrums(URL, "k", transport=fake.transport(), busy_wait_s=1)
    got = await asyncio.gather(*(api.create("osworld-ubuntu") for _ in range(4)), return_exceptions=True)
    assert all(isinstance(g, HostFull) for g in got)
    assert [r.getMessage() for r in full_lines(caplog)] == ["Drums: the host is full: waiting up to 1 s for a free slot"]


async def test_a_host_that_stays_full_says_so_once_for_all_runs_then_each_fails_plainly(caplog, monkeypatch):
    """Each run with its own client, as AgentEnv builds them for --env-sandbox drums: still one line for the process,
    and each run then fails with the same plain message as before."""
    monkeypatch.setattr(client, "FULL_SAY_AFTER_S", 0.3)  # 15 s in use
    fake = FakeDrums(full=True)
    clients = [AsyncDrums(URL, "k", transport=fake.transport(), busy_wait_s=1) for _ in range(20)]
    got = await asyncio.gather(*(c.create("osworld-ubuntu") for c in clients), return_exceptions=True)
    assert all(isinstance(g, HostFull) for g in got)
    assert all(str(g).startswith("The Drums host is full: it refused a new desktop (not enough free memory for another "
                                 "desktop) and was still full after 1 s of retries.") for g in got)
    assert [r.getMessage() for r in full_lines(caplog)] == ["Drums: the host is full: waiting up to 1 s for a free slot"]


async def test_a_full_host_that_ends_its_wait_before_the_mark_only_fails_plainly(caplog):
    fake = FakeDrums(full=True)
    api = AsyncDrums(URL, "k", transport=fake.transport(), busy_wait_s=0.5)
    with pytest.raises(HostFull, match="The Drums host is full"):
        await api.create("osworld-ubuntu")
    assert full_lines(caplog) == []


async def test_an_endpoint_rate_limit_says_nothing_about_a_full_host(caplog):
    api = AsyncDrums(URL, "k", busy_wait_s=0.2, transport=httpx.MockTransport(
        lambda r: httpx.Response(429, text="<html><body>429 Too Many Requests</body></html>")))
    with pytest.raises(DrumsAPIError):
        await api.health()
    assert not any("host is full" in r.getMessage() for r in caplog.records)


async def test_a_full_host_that_frees_up_in_time_is_not_an_error():
    fake = FakeDrums(overload_first=2)
    api = AsyncDrums(URL, "k", transport=fake.transport(), busy_wait_s=5)
    assert (await api.create("osworld-ubuntu"))["state"] == "ready"


async def test_a_full_host_in_a_provider_run_raises_the_plain_message():
    fake = FakeDrums(full=True)
    p = DrumsSandboxProvider(api=AsyncDrums(URL, "k", transport=fake.transport(), busy_wait_s=0.2),
                             templates={"agentenv-ubuntu-24.04": "osworld-ubuntu"})
    with pytest.raises(HostFull, match="The Drums host is full"):
        await p.create_container(image_name="registry.example.com/agentenv-ubuntu-24.04:1", port=5000, env={})


async def test_an_endpoint_rate_limit_is_not_called_a_full_host():
    api = AsyncDrums(URL, "k", busy_wait_s=0.2, transport=httpx.MockTransport(
        lambda r: httpx.Response(429, text="<html><body>429 Too Many Requests</body></html>")))
    with pytest.raises(DrumsAPIError) as e:
        await api.health()
    assert not isinstance(e.value, HostFull) and "refusing requests for now" in str(e.value)


def test_busy_wait_is_a_provider_setting():
    p = DrumsSandboxProvider.from_config(url=URL, token="k", busy_wait_s=30)
    assert p._busy_wait_s == 30
    with pytest.raises(ConfigError, match="busy_wait_s"):
        DrumsSandboxProvider.from_config(url=URL, token="k", busy_wait_s="soon")


# the host can't be reached -----------------------------------------------------------------------------------------------
@pytest.mark.parametrize("error,says", [
    ("[Errno 111] Connection refused", "The host may be stopped: ask your Drums contact to start it"),
    ("timed out", "The host may be stopped: ask your Drums contact to start it"),
    ("[Errno -2] Name or service not known", "its name doesn't resolve from this machine"),
    ("[SSL: CERTIFICATE_VERIFY_FAILED] certificate verify failed", "A proxy that inspects HTTPS may be in the way"),
])
async def test_an_unreachable_host_says_why_and_what_to_do(error, says):
    def fail(request):
        raise httpx.ConnectError(error)
    api = AsyncDrums(URL, "k", retries=0, transport=httpx.MockTransport(fail))
    with pytest.raises(DrumsUnreachable) as e:
        await api.health()
    assert str(e.value).startswith(f"Can't reach the Drums host at {URL}") and says in str(e.value)


@pytest.fixture
def slept(monkeypatch):
    """The client's pauses between retries, recorded instead of slept."""
    import asyncio
    real, waits = asyncio.sleep, []

    async def sleep(s, *a, **kw):
        waits.append(s)
        await real(0)
    monkeypatch.setattr(asyncio, "sleep", sleep)
    return waits


@pytest.mark.parametrize("error", [httpx.ConnectTimeout("timed out"), httpx.ConnectError("[Errno 111] Connection refused")])
async def test_a_host_that_never_answered_is_named_after_one_quick_retry(slept, error):
    tries = []

    def fail(request):
        tries.append(request.url.path)
        raise error
    api = AsyncDrums(URL, "k", transport=httpx.MockTransport(fail))           # the provider's own retries (8)
    with pytest.raises(DrumsUnreachable, match="The host may be stopped"):
        await api.create("bl-10")
    assert len(tries) == 2 and len(slept) == 1 and slept[0] <= 1.5            # ~13 s at most with 6 s connects
    assert api._http.timeout.connect == 6.0


async def test_a_connect_that_got_no_answer_says_so():
    def silent(request):
        raise httpx.ConnectTimeout("")                                       # httpx gives no text for it
    api = AsyncDrums(URL, "k", retries=0, transport=httpx.MockTransport(silent))
    with pytest.raises(DrumsUnreachable, match=r"\(ConnectTimeout: no answer\)\. The host may be stopped"):
        await api.health()


async def test_a_slow_first_connect_that_gets_through_on_the_retry_is_not_reported(slept):
    tries = []

    def slow_once(request):
        tries.append(1)
        if len(tries) == 1:
            raise httpx.ConnectTimeout("timed out")
        return httpx.Response(200, json={"version": "0.4.3"})
    api = AsyncDrums(URL, "k", transport=httpx.MockTransport(slow_once))
    assert (await api.health())["version"] == "0.4.3" and len(tries) == 2


async def test_once_the_host_answered_a_connection_blip_gets_every_retry(slept):
    tries = []

    def blip(request):
        if request.url.path == "/v1/health":
            return httpx.Response(200, json={"version": "0.4.3"})
        tries.append(1)
        raise httpx.ConnectError("[Errno 111] Connection refused")
    api = AsyncDrums(URL, "k", retries=3, transport=httpx.MockTransport(blip))
    await api.health()
    with pytest.raises(DrumsUnreachable):
        await api.create("bl-10")
    assert len(tries) == 4                                                    # 1 + 3 retries, not 1 + 1


async def test_a_connection_dropped_after_it_was_made_gets_every_retry(slept):
    tries = []

    def dropped(request):
        tries.append(1)
        raise httpx.ReadError("Connection reset by peer")
    api = AsyncDrums(URL, "k", retries=3, transport=httpx.MockTransport(dropped))
    with pytest.raises(DrumsUnreachable):
        await api.health()
    assert len(tries) == 4


# the AgentEnv version ----------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("version,status", [
    ("0.9.1497", "tested"), ("0.9.1683", "tested"), ("0.9.1714", "tested"), ("0.9.1706", "untested"),
    ("0.9.1800", "untested"), ("1.0.0", "untested"), ("0.9.1400", "too_old"), (None, "missing"),
])
def test_agentenv_versions_are_judged_against_the_tested_list(version, status):
    assert compat.agentenv_status(version)[0] == status


def test_the_provider_refuses_a_too_old_agentenv_and_warns_once_on_an_untested_one(monkeypatch, caplog):
    monkeypatch.setattr(compat, "agentenv_version", lambda: "0.9.1400")
    with pytest.raises(ConfigError, match="older than this provider supports"):
        DrumsSandboxProvider.from_config(url=URL, token="k")
    monkeypatch.setattr(compat, "agentenv_version", lambda: "0.9.1800")
    monkeypatch.setattr(provider, "_warned_version", False)
    with caplog.at_level(logging.WARNING, logger="drums_agentenv.provider"):
        DrumsSandboxProvider.from_config(url=URL, token="k")
        DrumsSandboxProvider.from_config(url=URL, token="k")
    warned = [r for r in caplog.records if "not a version this provider was tested with" in r.getMessage()]
    assert len(warned) == 1


def test_an_agentenv_the_provider_cant_load_with_says_what_to_install():
    code = ("import sys; sys.modules['agent_env.attribution'] = None\n"
            "import drums_agentenv.provider")
    p = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=120, check=False)
    assert p.returncode != 0
    assert "drums-agentenv can't load with AgentEnv" in p.stderr
    assert "pip install agentenv-framework==0.9.1714" in p.stderr
