"""Async client for the Drums desktop API (drumsd, or the Drums Cloud gateway, which serves the same routes).

No AgentEnv dependency: this module and ``desktop.py`` work on their own. ``provider.py`` builds the AgentEnv sandbox
provider on top of them.
"""

from __future__ import annotations

import asyncio
import base64
import logging
import random
import time
from typing import Any, Optional

import httpx

from drums_agentenv import credentials

logger = logging.getLogger(__name__)

DEFAULT_TEMPLATE = "osworld-ubuntu"
# drumsd answers 429 (code "overloaded") when its memory admission control refuses a create, fork or save; a gateway
# answers 503 while its host is busy. Both are safe to retry: nothing was started.
_RETRY_STATUSES = (429, 502, 503, 504)
# How long a create waits through 429s before it says the host is full: a burst that the host absorbs as desktops end
# gets through; a host that stays full gets a plain answer instead of a wait with no end.
BUSY_WAIT_S = 120.0
# How long a create's refusals go on before it says why it waits. drumsd sets memory aside for each create in flight,
# so a burst of a hundred creates can be refused for a second or two on a host with room to spare: that says nothing.
# A host that stays full says so by then.
FULL_SAY_AFTER_S = 15.0
# When this process last said an endpoint is full, for all of its clients: AgentEnv builds a provider, and so a
# client, for each deploy that names its sandbox (--env-sandbox drums), and a hundred runs should say it once.
_full_said: dict[str, float] = {}
_ADMISSION_REASONS = {"memory": "not enough free memory for another desktop",
                      "memory_pressure": "its memory is under pressure",
                      "state_space": "not enough disk left for saved states"}


def _hint(status: int, method: str, path: str) -> str:
    """What to do about a refusal, in one sentence."""
    if status == 401:
        return ("the Drums key was refused. Run `drums-agentenv login` again and paste the whole drums_sk_ key, or "
                "make a new one on the API keys page at console.drums.run (if you set DRUMS_TOKEN, it wins over the "
                "saved key: fix or unset it)")
    if status == 403:
        return "this key may not do that on this endpoint; ask your Drums contact which endpoint your key is for"
    if status == 404 and method == "POST" and path == "/v1/slots":
        return ("the host has no such template (the endpoint maps it, but it isn't on the host): ask your Drums "
                "contact; `drums-agentenv doctor` shows what the host has")
    if status == 404 and path.startswith("/v1/slots/"):
        return "the desktop is gone (deleted, or it reached its time limit)"
    if status == 404 and path.startswith("/edge/"):
        return "this endpoint has no Drums edge (a drumsd you run yourself): configure templates and port_url locally"
    if status == 429:
        return ("the Drums endpoint is refusing requests for now (too many at once): run fewer at once (a lower --k on "
                "agent-env task run, or --max-concurrency on agent-env eval run), or wait a minute and run again")
    if status in (502, 503, 504):
        return "the Drums host did not answer in time; retry, and run `drums-agentenv doctor` if it keeps failing"
    return ""


class DrumsAPIError(RuntimeError):
    """The Drums API refused a request. The message says what to do first, then the request and the answer."""

    def __init__(self, status: int, method: str, path: str, body: Any):
        self.status, self.method, self.path, self.body = status, method, path, body
        self.hint = _hint(status, method, path)
        detail = f"Drums API {method} {path}: HTTP {status}: {str(body)[:500]}"
        super().__init__(f"{self.hint[:1].upper()}{self.hint[1:]} ({detail})" if self.hint else detail)


def overloaded(body: Any) -> bool:
    """drumsd's admission refusal (the host is full), as opposed to an edge's per-key rate limit (also a 429)."""
    return isinstance(body, dict) and body.get("code") == "overloaded"


class HostFull(DrumsAPIError):
    """The host refused new desktops (429, code "overloaded") for longer than the provider waits: it is full."""

    def __init__(self, method: str, path: str, body: Any, waited_s: float, running: Optional[int] = None):
        super().__init__(429, method, path, body)
        self.waited_s, self.running = waited_s, running
        reason = body.get("reason") if isinstance(body, dict) else None
        why = _ADMISSION_REASONS.get(reason, str(reason) if reason else "it is at capacity")
        still = f" and was still full after {waited_s:.0f} s of retries" if waited_s >= 1 else ""
        holding = f" It is running {running} desktops now, about as many as it holds." if running else ""
        self.hint = (f"The Drums host is full: it refused a new desktop ({why}){still}.{holding} Run fewer at once "
                     f"(a lower --k on agent-env task run, or --max-concurrency on agent-env eval run), or wait for "
                     f"running tasks to finish and run again")
        self.args = (self.hint,)


# Until the endpoint has answered once, a connection that can't be made is retried once, quickly, then reported: a
# stopped host (packets dropped) is named within about 15 s (two connects of CONNECT_TIMEOUT_S and a ~1 s pause), a
# refused one within about a second. A TCP connect and a TLS handshake each get CONNECT_TIMEOUT_S, which holds a few
# lost SYNs and seconds of round trip, so a slow but working link still connects. Once the endpoint has answered any
# request of this client, connection errors are a blip on a host that is up and get every retry.
CONNECT_TIMEOUT_S = 6.0
UNREACHED_RETRIES = 1


class DrumsUnreachable(ConnectionError):
    """The Drums endpoint could not be reached at all (DNS, TLS, refused, timed out), after every retry."""


def unreachable_message(url: str, error: BaseException) -> str:
    """Why ``url`` can't be reached, and what to do, in plain words."""
    name, detail = type(error).__name__, str(error).strip()
    detail = detail or {"ConnectTimeout": "no answer", "ReadError": "the connection dropped",
                        "RemoteProtocolError": "the connection dropped"}.get(name, "")
    text = f"{name}: {detail}" if detail else name
    low = text.lower()
    if any(s in low for s in ("name or service not known", "nodename nor servname", "getaddrinfo failed",
                              "temporary failure in name resolution", "no address associated")):
        return (f"Can't reach the Drums host at {url}: its name doesn't resolve from this machine ({text}). Check the "
                f"URL you were given (drums-agentenv login --url URL) and this machine's DNS")
    if "certificate" in low or "ssl" in low or "tls" in low:
        return (f"Can't reach the Drums host at {url}: the secure connection failed ({text}). A proxy that inspects "
                f"HTTPS may be in the way; ask your network admin, or your Drums contact")
    return (f"Can't reach the Drums host at {url} ({text}). The host may be stopped: ask your Drums contact to start "
            f"it. If it should be running, check that this machine can open {url} (no proxy or firewall in the way)")


class DesktopNotFound(DrumsAPIError):
    pass


class AsyncDrums:
    """One connection to a Drums API. Every method is a coroutine; creates run concurrently up to ``max_concurrency``.

    ``url``: the endpoint you were given (``https://drums.example.com``), or ``http://127.0.0.1:7070`` for a drumsd
    you run, through an ssh tunnel. ``token``: your ``drums_sk_`` key, or the host token for drumsd. Both default to
    ``DRUMS_URL`` / ``DRUMS_TOKEN``, then to the login ``drums-agentenv login`` saved.

    A create the host refuses as full (429) is retried for up to ``busy_wait_s`` seconds, then raises ``HostFull``.
    Once its refusals have gone on for ``FULL_SAY_AFTER_S`` (15 s), it logs why it waits, once for the whole process.
    """

    def __init__(self, url: Optional[str] = None, token: Optional[str] = None, *, max_concurrency: int = 64,
                 timeout: float = 900.0, retries: int = 8, transport: Optional[httpx.AsyncBaseTransport] = None,
                 busy_wait_s: float = BUSY_WAIT_S, connect_timeout: float = CONNECT_TIMEOUT_S):
        found = credentials.resolve(url, token, given_as="the arguments")
        self.url, token = found.url, found.token
        self._headers = {"Authorization": f"Bearer {token}"}
        self._sem = asyncio.Semaphore(max_concurrency)
        self._retries = retries
        self._reached = False            # the endpoint has answered a request of this client (any HTTP status)
        self._busy_wait_s = busy_wait_s
        self._http = httpx.AsyncClient(base_url=self.url, headers=self._headers,
                                       timeout=httpx.Timeout(timeout, connect=connect_timeout),
                                       transport=transport, limits=httpx.Limits(max_connections=max_concurrency + 8))

    async def aclose(self) -> None:
        await self._http.aclose()

    async def __aenter__(self) -> "AsyncDrums":
        return self

    async def __aexit__(self, *exc) -> None:
        await self.aclose()

    # transport ------------------------------------------------------------------------------------------------------
    async def call(self, method: str, path: str, body: Any = None, *, raw: bool = False, retry: bool = True) -> Any:
        attempt, busy, t0 = 0, 0, time.monotonic()
        full_since: Optional[float] = None   # when the host first refused this call as full (monotonic)
        said = False
        while True:
            try:
                r = await self._http.request(method, path, json=body)
            except (httpx.ConnectError, httpx.ConnectTimeout) as e:
                # no connection: before the endpoint has ever answered, one quick retry; after, the full retries
                first = not self._reached
                if not retry or attempt >= (min(self._retries, UNREACHED_RETRIES) if first else self._retries):
                    raise DrumsUnreachable(unreachable_message(self.url, e)) from e
                attempt += 1
                await asyncio.sleep((1.0 if first else min(30.0, 0.5 * 2 ** attempt)) * (0.5 + random.random()))
                logger.debug("Drums %s %s can't connect (%s), retry %s", method, path, e, attempt)
                continue
            except (httpx.RemoteProtocolError, httpx.ReadError) as e:
                # connected, then dropped: the host was there, so every retry
                if not retry or attempt >= self._retries:
                    raise DrumsUnreachable(unreachable_message(self.url, e)) from e
                attempt += 1
                await asyncio.sleep(min(30.0, 0.5 * 2 ** attempt) * (0.5 + random.random()))
                logger.debug("Drums %s %s transport error %s, retry %s", method, path, e, attempt)
                continue
            self._reached = True
            if r.status_code == 429 and retry:
                # the host is full for now: wait while it may free up, say why once that has gone on for a while, and
                # in the end say plainly that it is full
                now = time.monotonic()
                waited = now - t0
                if waited < self._busy_wait_s:
                    busy += 1
                    if overloaded(_payload(r)):
                        full_since = now if full_since is None else full_since
                        if not said and now - full_since >= FULL_SAY_AFTER_S:
                            said = True
                            await self._say_full()
                    ra = r.headers.get("retry-after")
                    wait = float(ra) if ra and ra.replace(".", "", 1).isdigit() else min(15.0, 0.5 * 2 ** busy)
                    wait = min(max(0.1, wait * (0.5 + random.random())), max(0.0, self._busy_wait_s - waited))
                    if full_since is not None and not said and (due := full_since + FULL_SAY_AFTER_S - now) > 0:
                        wait = min(wait, due)    # try again then, so a host that is still full says so on time
                    logger.info("Drums host refused %s %s for now (429); retrying in %.1f s", method, path, wait)
                    await asyncio.sleep(wait)
                    continue
                payload = _payload(r)
                if overloaded(payload):
                    raise HostFull(method, path, payload, waited, await self._running())
                raise DrumsAPIError(429, method, path, payload)
            if r.status_code in _RETRY_STATUSES and retry and attempt < self._retries:
                attempt += 1
                ra = r.headers.get("retry-after")
                wait = float(ra) if ra and ra.replace(".", "", 1).isdigit() else min(30.0, 0.5 * 2 ** attempt)
                await asyncio.sleep(wait * (0.5 + random.random()))
                continue
            if r.status_code >= 400:
                payload = _payload(r)
                if r.status_code == 429 and overloaded(payload):
                    raise HostFull(method, path, payload, time.monotonic() - t0)
                cls = DesktopNotFound if r.status_code == 404 else DrumsAPIError
                raise cls(r.status_code, method, path, payload)
            if raw:
                return r.content
            return r.json() if r.content else None

    async def _say_full(self) -> None:
        """One line saying why nothing seems to happen, once a create has been refused as full for FULL_SAY_AFTER_S:
        the host is full and this waits up to busy_wait_s for a free slot. Once per wait period for all of this
        process's clients of the endpoint, so parallel runs say it once, each with its own client or not."""
        now = time.monotonic()
        if now - _full_said.get(self.url, -1e9) < self._busy_wait_s:
            return
        _full_said[self.url] = now
        running = await self._running()
        n = f" ({running} desktops running)" if running else ""
        w = self._busy_wait_s
        span = f"{w / 60:g} min" if w >= 60 and w % 60 == 0 else f"{w:.0f} s"
        logger.warning("Drums: the host is full%s: waiting up to %s for a free slot", n, span)

    async def _running(self) -> Optional[int]:
        """How many desktops the host is running now, or None when it doesn't say in time."""
        try:
            r = await asyncio.wait_for(self._http.get("/v1/slots"), 10)
            slots = r.json() if r.status_code == 200 else None
        except Exception:  # noqa: BLE001 - this only adds a number to an error
            return None
        if isinstance(slots, dict):
            slots = slots.get("slots")
        if not isinstance(slots, list):
            return None
        return sum(1 for s in slots if isinstance(s, dict) and s.get("state") not in ("destroying", "destroyed"))

    # desktops -------------------------------------------------------------------------------------------------------
    async def create(self, template: str = DEFAULT_TEMPLATE, *, task: Optional[dict] = None,
                     idle_timeout_s: Optional[float] = None, ttl_s: Optional[float] = None) -> dict:
        """A new desktop restored from ``template`` (an installed image or a saved state). Returns its record once
        every synchronous gate ran; ``record['state'] == 'ready'`` when it came up."""
        body: dict[str, Any] = {"checkpoint": template}
        if task is not None:
            body["task"] = task
        if idle_timeout_s is not None:
            body["idle_timeout_s"] = idle_timeout_s
        if ttl_s is not None:
            body["ttl_s"] = ttl_s
        async with self._sem:
            return await self.call("POST", "/v1/slots", body)

    async def create_many(self, n: int, template: str = DEFAULT_TEMPLATE, **kw) -> list:
        """``n`` desktops at once. Returns a list in order: each a record, or the exception that creating it raised."""
        return list(await asyncio.gather(*(self.create(template, **kw) for _ in range(n)), return_exceptions=True))

    async def get(self, desktop_id: str) -> dict:
        return await self.call("GET", f"/v1/slots/{desktop_id}")

    async def delete(self, desktop_id: str) -> Optional[dict]:
        """Idempotent: a desktop that is already gone is not an error."""
        try:
            return await self.call("DELETE", f"/v1/slots/{desktop_id}")
        except DesktopNotFound:
            return None

    async def reset(self, desktop_id: str) -> dict:
        """A new episode in place: same id, same ports, restored from the desktop's template."""
        return await self.call("POST", f"/v1/slots/{desktop_id}/reset", {})

    async def fork(self, desktop_id: str, n: int, *, keep_state: bool = False, **lease) -> dict:
        """Save the desktop's live state and start ``n`` children from it (the parent keeps running)."""
        body: dict[str, Any] = {"n": n, **{k: v for k, v in lease.items() if v is not None}}
        if not keep_state:
            body["delete_state_with_children"] = True
        async with self._sem:
            return await self.call("POST", f"/v1/slots/{desktop_id}/branch", body)

    async def save(self, desktop_id: str, **kw) -> dict:
        return await self.call("POST", f"/v1/slots/{desktop_id}/capture", kw or {})

    async def delete_state(self, state_id: str) -> Optional[dict]:
        try:
            return await self.call("DELETE", f"/v1/checkpoints/{state_id}")
        except DesktopNotFound:
            return None

    async def step(self, desktop_id: str, action: dict, *, screenshot: bool = False) -> dict:
        return await self.call("POST", f"/v1/slots/{desktop_id}/step", {"action": action, "screenshot": screenshot},
                               retry=False)

    async def execute(self, desktop_id: str, command, *, shell: bool = False) -> dict:
        """Run a command in the desktop as its session user. Returns the guest's reply:
        ``{"returncode", "output", "error", ...}``."""
        r = await self.step(desktop_id, {"type": "execute", "command": command, "shell": shell})
        return r.get("result") or {}

    async def screenshot(self, desktop_id: str) -> bytes:
        return await self.call("GET", f"/v1/slots/{desktop_id}/screenshot", raw=True)

    async def health(self) -> dict:
        return await self.call("GET", "/v1/health")

    async def templates(self) -> list:
        r = await self.call("GET", "/v1/checkpoints")
        return r if isinstance(r, list) else r.get("checkpoints", [])

    async def edge_config(self) -> Optional[dict]:
        """The settings a Drums edge serves for this key (templates, port URLs, BYO control settings), or None when the
        endpoint is a plain drumsd with no edge."""
        try:
            return await self.call("GET", "/edge/v1/config", retry=True)
        except DrumsAPIError as e:
            if e.status in (404, 405):
                return None
            raise

    async def desktops(self) -> list:
        r = await self.call("GET", "/v1/slots")
        return r if isinstance(r, list) else r.get("slots", [])


def _payload(r: httpx.Response) -> Any:
    try:
        return r.json()
    except ValueError:
        return r.text


def b64(data: bytes) -> str:
    return base64.b64encode(data).decode()
