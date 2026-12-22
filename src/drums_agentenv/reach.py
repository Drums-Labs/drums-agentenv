"""How an agent in a container on this machine reaches a desktop's ports when the port URLs are on loopback.

A Drums host you run yourself (or an ssh tunnel to one) gives port URLs like ``http://127.0.0.1:30184``. A process on
this machine reaches them as they are. AgentEnv's agent container does not: it reaches this machine as
``host.docker.internal``, and on Linux that name is the Docker bridge's gateway (172.17.0.1), where nothing listening
on 127.0.0.1 answers. So, for a loopback port URL handed to a container:

- Docker Desktop: the host is rewritten to ``host.docker.internal``. Docker Desktop sends that name to this machine's
  loopback, so nothing else is needed.
- Docker Engine on Linux: the host is rewritten, and this process relays the port. It listens on the bridge gateway at
  the same port number and copies bytes to 127.0.0.1. The relay lives in the process that runs the task (AgentEnv's
  local runner runs tasks in process), and stops when the desktop is deleted.

URLs that are not on loopback (a Drums edge's ``https://...``) are left as they are.

``container_reach`` (provider config) or ``DRUMS_CONTAINER_REACH`` picks the behaviour: ``auto`` (the default),
``relay``, ``rewrite`` (host name only) or ``off``.
"""

from __future__ import annotations

import asyncio
import contextlib
import functools
import logging
import os
import platform
import shutil
import subprocess
import threading
from ipaddress import ip_address
from typing import Iterable, Optional
from urllib.parse import urlsplit, urlunsplit

logger = logging.getLogger(__name__)

HOST_ALIAS = "host.docker.internal"
MODES = ("auto", "relay", "rewrite", "off")
_mode = "auto"


def set_mode(mode: Optional[str]) -> None:
    """The provider's ``container_reach``; ``DRUMS_CONTAINER_REACH`` wins over it."""
    global _mode
    if mode is not None:
        if mode not in MODES:
            raise ValueError(f"container_reach must be one of {MODES}, not {mode!r}")
        _mode = mode


def mode() -> str:
    env = os.environ.get("DRUMS_CONTAINER_REACH", "").strip().lower()
    return env if env in MODES else _mode


def is_loopback(host: Optional[str]) -> bool:
    """``localhost``, a loopback address, or the unspecified address a server listening everywhere prints."""
    if host is None:
        return False
    if host.lower() == "localhost":
        return True
    try:
        address = ip_address(host.strip("[]"))
    except ValueError:
        return False
    return address.is_loopback or address.is_unspecified


def _docker(*args: str, timeout: float = 10) -> Optional[str]:
    exe = shutil.which("docker")
    if exe is None:
        return None
    try:
        r = subprocess.run([exe, *args], capture_output=True, text=True, timeout=timeout)
    except (OSError, subprocess.TimeoutExpired):
        return None
    return r.stdout.strip() if r.returncode == 0 else None


@functools.cache
def docker_kind() -> Optional[str]:
    """``desktop`` (Docker Desktop: host.docker.internal reaches this machine's loopback), ``engine`` (Docker Engine on
    Linux: it reaches the bridge gateway), or None (no Docker answering here)."""
    if platform.system() != "Linux":
        return "desktop" if shutil.which("docker") else None
    os_name = _docker("info", "--format", "{{.OperatingSystem}}")
    if os_name is None:
        return None
    return "desktop" if "Docker Desktop" in os_name else "engine"


@functools.cache
def bridge_gateway() -> Optional[str]:
    """The address ``host-gateway`` gives a container on Docker's default bridge (where AgentEnv runs its agent)."""
    gw = _docker("network", "inspect", "bridge", "--format", "{{(index .IPAM.Config 0).Gateway}}")
    try:
        return str(ip_address(gw)) if gw else None
    except ValueError:
        return None


def plan() -> tuple[str, Optional[str]]:
    """(what is done to a loopback URL for a container, the relay's listen address): ``("off", None)``,
    ``("rewrite", None)`` or ``("relay", gateway)``."""
    m = mode()
    if m == "off":
        return "off", None
    if m == "rewrite":
        return "rewrite", None
    kind = docker_kind()
    if m == "auto" and kind != "engine":
        return "rewrite", None
    gw = bridge_gateway()
    if gw is None:
        logger.warning("Drums: no Docker bridge gateway found here, so a container can't be given a relay to the "
                       "desktop's ports; rewriting the host name only")
        return "rewrite", None
    return "relay", gw


def _port(parts) -> Optional[int]:
    try:
        return parts.port or {"http": 80, "https": 443, "ws": 80, "wss": 443}.get(parts.scheme)
    except ValueError:
        return None


def container_url(url: str) -> str:
    """``url``, which this machine reaches, as a container on this machine's Docker reaches it."""
    parts = urlsplit(url)
    if not is_loopback(parts.hostname):
        return url
    what, gateway = plan()
    if what == "off":
        return url
    port = _port(parts)
    if what == "relay" and port is not None:
        RELAY.expose(gateway, port)
    userinfo, at, _ = parts.netloc.rpartition("@")
    netloc = f"{userinfo}{at}{HOST_ALIAS}" + (f":{parts.port}" if parts.port is not None else "")
    return urlunsplit(parts._replace(netloc=netloc))


# which desktop holds which loopback port, so a desktop's relays stop when it is deleted ------------------------------
_owners: dict[str, set[int]] = {}
_owners_lock = threading.Lock()


def remember(desktop_id: str, urls: Iterable[str]) -> None:
    ports = set()
    for u in urls:
        parts = urlsplit(u)
        if is_loopback(parts.hostname) and (p := _port(parts)) is not None:
            ports.add(p)
    if ports:
        with _owners_lock:
            _owners[desktop_id] = ports


def forget(desktop_id: str) -> None:
    """Stop relaying a desktop's ports. Called before the desktop is deleted, so no later desktop has its ports yet."""
    with _owners_lock:
        ports = _owners.pop(desktop_id, set())
    for p in ports:
        RELAY.release(p)


class Relay:
    """TCP relays on one background event loop (one thread for all of them): ``listen address:port`` to
    ``target:port``."""

    def __init__(self, target: str = "127.0.0.1"):
        self.target = target
        self._loop: Optional[asyncio.AbstractEventLoop] = None
        self._lock = threading.Lock()
        self._servers: dict[int, asyncio.base_events.Server] = {}
        self._conns: dict[int, set[asyncio.StreamWriter]] = {}
        self._elsewhere: set[int] = set()     # ports another process (or the host itself) already serves there

    def _ensure_loop(self) -> asyncio.AbstractEventLoop:
        if self._loop is None:
            loop = asyncio.new_event_loop()
            threading.Thread(target=loop.run_forever, name="drums-relay", daemon=True).start()
            self._loop = loop
        return self._loop

    def exposed(self, port: int) -> bool:
        return port in self._servers or port in self._elsewhere

    def expose(self, listen: str, port: int, *, listen_port: Optional[int] = None) -> int:
        """Relay ``listen:listen_port`` (default: the same port) to ``target:port``. Idempotent. Returns the port it
        listens on. A port already taken at ``listen`` is taken to be relayed already (another provider process, or a
        listener on every address), and left alone."""
        lp = port if listen_port is None else listen_port
        with self._lock:
            if port in self._servers:
                return self._servers[port].sockets[0].getsockname()[1]
            if port in self._elsewhere:
                return lp
            loop = self._ensure_loop()
            fut = asyncio.run_coroutine_threadsafe(self._serve(listen, lp, port), loop)
            try:
                server = fut.result(timeout=10)
            except OSError as e:
                if e.errno in (98, 48):          # EADDRINUSE (its number differs between kernels)
                    logger.debug("Drums relay: %s:%s is already served here", listen, lp)
                    self._elsewhere.add(port)
                    return lp
                raise RuntimeError(f"Drums: can't relay {listen}:{lp} to {self.target}:{port} for an agent container "
                                   f"({e}). Set container_reach = \"off\" and make the port reachable another way, or "
                                   f"run the agent on this machine") from e
            self._servers[port] = server
            self._conns[port] = set()
            actual = server.sockets[0].getsockname()[1]
            logger.info("Drums relay: %s:%s -> %s:%s for an agent container", listen, actual, self.target, port)
            return actual

    async def _serve(self, listen: str, listen_port: int, port: int):
        async def handle(reader: asyncio.StreamReader, writer: asyncio.StreamWriter):
            conns = self._conns.setdefault(port, set())
            conns.add(writer)
            try:
                up_r, up_w = await asyncio.open_connection(self.target, port)
            except OSError:
                conns.discard(writer)
                writer.close()
                return
            conns.add(up_w)

            async def pump(src: asyncio.StreamReader, dst: asyncio.StreamWriter):
                try:
                    while data := await src.read(65536):
                        dst.write(data)
                        await dst.drain()
                except (ConnectionError, OSError):
                    pass
                finally:
                    with contextlib.suppress(OSError, RuntimeError):
                        if dst.can_write_eof():
                            dst.write_eof()

            try:
                await asyncio.gather(pump(reader, up_w), pump(up_r, writer))
            finally:
                for w in (writer, up_w):
                    conns.discard(w)
                    w.close()

        return await asyncio.start_server(handle, listen, listen_port, reuse_address=True)

    def release(self, port: int) -> None:
        with self._lock:
            self._elsewhere.discard(port)
            server = self._servers.pop(port, None)
            conns = self._conns.pop(port, set())
            if server is None or self._loop is None:
                return

            def close():
                server.close()
                for w in conns:
                    w.close()
            self._loop.call_soon_threadsafe(close)

    def release_all(self) -> None:
        for port in list(self._servers):
            self.release(port)


RELAY = Relay()
