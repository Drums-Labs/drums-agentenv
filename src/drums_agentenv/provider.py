"""Drums as an AgentEnv sandbox provider (registry name ``drums``).

Shape: a *container backend*. A Drums desktop is not a VM with Docker in it: it is a desktop restored from a CRIU
template of a running desktop, in its own namespaces and cgroup, on a shared host kernel. So ``create_container`` boots
a computer image by restoring the Drums template that image maps to, and ``reset_container`` is a Drums reset (same id,
same URLs, a fresh restore), which is what makes Drums fast.

It is a remote API: AgentEnv runs on your machine and calls the Drums API; the desktops live on a Drums host.

Installing the package registers it (entry point ``drums``), and ``drums-agentenv login`` saves the endpoint and key, so
``agent-env task run --env-sandbox drums`` needs no config. ``DRUMS_URL`` and ``DRUMS_TOKEN`` win over the saved login,
and ``.agentenv/config.toml`` wins over both::

    [sandbox.providers.drums.config]
    url = "https://drums.example.com"
    token = "env:DRUMS_TOKEN"

A Drums endpoint with an edge (a host Drums runs for you) serves the rest: the image -> template map, each template's
baked environment, the port URLs and the BYO control settings (``GET /edge/v1/config``). Anything set here wins over
it. Against a drumsd you run yourself, set ``templates`` and ``port_url`` here.

Port URLs on loopback (a drumsd on this machine, or an ssh tunnel) are rewritten for AgentEnv's agent container, and on
Linux relayed to it: see ``reach.py``.
"""

from __future__ import annotations

import asyncio
import contextlib
import hashlib
import json
import os
import re
import logging
from typing import Any, ClassVar, Optional, Self
from urllib.parse import urlsplit

from drums_agentenv import compat, credentials, reach

try:
    from agent_env.attribution import Attribution
    from agent_env.config import get_config
    from agent_env.config.errors import ConfigError
    from agent_env.providers.sandbox_providers.sandbox import NetworkMode, NetworkPolicy, Sandbox
    from agent_env.providers.sandbox_providers.sandbox_provider import (
        SANDBOX_MODE_CONTAINER,
        SandboxNotFoundError,
        SandboxProvider,
        apply_default_attribution,
        refuse_unenforceable_policy,
    )
except ImportError as e:  # an AgentEnv this provider doesn't know: say which, and what to install
    raise ImportError(f"drums-agentenv can't load with AgentEnv {compat.agentenv_version() or '(not installed)'}: {e}. "
                      f"It was tested with AgentEnv {', '.join(compat.TESTED_AGENTENV)}: pip install "
                      f"agentenv-framework=={compat.RECOMMENDED_AGENTENV}") from e

from drums_agentenv.client import BUSY_WAIT_S, AsyncDrums, DesktopNotFound
from drums_agentenv.desktop import _CHUNK, CommandResult, Desktop

logger = logging.getLogger(__name__)

REGISTRY_NAME = "drums"
_GONE_STATES = ("destroying", "destroyed")
_CONFIG_KEYS = {"url", "token", "templates", "port_url", "guest_port", "idle_timeout_s", "max_concurrency",
                "max_cpu", "max_memory_mb", "template_env", "root_exec_port", "root_exec_token", "on_this_machine",
                "capture_env_dir", "port_map", "control_digest_path", "auto_config", "container_reach", "busy_wait_s"}
# Settings a Drums edge may serve (GET /edge/v1/config); a value set in the local config wins.
_REMOTE_KEYS = ("port_url", "templates", "template_env", "guest_port", "root_exec_port", "root_exec_token", "port_map",
                "control_digest_path")
DEFAULT_PORT_URL = "http://127.0.0.1:{host_port}"
DEFAULT_CAPTURE_DIR = os.path.join(os.path.expanduser("~"), ".drums", "envs")


class NoTemplate(ValueError):
    """The image (or this deploy environment of it) has no Drums template yet."""


class NotServed(NoTemplate):
    """The computer a deploy needs (its ENVIRONMENT_NAME) is not one this host serves at all."""


class _ByTemplate:
    """What the provider's containers run, in AgentEnv's ``Accepts`` terms: an image that maps to a Drums template.
    Drums never pulls an image (a desktop is restored from a template made from it), so where the image's registry is
    doesn't matter; an unmapped image is refused at create, with what to do."""

    name = "BY_TEMPLATE"
    value = "drums_template"

    def problem(self, image, *, on_this_machine: bool):
        return None

    def __repr__(self) -> str:
        return "Accepts.BY_TEMPLATE (drums)"
# The deploy environment a computer boots with that a Drums template bakes in: a desktop is restored, not booted, so
# the variables its processes started with are the template's. A template declares its values of these in
# `template_env`; a create whose environment differs on any of them is refused, never approximated. The control
# token (minted per deploy) is not among them: see README, "Bring your own image".
_BAKED_PREFIXES = ("ENVIRONMENT_NAME", "AGENTENV_SETTING_", "AGENTENV_APP_SETTINGS", "AGENTENV_COMPUTER_SETTINGS",
                   "AGENTENV_TOOL_PREFIX", "AGENTENV_HOLD_BOOT_LAUNCH")
_PER_DEPLOY = ("AGENTENV_CONTROL_TOKEN", "AGENTENV_CONTROL_TOKEN_SHA256")


# Baked values that are JSON: equal when they hold the same settings, whatever the key order or spacing.
_JSON_BAKED = ("AGENTENV_APP_SETTINGS", "AGENTENV_COMPUTER_SETTINGS")
_warned_version = False


def baked(env: dict[str, str]) -> dict[str, str]:
    """The part of a deploy environment a template must match."""
    return {k: v for k, v in env.items() if k.startswith(_BAKED_PREFIXES)}


def same_baked(a: dict[str, str], b: dict[str, str]) -> bool:
    """Whether two baked environments are the same: every key, every value (JSON values compared as data)."""
    if a.keys() != b.keys():
        return False
    for k, v in a.items():
        if v == b[k]:
            continue
        if k in _JSON_BAKED:
            try:
                if json.loads(v) == json.loads(b[k]):
                    continue
            except (TypeError, ValueError):
                pass
        return False
    return True


class _Stream:
    def __init__(self, data: bytes):
        self._data = data

    async def read(self) -> bytes:
        return self._data

    async def __aiter__(self):
        yield self._data


class _Process:
    """What AgentEnv's ``exec`` returns: async ``stdout.read()``, ``stderr.read()`` and ``wait()``."""

    def __init__(self, result: CommandResult):
        self.stdout = _Stream(result.stdout.encode())
        self.stderr = _Stream(result.stderr.encode())
        self._rc = result.returncode

    async def wait(self) -> int:
        return self._rc


def tunnel_urls_for(record: dict, port_url: str, guest_port: int) -> dict[int, str]:
    """``{guest port: URL}`` for every port the desktop forwards: its guest server's port and each extra port."""
    ports: dict[int, int] = {}
    if record.get("port"):
        ports[guest_port] = int(record["port"])
    for pair in record.get("extra_ports") or []:
        host_port, inner = int(pair[0]), int(pair[1])
        ports[inner] = host_port
    return {inner: port_url.format(host_port=host, port=inner, id=record["id"]) for inner, host in ports.items()}


class DrumsSandbox(Sandbox):
    type = REGISTRY_NAME
    mode = SANDBOX_MODE_CONTAINER

    def __init__(self, desktop: Desktop, tunnel_urls: dict[int, str], root_exec: Optional[tuple[str, str]] = None):
        self.desktop = desktop
        self.sandbox_id = desktop.id
        self.tunnel_urls = tunnel_urls
        self._root_exec = root_exec      # (url of the template's root exec channel, its bearer token)
        self.vnc_url = None
        # Drums desktops have no network interface but loopback: no egress at all.
        self.network_policy = NetworkPolicy(mode=NetworkMode.ALLOWLIST)

    async def terminate(self) -> None:
        reach.forget(self.sandbox_id)       # before the delete frees its ports for another desktop
        await self.desktop.delete()

    async def exec(self, *command: str) -> _Process:
        if not command:
            raise ValueError("exec needs a command")
        try:
            if self._root_exec is not None:
                result = await self._exec_as_root(list(command))
            else:
                result = await self.desktop.exec(list(command), shell=False)
        except Exception as e:  # transport dropped without an exit status: AgentEnv retries idempotent commands on -1
            logger.warning("Drums exec on %s failed: %s", self.sandbox_id, e)
            result = CommandResult((-1, "", str(e)))
        return _Process(result)

    async def _exec_as_root(self, command: list[str]) -> CommandResult:
        """``docker exec``'s equivalent on a bring-your-own image template: the template's root channel (a Drums guest
        shim running as root in the image's WorkingDir, which answers only its bearer token)."""
        import httpx

        url, token = self._root_exec
        async with httpx.AsyncClient(timeout=180) as client:
            r = await client.post(f"{url}/execute", json={"command": command, "shell": False},
                                  headers={"Authorization": f"Bearer {token}"})
        body = r.json()
        if r.status_code != 200 or body.get("status") != "success":
            return CommandResult((-1, "", str(body.get("message") or body)[:2000]))
        return CommandResult((int(body.get("returncode", -1)), body.get("output") or "", body.get("error") or ""))

    async def _write(self, path: str, data: bytes) -> None:
        if self._root_exec is None:
            await self.desktop.write_file(path, data)
            return
        import base64
        import shlex
        tmp = shlex.quote(f"{path}.part")
        parent = path.rsplit("/", 1)[0] if "/" in path.strip("/") else ""
        steps = [f"mkdir -p {shlex.quote(parent)}" if parent else "true", f": > {tmp}"]
        steps += [f"printf %s {base64.b64encode(data[i:i + _CHUNK]).decode()} | base64 -d >> {tmp}"
                  for i in range(0, len(data), _CHUNK)]
        steps.append(f"mv -f {tmp} {shlex.quote(path)}")
        for step in steps:
            r = await self._exec_as_root(["sh", "-c", step])
            if r.returncode != 0:
                raise RuntimeError(f"write {path}: {r.stderr.strip()[:300]}")

    async def write_file_from_text(self, content: str, destination_path: str) -> None:
        await self._write(destination_path, content.encode())

    async def write_file_from_url(self, url: str, destination_path: str) -> None:
        import httpx

        # The desktop has no network, so this process fetches the bytes and pushes them in.
        async with httpx.AsyncClient(follow_redirects=True, timeout=120) as client:
            r = await client.get(url)
            r.raise_for_status()
        await self._write(destination_path, r.content)

    async def write_file_from_object(self, object_url: str, destination_path: str) -> None:
        body = await asyncio.to_thread(get_config().get_object_store_at(object_url).open, object_url)
        with contextlib.closing(body):
            data = await asyncio.to_thread(body.read)
        await self._write(destination_path, data)

    # Drums extras, beyond AgentEnv's contract -------------------------------------------------------------------------
    async def screenshot(self) -> bytes:
        return await self.desktop.screenshot()

    async def act(self, code_or_action) -> dict:
        return await self.desktop.act(code_or_action)


class DrumsSandboxProvider(SandboxProvider):
    """Desktops on Drums hosts, through the Drums API."""

    # Its desktops forward their ports over plain TCP on the host, which carries WebSockets.
    WEBSOCKETS: ClassVar[bool] = True
    CONTAINER_ACCEPTS: ClassVar = _ByTemplate()
    SANDBOX_ACCEPTS: ClassVar = CONTAINER_ACCEPTS

    def __init__(self, *, url: Optional[str] = None, token: Optional[str] = None,
                 templates: Optional[dict[str, str]] = None, port_url: Optional[str] = None,
                 guest_port: Optional[int] = None, idle_timeout_s: Optional[float] = None, max_concurrency: int = 64,
                 max_cpu: float = 4.0, max_memory_mb: int = 4096, template_env: Optional[dict[str, dict]] = None,
                 root_exec_port: Optional[int] = None, root_exec_token: Optional[str] = None,
                 on_this_machine: bool = True, capture_env_dir: Optional[str] = None,
                 port_map: Optional[dict] = None, control_digest_path: Optional[str] = None,
                 auto_config: bool = True, container_reach: Optional[str] = None,
                 busy_wait_s: float = BUSY_WAIT_S, api: Optional[AsyncDrums] = None):
        self._url, self._token = url, token
        self._busy_wait_s = float(busy_wait_s)
        self._fallback_noted: set[str] = set()
        reach.set_mode(container_reach)
        self._local = {k: v for k, v in dict(port_url=port_url, templates=templates, template_env=template_env,
                                              guest_port=guest_port, root_exec_port=root_exec_port,
                                              root_exec_token=root_exec_token, port_map=port_map,
                                              control_digest_path=control_digest_path).items() if v is not None}
        self._auto_config = auto_config
        self._configured = False
        self._config_lock = asyncio.Lock()
        self._templates = dict(templates or {})
        self._port_url = port_url
        self._guest_port = 5000 if guest_port is None else guest_port
        self._idle_timeout_s = idle_timeout_s
        self._max_concurrency = max_concurrency
        self._max_cpu, self._max_memory_mb = max_cpu, max_memory_mb
        self._template_env = {k: dict(v) for k, v in (template_env or {}).items()}
        self._root_exec_port, self._root_exec_token = root_exec_port, root_exec_token
        if on_this_machine:
            # AgentEnv boots a computer on a provider only if the provider can pull its image, and an image in a
            # registry on this machine's loopback (agent-env's default store) counts as pullable only for a provider
            # "on this machine". Drums never pulls: a desktop is restored from a template made from the image. So the
            # flag is set on this provider object (never on the class, which AgentEnv also uses to find its local
            # provider) to pass that check; its sandboxes keep ON_THIS_MACHINE False. `on_this_machine = false` turns
            # it off.
            self.ON_THIS_MACHINE = True
        self._capture_env_dir = capture_env_dir
        # AgentEnv's port -> the desktop port forwarded for it (a template's control proxy in front of the image's own)
        self._port_map = {int(k): int(v) for k, v in (port_map or {}).items()}
        self._control_digest_path = control_digest_path
        self._check_settings()
        self._api = api

    def _check_settings(self) -> None:
        if (self._root_exec_port is None) != (self._root_exec_token is None):
            raise ValueError("root_exec_port and root_exec_token go together")
        p = self._control_digest_path
        if p is not None:
            if self._root_exec_port is None:
                raise ValueError("control_digest_path is written through the root exec channel: set root_exec_port")
            if not re.fullmatch(r"/[A-Za-z0-9_./-]+", p) or ".." in p:
                raise ValueError(f"control_digest_path {p!r} must be a plain absolute path")

    def _apply_remote(self, remote: dict) -> None:
        """Take the settings the endpoint's edge serves, for every key the local config doesn't set."""
        for key in _REMOTE_KEYS:
            if key not in remote or remote[key] is None:
                continue
            if key == "templates":
                self._templates = {**remote["templates"], **self._local.get("templates", {})}
            elif key == "template_env":
                self._template_env = {**{k: dict(v) for k, v in remote["template_env"].items()},
                                      **{k: dict(v) for k, v in self._local.get("template_env", {}).items()}}
            elif key in self._local:
                continue
            elif key == "port_url":
                self._port_url = str(remote["port_url"])
            elif key == "guest_port":
                self._guest_port = int(remote["guest_port"])
            elif key == "root_exec_port":
                self._root_exec_port = int(remote["root_exec_port"])
            elif key == "root_exec_token":
                self._root_exec_token = str(remote["root_exec_token"])
            elif key == "port_map":
                self._port_map = {int(k): int(v) for k, v in remote["port_map"].items()}
            elif key == "control_digest_path":
                self._control_digest_path = str(remote["control_digest_path"])
        self._check_settings()

    async def ready(self) -> "DrumsSandboxProvider":
        """Load the endpoint's settings once (``GET /edge/v1/config``), unless ``auto_config = false``."""
        if self._configured:
            return self
        async with self._config_lock:
            if self._configured:
                return self
            if self._auto_config:
                remote = await self._client().edge_config()
                if remote:
                    self._apply_remote(remote)
            if self._port_url is None:
                self._port_url = DEFAULT_PORT_URL
            if reach.is_loopback(urlsplit(self._port_url.format(host_port=1, port=1, id="x")).hostname):
                # what Docker is here (a `docker info` once per process), off the event loop: get_external_url, which
                # AgentEnv calls on it, then only reads the answer
                await asyncio.to_thread(reach.plan)
            self._configured = True
        return self

    @classmethod
    def from_config(cls, **config: Any) -> Self:
        """AgentEnv builds the provider with what ``[sandbox.providers.drums.config]`` holds, or with nothing when the
        project has no such section: the endpoint and key then come from DRUMS_URL/DRUMS_TOKEN or the saved login."""
        global _warned_version
        section = "[sandbox.providers.drums.config]"
        unknown = set(config) - _CONFIG_KEYS
        if unknown:
            raise ConfigError(f"{section} has unknown key(s): {sorted(unknown)}")
        for key in ("url", "token"):
            if key in config and not isinstance(config[key], str):
                raise ConfigError(f"{section} '{key}' must be a string (the token as an env: or secret: reference)")
        status, line = compat.agentenv_status(compat.agentenv_version())
        if status == "too_old":
            raise ConfigError(line)
        if status == "untested" and not _warned_version:
            _warned_version = True
            logger.warning("Drums: %s", line)
        try:
            found = credentials.resolve(config.get("url"), config.get("token"), given_as=section)
        except credentials.NoCredentials as e:
            raise ConfigError(str(e)) from None
        config = {**config, "url": found.url, "token": found.token}
        templates = config.get("templates", {})
        if not isinstance(templates, dict) or not all(
                isinstance(k, str) and (isinstance(v, str) and v or isinstance(v, list) and v
                                        and all(isinstance(x, str) and x for x in v)) for k, v in templates.items()):
            raise ConfigError(f"{section} 'templates' must map image names to a Drums template id or a list of them")
        tenv = config.get("template_env", {})
        if not isinstance(tenv, dict) or not all(isinstance(v, dict) for v in tenv.values()):
            raise ConfigError(f"{section} 'template_env' must map template ids to the environment each one bakes in")
        if ("root_exec_port" in config) != ("root_exec_token" in config):
            raise ConfigError(f"{section} 'root_exec_port' and 'root_exec_token' (a secret: reference) go together")
        port_url = config.get("port_url", "{host_port}")
        if "auto_config" in config and not isinstance(config["auto_config"], bool):
            raise ConfigError(f"{section} 'auto_config' is true or false")
        if "{host_port}" not in port_url and not ("{id}" in port_url and "{port}" in port_url):
            raise ConfigError(f"{section} 'port_url' must use {{host_port}}, or {{id}} and {{port}}")
        if "container_reach" in config and config["container_reach"] not in reach.MODES:
            raise ConfigError(f"{section} 'container_reach' is one of {', '.join(reach.MODES)}")
        if "busy_wait_s" in config and (isinstance(config["busy_wait_s"], bool)
                                        or not isinstance(config["busy_wait_s"], (int, float))
                                        or config["busy_wait_s"] < 0):
            raise ConfigError(f"{section} 'busy_wait_s' is a number of seconds")
        return cls(**config)

    # How a workload elsewhere reaches a desktop's port URL -------------------------------------------------------------
    @classmethod
    def shares_network_with(cls, sandbox_type: Optional[str]) -> bool:
        """Whether a workload on ``sandbox_type`` reaches a desktop's port URLs as they are. A process outside any
        sandbox (``None``) runs on this machine, as the provider does, so it does. So does a sandbox on a remote
        provider: a public port URL works there as it is, and a loopback one can't be made to. A container on this
        machine (AgentEnv's ``local`` agent) does not reach loopback: ``get_external_url`` fixes the URL for it."""
        if sandbox_type is None or sandbox_type == REGISTRY_NAME:
            return True
        try:
            from agent_env.providers.sandbox_providers.sandbox_provider import on_this_machine_provider
            return on_this_machine_provider(sandbox_type) is None
        except Exception:
            return False

    @classmethod
    def get_external_url(cls, url: str) -> str:
        """A desktop's port URL as a container on this machine reaches it: unchanged unless it is on loopback; then on
        ``host.docker.internal``, relayed from the Docker bridge on Linux (``reach.container_url``)."""
        return reach.container_url(url)

    def _client(self) -> AsyncDrums:
        if self._api is None:
            self._api = AsyncDrums(self._url, self._token, max_concurrency=self._max_concurrency,
                                   busy_wait_s=self._busy_wait_s)
        return self._api

    @classmethod
    def supports_network_policy(cls, policy: NetworkPolicy) -> bool:
        # A desktop has no egress at all: it honours "nothing", and can't honour any egress it was asked to allow.
        return policy.closed

    def _candidates(self, image_name: str) -> list[str]:
        base = image_name.split("@", 1)[0]
        keys = (image_name, base, base.rsplit(":", 1)[0], base.rsplit("/", 1)[-1].split(":", 1)[0])
        key = next((k for k in keys if k in self._templates), None)
        if key is None:
            raise NoTemplate(f"This Drums host has no template for the image {image_name} (it has templates for: "
                             f"{', '.join(sorted(self._templates)) or 'none'})")
        if key not in (image_name, base) and key not in self._fallback_noted:
            self._fallback_noted.add(key)
            logger.info("Drums: this host runs its own build of %s (%s is not on it as is); the desktop is chosen by "
                        "the environment it bakes in", key, image_name)
        v = self._templates[key]
        return [v] if isinstance(v, str) else list(v)

    def served_environments(self) -> list[str]:
        """The computers (ENVIRONMENT_NAME) this endpoint's templates bake in: what the host serves."""
        return sorted({str(e["ENVIRONMENT_NAME"]) for e in self._template_env.values() if e.get("ENVIRONMENT_NAME")})

    def template_for(self, image_name: str, env: Optional[dict[str, str]] = None) -> str:
        """The Drums template an AgentEnv image boots as. An image with no template is refused, never approximated.
        A template that declares its baked environment (`template_env`) is chosen only for a deploy whose environment
        has exactly those values (``baked``); among several, the one that matches. A deploy of a computer no template
        on the endpoint bakes in at all is refused first, naming what the host serves (``NotServed``)."""
        want = baked(env or {})
        name, served = want.get("ENVIRONMENT_NAME"), self.served_environments()
        if name and served and name not in served:
            raise NotServed(f"This Drums host doesn't serve the computer this task needs ({name}); it serves "
                            f"{', '.join(served)}. Run this task on local Docker instead: the same agent-env command "
                            f"with --env-sandbox local")
        cands = self._candidates(image_name)
        if env is None or not any(c in self._template_env for c in cands):
            return cands[0]
        for c in cands:
            if c in self._template_env and same_baked(baked(self._template_env[c]), want):
                return c
        same_computer = [baked(self._template_env[c]) for c in cands if c in self._template_env
                         and self._template_env[c].get("ENVIRONMENT_NAME") == name]
        differ = sorted({k for t in same_computer for k in set(t) | set(want)
                         if k not in t or k not in want or not same_baked({k: t[k]}, {k: want[k]})})
        shown = (", ".join(f"{k}={want[k]}" if k in want else f"{k} unset" for k in differ)
                 or ", ".join(f"{k}={v}" for k, v in sorted(want.items())))
        raise NoTemplate(f"This Drums host serves {name or image_name}, but none of its templates was made with this "
                         f"deploy's settings ({shown})")

    async def _admit_control_token(self, sandbox: "DrumsSandbox", env: Optional[dict[str, str]]) -> None:
        """A template made with a control proxy takes this deploy's control token: its digest goes to the proxy's file
        in the desktop (root only). Without one the desktop's framework routes refuse every call (fail closed)."""
        if self._control_digest_path is None:
            return
        env = env or {}
        digest = (env.get("AGENTENV_CONTROL_TOKEN_SHA256") or "").strip().lower()
        if not digest and env.get("AGENTENV_CONTROL_TOKEN"):
            digest = hashlib.sha256(env["AGENTENV_CONTROL_TOKEN"].encode()).hexdigest()
        if not digest:
            logger.warning("Drums desktop %s: this deploy has no control token; its framework routes refuse every call",
                           sandbox.sandbox_id)
            return
        if not re.fullmatch(r"[0-9a-f]{64}", digest):
            raise ValueError("AGENTENV_CONTROL_TOKEN_SHA256 is not a sha256 hex digest")
        p = self._control_digest_path
        r = await sandbox._exec_as_root(["sh", "-c", f"umask 077 && printf %s {digest} > {p}.part && mv -f {p}.part {p}"])
        if r.returncode != 0:
            raise RuntimeError(f"Drums desktop {sandbox.sandbox_id}: admitting the control token failed: {r.stderr[:300]}")

    def _capture_env(self, image_name: str, env: Optional[dict[str, str]], where: Optional[str] = None) -> Optional[str]:
        """With `capture_env_dir` (or ``where``), record the part of each deploy's environment a template bakes in
        (``baked``: never the per-deploy control token), one file per distinct value, as the input to making that
        template. Returns the file's path."""
        where = where or self._capture_env_dir
        if not where:
            return None
        want = baked(env or {})
        blob = json.dumps({"image": image_name, "env": want}, sort_keys=True, indent=1)
        name = hashlib.sha256(blob.encode()).hexdigest()[:16]
        os.makedirs(where, exist_ok=True)
        path = os.path.join(where, f"env-{name}.json")
        with open(path, "w") as f:
            f.write(blob)
        logger.info("Drums recorded deploy environment %s of %s as %s", sorted(want), image_name, path)
        return path

    def _template_or_capture(self, image_name: str, env: Optional[dict[str, str]]) -> str:
        """The template for this deploy, or a refusal that records the deploy's environment and says what to run."""
        try:
            return self.template_for(image_name, env)
        except NotServed:
            raise
        except NoTemplate as e:
            if not baked(env or {}):
                # not a computer (a grader or a tool container: no desktop settings): nothing to record. With a
                # fallback chain (`--env-sandbox drums,local`) AgentEnv runs it on the next provider.
                raise NoTemplate(f"{e}. Drums runs computer images only; run this one on another provider "
                                 f"(--env-sandbox drums,local tries Drums, then local Docker)") from None
            where = self._capture_env_dir or DEFAULT_CAPTURE_DIR
            path = self._capture_env(image_name, env, where)
            raise NoTemplate(
                f"{e}. Recorded this deploy's environment in {path}. Run every task you need once (each stops here "
                f"and records its environment), then make the templates with: drums-agentenv push-image"
                f"{'' if where == DEFAULT_CAPTURE_DIR else ' --env-dir ' + where}   (bringing your own image needs a "
                f"Drums licence; ask your Drums contact)") from None

    def _sandbox(self, record: dict) -> DrumsSandbox:
        urls = tunnel_urls_for(record, self._port_url, self._guest_port)
        reach.remember(record["id"], urls.values())
        root = None
        if self._root_exec_port is not None and self._root_exec_port in urls:
            root = (urls.pop(self._root_exec_port), self._root_exec_token)   # never handed to AgentEnv as a tunnel
        for theirs, ours in self._port_map.items():
            if ours in urls:
                urls[theirs] = urls.pop(ours)
        return DrumsSandbox(Desktop(self._client(), record), urls, root)

    def _check_resources(self, cpu: float, memory: int, env: dict[str, str], attribution: Optional[Attribution]):
        if cpu > self._max_cpu or memory > self._max_memory_mb:
            logger.warning("Drums desktops on this host are limited to %s vCPU and %s MiB; the request for %s vCPU "
                           "and %s MiB is ignored", self._max_cpu, self._max_memory_mb, cpu, memory)
        if env:
            per_deploy = sorted(k for k in env if k in _PER_DEPLOY)
            other = sorted(k for k in env if k not in _PER_DEPLOY and not k.startswith(_BAKED_PREFIXES))
            logger.info("Drums restores a running desktop: the template's environment applies (matched on %s); "
                        "per-deploy %s and other %s are not applied", sorted(baked(env)), per_deploy, other)
        tags = apply_default_attribution(dict(attribution or {}))
        if tags:
            logger.info("Drums keeps no per-desktop tags; attribution %s is ignored", sorted(tags))

    async def create_container(self, *, image_name: str, port: int, env: dict[str, str], cpu: float = 1.0,
                               memory: int = 4096, disk_size_gb: float = 10, timeout: int = 3600 * 2,
                               attribution: Optional[Attribution] = None,
                               network_policy: Optional[NetworkPolicy] = None, private_network: bool = False,
                               shm_mb: Optional[int] = None, **_: Any) -> DrumsSandbox:
        refuse_unenforceable_policy(self, network_policy)
        if private_network:
            raise ValueError("Drums desktops have no network between them; private_network is unsupported")
        await self.ready()
        template = self._template_or_capture(image_name, env)    # a computer this host doesn't serve stops here
        if baked(env or {}):
            self._capture_env(image_name, env)
        self._check_resources(cpu, memory, env, attribution)
        record = await self._client().create(template, idle_timeout_s=self._idle_timeout_s, ttl_s=float(timeout))
        sandbox = self._sandbox(record)
        if record.get("state") != "ready":
            await sandbox.terminate()
            raise RuntimeError(f"Drums desktop {record.get('id')} from {template} came up {record.get('state')}: "
                               f"{record.get('last_error') or record.get('reason')}")
        if port not in sandbox.tunnel_urls:
            await sandbox.terminate()
            raise ValueError(f"Drums template {template} forwards ports {sorted(sandbox.tunnel_urls)}, not {port}: "
                             f"the template was made for another port layout (port_map on this endpoint: "
                             f"{self._port_map or 'none'})")
        try:
            await self._admit_control_token(sandbox, env)
        except Exception:
            await sandbox.terminate()
            raise
        logger.info("Drums desktop %s ready from %s in %.2fs", sandbox.sandbox_id, template,
                    (record.get("timings") or {}).get("total", -1))
        return sandbox

    async def create_sandbox(self, *, image_name: str, port: int, env: dict[str, str], cpu: float = 1.0,
                             memory: int = 4096, disk_size_gb: float = 10, timeout: int = 3600 * 2,
                             attribution: Optional[Attribution] = None,
                             network_policy: Optional[NetworkPolicy] = None) -> DrumsSandbox:
        return await self.create_container(image_name=image_name, port=port, env=env, cpu=cpu, memory=memory,
                                           disk_size_gb=disk_size_gb, timeout=timeout, attribution=attribution,
                                           network_policy=network_policy)

    async def reset_container(self, sandbox: Sandbox, *, image_name: str, port: int, env: dict[str, str],
                              shm_mb: Optional[int] = None) -> None:
        """A Drums reset: the desktop's tree is killed and restored from its template; its id and URLs stay."""
        if not isinstance(sandbox, DrumsSandbox):
            raise TypeError(f"not a Drums sandbox: {sandbox!r}")
        await self.ready()
        template = self.template_for(image_name, env)
        if sandbox.desktop.template and sandbox.desktop.template != template:
            raise ValueError(f"desktop {sandbox.sandbox_id} was made from {sandbox.desktop.template}, not {template}")
        await sandbox.desktop.reset()
        if sandbox.desktop.record.get("state") != "ready":
            raise RuntimeError(f"Drums desktop {sandbox.sandbox_id} came back {sandbox.desktop.record.get('state')}")
        await self._admit_control_token(sandbox, env)      # a reset restored the template's state, without it

    async def get_sandbox(self, sandbox_id: str) -> DrumsSandbox:
        await self.ready()
        try:
            record = await self._client().get(sandbox_id)
        except DesktopNotFound as e:
            raise SandboxNotFoundError(f"Drums desktop {sandbox_id!r} was not found") from e
        if record.get("state") in _GONE_STATES:
            raise SandboxNotFoundError(f"Drums desktop {sandbox_id!r} is {record.get('state')}")
        return self._sandbox(record)

    async def terminate_sandbox(self, sandbox_id: str) -> None:
        reach.forget(sandbox_id)
        await self._client().delete(sandbox_id)

    # Drums extras ------------------------------------------------------------------------------------------------------
    async def fork_sandbox(self, sandbox: DrumsSandbox, n: int) -> list[DrumsSandbox]:
        """``n`` copies of ``sandbox``'s live state, each a sandbox of its own (the parent keeps running)."""
        await self.ready()
        result = await self._client().fork(sandbox.sandbox_id, n, idle_timeout_s=self._idle_timeout_s)
        return [self._sandbox(child) for child in result.get("children", []) if "error" not in child]

    async def create_many(self, image_name: str, n: int, *, port: Optional[int] = None) -> list:
        """``n`` sandboxes of ``image_name`` at once: each a DrumsSandbox, or the exception creating it raised."""
        port = self._guest_port if port is None else port
        return list(await asyncio.gather(
            *(self.create_container(image_name=image_name, port=port, env={}) for _ in range(n)),
            return_exceptions=True))

    async def close(self) -> None:
        if self._api is not None:
            await self._api.aclose()
            self._api = None
