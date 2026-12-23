"""``drums-agentenv``: log in to a Drums endpoint, check it, list its templates, and bring your own computer image.

  drums-agentenv login --url URL         # check the key you were given and save it with the endpoint, for this user
  drums-agentenv doctor                  # this machine, the key, the host, one desktop: create, ports, reset, delete
  drums-agentenv quickstart              # everything doctor checks, which of your tasks are ready, one task end to end
  drums-agentenv compare --ready 10      # the same tasks on local Docker and on Drums, side by side
  drums-agentenv templates               # what this endpoint can start, and which image maps to which template
  drums-agentenv push-image IMAGE        # your computer image -> ready templates (BYO; needs a Drums licence)
  drums-agentenv bench all|eval|load|variants  # measurements on your machine, on AgentEnv sandboxes

The endpoint and key come from --url/--token, else the ``drums`` provider section of ``.agentenv/config.toml`` (its
``env:NAME`` or ``secret:NAME`` token is read from the environment variable NAME), else DRUMS_URL/DRUMS_TOKEN, else the
saved login: the order the provider uses, so doctor checks what ``agent-env`` will use.
"""

from __future__ import annotations

import argparse
import asyncio
import collections
import getpass
import importlib.metadata
import json
import math
import os
import platform
import re
import shutil
import subprocess
import sys
import tempfile
import textwrap
import time
import uuid
from typing import Callable, Optional
from urllib.parse import urlsplit

import httpx

from drums_agentenv import __version__, compat, credentials, reach
from drums_agentenv.bench import cli as bench_cli
from drums_agentenv.client import AsyncDrums, DesktopNotFound, DrumsAPIError, DrumsUnreachable

DEFAULT_ENV_DIR = os.path.join(os.path.expanduser("~"), ".drums", "envs")


# configuration ------------------------------------------------------------------------------------------------------
def _from_agentenv_config(path: str) -> dict:
    try:
        import tomllib
        with open(path, "rb") as f:
            doc = tomllib.load(f)
    except (OSError, ValueError, ImportError):     # ImportError: tomllib is Python 3.11+
        return {}
    return (((doc.get("sandbox") or {}).get("providers") or {}).get("drums") or {}).get("config") or {}


def resolve(args) -> tuple[str, str, str]:
    """(url, token, where the key came from), in the provider's order: --url/--token, the project's drums section,
    DRUMS_URL/DRUMS_TOKEN, the saved login. Exits saying what to run when either is missing."""
    cfg = _from_agentenv_config(args.config)
    url, url_from = args.url, "--url"
    if not url and isinstance(cfg.get("url"), str) and cfg["url"].strip():
        url, url_from = cfg["url"], args.config
    token, token_from = args.token, "--token"
    if not token and isinstance(cfg.get("token"), str) and cfg["token"].strip():
        ref = cfg["token"]
        if ref.startswith(("secret:", "env:")):
            name = ref.split(":", 1)[1].split("?", 1)[0]
            token, token_from = os.environ.get(name), f"{ref} in {args.config}"
            if not token:
                sys.exit(f'{args.config} sets token = "{ref}", but {name} is not set in this shell: set it, or delete '
                         f"that line to use the key `drums-agentenv login` saved")
        else:
            token, token_from = ref, f"{args.config} (inline: move it to an environment variable)"
    try:
        found = credentials.resolve(url, token, given_as=url_from, token_given_as=token_from)
    except credentials.NoCredentials as e:
        sys.exit(str(e))
    return found.url, found.token, found.token_from


class Report:
    def __init__(self):
        self.failed = 0

    def ok(self, what: str, detail: str = "") -> None:
        print(f"  ok    {what}{'  ' + detail if detail else ''}", flush=True)

    def warn(self, what: str, detail: str = "") -> None:
        print(f"  warn  {what}{'  ' + detail if detail else ''}", flush=True)

    def fail(self, what: str, fix: str) -> None:
        self.failed += 1
        print(f"  FAIL  {what}\n        fix: {fix}", flush=True)


def _ports(record: dict, port_url: str, guest_port: int, port_map: dict[int, int], root_port: Optional[int]):
    inner_to_host = {}
    if record.get("port"):
        inner_to_host[guest_port] = int(record["port"])
    for host, inner in record.get("extra_ports") or []:
        inner_to_host[int(inner)] = int(host)
    urls = {inner: port_url.format(host_port=host, port=inner, id=record["id"]) for inner, host in inner_to_host.items()}
    root = urls.pop(root_port, None) if root_port else None
    for theirs, ours in port_map.items():
        if ours in urls:
            urls[theirs] = urls.pop(ours)
    return urls, root


# this machine ------------------------------------------------------------------------------------------------------
MIN_PYTHON = (3, 11, 4)
PROBE_IMAGE = "curlimages/curl:8.11.1"


def _interpreter_of(script: str) -> Optional[str]:
    """The Python a console script (``agent-env``) runs, from its first line; None when it isn't a plain shebang."""
    try:
        with open(script, "rb") as f:
            first = f.readline(512).decode(errors="replace").strip()
            second = f.readline(1024).decode(errors="replace").strip()
    except OSError:
        return None
    if not first.startswith("#!"):
        return None
    # pip and uv write a /bin/sh trampoline when the interpreter's path has a space; its second line is
    # '''exec' '/path/to/python' "$0" "$@"
    m = re.match(r"""^'''exec' (['"])(.+?)\1 """, second)
    if m:
        return m.group(2)
    parts = first[2:].split()
    if not parts:
        return None
    if os.path.basename(parts[0]) == "env" and len(parts) > 1:
        return shutil.which(parts[1])
    return parts[0] if os.path.exists(parts[0]) else None


def check_machine(r: "Report", python: Optional[tuple] = None) -> bool:
    """Python, agentenv-framework, the provider's registration, and that `agent-env` runs a Python that has this
    package. False when AgentEnv can't run tasks on Drums from here."""
    v = tuple(python or sys.version_info[:3])
    version = ".".join(map(str, v))
    usable = True
    if v < MIN_PYTHON:
        r.fail(f"Python {version} ({sys.executable})",
               "AgentEnv and drums-agentenv need Python 3.11.4 or later. Make a virtual environment with a newer "
               "Python (python3.12 -m venv ~/aenv && . ~/aenv/bin/activate) and install there: "
               "pip install 'drums-agentenv[agentenv]'")
        usable = False
    else:
        r.ok(f"Python {version}", sys.executable)
    try:
        import agent_env  # noqa: F401
        fw = importlib.metadata.version("agentenv-framework")
    except Exception:
        r.fail("AgentEnv (agentenv-framework)", f"not installed for {sys.executable}. Install drums-agentenv into "
                                                f"the environment that runs agent-env (pip install drums-agentenv "
                                                f"there), or install AgentEnv here: pip install "
                                                f"agentenv-framework=={compat.RECOMMENDED_AGENTENV}")
        return False
    status, line = compat.agentenv_status(fw)
    if status == "too_old":
        r.fail(f"AgentEnv {fw}", line)
        return False
    names = {ep.name for ep in importlib.metadata.entry_points(group="agent_env.sandbox_providers")}
    if "drums" not in names:
        r.fail(f"AgentEnv {fw}", "the drums provider is not registered in this environment: "
                                 "pip install --force-reinstall drums-agentenv")
        return False
    try:
        import drums_agentenv.provider  # noqa: F401
    except Exception as e:
        r.fail(f"AgentEnv {fw}", f"the drums provider doesn't load with it ({type(e).__name__}: {e}). "
                                 f"Send this line to your Drums contact")
        return False
    r.ok(f"AgentEnv {fw}", "drums provider registered" + ("; a tested version" if status == "tested" else ""))
    if status == "untested":
        r.warn(f"AgentEnv {fw} is untested", line)
    exe = shutil.which("agent-env")
    if exe is None:
        r.warn("agent-env command", f"not on PATH; activate the environment it is in, or run it as "
                                    f"{sys.executable} -m agent_env.cli")
        return usable
    interp = _interpreter_of(exe)
    if interp and os.path.abspath(interp) != os.path.abspath(sys.executable):
        p = subprocess.run([interp, "-c", "import drums_agentenv.provider"], capture_output=True, text=True)
        if p.returncode != 0:
            r.fail("agent-env command", f"{exe} runs {interp}, which doesn't have drums-agentenv. Install it there: "
                                        f"{interp} -m pip install drums-agentenv")
            return False
    r.ok("agent-env command", exe)
    return usable


def check_docker(r: "Report") -> Optional[bool]:
    """Docker answers here. AgentEnv runs the agent and graders in local Docker containers; only the desktop moves to
    Drums. None when there is no docker command at all."""
    if not shutil.which("docker"):
        r.warn("Docker", "not installed here. AgentEnv runs your agent and graders in local Docker containers (only "
                         "the desktop moves to Drums), so your tasks need it unless your AgentEnv config runs them "
                         "elsewhere")
        return None
    try:
        p = subprocess.run(["docker", "info", "--format", "{{.ServerVersion}}"], capture_output=True, text=True,
                           timeout=30, check=False)
        rc, out, err = p.returncode, (p.stdout or "").strip(), (p.stderr or "").strip()
    except (OSError, subprocess.TimeoutExpired) as e:
        rc, out, err = 1, "", str(e)
    if rc == 0:
        r.ok(f"Docker {out}".strip(), "running")
        return True
    tail = err.splitlines()[-1][:300] if err else f"exit {rc}"
    if "permission denied" in err.lower():
        r.fail("Docker", f"this user may not use Docker ({tail}). Add it to the docker group (sudo usermod -aG "
                         f"docker $USER), log out and in again, then run this again")
    else:
        r.fail("Docker", f"Docker is installed but not running ({tail}). Start it (sudo systemctl start docker), "
                         f"then run this again. AgentEnv runs your agent and graders in local Docker containers; "
                         f"only the desktop moves to Drums")
    return False


def _read(path: str) -> str:
    with open(path) as f:
        return f.read()


def _project_config(project: str) -> str:
    return os.path.join(project, ".agentenv", "config.toml")


def check_project_config(r: "Report", project: str, url: str, write: bool) -> bool:
    """`agent-env task run --env-sandbox drums` finds the provider: installing the package registers it, and it reads
    the endpoint and key from the project's drums section, DRUMS_URL/DRUMS_TOKEN or the saved login. No config edit
    is needed; ``--write-config`` adds the endpoint to the project anyway, for those who keep it there."""
    path = _project_config(project)
    cfg = _from_agentenv_config(path)
    if cfg.get("url"):
        r.ok("project config", f"{path} sets the drums endpoint")
        return True
    if write:
        if os.path.exists(path) and "[sandbox.providers.drums" in _read(path):
            r.fail("project config", f"{path} has a drums section without url; add url = \"{url}\" to it")
            return False
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "a") as f:
            f.write(f'\n[sandbox.providers.drums.config]\nurl = "{url}"   # the key: drums-agentenv login, or '
                    f'DRUMS_TOKEN\n')
        r.ok("project config", f"added the drums endpoint to {path}")
        return True
    r.ok("project config", "nothing to add: agent-env finds the drums provider and your login without it")
    return True


async def _probe_from_container(r: "Report", url: str, image: str) -> None:
    """GET the driver's card from a throwaway container on this machine's Docker, as AgentEnv's agent container
    reaches it: the port URL as the provider rewrites it for a container (and, on Docker Engine, relays it)."""
    what = "agent container reaches the desktop"
    if not shutil.which("docker"):
        r.warn(what, "no docker here, so not checked (an agent on this machine uses the port URL as it is)")
        return
    if reach.docker_kind() is None:
        r.warn(what, "not checked: Docker isn't answering here (see the Docker line above)")
        return
    plan, gateway = reach.plan()
    try:
        target = reach.container_url(url)
    except RuntimeError as e:
        r.fail(what, str(e))
        return
    via = {"relay": f"relayed from the Docker bridge ({gateway})", "rewrite": "as host.docker.internal",
           "off": "as is"}[plan] if target != url else "as is"
    cmd = ["docker", "run", "--rm"]
    if platform.system() == "Linux":
        cmd += ["--add-host", f"{reach.HOST_ALIAS}:host-gateway"]
    cmd += ["--entrypoint", "sh", image, "-c",
            # one try, with the 20 s the check from here gets: a slow link isn't taken for a blocked one
            'if command -v curl >/dev/null 2>&1; then curl -fsS -m 20 -o /dev/null "$0"; '
            'else wget -q -T 20 -O /dev/null "$0"; fi',
            f"{target.rstrip('/')}/.well-known/agent-env.json"]
    t0 = time.monotonic()
    p = await asyncio.to_thread(subprocess.run, cmd, capture_output=True, text=True, timeout=300)
    if p.returncode == 0:
        r.ok(what, f"{via}, {time.monotonic() - t0:.1f} s including the container start")
        return
    err = (p.stderr or p.stdout).strip().splitlines()
    tail = err[-1][:200] if err else f"exit {p.returncode}"
    if any(s in (p.stderr or "") for s in ("Unable to find image", "pull access denied", "manifest unknown",
                                            "error pulling", "failed to resolve reference")):
        r.warn(what, f"couldn't get the check's image {image} ({tail}); pass --probe-image with any image here "
                     f"that has curl or wget")
        return
    host = urlsplit(target).hostname
    port = urlsplit(target).port
    if plan == "relay" and target != url:
        fix = (f"the relay listens on {gateway}:{port}, but the container got no answer, so a host firewall probably "
               f"drops traffic from containers to this machine. Allow it (sudo iptables -I INPUT -i docker0 -p tcp "
               f"--dport 25000:32499 -j ACCEPT, or with ufw: sudo ufw allow in on docker0), then run this again")
    elif target != url:
        fix = (f"Docker here didn't take {reach.HOST_ALIAS}:{port} to this machine's loopback. If your Docker runs in "
               f"a VM where that name means the VM, set container_reach = \"relay\" in [sandbox.providers.drums.config]"
               f" (Linux), or run the agent on this machine")
    else:
        fix = (f"A container on this machine can't reach {host}:{port or 443}, so AgentEnv's agent container won't "
               f"reach the desktop either. Allow containers' outbound HTTPS to {host} (a proxy or firewall is in the "
               f"way; if this machine uses an HTTP proxy, give Docker containers the same proxy settings), then run "
               f"this again")
    r.fail(what, f"{tail}. {fix}")


# doctor -------------------------------------------------------------------------------------------------------------
async def _key_check(api: AsyncDrums, r: "Report") -> Optional[dict]:
    """The endpoint answers and takes the key: its edge settings ({} with no edge), or None."""
    t0 = time.monotonic()
    try:
        h = await api.health()
        edge = await api.edge_config()
    except DrumsUnreachable as e:
        r.fail("reach the Drums host", str(e))
        return None
    except DrumsAPIError as e:
        r.fail("key accepted" if e.status in (401, 403) else "health", e.hint or str(e))
        return None
    r.ok("endpoint answers, key accepted", f"{(time.monotonic() - t0) * 1000:.0f} ms, drumsd {h.get('version')}")
    return edge or {}


async def _endpoint_checks(api: AsyncDrums, r: "Report", after_key: Optional[Callable[[], None]] = None
                           ) -> Optional[tuple[dict, list[str], dict]]:
    """Key, endpoint, settings, templates. (edge settings, usable template ids, merged image map), or None when the
    endpoint can't be used. ``after_key`` runs once the key is accepted (login saves it then)."""
    edge = await _key_check(api, r)
    if edge is None:
        return None
    if after_key is not None:
        after_key()
    if edge:
        r.ok("endpoint settings", f"{len(edge.get('templates') or {})} image(s) mapped, port URLs "
                                  f"{'set' if edge.get('port_url') else 'NOT set'}")
    else:
        edge = {}
        r.warn("endpoint settings", "no Drums edge here (a drumsd you run): templates and port_url come from your "
                                    "local config")
    all_cps = [c for c in await api.templates() if isinstance(c, dict)]
    checkpoints = [c.get("id") for c in all_cps if not c.get("stale")]
    stale = [c.get("id") for c in all_cps if c.get("stale")]
    mapped = edge.get("templates") or {}
    mapped_ids = {t for v in mapped.values() for t in ([v] if isinstance(v, str) else v)}
    other_image = sorted(mapped_ids & set(stale))
    if other_image:
        # a host runs one computer image at a time; templates of the others stay on it, unusable until it switches
        r.warn("templates of another image", ", ".join(other_image) + ": on this host but made from a computer image "
               "it isn't running now; their tasks wait until it switches (ask your Drums contact)")
    if set(stale) - mapped_ids:
        r.warn("templates out of date on this host (not usable)", ", ".join(sorted(set(stale) - mapped_ids)))
    missing = sorted(mapped_ids - set(checkpoints) - set(stale))
    if missing:
        r.fail("templates", f"the host is missing {len(missing)} template(s) the endpoint lists "
                            f"({', '.join(missing[:5])}{' ...' if len(missing) > 5 else ''}); tasks that need them "
                            f"fail. Ask your Drums contact")
    elif checkpoints:
        r.ok("templates", f"{len(checkpoints)}: " + ", ".join(checkpoints[:8]) + (" ..." if len(checkpoints) > 8 else ""))
    tenv = edge.get("template_env") or {}
    served = sorted({str(e["ENVIRONMENT_NAME"]) for t, e in tenv.items()
                     if t in checkpoints and isinstance(e, dict) and e.get("ENVIRONMENT_NAME")})
    if served:
        r.ok("computers this host serves", ", ".join(served))
    return edge, checkpoints, mapped


async def _desktop_checks(api: AsyncDrums, r: "Report", edge: dict, checkpoints: list[str], mapped: dict,
                          args) -> None:
    """One desktop: create, driver port from here and from a container, root channel, reset, delete."""
    template = args.template or next((t for v in mapped.values() for t in ([v] if isinstance(v, str) else v)
                                      if t in checkpoints), checkpoints[0])
    t0 = time.monotonic()
    try:
        rec = await api.create(template, ttl_s=300)
    except DrumsAPIError as e:
        r.fail(f"create a desktop from {template}", e.hint or str(e))
        return
    did = rec.get("id")
    try:
        if rec.get("state") != "ready":
            r.fail(f"create a desktop from {template}", f"it came up {rec.get('state')}: {rec.get('last_error')}; "
                                                        f"send this to your Drums contact")
            return
        r.ok(f"create a desktop from {template}", f"{time.monotonic() - t0:.2f} s, id {did}")
        port_url = edge.get("port_url") or args.port_url
        port_map = {int(k): int(v) for k, v in (edge.get("port_map") or {}).items()}
        urls, root = _ports(rec, port_url, int(edge.get("guest_port") or 5000), port_map,
                            edge.get("root_exec_port"))
        reach.remember(did, [*urls.values(), *([root] if root else [])])
        async with httpx.AsyncClient(timeout=20) as http:
            if 18765 in urls:
                t0 = time.monotonic()
                try:
                    c = await http.get(f"{urls[18765]}/.well-known/agent-env.json")
                    if c.status_code == 200 and isinstance(c.json(), dict):
                        r.ok("AgentEnv driver reachable through its port URL", f"{(time.monotonic() - t0) * 1000:.0f} ms")
                    else:
                        r.fail("AgentEnv driver reachable", f"HTTP {c.status_code} from the driver's card; send "
                                                            f"this to your Drums contact")
                except httpx.HTTPError as e:
                    r.fail("AgentEnv driver reachable", f"{type(e).__name__}: {e}: this machine must reach the "
                                                        f"endpoint's port URLs (HTTPS, same host as the API)")
                if not getattr(args, "no_container", False):
                    await _probe_from_container(r, urls[18765], getattr(args, "probe_image", PROBE_IMAGE))
            elif port_map or edge:
                r.warn("AgentEnv driver port", "the template forwards no driver port (not an AgentEnv computer)")
            if root and edge.get("root_exec_token"):
                try:
                    x = await http.post(f"{root}/execute", json={"command": ["id", "-u"], "shell": False},
                                        headers={"Authorization": f"Bearer {edge['root_exec_token']}"})
                    out = (x.json().get("output") or "").strip() if x.status_code == 200 else ""
                    if out == "0":
                        r.ok("root command channel")
                    else:
                        r.fail("root command channel", f"HTTP {x.status_code}: send this to your Drums contact")
                except httpx.HTTPError as e:
                    r.fail("root command channel", f"{type(e).__name__}: {e}")
        t0 = time.monotonic()
        rr = await api.reset(did)
        if rr.get("state") == "ready" and rr.get("id") == did:
            r.ok("reset in place", f"{time.monotonic() - t0:.2f} s, same id")
        else:
            r.fail("reset in place", f"came back {rr.get('state')}; send this to your Drums contact")
    finally:
        reach.forget(did)
        t0 = time.monotonic()
        await api.delete(did)
        try:
            g = await api.get(did)
            gone = g.get("state") in ("destroying", "destroyed")
        except DesktopNotFound:
            gone = True
        (r.ok if gone else r.warn)("delete", f"{time.monotonic() - t0:.2f} s")


def _no_templates_yet(r: "Report") -> None:
    r.warn("templates", "none yet, which is expected before your first push-image (README, \"Bring your own "
                        "image\"). Run drums-agentenv doctor after it to check a desktop end to end")


def _key_source(r: "Report", where: str) -> None:
    r.ok("endpoint and key", f"from {where}")
    if where.startswith("the saved login") and credentials.readable_by_others():
        r.warn("saved login", f"{credentials.path()} is readable by other users: chmod 600 {credentials.path()}")


async def doctor(args) -> int:
    r = Report()
    print(f"drums-agentenv {__version__} doctor")
    print("this machine")
    check_machine(r)
    check_docker(r)
    url, token, where = resolve(args)
    print(f"the Drums host {url}")
    _key_source(r, where)
    api = AsyncDrums(url, token, retries=2, timeout=120, busy_wait_s=args.busy_wait_s)
    try:
        got = await _endpoint_checks(api, r)
        if got is None:
            return 1
        edge, checkpoints, mapped = got
        if not checkpoints:
            _no_templates_yet(r)
            print("endpoint and key are good; desktop checks wait for a template" if not r.failed
                  else f"{r.failed} check(s) failed")
            return 1 if r.failed else 0
        if not args.no_desktop:
            await _desktop_checks(api, r, edge, checkpoints, mapped, args)
    finally:
        await api.aclose()
    print("all checks passed" if not r.failed else f"{r.failed} check(s) failed")
    return 1 if r.failed else 0


# login --------------------------------------------------------------------------------------------------------------
KEY_PROMPT = "Drums key (drums_sk_..., not shown as you paste it): "
KEY_TRIES = 3
NO_KEY_YET = "No key yet? Make one on the API keys page at console.drums.run (it starts with drums_sk_)."


def _not_a_key(value: str) -> str:
    """Why `value` can't be a Drums key, or "" when it may be one. Only a value that may be a key goes to the host."""
    if not value:
        return "No key entered."
    if any(c.isspace() for c in value):
        return "That isn't a Drums key: it has spaces in it."
    return ""


def _at_a_terminal() -> bool:
    return sys.stdin is not None and sys.stdin.isatty()


def _read_key() -> str:
    """The key: typed or pasted at a hidden prompt on a terminal, asked up to 3 times in all while nothing, or
    something that can't be a key, was pasted; otherwise DRUMS_TOKEN, else the first line of stdin
    (`drums-agentenv login < keyfile`)."""
    if _at_a_terminal():
        key = getpass.getpass(KEY_PROMPT).strip()
        for _ in range(KEY_TRIES - 1):
            why = _not_a_key(key)
            if not why:
                break
            print(f"{why} Paste your key and press Enter.", file=sys.stderr, flush=True)
            key = getpass.getpass(KEY_PROMPT).strip()
        return key
    if os.environ.get("DRUMS_TOKEN", "").strip():
        return os.environ["DRUMS_TOKEN"].strip()
    return (sys.stdin.readline() if sys.stdin is not None else "").strip()


async def login(args) -> int:
    """Ask for the key, check it, save it with the endpoint for this user, then make doctor's checks: this machine,
    the host and its templates, one desktop. Exit 0 only when the key is saved and every check passed."""
    print(f"drums-agentenv {__version__} login", flush=True)
    r = Report()
    if args.no_checks:
        status, line = compat.agentenv_status(compat.agentenv_version())
        print(f"  {'ok  ' if status == 'tested' else 'warn'}  {line}", flush=True)
    else:
        print("this machine", flush=True)
        check_machine(r)
        check_docker(r)
    try:
        saved = credentials.load()
    except credentials.NoCredentials:
        saved = None
    url = args.url or os.environ.get("DRUMS_URL") or (saved or {}).get("url")
    if not url and sys.stdin is not None and sys.stdin.isatty():
        url = input("Drums endpoint (the URL you were given): ").strip()
    if not url:
        print("No endpoint: run drums-agentenv login --url URL, with the endpoint URL you were given", file=sys.stderr)
        return 1
    url = credentials.normalize_url(url)
    token = _read_key()
    why = _not_a_key(token)
    if why and token:
        print(f"{why} Nothing was sent to the host. Run drums-agentenv login again with the whole key.",
              file=sys.stderr)
        return 1
    if why:
        how = ("run drums-agentenv login again and paste your key at the prompt" if _at_a_terminal() else
               "set DRUMS_TOKEN, or pipe it in: drums-agentenv login --url URL < keyfile")
        print(f"No key given: {how}. {NO_KEY_YET}", file=sys.stderr)
        return 1
    print(f"the Drums host {url}", flush=True)
    saved_to: list[str] = []

    def save() -> None:
        saved_to.append(credentials.save(url, token))
        r.ok("saved for this user", f"{saved_to[0]} (only you can read it)")
        if os.environ.get("DRUMS_TOKEN", "").strip() and os.environ["DRUMS_TOKEN"].strip() != token:
            r.warn("DRUMS_TOKEN", "is set in this shell and wins over the saved key: unset DRUMS_TOKEN")
        if os.environ.get("DRUMS_URL", "").strip() and credentials.normalize_url(os.environ["DRUMS_URL"]) != url:
            r.warn("DRUMS_URL", "is set in this shell to another endpoint and wins over the saved one: unset DRUMS_URL")

    api = AsyncDrums(url, token, retries=1, timeout=120, busy_wait_s=args.busy_wait_s)
    try:
        if args.no_checks:
            if await _key_check(api, r) is not None:
                save()
        else:
            got = await _endpoint_checks(api, r, after_key=save)
            if got is not None:
                edge, checkpoints, mapped = got
                if checkpoints:
                    await _desktop_checks(api, r, edge, checkpoints, mapped, args)
                else:
                    _no_templates_yet(r)
    finally:
        await api.aclose()
    if not saved_to:
        print("nothing was saved")
        return 1
    if args.no_checks:
        print("next: drums-agentenv doctor")
        return 0
    if r.failed:
        print(f"{r.failed} check(s) failed. Your key is saved: do what each FAIL says, then run drums-agentenv doctor")
        return 1
    print("all checks passed")
    print("next: from your project folder, agent-env task run --id TASK --env-sandbox drums")
    return 0


async def logout(args) -> int:
    path = credentials.path()
    print(f"forgot the saved login ({path})" if credentials.forget() else f"no saved login ({path})")
    return 0


# quickstart ---------------------------------------------------------------------------------------------------------
def _norm_apps(value) -> dict:
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except ValueError:
            return {"<unreadable>": value}
    return {k: v for k, v in (value or {}).items() if v}


def project_tasks(project: str) -> tuple[list[dict], Optional[str]]:
    """The project's tasks: ``{"id", "name", "envs": [(env name, app settings)], "scripted"}``, from its bundle
    folder as AgentEnv reads it. (tasks, problem)."""
    try:
        from pathlib import Path

        from agent_env.bundle.parse import BundleError, BundleKind, parse_bundle
    except Exception as e:
        return [], f"AgentEnv can't be imported here ({e})"
    try:
        bundle = parse_bundle(Path(project))
    except BundleError as e:
        return [], f"{os.path.abspath(project)} isn't an AgentEnv bundle folder ({e.summary}): run this in your " \
                   f"project folder (the one with tasks/), or pass --project DIR"
    tasks = []
    for e in bundle.entries:
        if e.kind is not BundleKind.TASK or not isinstance(e.config, list):
            continue
        steps = [s for s in e.config if isinstance(s, dict)]
        envs = [(str(s.get("env_id") or "").rsplit("/", 1)[-1], _norm_apps((s.get("env_params") or {}).get("app_settings")))
                for s in steps if s.get("type") == "deploy_env"]
        tasks.append({"id": e.id, "name": e.name, "envs": envs,
                      "scripted": not any(s.get("type") in ("prompt_agent", "deploy_agent") for s in steps),
                      "graded": any("verifier" in str(s.get("type") or "") for s in steps)})
    return tasks, None


def served_computers(template_env: dict, available: list[str]) -> set[str]:
    """The computers (ENVIRONMENT_NAME) the usable templates bake in."""
    return {str(e["ENVIRONMENT_NAME"]) for t, e in template_env.items()
            if t in available and isinstance(e, dict) and e.get("ENVIRONMENT_NAME")}


def match_tasks(tasks: list[dict], template_env: dict, available: list[str]) -> tuple[list, list, list]:
    """(ready, not ready with why, no desktop). A task is ready when, for each env it deploys, a template on the host
    bakes in that env's name and app settings."""
    ready, missing, none = [], [], []
    have = {t: env for t, env in template_env.items() if t in available}
    for t in tasks:
        if not t["envs"]:
            none.append(t)
            continue
        why = []
        for name, apps in t["envs"]:
            if not any(env.get("ENVIRONMENT_NAME") == name and _norm_apps(env.get("AGENTENV_APP_SETTINGS")) == apps
                       for env in have.values()):
                why.append(f"no template bakes in {name}" + (f" with {json.dumps(apps, sort_keys=True)}" if apps else ""))
        (missing if why else ready).append({**t, "why": "; ".join(why)})
    return ready, missing, none


def agent_env_cmd() -> list[str]:
    """How to run agent-env with this package importable: this Python's AgentEnv, else the one on PATH."""
    try:
        import agent_env.cli  # noqa: F401
        return [sys.executable, "-m", "agent_env.cli"]
    except Exception:
        exe = shutil.which("agent-env")
        return [exe] if exe else [sys.executable, "-m", "agent_env.cli"]


# The result line AgentEnv 0.9.1714 and later print when a run ends ("passed (grade: 1)", "scored below 1 (grade: 0)",
# "ungraded: infra_environment (...) at step 'env': ...", rules-0 words for older stored results).
# Before 0.9.1714 there is none: a run ends with "Run COMPLETED", "Run FAILED: ERROR" or "Run CANCELED", after a
# "score (verifier_id=ID): S" line for each grader and a "Failed step [i/n]: TYPE (id=ID)" line for a step that failed
# (agent_env/cli/submitted_runs.py in 0.9.1497 and 0.9.1683). 0.9.1714 prints the same "Run ..." line for a run that
# kept no result. With --k, every line starts with "[run N] ". tests/fixtures/agentenv has each version's real output.
_TAG = r"^(?P<tag>\[run \d+\] )?"
_RESULT = re.compile(_TAG + r"(?P<word>passed|below threshold|scored below 1|graded|unscored|ungraded|failed|"
                            r"cancelled)\b(?P<rest>.*)$")
_RUN_END = re.compile(_TAG + r"Run (?P<status>COMPLETED|FAILED|CANCELED|CANCELLED)\b:?\s*(?P<error>.*)$")
_SCORE = re.compile(_TAG + r"score \(verifier_id=(?P<vid>[^)]*)\): (?P<score>\S+)$")
_FAILED_STEP = re.compile(_TAG + r"Failed step \[\d+/\d+\]: \S+ \(id=(?P<step>[^)]*)\)$")
_WORST_FIRST = ("infra", "failed", "cancelled", "unknown", "unscored", "passed")


def outcome_of(output: str) -> tuple[str, str]:
    """(passed | failed | infra | cancelled | unscored | unknown, the run's line) from `agent-env task run` output (unscored:
    the run went to the end and no step grades the task): the result line
    AgentEnv 0.9.1714 and later print, else how the run ended and its graders' scores, as earlier versions print them.
    A task with several graders and no headline ends "graded, no single headline (...)", which is no verdict: its
    graders' own score lines decide. With several runs (--k), the worst of them. unknown when the output has neither:
    agent-env stopped before a run ended, or printed it in words this version doesn't know."""
    results: dict[str, tuple[str, str]] = {}
    scores: dict[str, dict[str, str]] = {}
    for raw in output.splitlines():
        s = raw.strip()
        if m := _RESULT.match(s):
            results[m["tag"] or ""] = (m["word"], s)
        elif m := _SCORE.match(s):
            scores.setdefault(m["tag"] or "", {})[m["vid"]] = m["score"]
    if not results:
        return _run_end_outcome(output)
    return min((_result_line_outcome(word, text, scores.get(tag)) for tag, (word, text) in results.items()),
               key=lambda kt: _WORST_FIRST.index(kt[0]))


def _result_line_outcome(word: str, text: str, scores: Optional[dict] = None) -> tuple[str, str]:
    if compat.grader_crashed(text):
        return "infra", text
    if word == "graded":
        return compat.scores_verdict(scores), text
    if word == "passed":
        return "passed", text
    if word == "cancelled":
        return "cancelled", text
    if word == "unscored":
        return "unscored", text
    if word in ("ungraded", "failed") and ("infra_" in text or ("failed at step" in text and "'task'" not in text)):
        return "infra", text
    return "failed", text


def _run_end_outcome(output: str) -> tuple[str, str]:
    """outcome_of for output without a result line: each run's end, its graders' scores and its failed step, read as
    0.9.1714's result line reads them (passed when every grader scored at least 1)."""
    runs: dict[str, dict] = {}
    for raw in output.splitlines():
        s = raw.strip()
        if m := _SCORE.match(s):
            runs.setdefault(m["tag"] or "", {}).setdefault("scores", {})[m["vid"]] = m["score"]
        elif m := _FAILED_STEP.match(s):
            runs.setdefault(m["tag"] or "", {}).setdefault("failed_step", m["step"])
        elif m := _RUN_END.match(s):
            runs.setdefault(m["tag"] or "", {})["end"] = (m["status"], m["error"].strip())
    ended = [r for r in runs.values() if "end" in r]
    if not ended:
        return "unknown", ""
    return min((_one_run_end(r) for r in ended), key=lambda kt: _WORST_FIRST.index(kt[0]))


def _one_run_end(run: dict) -> tuple[str, str]:
    status, error = run["end"]
    if status in ("CANCELED", "CANCELLED"):
        return "cancelled", "cancelled"
    if status == "FAILED":
        step = run.get("failed_step")
        text = (f"failed at step {step!r}" if step else "failed") + (f": {error}" if error else "")
        return ("failed" if step == "task" else "infra"), text
    scores = {}
    for vid, raw in (run.get("scores") or {}).items():
        try:
            scores[vid] = float(raw)
        except ValueError:
            continue
    if not scores:
        return "unscored", "unscored (the run completed and no grader gave a score)"
    marks = ", ".join(f"{vid}: {v:g}" for vid, v in scores.items())
    if all(v >= 1 for v in scores.values()):
        return "passed", f"passed ({marks})"
    return "failed", f"scored below 1 ({marks})"


async def quickstart(args) -> int:
    print(f"drums-agentenv {__version__} quickstart")
    r = Report()
    print("this machine")
    machine_ok = check_machine(r)
    check_docker(r)
    url, token, where = resolve(args)
    print(f"the Drums host {url}")
    _key_source(r, where)
    api = AsyncDrums(url, token, retries=2, timeout=120, busy_wait_s=args.busy_wait_s)
    try:
        got = await _endpoint_checks(api, r)
        if got is None:
            return 1
        edge, checkpoints, mapped = got
        if not checkpoints:
            r.fail("templates", "the endpoint has no templates yet. If your Drums contact is loading your image, "
                                "wait for them; to bring it yourself, see the README, \"Bring your own image\"")
            return 1
        await _desktop_checks(api, r, edge, checkpoints, mapped, args)
    finally:
        await api.aclose()

    print(f"your tasks ({os.path.abspath(args.project)})")
    if machine_ok:
        check_project_config(r, args.project, url, args.write_config)
    tasks, problem = project_tasks(args.project) if machine_ok else ([], "AgentEnv isn't usable here (above)")
    local = _from_agentenv_config(_project_config(args.project))
    template_env = {**(edge.get("template_env") or {}), **(local.get("template_env") or {})}
    ready: list = []
    if problem:
        r.warn("tasks", problem)
    elif not template_env:
        r.warn("tasks", f"{len(tasks)} task(s), but the endpoint doesn't say which environment each template bakes "
                        f"in, so which are ready isn't known here; the run below checks one")
    else:
        ready, missing, none = match_tasks(tasks, template_env, checkpoints)
        served = served_computers(template_env, checkpoints)
        elsewhere = [t for t in missing if any(name not in served for name, _ in t["envs"])]
        unset = [t for t in missing if t not in elsewhere]
        print(f"  ready on this host: {len(ready)} of {len(tasks)} task(s)")
        for t in ready[:args.show_ready]:
            print(f"    {t['id']}")
        if len(ready) > args.show_ready:
            print(f"    ... and {len(ready) - args.show_ready} more (--show-ready N lists more)")
        if elsewhere:
            need = collections.Counter(name for t in elsewhere for name in {n for n, _ in t["envs"] if n not in served})
            print(textwrap.fill(f"  not on this host: {len(elsewhere)} task(s) need a computer it doesn't serve: "
                                + ", ".join(f"{n} ({c})" for n, c in sorted(need.items())), 110,
                                subsequent_indent="    "))
            print("    run those on local Docker: agent-env task run --id TASK-ID --env-sandbox local")
        if unset:
            print(f"  not ready: {len(unset)} task(s) use a computer this host serves, with settings no template has")
            for t in unset[:args.show_missing]:
                print(f"    {t['id']}: {t['why']}")
            if len(unset) > args.show_missing:
                print(f"    ... and {len(unset) - args.show_missing} more (--show-missing N lists more)")
            print("    to add them: ask your Drums contact, or bring them yourself (README, \"Bring your own image\")")
        if none:
            print(f"  no desktop: {len(none)} (they don't use Drums)")

    if args.no_run:
        print("all checks passed" if not r.failed else f"{r.failed} check(s) failed")
        return 1 if r.failed else 0
    if r.failed:
        print(f"{r.failed} check(s) failed: fix them first; the end-to-end run is skipped")
        return 1
    if args.task:
        candidates = [args.task]
    else:
        # a scripted task, benchlab-solve first; one that has never run on this machine isn't in the AgentEnv store
        # (agent-env task run says "not found"), so the next one is tried
        solve = [t["id"] for t in ready if t["name"].startswith("benchlab-solve")]
        candidates = solve + [t["id"] for t in sorted(ready, key=lambda t: not t.get("graded", True))
                              if t["scripted"] and t["id"] not in solve]
        if not candidates:
            print("no scripted task is ready to run end to end here: pass --task ID (a model task calls your model)")
            return 0
    print("one task end to end on Drums")
    not_stored: list[str] = []
    for task_id in candidates:
        cmd = [*agent_env_cmd(), "task", "run", "--id", task_id, "--env-sandbox", "drums"]
        print(f"  $ agent-env task run --id {task_id} --env-sandbox drums", flush=True)
        t0 = time.monotonic()
        try:
            p = await asyncio.to_thread(subprocess.run, cmd, cwd=args.project, capture_output=True, text=True,
                                        timeout=args.timeout_s)
        except subprocess.TimeoutExpired:
            r.fail(f"{task_id}", f"still running after {args.timeout_s} s; stopped. Run the command above yourself "
                                 f"to watch it")
            return 1
        secs = time.monotonic() - t0
        out = p.stdout + p.stderr
        kind, line = outcome_of(out)
        missing = "not found" in out.lower() and "task" in out.lower()
        if missing and kind == "unknown" and not args.task:
            not_stored.append(task_id)
            print("    not in your AgentEnv store: it hasn't run on this machine yet", flush=True)
            continue
        break
    else:
        r.warn("no task ran end to end", f"none of your {len(not_stored)} scripted ready task(s) is in your AgentEnv "
                                         f"store; a task is there once it has run on this machine. Run one once on "
                                         f"local Docker (agent-env run . --task "
                                         f"{not_stored[0].rsplit('/', 1)[-1]}), then run quickstart again")
        print("checks passed; no task ran end to end (see above)")
        return 0
    tail = "\n".join("        " + x for x in out.strip().splitlines()[-12:])
    if kind == "passed":
        r.ok(f"PASS {task_id}", f"{secs:.1f} s ({line})")
    elif kind == "unscored":
        r.warn(f"{task_id}", f"{secs:.1f} s: ran end to end on Drums; no step of this task grades it, so it has no "
                             f"pass or fail ({line})")
        print("checks passed; the task ran end to end (it has no grader)")
        return 0
    elif kind == "unknown" and p.returncode == 0 and not missing:
        # agent-env says the run stood, but in words this version doesn't know: say that, not FAIL
        r.warn(f"{task_id}", f"{secs:.1f} s. agent-env finished (exit 0), but drums-agentenv {__version__} can't read "
                             f"the result in what AgentEnv {compat.agentenv_version() or '(unknown version)'} printed. "
                             f"That doesn't mean the task failed: its result is in the lines below\n{tail}")
        print("checks passed; the run's result couldn't be read here (see above)")
        return 0
    else:
        if missing and kind == "unknown":
            fix = (f"the task isn't in your AgentEnv store yet: run it once on local Docker (agent-env run . --task "
                   f"{task_id.rsplit('/', 1)[-1]}), then run quickstart again")
        elif kind == "infra":
            fix = "the desktop, a grader or another step failed, so the run has no grade; send the lines below to your Drums contact"
        elif kind == "failed":
            fix = "the run finished but didn't pass; the same task on local Docker should be checked (compare)"
        elif kind == "cancelled":
            fix = "the run was cancelled before it ended; run quickstart again"
        else:
            fix = (f"agent-env exited {p.returncode} before the run had a result; the lines below say why")
        r.fail(f"FAIL {task_id}", f"{secs:.1f} s, {line or 'exit ' + str(p.returncode)}. {fix}\n{tail}")
    print("all checks passed" if not r.failed else f"{r.failed} check(s) failed")
    return 1 if r.failed else 0


# compare ------------------------------------------------------------------------------------------------------------
PROVIDER_NAMES = {"local": "local Docker", "drums": "Drums"}


def _pct(xs: list[float], p: float) -> Optional[float]:
    """Nearest-rank percentile; with fewer than 100 values p99 is the slowest one."""
    if not xs:
        return None
    xs = sorted(xs)
    return xs[min(len(xs) - 1, max(0, math.ceil(p * len(xs)) - 1))]


def _classify(events: list[dict], output: str, rc: Optional[int]) -> tuple[str, str]:
    """passed | failed (graded, didn't pass) | infra (no grade: a grader crashed, a step outside the agent failed, or
    the run died) | cancelled | unscored (ran to the end; no step grades the task) | unread (agent-env exited 0 but
    its result can't be read here), and the run's line."""
    kind, line = outcome_of(output)
    res = next((e for e in reversed(events) if e.get("ev") == "result"), None)
    if res is not None:
        result, cause = res.get("result"), str(res.get("cause") or "")
        if result == "passed":
            return "passed", line
        if result == "cancelled":
            return "cancelled", line
        if result == "ungraded" and cause == "none":     # AgentEnv's unscored: no step grades the task
            return "unscored", line
        if compat.grader_crashed(line) or (result == "ungraded" and (
                cause.startswith("infra") or cause in ("unclassified", "interrupted", "verifier_failed"))):
            return "infra", line
        if result in ("below_threshold", "ungraded"):
            return "failed", line
        if result == "graded" and res.get("scores"):     # several graders, no headline: their stored scores decide
            kind = compat.scores_verdict(res["scores"])
        elif result != "graded":
            kind = "unknown"
    if kind == "unknown" and rc == 0:
        # agent-env says the run stood, but its result can't be read here: neither a pass nor a failure
        return "unread", "couldn't read the result" + (f": {line}" if line else "; see the log")
    if kind == "unknown":
        return "infra", (line or f"no result (exit {rc})")
    return kind, line


async def _phase(provider: str, task_ids: list[str], args, out_dir: str) -> dict:
    d = os.path.join(out_dir, provider)
    os.makedirs(d, exist_ok=True)
    sem = asyncio.Semaphore(args.concurrency)
    trials: list[dict] = []

    async def one(i: int, tid: str) -> None:
        async with sem:
            stem = f"{i:03d}-" + re.sub(r"[^A-Za-z0-9_.-]+", "_", tid.rsplit("/", 1)[-1])[:60]
            log, tf = os.path.join(d, stem + ".log"), os.path.join(d, stem + ".timing.jsonl")
            cmd = [sys.executable, "-m", "drums_agentenv.timed", tf, "task", "run", "--id", tid,
                   "--env-sandbox", provider, "--output-dir", os.path.join(d, "context"), *args.passthrough]
            t0 = time.monotonic()
            with open(log, "wb") as f:
                proc = await asyncio.create_subprocess_exec(*cmd, cwd=args.project, stdout=f,
                                                            stderr=asyncio.subprocess.STDOUT)
                try:
                    rc = await asyncio.wait_for(proc.wait(), args.timeout_s)
                except asyncio.TimeoutError:
                    proc.terminate()
                    try:
                        await asyncio.wait_for(proc.wait(), 120)
                    except asyncio.TimeoutError:
                        proc.kill()
                    rc = None
            secs = time.monotonic() - t0
            events = []
            if os.path.exists(tf):
                with open(tf) as f:
                    events = [json.loads(x) for x in f if x.strip()]
            with open(log, errors="replace") as f:
                output = f.read()
            kind, line = _classify(events, output, rc)
            if rc is None:
                kind, line = "infra", f"stopped after {args.timeout_s} s"
            ready = [e["secs"] for e in events if e.get("ev") == "deploy_env" and e.get("ok")]
            trials.append({"task": tid, "outcome": kind, "line": line, "secs": round(secs, 2), "exit": rc,
                           "desktop_ready_s": ready, "log": log,
                           "unmeasured": sorted({e["what"] for e in events if e.get("ev") == "hook_missing"})})
            mark = {"passed": "pass", "failed": "FAIL", "infra": "INFRA", "cancelled": "cancelled",
                    "unscored": "unscored", "unread": "couldn't read the result"}[kind]
            print(f"  {PROVIDER_NAMES.get(provider, provider):<12} {mark:<6} {secs:7.1f} s  {tid}", flush=True)

    print(f"{PROVIDER_NAMES.get(provider, provider)}: {len(task_ids)} task(s), {args.concurrency} at a time", flush=True)
    t0 = time.monotonic()
    await asyncio.gather(*(one(i, t) for i, t in enumerate(task_ids)))
    return {"provider": provider, "wall_s": round(time.monotonic() - t0, 2), "trials": trials}


def summarize(phase: dict) -> dict:
    t = phase["trials"]
    ready = [x for tr in t for x in tr["desktop_ready_s"]]
    count = lambda k: sum(1 for tr in t if tr["outcome"] == k)  # noqa: E731
    return {"provider": phase["provider"], "tasks": len(t), "passed": count("passed"), "failed": count("failed"),
            "infra": count("infra") + count("cancelled"), "unscored": count("unscored"), "unread": count("unread"),
            "ready_p50": _pct(ready, 0.50), "ready_p99": _pct(ready, 0.99),
            "ready_n": len(ready), "wall_s": phase["wall_s"],
            "unmeasured": sorted({w for tr in t for w in tr["unmeasured"]})}


def table(rows: list[dict]) -> str:
    sec = lambda v: "n/a" if v is None else f"{v:.1f} s"  # noqa: E731
    lines = [("", [PROVIDER_NAMES.get(r["provider"], r["provider"]) for r in rows]),
             ("tasks", [str(r["tasks"]) for r in rows]),
             ("passed", [f"{r['passed']}/{r['tasks']}" for r in rows]),
             ("graded, not passed", [str(r["failed"]) for r in rows]),
             ("infra failures", [str(r["infra"]) for r in rows]),
             *([("no grader (unscored)", [str(r.get("unscored", 0)) for r in rows])]
               if any(r.get("unscored") for r in rows) else []),
             *([("couldn't read the result", [str(r.get("unread", 0)) for r in rows])]
               if any(r.get("unread") for r in rows) else []),
             ("desktop ready p50", [sec(r["ready_p50"]) for r in rows]),
             ("desktop ready p99", [sec(r["ready_p99"]) for r in rows]),
             ("wall-clock", [sec(r["wall_s"]) for r in rows])]
    w0 = max(len(a) for a, _ in lines)
    w = [max(len(v[i]) for _, v in lines) for i in range(len(rows))]
    return "\n".join(f"  {a:<{w0}}  " + "  ".join(f"{v:>{w[i]}}" for i, v in enumerate(vals)) for a, vals in lines)


def new_compare_dir(project: str, stamp: Optional[str] = None) -> str:
    """A folder of its own for one compare: drums-compare-TIME, or with -2, -3, ... when another compare started in
    the same second (they would otherwise write the same logs and summary.json)."""
    base = os.path.join(project, f"drums-compare-{stamp or time.strftime('%Y%m%d-%H%M%S')}")
    for n in range(1, 1000):
        path = base if n == 1 else f"{base}-{n}"
        try:
            os.makedirs(path)
            return path
        except FileExistsError:
            continue
    raise RuntimeError(f"{base}: 999 compare folders in one second")


async def _stored(task_ids: list[str], project: str) -> tuple[list[str], list[str]]:
    """Which of these task ids AgentEnv's store has (agent-env task get), in order: (stored, not stored). A task is in
    the store once it has run on this machine. A check that fails for another reason counts as stored, so the run
    itself shows what is wrong."""
    sem = asyncio.Semaphore(8)

    async def has(tid: str) -> bool:
        async with sem:
            p = await asyncio.create_subprocess_exec(*agent_env_cmd(), "task", "get", "--id", tid, cwd=project,
                                                     stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE)
            out, err = await p.communicate()
            text = (out + err).decode(errors="replace").lower()
            return not (p.returncode != 0 and "task" in text and "not found" in text)
    found = await asyncio.gather(*(has(t) for t in task_ids))
    return [t for t, ok in zip(task_ids, found) if ok], [t for t, ok in zip(task_ids, found) if not ok]


def _run_once_hint(task_id: str) -> str:
    return (f"A task is in your AgentEnv store once it has run on this machine: run it once on local Docker "
            f"(agent-env run . --task {task_id.rsplit('/', 1)[-1]}), then run compare again")


async def compare(args) -> int:
    try:
        import agent_env.cli  # noqa: F401
    except Exception:
        sys.exit(f"compare runs agent-env with this Python ({sys.executable}), which has no agentenv-framework: run "
                 f"it from the environment agent-env is in (drums-agentenv quickstart checks this)")
    providers = [p.strip() for p in args.providers.split(",") if p.strip()]
    task_ids = list(args.task_ids)
    if task_ids:
        _, unstored = await _stored(task_ids, args.project)
        if unstored:
            sys.exit(f"Not in your AgentEnv store yet: {', '.join(unstored)}. {_run_once_hint(unstored[0])}")
    if args.ready:
        url, token, _ = resolve(args)
        async with AsyncDrums(url, token, retries=2) as api:
            edge = await api.edge_config() or {}
            available = [c.get("id") for c in await api.templates() if isinstance(c, dict) and not c.get("stale")]
        tasks, problem = project_tasks(args.project)
        if problem:
            sys.exit(problem)
        local = _from_agentenv_config(_project_config(args.project))
        template_env = {**(edge.get("template_env") or {}), **(local.get("template_env") or {})}
        if not template_env:
            sys.exit("The endpoint doesn't say which environment each template bakes in, so ready tasks can't be "
                     "picked here: name the task ids instead (drums-agentenv compare ID ID ...)")
        ready, _, _ = match_tasks(tasks, template_env, available)
        if args.scripted:
            ready = [t for t in ready if t["scripted"]]
        ready = sorted(ready, key=lambda t: not t.get("graded", True))     # graded first: they pass or fail
        if not ready:
            sys.exit("No task in this project is ready on the host (drums-agentenv quickstart --no-run lists them)")
        # the first N ready tasks that are in the AgentEnv store (agent-env task run can't find the others)
        rest, picked, unstored = [t["id"] for t in ready if t["id"] not in task_ids], [], []
        while len(picked) < args.ready and rest:
            batch, rest = rest[:args.ready - len(picked)], rest[args.ready - len(picked):]
            got, missing = await _stored(batch, args.project)
            picked, unstored = picked + got, unstored + missing
        if unstored:
            if not picked and not task_ids:
                sys.exit(f"None of the {len(unstored)} ready task(s) is in your AgentEnv store yet. "
                         f"{_run_once_hint(unstored[0])}")
            print(f"skipped {len(unstored)} ready task(s) not in your AgentEnv store yet. {_run_once_hint(unstored[0])}",
                  flush=True)
        task_ids += picked
    if not task_ids:
        sys.exit("Name the tasks (drums-agentenv compare ID ID ...) or pick ready ones (--ready N)")
    if args.out:
        out_dir = args.out
        os.makedirs(out_dir, exist_ok=True)
    else:
        out_dir = new_compare_dir(args.project)
    print(f"comparing {len(task_ids)} task(s) on {', '.join(PROVIDER_NAMES.get(p, p) for p in providers)}; "
          f"one after the other; logs in {out_dir}", flush=True)
    if args.passthrough:
        print(f"each run also gets: {' '.join(args.passthrough)}")
    phases = []
    for p in providers:
        phases.append(await _phase(p, task_ids, args, out_dir))
    rows = [summarize(ph) for ph in phases]
    print()
    print(table(rows))
    print()
    for note in ("passed: AgentEnv says passed or, for a task with several graders and no headline, each scored 1.",
                 "graded, not passed: a grade below what the task needs (the agent didn't solve it).",
                 "infra failures: no grade, because a grader crashed, a step outside the agent failed, or the run "
                 "stopped.",
                 *(["no grader: the run went to the end, and no step of the task grades it (a check task): neither a "
                    "pass nor a failure."] if any(r.get("unscored") for r in rows) else []),
                 *(["couldn't read the result: agent-env exited 0, but this version of drums-agentenv can't tell from its "
                    "scores or its output whether the run passed; each run's log has it."] if any(r.get("unread") for r in rows) else []),
                 "desktop ready: AgentEnv's deploy_env step, from its start until the computer answered its "
                 "readiness check. With fewer than 100 runs, p99 is the slowest one.",
                 f"wall-clock: first start to last end, {args.concurrency} task(s) at a time."):
        print(textwrap.fill(note, 110, subsequent_indent="  "))
    for r in rows:
        if r["unmeasured"]:
            print(f"note: this AgentEnv version gave no {', '.join(r['unmeasured'])} hook on "
                  f"{PROVIDER_NAMES.get(r['provider'], r['provider'])}; those cells are read from its output or n/a")
    with open(os.path.join(out_dir, "summary.json"), "w") as f:
        json.dump({"tasks": task_ids, "concurrency": args.concurrency, "passthrough": args.passthrough,
                   "summary": rows, "phases": phases}, f, indent=1)
    print(f"per-run results: {os.path.join(out_dir, 'summary.json')}")
    return 0


# templates ----------------------------------------------------------------------------------------------------------
async def templates(args) -> int:
    url, token, _ = resolve(args)
    async with AsyncDrums(url, token, retries=2) as api:
        cps = await api.templates()
        edge = await api.edge_config() or {}
    mapped = edge.get("templates") or {}
    by_t: dict[str, list[str]] = {}
    for image, ts in mapped.items():
        for t in [ts] if isinstance(ts, str) else ts:
            by_t.setdefault(t, []).append(image)
    tenv = edge.get("template_env") or {}
    for c in cps:
        tid = c.get("id") if isinstance(c, dict) else c
        print(tid + ("   (out of date on this host: not usable)" if isinstance(c, dict) and c.get("stale") else ""))
        for image in by_t.get(tid, []):
            print(f"    image  {image}")
        if tid in tenv:
            print(f"    env    {', '.join(sorted(tenv[tid]))}")
    return 0


# push-image ---------------------------------------------------------------------------------------------------------
def _default_name(image: str) -> str:
    base = image.split("@", 1)[0].rsplit("/", 1)[-1].split(":", 1)[0]
    return (re.sub(r"[^a-z0-9-]+", "-", base.lower()).strip("-") or "image")[:32]


def _repo(image: str) -> str:
    """An image name without its digest and tag: one computer image, whatever build of it."""
    base = image.split("@", 1)[0]
    return base.rsplit(":", 1)[0] if ":" in base.rsplit("/", 1)[-1] else base


async def push_image(args) -> int:
    url, token, _ = resolve(args)
    envs = []
    if os.path.isdir(args.env_dir):
        for fn in sorted(os.listdir(args.env_dir)):
            if fn.endswith(".json"):
                with open(os.path.join(args.env_dir, fn)) as f:
                    envs.append(json.load(f))
    if not args.image:
        recorded = sorted({e.get("image") for e in envs if e.get("image")})
        if not recorded:
            sys.exit(f"No image given and none recorded in {args.env_dir}: run a task on the drums provider first "
                     f"(agent-env run . --task <task> --env-sandbox drums), or name the image")
        if len({_repo(i) for i in recorded}) > 1:
            sys.exit(f"The recorded environments are for several images ({recorded}); a Drums host serves one "
                     f"computer image at a time today: push one with drums-agentenv push-image IMAGE")
        args.image = recorded[-1].split("@", 1)[0]
        print(f"image (from the recorded environments): {args.image}")
    name = args.name or _default_name(args.image)
    if not re.fullmatch(r"[a-z0-9][a-z0-9-]{0,39}", name):
        sys.exit(f"--name {name!r}: 1-40 lowercase letters, digits and dashes")
    if not envs:
        print(f"note: {args.env_dir} has no recorded environments, so one template is made with the image's own "
              f"environment. An AgentEnv benchmark usually needs its recorded ones: run its tasks once on the drums "
              f"provider first (each stops at the desktop step and records what it needs).")
    else:
        print(f"{len(envs)} recorded environment(s) from {args.env_dir}")
    images = sorted({args.image, *args.image_name, *(e.get("image") for e in envs if e.get("image"))})

    async with AsyncDrums(url, token, retries=3) as api:
        if await api.edge_config() is None:
            sys.exit("This endpoint takes no image uploads (a drumsd you run yourself): use drums-byo import on the host")

    t_all = time.monotonic()
    with tempfile.TemporaryDirectory(prefix="drums-push-") as tmp:
        if args.archive:
            path = args.archive
            print(f"using {path}")
        else:
            if not shutil.which("docker"):
                sys.exit("docker is not on PATH: run this where the image was built, or pass --archive FILE "
                         "(a `docker save` tar)")
            if subprocess.run(["docker", "image", "inspect", args.image], capture_output=True).returncode != 0:
                print(f"{args.image} is not in Docker here; pulling it", flush=True)
                if subprocess.run(["docker", "pull", "-q", args.image]).returncode != 0:
                    sys.exit(f"docker can't find or pull {args.image}: build it here first (agent-env env build), "
                             f"or pass --archive FILE")
            zstd = shutil.which("zstd")
            path = os.path.join(tmp, f"{name}.tar" + (".zst" if zstd else ".gz"))
            t0 = time.monotonic()
            print(f"saving {args.image} ...", flush=True)
            with open(path, "wb") as out:
                save = subprocess.Popen(["docker", "save", args.image], stdout=subprocess.PIPE)
                comp = subprocess.run([zstd, "-q", "-T0", "-3"] if zstd else ["gzip", "-1"], stdin=save.stdout,
                                      stdout=out)
                save.stdout.close()
                if save.wait() != 0 or comp.returncode != 0:
                    sys.exit(f"docker save {args.image} failed: is it built on this machine? (`docker image ls`)")
            print(f"saved {os.path.getsize(path) / 1e9:.2f} GB in {time.monotonic() - t0:.0f} s", flush=True)
        upload = f"{name}-{int(time.time())}" + (".tar.zst" if path.endswith(".zst") else ".tar.gz" if path.endswith(".gz") else ".tar")
        size = os.path.getsize(path)

        def chunks():
            sent, mark, t0 = 0, 0.0, time.monotonic()
            with open(path, "rb") as f:
                while block := f.read(4 << 20):
                    sent += len(block)
                    if sent / size >= mark or sent == size:
                        print(f"  uploaded {sent / 1e9:.2f}/{size / 1e9:.2f} GB "
                              f"({sent / max(time.monotonic() - t0, 0.1) / 1e6:.0f} MB/s)", flush=True)
                        mark += 0.2
                    yield block

        t0 = time.monotonic()
        async with httpx.AsyncClient(timeout=httpx.Timeout(60, read=900, write=900),
                                     headers={"Authorization": f"Bearer {token}"}) as http:
            async def body():
                for b in chunks():
                    yield b
            r = await http.put(f"{url}/edge/v1/uploads/{upload}", content=body(),
                               headers={"Content-Length": str(size)})
            if r.status_code not in (200, 201, 204):
                sys.exit(f"upload refused: HTTP {r.status_code} {r.text[:300]}")
            print(f"uploaded in {time.monotonic() - t0:.0f} s", flush=True)
            req_id = uuid.uuid4().hex
            req = {"name": name, "archive": upload, "envs": envs, "image_names": images, "preset": args.preset,
                   "request_id": req_id}
            r = await http.put(f"{url}/edge/v1/imports/{name}.json", content=json.dumps(req).encode(),
                               headers={"Content-Type": "application/json"})
            if r.status_code not in (200, 201, 204):
                sys.exit(f"import request refused: HTTP {r.status_code} {r.text[:300]}")
            print("import started on the host; this takes a few minutes (one template per environment)", flush=True)
            last, t0 = None, time.monotonic()
            while time.monotonic() - t0 < args.timeout_s:
                await asyncio.sleep(3)
                s = await http.get(f"{url}/edge/v1/imports/{name}.json")
                if s.status_code != 200:
                    continue
                st = s.json()
                if st.get("request_id") != req_id:
                    continue
                if st.get("phase") != last:
                    last = st.get("phase")
                    print(f"  {last}  ({time.monotonic() - t0:.0f} s)", flush=True)
                if st.get("state") == "ready":
                    print(f"\nready in {time.monotonic() - t_all:.0f} s: {', '.join(st.get('templates') or [])}")
                    print(f"images mapped: {', '.join(images)}")
                    print("Run your benchmark again: the provider reads the new templates from the endpoint.")
                    return 0
                if st.get("state") == "failed":
                    print(f"\nimport failed: {st.get('error')}", file=sys.stderr)
                    return 1
            print(f"still running after {args.timeout_s} s; check again with: drums-agentenv import-status {name}",
                  file=sys.stderr)
            return 1


async def status(args) -> int:
    url, token, _ = resolve(args)
    async with httpx.AsyncClient(timeout=30, headers={"Authorization": f"Bearer {token}"}) as http:
        s = await http.get(f"{url}/edge/v1/imports/{args.name}.json")
    print(json.dumps(s.json(), indent=1) if s.status_code == 200 else f"HTTP {s.status_code}")
    return 0 if s.status_code == 200 else 1


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    passthrough: list[str] = []
    if "--" in argv:
        k = argv.index("--")
        argv, passthrough = argv[:k], argv[k + 1:]
    ap = argparse.ArgumentParser(prog="drums-agentenv", description="Drums desktops for AgentEnv.")
    ap.add_argument("--version", action="version", version=f"drums-agentenv {__version__}")
    sub = ap.add_subparsers(dest="cmd", required=True)

    def common(p):
        p.add_argument("--url", help="the Drums endpoint (else .agentenv/config.toml, DRUMS_URL, the saved login)")
        p.add_argument("--token", help="the Drums key (else DRUMS_TOKEN, the saved login); prefer drums-agentenv login")
        p.add_argument("--config", default=os.path.join(".agentenv", "config.toml"))

    def desktop(p):
        p.add_argument("--template", help="the template to test (default: the first one an image maps to)")
        p.add_argument("--port-url", default="http://127.0.0.1:{host_port}", help="for a drumsd with no edge")
        p.add_argument("--probe-image", default=PROBE_IMAGE,
                       help="the image the agent-container check runs (any image with curl or wget)")
        p.add_argument("--no-container", action="store_true", help="skip the agent-container check")
        p.add_argument("--busy-wait-s", type=float, default=20.0, help="how long a create waits while the host is full")

    li = sub.add_parser("login", help="save your Drums key with the endpoint for this user, then check everything",
                        description="Asks for the key without showing it (or reads DRUMS_TOKEN, or stdin, when not "
                                    "run in a terminal), checks it against the endpoint, then saves both to "
                                    f"{credentials.path()} (readable by you only). The provider and every command "
                                    "use it; DRUMS_URL, DRUMS_TOKEN and .agentenv/config.toml win over it. Then it "
                                    "makes doctor's checks: this machine, the host and its templates, one desktop.")
    li.add_argument("--url", help="the endpoint URL you were given (else DRUMS_URL, else the saved one)")
    li.add_argument("--no-checks", action="store_true",
                    help="only check and save the key; skip the machine, host and desktop checks")
    desktop(li)
    sub.add_parser("logout", help="forget the saved login")
    q = sub.add_parser("quickstart", help="check everything, list your ready tasks, run one end to end")
    common(q)
    desktop(q)
    q.add_argument("--project", default=".", help="your AgentEnv project folder (default: here)")
    q.add_argument("--task", help="the task to run end to end (default: a scripted one that is ready)")
    q.add_argument("--no-run", action="store_true", help="check and list, but run no task")
    q.add_argument("--write-config", action="store_true",
                   help="also write the endpoint into the project's .agentenv/config.toml (not needed)")
    q.add_argument("--show-ready", type=int, default=20, help="how many ready tasks to list")
    q.add_argument("--show-missing", type=int, default=10, help="how many not-ready tasks to list")
    q.add_argument("--timeout-s", type=int, default=900)
    d = sub.add_parser("doctor", help="check this machine, the key, the host, its templates and one desktop")
    common(d)
    desktop(d)
    d.add_argument("--no-desktop", action="store_true", help="skip the create/reset/delete check")
    c = sub.add_parser("compare", help="the same tasks on local Docker and on Drums, side by side",
                       description="Runs each task with agent-env task run, on each provider in turn, and prints "
                                   "passed, infra failures, desktop ready p50/p99 and wall-clock. Arguments after "
                                   "-- go to every agent-env task run (e.g. -- --agent-model MODEL).")
    common(c)
    c.add_argument("task_ids", nargs="*", metavar="TASK-ID")
    c.add_argument("--ready", type=int, default=0, metavar="N", help="also the first N tasks ready on the host")
    c.add_argument("--scripted", action="store_true", help="with --ready: only tasks that call no model")
    c.add_argument("--project", default=".", help="your AgentEnv project folder (default: here)")
    c.add_argument("--providers", default="local,drums", help="in this order (default: local,drums)")
    c.add_argument("--concurrency", type=int, default=4, help="tasks at a time on each provider (default 4)")
    c.add_argument("--timeout-s", type=int, default=1800, help="per task")
    c.add_argument("--out", help="where logs and summary.json go (default: ./drums-compare-TIME)")
    t = sub.add_parser("templates", help="list templates and the images they serve")
    common(t)
    p = sub.add_parser("push-image", help="bring your own computer image: upload it and make its templates")
    common(p)
    p.add_argument("image", nargs="?", help="the computer image as Docker knows it here (default: the one your "
                                            "recorded environments name)")
    p.add_argument("--name", help="a short name (default: from the image)")
    p.add_argument("--env-dir", default=DEFAULT_ENV_DIR, help="the environments the provider recorded")
    p.add_argument("--image-name", action="append", default=[], help="another name AgentEnv deploys this image as")
    p.add_argument("--archive", help="upload this `docker save` file instead of saving the image")
    p.add_argument("--preset", default="agentenv", choices=["agentenv", "none"])
    p.add_argument("--timeout-s", type=int, default=3600)
    s = sub.add_parser("import-status", help="the state of an image import")
    common(s)
    s.add_argument("name")
    bench_cli.add_parser(sub)
    a = ap.parse_args(argv)
    a.passthrough = passthrough
    if passthrough and a.cmd != "compare":
        ap.error("arguments after -- are for compare only")
    if a.cmd == "bench":
        try:
            return bench_cli.run(a)
        except KeyboardInterrupt:
            return 130
    if getattr(a, "project", None) and a.config == os.path.join(".agentenv", "config.toml"):
        a.config = _project_config(a.project)
    fn = {"login": login, "logout": logout, "quickstart": quickstart, "doctor": doctor, "compare": compare,
          "templates": templates, "push-image": push_image, "import-status": status}[a.cmd]
    try:
        return asyncio.run(fn(a))
    except DrumsUnreachable as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    except DrumsAPIError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        return 130


if __name__ == "__main__":
    sys.exit(main())
