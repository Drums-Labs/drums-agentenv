"""A computer env deployed through AgentEnv's own env API on a chosen sandbox provider (what ``agent-env env deploy
--sandbox X`` does, without the task or eval orchestrator), driven through its driver's MCP endpoint as an agent drives
it, its app data read through its data plane, and closed. ``bench load`` and ``bench variants`` use it.

The sandbox is any AgentEnv sandbox name: ``drums``, ``local`` (AgentEnv's local Docker), or one your
``.agentenv/config.toml`` declares. Nothing here prints a control token."""

from __future__ import annotations

import asyncio
import base64
import json
import os
import re
import time
from contextlib import ExitStack
from pathlib import Path
from typing import Any, Optional

import httpx

from drums_agentenv.bench import DESKTOP_ENV
from drums_agentenv.bench.stats import quantile  # noqa: F401  (load and variants import it from here)

DATA_OBJECTS = "urn:agentenv:data-objects/v1"
ROW = re.compile(r'\s*- \[(\d+)\] (.+?) "([^"]*)"')
LABEL = re.compile(r'\s*- \[(\d+)\] [^"]*?(?:= "[^"]*" )?\(([^)]*)\)')
WAIT_S = 30.0


class BundleError(SystemExit):
    """The bundle can't be used as given; the message says what to do."""


def bundle_path(path: str) -> str:
    """The bundle folder, absolute, after checking it is the Cua Driver Bench bundle."""
    root = os.path.abspath(os.path.expanduser(path or "."))
    missing = [p for p in ("bundle.toml", "tasks", "evals", os.path.join("envs", DESKTOP_ENV))
               if not os.path.exists(os.path.join(root, p))]
    if missing:
        raise BundleError(f"{root} is not the Cua Driver Bench bundle (no {', '.join(missing)}). Run this from the "
                          f"bundle's folder, or pass --bundle PATH.")
    return root


def id_root(root: str) -> str:
    """The ``@local/...`` prefix AgentEnv gives the bundle at ``root``, as ``agent-env run`` derives it."""
    from agent_env.bundle.parse import parse_bundle
    try:
        return parse_bundle(Path(root)).id_root
    except Exception as e:  # noqa: BLE001 - AgentEnv's message says what it can't read
        raise BundleError(f"AgentEnv can't read the bundle at {root}: {e}") from None


def desktop_env_id(root: str) -> str:
    return f"{id_root(root)}/{DESKTOP_ENV}"


def routing(env_id: str) -> ExitStack:
    """The CLI's store routing for a local bundle's ids, and its run scope for a deployment it makes."""
    from agent_env.store.routing import namespace_routing, run_scope
    stack = ExitStack()
    stack.enter_context(namespace_routing())
    stack.enter_context(run_scope(env_id))
    return stack


def task_env_params(task_file: str) -> dict:
    """The env_params of a task's deploy_env step, as its JSON in the bundle gives them."""
    with open(task_file) as f:
        steps = json.load(f)
    return next(s for s in steps if s["type"] == "deploy_env")["env_params"]


async def check_env(env_id: str) -> None:
    """Fail before any desktop starts when AgentEnv's store doesn't have the bundle's desktop yet."""
    from agent_env.env.env import Env
    try:
        await asyncio.to_thread(Env.get, env_id)
    except Exception as e:  # noqa: BLE001 - AgentEnv's not-found error differs by version
        raise BundleError(
            f"AgentEnv's store has no {env_id} yet ({type(e).__name__}: {str(e)[:200]}). Run one of the bundle's "
            f"tasks on local Docker once, from the bundle's folder: agent-env run . --task benchlab-solve-mb-10"
        ) from None


class Desktop:
    """One computer env deployment: deploy, MCP, data plane, close. Times are time.time() stamps."""

    def __init__(self, stack: str, env_params: dict, env_id: str, ttl_seconds: int = 3600):
        self.stack, self.env_params, self.env_id, self.ttl = stack, env_params, env_id, ttl_seconds
        self.env = None
        self.deployed = None
        self.t: dict[str, float] = {}
        self.http: Optional[httpx.AsyncClient] = None
        self.session: Optional[str] = None
        self.ids = 0
        self.url = self.mcp_url = None
        self.headers: dict[str, str] = {}
        self.sandbox_urls: dict[int, str] = {}

    # lifecycle -----------------------------------------------------------------------------------------------------
    async def deploy(self) -> "Desktop":
        from agent_env.env.env import Env
        from agent_env.env.gateway import GatewayMode
        self.t["create_req"] = time.time()
        self.env = await asyncio.to_thread(Env.get, self.env_id)
        params = await self.env.run_env_params(self.env_params, [])
        self.deployed = await self.env.deploy(ttl_seconds=self.ttl, gateway_mode=GatewayMode.PERFORMANCE,
                                              sandbox_type=self.stack, env_params=params)
        self.t["ready"] = time.time()
        # the sandbox's forwarded ports ({guest port: URL}), kept: close() drops the sandbox
        self.sandbox_urls = dict(getattr(self.sandbox, "tunnel_urls", None) or {})
        self.attach(self.deployed.environment_url, self.deployed.mcp_url, self.deployed.control_headers)
        return self

    def attach(self, url: str, mcp_url: str, headers: dict[str, str]) -> None:
        self.url, self.mcp_url, self.headers = url, mcp_url, dict(headers)
        self.http = httpx.AsyncClient(timeout=httpx.Timeout(120.0, connect=30.0))
        self.session, self.ids = None, 0

    async def close(self) -> None:
        self.t["delete_req"] = time.time()
        try:
            if self.http is not None:
                await self.http.aclose()
        finally:
            if self.env is not None:
                await self.env.close()
            self.t["deleted"] = time.time()

    async def close_any(self) -> None:
        """close(), once; a desktop that never deployed has nothing to close."""
        if "deleted" not in self.t and "create_req" in self.t:
            await self.close()

    @property
    def sandbox(self):
        return getattr(self.env, "_sandbox", None)

    # MCP -----------------------------------------------------------------------------------------------------------
    async def rpc(self, method: str, params: Optional[dict]) -> Any:
        notify = params is None
        self.ids += 1
        body = {"jsonrpc": "2.0", "method": method, **({} if notify else {"id": self.ids, "params": params})}
        headers = {"Content-Type": "application/json", "Accept": "application/json, text/event-stream",
                   **self.headers, **({"mcp-session-id": self.session} if self.session else {})}
        r = await self.http.post(self.mcp_url, content=json.dumps(body), headers=headers)
        r.raise_for_status()
        self.session = self.session or r.headers.get("mcp-session-id")
        if notify:
            return None
        text = r.text
        if "data:" in text:
            text = [line[5:].strip() for line in text.splitlines() if line.startswith("data:")][-1]
        reply = json.loads(text)
        if "error" in reply:
            raise RuntimeError(f"{method}: {reply['error']}")
        return reply["result"]

    async def mcp_init(self) -> None:
        await self.rpc("initialize", {"protocolVersion": "2025-03-26", "capabilities": {},
                                      "clientInfo": {"name": "drums-agentenv-bench", "version": "1"}})
        await self.rpc("notifications/initialized", None)

    async def call(self, name: str, **args) -> dict:
        result = await self.rpc("tools/call", {"name": name, "arguments": args})
        if result.get("isError"):
            raise RuntimeError(f"{name}({json.dumps(args)[:200]}): {result['content'][0].get('text', '')[:300]}")
        return result

    async def wait(self, get, what: str, timeout: float = WAIT_S):
        deadline = time.monotonic() + timeout
        while True:
            value = await get()
            if value is not None:
                return value
            if time.monotonic() > deadline:
                raise TimeoutError(f"timed out waiting for {what}")
            await asyncio.sleep(0.3)

    async def window(self, match, what: str) -> dict:
        async def get():
            windows = (await self.call("list_windows"))["structuredContent"]["windows"]
            return next((w for w in windows if match(w)), None)
        return await self.wait(get, what)

    async def elements(self, window: dict) -> dict:
        state = (await self.call("get_window_state", pid=window["pid"], window_id=window["window_id"],
                                 include_screenshot=False))["structuredContent"]
        found = {}
        for line in state["tree_markdown"].splitlines():
            if m := ROW.match(line):
                found.setdefault(m.group(3), (m.group(2), f"{state['snapshot_id']}:{m.group(1)}"))
            if m := LABEL.match(line):
                found.setdefault(m.group(2), ("", f"{state['snapshot_id']}:{m.group(1)}"))
        return found

    async def act(self, tool: str, window: dict, name: str, **args) -> dict:
        async def get():
            return (await self.elements(window)).get(name)
        _, token = await self.wait(get, f"element {name!r}")
        return await self.call(tool, pid=window["pid"], window_id=window["window_id"], element_token=token, **args)

    # data plane ----------------------------------------------------------------------------------------------------
    async def app_files(self, app: str) -> dict[str, bytes]:
        """An app's exported files by their path in the home, from its data plane (``data/get``)."""
        r = await self.http.post(f"{self.url}/svc/{app}/agentenv", content=json.dumps(
            {"jsonrpc": "2.0", "id": 1, "method": "data/get", "params": {}}),
            headers={"Content-Type": "application/json", **self.headers})
        r.raise_for_status()
        parts = r.json()["result"]["parts"]
        return {p["metadata"][DATA_OBJECTS]["path"]: base64.b64decode(p["file"]["bytes"]) for p in parts}
