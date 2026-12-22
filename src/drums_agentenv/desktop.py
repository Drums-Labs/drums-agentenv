"""A handle to one Drums desktop: act, observe, run commands, move files, reset, fork, delete."""

from __future__ import annotations

import asyncio
import base64
import shlex
import time
from typing import Optional

from drums_agentenv.client import DEFAULT_TEMPLATE, AsyncDrums

# Bytes per execute when a file is pushed into a desktop (its base64 goes in the command line). The command is one
# argument of `sh -c`, and Linux caps a single argument at 128 KiB (MAX_ARG_STRLEN): 64 KiB is 87 KiB of base64.
_CHUNK = 64 * 1024


class CommandResult(tuple):
    """(returncode, stdout, stderr)."""

    @property
    def returncode(self) -> int:
        return self[0]

    @property
    def stdout(self) -> str:
        return self[1]

    @property
    def stderr(self) -> str:
        return self[2]


class Desktop:
    def __init__(self, api: AsyncDrums, record: dict):
        self.api = api
        self.record = record

    # identity ---------------------------------------------------------------------------------------------------------
    @property
    def id(self) -> str:
        return self.record["id"]

    @property
    def template(self) -> str:
        return self.record.get("checkpoint", "")

    @property
    def ready(self) -> bool:
        return self.record.get("state") == "ready"

    @property
    def valid(self) -> Optional[bool]:
        verdict = (self.record.get("validity") or {}).get("verdict")
        return None if verdict in (None, "pending") else verdict == "valid"

    def __repr__(self) -> str:
        return f"<Desktop {self.id} {self.record.get('state')} template={self.template}>"

    # lifecycle --------------------------------------------------------------------------------------------------------
    @classmethod
    async def create(cls, api: AsyncDrums, template: str = DEFAULT_TEMPLATE, **kw) -> "Desktop":
        return cls(api, await api.create(template, **kw))

    @classmethod
    async def attach(cls, api: AsyncDrums, desktop_id: str) -> "Desktop":
        return cls(api, await api.get(desktop_id))

    async def refresh(self) -> dict:
        self.record = await self.api.get(self.id)
        return self.record

    async def reset(self) -> "Desktop":
        self.record = await self.api.reset(self.id)
        return self

    async def fork(self, n: int, **kw) -> list["Desktop"]:
        r = await self.api.fork(self.id, n, **kw)
        return [Desktop(self.api, c) for c in r.get("children", []) if "error" not in c]

    async def delete(self) -> None:
        await self.api.delete(self.id)

    # acting and observing ---------------------------------------------------------------------------------------------
    async def screenshot(self) -> bytes:
        return await self.api.screenshot(self.id)

    async def act(self, code_or_action, *, screenshot: bool = False) -> dict:
        """pyautogui code (``"pyautogui.click(100, 200)"``) or an action dict, as the Drums step API takes it."""
        action = code_or_action if isinstance(code_or_action, dict) else {"type": "pyautogui", "code": code_or_action}
        return await self.api.step(self.id, action, screenshot=screenshot)

    async def exec(self, command, *, shell: Optional[bool] = None) -> CommandResult:
        """Run a command (argv list, or a shell string) as the desktop's session user."""
        if shell is None:
            shell = isinstance(command, str)
        r = await self.api.execute(self.id, command, shell=shell)
        rc = r.get("returncode")
        return CommandResult((-1 if rc is None else int(rc), r.get("output") or "", r.get("error") or ""))

    # files ------------------------------------------------------------------------------------------------------------
    async def write_file(self, path: str, data: bytes) -> None:
        """Write ``data`` to ``path`` in the desktop. Desktops have no network, so bytes go through the API."""
        q = shlex.quote(path)
        tmp = shlex.quote(f"{path}.part-{int(time.time() * 1000)}")
        parent = path.rsplit("/", 1)[0] if "/" in path.strip("/") else ""
        first = f"mkdir -p {shlex.quote(parent)} && : > {tmp}" if parent else f": > {tmp}"
        r = await self.exec(first)
        if r.returncode != 0:
            raise RuntimeError(f"write {path}: {r.stderr.strip()[:300]}")
        for i in range(0, len(data), _CHUNK):
            chunk = base64.b64encode(data[i:i + _CHUNK]).decode()
            r = await self.exec(f"printf %s {chunk} | base64 -d >> {tmp}")
            if r.returncode != 0:
                raise RuntimeError(f"write {path}: {r.stderr.strip()[:300]}")
        r = await self.exec(f"mv -f {tmp} {q}")
        if r.returncode != 0:
            raise RuntimeError(f"write {path}: {r.stderr.strip()[:300]}")

    async def read_file(self, path: str) -> bytes:
        r = await self.exec(f"base64 < {shlex.quote(path)} | tr -d '\\n'")
        if r.returncode != 0:
            raise FileNotFoundError(f"{path}: {r.stderr.strip()[:300]}")
        return base64.b64decode(r.stdout.strip())


async def create_many(api: AsyncDrums, n: int, template: str = DEFAULT_TEMPLATE, **kw) -> tuple[list[Desktop], list]:
    """``n`` desktops in parallel. Returns (ready desktops, errors)."""
    results = await api.create_many(n, template, **kw)
    ok, errors, broken = [], [], []
    for r in results:
        if isinstance(r, BaseException):
            errors.append(r)
        elif r.get("state") == "ready":
            ok.append(Desktop(api, r))
        else:
            errors.append(RuntimeError(f"desktop {r.get('id')} came up {r.get('state')}: {r.get('last_error')}"))
            if r.get("id"):
                broken.append(r["id"])
    await asyncio.gather(*(api.delete(i) for i in broken), return_exceptions=True)
    return ok, errors
