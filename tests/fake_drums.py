"""An in-memory stand-in for the Drums desktop API, served through httpx.MockTransport (no network)."""

from __future__ import annotations

import asyncio
import base64
import json
import shlex
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Optional

import httpx

PNG_1x1 = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNkYPhfDwAChwGA60e6kgAAAABJRU5ErkJggg==")


class FakeDrums:
    """``keys``: the accepted keys (None: any); a refused one gets the edge's 401. ``full``: every create is refused
    as drumsd's admission control refuses it (429, code "overloaded"). ``full_for``: creates are refused that way for
    so many seconds from the first one, a burst the host clears. ``retry_after``: the refusal's Retry-After header
    (None: none, so the client backs off on its own)."""

    def __init__(self, templates=("osworld-ubuntu",), *, fail_creates: int = 0, overload_first: int = 0,
                 create_delay: float = 0.0, extra_ports=((27500, 9222), (30000, 8080)), keys=None,
                 full: bool = False, full_for: Optional[float] = None, retry_after: Optional[str] = "0"):
        self.templates = set(templates)
        self.keys = None if keys is None else {f"Bearer {k}" for k in keys}
        self.full = full
        self.full_for, self.full_from, self.retry_after = full_for, None, retry_after
        self.refused = 0                   # creates refused as full
        self.slots: dict[str, dict] = {}
        self.n = 100
        self.fail_creates = fail_creates
        self.overload_first = overload_first
        self.create_delay = create_delay
        self.extra_ports = extra_ports
        self.in_flight = 0
        self.max_in_flight = 0
        self.calls: list[tuple[str, str]] = []
        self.root = Path(tempfile.mkdtemp(prefix="fake-drums-"))
        self.auth_seen: set[str] = set()
        self.edge: dict | None = None      # what GET /edge/v1/config serves; None: a plain drumsd (404)

    def transport(self) -> httpx.MockTransport:
        return httpx.MockTransport(self.handle)

    def _slot(self, template: str) -> dict:
        self.n += 1
        sid = f"s{self.n}"
        rec = {"id": sid, "num": self.n, "checkpoint": template, "state": "ready", "episode": 1,
               "port": 25000 + self.n, "extra_ports": [[h + self.n, g] for h, g in self.extra_ports],
               "validity": {"verdict": "valid"}, "timings": {"total": 0.9}}
        (self.root / sid).mkdir()
        self.slots[sid] = rec
        return rec

    async def handle(self, request: httpx.Request) -> httpx.Response:
        self.auth_seen.add(request.headers.get("authorization", ""))
        path, method = request.url.path, request.method
        self.calls.append((method, path))
        if self.keys is not None and request.headers.get("authorization", "") not in self.keys:
            return httpx.Response(401, json={"error": "unauthenticated", "message": "missing or unknown Drums key: "
                                             "send Authorization: Bearer <your drums_pk_ key>"})
        body = json.loads(request.content) if request.content else {}
        parts = path.strip("/").split("/")
        if path == "/edge/v1/config" and self.edge is not None:
            return httpx.Response(200, json=self.edge)
        if path == "/v1/health":
            return httpx.Response(200, json={"version": "0.4.3"})
        if path == "/v1/checkpoints":
            return httpx.Response(200, json=[{"id": t} for t in sorted(self.templates)])
        if path == "/v1/slots" and method == "POST":
            if self.full_for is not None and self.full_from is None:
                self.full_from = time.monotonic()
            bursting = self.full_for is not None and time.monotonic() - self.full_from < self.full_for
            if self.full or self.overload_first > 0 or bursting:
                self.overload_first -= 1
                self.refused += 1
                return httpx.Response(429, json={
                    "error": "overloaded: create refused: available memory 3.1 GiB is below the floor 8.0 GiB",
                    "code": "overloaded", "reason": "memory",
                    "admission": {"reason": "memory", "need_mib": 1024, "floor_mib": 8192}},
                    headers={} if self.retry_after is None else {"retry-after": self.retry_after})
            if body["checkpoint"] not in self.templates:
                return httpx.Response(404, json={"error": f"no checkpoint {body['checkpoint']}"})
            self.in_flight += 1
            self.max_in_flight = max(self.max_in_flight, self.in_flight)
            try:
                await asyncio.sleep(self.create_delay)
            finally:
                self.in_flight -= 1
            rec = self._slot(body["checkpoint"])
            if self.fail_creates > 0:
                self.fail_creates -= 1
                rec["state"], rec["last_error"] = "down", "restore failed"
            return httpx.Response(200, json=rec)
        if path == "/v1/slots" and method == "GET":
            return httpx.Response(200, json=[s for s in self.slots.values() if s["state"] != "destroyed"])
        if len(parts) >= 3 and parts[:2] == ["v1", "slots"]:
            sid = parts[2]
            rec = self.slots.get(sid)
            if rec is None:
                return httpx.Response(404, json={"error": "no such slot"})
            verb = parts[3] if len(parts) > 3 else None
            if verb is None and method == "GET":
                return httpx.Response(200, json=rec)
            if verb is None and method == "DELETE":
                rec["state"] = "destroyed"
                return httpx.Response(200, json=rec)
            if rec["state"] == "destroyed":
                return httpx.Response(409, json={"error": "destroyed"})
            if verb == "reset":
                rec["episode"] += 1
                for f in (self.root / sid).iterdir():
                    f.unlink()
                return httpx.Response(200, json=rec)
            if verb == "screenshot":
                return httpx.Response(200, content=PNG_1x1, headers={"content-type": "image/png"})
            if verb == "branch":
                children = [self._slot(rec["checkpoint"]) for _ in range(body["n"])]
                return httpx.Response(200, json={"checkpoint": {"id": f"st-{sid}"}, "children": children})
            if verb == "step":
                action = body["action"]
                if action["type"] == "execute":
                    return httpx.Response(200, json={"result": self._run(sid, action), "episode": rec["episode"]})
                return httpx.Response(200, json={"result": {"returncode": 0, "output": "", "error": ""}})
        return httpx.Response(404, json={"error": f"no route {method} {path}"})

    def _run(self, sid: str, action: dict) -> dict:
        """Commands run for real, in a per-desktop scratch dir standing in for its filesystem."""
        cmd = action["command"]
        if not action.get("shell"):
            cmd = shlex.join(cmd)
        p = subprocess.run(["sh", "-c", cmd], cwd=self.root / sid, capture_output=True, text=True, timeout=30)
        return {"status": "success", "returncode": p.returncode, "output": p.stdout, "error": p.stderr}
