"""Where the provider and the CLI find the Drums endpoint and key.

In order: what the caller was given (the provider's ``[sandbox.providers.drums.config]``, or ``--url``/``--token``),
then ``DRUMS_URL`` and ``DRUMS_TOKEN``, then the login ``drums-agentenv login`` saved for this user in
``$XDG_CONFIG_HOME/drums-agentenv/credentials.json`` (``~/.config/...``), readable by this user only. A saved key is
only ever sent to the endpoint it was saved for.
"""

from __future__ import annotations

import contextlib
import json
import os
import tempfile
from dataclasses import dataclass
from typing import Optional

LOGIN_HINT = "run `drums-agentenv login` (it asks for the endpoint and key you were given and saves them for this user)"


class NoCredentials(ValueError):
    """No endpoint or key anywhere, or a saved key for another endpoint. The message says what to run."""


def path() -> str:
    base = os.environ.get("XDG_CONFIG_HOME") or os.path.join(os.path.expanduser("~"), ".config")
    return os.path.join(base, "drums-agentenv", "credentials.json")


def normalize_url(url: str) -> str:
    """``url`` without trailing slashes, with ``https://`` when it names no scheme."""
    url = (url or "").strip().rstrip("/")
    if url and "://" not in url:
        url = "https://" + url
    return url


def load() -> Optional[dict]:
    """The saved login, ``{"url", "token"}``, or None when there is none."""
    p = path()
    try:
        with open(p) as f:
            doc = json.load(f)
    except FileNotFoundError:
        return None
    except (OSError, ValueError) as e:
        raise NoCredentials(f"The saved Drums login {p} can't be read ({type(e).__name__}); {LOGIN_HINT}") from None
    if not (isinstance(doc, dict) and isinstance(doc.get("url"), str) and doc["url"].strip()
            and isinstance(doc.get("token"), str) and doc["token"].strip()):
        raise NoCredentials(f"The saved Drums login {p} is incomplete; {LOGIN_HINT}")
    return {"url": normalize_url(doc["url"]), "token": doc["token"].strip()}


def save(url: str, token: str) -> str:
    """Save the login for this user (the file is readable by this user only). Returns its path."""
    p = path()
    folder = os.path.dirname(p)
    os.makedirs(folder, mode=0o700, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=".credentials-", dir=folder)      # created 0600
    try:
        with os.fdopen(fd, "w") as f:
            json.dump({"url": normalize_url(url), "token": token.strip()}, f)
            f.write("\n")
        os.chmod(tmp, 0o600)
        os.replace(tmp, p)
    except BaseException:
        with contextlib.suppress(OSError):
            os.unlink(tmp)
        raise
    return p


def forget() -> bool:
    """Delete the saved login. False when there was none."""
    try:
        os.unlink(path())
        return True
    except FileNotFoundError:
        return False


def readable_by_others() -> bool:
    try:
        return bool(os.stat(path()).st_mode & 0o077)
    except OSError:
        return False


@dataclass(frozen=True)
class Found:
    url: str
    token: str
    url_from: str
    token_from: str


def resolve(url: Optional[str] = None, token: Optional[str] = None, *, given_as: str = "the config",
            token_given_as: Optional[str] = None) -> Found:
    """The endpoint and key to use: ``url``/``token`` as given, else ``DRUMS_URL``/``DRUMS_TOKEN``, else the saved
    login. Raises NoCredentials, saying what to run, when either is missing or the saved key is for another
    endpoint."""
    saved: Optional[dict] = None
    loaded = False

    def saved_login() -> Optional[dict]:
        nonlocal saved, loaded
        if not loaded:
            saved, loaded = load(), True
        return saved

    login = f"the saved login ({path()})"
    if url and url.strip():
        u, u_from = url, given_as
    elif os.environ.get("DRUMS_URL", "").strip():
        u, u_from = os.environ["DRUMS_URL"], "DRUMS_URL"
    elif saved_login() is not None:
        u, u_from = saved["url"], login
    else:
        raise NoCredentials(f"No Drums endpoint and key on this machine: {LOGIN_HINT}, or set DRUMS_URL and "
                            f"DRUMS_TOKEN")
    u = normalize_url(u)
    if token and token.strip():
        return Found(u, token.strip(), u_from, token_given_as or given_as)
    if os.environ.get("DRUMS_TOKEN", "").strip():
        return Found(u, os.environ["DRUMS_TOKEN"].strip(), u_from, "DRUMS_TOKEN")
    if saved_login() is None:
        raise NoCredentials(f"No Drums key for {u} on this machine: {LOGIN_HINT}, or set DRUMS_TOKEN")
    if saved["url"] != u:
        raise NoCredentials(f"The saved Drums key is for {saved['url']}, not {u} (from {u_from}): run "
                            f"`drums-agentenv login --url {u}`, or set DRUMS_TOKEN")
    return Found(u, saved["token"], u_from, login)
