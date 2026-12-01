"""Mozilla Data Collective login (API key) and downloads.

Their API has no password login, only keys from /profile/credentials. MDC_API_KEY in
the environment wins over the key saved by the menu (data root, credentials/mdc.json,
never in the repo).

A download is POST /datasets/{id}/download, which returns a short-lived pre-signed
URL; that URL is fetched without the key. Dataset terms can only be accepted on the
website, so until then you get a 403. Default limit is 7 downloads a day.
"""

from __future__ import annotations

import contextlib
import json
import os
import re
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import quote, urlsplit

from lab.finder.client import ApiClient, ApiError

API = "https://mozilladatacollective.com/api"
SITE = "https://mozilladatacollective.com"
CREDENTIALS_PAGE = f"{SITE}/profile/credentials"
SIGN_UP_PAGE = f"{SITE}/auth/signup"
ENV_KEY = "MDC_API_KEY"
# Asking for a dataset that doesn't exist tells a good key (404) from a bad one (401)
# without burning one of the day's downloads.
_PROBE_ID = "shuru-key-check-0000"
_DATASET_ID = re.compile(r"^[A-Za-z0-9_-]{1,100}$")
_FILENAME = re.compile(r"[^A-Za-z0-9._-]+")


class MozillaError(Exception):
    """Message says what the user should do about it."""


@dataclass(frozen=True, slots=True)
class Download:
    path: Path
    size: int
    checksum_ok: bool | None  # None: the API gave no checksum to compare


def credentials_file(root: Path) -> Path:
    return root / "credentials" / "mdc.json"


def stored_key(root: Path, env: Mapping[str, str]) -> tuple[str, str]:
    """Returns (key, where it came from), or ("", "")."""
    if env.get(ENV_KEY, "").strip():
        return env[ENV_KEY].strip(), f"the {ENV_KEY} environment variable"
    path = credentials_file(root)
    try:
        key = json.loads(path.read_text(encoding="utf-8")).get("api_key", "")
    except (FileNotFoundError, ValueError, AttributeError):
        return "", ""
    return (key, str(path)) if isinstance(key, str) and key else ("", "")


def save_key(root: Path, key: str) -> Path:
    """Owner-only permissions where the OS supports them (not on Windows)."""
    path = credentials_file(root)
    path.parent.mkdir(parents=True, exist_ok=True)
    with contextlib.suppress(OSError):  # some filesystems refuse
        path.parent.chmod(0o700)
    data = json.dumps({"api_key": key}) + "\n"
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
        handle.write(data)
    return path


def forget_key(root: Path) -> bool:
    path = credentials_file(root)
    if path.exists():
        path.unlink()
        return True
    return False


def clean_key(text: str) -> str:
    """Tolerate a pasted 'Bearer ...' prefix, quotes and stray whitespace."""
    key = text.strip().strip("\"'").strip()
    if key.lower().startswith("bearer "):
        key = key[7:].strip()
    if not key or len(key) > 500 or any(ch.isspace() or not ch.isprintable() for ch in key):
        raise MozillaError("that does not look like an API key (one line, no spaces)")
    return key


def check_key(client: ApiClient, key: str) -> None:

    try:
        client.post(f"{API}/datasets/{_PROBE_ID}/download", _auth(key))
    except ApiError as exc:
        if exc.status == 401:
            raise MozillaError(
                "the API did not accept this key; create a new one at " + CREDENTIALS_PAGE
            ) from None
        if exc.status in (403, 404, 410):
            return  # the key was accepted; the made-up dataset was not
        raise MozillaError(f"could not check the key: {exc}") from None


def download(
    client: ApiClient,
    key: str,
    dataset_id: str,
    folder: Path,
    *,
    progress: Callable[[int, int], None] = lambda done, total: None,
) -> Download:

    if not _DATASET_ID.match(dataset_id):
        raise MozillaError(f"{dataset_id!r} is not a dataset id")
    try:
        answer: Any = client.post(
            f"{API}/datasets/{quote(dataset_id, safe='')}/download", _auth(key)
        ).json()
    except ApiError as exc:
        raise MozillaError(_explain(exc, dataset_id)) from None
    url = answer.get("downloadUrl") if isinstance(answer, dict) else None
    if not isinstance(url, str) or urlsplit(url).scheme != "https":
        raise MozillaError("the API did not return a download link")
    size = (
        int(str(answer.get("sizeBytes") or 0)) if str(answer.get("sizeBytes", "")).isdigit() else 0
    )
    name = _FILENAME.sub("_", str(answer.get("filename") or f"{dataset_id}.bin")).strip("._")
    target = folder / (name or f"{dataset_id}.bin")
    folder.mkdir(parents=True, exist_ok=True)
    limit = size + 1_000_000 if size else 200_000_000_000
    try:
        digest = client.download_to(
            url, target, max_bytes=limit, progress=lambda done: progress(done, size)
        )
    except ApiError as exc:
        raise MozillaError(f"download failed: {exc}") from None
    expected = str(answer.get("checksum") or "").lower()
    checksum_ok = digest == expected if re.fullmatch(r"[0-9a-f]{64}", expected) else None
    return Download(target, target.stat().st_size, checksum_ok)


def _auth(key: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {key}"}


def _explain(exc: ApiError, dataset_id: str) -> str:
    page = f"{SITE}/datasets/{dataset_id}"
    return {
        401: "the API did not accept your key; log in again from the main menu",
        402: "this is a paid dataset; it has to be bought on the website first",
        403: (
            "you have not accepted this dataset's terms yet (or your profile is incomplete, "
            f"or access needs approval). Open {page}, click Download, choose "
            "'API / Python access' and accept the terms, then try again"
        ),
        404: "the API does not know this dataset",
        410: "this dataset has been withdrawn",
        429: "the daily download limit is used up (7 a day by default); try again tomorrow",
    }.get(exc.status, str(exc))
