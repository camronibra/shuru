"""HTTP for the catalogue APIs.

Separate from the crawler's Fetcher on purpose: these are one-off API calls made from
the menu, so robots.txt and per-site delays don't apply. Answers are still treated as
untrusted: http(s) only, size-capped, with timeouts.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import httpx

from lab.config import HttpConfig

# Bigger than the crawler's cap: a page of search results can be a few MB.
MAX_API_BYTES = 25_000_000
_LINK_NEXT = re.compile(r'<([^>]+)>\s*;\s*rel="?next"?')


class ApiError(Exception):
    """status is the HTTP status code, or 0 if the request never got that far."""

    def __init__(self, message: str, status: int = 0) -> None:
        super().__init__(message)
        self.status = status


@dataclass(frozen=True, slots=True)
class ApiResponse:
    body: bytes
    next_url: str  # from a Link: rel="next" header, or ""

    def json(self) -> Any:
        try:
            return json.loads(self.body)
        except ValueError:
            raise ApiError("the answer is not JSON") from None

    def text(self) -> str:
        return self.body.decode("utf-8", errors="replace")


class ApiClient:
    def __init__(
        self,
        http: HttpConfig,
        *,
        transport: httpx.BaseTransport | None = None,
        max_bytes: int = MAX_API_BYTES,
    ) -> None:
        self.max_bytes = max_bytes
        self._client = httpx.Client(
            headers={"User-Agent": http.user_agent, "Accept": "application/json, */*;q=0.5"},
            timeout=http.timeout_s,
            follow_redirects=True,
            max_redirects=http.max_redirects,
            transport=transport,
        )

    def close(self) -> None:
        self._client.close()

    def __enter__(self) -> ApiClient:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def get(self, url: str, headers: dict[str, str] | None = None) -> ApiResponse:
        return self.request("GET", url, headers)

    def post(self, url: str, headers: dict[str, str] | None = None) -> ApiResponse:
        return self.request("POST", url, headers)

    def request(self, method: str, url: str, headers: dict[str, str] | None = None) -> ApiResponse:
        if urlsplit(url).scheme not in ("http", "https"):
            raise ApiError(f"not an http(s) URL: {url}")
        try:
            with self._client.stream(method, url, headers=headers) as response:
                _raise_for_status(response, url)
                chunks: list[bytes] = []
                size = 0
                for chunk in response.iter_bytes():
                    size += len(chunk)
                    if size > self.max_bytes:
                        raise ApiError(f"answer larger than {self.max_bytes:,} bytes; stopped")
                    chunks.append(chunk)
                match = _LINK_NEXT.search(response.headers.get("link", ""))
                next_url = str(response.url.join(match.group(1))) if match else ""
                return ApiResponse(b"".join(chunks), next_url)
        except httpx.HTTPError as exc:
            raise ApiError(f"request to {urlsplit(url).netloc} failed: {exc}") from None

    def download_to(
        self,
        url: str,
        path: Path,
        *,
        max_bytes: int,
        progress: Callable[[int], None] = lambda done: None,
    ) -> str:
        """Stream url to path and return the file's SHA-256.

        No extra headers on purpose: the link is pre-signed, and the API key must not
        leak to the storage host.
        """
        if urlsplit(url).scheme != "https":
            raise ApiError("download links must be https")
        partial = path.with_name(path.name + ".partial")
        digest = hashlib.sha256()
        done = 0
        try:
            with (
                self._client.stream("GET", url, timeout=httpx.Timeout(60.0)) as response,
                partial.open("wb") as handle,
            ):
                _raise_for_status(response, url)
                last_report = 0
                for chunk in response.iter_bytes(1 << 20):
                    done += len(chunk)
                    if done > max_bytes:
                        raise ApiError(f"the file is larger than the expected {max_bytes:,} bytes")
                    digest.update(chunk)
                    handle.write(chunk)
                    if done - last_report >= 10_000_000:
                        progress(done)
                        last_report = done
            progress(done)
            partial.replace(path)
        except httpx.HTTPError as exc:
            partial.unlink(missing_ok=True)
            raise ApiError(f"download from {urlsplit(url).netloc} failed: {exc}") from None
        except BaseException:
            partial.unlink(missing_ok=True)
            raise
        return digest.hexdigest()


def _raise_for_status(response: httpx.Response, url: str) -> None:
    status = response.status_code
    if status in (401, 403):
        raise ApiError(
            f"{status}: access refused (the dataset may be gated or need a token; "
            "see headers in config/dataset_apis.toml)",
            status,
        )
    if status == 429:
        raise ApiError("429: too many requests; wait and try again", status)
    if status >= 400:
        raise ApiError(f"HTTP {status} from {urlsplit(url).netloc}", status)
