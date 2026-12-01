"""Run searches and map each API's JSON onto a common Hit.

Field specs are explained in config/dataset_apis.toml. Anything shown on screen goes
through clean() first, since a hostile catalogue entry could otherwise send terminal
escape codes or use bidi overrides to disguise text.
"""

from __future__ import annotations

import html
import json
import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any
from urllib.parse import quote

from lab.finder.apis import ApiConfig
from lab.finder.client import ApiClient, ApiError

_TAG = re.compile(r"<[^>]{0,2000}>")
# Control characters and bidi overrides.
_UNSAFE = re.compile(r"[\x00-\x1f\x7f-\x9f‎‏‪-‮⁦-⁩]")
_SPACE = re.compile(r"\s+")
_TEMPLATE = re.compile(r"\{([A-Za-z0-9_.]+)\}")
_EMPTY: tuple[Any, ...] = (None, "", [], {})
_HIT_TEXT_FIELDS = (
    "api",
    "id",
    "title",
    "description",
    "languages",
    "licence",
    "size",
    "task",
    "formats",
    "updated",
    "link",
)


@dataclass(frozen=True, slots=True)
class Hit:
    """A search result, whichever API it came from."""

    api: str
    id: str
    title: str
    description: str = ""
    languages: str = ""
    licence: str = ""
    size: str = ""
    task: str = ""
    formats: str = ""
    updated: str = ""
    link: str = ""
    raw: Mapping[str, Any] = field(default_factory=dict, repr=False, compare=False)

    def to_json(self) -> dict[str, str]:
        return {name: getattr(self, name) for name in _HIT_TEXT_FIELDS}


@dataclass(frozen=True, slots=True)
class Page:
    api: str
    query: str
    number: int  # 1 = first page, whatever the API counts from
    hits: list[Hit]
    total: int | None
    has_next: bool


def clean(value: str, limit: int = 4000) -> str:
    """Strip tags, escape codes and bidi tricks; squash to one line."""
    text = html.unescape(_TAG.sub(" ", value[: limit * 2]))
    text = _UNSAFE.sub(" ", text)
    text = _SPACE.sub(" ", text).strip()
    return text if len(text) <= limit else text[: limit - 1].rstrip() + "…"


def lookup(item: Any, path: str) -> Any:
    """'a.b.0' into nested dicts/lists; None if anything is missing."""
    current = item
    for part in path.split(".") if path else []:
        if isinstance(current, dict):
            current = current.get(part)
        elif isinstance(current, list) and part.isdigit() and int(part) < len(current):
            current = current[int(part)]
        else:
            return None
    return current


def as_text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, str | int | float):
        return str(value)
    if isinstance(value, list):
        return ", ".join(t for t in (as_text(v) for v in value[:50]) if t)
    if isinstance(value, dict):
        for key in ("name", "title", "id", "value"):
            if isinstance(value.get(key), str | int):
                return str(value[key])
        return json.dumps(value, ensure_ascii=False)[:300]
    return str(value)


def resolve(item: Any, spec: str) -> str:
    if spec.startswith("="):
        return spec[1:]
    if "{" in spec:

        def fill(match: re.Match[str]) -> str:
            return quote(as_text(lookup(item, match.group(1))), safe="/:@-._~")

        return _TEMPLATE.sub(fill, spec)
    for path in spec.split("|"):
        value = lookup(item, path.strip())
        if value not in _EMPTY:
            return as_text(value)
    return ""


def human_size(n_bytes: int) -> str:
    if n_bytes < 1000:
        return f"{n_bytes} B"
    size = float(n_bytes)
    for unit in ("KB", "MB", "GB"):
        size /= 1000
        if size < 1000:
            return f"{size:.1f} {unit}"
    return f"{size / 1000:.1f} TB"


def to_hit(api: ApiConfig, item: Any) -> Hit:
    values = {name: resolve(item, spec) for name, spec in api.fields.items()}
    size = values.get("size", "")
    if api.size_unit == "bytes" and size.isdigit():
        size = human_size(int(size))
    hit_id = clean(values.get("id", ""), 300)
    link = clean(values.get("link", ""), 1000)
    if not link.startswith(("https://", "http://")):
        link = ""  # never hand the browser a javascript: or file: link
    return Hit(
        api=api.name,
        id=hit_id,
        title=clean(values.get("title", ""), 300) or hit_id or "(untitled)",
        description=clean(values.get("description", "")),
        languages=clean(values.get("languages", ""), 300),
        licence=clean(values.get("licence", ""), 300),
        size=clean(size, 100),
        task=clean(values.get("task", ""), 200),
        formats=clean(values.get("formats", ""), 200),
        updated=clean(values.get("updated", ""), 100)[:10],  # the date part of a timestamp
        link=link,
        raw=item if isinstance(item, dict) else {},
    )


def fill_url(template: str, **values: str | int) -> str:
    out = template
    for key, value in values.items():
        text = quote(value, safe="") if isinstance(value, str) else str(value)
        out = out.replace("{" + key + "}", text)
    return out


class Searcher:
    """Keeps paging state between calls.

    Link-header APIs only tell you the next page, so every page URL seen is kept
    (that's how "previous" works). "local" lists are fetched once and cached.
    """

    def __init__(self, client: ApiClient, env: Mapping[str, str]) -> None:
        self.client = client
        self.env = env
        self._page_urls: dict[tuple[str, str], list[str]] = {}
        self._local: dict[str, list[Any]] = {}

    def search(self, api: ApiConfig, query: str, page: int = 1) -> Page:
        """page is 1-based regardless of how the API counts."""
        if page < 1:
            raise ValueError("pages start at 1")
        if api.pagination == "local":
            return self._search_local(api, query, page)
        url = self._url_for(api, query, page)
        response = self.client.get(url, api.resolved_headers(self.env))
        data = response.json()
        items = lookup(data, api.results) if api.results else data
        if not isinstance(items, list):
            raise ApiError(f"{api.name}: no list of results at {api.results or 'the top level'!r}")
        total_value = lookup(data, api.total) if api.total else None
        if isinstance(total_value, dict):  # e.g. Elasticsearch {"value": n}
            total_value = total_value.get("value")
        total = total_value if isinstance(total_value, int) else None
        hits = [to_hit(api, item) for item in items if isinstance(item, dict)]
        if api.pagination == "link":
            urls = self._page_urls[(api.name, query)]
            if response.next_url and len(urls) == page:
                urls.append(response.next_url)
            has_next = len(urls) > page
        elif api.pagination == "none":
            has_next = False
        elif total is not None:
            has_next = page * api.page_size < total
        else:
            has_next = len(items) >= api.page_size
        return Page(api.name, query, page, hits, total, has_next and bool(hits))

    def _url_for(self, api: ApiConfig, query: str, page: int) -> str:
        if api.pagination == "link":
            urls = self._page_urls.setdefault(
                (api.name, query), [fill_url(api.url, query=query, page_size=api.page_size)]
            )
            if page > len(urls):
                raise ApiError("go through the pages in order for this API")
            return urls[page - 1]
        return fill_url(
            api.url,
            query=query,
            page=api.first_page + page - 1,
            offset=(page - 1) * api.page_size,
            page_size=api.page_size,
        )

    def _search_local(self, api: ApiConfig, query: str, page: int) -> Page:
        if api.name not in self._local:
            data = self.client.get(
                fill_url(api.url, query=query, page_size=api.page_size),
                api.resolved_headers(self.env),
            ).json()
            items = lookup(data, api.results) if api.results else data
            if not isinstance(items, list):
                raise ApiError(f"{api.name}: no list of results at {api.results or 'the top'!r}")
            self._local[api.name] = [item for item in items if isinstance(item, dict)]
        words = query.casefold().split()
        hits = [to_hit(api, item) for item in self._local[api.name]]
        matched = [
            hit
            for hit in hits
            if all(
                word in f"{hit.id} {hit.title} {hit.description} {hit.languages}".casefold()
                for word in words
            )
        ]
        # Exact matches first, so "dari" lists Dari before Dargwa.
        matched.sort(key=lambda h: query.casefold() not in (h.id.casefold(), h.title.casefold()))
        start = (page - 1) * api.page_size
        return Page(
            api.name,
            query,
            page,
            matched[start : start + api.page_size],
            len(matched),
            start + api.page_size < len(matched),
        )

    def web_url(self, api: ApiConfig, query: str) -> str:
        return fill_url(api.web, query=query) if api.web else ""
