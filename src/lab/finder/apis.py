"""Load and validate config/dataset_apis.toml (plus the gitignored .local.toml)."""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from lab.config import ConfigError, read_toml

PAGINATION = ("page", "offset", "link", "local", "none")
IMPORTERS = ("", "huggingface", "commonvoice", "mozilla")
FIELD_NAMES = (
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
FILES = ("dataset_apis.toml", "dataset_apis.local.toml")

_NAME = re.compile(r"^[a-z0-9][a-z0-9_-]{0,31}$")
_PLACEHOLDER = re.compile(r"\{([a-z_]+)\}")
_URL_PLACEHOLDERS = {"query", "page", "offset", "page_size"}
_ENV = re.compile(r"\{env:([A-Za-z_][A-Za-z0-9_]*)\}")
_KEYS = {
    "name",
    "description",
    "url",
    "web",
    "pagination",
    "page_size",
    "first_page",
    "results",
    "total",
    "size_unit",
    "importer",
    "headers",
    "enabled",
    "fields",
}


@dataclass(frozen=True, slots=True)
class ApiConfig:
    """One catalogue. The keys are documented in config/dataset_apis.toml."""

    name: str
    url: str
    description: str = ""
    web: str = ""
    pagination: str = "page"
    page_size: int = 20
    first_page: int = 1
    results: str = ""
    total: str = ""
    size_unit: str = ""
    importer: str = ""
    headers: Mapping[str, str] = field(default_factory=dict)
    enabled: bool = True
    fields: Mapping[str, str] = field(default_factory=dict)

    def resolved_headers(self, env: Mapping[str, str]) -> dict[str, str]:
        """Fill in {env:NAME}. Headers whose variable isn't set are dropped."""
        out: dict[str, str] = {}
        for key, value in self.headers.items():
            missing = False

            def fill(match: re.Match[str]) -> str:
                nonlocal missing
                found = env.get(match.group(1), "")
                missing = missing or not found
                return found

            filled = _ENV.sub(fill, value)
            if not missing:
                out[key] = filled
        return out


def load_apis(config_dir: Path) -> list[ApiConfig]:
    """Local blocks replace committed ones with the same name."""
    by_name: dict[str, ApiConfig] = {}
    for file_name in FILES:
        path = config_dir / file_name
        if not path.exists():
            continue
        for api in parse_apis(read_toml(path), str(path)):
            by_name[api.name] = api
    return list(by_name.values())


def parse_apis(raw: Mapping[str, Any], origin: str) -> list[ApiConfig]:
    """Collects every problem before raising, so you can fix the file in one go."""
    problems: list[str] = []
    entries = raw.get("api", [])
    if not isinstance(entries, list):
        raise ConfigError(f"{origin}: expected [[api]] tables")
    problems += [f"unknown top-level key {key!r}" for key in raw if key != "api"]
    apis: list[ApiConfig] = []
    seen: set[str] = set()
    for index, entry in enumerate(entries, start=1):
        if not isinstance(entry, dict):
            problems.append(f"api #{index}: must be a table")
            continue
        name = entry.get("name")
        where = f"api {name!r}" if isinstance(name, str) else f"api #{index}"
        api = _parse_one(entry, where, problems)
        if api is None:
            continue
        if api.name in seen:
            problems.append(f"{where}: name is used twice")
        seen.add(api.name)
        apis.append(api)
    if problems:
        raise ConfigError(f"{origin}: " + "; ".join(problems))
    return apis


def _parse_one(entry: Mapping[str, Any], where: str, problems: list[str]) -> ApiConfig | None:
    before = len(problems)

    def bad(message: str) -> None:
        problems.append(f"{where}: {message}")

    def string(key: str, default: str = "") -> str:
        value = entry.get(key, default)
        if not isinstance(value, str):
            bad(f"{key} must be a string")
            return default
        return value

    def integer(key: str, default: int, minimum: int) -> int:
        value = entry.get(key, default)
        if not isinstance(value, int) or isinstance(value, bool) or value < minimum:
            bad(f"{key} must be a whole number >= {minimum}")
            return default
        return value

    for key in entry:
        if key not in _KEYS:
            bad(f"unknown key {key!r}")

    name = string("name")
    if not _NAME.match(name):
        bad("name must be lower-case letters, digits, '-' or '_' (at most 32)")
    url = string("url")
    _check_url(url, "url", bad)
    web = string("web")
    if web:
        _check_url(web, "web", bad)
    pagination = string("pagination", "page")
    if pagination not in PAGINATION:
        bad(f"pagination must be one of {PAGINATION}")
    elif pagination == "page" and "{page}" not in url:
        bad('pagination = "page" needs {page} in the url')
    elif pagination == "offset" and "{offset}" not in url:
        bad('pagination = "offset" needs {offset} in the url')
    if pagination not in ("local", "none") and "{query}" not in url:
        bad("url needs {query}, unless pagination is local or none")

    size_unit = string("size_unit")
    if size_unit not in ("", "bytes"):
        bad('size_unit must be "" or "bytes"')
    importer = string("importer")
    if importer not in IMPORTERS:
        bad(f"importer must be one of {[i for i in IMPORTERS if i]} or left out")
    enabled = entry.get("enabled", True)
    if not isinstance(enabled, bool):
        bad("enabled must be true or false")

    headers = entry.get("headers", {})
    if not isinstance(headers, dict) or not all(
        isinstance(k, str) and isinstance(v, str) for k, v in headers.items()
    ):
        bad("headers must be a table of strings")
        headers = {}
    for key, value in headers.items():
        if any(ch in key + value for ch in "\r\n"):
            bad(f"header {key!r} must be on one line")

    fields = entry.get("fields", {})
    if not isinstance(fields, dict):
        bad("[api.fields] must be a table")
        fields = {}
    for key, value in fields.items():
        if key not in FIELD_NAMES:
            bad(f"[api.fields] unknown field {key!r} (known: {', '.join(FIELD_NAMES)})")
        elif not isinstance(value, str):
            bad(f"[api.fields] {key} must be a string")
    if "title" not in fields and "id" not in fields:
        bad("[api.fields] needs at least id or title")

    page_size = integer("page_size", 20, 1)
    first_page = integer("first_page", 1, 0)
    if len(problems) > before:
        return None
    return ApiConfig(
        name=name,
        url=url,
        description=string("description"),
        web=web,
        pagination=pagination,
        page_size=page_size,
        first_page=first_page,
        results=string("results"),
        total=string("total"),
        size_unit=size_unit,
        importer=importer,
        headers=dict(headers),
        enabled=bool(enabled),
        fields=dict(fields),
    )


def _check_url(url: str, key: str, bad: Any) -> None:
    parts = urlsplit(url.replace("{", "").replace("}", ""))
    if parts.scheme not in ("http", "https") or not parts.netloc:
        bad(f"{key} must be an http(s) URL")
    unknown = set(_PLACEHOLDER.findall(url)) - _URL_PLACEHOLDERS
    if unknown:
        known = ", ".join(sorted(_URL_PLACEHOLDERS))
        bad(f"{key} has unknown placeholders {sorted(unknown)} (known: {known})")
