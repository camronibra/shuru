"""Turn a dataset into a JSONL file plus a kind = "file" source.

Imports never write to the database. They drop <data root>/imports/<name>.jsonl and
add a [[source]] to sources.local.toml, and `shuru ingest` takes it from there, so
imported text gets the same cleaning, dedup and licence tracking as anything else.

Hugging Face rows come from the dataset viewer API (100 per request). Common Voice
sentences (CC0) come from the text files in its GitHub repo, which not every locale
has. Short rows get packed together, otherwise cleaning would reject them all as
too short.
"""

from __future__ import annotations

import json
import re
import time
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import quote, urlsplit

from lab.config import ConfigError
from lab.finder.client import ApiClient, ApiError
from lab.ingest.models import load_sources

HF_VIEWER = "https://datasets-server.huggingface.co"
HF_PAGE = 100  # the most rows the viewer returns per request
CV_CONTENTS = "https://api.github.com/repos/common-voice/common-voice/contents/server/data/{}"
CV_BLOB = "https://github.com/common-voice/common-voice/blob/main/server/data/{}/{}"
MAX_ROWS = 200_000
MAX_DOC_CHARS = 4000

_LOCALE = re.compile(r"^[a-z]{2,3}(-[A-Za-z0-9]{2,8})*$")
_SOURCE_NAME = re.compile(r"[^a-z0-9_-]+")
_LABEL = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,31}$")

Progress = Callable[[str], None]


class ImportFailed(Exception):
    """Raised with a message meant for the person at the keyboard."""


@dataclass(frozen=True, slots=True)
class Piece:
    """One row or sentence, plus a URL pointing back to it."""

    text: str
    where: str  # a URL, or URL plus fragment, unique within the import
    title: str = ""


@dataclass(frozen=True, slots=True)
class ImportResult:
    source_name: str
    path: Path
    pieces: int
    documents: int
    chars: int


# --- Hugging Face -----------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class HfSplit:
    config: str
    split: str


def hf_splits(client: ApiClient, dataset: str, headers: dict[str, str]) -> list[HfSplit]:
    data = client.get(f"{HF_VIEWER}/splits?dataset={quote(dataset, safe='')}", headers).json()
    splits = data.get("splits") if isinstance(data, dict) else None
    if not isinstance(splits, list) or not splits:
        reason = data.get("error") if isinstance(data, dict) else None
        raise ImportFailed(
            f"the dataset viewer has no splits for {dataset}"
            + (f": {str(reason)[:200]}" if reason else "")
        )
    return [
        HfSplit(str(s["config"]), str(s["split"]))
        for s in splits
        if isinstance(s, dict) and "config" in s and "split" in s
    ]


def _rows_url(dataset: str, split: HfSplit, offset: int, length: int) -> str:
    return (
        f"{HF_VIEWER}/rows?dataset={quote(dataset, safe='')}&config={quote(split.config, safe='')}"
        f"&split={quote(split.split, safe='')}&offset={offset}&length={length}"
    )


def hf_text_columns(
    client: ApiClient, dataset: str, split: HfSplit, headers: dict[str, str]
) -> tuple[list[str], int | None]:
    """String columns of the split, and its row count if the API gives one."""
    data = client.get(_rows_url(dataset, split, 0, 1), headers).json()
    features = data.get("features", []) if isinstance(data, dict) else []
    columns = [
        f["name"]
        for f in features
        if isinstance(f, dict)
        and isinstance(f.get("type"), dict)
        and f["type"].get("dtype") == "string"
        and isinstance(f.get("name"), str)
    ]
    total = data.get("num_rows_total") if isinstance(data, dict) else None
    return columns, total if isinstance(total, int) else None


def hf_pieces(
    client: ApiClient,
    dataset: str,
    split: HfSplit,
    column: str,
    max_rows: int,
    headers: dict[str, str],
    *,
    pause_s: float,
    progress: Progress,
    sleep: Callable[[float], None] = time.sleep,
) -> Iterator[Piece]:
    base = f"https://huggingface.co/datasets/{dataset}"
    offset = 0
    while offset < max_rows:
        if offset:
            sleep(pause_s)  # go easy on their API
        length = min(HF_PAGE, max_rows - offset)
        data = client.get(_rows_url(dataset, split, offset, length), headers).json()
        rows = data.get("rows") if isinstance(data, dict) else None
        if not isinstance(rows, list) or not rows:
            return
        for entry in rows:
            row = entry.get("row") if isinstance(entry, dict) else None
            if not isinstance(row, dict):
                continue
            text = row.get(column)
            if isinstance(text, str) and text.strip():
                index = entry.get("row_idx", offset)
                title = row.get("title")
                yield Piece(
                    text,
                    f"{base}#{split.config}/{split.split}/{index}",
                    title if isinstance(title, str) and column != "title" else "",
                )
        offset += len(rows)
        progress(f"  {offset:,} rows read")
        if len(rows) < length:
            return


# --- Common Voice -----------------------------------------------------------------------


def cv_sentence_files(client: ApiClient, locale: str) -> list[tuple[str, str]]:
    """[(file name, download URL), ...] for a locale."""
    if not _LOCALE.match(locale):
        raise ImportFailed(f"{locale!r} is not a Common Voice locale code")
    try:
        listing = client.get(CV_CONTENTS.format(locale)).json()
    except ApiError as exc:
        if "404" in str(exc):
            raise ImportFailed(
                f"Common Voice has no public sentence files for {locale!r} on GitHub. "
                "Its recordings and transcripts are on Mozilla Data Collective: search "
                "the 'mozilla' API and download them there."
            ) from None
        raise
    files = [
        (str(item["name"]), str(item["download_url"]))
        for item in listing
        if isinstance(item, dict)
        and str(item.get("name", "")).endswith(".txt")
        and urlsplit(str(item.get("download_url", ""))).netloc == "raw.githubusercontent.com"
    ]
    if not files:
        raise ImportFailed(f"no sentence files found for {locale!r}")
    return sorted(files)


def cv_pieces(
    client: ApiClient,
    locale: str,
    max_rows: int,
    *,
    pause_s: float,
    progress: Progress,
    sleep: Callable[[float], None] = time.sleep,
) -> Iterator[Piece]:
    count = 0
    for number, (name, url) in enumerate(cv_sentence_files(client, locale)):
        if number:
            sleep(pause_s)
        text = client.get(url).text()
        for line_no, line in enumerate(text.splitlines(), start=1):
            sentence = line.strip()
            if not sentence or sentence.startswith("#"):
                continue
            yield Piece(sentence, f"{CV_BLOB.format(locale, name)}#L{line_no}")
            count += 1
            if count >= max_rows:
                return
        progress(f"  {name}: {count:,} sentences so far")


# --- writing ----------------------------------------------------------------------------


def pack(
    pieces: Iterable[Piece], min_chars: int, max_chars: int = MAX_DOC_CHARS
) -> Iterator[dict[str, str]]:
    """Glue consecutive short pieces together until they reach min_chars.

    Long pieces stay on their own. The url covers first..last piece so it stays
    unique (ingest uses it as the key).
    """
    group: list[Piece] = []
    size = 0

    def flush() -> dict[str, str]:
        record = {"text": "\n".join(p.text.strip() for p in group)}
        first, last = group[0].where, group[-1].where
        record["url"] = first if first == last else f"{first}..{last.rsplit('#', 1)[-1]}"
        if len(group) == 1 and group[0].title:
            record["title"] = group[0].title
        return record

    for piece in pieces:
        long_enough = len(piece.text) >= min_chars
        if group and (long_enough or size + len(piece.text) > max_chars):
            yield flush()
            group, size = [], 0
        group.append(piece)
        size += len(piece.text) + 1
        if size >= min_chars:
            yield flush()
            group, size = [], 0
    if group:
        yield flush()


def write_jsonl(path: Path, records: Iterable[dict[str, str]]) -> tuple[int, int]:
    """Returns (documents, characters). Writes to a .partial file first."""
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(path.name + ".partial")
    documents = chars = 0
    try:
        with partial.open("w", encoding="utf-8", newline="\n") as handle:
            for record in records:
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")
                documents += 1
                chars += len(record["text"])
    except BaseException:
        partial.unlink(missing_ok=True)
        raise
    partial.replace(path)
    return documents, chars


def source_name_for(api: str, dataset_id: str) -> str:
    """e.g. ('huggingface', 'wikimedia/wikipedia') -> 'hf-wikimedia-wikipedia'"""
    prefix = {"huggingface": "hf", "commonvoice": "cv"}.get(api, api)
    body = _SOURCE_NAME.sub("-", dataset_id.lower()).strip("-_")
    return f"{prefix}-{body}"[:63].rstrip("-_") or prefix


def check_label(label: str) -> str:
    if not _LABEL.match(label):
        raise ImportFailed("a label is a short code such as 'prs' (letters, digits, '-' or '_')")
    return label


def existing_source_names(config_dir: Path) -> set[str]:
    return {source.name for source in load_sources(config_dir)}


def add_file_source(
    config_dir: Path,
    *,
    name: str,
    label: str,
    path: Path,
    licence: str,
    note: str,
) -> Path:
    """Append the source, then reload the file; roll back if it no longer parses."""
    if name in existing_source_names(config_dir):
        raise ImportFailed(f"a source called {name!r} already exists; choose another name")
    local = config_dir / "sources.local.toml"
    before = local.read_text(encoding="utf-8") if local.exists() else None
    block = (
        f"\n# {_one_line(note)}\n"
        "[[source]]\n"
        f"name = {json.dumps(name)}\n"
        'kind = "file"\n'
        f"label = {json.dumps(check_label(label))}\n"
        f"urls = [{json.dumps(path.resolve().as_posix(), ensure_ascii=False)}]\n"
        f"licence = {json.dumps(_one_line(licence), ensure_ascii=False)}\n"
    )
    header = "# Your own sources. Gitignored: this list stays on your machine.\n"
    with local.open("a", encoding="utf-8", newline="\n") as handle:
        handle.write((header if before is None else "") + block)
    try:
        load_sources(config_dir)
    except ConfigError:
        if before is None:
            local.unlink()
        else:
            local.write_text(before, encoding="utf-8", newline="\n")
        raise
    return local


def _one_line(text: str) -> str:
    return " ".join(text.split())[:500]
