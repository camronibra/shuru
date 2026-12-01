"""shuru find: API config, searching, paging, importing and the menu. No network:
every API answer comes from an httpx.MockTransport."""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Callable
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

import httpx
import pytest

from lab.config import REPO_ROOT, ConfigError, Settings
from lab.finder import mozilla
from lab.finder.apis import ApiConfig, load_apis, parse_apis
from lab.finder.client import ApiClient, ApiError
from lab.finder.importers import (
    ImportFailed,
    Piece,
    add_file_source,
    cv_sentence_files,
    pack,
    source_name_for,
)
from lab.finder.menu import FinderMenu
from lab.finder.search import Searcher, clean, resolve, to_hit
from lab.ingest.job import run_ingest
from lab.ingest.models import load_sources
from lab.runs import run

Handler = Callable[[httpx.Request], httpx.Response]

PERSIAN = "این یک جمله فارسی برای آزمایش است و باید به اندازه کافی بلند باشد. "


def client_for(settings: Settings, handler: Handler, **kwargs: int) -> ApiClient:
    return ApiClient(settings.http, transport=httpx.MockTransport(handler), **kwargs)


def api(**overrides: object) -> ApiConfig:
    raw: dict[str, object] = {
        "name": "test",
        "url": "https://api.test/search?q={query}&page={page}",
        "results": "items",
        "total": "total",
        "page_size": 2,
        "fields": {"id": "id", "title": "name", "licence": "lic", "link": "https://d.test/{id}"},
    }
    raw.update(overrides)
    return parse_apis({"api": [raw]}, "test")[0]


# --- configuration ----------------------------------------------------------------------


def test_the_shipped_api_config_loads() -> None:
    names = [a.name for a in load_apis(REPO_ROOT / "config")]
    assert {"huggingface", "hf-language", "mozilla", "commonvoice", "zenodo"} <= set(names)


def test_bad_api_blocks_are_all_reported() -> None:
    with pytest.raises(ConfigError) as error:
        parse_apis(
            {
                "api": [
                    {"name": "a", "url": "https://x.test/?page={page}", "fields": {"id": "id"}},
                    {"name": "b", "url": "ftp://x/{query}", "pagination": "sideways"},
                    {"name": "c", "url": "https://x.test/{query}/{bogus}", "fields": {"oops": "x"}},
                ]
            },
            "test",
        )
    message = str(error.value)
    assert "url needs {query}" in message
    assert "http(s) URL" in message and "pagination must be one of" in message
    assert "unknown placeholders ['bogus']" in message and "unknown field 'oops'" in message


def test_a_local_file_replaces_a_committed_api(tmp_path: Path) -> None:
    block = '[[api]]\nname = "x"\nurl = "https://{}.test/?q={{query}}&page={{page}}"\n'
    block += '[api.fields]\nid = "id"\n'
    (tmp_path / "dataset_apis.toml").write_text(block.format("old"), encoding="utf-8")
    (tmp_path / "dataset_apis.local.toml").write_text(block.format("new"), encoding="utf-8")
    assert [a.url for a in load_apis(tmp_path)] == ["https://new.test/?q={query}&page={page}"]


def test_a_header_is_sent_only_when_its_variable_is_set() -> None:
    a = api(headers={"Authorization": "Bearer {env:TOKEN}", "X-Fixed": "1"})
    assert a.resolved_headers({}) == {"X-Fixed": "1"}
    assert a.resolved_headers({"TOKEN": "abc"})["Authorization"] == "Bearer abc"


# --- mapping results --------------------------------------------------------------------


def test_field_specs_paths_fallbacks_templates_and_fixed_text() -> None:
    item = {"id": "org/set", "card": {"license": "", "alt": "mit"}, "langs": ["fa", "prs"]}
    assert resolve(item, "card.license|card.alt") == "mit"
    assert resolve(item, "langs") == "fa, prs"
    assert resolve(item, "langs.1") == "prs"
    assert resolve(item, "https://h.test/{id}") == "https://h.test/org/set"
    assert resolve(item, "=CC0-1.0") == "CC0-1.0"
    assert resolve(item, "missing.path") == ""


def test_untrusted_text_cannot_move_the_cursor_or_hide_behind_bidi_controls() -> None:
    assert clean("<b>Dari</b> &amp; \x1b[2Jcorpus‮\x07") == "Dari & [2Jcorpus"
    hit = to_hit(api(), {"id": "1", "name": "x", "lic": "", "link": "javascript:alert(1)"})
    assert hit.link == "https://d.test/1"
    bad = api(fields={"id": "id", "link": "link"})
    assert to_hit(bad, {"id": "1", "link": "javascript:alert(1)"}).link == ""


# --- searching and paging ---------------------------------------------------------------


def test_page_numbers_and_totals(settings: Settings) -> None:
    seen: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        query = parse_qs(urlsplit(str(request.url)).query)
        seen.append(query["q"][0] + "/" + query["page"][0])
        page = int(query["page"][0])
        numbers = [i for i in (page * 2 - 1, page * 2) if i <= 3]  # 3 results in all
        items = [{"id": str(i), "name": f"set {i}"} for i in numbers]
        return httpx.Response(200, json={"items": items, "total": 3})

    with client_for(settings, handler) as client:
        searcher = Searcher(client, {})
        first = searcher.search(api(), "dari corpus")
        second = searcher.search(api(), "dari corpus", 2)
    assert [h.title for h in first.hits] == ["set 1", "set 2"] and first.has_next
    assert [h.id for h in second.hits] == ["3"] and not second.has_next
    assert seen == ["dari corpus/1", "dari corpus/2"]  # the query is URL-encoded and decoded


def test_link_header_paging_goes_forward_and_back(settings: Settings) -> None:
    calls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(str(request.url))
        if "cursor=2" in str(request.url):
            return httpx.Response(200, json=[{"id": "b"}])
        link = '<https://hub.test/api?search=x&cursor=2>; rel="next"'
        return httpx.Response(200, json=[{"id": "a"}], headers={"Link": link})

    hub = api(url="https://hub.test/api?search={query}", pagination="link", results="", total="")
    with client_for(settings, handler) as client:
        searcher = Searcher(client, {})
        assert searcher.search(hub, "x", 1).has_next
        assert searcher.search(hub, "x", 2).hits[0].id == "b"
        assert searcher.search(hub, "x", 1).hits[0].id == "a"  # back to page 1
        with pytest.raises(ApiError):
            searcher.search(hub, "y", 3)  # cannot jump ahead without the cursors
    assert calls[1].endswith("cursor=2")


def test_local_lists_are_downloaded_once_and_filtered(settings: Settings) -> None:
    calls = 0
    languages = [
        {"name": "prs", "english_name": "Dari"},
        {"name": "dar", "english_name": "Dargwa"},
        {"name": "fa", "english_name": "Persian"},
    ]

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(200, json=languages)

    cv = api(
        url="https://cv.test/languages",
        pagination="local",
        results="",
        total="",
        fields={"id": "name", "title": "english_name"},
    )
    with client_for(settings, handler) as client:
        searcher = Searcher(client, {})
        assert [h.title for h in searcher.search(cv, "dari").hits] == ["Dari"]
        assert [h.id for h in searcher.search(cv, "Persian").hits] == ["fa"]
    assert calls == 1


def test_errors_and_oversized_answers_become_api_errors(settings: Settings) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if "big" in str(request.url):
            return httpx.Response(200, content=b"x" * 5000)
        return httpx.Response(403)

    with client_for(settings, handler, max_bytes=1000) as client:
        with pytest.raises(ApiError, match="access refused"):
            client.get("https://api.test/gated")
        with pytest.raises(ApiError, match="larger than"):
            client.get("https://api.test/big")
        with pytest.raises(ApiError, match="http"):
            client.get("file:///etc/passwd")


# --- importing --------------------------------------------------------------------------


def test_short_pieces_are_packed_and_long_ones_stay_alone() -> None:
    pieces = [Piece("a" * 40, f"u#{i}") for i in range(5)] + [Piece("b" * 300, "u#9", "T")]
    records = list(pack(pieces, min_chars=100))
    assert [len(r["text"]) for r in records] == [40 * 3 + 2, 40 * 2 + 1, 300]
    assert records[0]["url"] == "u#0..2" and records[2] == {
        "text": "b" * 300,
        "url": "u#9",
        "title": "T",
    }


def test_source_names_are_valid() -> None:
    assert source_name_for("huggingface", "Org/My.Data Set") == "hf-org-my-data-set"
    assert source_name_for("commonvoice", "fa") == "cv-fa"


def test_add_file_source_writes_a_loadable_source_and_rolls_back(tmp_path: Path) -> None:
    data = tmp_path / "x.jsonl"
    add_file_source(tmp_path, name="cv-fa", label="pes", path=data, licence='CC0 "x"', note="n")
    (source,) = load_sources(tmp_path)
    assert (source.kind, source.label, source.licence) == ("file", "pes", 'CC0 "x"')
    before = (tmp_path / "sources.local.toml").read_text(encoding="utf-8")
    with pytest.raises(ImportFailed, match="already exists"):
        add_file_source(tmp_path, name="cv-fa", label="pes", path=data, licence="", note="")
    with pytest.raises(ImportFailed, match="label"):
        add_file_source(tmp_path, name="other", label="bad label!", path=data, licence="", note="")
    assert (tmp_path / "sources.local.toml").read_text(encoding="utf-8") == before


def test_common_voice_without_public_sentences_says_where_to_look(settings: Settings) -> None:
    with client_for(settings, lambda request: httpx.Response(404)) as client:
        with pytest.raises(ImportFailed, match="Mozilla Data Collective"):
            cv_sentence_files(client, "prs")
        with pytest.raises(ImportFailed, match="not a Common Voice locale"):
            cv_sentence_files(client, "../../etc")


def hub_handler(request: httpx.Request) -> httpx.Response:
    """A tiny Hugging Face: search, dataset viewer splits and rows."""
    url = urlsplit(str(request.url))
    query = parse_qs(url.query)
    if url.netloc == "hub.test":
        return httpx.Response(
            200,
            json=[{"id": "org/fa-news", "cardData": {"license": "cc-by-4.0", "language": ["fa"]}}],
        )
    if url.path == "/splits":
        splits = [
            {"config": c, "split": "train"} for c in ("20231101.fa", "20231101.fat", "20231101.ab")
        ]
        return httpx.Response(200, json={"splits": splits})
    assert url.path == "/rows" and query["config"] == ["20231101.fa"]
    offset, length = int(query["offset"][0]), int(query["length"][0])
    rows = [
        {"row_idx": i, "row": {"title": f"t{i}", "text": PERSIAN * 4}}
        for i in range(offset, min(offset + length, 130))
    ]
    features = [
        {"name": "title", "type": {"dtype": "string", "_type": "Value"}},
        {"name": "text", "type": {"dtype": "string", "_type": "Value"}},
        {"name": "n", "type": {"dtype": "int64", "_type": "Value"}},
    ]
    return httpx.Response(200, json={"features": features, "rows": rows, "num_rows_total": 130})


def test_menu_search_save_and_import_end_to_end(
    settings: Settings, conn: sqlite3.Connection, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("lab.finder.importers.HF_VIEWER", "https://viewer.test")
    hub = api(
        name="huggingface",
        url="https://hub.test/api?search={query}",
        pagination="link",
        results="",
        total="",
        importer="huggingface",
        fields={"id": "id", "licence": "cardData.license", "languages": "cardData.language"},
    )
    keys = iter(
        [
            "fa news",  # search words typed at the main menu
            "1",  # first result
            "s",  # save it
            "i",  # import
            "20231101.fa",  # exact config name, not also 20231101.fat
            "",  # column: the default, "text"
            "",  # keep the licence
            "pes",  # label
            "",  # default source name
            "120",  # rows
            "b",
            "b",
            "q",
        ]
    )
    output: list[str] = []
    with client_for(settings, hub_handler) as client:
        menu = FinderMenu(
            settings,
            [hub],
            client,
            env={},
            ask=lambda prompt: next(keys),
            say=output.append,
            sleep=lambda s: None,
        )
        assert menu.run() == 0

    text = "\n".join(output)
    assert "120 rows packed into 120 documents" in text
    assert [h.id for h in menu.load_saved()] == ["org/fa-news"]
    (source,) = load_sources(settings.config_dir)
    assert (source.name, source.kind, source.licence) == ("hf-org-fa-news", "file", "cc-by-4.0")
    records = [json.loads(line) for line in Path(source.urls[0]).read_text("utf-8").splitlines()]
    assert len(records) == 120 and records[0]["title"] == "t0"
    assert records[0]["url"].endswith("#20231101.fa/train/0")

    # The new source is an ordinary file source: ingest stores it.
    with run(conn, "ingest") as current:
        run_ingest(settings, [source], conn, current)
    assert conn.execute("SELECT COUNT(*) FROM documents").fetchone()[0] >= 1


def test_choose_needs_the_default_on_screen(settings: Settings) -> None:
    answers = iter(["fat", "", "zz", "b"])
    output: list[str] = []
    with client_for(settings, lambda r: httpx.Response(200)) as client:
        menu = FinderMenu(
            settings, [], client, env={}, ask=lambda p: next(answers), say=output.append
        )
        options = ["a / train", "b / train"] + [f"fat{i} / train" for i in range(3)]
        # "fat" narrows to three; Enter does not silently pick the hidden default "a".
        assert menu.choose("pick", options, default=0) is None
    assert "nothing matches 'zz'" in "\n".join(output)


# --- Mozilla Data Collective login and download ----------------------------------------

FILE_BYTES = b"dari corpus archive " * 1000


def mdc_handler(seen: list[httpx.Request]) -> Handler:
    """A tiny Mozilla Data Collective: key check, download link, storage."""
    import hashlib

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        url = urlsplit(str(request.url))
        if url.netloc == "storage.test":
            return httpx.Response(200, content=FILE_BYTES)
        if request.headers.get("authorization") != "Bearer good-key":
            return httpx.Response(401, json={"error": "Authentication required"})
        if "shuru-key-check" in url.path:
            return httpx.Response(404, json={"error": "not found"})
        if "needs-terms" in url.path:
            return httpx.Response(403, json={"error": "terms"})
        return httpx.Response(
            200,
            json={
                "downloadUrl": "https://storage.test/x.tar.gz?X-Amz-Signature=abc",
                "sizeBytes": str(len(FILE_BYTES)),
                "filename": "../../evil name.tar.gz",
                "checksum": hashlib.sha256(FILE_BYTES).hexdigest(),
            },
        )

    return handler


def test_mozilla_login_opens_the_key_page_checks_and_saves_the_key(settings: Settings) -> None:
    seen: list[httpx.Request] = []
    opened: list[str] = []
    keys = iter(["5", "5", "l", "q"])
    secrets = iter(["o", "not a key", "Bearer wrong-key", "  'good-key'  "])
    output: list[str] = []
    with client_for(settings, mdc_handler(seen)) as client:
        menu = FinderMenu(
            settings,
            [],
            client,
            env={},
            ask=lambda prompt: next(keys),
            ask_secret=lambda prompt: next(secrets),
            say=output.append,
            open_url=opened.append,
        )
        menu.run()
    text = "\n".join(output)
    assert opened == ["https://mozilladatacollective.com/profile/credentials"]
    assert "https://mozilladatacollective.com/auth/signup" in text  # for new users
    assert "does not look like an API key" in text and "did not accept this key" in text
    assert "logged in. The key is saved" in text and "saved key removed" in text
    assert not mozilla.credentials_file(settings.paths.root).exists()  # logged out again


def test_mozilla_key_from_the_environment_wins(settings: Settings) -> None:
    mozilla.save_key(settings.paths.root, "from-file")
    assert mozilla.stored_key(settings.paths.root, {})[0] == "from-file"
    assert mozilla.stored_key(settings.paths.root, {"MDC_API_KEY": "from-env"})[0] == "from-env"


def test_mozilla_download_uses_the_key_only_for_the_api(settings: Settings) -> None:
    seen: list[httpx.Request] = []
    folder = settings.paths.dir("imports")
    with client_for(settings, mdc_handler(seen)) as client:
        result = mozilla.download(client, "good-key", "cmobui7g400cbmd07kmfe7oj4", folder)
        with pytest.raises(mozilla.MozillaError, match="accept the terms"):
            mozilla.download(client, "good-key", "needs-terms", folder)
        with pytest.raises(mozilla.MozillaError, match="not a dataset id"):
            mozilla.download(client, "good-key", "../secrets", folder)
    assert result.path.parent == folder and result.path.name == "evil_name.tar.gz"
    assert result.path.read_bytes() == FILE_BYTES and result.checksum_ok is True
    storage = [r for r in seen if r.url.host == "storage.test"]
    assert storage and "authorization" not in storage[0].headers
