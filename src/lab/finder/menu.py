"""The `shuru find` menu.

Deliberately just input() and print(): works over SSH, on Windows, and in tests,
which pass their own ask/say. q, Ctrl-C or Ctrl-D quits from anywhere.
"""

from __future__ import annotations

import contextlib
import getpass
import json
import os
import re
import textwrap
import time
import webbrowser
from collections.abc import Callable, Iterator, Mapping
from dataclasses import fields
from pathlib import Path
from typing import Any

from lab.config import ConfigError, Settings
from lab.finder import mozilla
from lab.finder.apis import ApiConfig
from lab.finder.client import ApiClient, ApiError
from lab.finder.importers import (
    MAX_ROWS,
    HfSplit,
    ImportFailed,
    Piece,
    add_file_source,
    check_label,
    cv_pieces,
    existing_source_names,
    hf_pieces,
    hf_splits,
    hf_text_columns,
    pack,
    source_name_for,
    write_jsonl,
)
from lab.finder.search import Hit, Page, Searcher
from lab.ingest.models import load_sources
from lab.timeutil import utc_now

OVERVIEW_PER_API = 5
CHOICES_SHOWN = 20
WIDTH = 88
LINE = "-" * WIDTH
SOURCE_NAME = re.compile(r"^[a-z0-9][a-z0-9_-]{0,62}$")


class Quit(Exception):
    """q / Ctrl-C / Ctrl-D."""


def short_list(text: str, keep: int = 6) -> str:
    """'a, b, c, ... (200 languages)' becomes 'a, b, c, d, e, f +194'."""
    items = [item.strip() for item in text.split(",") if item.strip()]
    if len(items) <= keep:
        return text
    return f"{', '.join(items[:keep])} +{len(items) - keep}"


def hit_lines(number: int, hit: Hit) -> list[str]:
    """Title on one line, the useful facts on the next."""
    facts = [short_list(hit.languages), hit.licence, hit.size, hit.task, hit.formats]
    detail = " · ".join(f for f in facts if f)
    return [f"{number:>4}  {hit.title[: WIDTH - 6]}", f"      {detail[: WIDTH - 6]}"]


def hit_details(hit: Hit) -> list[str]:
    lines = [hit.title, LINE]
    for label, value in (
        ("from", hit.api),
        ("id", hit.id),
        ("languages", short_list(hit.languages, 30)),
        ("licence", hit.licence or "(not stated: check the dataset page before using it)"),
        ("size", hit.size),
        ("type", hit.task),
        ("formats", hit.formats),
        ("updated", hit.updated),
        ("link", hit.link),
    ):
        if value:
            lines.append(f"{label + ':':<11}{value}")
    if hit.description:
        lines.append("")
        lines += textwrap.wrap(hit.description[:1500], WIDTH)
    return lines


def hit_from_json(data: Mapping[str, Any]) -> Hit:
    names = {f.name for f in fields(Hit)} - {"raw"}
    values: dict[str, Any] = {k: str(v) for k, v in data.items() if k in names}
    return Hit(**values)


class FinderMenu:
    def __init__(
        self,
        settings: Settings,
        apis: list[ApiConfig],
        client: ApiClient,
        *,
        env: Mapping[str, str] | None = None,
        ask: Callable[[str], str] = input,
        say: Callable[[str], None] = print,
        open_url: Callable[[str], object] = webbrowser.open,
        sleep: Callable[[float], None] = time.sleep,
        ask_secret: Callable[[str], str] = getpass.getpass,
    ) -> None:
        self.settings = settings
        self.apis = {api.name: api for api in apis}
        self.client = client
        self.env = os.environ if env is None else env
        self._ask_secret = ask_secret
        self.searcher = Searcher(client, self.env)
        self._ask = ask
        self.say = say
        self.open_url = open_url
        self.sleep = sleep
        self.selected = [api.name for api in apis if api.enabled]
        self.saved_path = settings.paths.dir("imports") / "saved-datasets.json"

    # --- small helpers ------------------------------------------------------------------

    def ask(self, prompt: str) -> str:
        try:
            answer = self._ask(prompt).strip()
        except (EOFError, KeyboardInterrupt):
            raise Quit from None
        if answer.lower() in ("q", "quit", "exit"):
            raise Quit
        return answer

    def ask_int(self, prompt: str, default: int, low: int, high: int) -> int:
        while True:
            answer = self.ask(f"{prompt} [{default:,}]: ").replace(",", "")
            if not answer:
                return default
            if answer.isdigit() and low <= int(answer) <= high:
                return int(answer)
            self.say(f"  a number from {low:,} to {high:,}, please")

    def choose(self, title: str, options: list[str], default: int | None = None) -> int | None:
        """Returns an index, or None for back. Typing text filters long lists."""
        shown = list(range(len(options)))
        while True:
            self.say(f"\n{title}")
            for index in shown[:CHOICES_SHOWN]:
                mark = "  (default)" if index == default else ""
                self.say(f"  {index + 1:>4}  {options[index]}{mark}")
            if len(shown) > CHOICES_SHOWN:
                self.say(
                    f"        ... and {len(shown) - CHOICES_SHOWN:,} more: type part of a name"
                )
            # Don't let Enter pick a default the user can't see.
            visible_default = default if default in shown[:CHOICES_SHOWN] else None
            hint = ", Enter for the default" if visible_default is not None else ""
            answer = self.ask(f"number, text to narrow the list, b = back{hint}: ")
            if not answer:
                if visible_default is not None:
                    return visible_default
                continue
            if answer.lower() == "b":
                return None
            if answer.isdigit() and 1 <= int(answer) <= len(options):
                return int(answer) - 1
            # An exact name wins outright: "20231101.fa" shouldn't also match ".fat".
            wanted = answer.lower()
            exact = [
                i
                for i, option in enumerate(options)
                if wanted in (option.lower(), option.lower().split(" / ")[0])
            ]
            if len(exact) == 1:
                return exact[0]
            narrowed = [i for i, option in enumerate(options) if wanted in option.lower()]
            if len(narrowed) == 1:
                return narrowed[0]
            if narrowed:
                shown = narrowed
                continue
            self.say(f"  nothing matches {answer!r}")
            shown = list(range(len(options)))

    # --- main menu ----------------------------------------------------------------------

    def run(self) -> int:
        with contextlib.suppress(Quit):
            self.main_menu()
        self.say("bye")
        return 0

    def main_menu(self) -> None:
        while True:
            self.say(f"\n{LINE}\nshuru find: search open dataset catalogues\n{LINE}")
            self.say(f"searching: {', '.join(self.selected) or '(no APIs selected)'}\n")
            self.say("  1  search")
            self.say("  2  choose which APIs to search")
            self.say("  3  show the configured APIs")
            self.say(f"  4  your saved datasets ({len(self.load_saved())})")
            state = "logged in" if self.mdc_key()[0] else "not logged in"
            self.say(f"  5  Mozilla Data Collective login ({state})")
            self.say("  q  quit")
            answer = self.ask("> ")
            if answer == "1":
                self.search_flow()
            elif answer == "2":
                self.choose_apis()
            elif answer == "3":
                self.show_apis()
            elif answer == "4":
                self.saved_flow()
            elif answer == "5":
                self.mozilla_login()
            elif answer:  # anything else is taken as search words
                self.search_flow(answer)

    def choose_apis(self) -> None:
        names = list(self.apis)
        while True:
            self.say("")
            for number, name in enumerate(names, start=1):
                mark = "x" if name in self.selected else " "
                self.say(f"  [{mark}] {number}  {name:<14}{self.apis[name].description}")
            answer = self.ask("numbers to switch on/off (e.g. 1 3), a = all, Enter = done: ")
            if not answer:
                return
            if answer.lower() == "a":
                self.selected = list(names)
                continue
            for token in answer.replace(",", " ").split():
                if token.isdigit() and 1 <= int(token) <= len(names):
                    name = names[int(token) - 1]
                    if name in self.selected:
                        self.selected.remove(name)
                    else:
                        self.selected.append(name)
            self.selected.sort(key=names.index)

    def show_apis(self) -> None:
        for api in self.apis.values():
            importer = f"import: {api.importer}" if api.importer else "import: open in browser"
            state = "" if api.enabled else "  (disabled)"
            self.say(f"\n{api.name}{state}\n  {api.description}\n  {api.url}\n  {importer}")
        self.say("\nTo add or change APIs, see config/dataset_apis.toml.")
        self.ask("Enter to go back: ")

    # --- searching ----------------------------------------------------------------------

    def search_flow(self, query: str = "") -> None:
        while True:
            if not query:
                query = self.ask("\nsearch for (b = back): ")
                if not query or query.lower() == "b":
                    return
            if not self.selected:
                self.say("no APIs are selected; choose some first (menu option 2)")
                return
            if self.overview(query) == "new":
                query = ""
                continue
            return

    def overview(self, query: str) -> str:
        """Top few results per API. Returns "new" if the user wants another search."""
        self.say(f"\nsearching {len(self.selected)} catalogue(s) for {query!r} ...")
        numbered: list[Hit] = []
        pages: dict[str, Page] = {}
        for name in self.selected:
            api = self.apis[name]
            try:
                page = self.searcher.search(api, query)
            except ApiError as exc:
                self.say(f"\n== {name}: failed ({exc})")
                continue
            pages[name] = page
            total = f"{page.total:,} results" if page.total is not None else "results"
            more = (
                " (more: type its name)"
                if page.has_next or len(page.hits) > OVERVIEW_PER_API
                else ""
            )
            self.say(f"\n== {name}: {total}{more}")
            if not page.hits:
                self.say("      nothing found")
            for hit in page.hits[:OVERVIEW_PER_API]:
                numbered.append(hit)
                for line in hit_lines(len(numbered), hit):
                    self.say(line)
        while True:
            answer = self.ask(
                "\nnumber = details, API name = all its results, w NAME = open the search "
                "on the website,\nn = new search, b = back: "
            )
            if answer.lower() == "b" or not answer:
                return "back"
            if answer.lower() == "n":
                return "new"
            if answer.isdigit() and 1 <= int(answer) <= len(numbered):
                self.details(numbered[int(answer) - 1])
            elif answer in pages:
                self.browse(self.apis[answer], query)
            elif answer.lower().startswith("w ") and answer[2:].strip() in self.apis:
                url = self.searcher.web_url(self.apis[answer[2:].strip()], query)
                if url:
                    self.open(url)
                else:
                    self.say("  that API has no web search configured")
            else:
                self.say("  not one of the choices")

    def browse(self, api: ApiConfig, query: str) -> None:
        number = 1
        while True:
            try:
                page = self.searcher.search(api, query, number)
            except ApiError as exc:
                self.say(f"  {api.name}: {exc}")
                return
            total = f" of {page.total:,}" if page.total is not None else ""
            self.say(f"\n== {api.name}: {query!r}, page {number}{total}")
            if not page.hits:
                self.say("      no results on this page")
            for index, hit in enumerate(page.hits, start=1):
                for line in hit_lines(index, hit):
                    self.say(line)
            options = ["number = details"]
            if page.has_next:
                options.append("n = next page")
            if number > 1:
                options.append("p = previous")
            answer = self.ask(f"\n{', '.join(options)}, b = back: ")
            if answer.lower() == "n" and page.has_next:
                number += 1
            elif answer.lower() == "p" and number > 1:
                number -= 1
            elif answer.isdigit() and 1 <= int(answer) <= len(page.hits):
                self.details(page.hits[int(answer) - 1])
            elif answer.lower() == "b" or not answer:
                return

    def details(self, hit: Hit) -> None:
        while True:
            self.say("")
            for line in hit_details(hit):
                self.say(line)
            api = self.apis.get(hit.api)
            saved = any(s.api == hit.api and s.id == hit.id for s in self.load_saved())
            self.say("")
            if hit.link:
                self.say("  o  open the dataset page in your browser")
            self.say("  u  remove from your saved list" if saved else "  s  save to your list")
            if api is not None and api.importer:
                if api.importer == "mozilla":
                    self.say("  i  download the dataset files (needs the Mozilla login)")
                else:
                    self.say("  i  import its text into the corpus")
            self.say("  b  back")
            answer = self.ask("> ").lower()
            if answer == "o" and hit.link:
                self.open(hit.link)
            elif answer == "s" and not saved:
                self.save(hit)
            elif answer == "u" and saved:
                self.unsave(hit)
            elif answer == "i" and api is not None and api.importer:
                self.import_flow(api, hit)
            elif answer in ("b", ""):
                return

    def open(self, url: str) -> None:
        self.say(f"  opening {url}")
        if not self.open_url(url):
            self.say("  (could not start a browser; copy the link above)")

    # --- saved list ---------------------------------------------------------------------

    def load_saved(self) -> list[Hit]:
        try:
            data = json.loads(self.saved_path.read_text(encoding="utf-8"))
        except (FileNotFoundError, ValueError):
            return []
        return [hit_from_json(item) for item in data if isinstance(item, dict)]

    def _write_saved(self, hits: list[Hit]) -> None:
        self.saved_path.parent.mkdir(parents=True, exist_ok=True)
        data = [hit.to_json() for hit in hits]
        self.saved_path.write_text(
            json.dumps(data, ensure_ascii=False, indent=1) + "\n", encoding="utf-8"
        )

    def save(self, hit: Hit) -> None:
        self._write_saved([*self.load_saved(), hit])
        self.say(f"  saved to {self.saved_path}")

    def unsave(self, hit: Hit) -> None:
        self._write_saved([s for s in self.load_saved() if (s.api, s.id) != (hit.api, hit.id)])
        self.say("  removed")

    def saved_flow(self) -> None:
        while True:
            saved = self.load_saved()
            self.say(f"\nyour saved datasets ({len(saved)})")
            if not saved:
                self.say("      none yet: open a search result and press s")
                self.ask("Enter to go back: ")
                return
            for index, hit in enumerate(saved, start=1):
                lines = hit_lines(index, hit)
                self.say(f"{lines[0]}  [{hit.api}]")
                self.say(lines[1])
            answer = self.ask("\nnumber = details, b = back: ")
            if answer.isdigit() and 1 <= int(answer) <= len(saved):
                self.details(saved[int(answer) - 1])
            else:
                return

    # --- importing ----------------------------------------------------------------------

    def import_flow(self, api: ApiConfig, hit: Hit) -> None:
        self.say(
            "\nBefore importing: read the dataset's terms (docs/data-ethics.md). The licence "
            "is stored\nwith the source and travels with every export."
        )
        try:
            if api.importer == "huggingface":
                self._import_hf(api, hit)
            elif api.importer == "commonvoice":
                self._import_cv(hit)
            elif api.importer == "mozilla":
                self._download_mdc(hit)
        except (ImportFailed, ApiError, ConfigError, mozilla.MozillaError) as exc:
            self.say(f"\n  import stopped: {exc}")

    # --- Mozilla Data Collective ----------------------------------------------------------

    def mdc_key(self) -> tuple[str, str]:
        return mozilla.stored_key(self.settings.paths.root, self.env)

    def mozilla_login(self) -> None:

        key, where = self.mdc_key()
        if key:
            self.say(f"\nlogged in to Mozilla Data Collective (key from {where})")
            self.say("  c  check that the key still works")
            self.say("  l  log out (forget the saved key)")
            self.say("  b  back")
            answer = self.ask("> ").lower()
            if answer == "c":
                try:
                    mozilla.check_key(self.client, key)
                    self.say("  the key works")
                except mozilla.MozillaError as exc:
                    self.say(f"  {exc}")
            elif answer == "l":
                if mozilla.forget_key(self.settings.paths.root):
                    self.say("  saved key removed")
                if self.env.get(mozilla.ENV_KEY):
                    self.say(f"  ({mozilla.ENV_KEY} is still set in your environment or .env)")
            return
        self.say(
            "\nMozilla Data Collective uses an API key.\n"
            f"  no account yet?   create one at {mozilla.SIGN_UP_PAGE}\n"
            f"  get your key at   {mozilla.CREDENTIALS_PAGE}\n"
            "The key is not shown while you paste it. Type o to open the key page in "
            "your browser.\n"
        )
        while True:
            try:
                pasted = self._ask_secret("API key (o = open the key page, Enter = cancel): ")
            except (EOFError, KeyboardInterrupt):
                raise Quit from None
            if not pasted.strip():
                return
            if pasted.strip().lower() == "o":
                self.open(mozilla.CREDENTIALS_PAGE)
                continue
            try:
                key = mozilla.clean_key(pasted)
                self.say("  checking the key with the API ...")
                mozilla.check_key(self.client, key)
            except mozilla.MozillaError as exc:
                self.say(f"  {exc}")
                continue
            path = mozilla.save_key(self.settings.paths.root, key)
            self.say(f"  logged in. The key is saved in {path} (outside the repository).")
            return

    def _download_mdc(self, hit: Hit) -> None:
        key, _ = self.mdc_key()
        if not key:
            self.say("\nDownloading needs the Mozilla login.")
            self.mozilla_login()
            key, _ = self.mdc_key()
            if not key:
                return
        size = f" ({hit.size})" if hit.size else ""
        self.say(
            f"\nThis downloads the dataset file{size} into "
            f"{self.settings.paths.dir('imports')}.\n"
            "It counts towards your daily download limit. You must have accepted the "
            "dataset's terms\non its web page first (Download, then 'API / Python access')."
        )
        answer = self.ask("d = download, o = open the page to accept the terms, b = back: ")
        if answer.lower() == "o" and hit.link:
            self.open(hit.link)
            answer = self.ask("after accepting: d = download, b = back: ")
        if answer.lower() != "d":
            return

        def progress(done: int, total: int) -> None:
            share = f" of {total / 1e6:,.0f} MB ({done / total:.0%})" if total else ""
            self.say(f"  {done / 1e6:,.0f} MB{share}")

        result = mozilla.download(
            self.client, key, hit.id, self.settings.paths.dir("imports"), progress=progress
        )
        check = {True: "checksum matches", False: "CHECKSUM DOES NOT MATCH", None: "no checksum"}
        self.say(
            f"\n  saved {result.path} ({result.size / 1e6:,.1f} MB, "
            f"{check[result.checksum_ok]})\n"
            '  Unpack it, turn the text into JSON Lines (one {"text": ...} per line) and '
            'add it as a\n  kind = "file" source (see config/sources.toml). Licence: '
            f"{hit.licence or 'see the dataset page'}"
        )

    def _common_questions(self, hit: Hit, default_rows: int) -> tuple[str, str, str, int]:

        licence = hit.licence
        while not licence:
            licence = self.ask("the licence is not stated; type the dataset's terms: ")
        if hit.licence:
            fuller = self.ask(f"licence: {licence}  (Enter = keep, or type a fuller note): ")
            licence = fuller or licence
        labels = sorted({s.label for s in load_sources(self.settings.config_dir)})
        hint = f" (in use: {', '.join(labels)})" if labels else ""
        while True:
            label = self.ask(f"label for this text, e.g. prs{hint}: ")
            try:
                check_label(label)
                break
            except ImportFailed as exc:
                self.say(f"  {exc}")
        taken = existing_source_names(self.settings.config_dir)
        name = source_name_for(hit.api, hit.id)
        while True:
            typed = self.ask(f"name for the new source [{name}]: ")
            candidate = typed or name
            if candidate in taken:
                self.say(f"  {candidate!r} is already a source; choose another name")
                continue
            if not SOURCE_NAME.match(candidate):
                self.say("  lower-case letters, digits, '-' or '_' only (at most 63)")
                continue
            name = candidate
            break
        rows = self.ask_int("how many rows/sentences at most", default_rows, 1, MAX_ROWS)
        return licence, label, name, rows

    def _import_hf(self, api: ApiConfig, hit: Hit) -> None:
        headers = {
            k: v for k, v in api.resolved_headers(self.env).items() if k.lower() == "authorization"
        }
        self.say(f"\nasking the dataset viewer about {hit.id} ...")
        splits = hf_splits(self.client, hit.id, headers)
        labels = [f"{s.config} / {s.split}" for s in splits]
        default = next((i for i, s in enumerate(splits) if s.split == "train"), 0)
        chosen = self.choose("config / split:", labels, default)
        if chosen is None:
            return
        split: HfSplit = splits[chosen]
        columns, total = hf_text_columns(self.client, hit.id, split, headers)
        if not columns:
            raise ImportFailed("this split has no text columns (audio or images only?)")
        default_col = columns.index("text") if "text" in columns else 0
        col_index = self.choose("which column holds the text?", columns, default_col)
        if col_index is None:
            return
        if total is not None:
            self.say(f"  the split has {total:,} rows")
        licence, label, name, rows = self._common_questions(hit, min(total or 5000, 5000))
        pieces = hf_pieces(
            self.client,
            hit.id,
            split,
            columns[col_index],
            rows,
            headers,
            pause_s=max(self.settings.http.default_delay_s / 2, 0.5),
            progress=self.say,
            sleep=self.sleep,
        )
        self._finish(hit, pieces, licence, label, name)

    def _import_cv(self, hit: Hit) -> None:
        licence, label, name, rows = self._common_questions(hit, 20_000)
        pieces = cv_pieces(
            self.client,
            hit.id,
            rows,
            pause_s=max(self.settings.http.default_delay_s / 2, 0.5),
            progress=self.say,
            sleep=self.sleep,
        )
        self._finish(hit, pieces, licence, label, name)

    def _finish(
        self, hit: Hit, pieces: Iterator[Piece], licence: str, label: str, name: str
    ) -> None:
        counted: list[int] = [0]

        def counting(items: Iterator[Piece]) -> Iterator[Piece]:
            for piece in items:
                counted[0] += 1
                yield piece

        path: Path = self.settings.paths.dir("imports") / f"{name}.jsonl"
        self.say(f"\nimporting into {path} ...")
        documents, chars = write_jsonl(path, pack(counting(pieces), self.settings.clean.min_chars))
        if not documents:
            path.unlink(missing_ok=True)
            raise ImportFailed("no text came back")
        note = f"added by `shuru find` on {utc_now()[:10]} from {hit.api}: {hit.link or hit.id}"
        local = add_file_source(
            self.settings.config_dir, name=name, label=label, path=path, licence=licence, note=note
        )
        self.say(
            f"\n  {counted[0]:,} rows packed into {documents:,} documents ({chars:,} characters)"
            f"\n  source {name!r} added to {local}"
            f"\n\n  next: uv run shuru ingest --source {name}"
        )
