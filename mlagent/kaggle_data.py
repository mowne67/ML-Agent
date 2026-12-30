"""Kaggle datasets as a data source: `kaggle:owner/dataset` or `kaggle:owner/dataset/file.csv`.

Needs a Kaggle API token: KAGGLE_API_TOKEN in the environment or .env, ~/.kaggle/access_token,
or `uv run kaggle auth login`. Tables are downloaded once into ~/.cache/mlagent/kaggle/.
"""

from __future__ import annotations

import contextlib
import io
import re
import sys
from pathlib import Path

import pandas as pd

from . import tools

TABLES = (".csv", ".parquet", ".pq")
MAX_BYTES = 500 * 1024**2
CACHE = Path.home() / ".cache" / "mlagent" / "kaggle"
REF = re.compile(r"[\w-][\w.-]*/[\w-][\w.-]*")


def _quiet():
    """The kaggle package prints to stdout, which the GUI reads as JSON."""
    return contextlib.redirect_stdout(sys.stderr)


def _api():
    with contextlib.redirect_stdout(io.StringIO()):   # importing kaggle tries to log in and prints help
        from kaggle.api.kaggle_api_extended import KaggleApi
    with _quiet():
        api = KaggleApi()
        try:
            api.authenticate()
        except SystemExit:
            raise SystemExit(
                "Kaggle needs an API token. Create one at https://www.kaggle.com/settings/api and add "
                "KAGGLE_API_TOKEN=... to .env, or run `uv run kaggle auth login`."
            ) from None
    return api


def _check(ref: str) -> str:
    if not REF.fullmatch(ref):
        raise SystemExit(f"not a Kaggle dataset: {ref!r}; expected owner/dataset")
    return ref


def search(query: str) -> list[dict]:
    """The first page of datasets matching `query` that have CSV files and fit under MAX_BYTES."""
    with _quiet():
        found = _api().dataset_list(search=query, file_type="csv", max_size=str(MAX_BYTES)) or []
    return [{
        "ref": d.ref, "title": d.title, "subtitle": d.subtitle, "size": d.total_bytes,
        "license": d.license_name, "updated": d.last_updated.isoformat() if d.last_updated else None,
        "downloads": d.download_count, "votes": d.vote_count, "usability": d.usability_rating,
    } for d in found]


def tables(ref: str) -> list[dict]:
    """The CSV and Parquet files in a dataset, with their sizes in bytes."""
    _check(ref)
    api, out, token = _api(), [], None
    with _quiet():
        for _ in range(10):   # ponytail: stops at 1,000 files; image datasets rarely hide a table past that
            res = api.dataset_list_files(ref, page_token=token, page_size=100)
            if res.error_message:
                raise SystemExit(f"Kaggle: {res.error_message}")
            out += [{"name": f.name, "size": f.total_bytes} for f in res.files if f.name.lower().endswith(TABLES)]
            token = res.next_page_token
            if not token:
                break
    return out


def load(source: str, **how) -> pd.DataFrame:
    """A table, downloaded on first use. Without a file name the dataset must hold exactly one."""
    parts = source.removeprefix("kaggle:").split("/", 2)
    ref, name = _check("/".join(parts[:2])), (parts[2] if len(parts) == 3 else None)

    path = CACHE / ref / (name or "")
    if name and path.is_file() and path.resolve().is_relative_to(CACHE.resolve()):
        # ponytail: a cached table is never refreshed; delete ~/.cache/mlagent/kaggle to refetch
        return tools.load_data(path, **how)

    found = tables(ref)
    names = [f["name"] for f in found]
    if not found:
        raise SystemExit(f"{ref} has no CSV or Parquet files")
    if name is None:
        if len(found) > 1:
            raise SystemExit(f"{ref} has {len(found)} tables; name one, e.g. kaggle:{ref}/{names[0]}. "
                             f"Tables: {', '.join(names[:10])}{' …' if len(names) > 10 else ''}")
        name = names[0]
    if name not in names:
        raise SystemExit(f"{ref} has no table named {name}. Tables: {', '.join(names[:10])}")
    size = found[names.index(name)]["size"]
    if size > MAX_BYTES:
        raise SystemExit(f"{name} is {size / 1024**2:,.0f} MB; the limit is {MAX_BYTES // 1024**2} MB")

    path = CACHE / ref / name
    with _quiet():
        _api().dataset_download_file(ref, name, path=str(CACHE / ref), quiet=True, unzip=True)
    return tools.load_data(path, **how)
