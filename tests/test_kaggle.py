"""Kaggle source, offline: a fake client stands in for the network."""

from __future__ import annotations

import json
import sys
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from mlagent import cli, kaggle_data


class FakeKaggle:
    def __init__(self, files):
        self.files = files
        self.downloads = []

    def dataset_list_files(self, ref, page_token=None, page_size=20):
        files = [SimpleNamespace(name=n, total_bytes=s) for n, s in self.files.items()]
        return SimpleNamespace(error_message="", next_page_token="", files=files)

    def dataset_download_file(self, ref, name, path, quiet, unzip):
        print("Dataset URL: https://www.kaggle.com/datasets/" + ref)   # the real client prints too
        self.downloads.append(name)
        out = Path(path) / name
        out.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame({"x": [1, 2, 3], "y": [0, 1, 0]}).to_csv(out, index=False)

    def dataset_list(self, **kw):
        return [SimpleNamespace(ref="a/heart", title="Heart", subtitle=None, total_bytes=1234, license_name="CC0",
                                last_updated=datetime(2026, 1, 2), download_count=5, vote_count=2, usability_rating=0.9)]


@pytest.fixture
def fake(monkeypatch, tmp_path):
    def install(files):
        client = FakeKaggle(files)
        monkeypatch.setattr(kaggle_data, "_api", lambda: client)
        monkeypatch.setattr(kaggle_data, "CACHE", tmp_path)
        return client
    return install


def test_single_table_downloads_once_and_keeps_stdout_clean(fake, capsys):
    client = fake({"data/heart.csv": 100, "README.md": 10})
    assert list(cli.load_frame("kaggle:a/heart").columns) == ["x", "y"]
    assert list(cli.load_frame("kaggle:a/heart/data/heart.csv").columns) == ["x", "y"]
    assert client.downloads == ["data/heart.csv"], "the second load must come from the cache"
    assert capsys.readouterr().out == "", "stdout is the GUI's JSON channel"


@pytest.mark.parametrize("source, message", [
    ("kaggle:a/b", "has 2 tables"),
    ("kaggle:a/b/missing.csv", "no table named"),
    ("kaggle:a/b/huge.csv", "the limit is"),
    ("kaggle:a/b/../../../../etc/x.csv", "no table named"),
    ("kaggle:../b", "not a Kaggle dataset"),
])
def test_bad_choices_stop_before_any_download(fake, source, message):
    client = fake({"one.csv": 10, "huge.csv": kaggle_data.MAX_BYTES + 1})
    with pytest.raises(SystemExit, match=message):
        cli.load_frame(source)
    assert client.downloads == []


def test_cli_prints_json_for_the_gui(fake, capsys):
    fake({"one.csv": 10, "pics/a.png": 5, "two.parquet": 20})
    cli.main(["kaggle", "search", "heart"])
    assert json.loads(capsys.readouterr().out)[0] == {
        "ref": "a/heart", "title": "Heart", "subtitle": None, "size": 1234, "license": "CC0",
        "updated": "2026-01-02T00:00:00", "downloads": 5, "votes": 2, "usability": 0.9,
    }
    cli.main(["kaggle", "tables", "a/b"])
    assert [t["name"] for t in json.loads(capsys.readouterr().out)] == ["one.csv", "two.parquet"]
