import json
import shutil

import duckdb
import numpy as np
import pandas as pd
import pytest

from mlagent.studio import Studio, clean_frame, page, profile, select, transform


@pytest.fixture
def sample():
    return pd.DataFrame({"name": [" A", "B", "B", "D", "E", "F", "G", "H"],
                         "cost": [1, 2, 2, 3, np.nan, 4, 999, np.inf],
                         "target": [1, 2, 2, 3, 4, 5, 6, 7]})


def test_quality_and_row_identity(sample):
    stats = profile(sample)
    assert (stats["duplicates"], stats["missing"]) == (1, 1)
    cost = stats["columns"][1]
    assert cost["outliers"] == cost["infinite"] == 1
    assert sum(cost["bars"]) == 6
    assert cost["median"] == 2.5
    json.dumps(stats, allow_nan=False)
    for mode, expected in [("duplicates", [2, 3]), ("missing", [5]), ("outliers", [7]), ("infinite", [8])]:
        rows = page(sample, dict(filter=mode, column="cost"))["rows"]
        assert [r[0] for r in rows] == expected
    assert page(sample, {"search": "b"})["total"] == 2
    assert page(sample, {"sort": "cost", "desc": True})["rows"][0][0] == 8
    assert page(pd.DataFrame({"n": range(52)}), {"offset": 50})["rows"] == [[51, "50"], [52, "51"]]


def test_transformations_do_not_mutate_source(sample):
    original = sample.copy()
    assert len(transform(sample, {"op": "deduplicate"})) == 7
    assert len(transform(sample, {"op": "drop_missing"})) == 7
    assert transform(sample, dict(op="fill", column="cost", value="3.4")).cost.iloc[4] == 3.4
    assert transform(sample, dict(op="trim", column="name")).name.iloc[0] == "A"
    assert "name" not in transform(sample, dict(op="drop", column="name"))
    with pytest.raises(ValueError):
        transform(sample, dict(op="rename", column="name", value="COST"))
    with pytest.raises(ValueError):
        clean_frame(sample.iloc[:, :0])
    pd.testing.assert_frame_equal(original, sample)


def test_sql_joins_and_restrictions(sample, tmp_path):
    other = pd.DataFrame({"name": ["B"], "value": [9]})
    out = select(sample, "select value, count(*) as n from data join other using(name) group by value;", other)
    assert out.to_dict("records") == [{"value": 9, "n": 2}]
    path = tmp_path / "external.csv"
    sample.to_csv(path)
    for sql in ["delete from data", "select 1; select 2", "set threads=4", "attach 'a.db'",
                f"select * from read_csv_auto('{path}')", "select * from other", "COPY data TO 'x.csv'"]:
        with pytest.raises((ValueError, duckdb.Error)):
            select(sample, sql)


@pytest.mark.parametrize("suffix", ["csv", "xlsx", "parquet"])
def test_snapshots_exact_preview_and_branching(tmp_path, sample, suffix):
    file = tmp_path / f"input.{suffix}"
    frame = sample.replace(np.inf, 9)
    {"csv": frame.to_csv, "xlsx": frame.to_excel, "parquet": frame.to_parquet}[suffix](file, index=False)
    studio = Studio(tmp_path / "library")
    src = studio.request(dict(action="import", source=str(file)))["meta"]
    file.unlink()
    def request(action, **kwargs):
        return studio.request(dict(action=action, id=src["id"], **kwargs))
    first = request("preview", recipe={"op": "deduplicate"})
    second = request("preview", recipe={"op": "sql", "sql": "select random() as x, target from data"})
    with pytest.raises(ValueError, match="expired"):
        request("save", token=first["token"])
    saved = request("save", token=second["token"])
    assert saved["page"] == second["page"]
    assert saved["meta"]["parent"] == src["id"]
    assert request("open")["stats"]["duplicates"] == 1
    third = request("save", token=request("preview", recipe={"op": "deduplicate"})["token"])
    assert third["meta"]["version"] == 3
    assert third["meta"]["parent"] == src["id"]
    assert len(Studio(tmp_path / "library").library()) == 3
    assert Studio(tmp_path / "different").library() == []
    assert len(pd.read_parquet(src["path"])) == 8
    with pytest.raises(ValueError):
        studio.load("../outside")
    matrix = request("correlation", columns=["target", "cost"])
    assert matrix[0][0] == 1 and matrix[0][1] == pytest.approx(matrix[1][0])


def test_refresh_local_source_preserves_old_rows(tmp_path):
    file = tmp_path / "input.csv"
    file.write_text("x,y\n1,2\n")
    studio = Studio(tmp_path / "library")
    first = studio.request(dict(action="import", source=str(file)))["meta"]
    file.write_text("x,y\n1,2\n3,4\n")
    fresh = studio.request(dict(action="refresh", id=first["id"]))
    assert fresh["meta"]["version"] == 2
    assert fresh["stats"]["rows"] == 2
    assert studio.load(first["id"])[2]["rows"] == 1
    # Deleting the first version leaves the refresh to the next one read from that file.
    shutil.rmtree(tmp_path / "library" / first["id"])
    studio = Studio(tmp_path / "library")
    third = studio.request(dict(action="refresh", id=fresh["meta"]["id"]))["meta"]
    assert third["version"] == 3 and third["parent"] == fresh["meta"]["id"]
    token = studio.request(dict(action="preview", id=third["id"], recipe={"op": "sql", "sql": "select x from data"}))["token"]
    derived = studio.request(dict(action="save", id=third["id"], token=token))["meta"]
    for meta in (fresh["meta"], third):
        shutil.rmtree(tmp_path / "library" / meta["id"])
    with pytest.raises(ValueError, match="Import the file again"):
        studio.request(dict(action="refresh", id=derived["id"]))
    with pytest.raises(ValueError, match="was deleted"):
        studio.load(third["id"])


def test_deleting_the_first_version_leaves_later_ones_working(tmp_path):
    file = tmp_path / "input.csv"
    file.write_text("x,y\n1,2\n1,2\n")
    studio = Studio(tmp_path / "library")
    def request(action, key, **kwargs):
        return studio.request(dict(action=action, id=key, **kwargs))
    first = studio.request(dict(action="import", source=str(file)))["meta"]["id"]
    second = request("refresh", first)["meta"]["id"]
    third = request("save", first, token=request("preview", first, recipe={"op": "deduplicate"})["token"])["meta"]["id"]
    shutil.move(tmp_path / "library" / first, tmp_path / "trash")
    with pytest.raises(ValueError, match="was deleted"):
        request("open", first)
    assert request("open", third)["stats"]["rows"] == 1
    assert request("refresh", third)["meta"]["version"] == 4
    shutil.rmtree(tmp_path / "library" / second)
    for m in studio.library():
        if m["recipe"]["op"] == "refresh":
            shutil.rmtree(tmp_path / "library" / m["id"])
    with pytest.raises(ValueError, match="Import the file again"):
        request("refresh", third)
    shutil.move(tmp_path / "trash", tmp_path / "library" / first)
    assert request("open", first)["stats"]["rows"] == 2


def test_version_diff_and_database_import(tmp_path, sample):
    studio = Studio(tmp_path / "studio")
    file = tmp_path / "shop.duckdb"
    with duckdb.connect(str(file)) as db:
        db.register("rows", sample.assign(cost=[1., 2, 2, 3, 4, 4, 5, 6]))
        db.execute("CREATE TABLE orders AS SELECT * FROM rows")
    first = studio.request(dict(action="connect", kind="duckdb", target=str(file), sql="SELECT * FROM orders"))["meta"]
    assert first["recipe"] == dict(op="import", source="db:duckdb", sql="SELECT * FROM orders") and first["rows"] == 8
    with pytest.raises(ValueError, match="read-only SELECT"):
        studio.request(dict(action="connect", kind="duckdb", target=str(file), sql="DROP TABLE orders"))
    with pytest.raises(ValueError, match="local files"):
        studio.request(dict(action="refresh", id=first["id"]))
    with pytest.raises(ValueError) as failed:
        studio.request(dict(action="connect", kind="duckdb", target=str(tmp_path / "secret-password.duckdb"), sql="SELECT 1"))
    assert "secret-password" not in str(failed.value)
    token = studio.request(dict(action="preview", id=first["id"], recipe=dict(
        op="sql", sql="SELECT name, cost * 100 AS cost, CAST(target AS VARCHAR) AS target, 1 AS extra FROM data WHERE cost > 1")))["token"]
    second = studio.request(dict(action="save", id=first["id"], token=token))["meta"]
    change = studio.request(dict(action="diff", id=second["id"], other=first["id"]))
    assert change["rows"] == [8, 7] and change["added"] == ["extra"] and change["removed"] == []
    assert change["retyped"][0]["name"] == "target" and change["changes"][0]["name"] == "cost"
    assert change["changes"][0]["shift"] > .8
    json.dumps(change, allow_nan=False)
