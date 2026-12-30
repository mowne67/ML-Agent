"""Ordinary files that are not tidy: other separators and encodings, blank answers, rare classes,
counts that look like classes, and series with holes in them."""
import json

import numpy as np
import pandas as pd
import pytest

from mlagent import RunConfig, cli, run, tools
from mlagent.analysis import analyze
from mlagent.evaluation import Evaluation
from mlagent.planner import FakePlanner
from mlagent.reproduce import reproduce

TABLE = pd.DataFrame({"city": ["Köln", "München", "Zürich, West"], "price": [1234.5, -0.25, 12.0], "n": [1, 2, 3]})


@pytest.mark.parametrize("sep", [",", ";", "\t", "|"])
@pytest.mark.parametrize("encoding", ["utf-8", "utf-8-sig", "cp1252", "utf-16"])
def test_csv_separators_and_encodings(tmp_path, sep, encoding):
    TABLE.to_csv(tmp_path / "t.csv", sep=sep, encoding=encoding, index=False)
    pd.testing.assert_frame_equal(tools.load_data(tmp_path / "t.csv"), TABLE)


def test_decimal_commas_become_numbers_and_nothing_else_does(tmp_path):
    (tmp_path / "t.csv").write_text("price;size;when;code\n1.234,50;1,5;01.02.2025;1,2,3\n-7;;02.02.2025;4\n1.000;2;03.02.2025;5\n")
    frame = tools.load_data(tmp_path / "t.csv")
    assert frame.price.tolist() == [1234.5, -7, 1000]
    assert frame["size"].tolist()[::2] == [1.5, 2] and np.isnan(frame["size"][1])
    assert frame.when.tolist()[0] == "01.02.2025" and frame.code.tolist()[0] == "1,2,3"
    # With commas between the fields, a quoted 1,5 stays the text it has always been.
    (tmp_path / "c.csv").write_text('a;b,c\n"1,5",2\n"2,5",3\n')
    assert tools.load_data(tmp_path / "c.csv")["a;b"].tolist() == ["1,5", "2,5"]


def visits(n=300):
    rng = np.random.default_rng(0)
    x = rng.normal(size=n)
    return pd.DataFrame({"x": x, "noise": rng.normal(size=n), "visits": rng.poisson(np.exp(.8 + .5 * x)).clip(0, 15)})


def test_blank_targets_are_left_out_and_rows_keep_their_place(tmp_path, capsys):
    frame = visits().assign(visits=lambda f: f.visits.clip(0, 2).mask(f.index % 10 == 0))
    frame.to_csv(tmp_path / "t.csv", index=False)
    out = tmp_path / "run"
    assert cli.main(["run", str(tmp_path / "t.csv"), "--target", "visits", "--planner", "fake", "--folds", "3",
                     "--max-experiments", "2", "--out", str(out)]) == 0
    assert "left out: 30 rows" in capsys.readouterr().out
    record = json.loads((out / "run.json").read_text())
    assert record["profile"]["blank_targets"] == 30 and record["profile"]["n_rows"] + record["holdout"]["rows"] == 270
    assert sorted(record["profile"]["classes"]) == [0, 1, 2]   # whole numbers again, not 0.0
    assert "30 rows had no value to predict" in (out / "report.html").read_text()
    saved = pd.read_parquet(out / f"oof-{record['winner']['id']}.parquet")
    source = Evaluation(out).source.visits
    np.testing.assert_array_equal(source[saved.row - 1], saved.actual)
    assert reproduce(out, out=tmp_path / "again")["comparison"]["status"] == "matched"
    with pytest.raises(ValueError, match="is empty"):
        run(frame.assign(visits=np.nan), RunConfig(target="visits"), FakePlanner(), tmp_path / "empty")


@pytest.mark.parametrize("metric", ["accuracy", "neg_log_loss"])
def test_a_class_with_one_row_trains_and_stays_out_of_the_holdout(tmp_path, metric):
    frame = visits().assign(visits=lambda f: np.where(f.x > 0, "high", "low").astype(object))
    frame.loc[5, "visits"] = "rare"
    record = run(frame, RunConfig(target="visits", metric=metric, folds=3, max_experiments=3), FakePlanner(), tmp_path / "run")
    assert [e["status"] for e in record["experiments"] if e["stage"] != "ensemble"] == ["ok"] * 3
    assert record["profile"]["class_balance"]["rare"] == 1
    assert np.isfinite(record["holdout"]["score"])
    assert "rare" in tools.load_predictor(tmp_path / "run").classes_


def test_too_few_of_one_class_says_so(tmp_path):
    frame = visits().assign(visits=lambda f: np.where(f.index < 3, "yes", "no"))
    with pytest.raises(ValueError, match="have visits = yes. ROC AUC needs"):
        run(frame, RunConfig(target="visits"), FakePlanner(), tmp_path / "auc")
    assert run(frame, RunConfig(target="visits", metric="accuracy", max_experiments=1), FakePlanner(), tmp_path / "accuracy")["winner"]
    frame.loc[1:2, "visits"] = "no"
    with pytest.raises(ValueError, match="Only one row to learn from has visits = yes"):
        run(frame, RunConfig(target="visits", metric="accuracy"), FakePlanner(), tmp_path / "one")


def test_many_small_classes_still_split():
    y = pd.Series(np.repeat(np.arange(30), 2), name="y")
    dev, hold = tools._split_once("classification", y, .2, 0)
    assert len(hold) == 12 and sorted([*dev, *hold]) == list(range(60))


def test_target_can_be_predicted_as_a_number(tmp_path):
    frame = visits()
    path = tmp_path / "t.csv"
    frame.to_csv(path, index=False)
    auto = run(frame, RunConfig(target="visits", folds=3, max_experiments=1), FakePlanner(), tmp_path / "auto")
    assert auto["profile"]["task"] == "classification"
    args = ["run", str(path), "--target", "visits", "--planner", "fake", "--folds", "3", "--max-experiments", "2"]
    assert cli.main([*args, "--task", "regression", "--out", str(tmp_path / "number")]) == 0
    record = json.loads((tmp_path / "number/run.json").read_text())
    assert record["profile"]["task"] == "regression" and record["config"]["metric"] == "neg_root_mean_squared_error"
    # The choice travels with a fork, a replay and its archive.
    recipe = ["run", "--recipe", str(tmp_path / "number/recipe.json"), "--planner", "fake", "--max-experiments", "1"]
    assert cli.main([*recipe, "--out", str(tmp_path / "fork")]) == 0
    assert json.loads((tmp_path / "fork/run.json").read_text())["profile"]["task"] == "regression"
    reproduce(tmp_path / "number", export=tmp_path / "number.zip")
    assert reproduce(tmp_path / "number.zip", data=path, out=tmp_path / "again")["comparison"]["status"] == "matched"


def test_task_choices_the_values_rule_out():
    with pytest.raises(ValueError, match="holds no numbers"):
        tools.resolve_task(pd.Series(["a", "b"], name="y"), "regression")
    with pytest.raises(ValueError, match="holds fractions"):
        tools.resolve_task(pd.Series([.5, 1.5], name="y"), "classification")
    with pytest.raises(ValueError, match="one row only"):
        tools.resolve_task(pd.Series(list("abcdef"), name="y"))
    assert tools.resolve_task(pd.Series([100, 101] * 40, name="y"), "classification") == "classification"


def sales(days=120, freq="D"):
    n = np.arange(days)
    return pd.DataFrame({"day": pd.date_range("2025-01-01", periods=days, freq=freq), "sales": 100 + .5 * n + 10 * np.sin(n * 2 * np.pi / 7)})


OPTIONS = dict(time="day", target="sales", horizon=7, period=7)


def test_missing_periods_are_filled_from_the_past_and_not_scored(tmp_path):
    whole = sales()
    holes = whole.drop(index=[40, 41, 110]).assign(sales=lambda f: f.sales.mask(f.index == 60))
    result = analyze(holes.sample(frac=1, random_state=0), "t", "forecast", OPTIONS, tmp_path / "a")
    assert result["filled"] == 4
    tests = pd.read_csv(tmp_path / "a/backtests.csv")
    assert not tests.time.str.startswith("2025-04-21").any()   # row 110
    assert (tests.groupby("model").size() == 20).all()
    future = pd.read_csv(tmp_path / "a/forecast.csv")
    assert future.time[0].startswith("2025-05-01")
    np.testing.assert_allclose(future.forecast, 100 + .5 * np.arange(120, 127) + 10 * np.sin(np.arange(120, 127) * 2 * np.pi / 7), atol=3)

    from mlagent.analysis import _series
    y = _series(holes, "day", "sales", period=7)[0]
    assert y.iloc[40] == whole.sales[33] and y.iloc[60] == whole.sales[53]   # a season earlier, never later


@pytest.mark.parametrize("freq", ["B", "MS", "W-MON", "h", "QE"])
def test_gaps_keep_the_spacing_of_the_calendar(tmp_path, freq):
    frame = sales(60, freq)
    result = analyze(frame.drop(index=[9, 30]), "t", "forecast", {**OPTIONS, "horizon": 3}, tmp_path / "a")
    assert result["filled"] == 2
    expected = pd.date_range(frame.day[0], periods=63, freq=freq, tz="UTC")[60:]
    assert list(pd.to_datetime(pd.read_csv(tmp_path / "a/forecast.csv").time)) == list(expected)


def test_numbered_periods_and_closed_days(tmp_path):
    years = pd.DataFrame({"year": range(1990, 2024), "sales": np.arange(34.)}).drop(index=[7])
    result = analyze(years, "t", "forecast", dict(time="year", target="sales", horizon=2), tmp_path / "years")
    assert result["filled"] == 1 and result["preview"][0][0] in ("2024", "2024.0")
    # A shop that is closed on Sundays: no row means that it sold nothing.
    open_days = sales()[lambda f: f.day.dt.dayofweek != 6]
    result = analyze(open_days, "t", "forecast", {**OPTIONS, "gaps": "zero"}, tmp_path / "shop")
    assert result["filled"] == 17
    future = pd.read_csv(tmp_path / "shop/forecast.csv", parse_dates=["time"])
    assert future.set_index(future.time.dt.dayofweek).forecast[6] < 10 < future.forecast.drop(future.index[future.time.dt.dayofweek == 6]).min()


def test_series_with_too_little_to_go_on(tmp_path):
    with pytest.raises(ValueError, match="regular"):
        analyze(sales().iloc[sorted({*range(0, 120, 3), *range(1, 60, 7)})], "t", "forecast", OPTIONS, tmp_path / "a")
    with pytest.raises(ValueError, match="at most 25%"):
        analyze(sales().assign(sales=lambda f: f.sales.mask(f.index % 3 == 1)), "t", "forecast", OPTIONS, tmp_path / "b")
    with pytest.raises(ValueError, match="missing periods only"):
        analyze(sales().drop(index=[118]), "t", "forecast", {**OPTIONS, "horizon": 1}, tmp_path / "c")
    with pytest.raises(ValueError, match="repeat or zero"):
        analyze(sales(), "t", "forecast", {**OPTIONS, "gaps": "guess"}, tmp_path / "d")


def test_blank_cells_do_not_turn_a_number_into_text(tmp_path):
    from mlagent.persistence import dataset_id
    from mlagent.studio import Studio

    rng = np.random.default_rng(1)
    charges = rng.uniform(20, 900, 200).round(2)
    table = pd.DataFrame({"charges": charges.astype(str), "plan": rng.choice(["a", " ", "b"], 200),
                          "mixed": np.where(np.arange(200) % 25, charges.astype(str), "unknown"),
                          "left": np.where(charges + rng.normal(0, 90, 200) > 450, "Yes", "No")})
    table.loc[[3, 77], "charges"] = " "
    file = tmp_path / "t.csv"
    table.to_csv(file, index=False)
    frame = tools.load_data(file)
    assert frame.charges.dtype == float and frame.charges.isna().sum() == 2 and frame.attrs["blanks"] == {"charges": 2}
    assert " " in set(frame.plan) and frame["mixed"].iloc[0] == "unknown"   # words are never guessed away

    studio = Studio(tmp_path / "studio")
    opened = studio.request(dict(action="import", source=str(file)))
    columns = {c["name"]: c for c in opened["stats"]["columns"]}
    assert opened["stats"]["blanks"] == {"charges": 2} and columns["mixed"]["numbers_as_text"] and "numbers_as_text" not in columns["plan"]
    made = studio.request(dict(action="preview", id=opened["meta"]["id"], recipe=dict(op="number", column="mixed")))
    assert next(c for c in made["stats"]["columns"] if c["name"] == "mixed")["missing"] == 8

    record = run(tools.load_data(opened["meta"]["path"]), RunConfig(target="left", folds=2, max_experiments=1), FakePlanner(), tmp_path / "new")
    assert record["profile"]["blanks"] == {"charges": 2} and record["profile"]["columns"]["charges"]["dtype"] == "numeric"
    caught = record["caught"]
    saved = pd.read_parquet(tmp_path / "new" / f"oof-{record['winner']['id']}.parquet")
    assert caught["outcome"] == "Yes" and caught["found"] == ((saved.actual == "Yes") & (saved.pred == "Yes")).sum()
    assert caught["rows"] == (saved.actual == "Yes").sum() and caught["alarms"] == ((saved.actual == "No") & (saved.pred == "Yes")).sum()

    # A run from before still finds the table it was trained on.
    raw = tools.load_data(file, numbers=lambda name: False)
    assert raw.charges[3] == " "
    assert dataset_id(cli.load_frame(str(file), dataset_id(raw))) == dataset_id(raw) != dataset_id(frame)
    assert dataset_id(cli.load_frame(str(file), dataset_id(frame))) == dataset_id(frame)
