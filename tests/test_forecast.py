"""Many series in one table, and outside inputs that are known ahead of time."""
import numpy as np
import pandas as pd
import pytest

from mlagent.analysis import analyze


def table(future=4):
    """Two shops whose sales follow the price, on different scales, plus one that is too short."""
    rng = np.random.default_rng(0)
    parts = []
    for shop, size in (("north", 100), ("south", 5)):
        n = 40 + future
        price, promo = rng.uniform(1, 3, n), rng.choice(["yes", "no"], n)
        sales = size * (10 - 2 * price + (promo == "yes")) + rng.normal(0, size * .05, n)
        sales[40:] = np.nan
        parts.append(pd.DataFrame({"shop": shop, "day": pd.date_range("2024-01-01", periods=n), "price": price,
                                   "promo": promo, "sales": sales}))
    parts.append(parts[0].head(8).assign(shop="tiny"))
    return pd.concat(parts).sample(frac=1, random_state=0)


OPTIONS = dict(time="day", target="sales", horizon=4, folds=3)


def test_many_series_with_outside_inputs(tmp_path):
    frame = table()
    result = analyze(frame, "test", "forecast", {**OPTIONS, "series": "shop", "inputs": ["price", "promo"]}, tmp_path / "a")
    assert {g["name"]: g["winner"] for g in result["groups"]} == {"north": "Outside inputs", "south": "Outside inputs"}
    assert result["skipped"][0][0] == "tiny"
    scores = {s["model"]: s["score"] for s in result["scores"]}
    assert result["scores"][0]["model"] == "Best for each series"
    assert scores["Best for each series"] < 5 < scores["Last value"]
    future = pd.read_csv(tmp_path / "a/forecast.csv")
    assert future.groupby("series").size().to_dict() == {"north": 4, "south": 4}
    # The forecast follows the prices already planned for those days.
    planned = frame[(frame.shop == "north") & frame.sales.isna()].sort_values("day")
    expected = 100 * (10 - 2 * planned.price + (planned.promo == "yes"))
    np.testing.assert_allclose(future[future.series == "north"].forecast, expected, rtol=.05)
    assert set(pd.read_csv(tmp_path / "a/backtests.csv").columns) >= {"series", "model", "actual", "prediction"}


def test_one_series_with_inputs_needs_their_future(tmp_path):
    one = table()[lambda f: f.shop == "north"].drop(columns="shop")
    result = analyze(one, "test", "forecast", {**OPTIONS, "inputs": ["price", "promo"], "period": 7}, tmp_path / "a")
    assert result["winner"] == "Outside inputs" and len(result["season"]) == 7
    with pytest.raises(ValueError, match="Found 0"):
        analyze(one.dropna(), "test", "forecast", {**OPTIONS, "inputs": ["price"]}, tmp_path / "b")
    with pytest.raises(ValueError, match="Fill in every outside input"):
        analyze(one.assign(price=one.price.mask(one.sales.isna())), "test", "forecast",
                {**OPTIONS, "inputs": ["price"]}, tmp_path / "c")
    with pytest.raises(ValueError, match="differ from"):
        analyze(one, "test", "forecast", {**OPTIONS, "inputs": ["sales"]}, tmp_path / "d")
    with pytest.raises(ValueError, match="No series"):
        analyze(table().query("shop == 'tiny'"), "test", "forecast", {**OPTIONS, "series": "shop"}, tmp_path / "e")
