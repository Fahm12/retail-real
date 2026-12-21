import numpy as np
import pandas as pd
import pytest

from src import forecast


def test_features_refuse_the_warmup_window():
    series = np.ones(100)
    dates = pd.date_range("2011-01-01", periods=100)
    assert forecast.features_for(series, 0, dates) is None
    assert forecast.features_for(series, forecast.WARMUP - 1, dates) is None
    assert forecast.features_for(series, forecast.WARMUP, dates) is not None


def test_features_never_read_the_future():
    rng = np.random.default_rng(0)
    series = rng.integers(0, 20, size=120).astype(float)
    dates = pd.date_range("2011-01-01", periods=120)
    day = 90
    before = forecast.features_for(series, day, dates)
    spoiled = series.copy()
    spoiled[day:] = 999.0
    assert forecast.features_for(spoiled, day, dates) == before


def test_evaluate_matches_hand_arithmetic():
    actual = np.array([10.0, 0.0, 4.0])
    predicted = np.array([8.0, -5.0, 6.0])
    result = forecast.evaluate("x", actual, predicted)
    # negatives are clipped to zero: |10-8| + |0-0| + |4-6| = 4 over 14 units
    assert result["mae"] == pytest.approx(4 / 3, abs=1e-3)
    assert result["wape"] == pytest.approx(4 / 14, abs=1e-4)
    assert result["rows"] == 3


def test_bias_is_signed_and_scaled():
    result = forecast.evaluate("x", np.array([10.0, 10.0]), np.array([5.0, 5.0]))
    assert result["bias"] == pytest.approx(-0.5, abs=1e-4)


def test_weekly_panel_preserves_every_unit(tmp_path, monkeypatch):
    rows = []
    dates = pd.date_range("2011-01-03", periods=14)
    for sku, base in (("A", 3), ("B", 7)):
        for i, date in enumerate(dates):
            rows.append({"sku": sku, "date": date, "units": base + i})
    frame = pd.DataFrame(rows)
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    frame.to_csv(data_dir / "daily_units.csv", index=False)
    monkeypatch.setattr(forecast, "DATA", data_dir)

    daily = forecast.load_panel()
    weekly = forecast.weekly_panel()
    assert weekly.values.sum() == pytest.approx(daily.values.sum())
    assert weekly.values.shape[0] == daily.values.shape[0]


def test_folds_do_not_overlap_and_stay_in_order():
    last_day = 373
    folds = [(last_day - (fold + 1) * forecast.HORIZON + 1, last_day - fold * forecast.HORIZON)
             for fold in range(forecast.FOLDS)][::-1]
    for (start, end), (next_start, _) in zip(folds, folds[1:]):
        assert end < next_start
        assert end - start + 1 == forecast.HORIZON
