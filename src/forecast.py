"""Forecast daily units per SKU and score every approach on the same backtest.

Every feature for day t is built from days before t only. The backtest is
rolling-origin: train on everything before an origin, forecast the next 28 days,
move the origin forward 28 days, repeat six times. That is the only split that
resembles the question a buyer actually asks.

    python -m src.forecast
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
HORIZON = 28
FOLDS = 6
WARMUP = 28
SEED = 7


@dataclass
class Panel:
    skus: list[str]
    dates: pd.DatetimeIndex
    values: np.ndarray

    @property
    def n_days(self) -> int:
        return self.values.shape[1]

    def series(self, index: int) -> np.ndarray:
        return self.values[index]


def load_panel() -> Panel:
    frame = pd.read_csv(DATA / "daily_units.csv")
    wide = frame.pivot(index="sku", columns="date", values="units").sort_index()
    dates = pd.to_datetime(wide.columns)
    return Panel(skus=[str(s) for s in wide.index], dates=dates,
                 values=wide.to_numpy(dtype=float))


def features_for(series: np.ndarray, day: int, dates: pd.DatetimeIndex) -> list[float] | None:
    if day < WARMUP:
        return None
    history = series[:day]
    mean7 = float(history[-7:].mean())
    mean14 = float(history[-14:].mean())
    mean28 = float(history[-28:].mean())
    weekday = dates[day].weekday()
    return [mean7, mean14, mean28, float(history[-7:].std()),
            float((history[-28:] > 0).mean()),
            float(history[weekday::7][-4:].mean() if len(history[weekday::7]) else 0.0),
            float(series[day - 7] if day >= 7 else 0.0),
            float(weekday), float(day % 7), mean7 - mean14, mean14 - mean28]


def build_rows(panel: Panel, days: range):
    rows = []
    for sku in range(len(panel.skus)):
        series = panel.series(sku)
        for day in days:
            feats = features_for(series, day, panel.dates)
            if feats is None:
                continue
            rows.append((sku, day, feats, float(series[day])))
    return rows


def evaluate(name: str, actual, predicted) -> dict:
    actual = np.asarray(actual, dtype=float)
    predicted = np.clip(np.asarray(predicted, dtype=float), 0, None)
    absolute = np.abs(actual - predicted)
    denominator = max(float(np.abs(actual).sum()), 1e-9)
    return {"model": name, "rows": int(len(actual)),
            "mae": round(float(absolute.mean()), 3),
            "wape": round(float(absolute.sum() / denominator), 4),
            "bias": round(float((predicted - actual).sum() / denominator), 4)}


def run() -> dict:
    panel = load_panel()
    last_day = panel.n_days - 1
    folds = [(last_day - (fold + 1) * HORIZON + 1, last_day - fold * HORIZON)
             for fold in range(FOLDS)][::-1]

    results = {"panel": {"skus": len(panel.skus), "days": panel.n_days,
                         "first": str(panel.dates[0].date()),
                         "last": str(panel.dates[-1].date())},
               "horizon": HORIZON, "folds": len(folds), "models": {}}
    names = ["seasonal_naive", "naive_last", "ma7", "ma28", "hist_gradient_boosting"]
    actual_all = {name: [] for name in names}
    pred_all = {name: [] for name in names}
    fold_wape = {name: [] for name in names}

    for test_start, test_end in folds:
        train_rows = build_rows(panel, range(0, test_start))
        test_rows = build_rows(panel, range(test_start, test_end + 1))
        X_train = np.array([row[2] for row in train_rows])
        y_train = np.array([row[3] for row in train_rows])
        X_test = np.array([row[2] for row in test_rows])
        y_test = np.array([row[3] for row in test_rows])

        model = HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05,
                                              max_depth=6, random_state=SEED)
        model.fit(X_train, y_train)
        predictions = {"hist_gradient_boosting": model.predict(X_test)}

        seasonal, naive, ma7, ma28 = [], [], [], []
        for sku, day, _, _ in test_rows:
            series = panel.series(sku)
            seasonal.append(series[day - 7] if day >= 7 else 0.0)
            naive.append(series[day - 1])
            ma7.append(float(series[max(day - 7, 0):day].mean()))
            ma28.append(float(series[max(day - 28, 0):day].mean()))
        predictions["seasonal_naive"] = np.array(seasonal)
        predictions["naive_last"] = np.array(naive)
        predictions["ma7"] = np.array(ma7)
        predictions["ma28"] = np.array(ma28)

        for name, values in predictions.items():
            actual_all[name].extend(y_test.tolist())
            pred_all[name].extend(np.clip(values, 0, None).tolist())
            fold_wape[name].append(evaluate(name, y_test, values)["wape"])

    for name in names:
        results["models"][name] = {
            "pooled": evaluate(name, np.array(actual_all[name]), np.array(pred_all[name])),
            "per_fold_wape": fold_wape[name],
            "mean_fold_wape": round(float(np.mean(fold_wape[name])), 4),
        }
    return results


WEEK_HORIZON = 4


def weekly_panel() -> Panel:
    """Same SKUs, summed into weeks. A buyer reorders weekly, not daily."""
    frame = pd.read_csv(DATA / "daily_units.csv", parse_dates=["date"])
    frame["week"] = frame["date"].dt.to_period("W").dt.start_time
    wide = frame.groupby(["sku", "week"]).units.sum().unstack().sort_index()
    return Panel(skus=[str(s) for s in wide.index], dates=pd.DatetimeIndex(wide.columns),
                 values=wide.to_numpy(dtype=float))


def weekly_features(series: np.ndarray, day: int) -> list[float] | None:
    if day < 6:
        return None
    history = series[:day]
    return [float(history[-1]), float(history[-2]), float(history[-3]), float(history[-4]),
            float(history[-4:].mean()), float(history[-8:].mean()), float(history[-13:].mean()),
            float((history[-13:] > 0).mean()), float(history[-4:].std())]


def run_weekly() -> dict:
    """Weekly totals, 4-week horizon. Same rolling-origin discipline."""
    panel = weekly_panel()
    last_day = panel.n_days - 1
    folds = [(last_day - (fold + 1) * WEEK_HORIZON + 1, last_day - fold * WEEK_HORIZON)
             for fold in range(FOLDS)][::-1]
    names = ["seasonal_naive", "ma4", "ma8", "hist_gradient_boosting"]
    actual_all = {name: [] for name in names}
    pred_all = {name: [] for name in names}
    for test_start, test_end in folds:
        train_rows = [(weekly_features(panel.series(sku), day), float(panel.series(sku)[day]))
                      for sku in range(len(panel.skus))
                      for day in range(0, test_start) if weekly_features(panel.series(sku), day)]
        test_rows = [(sku, day, float(panel.series(sku)[day]))
                     for sku in range(len(panel.skus))
                     for day in range(test_start, test_end + 1)
                     if weekly_features(panel.series(sku), day)]
        model = HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05,
                                              max_depth=6, random_state=SEED)
        model.fit(np.array([row[0] for row in train_rows]),
                  np.log1p(np.array([row[1] for row in train_rows])))
        predictions = {
            "hist_gradient_boosting": np.expm1(model.predict(
                np.array([weekly_features(panel.series(sku), day) for sku, day, _ in test_rows]))),
            "seasonal_naive": np.array([panel.series(sku)[day - 4] for sku, day, _ in test_rows]),
            "ma4": np.array([panel.series(sku)[max(day - 4, 0):day].mean() for sku, day, _ in test_rows]),
            "ma8": np.array([panel.series(sku)[max(day - 8, 0):day].mean() for sku, day, _ in test_rows]),
        }
        for name, values in predictions.items():
            actual_all[name].extend([row[2] for row in test_rows])
            pred_all[name].extend(np.clip(values, 0, None).tolist())
    return {"weeks": panel.n_days, "horizon": WEEK_HORIZON, "folds": len(folds),
            "models": {name: evaluate(name, np.array(actual_all[name]), np.array(pred_all[name]))
                       for name in names}}


def main() -> None:
    results = run()
    results["weekly"] = run_weekly()
    (ROOT / "reports").mkdir(exist_ok=True)
    (ROOT / "reports" / "metrics.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"panel {results['panel']} horizon {HORIZON} folds {results['folds']}")
    print(f"weekly: {results['weekly']['weeks']} weeks, horizon {WEEK_HORIZON}")
    for name, block in sorted(results["models"].items(), key=lambda kv: kv[1]["pooled"]["wape"]):
        pooled = block["pooled"]
        print(f"  {name:<24} WAPE {pooled['wape']:.4f}  MAE {pooled['mae']:>8.2f}  "
              f"bias {pooled['bias']:+.3f}  mean fold WAPE {block['mean_fold_wape']:.4f}")
    for name, block in sorted(results["weekly"]["models"].items(), key=lambda kv: kv[1]["wape"]):
        print(f"  weekly {name:<24} WAPE {block['wape']:.4f}  MAE {block['mae']:>8.2f}  bias {block['bias']:+.3f}")


if __name__ == "__main__":
    main()
