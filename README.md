# Retail demand forecasting on a real retailer's invoices

**Built by Fahmy Waleed** · [LinkedIn](https://www.linkedin.com/in/fahmy-waleed/) · [GitHub](https://github.com/Fahm12)

A wholesale buyer has to decide every week how much of each product to reorder. This repo takes a year of one retailer's real invoices and asks one question: does a model beat the simple rules a buyer would use by hand, and by how much?

At the daily level it does: **WAPE 0.938 against 1.003 for the best simple rule, 6.5% less error.** At the weekly level a plain 8-week average is as good as the model (0.5874 against 0.5877). That second number is in this README because it is the honest answer, and because knowing which baseline you cannot beat is part of the job.

## The data

[UCI Machine Learning Repository, Online Retail II](https://archive.ics.uci.edu/dataset/502/online+retail+ii): every invoice line of a UK online giftware wholesaler, 1 December 2010 to 9 December 2011.

`src/prepare.py` keeps only what a demand forecast can use:

| step | result |
| --- | --- |
| invoices after dropping cancellations, returns and missing product codes | 527,342 transaction lines |
| distinct products in the source | 3,898 |
| products kept (top 100 by units) | 100 |
| days covered | 374 (2010-12-01 to 2011-12-09) |
| SKU-days in the panel | 37,400 |
| SKU-days with zero sales | 38.9% |
| units in the panel | 1,708,548 |

Top 100 by units is a real constraint, not a shortcut: the other 3,798 products are long-tail items that sell a few units a month, and no model beats "order one" there. The zero share is why WAPE sits near 1.0 rather than near 0.2. Half the cells are silent days.

## The backtest

Rolling origin, six folds: train on everything before the origin, forecast the next 28 days, move the origin forward 28 days, repeat. Every feature for a given day is built from days before it, so no fold can see its own answer. `tests/test_forecast.py` checks that property directly.

Scored pooled across all folds (WAPE = total absolute error / total actual units):

| model | WAPE | MAE (units) | bias |
| --- | --- | --- | --- |
| gradient boosting (hist) | **0.9380** | 51.96 | -0.205 |
| 28-day mean | 1.0032 | 55.57 | -0.129 |
| 7-day mean | 1.0571 | 58.56 | -0.098 |
| same day last week | 1.1206 | 62.08 | -0.103 |
| yesterday | 1.2554 | 69.55 | -0.087 |

The model is biased low (-0.205): it under-forecasts, which for a reorder decision is the safe direction, but it is a real error and it is in the table.

## Weekly, where the baseline wins

A buyer reorders weekly, so the same panel summed into 54 weeks with a 4-week horizon:

| model | WAPE | MAE (units) |
| --- | --- | --- |
| 8-week mean | **0.5874** | 227.64 |
| gradient boosting (hist) | 0.5877 | 227.74 |
| 4-week mean | 0.5971 | 231.40 |
| same week four weeks ago | 0.7259 | 281.31 |

Weekly aggregation removes most of the noise the model was earning its keep on. The model's extra capacity buys 0.0003 WAPE, which is nothing. If the only decision is a weekly reorder quantity, the 8-week average is the right tool and it costs one line of pandas.

## Run it

```bash
pip install -r requirements.txt
# put online+retail+ii.zip from the UCI page into data/
python -m src.prepare --top 100
python -m src.forecast      # writes reports/metrics.json
pytest -q
```

Every number above is written to `reports/metrics.json` by that last run. Nothing in the README is typed by hand from a different run.

## What it proves

A stranger can rerun two commands and get the same table. The interesting part is not the model, it is the split: the same model looks clearly better than every baseline on daily data and worth nothing over a moving average on weekly data, and only the second one matches the decision the business actually makes.

## Limits

- One year, one retailer, one country. No promotions, prices, stock-outs or lead times, so the model cannot know why a week was quiet.
- The panel is the top 100 products by volume; the long tail is not modelled.
- No lead-time or service-level layer: this forecasts demand, it does not yet turn a forecast into an order.
