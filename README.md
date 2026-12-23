# Predictive Forecasting of Care Load & Placement Demand

Forecasts how many children will be in HHS care over the next 1 to 28 days, how many will be discharged, and how likely care load is to exceed capacity.

**[Research paper](reports/Research_Paper.pdf)** · **[Executive summary](reports/Executive_Summary.pdf)** · **[Notebook](notebooks/forecasting_analysis.ipynb)**

**[Live dashboard](https://care-load-forecasting-prakhar.streamlit.app)** · **[Demo video](https://drive.google.com/file/d/1_OrlRjJOF_K3rg-O3dc3UwcoNbRXMs1J/view)**

![Early-warning tab of the dashboard](reports/figures/app_3_early_warning.png)

## Results

Models were chosen on data before 2025 and tested on 2025, when care load fell by about two thirds.

| | Result on the 2025 test year |
|---|---|
| Care load accuracy | 94.0% (MAPE 5.5%) |
| Error compared with a naive forecast | 32% lower for the pre-selected model, 40% lower for SARIMA |
| Discharge forecast compared with naive | 16% lower error |
| Surge episodes warned | 3 of 3, 13 days ahead on average |
| Alarm quality | F1 0.73, precision 67%, recall 80% |
| Days followed by a breach, by risk band | LOW 12%, ELEVATED 59%, HIGH 88% |
| Forecast from 21 Dec 2025 | 2,484 now, 2,559 in 28 days (80% interval 2,393 to 2,790) |

**What to know before using these numbers**

- Nearly all of the care-load gain came in January and February 2025, during the rapid decline. In stable months the models matched the naive forecast.
- Random forest and gradient boosting did not beat the naive forecast for care load. Statistical models did.
- The transfers model chosen on 2024 data did worse than naive in 2025. The paper explains why.
- The 80% interval held only 70% of outcomes in the first half of 2025.

![Model comparison](reports/figures/05_model_comparison.png)

## Is the alarm reliable?

Alarm and risk-band limits were set on data before 2025 and tested on 2025.

![Confusion matrix, precision-recall, calibration and risk bands](reports/figures/11_alarm_evaluation.png)

## Run it

```bash
git clone https://github.com/prakharporwal518-collab/predictive-forecasting-care-load-placement-demand.git
cd predictive-forecasting-care-load-placement-demand
pip install -r requirements.txt
streamlit run app.py
```

All results are saved in the repo, so the dashboard starts straight away. To reproduce everything from the raw CSV:

```bash
python scripts/run_pipeline.py     # a few minutes on 2 cores
pip install -r requirements-dev.txt
pytest                             # 30 tests
```

## How it works

1. **Clean.** Remove 450 blank rows, parse text numbers, validate.
2. **Handle missing days.** Fridays and Saturdays are almost never reported. They are interpolated for lag features but never trained on, forecast from or scored.
3. **Build features.** Lags (1, 7, 14), rolling mean and variability (7, 14), transfers minus discharges, weekday, month, holidays.
4. **Forecast.** Naive, moving average, exponential smoothing, SARIMA, random forest, gradient boosting, and an ensemble.
5. **Walk-forward test.** From every reported day since November 2023, forecast 28 days using only data known that day.
6. **Measure uncertainty.** Intervals and breach probabilities come from each model's own recent errors.

7. **Validate the alarm.** Confusion matrix, F1, precision-recall curve, calibration and risk-band check on 2025 data.

Tests replace all future data with nonsense and check that forecasts do not change, which guards against data leakage.

## Where each requirement is met

| Brief | Location |
|---|---|
| Time-series preparation, features | `src/care_forecast/data.py`, `features.py` |
| Baseline, statistical and ML models | `src/care_forecast/models.py` |
| Time-based split, walk-forward, multi-horizon | `src/care_forecast/backtest.py` |
| MAE, RMSE, MAPE, horizon error, all five KPIs | `src/care_forecast/evaluate.py`, `outputs/` |
| Care load chart, discharge panel, model comparison, confidence intervals | `app.py` |
| Horizon selector, model toggle, scenario comparison | `app.py` |
| Alarm evaluation, calibration, risk bands | `outputs/risk_bands.csv`, `outputs/calibration.csv` |
| Upload validation, suggested actions | `src/care_forecast/validation.py`, `actions.py` |
| Research paper, executive summary | `reports/` |

## Responsible use

- **Scenarios are assumptions.** They show the result *if* flows change. They do not prove that an intervention would cause the change.
- **Uploads are validated.** Missing columns, bad dates, empty or non-numeric cells, negative or implausible values and conflicting duplicates are refused, with the row number.
- **Privacy.** Only national daily totals are used. Uploads stay in memory for up to 30 minutes and are not saved.
- **Access control.** To require a password, add `APP_PASSWORD = "..."` to the app's Streamlit secrets. The public demo is open because its data are public totals.

## Project structure

```
├── app.py                    Streamlit dashboard
├── src/care_forecast/        data, features, models, backtest, evaluation, plots
├── scripts/                  run_pipeline.py, build_reports.py
├── tests/                    leakage, metric, scenario and dashboard tests
├── notebooks/                executed walkthrough
├── data/                     raw CSV and cleaned daily series
├── outputs/                  backtest, metrics, KPIs, live forecasts
└── reports/                  paper, executive summary, figures
```

## Deploy on Streamlit Community Cloud

Push to GitHub, open [share.streamlit.io](https://share.streamlit.io), choose **New app**, select this repo, branch `main` and file `app.py`, then deploy.

## Limitations

The models cannot foresee policy changes, the data contain no real capacity figure, and published flows do not fully explain changes in care load. The totals are national and should not guide decisions about any individual child.

## Author

**Prakhar Porwal**, B.Tech CSE, LNCT Bhopal · [LinkedIn](https://linkedin.com/in/prakhar-porwal-a7a117405) · [GitHub](https://github.com/prakharporwal518-collab)

MIT License
