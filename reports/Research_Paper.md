---
title: "Predictive Forecasting of Care Load & Placement Demand"
subtitle: "Walk-forward forecasting, uncertainty and early warning for the HHS Unaccompanied Children Program"
author: "Prakhar Porwal · B.Tech Computer Science & Engineering, LNCT Bhopal"
date: "Unified Mentor Project · December 2026"
---

<div class="abstract">

**Abstract.** This study forecasts the number of children in the care of the U.S. Department of Health and Human Services (HHS), the daily transfers into care and the daily discharges, 1 to 28 days ahead. It uses 720 daily reports from January 2023 to December 2025. Seven forecasting approaches are compared with strict walk-forward validation: models are chosen on data before 2025 and tested on 2025, a year in which care load fell by about two thirds. The model chosen in advance for care load, exponential smoothing, had a mean absolute percentage error of 5.5% on the test year and a mean absolute error 32% lower than a naive forecast. SARIMA did better still (4.9%, 40% lower). Nearly all of this gain came during the rapid decline of January and February 2025; in the stable months that followed, the models matched the naive forecast. Random forest and gradient boosting did not beat the naive forecast for care load. An early-warning signal built from past forecast errors flagged all three surge episodes of 2025, 13 days ahead on average. The forecast from 21 December 2025 is a slow rise from 2,484 to about 2,560 children by mid-January 2026 (80% interval 2,390 to 2,790). All results are reproducible from one command and are available in an interactive dashboard.

</div>

## 1. Introduction

The program cares for children who arrive in the United States without a parent or legal guardian. Customs and Border Protection (CBP) first holds them, then transfers them to HHS, which houses them until they are placed with a sponsor. Shelter beds, medical staff and caseworkers take time to arrange, so planners need to know what is coming, not only what has happened.

### 1.1 Problem

The program publishes good daily data but has no short-term forecast of care load, no estimate of discharge demand and no early indicator of capacity stress. Responses are therefore late, which raises the risk of overcrowding, staff burnout and longer stays.

### 1.2 Objectives and where each is answered

| Objective in the brief | Section |
|---|---|
| Forecast the number of children in HHS care | 5.1, 7 |
| Estimate future imbalance between intake and exits | 5.2, 7 |
| Predict short-term discharge demand | 5.2, 7 |
| Provide early warnings for healthcare planners | 6.2, 6.3 |
| Quantify forecast uncertainty | 6.1 |
| Compare statistical and machine-learning approaches | 5 |

## 2. Data and exploratory analysis

The file has one row per report with five counts: children apprehended, children in CBP custody, transfers out of CBP custody (the flow into HHS), children in HHS care, and discharges from HHS care. Cleaning removed 450 blank rows, converted text numbers such as "2,484", and fixed a footnote mark in a column name. No duplicates, missing values or negative counts remained in the 720 reported days.

![Figure 1. Care load and daily flows. The dashed line marks the start of the test period.](figures/01_overview.png)

Four findings shaped the method.

**Finding 1. The system in 2025 is a different system.** Care load peaked at 11,516 on 20 December 2023. It fell from 6,405 in early January 2025 to a low of 1,972 in August 2025. Average daily transfers fell from 209 in 2024 to 17 in 2025. The data do not say why. A model that learns raw counts from 2023 and 2024 would be wrong for 2025, so all models work with relative (log) changes.

![Figure 2. Distribution of the three forecast series by year.](figures/04_regimes.png)

**Finding 2. Weekends are missing.** The 720 reports cover 1,075 calendar days. Saturday is never reported and Friday was reported twice. These gaps are not random, so ordinary gap filling would invent two days of evidence per week.

![Figure 3. Left: reports by weekday. Right: average change in care load compared with the change implied by the recorded flows.](figures/02_reporting_pattern.png)

**Finding 3. The recorded flows do not explain the change in care load.** Between consecutive daily reports, care load rose by 30 on average while transfers minus discharges was −37. Over a weekend gap, load fell by 150 while the recorded flows implied −75. Children can enter HHS care by other routes, and weekend movements are not published. Care load is therefore forecast directly, not added up from forecast flows.

**Finding 4. There is a weekly cycle.** Care load moves by about 1 to 2% of its level within each week, visible in the decomposition below. The cycle almost disappears from spring 2025.

![Figure 4. Decomposition of care load into trend, weekly seasonality and residual.](figures/03_decomposition.png)

## 3. Method

### 3.1 Time-series preparation

Dates are converted to a continuous daily index. Unreported days are interpolated so that lag features exist, and are masked. A masked day is never a training target, a forecast starting point or a scored outcome. SARIMA receives masked days as missing and does not see interpolated values at all.

### 3.2 Features for the machine-learning models

| Group | Features |
|---|---|
| Lags | change from 1, 7 and 14 days before; last value on the same weekday as the target day |
| Rolling windows | 7-day and 14-day mean and variability |
| Flow signals | transfers minus discharges (latest, 7-day, 14-day); CBP custody and apprehensions relative to care load |
| Calendar | day of week, month, U.S. federal holiday |
| Horizon | number of days ahead |

The models predict the log change from the latest value. Tree models cannot predict values outside the range they were trained on, so this step is necessary when the level falls below anything seen before.

### 3.3 Models

| Family | Models |
|---|---|
| Baseline | Naive persistence, 7-day moving average |
| Statistical | Exponential smoothing (damped trend, weekly season), SARIMA |
| Machine learning | Random forest, gradient boosting |
| Combination | Equal-weight average of the four non-baseline models |

SARIMA orders were chosen by AIC on data before November 2023, so before any forecast was scored.

### 3.4 Train and test strategy

There is no random sampling. From every reported day since 1 November 2023, each model forecasts the next 28 days using only data available on that day. Parameters are re-estimated every 28 days.

| Period | Forecasts included | Purpose |
|---|---|---|
| Validation | Target day before 1 January 2025 | Choose models and the alarm level |
| Test | Made on or after 1 January 2025 | Final, unseen evaluation |
| Shock | Made in December 2024 for January 2025 | Reported separately, as it belongs to neither |

Automated tests replace all future values with nonsense and confirm that features and forecasts do not change. This guards against data leakage.

## 4. Evaluation measures

MAE gives the typical error in children, RMSE penalises large errors, and MAPE gives the relative error. Errors are also reported by horizon. For the daily flows, MAPE is misleading because 2025 counts are often near zero, so MAE and WAPE (total error divided by total volume) are used. The Diebold-Mariano test checks whether a gain over the naive forecast could be chance, with standard errors corrected for overlapping forecasts.

## 5. Results

### 5.1 Care load

| Model | 1-7 days | 8-14 days | 15-28 days | All (MAE) | MAPE | vs naive |
|---|---|---|---|---|---|---|
| Naive persistence | 71.4 | 175.8 | 306.4 | 212.7 | 7.7% | – |
| Moving average (7d) | 121.7 | 227.5 | 357.5 | 263.7 | 9.6% | −24% |
| **Exponential smoothing** (chosen on validation) | 52.2 | 116.3 | 209.5 | **145.3** | 5.5% | **+32%** |
| **SARIMA** (lowest test error) | 37.6 | 95.4 | 193.4 | **128.4** | 4.9% | **+40%** |
| Random forest | 82.7 | 163.2 | 305.0 | 211.7 | 8.1% | 0% |
| Gradient boosting | 96.8 | 185.8 | 360.3 | 248.1 | 9.5% | −17% |
| Ensemble average | 56.9 | 125.6 | 249.0 | 168.2 | 6.3% | +21% |

*Test year 2025, mean absolute error in children.*

![Figure 5. Test error of every model. The dashed line is the naive forecast.](figures/05_model_comparison.png)

The result to quote is the one for exponential smoothing, because it was chosen before looking at 2025. SARIMA was lowest in 2025, but that was only known afterwards.

The average gain is large but not statistically certain. Over all horizons the Diebold-Mariano p-value is 0.14 for exponential smoothing and 0.12 for SARIMA. The gain also depends on the period:

| Mean absolute error, all horizons | Naive | Exponential smoothing | SARIMA |
|---|---|---|---|
| January and February 2025 (rapid decline) | 821 | 445 | 362 |
| March to December 2025 (stable) | 75 | 77 | 75 |

The models cut the error roughly in half while care load was falling fast, and matched the naive forecast once it was stable. Their value is in periods of change, which is when planners need a forecast most.

![Figure 6. Error by number of days ahead, test year.](figures/06_horizon_error.png)

### 5.2 Discharges, transfers and imbalance

| Series | Chosen on validation | Test MAE | vs naive | Lowest in 2025 | Test MAE | vs naive |
|---|---|---|---|---|---|---|
| Discharges | Ensemble average | 11.6 | +16% (p = 0.015) | Ensemble average | 11.6 | +16% |
| Transfers | Ensemble average | 12.7 | −33% | SARIMA | 8.7 | +10% (p < 0.001) |

For discharges the chosen model held up. For transfers it did not: the ensemble was best in 2024 but worse than the naive forecast in 2025, because its two machine-learning members kept expecting a return to 2024 levels. A random train-test split could have hidden this failure.

Daily flows are also much harder to predict than care load. Total absolute error for discharges was about half of the total volume. Flow forecasts are useful as weekly totals, not as exact daily counts.

### 5.3 Statistical or machine learning?

On this problem the statistical models win. There are fewer than three years of data, one dominant series and a major structural change. The machine-learning models give weight to calendar month, yet each month has been seen at most three times, so part of what they learned is specific to those years. They did have the lowest care-load errors in the short shock window, so they are kept in the comparison.

![Figure 7. Feature importance in the final gradient boosting models.](figures/10_feature_importance.png)

### 5.4 Models used in the dashboard

The dashboard uses the model with the lowest 2025 error for each series: SARIMA for care load and transfers, the ensemble for discharges. This uses the most recent evidence for live forecasts. Their true future accuracy can only be confirmed on data published after December 2025.

![Figure 8. Forecasts made 7 and 28 days earlier compared with what happened.](figures/07_backtest_forecasts.png)

## 6. Uncertainty and early warning

### 6.1 Prediction intervals

Intervals are built from each model's own last 120 completed forecast errors. Nothing is assumed about the shape of the errors.

| Care load, exponential smoothing | 80% interval held | 95% interval held |
|---|---|---|
| Validation (to December 2024) | 81% | 89% |
| January to June 2025 | 70% | 87% |
| July to December 2025 | 97% | 100% |

The intervals were too narrow while the system was changing and too wide after it settled. They adapt, but with a delay of a few months. Planners should add extra margin when a sudden change is under way.

### 6.2 Early warning

A breach means that care load exceeds a capacity line at least once in the next 14 days. Real staffed capacity is not in the data, so the default line is 105% of the trailing 28-day average, fixed on the day of the forecast. Whole paths of past errors are replayed on the current forecast to give a breach probability. The alarm level (35%) was set on validation data.

| Measure, test year 2025 | Result |
|---|---|
| Surge episodes warned | 3 of 3 |
| Average lead time | 13 days (maximum possible 14) |
| Alarms followed by a breach (precision) | 67% |
| Breach days caught (recall) | 80% |
| Brier score (lower is better) | 0.134, against 0.226 with no skill |

Over the whole backtest, all 7 episodes were flagged, 10.7 days ahead on average. Three test episodes are few, so the lead time is indicative. The episodes of 2025 were also gradual rises, not sudden surges.

![Figure 9. Care load, capacity line and breach probability in 2025.](figures/08_early_warning.png)

### 6.3 Is the alarm reliable?

Staff and beds would be committed on this signal, so it is evaluated like any classifier, on 229 days of 2025 that played no part in choosing the model or its limits.

| Test year 2025 | Breach followed | No breach |
|---|---|---|
| **Alarm raised** | 63 | 31 |
| **No alarm** | 16 | 119 |

Precision is 67%, recall 80%, F1 0.73 and average precision 0.78, against 0.34 with no skill. F1 on validation was 0.72, so there is no sign of overfitting. Consecutive days share most of their 14-day window, so these days are not independent and the true uncertainty is larger than 229 days suggests.

![Figure 10. Confusion matrix, precision-recall curve, calibration and risk bands.](figures/11_alarm_evaluation.png)

**Calibration.** Forecast probabilities follow observed frequencies in general, but not exactly. In the 20 to 40% range the average forecast was 32% and a breach followed 45% of the time. In the 60 to 80% range the figures were 70% and 56%. Probabilities should be read as approximate.

**Risk bands.** ELEVATED starts at the alarm level that gave the best F1 on validation data. HIGH starts at the lowest level where at least 80% of validation alarms were right, with at least 20 alarms. Both limits are calculated from validation data only.

| Band | Breach followed, validation | Breach followed, test 2025 |
|---|---|---|
| LOW (below 35%) | 6% | 12% |
| ELEVATED (35 to 75%) | 57% | 59% |
| HIGH (75% or more) | 83% | 88% |

The bands separate real outcomes on unseen data. SARIMA, which the dashboard uses live, has its own limits (30% and 65%), set the same way. Its test figures are better (F1 0.81), but it was picked using 2025 results, so they are optimistic.

### 6.4 Key performance indicators

| KPI | Definition used | Care load | Discharges |
|---|---|---|---|
| Forecast accuracy | 100% − WAPE | 94.0% | 49.7% |
| Surge lead time | Days from first alarm to breach | 13 days | – |
| Capacity breach probability | Chance of exceeding capacity in 14 days | Brier 0.134 | – |
| Forecast stability index | 100 − average revision (%) between reports | 97.0 | 88.5 |
| Model robustness | Months in which the model beat naive | 16 of 26 | 24 of 26 |

*Models chosen on validation; test year, except robustness, which covers the whole backtest.*

## 7. Forecast from 21 December 2025

| | Now | 7 days | 14 days | 28 days | 80% interval at 28 days |
|---|---|---|---|---|---|
| Children in HHS care | 2,484 | 2,500 | 2,519 | 2,559 | 2,393 to 2,790 |
| Discharges per day | 14 | 10.6 | 9.4 | 9.5 | 4.5 to 14.9 |
| Transfers per day | 11 | 9.0 | 9.1 | 9.1 | 4.0 to 20.5 |

![Figure 11. Live forecasts with 80% and 95% intervals.](figures/09_live_forecast.png)

Recorded discharges are expected to exceed transfers by about 4 a day over the 28 days, yet care load is expected to rise slowly. This is the same gap described in Finding 3: the published flows miss some movements. The risk of exceeding 2,550 children is 35% within 14 days and 67% within 28 days. The risk of exceeding 2,700 within 28 days is 23%.

## 8. Dashboard

The Streamlit dashboard contains the four required modules (care load forecast chart, discharge demand panel, model selection and comparison, confidence intervals) and the three user controls (horizon selector, model toggle, scenario comparison). It also has an early-warning tab where planners enter their real capacity, and it accepts a newer CSV and re-fits every model.

**From signal to action.** The early-warning tab lists the signals behind the current risk, such as room below capacity, recent growth, and children in CBP custody, each with a suggestion. It also gives actions for the current band. The signals are patterns in the data, not proven causes.

**What-if scenarios are assumptions.** They show what care load would be if daily flows changed by a chosen amount. They do not show that any policy or intervention would produce that change. Establishing that would need an experiment or a causal study.

**Uploaded files are validated.** A file is refused if it has missing columns, unreadable or future dates, empty cells, text in number columns, negative or implausibly large values, or different values for the same date. The message names the row to fix. Exact duplicates are removed, and long gaps or sudden jumps raise a warning.

**Privacy.** The data are national daily totals with no personal records. Uploads are held in memory for up to 30 minutes and are not saved, and columns the model does not need are dropped. A password can be required through a server-side secret before the tool is used with non-public data.

![Figure 12. Early-warning tab of the dashboard.](figures/app_3_early_warning.png)

## 9. Recommendations

1. **Plan capacity on the upper bound, not the central forecast.** For mid-January 2026, that means about 2,790 places rather than 2,560.
2. **Review staffing when the 14-day breach probability passes the alarm level.** In testing, about two alarms in three were followed by a breach, so use ELEVATED risk to start preparation. At HIGH risk a breach followed on 88% of test days, which supports starting the surge plan.
3. **Use 1 to 14 day forecasts for staffing and 15 to 28 day forecasts for scenario planning.** For exponential smoothing, error is about four times larger at 15 to 28 days than in the first week.
4. **Publish weekend counts and all routes into care.** This would remove the largest known gap in the data.
5. **Re-run the model comparison every quarter.** The best model changed between 2024 and 2025.

## 10. Limitations and future work

- The models cannot foresee policy changes. Forecasts made in December 2024 for January 2025 were wrong by about 1,050 to 1,210 children for most models.
- Real capacity is unknown, so the capacity line is a stand-in.
- Scenarios are arithmetic on assumed flows, not causal estimates.
- The password option is basic protection. Use with non-public data would need individual accounts and audit logs.
- The data are national totals. They cannot guide decisions on a single shelter or child.
- Useful next steps are border-encounter data as a leading indicator, shelter-level capacity, and intervals that adapt faster after a sudden change.

## 11. Conclusion

Care load can be forecast well enough to support staffing decisions up to four weeks ahead, with typical errors of about 2% in the first week and 8% in weeks three and four. Simple statistical models were more reliable than machine learning on this short and unstable series. Their advantage appears when the system is changing. Combined with measured uncertainty and an alarm tested on unseen data, they turn a historical report into a planning tool.

## References

1. U.S. Department of Health and Human Services. *HHS Unaccompanied Alien Children Program* dataset, supplied by Unified Mentor.
2. Hyndman, R. J., & Athanasopoulos, G. (2021). *Forecasting: Principles and Practice* (3rd ed.). OTexts.
3. Box, G. E. P., & Jenkins, G. M. (1970). *Time Series Analysis: Forecasting and Control*. Holden-Day.
4. Winters, P. R. (1960). Forecasting sales by exponentially weighted moving averages. *Management Science*, 6(3), 324-342.
5. Breiman, L. (2001). Random forests. *Machine Learning*, 45(1), 5-32.
6. Friedman, J. H. (2001). Greedy function approximation: a gradient boosting machine. *Annals of Statistics*, 29(5), 1189-1232.
7. Diebold, F. X., & Mariano, R. S. (1995). Comparing predictive accuracy. *Journal of Business & Economic Statistics*, 13(3), 253-263.
8. Brier, G. W. (1950). Verification of forecasts expressed in terms of probability. *Monthly Weather Review*, 78(1), 1-3.
