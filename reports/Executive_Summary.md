---
title: "Executive Summary: Predictive Forecasting of Care Load & Placement Demand"
subtitle: "For HHS program leadership and capacity planners"
author: "Prakhar Porwal · Unified Mentor Project · December 2026"
---

**Care load is likely to rise slowly, from 2,484 children on 21 December 2025 to about 2,560 by mid-January 2026.** We recommend planning for up to 2,790, the top of the likely range.

| | Now | In 14 days | In 28 days | Likely range at 28 days |
|---|---|---|---|---|
| Children in HHS care | 2,484 | 2,519 | 2,559 | 2,393 to 2,790 |
| Discharges per day | 14 | 9 | 10 | 5 to 15 |
| Transfers in per day | 11 | 9 | 9 | 4 to 20 |

*The likely range is designed to contain the outcome 8 times in 10. When care load was changing fast in early 2025, it did so about 7 times in 10.*

![](figures/09_live_forecast.png)

## Recommended actions

1. **Plan staffed capacity for about 2,790 children in mid-January.** There is a 23% chance of passing 2,700 within 28 days.
2. **Prepare extra shelter, medical and caseworker cover when the 14-day alarm is raised.** In testing, load went over the line on 59% of days rated ELEVATED and 88% of days rated HIGH. Prepare at ELEVATED; start the surge plan at HIGH.
3. **Publish weekend figures and all routes into care.** Friday and Saturday counts are missing, and recorded transfers and discharges do not fully explain changes in care load.

## How far can the forecast be trusted?

We chose a model using data before 2025 and tested it on 2025. The figures below are from that test. The live forecast above uses SARIMA, which had the lowest error in 2025.

- **Accuracy.** The typical error was about 2% one week ahead and 8% three to four weeks ahead. That is 32% better than assuming nothing changes. Nearly all of the gain came in January and February 2025, when care load was falling fast. In stable months the forecast was about as good as the latest count.
- **Warning time.** The alarm caught all three periods of rising load in 2025, 13 days ahead on average. Three events are few, so this is encouraging rather than proven.
- **Daily discharges are much less predictable.** Use them as weekly totals.

## What it cannot do

- **It cannot foresee a policy change.** In early 2025 care load fell by about two thirds. Forecasts made just before that were wrong by about 1,100 children.
- **It does not know your real capacity.** Enter your staffed-bed figure in the dashboard to get a correct alarm.
- **It uses national totals.** It should not guide decisions about a single shelter or child.

## The dashboard

Planners can change the forecast period, compare models, test scenarios such as a tripling of intake, and upload newer data to refresh every forecast. Scenarios show the result of an assumed change; they do not prove that an action would cause it. The tool uses daily totals only and holds no personal records.
