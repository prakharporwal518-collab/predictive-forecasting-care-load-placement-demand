"""Forecasting models behind one interface.

    model.fit(daily, target)                  estimate parameters on the data given
    model.predict(daily, target, origins)     array (n_origins, HORIZON) of forecasts

``predict`` may be given newer data than ``fit`` saw: parameters stay fixed while the model
state is updated up to each origin, which is how a deployed forecaster behaves.
"""
from __future__ import annotations

import warnings

import numpy as np
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from statsmodels.tsa.exponential_smoothing.ets import ETSModel
from statsmodels.tsa.statespace.sarimax import SARIMAX

from .config import HORIZON, SEED
from .features import feature_names, supervised


class Persistence:
    """Naive: tomorrow equals today."""
    name, family = "Naive persistence", "Baseline"

    def fit(self, daily, target):
        return self

    def predict(self, daily, target, origins):
        y = daily[target].loc[origins].to_numpy()
        return np.repeat(y[:, None], HORIZON, axis=1)


class MovingAverage(Persistence):
    name = "Moving average (7d)"

    def predict(self, daily, target, origins):
        y = daily[target].rolling(7).mean().loc[origins].to_numpy()
        return np.repeat(y[:, None], HORIZON, axis=1)


class ExponentialSmoothing:
    """Holt-Winters on the log scale: damped trend + weekly seasonality."""
    name, family = "Exponential smoothing", "Statistical"

    @staticmethod
    def _model(y):
        return ETSModel(y, error="add", trend="add", damped_trend=True,
                        seasonal="add", seasonal_periods=7)

    def fit(self, daily, target):
        self.params_ = self._model(np.log1p(daily[target])).fit(disp=False, maxiter=300).params
        return self

    def predict(self, daily, target, origins):
        y = np.log1p(daily[target])
        return np.array([np.expm1(self._model(y.loc[:o]).smooth(self.params_).forecast(HORIZON))
                         for o in origins]).clip(min=0)


class Sarima:
    """Seasonal ARIMA on the log scale.

    Unreported days are passed as missing: the Kalman filter skips them, so this model
    never sees interpolated values. Orders were picked by AIC on data before the backtest.
    """
    name, family = "SARIMA", "Statistical"
    ORDERS = {"care_load": ((1, 1, 1), (1, 0, 1, 7)),
              "discharges": ((0, 1, 1), (1, 0, 1, 7)),
              "transfers": ((2, 1, 1), (0, 0, 1, 7))}

    @staticmethod
    def _series(daily, target):
        return np.log1p(daily[target]).where(daily["observed"])

    def fit(self, daily, target):
        order, seasonal = self.ORDERS[target]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            self.result_ = SARIMAX(self._series(daily, target), order=order,
                                   seasonal_order=seasonal).fit(disp=False, maxiter=100)
        return self

    def predict(self, daily, target, origins):
        y = self._series(daily, target)
        return np.array([np.expm1(self.result_.apply(y.loc[:o]).forecast(HORIZON))
                         for o in origins]).clip(min=0)


class _Tree:
    """One pooled model for all horizons; the horizon itself is a feature."""
    family = "Machine learning"

    def fit(self, daily, target):
        origins = daily.index[daily["observed"]]
        X = supervised(daily, target, origins)
        X = X[X["_scored"]].dropna()
        self.features_ = feature_names(X)
        self.model_ = self._estimator().fit(X[self.features_], X["_y"])
        return self

    def predict(self, daily, target, origins):
        X = supervised(daily, target, origins)[self.features_]
        change = self.model_.predict(X).reshape(len(origins), HORIZON)
        base = np.log1p(daily[target].loc[origins].to_numpy())[:, None]
        return np.expm1(base + change).clip(min=0)


class RandomForest(_Tree):
    name = "Random forest"

    def _estimator(self):
        return RandomForestRegressor(n_estimators=150, min_samples_leaf=20, max_features=0.4,
                                     max_samples=0.5, n_jobs=-1, random_state=SEED)


class GradientBoosting(_Tree):
    name = "Gradient boosting"

    def _estimator(self):
        return GradientBoostingRegressor(n_estimators=200, learning_rate=0.05, max_depth=4,
                                         min_samples_leaf=30, subsample=0.4, max_features=0.4,
                                         loss="huber", random_state=SEED)


MODELS = [Persistence, MovingAverage, ExponentialSmoothing, Sarima, RandomForest, GradientBoosting]
ENSEMBLE = "Ensemble average"
ENSEMBLE_MEMBERS = ["Exponential smoothing", "SARIMA", "Random forest", "Gradient boosting"]
MODEL_ORDER = [m.name for m in MODELS] + [ENSEMBLE]
FAMILY = {m.name: m.family for m in MODELS} | {ENSEMBLE: "Ensemble"}


def add_ensemble(preds: dict) -> dict:
    """Equal-weight average of the four non-baseline models (no tuned weights)."""
    preds[ENSEMBLE] = np.mean([preds[m] for m in ENSEMBLE_MEMBERS], axis=0)
    return preds
