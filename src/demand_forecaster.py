"""
demand_forecaster.py — Demand Forecasting for B2B Marketplace

Implements demand forecasting models for Lyft Business use cases:
  - Zone-level trip demand prediction using time-series features
  - Gradient boosting-style ensemble (decision stumps) for demand estimation
  - Supply-demand gap analysis and balancing metrics

Demonstrates the core forecasting algorithms used in ride-share and B2B
logistics platforms for driver allocation and capacity planning.
"""

from __future__ import annotations

import math
import random
from collections import defaultdict
from typing import Dict, List, Optional, Tuple


class TimeSeriesFeatureExtractor:
    """
    Extracts temporal and zone-level features for demand forecasting.
    Simulates the feature engineering pipeline used in ride-share demand models.
    """

    def extract(
        self,
        hour: int,
        day_of_week: int,
        zone_id: str,
        historical_demand: List[float],
        is_holiday: bool = False,
        weather_score: float = 1.0,
    ) -> List[float]:
        """
        Extract a feature vector for demand prediction.

        Features:
          [0]  hour_sin: cyclical encoding of hour (sin)
          [1]  hour_cos: cyclical encoding of hour (cos)
          [2]  day_sin: cyclical encoding of day-of-week (sin)
          [3]  day_cos: cyclical encoding of day-of-week (cos)
          [4]  is_peak_hour: 1 if rush hour (7-9am or 5-7pm), else 0
          [5]  is_weekend: 1 if Saturday or Sunday
          [6]  is_holiday: 1 if holiday
          [7]  weather_score: 0-1, lower = worse weather (higher demand)
          [8]  lag_1: demand from 1 hour ago
          [9]  lag_24: demand from 24 hours ago (same time yesterday)
          [10] rolling_mean_6: rolling mean of last 6 hours
          [11] zone_hash: normalized hash of zone_id
        """
        if not (0 <= hour <= 23):
            raise ValueError(f"hour must be 0-23, got {hour}")
        if not (0 <= day_of_week <= 6):
            raise ValueError(f"day_of_week must be 0-6, got {day_of_week}")

        hour_sin = math.sin(2 * math.pi * hour / 24)
        hour_cos = math.cos(2 * math.pi * hour / 24)
        day_sin = math.sin(2 * math.pi * day_of_week / 7)
        day_cos = math.cos(2 * math.pi * day_of_week / 7)

        is_peak = 1.0 if (7 <= hour <= 9 or 17 <= hour <= 19) else 0.0
        is_weekend = 1.0 if day_of_week >= 5 else 0.0

        lag_1 = historical_demand[-1] if len(historical_demand) >= 1 else 0.0
        lag_24 = historical_demand[-24] if len(historical_demand) >= 24 else 0.0
        rolling_6 = (
            sum(historical_demand[-6:]) / min(6, len(historical_demand))
            if historical_demand
            else 0.0
        )

        zone_hash = (abs(hash(zone_id)) % 1000) / 1000.0

        return [
            hour_sin,
            hour_cos,
            day_sin,
            day_cos,
            is_peak,
            is_weekend,
            float(is_holiday),
            weather_score,
            lag_1,
            lag_24,
            rolling_6,
            zone_hash,
        ]

    @property
    def feature_dim(self) -> int:
        return 12


class DecisionStump:
    """
    A single decision stump: splits on one feature at one threshold.
    Used as weak learners in the gradient boosting ensemble.
    """

    def __init__(self):
        self.feature_idx: int = 0
        self.threshold: float = 0.0
        self.left_value: float = 0.0
        self.right_value: float = 0.0
        self.is_fitted: bool = False

    def fit(
        self,
        X: List[List[float]],
        residuals: List[float],
        n_thresholds: int = 10,
    ) -> None:
        """Fit stump to minimize MSE on residuals."""
        if len(X) == 0:
            raise ValueError("X must not be empty")
        n_features = len(X[0])
        best_mse = float("inf")
        best_feat = 0
        best_thresh = 0.0
        best_left = 0.0
        best_right = 0.0

        for feat_idx in range(n_features):
            values = sorted(set(row[feat_idx] for row in X))
            if len(values) < 2:
                continue
            step = max(1, len(values) // n_thresholds)
            candidates = values[::step]
            for thresh in candidates:
                left_res = [r for row, r in zip(X, residuals) if row[feat_idx] <= thresh]
                right_res = [r for row, r in zip(X, residuals) if row[feat_idx] > thresh]
                if not left_res or not right_res:
                    continue
                left_mean = sum(left_res) / len(left_res)
                right_mean = sum(right_res) / len(right_res)
                mse = sum((r - left_mean) ** 2 for r in left_res) + sum(
                    (r - right_mean) ** 2 for r in right_res
                )
                if mse < best_mse:
                    best_mse = mse
                    best_feat = feat_idx
                    best_thresh = thresh
                    best_left = left_mean
                    best_right = right_mean

        self.feature_idx = best_feat
        self.threshold = best_thresh
        self.left_value = best_left
        self.right_value = best_right
        self.is_fitted = True

    def predict_one(self, x: List[float]) -> float:
        if not self.is_fitted:
            raise RuntimeError("Stump not fitted yet")
        return self.left_value if x[self.feature_idx] <= self.threshold else self.right_value

    def predict(self, X: List[List[float]]) -> List[float]:
        return [self.predict_one(x) for x in X]


class GradientBoostingForecaster:
    """
    Gradient boosting ensemble using decision stumps as weak learners.
    Trained on demand forecasting data (regression task).
    """

    def __init__(
        self,
        n_estimators: int = 20,
        learning_rate: float = 0.1,
        seed: int = 42,
    ):
        if n_estimators < 1:
            raise ValueError("n_estimators must be >= 1")
        if learning_rate <= 0:
            raise ValueError("learning_rate must be positive")
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self._rng = random.Random(seed)
        self.stumps: List[DecisionStump] = []
        self.initial_prediction: float = 0.0
        self.is_fitted: bool = False

    def fit(self, X: List[List[float]], y: List[float]) -> "GradientBoostingForecaster":
        if len(X) != len(y):
            raise ValueError("X and y must have the same length")
        if len(X) == 0:
            raise ValueError("Training data must not be empty")

        self.initial_prediction = sum(y) / len(y)
        predictions = [self.initial_prediction] * len(y)
        self.stumps = []

        for _ in range(self.n_estimators):
            residuals = [yi - pi for yi, pi in zip(y, predictions)]
            stump = DecisionStump()
            stump.fit(X, residuals)
            updates = stump.predict(X)
            predictions = [p + self.learning_rate * u for p, u in zip(predictions, updates)]
            self.stumps.append(stump)

        self.is_fitted = True
        return self

    def predict_one(self, x: List[float]) -> float:
        if not self.is_fitted:
            raise RuntimeError("Model not fitted yet")
        pred = self.initial_prediction
        for stump in self.stumps:
            pred += self.learning_rate * stump.predict_one(x)
        return max(pred, 0.0)

    def predict(self, X: List[List[float]]) -> List[float]:
        return [self.predict_one(x) for x in X]


class SupplyDemandAnalyzer:
    """
    Analyzes supply-demand gaps across zones and time periods.
    Computes imbalance metrics used for driver allocation and pricing decisions.
    """

    def __init__(self):
        self._zone_demand: Dict[str, List[float]] = defaultdict(list)
        self._zone_supply: Dict[str, List[float]] = defaultdict(list)

    def record(self, zone_id: str, demand: float, supply: float) -> None:
        if demand < 0:
            raise ValueError("demand must be >= 0")
        if supply < 0:
            raise ValueError("supply must be >= 0")
        self._zone_demand[zone_id].append(demand)
        self._zone_supply[zone_id].append(supply)

    def get_imbalance(self, zone_id: str) -> float:
        """Mean demand-supply gap for a zone. Positive = undersupply."""
        demands = self._zone_demand.get(zone_id, [])
        supplies = self._zone_supply.get(zone_id, [])
        if not demands:
            return 0.0
        n = min(len(demands), len(supplies))
        gaps = [demands[i] - supplies[i] for i in range(n)]
        return sum(gaps) / len(gaps)

    def get_imbalance_ratio(self, zone_id: str) -> float:
        """Demand / supply ratio. > 1 means undersupply."""
        demands = self._zone_demand.get(zone_id, [])
        supplies = self._zone_supply.get(zone_id, [])
        if not demands or not supplies:
            return 1.0
        mean_demand = sum(demands) / len(demands)
        mean_supply = sum(supplies) / len(supplies)
        if mean_supply == 0:
            return float("inf")
        return mean_demand / mean_supply

    def get_undersupplied_zones(self, threshold: float = 1.1) -> List[str]:
        return [
            zone for zone in self._zone_demand
            if self.get_imbalance_ratio(zone) > threshold
        ]

    def zones(self) -> List[str]:
        return list(self._zone_demand.keys())


def compute_mape(actual: List[float], predicted: List[float]) -> float:
    """Mean Absolute Percentage Error. Skips zero actuals."""
    if len(actual) != len(predicted):
        raise ValueError("actual and predicted must have same length")
    errors = [abs((a - p) / a) for a, p in zip(actual, predicted) if a != 0]
    return sum(errors) / len(errors) if errors else 0.0


def compute_rmse(actual: List[float], predicted: List[float]) -> float:
    """Root Mean Squared Error."""
    if len(actual) != len(predicted):
        raise ValueError("actual and predicted must have same length")
    if not actual:
        return 0.0
    return math.sqrt(sum((a - p) ** 2 for a, p in zip(actual, predicted)) / len(actual))
