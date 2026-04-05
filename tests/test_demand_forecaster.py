"""
Tests for demand_forecaster.py — Demand Forecasting for B2B Marketplace
"""

import math
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.demand_forecaster import (
    TimeSeriesFeatureExtractor,
    DecisionStump,
    GradientBoostingForecaster,
    SupplyDemandAnalyzer,
    compute_mape,
    compute_rmse,
)


# ---------------------------------------------------------------------------
# TimeSeriesFeatureExtractor Tests
# ---------------------------------------------------------------------------

def test_feature_extractor_output_length():
    extractor = TimeSeriesFeatureExtractor()
    features = extractor.extract(
        hour=8, day_of_week=1, zone_id="SFO_DOWNTOWN",
        historical_demand=[10.0, 12.0, 15.0]
    )
    assert len(features) == extractor.feature_dim


def test_feature_extractor_peak_hour_flagged():
    extractor = TimeSeriesFeatureExtractor()
    peak = extractor.extract(hour=8, day_of_week=1, zone_id="Z1", historical_demand=[])
    off_peak = extractor.extract(hour=14, day_of_week=1, zone_id="Z1", historical_demand=[])
    assert peak[4] == 1.0
    assert off_peak[4] == 0.0


def test_feature_extractor_weekend_flagged():
    extractor = TimeSeriesFeatureExtractor()
    weekday = extractor.extract(hour=10, day_of_week=2, zone_id="Z1", historical_demand=[])
    weekend = extractor.extract(hour=10, day_of_week=6, zone_id="Z1", historical_demand=[])
    assert weekday[5] == 0.0
    assert weekend[5] == 1.0


def test_feature_extractor_holiday_flagged():
    extractor = TimeSeriesFeatureExtractor()
    features = extractor.extract(
        hour=12, day_of_week=3, zone_id="Z1", historical_demand=[], is_holiday=True
    )
    assert features[6] == 1.0


def test_feature_extractor_lag_features():
    extractor = TimeSeriesFeatureExtractor()
    hist = list(range(1, 30))  # 29 values
    features = extractor.extract(hour=10, day_of_week=1, zone_id="Z1", historical_demand=hist)
    assert features[8] == hist[-1]  # lag_1
    assert features[9] == hist[-24]  # lag_24


def test_feature_extractor_empty_history():
    extractor = TimeSeriesFeatureExtractor()
    features = extractor.extract(hour=6, day_of_week=0, zone_id="Z1", historical_demand=[])
    assert features[8] == 0.0
    assert features[9] == 0.0
    assert features[10] == 0.0


def test_feature_extractor_invalid_hour():
    extractor = TimeSeriesFeatureExtractor()
    try:
        extractor.extract(hour=25, day_of_week=0, zone_id="Z1", historical_demand=[])
        assert False, "Should have raised ValueError"
    except ValueError:
        pass


def test_feature_extractor_invalid_day():
    extractor = TimeSeriesFeatureExtractor()
    try:
        extractor.extract(hour=10, day_of_week=7, zone_id="Z1", historical_demand=[])
        assert False, "Should have raised ValueError"
    except ValueError:
        pass


def test_feature_extractor_cyclical_encoding():
    extractor = TimeSeriesFeatureExtractor()
    features_0 = extractor.extract(hour=0, day_of_week=0, zone_id="Z1", historical_demand=[])
    features_12 = extractor.extract(hour=12, day_of_week=0, zone_id="Z1", historical_demand=[])
    # sin(0) = 0, sin(pi) = 0 approximately
    assert abs(features_0[0]) < 1e-9  # hour=0 -> sin=0
    assert abs(features_12[0]) < 1e-9  # hour=12 -> sin(pi)=0


# ---------------------------------------------------------------------------
# DecisionStump Tests
# ---------------------------------------------------------------------------

def test_stump_fits_simple_data():
    X = [[0.0], [0.0], [1.0], [1.0]]
    y = [0.0, 0.0, 1.0, 1.0]
    stump = DecisionStump()
    stump.fit(X, y)
    assert stump.is_fitted
    assert stump.predict_one([0.0]) < 0.6
    assert stump.predict_one([1.0]) > 0.4


def test_stump_predict_not_fitted_raises():
    stump = DecisionStump()
    try:
        stump.predict_one([1.0])
        assert False, "Should have raised RuntimeError"
    except RuntimeError:
        pass


def test_stump_predict_batch():
    X = [[0.0], [1.0], [0.5]]
    y = [0.0, 1.0, 0.5]
    stump = DecisionStump()
    stump.fit(X, y)
    preds = stump.predict([[0.0], [1.0]])
    assert len(preds) == 2


def test_stump_empty_data_raises():
    stump = DecisionStump()
    try:
        stump.fit([], [])
        assert False, "Should have raised ValueError"
    except ValueError:
        pass


# ---------------------------------------------------------------------------
# GradientBoostingForecaster Tests
# ---------------------------------------------------------------------------

def _make_synthetic_demand_data(n: int = 100, seed: int = 42):
    """Generate synthetic demand data with a simple pattern."""
    import random
    rng = random.Random(seed)
    extractor = TimeSeriesFeatureExtractor()
    X, y = [], []
    hist = [10.0] * 30
    for i in range(n):
        hour = i % 24
        dow = (i // 24) % 7
        feats = extractor.extract(hour=hour, day_of_week=dow, zone_id="Z1", historical_demand=hist)
        demand = 20.0 + 10.0 * (1 if 7 <= hour <= 9 or 17 <= hour <= 19 else 0) + rng.gauss(0, 1)
        demand = max(demand, 0.0)
        X.append(feats)
        y.append(demand)
        hist.append(demand)
    return X, y


def test_forecaster_fits_and_predicts():
    X, y = _make_synthetic_demand_data(100)
    model = GradientBoostingForecaster(n_estimators=10, learning_rate=0.1, seed=42)
    model.fit(X, y)
    assert model.is_fitted
    preds = model.predict(X[:10])
    assert len(preds) == 10
    for p in preds:
        assert p >= 0.0  # demand is non-negative


def test_forecaster_predictions_non_negative():
    X, y = _make_synthetic_demand_data(50)
    model = GradientBoostingForecaster(n_estimators=5, learning_rate=0.1, seed=1)
    model.fit(X, y)
    preds = model.predict(X)
    assert all(p >= 0.0 for p in preds)


def test_forecaster_invalid_n_estimators():
    try:
        GradientBoostingForecaster(n_estimators=0)
        assert False, "Should have raised ValueError"
    except ValueError:
        pass


def test_forecaster_invalid_learning_rate():
    try:
        GradientBoostingForecaster(learning_rate=0.0)
        assert False, "Should have raised ValueError"
    except ValueError:
        pass


def test_forecaster_mismatched_X_y_raises():
    model = GradientBoostingForecaster()
    try:
        model.fit([[1.0, 2.0], [3.0, 4.0]], [1.0])
        assert False, "Should have raised ValueError"
    except ValueError:
        pass


def test_forecaster_predict_before_fit_raises():
    model = GradientBoostingForecaster()
    try:
        model.predict_one([1.0, 2.0, 3.0])
        assert False, "Should have raised RuntimeError"
    except RuntimeError:
        pass


# ---------------------------------------------------------------------------
# SupplyDemandAnalyzer Tests
# ---------------------------------------------------------------------------

def test_analyzer_record_and_imbalance():
    analyzer = SupplyDemandAnalyzer()
    analyzer.record("SFO_DOWNTOWN", demand=100, supply=80)
    assert abs(analyzer.get_imbalance("SFO_DOWNTOWN") - 20.0) < 1e-9


def test_analyzer_imbalance_zero_for_unknown_zone():
    analyzer = SupplyDemandAnalyzer()
    assert analyzer.get_imbalance("UNKNOWN") == 0.0


def test_analyzer_imbalance_ratio_undersupply():
    analyzer = SupplyDemandAnalyzer()
    analyzer.record("Z1", demand=120, supply=80)
    ratio = analyzer.get_imbalance_ratio("Z1")
    assert ratio > 1.0


def test_analyzer_imbalance_ratio_oversupply():
    analyzer = SupplyDemandAnalyzer()
    analyzer.record("Z2", demand=50, supply=100)
    ratio = analyzer.get_imbalance_ratio("Z2")
    assert ratio < 1.0


def test_analyzer_undersupplied_zones():
    analyzer = SupplyDemandAnalyzer()
    analyzer.record("Z1", demand=120, supply=80)
    analyzer.record("Z2", demand=80, supply=80)
    undersupplied = analyzer.get_undersupplied_zones(threshold=1.1)
    assert "Z1" in undersupplied
    assert "Z2" not in undersupplied


def test_analyzer_invalid_negative_demand_raises():
    analyzer = SupplyDemandAnalyzer()
    try:
        analyzer.record("Z1", demand=-10, supply=80)
        assert False, "Should have raised ValueError"
    except ValueError:
        pass


def test_analyzer_invalid_negative_supply_raises():
    analyzer = SupplyDemandAnalyzer()
    try:
        analyzer.record("Z1", demand=80, supply=-10)
        assert False, "Should have raised ValueError"
    except ValueError:
        pass


# ---------------------------------------------------------------------------
# Metrics Tests
# ---------------------------------------------------------------------------

def test_mape_zero_error():
    actual = [10.0, 20.0, 30.0]
    predicted = [10.0, 20.0, 30.0]
    assert compute_mape(actual, predicted) == 0.0


def test_mape_known_value():
    actual = [100.0]
    predicted = [110.0]
    assert abs(compute_mape(actual, predicted) - 0.1) < 1e-9


def test_mape_skips_zeros():
    actual = [0.0, 100.0]
    predicted = [50.0, 110.0]
    mape = compute_mape(actual, predicted)
    assert abs(mape - 0.1) < 1e-9


def test_mape_mismatched_lengths_raises():
    try:
        compute_mape([1.0, 2.0], [1.0])
        assert False, "Should have raised ValueError"
    except ValueError:
        pass


def test_rmse_zero_error():
    assert compute_rmse([5.0, 10.0], [5.0, 10.0]) == 0.0


def test_rmse_known_value():
    actual = [0.0, 0.0]
    predicted = [3.0, 4.0]
    rmse = compute_rmse(actual, predicted)
    assert abs(rmse - math.sqrt(12.5)) < 1e-9


def test_rmse_mismatched_raises():
    try:
        compute_rmse([1.0], [1.0, 2.0])
        assert False, "Should have raised ValueError"
    except ValueError:
        pass
