"""
Tests for ranking_decisioning.py — Ranking and Decisioning Systems
"""

import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.ranking_decisioning import (
    AccountBalanceRule,
    TripCountRule,
    GeographyRule,
    EligibilityDecisionEngine,
    TripOfferFeatures,
    WeightedTripRanker,
    PassRedemptionScorer,
)


# ---------------------------------------------------------------------------
# AccountBalanceRule Tests
# ---------------------------------------------------------------------------

def test_balance_rule_passes_sufficient_balance():
    rule = AccountBalanceRule(min_balance=10.0)
    passed, score = rule.evaluate({"account_balance": 50.0})
    assert passed is True
    assert score > 0


def test_balance_rule_fails_insufficient_balance():
    rule = AccountBalanceRule(min_balance=100.0)
    passed, score = rule.evaluate({"account_balance": 5.0})
    assert passed is False


def test_balance_rule_missing_balance_key():
    rule = AccountBalanceRule(min_balance=0.0)
    passed, score = rule.evaluate({})
    assert passed is True  # 0 >= 0


# ---------------------------------------------------------------------------
# TripCountRule Tests
# ---------------------------------------------------------------------------

def test_trip_count_rule_passes():
    rule = TripCountRule(min_trips=5)
    passed, score = rule.evaluate({"total_trips": 10})
    assert passed is True


def test_trip_count_rule_fails():
    rule = TripCountRule(min_trips=10)
    passed, score = rule.evaluate({"total_trips": 3})
    assert passed is False


def test_trip_count_rule_missing_key():
    rule = TripCountRule(min_trips=0)
    passed, score = rule.evaluate({})
    assert passed is True


# ---------------------------------------------------------------------------
# GeographyRule Tests
# ---------------------------------------------------------------------------

def test_geography_rule_passes_supported_zone():
    rule = GeographyRule(supported_zones=["SFO", "LAX"])
    passed, score = rule.evaluate({"pickup_zone": "SFO"})
    assert passed is True
    assert score > 0


def test_geography_rule_fails_unsupported_zone():
    rule = GeographyRule(supported_zones=["SFO", "LAX"])
    passed, score = rule.evaluate({"pickup_zone": "TOKYO"})
    assert passed is False
    assert score == 0.0


def test_geography_rule_default_supported_zones():
    rule = GeographyRule()
    passed, _ = rule.evaluate({"pickup_zone": "NYC"})
    assert passed is True


# ---------------------------------------------------------------------------
# EligibilityDecisionEngine Tests
# ---------------------------------------------------------------------------

def _make_eligible_context():
    return {
        "account_balance": 200.0,
        "total_trips": 20,
        "pickup_zone": "SFO",
    }


def _make_ineligible_context():
    return {
        "account_balance": 0.0,
        "total_trips": 0,
        "pickup_zone": "MARS",
    }


def test_engine_eligible_context():
    engine = EligibilityDecisionEngine()
    result = engine.decide(_make_eligible_context())
    assert result["eligible"] is True
    assert result["score"] > 0
    assert len(result["rule_results"]) == 3


def test_engine_ineligible_context():
    engine = EligibilityDecisionEngine()
    result = engine.decide(_make_ineligible_context())
    assert result["eligible"] is False


def test_engine_batch_decide():
    engine = EligibilityDecisionEngine()
    contexts = [_make_eligible_context(), _make_ineligible_context()]
    results = engine.batch_decide(contexts)
    assert len(results) == 2
    assert results[0]["eligible"] is True
    assert results[1]["eligible"] is False


def test_engine_require_any_mode():
    """With require_all=False, one passing rule makes user eligible."""
    engine = EligibilityDecisionEngine(require_all=False)
    partial_ctx = {
        "account_balance": 200.0,  # this passes
        "total_trips": 0,          # this fails
        "pickup_zone": "MARS",     # this fails
    }
    result = engine.decide(partial_ctx)
    assert result["eligible"] is True


def test_engine_rule_results_structure():
    engine = EligibilityDecisionEngine()
    result = engine.decide(_make_eligible_context())
    for rr in result["rule_results"]:
        assert "rule_id" in rr
        assert "passed" in rr
        assert "score_contribution" in rr


# ---------------------------------------------------------------------------
# TripOfferFeatures Tests
# ---------------------------------------------------------------------------

def test_offer_features_length():
    extractor = TripOfferFeatures()
    offer = {
        "price": 15.0,
        "eta_minutes": 4.0,
        "driver_rating": 4.9,
        "vehicle_type": "luxury",
        "surge_multiplier": 1.0,
        "account_discount": 0.1,
        "driver_id": "d_123",
        "historical_acceptance_rate": 0.9,
    }
    features = extractor.extract(offer)
    assert len(features) == 8


def test_offer_features_price_negated():
    extractor = TripOfferFeatures()
    offer = {"price": 20.0}
    features = extractor.extract(offer)
    assert features[0] == -20.0


def test_offer_features_preferred_driver():
    extractor = TripOfferFeatures()
    offer = {"driver_id": "d_special"}
    user_ctx = {"preferred_drivers": ["d_special"]}
    features = extractor.extract(offer, user_context=user_ctx)
    assert features[6] == 1.0


def test_offer_features_non_preferred_driver():
    extractor = TripOfferFeatures()
    offer = {"driver_id": "d_random"}
    user_ctx = {"preferred_drivers": ["d_special"]}
    features = extractor.extract(offer, user_context=user_ctx)
    assert features[6] == 0.0


# ---------------------------------------------------------------------------
# WeightedTripRanker Tests
# ---------------------------------------------------------------------------

def _make_offers():
    return [
        {
            "offer_id": "offer_cheap",
            "price": 10.0,
            "eta_minutes": 5.0,
            "driver_rating": 4.5,
            "vehicle_type": "economy",
            "surge_multiplier": 1.0,
            "account_discount": 0.0,
            "historical_acceptance_rate": 0.8,
        },
        {
            "offer_id": "offer_premium",
            "price": 40.0,
            "eta_minutes": 2.0,
            "driver_rating": 5.0,
            "vehicle_type": "luxury",
            "surge_multiplier": 1.0,
            "account_discount": 0.2,
            "historical_acceptance_rate": 0.95,
        },
        {
            "offer_id": "offer_mid",
            "price": 20.0,
            "eta_minutes": 4.0,
            "driver_rating": 4.7,
            "vehicle_type": "standard",
            "surge_multiplier": 1.0,
            "account_discount": 0.05,
            "historical_acceptance_rate": 0.85,
        },
    ]


def test_ranker_returns_sorted_list():
    ranker = WeightedTripRanker()
    ranked = ranker.rank_offers(_make_offers())
    assert len(ranked) == 3
    scores = [s for _, s in ranked]
    assert scores == sorted(scores, reverse=True)


def test_ranker_top_k():
    ranker = WeightedTripRanker()
    top2 = ranker.top_k_offers(_make_offers(), k=2)
    assert len(top2) == 2


def test_ranker_invalid_weights_raises():
    try:
        WeightedTripRanker(weights=[0.1, 0.2])
        assert False, "Should have raised ValueError"
    except ValueError:
        pass


def test_ranker_score_is_float():
    ranker = WeightedTripRanker()
    score = ranker.score_offer(_make_offers()[0])
    assert isinstance(score, float)


# ---------------------------------------------------------------------------
# PassRedemptionScorer Tests
# ---------------------------------------------------------------------------

def test_pass_scorer_approves_valid_trip():
    scorer = PassRedemptionScorer(max_trip_value=50.0)
    result = scorer.score(
        trip_value=20.0,
        account_context={"monthly_budget": 500.0, "current_month_spend": 100.0}
    )
    assert result["approved"] is True
    assert result["score"] > 0


def test_pass_scorer_rejects_over_limit():
    scorer = PassRedemptionScorer(max_trip_value=30.0)
    result = scorer.score(
        trip_value=50.0,
        account_context={"monthly_budget": 500.0, "current_month_spend": 0.0}
    )
    assert result["approved"] is False
    assert result["reason"] == "trip_value_exceeds_limit"


def test_pass_scorer_rejects_over_budget():
    scorer = PassRedemptionScorer(max_trip_value=100.0)
    result = scorer.score(
        trip_value=50.0,
        account_context={"monthly_budget": 100.0, "current_month_spend": 90.0}
    )
    assert result["approved"] is False
    assert result["reason"] == "insufficient_budget"


def test_pass_scorer_rejects_at_threshold():
    # spend=85, budget=100, remaining=15 >= trip_value=10, but utilization=0.85 < 0.9
    # Use threshold=0.8 so utilization 0.85 > 0.8 triggers the threshold check
    scorer = PassRedemptionScorer(max_trip_value=50.0, budget_utilization_threshold=0.80)
    result = scorer.score(
        trip_value=10.0,
        account_context={"monthly_budget": 100.0, "current_month_spend": 85.0}
    )
    assert result["approved"] is False
    assert result["reason"] == "budget_threshold_exceeded"


def test_pass_scorer_score_in_zero_one():
    scorer = PassRedemptionScorer()
    result = scorer.score(
        trip_value=15.0,
        account_context={"monthly_budget": 200.0, "current_month_spend": 50.0}
    )
    if result["approved"]:
        assert 0.0 <= result["score"] <= 1.0
