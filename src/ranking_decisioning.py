"""
ranking_decisioning.py — Ranking and Decisioning Systems for Lyft Business

Implements ranking and eligibility decisioning algorithms for Lyft Business:
  - Pass eligibility scoring and decisioning for enterprise accounts
  - Trip offer ranking for Lyft Concierge and Travel products
  - Multi-criteria scoring with business rule integration

Demonstrates the ranking/decisioning patterns used in B2B marketplace platforms.
"""

from __future__ import annotations

import math
import random
from typing import Any, Dict, List, Optional, Tuple


# ---------------------------------------------------------------------------
# Eligibility Decisioning Engine
# ---------------------------------------------------------------------------

class EligibilityRule:
    """A single eligibility rule with a condition and score contribution."""

    def __init__(self, rule_id: str, description: str, weight: float = 1.0):
        self.rule_id = rule_id
        self.description = description
        self.weight = weight

    def evaluate(self, context: Dict[str, Any]) -> Tuple[bool, float]:
        """
        Evaluate the rule for a given context.

        Returns:
            (passed: bool, score_contribution: float)
        """
        raise NotImplementedError


class AccountBalanceRule(EligibilityRule):
    """Checks that enterprise account has sufficient balance."""

    def __init__(self, min_balance: float = 0.0):
        super().__init__(
            "balance_check",
            f"Account balance >= {min_balance}",
            weight=2.0,
        )
        self.min_balance = min_balance

    def evaluate(self, context: Dict[str, Any]) -> Tuple[bool, float]:
        balance = context.get("account_balance", 0.0)
        passed = balance >= self.min_balance
        score = min(balance / max(self.min_balance, 1.0), 1.0) * self.weight
        return passed, score


class TripCountRule(EligibilityRule):
    """Checks that user has taken enough trips on the platform."""

    def __init__(self, min_trips: int = 0):
        super().__init__(
            "trip_count_check",
            f"Total trips >= {min_trips}",
            weight=1.5,
        )
        self.min_trips = min_trips

    def evaluate(self, context: Dict[str, Any]) -> Tuple[bool, float]:
        trips = context.get("total_trips", 0)
        passed = trips >= self.min_trips
        score = min(trips / max(self.min_trips, 1), 1.0) * self.weight
        return passed, score


class GeographyRule(EligibilityRule):
    """Checks that the trip is within a supported service area."""

    def __init__(self, supported_zones: Optional[List[str]] = None):
        super().__init__(
            "geography_check",
            "Trip in supported service zone",
            weight=1.0,
        )
        self.supported_zones = set(supported_zones or ["SFO", "LAX", "NYC", "ORD", "BOS"])

    def evaluate(self, context: Dict[str, Any]) -> Tuple[bool, float]:
        zone = context.get("pickup_zone", "UNKNOWN")
        passed = zone in self.supported_zones
        score = 1.0 * self.weight if passed else 0.0
        return passed, score


class EligibilityDecisionEngine:
    """
    Multi-rule eligibility decisioning engine for Lyft Business Pass/Concierge.
    Evaluates a set of rules and produces a binary eligibility decision
    with a composite score for ranking eligible users.
    """

    def __init__(self, rules: Optional[List[EligibilityRule]] = None, require_all: bool = True):
        self.rules = rules or [
            AccountBalanceRule(min_balance=10.0),
            TripCountRule(min_trips=1),
            GeographyRule(),
        ]
        self.require_all = require_all

    def decide(self, context: Dict[str, Any]) -> Dict[str, Any]:
        """
        Run eligibility decision for a context dict.

        Returns:
            Dict with keys: eligible (bool), score (float), rule_results (list)
        """
        rule_results = []
        total_score = 0.0
        all_passed = True

        for rule in self.rules:
            passed, score_contribution = rule.evaluate(context)
            rule_results.append({
                "rule_id": rule.rule_id,
                "passed": passed,
                "score_contribution": score_contribution,
            })
            total_score += score_contribution
            if not passed:
                all_passed = False

        eligible = all_passed if self.require_all else any(
            r["passed"] for r in rule_results
        )

        return {
            "eligible": eligible,
            "score": total_score,
            "rule_results": rule_results,
        }

    def batch_decide(
        self, contexts: List[Dict[str, Any]]
    ) -> List[Dict[str, Any]]:
        """Run eligibility decision for a batch of contexts."""
        return [self.decide(ctx) for ctx in contexts]


# ---------------------------------------------------------------------------
# Trip Offer Ranker
# ---------------------------------------------------------------------------

class TripOfferFeatures:
    """Extracts features for ranking trip offers for a Lyft Business user."""

    def extract(
        self,
        offer: Dict[str, Any],
        user_context: Optional[Dict[str, Any]] = None,
    ) -> List[float]:
        """
        Extract ranking features from a trip offer.

        Features:
          [0] price (lower is better — negated for scoring)
          [1] eta_minutes (lower is better)
          [2] driver_rating
          [3] vehicle_type_score (luxury=1.0, standard=0.5, economy=0.2)
          [4] surge_multiplier (lower is better — negated)
          [5] account_discount (higher = better)
          [6] is_preferred_driver (1 if user's preferred driver)
          [7] historical_acceptance_rate
        """
        price = offer.get("price", 20.0)
        eta = offer.get("eta_minutes", 5.0)
        rating = offer.get("driver_rating", 4.5)
        vehicle_map = {"luxury": 1.0, "standard": 0.5, "economy": 0.2}
        vehicle_score = vehicle_map.get(offer.get("vehicle_type", "standard"), 0.5)
        surge = offer.get("surge_multiplier", 1.0)
        discount = offer.get("account_discount", 0.0)

        user_ctx = user_context or {}
        preferred_drivers = set(user_ctx.get("preferred_drivers", []))
        driver_id = offer.get("driver_id", "")
        is_preferred = 1.0 if driver_id in preferred_drivers else 0.0

        acceptance_rate = offer.get("historical_acceptance_rate", 0.85)

        return [
            -price,          # negated: higher score for lower price
            -eta,            # negated: higher score for lower ETA
            rating,
            vehicle_score,
            -surge,          # negated: higher score for lower surge
            discount,
            is_preferred,
            acceptance_rate,
        ]


class WeightedTripRanker:
    """
    Ranks trip offers using a weighted linear scoring model.
    Supports configurable feature weights for different product lines
    (Lyft Travel, Lyft Pass, Lyft Concierge).
    """

    # Default weights per feature index
    DEFAULT_WEIGHTS = [0.25, 0.30, 0.15, 0.10, 0.10, 0.05, 0.03, 0.02]

    def __init__(self, weights: Optional[List[float]] = None):
        self.weights = weights if weights is not None else self.DEFAULT_WEIGHTS
        if len(self.weights) != 8:
            raise ValueError("weights must have length 8")
        self.feature_extractor = TripOfferFeatures()

    def score_offer(
        self,
        offer: Dict[str, Any],
        user_context: Optional[Dict[str, Any]] = None,
    ) -> float:
        """Score a single trip offer."""
        features = self.feature_extractor.extract(offer, user_context)
        return sum(w * f for w, f in zip(self.weights, features))

    def rank_offers(
        self,
        offers: List[Dict[str, Any]],
        user_context: Optional[Dict[str, Any]] = None,
    ) -> List[Tuple[str, float]]:
        """
        Rank a list of trip offers.

        Returns:
            List of (offer_id, score) sorted by descending score.
        """
        scored = [
            (offer.get("offer_id", str(i)), self.score_offer(offer, user_context))
            for i, offer in enumerate(offers)
        ]
        return sorted(scored, key=lambda x: -x[1])

    def top_k_offers(
        self,
        offers: List[Dict[str, Any]],
        k: int = 3,
        user_context: Optional[Dict[str, Any]] = None,
    ) -> List[Tuple[str, float]]:
        """Return top-k ranked offers."""
        ranked = self.rank_offers(offers, user_context)
        return ranked[:k]


# ---------------------------------------------------------------------------
# Pass Redemption Scorer
# ---------------------------------------------------------------------------

class PassRedemptionScorer:
    """
    Scores and decides whether a Lyft Pass redemption should be approved
    for a given trip based on account policy, trip characteristics,
    and budget constraints.
    """

    def __init__(
        self,
        max_trip_value: float = 50.0,
        budget_utilization_threshold: float = 0.9,
    ):
        self.max_trip_value = max_trip_value
        self.budget_utilization_threshold = budget_utilization_threshold

    def score(self, trip_value: float, account_context: Dict[str, Any]) -> Dict[str, Any]:
        """
        Score a pass redemption request.

        Args:
            trip_value: Dollar value of the trip.
            account_context: Account-level context (budget, utilization, policy).

        Returns:
            Dict with: approved (bool), score (float), reason (str)
        """
        monthly_budget = account_context.get("monthly_budget", 500.0)
        current_spend = account_context.get("current_month_spend", 0.0)
        remaining = monthly_budget - current_spend
        utilization = current_spend / max(monthly_budget, 1.0)

        if trip_value > self.max_trip_value:
            return {"approved": False, "score": 0.0, "reason": "trip_value_exceeds_limit"}

        if trip_value > remaining:
            return {"approved": False, "score": 0.0, "reason": "insufficient_budget"}

        if utilization > self.budget_utilization_threshold:
            return {"approved": False, "score": 0.2, "reason": "budget_threshold_exceeded"}

        score = (1.0 - utilization) * (1.0 - trip_value / self.max_trip_value)
        return {"approved": True, "score": score, "reason": "approved"}
