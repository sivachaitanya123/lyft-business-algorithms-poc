"""
Tests for routing_optimizer.py — Routing and Matching Algorithms
"""

import math
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.routing_optimizer import (
    haversine_km,
    estimated_travel_minutes,
    TripRequest,
    Driver,
    MatchCostModel,
    GreedyMatcher,
    BatchAssignmentOptimizer,
    compute_average_pickup_distance,
    compute_match_rate,
)


# ---------------------------------------------------------------------------
# Haversine and Travel Time Tests
# ---------------------------------------------------------------------------

def test_haversine_same_point_is_zero():
    dist = haversine_km(37.7749, -122.4194, 37.7749, -122.4194)
    assert abs(dist) < 1e-6


def test_haversine_known_distance():
    # SF to LA is ~559 km
    dist = haversine_km(37.7749, -122.4194, 34.0522, -118.2437)
    assert 540 < dist < 580


def test_haversine_symmetry():
    d1 = haversine_km(37.7749, -122.4194, 34.0522, -118.2437)
    d2 = haversine_km(34.0522, -118.2437, 37.7749, -122.4194)
    assert abs(d1 - d2) < 1e-6


def test_estimated_travel_minutes_basic():
    # 30 km at 30 km/h = 60 minutes
    t = estimated_travel_minutes(30.0, base_speed_kmh=30.0, congestion_factor=1.0)
    assert abs(t - 60.0) < 1e-6


def test_estimated_travel_minutes_with_congestion():
    # Congestion doubles travel time
    t_no_congestion = estimated_travel_minutes(10.0, congestion_factor=1.0)
    t_congested = estimated_travel_minutes(10.0, congestion_factor=2.0)
    assert abs(t_congested - 2 * t_no_congestion) < 1e-6


def test_estimated_travel_minutes_invalid_speed_raises():
    try:
        estimated_travel_minutes(10.0, base_speed_kmh=0.0)
        assert False, "Should have raised ValueError"
    except ValueError:
        pass


def test_estimated_travel_minutes_invalid_congestion_raises():
    try:
        estimated_travel_minutes(10.0, congestion_factor=0.0)
        assert False, "Should have raised ValueError"
    except ValueError:
        pass


# ---------------------------------------------------------------------------
# TripRequest Tests
# ---------------------------------------------------------------------------

def test_trip_request_distance_positive():
    trip = TripRequest(
        "t1",
        pickup_lat=37.78, pickup_lon=-122.41,
        dropoff_lat=37.79, dropoff_lon=-122.40,
    )
    assert trip.trip_distance_km > 0


def test_trip_request_same_pickup_dropoff_zero():
    trip = TripRequest(
        "t2",
        pickup_lat=37.78, pickup_lon=-122.41,
        dropoff_lat=37.78, dropoff_lon=-122.41,
    )
    assert abs(trip.trip_distance_km) < 1e-6


# ---------------------------------------------------------------------------
# Driver Tests
# ---------------------------------------------------------------------------

def test_driver_distance_to_pickup():
    driver = Driver("d1", lat=37.77, lon=-122.43)
    trip = TripRequest("t1", 37.78, -122.41, 37.79, -122.40)
    dist = driver.distance_to_pickup_km(trip)
    assert dist > 0


# ---------------------------------------------------------------------------
# MatchCostModel Tests
# ---------------------------------------------------------------------------

def test_cost_model_returns_positive_cost():
    model = MatchCostModel()
    driver = Driver("d1", lat=37.77, lon=-122.43)
    trip = TripRequest("t1", 37.78, -122.41, 37.79, -122.40)
    cost = model.compute_cost(driver, trip)
    assert cost > 0


def test_cost_model_closer_driver_lower_cost():
    model = MatchCostModel()
    trip = TripRequest("t1", 37.78, -122.41, 37.79, -122.40)
    driver_close = Driver("d_close", lat=37.78, lon=-122.41)
    driver_far = Driver("d_far", lat=37.70, lon=-122.50)
    cost_close = model.compute_cost(driver_close, trip)
    cost_far = model.compute_cost(driver_far, trip)
    assert cost_close < cost_far


def test_cost_model_high_priority_lower_cost():
    model = MatchCostModel()
    driver = Driver("d1", lat=37.78, lon=-122.41)
    trip_low = TripRequest("t_low", 37.78, -122.41, 37.79, -122.40, priority=0.1)
    trip_high = TripRequest("t_high", 37.78, -122.41, 37.79, -122.40, priority=10.0)
    cost_low = model.compute_cost(driver, trip_low)
    cost_high = model.compute_cost(driver, trip_high)
    assert cost_high < cost_low


# ---------------------------------------------------------------------------
# GreedyMatcher Tests
# ---------------------------------------------------------------------------

def _make_trips_and_drivers(n: int = 3):
    trips = [
        TripRequest(f"t{i}", 37.78 + i * 0.01, -122.41, 37.79, -122.40)
        for i in range(n)
    ]
    drivers = [
        Driver(f"d{i}", lat=37.77 + i * 0.01, lon=-122.42)
        for i in range(n)
    ]
    return trips, drivers


def test_greedy_matcher_assigns_all_when_enough_drivers():
    trips, drivers = _make_trips_and_drivers(3)
    matcher = GreedyMatcher()
    assignments = matcher.match(trips, drivers)
    assert len(assignments) == 3


def test_greedy_matcher_partial_assignment():
    trips, drivers = _make_trips_and_drivers(5)
    drivers_subset = drivers[:2]
    matcher = GreedyMatcher()
    assignments = matcher.match(trips, drivers_subset)
    assert len(assignments) == 2


def test_greedy_matcher_no_drivers():
    trips, _ = _make_trips_and_drivers(3)
    matcher = GreedyMatcher()
    assignments = matcher.match(trips, [])
    assert len(assignments) == 0


def test_greedy_matcher_unmatched_trips():
    trips, drivers = _make_trips_and_drivers(3)
    matcher = GreedyMatcher()
    assignments = matcher.match(trips, drivers[:1])
    unmatched = matcher.get_unmatched_trips(trips, assignments)
    assert len(unmatched) == 2


def test_greedy_matcher_unavailable_drivers_skipped():
    trips, drivers = _make_trips_and_drivers(2)
    drivers[0].available = False
    matcher = GreedyMatcher()
    assignments = matcher.match(trips, drivers)
    driver_ids = [d for _, d, _ in assignments]
    assert drivers[0].driver_id not in driver_ids


# ---------------------------------------------------------------------------
# BatchAssignmentOptimizer Tests
# ---------------------------------------------------------------------------

def test_batch_optimizer_assigns_correctly():
    trips, drivers = _make_trips_and_drivers(3)
    optimizer = BatchAssignmentOptimizer()
    assignments = optimizer.assign(trips, drivers)
    assert len(assignments) == 3


def test_batch_optimizer_cost_matrix_shape():
    trips, drivers = _make_trips_and_drivers(2)
    optimizer = BatchAssignmentOptimizer()
    matrix = optimizer.build_cost_matrix(trips, drivers)
    assert len(matrix) == 2
    assert len(matrix[0]) == 2


def test_batch_optimizer_empty_trips():
    _, drivers = _make_trips_and_drivers(3)
    optimizer = BatchAssignmentOptimizer()
    assignments = optimizer.assign([], drivers)
    assert assignments == []


def test_batch_optimizer_empty_drivers():
    trips, _ = _make_trips_and_drivers(3)
    optimizer = BatchAssignmentOptimizer()
    assignments = optimizer.assign(trips, [])
    assert assignments == []


# ---------------------------------------------------------------------------
# Route Quality Metrics Tests
# ---------------------------------------------------------------------------

def test_average_pickup_distance_positive():
    trips, drivers = _make_trips_and_drivers(2)
    matcher = GreedyMatcher()
    assignments = matcher.match(trips, drivers)
    avg = compute_average_pickup_distance(assignments, trips, drivers)
    assert avg >= 0


def test_average_pickup_distance_empty_assignments():
    avg = compute_average_pickup_distance([], [], [])
    assert avg == 0.0


def test_match_rate_all_matched():
    rate = compute_match_rate(n_trips=5, n_assignments=5)
    assert abs(rate - 1.0) < 1e-9


def test_match_rate_partial():
    rate = compute_match_rate(n_trips=10, n_assignments=7)
    assert abs(rate - 0.7) < 1e-9


def test_match_rate_zero_trips():
    rate = compute_match_rate(n_trips=0, n_assignments=0)
    assert rate == 0.0
