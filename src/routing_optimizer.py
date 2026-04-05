"""
routing_optimizer.py — Routing Optimization for B2B Marketplace

Implements routing and matching algorithms for Lyft Business use cases:
  - Driver-trip matching using nearest-neighbor and cost-based heuristics
  - Route cost estimation combining ML-predicted travel time with distance
  - Batch assignment optimization for Lyft Concierge and managed fleets

Demonstrates operations research + ML hybrid approaches for marketplace routing.
"""

from __future__ import annotations

import math
import random
from typing import Dict, List, Optional, Tuple


# ---------------------------------------------------------------------------
# Geospatial Utilities
# ---------------------------------------------------------------------------

def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """
    Compute great-circle distance between two GPS coordinates in kilometers.
    Uses the Haversine formula.
    """
    R = 6371.0  # Earth radius in km
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlambda = math.radians(lon2 - lon1)
    a = math.sin(dphi / 2) ** 2 + math.cos(phi1) * math.cos(phi2) * math.sin(dlambda / 2) ** 2
    return 2 * R * math.asin(math.sqrt(a))


def estimated_travel_minutes(
    distance_km: float,
    base_speed_kmh: float = 30.0,
    congestion_factor: float = 1.0,
) -> float:
    """
    Estimate travel time in minutes given distance and congestion.

    Args:
        distance_km: Straight-line distance in km.
        base_speed_kmh: Base average road speed.
        congestion_factor: > 1 means slower (more congestion).

    Returns:
        Estimated travel time in minutes.
    """
    if base_speed_kmh <= 0:
        raise ValueError("base_speed_kmh must be positive")
    if congestion_factor <= 0:
        raise ValueError("congestion_factor must be positive")
    effective_speed = base_speed_kmh / congestion_factor
    return (distance_km / effective_speed) * 60.0


# ---------------------------------------------------------------------------
# Trip and Driver Data Models
# ---------------------------------------------------------------------------

class TripRequest:
    """Represents a Lyft Business trip request (Concierge / Travel / Pass)."""

    def __init__(
        self,
        trip_id: str,
        pickup_lat: float,
        pickup_lon: float,
        dropoff_lat: float,
        dropoff_lon: float,
        priority: float = 1.0,
        account_id: Optional[str] = None,
    ):
        self.trip_id = trip_id
        self.pickup_lat = pickup_lat
        self.pickup_lon = pickup_lon
        self.dropoff_lat = dropoff_lat
        self.dropoff_lon = dropoff_lon
        self.priority = priority
        self.account_id = account_id

    @property
    def trip_distance_km(self) -> float:
        return haversine_km(
            self.pickup_lat, self.pickup_lon,
            self.dropoff_lat, self.dropoff_lon,
        )


class Driver:
    """Represents an available driver in the Lyft Business fleet."""

    def __init__(
        self,
        driver_id: str,
        lat: float,
        lon: float,
        available: bool = True,
        rating: float = 4.8,
    ):
        self.driver_id = driver_id
        self.lat = lat
        self.lon = lon
        self.available = available
        self.rating = rating

    def distance_to_pickup_km(self, trip: TripRequest) -> float:
        return haversine_km(self.lat, self.lon, trip.pickup_lat, trip.pickup_lon)


# ---------------------------------------------------------------------------
# Cost Model for Driver-Trip Matching
# ---------------------------------------------------------------------------

class MatchCostModel:
    """
    Estimates the total cost of assigning a driver to a trip.
    Combines pickup distance, expected wait time, and trip priority weighting.
    """

    def __init__(
        self,
        pickup_weight: float = 0.5,
        wait_time_weight: float = 0.3,
        priority_weight: float = 0.2,
        congestion_factor: float = 1.2,
    ):
        self.pickup_weight = pickup_weight
        self.wait_time_weight = wait_time_weight
        self.priority_weight = priority_weight
        self.congestion_factor = congestion_factor

    def compute_cost(self, driver: Driver, trip: TripRequest) -> float:
        """
        Compute assignment cost for a driver-trip pair.
        Lower cost = better match.

        Returns:
            Assignment cost (lower is better).
        """
        pickup_km = driver.distance_to_pickup_km(trip)
        wait_minutes = estimated_travel_minutes(
            pickup_km, congestion_factor=self.congestion_factor
        )
        # Priority bonus: high-priority trips should be served faster
        priority_penalty = 1.0 / max(trip.priority, 0.1)
        return (
            self.pickup_weight * pickup_km
            + self.wait_time_weight * wait_minutes
            + self.priority_weight * priority_penalty
        )


# ---------------------------------------------------------------------------
# Greedy Nearest-Neighbor Matcher
# ---------------------------------------------------------------------------

class GreedyMatcher:
    """
    Assigns drivers to trips using a greedy nearest-neighbor heuristic.
    Iteratively picks the minimum-cost driver-trip pair until all trips
    are matched or no drivers remain.
    """

    def __init__(self, cost_model: Optional[MatchCostModel] = None):
        self.cost_model = cost_model or MatchCostModel()

    def match(
        self,
        trips: List[TripRequest],
        drivers: List[Driver],
    ) -> List[Tuple[str, str, float]]:
        """
        Greedily match trips to drivers by minimum cost.

        Args:
            trips: List of trip requests.
            drivers: List of available drivers.

        Returns:
            List of (trip_id, driver_id, cost) tuples for matched pairs.
        """
        available_drivers = [d for d in drivers if d.available]
        unmatched_trips = list(trips)
        assignments: List[Tuple[str, str, float]] = []

        while unmatched_trips and available_drivers:
            best_cost = float("inf")
            best_trip_idx = 0
            best_driver_idx = 0

            for ti, trip in enumerate(unmatched_trips):
                for di, driver in enumerate(available_drivers):
                    cost = self.cost_model.compute_cost(driver, trip)
                    if cost < best_cost:
                        best_cost = cost
                        best_trip_idx = ti
                        best_driver_idx = di

            trip = unmatched_trips.pop(best_trip_idx)
            driver = available_drivers.pop(best_driver_idx)
            assignments.append((trip.trip_id, driver.driver_id, best_cost))

        return assignments

    def get_unmatched_trips(
        self,
        trips: List[TripRequest],
        assignments: List[Tuple[str, str, float]],
    ) -> List[str]:
        """Return trip IDs that were not assigned."""
        matched_ids = {t for t, _, _ in assignments}
        return [t.trip_id for t in trips if t.trip_id not in matched_ids]


# ---------------------------------------------------------------------------
# Batch Optimizer (Hungarian-style greedy approximation)
# ---------------------------------------------------------------------------

class BatchAssignmentOptimizer:
    """
    Optimizes batch assignment of drivers to trips by minimizing total cost.
    Uses a cost matrix and greedy row-minimum assignment as an approximation
    of the Hungarian algorithm — suitable for real-time marketplace routing.
    """

    def __init__(self, cost_model: Optional[MatchCostModel] = None):
        self.cost_model = cost_model or MatchCostModel()

    def build_cost_matrix(
        self,
        trips: List[TripRequest],
        drivers: List[Driver],
    ) -> List[List[float]]:
        """
        Build a cost matrix of shape [n_trips x n_drivers].

        Returns:
            2D list where matrix[i][j] = cost of assigning driver j to trip i.
        """
        return [
            [self.cost_model.compute_cost(driver, trip) for driver in drivers]
            for trip in trips
        ]

    def assign(
        self,
        trips: List[TripRequest],
        drivers: List[Driver],
    ) -> List[Tuple[str, str, float]]:
        """
        Assign drivers to trips using cost matrix minimization.

        Returns:
            List of (trip_id, driver_id, cost) tuples.
        """
        if not trips or not drivers:
            return []

        available_drivers = [d for d in drivers if d.available]
        if not available_drivers:
            return []

        cost_matrix = self.build_cost_matrix(trips, available_drivers)
        n_trips = len(trips)
        n_drivers = len(available_drivers)

        assigned_drivers = set()
        assignments = []

        for i in range(min(n_trips, n_drivers)):
            row = cost_matrix[i]
            best_j = -1
            best_cost = float("inf")
            for j, cost in enumerate(row):
                if j not in assigned_drivers and cost < best_cost:
                    best_cost = cost
                    best_j = j
            if best_j >= 0:
                assignments.append(
                    (trips[i].trip_id, available_drivers[best_j].driver_id, best_cost)
                )
                assigned_drivers.add(best_j)

        return assignments


# ---------------------------------------------------------------------------
# Route Quality Metrics
# ---------------------------------------------------------------------------

def compute_average_pickup_distance(
    assignments: List[Tuple[str, str, float]],
    trips: List[TripRequest],
    drivers: List[Driver],
) -> float:
    """Compute average driver-to-pickup distance across all assignments."""
    if not assignments:
        return 0.0
    trip_map = {t.trip_id: t for t in trips}
    driver_map = {d.driver_id: d for d in drivers}
    total_dist = 0.0
    count = 0
    for trip_id, driver_id, _ in assignments:
        trip = trip_map.get(trip_id)
        driver = driver_map.get(driver_id)
        if trip and driver:
            total_dist += driver.distance_to_pickup_km(trip)
            count += 1
    return total_dist / count if count > 0 else 0.0


def compute_match_rate(
    n_trips: int, n_assignments: int
) -> float:
    """Fraction of trips successfully matched."""
    if n_trips == 0:
        return 0.0
    return n_assignments / n_trips
