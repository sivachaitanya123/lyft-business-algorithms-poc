# lyft-business-algorithms-poc

**Lyft Business Algorithms Proof of Concept — Demand Forecasting, Routing Optimization, Ranking & Decisioning**

Demonstrates production-grade ML and optimization algorithm patterns for B2B marketplace platforms: demand forecasting with gradient boosting, routing optimization for driver-trip matching, and ranking/decisioning systems for enterprise products.

## What This Demonstrates

- **Demand Forecasting**: Gradient boosting ensemble with time-series features (cyclical hour/day encoding, lag features, rolling means) for zone-level trip demand prediction — directly applicable to Lyft Travel, Pass, and Concierge capacity planning
- **Routing Optimization**: Driver-trip matching using cost-based greedy assignment and batch optimization with Haversine distance, congestion-adjusted travel time, and priority weighting — the core algorithm for Lyft Business fleet dispatch
- **Ranking & Decisioning**: Multi-rule eligibility engine for Pass/Concierge decisions, weighted trip offer ranking, and budget-aware pass redemption scoring for enterprise accounts

## Structure

```
lyft-business-algorithms-poc/
├── src/
│   ├── demand_forecaster.py      # Gradient boosting demand forecasting + supply-demand analysis
│   ├── routing_optimizer.py      # Driver-trip matching, cost models, batch assignment
│   └── ranking_decisioning.py    # Eligibility engine, trip offer ranker, pass scorer
├── tests/
│   ├── test_demand_forecaster.py # Tests for forecasting module
│   ├── test_routing_optimizer.py # Tests for routing module
│   └── test_ranking_decisioning.py # Tests for ranking/decisioning module
└── README.md
```

## Running Tests

```bash
pytest tests/ -v
```

All tests use Python stdlib only — no external dependencies required.

## Relevance to Lyft Business Algorithms Role

The Lyft Business Algorithms team owns exactly these systems:
- Demand forecasting drives driver supply allocation across Lyft Travel, Pass, and Concierge
- Routing and matching algorithms power trip-to-driver assignment for managed fleets
- Ranking and decisioning systems govern Pass eligibility and offer selection for enterprise accounts
