# Databricks + MLflow Production MLOps Platform POC

A production-grade MLOps platform demonstrating end-to-end ML lifecycle management
using **Databricks** and **MLflow** — from training pipeline orchestration to
model serving, canary rollouts, and live drift monitoring.

Built as a proof-of-concept for a Senior MLOps Engineer contract role.

---

## What This Demonstrates

| Capability | Implementation |
|---|---|
| **MLflow Experiment Tracking** | Experiment management, run lifecycle, metric/param logging |
| **MLflow Model Registry** | Model registration, staged promotion (None→Staging→Production→Archived) |
| **Databricks Jobs/Workflows** | Job creation, run management, cluster sizing, cost estimation |
| **Delta Lake Feature Store** | Versioned feature tables, time-travel, vacuum, point-in-time reads |
| **Feature Drift Detection** | PSI, KL-divergence, chi-square with severity classification |
| **Data Quality Gate** | Null rate checks, schema validation, range constraints |
| **Model Health Monitor** | State machine: Healthy→Degraded→Critical→Rolled Back |
| **Prometheus Alert Rules** | Multi-window SLO burn-rate alerts (page/warning/info) |
| **Model Serving Endpoints** | Endpoint lifecycle, traffic splitting, A/B configuration |
| **Canary Rollouts** | Stepped rollout (5%→20%→50%→100%) with error-rate/latency gates |

---

## Architecture

```
Training Pipeline (Databricks Jobs)
        │
        ▼
Feature Store (Delta Lake) ──► Training ──► MLflow Tracking
                                              │
                                    MLflow Model Registry
                                    (None → Staging → Production)
                                              │
                                    Model Serving Endpoint
                                    (Canary Rollout: 5%→20%→50%→100%)
                                              │
                                    Production Monitoring
                                    (PSI drift │ Data Quality │ Health State)
                                              │
                                    Prometheus Alert Rules
                                    (SLO burn-rate │ Drift │ Latency)
```

---

## Project Structure

```
databricks-mlops-production-poc/
├── mlops/
│   ├── tracking.py      # MLflow experiment tracking + model registry
│   ├── pipeline.py      # Databricks Jobs/Workflows + Delta Lake feature store
│   ├── monitoring.py    # Drift detection, data quality, Prometheus alerts
│   └── serving.py       # Model serving endpoints + canary rollouts
├── tests/
│   └── test_mlops_platform.py  # 100+ tests
├── requirements.txt
└── README.md
```

---

## Running Tests

```bash
pip install pytest
pytest tests/ -v
```

All tests run with zero external dependencies (no Databricks or MLflow connection needed).

---

## Key Design Patterns

### MLflow Model Promotion Gate
```python
tracker.promote_to_production("fraud_clf", min_accuracy=0.85)
# Raises ValueError if staging model accuracy < threshold
# Archives current production version automatically
```

### Canary Rollout with Auto-Rollback
```python
rollout = mgr.start_canary_rollout("fraud_ep", new_version=4, old_version=3)
result = rollout.advance(observed_error_rate=0.001, observed_latency_ms=80.0)
# result["action"] == "advance" | "rollback" | "complete"
```

### Feature Drift Detection (PSI)
```python
detector.register_baseline("age", baseline_distribution)
report = detector.detect_drift("age", current_distribution)
# DriftSeverity: NONE | LOW | MEDIUM | HIGH | CRITICAL
```

### Multi-Window SLO Burn-Rate Alerts
```python
alerts = gen.generate_slo_alerts("fraud_scorer", slo_target=0.999)
# Generates: PAGE (1h/5h @ 14.4x), WARNING (6h/30h @ 6x), INFO (24h/72h @ 3x)
```

---

## Skills Demonstrated

- **Databricks**: Job/Workflow lifecycle, cluster management, cost estimation
- **Delta Lake**: Versioned tables, time-travel, vacuum, feature store patterns
- **MLflow**: Full experiment → registry → production promotion lifecycle
- **Model Monitoring**: PSI, KL-divergence, chi-square drift detection
- **Production Reliability**: Canary deployments, auto-rollback, SLO alerting
- **Python**: Clean OOP, dataclasses, enums, comprehensive testing
