"""
Production model monitoring: drift detection, data quality, and alerting.

Implements:
- Feature drift detection (PSI, KL-divergence, chi-square)
- Prediction distribution tracking and drift alerting
- Data quality gate (nulls, schema, range checks)
- Prometheus alert rule generator with multi-window SLO burn-rate
- Model degradation state machine with rollback trigger
"""
from __future__ import annotations
from dataclasses import dataclass, field
from typing import Optional
from enum import Enum
import math


class DriftSeverity(Enum):
    NONE = "none"
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"


class ModelHealthState(Enum):
    HEALTHY = "healthy"
    DEGRADED = "degraded"
    CRITICAL = "critical"
    ROLLED_BACK = "rolled_back"


PSI_THRESHOLDS = {
    "none": 0.1,
    "low": 0.2,
    "medium": 0.25,
    "high": 0.4,
}

KL_THRESHOLDS = {
    "none": 0.05,
    "low": 0.1,
    "medium": 0.2,
    "high": 0.3,
}


def compute_psi(expected: list[float], actual: list[float]) -> float:
    """Population Stability Index between two distributions."""
    if len(expected) != len(actual):
        raise ValueError("Distributions must have equal length")
    if not expected:
        raise ValueError("Distributions cannot be empty")
    eps = 1e-10
    psi = 0.0
    for e, a in zip(expected, actual):
        e = max(e, eps)
        a = max(a, eps)
        psi += (a - e) * math.log(a / e)
    return psi


def compute_kl_divergence(p: list[float], q: list[float]) -> float:
    """KL divergence D(P||Q)."""
    if len(p) != len(q):
        raise ValueError("Distributions must have equal length")
    eps = 1e-10
    return sum(pi * math.log(max(pi, eps) / max(qi, eps)) for pi, qi in zip(p, q))


def compute_chi_square(observed: list[float], expected: list[float]) -> float:
    """Chi-square statistic for categorical distribution drift."""
    if len(observed) != len(expected):
        raise ValueError("Distributions must have equal length")
    eps = 1e-10
    return sum((o - e) ** 2 / max(e, eps) for o, e in zip(observed, expected))


def classify_psi(psi: float) -> DriftSeverity:
    if psi < PSI_THRESHOLDS["none"]:
        return DriftSeverity.NONE
    if psi < PSI_THRESHOLDS["low"]:
        return DriftSeverity.LOW
    if psi < PSI_THRESHOLDS["medium"]:
        return DriftSeverity.MEDIUM
    if psi < PSI_THRESHOLDS["high"]:
        return DriftSeverity.HIGH
    return DriftSeverity.CRITICAL


@dataclass
class FeatureDriftReport:
    feature_name: str
    psi: float
    kl_divergence: float
    chi_square: float
    severity: DriftSeverity
    baseline_mean: float
    current_mean: float
    mean_shift_pct: float

    @property
    def requires_alert(self) -> bool:
        return self.severity in (DriftSeverity.MEDIUM, DriftSeverity.HIGH, DriftSeverity.CRITICAL)

    @property
    def requires_rollback(self) -> bool:
        return self.severity == DriftSeverity.CRITICAL


@dataclass
class DataQualityResult:
    table_name: str
    total_rows: int
    passed: bool
    null_violations: list[str] = field(default_factory=list)
    range_violations: list[str] = field(default_factory=list)
    schema_violations: list[str] = field(default_factory=list)
    null_rate: float = 0.0
    max_null_threshold: float = 0.05

    @property
    def violation_count(self) -> int:
        return len(self.null_violations) + len(self.range_violations) + len(self.schema_violations)


class DriftDetector:
    """Detects feature and prediction drift in production ML models."""

    def __init__(self, model_name: str, baseline_window_days: int = 30):
        self.model_name = model_name
        self.baseline_window_days = baseline_window_days
        self._feature_baselines: dict[str, list[float]] = {}
        self._drift_history: list[FeatureDriftReport] = []

    def register_baseline(self, feature_name: str, distribution: list[float]) -> None:
        if not distribution:
            raise ValueError(f"Baseline distribution for '{feature_name}' cannot be empty")
        total = sum(distribution)
        if total <= 0:
            raise ValueError(f"Baseline distribution for '{feature_name}' must have positive sum")
        self._feature_baselines[feature_name] = [v / total for v in distribution]

    def detect_drift(self, feature_name: str, current_distribution: list[float],
                     baseline_mean: float = 0.0,
                     current_mean: float = 0.0) -> FeatureDriftReport:
        if feature_name not in self._feature_baselines:
            raise ValueError(f"No baseline registered for feature '{feature_name}'")
        baseline = self._feature_baselines[feature_name]
        total = sum(current_distribution)
        if total <= 0:
            raise ValueError(f"Current distribution for '{feature_name}' must have positive sum")
        current_norm = [v / total for v in current_distribution]

        if len(baseline) != len(current_norm):
            raise ValueError("Baseline and current distributions must have equal length")

        psi = compute_psi(baseline, current_norm)
        kl = compute_kl_divergence(current_norm, baseline)
        chi = compute_chi_square(current_norm, baseline)
        severity = classify_psi(psi)

        mean_shift_pct = 0.0
        if baseline_mean != 0:
            mean_shift_pct = abs(current_mean - baseline_mean) / abs(baseline_mean) * 100

        report = FeatureDriftReport(
            feature_name=feature_name,
            psi=round(psi, 6),
            kl_divergence=round(kl, 6),
            chi_square=round(chi, 6),
            severity=severity,
            baseline_mean=baseline_mean,
            current_mean=current_mean,
            mean_shift_pct=round(mean_shift_pct, 2),
        )
        self._drift_history.append(report)
        return report

    def get_drift_summary(self) -> dict:
        if not self._drift_history:
            return {"status": "no_data", "features_checked": 0}
        critical = sum(1 for r in self._drift_history if r.severity == DriftSeverity.CRITICAL)
        high = sum(1 for r in self._drift_history if r.severity == DriftSeverity.HIGH)
        return {
            "model": self.model_name,
            "features_checked": len(self._drift_history),
            "critical_features": critical,
            "high_drift_features": high,
            "requires_rollback": critical > 0,
            "alerts_to_fire": sum(1 for r in self._drift_history if r.requires_alert),
        }


class DataQualityGate:
    """Validates data quality before model training or inference."""

    def __init__(self, max_null_rate: float = 0.05, required_columns: Optional[list[str]] = None):
        self.max_null_rate = max_null_rate
        self.required_columns = required_columns or []
        self._range_constraints: dict[str, tuple[float, float]] = {}

    def add_range_constraint(self, column: str, min_val: float, max_val: float) -> None:
        if min_val >= max_val:
            raise ValueError(f"min_val must be < max_val for column '{column}'")
        self._range_constraints[column] = (min_val, max_val)

    def validate(self, table_name: str, total_rows: int,
                 null_counts: dict[str, int],
                 present_columns: list[str],
                 value_ranges: Optional[dict[str, tuple[float, float]]] = None) -> DataQualityResult:
        null_violations = []
        range_violations = []
        schema_violations = []

        for col, count in null_counts.items():
            if total_rows > 0 and count / total_rows > self.max_null_rate:
                null_violations.append(f"{col}: {count}/{total_rows} nulls ({count/total_rows*100:.1f}%)")

        for col in self.required_columns:
            if col not in present_columns:
                schema_violations.append(f"Missing required column: {col}")

        if value_ranges:
            for col, (actual_min, actual_max) in value_ranges.items():
                if col in self._range_constraints:
                    expected_min, expected_max = self._range_constraints[col]
                    if actual_min < expected_min or actual_max > expected_max:
                        range_violations.append(
                            f"{col}: range [{actual_min}, {actual_max}] violates [{expected_min}, {expected_max}]"
                        )

        overall_null_count = sum(null_counts.values())
        null_rate = overall_null_count / (total_rows * max(len(null_counts), 1)) if total_rows > 0 else 0.0

        passed = not null_violations and not range_violations and not schema_violations
        return DataQualityResult(
            table_name=table_name,
            total_rows=total_rows,
            passed=passed,
            null_violations=null_violations,
            range_violations=range_violations,
            schema_violations=schema_violations,
            null_rate=round(null_rate, 4),
            max_null_threshold=self.max_null_rate,
        )


@dataclass
class SLOBurnRateAlert:
    slo_name: str
    window_short: str
    window_long: str
    burn_rate: float
    severity: str
    summary: str

    def to_prometheus_rule(self) -> str:
        return (
            f'- alert: {self.slo_name.replace(" ", "_")}_{self.severity.upper()}\n'
            f'  expr: (\n'
            f'    job:slo_error_rate:ratio_rate{self.window_short} > {self.burn_rate}\n'
            f'    and\n'
            f'    job:slo_error_rate:ratio_rate{self.window_long} > {self.burn_rate}\n'
            f'  )\n'
            f'  for: 1m\n'
            f'  labels:\n'
            f'    severity: {self.severity}\n'
            f'  annotations:\n'
            f'    summary: "{self.summary}"\n'
        )


class PrometheusAlertGenerator:
    """Generates Prometheus alert rules for model monitoring."""

    MODEL_SLO_ALERTS = [
        ("1h",  "5h",  14.4, "page",    "Model serving error rate critically high"),
        ("6h",  "30h", 6.0,  "warning", "Model serving error budget burning fast"),
        ("24h", "72h", 3.0,  "info",    "Model serving elevated error rate"),
    ]

    def generate_slo_alerts(self, model_name: str, slo_target: float = 0.999) -> list[SLOBurnRateAlert]:
        alerts = []
        for short, long, rate, severity, summary in self.MODEL_SLO_ALERTS:
            alerts.append(SLOBurnRateAlert(
                slo_name=f"{model_name}_availability",
                window_short=short,
                window_long=long,
                burn_rate=rate * (1 - slo_target),
                severity=severity,
                summary=f"{summary} ({model_name}, SLO={slo_target*100:.1f}%)",
            ))
        return alerts

    def generate_drift_alert(self, model_name: str, feature_name: str,
                             psi_threshold: float = 0.2) -> str:
        return (
            f'- alert: ModelFeatureDrift_{model_name}_{feature_name}\n'
            f'  expr: model_feature_psi{{model="{model_name}",feature="{feature_name}"}} > {psi_threshold}\n'
            f'  for: 5m\n'
            f'  labels:\n'
            f'    severity: warning\n'
            f'  annotations:\n'
            f'    summary: "Feature {feature_name} drift detected in {model_name}"\n'
        )

    def generate_latency_alert(self, model_name: str, p99_threshold_ms: float = 200.0) -> str:
        return (
            f'- alert: ModelLatencyHigh_{model_name}\n'
            f'  expr: histogram_quantile(0.99, rate(model_inference_duration_seconds_bucket{{model="{model_name}"}}[5m])) * 1000 > {p99_threshold_ms}\n'
            f'  for: 2m\n'
            f'  labels:\n'
            f'    severity: warning\n'
            f'  annotations:\n'
            f'    summary: "Model {model_name} P99 latency above {p99_threshold_ms}ms"\n'
        )


class ModelHealthMonitor:
    """State machine for model health tracking with rollback triggers."""

    def __init__(self, model_name: str,
                 accuracy_threshold: float = 0.80,
                 latency_p99_threshold_ms: float = 200.0,
                 error_rate_threshold: float = 0.05):
        self.model_name = model_name
        self.accuracy_threshold = accuracy_threshold
        self.latency_threshold = latency_p99_threshold_ms
        self.error_rate_threshold = error_rate_threshold
        self.state = ModelHealthState.HEALTHY
        self._incidents: list[dict] = []

    def evaluate(self, accuracy: float, error_rate: float,
                 latency_p99_ms: float, drift_severity: DriftSeverity) -> ModelHealthState:
        issues = []
        if accuracy < self.accuracy_threshold:
            issues.append(f"accuracy {accuracy:.3f} < {self.accuracy_threshold}")
        if error_rate > self.error_rate_threshold:
            issues.append(f"error_rate {error_rate:.3f} > {self.error_rate_threshold}")
        if latency_p99_ms > self.latency_threshold:
            issues.append(f"p99_latency {latency_p99_ms}ms > {self.latency_threshold}ms")

        if drift_severity == DriftSeverity.CRITICAL or (len(issues) >= 2 and accuracy < self.accuracy_threshold):
            new_state = ModelHealthState.CRITICAL
        elif issues or drift_severity in (DriftSeverity.HIGH, DriftSeverity.MEDIUM):
            new_state = ModelHealthState.DEGRADED
        else:
            new_state = ModelHealthState.HEALTHY

        if new_state != self.state:
            self._incidents.append({
                "previous_state": self.state.value,
                "new_state": new_state.value,
                "issues": issues,
                "drift": drift_severity.value,
            })
        self.state = new_state
        return self.state

    def trigger_rollback(self) -> dict:
        if self.state not in (ModelHealthState.CRITICAL, ModelHealthState.DEGRADED):
            raise ValueError(f"Cannot rollback from state: {self.state.value}")
        self.state = ModelHealthState.ROLLED_BACK
        return {
            "action": "rollback",
            "model": self.model_name,
            "reason": "automated rollback triggered by health monitor",
            "previous_incidents": len(self._incidents),
        }

    def get_incident_history(self) -> list[dict]:
        return list(self._incidents)
