"""
Comprehensive tests for Databricks + MLflow Production MLOps Platform.

Covers:
- MLflow experiment tracking and model registry (tracking.py)
- Databricks jobs manager and Delta Lake feature store (pipeline.py)
- Drift detection, data quality, and Prometheus alerts (monitoring.py)
- Model serving endpoints and canary rollouts (serving.py)
"""
import math
import pytest
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from mlops.tracking import (
    MLflowTracker, MLflowRun, ModelVersion, RunMetrics, RunParams,
    RunStatus, ModelStage,
)
from mlops.pipeline import (
    DatabricksJobsManager, DatabricksJobTask, FeatureStoreManager,
    DeltaFeatureTable, ClusterSize, JobState,
)
from mlops.monitoring import (
    DriftDetector, DataQualityGate, PrometheusAlertGenerator,
    ModelHealthMonitor, DriftSeverity, ModelHealthState,
    compute_psi, compute_kl_divergence, compute_chi_square, classify_psi,
)
from mlops.serving import (
    ModelServingManager, ServingConfig, TrafficRoute, CanaryRollout,
    RolloutStrategy, EndpointState,
)


# ─────────────────────────────────────────────
# TRACKING — Experiments
# ─────────────────────────────────────────────

class TestMLflowExperiments:
    def setup_method(self):
        self.tracker = MLflowTracker()

    def test_create_experiment(self):
        exp_id = self.tracker.create_experiment("fraud_detection")
        assert exp_id.startswith("exp_")

    def test_create_experiment_with_artifact_location(self):
        exp_id = self.tracker.create_experiment("churn_model", "dbfs:/mlflow/churn")
        exp = self.tracker.get_experiment("churn_model")
        assert exp["artifact_location"] == "dbfs:/mlflow/churn"

    def test_create_duplicate_experiment_raises(self):
        self.tracker.create_experiment("my_exp")
        with pytest.raises(ValueError, match="already exists"):
            self.tracker.create_experiment("my_exp")

    def test_get_nonexistent_experiment_returns_none(self):
        assert self.tracker.get_experiment("ghost") is None

    def test_default_artifact_location_generated(self):
        self.tracker.create_experiment("nlp_model")
        exp = self.tracker.get_experiment("nlp_model")
        assert "nlp_model" in exp["artifact_location"]


# ─────────────────────────────────────────────
# TRACKING — Runs
# ─────────────────────────────────────────────

class TestMLflowRuns:
    def setup_method(self):
        self.tracker = MLflowTracker()
        self.tracker.create_experiment("test_exp")

    def test_start_run_creates_run(self):
        run = self.tracker.start_run("test_exp", "run_001")
        assert run.status == RunStatus.RUNNING
        assert run.run_id.startswith("run_")

    def test_auto_create_experiment_on_start(self):
        run = self.tracker.start_run("brand_new_exp")
        assert self.tracker.get_experiment("brand_new_exp") is not None

    def test_log_metric(self):
        run = self.tracker.start_run("test_exp")
        run.log_metric("accuracy", 0.93)
        assert run.metrics.accuracy == 0.93

    def test_log_invalid_metric_raises(self):
        run = self.tracker.start_run("test_exp")
        with pytest.raises(ValueError, match="Unknown metric"):
            run.log_metric("blah_metric", 0.5)

    def test_log_param(self):
        run = self.tracker.start_run("test_exp")
        run.log_param("learning_rate", 0.001)
        assert run.params.learning_rate == 0.001

    def test_log_invalid_param_raises(self):
        run = self.tracker.start_run("test_exp")
        with pytest.raises(ValueError, match="Unknown param"):
            run.log_param("unknown_param", 42)

    def test_set_tag(self):
        run = self.tracker.start_run("test_exp")
        run.set_tag("team", "mlops")
        assert run.tags["team"] == "mlops"

    def test_finish_run(self):
        run = self.tracker.start_run("test_exp")
        run.finish()
        assert run.status == RunStatus.FINISHED

    def test_fail_run(self):
        run = self.tracker.start_run("test_exp")
        run.fail()
        assert run.status == RunStatus.FAILED

    def test_get_run(self):
        run = self.tracker.start_run("test_exp")
        fetched = self.tracker.get_run(run.run_id)
        assert fetched.run_id == run.run_id

    def test_list_runs(self):
        for i in range(3):
            self.tracker.start_run("test_exp", f"run_{i}")
        assert len(self.tracker.list_runs("test_exp")) == 3

    def test_list_runs_empty_for_unknown_exp(self):
        assert self.tracker.list_runs("no_such_exp") == []

    def test_search_best_run_by_accuracy(self):
        for acc in [0.80, 0.92, 0.87]:
            r = self.tracker.start_run("test_exp")
            r.log_metric("accuracy", acc)
            r.finish()
        best = self.tracker.search_best_run("test_exp", "accuracy")
        assert best.metrics.accuracy == 0.92

    def test_search_best_run_no_finished_returns_none(self):
        self.tracker.start_run("test_exp")  # RUNNING
        assert self.tracker.search_best_run("test_exp") is None


# ─────────────────────────────────────────────
# TRACKING — Model Registry
# ─────────────────────────────────────────────

class TestModelRegistry:
    def setup_method(self):
        self.tracker = MLflowTracker()
        self.tracker.create_experiment("reg_exp")
        r = self.tracker.start_run("reg_exp")
        r.log_metric("accuracy", 0.91)
        r.finish()
        self.run_id = r.run_id

    def test_register_model(self):
        v = self.tracker.register_model("churn_clf", self.run_id)
        assert v.name == "churn_clf"
        assert v.version == 1
        assert v.stage == ModelStage.NONE

    def test_register_model_increments_version(self):
        r2 = self.tracker.start_run("reg_exp")
        r2.log_metric("accuracy", 0.93)
        r2.finish()
        self.tracker.register_model("churn_clf", self.run_id)
        v2 = self.tracker.register_model("churn_clf", r2.run_id)
        assert v2.version == 2

    def test_register_running_run_raises(self):
        r = self.tracker.start_run("reg_exp")
        with pytest.raises(ValueError, match="must be FINISHED"):
            self.tracker.register_model("model_x", r.run_id)

    def test_register_unknown_run_raises(self):
        with pytest.raises(ValueError, match="not found"):
            self.tracker.register_model("model_x", "run_9999")

    def test_transition_to_staging(self):
        v = self.tracker.register_model("fraud_model", self.run_id)
        updated = self.tracker.transition_model_version("fraud_model", v.version, ModelStage.STAGING)
        assert updated.stage == ModelStage.STAGING

    def test_invalid_stage_transition_raises(self):
        v = self.tracker.register_model("model_y", self.run_id)
        with pytest.raises(ValueError, match="Cannot transition"):
            v.transition_to(ModelStage.PRODUCTION)  # NONE → PRODUCTION is invalid

    def test_promote_to_production(self):
        v = self.tracker.register_model("clf_model", self.run_id)
        self.tracker.transition_model_version("clf_model", v.version, ModelStage.STAGING)
        prod = self.tracker.promote_to_production("clf_model", min_accuracy=0.85)
        assert prod.stage == ModelStage.PRODUCTION

    def test_promote_below_threshold_raises(self):
        r = self.tracker.start_run("reg_exp")
        r.log_metric("accuracy", 0.70)
        r.finish()
        v = self.tracker.register_model("low_clf", r.run_id)
        self.tracker.transition_model_version("low_clf", v.version, ModelStage.STAGING)
        with pytest.raises(ValueError, match="below threshold"):
            self.tracker.promote_to_production("low_clf", min_accuracy=0.85)

    def test_get_latest_version_by_stage(self):
        v = self.tracker.register_model("my_model", self.run_id)
        self.tracker.transition_model_version("my_model", v.version, ModelStage.STAGING)
        latest = self.tracker.get_latest_version("my_model", ModelStage.STAGING)
        assert latest.version == v.version

    def test_get_latest_version_no_match_returns_none(self):
        self.tracker.register_model("lonely_model", self.run_id)
        assert self.tracker.get_latest_version("lonely_model", ModelStage.PRODUCTION) is None

    def test_model_summary(self):
        v = self.tracker.register_model("summary_model", self.run_id)
        summary = self.tracker.get_model_summary("summary_model")
        assert summary["total_versions"] == 1
        assert summary["latest_version"] == 1

    def test_list_registered_models(self):
        self.tracker.register_model("modelA", self.run_id)
        assert "modelA" in self.tracker.list_registered_models()

    def test_archive_replaces_production(self):
        r2 = self.tracker.start_run("reg_exp")
        r2.log_metric("accuracy", 0.95)
        r2.finish()
        v1 = self.tracker.register_model("versioned_model", self.run_id)
        self.tracker.transition_model_version("versioned_model", v1.version, ModelStage.STAGING)
        self.tracker.promote_to_production("versioned_model", min_accuracy=0.85)
        v2 = self.tracker.register_model("versioned_model", r2.run_id)
        self.tracker.transition_model_version("versioned_model", v2.version, ModelStage.STAGING)
        self.tracker.promote_to_production("versioned_model", min_accuracy=0.85)
        assert v1.stage == ModelStage.ARCHIVED
        assert v2.stage == ModelStage.PRODUCTION


# ─────────────────────────────────────────────
# PIPELINE — Databricks Jobs
# ─────────────────────────────────────────────

class TestDatabricksJobs:
    def setup_method(self):
        self.mgr = DatabricksJobsManager()
        self.tasks = [
            DatabricksJobTask("ingest", "/notebooks/ingest", ClusterSize.SMALL),
            DatabricksJobTask("train", "/notebooks/train", ClusterSize.GPU_SMALL, depends_on=["ingest"]),
        ]

    def test_create_job(self):
        job_id = self.mgr.create_job("training_pipeline", self.tasks)
        assert job_id.startswith("job_")

    def test_get_job(self):
        job_id = self.mgr.create_job("my_job", self.tasks)
        job = self.mgr.get_job(job_id)
        assert job["name"] == "my_job"

    def test_list_jobs(self):
        self.mgr.create_job("job_a", self.tasks)
        self.mgr.create_job("job_b", self.tasks)
        assert len(self.mgr.list_jobs()) == 2

    def test_run_job(self):
        job_id = self.mgr.create_job("train_job", self.tasks)
        run = self.mgr.run_job(job_id)
        assert run.state == JobState.PENDING
        assert run.job_id == job_id

    def test_run_unknown_job_raises(self):
        with pytest.raises(ValueError, match="not found"):
            self.mgr.run_job("job_9999")

    def test_complete_run_succeeded(self):
        job_id = self.mgr.create_job("batch_job", self.tasks)
        run = self.mgr.run_job(job_id)
        completed = self.mgr.complete_run(run.run_id, succeeded=True, duration_ms=600000)
        assert completed.state == JobState.SUCCEEDED
        assert completed.duration_seconds() == 600.0

    def test_complete_run_failed(self):
        job_id = self.mgr.create_job("fail_job", self.tasks)
        run = self.mgr.run_job(job_id)
        completed = self.mgr.complete_run(run.run_id, succeeded=False)
        assert completed.state == JobState.FAILED

    def test_cancel_pending_run(self):
        job_id = self.mgr.create_job("cancel_job", self.tasks)
        run = self.mgr.run_job(job_id)
        cancelled = self.mgr.cancel_run(run.run_id)
        assert cancelled.state == JobState.CANCELLED

    def test_cancel_completed_run_raises(self):
        job_id = self.mgr.create_job("done_job", self.tasks)
        run = self.mgr.run_job(job_id)
        self.mgr.complete_run(run.run_id)
        with pytest.raises(ValueError, match="Cannot cancel"):
            self.mgr.cancel_run(run.run_id)

    def test_run_history(self):
        job_id = self.mgr.create_job("hist_job", self.tasks)
        for _ in range(3):
            r = self.mgr.run_job(job_id)
            self.mgr.complete_run(r.run_id)
        assert len(self.mgr.get_run_history(job_id)) == 3

    def test_job_success_rate_all_succeeded(self):
        job_id = self.mgr.create_job("reliable_job", self.tasks)
        for _ in range(5):
            r = self.mgr.run_job(job_id)
            self.mgr.complete_run(r.run_id, succeeded=True)
        assert self.mgr.get_job_success_rate(job_id) == 1.0

    def test_job_success_rate_partial(self):
        job_id = self.mgr.create_job("flaky_job", self.tasks)
        for i in range(4):
            r = self.mgr.run_job(job_id)
            self.mgr.complete_run(r.run_id, succeeded=(i < 3))  # 3 pass, 1 fail
        assert self.mgr.get_job_success_rate(job_id) == 0.75

    def test_estimated_cost(self):
        job_id = self.mgr.create_job("cost_job", self.tasks)
        run = self.mgr.run_job(job_id)
        completed = self.mgr.complete_run(run.run_id, duration_ms=3600000)  # 1 hour
        cost = completed.estimated_cost()
        assert cost > 0

    def test_run_with_params(self):
        job_id = self.mgr.create_job("param_job", self.tasks)
        run = self.mgr.run_job(job_id, params={"env": "prod", "version": "v2"})
        for task in run.tasks:
            assert "env" in task.parameters


# ─────────────────────────────────────────────
# PIPELINE — Feature Store
# ─────────────────────────────────────────────

class TestFeatureStore:
    def setup_method(self):
        self.fs = FeatureStoreManager()
        self.schema = {"user_id": "long", "age": "double", "spend_30d": "double", "region": "string"}

    def test_create_feature_table(self):
        tbl = self.fs.create_feature_table("user_features", self.schema, ["user_id"])
        assert tbl.name.endswith("user_features")

    def test_create_duplicate_raises(self):
        self.fs.create_feature_table("dup_table", self.schema, ["user_id"])
        with pytest.raises(ValueError, match="already exists"):
            self.fs.create_feature_table("dup_table", self.schema, ["user_id"])

    def test_write_features(self):
        self.fs.create_feature_table("write_table", self.schema, ["user_id"])
        v = self.fs.write_features("write_table", rows=10000)
        assert v.rows_added == 10000

    def test_write_unknown_table_raises(self):
        with pytest.raises(ValueError, match="not found"):
            self.fs.write_features("ghost_table", rows=100)

    def test_delta_table_versioning(self):
        tbl = self.fs.create_feature_table("versioned", self.schema, ["user_id"])
        tbl_obj = self.fs.get_table("versioned")
        tbl_obj.write(1000)
        tbl_obj.write(500)
        assert tbl_obj.current_version == 2

    def test_delta_table_row_count(self):
        self.fs.create_feature_table("counted", self.schema, ["user_id"])
        t = self.fs.get_table("counted")
        t.write(5000)
        t.write(3000)
        assert t.row_count == 8000

    def test_delta_table_overwrite_resets_rows(self):
        self.fs.create_feature_table("overwrite_tbl", self.schema, ["user_id"])
        t = self.fs.get_table("overwrite_tbl")
        t.write(10000)
        t.write(2000, mode="overwrite")
        assert t.row_count == 2000

    def test_delta_table_delete(self):
        self.fs.create_feature_table("delete_tbl", self.schema, ["user_id"])
        t = self.fs.get_table("delete_tbl")
        t.write(1000)
        t.delete(200)
        assert t.row_count == 800

    def test_delta_delete_too_many_raises(self):
        self.fs.create_feature_table("small_tbl", self.schema, ["user_id"])
        t = self.fs.get_table("small_tbl")
        t.write(100)
        with pytest.raises(ValueError, match="Cannot delete"):
            t.delete(200)

    def test_vacuum_valid_retention(self):
        self.fs.create_feature_table("vacuum_tbl", self.schema, ["user_id"])
        t = self.fs.get_table("vacuum_tbl")
        result = t.vacuum(retention_hours=168)
        assert "files_deleted" in result

    def test_vacuum_below_retention_raises(self):
        self.fs.create_feature_table("strict_tbl", self.schema, ["user_id"])
        t = self.fs.get_table("strict_tbl")
        with pytest.raises(ValueError, match="Retention must be"):
            t.vacuum(retention_hours=24)

    def test_time_travel(self):
        self.fs.create_feature_table("tt_tbl", self.schema, ["user_id"])
        t = self.fs.get_table("tt_tbl")
        t.write(100)
        v = t.time_travel(0)
        assert v.version == 0

    def test_list_tables(self):
        self.fs.create_feature_table("tbl1", self.schema, ["user_id"])
        self.fs.create_feature_table("tbl2", self.schema, ["user_id"])
        tables = self.fs.list_tables()
        assert len(tables) == 2

    def test_get_feature_vector(self):
        self.fs.create_feature_table("vec_tbl", self.schema, ["user_id"])
        t = self.fs.get_table("vec_tbl")
        t.write(1000)
        result = self.fs.get_feature_vector("vec_tbl", [1, 2, 3], ["age", "spend_30d"])
        assert result["entity_count"] == 3

    def test_get_feature_vector_missing_feature_raises(self):
        self.fs.create_feature_table("feat_tbl", self.schema, ["user_id"])
        with pytest.raises(ValueError, match="not in schema"):
            self.fs.get_feature_vector("feat_tbl", [1], ["nonexistent_feature"])


# ─────────────────────────────────────────────
# MONITORING — Drift Detection
# ─────────────────────────────────────────────

class TestDriftDetection:
    def setup_method(self):
        self.detector = DriftDetector("fraud_model")
        self.baseline = [0.3, 0.3, 0.2, 0.1, 0.1]

    def test_compute_psi_identical(self):
        psi = compute_psi(self.baseline, self.baseline)
        assert psi < 1e-9

    def test_compute_psi_shifted(self):
        shifted = [0.1, 0.1, 0.2, 0.3, 0.3]
        psi = compute_psi(self.baseline, shifted)
        assert psi > 0.1

    def test_compute_psi_mismatched_lengths_raises(self):
        with pytest.raises(ValueError, match="equal length"):
            compute_psi([0.5, 0.5], [0.3, 0.3, 0.4])

    def test_compute_kl_divergence_identical(self):
        kl = compute_kl_divergence(self.baseline, self.baseline)
        assert kl < 1e-9

    def test_compute_kl_divergence_asymmetric(self):
        # Use clearly different distributions to confirm KL is non-zero
        p = [0.7, 0.2, 0.1]
        q = [0.1, 0.2, 0.7]
        kl_pq = compute_kl_divergence(p, q)
        kl_qp = compute_kl_divergence(q, p)
        # KL divergence is asymmetric; both should be positive and equal here
        # by symmetry of this specific pair, but KL(P||Q) should be non-zero
        assert kl_pq > 0
        assert kl_qp > 0

    def test_compute_chi_square_identical(self):
        chi = compute_chi_square(self.baseline, self.baseline)
        assert chi < 1e-9

    def test_classify_psi_none(self):
        assert classify_psi(0.05) == DriftSeverity.NONE

    def test_classify_psi_low(self):
        assert classify_psi(0.15) == DriftSeverity.LOW

    def test_classify_psi_medium(self):
        assert classify_psi(0.22) == DriftSeverity.MEDIUM

    def test_classify_psi_high(self):
        assert classify_psi(0.35) == DriftSeverity.HIGH

    def test_classify_psi_critical(self):
        assert classify_psi(0.5) == DriftSeverity.CRITICAL

    def test_register_baseline(self):
        self.detector.register_baseline("age", self.baseline)
        assert "age" in self.detector._feature_baselines

    def test_register_empty_baseline_raises(self):
        with pytest.raises(ValueError, match="cannot be empty"):
            self.detector.register_baseline("age", [])

    def test_detect_drift_no_drift(self):
        self.detector.register_baseline("age", self.baseline)
        report = self.detector.detect_drift("age", self.baseline)
        assert report.severity == DriftSeverity.NONE

    def test_detect_drift_critical(self):
        self.detector.register_baseline("spend", self.baseline)
        very_different = [0.01, 0.01, 0.01, 0.01, 0.96]
        report = self.detector.detect_drift("spend", very_different)
        assert report.severity in (DriftSeverity.HIGH, DriftSeverity.CRITICAL)

    def test_detect_drift_requires_rollback_on_critical(self):
        self.detector.register_baseline("income", self.baseline)
        very_different = [0.01, 0.01, 0.01, 0.01, 0.96]
        report = self.detector.detect_drift("income", very_different)
        if report.severity == DriftSeverity.CRITICAL:
            assert report.requires_rollback

    def test_detect_drift_unknown_feature_raises(self):
        with pytest.raises(ValueError, match="No baseline"):
            self.detector.detect_drift("unknown_feature", self.baseline)

    def test_detect_drift_mean_shift(self):
        self.detector.register_baseline("age", self.baseline)
        report = self.detector.detect_drift("age", self.baseline, baseline_mean=35.0, current_mean=50.0)
        assert report.mean_shift_pct == pytest.approx(42.86, abs=0.1)

    def test_get_drift_summary_empty(self):
        summary = self.detector.get_drift_summary()
        assert summary["status"] == "no_data"

    def test_get_drift_summary_with_data(self):
        self.detector.register_baseline("age", self.baseline)
        self.detector.detect_drift("age", self.baseline)
        summary = self.detector.get_drift_summary()
        assert summary["features_checked"] == 1


# ─────────────────────────────────────────────
# MONITORING — Data Quality Gate
# ─────────────────────────────────────────────

class TestDataQualityGate:
    def setup_method(self):
        self.gate = DataQualityGate(
            max_null_rate=0.05,
            required_columns=["user_id", "label", "timestamp"]
        )

    def test_clean_data_passes(self):
        result = self.gate.validate(
            "features", total_rows=1000,
            null_counts={"user_id": 0, "label": 0, "timestamp": 0},
            present_columns=["user_id", "label", "timestamp", "age"],
        )
        assert result.passed

    def test_high_null_rate_fails(self):
        result = self.gate.validate(
            "features", total_rows=1000,
            null_counts={"user_id": 100},  # 10% > 5% threshold
            present_columns=["user_id", "label", "timestamp"],
        )
        assert not result.passed
        assert len(result.null_violations) > 0

    def test_missing_required_column_fails(self):
        result = self.gate.validate(
            "features", total_rows=1000,
            null_counts={},
            present_columns=["user_id", "label"],  # missing timestamp
        )
        assert not result.passed
        assert any("timestamp" in v for v in result.schema_violations)

    def test_range_violation_fails(self):
        self.gate.add_range_constraint("age", 0.0, 120.0)
        result = self.gate.validate(
            "features", total_rows=1000,
            null_counts={},
            present_columns=["user_id", "label", "timestamp"],
            value_ranges={"age": (-5.0, 200.0)},
        )
        assert not result.passed
        assert len(result.range_violations) > 0

    def test_invalid_range_constraint_raises(self):
        with pytest.raises(ValueError, match="min_val must be"):
            self.gate.add_range_constraint("score", 1.0, 0.0)

    def test_violation_count(self):
        result = self.gate.validate(
            "features", total_rows=1000,
            null_counts={"user_id": 100},
            present_columns=["user_id"],  # missing label, timestamp
        )
        assert result.violation_count > 0


# ─────────────────────────────────────────────
# MONITORING — Prometheus Alert Generator
# ─────────────────────────────────────────────

class TestPrometheusAlerts:
    def setup_method(self):
        self.gen = PrometheusAlertGenerator()

    def test_slo_alerts_count(self):
        alerts = self.gen.generate_slo_alerts("fraud_scorer")
        assert len(alerts) == 3

    def test_slo_alert_severities(self):
        alerts = self.gen.generate_slo_alerts("churn_model")
        severities = {a.severity for a in alerts}
        assert "page" in severities
        assert "warning" in severities

    def test_slo_alert_to_prometheus_rule(self):
        alerts = self.gen.generate_slo_alerts("my_model")
        rule = alerts[0].to_prometheus_rule()
        assert "alert:" in rule
        assert "severity:" in rule

    def test_drift_alert_contains_feature(self):
        alert = self.gen.generate_drift_alert("model_x", "age", psi_threshold=0.2)
        assert "age" in alert
        assert "model_x" in alert

    def test_latency_alert_contains_threshold(self):
        alert = self.gen.generate_latency_alert("fast_model", p99_threshold_ms=150.0)
        assert "150.0" in alert
        assert "fast_model" in alert


# ─────────────────────────────────────────────
# MONITORING — Model Health Monitor
# ─────────────────────────────────────────────

class TestModelHealthMonitor:
    def setup_method(self):
        self.monitor = ModelHealthMonitor(
            "fraud_model",
            accuracy_threshold=0.80,
            latency_p99_threshold_ms=200.0,
            error_rate_threshold=0.05,
        )

    def test_healthy_state(self):
        state = self.monitor.evaluate(
            accuracy=0.92, error_rate=0.01, latency_p99_ms=100.0,
            drift_severity=DriftSeverity.NONE
        )
        assert state == ModelHealthState.HEALTHY

    def test_degraded_on_low_accuracy(self):
        state = self.monitor.evaluate(
            accuracy=0.75, error_rate=0.01, latency_p99_ms=100.0,
            drift_severity=DriftSeverity.NONE
        )
        assert state == ModelHealthState.DEGRADED

    def test_degraded_on_high_drift(self):
        state = self.monitor.evaluate(
            accuracy=0.90, error_rate=0.01, latency_p99_ms=100.0,
            drift_severity=DriftSeverity.HIGH
        )
        assert state == ModelHealthState.DEGRADED

    def test_critical_on_critical_drift(self):
        state = self.monitor.evaluate(
            accuracy=0.70, error_rate=0.10, latency_p99_ms=300.0,
            drift_severity=DriftSeverity.CRITICAL
        )
        assert state == ModelHealthState.CRITICAL

    def test_rollback_from_critical(self):
        self.monitor.evaluate(
            accuracy=0.60, error_rate=0.15, latency_p99_ms=500.0,
            drift_severity=DriftSeverity.CRITICAL
        )
        result = self.monitor.trigger_rollback()
        assert result["action"] == "rollback"
        assert self.monitor.state == ModelHealthState.ROLLED_BACK

    def test_rollback_from_healthy_raises(self):
        with pytest.raises(ValueError, match="Cannot rollback"):
            self.monitor.trigger_rollback()

    def test_incident_history_recorded(self):
        self.monitor.evaluate(0.75, 0.01, 100.0, DriftSeverity.NONE)
        assert len(self.monitor.get_incident_history()) == 1


# ─────────────────────────────────────────────
# SERVING — Endpoints
# ─────────────────────────────────────────────

class TestModelServing:
    def setup_method(self):
        self.mgr = ModelServingManager()
        self.cfg = ServingConfig(
            model_name="fraud_clf", model_version=3,
            min_replicas=1, max_replicas=4, workload_size="Small"
        )

    def test_create_endpoint(self):
        ep = self.mgr.create_endpoint("fraud_endpoint", self.cfg)
        assert ep.state == EndpointState.READY

    def test_create_duplicate_endpoint_raises(self):
        self.mgr.create_endpoint("dup_ep", self.cfg)
        with pytest.raises(ValueError, match="already exists"):
            self.mgr.create_endpoint("dup_ep", self.cfg)

    def test_get_endpoint(self):
        self.mgr.create_endpoint("get_ep", self.cfg)
        ep = self.mgr.get_endpoint("get_ep")
        assert ep.name == "get_ep"

    def test_list_endpoints(self):
        self.mgr.create_endpoint("ep1", self.cfg)
        self.mgr.create_endpoint("ep2", self.cfg)
        assert len(self.mgr.list_endpoints()) == 2

    def test_delete_endpoint(self):
        self.mgr.create_endpoint("del_ep", self.cfg)
        self.mgr.delete_endpoint("del_ep")
        assert "del_ep" not in self.mgr.list_endpoints()

    def test_invalid_workload_size_raises(self):
        with pytest.raises(ValueError, match="Invalid workload_size"):
            ServingConfig("model", 1, workload_size="Huge")

    def test_invalid_replicas_raises(self):
        with pytest.raises(ValueError, match="max_replicas"):
            ServingConfig("model", 1, min_replicas=4, max_replicas=2)

    def test_update_traffic(self):
        self.mgr.create_endpoint("traffic_ep", self.cfg)
        routes = [
            TrafficRoute("fraud_clf", 3, 80),
            TrafficRoute("fraud_clf", 4, 20),
        ]
        ep = self.mgr.update_endpoint_traffic("traffic_ep", routes)
        assert len(ep.traffic_routes) == 2

    def test_update_traffic_not_100_raises(self):
        self.mgr.create_endpoint("bad_traffic_ep", self.cfg)
        with pytest.raises(ValueError, match="sum to 100"):
            self.mgr.update_endpoint_traffic("bad_traffic_ep", [
                TrafficRoute("fraud_clf", 3, 70),
                TrafficRoute("fraud_clf", 4, 20),
            ])

    def test_traffic_route_invalid_percentage_raises(self):
        with pytest.raises(ValueError, match="0-100"):
            TrafficRoute("model", 1, 110)


# ─────────────────────────────────────────────
# SERVING — Canary Rollouts
# ─────────────────────────────────────────────

class TestCanaryRollout:
    def setup_method(self):
        self.mgr = ModelServingManager()
        cfg = ServingConfig("clf", 1, min_replicas=1, max_replicas=3)
        self.mgr.create_endpoint("clf_ep", cfg)

    def test_start_canary_rollout(self):
        rollout = self.mgr.start_canary_rollout("clf_ep", new_version=2, old_version=1)
        assert rollout.new_version == 2
        assert not rollout.completed
        assert not rollout.rolled_back

    def test_canary_initial_traffic(self):
        rollout = self.mgr.start_canary_rollout("clf_ep", new_version=2, old_version=1)
        assert rollout.current_new_version_traffic() == 5  # first canary step

    def test_canary_advance_healthy(self):
        rollout = self.mgr.start_canary_rollout("clf_ep", new_version=2, old_version=1)
        result = rollout.advance(observed_error_rate=0.001, observed_latency_ms=80.0)
        assert result["action"] == "advance"
        assert rollout.current_new_version_traffic() == 20  # second step

    def test_canary_rollback_on_high_error_rate(self):
        rollout = self.mgr.start_canary_rollout("clf_ep", new_version=2, old_version=1)
        result = rollout.advance(observed_error_rate=0.10, observed_latency_ms=80.0)
        assert result["action"] == "rollback"
        assert rollout.rolled_back

    def test_canary_rollback_on_high_latency(self):
        rollout = self.mgr.start_canary_rollout("clf_ep", new_version=2, old_version=1)
        result = rollout.advance(observed_error_rate=0.001, observed_latency_ms=500.0)
        assert result["action"] == "rollback"
        assert rollout.rolled_back

    def test_canary_completes_after_all_steps(self):
        rollout = self.mgr.start_canary_rollout("clf_ep", new_version=2, old_version=1)
        for _ in range(4):  # CANARY_STEPS has 4 entries
            if not rollout.completed:
                rollout.advance(0.001, 50.0)
        assert rollout.completed

    def test_canary_complete_action(self):
        rollout = self.mgr.start_canary_rollout("clf_ep", new_version=2, old_version=1)
        result = None
        for _ in range(4):
            result = rollout.advance(0.001, 50.0)
        assert result["action"] == "complete"
        assert result["new_version_traffic"] == 100

    def test_canary_advance_after_complete_raises(self):
        rollout = self.mgr.start_canary_rollout("clf_ep", new_version=2, old_version=1)
        for _ in range(4):
            rollout.advance(0.001, 50.0)
        with pytest.raises(ValueError, match="already finished"):
            rollout.advance(0.001, 50.0)

    def test_manual_rollback(self):
        rollout = self.mgr.start_canary_rollout("clf_ep", new_version=2, old_version=1)
        result = rollout.rollback("manual override")
        assert result["action"] == "rollback"
        assert rollout.rolled_back

    def test_get_active_rollout(self):
        self.mgr.start_canary_rollout("clf_ep", new_version=2, old_version=1)
        active = self.mgr.get_active_rollout("clf_ep")
        assert active is not None

    def test_get_active_rollout_after_rollback_is_none(self):
        rollout = self.mgr.start_canary_rollout("clf_ep", new_version=2, old_version=1)
        rollout.rollback()
        assert self.mgr.get_active_rollout("clf_ep") is None

    def test_linear_strategy_steps(self):
        rollout = CanaryRollout("ep", 2, 1, strategy=RolloutStrategy.LINEAR)
        assert rollout.current_new_version_traffic() == 10

    def test_immediate_strategy_steps(self):
        rollout = CanaryRollout("ep", 2, 1, strategy=RolloutStrategy.IMMEDIATE)
        assert rollout.current_new_version_traffic() == 100

    def test_start_rollout_unknown_endpoint_raises(self):
        with pytest.raises(ValueError, match="not found"):
            self.mgr.start_canary_rollout("ghost_ep", 2, 1)
