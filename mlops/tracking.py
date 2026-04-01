"""
MLflow experiment tracking and model registry management.

Simulates MLflow client interactions for production MLOps workflows:
experiment creation, run management, metric logging, model registration,
staged promotion, and model versioning.
"""
from __future__ import annotations
from dataclasses import dataclass, field
from typing import Optional
from enum import Enum
import math


class ModelStage(Enum):
    NONE = "None"
    STAGING = "Staging"
    PRODUCTION = "Production"
    ARCHIVED = "Archived"


class RunStatus(Enum):
    RUNNING = "RUNNING"
    FINISHED = "FINISHED"
    FAILED = "FAILED"
    KILLED = "KILLED"


@dataclass
class RunMetrics:
    accuracy: float = 0.0
    f1_score: float = 0.0
    precision: float = 0.0
    recall: float = 0.0
    rmse: float = 0.0
    mae: float = 0.0
    training_loss: float = 0.0
    validation_loss: float = 0.0

    def to_dict(self) -> dict:
        return {k: v for k, v in self.__dict__.items() if v != 0.0}


@dataclass
class RunParams:
    learning_rate: float = 0.01
    n_estimators: int = 100
    max_depth: int = 6
    batch_size: int = 32
    epochs: int = 10
    model_type: str = "gradient_boosting"

    def to_dict(self) -> dict:
        return self.__dict__.copy()


@dataclass
class MLflowRun:
    run_id: str
    experiment_id: str
    experiment_name: str
    status: RunStatus = RunStatus.RUNNING
    metrics: RunMetrics = field(default_factory=RunMetrics)
    params: RunParams = field(default_factory=RunParams)
    tags: dict = field(default_factory=dict)
    artifact_uri: str = ""

    def log_metric(self, key: str, value: float) -> None:
        if hasattr(self.metrics, key):
            setattr(self.metrics, key, value)
        else:
            raise ValueError(f"Unknown metric key: {key}")

    def log_param(self, key: str, value) -> None:
        if hasattr(self.params, key):
            setattr(self.params, key, value)
        else:
            raise ValueError(f"Unknown param key: {key}")

    def set_tag(self, key: str, value: str) -> None:
        self.tags[key] = value

    def finish(self) -> None:
        self.status = RunStatus.FINISHED

    def fail(self) -> None:
        self.status = RunStatus.FAILED


@dataclass
class ModelVersion:
    name: str
    version: int
    run_id: str
    stage: ModelStage = ModelStage.NONE
    description: str = ""
    creation_timestamp: int = 0

    def transition_to(self, new_stage: ModelStage) -> None:
        valid_transitions = {
            ModelStage.NONE: [ModelStage.STAGING, ModelStage.ARCHIVED],
            ModelStage.STAGING: [ModelStage.PRODUCTION, ModelStage.ARCHIVED],
            ModelStage.PRODUCTION: [ModelStage.ARCHIVED],
            ModelStage.ARCHIVED: [],
        }
        if new_stage not in valid_transitions[self.stage]:
            raise ValueError(
                f"Cannot transition from {self.stage.value} to {new_stage.value}"
            )
        self.stage = new_stage


class MLflowTracker:
    """Manages MLflow experiments, runs, and model registry."""

    def __init__(self, tracking_uri: str = "databricks"):
        self.tracking_uri = tracking_uri
        self._experiments: dict[str, dict] = {}
        self._runs: dict[str, MLflowRun] = {}
        self._registered_models: dict[str, list[ModelVersion]] = {}
        self._run_counter = 0
        self._version_counters: dict[str, int] = {}

    def create_experiment(self, name: str, artifact_location: str = "") -> str:
        if name in self._experiments:
            raise ValueError(f"Experiment '{name}' already exists")
        exp_id = f"exp_{len(self._experiments) + 1}"
        self._experiments[name] = {
            "experiment_id": exp_id,
            "name": name,
            "artifact_location": artifact_location or f"dbfs:/mlflow/{name}",
            "lifecycle_stage": "active",
        }
        return exp_id

    def get_experiment(self, name: str) -> Optional[dict]:
        return self._experiments.get(name)

    def start_run(self, experiment_name: str, run_name: str = "", tags: dict | None = None) -> MLflowRun:
        if experiment_name not in self._experiments:
            self.create_experiment(experiment_name)
        exp = self._experiments[experiment_name]
        self._run_counter += 1
        run_id = f"run_{self._run_counter:04d}"
        run = MLflowRun(
            run_id=run_id,
            experiment_id=exp["experiment_id"],
            experiment_name=experiment_name,
            tags=tags or {},
            artifact_uri=f"{exp['artifact_location']}/{run_id}/artifacts",
        )
        if run_name:
            run.set_tag("mlflow.runName", run_name)
        self._runs[run_id] = run
        return run

    def get_run(self, run_id: str) -> Optional[MLflowRun]:
        return self._runs.get(run_id)

    def list_runs(self, experiment_name: str) -> list[MLflowRun]:
        if experiment_name not in self._experiments:
            return []
        exp_id = self._experiments[experiment_name]["experiment_id"]
        return [r for r in self._runs.values() if r.experiment_id == exp_id]

    def search_best_run(self, experiment_name: str, metric: str = "accuracy") -> Optional[MLflowRun]:
        runs = [r for r in self.list_runs(experiment_name) if r.status == RunStatus.FINISHED]
        if not runs:
            return None
        return max(runs, key=lambda r: getattr(r.metrics, metric, 0.0))

    def register_model(self, model_name: str, run_id: str, description: str = "") -> ModelVersion:
        if run_id not in self._runs:
            raise ValueError(f"Run '{run_id}' not found")
        run = self._runs[run_id]
        if run.status != RunStatus.FINISHED:
            raise ValueError(f"Run '{run_id}' must be FINISHED before registering")
        if model_name not in self._registered_models:
            self._registered_models[model_name] = []
            self._version_counters[model_name] = 0
        self._version_counters[model_name] += 1
        version = ModelVersion(
            name=model_name,
            version=self._version_counters[model_name],
            run_id=run_id,
            description=description,
        )
        self._registered_models[model_name].append(version)
        return version

    def get_latest_version(self, model_name: str, stage: Optional[ModelStage] = None) -> Optional[ModelVersion]:
        versions = self._registered_models.get(model_name, [])
        if not versions:
            return None
        if stage:
            versions = [v for v in versions if v.stage == stage]
        if not versions:
            return None
        return versions[-1]

    def transition_model_version(self, model_name: str, version: int, new_stage: ModelStage) -> ModelVersion:
        versions = self._registered_models.get(model_name, [])
        for v in versions:
            if v.version == version:
                v.transition_to(new_stage)
                return v
        raise ValueError(f"Model '{model_name}' version {version} not found")

    def promote_to_production(self, model_name: str, min_accuracy: float = 0.85) -> ModelVersion:
        """Promote best staging model to production if accuracy threshold met."""
        staging = self.get_latest_version(model_name, ModelStage.STAGING)
        if not staging:
            raise ValueError(f"No staging model found for '{model_name}'")
        run = self._runs.get(staging.run_id)
        if not run:
            raise ValueError(f"Run for staging model not found")
        if run.metrics.accuracy < min_accuracy:
            raise ValueError(
                f"Accuracy {run.metrics.accuracy:.3f} below threshold {min_accuracy}"
            )
        # Archive current production version if exists
        prod = self.get_latest_version(model_name, ModelStage.PRODUCTION)
        if prod:
            prod.transition_to(ModelStage.ARCHIVED)
        staging.transition_to(ModelStage.PRODUCTION)
        return staging

    def list_registered_models(self) -> list[str]:
        return list(self._registered_models.keys())

    def get_model_summary(self, model_name: str) -> dict:
        versions = self._registered_models.get(model_name, [])
        stage_counts: dict[str, int] = {}
        for v in versions:
            stage_counts[v.stage.value] = stage_counts.get(v.stage.value, 0) + 1
        return {
            "model_name": model_name,
            "total_versions": len(versions),
            "stage_counts": stage_counts,
            "latest_version": versions[-1].version if versions else None,
        }
