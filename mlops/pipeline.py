"""
Databricks Jobs/Workflows manager and Delta Lake feature store.

Simulates Databricks platform APIs:
- Job and workflow lifecycle management
- Delta Lake table operations and versioning
- Feature store with point-in-time correctness
- Unity Catalog governance
- Training cluster management
"""
from __future__ import annotations
from dataclasses import dataclass, field
from typing import Optional
from enum import Enum


class JobState(Enum):
    PENDING = "PENDING"
    RUNNING = "RUNNING"
    SUCCEEDED = "SUCCEEDED"
    FAILED = "FAILED"
    CANCELLED = "CANCELLED"
    SKIPPED = "SKIPPED"


class ClusterSize(Enum):
    SMALL = "small"       # 2 workers
    MEDIUM = "medium"     # 4 workers
    LARGE = "large"       # 8 workers
    GPU_SMALL = "gpu_small"   # 2 GPU workers
    GPU_LARGE = "gpu_large"   # 8 GPU workers


CLUSTER_SPECS = {
    ClusterSize.SMALL:     {"workers": 2,  "node_type": "m5.xlarge",   "gpu": False, "cost_per_hour": 0.80},
    ClusterSize.MEDIUM:    {"workers": 4,  "node_type": "m5.2xlarge",  "gpu": False, "cost_per_hour": 1.60},
    ClusterSize.LARGE:     {"workers": 8,  "node_type": "m5.4xlarge",  "gpu": False, "cost_per_hour": 3.20},
    ClusterSize.GPU_SMALL: {"workers": 2,  "node_type": "p3.2xlarge",  "gpu": True,  "cost_per_hour": 6.00},
    ClusterSize.GPU_LARGE: {"workers": 8,  "node_type": "p3.8xlarge",  "gpu": True,  "cost_per_hour": 24.00},
}


@dataclass
class DatabricksJobTask:
    task_key: str
    notebook_path: str
    cluster_size: ClusterSize = ClusterSize.MEDIUM
    depends_on: list[str] = field(default_factory=list)
    parameters: dict = field(default_factory=dict)
    timeout_seconds: int = 3600
    max_retries: int = 1


@dataclass
class DatabricksJobRun:
    run_id: str
    job_id: str
    job_name: str
    state: JobState = JobState.PENDING
    tasks: list[DatabricksJobTask] = field(default_factory=list)
    start_time_ms: int = 0
    end_time_ms: int = 0
    trigger: str = "MANUAL"

    def duration_seconds(self) -> float:
        if self.start_time_ms and self.end_time_ms:
            return (self.end_time_ms - self.start_time_ms) / 1000.0
        return 0.0

    def estimated_cost(self) -> float:
        duration_hours = self.duration_seconds() / 3600.0
        total = 0.0
        for task in self.tasks:
            spec = CLUSTER_SPECS[task.cluster_size]
            total += spec["cost_per_hour"] * duration_hours
        return round(total, 4)


class DatabricksJobsManager:
    """Manages Databricks Jobs and Workflow runs."""

    def __init__(self, workspace_url: str = "https://adb-123456.azuredatabricks.net"):
        self.workspace_url = workspace_url
        self._jobs: dict[str, dict] = {}
        self._runs: dict[str, DatabricksJobRun] = {}
        self._job_counter = 0
        self._run_counter = 0

    def create_job(self, name: str, tasks: list[DatabricksJobTask],
                   schedule_cron: Optional[str] = None,
                   max_concurrent_runs: int = 1) -> str:
        self._job_counter += 1
        job_id = f"job_{self._job_counter:04d}"
        self._jobs[job_id] = {
            "job_id": job_id,
            "name": name,
            "tasks": tasks,
            "schedule_cron": schedule_cron,
            "max_concurrent_runs": max_concurrent_runs,
            "created_time": 1700000000000,
        }
        return job_id

    def get_job(self, job_id: str) -> Optional[dict]:
        return self._jobs.get(job_id)

    def list_jobs(self) -> list[dict]:
        return list(self._jobs.values())

    def run_job(self, job_id: str, params: Optional[dict] = None,
                trigger: str = "MANUAL") -> DatabricksJobRun:
        if job_id not in self._jobs:
            raise ValueError(f"Job '{job_id}' not found")
        job = self._jobs[job_id]
        self._run_counter += 1
        run_id = f"run_{self._run_counter:06d}"
        run = DatabricksJobRun(
            run_id=run_id,
            job_id=job_id,
            job_name=job["name"],
            tasks=job["tasks"],
            start_time_ms=1700000000000,
            trigger=trigger,
        )
        if params:
            for task in run.tasks:
                task.parameters.update(params)
        self._runs[run_id] = run
        return run

    def complete_run(self, run_id: str, succeeded: bool = True,
                     duration_ms: int = 300000) -> DatabricksJobRun:
        run = self._runs.get(run_id)
        if not run:
            raise ValueError(f"Run '{run_id}' not found")
        run.state = JobState.SUCCEEDED if succeeded else JobState.FAILED
        run.start_time_ms = 1700000000000
        run.end_time_ms = run.start_time_ms + duration_ms
        return run

    def cancel_run(self, run_id: str) -> DatabricksJobRun:
        run = self._runs.get(run_id)
        if not run:
            raise ValueError(f"Run '{run_id}' not found")
        if run.state not in (JobState.PENDING, JobState.RUNNING):
            raise ValueError(f"Cannot cancel run in state {run.state.value}")
        run.state = JobState.CANCELLED
        return run

    def get_run_history(self, job_id: str, limit: int = 10) -> list[DatabricksJobRun]:
        runs = [r for r in self._runs.values() if r.job_id == job_id]
        return sorted(runs, key=lambda r: r.start_time_ms, reverse=True)[:limit]

    def get_job_success_rate(self, job_id: str) -> float:
        history = self.get_run_history(job_id, limit=100)
        finished = [r for r in history if r.state in (JobState.SUCCEEDED, JobState.FAILED)]
        if not finished:
            return 1.0
        return sum(1 for r in finished if r.state == JobState.SUCCEEDED) / len(finished)


@dataclass
class DeltaTableVersion:
    version: int
    timestamp: int
    operation: str
    rows_added: int = 0
    rows_removed: int = 0
    bytes_added: int = 0


@dataclass
class DeltaFeatureTable:
    """Delta Lake table with versioning, schema, and time-travel support."""
    name: str
    schema: dict  # {column_name: dtype}
    primary_keys: list[str]
    partition_keys: list[str] = field(default_factory=list)
    location: str = ""
    description: str = ""
    _versions: list[DeltaTableVersion] = field(default_factory=list, repr=False)
    _row_count: int = field(default=0, repr=False)

    def __post_init__(self):
        if not self.location:
            self.location = f"dbfs:/delta/features/{self.name}"
        self._versions.append(DeltaTableVersion(
            version=0, timestamp=1700000000000, operation="CREATE"
        ))

    def write(self, rows_added: int, bytes_added: int = 0,
              mode: str = "append") -> DeltaTableVersion:
        if mode not in ("append", "overwrite"):
            raise ValueError(f"Unknown write mode: {mode}")
        rows_removed = self._row_count if mode == "overwrite" else 0
        self._row_count = rows_added if mode == "overwrite" else self._row_count + rows_added
        v = DeltaTableVersion(
            version=len(self._versions),
            timestamp=1700000000000 + len(self._versions) * 3600000,
            operation="WRITE",
            rows_added=rows_added,
            rows_removed=rows_removed,
            bytes_added=bytes_added or rows_added * 512,
        )
        self._versions.append(v)
        return v

    def delete(self, rows_removed: int) -> DeltaTableVersion:
        if rows_removed > self._row_count:
            raise ValueError(f"Cannot delete {rows_removed} rows from table with {self._row_count} rows")
        self._row_count -= rows_removed
        v = DeltaTableVersion(
            version=len(self._versions),
            timestamp=1700000000000 + len(self._versions) * 3600000,
            operation="DELETE",
            rows_removed=rows_removed,
        )
        self._versions.append(v)
        return v

    def optimize(self) -> dict:
        return {"files_removed": max(0, len(self._versions) - 1), "bytes_saved": self._row_count * 100}

    def vacuum(self, retention_hours: int = 168) -> dict:
        if retention_hours < 168:
            raise ValueError("Retention must be >= 168 hours (Delta Lake safety constraint)")
        return {"files_deleted": max(0, len(self._versions) - 2)}

    def time_travel(self, version: int) -> Optional[DeltaTableVersion]:
        for v in self._versions:
            if v.version == version:
                return v
        return None

    def history(self) -> list[DeltaTableVersion]:
        return list(self._versions)

    @property
    def current_version(self) -> int:
        return len(self._versions) - 1

    @property
    def row_count(self) -> int:
        return self._row_count


class FeatureStoreManager:
    """Manages Delta Lake feature store with point-in-time correctness."""

    def __init__(self, catalog: str = "ml_catalog", schema: str = "features"):
        self.catalog = catalog
        self.schema = schema
        self._tables: dict[str, DeltaFeatureTable] = {}

    def create_feature_table(self, name: str, feature_schema: dict,
                             primary_keys: list[str],
                             partition_keys: Optional[list[str]] = None,
                             description: str = "") -> DeltaFeatureTable:
        full_name = f"{self.catalog}.{self.schema}.{name}"
        if full_name in self._tables:
            raise ValueError(f"Feature table '{full_name}' already exists")
        table = DeltaFeatureTable(
            name=full_name,
            schema=feature_schema,
            primary_keys=primary_keys,
            partition_keys=partition_keys or [],
            description=description,
        )
        self._tables[full_name] = table
        return table

    def get_table(self, name: str) -> Optional[DeltaFeatureTable]:
        full_name = f"{self.catalog}.{self.schema}.{name}"
        return self._tables.get(full_name)

    def list_tables(self) -> list[str]:
        return list(self._tables.keys())

    def write_features(self, table_name: str, rows: int,
                       mode: str = "merge") -> DeltaTableVersion:
        table = self.get_table(table_name)
        if not table:
            raise ValueError(f"Feature table '{table_name}' not found")
        return table.write(rows_added=rows, mode="append" if mode == "merge" else mode)

    def get_feature_vector(self, table_name: str, entity_ids: list,
                           feature_names: list[str]) -> dict:
        table = self.get_table(table_name)
        if not table:
            raise ValueError(f"Feature table '{table_name}' not found")
        missing = [f for f in feature_names if f not in table.schema]
        if missing:
            raise ValueError(f"Features not in schema: {missing}")
        return {
            "table": table_name,
            "entity_count": len(entity_ids),
            "features": feature_names,
            "version": table.current_version,
        }
