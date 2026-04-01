"""
Model serving endpoint management: canary deployment, A/B testing,
traffic splitting, rollback, and serving SLO tracking.
"""
from __future__ import annotations
from dataclasses import dataclass, field
from typing import Optional
from enum import Enum


class EndpointState(Enum):
    CREATING = "CREATING"
    READY = "READY"
    UPDATING = "UPDATING"
    FAILED = "FAILED"
    DELETED = "DELETED"


class RolloutStrategy(Enum):
    IMMEDIATE = "immediate"      # 0% → 100%
    CANARY = "canary"            # 5% → 20% → 50% → 100%
    BLUE_GREEN = "blue_green"    # 100% switch with warm standby
    LINEAR = "linear"            # incremental 10% per step


CANARY_STEPS = [5, 20, 50, 100]
LINEAR_STEPS = [10, 20, 30, 40, 50, 60, 70, 80, 90, 100]


@dataclass
class ServingConfig:
    model_name: str
    model_version: int
    min_replicas: int = 1
    max_replicas: int = 4
    scale_to_zero: bool = False
    workload_size: str = "Small"   # Small / Medium / Large
    env_vars: dict = field(default_factory=dict)

    def __post_init__(self):
        if self.min_replicas < 0:
            raise ValueError("min_replicas cannot be negative")
        if self.max_replicas < self.min_replicas:
            raise ValueError("max_replicas must be >= min_replicas")
        if self.workload_size not in ("Small", "Medium", "Large"):
            raise ValueError(f"Invalid workload_size: {self.workload_size}")


@dataclass
class TrafficRoute:
    model_name: str
    model_version: int
    traffic_percentage: int

    def __post_init__(self):
        if not (0 <= self.traffic_percentage <= 100):
            raise ValueError(f"traffic_percentage must be 0-100, got {self.traffic_percentage}")


@dataclass
class ServingEndpoint:
    name: str
    state: EndpointState = EndpointState.CREATING
    configs: list[ServingConfig] = field(default_factory=list)
    traffic_routes: list[TrafficRoute] = field(default_factory=list)
    creation_timestamp: int = 1700000000000

    def _validate_traffic(self) -> None:
        total = sum(r.traffic_percentage for r in self.traffic_routes)
        if self.traffic_routes and total != 100:
            raise ValueError(f"Traffic must sum to 100%, got {total}%")

    def get_primary_config(self) -> Optional[ServingConfig]:
        if not self.configs:
            return None
        primary_route = max(self.traffic_routes, key=lambda r: r.traffic_percentage, default=None)
        if not primary_route:
            return self.configs[0]
        for cfg in self.configs:
            if cfg.model_version == primary_route.model_version:
                return cfg
        return self.configs[0]


@dataclass
class CanaryRollout:
    endpoint_name: str
    new_version: int
    old_version: int
    strategy: RolloutStrategy = RolloutStrategy.CANARY
    current_step: int = 0
    error_rate_threshold: float = 0.02
    latency_p99_threshold_ms: float = 200.0
    completed: bool = False
    rolled_back: bool = False

    def _get_steps(self) -> list[int]:
        if self.strategy == RolloutStrategy.CANARY:
            return CANARY_STEPS
        if self.strategy == RolloutStrategy.LINEAR:
            return LINEAR_STEPS
        if self.strategy == RolloutStrategy.IMMEDIATE:
            return [100]
        return CANARY_STEPS

    def current_new_version_traffic(self) -> int:
        steps = self._get_steps()
        if self.current_step >= len(steps):
            return 100
        return steps[self.current_step]

    def advance(self, observed_error_rate: float, observed_latency_ms: float) -> dict:
        if self.completed or self.rolled_back:
            raise ValueError("Rollout is already finished")
        new_traffic = self.current_new_version_traffic()
        if observed_error_rate > self.error_rate_threshold:
            self.rolled_back = True
            return {
                "action": "rollback",
                "reason": f"error_rate {observed_error_rate:.3f} > {self.error_rate_threshold}",
                "new_version_traffic": 0,
                "old_version_traffic": 100,
            }
        if observed_latency_ms > self.latency_p99_threshold_ms:
            self.rolled_back = True
            return {
                "action": "rollback",
                "reason": f"p99_latency {observed_latency_ms}ms > {self.latency_p99_threshold_ms}ms",
                "new_version_traffic": 0,
                "old_version_traffic": 100,
            }
        self.current_step += 1
        steps = self._get_steps()
        if self.current_step >= len(steps):
            self.completed = True
            return {
                "action": "complete",
                "new_version_traffic": 100,
                "old_version_traffic": 0,
            }
        next_traffic = steps[self.current_step]
        return {
            "action": "advance",
            "new_version_traffic": next_traffic,
            "old_version_traffic": 100 - next_traffic,
        }

    def rollback(self, reason: str = "manual") -> dict:
        self.rolled_back = True
        return {
            "action": "rollback",
            "reason": reason,
            "new_version_traffic": 0,
            "old_version_traffic": 100,
        }


class ModelServingManager:
    """Manages Databricks Model Serving endpoints and canary rollouts."""

    def __init__(self, workspace_url: str = "https://adb-123456.azuredatabricks.net"):
        self.workspace_url = workspace_url
        self._endpoints: dict[str, ServingEndpoint] = {}
        self._rollouts: dict[str, CanaryRollout] = {}

    def create_endpoint(self, name: str, config: ServingConfig) -> ServingEndpoint:
        if name in self._endpoints:
            raise ValueError(f"Endpoint '{name}' already exists")
        route = TrafficRoute(
            model_name=config.model_name,
            model_version=config.model_version,
            traffic_percentage=100,
        )
        endpoint = ServingEndpoint(
            name=name,
            state=EndpointState.READY,
            configs=[config],
            traffic_routes=[route],
        )
        self._endpoints[name] = endpoint
        return endpoint

    def get_endpoint(self, name: str) -> Optional[ServingEndpoint]:
        return self._endpoints.get(name)

    def list_endpoints(self) -> list[str]:
        return [e.name for e in self._endpoints.values() if e.state != EndpointState.DELETED]

    def update_endpoint_traffic(self, name: str, routes: list[TrafficRoute]) -> ServingEndpoint:
        endpoint = self._endpoints.get(name)
        if not endpoint:
            raise ValueError(f"Endpoint '{name}' not found")
        total = sum(r.traffic_percentage for r in routes)
        if total != 100:
            raise ValueError(f"Traffic routes must sum to 100%, got {total}%")
        endpoint.traffic_routes = routes
        return endpoint

    def start_canary_rollout(self, endpoint_name: str,
                             new_version: int, old_version: int,
                             strategy: RolloutStrategy = RolloutStrategy.CANARY,
                             error_rate_threshold: float = 0.02) -> CanaryRollout:
        if endpoint_name not in self._endpoints:
            raise ValueError(f"Endpoint '{endpoint_name}' not found")
        rollout = CanaryRollout(
            endpoint_name=endpoint_name,
            new_version=new_version,
            old_version=old_version,
            strategy=strategy,
            error_rate_threshold=error_rate_threshold,
        )
        self._rollouts[endpoint_name] = rollout
        return rollout

    def get_active_rollout(self, endpoint_name: str) -> Optional[CanaryRollout]:
        rollout = self._rollouts.get(endpoint_name)
        if rollout and not rollout.completed and not rollout.rolled_back:
            return rollout
        return None

    def delete_endpoint(self, name: str) -> None:
        if name not in self._endpoints:
            raise ValueError(f"Endpoint '{name}' not found")
        self._endpoints[name].state = EndpointState.DELETED
