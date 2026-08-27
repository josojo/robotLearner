"""Reusable contracts for task environments, policy learning, and skill rollouts.

The process-isolated simulation host and the direct learning adapter are peers:
both drive the same task environment.  The host exposes coarse named skills to
Robot Learner, while :class:`LearningEnvironment` exposes bounded control steps
to recorders and policy trainers.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Protocol, TypeAlias

ArrayValue: TypeAlias = Any
ObservationMap: TypeAlias = Mapping[str, ArrayValue]
Snapshot: TypeAlias = Any


@dataclass(frozen=True, slots=True)
class TensorSpec:
    """Shape, bounds, and stable element names for one policy tensor."""

    shape: tuple[int, ...]
    names: tuple[str, ...] = ()
    low: tuple[float, ...] = ()
    high: tuple[float, ...] = ()
    dtype: str = "float32"

    def __post_init__(self) -> None:
        if not self.shape or any(size <= 0 for size in self.shape):
            raise ValueError("tensor shape dimensions must be positive")
        size = math.prod(self.shape)
        for label, values in (("names", self.names), ("low", self.low), ("high", self.high)):
            if values and len(values) != size:
                raise ValueError(f"tensor {label} must have {size} elements")
        if (
            self.low
            and self.high
            and any(lo > hi for lo, hi in zip(self.low, self.high, strict=True))
        ):
            raise ValueError("tensor lower bounds must not exceed upper bounds")

    @property
    def size(self) -> int:
        return math.prod(self.shape)

    def validate_and_clip(self, values: Sequence[float]) -> tuple[float, ...]:
        """Validate a flat action and apply the declared safety envelope."""
        if len(values) != self.size:
            raise ValueError(f"action must have {self.size} elements, got {len(values)}")
        result = tuple(float(value) for value in values)
        if not all(math.isfinite(value) for value in result):
            raise ValueError("action values must be finite")
        if self.low:
            result = tuple(max(value, lower) for value, lower in zip(result, self.low, strict=True))
        if self.high:
            result = tuple(
                min(value, upper) for value, upper in zip(result, self.high, strict=True)
            )
        return result


@dataclass(frozen=True, slots=True)
class LearningSpec:
    """Declarative, versioned policy boundary for a task environment."""

    schema_id: str
    action: TensorSpec
    deployable_observations: Mapping[str, TensorSpec]
    privileged_observations: Mapping[str, TensorSpec] = field(default_factory=dict)
    cameras: tuple[str, ...] = ()
    control_hz: float = 10.0
    control_repeat: int = 1

    def __post_init__(self) -> None:
        if not self.schema_id:
            raise ValueError("learning schema needs an id")
        if self.control_hz <= 0 or self.control_repeat <= 0:
            raise ValueError("control frequency and repeat must be positive")
        overlap = set(self.deployable_observations) & set(self.privileged_observations)
        if overlap:
            raise ValueError(f"observation channels cannot have two trust levels: {overlap}")


@dataclass(frozen=True, slots=True)
class Evaluation:
    """Environment-owned task result shared by hosts, trainers, and benchmarks."""

    objective: str
    success: bool
    unstable: bool = False
    metrics: Mapping[str, float | int | bool | str | None] = field(default_factory=dict)
    failure: str | None = None


class EvaluationResult(Protocol):
    """Structural result seam so simulation packages need no core dependency."""

    @property
    def objective(self) -> str: ...

    @property
    def success(self) -> bool: ...

    @property
    def unstable(self) -> bool: ...

    @property
    def metrics(self) -> Mapping[str, float | int | bool | str | None]: ...

    @property
    def failure(self) -> str | None: ...


@dataclass(frozen=True, slots=True)
class LearningStep:
    observation: ObservationMap
    reward: float
    terminated: bool
    truncated: bool
    evaluation: EvaluationResult


class TaskEnvironment(Protocol):
    """Physics-facing seam implemented once by each simulation environment."""

    @property
    def learning_spec(self) -> LearningSpec: ...

    def reset(self, seed: int | None = None) -> ObservationMap: ...

    def observation(
        self,
        *,
        cameras: tuple[str, ...] = (),
        privileged: bool = False,
    ) -> ObservationMap: ...

    def apply_action(self, action: Sequence[float]) -> None: ...

    def step_physics(self, steps: int = 1) -> None: ...

    def evaluate(self, objective: str) -> EvaluationResult: ...

    def snapshot(self) -> Snapshot: ...

    def restore(self, snapshot: Snapshot) -> None: ...

    def close(self) -> None: ...


RewardFunction: TypeAlias = Callable[[EvaluationResult, EvaluationResult], float]
EntryStateProvider: TypeAlias = Callable[[int | None], Snapshot | None]


def progress_reward(before: EvaluationResult, after: EvaluationResult) -> float:
    """Conservative default reward: terminal success and failure only."""
    reward = 1.0 if after.success and not before.success else 0.0
    if after.unstable and not before.unstable:
        reward -= 1.0
    return reward


class LearningEnvironment:
    """Direct, Gym-like policy adapter over a :class:`TaskEnvironment`.

    This adapter intentionally does not call ``SimulationHost.run_skill``.  A
    training job selects one objective when it creates the adapter; policy
    actions are then applied directly to the shared task environment.
    """

    def __init__(
        self,
        environment: TaskEnvironment,
        objective: str,
        *,
        reward: RewardFunction = progress_reward,
        entry_state: EntryStateProvider | None = None,
        cameras: tuple[str, ...] | None = None,
        max_steps: int = 500,
    ) -> None:
        if not objective:
            raise ValueError("learning environment needs an objective")
        if max_steps <= 0:
            raise ValueError("max_steps must be positive")
        self.environment = environment
        self.objective = objective
        self.reward = reward
        self.entry_state = entry_state
        self.cameras = environment.learning_spec.cameras if cameras is None else cameras
        unknown_cameras = set(self.cameras) - set(environment.learning_spec.cameras)
        if unknown_cameras:
            raise ValueError(f"learning schema has no cameras: {sorted(unknown_cameras)}")
        self.max_steps = max_steps
        self._steps = 0
        self._evaluation: EvaluationResult | None = None

    @property
    def spec(self) -> LearningSpec:
        return self.environment.learning_spec

    def reset(self, seed: int | None = None) -> tuple[ObservationMap, dict[str, Any]]:
        snapshot = self.entry_state(seed) if self.entry_state is not None else None
        if snapshot is None:
            self.environment.reset(seed)
        else:
            self.environment.restore(snapshot)
        self._steps = 0
        self._evaluation = self.environment.evaluate(self.objective)
        observation = self.environment.observation(
            cameras=self.cameras,
            privileged=False,
        )
        return observation, {"objective": self.objective, "evaluation": self._evaluation}

    def step(self, action: Sequence[float]) -> LearningStep:
        if self._evaluation is None:
            raise RuntimeError("reset the learning environment before stepping")
        bounded = self.spec.action.validate_and_clip(action)
        before = self._evaluation
        self.environment.apply_action(bounded)
        self.environment.step_physics(self.spec.control_repeat)
        after = self.environment.evaluate(self.objective)
        self._evaluation = after
        self._steps += 1
        timed_out = self._steps >= self.max_steps
        observation = self.environment.observation(
            cameras=self.cameras,
            privileged=False,
        )
        return LearningStep(
            observation=observation,
            reward=float(self.reward(before, after)),
            terminated=after.success,
            truncated=after.unstable or (timed_out and not after.success),
            evaluation=after,
        )

    def snapshot(self) -> Snapshot:
        return self.environment.snapshot()

    def restore(self, snapshot: Snapshot) -> tuple[ObservationMap, dict[str, Any]]:
        self.environment.restore(snapshot)
        self._steps = 0
        self._evaluation = self.environment.evaluate(self.objective)
        return self.environment.observation(
            cameras=self.cameras,
            privileged=False,
        ), {"objective": self.objective, "evaluation": self._evaluation}

    def close(self) -> None:
        self.environment.close()


class Controller(Protocol):
    """One scripted, learned, or hybrid implementation behind a named skill."""

    def reset(self, parameters: Mapping[str, Any] | None = None) -> None: ...

    def act(self, observation: ObservationMap) -> Sequence[float]: ...


@dataclass(frozen=True, slots=True)
class SkillRollout:
    evaluation: EvaluationResult
    steps: int


def run_controller(
    environment: TaskEnvironment,
    controller: Controller,
    objective: str,
    *,
    parameters: Mapping[str, Any] | None = None,
    max_steps: int = 500,
) -> SkillRollout:
    """Run one low-level controller using environment-owned success semantics."""
    controller.reset(parameters)
    evaluation = environment.evaluate(objective)
    if evaluation.success or evaluation.unstable:
        return SkillRollout(evaluation, 0)
    for step in range(1, max_steps + 1):
        observation = environment.observation(
            cameras=environment.learning_spec.cameras,
            privileged=False,
        )
        action = environment.learning_spec.action.validate_and_clip(controller.act(observation))
        environment.apply_action(action)
        environment.step_physics(environment.learning_spec.control_repeat)
        evaluation = environment.evaluate(objective)
        if evaluation.success or evaluation.unstable:
            return SkillRollout(evaluation, step)
    return SkillRollout(
        Evaluation(
            objective=objective,
            success=False,
            metrics=evaluation.metrics,
            failure=f"controller timed out after {max_steps} steps",
        ),
        max_steps,
    )
