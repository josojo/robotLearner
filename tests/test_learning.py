from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from robot_learner.learning import (
    Evaluation,
    LearningEnvironment,
    LearningSpec,
    TensorSpec,
    run_controller,
)


class FakeTaskEnvironment:
    def __init__(self) -> None:
        self.position = 0.0
        self.unstable = False
        self.closed = False
        self.learning_spec = LearningSpec(
            schema_id="fake.position.v1",
            action=TensorSpec((1,), names=("position",), low=(-1.0,), high=(1.0,)),
            deployable_observations={"position": TensorSpec((1,))},
            privileged_observations={"target": TensorSpec((1,))},
            control_repeat=2,
        )

    def reset(self, seed: int | None = None) -> Mapping[str, Any]:
        self.position = 0.0 if seed is None else float(seed % 2)
        self.unstable = False
        return self.observation()

    def observation(
        self, *, cameras: tuple[str, ...] = (), privileged: bool = False
    ) -> Mapping[str, Any]:
        result: dict[str, Any] = {"position": (self.position,)}
        if privileged:
            result["target"] = (1.0,)
        return result

    def apply_action(self, action: Sequence[float]) -> None:
        self.position = float(action[0])

    def step_physics(self, steps: int = 1) -> None:
        if steps != 2:
            raise AssertionError("adapter did not honor the declared control repeat")

    def evaluate(self, objective: str) -> Evaluation:
        return Evaluation(
            objective,
            success=self.position >= 1.0,
            unstable=self.unstable,
            metrics={"position": self.position},
        )

    def snapshot(self) -> tuple[float, bool]:
        return self.position, self.unstable

    def restore(self, snapshot: tuple[float, bool]) -> None:
        self.position, self.unstable = snapshot

    def close(self) -> None:
        self.closed = True


class TargetController:
    def reset(self, parameters: Mapping[str, Any] | None = None) -> None:
        self.target = float((parameters or {}).get("target", 1.0))

    def act(self, observation: Mapping[str, Any]) -> Sequence[float]:
        return (self.target,)


def test_learning_adapter_clips_actions_and_uses_environment_evaluation() -> None:
    task = FakeTaskEnvironment()
    adapter = LearningEnvironment(task, "at_target", max_steps=3)

    observation, info = adapter.reset()
    assert observation["position"] == (0.0,)
    assert info["evaluation"].success is False

    result = adapter.step((9.0,))

    assert task.position == 1.0
    assert result.terminated is True
    assert result.truncated is False
    assert result.reward == 1.0


def test_learning_adapter_restores_entry_snapshot() -> None:
    task = FakeTaskEnvironment()
    task.position = 0.5
    entry = task.snapshot()
    adapter = LearningEnvironment(task, "at_target", entry_state=lambda _seed: entry)

    observation, _ = adapter.reset(seed=42)

    assert observation["position"] == (0.5,)


def test_controller_rollout_uses_same_task_environment_contract() -> None:
    task = FakeTaskEnvironment()

    rollout = run_controller(
        task,
        TargetController(),
        "at_target",
        parameters={"target": 4.0},
        max_steps=2,
    )

    assert rollout.evaluation.success is True
    assert rollout.steps == 1
    assert task.position == 1.0


def test_tensor_spec_rejects_non_finite_or_wrong_size_actions() -> None:
    spec = TensorSpec((2,), low=(-1.0, -1.0), high=(1.0, 1.0))

    for action in ((1.0,), (0.0, float("nan"))):
        try:
            spec.validate_and_clip(action)
        except ValueError:
            pass
        else:
            raise AssertionError(f"invalid action was accepted: {action}")
