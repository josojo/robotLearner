"""Environment-independent orchestration of a checkpoint graph."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Generic, TypeVar

from robot_learner.execution_state import (
    ExecutionScope,
    ExecutionState,
    ExecutionStateMachine,
    ExecutionTransition,
)
from robot_learner.models import Checkpoint, Task

ResultT = TypeVar("ResultT")


class TaskExecutionError(RuntimeError):
    """A task graph cannot be executed in its declared order."""


@dataclass(frozen=True, slots=True)
class CheckpointExecution(Generic[ResultT]):
    """The durable application-level result of attempting one checkpoint."""

    checkpoint: Checkpoint
    result: ResultT
    state: ExecutionState
    transitions: tuple[ExecutionTransition, ...]

    @property
    def succeeded(self) -> bool:
        return self.state is ExecutionState.SUCCEEDED


@dataclass(frozen=True, slots=True)
class TaskExecution(Generic[ResultT]):
    """Ordered checkpoint attempts produced by one task run."""

    task: Task
    checkpoints: tuple[CheckpointExecution[ResultT], ...]
    state: ExecutionState
    transitions: tuple[ExecutionTransition, ...]

    @property
    def succeeded(self) -> bool:
        return self.state is ExecutionState.SUCCEEDED


CheckpointRunner = Callable[
    [Task, Checkpoint, Sequence[CheckpointExecution[ResultT]]], ResultT
]


class TaskExecutionEngine(Generic[ResultT]):
    """Walk a task graph through one supplied checkpoint execution boundary.

    The engine owns graph traversal and failure stopping. Adapters retain control of
    checkpoint-specific selection, execution, verification, and artifact handling.
    """

    def __init__(
        self,
        runner: CheckpointRunner[ResultT],
        succeeded: Callable[[ResultT], bool],
    ) -> None:
        self._runner = runner
        self._succeeded = succeeded

    def run(self, task: Task) -> TaskExecution[ResultT]:
        if not task.checkpoints:
            raise TaskExecutionError("task has no checkpoints")

        machine = ExecutionStateMachine()
        machine.start(ExecutionScope.TASK, task.id)
        machine.transition(ExecutionScope.TASK, task.id, ExecutionState.RUNNING)
        completed_ids: set[str] = set()
        attempts: list[CheckpointExecution[ResultT]] = []
        for checkpoint in task.checkpoints:
            missing = set(checkpoint.dependencies) - completed_ids
            if missing:
                dependencies = ", ".join(sorted(missing))
                raise TaskExecutionError(
                    f"checkpoint {checkpoint.id} has unmet dependencies: {dependencies}"
                )
            transition_start = len(machine.transitions)
            machine.start(ExecutionScope.CHECKPOINT, checkpoint.id)
            machine.transition(ExecutionScope.CHECKPOINT, checkpoint.id, ExecutionState.RUNNING)
            result = self._runner(task, checkpoint, tuple(attempts))
            state = (
                ExecutionState.SUCCEEDED
                if self._succeeded(result)
                else ExecutionState.FAILED
            )
            reason = None if state is ExecutionState.SUCCEEDED else "checkpoint runner failed"
            machine.transition(
                ExecutionScope.CHECKPOINT,
                checkpoint.id,
                state,
                reason=reason,
            )
            execution = CheckpointExecution(
                checkpoint,
                result,
                state,
                machine.transitions[transition_start:],
            )
            attempts.append(execution)
            if not execution.succeeded:
                machine.transition(
                    ExecutionScope.TASK,
                    task.id,
                    ExecutionState.FAILED,
                    reason=f"checkpoint {checkpoint.id} failed",
                )
                break
            completed_ids.add(checkpoint.id)

        if machine.state(ExecutionScope.TASK, task.id) is ExecutionState.RUNNING:
            machine.transition(ExecutionScope.TASK, task.id, ExecutionState.SUCCEEDED)
        task_state = machine.state(ExecutionScope.TASK, task.id)
        if task_state is None:
            raise AssertionError("task execution state was not initialized")
        return TaskExecution(task, tuple(attempts), task_state, machine.transitions)
