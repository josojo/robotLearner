"""Environment-independent orchestration of a checkpoint graph."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Generic, TypeVar

from robot_learner.models import Checkpoint, Task

ResultT = TypeVar("ResultT")


class TaskExecutionError(RuntimeError):
    """A task graph cannot be executed in its declared order."""


@dataclass(frozen=True, slots=True)
class CheckpointExecution(Generic[ResultT]):
    """The durable application-level result of attempting one checkpoint."""

    checkpoint: Checkpoint
    result: ResultT
    succeeded: bool


@dataclass(frozen=True, slots=True)
class TaskExecution(Generic[ResultT]):
    """Ordered checkpoint attempts produced by one task run."""

    task: Task
    checkpoints: tuple[CheckpointExecution[ResultT], ...]

    @property
    def succeeded(self) -> bool:
        return (
            bool(self.checkpoints)
            and len(self.checkpoints) == len(self.task.checkpoints)
            and all(item.succeeded for item in self.checkpoints)
        )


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

        completed_ids: set[str] = set()
        attempts: list[CheckpointExecution[ResultT]] = []
        for checkpoint in task.checkpoints:
            missing = set(checkpoint.dependencies) - completed_ids
            if missing:
                dependencies = ", ".join(sorted(missing))
                raise TaskExecutionError(
                    f"checkpoint {checkpoint.id} has unmet dependencies: {dependencies}"
                )
            result = self._runner(task, checkpoint, tuple(attempts))
            execution = CheckpointExecution(checkpoint, result, self._succeeded(result))
            attempts.append(execution)
            if not execution.succeeded:
                break
            completed_ids.add(checkpoint.id)

        return TaskExecution(task, tuple(attempts))
