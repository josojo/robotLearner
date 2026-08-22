import pytest

from robot_learner.models import Checkpoint, Predicate, Task
from robot_learner.task_execution import TaskExecutionEngine, TaskExecutionError


def _checkpoint(checkpoint_id: str, *dependencies: str) -> Checkpoint:
    return Checkpoint(checkpoint_id, checkpoint_id, Predicate("visible"), dependencies)


def test_engine_stops_at_first_failed_checkpoint() -> None:
    task = Task(
        "task",
        "goal",
        (_checkpoint("one"), _checkpoint("two", "one"), _checkpoint("three", "two")),
    )
    visited: list[str] = []

    def run(_task: Task, checkpoint: Checkpoint, _completed: object) -> bool:
        visited.append(checkpoint.id)
        return checkpoint.id != "two"

    execution = TaskExecutionEngine(run, bool).run(task)

    assert execution.succeeded is False
    assert visited == ["one", "two"]


def test_engine_rejects_unmet_dependencies_before_execution() -> None:
    task = Task("task", "goal", (_checkpoint("two", "one"),))

    with pytest.raises(TaskExecutionError, match="unmet dependencies: one"):
        TaskExecutionEngine(lambda *_: True, bool).run(task)
