import pytest

from robot_learner.execution_state import ExecutionScope, ExecutionState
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
    assert execution.state is ExecutionState.FAILED
    assert visited == ["one", "two"]
    assert [item.state for item in execution.checkpoints] == [
        ExecutionState.SUCCEEDED,
        ExecutionState.FAILED,
    ]
    assert execution.transitions[-1].scope is ExecutionScope.TASK
    assert execution.transitions[-1].to_state is ExecutionState.FAILED


def test_engine_records_successful_task_and_checkpoint_lifecycles() -> None:
    task = Task("task", "goal", (_checkpoint("one"), _checkpoint("two", "one")))

    execution = TaskExecutionEngine(lambda *_: True, bool).run(task)

    assert execution.state is ExecutionState.SUCCEEDED
    assert [transition.to_state for transition in execution.transitions] == [
        ExecutionState.PENDING,
        ExecutionState.RUNNING,
        ExecutionState.PENDING,
        ExecutionState.RUNNING,
        ExecutionState.SUCCEEDED,
        ExecutionState.PENDING,
        ExecutionState.RUNNING,
        ExecutionState.SUCCEEDED,
        ExecutionState.SUCCEEDED,
    ]


def test_engine_rejects_unmet_dependencies_before_execution() -> None:
    task = Task("task", "goal", (_checkpoint("two", "one"),))

    with pytest.raises(TaskExecutionError, match="unmet dependencies: one"):
        TaskExecutionEngine(lambda *_: True, bool).run(task)
