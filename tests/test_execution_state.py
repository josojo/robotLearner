import pytest

from robot_learner.execution_state import (
    ExecutionScope,
    ExecutionState,
    ExecutionStateMachine,
    InvalidExecutionTransition,
)


def test_state_machine_records_ordered_immutable_transitions() -> None:
    machine = ExecutionStateMachine()

    machine.start(ExecutionScope.TASK, "task_1")
    machine.transition(ExecutionScope.TASK, "task_1", ExecutionState.RUNNING)
    machine.transition(ExecutionScope.TASK, "task_1", ExecutionState.SUCCEEDED)

    assert [item.sequence for item in machine.transitions] == [1, 2, 3]
    assert [item.to_state for item in machine.transitions] == [
        ExecutionState.PENDING,
        ExecutionState.RUNNING,
        ExecutionState.SUCCEEDED,
    ]
    assert machine.state(ExecutionScope.TASK, "task_1") is ExecutionState.SUCCEEDED


def test_state_machine_rejects_transition_out_of_terminal_state() -> None:
    machine = ExecutionStateMachine()
    machine.start(ExecutionScope.CHECKPOINT, "checkpoint_1")
    machine.transition(ExecutionScope.CHECKPOINT, "checkpoint_1", ExecutionState.RUNNING)
    machine.transition(ExecutionScope.CHECKPOINT, "checkpoint_1", ExecutionState.FAILED)

    with pytest.raises(InvalidExecutionTransition, match="from failed to running"):
        machine.transition(ExecutionScope.CHECKPOINT, "checkpoint_1", ExecutionState.RUNNING)
