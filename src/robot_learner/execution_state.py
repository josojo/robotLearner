"""Explicit lifecycle state machine for task and checkpoint execution."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from enum import StrEnum

from robot_learner.models import utc_now


class ExecutionScope(StrEnum):
    TASK = "task"
    CHECKPOINT = "checkpoint"


class ExecutionState(StrEnum):
    PENDING = "pending"
    RUNNING = "running"
    SUCCEEDED = "succeeded"
    FAILED = "failed"
    STOPPED = "stopped"

    @property
    def terminal(self) -> bool:
        return self in {self.SUCCEEDED, self.FAILED, self.STOPPED}


class InvalidExecutionTransition(RuntimeError):
    """A lifecycle transition is not permitted from the current state."""


@dataclass(frozen=True, slots=True)
class ExecutionTransition:
    sequence: int
    scope: ExecutionScope
    subject_id: str
    from_state: ExecutionState | None
    to_state: ExecutionState
    occurred_at: datetime
    reason: str | None = None


_ALLOWED_TRANSITIONS: dict[ExecutionState, frozenset[ExecutionState]] = {
    ExecutionState.PENDING: frozenset({ExecutionState.RUNNING, ExecutionState.STOPPED}),
    ExecutionState.RUNNING: frozenset(
        {ExecutionState.SUCCEEDED, ExecutionState.FAILED, ExecutionState.STOPPED}
    ),
    ExecutionState.SUCCEEDED: frozenset(),
    ExecutionState.FAILED: frozenset(),
    ExecutionState.STOPPED: frozenset(),
}


class ExecutionStateMachine:
    """Validate lifecycle changes and retain their immutable ordered journal."""

    def __init__(self) -> None:
        self._states: dict[tuple[ExecutionScope, str], ExecutionState] = {}
        self._transitions: list[ExecutionTransition] = []

    @property
    def transitions(self) -> tuple[ExecutionTransition, ...]:
        return tuple(self._transitions)

    def state(self, scope: ExecutionScope, subject_id: str) -> ExecutionState | None:
        return self._states.get((scope, subject_id))

    def start(self, scope: ExecutionScope, subject_id: str) -> None:
        key = (scope, subject_id)
        if key in self._states:
            raise InvalidExecutionTransition(f"{scope} {subject_id} is already started")
        self._append(scope, subject_id, None, ExecutionState.PENDING)

    def transition(
        self,
        scope: ExecutionScope,
        subject_id: str,
        to_state: ExecutionState,
        *,
        reason: str | None = None,
    ) -> None:
        key = (scope, subject_id)
        current = self._states.get(key)
        if current is None:
            raise InvalidExecutionTransition(f"{scope} {subject_id} has not started")
        if to_state not in _ALLOWED_TRANSITIONS[current]:
            raise InvalidExecutionTransition(
                f"cannot transition {scope} {subject_id} from {current} to {to_state}"
            )
        self._append(scope, subject_id, current, to_state, reason=reason)

    def _append(
        self,
        scope: ExecutionScope,
        subject_id: str,
        from_state: ExecutionState | None,
        to_state: ExecutionState,
        *,
        reason: str | None = None,
    ) -> None:
        self._states[(scope, subject_id)] = to_state
        self._transitions.append(
            ExecutionTransition(
                sequence=len(self._transitions) + 1,
                scope=scope,
                subject_id=subject_id,
                from_state=from_state,
                to_state=to_state,
                occurred_at=utc_now(),
                reason=reason,
            )
        )
