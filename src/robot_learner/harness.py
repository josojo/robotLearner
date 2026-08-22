"""Observable orchestration of one checkpoint transition."""

from collections.abc import Callable, Sequence
from dataclasses import replace
from pathlib import Path

from robot_learner.executor import StrategyExecutor
from robot_learner.models import (
    Checkpoint,
    ExecutionTrace,
    Outcome,
    Strategy,
    Task,
    VerificationResult,
    new_id,
    utc_now,
)
from robot_learner.ports import LanguageModel, RobotAdapter, Verifier
from robot_learner.safety import SafetyValidator
from robot_learner.task_execution import CheckpointExecution, TaskExecution, TaskExecutionEngine
from robot_learner.tracing import JsonTraceRecorder


class LearningHarness:
    def __init__(
        self,
        adapter: RobotAdapter,
        safety: SafetyValidator,
        verifier: Verifier,
        recorder: JsonTraceRecorder,
        language_model: LanguageModel | None = None,
    ) -> None:
        self._adapter = adapter
        self._safety = safety
        self._verifier = verifier
        self._recorder = recorder
        self._language_model = language_model

    def consult_model(
        self,
        prompt: str,
        *,
        system_prompt: str | None = None,
        images: Sequence[str | Path] | None = None,
    ) -> str:
        """Send a deliberation request through the configured model provider.

        Model output remains advisory: callers must translate it into the typed action DSL and
        pass it through the normal safety validation path before execution.
        """
        if self._language_model is None:
            raise RuntimeError("no language model is configured")
        return self._language_model.complete(
            prompt, system_prompt=system_prompt, images=images
        )

    def run_checkpoint(
        self,
        task: Task,
        checkpoint: Checkpoint,
        strategy: Strategy,
        *,
        human_approved: bool = False,
    ) -> ExecutionTrace:
        if strategy.checkpoint_id != checkpoint.id:
            raise ValueError("strategy does not target the requested checkpoint")
        validated = self._safety.validate(task.id, strategy, human_approved=human_approved)
        started_at = utc_now()
        start_observation = self._adapter.observe()
        actions, observations = StrategyExecutor(self._adapter).run(validated)
        provisional = ExecutionTrace(
            id=new_id("exec"),
            task_id=task.id,
            checkpoint_id=checkpoint.id,
            strategy_id=strategy.id,
            started_at=started_at,
            finished_at=utc_now(),
            start_observation=start_observation,
            actions=actions,
            observations=observations,
            verification=VerificationResult(Outcome.UNCERTAIN, "verification pending", 0.0),
        )
        trace = replace(provisional, verification=self._verifier.evaluate(checkpoint, provisional))
        self._recorder.record(trace)
        return trace

    def run_task(
        self,
        task: Task,
        select_strategy: Callable[
            [Checkpoint, Sequence[CheckpointExecution[ExecutionTrace]]], Strategy
        ],
        *,
        human_approved: bool = False,
    ) -> TaskExecution[ExecutionTrace]:
        """Execute a task through the shared checkpoint traversal engine."""

        def run(
            current_task: Task,
            checkpoint: Checkpoint,
            completed: Sequence[CheckpointExecution[ExecutionTrace]],
        ) -> ExecutionTrace:
            strategy = select_strategy(checkpoint, completed)
            return self.run_checkpoint(
                current_task,
                checkpoint,
                strategy,
                human_approved=human_approved,
            )

        return TaskExecutionEngine(
            run,
            lambda trace: trace.verification.outcome is Outcome.SUCCESS,
        ).run(task)
