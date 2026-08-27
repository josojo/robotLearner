import os
import sys
from pathlib import Path

import pytest

os.environ.setdefault("MUJOCO_GL", "osmesa")

CABLETIE2 = Path(__file__).parents[2] / "robo-wiki" / "cabletie2"
sys.path.insert(0, str(CABLETIE2))
cabletie2_sim = pytest.importorskip("cabletie2_sim")


def test_cabletie2_host_contract_and_ordering() -> None:
    host = cabletie2_sim.CableTie2Host(width=96, height=72, fps=5)
    try:
        assert host.camera_names() == ("overview", "threading", "armA_cam", "armB_cam")
        assert list(host.skill_catalog()) == [
            "lift_and_present_tie",
            "grasp_tongue",
            "prepare_bend",
            "clearance_turn",
            "thread_and_release",
        ]
        assert host.privileged_state()["phase"] == "initial"
        rejected = host.run_skill("thread_and_release")
        assert rejected.ok is False
        assert "lift_and_present_tie" in (rejected.error or "")
        snap = host.snapshot()
        host.restore(snap)
        assert host.privileged_state()["phase"] == "initial"
        assert set(host.observation()) == {
            "arm_a_tcp",
            "arm_b_tcp",
            "tongue_tip",
            "hole",
            "table_markers",
            "arm_markers",
        }
    finally:
        host.close()


def test_cabletie2_task_environment_supports_direct_learning_adapter() -> None:
    from robot_learner.learning import LearningEnvironment

    env = cabletie2_sim.CableTie2TaskEnv(width=96, height=72, fps=5, control_repeat=1)
    adapter = LearningEnvironment(env, "threaded", cameras=(), max_steps=2)
    try:
        observation, info = adapter.reset(seed=7)
        spec = adapter.spec
        assert spec.schema_id == "cabletie2.dual_ur5e.joint_position.v1"
        assert spec.action.shape == (16,)
        assert "arm_a_qpos" in observation
        assert "arm_b_wrist_force" in observation
        assert "tongue_tip" not in observation
        assert info["evaluation"].success is False

        snapshot = adapter.snapshot()
        result = adapter.step(env.expert_action())
        assert result.evaluation.metrics["phase"] == "initial"
        env.demo.phase = "tie_presented"
        adapter.restore(snapshot)
        assert env.demo.phase == "initial"
    finally:
        adapter.close()
