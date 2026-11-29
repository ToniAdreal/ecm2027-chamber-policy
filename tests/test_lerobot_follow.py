"""LeRobot-fed replay-follow variant (ECM 2027 milestone 21).

Pins the adapter that turns a LeRobot episode's 20-dim actions into
the (T, 2, 7) demo-bundle format the replay-follow core consumes:
the [pos(3)+quat(4)] x 2 + gripper(2) + base(4) layout, the (w, x, y, z)
quat passthrough, the binary gripper mapping (-1 close / +1 open to
synthetic joint positions 1.703 / 0.0), and the input validation.
The real-data half runs the lagged-follower evaluation on the sampled
LeRobot episode (self-replay) and checks the perfect-follower sanity
case plus determinism.

The fixture half builds a synthetic LeRobot-like action array and runs
anywhere numpy is installed. The real-data half needs pyarrow plus the
downloaded episode in the goal workspace, and is skipped otherwise
(system python has neither).
"""

import tempfile
import unittest
from pathlib import Path

import numpy as np

PACKAGE_ROOT = Path(__file__).resolve().parent.parent

try:
    import pyarrow as pa  # noqa: F401
    import pyarrow.parquet as pq
except ImportError:  # system python has no pyarrow; venv python does
    pa = None
    pq = None

from ecm_policy.core import (  # noqa: E402
    GRIPPER_JOINT_CLOSED,
    GRIPPER_JOINT_OPEN,
    GRIPPER_THRESHOLD,
    ReplayFollowCore,
)
from ecm_policy.evaluate import evaluate_lagged_follower  # noqa: E402
from ecm_policy.lerobot import (  # noqa: E402
    LEROBOT_GRIPPER_CLOSE,
    LEROBOT_GRIPPER_OPEN,
    lerobot_action_to_demo,
    load_lerobot_episode,
)

EPISODE_CANDIDATES = [
    PACKAGE_ROOT.parent.parent / "ecm-data-sample" / "lerobot_v30",
    Path.home() / "workspace" / "goals" / "ai-2" / "hidden_files"
    / "ecm-data-sample" / "lerobot_v30",
]
PARQUET_NAME = "batch1_1793172869923601.parquet"


def _first_existing(candidates):
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return None


def _synthetic_action(rows=50):
    """A small valid LeRobot-like (T, 20) action array."""
    rng = np.random.default_rng(20261128)
    action = np.zeros((rows, 20), dtype=np.float64)
    action[:, 0:3] = rng.normal(0.4, 0.05, size=(rows, 3))
    action[:, 7:10] = rng.normal(-0.4, 0.05, size=(rows, 3))
    # Unit quats in (w, x, y, z): near-identity with small rotation.
    for cols in ((3, 7), (10, 14)):
        raw = rng.normal(0.0, 0.05, size=(rows, 4))
        raw[:, 0] += 1.0
        action[:, cols[0]:cols[1]] = (
            raw / np.linalg.norm(raw, axis=1, keepdims=True)
        )
    action[:, 14] = LEROBOT_GRIPPER_OPEN  # left gripper: open throughout
    action[:, 15] = np.where(
        np.arange(rows) >= rows // 2,
        LEROBOT_GRIPPER_CLOSE,
        LEROBOT_GRIPPER_OPEN,
    )
    action[:, 16:20] = rng.normal(0.0, 0.01, size=(rows, 4))
    return action


class TestLerobotActionToDemo(unittest.TestCase):
    def test_layout_and_quat_passthrough(self):
        action = _synthetic_action()
        ee_poses, gripper_pos = lerobot_action_to_demo(action)
        self.assertEqual(ee_poses.shape, (50, 2, 7))
        self.assertEqual(gripper_pos.shape, (50, 2))
        # Poses pass through as stored, quats in (w, x, y, z).
        np.testing.assert_allclose(ee_poses[:, 0, :], action[:, 0:7])
        np.testing.assert_allclose(ee_poses[:, 1, :], action[:, 7:14])
        norms = np.linalg.norm(ee_poses[:, :, 3:7], axis=-1)
        np.testing.assert_allclose(norms, 1.0, atol=1e-9)

    def test_gripper_mapping_is_exact(self):
        action = _synthetic_action()
        _, gripper_pos = lerobot_action_to_demo(action)
        # Left arm open throughout; right arm opens then closes halfway.
        np.testing.assert_allclose(
            gripper_pos[:, 0], GRIPPER_JOINT_OPEN
        )
        np.testing.assert_allclose(
            gripper_pos[:25, 1], GRIPPER_JOINT_OPEN
        )
        np.testing.assert_allclose(
            gripper_pos[25:, 1], GRIPPER_JOINT_CLOSED
        )
        # Through the core's midpoint threshold the mapping reproduces
        # the recorded binary command exactly.
        from ecm_policy.core import _gripper_commands_for

        for row in range(50):
            cmd = _gripper_commands_for(
                gripper_pos[row], GRIPPER_THRESHOLD
            )
            expected = np.array(
                [1.0, -1.0 if row >= 25 else 1.0]
            )
            np.testing.assert_allclose(cmd, expected)

    def test_invalid_inputs_rejected(self):
        action = _synthetic_action()
        with self.assertRaises(ValueError):
            lerobot_action_to_demo(action[:, :19])  # wrong width
        with self.assertRaises(ValueError):
            lerobot_action_to_demo(np.zeros((0, 20)))  # zero rows
        bad = action.copy()
        bad[0, 0] = np.nan
        with self.assertRaises(ValueError):
            lerobot_action_to_demo(bad)
        bad = action.copy()
        bad[:, 3:7] = 0.0  # zero-norm quats
        with self.assertRaises(ValueError):
            lerobot_action_to_demo(bad)
        bad = action.copy()
        bad[0, 15] = 0.5  # gripper value that is neither -1 nor +1
        with self.assertRaises(ValueError):
            lerobot_action_to_demo(bad)

    def test_synthetic_episode_replays_through_core(self):
        action = _synthetic_action()
        ee_poses, gripper_pos = lerobot_action_to_demo(action)
        core = ReplayFollowCore(
            ee_poses, gripper_pos=gripper_pos, lookahead=0
        )
        core.reset()
        first = core.predict()
        self.assertEqual(first.shape, (20,))
        # Default core order is wxyz: the stored quat is emitted as-is.
        np.testing.assert_allclose(
            first[3:7], ee_poses[0, 0, 3:7], atol=1e-6
        )


class TestLerobotFollowRealData(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.episode_dir = _first_existing(EPISODE_CANDIDATES)
        if pq is None or cls.episode_dir is None:
            raise unittest.SkipTest(
                "pyarrow or the downloaded LeRobot episode is missing"
            )
        cls.ee_poses, cls.gripper_pos, cls.info = load_lerobot_episode(
            cls.episode_dir / PARQUET_NAME
        )

    def test_load_info(self):
        self.assertEqual(self.info["rows"], 7023)
        self.assertEqual(self.info["action_dim"], 20)
        self.assertTrue(self.info["frame_index_contiguous"])
        self.assertAlmostEqual(
            self.info["timestamp_dt_median_s"], 1.0 / 30.0, places=5
        )

    def test_perfect_follower_reproduces_recording(self):
        # Sanity case at lookahead 1: the policy advances one demo
        # step per policy step. (At the submission lookahead 2 a
        # perfect follower outruns the recording by design, M8, so
        # alpha 1.0 / lookahead 2 is not a valid exactness check.)
        result = evaluate_lagged_follower(
            self.ee_poses,
            demo="lerobot_batch1_1793172869923601",
            alpha=1.0,
            lookahead=1,
            phase_advance_cap=4,
            gripper_pos=self.gripper_pos,
        )
        # Phase-aligned: the robot sits on the trajectory it tracked.
        # The same-index error is larger because the phase runs ahead
        # of the wall-clock index by the dwell skips (mean lag about
        # -57) plus the recording's ~0.66 m teleport at step 7004,
        # which no follower can track and which stalls the final
        # phase ~19 steps short of the last frame.
        self.assertLess(
            result.mean_position_error_phase_aligned_m, 0.01
        )
        self.assertLess(
            result.mean_orientation_error_phase_aligned_deg, 1.0
        )
        self.assertGreaterEqual(result.final_phase, result.steps - 25)
        # Gripper agreement is scored same-index, so the dwell-skip
        # lead costs it; it stays well above the alpha-0.5 level.
        self.assertGreaterEqual(result.gripper_agreement, 0.75)

    def test_phase_aligned_matches_same_index_on_hdf5_demo(self):
        # On the HDF5 demos the phase lag is ~0, so the two scorings
        # agree closely; the phase-aligned error must never exceed
        # the same-index error by more than float noise.
        from ecm_policy.trajectory import load_ee_poses_npz

        demo = load_ee_poses_npz(
            PACKAGE_ROOT / "data" / "demo_b2_0_ee_poses.npz"
        )
        result = evaluate_lagged_follower(
            demo,
            demo="demo_b2_0",
            alpha=0.5,
            lookahead=2,
            phase_advance_cap=4,
        )
        self.assertLessEqual(
            result.mean_position_error_phase_aligned_m,
            result.mean_position_error_m + 1e-9,
        )
        self.assertLess(result.mean_position_error_m, 0.05)

    def test_slower_follower_still_finishes(self):
        result = evaluate_lagged_follower(
            self.ee_poses,
            demo="lerobot_batch1_1793172869923601",
            alpha=0.5,
            lookahead=2,
            phase_advance_cap=4,
            gripper_pos=self.gripper_pos,
        )
        # The rollout runs the full episode: the phase tracker may end
        # a few steps short of the last frame when the follower lags.
        self.assertGreaterEqual(result.final_phase, result.steps - 10)
        self.assertTrue(np.isfinite(result.mean_position_error_m))
        self.assertGreaterEqual(result.gripper_agreement, 0.5)

    def test_evaluation_is_deterministic(self):
        kwargs = dict(
            demo="lerobot_batch1_1793172869923601",
            alpha=0.5,
            lookahead=2,
            phase_advance_cap=4,
            gripper_pos=self.gripper_pos,
        )
        first = evaluate_lagged_follower(self.ee_poses, **kwargs)
        second = evaluate_lagged_follower(self.ee_poses, **kwargs)
        self.assertEqual(first.as_dict(), second.as_dict())

    def test_parquet_roundtrip_via_tempfile(self):
        # The loader reads a real parquet file, not only the fixture.
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "episode.parquet"
            table = pa.table(
                {"action": pa.array(
                    _synthetic_action(10).tolist(),
                    type=pa.list_(pa.float64(), 20),
                )}
            )
            pq.write_table(table, path)
            ee_poses, gripper_pos, info = load_lerobot_episode(path)
            self.assertEqual(ee_poses.shape, (10, 2, 7))
            self.assertEqual(info["rows"], 10)


if __name__ == "__main__":
    unittest.main()
