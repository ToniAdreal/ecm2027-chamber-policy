"""Aligned batch2 LeRobot cross-check (ECM 2027 milestone 25).

The organizers added a batch2 LeRobot release on 2026-12-01/02
(227 episode dirs; 600 total). These tests pin what the analysis
tool extracts: the conversion report fields (source demo, frame
counts, alignment error), the feature schema, the exact reproduction
of ``meta/stats.json`` from the parquet, the 20-dim action layout,
and the per-step trajectory comparison against our demo_7 bundle --
which REFUTES the conversion report's ``demo_7`` label (a name
collision: same frame count, disjoint workspaces), so the M20 gap
stands and the quat order stays undetermined by this episode.

The fixture half builds tiny synthetic LeRobot-like episodes in a
temp dir and runs anywhere pyarrow is installed: one synthetic pair
that matches exactly (both quat readings agree only under wxyz),
and one that is a different recording (neither reading matches).
The real-data half needs pyarrow plus the downloaded episode in the
goal workspace, and is skipped otherwise (system python has
neither).
"""

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

PACKAGE_ROOT = Path(__file__).resolve().parent.parent

try:
    import pyarrow as pa
    import pyarrow.parquet as pq
except ImportError:  # system python has no pyarrow; venv python does
    pa = None
    pq = None

from tools.analyze_lerobot import (  # noqa: E402
    action_layout,
    check_stats_reproduction,
    parse_info,
)
from tools.analyze_lerobot_batch2 import (  # noqa: E402
    EPISODE_BATCH,
    EPISODE_ID,
    INVENTORY,
    SOURCE_DEMO,
    analyze,
    parse_conversion_report,
    trajectory_match,
)

# Downloaded episode: next to the repo in the real checkout, or at the
# canonical goal path when running from an isolated clone.
EPISODE_CANDIDATES = [
    PACKAGE_ROOT.parent.parent / "ecm-data-sample" / "lerobot_v30_batch2",
    Path.home() / "workspace" / "goals" / "ai-2" / "hidden_files"
    / "ecm-data-sample" / "lerobot_v30_batch2",
]


def _first_existing(candidates):
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return None


def _synthetic_episode(directory, shift=0.0):
    """A 5-frame LeRobot-like parquet + matching demo bundle.

    ``shift`` moves the demo bundle's positions away from the
    LeRobot actions, simulating a different recording.
    """
    directory = Path(directory)
    rng = np.random.default_rng(20261202)
    pos = rng.uniform(-0.5, 0.5, size=(5, 3))
    # Unit-norm, non-symmetric quat: rolling it changes it, so the
    # wxyz-vs-xyzw discrimination is meaningful (an all-equal quat
    # would be invariant under rolling).
    quat = np.array([0.8, 0.2, 0.4, 0.4])
    action = np.zeros((5, 20))
    action[:, 0:3] = pos
    action[:, 3:7] = quat
    action[:, 7:10] = pos + np.array([0.6, 0.0, 0.0])
    action[:, 10:14] = quat
    action[:, 14] = 1.0
    action[:, 15] = np.array([-1.0, 1.0, -1.0, 1.0, -1.0])
    state = rng.normal(0, 0.1, size=(5, 77))
    table = pa.table({
        "observation.state": pa.array(state.tolist(),
                                      type=pa.list_(pa.float32(), 77)),
        "action": pa.array(action.tolist(),
                           type=pa.list_(pa.float32(), 20)),
        "timestamp": pa.array([i / 30.0 for i in range(5)],
                              type=pa.float32()),
        "frame_index": pa.array(list(range(5)), type=pa.int64()),
    })
    parquet_path = directory / "data_chunk-000_file-000.parquet"
    pq.write_table(table, parquet_path)
    ee = np.zeros((5, 2, 7))
    ee[:, 0, 0:3] = pos + shift
    # A shifted (different-recording) bundle also carries different
    # orientations, so the quat readings differ too.
    demo_quat = quat if shift == 0.0 else np.roll(quat, 1)
    ee[:, 0, 3:7] = demo_quat
    ee[:, 1, 0:3] = pos + np.array([0.6, 0.0, 0.0]) + shift
    ee[:, 1, 3:7] = demo_quat
    demo_path = directory / "demo_7_ee_poses.npz"
    np.savez(demo_path, ee_poses=ee)
    stats = {
        "observation.state": {
            "min": state.min(axis=0).tolist(),
            "max": state.max(axis=0).tolist(),
        },
        "action": {
            "min": action.min(axis=0).tolist(),
            "max": action.max(axis=0).tolist(),
        },
    }
    stats_path = directory / "meta_stats.json"
    stats_path.write_text(json.dumps(stats))
    return parquet_path, demo_path, stats_path


class TestConversionReport(unittest.TestCase):
    def test_fields_parse(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "conversion_report.json"
            path.write_text(json.dumps({
                "name": "ChamberServiceTask_1",
                "source_demo": "demo_7",
                "source_zip_frames": 12572,
                "hdf_frames": 7566,
                "video_start_frame": 5007,
                "output_frames": 7565,
                "unavailable_hdf_tail_frames": 1,
                "state_source": "HDF5 obs/joint_pos",
                "action_source": "HDF5 actions",
                "action_alignment_max_error": 0.0,
                "fps": 30,
                "schema_revision": 2,
                "qc": "all parquet values verified",
            }))
            report = parse_conversion_report(path)
            self.assertEqual(report["source_demo"], "demo_7")
            self.assertEqual(report["hdf_frames"], 7566)
            self.assertEqual(report["output_frames"], 7565)
            self.assertEqual(report["action_alignment_max_error"], 0.0)


@unittest.skipIf(pq is None, "pyarrow not installed")
class TestTrajectoryMatchSynthetic(unittest.TestCase):
    def test_matching_pair_agrees_under_wxyz_only(self):
        with tempfile.TemporaryDirectory() as tmp:
            parquet_path, demo_path, _ = _synthetic_episode(tmp)
            match = trajectory_match(parquet_path, demo_path)
            self.assertEqual(match["lerobot_rows"], 5)
            self.assertEqual(match["demo_steps"], 5)
            self.assertEqual(match["dropped_demo_tail_frames"], 0)
            self.assertLess(match["left_pos_l2_max"], 1e-6)
            self.assertLess(match["left_quat_max_abs_diff_wxyz"], 1e-6)
            # The rolled (xyzw) reading must NOT match a wxyz pair.
            self.assertGreater(match["left_quat_max_abs_diff_xyzw"], 0.1)
            self.assertEqual(match["quat_order_matches"], "wxyz")

    def test_different_recording_matches_neither_reading(self):
        with tempfile.TemporaryDirectory() as tmp:
            parquet_path, demo_path, _ = _synthetic_episode(tmp, shift=2.0)
            match = trajectory_match(parquet_path, demo_path)
            self.assertGreater(match["left_pos_l2_max"], 1.0)
            self.assertGreater(match["left_quat_max_abs_diff_wxyz"], 1e-3)
            self.assertIn("undetermined_neither_matches",
                          match["quat_order_matches"])
            self.assertGreater(
                min(v["nearest_l2"]
                    for v in match["nearest_frame_left"].values()), 1.0)


@unittest.skipIf(pq is None, "pyarrow not installed")
class TestBatch2RealData(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.episode_dir = _first_existing(EPISODE_CANDIDATES)
        if cls.episode_dir is None:
            raise unittest.SkipTest("batch2 LeRobot episode not downloaded")
        cls.demo_dir = PACKAGE_ROOT / "data"
        cls.report = analyze(cls.episode_dir, cls.demo_dir)

    def test_episode_identity(self):
        self.assertEqual(self.report["episode"],
                         f"{EPISODE_BATCH}/{EPISODE_ID}")
        self.assertEqual(INVENTORY["lerobot_episodes_per_batch"]["batch2"],
                         227)
        self.assertEqual(INVENTORY["lerobot_episodes_total"], 600)

    def test_conversion_report_names_demo_7(self):
        conv = self.report["conversion_report"]
        self.assertEqual(conv["source_demo"], SOURCE_DEMO)
        self.assertEqual(conv["hdf_frames"], 7566)
        self.assertEqual(conv["output_frames"], 7565)
        self.assertEqual(conv["action_alignment_max_error"], 0.0)

    def test_schema_matches_v30(self):
        schema = self.report["schema"]
        self.assertEqual(schema["robot_type"], "Galbot-Mobile")
        self.assertEqual(schema["fps"], 30)
        self.assertEqual(schema["total_frames"], 7565)
        self.assertEqual(schema["features"]["action"]["shape"], [20])
        self.assertEqual(schema["features"]["observation.state"]["shape"],
                         [77])

    def test_stats_reproduce_exactly(self):
        for feature, check in self.report["stats_reproduction"].items():
            self.assertTrue(check["reproduces_exactly"], feature)

    def test_action_layout(self):
        layout = self.report["action_layout"]
        self.assertEqual(layout["rows"], 7565)
        self.assertTrue(layout["left_quat_unit_norm"])
        self.assertTrue(layout["right_quat_unit_norm"])
        self.assertTrue(layout["frame_index_contiguous"])

    def test_trajectory_refutes_demo_7_label(self):
        """The frame-count match is a name collision, not a match."""
        match = self.report["trajectory_match"]
        self.assertEqual(match["lerobot_rows"], 7565)
        self.assertEqual(match["demo_steps"], 7566)
        self.assertEqual(match["dropped_demo_tail_frames"], 1)
        # Positions disagree by metres, not float32 rounding.
        self.assertGreater(match["left_pos_l2_max"], 1.0)
        self.assertGreater(match["left_pos_l2_mean"], 1.0)
        # Neither quat reading matches either.
        self.assertGreater(match["left_quat_max_abs_diff_wxyz"], 1.0)
        self.assertGreater(match["left_quat_max_abs_diff_xyzw"], 1.0)
        self.assertIn("undetermined_neither_matches",
                      match["quat_order_matches"])
        # Nearest-frame search never gets close: no time shift hides
        # a match.
        self.assertGreater(
            min(v["nearest_l2"]
                for v in match["nearest_frame_left"].values()), 0.8)
        # Disjoint workspaces: LeRobot left x starts where demo_7 ends.
        self.assertGreaterEqual(match["lerobot_left_pos_min"][0], 0.2)
        self.assertLessEqual(match["demo_left_pos_max"][0], 0.2)

    def test_rest_pose_matches_no_bundle(self):
        for name, comp in self.report["rest_pose_comparison"].items():
            self.assertGreater(comp["left_l2"], 0.8, name)


if __name__ == "__main__":
    unittest.main()
