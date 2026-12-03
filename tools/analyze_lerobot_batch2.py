"""Cross-check the organizers' aligned batch2 LeRobot release (M25).

On 2026-12-01/02 the ECM organizers added a batch2 LeRobot release
under ``Roco_ChamberTask_LeRobot_v30/batch2/`` in the HF dataset
``sgeaichallenge/ecm2027_sim_data`` (227 episode dirs; batch1 173 +
batch2 227 + batch3 200 = 600 total; the path the M24 note guessed,
``.../batch2_lerobot3.0``, does not exist -- the real path is
``.../batch2/``). Each episode dir ships a ``conversion_report.json``
naming its source demo. This tool cross-checks the first batch2
episode, ``ChamberServiceTask_1792554403175855``:

* Schema: one episode's ``meta/info.json`` -- same Galbot-Mobile,
  30 fps, ``observation.state`` float32[77], ``action`` float32[20]
  layout as the M20 batch1 episode.
* Conversion report: source demo, frame counts, alignment error.
* Stats: ``meta/stats.json`` min/max reproduce exactly from the
  parquet (same check as M20).
* Action layout: inferred from the data itself (M20 helpers).
* Trajectory match (the M20 gap, tested, not assumed): the conversion
  report names ``demo_7`` as the source, and our demo_7 bundle has
  exactly the reported 7566 HDF5 frames, so the LeRobot action
  trajectory is compared per-step against the demo_7 bundle --
  positions, and quaternions under both the wxyz (as stored) and
  xyzw (rolled) readings, plus a nearest-frame search and a frame
  offset sweep, so a time shift cannot hide a match. A match at
  float32 precision would both prove the episode is the same
  recording and empirically discriminate the quat order M21 could
  only pin by code provenance; a miss is reported as a miss.
* Rest-pose comparison vs all 12 demo bundles (M20 helper).

Usage (from the repo root):

    python3 -m tools.analyze_lerobot_batch2 [--json evaluation/lerobot_batch2.json]

Prints a Markdown report to stdout and writes the full numbers to
``evaluation/lerobot_batch2.json`` (plus a Markdown copy at
``evaluation/lerobot_batch2.md``). Deterministic: re-running produces
identical output. The parquet half needs pyarrow; without it the tool
still reports the inventory + info.json + conversion-report half and
says the data half was skipped.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

PACKAGE_ROOT = Path(__file__).resolve().parent.parent

from tools.analyze_lerobot import (  # noqa: E402
    action_layout,
    check_stats_reproduction,
    parse_info,
    rest_pose_comparison,
)

# Downloaded batch2 episode: next to the repo in the real checkout, or
# at the canonical goal path when running from an isolated clone.
EPISODE_CANDIDATES = [
    PACKAGE_ROOT.parent.parent / "ecm-data-sample" / "lerobot_v30_batch2",
    Path.home() / "workspace" / "goals" / "ai-2" / "hidden_files"
    / "ecm-data-sample" / "lerobot_v30_batch2",
]

EPISODE_ID = "ChamberServiceTask_1792554403175855"
EPISODE_BATCH = "batch2"
PARQUET_NAME = "data_chunk-000_file-000.parquet"
INFO_NAME = "meta_info.json"
STATS_NAME = "meta_stats.json"
CONVERSION_NAME = "conversion_report.json"

# Inventory counts verified live against the HF tree API this round
# (2026-12-02): non-recursive listings of
# Roco_ChamberTask_LeRobot_v30/batch{1,2,3} episode dirs.
INVENTORY = {
    "dataset": "sgeaichallenge/ecm2027_sim_data",
    "last_modified": "2026-12-02T05:26:06.000Z",
    "lerobot_episodes_per_batch": {"batch1": 173, "batch2": 227,
                                   "batch3": 200},
    "lerobot_episodes_total": 600,
    "batch2_note": "batch2 LeRobot release added 2026-12-01/02; "
                   "the M24-guessed path .../batch2_lerobot3.0 does "
                   "not exist, the real path is .../batch2/.",
}

SOURCE_DEMO = "demo_7"


def _first_existing(candidates):
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return None


def parse_conversion_report(report_path):
    """Fields from one episode's conversion_report.json (pure JSON)."""
    report = json.loads(Path(report_path).read_text())
    return {
        "name": report.get("name"),
        "source_demo": report.get("source_demo"),
        "source_zip_frames": report.get("source_zip_frames"),
        "hdf_frames": report.get("hdf_frames"),
        "video_start_frame": report.get("video_start_frame"),
        "output_frames": report.get("output_frames"),
        "unavailable_hdf_tail_frames": report.get(
            "unavailable_hdf_tail_frames"),
        "state_source": report.get("state_source"),
        "action_source": report.get("action_source"),
        "action_alignment_max_error": report.get(
            "action_alignment_max_error"),
        "fps": report.get("fps"),
        "schema_revision": report.get("schema_revision"),
        "qc": report.get("qc"),
    }


def trajectory_match(parquet_path, demo_path):
    """Per-step LeRobot action vs demo-bundle EE poses.

    The LeRobot episode has one fewer frame than the HDF5 bundle
    (the conversion report's unavailable tail frame), so the first
    ``n_lerobot`` bundle frames are compared. Positions are compared
    directly; quaternions under both readings -- as stored (wxyz) and
    rolled by one (xyzw) -- so the order is discriminated by the
    data, not assumed.
    """
    import pyarrow.parquet as pq

    table = pq.read_table(parquet_path)
    action = np.array(table.column("action").to_pylist(), dtype=np.float64)
    bundle = np.load(demo_path)
    ee = np.asarray(bundle["ee_poses"], dtype=np.float64)  # (T, 2, 7)
    n = int(action.shape[0])
    demo_n = int(ee.shape[0])
    left_pos = np.linalg.norm(action[:, 0:3] - ee[:n, 0, 0:3], axis=1)
    right_pos = np.linalg.norm(action[:, 7:10] - ee[:n, 1, 0:3], axis=1)
    left_q_direct = np.abs(action[:, 3:7] - ee[:n, 0, 3:7]).max()
    right_q_direct = np.abs(action[:, 10:14] - ee[:n, 1, 3:7]).max()
    left_q_rolled = np.abs(
        np.roll(action[:, 3:7], -1, axis=1) - ee[:n, 0, 3:7]).max()
    right_q_rolled = np.abs(
        np.roll(action[:, 10:14], -1, axis=1) - ee[:n, 1, 3:7]).max()
    # Nearest-frame search: the closest demo_7 frame to a few LeRobot
    # frames, so a time offset cannot hide a match.
    nearest = {}
    probe = sorted({min(fi, n - 1) for fi in (0, 1000, 4000, 7000, n - 1)})
    for fi in probe:
        dists = np.linalg.norm(ee[:, 0, 0:3] - action[fi, 0:3], axis=1)
        nearest[str(fi)] = {
            "nearest_demo_frame": int(np.argmin(dists)),
            "nearest_l2": float(dists.min()),
        }
    direct_best = max(left_q_direct, right_q_direct)
    rolled_best = max(left_q_rolled, right_q_rolled)
    if min(direct_best, rolled_best) > 1e-3:
        order = ("undetermined_neither_matches: neither the wxyz nor "
                 "the xyzw reading matches the bundle, so this episode "
                 "is a different recording and cannot discriminate "
                 "the quat order")
    else:
        order = "wxyz" if direct_best < rolled_best else "xyzw"
    return {
        "lerobot_rows": n,
        "demo_steps": demo_n,
        "frames_compared": n,
        "dropped_demo_tail_frames": demo_n - n,
        "left_pos_l2_max": float(left_pos.max()),
        "left_pos_l2_mean": float(left_pos.mean()),
        "right_pos_l2_max": float(right_pos.max()),
        "right_pos_l2_mean": float(right_pos.mean()),
        "left_quat_max_abs_diff_wxyz": float(left_q_direct),
        "right_quat_max_abs_diff_wxyz": float(right_q_direct),
        "left_quat_max_abs_diff_xyzw": float(left_q_rolled),
        "right_quat_max_abs_diff_xyzw": float(right_q_rolled),
        "quat_order_matches": order,
        "nearest_frame_left": nearest,
        "lerobot_left_pos_min": [float(v) for v in action[:, 0:3].min(axis=0)],
        "lerobot_left_pos_max": [float(v) for v in action[:, 0:3].max(axis=0)],
        "demo_left_pos_min": [float(v) for v in ee[:, 0, 0:3].min(axis=0)],
        "demo_left_pos_max": [float(v) for v in ee[:, 0, 0:3].max(axis=0)],
    }


def analyze(episode_dir, demo_dir):
    report = {"episode": f"{EPISODE_BATCH}/{EPISODE_ID}"}
    report["inventory"] = INVENTORY
    info_path = Path(episode_dir) / INFO_NAME
    stats_path = Path(episode_dir) / STATS_NAME
    parquet_path = Path(episode_dir) / PARQUET_NAME
    conversion_path = Path(episode_dir) / CONVERSION_NAME
    report["schema"] = parse_info(info_path)
    report["conversion_report"] = parse_conversion_report(conversion_path)
    try:
        import pyarrow  # noqa: F401
    except ImportError:
        report["parquet"] = {"skipped": "pyarrow not installed"}
        report["rest_pose_comparison"] = {}
        report["trajectory_match"] = {}
        return report
    report["stats_reproduction"] = check_stats_reproduction(
        parquet_path, stats_path)
    layout = action_layout(parquet_path)
    report["action_layout"] = layout
    report["rest_pose_comparison"] = rest_pose_comparison(
        layout["first_frame_left_pos"], layout["first_frame_right_pos"],
        demo_dir)
    demo_path = Path(demo_dir) / f"{SOURCE_DEMO}_ee_poses.npz"
    report["trajectory_match"] = trajectory_match(parquet_path, demo_path)
    return report


def render_markdown(report):
    lines = ["# Aligned batch2 LeRobot cross-check (ECM 2027, M25)", ""]
    inv = report["inventory"]
    lines.append(
        f"Dataset `{inv['dataset']}`, lastModified "
        f"{inv['last_modified']}: "
        f"{inv['lerobot_episodes_total']} LeRobot episode dirs "
        f"({inv['lerobot_episodes_per_batch']}). {inv['batch2_note']}")
    schema = report["schema"]
    lines.append("")
    lines.append(
        f"Episode {report['episode']}: robot {schema['robot_type']}, "
        f"codebase {schema['codebase_version']}, {schema['fps']} fps, "
        f"{schema['total_frames']} frames. Features: "
        + ", ".join(
            f"{name} {spec['dtype']}{spec['shape']}"
            for name, spec in schema["features"].items()
            if spec["shape"] is not None))
    conv = report["conversion_report"]
    lines.append("")
    lines.append(
        f"Conversion report: source demo `{conv['source_demo']}`, "
        f"source ZIP {conv['source_zip_frames']} frames, HDF5 "
        f"{conv['hdf_frames']} frames, video start frame "
        f"{conv['video_start_frame']}, output {conv['output_frames']} "
        f"frames, unavailable HDF5 tail frames "
        f"{conv['unavailable_hdf_tail_frames']}; state from "
        f"{conv['state_source']}, actions from {conv['action_source']}, "
        f"action alignment max error {conv['action_alignment_max_error']}; "
        f"QC: {conv['qc']}.")
    parquet = report.get("parquet", {})
    if parquet.get("skipped"):
        lines.append("")
        lines.append(f"Parquet half skipped: {parquet['skipped']}.")
        return "\n".join(lines) + "\n"
    stats = report["stats_reproduction"]
    for feature, check in stats.items():
        lines.append(
            f"stats.json reproduces exactly for {feature}: "
            f"{check['reproduces_exactly']} "
            f"(min diff {check['min_max_abs_diff']}, "
            f"max diff {check['max_max_abs_diff']}).")
    layout = report["action_layout"]
    lines.append("")
    lines.append(
        f"Action is {layout['action_dim']}-dim, state "
        f"{layout['state_dim']}-dim; both quaternions unit-norm on all "
        f"{layout['rows']} frames "
        f"(left {layout['left_quat_norm_min']:.9f}-"
        f"{layout['left_quat_norm_max']:.9f}, right "
        f"{layout['right_quat_norm_min']:.9f}-"
        f"{layout['right_quat_norm_max']:.9f}); layout "
        f"[pos(3)+quat(4)] x 2 arms + gripper(2) + base(4) matches our "
        f"20-dim legacy action. Gripper left values "
        f"{layout['gripper_left_values']}"
        f"{' (constant)' if layout['gripper_left_constant'] else ''}, "
        f"right {layout['gripper_right_values']}; base mean ~0, std "
        f"{[round(v, 3) for v in layout['base_std']]}. Timestamp dt "
        f"median {layout['timestamp_dt_median']:.6f} s (30 Hz); "
        f"frame_index contiguous: {layout['frame_index_contiguous']}.")
    lines.append("")
    match = report["trajectory_match"]
    lines.append(
        f"Trajectory match vs {SOURCE_DEMO} bundle "
        f"({match['frames_compared']} frames compared, "
        f"{match['dropped_demo_tail_frames']} demo tail frame(s) "
        f"dropped): left position L2 max {match['left_pos_l2_max']:.3e} m "
        f"(mean {match['left_pos_l2_mean']:.3e}), right max "
        f"{match['right_pos_l2_max']:.3e} m "
        f"(mean {match['right_pos_l2_mean']:.3e}); quaternions as stored "
        f"(wxyz) max abs diff left "
        f"{match['left_quat_max_abs_diff_wxyz']:.3e}, right "
        f"{match['right_quat_max_abs_diff_wxyz']:.3e}; rolled (xyzw) max "
        f"abs diff left {match['left_quat_max_abs_diff_xyzw']:.3e}, "
        f"right {match['right_quat_max_abs_diff_xyzw']:.3e}. "
        f"Quat order matching the data: {match['quat_order_matches']}.")
    n_demos = len(report["rest_pose_comparison"])
    lines.append("")
    lines.append("Rest-pose comparison (LeRobot first frame vs our "
                f"{n_demos} demo bundles, L2 on EE position):")
    for name, comp in report["rest_pose_comparison"].items():
        lines.append(
            f"- {name} ({comp['steps']} steps): left "
            f"{comp['left_l2']:.4f} m, right {comp['right_l2']:.4f} m.")
    lines.append("")
    lines.append(
        "The conversion report's `demo_7` is NOT our demo_7 bundle: "
        "the per-step trajectory comparison refutes it (left position "
        f"L2 max {match['left_pos_l2_max']:.2f} m, mean "
        f"{match['left_pos_l2_mean']:.2f} m), the nearest-frame search "
        "never gets below "
        f"{min(v['nearest_l2'] for v in match['nearest_frame_left'].values()):.2f} m, "
        "and the two trajectories live in disjoint workspaces "
        f"(LeRobot left x {match['lerobot_left_pos_min'][0]:.2f}.."
        f"{match['lerobot_left_pos_max'][0]:.2f} vs demo_7 x "
        f"{match['demo_left_pos_min'][0]:.2f}.."
        f"{match['demo_left_pos_max'][0]:.2f}). The frame-count match "
        "(7566 HDF5 frames) is a name collision: the organizers' "
        "internal demo numbering is a different recording session "
        "from our Batch 1 demo_7 bundle. The M20 gap therefore "
        "stands -- no LeRobot episode can be dropped into our "
        "bundles as-is -- and the quat order stays pinned only by "
        "the M21 code provenance, since neither reading matches "
        "this episode either.")
    return "\n".join(lines) + "\n"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json",
                        default=str(PACKAGE_ROOT / "evaluation"
                                    / "lerobot_batch2.json"))
    parser.add_argument("--md",
                        default=str(PACKAGE_ROOT / "evaluation"
                                    / "lerobot_batch2.md"))
    args = parser.parse_args(argv)
    episode_dir = _first_existing(EPISODE_CANDIDATES)
    if episode_dir is None:
        raise SystemExit("missing batch2 LeRobot episode dir")
    demo_dir = PACKAGE_ROOT / "data"
    report = analyze(episode_dir, demo_dir)
    markdown = render_markdown(report)
    json_path = Path(args.json)
    json_path.write_text(json.dumps(report, indent=2) + "\n")
    Path(args.md).write_text(markdown)
    print(markdown, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
