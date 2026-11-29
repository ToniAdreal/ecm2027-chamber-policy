"""LeRobot-fed replay-follow variant (ECM 2027 milestone 21).

The organizers published the training data in LeRobot format on
2026-11-26 (``Roco_ChamberTask_LeRobot_v30/`` in
``sgeaichallenge/ecm2027_sim_data``; M20 cross-checked one episode).
This module adapts a LeRobot episode into the (T, 2, 7) demo-bundle
format the replay-follow core consumes, so the same policy and the
same lagged-follower evaluation run on organizer-released LeRobot
episodes without any change to the core.

Quaternion order -- PINNED this milestone (see also
``evaluation/lerobot_follow.md``):

* Legacy 20-dim actions, HDF5 ``obs/eef_quat`` and LeRobot actions
  are ``(w, x, y, z)``. Evidence: the starter repo's own MDP action
  code (``robofinals/core/mdp/actions/decoupled_wbc_action.py:261``)
  says "Scipy requires quat xyzw, IsaacLab uses wxyz so a conversion
  is needed" and rolls the 20-dim action quats (cols 3:7, 10:14) with
  ``np.roll(quat, -1)`` before ``R.from_quat``; the observation
  helper ``get_eef_quat`` returns IsaacLab ``body_quat_w`` (scalar
  first); our ``trajectory.py`` verified Batch 2 ``eef_quat`` is
  ``(w, x, y, z)`` against Batch 1 at the shared rest pose.
* The official 19-dim gRPC policy interface is ``(x, y, z, w)``.
  Evidence: the starter README's policy-interface section --
  "``eef_quat`` | ``[2,4]`` float32 | Left then right end-effector
  world orientation, quaternion ``[x,y,z,w]``" and "Both arms use
  absolute end-effector target poses in the robot root frame,
  ``[x,y,z,qx,qy,qz,qw]``". Our gRPC client already complies: it
  builds the core with ``action_quat_order="xyzw"`` and
  ``core_action_to_19`` keeps the reordered poses (see the
  wire-format test in ``tests/test_grpc_client.py``).

  The direct rest-pose comparison does NOT discriminate the order:
  the sampled LeRobot episode's first-frame quats match none of our
  9 HDF5 bundles under either interpretation (wxyz L2 1.46/1.37,
  xyzw L2 1.47/1.49; M20), because it is a different recording with
  a different anchor -- so the pin rests on the code provenance
  above, and the non-match is recorded honestly here rather than
  claimed as evidence.

Gripper mapping: the LeRobot action gripper columns carry the *env
action* scale (``-1`` close, ``+1`` open -- the starter repo's
``BinaryJointPositionAction`` convention, same scale the core emits),
not joint positions. They are mapped to synthetic joint positions
(``-1`` -> ``GRIPPER_JOINT_CLOSED`` 1.703, ``+1`` ->
``GRIPPER_JOINT_OPEN`` 0.0) so the core's existing midpoint-threshold
replay path reproduces the recorded binary command exactly. The
mapping is exact by construction; the evaluation's gripper agreement
therefore checks pipeline consistency, not a learned behaviour.

Honest limits, stated plainly: the LeRobot episode is a different
recording from all 9 HDF5 demos (rest pose matches none of them, M20),
so this variant is a *self-contained* replay-follow on LeRobot data --
it proves the pipeline can consume LeRobot episodes once the quat
order is pinned, it does not drop a LeRobot episode into the HDF5
bundles. The 77-dim ``observation.state`` semantics are still
unresolved (``info.json`` names are null), so the variant follows the
recorded *action* trajectory only, exactly like the HDF5 variant.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from .core import (
    GRIPPER_JOINT_CLOSED,
    GRIPPER_JOINT_OPEN,
)

# LeRobot 20-dim action layout, pinned by M20 from the data itself:
# [left pos(3) + quat(4), right pos(3) + quat(4), gripper(2), base(4)].
# Quaternions are (w, x, y, z) -- see the module docstring.
LEROBOT_ACTION_DIM = 20
LEROBOT_GRIPPER_COLS = (14, 15)
LEROBOT_BASE_COLS = slice(16, 20)

# LeRobot env-action gripper scale: -1 closes, +1 opens (starter repo
# BinaryJointPositionAction convention; the same scale the core emits).
LEROBOT_GRIPPER_CLOSE = -1.0
LEROBOT_GRIPPER_OPEN = 1.0

# Float32 parquet quats are unit-norm to ~1e-6 (M20 measured
# 0.9999999-1.0000003 on the sampled episode); 1e-3 leaves ample room
# for float32 rounding while still catching a wrong column layout.
QUAT_NORM_TOL = 1e-3


def lerobot_action_to_demo(action: np.ndarray):
    """Convert a (T, 20) LeRobot action array to demo-bundle arrays.

    Returns ``(ee_poses, gripper_pos)``: ``ee_poses`` is (T, 2, 7)
    [pos(3) + quat(4) in (w, x, y, z), passed through as stored] and
    ``gripper_pos`` is (T, 2) synthetic Galbot gripper joint positions
    (0.0 open, 1.703 closed) mapped from the binary env-action
    gripper columns. Raises ``ValueError`` on a wrong shape, a
    non-finite value, a non-unit quaternion, or a gripper value that
    is not (within tolerance) -1 or +1.
    """
    arr = np.asarray(action, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] != LEROBOT_ACTION_DIM:
        raise ValueError(
            f"LeRobot action must have shape (T, 20), got {arr.shape}"
        )
    if arr.shape[0] == 0:
        raise ValueError("LeRobot action has zero rows")
    if not np.all(np.isfinite(arr)):
        raise ValueError("LeRobot action contains NaN or infinite values")
    ee_poses = np.empty((arr.shape[0], 2, 7), dtype=np.float64)
    ee_poses[:, 0, :] = arr[:, 0:7]
    ee_poses[:, 1, :] = arr[:, 7:14]
    for arm in range(2):
        norms = np.linalg.norm(ee_poses[:, arm, 3:7], axis=1)
        if np.any(np.abs(norms - 1.0) > QUAT_NORM_TOL):
            raise ValueError(
                f"arm {arm} LeRobot quaternions are not unit-norm "
                f"(min {norms.min():.6f}, max {norms.max():.6f}); "
                "the action layout may differ from the pinned "
                "[pos(3)+quat(4)] x 2 + gripper(2) + base(4)"
            )
    gripper_cmd = arr[:, list(LEROBOT_GRIPPER_COLS)]
    if np.any(
        (np.abs(gripper_cmd - LEROBOT_GRIPPER_CLOSE) > 1e-6)
        & (np.abs(gripper_cmd - LEROBOT_GRIPPER_OPEN) > 1e-6)
    ):
        raise ValueError(
            "LeRobot gripper columns must be -1 (close) or +1 (open); "
            f"got values outside that set: "
            f"{sorted(set(float(v) for v in np.unique(gripper_cmd)))}"
        )
    gripper_pos = np.where(
        gripper_cmd < 0.0, GRIPPER_JOINT_CLOSED, GRIPPER_JOINT_OPEN
    )
    return ee_poses, gripper_pos


def load_lerobot_episode(parquet_path: str | Path):
    """Load one LeRobot episode parquet into demo-bundle arrays.

    Returns ``(ee_poses, gripper_pos, info)``; ``info`` records the
    row count, the frame_index contiguity check, and the timestamp
    step (30 Hz expected). Raises ``ImportError`` when pyarrow is not
    installed and ``ValueError`` when the parquet lacks the ``action``
    column. The action layout itself is validated by
    :func:`lerobot_action_to_demo`.
    """
    try:
        import pyarrow.parquet as pq
    except ImportError as exc:  # pragma: no cover - venv-only path
        raise ImportError(
            "pyarrow is required to read LeRobot parquet files"
        ) from exc
    table = pq.read_table(parquet_path)
    if "action" not in table.column_names:
        raise ValueError(
            f"{parquet_path} has no 'action' column "
            f"(columns: {table.column_names})"
        )
    action = np.array(table.column("action").to_pylist(), dtype=np.float64)
    ee_poses, gripper_pos = lerobot_action_to_demo(action)
    info = {
        "rows": int(action.shape[0]),
        "action_dim": int(action.shape[1]),
    }
    if "frame_index" in table.column_names:
        frame_index = np.array(
            table.column("frame_index").to_pylist(), dtype=np.int64
        )
        info["frame_index_contiguous"] = bool(
            np.array_equal(frame_index, np.arange(action.shape[0]))
        )
    if "timestamp" in table.column_names:
        ts = np.array(table.column("timestamp").to_pylist(), dtype=np.float64)
        info["timestamp_dt_median_s"] = float(np.median(np.diff(ts)))
    return ee_poses, gripper_pos, info
