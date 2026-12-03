# Aligned batch2 LeRobot cross-check (ECM 2027, M25)

Dataset `sgeaichallenge/ecm2027_sim_data`, lastModified 2026-12-02T05:26:06.000Z: 600 LeRobot episode dirs ({'batch1': 173, 'batch2': 227, 'batch3': 200}). batch2 LeRobot release added 2026-12-01/02; the M24-guessed path .../batch2_lerobot3.0 does not exist, the real path is .../batch2/.

Episode batch2/ChamberServiceTask_1792554403175855: robot Galbot-Mobile, codebase v3.0, 30 fps, 7565 frames. Features: observation.state float32[77], action float32[20], episode_index int64[1], frame_index int64[1], index int64[1], task_index int64[1], observation.images.first_person_camera_rgb video[480, 640, 3], observation.images.left_hand_camera_rgb video[224, 224, 3], observation.images.right_hand_camera_rgb video[224, 224, 3], timestamp float32[1]

Conversion report: source demo `demo_7`, source ZIP 12572 frames, HDF5 7566 frames, video start frame 5007, output 7565 frames, unavailable HDF5 tail frames 1; state from HDF5 obs/joint_pos, actions from HDF5 actions, action alignment max error 0.0; QC: all parquet values and every decoded video frame verified.
stats.json reproduces exactly for observation.state: True (min diff 0.0, max diff 0.0).
stats.json reproduces exactly for action: True (min diff 0.0, max diff 0.0).

Action is 20-dim, state 77-dim; both quaternions unit-norm on all 7565 frames (left 0.999999967-1.000000093, right 0.999999962-1.000000114); layout [pos(3)+quat(4)] x 2 arms + gripper(2) + base(4) matches our 20-dim legacy action. Gripper left values [1.0] (constant), right [-1.0, 1.0]; base mean ~0, std [0.274, 0.25, 0.319, 0.334]. Timestamp dt median 0.033333 s (30 Hz); frame_index contiguous: True.

Trajectory match vs demo_7 bundle (7565 frames compared, 1 demo tail frame(s) dropped): left position L2 max 2.341e+00 m (mean 1.592e+00), right max 1.807e+00 m (mean 8.791e-01); quaternions as stored (wxyz) max abs diff left 1.289e+00, right 1.350e+00; rolled (xyzw) max abs diff left 1.161e+00, right 1.713e+00. Quat order matching the data: undetermined_neither_matches: neither the wxyz nor the xyzw reading matches the bundle, so this episode is a different recording and cannot discriminate the quat order.

Rest-pose comparison (LeRobot first frame vs our 12 demo bundles, L2 on EE position):
- demo_0_ee_poses (7471 steps): left 0.8383 m, right 0.4066 m.
- demo_2_ee_poses (5632 steps): left 0.8383 m, right 0.4065 m.
- demo_7_ee_poses (7566 steps): left 0.8383 m, right 0.4065 m.
- demo_9_ee_poses (5122 steps): left 0.8382 m, right 0.4065 m.
- demo_b2_0_ee_poses (4106 steps): left 0.8372 m, right 0.4032 m.
- demo_b2_3_ee_poses (4022 steps): left 0.8372 m, right 0.4032 m.
- demo_b3_0_ee_poses (4503 steps): left 0.8372 m, right 0.4032 m.
- demo_b3_1_ee_poses (5823 steps): left 0.8372 m, right 0.4032 m.
- demo_b3_2_ee_poses (6163 steps): left 0.8372 m, right 0.4032 m.
- demo_b4_0_ee_poses (4212 steps): left 0.8372 m, right 0.4032 m.
- demo_b4_1_ee_poses (5263 steps): left 0.8372 m, right 0.4032 m.
- demo_b4_2_ee_poses (5725 steps): left 0.8372 m, right 0.4032 m.

The conversion report's `demo_7` is NOT our demo_7 bundle: the per-step trajectory comparison refutes it (left position L2 max 2.34 m, mean 1.59 m), the nearest-frame search never gets below 0.84 m, and the two trajectories live in disjoint workspaces (LeRobot left x 0.27..0.71 vs demo_7 x -1.71..0.11). The frame-count match (7566 HDF5 frames) is a name collision: the organizers' internal demo numbering is a different recording session from our Batch 1 demo_7 bundle. The M20 gap therefore stands -- no LeRobot episode can be dropped into our bundles as-is -- and the quat order stays pinned only by the M21 code provenance, since neither reading matches this episode either.
