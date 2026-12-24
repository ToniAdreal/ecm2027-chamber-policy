"""M26: extend the noise-robustness sweep to sigma = 2 cm.

The robust sweep (M10-M24) stopped at sigma = 1 cm, while the original
M9 noise sweep reached 2 cm only for the uncapped baseline on the
then-6-demo set. The submitted v4.3 package defaults to
``phase_advance_cap=4``; this tool measures that exact submission
config against the uncapped baseline at sigma = 2 cm on all 12
bundled demos, with sigma = 1 cm rerun as an anchor that must
reproduce the M24 robust-sweep numbers (same seed 20261114).

Grid: 2 configs x alpha 0.3 / 0.5 x sigma 1 cm / 2 cm, lookahead 2.
Noise touches only the observed EE positions; scoring uses the true
robot pose. Deterministic, CPU only, no simulator.

Usage (from the repo root):

    python3 -m tools.sweep_noise_2cm [--json evaluation/noise_2cm_m26.json]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ecm_policy.evaluate import evaluate_all_demos
from tools.sweep_robust import NOISE_SEED, SWEEP_ALPHAS, SWEEP_LOOKAHEAD

SWEEP_SIGMAS_M = (0.01, 0.02)

# (label, phase_window, phase_advance_cap) — cap4 is the v4.3 submission default.
CONFIGS = (
    ("baseline w250", 250, None),
    ("cap4 w250 (submission)", 250, 4),
)

# M24 robust sweep (evaluation/robust_sweep_b4_2.md), sigma = 1 cm anchor:
# (config label, alpha) -> demo-averaged mean position error (m), 4 dp.
ANCHOR_1CM = {
    ("baseline w250", 0.3): 0.5697,
    ("baseline w250", 0.5): 0.7235,
    ("cap4 w250 (submission)", 0.3): 0.3995,
    ("cap4 w250 (submission)", 0.5): 0.6135,
}


def _rows(results, window, cap, alpha, sigma):
    return [
        r
        for r in results
        if r.alpha == alpha
        and r.noise_sigma_m == sigma
        and r.phase_window == window
        and r.phase_advance_cap == cap
    ]


def sweep_table(results) -> str:
    lines = [
        "| config | alpha | noise sigma (m) | demos | mean pos err (m) | mean ori err (deg) | "
        "mean phase lag | stalled demos | mean gripper agree |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for label, window, cap in CONFIGS:
        for alpha in SWEEP_ALPHAS:
            for sigma in SWEEP_SIGMAS_M:
                rows = _rows(results, window, cap, alpha, sigma)
                if not rows:
                    continue
                grip = [r.gripper_agreement for r in rows if r.gripper_agreement is not None]
                grip_str = (
                    f"{100.0 * sum(grip) / len(grip):.1f}%" if grip else "n/a (no channel)"
                )
                stalled = sum(1 for r in rows if r.final_phase == 0)
                lines.append(
                    f"| {label} | {alpha} | {sigma} | {len(rows)} | "
                    f"{sum(r.mean_position_error_m for r in rows) / len(rows):.4f} | "
                    f"{sum(r.mean_orientation_error_deg for r in rows) / len(rows):.2f} | "
                    f"{sum(r.mean_phase_lag for r in rows) / len(rows):.0f} | "
                    f"{stalled} | {grip_str} |"
                )
    return "\n".join(lines)


def anchor_check(results) -> list[str]:
    """Sigma=1cm rows must reproduce the M24 numbers to 4 dp."""
    lines = []
    for label, window, cap in CONFIGS:
        for alpha in SWEEP_ALPHAS:
            rows = _rows(results, window, cap, alpha, 0.01)
            if not rows:
                lines.append(f"- {label} alpha {alpha}: MISSING")
                continue
            got = round(sum(r.mean_position_error_m for r in rows) / len(rows), 4)
            want = ANCHOR_1CM[(label, alpha)]
            verdict = "reproduces M24" if got == want else f"MISMATCH vs M24 {want}"
            lines.append(f"- {label} alpha {alpha}: {got:.4f} m ({verdict})")
    return lines


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--json",
        type=Path,
        default=Path(__file__).resolve().parent.parent
        / "evaluation"
        / "noise_2cm_m26.json",
        help="where to write the JSON results",
    )
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parent.parent
    results = []
    for label, window, cap in CONFIGS:
        for sigma in SWEEP_SIGMAS_M:
            print(f"sweeping {label} noise_sigma_m={sigma} ...", file=sys.stderr, flush=True)
            results.extend(
                evaluate_all_demos(
                    repo_root / "data",
                    alphas=SWEEP_ALPHAS,
                    lookahead=SWEEP_LOOKAHEAD,
                    noise_sigma_m=sigma,
                    noise_seed=NOISE_SEED,
                    phase_window=window,
                    phase_advance_cap=cap,
                )
            )

    table = sweep_table(results)
    print(table)
    anchors = anchor_check(results)
    print("\nAnchor check (sigma = 1 cm vs M24 robust sweep):")
    print("\n".join(anchors))

    num_demos = len({r.demo for r in results})
    out_dir = args.json.parent
    out_dir.mkdir(parents=True, exist_ok=True)
    args.json.write_text(
        json.dumps([r.as_dict() for r in results], indent=2) + "\n", encoding="utf-8"
    )
    summary = (
        "# ECM 2027 policy — M26 noise sweep extension to sigma = 2 cm\n\n"
        "Submission config (phase_advance_cap=4, lookahead 2) vs uncapped "
        "baseline, alpha 0.3 / 0.5, Gaussian observation noise sigma "
        f"1 cm / 2 cm, seed {NOISE_SEED}, averaged over {num_demos} demos. "
        "The 1 cm rows are an anchor: same seed and demo set as the M24 "
        "robust sweep, so they must reproduce its numbers exactly. "
        "Errors use the TRUE robot pose; noise touches only the observed "
        "EE positions. Deterministic, no GPU, no simulator, no "
        "competition score claimed.\n\n"
        + table
        + "\n\nAnchor check (sigma = 1 cm vs M24):\n\n"
        + "\n".join(anchors)
        + "\n"
    )
    md_path = args.json.with_suffix(".md")
    md_path.write_text(summary, encoding="utf-8")
    print(f"\nwrote {args.json} and {md_path}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
