"""Summarize the seeded synthetic benchmark and visualize calibrated depth errors."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path)
    parser.add_argument("--output", type=Path, default=Path("runs/synthetic_summary"))
    args = parser.parse_args()
    d = pd.read_csv(args.csv)
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    metrics = ["width_error_cm", "approx_depth_error_cm", "pnp_depth_error_cm",
               "pnp_rotation_error_deg", "oracle_rotation_error_deg"]
    means = d.groupby("yaw_deg")[metrics].mean()
    means.to_csv(out / "by_yaw.csv", float_format="%.6f")
    noisy = d[d.noise_px > 0].copy()
    noisy["flagged"] = noisy.reprojection_gap_px.lt(1) & noisy.candidate_separation_deg.ge(10)
    noisy["large_error"] = noisy.pnp_rotation_error_deg.gt(10)
    clean = d[d.noise_px == 0]
    summary = {
        "trials": len(d),
        "valid_poses": int(d.pnp_depth_error_cm.notna().sum()),
        "mean_errors": d[metrics].mean().to_dict(),
        "noiseless_trials": len(clean),
        "noiseless_max_rotation_error_deg": float(clean.pnp_rotation_error_deg.max()),
        "noiseless_max_translation_error_cm": float(clean.pnp_translation_error_cm.max()),
        "noisy_trials": len(noisy),
        "noisy_alternate_better": int((noisy.oracle_rotation_error_deg + 1e-8 < noisy.pnp_rotation_error_deg).sum()),
        "noisy_flagged": int(noisy.flagged.sum()),
        "noisy_unflagged": int((~noisy.flagged).sum()),
        "noisy_large_rotation_errors": int(noisy.large_error.sum()),
        "noisy_large_rotation_errors_flagged": int((noisy.large_error & noisy.flagged).sum()),
        "noisy_unflagged_rotation_mae_deg": float(noisy.loc[~noisy.flagged, "pnp_rotation_error_deg"].mean()),
        "noisy_flagged_rotation_mae_deg": float(noisy.loc[noisy.flagged, "pnp_rotation_error_deg"].mean()),
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "axes.titleweight": "bold"})
    fig, ax = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    for col, label, color in [
        ("width_error_cm", "Width", "#88929e"),
        ("approx_depth_error_cm", "Approx. PnP", "#5073a6"),
        ("pnp_depth_error_cm", "Calibrated PnP", "#18867d"),
    ]:
        ax[0].plot(means.index, means[col], "o-", lw=2, label=label, color=color)
    ax[0].set(title="Depth error across viewing angle", xlabel="Yaw (degrees)", ylabel="Depth MAE (cm)", xticks=means.index, yscale="log")
    ax[0].legend(frameon=False)
    ax[1].plot(means.index, means.pnp_rotation_error_deg, "o-", lw=2, color="#18867d", label="Selected pose")
    ax[1].plot(means.index, means.oracle_rotation_error_deg, "o--", lw=2, color="#b7832d", label="Oracle (diagnostic only)")
    ax[1].set(title="Rotation error and ambiguity", xlabel="Yaw (degrees)", ylabel="Rotation MAE (degrees)", xticks=means.index, ylim=(0,None))
    ax[1].legend(frameon=False)
    for a in ax:
        a.grid(axis="y", alpha=.2)
    fig.savefig(out / "synthetic_pose_accuracy.png", dpi=190)
    plt.close(fig)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
