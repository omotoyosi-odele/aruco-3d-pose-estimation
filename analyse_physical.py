"""Summarize the physical ArUco benchmark from one or more recording CSVs."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def rescale_marker_size(data, recorded_size_cm, corrected_size_cm):
    """Correct metric estimates only; reference distances and angles stay fixed.

    Uniformly scaling the marker object points and translation leaves their
    normalized camera projection unchanged. Retain the original observations,
    candidate selection, rotations, timings and detection statuses.
    """
    sizes = np.array([recorded_size_cm, corrected_size_cm], dtype=float)
    if not np.isfinite(sizes).all() or np.any(sizes <= 0):
        raise ValueError("Both marker sizes must be positive and finite.")
    if "marker_size_cm" in data and not np.allclose(
        data["marker_size_cm"].to_numpy(dtype=float), recorded_size_cm,
        rtol=0, atol=1e-9,
    ):
        raise ValueError("Recorded marker-size metadata does not match the specified source size.")
    corrected = data.copy()
    factor = corrected_size_cm / recorded_size_cm
    for col in ("width_depth_cm", "approx_depth_cm", "pnp_x_cm", "pnp_y_cm", "pnp_depth_cm"):
        corrected[col] = corrected[col] * factor
    return corrected


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csvs", nargs="+", type=Path)
    parser.add_argument("--output", type=Path, default=Path("runs/physical_summary"))
    parser.add_argument("--recorded-marker-size-cm", type=float,
                        help="Side length assumed when the input CSVs were recorded.")
    parser.add_argument("--corrected-marker-size-cm", type=float,
                        help="Remeasured side length; applies a post-hoc metric rescaling.")
    args = parser.parse_args()
    if (args.recorded_marker_size_cm is None) != (args.corrected_marker_size_cm is None):
        parser.error("Specify both marker sizes together, or neither.")
    d = pd.concat([pd.read_csv(p) for p in args.csvs], ignore_index=True)
    if d.duplicated(["trial", "frame"]).any():
        raise ValueError("Duplicate trial-frame IDs; select one complete session per trial.")
    expected = [(i+1, z, a, r) for i, (z, a, r) in enumerate(
        (z,a,r) for z in (30,50,100) for a in (0,30,60) for r in (1,2,3))]
    actual = list(d[['trial','reference_depth_cm','reference_inclination_deg','repeat']]
                  .drop_duplicates().sort_values('trial').itertuples(index=False,name=None))
    if actual != expected or not d.groupby('trial')['frame'].apply(
        lambda s: sorted(s.tolist()) == list(range(1,51))).all():
        raise ValueError("Expected the complete set of 27 placements x 50 frames.")
    correction = None
    if args.recorded_marker_size_cm is not None:
        d = rescale_marker_size(d, args.recorded_marker_size_cm, args.corrected_marker_size_cm)
        correction = {
            "recorded_marker_side_cm": args.recorded_marker_size_cm,
            "corrected_marker_side_cm": args.corrected_marker_size_cm,
            "translation_scale": args.corrected_marker_size_cm / args.recorded_marker_size_cm,
            "method": "Uniform metric rescaling of recorded width and PnP translations, without refitting pose candidates.",
            "reference_assumption": "Nominal reference distances and angles unchanged.",
            "source_csvs": [str(p) for p in args.csvs],
        }
    out=args.output
    out.mkdir(parents=True, exist_ok=True)
    for name, column in [('width','width_depth_cm'), ('approx','approx_depth_cm'), ('pnp','pnp_depth_cm')]:
        d[name+'_depth_bias_cm'] = d[column]-d.reference_depth_cm
        d[name+'_depth_mae_cm'] = d[name+'_depth_bias_cm'].abs()
    for name in ('approx','pnp'):
        d[name+'_inclination_mae_deg'] = (d[name+'_inclination_deg']-d.reference_inclination_deg).abs()
    d['flagged'] = d.orientation_status.eq('AMBIGUOUS')
    d['large_inclination_error'] = np.where(
        d.pnp_inclination_mae_deg.notna(), d.pnp_inclination_mae_deg.gt(10), np.nan)
    d['camera_and_calibrated_solver_ms'] = d.detection_ms+d.calibrated_solver_ms
    metrics=['width_depth_mae_cm','approx_depth_mae_cm','pnp_depth_mae_cm',
             'width_depth_bias_cm','approx_depth_bias_cm','pnp_depth_bias_cm',
             'approx_inclination_mae_deg','pnp_inclination_mae_deg']
    group=d.groupby(['reference_depth_cm','reference_inclination_deg'])
    condition=group[metrics].mean()
    condition['attempted_frames']=group.size()
    condition['detected_frames']=group.marker_detected.sum()
    condition['flagged_frames']=group.flagged.sum()
    condition['large_angle_error_frames']=group.large_inclination_error.sum()
    condition.to_csv(out/'by_condition.csv',float_format='%.6f')
    placement=d.groupby(['trial','reference_depth_cm','reference_inclination_deg','repeat']).agg(
        attempted_frames=('frame','size'), detected_frames=('marker_detected','sum'),
        depth_mean_cm=('pnp_depth_cm','mean'), depth_sd_cm=('pnp_depth_cm','std'),
        inclination_mean_deg=('pnp_inclination_deg','mean'), inclination_sd_deg=('pnp_inclination_deg','std'),
        unique_corner_sets=('corners_json','nunique'), flagged_frames=('flagged','sum'))
    if correction is not None:
        paired = d.groupby(['trial','reference_depth_cm','reference_inclination_deg','repeat'])[
            ['width_depth_mae_cm','approx_depth_mae_cm','pnp_depth_mae_cm']].mean()
        placement = placement.join(paired)
    placement.to_csv(out/'by_placement.csv',float_format='%.6f')
    between=placement.groupby(['reference_depth_cm','reference_inclination_deg'])[
        ['depth_mean_cm','inclination_mean_deg']].std()
    between.to_csv(out/'between_placement_sd.csv',float_format='%.6f')
    valid=d[d.pnp_inclination_mae_deg.notna()]
    flagged=valid[valid.flagged]
    unflagged=valid[~valid.flagged]
    summary={
        'attempted_frames':len(d), 'placements':len(placement),
        'camera_success_frames':int(d.camera_ok.sum()),'detections':int(d.marker_detected.sum()),
        'calibrated_pose_success_frames':int(d.pnp_depth_cm.notna().sum()),
        'valid_depth_estimates':{c:int(d[c].notna().sum()) for c in
                                  ['width_depth_cm','approx_depth_cm','pnp_depth_cm']},
        'mean_errors':{k:float(v) for k,v in d[metrics].mean().items()},
        'calibrated_depth_relative_mae_pct':float((d.pnp_depth_mae_cm/d.reference_depth_cm).mean()*100),
        'mean_within_placement_depth_sd_cm':float(placement.depth_sd_cm.mean()),
        'mean_within_placement_inclination_sd_deg':float(placement.inclination_sd_deg.mean()),
        'mean_between_placement_depth_sd_cm':float(between.depth_mean_cm.mean()),
        'mean_between_placement_inclination_sd_deg':float(between.inclination_mean_deg.mean()),
        'ambiguity':{'threshold_angle_error_deg':10,'flagged':len(flagged),
                     'unflagged':len(unflagged),'large_errors':int(valid.large_inclination_error.sum()),
                     'large_errors_flagged':int(flagged.large_inclination_error.sum()),
                     'flagged_mean_inclination_error_deg':float(flagged.pnp_inclination_mae_deg.mean()),
                     'unflagged_mean_inclination_error_deg':float(unflagged.pnp_inclination_mae_deg.mean())},
        'timing_ms':{'detection_median':float(d.detection_ms.median()),
                     'calibrated_solver_median':float(d.calibrated_solver_ms.median()),
                     'sum_median':float(d.camera_and_calibrated_solver_ms.median()),
                     'sum_p95':float(d.camera_and_calibrated_solver_ms.quantile(.95))},
        'limitations':['Manual nominal depth and inclination references, not precision metrology.',
                       'Frames within a placement are correlated and may have identical corner coordinates.',
                       'Ambiguity flag was developed on simulated observations and assessed on this limited physical setup.',
                       'Timing excludes acquisition, display, approximate solver, CSV writes and other overhead.']
    }
    if correction is not None:
        comparable = paired.dropna(subset=['approx_depth_mae_cm', 'pnp_depth_mae_cm'])
        summary['marker_size_correction'] = correction
        summary['paired_placement_comparison'] = {
            'comparable_placements': len(comparable),
            'calibrated_lower_mae_placements': int(
                (comparable.pnp_depth_mae_cm < comparable.approx_depth_mae_cm).sum()),
            'approximate_lower_mae_placements': int(
                (comparable.approx_depth_mae_cm < comparable.pnp_depth_mae_cm).sum()),
            'mean_calibrated_minus_approximate_mae_cm': float(
                (comparable.pnp_depth_mae_cm - comparable.approx_depth_mae_cm).mean()),
        }
    (out/'summary.json').write_text(json.dumps(summary, indent=2)+'\n')
    by_angle=d.groupby('reference_inclination_deg')[metrics].mean()
    plt.rcParams.update({'font.size': 10, 'axes.spines.top':False,'axes.spines.right':False,
                         'axes.titleweight':'bold','figure.dpi':150})
    fig,axes=plt.subplots(1,2,figsize=(10,4.1),layout='constrained')
    colors=['#88929e','#5073a6','#18867d']
    for k,color,label in zip(['width','approx','pnp'],colors,['Width-based','Approximate PnP','Calibrated PnP']):
        axes[0].plot(by_angle.index,by_angle[k+'_depth_mae_cm'],marker='o',lw=2.1,label=label,color=color)
    axes[0].set(title='Depth error versus inclination',xlabel='Nominal inclination (degrees)',ylabel='Depth MAE (cm)',xticks=[0,30,60],ylim=(0,None))
    axes[0].legend(frameon=False,loc='upper left',fontsize=9)
    axes[0].grid(axis='y',alpha=.2)
    vals=[summary['mean_errors'][k+'_depth_mae_cm'] for k in ['width','approx','pnp']]
    bars=axes[1].bar(['Width','Approx. PnP','Calibrated PnP'],vals,color=colors)
    axes[1].bar_label(bars,labels=[f'{v:.2f}' for v in vals],padding=3)
    axes[1].set(title='Overall depth error',ylabel='Depth MAE (cm)',ylim=(0,max(vals)*1.18))
    axes[1].grid(axis='y',alpha=.2)
    if correction is not None:
        fig.suptitle(f"Post-hoc marker size correction: {args.recorded_marker_size_cm:g} to {args.corrected_marker_size_cm:g} cm", fontsize=11)
    fig.savefig(out/'physical_depth_accuracy.png',dpi=190,bbox_inches='tight')
    plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(10,4.1),layout='constrained')
    flag_counts=d.groupby('reference_inclination_deg').flagged.sum()
    attempted=d.groupby('reference_inclination_deg').size()
    axes[0].bar(flag_counts.index,100*flag_counts/attempted,width=13,color='#b7832d')
    axes[0].set(title='Flag frequency by inclination',xlabel='Nominal inclination (degrees)',ylabel='Frames flagged (%)',xticks=[0,30,60],ylim=(0,60))
    axes[0].grid(axis='y',alpha=.2)
    both=valid.groupby('flagged').pnp_inclination_mae_deg.mean()
    bars=axes[1].bar(['Unflagged','Flagged'],[both.get(False,np.nan),both.get(True,np.nan)],color=['#18867d','#b7832d'])
    axes[1].bar_label(bars,fmt='%.2f',padding=3)
    axes[1].set(title='Inclination error by flag status',ylabel='Mean absolute error (degrees)',ylim=(0,9))
    axes[1].grid(axis='y',alpha=.2)
    fig.savefig(out/'physical_ambiguity.png',dpi=190,bbox_inches='tight')
    plt.close(fig)
    print(json.dumps(summary,indent=2))


if __name__=='__main__':
    main()
