"""Matched-grid three-concentration optical/acoustic comparisons for V32.

These are regularized ray optics and single-phase linear pressure calculations,
not simulations of bubble growth, cavitation thresholds, or jet breakup.
"""
import json
import sys
from pathlib import Path

if __name__ == '__main__' and (Path(__file__).resolve().parent/'archive/index.json').exists():
    raise SystemExit('Use python model/run.py --output-dir NEW_FOLDER --driver compute_sources to restore data and run this driver.')

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "core"))
from acoustic_response_control import project_heat
from ray_geometry import R
from three_dimensional_source_control import acoustic, GAMMA, C


def run_case(c, h_um, dz_um, dt_ns, smoothing_um=2.4, floor=0.5):
    tag = f"c{c:.0e}_h{h_um:g}_dz{dz_um:g}_dt{dt_ns:g}_s{smoothing_um:g}_j{floor:g}"
    target = HERE / "results" / f"{tag}.npz"
    metadata_path = target.with_suffix(".json")
    if target.exists() and metadata_path.exists():
        return json.loads(metadata_path.read_text(encoding="utf-8"))
    x, q, meta = project_heat(c, 1.36, floor, h_um, 192, 1.0, 0.15,
                              smoothing_um=smoothing_um)
    h, dz, dt = h_um * 1e-6, dz_um * 1e-6, dt_ns * 1e-9
    nz = 2 * round(240e-6 / dz) + 1
    z = (np.arange(nz) - nz // 2) * dz
    factor = np.exp(-2 * (z / 1e-3)**2)
    q3 = np.asarray(q[:, :, None] * factor[None, None, :], dtype=np.float32)
    tt, cc, fields = acoustic(q3, h, dz, dt, limit_ns=125)
    mean_q = meta["input_J_per_m"] / (np.pi * R**2)
    xx, yy = np.meshgrid(x, x, indexing="ij")
    disk = xx**2 + yy**2 < R**2
    inner = xx**2 + yy**2 < (.85 * R)**2
    scale = GAMMA * mean_q / 1e6
    metrics = {}
    for t, field in fields.items():
        tensile = np.maximum(-field, 0) * inner
        metrics[t] = {
            "mean_interior_tension_over_pstar": float(tensile.sum() / inner.sum() / scale),
            "negative_area_fraction_interior": float(np.mean(field[inner] < 0)),
            "tensile_weighted_centroid_y_over_R": float(np.sum(tensile * yy) / tensile.sum() / R) if tensile.sum() else None,
            "downstream_half_tensile_weight_fraction": float(tensile[yy > 0].sum() / tensile.sum()) if tensile.sum() else None,
        }
    meta.update({"tag": tag, "c_mol_L": c, "h_um": h_um, "dz_um": dz_um,
                 "dt_ns": dt_ns, "Jmin": floor, "rays": 192,
                 "optical_ds_um": 1., "optical_dt_ns": .15,
                 "grid_shape": list(q3.shape), "CFL": float(C*dt*np.sqrt(2/h**2+1/dz**2)),
                 "pstar_MPa": scale, "mean_q_J_m3": mean_q,
                 "downstream_half_heat_fraction": float(q[yy > 0].sum()/q.sum()),
                 "metrics": metrics,
                 "scope": "Regularized refracted source; 3D linear single-phase wave; 6 ns uniform heat rate; 15 mJ incident pulse; no cavitation feedback."})
    np.savez_compressed(target, coord_um=x*1e6, q_J_m3=q, t_ns=tt,
                        center_MPa=cc, **{f"p{t}_MPa":f for t, f in fields.items()})
    metadata_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(tag, "centroid", meta["projected_smoothed_centroid_y_over_R"],
          "q integral", meta["input_J_per_m"], flush=True)
    return meta


def main():
    results = []
    for c in (1e-5, 1e-4, 1e-3):
        for h, dz in ((3., 6.), (2., 4.)):
            results.append(run_case(c, h, dz, .25))
    for c in (1e-5, 1e-4, 1e-3):
        results.append(run_case(c, 2., 4., .25, smoothing_um=4.8))
    # A time-step check at each end of the concentration range.
    for c in (1e-5, 1e-3):
        results.append(run_case(c, 2., 4., .125))
    for c in (1e-5, 1e-4, 1e-3):
        for floor in (.25, 1.):
            results.append(run_case(c, 2., 4., .25, floor=floor))
    (HERE / "results/source_runs.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print("Completed", len(results), "cases", flush=True)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-directory", type=Path,
                        help="Write independently recomputed arrays in this new/existing run directory.")
    args = parser.parse_args()
    if args.output_directory:
        HERE = args.output_directory.resolve()
    (HERE / "results").mkdir(parents=True, exist_ok=True)
    main()
