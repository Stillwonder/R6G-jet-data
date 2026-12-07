# R6G jet data and code — V2.0.0

Companion to **Cavitation and bilateral ejection from transversely irradiated liquid
microjets**, Cheng Xu, Wangxinmao Yu, Yibo Zhao, Tianqi Zhai, Xinyan Zhao and Weiwei Deng.
Prepared December 7, 2026, matching the PRF third-generation manuscript (V66).
The manuscript is not described as accepted or published.

## Version identity

- Previous archived version: `10.5281/zenodo.24359532` (V1.0.0).
- Collection DOI for all versions: `10.5281/zenodo.24359531`.
- This version DOI: **not assigned at preparation time**. Update the top-level
  `doi` in CITATION.cff and metadata/dataset.json after the actual new DOI exists.
- Development repository: https://github.com/Stillwonder/R6G-jet-data

This is an updated analysis of the same 3027 manually annotated shots and 32
conditions, not an additional survey. Paired-edge straight-axis fitting and
row-aligned masks change the per-frame features and their PCA/condition summaries.
Current PC1 explains **89.55628659395138%** of standardized variance, compared
with about 85.82% in the old public processing. Calibration is **5.64 um/pixel**.
Do not mix old PCA parameters or feature tables with these files.

Previous releases remain historical versions. This package does not duplicate
the old release, old PCA scores, extracted old artwork bitmaps, private review
records, local app logs or regenerable preview products. Original development
names such as v34/v40 in physical results identify algorithms still supporting
the present paper; they are not automatically obsolete merely because of the name.

## Contents

| Path | Purpose |
|---|---|
| data/per_frame.csv | Current features, labels and original image hashes for all 3027 shots |
| data/per_condition.csv | 32 condition summaries, counts and bootstrap intervals |
| data/source_morphology.csv | 14 conditions matched to modeled concentrations |
| data/transmittance_recovered.csv | Coordinates recovered from vector markers, not raw meter exports |
| data/auxiliary/ | Current beam-offset, endpoint/mask and delay-screening evidence |
| metadata/ | Full-precision PCA, image rules, field dictionary, source identity and file provenance |
| examples/raw/ | Six previously distributed, byte-identical original survey JPEGs |
| scripts/ | Portable statistics, extraction, plot and integrity checks |
| model/ | Core optical/acoustic functions, research drivers and relevant archived numerical cases |
| figures/reference/ | Exact 11 main and 12 supplemental figure assets used by V66 |
| validation/report.json | Checks actually executed on this curated package |

The other 3021 original survey frames and the complete separate multi-delay raw
sets are not included; they are available from the corresponding author on
reasonable request. No new raw images are disclosed here. Reference figure PDFs
are derived artwork, not substitutes for raw camera files. Manuscript PDFs are
not included. Data/documentation and authored figures are CC BY 4.0; code is MIT.

## Execute the portable workflow

Use Python 3.10+ and the dependencies in requirements.txt. No network connection
is required after installation. Scripts resolve the repository from their own
location and write generated products separately from input data:

```sh
python -m pip install -r requirements.txt
python scripts/reproduce_statistics.py
python scripts/extract_image_features.py
python scripts/reproduce_model_checks.py
python scripts/plot_figures.py
python scripts/verify_repository.py
```

Statistics recompute the all-frame PCA and replay every condition interval.
Image extraction defaults to the six bundled originals. To re-extract the whole
survey if its raw files are separately supplied, use:

```sh
python scripts/extract_image_features.py --raw-root /path/to/RAW --output-dir /path/to/new/run
```

The layout is `RAW/condition_id/frame_id`; composite identity and original-byte
hashes must match. Manual labels never change during extraction.

The default model checker re-integrates archived source/pressure arrays. To
actually execute one new intermediate-concentration optical-source + 3D acoustic
case, choose an empty output location:

```sh
python scripts/reproduce_model_checks.py --fresh-case --output-dir /path/to/new/model-run
```

This is one 15 mJ, 2/4 um grid, 0.25 ns case, not a rerun of all sensitivities or
an experimental validation. More expensive model drivers should be executed in
a working copy; cached results are not fresh simulations. For a full source
suite use `python model/compute_sources.py --output-directory /path/to/new/run`.
Core functions and physical function definitions remain unchanged from V66;
obsolete standalone drivers and local workspace fallback paths were removed.

## Definitions needed for correct reuse

Join rows by `(condition_id,frame_id)`, not by filename alone. Preserve row_index
and condition order for finite-bootstrap replay. Survey delay is nominally 15 us
with practical delay discrimination about 4 us. These are independent shots,
not a tracked trajectory. Incident light propagates +y; image left is incident,
right transmitted, imaging is perpendicular, jet axis is z. Ep is nominal
calibrated **whole-beam** incident energy, not intercepted or deposited energy.
No per-shot energy or timestamp log is available.

`a` is exterior-mask pixels divided by the 360-column ROI area, not liquid mass
or volume. `ell_um` is a one-sided connected half-span from the fitted axis,
including the core. `ns` and `nc` count image structures, not three-dimensional
bubbles. `Ba` and `Bl` require nonzero exterior-mask area independently of the
manual state; blank is undefined, not zero. Condition means average eligible
frame ratios, rather than pooling areas/lengths. S0 can have a nonzero mask.

PCA uses `(a,ell_um,ns,nc)` with natural log1p, full-sample means and sample SD
(ddof=1), and frozen positive loadings. Length enters numerically in micrometers.
All 3027 frames determine the decomposition without their manual state labels.

Bootstrap: NumPy default_rng(502026), 2000 whole-frame resamples, groups ordered
by concentration then energy, rows in original order, metrics S/PC1/Ba/Bl/We/
Ba-minus2px/Ba-plus2px; linear 2.5/97.5 percentile endpoints. Eligibility is the
nonblank subset for each side metric. Intervals describe frame-sampling
variation, not every calibration, energy, annotation or segmentation error.

The geometric proxy is U_g=max(ell_um-96.5,0)/15 in m/s and
We_g=789*U_g^2*96.5e-6/0.0234. It is not an instantaneous measured velocity.
Fplus integrates negative pressure perturbation over radius <0.85R; it is not
an exterior-area fraction. The 11–19 us timing scenario is a common scale change,
separate from bootstrap uncertainty.

## Numerical evidence map

| Paper item | Source within this package |
|---|---|
| Main Fig. 7/8; Tables S1–S3/S10 | current data/per_frame.csv, per_condition.csv and metadata PCA |
| Fig. 9, Table II | model/results/c*_h2_dz4_dt0.25_s2.4_j0.5 arrays and JSON |
| Fig. 10, Fig. S4 | model/results/v33_evolution_c* |
| Fig. 11 | model/results/v34_acoustic_c*_h2_rectangle |
| Fig. S1 | archived c* grid, timestep, ray-width and smoothing variants |
| Fig. S2 | v34_acoustic_c1e-04_* temporal/grid cases |
| Fig. S3 | model/inputs/acoustics/ablation_dx2_dt0.25.csv |
| Fig. S5, Table S5 | data/source_morphology.csv |
| Fig. S6/S7, Table S7 | derivable from current labels/identifiers; independent replay script |
| Fig. S8, Table S9 | data/auxiliary/v49_* records and frozen manual screening decisions |
| Fig. S9 | data/auxiliary/v50_overlay.json and current extraction functions; full raw frames separately required |
| Fig. S10 | data/auxiliary/v47_centroid.json and optical source cases |
| Fig. S11 | model/inputs/acoustics/threeD_h2_dz4_dt0.25.npz |
| Fig. S12 | model/v35_inputs/trace_* and summary_* |
| Table S4/S6/S8 | v34_thermal.json, v37_vapor_pressure.json and v40_sigma_summary.csv |

Exact reference figures and their hashes are listed in metadata/figure_map.csv.
Portable replots reproduce the numerical content of Figs. 7,8,11,S11, not the
exact typography of every reference figure. Stored 3D results are source fields,
slices and histories, not full four-dimensional space-time simulation volumes.

This is regularized geometric optics and fixed-boundary linear single-phase
thermoacoustics. It does not simulate nucleus inception, bubble growth, phase
change or moving interfaces. Temperature references above boiling do not predict
actual post-phase-change temperatures. The highest surveyed concentrations are
outside the modeled monomeric source range. Numerical reproducibility does not
establish the whole ejection mechanism or measured nanosecond pressure.
