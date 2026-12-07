# Compact model data and code

The model formerly had 156 files, mostly separate NPZ/JSON pairs for reference
cases and sensitivity scans. These are consolidated without losing numerical
values or parameters. Duplicate numeric arrays are stored once.

- `archive/arrays.npz`: unique numerical arrays, with no pickle.
- `archive/records.json`: parameters, scalar results and tabulated traces; parsed
  content and exact original text bytes are both provided.
- `archive/index.json`: original case paths/array names mapped to stored arrays,
  including shape, dtype and SHA-256 of numeric bytes.
- `archive_io.py`: named readers, integrity verification and restoration.
- `core/` and the five physical drivers: optical/acoustic algorithms.
- `run.py`: restore inputs into a separate directory and optionally execute a driver.

Read a case without extracting hundreds of files:

```python
from model.archive_io import load_npz, load_json
d = load_npz('results/c1e-04_h2_dz4_dt0.25_s2.4_j0.5.npz')
parameters = load_json('results/c1e-04_h2_dz4_dt0.25_s2.4_j0.5.json')
```

The root `scripts/reproduce_model_checks.py` and `plot_figures.py` already use
these readers. The physical driver functions are unchanged. For the original
loose working layout, restore into a new directory:

```sh
python model/run.py --output-dir /path/to/new/model-work
python model/run.py --output-dir /path/to/another/new/model-work --driver continuous_acoustics
```

Restoration creates the many separate case files only in the chosen working
directory. A driver may use restored cached results; that is not a fresh solve.
For a guaranteed one-case fresh comparison use the root model-check script's
`--fresh-case` option with an empty output location.

All existing reference cases, sensitivity scans, grid traces and source
controls are preserved. NPZ ZIP-container bytes may differ when restored;
numeric values, names, dtype, shape and original text bytes are verified.
No bubble growth, phase change or moving-interface solver is added.
