# Archived single-phase numerical calculations

These scripts/arrays come from the exact V66 source ZIP. Filenames retain the
original algorithm lineage. They describe optical heat deposition and fixed-
boundary linear acoustics; no bubble growth, two-phase feedback or ejection is solved.

Use `../scripts/reproduce_model_checks.py` for a read-only stored-array check;
use its `--fresh-case --output-dir NEW_EMPTY_DIRECTORY` option to actually
rerun one intermediate-concentration reference case. That entry point writes
outside the archived arrays and compares the fresh result numerically.

The five top-level research drivers and core functions are preserved without
rewriting the physical algorithm. Several core modules retain optional historical
`__main__` drivers/fallback paths to earlier workspaces. Those historical drivers
are not advertised portable entry points. Do not execute every file indiscriminately.
The current portable path imports the core functions and resolves them locally.
The source and continuous-time drivers may return cached numerical outputs.

All current and ancillary numerical arrays are retained, including comparison
families that are not used for each main figure. Historical PCA/condition results
are segregated under `legacy/model_history` so they cannot be mistaken for the
current survey tables. See the root README mapping before choosing an array.
The stored three-dimensional calculation products are slices, histories and
source fields; they are not a stored four-dimensional full-time-volume solution.
