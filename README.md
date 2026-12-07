# ML-1 – Member 4 (Alamir): modelling and metrics

Files: `src/ml1/cv.py`, `src/ml1/models.py`, `src/ml1/sample.py` (synthetic placeholder), `tests/test_modelling.py`,
`notebooks/ml1_sections_7_9_modelling.ipynb` (drop-in sections 7-9). Jira: T-04 (UHM-48), T-05 (UHM-49).

## Use
```python
from ml1 import cv, models
df = cv.assign_folds(df, block_m=1000, n_folds=5, seed=42)         # adds block_id, fold
base = models.cross_validate(df, "baseline")                        # NDVI-only linear
rf   = models.cross_validate(df, "rf",  param_grid=models.RF_GRID)  # tuned inside each training split
xgb  = models.cross_validate(df, "xgb", param_grid=models.XGB_GRID)
models.compare({"baseline": base, "rf": rf, "xgb": xgb})
```
`cross_validate(..., return_oof=True)` also returns out-of-fold predictions (for Zeynep's residuals).
`models.metrics_report(results)` gives the JSON structure proposed for `reports/run_<tag>.json`.

## Needs from others
- Rangeetha: real `data/snapshot_<tag>.parquet` (Wed Dec 9, noon) and the `load_config` key names for block size, folds and seed
  (`cv.settings` accepts `block_size_m`/`block_m`, `folds`/`n_folds`, `seed`, else defaults 1000 m, 5, 42).
- Zeynep: confirm the metrics format and that she can use the out-of-fold predictions.
- Until the snapshot arrives, all numbers come from synthetic data and are not results.

Run tests: `python -m pytest -q` (needs pandas, scikit-learn, xgboost, pyarrow).
