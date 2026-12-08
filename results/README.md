# Results

Outputs of the final revision (strict protocol: training-only scaler, separate development and calibration blocks, identical C1/C2/C3 test targets; seed 42; test n = 29,212).
They are produced by `run_all.py` (see the top-level README) and are the values reported in the manuscript.

| Folder / file | Content |
|---|---|
| `results/` | `primary_results.csv`, `m00_primary_results.csv`, `c3_features.json`, `s06_feature_provenance.json`, `data_audit.json`, `attention_profile_C2_DTAQ.csv` |
| `results/predictions/` | Timestamp-level quantile predictions and CQR bounds for the calibration and test partitions, all 9 models (no observed demand values) |

The raw demand workbook and the Visual Crossing weather data are not included (source terms).
