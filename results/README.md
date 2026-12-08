# Results

Outputs of the final revision (strict protocol: training-only scaler, separate development and calibration blocks, identical C1/C2/C3 test targets; seed 42; test n = 29,212).
They are produced by `run_all.py` (see the top-level README) and are the values reported in the manuscript.

| Folder / file | Content |
|---|---|
| `manuscript_outputs/` | `Table_1`–`Table_7` (CSV and DOCX), `Fig_1.png`, `Fig_6.png`, `Fig_7.png` (manuscript tables and figures) |
| `tables/` | `T01_partition_manifest`, `T02_feature_manifest`, `T03_primary_results`, `T05_probabilistic_metrics`, `T06_conditional_coverage`, `T08_hac_dm`, `T09_baselines`, `T10_ramps_peaks`, `T11_component_study`, `T14_permutation_importance`, `T_frozen_sensitivity`, `T_frozen_DM`, `T_attention_perturbation`, `T_attention_stability` |
| `results/` | `primary_results.csv`, `m00_primary_results.csv`, `c3_features.json`, `s06_feature_provenance.json`, `data_audit.json`, `attention_profile_C2_DTAQ.csv` |
| `results/predictions/` | Timestamp-level quantile predictions and CQR bounds for the calibration and test partitions, all 9 models (no observed demand values) |

The raw demand workbook and the Visual Crossing weather data are not included (source terms).
