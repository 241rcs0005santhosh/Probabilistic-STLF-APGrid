# "Probabilistic Short-Term Load Forecasting with Dilated Temporal Convolutional Networks and Conformal Calibration: Evidence from the Andhra Pradesh State Grid"

[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/)
[![TensorFlow 2.x](https://img.shields.io/badge/TensorFlow-2.x-orange.svg)](https://tensorflow.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

Official implementation and reproduction repository for the research paper:  
**"Probabilistic Short-Term Load Forecasting with Dilated Temporal Convolutional Networks and Conformal Calibration: Evidence from the Andhra Pradesh State Grid"**  
Submitted to *International Journal of Intelligent Engineering and Systems* (IJIES).

---

## 1. Overview

This repository provides the complete, self-contained implementation of the **DTAQ** architecture and its comparative baselines (**LSTM-Q** and **CNN-BiGRU-Q**) for 15-minute resolution Short-Term Load Forecasting (STLF), evaluated on the Andhra Pradesh State Load Despatch Centre (APSLDC) electrical grid.

### Key Innovations & Architecture
* **Dilated Temporal Convolutional Network (TCN):** 5-block causal residual TCN with exponential dilations $d \in \{1, 2, 4, 8, 16\}$, kernel size $k=3$, achieving a theoretical receptive field of 125 steps (capped at 48 historical steps = 12 hours).
* **Bahdanau Temporal Attention:** Context-aware temporal pooling over TCN hidden states to focus on critical load transitions.
* **Non-crossing Quantile Head (`NonCrossingQuantileHead`):** Strict structural guarantee preventing quantile crossing across all 7 nominal quantiles $\tau \in \{0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95\}$ via cumulative softplus increments.
* **Post-hoc Conformalized Quantile Regression (CQR):** Finite-sample coverage calibration on a separate chronological calibration block (not used for training, scaling or early stopping).
---

## 2. Experimental Conditions (C1, C2, C3)

The experimental evaluation is structured into three distinct configurations:

| Condition | Look-back Steps | Look-back Window | Features | Description |
| :---: | :---: | :---: | :---: | :---|
| **C1** | 1 step | 15 minutes | 26 features | Short-context benchmark (single immediate past step) |
| **C2** | 48 steps | 12 hours | 26 features | Full multi-horizon temporal context with all meteorological features |
| **C3** | 48 steps | 12 hours | 10 features | Compact feature subset selected via permutation feature importance |

### C3 Feature Subsets
As reported in Table 3 of the manuscript, permutation importance of the strict-protocol DTAQ (C2) model on training windows (2,000 windows, 10 repeats) yields the following top-10 ranking ($\Delta\text{RMSE}$ in MW); the list is written to `results/c3_features.json` and used for all C3 models:
  1. `Actual_MW` ($1722.99$)
  2. `hour` ($25.57$)
  3. `solarenergy` ($7.02$)
  4. `solarradiation` ($5.42$)
  5. `uvindex` ($4.73$)
  6. `precipprob` ($4.07$)
  7. `humidity` ($4.05$)
  8. `TEMP` ($3.40$)
  9. `dew` ($2.86$)
  10. `precip_binary` ($2.65$)

---

## 3. Repository Structure

```
Probabilistic-STLF-APGrid/
├── README.md                           # Master documentation & reproduction manual
├── requirements.txt                    # Python package dependencies
├── .gitignore                          # Exclusion rules for raw datasets and cache
├── run_all.py                          # Master reproduction orchestrator (Steps 1–9)
├── config/
│   └── config.json                     # Complete experimental configuration & gold fixtures
├── checkpoints/                        # 9 pre-trained .keras model checkpoints
│   ├── C1_LSTM_Q.keras                 # C1 LSTM-Q (25,607 params)
│   ├── C1_CNN_BiGRU_Q.keras            # C1 CNN-BiGRU-Q (72,199 params)
│   ├── C1_DTAQ.keras                   # C1 DTAQ (127,207 params)
│   ├── C2_LSTM_Q.keras                 # C2 LSTM-Q (25,607 params)
│   ├── C2_CNN_BiGRU_Q.keras            # C2 CNN-BiGRU-Q (72,199 params)
│   ├── C2_DTAQ.keras                   # C2 DTAQ (127,207 params)
│   ├── C3_LSTM_Q.keras                 # C3 LSTM-Q (21,511 params)
│   ├── C3_CNN_BiGRU_Q.keras            # C3 CNN-BiGRU-Q (69,127 params)
│   └── C3_DTAQ.keras                   # C3 DTAQ (123,111 params)
├── src/
│   ├── common.py                       # Data loader, chronological splitters, evaluation metrics
│   ├── common_tf.py                    # Custom Keras layers (NCQ Head, Bahdanau Attention, Pinball loss)
│   ├── models.py                       # Standalone model builders (LSTM-Q, CNN-BiGRU-Q, DTAQ)
│   ├── train_primary.py                # Trains all 9 models (primary protocol), writes C3 feature list
│   ├── s01_primary_inference.py        # Step 1: Inference from checkpoints, primary results table
│   ├── s02_data_audit.py               # Step 2: Timestamp audit, partitions, receptive field audit
│   ├── s03_cqr_diagnostics.py          # Step 3: Probabilistic metrics before/after CQR (Table 5), coverage by season
│   ├── s04_hac_dm_baselines.py         # Step 4: Diebold-Mariano HAC tests, baselines, ramps & peaks
│   ├── s05_frozen_sensitivity.py       # Step 5: Repeated actual load (flat run) sensitivity
│   ├── s06_permutation_importance.py   # Step 6: Permutation feature ranking & stability
│   ├── s07_attention_perturbation.py   # Step 7: At-inference attention perturbation diagnostics
│   ├── s09_component_ablation.py       # Step 8: Component ablation (Table 4)
│   ├── s10_manuscript_outputs.py       # Step 9: Manuscript Tables 1-7 and Figures 1, 6, 7
│   └── export_predictions.py           # Timestamp-level predictions
└── results/                            # Final results (see results/README.md)
---

## 4. Installation & Environment Setup

### Prerequisites
* Python 3.10 or 3.11
* TensorFlow 2.10 through 2.15
* CUDA-compatible GPU (recommended for training; CPU is supported for inference)

### Setup Instructions

```bash
# 1. Clone repository
git clone https://github.com/241rcs0005santhosh/Probabilistic-STLF-APGrid.git
cd Probabilistic-STLF-APGrid

# 2. Create virtual environment
python -m venv venv
source venv/bin/activate        # Linux / macOS
# or: .\venv\Scripts\activate   # Windows

# 3. Install dependencies
pip install -r requirements.txt
```

---

## 5. Dataset Preparation

The processed dataset is not redistributed in the repository because of the source terms.

### Obtaining Data
* **Grid Demand Telemetry:** Historical 15-minute grid demand can be requested from the Andhra Pradesh State Load Despatch Centre ([APSLDC Portal](https://sldc.aptransco.co.in/)).
* **Meteorological Data:** Surface weather observations (temperature, solar radiation, humidity, etc.) are sourced from the Visual Crossing Weather API for Hourly weather from the Visual Crossing Weather API for the location "vijayawada" (see "Reconstructing" below).

### File Format Requirements
Save the processed dataset as `APSLDC_15min_Clean.xlsx` in the repository root (or specify its location via `P3_DATA`). The file must contain:
1. Datetime: timestamps at 15-minute intervals; the two absent timestamps (27 Aug 2021, 00:00 and 12:00) are not filled.
2. `Actuals in MW` (or `Actual_MW`): Net system demand in Megawatts.
3. 25 meteorological and temporal feature columns:
   `TEMP`, `feelslike`, `dew`, `humidity`, `precip`, `precipprob`, `windgust`, `windspeed`, `winddir`, `sealevelpressure`, `cloudcover`, `visibility`, `solarradiation`, `solarenergy`, `uvindex`, `severerisk`, `conditions`, `icon`, `preciptype`, `DAY NAME`, `holiday_status`, `hour`, `dow`, `is_weekend`, `APSLDC_Forecast_MW` .

### Chronological Splitting Protocol (primary)
StandardScaler fitted on training rows only. Windows are identical for C1, C2 and C3 (targets start at row 48).
* training 93,480 windows (1 Apr 2021 12:00 to 1 Dec 2023 06:15)
* development 11,685 (1 Dec 2023 06:30 to 31 Mar 2024 23:30), early stopping only
* calibration 11,685 (31 Mar 2024 23:45 to 31 Jul 2024 16:45), CQR q-hat only
* test 29,212 (31 Jul 2024 17:00 to 31 May 2025 23:45)

Encodings: `precip_binary` = 1 if hourly precip > 0; `is_holiday` = 1 if `holiday_status` is `PUBLIC HOLIDAY`. C3 uses the top-10 features of the C2 DTAQ permutation ranking, written to `results/c3_features.json`.

### Released and not released

| Released | Not released (reason) |
|---|---|
| Source code and configuration (`src/`, `config/`) | `APSLDC_15min_Clean.xlsx` (APSLDC source terms; Visual Crossing licence prohibits redistribution of raw weather data) |
| Seed (42) and hyperparameters | Raw APSLDC demand and Visual Crossing weather values |
| Nine trained checkpoints (`checkpoints/`) | |
| Chronological partition manifest (`results/T01_partition_manifest.csv`) | |
| Timestamp-level quantile predictions and CQR bounds, calibration and test partitions, all 9 models (`results/predictions/`) | |
| Primary results (`results/primary_results.csv`), C3 feature list (`results/c3_features.json`) | |

**Predictions format.** Columns: `timestamp`, `q0`–`q6` (raw quantile forecasts, MW), `cqr_lower` / `cqr_upper` (conformally calibrated 90% bounds). Observed demand is not included; join APSLDC demand on `timestamp` to re-score.

### Reconstructing `APSLDC_15min_Clean.xlsx`

1. **Demand.** Obtain 15-minute `Actuals in MW` and the APSLDC forecast for 1 Apr 2021 – 31 May 2025 from APSLDC (146,110 rows; 27 Aug 2021 00:00 and 12:00 are absent and not filled).
2. **Weather.** Download hourly Visual Crossing data for location `vijayawada`, unit group `us`, timezone IST (local time), same period.
3. **Alignment.** Repeat each hourly weather value across the four 15-minute demand steps of that hour (key: `yyyy-mm-dd hh`, IST).
4. **Calendar.** Add `hour`, `dow`, `is_weekend`, `DAY NAME` and `holiday_status` (`PUBLIC HOLIDAY` / `NO HOLIDAY`).
5. **Check.** `src/common.py::load_data` derives the remaining features and asserts 26. The rebuilt file must reproduce the row counts and timestamps in `results/T01_partition_manifest.csv`.
---
## 6. Execution Sequence & Reproduction Steps

All experiments can be executed either via the master runner or through step-by-step modular scripts.

### Option A: Master Execution (All Steps)

```bash
# Train all 9 models, then compute all tables and figures
python run_all.py --train

# Tables/figures only (checkpoints already present)
python run_all.py

# Quick smoke test mode (reduced bootstrap repeats and quick checks)
python run_all.py --quick
```

### Option B: Step-by-Step Execution

#### Step 1: Inference from Checkpoints and Parameter Check
Loads all 9 checkpoints, performs quantile inference on calibration and test sets, computes $q_{\text{hat}}$ and writes the primary results table:
```bash
python src/s01_primary_inference.py
```

#### Step 2: Data Audit, Partition Manifest and Feature Manifest
Timestamp continuity, flat runs, partition boundaries (Table 1) and the 26-feature manifest:
```bash
python src/s02_data_audit.py
```

#### Step 3: Probabilistic Metrics (Table 5) and Coverage by Season/Peak
```bash
python src/s03_cqr_diagnostics.py
```

#### Step 4: HAC Diebold-Mariano Tests, Naive Baselines (Table 2 rows), Ramps and Peaks (Table 6)
```bash
python src/s04_hac_dm_baselines.py
```

#### Step 5: Repeated-Value (Flat Run) Sensitivity (Table 7)
```bash
python src/s05_frozen_sensitivity.py
```

#### Step 6: Permutation Feature Importance (Table 3)
```bash
python src/s06_permutation_importance.py
```

#### Step 7: Attention Perturbation and Seasonal Attention Profile (Figure 7)
```bash
python src/s07_attention_perturbation.py
```

#### Step 8: Component Ablation (Table 4)
```bash
python src/s09_component_ablation.py
```

#### Step 9: Manuscript Tables 1-7 and Figures 1, 6, 7
Collects everything the manuscript reports into `manuscript_outputs/` (Figures 2-5 are diagrams):
```bash
python src/s10_manuscript_outputs.py
```

#### Step 10: Export Timestamp-Level Predictions
```bash
python src/export_predictions.py
```
---
## 7. Training Models from Scratch

```bash
python src/train_primary.py --all            # phases A (C1,C2) -> B (C3 feature ranking) -> C (C3)
python src/train_primary.py --phase A --resume
```
Hyperparameters: batch 256; cosine decay restarts (1e-3 to 1e-5); 7-quantile pinball loss; patience 15 for all three architectures; seed 42. Parameter counts: LSTM-Q 25,607 (C3 21,511); CNN-BiGRU-Q 72,199 (C3 69,127); DTAQ 127,207 (C3 123,111).

---

## 8. Results

`results/` holds the outputs reported in the manuscript (see `results/README.md`). `results/results/primary_results.csv` and `results/results/m00_primary_results.csv` hold the primary-protocol metrics (RMSE, MAE, MAPE, R2, PICP raw/CQR, q-hat, parameters) for all nine models. All results are single-seed (seed 42).

---

## 9. Citation

If you use this code or model in your research, please cite:

```bibtex
@article{santhosh2026dtaq,
  title={Probabilistic Short-Term Load Forecasting with Dilated Temporal Convolutional Networks and Conformal Calibration: Evidence from the Andhra Pradesh State Grid},
  author={K N S K Santhosh and R Tamilkodi and A Ramesh},
  journal={International Journal of Intelligent Engineering and Systems},
  year={2026}
}
```

---

## 10. License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.
