"""
s02_data_audit.py
=================
Step 2 -- Data and information-set audit.

Purpose:
  - Audits the APSLDC dataset for timestamp continuity, flat runs,
    and feature timing patterns
  - Documents the exact chronological partition boundaries
  - Computes feature manifest and scaler-scope comparison
  - Reads receptive field directly from the DTAQ checkpoint configs

Output (tables/):
  T01_partition_manifest.csv|docx
  T02_feature_manifest.csv|docx
  T_scaler_scope.csv|docx
  T_weather_timing.csv|docx
  T_receptive_field.csv|docx
  results/data_audit.json
  results/flat_runs.csv
  results/weather_alignment_head.csv

"""

import os
import sys
import json

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *


def main():
    if not os.path.exists(DATA_FILE):
        raise FileNotFoundError(
            f"Dataset not found: {DATA_FILE}\n"
            "Set P3_DATA environment variable. See README.md."
        )

    df, feats, ap = load_frame()
    idx = df.index
    v   = df["Actual_MW"].values
    audit = {}

    # ---------------------------------------------------------------- timestamps
    grid = pd.date_range(idx.min(), idx.max(), freq="15min")
    steps = pd.Series(idx).diff().dropna()
    audit["rows"]                        = int(len(df))
    audit["first"]                       = str(idx.min())
    audit["last"]                        = str(idx.max())
    audit["expected_rows_on_15min_grid"] = int(len(grid))
    audit["missing_timestamps"]          = int(len(grid.difference(idx)))
    audit["duplicate_timestamps"]        = int(idx.duplicated().sum())
    audit["non_15min_steps"]             = int((steps != pd.Timedelta("15min")).sum())
    audit["sorted_unique_index"]         = bool(idx.is_monotonic_increasing)
    miss = grid.difference(idx)
    audit["missing_examples"]            = [str(t) for t in miss[:10]]

    # ---------------------------------------------------------------- flat runs (identical consecutive values)
    same = np.r_[False, np.diff(v) == 0]
    runs = []
    i = 0
    while i < len(v):
        if same[i]:
            j = i
            while j < len(v) and same[j]:
                j += 1
            runs.append((i - 1, j - i + 1))
            i = j
        else:
            i += 1

    flat = pd.DataFrame(
        [(str(idx[s]), L, v[s]) for s, L in runs if L >= 8],
        columns=["start", "length_steps", "value_MW"]
    ).sort_values("length_steps", ascending=False)

    audit["flat_runs_ge8"]           = int(len(flat))
    audit["flat_steps_total"]        = int(flat["length_steps"].sum()) if len(flat) else 0
    audit["longest_flat_run_steps"]  = int(flat["length_steps"].max()) if len(flat) else 0

    med = pd.Series(v).rolling(672, center=True, min_periods=96).median().values
    audit["points_below_50pct_of_local_median"] = int(np.sum(v < 0.5 * med))
    audit["min_MW"] = float(v.min())
    audit["max_MW"] = float(v.max())

    # ---------------------------------------------------------------- partition manifest
    def manifest(lb, n_rows):
        n = n_rows - lb
        a, b = legacy_bounds(n)
        ts   = idx.values[lb:]
        mk   = lambda name, s, e: dict(
            partition=name,
            first_window=int(s), last_window=int(e - 1), n_windows=int(e - s),
            first_target=str(ts[s]), last_target=str(ts[e - 1]),
            pct_of_windows=round(100 * (e - s) / n, 2)
        )
        return [mk("train", 0, a), mk("validation/calibration", a, b), mk("test", b, n)]

    part_rows = []
    dev_s, cal_s, test_s = strict_bounds(df, feats)
    ts48 = idx.values[48:]        # identical target timestamps for every look-back (primary protocol)
    sb = {
        "train":       (0,                              int(np.searchsorted(ts48, dev_s))),
        "dev":         (int(np.searchsorted(ts48, dev_s)), int(np.searchsorted(ts48, cal_s))),
        "calibration": (int(np.searchsorted(ts48, cal_s)), int(np.searchsorted(ts48, test_s))),
        "test":        (int(np.searchsorted(ts48, test_s)), len(ts48)),
    }
    for lb in (1, 48):
        for k, (s, e) in sb.items():
            part_rows.append(dict(
                protocol="strict", look_back=lb, partition=k,
                first_window=s, last_window=e - 1, n_windows=e - s,
                first_target=str(ts48[s]), last_target=str(ts48[e - 1]),
                pct_of_windows=round(100 * (e - s) / len(ts48), 2)
            ))
    if PROTOCOL == "legacy":
        for lb in (1, 48):
            for r in manifest(lb, len(df)):
                part_rows.append(dict(protocol="legacy", look_back=lb, **r))

    man = pd.DataFrame(part_rows)
    write_table(
        "T01_partition_manifest", man,
        "Exact chronological partitions (windows are assigned by target timestamp).",
        "Primary (strict) protocol: scaler fitted on rows before the development block; development "
        "block used for early stopping only, calibration block for CQR only; the target timestamps are "
        "identical for L = 1 and L = 48 (targets start at row 48). Input windows may reach back into the "
        "preceding partition (past values only)."
    )

    # ---------------------------------------------------------------- feature manifest
    grp  = feature_groups(feats)
    rule = {
        "hour":           "hour of day of the 15-min stamp (0-23)",
        "dow":            "day of week (0=Monday) from the calendar",
        "is_weekend":     "1 if Saturday/Sunday",
        "precip_binary":  "1 if the measured precipitation of the hour is > 0, else 0",
        "conditions_enc": "ordinal 0-5: Clear, Partially cloudy, Overcast, Rain+Partially cloudy, Rain+Overcast, Rain",
        "icon_enc":       "ordinal 0-4: clear, partly-cloudy, cloudy, fog/wind, rain",
        "dow_sin":        "sin(2*pi*dow/7)",
        "dow_cos":        "cos(2*pi*dow/7)",
        "is_holiday":     "1 if holiday_status is PUBLIC HOLIDAY, else 0",
    }
    fm = []
    for j, f in enumerate(feats):
        cls = next(k for k, lst in grp.items() if f in lst)
        fm.append(dict(
            index=j, name=f, group=cls,
            derived=f in rule and f in ("precip_binary", "conditions_enc", "icon_enc", "dow_sin", "dow_cos", "is_holiday"),
            rule=rule.get(f, "as provided (numeric column of the cleaned file)"),
            in_C3_top10=f in (get_c3_features() or []),
            std_over_all_rows=float(df[f].std()),
            mean_over_all_rows=float(df[f].mean())
        ))
    write_table(
        "T02_feature_manifest", pd.DataFrame(fm), "The 26 input features.",
        "All features enter standardised; window inputs use rows t-LB ... t-1 only."
    )

    with open(os.path.join(D_RES, "data_audit.json"), "w") as f:
        json.dump(audit, f, indent=2)

    print("\nData audit complete.")
    for k, v in audit.items():
        if isinstance(v, (int, float, bool, str)):
            print(f"  {k}: {v}")


if __name__ == "__main__":
    main()
