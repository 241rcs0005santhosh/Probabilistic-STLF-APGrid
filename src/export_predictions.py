"""
export_predictions.py
=====================
Export timestamp-level quantile predictions and CQR bounds (MW) for every model/condition from the
cache written by train_primary.py (or s01_primary_inference.py).

Output: <P3_WORK>/results/predictions/<condition>_<model>_<partition>.csv
        partition = cal (calibration block) or test.
Columns: timestamp, q0..q6 (raw quantile forecasts, MW), cqr_lower, cqr_upper (90% bounds after CQR).
Observed demand is NOT included (APSLDC source terms); obtain it from APSLDC and join on `timestamp`.

Usage:  python src/export_predictions.py
"""
import os
import sys
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *


def main():
    out_dir = os.path.join(D_RES, "predictions")
    os.makedirs(out_dir, exist_ok=True)
    n = 0
    for cond in CONDS:
        for arch in ARCHS:
            f = os.path.join(D_CACHE, f"{tagof(cond, arch)}.npz")
            if not os.path.exists(f):
                raise FileNotFoundError(f"{f} not found. Run train_primary.py or s01_primary_inference.py first.")
            z = np.load(f, allow_pickle=False)
            qhat = float(z["q_hat"][0])
            for part in ("cal", "test"):
                yq = z[f"yq_{part}"]
                adj = shift_outer(yq, qhat)
                df = pd.DataFrame(yq, columns=[f"q{i}" for i in range(yq.shape[1])])
                df.insert(0, "timestamp", pd.to_datetime(z[f"ts_{part}"]))
                df["cqr_lower"] = adj[:, LO]
                df["cqr_upper"] = adj[:, HI]
                path = os.path.join(out_dir, f"{cond}_{arch}_{part}.csv")
                df.round(2).to_csv(path, index=False)
                n += 1
                print(f"{path}  ({len(df):,} rows, q_hat={qhat:+.2f} MW)")
    print(f"{n} files written")


if __name__ == "__main__":
    main()
