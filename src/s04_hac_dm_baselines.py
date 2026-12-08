"""
s04_hac_dm_baselines.py
=======================
Step 4 -- HAC Diebold-Mariano tests, naive baselines, ramps & peaks.

Purpose:
  - HAC-corrected Diebold-Mariano tests (Newey-West Bartlett bandwidth)
  - Holm family-wise error correction over 10 pre-declared comparisons
  - Naive baselines: persistence, seasonal-naive 24h/7d
  - Performance on extreme ramp and peak subsets

Output:
  tables/T08_hac_dm.csv|docx
  tables/T09_baselines.csv|docx   (naive rows of manuscript Table 2)
  tables/T10_ramps_peaks.csv|docx (manuscript Table 6)

"""

import os
import sys
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *

# PROTOCOL, SUF and tagof come from common.py (primary protocol = strict)
B        = 200 if QUICK else 2000


def main():
    # Load cached predictions
    try:
        D = {(c, a): load_preds(tagof(c, a)) for c in ("C2", "C3") for a in ARCHS}
    except FileNotFoundError as e:
        raise FileNotFoundError(f"Cache file not found: {e}\nRun train_primary.py (or s01_primary_inference.py) first.")

    z0  = D[("C2", "DTAQ")]
    y   = z0["y_test"]
    ts  = pd.DatetimeIndex(z0["ts_test"])
    for k, z in D.items():
        assert np.allclose(z["y_test"], y), "C2/C3 test targets differ"

    # Naive baselines (timestamp-based look-ups)
    ts_all  = np.concatenate([z0["ts_cal"], z0["ts_test"]])
    y_all   = np.concatenate([z0["y_cal"], y])
    persist = lagged_lookup(ts_all, y_all, ts, pd.Timedelta("15min"))
    naive1d = lagged_lookup(ts_all, y_all, ts, pd.Timedelta("1D"))
    naive7d = lagged_lookup(ts_all, y_all, ts, pd.Timedelta("7D"))

    common_mask = ~(np.isnan(persist) | np.isnan(naive1d) | np.isnan(naive7d))
    n_c         = int(common_mask.sum())
    print(f"targets: {len(y):,};  with all naive look-ups available: {n_c:,}")

    preds = {f"{c}_{a}": D[(c, a)]["yq_test"][:, MED] for (c, a) in D}
    preds.update({"persistence": persist, "seasonal-naive 24 h": naive1d, "seasonal-naive 7 d": naive7d})

    # ---------------------------------------------------------------- T09 baselines
    rows = []
    for k, p in preds.items():
        m = common_mask
        rows.append(dict(forecaster=k, n=n_c, **point_metrics(y[m], p[m])))

    write_table(f"T09_baselines{SUF}", pd.DataFrame(rows),
                "Point accuracy of naive baselines and models on the identical test targets.")

    # ---------------------------------------------------------------- T08 HAC DM + Holm
    fam = []
    for c in ("C2", "C3"):
        for other in ["LSTM_Q", "CNN_BiGRU_Q", "persistence", "seasonal-naive 24 h", "seasonal-naive 7 d"]:
            p2 = preds[f"{c}_{other}"] if other in ARCHS else preds[other]
            fam.append((c, other, preds[f"{c}_DTAQ"][m], p2[m]))

    out, series = [], {}
    for c, other, p1, p2 in fam:
        yy   = y[m]
        r    = dm_hac(yy, p1, p2)
        lags = {L: dm_hac(yy, p1, p2, lag=L)["DM"] for L in (48, 96, 192)}
        ae   = dm_hac(yy, p1, p2, loss="ae")
        rm1, rm2 = np.sqrt(np.mean((yy - p1) ** 2)), np.sqrt(np.mean((yy - p2) ** 2))
        ci = block_boot_ci(
            lambda a_, b_, c_: 100 * (1 - np.sqrt(np.mean((a_ - b_) ** 2)) / np.sqrt(np.mean((a_ - c_) ** 2))),
            [yy, p1, p2], block=96, B=B
        )
        out.append(dict(
            condition=c, comparison=f"DTAQ vs {other}", n=r["n"],
            RMSE_DTAQ=rm1, RMSE_other=rm2,
            improvement_pct=100 * (1 - rm1 / rm2),
            improvement_CI95_lo=ci[0], improvement_CI95_hi=ci[1],
            HAC_lag_auto=r["lag"], DM_HAC=r["DM"], p_HAC=r["p"],
            mean_loss_diff_MW2=r["mean_diff"], diff_CI95_lo=r["CI_lo"], diff_CI95_hi=r["CI_hi"],
            DM_lag48=lags[48], DM_lag96=lags[96], DM_lag192=lags[192],
            DM_abs_error=ae["DM"], DM_iid=dm_iid(yy, p1, p2)[0]
        ))
        if other in ARCHS:
            series[f"{c}_vs_{other}"] = (yy - p1) ** 2 - (yy - p2) ** 2

    T08 = pd.DataFrame(out)
    T08["p_Holm"] = holm(T08["p_HAC"].values)
    T08["significant_all_lags_0p05"] = [
        all(abs(T08.loc[i, k]) > 1.96 for k in ("DM_HAC", "DM_lag48", "DM_lag96", "DM_lag192"))
        for i in range(len(T08))
    ]
    write_table(f"T08_hac_dm{SUF}", T08,
                "Diebold-Mariano tests with Newey-West HAC variance.",
                "d = squared-error(DTAQ) - squared-error(other); negative = DTAQ better. "
                "Holm correction over the 10 pre-declared comparisons.")
    # ---------------------------------------------------------------- ramps and peaks
    r1   = np.abs(y - persist)
    h1   = lagged_lookup(ts_all, y_all, ts, pd.Timedelta("1h"))
    r4   = np.abs(y - h1)
    subsets = {
        "all targets":          np.ones(len(y), bool),
        "top 1% one-step ramps": r1 >= np.nanpercentile(r1, 99),
        "top 5% one-step ramps": r1 >= np.nanpercentile(r1, 95),
        "top 5% one-hour ramps": r4 >= np.nanpercentile(r4, 95),
        "top load decile":       y  >= np.percentile(y, 90),
        "peak hours 18-21 h":   is_peak(ts),
    }
    rr = []
    for (c, a), z in D.items():
        st = shift_outer(z["yq_test"], cqr_qhat(cqr_scores(z["y_cal"], z["yq_cal"])))
        for sname, msk in subsets.items():
            msk2 = msk & ~np.isnan(r1) if "ramp" in sname else msk
            yy   = y[msk2]
            cv   = covered(yy, st[msk2, LO], st[msk2, HI]).astype(float)
            ci   = block_boot_ci(lambda x: x.mean(), [cv], block=24, B=min(B, 1000)) \
                   if len(cv) >= 100 else (float("nan"), float("nan"))
            rr.append(dict(
                condition=c, model=a, subset=sname, n=int(msk2.sum()),
                **{k: v for k, v in point_metrics(yy, z["yq_test"][msk2, MED]).items() if k in ("RMSE", "MAE")},
                PICP=cv.mean(), PICP_CI95_lo=ci[0], PICP_CI95_hi=ci[1],
                Winkler90=winkler(yy, st[msk2, LO], st[msk2, HI])
            ))

    write_table(f"T10_ramps_peaks{SUF}", pd.DataFrame(rr),
                "Accuracy and coverage on extreme-ramp and peak subsets (static CQR).",
                "CI for PICP: block bootstrap (block=24) on the subset order; "
                "NaN where the subset has fewer than 100 windows.")

    print("s04 done.")


if __name__ == "__main__":
    main()
