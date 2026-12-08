"""
s10_manuscript_outputs.py
=========================
Assembles exactly the tables and figures of the manuscript (nothing else) into
<P3_WORK>/manuscript_outputs/ :

  Table_1 ... Table_7  (CSV + DOCX)      Fig_1, Fig_6, Fig_7 (PNG, 600 dpi)
Figures 2-5 are drawn diagrams and are not produced by code.
Fig_6 needs the observed demand only to draw the plot; it is not exported anywhere else.
"""
import os
import sys
import json
import shutil
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common
from common import *

OUT = os.path.join(WORK_DIR, "manuscript_outputs")
os.makedirs(OUT, exist_ok=True)
common.D_TAB = OUT
NICE = {"LSTM_Q": "LSTM-Q", "CNN_BiGRU_Q": "CNN-BiGRU-Q", "DTAQ": "DTAQ"}
T = lambda n: pd.read_csv(os.path.join(D_TAB, n))   # D_TAB: original tables folder (imported before the patch)
fmt_ci = lambda m, lo, hi, d=3: f"{m:.{d}f} [{lo:.{d}f}, {hi:.{d}f}]"


def table1(df, feats):
    au = json.load(open(os.path.join(D_RES, "data_audit.json")))
    c3 = get_c3_features()
    mf = pd.read_csv(os.path.join(D_TAB, "T01_partition_manifest.csv"))
    n = {p: int(mf[(mf.look_back == 48) & (mf.partition == p)].n_windows.iloc[0])
         for p in ("train", "dev", "calibration", "test")}
    v = df["Actual_MW"]
    R = [("A. Dataset", "Grid operator", "-", "Andhra Pradesh State Load Dispatch Centre (APSLDC)"),
         ("A. Dataset", "Weather provider", "-", "Visual Crossing (location vijayawada, US units, IST)"),
         ("A. Dataset", "Study period", "-", "1 April 2021 - 31 May 2025"),
         ("A. Dataset", "Temporal resolution", "-", "15-minute sampling"),
         ("A. Dataset", "Total raw samples", "-", f"{au['rows']:,} timesteps ({au['missing_timestamps']} missing stamps not filled)"),
         ("A. Load statistics", "Mean demand", "Continuous", f"{v.mean():,.0f} MW"),
         ("A. Load statistics", "Min / peak demand", "Continuous", f"Min: {v.min():,.0f} MW | Peak: {v.max():,.0f} MW"),
         ("A. Setup", "Look-back window (L)", "-", "1 step (C1); 48 steps = 12 h (C2, C3)"),
         ("A. Setup", "Forecast horizon (H)", "-", "1 step ahead (15 min)"),
         ("A. Partitioning", "Windows (train / dev / cal / test)", "-",
          f"{n['train']:,} / {n['dev']:,} / {n['calibration']:,} / {n['test']:,} (identical targets for C1, C2, C3)"),
         ("A. Partitioning", "Test period", "-", "31 July 2024 - 31 May 2025 (out-of-sample)"),
         ("A. Partitioning", "Scaling", "Standard", "StandardScaler fitted on training rows only"),
         ("B. Features (26)", "Actual_MW", "Continuous", "Historical system load (MW)"),
         ("B. Features (26)", "hour, dow", "Discrete", "Hour of day (0-23); day of week (0 = Mon)"),
         ("B. Features (26)", "is_weekend, is_holiday", "Binary", "1 = weekend; 1 = public holiday"),
         ("B. Features (26)", "dow_sin, dow_cos", "Continuous", "Cyclic encoding of the 7-day period"),
         ("B. Features (26)", "TEMP, feelslike, dew", "Continuous", "Temperature metrics (deg F)"),
         ("B. Features (26)", "humidity, cloudcover", "Continuous", "Relative humidity, cloud cover (%)"),
         ("B. Features (26)", "precip, precipprob", "Continuous", "Precipitation (in) and probability (%)"),
         ("B. Features (26)", "windspeed, windgust, winddir", "Continuous", "Wind speed/gust (mph), direction (deg)"),
         ("B. Features (26)", "sealevelpressure, visibility", "Continuous", "Pressure (mb), visibility (miles)"),
         ("B. Features (26)", "solarradiation, solarenergy, uvindex", "Continuous", "W/m2, MJ/m2, UV index"),
         ("B. Features (26)", "severerisk", "Numerical", "Severe-weather risk indicator"),
         ("B. Features (26)", "conditions_enc, icon_enc", "Ordinal", "Encoded weather state (0-5) and icon class (0-4)"),
         ("B. Features (26)", "precip_binary", "Binary", "1 if hourly precipitation > 0"),
         ("C. Conditions", "C1", "26 features", "Look-back 1 step (no temporal context)"),
         ("C. Conditions", "C2", "26 features", "Look-back 48 steps (12 h)"),
         ("C. Conditions", "C3", f"{len(c3)} features", "Look-back 48 steps; top-10 permutation importance: " + ", ".join(c3))]
    d = pd.DataFrame(R, columns=["Category", "Parameter / Feature", "Type", "Description / Details"])
    write_table("Table_1", d, "Table 1. Dataset, features and ablation configurations.")


def main():
    df, feats, ap = load_frame()
    table1(df, feats)

    # Table 2 -- point accuracy
    t3 = T("T03_primary_results.csv")
    nf = {"C1": 26, "C2": 26, "C3": 10}
    rows = []
    for _, r in t3.iterrows():
        c, a = r.tag.replace("strict_", "").split("_", 1)
        a = a.replace("_s42", "")
        rows.append((c, NICE[a], nf[c], int(r.params), r.RMSE, r.MAE, r.MAPE, r.R2))
    t9 = T("T09_baselines.csv")
    for k, lab in (("persistence", "Persistence"), ("seasonal-naive 24 h", "Seasonal-naive 24 h"),
                   ("seasonal-naive 7 d", "Seasonal-naive 7 d")):
        r = t9[t9.forecaster == k].iloc[0]
        rows.append(("", lab, 26, "-", r.RMSE, r.MAE, r.MAPE, r.R2))
    write_table("Table_2", pd.DataFrame(rows, columns=["Cond.", "Model", "NF", "Params", "RMSE (MW)",
                "MAE (MW)", "MAPE (%)", "R2"]), "Table 2. Point accuracy by condition and model.")

    # Table 3 -- permutation importance
    p = T("T14_permutation_importance.csv").sort_values("rank_train")
    write_table("Table_3", pd.DataFrame(dict(
        Rank=p.rank_train, Feature=p.feature, Group=p.group,
        dRMSE_train_MW=p.dRMSE_train_mean.round(3), SD_train=p.dRMSE_train_sd.round(3),
        dRMSE_test_MW=p.dRMSE_test_mean.round(3), Rank_test=p.rank_test,
        In_C3=np.where(p.in_C3, "Yes", ""))),
        "Table 3. Permutation importance of the 26 features for DTAQ (C2).")

    # Table 4 -- component ablation (C2)
    a4 = T("T11_component_study.csv")
    a4 = a4[a4.Model != "DTAQ-noCQR"]
    na = lambda v: "-" if pd.isna(v) or str(v) == "N/A" else v
    write_table("Table_4", pd.DataFrame(dict(
        Model=a4.Model, Params=a4.Params, RMSE_MW=a4.RMSE_MW, MAPE_pct=a4.MAPE_pct, R2=a4.R2,
        PICP_raw=a4.PICP_raw.map(na), PICP_CQR=a4.PICP_CQR.map(na), Pinball=a4.Pinball.map(na))),
        "Table 4. Component ablation under C2.")

    # Table 5 -- probabilistic metrics
    q = T("T05_probabilistic_metrics.csv")
    write_table("Table_5", pd.DataFrame(dict(
        Cond=q.condition, Model=q.model.map(NICE), q_hat_MW=q.q_hat_MW.round(2),
        PICP_raw=q.PICP_raw.round(4),
        PICP_CQR=[fmt_ci(m, lo, hi, 4) for m, lo, hi in zip(q.PICP_CQR, q.CI95_lo, q.CI95_hi)],
        PINAW_CQR=q.PINAW_CQR.round(4), Pinball_raw=q.Pinball_raw.round(2),
        Pinball_CQR=q.Pinball_CQR.round(2))),
        "Table 5. Probabilistic metrics before and after CQR calibration.")

    # Table 6 -- ramps / deciles / peaks
    r = T("T10_ramps_peaks.csv")
    r = r[r.condition.isin(["C2", "C3"])]
    nm = {"all targets": "All targets", "top 1% one-step ramps": "Top 1% one-step ramps",
          "top 5% one-step ramps": "Top 5% one-step ramps", "top 5% one-hour ramps": "Top 5% one-hour ramps",
          "top load decile": "Top load decile", "peak hours 18-21 h": "Peak hours: 18-21 h"}
    write_table("Table_6", pd.DataFrame(dict(
        Cond=r.condition, Model=r.model.map(NICE), Subset=r.subset.map(nm), n=r.n,
        RMSE_MW=r.RMSE.round(1), MAE_MW=r.MAE.round(1),
        PICP_CI=[fmt_ci(m, lo, hi) for m, lo, hi in zip(r.PICP, r.PICP_CI95_lo, r.PICP_CI95_hi)],
        Winkler=r.Winkler90.round(1))),
        "Table 6. Accuracy and coverage on ramp, load-decile and peak subsets of the test period.")

    # Table 7 -- Diebold-Mariano with HAC
    d = T("T_frozen_DM.csv")
    sub = {"all targets": "All targets", "unflagged (min_run=4)": "Excl. run >= 4",
           "unflagged (min_run=8)": "Excl. run >= 8", "unflagged (min_run=16)": "Excl. run >= 16"}
    write_table("Table_7", pd.DataFrame(dict(
        Condition=d.condition, Comparison=d.comparison.str.replace("_", "-"), Subset=d.subset.map(sub), n=d.n,
        Lag=d.lag, DM_HAC=d.DM_HAC.round(2), p=np.where(d.p < 1e-4, "<0.0001", d.p.round(4).astype(str)),
        Mean_loss_diff_MW2=d.mean_loss_diff.round(0),
        CI95=[f"[{lo:,.0f}, {hi:,.0f}]" for lo, hi in zip(d.CI_lo, d.CI_hi)])),
        "Table 7. Diebold-Mariano tests (HAC) on all targets and excluding runs of 4, 8 or 16 identical values.")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # Fig 1 -- demand series
    fig, ax = plt.subplots(figsize=(7, 2.6))
    ax.plot(df.index, df["Actual_MW"], lw=0.25, color="tab:blue")
    ax.set_xlabel("Date"); ax.set_ylabel("Demand (MW)")
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "Fig_1.png"), dpi=600); plt.close(fig)

    # Fig 6 -- DTAQ (C3) actual vs predicted with calibrated 90% interval
    z = load_preds(tagof("C3", "DTAQ"))
    st = shift_outer(z["yq_test"], float(z["q_hat"][0]))
    ts = pd.DatetimeIndex(z["ts_test"]); y = z["y_test"]; med = z["yq_test"][:, MED]
    w0 = pd.Timestamp("2024-12-02"); w1 = w0 + pd.Timedelta(days=7)
    k = (ts >= w0) & (ts < w1)
    fig, axs = plt.subplots(2, 1, figsize=(7, 5))
    for ax, sel, ttl in ((axs[0], np.ones(len(ts), bool), "Full test period"),
                         (axs[1], k, "One-week window from 2 Dec 2024")):
        ax.fill_between(ts[sel], st[sel, LO], st[sel, HI], color="tab:orange", alpha=0.35, label="90% interval (CQR)")
        ax.plot(ts[sel], y[sel], color="k", lw=0.5, label="Actual")
        ax.plot(ts[sel], med[sel], color="tab:red", lw=0.5, label="DTAQ (C3) median")
        ax.set_ylabel("Demand (MW)"); ax.set_title(ttl, fontsize=9)
    axs[0].legend(frameon=False, ncol=3, fontsize=7)
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "Fig_6.png"), dpi=600); plt.close(fig)

    # Fig 7 -- seasonal attention (made in s07)
    shutil.copy(os.path.join(D_FIG, "F13_attention_profile_inset.png"), os.path.join(OUT, "Fig_7.png"))
    print("Manuscript tables and figures written to", OUT)


if __name__ == "__main__":
    main()
