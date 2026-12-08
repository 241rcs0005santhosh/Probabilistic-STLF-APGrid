"""
s03_cqr_diagnostics.py
======================
Step 3 -- Probabilistic metrics before/after static CQR (manuscript Table 5) and
coverage / RMSE by season and peak hours (manuscript Sections 5.6-5.7).

Output:
  tables/T05_probabilistic_metrics.csv|docx   q_hat, PICP raw/CQR (block-bootstrap 95% CI), PINAW, pinball raw/CQR
  tables/T06_conditional_coverage.csv|docx    PICP and RMSE by season and by peak / off-peak (static CQR)
"""
import os
import sys
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *

B = 200 if QUICK else 2000


def main():
    D = {(c, a): load_preds(tagof(c, a)) for c in CONDS for a in ARCHS}
    t5, t6 = [], []
    for (c, a), z in D.items():
        name = f"{c}_{a}"
        yc, yqc, y, yq, ts = z["y_cal"], z["yq_cal"], z["y_test"], z["yq_test"], z["ts_test"]
        qh = cqr_qhat(cqr_scores(yc, yqc))
        assert abs(qh - float(z["q_hat"][0])) < 1e-6, "q_hat mismatch with cache"
        st = shift_outer(yq, qh)
        cv = covered(y, st[:, LO], st[:, HI])
        ci = block_boot_ci(lambda x: x.mean(), [cv.astype(float)], block=96, B=B)
        t5.append(dict(
            condition=c, model=a, q_hat_MW=qh,
            PICP_raw=picp(y, yq[:, LO], yq[:, HI]),
            PICP_CQR=cv.mean(), CI95_lo=ci[0], CI95_hi=ci[1],
            PINAW_CQR=float(np.mean(st[:, HI] - st[:, LO]) / (y.max() - y.min())),
            Pinball_raw=pinball_avg(y, yq), Pinball_CQR=pinball_avg(y, st)))
        groups = {"season": season_of(ts), "peak": np.where(is_peak(ts), "Peak (18-21 h)", "Off-peak")}
        for gt, labs in groups.items():
            for g in np.unique(labs):
                k = labs == g
                t6.append(dict(condition=c, model=a, group_type=gt, group=g, n=int(k.sum()),
                               mean_demand_MW=float(y[k].mean()),
                               RMSE=point_metrics(y[k], yq[k, MED])["RMSE"],
                               PICP=float(cv[k].mean())))
        print(f"  {name:16s} q_hat={qh:+7.2f}  PICP raw/CQR={t5[-1]['PICP_raw']:.4f}/{cv.mean():.4f}")
    write_table("T05_probabilistic_metrics", pd.DataFrame(t5),
                "Probabilistic metrics before and after static CQR (test block).",
                "q_hat > 0 widens and q_hat < 0 narrows the interval. CI: moving-block bootstrap (block=96).")
    write_table("T06_conditional_coverage", pd.DataFrame(t6),
                "RMSE and PICP by season and peak hours (static CQR).")
    print("s03 done.")


if __name__ == "__main__":
    main()
