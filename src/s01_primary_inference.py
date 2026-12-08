"""
s01_primary_inference.py
========================
Step 1 -- Inference from the nine primary-protocol checkpoints.

Re-creates the prediction caches (cache/strict_<cond>_<arch>_s42.npz) from the checkpoints in
P3_CKPT, verifies the parameter counts and writes the point-accuracy table (manuscript Table 2).
(train_primary.py already writes the same caches; this script lets a reader who only has the
released checkpoints regenerate them.)

Output:
  tables/T03_primary_results.csv|docx
  results/m00_primary_results.csv
"""

import os
import sys
import gc

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common_tf import *

REF_PARAMS = {
    "LSTM_Q":      {"C1": 25607,  "C2": 25607,  "C3": 21511},
    "CNN_BiGRU_Q": {"C1": 72199,  "C2": 72199,  "C3": 69127},
    "DTAQ":        {"C1": 127207, "C2": 127207, "C3": 123111},
}


def main():
    if not os.path.exists(DATA_FILE):
        raise FileNotFoundError(f"Dataset not found: {DATA_FILE}\nSet P3_DATA (see README).")
    df, feats, ap = load_frame()
    rows = []
    for cond in CONDS:
        feat_set = get_c3_features() if cond == "C3" else feats
        if feat_set is None:
            raise RuntimeError("results/c3_features.json missing (run train_primary.py phase B).")
        p = prepare_primary(df, feat_set, LB_OF[cond])
        print(f"\n{cond}: windows={len(p.y):,} train={len(p.idx['train']):,} "
              f"cal={len(p.idx['cal']):,} test={len(p.idx['test']):,}")
        for arch in ARCHS:
            path = ckpt_path(cond, arch)
            if not os.path.exists(path):
                raise FileNotFoundError(f"Checkpoint not found: {path}")
            m = load_ckpt(path)
            y_t, yq_t, qh = export_preds(m, p, tagof(cond, arch),
                                         extra=dict(params=np.array([m.count_params()])))
            r = summarize(f"{cond}_{arch}", y_t, yq_t, qh,
                          dict(params=int(m.count_params()), n_test=len(y_t),
                               params_as_documented=int(m.count_params()) == REF_PARAMS[arch][cond]))
            rows.append(r)
            print(f"  {cond}_{arch:12s} RMSE={r['RMSE']:.2f}  PICP raw/cqr={r['PICP_raw']:.4f}/"
                  f"{r['PICP_cqr']:.4f}  q_hat={qh:+.2f}  params={r['params']:,} "
                  f"({'as documented' if r['params_as_documented'] else 'DIFFERS from documented count'})")
            del m
            keras.backend.clear_session()
            gc.collect()
    res = pd.DataFrame(rows)
    res.to_csv(os.path.join(D_RES, "m00_primary_results.csv"), index=False)
    write_table("T03_primary_results",
                res[["tag", "RMSE", "MAE", "MAPE", "R2", "PICP_raw", "PICP_cqr", "q_hat", "params"]],
                "Point accuracy and coverage of the nine models under the primary protocol.")


if __name__ == "__main__":
    main()
