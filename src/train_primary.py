"""
train_primary.py
================
Trains the nine models (3 conditions x 3 architectures) under the PRIMARY (strict) protocol.

Protocol (identical for C1, C2 and C3):
  - StandardScaler fitted on training rows only (rows before the development block)
  - Training    : target timestamps  <  dev_start         (93,480 windows)
  - Development : dev_start  <= target < cal_start        (11,685) -> early stopping / checkpoint selection ONLY
  - Calibration : cal_start  <= target < test_start       (11,685) -> CQR adjustment ONLY
  - Test        : target >= test_start                    (29,212)
  - The target timestamps are the same for every look-back: C1 (L = 1) is evaluated on exactly the
    same targets as C2 and C3 (L = 48).

Order of work:
  Phase A  C1 and C2 (6 models)
  Phase B  permutation importance of the strict C2 DTAQ model on TRAINING windows
           (s06_permutation_importance.py) -> results/c3_features.json  (the ten C3 features)
  Phase C  C3 (3 models) on exactly those ten features

Usage (Colab or local; see README):
    python src/train_primary.py --all                # all phases
    python src/train_primary.py --all --resume       # skip models whose checkpoint and cache exist
    python src/train_primary.py --phase A            # or B / C
    python src/train_primary.py --condition C2 --model DTAQ
Outputs:
    <P3_CKPT>/<cond>_<arch>.keras        checkpoints
    <P3_WORK>/cache/strict_<cond>_<arch>_s42.npz   timestamp-level predictions
    <P3_WORK>/results/primary_results.csv          one row per model
"""

import os
import sys
import gc
import time
import argparse
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ["P3_PROTOCOL"] = "strict"
from common import *
from common_tf import *
from common_tf import _Tick
from models import build_lstm_q, build_cnn_bigru_q, build_dtaq

RESULTS_CSV = os.path.join(D_RES, "primary_results.csv")


def feature_set(cond, feats):
    if cond != "C3":
        return feats
    c3 = get_c3_features()
    if c3 is None:
        raise RuntimeError(
            "results/c3_features.json not found. Run phases A and B first "
            "(python src/train_primary.py --phase A ; --phase B).")
    return c3


def train_one(cond, arch):
    print("\n" + "=" * 70)
    print(f"PRIMARY PROTOCOL: condition={cond}  model={arch}")
    print("=" * 70)

    df, feats, ap = load_frame()
    feat_set = feature_set(cond, feats)
    lb = LB_OF[cond]
    p = prepare_primary(df, feat_set, lb)
    ts = p.ts
    for k in ["train", "dev", "cal", "test"]:
        i = p.idx[k]
        print(f"  {k:<5}: {len(i):>7,} windows  {str(ts[i[0]])[:19]} -> {str(ts[i[-1]])[:19]}")
    print(f"  features ({len(feat_set)}): {feat_set}")

    Xtr, ytr = p.X[p.idx["train"]], p.y[p.idx["train"]]
    Xdv, ydv = p.X[p.idx["dev"]],   p.y[p.idx["dev"]]      # early stopping only
    Xte      = p.X[p.idx["test"]]

    input_shape = (lb, len(feat_set))
    batch_size = 256
    steps_per_epoch = max(1, int(np.ceil(len(Xtr) / batch_size)))

    reseed(SEED)
    keras.backend.clear_session()
    gc.collect()

    if arch == "LSTM_Q":
        model = build_lstm_q(input_shape, lr=1e-3, steps_per_epoch=steps_per_epoch)
    elif arch == "CNN_BiGRU_Q":
        model = build_cnn_bigru_q(input_shape, lr=1e-3, steps_per_epoch=steps_per_epoch)
    elif arch == "DTAQ":
        model, _ = build_dtaq(input_shape, filters=64, lr=1e-3, steps_per_epoch=steps_per_epoch)
    else:
        raise ValueError(arch)

    os.makedirs(CKPT_DIR, exist_ok=True)
    out_ckpt = ckpt_path(cond, arch)
    callbacks = [
        keras.callbacks.ModelCheckpoint(out_ckpt, monitor="val_loss", save_best_only=True, verbose=0),
        keras.callbacks.EarlyStopping(monitor="val_loss", patience=PATIENCE[arch],
                                      restore_best_weights=True, verbose=1),
        _Tick(f"{cond}_{arch}", every=5),
    ]
    print(f"  parameters: {model.count_params():,} | train {len(Xtr):,} | dev {len(Xdv):,} | "
          f"max epochs {MAX_EPOCHS[arch]} | patience {PATIENCE[arch]}")

    t0 = time.time()
    h = model.fit(Xtr, ytr, validation_data=(Xdv, ydv), epochs=MAX_EPOCHS[arch],
                  batch_size=batch_size, callbacks=callbacks, verbose=0)
    secs = round(time.time() - t0, 1)

    # predictions on calibration + test windows; q_hat from the calibration block only
    y_t, yq_t, qh = export_preds(model, p, tagof(cond, arch),
                                 extra=dict(params=np.array([model.count_params()])))
    r = summarize(tagof(cond, arch), y_t, yq_t, qh, dict(
        condition=cond, model=arch, protocol="strict", params=int(model.count_params()),
        epochs_trained=len(h.history["loss"]), training_seconds=secs,
        n_train=len(Xtr), n_dev=len(Xdv), n_cal=len(p.idx["cal"]), n_test=len(Xte),
        n_features=len(feat_set)))
    print(f"  RESULT {cond} {arch}: RMSE={r['RMSE']:.2f} MW  MAE={r['MAE']:.2f}  MAPE={r['MAPE']:.4f}%  "
          f"PICP raw/cqr={r['PICP_raw']:.4f}/{r['PICP_cqr']:.4f}  q_hat={qh:+.2f} MW")
    del model
    keras.backend.clear_session()
    gc.collect()
    return r


def already_done(cond, arch):
    return (os.path.exists(ckpt_path(cond, arch))
            and os.path.exists(os.path.join(D_CACHE, f"{tagof(cond, arch)}.npz")))


def save_row(row):
    old = pd.read_csv(RESULTS_CSV) if os.path.exists(RESULTS_CSV) else pd.DataFrame()
    if len(old):
        old = old[old["tag"] != row["tag"]]
    pd.concat([old, pd.DataFrame([row])], ignore_index=True).to_csv(RESULTS_CSV, index=False)


def run_jobs(jobs, resume):
    for cond, arch in jobs:
        if resume and already_done(cond, arch):
            print(f"[resume] {cond}_{arch}: checkpoint and cache exist -- skipped")
            continue
        save_row(train_one(cond, arch))


def phase_b():
    import s06_permutation_importance as s06
    s06.main()
    print("C3 features:", get_c3_features())


def main():
    ap_ = argparse.ArgumentParser()
    ap_.add_argument("--all", action="store_true", help="phases A, B and C")
    ap_.add_argument("--phase", choices=["A", "B", "C"])
    ap_.add_argument("--condition", choices=CONDS)
    ap_.add_argument("--model", choices=ARCHS)
    ap_.add_argument("--resume", action="store_true")
    a = ap_.parse_args()

    if a.condition and a.model:
        run_jobs([(a.condition, a.model)], False)
        return
    phases = ["A", "B", "C"] if a.all else [a.phase]
    if phases == [None]:
        ap_.error("give --all, --phase A|B|C, or --condition and --model")
    for ph in phases:
        if ph == "A":
            run_jobs([(c, m) for c in ("C1", "C2") for m in ARCHS], a.resume)
        elif ph == "B":
            phase_b()
        else:
            run_jobs([("C3", m) for m in ARCHS], a.resume)
    print(f"\nDone. Results: {RESULTS_CSV}")


if __name__ == "__main__":
    main()
