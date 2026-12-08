"""
run_all.py
==========
Master reproduction orchestrator for:
"DTAQ-based Probabilistic Short-Term Load Forecasting"

Executes all analysis and reproduction modules in logical execution sequence:
  Step 0: train_primary.py              -- (optional, --train) train the nine models, primary protocol
  Step 1: s01_primary_inference.py      -- Inference from the nine checkpoints, parameter check
  Step 2: s02_data_audit.py             -- Timestamp audit, partitions, receptive field
  Step 3: s03_cqr_diagnostics.py        -- Conformal diagnostics & prospective calibration
  Step 4: s04_hac_dm_baselines.py       -- HAC Diebold-Mariano tests & naive baselines
  Step 5: s05_frozen_sensitivity.py     -- Repeated-value / flat-run sensitivity
  Step 6: s06_permutation_importance.py  -- Permutation feature ranking
  Step 7: s07_attention_perturbation.py -- Bahdanau attention perturbation & profiles
  Step 8: s09_component_ablation.py     -- Component ablation (TCN-Point, TCN-Q, DTAQ)
  Step 9: s10_manuscript_outputs.py     -- Manuscript Tables 1-7 and Figures 1, 6, 7

Usage:
    python run_all.py
    python run_all.py --quick     # Fast smoke test
"""

import os
import sys
import argparse
import subprocess
import time


STEPS = [
    ("s01_primary_inference.py",      "Inference from the 9 primary-protocol checkpoints"),
    ("s02_data_audit.py",             "Dataset, timestamp, partition, and receptive field audit"),
    ("s03_cqr_diagnostics.py",        "Probabilistic metrics before/after CQR; coverage by season and peak"),
    ("s04_hac_dm_baselines.py",       "HAC Diebold-Mariano tests, naive baselines, ramps & peaks"),
    ("s05_frozen_sensitivity.py",     "Repeated load value (flat runs) sensitivity evaluation"),
    ("s06_permutation_importance.py", "Permutation feature importance and provenance analysis"),
    ("s07_attention_perturbation.py", "At-inference attention weight perturbation diagnostics"),
    ("s09_component_ablation.py",     "Component ablation: TCN-Point, TCN-Q, DTAQ"),
    ("s10_manuscript_outputs.py",     "Assemble manuscript Tables 1-7 and Figures 1, 6, 7"),
]


def main():
    parser = argparse.ArgumentParser(description="Run complete DTAQ reproduction pipeline.")
    parser.add_argument("--quick", action="store_true", help="Run in quick smoke-test mode.")
    parser.add_argument("--train", action="store_true",
                        help="Train the nine models first (train_primary.py --all --resume).")
    args = parser.parse_args()

    env = os.environ.copy()
    if args.quick:
        env["P3_QUICK"] = "1"

    repo_dir = os.path.dirname(os.path.abspath(__file__))
    src_dir  = os.path.join(repo_dir, "src")
    env["PYTHONPATH"] = src_dir + os.pathsep + env.get("PYTHONPATH", "")

    print("=" * 75)
    print("DTAQ: PROBABILISTIC SHORT-TERM LOAD FORECASTING REPRODUCTION PIPELINE")
    print(f"Mode: {'QUICK SMOKE-TEST' if args.quick else 'FULL PUBLICATION REPRODUCTION'}")
    print(f"Repository Root: {repo_dir}")
    print("=" * 75)

    total_start = time.time()
    if args.train:
        print("\n[0] Training the nine models (primary protocol) -- skips models already trained")
        ret = subprocess.run([sys.executable, os.path.join(src_dir, "train_primary.py"), "--all", "--resume"], env=env)
        if ret.returncode != 0:
            sys.exit(ret.returncode)
    for idx, (script, desc) in enumerate(STEPS, start=1):
        script_path = os.path.join(src_dir, script)
        print(f"\n[{idx}/{len(STEPS)}] Running {script} -- {desc}")
        print("-" * 75)
        t0 = time.time()
        ret = subprocess.run([sys.executable, script_path], env=env)
        elapsed = time.time() - t0
        if ret.returncode != 0:
            print(f"\n[ERROR] Step {script} failed with exit code {ret.returncode} after {elapsed:.1f}s.")
            sys.exit(ret.returncode)
        print(f"[{idx}/{len(STEPS)}] {script} completed successfully in {elapsed:.1f}s.")

    total_elapsed = time.time() - total_start
    print("\n" + "=" * 75)
    print(f"ALL REPRODUCTION STEPS COMPLETED SUCCESSFULLY in {total_elapsed / 60:.1f} min.")
    print("Results written to:")
    print("  - Manuscript tables and figures: manuscript_outputs/")
    print("  - Tables:  results/tables/")
    print("  - Figures: results/figures/")
    print("  - Data:    results/results/")
    print("  - Cache:   results/cache/")
    print("=" * 75)


if __name__ == "__main__":
    main()
