# Reproduction log

## Full re-run from scratch, 05–06.12.2026

New Linux container, 4 cores. A new virtual environment was created and the packages were installed from `requirements.txt` with pip: Python 3.13.18, LightGBM 4.7.0, scikit-learn 1.9.1, pandas 3.1.2, NumPy 2.5.5, SciPy 1.18.1, pyarrow 26.0.1, XGBoost 3.4.1, DuckDB 2.0.1. The published data files were used (`address_features.parquet`, `entity_features.parquet`). Every experiment of the paper was run again with the commands of `README.md`:

| Step | Command (from `code/`) | Time | Result |
|---|---|---|---|
| Numbers of the paper from saved results | `python check_numbers.py` | 5 s | 58 claims, 0 problems |
| Main address run, 7 strategies × 5 seeds | `python run_address.py` | 3 h 51 min | 210 of 210 values (macro F1 on new addresses and on unseen services) equal to the saved ones to 4 decimals; whole-pool model 0.8744 |
| Without counterparty features | `python run_address.py --drop-prefix cp_ --out ../rerun/address_nocp` | 3 h 22 min | 210 of 210 equal; whole-pool model 0.7103 |
| Classifier choice (Table II) | `python extra.py V ../rerun/address_extra` | 6 min | 20 of 20 equal |
| Batch size 1,000 | `python extra.py C ../rerun/address_extra` | 29 min | 36 of 36 equal |
| Extra trees | `python extra.py B ../rerun/address_extra` | 17 min | 54 of 54 equal |
| Entity dataset, 5 strategies × 3 repeats × 5 folds | `python run_entity.py` | 50 min | 90 of 90 equal; full-label model 0.6645 |
| Features of 60 sample addresses from the blockchain | `python verify_sample.py` | 2 min | 83 of 83 features equal for all 60 addresses |
| Numbers of the paper from the re-run | `python check_numbers.py ../rerun` | 2 s | 58 claims, 0 problems (the accuracy of the active model in Table VII is checked from saved results only, because earlier versions of `run_address.py` did not save accuracy) |

Two small code fixes were needed for pandas 3.1, without effect on the results: class labels are converted to plain integer arrays in `al_core.py` and `e10_active.py`. `run_address.py` now also saves accuracy.

The runs share the machine: running two experiments at the same time on 4 cores slows both down many times.

## Earlier checks

02.12.2026 (Python 3.13, pandas 3.0.5, NumPy 2.5.3): random, margin and cluster-margin sampling (seed 0), the whole-pool model and the entity runs reproduced the saved values to 4 decimals. In a check of the same code with older and newer library versions (before the time-zone correction of the timing features), single runs of model-based strategies differed by at most 0.007 macro F1, less than the spread between seeds; random sampling and the whole-pool model were exact. On another operating system small differences of this kind are possible.
