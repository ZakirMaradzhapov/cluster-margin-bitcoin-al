# Cluster-margin active learning for Bitcoin address attribution

Code of the paper *Cluster-Margin Active Learning for Multiclass Bitcoin Address Attribution under Label Scarcity and Class Imbalance*.

The study compares seven strategies for choosing which Bitcoin addresses or address clusters an analyst should label first, for an eight-class service-type classifier (exchange, gambling, mining, mixer, P2P service, darknet market, ransomware or scam, other service). This repository contains the experiment code, the saved results from which every number of the paper was taken, a script that recomputes these numbers, and the code that built the datasets from open label sources and public blockchain data.

## Quick start

```bash
pip install -r requirements.txt
# download the data files from https://doi.org/10.5281/zenodo.24948812 into data/
cd code
python check_numbers.py            # recompute the numbers of the paper from results/ (seconds)
python run_address.py --strategies random,margin,cluster_margin --seeds 0   # quick re-run, about 20 minutes on 4 cores
python compare_rerun.py            # compare the re-run with results/
python verify_sample.py            # recompute the features of 60 sample addresses from the blockchain (needs internet)
```

## What reproduces what

| Paper | Command (from `code/`) | Saved output |
|---|---|---|
| Tables III, IV, VI (main row), VII; Sections IV.A–IV.C | `python run_address.py` (7 strategies × seeds 0–4, about 4–5 hours) | `results/address/` |
| Section IV.E, no counterparty features | `python run_address.py --drop-prefix cp_ --out ../rerun/address_nocp` | `results/address_nocp/` |
| Table II (classifier choice) | `python extra.py V` | `results/address_extra/V_validation.csv` |
| Section IV.E, extra trees | `python extra.py B` | `results/address_extra/B_extratrees_curves.csv` |
| Section IV.E, batches of 1,000 | `python extra.py C` | `results/address_extra/C_batch_curves.csv` |
| Table V, Section IV.D (entity dataset) | `python run_entity.py` (5 strategies × 3 repeats × 5 folds) | `results/entity/` |
| All numbers | `python check_numbers.py [results_dir]` | `checks.md` (58 claims, all OK) |
| Features against the blockchain | `python verify_sample.py` | 60 addresses × 83 features, all equal on 02.12.2026 |

All random choices use fixed seeds. `REPRODUCTION_LOG.md` reports a full re-run of every experiment from the published data in a new environment (05–06.12.2026, Python 3.13, current library versions): all saved values were reproduced to four decimal places, and all 58 numbers of the paper recomputed from the re-run agree. On another operating system or with other library versions, single runs of model-based strategies may differ slightly (up to 0.007 macro F1 in an earlier check, less than the spread between seeds). All timing features are computed in UTC. Do not run two experiments at the same time on one machine: they slow each other down many times.

## Names in the paper and in the code

| Paper | Code |
|---|---|
| Random / Stratified random | `random` / `random_strat` |
| K-Means representatives | `cluster` |
| Core-set | `kcenter` |
| Entropy / Margin | `entropy` / `margin` (entity code: `uncertainty`) |
| Cluster-margin | `cluster_margin` (entity code: `cluster_unc`) |

## Repository layout

- `code/al_core.py`: the address experiment (data loading, LightGBM settings, the seven strategies, evaluation); `run_address.py` runs it.
- `code/e10_active.py`, `e3_e4.py`, `e9_checks.py`: the entity experiment; `run_entity.py` runs it on the published entity table.
- `code/extra.py`: robustness checks; `check_numbers.py`, `compare_rerun.py`, `verify_sample.py`: verification.
- `results/`: saved outputs of the runs reported in the paper.
- `provenance/`: how the datasets were built (label collection, transaction download, features, assembly); see `provenance/DATASET.md`.

Software: Python 3.10 or newer, LightGBM, scikit-learn, pandas, NumPy, SciPy, pyarrow (XGBoost only for `extra.py V`). Some comments in the provenance scripts are in Russian.

## Licence

Code: MIT (see `LICENSE`). Data: CC BY-NC-ND 4.0 with terms of use, see the dataset page (https://doi.org/10.5281/zenodo.24948812); labels remain subject to the licences of their original sources.
