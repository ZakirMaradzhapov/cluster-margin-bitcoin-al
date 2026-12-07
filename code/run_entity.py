"""Entity dataset (Section IV.D of the paper): original script e10_active.py on the packaged entity table.

The original script reads address features, entity features and the label files of the block window 600,000-605,999
and joins them with e9_checks.load(). The joined table (64,152 labelled entities) is stored in
../data/entity_features.parquet, so this wrapper replaces only the loading step; the experiment code is unchanged.

Usage:
  python run_entity.py                                   # full run: 5 strategies, 3 repeats, 5 folds (~1-2 hours)
  python run_entity.py --strategies random,cluster_unc --seeds 1
Output: <out>/e10_curves.csv and <out>/e10_results.json; compare with ../results/entity/.
Strategy names in the code: cluster = K-Means representatives, uncertainty = margin, cluster_unc = cluster-margin.
"""
import os, sys
import pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import e10_active


def load_packaged(features, labels, min_entities=20):
    ef = pd.read_parquet(features)
    return None, ef, sorted(ef.label_type.unique())


e10_active.load = load_packaged
argv = sys.argv[1:]
if "--features" not in argv: argv += ["--features", os.path.join(HERE, "..", "data", "entity_features.parquet")]
if "--labels" not in argv: argv += ["--labels", "-"]
if "--out" not in argv: argv += ["--out", os.path.join(HERE, "..", "rerun", "entity")]
sys.argv = [sys.argv[0]] + argv
e10_active.main()
