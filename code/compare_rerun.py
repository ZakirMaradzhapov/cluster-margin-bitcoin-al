"""Compare a re-run with the saved results of the paper, row by row (same strategy, seed and budget).

Usage: python compare_rerun.py [rerun_dir]   (default ../rerun)
Prints the largest absolute difference in macro F1 for each strategy. Identical software gives 0 or ~1e-4;
other library versions can move single runs by a few thousandths without changing the ranking.
"""
import json, os, sys
import pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__))
SAVED = os.path.join(HERE, "..", "results")
NEW = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "..", "rerun")

def cmp(sub, keys, cols, fname):
    a, b = os.path.join(SAVED, sub, fname), os.path.join(NEW, sub, fname)
    if not os.path.exists(b):
        return
    m = pd.read_csv(a).merge(pd.read_csv(b), on=keys, suffixes=("_paper", "_rerun"))
    print(f"\n{sub}: {len(m)} matching rows")
    for c in cols:
        m["d"] = (m[c + "_paper"] - m[c + "_rerun"]).abs()
        print(f"  {c}: max |diff| by strategy", m.groupby("strategy").d.max().round(4).to_dict())
    print(m[keys + [cols[0] + "_paper", cols[0] + "_rerun"]].to_string(index=False))

cmp("address", ["strategy", "seed", "budget"], ["new_addr_macro_f1", "new_unseen_service_macro_f1"], "curves.csv")
cmp("address_nocp", ["strategy", "seed", "budget"], ["new_addr_macro_f1"], "curves.csv")
cmp("entity", ["strategy", "seed", "fraction"], ["macro_f1"], "e10_curves.csv")
for sub in ("address", "address_nocp"):
    b = os.path.join(NEW, sub, "full.json")
    if os.path.exists(b):
        f1 = lambda p: json.load(open(p))["full"]["new_addr"]["macro_f1"]
        print(f"\n{sub} full model: paper {f1(os.path.join(SAVED, sub, 'full.json')):.4f}, re-run {f1(b):.4f}")
