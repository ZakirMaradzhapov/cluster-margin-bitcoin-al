"""Address dataset (Sections III-IV.C of the paper): seven labelling strategies x seeds x budgets.

Usage:
  python run_address.py                         # full run: 7 strategies, seeds 0-4 (about 4-5 hours on 4 cores)
  python run_address.py --strategies random,margin,cluster_margin --seeds 0     # quick check (~20 min)
  python run_address.py --drop-prefix cp_ --out ../rerun/address_nocp            # without counterparty features
Output: <out>/curves.csv (one row per strategy, seed, budget) and <out>/full.json (model trained on the whole pool).
Compare with ../results/address/ using compare_rerun.py.
"""
import argparse, json, os, time
import al_core as A

HERE = os.path.dirname(os.path.abspath(__file__))
ap = argparse.ArgumentParser()
ap.add_argument("--data", default=os.path.join(HERE, "..", "data", "address_features.parquet"))
ap.add_argument("--out", default=os.path.join(HERE, "..", "rerun", "address"))
ap.add_argument("--strategies", default=",".join(A.STRATEGIES))
ap.add_argument("--seeds", default="0,1,2,3,4")
ap.add_argument("--drop-prefix", default="")
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
Xp, yp, tests, types = A.load(a.data, a.drop_prefix)
print("pool", len(Xp), "features", Xp.shape[1], {k: len(v[1]) for k, v in tests.items()}, flush=True)
t0 = time.time(); m = A.fit(Xp, yp, 0)
json.dump({"types": types, "pool": len(Xp), "n_features": Xp.shape[1], "full": A.evaluate(m, tests, len(types))},
          open(f"{a.out}/full.json", "w"), indent=1)
print("full model", round(time.time() - t0), "s", flush=True)
df = A.run(Xp, yp, tests, types, a.strategies.split(","), [int(s) for s in a.seeds.split(",")],
           log=lambda *x: print(*x, flush=True))
df.to_csv(f"{a.out}/curves.csv", index=False)
print("saved", f"{a.out}/curves.csv")
