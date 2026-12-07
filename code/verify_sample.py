"""Recompute the features of the sample addresses from the public blockchain and compare them with the published table.

The published dataset hides the addresses. data/sample_addresses.csv gives 60 real addresses (10 per type, labels from
openly licensed sources only) with their row_id, so anyone can check that the features were computed from the real
transaction history. The sample was drawn from addresses that were inactive before the data collection and whose
whole history (at most 100 transactions) was downloaded, so their features should not change over time.

Steps: download the transaction history of the sample through the public Esplora API (mempool.space, blockstream.info),
compute the features with the same SQL as in the study, compare them column by column with address_features.parquet.

Usage (from code/):  python verify_sample.py            # needs internet, duckdb; takes a few minutes
                     python verify_sample.py --skip-fetch   # reuse a previous download
Not compared: the 20 counterparty shares (cp_*), which need the label database of the study.
"""
import argparse, os, subprocess, sys
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
PROV = os.path.join(HERE, "..", "provenance", "2_transactions_and_features")
DATA = os.path.join(HERE, "..", "data")
ap = argparse.ArgumentParser()
ap.add_argument("--work", default=os.path.join(HERE, "..", "rerun", "sample_check"))
ap.add_argument("--skip-fetch", action="store_true")
ap.add_argument("--rtol", type=float, default=1e-6)
a = ap.parse_args()
os.makedirs(a.work, exist_ok=True)

s = pd.read_csv(os.path.join(DATA, "sample_addresses.csv"))
t = s[["address"]].copy()
for c in ("label_type", "licit", "entity", "entity_raw", "source", "sanctioned", "split"):
    t[c] = ""
t.to_parquet(os.path.join(a.work, "targets.parquet"), index=False)
s[["address"]].to_csv(os.path.join(a.work, "targets.csv"), index=False)

raw, feat = os.path.join(a.work, "raw"), os.path.join(a.work, "features")
if not a.skip_fetch:
    subprocess.run([sys.executable, os.path.join(PROV, "fetch_txs.py"), "--addresses", os.path.join(a.work, "targets.csv"),
                    "--out", raw, "--max-txs", "100", "--rate", "2", "--part", "100"], check=True)
subprocess.run([sys.executable, os.path.join(PROV, "features_tx_safe.py"), "--raw", raw, "--targets",
                os.path.join(a.work, "targets.parquet"), "--out", feat, "--tz", "UTC", "--min-free-gb", "0.5"], check=True)

import gzip
lab = os.path.join(a.work, "no_labels.csv.gz")
with gzip.open(lab, "wt") as f:
    f.write("address,label_type\n")
subprocess.run([sys.executable, os.path.join(PROV, "raw_feats.py"), raw, os.path.join(a.work, "raw_feats.parquet"), lab, "0", "1"], check=True)
rf = pd.read_parquet(os.path.join(a.work, "raw_feats.parquet"))
rf = rf[["address"] + [c for c in rf.columns if c.startswith(("fp_", "rv_"))]]
new = pd.read_parquet(os.path.join(feat, "address_features.parquet")).merge(rf, on="address", how="left")
for c in ("p2pkh", "p2sh", "p2wpkh", "p2wsh", "p2tr"):
    new["is_" + c] = (new["address_type"] == c).astype(int)
new["n_addr"] = 1 + new["n_cospend"]   # as in e12_three_level.feats
new = new.merge(s[["row_id", "address", "type"]], on="address")
pub = pd.read_parquet(os.path.join(DATA, "address_features.parquet"))
pub = pub[pub.row_id.isin(s.row_id)].set_index("row_id")
new = new.set_index("row_id").loc[pub.index]
cols = [c for c in pub.columns if c in new.columns and c not in ("type", "split", "service_id") and not c.startswith("cp_")]
rows = []
for c in cols:
    x = pd.to_numeric(new[c], errors="coerce").astype(float).values
    y = pd.to_numeric(pub[c], errors="coerce").astype(float).values
    eq = np.isclose(x, y, rtol=a.rtol, atol=1e-9, equal_nan=True)
    rows.append((c, int(eq.sum()), len(eq)))
res = pd.DataFrame(rows, columns=["feature", "equal", "addresses"])
res.to_csv(os.path.join(a.work, "sample_check.csv"), index=False)
print(f"{len(new)} of {len(s)} sample addresses recomputed; {len(cols)} of {pub.shape[1] - 3} published features compared")
print(f"features equal for all addresses: {(res.equal == res.addresses).sum()} of {len(res)}")
bad = res[res.equal < res.addresses]
if len(bad):
    print("features with differences:\n" + bad.to_string(index=False))
