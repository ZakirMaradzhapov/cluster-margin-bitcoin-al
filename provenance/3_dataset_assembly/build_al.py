"""Build al_addresses.parquet for the v20 data (non-empty addresses, fixed unseen services), same layout as e10_active_tx/al_addresses.parquet."""
import sys; sys.path.insert(0, '.')  # folder with e12_three_level.py
import e12_three_level as E, pandas as pd
W = './'  # folder with merged_nonempty_rfp.parquet (full feature table before selection; not published)
ef, disp, name_type = E.load_tx(W + 'merged_nonempty_rfp.parquet', 20)
X = E.feats(ef.drop(columns=[c for c in ['y'] if c in ef.columns]))
print(X.shape, [c for c in ef.columns if not c in X.columns][:30])
out = X.copy(); out['type'] = ef.type.values; out['split'] = ef.split.values
svc = [c for c in ['entity', 'service', 'name'] if c in ef.columns]
out['service'] = ef[svc[0]].values if svc else ''
out.to_parquet('al_addresses.parquet'); print(out.split.value_counts())
