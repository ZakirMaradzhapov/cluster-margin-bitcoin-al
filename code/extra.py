"""Extra checks for the active-learning paper (Table II and Section IV.E).
A  classifier choice: full labels and random 2,000 labels (3 seeds) for LightGBM, XGBoost, ExtraTrees, RandomForest, LogReg
B  robustness: random / margin / cluster_margin with ExtraTrees as the classifier (3 seeds)
C  batch size: margin and cluster_margin with LightGBM, batches of 250 and 1,000 (3 seeds)
D  leakage checks
Usage: python extra.py <V|B|C> [out_dir]  (default out_dir: ../rerun/address_extra). Part D (leakage) is in check_leakage.py.
"""
import sys, time, json, os
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import al_core as A
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler
from sklearn.utils.class_weight import compute_sample_weight

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, '..', 'data', 'address_features.parquet')
OUT = (sys.argv[2] if len(sys.argv) > 2 else os.path.join(HERE, '..', 'rerun', 'address_extra')) + '/'
os.makedirs(OUT, exist_ok=True)
part = sys.argv[1]
Xp, yp, tests, types = A.load(DATA)
K = len(types)


def slog(X):
    Z = X.fillna(0).values
    return np.sign(Z) * np.log1p(np.abs(Z))


class XGBW:
    def __init__(self, seed): self.seed = seed
    def fit(self, X, y):
        import xgboost as xgb
        self.classes_ = np.unique(y); idx = np.searchsorted(self.classes_, y)
        self.m = xgb.XGBClassifier(n_estimators=300, learning_rate=0.05, max_depth=6, subsample=0.8, colsample_bytree=0.8,
                                   tree_method='hist', n_jobs=4, random_state=self.seed)
        self.m.fit(X, idx, sample_weight=compute_sample_weight('balanced', idx)); return self
    def predict_proba(self, X): return self.m.predict_proba(X)


def make(name, seed):
    if name == 'lightgbm': return A.lgb_model(seed)
    if name == 'xgboost': return XGBW(seed)
    if name == 'extratrees': return ExtraTreesClassifier(300, min_samples_leaf=1, max_features='sqrt', class_weight='balanced',
                                                         n_jobs=4, random_state=seed)
    if name == 'randomforest': return RandomForestClassifier(300, min_samples_leaf=1, max_features='sqrt', class_weight='balanced',
                                                             n_jobs=4, random_state=seed)
    if name == 'logreg': return make_pipeline(FunctionTransformer(slog), StandardScaler(),
                                              LogisticRegression(C=1.0, class_weight='balanced', max_iter=2000))


class Filled:
    """sklearn trees do not accept NaN in old versions; fill with 0 like the embedding does."""
    def __init__(self, m): self.m = m
    def fit(self, X, y): self.m.fit(X.fillna(0), y); self.classes_ = self.m.classes_; return self
    def predict_proba(self, X): return self.m.predict_proba(X.fillna(0))


def model(name, seed):
    m = make(name, seed)
    return Filled(m) if name in ('extratrees', 'randomforest') else m


if part == 'A':
    rows = []
    for name in ['lightgbm', 'xgboost', 'extratrees', 'randomforest', 'logreg']:
        t0 = time.time(); m = model(name, 0).fit(Xp, yp); ev = A.evaluate(m, tests, K)
        rows.append({'model': name, 'labels': 'all', 'seed': 0, 'macro_f1': ev['new_addr']['macro_f1'],
                     'acc': ev['new_addr']['acc'], 'unseen_macro_f1': ev['new_unseen_service']['macro_f1'], 'sec': time.time() - t0})
        print(rows[-1], flush=True)
        for seed in range(3):
            sel = np.random.default_rng(seed).permutation(len(yp))[:2000]   # same as random strategy
            t0 = time.time(); m = model(name, seed).fit(Xp.iloc[sel], yp[sel]); ev = A.evaluate(m, tests, K)
            rows.append({'model': name, 'labels': 2000, 'seed': seed, 'macro_f1': ev['new_addr']['macro_f1'],
                         'acc': ev['new_addr']['acc'], 'unseen_macro_f1': ev['new_unseen_service']['macro_f1'], 'sec': time.time() - t0})
            print(rows[-1], flush=True)
        pd.DataFrame(rows).to_csv(OUT + 'A_classifiers.csv', index=False)

elif part == 'B':
    A.fit = lambda X, y, seed: model('extratrees', seed).fit(X, y)
    path = OUT + 'B_extratrees_curves.csv'
    done = pd.read_csv(path) if os.path.exists(path) else pd.DataFrame()
    for st in ['random', 'margin', 'cluster_margin']:
        for seed in range(3):
            if len(done) and ((done.strategy == st) & (done.seed == seed)).any(): continue
            d = A.run(Xp, yp, tests, types, [st], [seed], log=lambda *a: print(*a, flush=True))
            done = pd.concat([done, d]); done.to_csv(path, index=False)

elif part == 'C':
    path = OUT + 'C_batch_curves.csv'
    done = pd.read_csv(path) if os.path.exists(path) else pd.DataFrame()
    for bs in [1000]:
        A.SUB_BATCH = bs
        for st in ['margin', 'cluster_margin']:
            for seed in range(3):
                if len(done) and ((done.strategy == st) & (done.seed == seed) & (done.batch == bs)).any(): continue
                d = A.run(Xp, yp, tests, types, [st], [seed], log=lambda *a: print(bs, *a, flush=True))
                d['batch'] = bs; done = pd.concat([done, d]); done.to_csv(path, index=False)

elif part == 'V':
    # model choice on a validation split of the pool only (10 % of pool addresses, stratified by type)
    from sklearn.model_selection import train_test_split
    from sklearn.metrics import f1_score
    tr, va = train_test_split(np.arange(len(yp)), test_size=0.1, stratify=yp, random_state=0)
    rows = []
    for name in ['lightgbm', 'xgboost', 'extratrees', 'randomforest', 'logreg']:
        for n_lab in ['all', 2000]:
            seeds = [0] if n_lab == 'all' else [0, 1, 2]
            for seed in seeds:
                sel = tr if n_lab == 'all' else np.random.default_rng(seed).permutation(tr)[:2000]
                t0 = time.time(); m = model(name, seed).fit(Xp.iloc[sel], yp[sel])
                p = m.classes_[m.predict_proba(Xp.iloc[va]).argmax(1)]
                rows.append({'model': name, 'labels': n_lab, 'seed': seed,
                             'val_macro_f1': f1_score(yp[va], p, average='macro'), 'sec': time.time() - t0})
                print(rows[-1], flush=True)
                pd.DataFrame(rows).to_csv(OUT + 'V_validation.csv', index=False)

