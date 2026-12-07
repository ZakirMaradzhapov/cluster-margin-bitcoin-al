"""Active learning for service-type attribution of Bitcoin addresses (code of the paper's address-dataset experiment).

Self-contained port of the original experiment script e10_tx.py; the logic is unchanged.
Pool = development addresses (labels hidden); a strategy picks addresses to label; LightGBM is trained on the picked
addresses only and evaluated once on two fixed held-out sets: new addresses of known services and addresses of unseen services.
"""
import time
import numpy as np, pandas as pd, lightgbm as lgb
from sklearn.cluster import MiniBatchKMeans
from sklearn.metrics import f1_score
from sklearn.preprocessing import StandardScaler

SUB_BATCH = 500
BUDGETS = [250, 500, 1000, 2000, 5000, 10000]
STRATEGIES = ["random", "random_strat", "cluster", "kcenter", "margin", "entropy", "cluster_margin"]


def load(path, drop_prefix=""):
    df = pd.read_parquet(path)
    types = sorted(df.type.unique()); cid = {c: i for i, c in enumerate(types)}
    feats = [c for c in df.columns if c not in ("row_id", "address", "type", "split", "service", "service_id")]
    if drop_prefix:
        feats = [c for c in feats if not c.startswith(drop_prefix)]
    X = df[feats].astype(float); y = np.asarray(df.type.map(cid), dtype=int); s = np.asarray(df.split, dtype=object)
    Xp = X[s == "dev"].reset_index(drop=True); yp = y[s == "dev"]
    tests = {k: (X[s == k].reset_index(drop=True), y[s == k]) for k in ["new_addr", "new_unseen_service"]}
    return Xp, yp, tests, types


def lgb_model(seed):
    return lgb.LGBMClassifier(n_estimators=300, learning_rate=0.05, num_leaves=31, min_child_samples=10,
                              reg_lambda=1.0, class_weight="balanced", subsample=0.8, subsample_freq=1,
                              colsample_bytree=0.8, random_state=seed, verbose=-1, n_jobs=4)


def embed(X):
    Z = X.fillna(0).values
    return StandardScaler().fit_transform(np.sign(Z) * np.log1p(np.abs(Z))).astype(np.float32)


def kmeans_pick(Z, k, seed, pick=None):
    k = min(k, len(Z))
    km = MiniBatchKMeans(k, n_init=1, batch_size=8192, random_state=seed, max_iter=50).fit(Z)
    lab = km.predict(Z)
    score = -np.linalg.norm(Z - km.cluster_centers_[lab], axis=1) if pick is None else pick
    order = np.lexsort((-score, lab))
    return order[np.r_[True, lab[order][1:] != lab[order][:-1]]]


def kcenter_add(Z, sel, n_new, mind=None):
    if mind is None:
        mind = np.full(len(Z), np.inf, np.float32)
        for i in range(0, len(sel), 256):
            S = Z[sel[i:i + 256]]
            d = ((Z ** 2).sum(1)[:, None] - 2 * Z @ S.T + (S ** 2).sum(1)[None, :]).min(1)
            mind = np.minimum(mind, d)
    new = []
    for _ in range(n_new):
        j = int(np.argmax(mind)); new.append(j)
        mind = np.minimum(mind, ((Z - Z[j]) ** 2).sum(1))
    return np.array(new), mind


def fit(X, y, seed):
    return lgb_model(seed).fit(X, y)


def proba_full(m, X, K):
    P = np.zeros((len(X), K)); P[:, m.classes_] = m.predict_proba(X); return P


def evaluate(m, tests, K):
    out = {}
    for name, (X, y) in tests.items():
        p = m.classes_[m.predict_proba(X).argmax(1)]
        pc = f1_score(y, p, average=None, labels=range(K), zero_division=0)
        out[name] = {"macro_f1": float(pc[np.unique(y)].mean()), "acc": float((p == y).mean()), "f1": pc.tolist()}
    return out


def select(strategy, Xp, Z, yp, budgets, K, seed):
    """Yields (budget, selected indices, model trained on them)."""
    rng = np.random.default_rng(seed); n = len(yp)
    if strategy in ("random", "random_strat", "cluster"):
        perm = rng.permutation(n)
        for b in budgets:
            if strategy == "random":
                sel = perm[:b]
            elif strategy == "random_strat":
                r = b / n
                sel = np.concatenate([rng.choice(idx, min(len(idx), max(2, int(round(r * len(idx))))), replace=False)
                                      for c in range(K) for idx in [np.where(yp == c)[0]] if len(idx)])
            else:
                sel = kmeans_pick(Z, b, seed)
                if len(sel) < b:
                    rest = np.setdiff1d(np.arange(n), sel)
                    sel = np.concatenate([sel, rng.choice(rest, b - len(sel), replace=False)])
            yield b, sel, fit(Xp.iloc[sel], yp[sel], seed)
        return
    sel = kmeans_pick(Z, budgets[0], seed); mind = None   # same K-Means start for all sequential strategies
    for b in budgets:
        while len(sel) < b:
            step = min(SUB_BATCH, b - len(sel))
            if strategy == "kcenter":
                new, mind = kcenter_add(Z, sel, step, mind)
            else:
                m = fit(Xp.iloc[sel], yp[sel], seed)
                pool = np.setdiff1d(np.arange(n), sel)
                P = proba_full(m, Xp.iloc[pool], K)
                if strategy == "entropy":
                    unc = -(P * np.log(np.clip(P, 1e-12, 1))).sum(1)
                else:
                    s = np.sort(P, 1); unc = -(s[:, -1] - s[:, -2])
                if strategy in ("margin", "entropy"):
                    new = pool[np.argsort(-unc)[:step]]
                else:   # cluster_margin
                    cand = np.argsort(-unc)[:10 * step]
                    new = pool[cand[kmeans_pick(Z[pool[cand]], step, seed, pick=unc[cand])]]
                    if len(new) < step:
                        rest = pool[np.argsort(-unc)]
                        new = np.concatenate([new, rest[~np.isin(rest, new)][:step - len(new)]])
            sel = np.concatenate([sel, new])
        yield b, sel.copy(), fit(Xp.iloc[sel], yp[sel], seed)


def run(Xp, yp, tests, types, strategies, seeds, budgets=BUDGETS, log=print):
    K = len(types); Z = embed(Xp); rows = []
    for strategy in strategies:
        for seed in seeds:
            t0 = time.time()
            for b, sel, m in select(strategy, Xp, Z, yp, budgets, K, seed):
                ev = evaluate(m, tests, K); cnt = np.bincount(yp[sel], minlength=K)
                r = {"strategy": strategy, "seed": seed, "budget": b}
                for s, v in ev.items():
                    r[f"{s}_macro_f1"] = round(v["macro_f1"], 4)
                    r[f"{s}_acc"] = round(v["acc"], 4)
                    for i, t in enumerate(types):
                        r[f"{s}_f1_{t}"] = round(v["f1"][i], 4)
                for i, t in enumerate(types):
                    r[f"labeled_{t}"] = int(cnt[i])
                rows.append(r)
            log(f"{strategy} seed {seed}: {time.time() - t0:.0f} s, macro F1 by budget",
                [x["new_addr_macro_f1"] for x in rows[-len(budgets):]])
    return pd.DataFrame(rows)
