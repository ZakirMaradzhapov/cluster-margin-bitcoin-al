"""E10: какие сущности размечать при ограниченном бюджете (активное обучение и отбор по кластерам).

Продолжение частичного обучения из E9. Метки сущностей обучающей части фолда считаются скрытыми; стратегия выбирает,
какие сущности «отдать аналитику» на разметку, модель E4 (LightGBM по признакам сущности) учится только на них
и проверяется на сущностях проверочной части. Бюджет задаётся долей обучающей части фолда.

Стратегии:
  random         случайный выбор (метки при выборе не известны);
  random_strat   случайный выбор по классам, не меньше 2 на класс, как в E9 (знает классы, верхняя оценка случайного);
  cluster        K-Means по признакам сущностей с k = бюджету, из каждого кластера ближайшая к центру сущность;
  uncertainty    старт с cluster на наименьшем бюджете, дальше порциями сущности с наименьшим отрывом
                 первой вероятности класса от второй (margin);
  cluster_unc    то же, но порция берётся из разных кластеров: кандидаты = 10 × порция самых неуверенных,
                 они делятся K-Means на «порцию» кластеров, из каждого берётся самая неуверенная.

Оценка как в E9: предсказания вне обучения по всем фолдам, макро-F1 по сущностям (отсутствующий в обучении класс
даёт F1 = 0), F1 редких классов, число найденных сущностей редких классов. Повторы с разными seed выбора.

Выход в --out: e10_curves.csv (стратегия, seed, бюджет, метрики), e10_results.json (среднее и разброс)
"""
import argparse
import json
import os
import time

import numpy as np
import pandas as pd
from sklearn.cluster import MiniBatchKMeans
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler

from e3_e4 import model, prep_ent
from e9_checks import load

RARE = ["darknet", "mining", "p2p_service", "ransomware_scam"]
SUB_BATCH = 500  # наибольшая порция активного обучения между переобучениями


def embed(X):
    """Признаки для K-Means: знаковый логарифм против тяжёлых хвостов, затем стандартизация."""
    Z = X.fillna(0).values
    return StandardScaler().fit_transform(np.sign(Z) * np.log1p(np.abs(Z)))


def kmeans_pick(Z, k, seed, pick=None):
    """k кластеров; из каждого непустого берётся ближайшая к центру точка (или точка с наибольшим pick)."""
    k = min(k, len(Z))
    km = MiniBatchKMeans(k, n_init=1, batch_size=4096, random_state=seed, max_iter=50).fit(Z)
    lab = km.predict(Z)
    score = -np.linalg.norm(Z - km.cluster_centers_[lab], axis=1) if pick is None else pick
    order = np.lexsort((-score, lab))  # внутри кластера по убыванию score
    first = order[np.r_[True, lab[order][1:] != lab[order][:-1]]]
    return first


def fit_predict(Xtr, ytr, Xte, seed, n_classes, proba_on=None):
    """Модель на имеющихся классах; вероятности приводятся к полному набору классов."""
    m = model(seed).fit(Xtr, ytr)
    pred = m.classes_[m.predict_proba(Xte).argmax(1)]
    if proba_on is None:
        return pred, None
    P = np.zeros((len(proba_on), n_classes))
    P[:, m.classes_] = m.predict_proba(proba_on)
    return pred, P


def margin(P):
    s = np.sort(P, 1)
    return s[:, -1] - s[:, -2]


def run_fold(strategy, tr, te, Xe, Z, ye, budgets, n_classes, seed, rng):
    """Возвращает {бюджет: (предсказания на te, выбранные индексы)}."""
    out = {}
    if strategy in ("random", "random_strat"):
        perm = rng.permutation(tr)
        for b in budgets:
            if strategy == "random":
                sel = perm[:b]
            else:
                r = b / len(tr)
                sel = np.concatenate([rng.choice(idx, min(len(idx), max(2, int(round(r * len(idx))))), replace=False)
                                      for c in range(n_classes) for idx in [tr[ye[tr] == c]] if len(idx)])
            out[b] = (fit_predict(Xe.iloc[sel], ye[sel], Xe.iloc[te], seed, n_classes)[0], sel)
        return out
    if strategy == "cluster":
        for b in budgets:
            sel = tr[kmeans_pick(Z[tr], b, seed)]
            if len(sel) < b:  # пустые кластеры: добираем случайно
                rest = np.setdiff1d(tr, sel)
                sel = np.concatenate([sel, rng.choice(rest, b - len(sel), replace=False)])
            out[b] = (fit_predict(Xe.iloc[sel], ye[sel], Xe.iloc[te], seed, n_classes)[0], sel)
        return out
    # активные стратегии: старт с cluster на наименьшем бюджете, дальше порциями
    sel = tr[kmeans_pick(Z[tr], budgets[0], seed)]
    for b in budgets:
        while len(sel) < b:
            pool = np.setdiff1d(tr, sel)
            step = min(SUB_BATCH, b - len(sel))
            _, P = fit_predict(Xe.iloc[sel], ye[sel], Xe.iloc[pool[:1]], seed, n_classes, proba_on=Xe.iloc[pool])
            unc = -margin(P)
            if strategy == "uncertainty":
                new = pool[np.argsort(-unc)[:step]]
            else:
                cand = np.argsort(-unc)[:10 * step]
                new = pool[cand[kmeans_pick(Z[pool[cand]], step, seed, pick=unc[cand])]]
                if len(new) < step:
                    rest = pool[np.argsort(-unc)]
                    new = np.concatenate([new, rest[~np.isin(rest, new)][:step - len(new)]])
            sel = np.concatenate([sel, new])
        out[b] = (fit_predict(Xe.iloc[sel], ye[sel], Xe.iloc[te], seed, n_classes)[0], sel)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--features", required=True)
    ap.add_argument("--labels", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--fractions", default="0.0025,0.005,0.01,0.02,0.05,0.1")
    ap.add_argument("--strategies", default="random,random_strat,cluster,uncertainty,cluster_unc")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    _, ef, classes = load(args.features, args.labels)
    cid = {c: i for i, c in enumerate(classes)}
    ye = np.asarray(ef.label_type.map(cid), dtype=int)
    Xe = prep_ent(ef)
    Z = embed(Xe)
    K = len(classes)
    rare = [cid[c] for c in RARE if c in cid]
    fracs = [float(x) for x in args.fractions.split(",")]

    fold_of = np.zeros(len(ef), int)
    for k, (_, te) in enumerate(StratifiedGroupKFold(args.folds, shuffle=True, random_state=0).split(Xe, ye, groups=ef.entity)):
        fold_of[te] = k
    folds = [(np.where(fold_of != k)[0], np.where(fold_of == k)[0]) for k in range(args.folds)]

    # верхняя граница: все метки обучающей части
    p_full = np.zeros(len(ef), int)
    for k, (tr, te) in enumerate(folds):
        p_full[te] = fit_predict(Xe.iloc[tr], ye[tr], Xe.iloc[te], k, K)[0]
    full_f1 = float(f1_score(ye, p_full, average="macro", labels=range(K), zero_division=0))
    print("full", round(full_f1, 4), flush=True)

    rows = []
    for strategy in args.strategies.split(","):
        for seed in range(args.seeds):
            t0 = time.time()
            rng = np.random.default_rng(seed)
            preds = {f: np.zeros(len(ef), int) for f in fracs}
            found = {f: np.zeros(K, int) for f in fracs}
            n_sel = {f: 0 for f in fracs}
            for k, (tr, te) in enumerate(folds):
                budgets = [max(K, int(round(f * len(tr)))) for f in fracs]
                res = run_fold(strategy, tr, te, Xe, Z, ye, budgets, K, seed * 100 + k, rng)
                for f, b in zip(fracs, budgets):
                    p, sel = res[b]
                    preds[f][te] = p
                    found[f] += np.bincount(ye[sel], minlength=K)
                    n_sel[f] += len(sel)
            for f in fracs:
                pc = f1_score(ye, preds[f], average=None, labels=range(K), zero_division=0)
                rows.append({"strategy": strategy, "seed": seed, "fraction": f, "n_labeled_per_fold": n_sel[f] // args.folds,
                             "macro_f1": round(float(pc.mean()), 4), "share_of_full": round(float(pc.mean() / full_f1), 4),
                             "rare_f1": round(float(pc[rare].mean()), 4),
                             "classes_seen_per_fold": round(float((found[f] > 0).sum()), 1),
                             **{f"f1_{c}": round(float(pc[cid[c]]), 4) for c in classes},
                             **{f"labeled_{c}": int(found[f][cid[c]]) // args.folds for c in classes}})
                print({k: rows[-1][k] for k in ["strategy", "seed", "fraction", "n_labeled_per_fold", "macro_f1", "rare_f1"]},
                      flush=True)
            print(strategy, seed, f"{time.time() - t0:.0f} s", flush=True)
            pd.DataFrame(rows).to_csv(f"{args.out}/e10_curves.csv", index=False)

    df = pd.DataFrame(rows)
    agg = df.groupby(["strategy", "fraction"]).agg(
        n_labeled=("n_labeled_per_fold", "first"), macro_f1=("macro_f1", "mean"), macro_f1_std=("macro_f1", "std"),
        share_of_full=("share_of_full", "mean"), rare_f1=("rare_f1", "mean"),
        **{f"labeled_{c}": (f"labeled_{c}", "mean") for c in RARE if c in cid}).round(4).reset_index()
    res = {"classes": classes, "n_entities": len(ef), "full_macro_f1": round(full_f1, 4),
           "summary": agg.to_dict(orient="records")}
    json.dump(res, open(f"{args.out}/e10_results.json", "w", encoding="utf-8"), indent=2, ensure_ascii=False)
    print(agg.to_string())


if __name__ == "__main__":
    main()
