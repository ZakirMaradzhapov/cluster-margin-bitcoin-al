"""E9: проверки, обещанные методикой (подраздел 2.7), на уровне сущностей.

1. Значимость E3 против E4: критерий Макнемара на одних и тех же сущностях (предсказания вне обучения,
   одно разбиение) и бутстреп-интервалы макро-F1 (1000 выборок сущностей с возвращением, 95 %).
2. Протокол разбиения: E3 при случайном разбиении адресов (StratifiedKFold, как в BABD-13) против разбиения
   по сущностям (StratifiedGroupKFold). Разница показывает, насколько завышает качество утечка через сущность.
3. Частичное обучение (E5 по таблице 2.5): доля размеченных сущностей r в обучающей части фолда;
   сравниваются обучение только на размеченных и самообучение (SelfTrainingClassifier, порог 0,95),
   которое добавляет уверенные предсказания на неразмеченных сущностях обучающей части.

Выход в --out: e9_results.json, e9_semi.csv
"""
import argparse
import json
import os

import numpy as np
import pandas as pd
from scipy.stats import chi2
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from sklearn.semi_supervised import SelfTrainingClassifier

from e3_e4 import model, prep_addr, prep_ent


def load(features, labels, min_entities=20):
    lab = pd.read_parquet(labels, columns=["address", "label_type", "reliability", "conflict"])
    lab = lab[lab.label_type.notna() & ~lab.conflict.astype(bool) & (lab.reliability == "strong")]
    af = pd.read_parquet(f"{features}/address_features.parquet").merge(lab[["address", "label_type"]], on="address")
    ef = pd.read_parquet(f"{features}/entity_features.parquet")
    cnt = af.groupby(["entity", "label_type"]).size().rename("n").reset_index()
    el = cnt.sort_values(["entity", "n"], ascending=[True, False]).drop_duplicates("entity")
    vc = el.label_type.value_counts()
    keep = set(vc[vc >= min_entities].index)
    el = el[el.label_type.isin(keep)]
    af = af[af.entity.isin(el.entity) & af.label_type.isin(keep)].reset_index(drop=True)
    ef = ef.merge(el[["entity", "label_type"]], on="entity").reset_index(drop=True)
    return af, ef, sorted(keep)


def mcnemar(y, a, b):
    n01 = int(((a == y) & (b != y)).sum())
    n10 = int(((a != y) & (b == y)).sum())
    stat = (abs(n01 - n10) - 1) ** 2 / max(n01 + n10, 1)
    return {"E3_right_E4_wrong": n01, "E3_wrong_E4_right": n10, "chi2": round(stat, 3), "p": float(chi2.sf(stat, 1))}


def boot(y, p, n=1000, seed=0):
    rng = np.random.default_rng(seed)
    v = [f1_score(y[i], p[i], average="macro") for i in (rng.integers(0, len(y), len(y)) for _ in range(n))]
    return [round(float(np.percentile(v, 2.5)), 4), round(float(np.percentile(v, 97.5)), 4)]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--features", required=True)
    ap.add_argument("--labels", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--fractions", default="0.01,0.05,0.1,0.25,0.5,1")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    af, ef, classes = load(args.features, args.labels)
    cid = {c: i for i, c in enumerate(classes)}
    ya, ye = af.label_type.map(cid).values, ef.label_type.map(cid).values
    Xa, Xe = prep_addr(af), prep_ent(ef)
    w = 1 / np.sqrt(af.groupby("entity").address.transform("size").values)
    f1 = lambda y, p: round(float(f1_score(y, p, average="macro")), 4)
    res = {"classes": classes, "n_entities": len(ef), "n_addresses": len(af)}

    # 1. E3 и E4 вне обучения на одном разбиении по сущностям
    fold_of = pd.Series(-1, index=ef.entity)
    for k, (_, te) in enumerate(StratifiedGroupKFold(args.folds, shuffle=True, random_state=0).split(Xe, ye, groups=ef.entity)):
        fold_of.iloc[te] = k
    fa, fe = af.entity.map(fold_of).values, fold_of.values
    p3, p4 = np.zeros(len(af), int), np.zeros(len(ef), int)
    for k in range(args.folds):
        p3[fa == k] = model(k).fit(Xa[fa != k], ya[fa != k], sample_weight=w[fa != k]).predict(Xa[fa == k])
        p4[fe == k] = model(k).fit(Xe[fe != k], ye[fe != k]).predict(Xe[fe == k])
    p3e = ef.entity.map(pd.DataFrame({"e": af.entity, "p": p3}).groupby("e").p.agg(lambda s: s.value_counts().index[0])).values
    res["significance"] = {"E3_entity_f1": f1(ye, p3e), "E4_entity_f1": f1(ye, p4),
                           "E3_ci95": boot(ye, p3e), "E4_ci95": boot(ye, p4), "mcnemar": mcnemar(ye, p3e, p4)}
    print(res["significance"], flush=True)

    # 2. протокол: случайное разбиение адресов против разбиения по сущностям (E3, по адресам)
    p_rand = np.zeros(len(af), int)
    for k, (tr, te) in enumerate(StratifiedKFold(args.folds, shuffle=True, random_state=0).split(Xa, ya)):
        p_rand[te] = model(k).fit(Xa.iloc[tr], ya[tr], sample_weight=w[tr]).predict(Xa.iloc[te])
    res["protocol"] = {"E3_address_random_split": f1(ya, p_rand), "E3_address_entity_split": f1(ya, p3),
                       "accuracy_random_split": round(float((p_rand == ya).mean()), 4),
                       "accuracy_entity_split": round(float((p3 == ya).mean()), 4)}
    print(res["protocol"], flush=True)

    # 3. частичное обучение на уровне сущностей (E4-модель)
    rows = []
    rng = np.random.default_rng(0)
    for r in [float(x) for x in args.fractions.split(",")]:
        p_sup, p_self = np.zeros(len(ef), int), np.zeros(len(ef), int)
        for k in range(args.folds):
            tr, te = np.where(fe != k)[0], np.where(fe == k)[0]
            # стратифицированная доля r размеченных в обучающей части, не меньше 2 сущностей на класс
            lab_idx = np.concatenate([rng.choice(idx, max(2, int(round(r * len(idx)))), replace=False)
                                      for c in range(len(classes)) for idx in [tr[ye[tr] == c]]])
            y_semi = np.full(len(tr), -1)
            pos = {j: i for i, j in enumerate(tr)}
            y_semi[[pos[j] for j in lab_idx]] = ye[lab_idx]
            p_sup[te] = model(k).fit(Xe.iloc[lab_idx], ye[lab_idx]).predict(Xe.iloc[te])
            if r < 1:
                st = SelfTrainingClassifier(model(k), threshold=0.95, max_iter=5)
                p_self[te] = st.fit(Xe.iloc[tr], y_semi).predict(Xe.iloc[te])
            else:
                p_self[te] = p_sup[te]
        rows.append({"fraction": r, "n_labeled_train": int(round(r * (fe != 0).sum())),
                     "supervised_f1": f1(ye, p_sup), "self_training_f1": f1(ye, p_self)})
        print(rows[-1], flush=True)
    pd.DataFrame(rows).to_csv(f"{args.out}/e9_semi.csv", index=False)
    res["semi_supervised"] = rows
    json.dump(res, open(f"{args.out}/e9_results.json", "w", encoding="utf-8"), indent=2, ensure_ascii=False)


if __name__ == "__main__":
    main()
