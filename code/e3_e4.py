"""Эксперименты E3 (тип по отдельному адресу) и E4 (тип по сущности), главная гипотеза.

Вход: address_features.parquet, entity_features.parquet (features.py), labels.parquet (collect.py).
Выход в --out: e3_e4_results.json, e3_e4_report.md, confusion_*.csv, importance_*.csv

Схема:
  - метки: label_type без конфликтов (conflict = False); по --reliability можно взять только strong;
  - метка сущности = тип большинства её размеченных адресов, label_purity = доля этого типа;
  - разбиение StratifiedGroupKFold по сущностям (п. 1.6 data_schema_v1): адреса одной сущности
    только в одной выборке, иначе модель запоминает сущность, а не тип;
  - модель LightGBM с весами классов (формула 2.3); те же фолды для E3 и E4;
  - сравнение (формула 2.16, macro-F1) на двух уровнях:
      по сущностям: E3 = тип по большинству предсказаний её адресов, E4 = прямое предсказание;
      по адресам:   E3 = прямое предсказание, E4 = предсказание сущности, перенесённое на адрес.
"""
import argparse
import json
import os

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from sklearn.model_selection import StratifiedGroupKFold

DROP = {"address", "entity", "first_seen", "last_seen", "label_type", "address_type"}


def prep_addr(df):
    X = df.drop(columns=[c for c in df.columns if c in DROP]).copy()
    X["lifetime_h"] = (df["last_seen"] - df["first_seen"]) / 3600
    for t in ["p2pkh", "p2sh", "p2wpkh", "p2wsh"]:
        X["is_" + t] = (df["address_type"] == t).astype(int)
    return X.astype(float)


def prep_ent(df):
    X = df.drop(columns=[c for c in df.columns if c in DROP or c in {"n_addr_labeled_window"}]).copy()
    return X.astype(float)


def model(seed):
    return lgb.LGBMClassifier(n_estimators=300, learning_rate=0.05, num_leaves=31, class_weight="balanced",
                              subsample=0.8, subsample_freq=1, colsample_bytree=0.8, random_state=seed, verbose=-1)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--features", required=True)
    ap.add_argument("--labels", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--reliability", choices=["all", "strong"], default="all")
    ap.add_argument("--min-entities", type=int, default=20, help="минимум сущностей в классе")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--seeds", type=int, default=1, help="повторов с разными разбиениями (среднее и разброс)")
    ap.add_argument("--no-cap", action="store_true",
                    help="не ограничивать вес гигантских сущностей в E3 (по умолчанию вес адреса 1/sqrt(n))")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    lab = pd.read_parquet(args.labels, columns=["address", "label_type", "reliability", "conflict"])
    lab = lab[lab.label_type.notna() & ~lab.conflict.astype(bool)]
    if args.reliability == "strong":
        lab = lab[lab.reliability == "strong"]
    af = pd.read_parquet(f"{args.features}/address_features.parquet").merge(lab[["address", "label_type"]], on="address")
    ef = pd.read_parquet(f"{args.features}/entity_features.parquet")

    # метка сущности по большинству
    cnt = af.groupby(["entity", "label_type"]).size().rename("n").reset_index()
    tot = cnt.groupby("entity").n.transform("sum")
    cnt["purity"] = cnt.n / tot
    ent_lab = cnt.sort_values(["entity", "n"], ascending=[True, False]).drop_duplicates("entity")
    keep = ent_lab.label_type.value_counts()
    keep = set(keep[keep >= args.min_entities].index)
    ent_lab = ent_lab[ent_lab.label_type.isin(keep)]
    af = af[af.entity.isin(ent_lab.entity) & af.label_type.isin(keep)].reset_index(drop=True)
    ef = ef.merge(ent_lab[["entity", "label_type", "purity"]], on="entity").reset_index(drop=True)

    classes = sorted(keep)
    cid = {c: i for i, c in enumerate(classes)}
    ya, ye = af.label_type.map(cid).values, ef.label_type.map(cid).values
    Xa, Xe = prep_addr(af), prep_ent(ef.drop(columns=["purity"]))

    # вес адреса в E3: 1/sqrt(число размеченных адресов его сущности), чтобы гиганты не задавали облик класса
    w_addr = None if args.no_cap else 1 / np.sqrt(af.groupby("entity").address.transform("size").values)

    def run(seed):
        # фолды по сущностям; адрес наследует фолд своей сущности
        fold_of = pd.Series(-1, index=ef.entity)
        for k, (_, te) in enumerate(StratifiedGroupKFold(args.folds, shuffle=True, random_state=seed)
                                    .split(Xe, ye, groups=ef.entity)):
            fold_of.iloc[te] = k
        fa, fe = af.entity.map(fold_of).values, fold_of.values
        pa, pe = np.zeros(len(af), int), np.zeros(len(ef), int)
        imp_a, imp_e = np.zeros(Xa.shape[1]), np.zeros(Xe.shape[1])
        for k in range(args.folds):
            tr = fa != k
            m = model(seed * 100 + k).fit(Xa[tr], ya[tr], sample_weight=None if w_addr is None else w_addr[tr])
            pa[fa == k] = m.predict(Xa[fa == k])
            imp_a += m.booster_.feature_importance("gain")
            m = model(seed * 100 + k).fit(Xe[fe != k], ye[fe != k])
            pe[fe == k] = m.predict(Xe[fe == k])
            imp_e += m.booster_.feature_importance("gain")
        # E3 на уровне сущности: большинство предсказаний её адресов
        e3_ent = (pd.DataFrame({"entity": af.entity, "p": pa}).groupby("entity").p
                  .agg(lambda s: s.value_counts().index[0]))
        pe3 = ef.entity.map(e3_ent).values
        # E4 на уровне адреса: предсказание сущности
        pe4_addr = af.entity.map(pd.Series(pe, index=ef.entity)).values
        return pa, pe, pe3, pe4_addr, imp_a, imp_e

    pa, pe, pe3, pe4_addr, imp_a, imp_e = run(0)

    f1 = lambda y, p: round(f1_score(y, p, average="macro"), 4)
    res = {
        "reliability": args.reliability, "classes": classes,
        "n_addresses": len(af), "n_entities": len(ef),
        "entities_per_class": ef.label_type.value_counts().to_dict(),
        "addresses_per_class": af.label_type.value_counts().to_dict(),
        "entity_level": {"E3_macroF1": f1(ye, pe3), "E4_macroF1": f1(ye, pe)},
        "address_level": {"E3_macroF1": f1(ya, pa), "E4_macroF1": f1(ya, pe4_addr)},
        "mean_label_purity": round(float(ef.purity.mean()), 4),
    }
    # гипотеза касается сущностей из нескольких адресов: у одиночных E3 и E4 видят одно и то же
    multi = (ef.n_addr >= 2).values
    res["entity_level_multi_address"] = {"n_entities": int(multi.sum()),
                                         "E3_macroF1": f1(ye[multi], pe3[multi]), "E4_macroF1": f1(ye[multi], pe[multi])}
    am = af.entity.isin(ef.entity[multi]).values
    res["address_level_multi_address"] = {"n_addresses": int(am.sum()),
                                          "E3_macroF1": f1(ya[am], pa[am]), "E4_macroF1": f1(ya[am], pe4_addr[am])}
    res["address_weight_cap"] = not args.no_cap
    if args.seeds > 1:
        multi_a = af.entity.isin(ef.entity[multi]).values
        rep = []
        for seed in range(args.seeds):
            r = (pa, pe, pe3, pe4_addr) if seed == 0 else run(seed)[:4]
            rep.append({"E3_entity": f1(ye, r[2]), "E4_entity": f1(ye, r[1]),
                        "E3_address": f1(ya, r[0]), "E4_address": f1(ya, r[3]),
                        "E3_entity_multi": f1(ye[multi], r[2][multi]), "E4_entity_multi": f1(ye[multi], r[1][multi]),
                        "E3_address_multi": f1(ya[multi_a], r[0][multi_a]), "E4_address_multi": f1(ya[multi_a], r[3][multi_a])})
            print("seed", seed, rep[-1], flush=True)
        rdf = pd.DataFrame(rep)
        rdf.to_csv(f"{args.out}/repeats.csv", index=False)
        res["repeats"] = {"n": args.seeds, "mean": rdf.mean().round(4).to_dict(), "std": rdf.std().round(4).to_dict(),
                          "E4_better_share": {lvl: float((rdf[f"E4_{lvl}"] > rdf[f"E3_{lvl}"]).mean())
                                              for lvl in ["entity", "address", "entity_multi", "address_multi"]}}
    json.dump(res, open(f"{args.out}/e3_e4_results.json", "w", encoding="utf-8"), indent=2, ensure_ascii=False)
    for name, y, p in [("E3_entity", ye, pe3), ("E4_entity", ye, pe)]:
        pd.DataFrame(confusion_matrix(y, p, labels=range(len(classes))), index=classes, columns=classes) \
          .to_csv(f"{args.out}/confusion_{name}.csv")
    pd.Series(imp_a / args.folds, Xa.columns).sort_values(ascending=False).to_csv(f"{args.out}/importance_E3.csv")
    pd.Series(imp_e / args.folds, Xe.columns).sort_values(ascending=False).to_csv(f"{args.out}/importance_E4.csv")
    with open(f"{args.out}/e3_e4_report.md", "w", encoding="utf-8") as f:
        f.write(f"# E3 и E4 (метки: {args.reliability})\n\n```\n{json.dumps(res, indent=2, ensure_ascii=False)}\n```\n\n")
        for name, y, p in [("E3 по сущностям", ye, pe3), ("E4 по сущностям", ye, pe)]:
            f.write(f"## {name}\n\n```\n{classification_report(y, p, target_names=classes, digits=3, zero_division=0)}```\n\n")
    print(json.dumps(res, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
