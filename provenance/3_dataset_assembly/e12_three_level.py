"""E12: трёхуровневая оценка сущности (кошелька) с откалиброванной уверенностью и проверкой на новых адресах.

Уровни (признаки сущности как в E4; LightGBM с reg_lambda = 1, чтобы не было расхождения, как в E6):
  L1  законный / незаконный: незаконный = даркнет, миксер, вымогатели/мошенники или адрес из санкционного списка OFAC.
      P(незаконный) = сумма откалиброванных вероятностей незаконных типов L2 (уровни согласованы);
      адрес из списка OFAC получает 100 % без модели. Отдельная бинарная модель (L1direct) — для сравнения;
  L2  тип: биржа, азартные игры, майнинг, миксер, P2P, даркнет, вымогатели/мошенники, прочие сервисы;
  L3  конкретная сущность (Binance, Kraken, ...): имена, у которых в обучении ≥ --min-name-entities сущностей,
      плюс класс «другая», куда идут остальные имена и сущности без имени. Ответ «сущность не определена»,
      если модель выбрала «другую», уверенность ниже порога, тип имени не совпал с ответом L2 или объект
      «новый» (расстояние до ближайшей сущности обучения в пространстве квантилей признаков больше 95-го
      процентиля таких расстояний внутри обучения).

Процент уверенности. Вероятности LightGBM с весами классов смещены, поэтому они калибруются масштабированием
(логиты / T + сдвиг класса, параметры подбираются по логарифмической потере на вероятностях вне обучения
5 фолдов). После калибровки «уверенность 90 %» значит, что среди таких ответов верны около 90 %; это
проверяется на новых адресах (ECE, диаграммы надёжности).

Новые адреса. До обучения из данных убираются сущности, которые модель не увидит ни в обучении, ни в
проверке по фолдам:
  - «новые во времени»: первая транзакция после --cutoff (последняя неделя окна);
  - «новые сервисы»: все сущности примерно 20 % имён (по каждому типу), то есть сервисы, которых модель не знает.
На них финальная модель (обученная на всех остальных сущностях) проверяется один раз. Положительные и
отрицательные случаи: незаконные найдены / законные не помечены (L1), имя известного сервиса найдено,
для незнакомого сервиса модель отвечает «не определена» (L3).

Выход в --out: e12_results.json, e12_report.md, new_predictions.parquet, cases.csv, oof.parquet,
reliability.csv, models/ (модели и калибровка для predict_three_level.py), fig_reliability.png
"""
import argparse
import json
import os
import sys

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import log_softmax, softmax
from sklearn.metrics import (accuracy_score, average_precision_score, brier_score_loss, f1_score,
                             precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import QuantileTransformer

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from names import norm_name  # noqa: E402

ILLICIT = {"darknet", "mixer", "ransomware_scam"}
TYPE_RU = {"exchange": "биржа", "gambling": "азартные игры", "mining": "майнинг", "mixer": "миксер",
           "p2p_service": "P2P", "darknet": "даркнет", "ransomware_scam": "вымогатели/мошенники",
           "service_other": "прочие сервисы"}
OTHER = "__other__"
ERA = {"segwit_share", "share_segwit_addr", "is_p2wpkh", "is_p2wsh", "is_p2tr", "fee_rate_med", "fee_rate_std",
       "v2_share", "rbf_share", "locktime_share"}
DROP_ENT = {"entity", "n_addr_labeled_window", "first_seen", "last_seen"}


def lgb_model(n_classes, seed):
    return lgb.LGBMClassifier(n_estimators=300, learning_rate=0.05, num_leaves=31, min_child_samples=10,
                              reg_lambda=1.0, class_weight="balanced", subsample=0.8, subsample_freq=1,
                              colsample_bytree=0.8, random_state=seed, verbose=-1, n_jobs=4)


def feats(ef):
    # служебные столбцы сборки (run, run_1, split_orig, split_orig_1, …) в признаки не входят
    return ef[[c for c in ef.columns if c not in DROP_ENT and not c.startswith(("y_", "run", "split")) and c not in
               {"name", "name_raw", "split", "rep_address", "type", "sanctioned", "n_lab", "grp", "address",
                "address_type", "licit", "entity_raw", "source", "label_type", "run", "split_orig"}]].astype(float)


# ---------- калибровка: логиты / T + b ----------
def fit_calibration(logp, y, k):
    y = np.asarray(y); ar = np.arange(len(y))
    logp = np.asarray(logp, np.float64)

    def nll(p):   # логарифмическая потеря и её градиент по (log T, b_1..b_{k-1}); без матрицы one-hot
        T = np.exp(p[0])
        z = logp / T + np.r_[0.0, p[1:]]
        ls = log_softmax(z, axis=1)
        g = np.exp(ls)
        g[ar, y] -= 1.0
        return -ls[ar, y].mean(), np.r_[-(g * logp).sum(1).mean() / T, g[:, 1:].mean(0)]
    res = minimize(nll, np.zeros(k), jac=True, method="L-BFGS-B", bounds=[(-3, 3)] + [(None, None)] * (k - 1))
    return {"logT": float(res.x[0]), "bias": [0.0] + [float(v) for v in res.x[1:]]}


def apply_calibration(proba, cal):
    logp = np.log(np.clip(proba, 1e-12, 1))
    return softmax(logp / np.exp(cal["logT"]) + np.array(cal["bias"]), axis=1)


def ece(conf, correct, bins=10):
    edges = np.linspace(0, 1, bins + 1)
    e = 0.0
    for a, b in zip(edges[:-1], edges[1:]):
        m = (conf > a) & (conf <= b)
        if m.any():
            e += m.mean() * abs(correct[m].mean() - conf[m].mean())
    return round(float(e), 4)


def rel_table(conf, correct, level, kind, bins=10):
    edges = np.linspace(0, 1, bins + 1)
    rows = []
    for a, b in zip(edges[:-1], edges[1:]):
        m = (conf > a) & (conf <= b)
        if m.sum():
            rows.append({"level": level, "kind": kind, "bin": f"{a:.1f}–{b:.1f}", "n": int(m.sum()),
                         "mean_conf": round(float(conf[m].mean()), 4), "accuracy": round(float(correct[m].mean()), 4)})
    return rows


def threshold_for(conf, correct, target, min_n=30):
    """Наименьший порог уверенности, при котором точность среди ответов ≥ target."""
    for t in np.round(np.arange(0.30, 1.0, 0.01), 2):
        m = conf >= t
        if m.sum() >= min_n and correct[m].mean() >= target:
            return float(t)
    return None


def load(args):
    lab = pd.read_parquet(args.labels, columns=["address", "entity_name", "label_type", "sanctioned", "reliability",
                                                "conflict"])
    lab = lab[lab.label_type.notna() & ~lab.conflict.astype(bool) & (lab.reliability == "strong")]
    af = pd.read_parquet(f"{args.features}/address_features.parquet", columns=["address", "entity"])
    af = af.merge(lab, on="address")
    af["entity_name"] = af.entity_name.astype(object)
    af["name"] = af.entity_name.map(norm_name)
    ef = pd.read_parquet(f"{args.features}/entity_features.parquet")

    # тип сущности по большинству, имя по большинству именованных адресов
    cnt = af.groupby(["entity", "label_type"]).size().rename("n").reset_index()
    t = cnt.sort_values(["entity", "n"], ascending=[True, False]).drop_duplicates("entity").set_index("entity")
    nm = af[af.name.notna()].groupby(["entity", "name"]).size().rename("n").reset_index()
    nm = nm.sort_values(["entity", "n"], ascending=[True, False]).drop_duplicates("entity").set_index("entity")
    g = af.groupby("entity").agg(sanctioned=("sanctioned", "any"), rep_address=("address", "first"),
                                 n_lab=("address", "size"))
    ef = ef[ef.entity.isin(t.index)].copy()
    ef["type"] = ef.entity.map(t.label_type).astype(str)
    ef["name"] = ef.entity.map(nm.name)
    ef = ef.join(g, on="entity")
    keep = ef.type.value_counts()
    keep = set(keep[keep >= args.min_type_entities].index)
    ef = ef[ef.type.isin(keep)].reset_index(drop=True)
    # display-имя: самое частое исходное написание
    disp = af[af.name.notna()].groupby("name").entity_name.agg(lambda s: s.value_counts().index[0]).to_dict()
    name_type = ef[ef.name.notna()].groupby("name").type.agg(lambda s: s.value_counts().index[0]).to_dict()
    return ef, disp, name_type


def load_tx(path, min_type):
    """Датасет из полной истории транзакций (code/tx_dataset/features_tx.py): единица — адрес, разбиение готовое:
    train/test -> обучение, holdout_addr -> новые адреса известных сервисов, holdout_entity -> незнакомые сервисы."""
    df = pd.read_parquet(path)
    df = df[df.label_type.notna() & (df.label_type != "individual")].reset_index(drop=True)
    for t in ["p2pkh", "p2sh", "p2wpkh", "p2wsh", "p2tr"]:
        df["is_" + t] = (df.get("address_type") == t).astype(int)
    df["name"] = df["entity"].astype(object).where(df["entity"].notna(), None)   # нормализованное имя сущности
    df["entity"] = np.arange(len(df))
    df["rep_address"] = df.address
    df["n_addr"] = 1 + (df["n_cospend"] if "n_cospend" in df else 0)
    df["n_lab"] = 1
    df["type"] = df.label_type.astype(str)
    df["sanctioned"] = df.sanctioned.fillna(False).astype(bool)
    df["split"] = df.split.map({"train": "dev", "test": "dev", "holdout_addr": "new_addr",
                                "holdout_entity": "new_unseen_service"})
    keep = df[df.split == "dev"].type.value_counts()
    df = df[df.type.isin(set(keep[keep >= min_type].index))].reset_index(drop=True)
    disp = df[df.name.notna()].groupby("name").entity_raw.agg(lambda s: s.value_counts().index[0]).to_dict()
    name_type = df[df.name.notna()].groupby("name").type.agg(lambda s: s.value_counts().index[0]).to_dict()
    df = df.drop(columns=["address", "address_type", "label_type", "licit", "entity_raw", "entity_name", "source"], errors="ignore")
    return df, disp, name_type


def choose_unseen_names(ef, seed, share=0.2, max_type_share=0.25):
    rng = np.random.default_rng(seed)
    per = ef[ef.name.notna()].groupby("name").agg(n=("entity", "size"), type=("type", lambda s: s.mode()[0]))
    per = per[per.n >= 3]
    held = []
    for typ, grp in per.groupby("type"):
        tot = (ef.type == typ).sum()
        names = list(grp.index)
        rng.shuffle(names)
        quota, took = max(1, int(round(share * len(names)))), 0
        held_n = 0
        for n in names:
            if took >= quota:
                break
            if held_n + grp.n[n] > max_type_share * tot:
                continue
            held.append(n)
            held_n += grp.n[n]
            took += 1
    return sorted(held)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--features", help="папка признаков окна (features.py)")
    ap.add_argument("--labels", help="метки (collect.py) для данных окна")
    ap.add_argument("--tx-features", help="address_features.parquet из tx_dataset/features_tx.py (вместо --features)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--cutoff", default="2019-11-22", help="сущности с первой транзакцией после даты — новые")
    ap.add_argument("--min-type-entities", type=int, default=20)
    ap.add_argument("--min-name-entities", type=int, default=10)
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--l3-cap", type=int, default=0,
                    help="L3 обучается не более чем на N адресах каждого имени (0 — без ограничения; E13: после 300 рост мал)")
    ap.add_argument("--novelty-ref", type=int, default=60000, help="число опорных сущностей обучения для проверки новизны")
    ap.add_argument("--drop-era", action="store_true",
                    help="убрать признаки, зависящие от года (SegWit, Taproot, комиссия, версия и флаги транзакции)")
    args = ap.parse_args()
    os.makedirs(f"{args.out}/models", exist_ok=True)

    if args.tx_features:
        ef, disp, name_type = load_tx(args.tx_features, args.min_type_entities)
        unseen = sorted(ef[ef.split == "new_unseen_service"].name.dropna().unique())
        # 300 адресов одной сущности не должны попадать и в обучение, и в проверку фолда для L1/L2
        ef["grp"] = ef.name.where(ef.name.notna(), "u" + ef.entity.astype(str))
    else:
        ef, disp, name_type = load(args)
        unseen = choose_unseen_names(ef, args.seed)
        cutoff = pd.Timestamp(args.cutoff).timestamp()
        is_unseen = ef.name.isin(unseen)
        is_late = ef.first_seen >= cutoff
        ef["split"] = np.where(is_unseen, "new_unseen_service", np.where(is_late, "new_time", "dev"))
        ef["grp"] = "u" + ef.entity.astype(str)
    ef["y_l1"] = (ef.type.isin(ILLICIT) | ef.sanctioned).astype(int)
    types = sorted(ef.type.unique())
    ef["y_l2"] = ef.type.map({c: i for i, c in enumerate(types)})
    dev = ef[ef.split == "dev"].reset_index(drop=True)
    new = ef[ef.split != "dev"].reset_index(drop=True)
    name_counts = dev.name.value_counts()
    known = sorted(name_counts[name_counts >= args.min_name_entities].index)
    l3_classes = known + [OTHER]
    l3id = {c: i for i, c in enumerate(l3_classes)}
    to_l3 = lambda s: s.map(lambda n: l3id.get(n, l3id[OTHER]) if isinstance(n, str) else l3id[OTHER]).values
    dev["y_l3"], new["y_l3"] = to_l3(dev.name), to_l3(new.name)
    print("сущностей: dev", len(dev), "новых", len(new), new.split.value_counts().to_dict(),
          "| имён L3", len(known), "| незнакомых сервисов", len(unseen), flush=True)

    # вес сущности: гигантские сервисы (bitmex — 35 тыс. сущностей) не должны задавать облик класса
    nn = dev.name.map(dev.name.value_counts()).fillna(1).values
    w = np.ones(len(dev)) if args.tx_features else 1 / np.sqrt(nn)   # в датасете из транзакций уже ≤ 300 на сущность
    w = w / w.mean()

    Xd, Xn = feats(dev), feats(new)
    if args.drop_era:
        era = [c for c in Xd.columns if c in ERA]
        Xd, Xn = Xd.drop(columns=era), Xn.drop(columns=era)
        print("без признаков эпохи:", era, flush=True)
    levels = {"L1direct": ("y_l1", ["licit", "illicit"]), "L2": ("y_l2", types), "L3": ("y_l3", l3_classes)}
    oof, oc, cal, final_proba, oof_group = {}, {}, {}, {}, {}
    l3_keep = np.ones(len(dev), bool)
    if args.l3_cap:
        r = np.random.default_rng(args.seed).permutation(len(dev))
        order = pd.Series(dev.y_l3.values[r]).groupby(dev.y_l3.values[r]).cumcount().values
        l3_keep[r] = order < args.l3_cap
        print("L3: обучение на", int(l3_keep.sum()), "из", len(dev), "адресов (не более", args.l3_cap, "на имя)", flush=True)
    folds_unit = list(StratifiedKFold(args.folds, shuffle=True, random_state=args.seed).split(Xd, dev.y_l2))
    # L1/L2: фолды по группам (имя сервиса), L3: по единицам (имя должно встречаться и в обучении, и в проверке)
    folds_grp = (list(StratifiedGroupKFold(args.folds, shuffle=True, random_state=args.seed).split(Xd, dev.y_l2, dev.grp))
                 if args.tx_features else folds_unit)
    for lvl, (ycol, classes) in levels.items():
        y = dev[ycol].values
        P = np.zeros((len(dev), len(classes)))
        folds = folds_unit if lvl == "L3" else folds_grp
        for k, (tr, te) in enumerate(folds):
            if lvl == "L3":
                tr = tr[l3_keep[tr]]   # ограничение числа адресов на имя только для обучения; оценка — на всех
            m = lgb_model(len(classes), args.seed * 100 + k).fit(Xd.iloc[tr], y[tr], sample_weight=w[tr])
            P[np.ix_(te, m.classes_)] = m.predict_proba(Xd.iloc[te])
        oof[lvl] = P
        if folds is not folds_unit:
            # фолды по сервисам дают честную оценку на незнакомых сервисах, но калибровать по ним нельзя:
            # модель на них заметно хуже, и проценты для адресов известных сервисов станут заниженными.
            # Калибровка (и отчёт по калиброванным фолдам) — по фолдам по единицам, как у новых адресов известных сервисов
            oof_group[lvl] = P
            P = np.zeros((len(dev), len(classes)))
            for k, (tr, te) in enumerate(folds_unit):
                m = lgb_model(len(classes), args.seed * 100 + k).fit(Xd.iloc[tr], y[tr], sample_weight=w[tr])
                P[np.ix_(te, m.classes_)] = m.predict_proba(Xd.iloc[te])
            oof[lvl] = P
            folds = folds_unit
        logp = np.log(np.clip(P, 1e-12, 1))
        # калибровка для отчёта по фолдам: параметры подбираются на других фолдах (без подглядывания)
        C = np.zeros_like(P)
        for k, (tr, te) in enumerate(folds):
            C[te] = apply_calibration(P[te], fit_calibration(logp[tr], y[tr], len(classes)))
        oc[lvl] = C
        cal[lvl] = fit_calibration(logp, y, len(classes))   # итоговая калибровка — по всем вероятностям вне обучения
        km = l3_keep if lvl == "L3" else np.ones(len(dev), bool)
        m = lgb_model(len(classes), args.seed).fit(Xd[km], y[km], sample_weight=w[km])
        m.booster_.save_model(f"{args.out}/models/{lvl}.txt")
        pr = np.zeros((len(new), len(classes)))
        pr[:, m.classes_] = m.predict_proba(Xn)
        final_proba[lvl] = pr
        print(lvl, "готов, T =", round(np.exp(cal[lvl]["logT"]), 3), flush=True)
    nc = {lvl: apply_calibration(P, cal[lvl]) for lvl, P in final_proba.items()}

    # L1 по иерархии: P(незаконный) = сумма вероятностей незаконных типов L2; адрес из списка OFAC — 100 %
    ill_idx = [i for i, c in enumerate(types) if c in ILLICIT]

    def l1_from_l2(P2, sanctioned):
        p = np.clip(P2[:, ill_idx].sum(1), 0, 1)
        p = np.where(sanctioned, 1.0, p)
        return np.c_[1 - p, p]
    oof["L1"] = l1_from_l2(oof["L2"], dev.sanctioned.values)
    oc["L1"] = l1_from_l2(oc["L2"], dev.sanctioned.values)
    final_proba["L1"] = l1_from_l2(final_proba["L2"], new.sanctioned.values)
    nc["L1"] = l1_from_l2(nc["L2"], new.sanctioned.values)

    # проверка новизны: расстояние до ближайшей сущности обучения в пространстве квантилей признаков
    qt = QuantileTransformer(n_quantiles=200, output_distribution="normal", random_state=0).fit(Xd)
    Zd = np.nan_to_num(qt.transform(Xd)).astype(np.float32)
    Zn = np.nan_to_num(qt.transform(Xn)).astype(np.float32)
    # опорное множество — случайные args.novelty_ref сущностей обучения; расстояние для них — до второго соседа (без себя)
    is_ref = np.zeros(len(Zd), bool)
    is_ref[np.random.default_rng(args.seed).permutation(len(Zd))[:args.novelty_ref]] = True
    nn_ = NearestNeighbors(n_neighbors=2).fit(Zd[is_ref])
    d_dev = np.empty(len(Zd), np.float32)
    d_dev[is_ref] = nn_.kneighbors(Zd[is_ref])[0][:, 1]
    if (~is_ref).any():
        d_dev[~is_ref] = nn_.kneighbors(Zd[~is_ref], n_neighbors=1)[0][:, 0]
    d_new = nn_.kneighbors(Zn, n_neighbors=1)[0][:, 0]
    nov_thr = float(np.quantile(d_dev, 0.95))
    joblib.dump({"qt": qt, "Z": Zd[is_ref], "threshold": nov_thr}, f"{args.out}/models/novelty.joblib")

    json.dump({"levels": {"L1": ["licit", "illicit"], **{k: v[1] for k, v in levels.items()}}, "calibration": cal,
               "features": list(Xd.columns), "illicit_types": sorted(ILLICIT), "type_ru": TYPE_RU,
               "name_display": {n: disp.get(n, n) for n in known}, "name_type": {n: name_type.get(n) for n in known},
               "novelty_threshold": nov_thr},
              open(f"{args.out}/models/meta.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)

    res = {"n_dev_entities": len(dev), "n_new_entities": len(new), "new_by_split": new.split.value_counts().to_dict(),
           "cutoff": args.cutoff, "unseen_services": [disp.get(n, n) for n in unseen], "types": types,
           "l3_names": [disp.get(n, n) for n in known], "calibration": cal, "novelty_threshold": round(nov_thr, 4),
           "dev_entities_per_type": dev.type.value_counts().to_dict(),
           "new_entities_per_type": new.type.value_counts().to_dict()}
    rel_rows = []

    def l3_answer(P3, pred_type, novel, thr):
        conf, pred = P3.max(1), P3.argmax(1)
        name = np.array(l3_classes)[pred]
        nt = np.array([name_type.get(n) for n in name])
        # имя показывается, если модель уверена, тип имени совпадает с ответом L2 и объект не «новый»
        ok = (name != OTHER) & (conf >= thr) & (nt == np.array(types)[pred_type]) & ~novel
        return pred, conf, ok

    lv_y = {"L1": "y_l1", "L1direct": "y_l1", "L2": "y_l2", "L3": "y_l3"}
    thr = {}
    for lvl, ycol in lv_y.items():
        y = dev[ycol].values
        for kind, P in [("raw", oof[lvl]), ("calibrated", oc[lvl])]:
            rel_rows += rel_table(P.max(1), (P.argmax(1) == y).astype(float), lvl, f"oof_{kind}")
        conf, corr = oc[lvl].max(1), (oc[lvl].argmax(1) == y).astype(float)
        thr[lvl] = {"p95": threshold_for(conf, corr, 0.95), "p99": threshold_for(conf, corr, 0.99)}
    c3, p3 = oc["L3"].max(1), oc["L3"].argmax(1)
    ans = p3 != l3id[OTHER]
    thr["L3"]["named_p95"] = threshold_for(c3[ans], (p3 == dev.y_l3.values)[ans].astype(float), 0.95)
    thr_l3 = max(thr["L3"]["named_p95"] or 0.9, 0.5)   # имя с уверенностью ниже 50 % аналитику не показывается
    res["thresholds_from_oof"] = thr
    meta = json.load(open(f"{args.out}/models/meta.json", encoding="utf-8"))
    meta["l3_threshold"], meta["thresholds_from_oof"] = thr_l3, thr
    json.dump(meta, open(f"{args.out}/models/meta.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)

    def l1_metrics(y1, P1):
        p_ill = P1[:, 1]
        pr1 = (p_ill >= 0.5).astype(int)
        out = {}
        if 0 < y1.sum() < len(y1):
            out = {"roc_auc": round(roc_auc_score(y1, p_ill), 4), "pr_auc": round(average_precision_score(y1, p_ill), 4)}
        out.update({"precision_illicit": round(precision_score(y1, pr1, zero_division=0), 4),
                    "recall_illicit": round(recall_score(y1, pr1, zero_division=0), 4),
                    "f1_illicit": round(f1_score(y1, pr1, zero_division=0), 4),
                    "false_positive_rate": round(float(pr1[y1 == 0].mean()), 4) if (y1 == 0).any() else None,
                    "accuracy": round(accuracy_score(y1, pr1), 4), "brier": round(brier_score_loss(y1, p_ill), 4),
                    "ece": ece(P1.max(1), (P1.argmax(1) == y1).astype(float)),
                    "tp": int(((pr1 == 1) & (y1 == 1)).sum()), "fn": int(((pr1 == 0) & (y1 == 1)).sum()),
                    "fp": int(((pr1 == 1) & (y1 == 0)).sum()), "tn": int(((pr1 == 0) & (y1 == 0)).sum())})
        return out

    def metrics(df, P1, P1d, P2, P3, novel):
        y1, y2, y3 = df.y_l1.values, df.y_l2.values, df.y_l3.values
        out = {"n": len(df), "n_illicit": int(y1.sum()), "novel_share": round(float(novel.mean()), 4),
               "L1": l1_metrics(y1, P1), "L1_direct_model": l1_metrics(y1, P1d)}
        pred2 = P2.argmax(1)
        out["L2"] = {"macro_f1": round(f1_score(y2, pred2, average="macro", labels=np.unique(y2)), 4),
                     "accuracy": round(accuracy_score(y2, pred2), 4),
                     "ece": ece(P2.max(1), (pred2 == y2).astype(float)),
                     "f1_by_type": {types[c]: round(f1_score(y2 == c, pred2 == c, zero_division=0), 3) for c in np.unique(y2)},
                     "n_by_type": {types[c]: int((y2 == c).sum()) for c in np.unique(y2)}}
        for lvl, P, y in [("L1", P1, y1), ("L2", P2, y2)]:
            for tgt in ["p95", "p99"]:
                if thr[lvl][tgt]:
                    m = P.max(1) >= thr[lvl][tgt]
                    out[lvl][f"coverage_at_{tgt}"] = round(float(m.mean()), 4)
                    out[lvl][f"accuracy_at_{tgt}"] = round(float((P.argmax(1)[m] == y[m]).mean()), 4) if m.any() else None
        p3, c3, ok = l3_answer(P3, pred2, novel, thr_l3)
        kn = df.name.isin(known).values
        un = df.name.notna().values & ~kn
        l3 = {"n_known_name": int(kn.sum()), "n_unknown_name": int(un.sum())}
        if kn.any():
            top3 = np.argsort(-P3, 1)[:, :3]
            l3.update({"top1_accuracy": round(float((p3[kn] == y3[kn]).mean()), 4),
                       "top3_accuracy": round(float((top3[kn] == y3[kn, None]).any(1).mean()), 4),
                       "answered_share": round(float(ok[kn].mean()), 4),
                       "precision_when_answered": round(float((p3[kn & ok] == y3[kn & ok]).mean()), 4) if (kn & ok).any() else None,
                       "ece_known": ece(c3[kn], (p3[kn] == y3[kn]).astype(float))})
        if un.any():
            ok_nonov = (np.array(l3_classes)[p3] != OTHER) & (c3 >= thr_l3) & ~novel  # без проверки новизны — для сравнения
            l3.update({"unknown_correctly_abstained": round(float((~ok[un]).mean()), 4),
                       "unknown_wrongly_named": int(ok[un].sum()),
                       "unknown_novel_flagged": round(float(novel[un].mean()), 4)})
        out["L3"] = l3
        return out

    nov_dev = np.zeros(len(dev), bool)   # для фолдов новизна не считается (все объекты из обучения)
    nov_new = d_new > nov_thr
    if "L2" in oof_group:
        g2 = oof_group["L2"]
        y2 = dev.y_l2.values
        res["oof_dev_by_service_folds"] = {
            "L2_macro_f1": round(f1_score(y2, g2.argmax(1), average="macro"), 4),
            "L2_accuracy": round(accuracy_score(y2, g2.argmax(1)), 4),
            "L1_roc_auc_from_L2": round(roc_auc_score(dev.y_l1.values, l1_from_l2(g2, dev.sanctioned.values)[:, 1]), 4)}
    res["oof_dev"] = {"raw": metrics(dev, oof["L1"], oof["L1direct"], oof["L2"], oof["L3"], nov_dev),
                      "calibrated": metrics(dev, oc["L1"], oc["L1direct"], oc["L2"], oc["L3"], nov_dev)}
    res["new"] = {"raw_all": metrics(new, final_proba["L1"], final_proba["L1direct"], final_proba["L2"], final_proba["L3"], nov_new),
                  "calibrated_all": metrics(new, nc["L1"], nc["L1direct"], nc["L2"], nc["L3"], nov_new),
                  "calibrated_all_without_novelty_check": metrics(new, nc["L1"], nc["L1direct"], nc["L2"], nc["L3"],
                                                                  np.zeros(len(new), bool))}
    for sp in sorted(new.split.unique()):
        m = (new.split == sp).values
        res["new"][sp] = metrics(new[m], nc["L1"][m], nc["L1direct"][m], nc["L2"][m], nc["L3"][m], nov_new[m])
    for lvl, ycol in lv_y.items():
        y = new[ycol].values
        for kind, P in [("raw", final_proba[lvl]), ("calibrated", nc[lvl])]:
            rel_rows += rel_table(P.max(1), (P.argmax(1) == y).astype(float), lvl, f"new_{kind}")
        if lvl == "L1":   # для L1 удобнее диаграмма по P(незаконный)
            for kind, P in [("raw", final_proba[lvl]), ("calibrated", nc[lvl])]:
                rel_rows += [dict(r, level="L1_p_illicit") for r in rel_table(P[:, 1], y.astype(float), "L1", f"new_{kind}")]
    pd.DataFrame(rel_rows).to_csv(f"{args.out}/reliability.csv", index=False)

    # ---------- предсказания по новым адресам ----------
    p2 = nc["L2"].argmax(1)
    p3, c3, ok = l3_answer(nc["L3"], p2, nov_new, thr_l3)
    top2 = np.argsort(-nc["L2"], 1)[:, :2]
    dn = lambda n: disp.get(n, n) if isinstance(n, str) else None
    pred = pd.DataFrame({
        "entity": new.entity, "address": new.rep_address, "n_addr": new.n_addr, "n_labeled": new.n_lab, "split": new.split,
        "true_illicit": new.y_l1, "true_type": new.type, "true_name": new.name.map(dn), "true_name_known": new.name.isin(known),
        "p_illicit": nc["L1"][:, 1].round(4), "pred_illicit": (nc["L1"][:, 1] >= 0.5).astype(int),
        "p_illicit_direct": nc["L1direct"][:, 1].round(4),
        "pred_type": np.array(types)[p2], "conf_type": nc["L2"].max(1).round(4),
        "pred_type2": np.array(types)[top2[:, 1]], "conf_type2": nc["L2"][np.arange(len(new)), top2[:, 1]].round(4),
        "pred_name": [dn(l3_classes[i]) if o else None for i, o in zip(p3, ok)],
        "pred_name_raw": [dn(l3_classes[i]) for i in p3], "conf_name": c3.round(4),
        "novelty_dist": d_new.round(3), "novel": nov_new,
    })
    pred.to_parquet(f"{args.out}/new_predictions.parquet", index=False)
    pd.DataFrame({"entity": dev.entity, "y_l1": dev.y_l1, "y_l2": dev.y_l2, "y_l3": dev.y_l3,
                  "p_illicit_raw": oof["L1"][:, 1], "p_illicit_cal": oc["L1"][:, 1],
                  "pred_l2": oc["L2"].argmax(1), "conf_l2": oc["L2"].max(1),
                  "pred_l3": oc["L3"].argmax(1), "conf_l3": oc["L3"].max(1)}).to_parquet(f"{args.out}/oof.parquet", index=False)

    # ---------- положительные и отрицательные случаи ----------
    def pick(df, cond, case, n):
        d = df[cond]
        if len(d) == 0:
            return d
        d = d.sample(min(n, len(d)), random_state=args.seed).copy()
        d.insert(0, "case", case)
        return d
    P = pred
    cases = pd.concat([
        pick(P, (P.true_illicit == 1) & (P.pred_illicit == 1), "L1+ незаконная найдена", 6),
        pick(P, (P.true_illicit == 0) & (P.pred_illicit == 0), "L1− законная не помечена", 6),
        pick(P, (P.true_illicit == 0) & (P.pred_illicit == 1), "L1 ошибка: ложная тревога", 4),
        pick(P, (P.true_illicit == 1) & (P.pred_illicit == 0), "L1 ошибка: пропуск", 4),
        pick(P, P.true_name_known & (P.pred_name == P.true_name), "L3+ известный сервис узнан", 6),
        pick(P, P.true_name_known & P.pred_name.isna(), "L3 известный сервис, ответ «не определена»", 3),
        pick(P, P.true_name_known & P.pred_name.notna() & (P.pred_name != P.true_name), "L3 ошибка: чужое имя", 3),
        pick(P, P.true_name.notna() & ~P.true_name_known & P.pred_name.isna(), "L3− незнакомый сервис, ответ «не определена»", 6),
        pick(P, P.true_name.notna() & ~P.true_name_known & P.pred_name.notna(), "L3 ошибка: незнакомому сервису дано имя", 4),
    ])
    cases.to_csv(f"{args.out}/cases.csv", index=False)
    json.dump(res, open(f"{args.out}/e12_results.json", "w", encoding="utf-8"), indent=2, ensure_ascii=False, default=str)
    print(json.dumps({k: res[k] for k in ["new_by_split", "thresholds_from_oof", "novelty_threshold"]}, ensure_ascii=False, default=str))
    print(json.dumps(res["new"]["calibrated_all"], ensure_ascii=False, default=str))


if __name__ == "__main__":
    main()
