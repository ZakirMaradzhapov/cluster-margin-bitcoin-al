"""Новые признаки адреса из сырых транзакций (raw/part_*/{addr_stats,txs,inputs,outputs}).
Отпечаток кошелька (по транзакциям, где адрес тратит — их собрал кошелёк владельца):
  locktime (0 / около высоты блока — anti-fee-sniping / прочее), версия, RBF, число входов/выходов,
  типы скриптов выходов, позиция сдачи, выходы по возрастанию суммы (BIP69), целая ставка комиссии,
  круглые суммы платежей, смешанные типы входов.
Поступления: позиция выхода адреса, число выходов у плательщика, число значащих цифр сумм,
  асимметрия и эксцесс сумм и интервалов (Lin 2019).
Контрагенты (по меткам, без самого адреса и без адресов из того же входа): доли суммы,
  полученной от / отправленной сервисам каждого типа.
Выход: parquet по адресам."""
import sys, os, glob, numpy as np, pandas as pd
def skew(x):
    x = np.asarray(x, float); s = x.std()
    return float(((x - x.mean()) ** 3).mean() / s ** 3) if s > 0 else 0.0
def kurtosis(x):
    x = np.asarray(x, float); s = x.std()
    return float(((x - x.mean()) ** 4).mean() / s ** 4 - 3) if s > 0 else 0.0
TYPES = ["exchange", "gambling", "mining", "mixer", "p2p_service", "darknet", "ransomware_scam", "service_other", "individual"]
OTYPES = ["pubkeyhash", "scripthash", "witness_v0_keyhash", "witness_v0_scripthash", "witness_v1_taproot"]

def sigdig(v):
    v = np.asarray(v, np.int64); v = v[v > 0]
    if not len(v): return np.nan
    s = np.array([len(str(x).rstrip("0")) for x in v]); return float(np.median(s))

def part_feats(p, lab):
    st = pd.read_csv(f"{p}/addr_stats.csv", usecols=["address"])
    S = dict(dtype={"tx": str, "addr": str, "prev_tx": str, "spent_by": str, "type": str}, keep_default_na=False, na_values={"value": [""]})
    tx = pd.read_csv(f"{p}/txs.csv.gz", dtype={"tx": str}, keep_default_na=False); ins = pd.read_csv(f"{p}/inputs.csv.gz", **S); outs = pd.read_csv(f"{p}/outputs.csv.gz", **S)
    tx = tx.drop_duplicates("tx").set_index("tx")
    ins = ins[ins.tx.isin(tx.index)]; outs = outs[outs.tx.isin(tx.index)]
    ins_by = dict(tuple(ins.groupby("tx"))); outs_by = dict(tuple(outs.groupby("tx")))
    tgt = set(st.address)
    spend = ins[ins.addr.isin(tgt)][["tx", "addr"]].drop_duplicates()
    recv = outs[outs.addr.isin(tgt)][["tx", "addr", "n", "value"]]
    rows = {}
    for a, g in spend.groupby("addr"):
        r = {}; T = tx.loc[g.tx.values]
        h, lt = T.height.values, T.lock_time.values
        r["fp_n_spend"] = len(T)
        r["fp_lt_zero"] = float((lt == 0).mean())
        r["fp_lt_height"] = float(((lt > 0) & (np.abs(h - lt) <= 200)).mean())
        r["fp_version2"] = float((T.version.values == 2).mean())
        r["fp_rbf"] = float(T.rbf.values.mean())
        r["fp_out1"] = float((T.n_out.values == 1).mean()); r["fp_out2"] = float((T.n_out.values == 2).mean())
        r["fp_in1"] = float((T.n_in.values == 1).mean())
        fr = T.fee.values / np.maximum(T.vsize.values, 1)
        r["fp_feerate_int"] = float((np.abs(fr - np.round(fr)) < 0.02).mean()); r["fp_fee_round"] = float((T.fee.values % 1000 == 0).mean())
        r["fp_size_per_in"] = float(np.median(T.vsize.values / np.maximum(T.n_in.values, 1)))
        ot = {k: 0 for k in OTYPES}; n_o = 0; chg_last = chg_first = chg_n = 0; bip = bipn = 0; mixed = 0; payround = []; cp = {t: 0.0 for t in TYPES}; cp_tot = 0.0
        for t in g.tx.values:
            I, O = ins_by.get(t), outs_by.get(t)
            if O is None or I is None: continue
            O = O.sort_values("n"); itypes = set(I.type); ia = set(I.addr)
            mixed += len(itypes) > 1
            for ty in O.type: 
                if ty in ot: ot[ty] += 1
            n_o += len(O)
            v = O.value.values
            if len(O) >= 2:
                bipn += 1; bip += bool(np.all(np.diff(v) >= 0))
                # сдача: выход обратно на адрес входа, иначе выход того же типа, что входы (если такой один)
                ch = np.where(O.addr.isin(ia).values)[0]
                if not len(ch):
                    same = np.where(O.type.isin(itypes).values)[0]
                    ch = same if len(same) == 1 else []
                if len(ch):
                    chg_n += 1; chg_last += ch[0] == len(O) - 1; chg_first += ch[0] == 0
                pay = [x for i, x in enumerate(v) if i not in set(ch)]
            else:
                pay = list(v)
            payround += [x % 100000 == 0 for x in pay]
            for ad, val in zip(O.addr.values, v):
                if ad in ia: continue
                cp_tot += val; ty = lab.get(ad)
                if ty in cp: cp[ty] += val
        for k in OTYPES: r["fp_out_" + k] = ot[k] / n_o if n_o else np.nan
        r["fp_bip69"] = bip / bipn if bipn else np.nan
        r["fp_change_found"] = chg_n / bipn if bipn else np.nan
        r["fp_change_last"] = chg_last / chg_n if chg_n else np.nan; r["fp_change_first"] = chg_first / chg_n if chg_n else np.nan
        r["fp_mixed_in"] = mixed / len(T); r["fp_pay_round"] = float(np.mean(payround)) if payround else np.nan
        for k in TYPES: r["cp_to_" + k] = cp[k] / cp_tot if cp_tot else np.nan
        r["cp_to_labeled"] = sum(cp.values()) / cp_tot if cp_tot else np.nan
        rows[a] = r
    for a, g in recv.groupby("addr"):
        r = rows.setdefault(a, {}); T = tx.loc[g.tx.drop_duplicates().values]
        no = T.n_out.values
        r["rv_n"] = len(g); r["rv_payer_out2"] = float((no == 2).mean()); r["rv_payer_in1"] = float((T.n_in.values == 1).mean())
        r["rv_payer_rbf"] = float(T.rbf.values.mean())
        pos = g.n.values; nn = tx.loc[g.tx.values].n_out.values
        r["rv_pos_last"] = float((pos == nn - 1).mean()) if len(pos) else np.nan; r["rv_pos_first"] = float((pos == 0).mean())
        r["rv_sigdig"] = sigdig(g.value.values)
        lv = np.log10(g.value.values.astype(float) + 1)
        r["rv_val_skew"] = float(skew(lv)) if len(lv) > 2 else np.nan; r["rv_val_kurt"] = float(kurtosis(lv)) if len(lv) > 3 else np.nan
        tm = np.sort(tx.loc[g.tx.drop_duplicates().values].time.values.astype(float))
        gp = np.log10(np.diff(tm) + 1)
        r["rv_gap_skew"] = float(skew(gp)) if len(gp) > 2 else np.nan; r["rv_gap_kurt"] = float(kurtosis(gp)) if len(gp) > 3 else np.nan
        cp = {t: 0.0 for t in TYPES}; tot = 0.0
        for t in g.tx.drop_duplicates().values:
            I = ins_by.get(t)
            if I is None: continue
            for ad, val in zip(I.addr.values, I.value.values):
                if ad == a: continue
                tot += val; ty = lab.get(ad)
                if ty in cp: cp[ty] += val
        for k in TYPES: r["cp_from_" + k] = cp[k] / tot if tot else np.nan
        r["cp_from_labeled"] = sum(cp.values()) / tot if tot else np.nan
    df = pd.DataFrame.from_dict(rows, orient="index"); df.index.name = "address"
    return df.reset_index()

if __name__ == "__main__":
    raw, out, labp = sys.argv[1], sys.argv[2], sys.argv[3]
    i0, step = int(sys.argv[4]), int(sys.argv[5])
    if labp.endswith(".csv.gz"):
        L = pd.read_csv(labp, dtype=str)
    else:
        L = pd.read_parquet(labp, columns=["address", "label_type", "reliability", "conflict"])
        L = L[(L.reliability == "strong") & ~L.conflict.astype(bool)]
    lab = dict(zip(L.address.astype(str), L.label_type.astype(str))); del L
    parts = sorted(glob.glob(f"{raw}/part_*")) + sorted(glob.glob(f"{raw}/retry*"))
    res = []
    for k, p in enumerate(parts[i0::step]):
        try: res.append(part_feats(p, lab))
        except Exception as e: print("ERR", p, e, flush=True)
        if k % 100 == 0: print(i0, k, flush=True)
    R = pd.concat(res)
    R.to_csv(out, index=False) if out.endswith(".csv") else R.to_parquet(out, index=False)
