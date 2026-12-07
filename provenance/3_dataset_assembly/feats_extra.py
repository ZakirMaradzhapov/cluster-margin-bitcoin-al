"""Дополнительные признаки из тех же данных (датасет не расширяется). fs — набор букв:
t — время жизни адреса в абсолютных датах (первая/последняя транзакция);
r — отношения между имеющимися признаками;
c — каскад: вероятности типа L2 вне обучения (5 фолдов на train, модель на train для val/holdout)."""
import numpy as np, pandas as pd, os
def extra(d, X, fs):
    X = X.copy()
    eps = 1e-9
    if "t" in fs:
        X["first_seen"] = d.first_seen.astype(float); X["last_seen"] = d.last_seen.astype(float)
    if "r" in fs:
        X["r_sent_recv"] = d.sent_btc / (d.recv_btc + eps)
        X["r_mean_max"] = d.recv_mean_btc / (d.recv_max_btc + eps)
        X["r_spent_recv_n"] = d.n_spent / (d.n_recv + eps)
        X["r_win_life_tx"] = d.n_tx / (d.life_tx_count + eps)
        X["r_win_life_btc"] = d.recv_btc / (d.life_recv_btc + eps)
        X["r_snd_per_recv"] = d.n_senders / (d.n_recv + eps)
        X["r_rcp_per_spent"] = d.n_recipients / (d.n_spent + eps)
        X["r_active_life"] = d.active_days / (d.lifetime_h / 24 + 1)
        X["r_io"] = d.n_in_med / (d.n_out_med + eps)
        X["log_recv_mean"] = np.log10(d.recv_mean_btc + 1e-8)
        X["recv_mean_frac"] = (d.recv_mean_btc * 1e8).round() % 1000   # «хвост» суммы в сатоши
    if "f" in fs or "p" in fs:
        R = pd.read_parquet(os.path.join(os.path.dirname(os.path.abspath(__file__)), "raw_feats_all.parquet")).set_index("address")
        R = R.reindex(d.address.values)
        cols = [c for c in R.columns if (("f" in fs and c.startswith(("fp_", "rv_"))) or ("p" in fs and c.startswith("cp_")))]
        for c in cols: X[c] = R[c].values
    if "c" in fs:
        P = np.load(os.path.join(os.path.dirname(os.path.abspath(__file__)), "l2_cascade.npy"))
        for i in range(P.shape[1]): X[f"p_type{i}"] = P[:, i]
    return X
