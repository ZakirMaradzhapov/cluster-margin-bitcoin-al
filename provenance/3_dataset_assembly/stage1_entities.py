"""Этап 1: адреса -> сущности (владельцы) по эвристике общих входов.

Вход: части из prep_blocks.py (inputs_*.csv.gz, outputs_*.csv.gz, txs_*.csv.gz) в --blocks.
Выход в --out:
  addr_index.parquet   address, aid (номер адреса), entity (номер сущности)
  tx_flags.parquet     tx, is_coinjoin — какие транзакции исключены из эвристики
  stage1_summary.json  размеры, число сущностей, крупнейшие кластеры

Эвристика (формула 2.4): все адреса-входы одной транзакции принадлежат одному владельцу.
Исключения: coinbase (входов нет) и транзакции, похожие на CoinJoin: не меньше 2 входов
и не меньше --cj-min-equal выходов одинаковой суммы (Wasabi, Whirlpool, JoinMarket),
иначе разные владельцы склеиваются в «суперкластер».
Связные компоненты ищутся scipy.sparse.csgraph.connected_components (то же, что union-find).
"""
import argparse
import json
import os
import time

import duckdb
import numpy as np
import scipy.sparse as sp
from scipy.sparse.csgraph import connected_components


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--blocks", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--cj-min-equal", type=int, default=3)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    t0 = time.time()
    con = duckdb.connect()
    con.execute("SET preserve_insertion_order=false")
    b = args.blocks
    con.execute(f"CREATE TABLE ins AS SELECT tx, addr FROM read_csv('{b}/inputs_*.csv.gz', header=true, "
                f"columns={{'tx':'VARCHAR','addr':'VARCHAR','value':'BIGINT','type':'VARCHAR','prev_tx':'VARCHAR','prev_pos':'INTEGER'}}) "
                f"WHERE addr IS NOT NULL AND addr <> ''")
    con.execute(f"CREATE TABLE outs AS SELECT tx, addr, value FROM read_csv('{b}/outputs_*.csv.gz', header=true, "
                f"columns={{'tx':'VARCHAR','n':'INTEGER','addr':'VARCHAR','value':'BIGINT','type':'VARCHAR','spent_by':'VARCHAR'}})")
    # CoinJoin: >=2 входов и >= N выходов с одинаковой суммой
    con.execute(f"""
        CREATE TABLE tx_flags AS
        WITH eq AS (SELECT tx, max(c) AS max_eq FROM
                      (SELECT tx, value, count(*) c FROM outs WHERE value > 0 GROUP BY tx, value) GROUP BY tx),
             ni AS (SELECT tx, count(DISTINCT addr) n_in_addr FROM ins GROUP BY tx)
        SELECT ni.tx, ni.n_in_addr, coalesce(eq.max_eq, 0) AS max_eq,
               (ni.n_in_addr >= 2 AND coalesce(eq.max_eq, 0) >= {args.cj_min_equal}) AS is_coinjoin
        FROM ni LEFT JOIN eq USING (tx)""")
    con.execute("""
        CREATE TABLE addrs AS
        SELECT addr AS address, (row_number() OVER ()) - 1 AS aid FROM
          (SELECT addr FROM ins UNION SELECT addr FROM outs WHERE addr IS NOT NULL AND addr <> '')""")
    n = con.execute("SELECT count(*) FROM addrs").fetchone()[0]
    # ребро: каждый вход транзакции -> первый (минимальный) вход той же транзакции
    edges = con.execute("""
        WITH e AS (SELECT DISTINCT i.tx, a.aid FROM ins i JOIN addrs a ON a.address = i.addr
                   JOIN tx_flags f ON f.tx = i.tx WHERE NOT f.is_coinjoin AND f.n_in_addr >= 2)
        SELECT aid, min(aid) OVER (PARTITION BY tx) AS root FROM e""").fetchnumpy()
    src, dst = edges["aid"].astype(np.int64), edges["root"].astype(np.int64)
    g = sp.coo_matrix((np.ones(len(src), dtype=np.int8), (src, dst)), shape=(n, n)).tocsr()
    k, labels = connected_components(g, directed=False)
    ent = con.from_arrow(__import__("pyarrow").table({"aid": np.arange(n), "entity": labels}))
    con.register("ent", ent)
    con.execute(f"COPY (SELECT a.address, a.aid, e.entity FROM addrs a JOIN ent e USING (aid)) "
                f"TO '{args.out}/addr_index.parquet' (FORMAT parquet)")
    con.execute(f"COPY tx_flags TO '{args.out}/tx_flags.parquet' (FORMAT parquet)")
    sizes = np.bincount(labels)
    summary = {
        "addresses": int(n), "entities": int(k),
        "entities_size_ge2": int((sizes >= 2).sum()),
        "addresses_in_multi_entities": int(sizes[sizes >= 2].sum()),
        "largest_entities": sorted(map(int, sizes), reverse=True)[:10],
        "tx_with_inputs": con.execute("SELECT count(*) FROM tx_flags").fetchone()[0],
        "coinjoin_tx": con.execute("SELECT count(*) FROM tx_flags WHERE is_coinjoin").fetchone()[0],
        "cj_min_equal": args.cj_min_equal,
        "seconds": round(time.time() - t0),
    }
    json.dump(summary, open(f"{args.out}/stage1_summary.json", "w"), indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
