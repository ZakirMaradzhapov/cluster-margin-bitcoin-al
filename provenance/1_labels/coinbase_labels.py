"""Получатели coinbase в окне блоков -> data/raw/mining_pools/coinbase_window.csv (для источника mining_pools).

python coinbase_labels.py --blocks blocks_out --out data/raw/mining_pools/coinbase_window.csv
Вход: части prep_blocks.py (txs_*.csv.gz с is_coinbase, outputs_*.csv.gz). Выход: tx, height, time, addr, value
для каждого выхода coinbase-транзакции. Выход coinbase получает тот, кто нашёл блок: пул или соло-майнер.
"""
import argparse
import os

import duckdb


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--blocks", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    b = a.blocks
    duckdb.execute(f"""COPY (
        SELECT t.tx, t.height, t.time, o.addr, o.value
        FROM read_csv_auto('{b}/txs_*.csv.gz') t
        JOIN read_csv('{b}/outputs_*.csv.gz', header=true, columns={{'tx':'VARCHAR','n':'INTEGER','addr':'VARCHAR',
             'value':'BIGINT','type':'VARCHAR','spent_by':'VARCHAR'}}) o USING (tx)
        WHERE t.is_coinbase = 1 ORDER BY t.height, o.n) TO '{a.out}' (HEADER)""")
    print("готово:", a.out)


if __name__ == "__main__":
    main()
