"""Список адресов, которые ещё не скачаны: адреса выборки минус адреса из уже готовых сборов.

  python make_todo.py --targets tx_v4/targets.parquet --done tx_v3/raw --done done_addresses.csv --out tx_v4/todo.csv

--done: папка с частями (part_*/addr_stats.csv, берутся адреса без ошибки) или CSV/parquet со столбцом address.
Порядок случайный, но детерминированный (hash), поэтому любой обрезанный сбор даёт все типы и разбиения.
Список строится один раз на весь дособор: части нумеруются по нему, и ночи продолжают с готовых частей.
"""
import argparse
import glob
import os

import duckdb


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--targets", required=True)
    ap.add_argument("--done", action="append", default=[])
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    con = duckdb.connect()
    con.execute("CREATE TABLE done (address VARCHAR)")
    for d in args.done:
        d = d.replace("\\", "/")
        if os.path.isdir(d):
            fs = [f.replace("\\", "/") for f in glob.glob(os.path.join(d, "*", "addr_stats.csv"))
                  if not os.path.dirname(f).endswith(".part")]
            if fs:
                con.execute(f"""INSERT INTO done SELECT address FROM read_csv({fs!r}, all_varchar=true, header=true)
                                WHERE coalesce(error, '') = ''""")
        elif d.endswith(".parquet"):
            con.execute(f"INSERT INTO done SELECT address FROM read_parquet('{d}')")
        else:
            con.execute(f"INSERT INTO done SELECT address FROM read_csv('{d}', all_varchar=true, header=true)")
    t = args.targets.replace("\\", "/")
    out = args.out.replace("\\", "/")
    con.execute(f"""COPY (SELECT address FROM read_parquet('{t}')
                          WHERE address NOT IN (SELECT address FROM done)
                          ORDER BY hash(address || 'order')) TO '{out}' (HEADER true)""")
    n_t = con.execute(f"SELECT count(*) FROM read_parquet('{t}')").fetchone()[0]
    n_o = con.execute(f"SELECT count(*) FROM read_csv('{out}')").fetchone()[0]
    print(f"в выборке {n_t:,}, уже скачано {n_t - n_o:,}, осталось скачать {n_o:,} -> {args.out}")


if __name__ == "__main__":
    main()
