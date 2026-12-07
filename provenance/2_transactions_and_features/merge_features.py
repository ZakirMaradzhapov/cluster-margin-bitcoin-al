"""Объединение признаков из нескольких сборов (ноутбук + облако) в один датасет с общим разбиением.

Сборы шли по разным выборкам (ноутбук: метки v5+v4, облако: v4), поэтому у них могут отличаться метки и
разбиения. Правила:
  * первая пара --run главная: её метки и роль сущности (class / holdout_entity) важнее;
  * адрес, встреченный в нескольких сборах, берётся из первого по порядку --run;
  * сущность, отложенная целиком в главном сборе, отложена целиком везде (иначе утечка в обучение);
  * сущность, отложенная только во втором сборе, но обучаемая в главном, возвращается в train/test
    (доля --test-frac по хешу адреса);
  * сущности, которых в главной выборке нет, сохраняют разбиение своего сбора.

Запуск:
  python merge_features.py --run laptop/address_features.parquet laptop/targets.parquet \
                           --run cloud/address_features.parquet cloud/targets.parquet --out merged
"""
import argparse
import os

import duckdb


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", nargs=2, action="append", required=True, metavar=("FEATURES", "TARGETS"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--test-frac", type=float, default=0.2)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    con = duckdb.connect()
    parts = []
    for i, (f, t) in enumerate(args.run):
        con.execute(f"CREATE TABLE f{i} AS SELECT *, {i} AS run FROM read_parquet('{f}')")
        con.execute(f"CREATE TABLE t{i} AS SELECT * FROM read_parquet('{t}')")
        parts.append(f"SELECT * FROM f{i}")
    con.execute(f"""CREATE TABLE allf AS SELECT * FROM ({' UNION ALL BY NAME '.join(parts)})
                    QUALIFY row_number() OVER (PARTITION BY address ORDER BY run) = 1""")
    # роль сущности в главной выборке
    con.execute("""CREATE TABLE main_role AS
                   SELECT entity, bool_or(split = 'holdout_entity') AS held FROM t0
                   WHERE entity IS NOT NULL GROUP BY entity""")
    tf, seed = args.test_frac, args.seed
    con.execute(f"""
      CREATE TABLE merged AS
      SELECT a.* EXCLUDE (split), a.split AS split_orig,
             CASE
               WHEN m.held THEN 'holdout_entity'
               WHEN a.split = 'holdout_entity' AND m.held = false
                    THEN CASE WHEN (hash(a.address || 't{seed}') % 1000000) / 1e6 < {tf} THEN 'test' ELSE 'train' END
               ELSE a.split
             END AS split
      FROM allf a LEFT JOIN main_role m USING (entity)""")
    out = args.out.replace("\\", "/")
    con.execute(f"COPY (SELECT * FROM merged) TO '{out}/address_features.parquet' (FORMAT parquet)")
    q = lambda s: con.execute(s).df().to_markdown(index=False)
    n_both = con.execute("""SELECT count(*) FROM (SELECT address FROM f0 INTERSECT SELECT address FROM f1)""").fetchone()[0] \
        if len(args.run) > 1 else 0
    rep = ["# Объединённый датасет признаков", "",
           "Сборы (первый главный): " + "; ".join(f for f, _ in args.run), "",
           f"Адресов: {con.execute('SELECT count(*) FROM merged').fetchone()[0]:,}; встречено в двух сборах: {n_both:,}.", "",
           "## По сборам", "", q("SELECT run, count(*) n FROM merged GROUP BY 1 ORDER BY 1"), "",
           "## Разбиения по типам", "",
           q("PIVOT (SELECT coalesce(label_type, '(только санкции)') label_type, split FROM merged) "
             "ON split USING count(*) GROUP BY label_type ORDER BY label_type"), "",
           "## Законность", "", q("SELECT licit, split, count(*) n FROM merged GROUP BY ALL ORDER BY ALL"), "",
           "## Сущности", "",
           q("""SELECT label_type, count(DISTINCT entity) FILTER (WHERE split <> 'holdout_entity') "обучаемых",
                       count(DISTINCT entity) FILTER (WHERE split = 'holdout_entity') "отложено целиком"
                FROM merged WHERE entity IS NOT NULL GROUP BY 1 ORDER BY 1"""), "",
           "Разбиение изменено при объединении: " + q(
               "SELECT split_orig, split, count(*) n FROM merged WHERE split_orig <> split GROUP BY ALL"), "",
           "Проверка утечки (сущности и в обучении, и отложенные целиком, должно быть 0): " + str(con.execute(
               """SELECT count(*) FROM (SELECT entity FROM merged WHERE entity IS NOT NULL GROUP BY entity
                  HAVING bool_or(split = 'holdout_entity') AND bool_or(split <> 'holdout_entity'))""").fetchone()[0]),
           ""]
    open(os.path.join(args.out, "merge_report.md"), "w", encoding="utf-8").write("\n".join(rep))
    print("\n".join(rep))


if __name__ == "__main__":
    main()
