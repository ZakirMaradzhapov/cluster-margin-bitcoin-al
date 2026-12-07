"""Выборка размеченных адресов для датасета из полной истории транзакций (без окна блоков).

Раньше признаки считались только по окну блоков 600000–605999, и из 4,6 млн размеченных адресов
в работу попадала малая доля. Здесь адреса берутся из всех меток, а транзакции для них потом
выкачиваются за всё время (fetch_txs.py). Окно больше не ограничивает выборку.

Вход: папка(и) с parquet-метками (labels_full_v4, labels v5 и т. п.), столбцы как у collect.py:
address, label_type, entity_name, reliability, source, conflict / strong_conflict, sanctioned.

Выход (--out):
  targets.parquet   address, label_type, licit (licit/illicit), entity (нормализованное имя или NULL),
                    entity_raw, source, sanctioned, split (train / test / holdout_addr / holdout_entity)
  targets.csv       только address (вход для fetch_txs.py), в случайном порядке: любой обрезанный сбор даёт все разбиения в нужных долях
  sample_report.md  сколько адресов и сущностей по классам и разбиениям

Три цели для модели (задача 3):
  1) licit   — законный / незаконный (LICIT_MAP ниже; sanctioned = незаконный всегда);
  2) label_type — тип сервиса (биржа, даркнет, миксер, ...);
  3) entity  — конкретная сущность (Binance, Kraken, ...), только для сущностей с ≥ --min-entity адресов.

Разбиения:
  holdout_entity — целые сущности, которых нет ни в обучении, ни в тесте (по --holdout-entities
                   на тип): проверка «новый сервис известного типа»;
  holdout_addr   — по --holdout-addr адресов каждой обучаемой сущности, не попадающие в train/test:
                   «абсолютно новые адреса» известных сущностей для проверки положительных и
                   отрицательных случаев после обучения;
  train / test   — остальное, тест — доля --test-frac (по адресам внутри сущности; для честной
                   оценки по сущностям разбиение по группам делается уже в эксперименте).

Запуск:
  python sample_addresses.py --labels ../../data/labels_full_v4 --out ds_v1
  python sample_addresses.py --labels D:/.../labels/v5 --labels ../../data/labels_full_v4 --out ds_v1 --per-entity 300
"""
import argparse
import glob
import os
import re

import duckdb

# Законность по типу сервиса. Спорные решения (вынести в текст диссертации):
#   gambling — licit: в большинстве юрисдикций и в Elliptic азартные сервисы не считаются незаконными;
#   mixer    — illicit: так в BABD-13 (Tumbler), Elliptic и у OFAC (Blender, Sinbad, Samourai — уголовное дело 2024).
LICIT_MAP = {
    "exchange": "licit", "p2p_service": "licit", "gambling": "licit", "mining": "licit",
    "service_other": "licit", "individual": "licit",
    "darknet": "illicit", "mixer": "illicit", "ransomware_scam": "illicit",
}

_SUFFIX = re.compile(r"(-cold|-old|-output|-fee|-hot|\(.*\))$", re.I)
_TLD = re.compile(r"\.(com|net|org|io|co|in|me|eu|us|cc|biz|info|ag|tm|st|pl|cz|de|ro|kr|bt|com\.br|com\.au|com\.vn|co\.uk|co\.kr|in\.th)$", re.I)


def norm_entity(name):
    """Binance.com -> binance, CrimeNetwork.cc -> crimenetwork, FoxBit.com.br-cold -> foxbit."""
    if name is None:
        return None
    s = name.strip()
    for _ in range(2):
        s = _SUFFIX.sub("", s).strip()
        s = _TLD.sub("", s)
    s = re.sub(r"[^0-9a-zA-Z]+", "", s).lower()
    if s in ("", "unlabeled", "unknown", "none"):
        return None
    return s


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--labels", action="append", required=True, help="папка с *.parquet или файл; можно несколько")
    ap.add_argument("--out", required=True)
    ap.add_argument("--per-entity", type=int, default=300, help="адресов на сущность (train+test)")
    ap.add_argument("--per-entity-rare", type=int, default=0,
                    help="адресов на сущность редких типов (--rare-types); 0 = как --per-entity")
    ap.add_argument("--rare-types", default="darknet,mining,p2p_service,ransomware_scam,mixer")
    ap.add_argument("--holdout-addr", type=int, default=30, help="новых адресов на сущность для финальной проверки")
    ap.add_argument("--holdout-entities", type=int, default=2, help="целых сущностей на тип в отложенную часть")
    ap.add_argument("--min-entity", type=int, default=200, help="минимум адресов, чтобы сущность была классом")
    ap.add_argument("--per-type-unnamed", type=int, default=3000, help="адресов без имени сущности на тип")
    ap.add_argument("--test-frac", type=float, default=0.2)
    ap.add_argument("--include-weak", action="store_true", help="брать и слабые метки (по умолчанию только strong)")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    files = []
    for p in args.labels:
        files += sorted(glob.glob(os.path.join(p, "*.parquet"))) if os.path.isdir(p) else [p]
    files = [f.replace("\\", "/") for f in files]
    con = duckdb.connect()
    con.execute(f"CREATE VIEW raw AS SELECT * FROM read_parquet({files!r}, union_by_name=true)")
    cols = {r[0] for r in con.execute("DESCRIBE raw").fetchall()}
    conflict = " OR ".join(f"coalesce({c}, false)" for c in ("conflict", "strong_conflict") if c in cols) or "false"
    rel = "true" if args.include_weak or "reliability" not in cols else "reliability = 'strong'"
    sanc = "coalesce(sanctioned, false)" if "sanctioned" in cols else "false"
    src = "source" if "source" in cols else "'?'"
    # приоритет — порядок папок в --labels (первая важнее), а не алфавит путей
    prio = "CASE " + " ".join(f"WHEN filename = '{f}' THEN {i}" for i, f in enumerate(files)) + " END"
    # одна строка на адрес: если адрес встречается в нескольких папках, берём первую по порядку --labels
    con.execute(f"""
      CREATE TABLE lab AS
      SELECT address, label_type, entity_name AS entity_raw,
             {src} AS source, {sanc} AS sanctioned
      FROM (SELECT *, row_number() OVER (PARTITION BY address ORDER BY {prio}) rn
            FROM read_parquet({files!r}, union_by_name=true, filename=true)
            WHERE ({rel}) AND NOT ({conflict}) AND (label_type IS NOT NULL OR {sanc}))
      WHERE rn = 1""")
    # нормализация имён по списку различных имён (их сотни, адресов миллионы)
    names = [r[0] for r in con.execute("SELECT DISTINCT entity_raw FROM lab WHERE entity_raw IS NOT NULL").fetchall()]
    import pandas as pd
    con.register("emap_df", pd.DataFrame({"entity_raw": names, "entity": [norm_entity(n) for n in names]}))
    con.execute("CREATE TABLE lab2 AS SELECT l.*, m.entity FROM lab l LEFT JOIN emap_df m USING (entity_raw)")
    con.execute("DROP TABLE lab")
    con.execute("ALTER TABLE lab2 RENAME TO lab")
    lm = " ".join(f"WHEN '{k}' THEN '{v}'" for k, v in LICIT_MAP.items())
    con.execute(f"ALTER TABLE lab ADD COLUMN licit VARCHAR")
    con.execute(f"UPDATE lab SET licit = CASE WHEN sanctioned THEN 'illicit' ELSE CASE label_type {lm} END END")
    # сущность — класс, только если у неё достаточно адресов; одна сущность = один тип (берём самый частый)
    con.execute(f"""
      CREATE TABLE ent AS
      SELECT entity, arg_max(label_type, n) label_type, sum(n) n
      FROM (SELECT entity, label_type, count(*) n FROM lab WHERE entity IS NOT NULL GROUP BY ALL)
      GROUP BY entity""")
    con.execute(f"""
      CREATE TABLE ent_split AS
      WITH e AS (SELECT *, n >= {args.min_entity} big,
                        row_number() OVER (PARTITION BY label_type, n >= {args.min_entity}
                                           ORDER BY hash(entity || '{args.seed}')) rn,
                        count(*) OVER (PARTITION BY label_type, n >= {args.min_entity}) c
                 FROM ent)
      -- целиком откладываем не больше четверти сущностей типа, чтобы в обучении остались примеры
      SELECT entity, label_type, n,
             CASE WHEN big AND rn <= least({args.holdout_entities}, c // 4) THEN 'holdout_entity'
                  WHEN big THEN 'class' ELSE 'small' END AS role
      FROM e""")
    k, h = args.per_entity, args.holdout_addr
    kr = args.per_entity_rare or k
    rare = ", ".join(f"'{t.strip()}'" for t in args.rare_types.split(",") if t.strip())
    con.execute(f"""
      CREATE TABLE picked AS
      WITH r AS (
        SELECT l.*, coalesce(e.role, 'unnamed') AS role,
               row_number() OVER (PARTITION BY coalesce(l.entity, '~' || l.label_type) ORDER BY hash(l.address || '{args.seed}')) rk,
               (hash(l.address || 't{args.seed}') % 1000000) / 1e6 u,
               CASE WHEN l.label_type IN ({rare}) THEN {kr} ELSE {k} END h_cap
        FROM lab l LEFT JOIN ent_split e USING (entity))
      SELECT address, label_type, licit, CASE WHEN role IN ('class', 'holdout_entity') THEN entity END AS entity,
             entity_raw, source, sanctioned, role,
             CASE WHEN role = 'holdout_entity' THEN 'holdout_entity'
                  WHEN role = 'class' AND rk <= {h} THEN 'holdout_addr'
                  WHEN u < {args.test_frac} THEN 'test' ELSE 'train' END AS split
      FROM r
      WHERE (role = 'class' AND rk <= h_cap + {h})
         OR (role = 'holdout_entity' AND rk <= {h * 3})
         OR (role = 'small' AND rk <= 50)
         OR (role = 'unnamed' AND rk <= {args.per_type_unnamed})""")
    out = args.out.replace("\\", "/")
    con.execute(f"COPY (SELECT * EXCLUDE (role) FROM picked) TO '{out}/targets.parquet' (FORMAT parquet)")
    con.execute(f"""COPY (SELECT address FROM picked ORDER BY hash(address || 'order'))
                    TO '{out}/targets.csv' (HEADER true)""")

    rep = ["# Выборка адресов для датасета из транзакций", "",
           f"Метки: {', '.join(args.labels)}. Параметры: на сущность {k} (редкие типы {kr}) + {h} отложенных, "
           f"минимум для класса-сущности {args.min_entity}, целых сущностей в отложенную часть "
           f"{args.holdout_entities} на тип, без имени до {args.per_type_unnamed} на тип, seed {args.seed}.", "",
           f"Всего адресов в метках после фильтра: {con.execute('SELECT count(*) FROM lab').fetchone()[0]:,}; "
           f"в выборке: {con.execute('SELECT count(*) FROM picked').fetchone()[0]:,}.", "",
           "## По типам и разбиениям", "",
           con.execute("""PIVOT (SELECT label_type, split FROM picked) ON split USING count(*)
                          GROUP BY label_type ORDER BY label_type""").df().to_markdown(index=False), "",
           "## Законность", "",
           con.execute("SELECT licit, count(*) n FROM picked GROUP BY 1").df().to_markdown(index=False), "",
           "## Сущности-классы (задача «какая именно сущность»)", "",
           con.execute("""SELECT label_type, count(DISTINCT entity) FILTER (WHERE role='class') "сущностей-классов",
                                 count(DISTINCT entity) FILTER (WHERE role='holdout_entity') "отложено целиком"
                          FROM picked GROUP BY 1 ORDER BY 1""").df().to_markdown(index=False), "",
           "Отложенные целиком сущности: " + ", ".join(
               r[0] + f" ({r[1]})" for r in con.execute(
                   "SELECT entity, label_type FROM ent_split WHERE role='holdout_entity' ORDER BY 2").fetchall()), ""]
    open(os.path.join(args.out, "sample_report.md"), "w", encoding="utf-8").write("\n".join(rep))
    print("\n".join(rep))


if __name__ == "__main__":
    main()
