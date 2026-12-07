"""Безопасная версия features_tx.py: те же признаки и тот же SQL, но с ограничением памяти и обработкой частями.

Почему отдельный скрипт. features_tx.py держит всё в DuckDB в оперативной памяти (duckdb.connect() без файла)
и не ограничивает ни память, ни потоки. На полном наборе сырых транзакций ноутбука (5,6 тыс. частей) он
30.11.2026 занял всю память, и Windows упала. Кроме того, пояс для часовых признаков брался из системы
(на ноутбуке Asia/Qyzylorda), а не задавался явно.

Что изменено (результат для адреса тот же, что у features_tx.py при том же поясе):
  * пояс задаётся явно: --tz (по умолчанию UTC), значение пишется в отчёт;
  * перед стартом проверяется свободная память; если её меньше --min-free-gb, скрипт не запускается;
  * DuckDB получает жёсткий лимит памяти (--memory-limit, по умолчанию 25 % ОЗУ, не больше 2 ГБ), --threads
    потоков (по умолчанию 2) и папку для сброса на диск; база данных хранится в файле, а не в памяти;
  * сырые части загружаются партиями по --parts-per-batch папок, признаки считаются частями по
    --chunk адресов, каждая часть пишется в свой parquet и потом склеивается;
  * между частями проверяется свободная память; если она упала ниже --min-free-gb, скрипт
    останавливается, а уже посчитанные части остаются (повторный запуск их пропускает);
  * по умолчанию не пишется cospend_edges.parquet (на ноутбуке это 1,4 ГБ); нужен — флаг --edges.

Запуск:  python features_tx_safe.py --raw tx_v4/raw --targets tx_v4/targets.parquet --out tx_v4/features_utc --tz UTC
Проверка без расчёта: добавить --dry-run (покажет число частей, адресов и выбранные лимиты).
"""
import argparse
import glob
import os
import shutil
import sys
import time

import duckdb

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from features_tx import ADDR_SQL, EXTRA_SQL  # noqa: E402  тот же SQL, что при обучении


def mem_gb():
    """(всего, свободно) в ГБ; psutil, иначе Windows API / /proc/meminfo."""
    try:
        import psutil
        v = psutil.virtual_memory()
        return v.total / 2 ** 30, v.available / 2 ** 30
    except ImportError:
        pass
    if os.name == "nt":
        import ctypes

        class MS(ctypes.Structure):
            _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                        ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                        ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                        ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                        ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]
        m = MS(); m.dwLength = ctypes.sizeof(MS)
        ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
        return m.ullTotalPhys / 2 ** 30, m.ullAvailPhys / 2 ** 30
    info = dict(line.split(":", 1) for line in open("/proc/meminfo"))
    kb = lambda k: float(info[k].split()[0])
    return kb("MemTotal") / 2 ** 20, kb("MemAvailable") / 2 ** 20


def guard(min_free, where):
    total, free = mem_gb()
    if free < min_free:
        sys.exit(f"СТОП ({where}): свободно {free:.1f} ГБ из {total:.1f} ГБ, нужно не меньше {min_free} ГБ. "
                 "Закройте программы или уменьшите --memory-limit / --chunk.")
    return free


TXS_COLS = ("{'tx':'VARCHAR','height':'INTEGER','time':'BIGINT','n_in':'INTEGER','n_out':'INTEGER','fee':'BIGINT',"
            "'size':'INTEGER','vsize':'INTEGER','version':'INTEGER','lock_time':'BIGINT','is_coinbase':'INTEGER',"
            "'is_segwit':'INTEGER','rbf':'INTEGER'}")
INS_COLS = "{'tx':'VARCHAR','addr':'VARCHAR','value':'BIGINT','type':'VARCHAR','prev_tx':'VARCHAR','prev_pos':'INTEGER'}"
OUTS_COLS = "{'tx':'VARCHAR','n':'INTEGER','addr':'VARCHAR','value':'BIGINT','type':'VARCHAR','spent_by':'VARCHAR'}"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw", required=True)
    ap.add_argument("--targets", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--tz", default="UTC", help="пояс для часовых признаков (по умолчанию UTC)")
    ap.add_argument("--memory-limit", help="лимит памяти DuckDB, например 1GB (по умолчанию 25 %% ОЗУ, не больше 2GB)")
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--min-free-gb", type=float, default=2.0, help="не начинать и остановиться, если свободно меньше")
    ap.add_argument("--parts-per-batch", type=int, default=200, help="сколько папок part_* загружать за раз")
    ap.add_argument("--chunk", type=int, default=20000, help="адресов на одну часть расчёта")
    ap.add_argument("--edges", action="store_true", help="писать cospend_edges.parquet (большой файл)")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    total, free = mem_gb()
    limit = args.memory_limit or f"{max(0.5, min(2.0, total * 0.25)):.1f}GB"
    parts = sorted(p for p in glob.glob(os.path.join(args.raw, "[pr]*[0-9]")) if os.path.isdir(p))
    print(f"ОЗУ {total:.1f} ГБ, свободно {free:.1f} ГБ; лимит DuckDB {limit}, потоков {args.threads}; "
          f"частей сырых данных {len(parts)}; пояс {args.tz}", flush=True)
    if args.dry_run:
        return
    guard(args.min_free_gb, "перед стартом")
    os.makedirs(args.out, exist_ok=True)
    out = args.out.replace("\\", "/")
    tmp = os.path.join(args.out, "_work"); os.makedirs(tmp, exist_ok=True)
    t0 = time.time()
    db = os.path.join(tmp, "work.duckdb")
    con = duckdb.connect(db)
    con.execute(f"SET memory_limit = '{limit}'")
    con.execute(f"SET threads = {args.threads}")
    con.execute(f"SET temp_directory = '{tmp.replace(chr(92), '/')}/spill'")
    con.execute("SET preserve_insertion_order = false")
    con.execute(f"SET TimeZone = '{args.tz}'")

    # 1. загрузка сырых данных партиями (однократно; при повторном запуске берётся готовая база)
    loaded = con.execute("SELECT count(*) FROM duckdb_tables() WHERE table_name = 'loaded'").fetchone()[0]
    if not loaded:
        for name, cols in (("txs_raw", TXS_COLS), ("ins_raw", INS_COLS), ("outs_raw", OUTS_COLS)):
            con.execute(f"DROP TABLE IF EXISTS {name}")
        for i in range(0, len(parts), args.parts_per_batch):
            guard(args.min_free_gb, f"загрузка, партия {i // args.parts_per_batch}")
            grp = [p.replace("\\", "/") for p in parts[i:i + args.parts_per_batch]]
            lst = lambda f: "[" + ", ".join(f"'{p}/{f}'" for p in grp) + "]"
            mk = "CREATE TABLE {t} AS " if i == 0 else "INSERT INTO {t} "
            con.execute(mk.format(t="txs_raw") + f"SELECT * FROM read_csv({lst('txs.csv.gz')}, header=true, columns={TXS_COLS})")
            con.execute(mk.format(t="ins_raw") + f"SELECT tx, addr, value, prev_tx, prev_pos FROM read_csv({lst('inputs.csv.gz')}, "
                        f"header=true, columns={INS_COLS}) WHERE addr IS NOT NULL AND addr <> ''")
            con.execute(mk.format(t="outs_raw") + f"SELECT tx, n, addr, value FROM read_csv({lst('outputs.csv.gz')}, "
                        f"header=true, columns={OUTS_COLS}) WHERE addr IS NOT NULL AND addr <> ''")
            st = [f"'{p}/addr_stats.csv'" for p in grp if os.path.exists(f"{p}/addr_stats.csv")]
            con.execute(mk.format(t="st_raw") + f"SELECT * FROM read_csv([{', '.join(st)}], header=true, all_varchar=true, union_by_name=true)")
            print(f"  загружено {min(i + args.parts_per_batch, len(parts))}/{len(parts)} частей", flush=True)
        con.execute("CREATE TABLE txs AS SELECT DISTINCT * FROM txs_raw"); con.execute("DROP TABLE txs_raw")
        con.execute("CREATE TABLE ins AS SELECT DISTINCT * FROM ins_raw"); con.execute("DROP TABLE ins_raw")
        con.execute("CREATE TABLE outs0 AS SELECT DISTINCT * FROM outs_raw"); con.execute("DROP TABLE outs_raw")
        con.execute("""CREATE TABLE outs AS SELECT o.tx, o.addr, o.value, i.tx spent_by
                       FROM outs0 o LEFT JOIN (SELECT DISTINCT prev_tx, prev_pos, tx FROM ins) i
                       ON i.prev_tx = o.tx AND i.prev_pos = o.n""")
        con.execute("DROP TABLE outs0")
        con.execute("""CREATE TABLE st AS SELECT address,
            TRY_CAST(tx_count AS DOUBLE) tx_count, TRY_CAST(funded_txo_count AS DOUBLE) funded_txo_count,
            TRY_CAST(funded_sum AS DOUBLE) funded_sum, TRY_CAST(spent_txo_count AS DOUBLE) spent_txo_count,
            TRY_CAST(spent_sum AS DOUBLE) spent_sum, TRY_CAST(truncated AS DOUBLE) truncated,
            coalesce(error, '') <> '' is_err FROM st_raw""")
        con.execute("DROP TABLE st_raw")
        con.execute("""CREATE TABLE life AS SELECT address,
            arg_max(tx_count, NOT is_err) life_tx_count, arg_max(funded_txo_count, NOT is_err) life_funded_txo,
            arg_max(spent_txo_count, NOT is_err) life_spent_txo, arg_max(funded_sum, NOT is_err) / 1e8 life_recv_btc,
            arg_max(spent_sum, NOT is_err) / 1e8 life_sent_btc, arg_max(truncated, NOT is_err) truncated,
            bool_and(is_err) fetch_error FROM st GROUP BY address""")
        con.execute(f"CREATE TABLE lab AS SELECT * FROM read_parquet('{args.targets.replace(chr(92), '/')}')")
        con.execute("CREATE TABLE all_target AS SELECT address, row_number() OVER (ORDER BY address) rn FROM lab "
                    "WHERE address IN (SELECT address FROM life)")
        con.execute("CREATE TABLE loaded AS SELECT now() t")
        con.execute("CHECKPOINT")
    n = con.execute("SELECT count(*) FROM all_target").fetchone()[0]
    print("транзакций", con.execute("SELECT count(*) FROM txs").fetchone()[0], "адресов", n, flush=True)

    # 2. признаки частями по --chunk адресов
    done_parts = []
    for k, lo in enumerate(range(0, n, args.chunk)):
        fn = f"{tmp}/chunk_{k:04d}.parquet".replace("\\", "/")
        done_parts.append(fn)
        if os.path.exists(fn):
            continue
        guard(args.min_free_gb, f"часть {k}")
        for t in ("target", "touched", "af", "ax", "cos"):
            con.execute(f"DROP TABLE IF EXISTS {t}")
        con.execute(f"CREATE TABLE target AS SELECT address FROM all_target WHERE rn > {lo} AND rn <= {lo + args.chunk}")
        con.execute("""CREATE TABLE touched AS
            SELECT o.addr AS address, o.tx FROM outs o JOIN target g ON g.address = o.addr
            UNION SELECT i.addr, i.tx FROM ins i JOIN target g ON g.address = i.addr""")
        con.execute(ADDR_SQL)
        con.execute(EXTRA_SQL)
        con.execute("""CREATE TABLE cos AS SELECT DISTINCT a.addr address, b.addr other
                       FROM ins a JOIN target g ON g.address = a.addr JOIN ins b ON a.tx = b.tx AND b.addr <> a.addr""")
        if args.edges:
            con.execute(f"COPY cos TO '{tmp.replace(chr(92), '/')}/edges_{k:04d}.parquet' (FORMAT parquet)")
        con.execute(f"""COPY (
            SELECT af.*, ax.* EXCLUDE (address),
                   coalesce(c.n_cospend, 0) n_cospend,
                   life.* EXCLUDE (address, fetch_error),
                   life.life_recv_btc - life.life_sent_btc life_balance_btc,
                   l.label_type, l.licit, l.entity, l.entity_raw, l.source, l.sanctioned, l.split
            FROM af JOIN ax USING (address) JOIN life USING (address) JOIN lab l USING (address)
            LEFT JOIN (SELECT address, count(*) n_cospend FROM cos GROUP BY 1) c USING (address)
            WHERE NOT life.fetch_error) TO '{fn}' (FORMAT parquet)""")
        print(f"  часть {k + 1}/{(n + args.chunk - 1) // args.chunk} готова, {round(time.time() - t0)} с, "
              f"свободно {mem_gb()[1]:.1f} ГБ", flush=True)

    # 3. склейка
    lst = "[" + ", ".join(f"'{f}'" for f in done_parts) + "]"
    con.execute(f"COPY (SELECT * FROM read_parquet({lst})) TO '{out}/address_features.parquet' (FORMAT parquet)")
    if args.edges:
        con.execute(f"COPY (SELECT * FROM read_parquet('{tmp.replace(chr(92), '/')}/edges_*.parquet')) "
                    f"TO '{out}/cospend_edges.parquet' (FORMAT parquet)")
    m = con.execute(f"SELECT count(*) FROM '{out}/address_features.parquet'").fetchone()[0]
    rep = ["# Признаки по полной истории адресов (features_tx_safe.py)", "",
           f"Пояс часовых признаков: {args.tz}. Лимит памяти DuckDB {limit}, потоков {args.threads}, "
           f"частей расчёта {len(done_parts)} по {args.chunk} адресов.", "",
           f"Адресов с признаками: {m:,} (в targets {con.execute('SELECT count(*) FROM lab').fetchone()[0]:,}).", ""]
    open(os.path.join(args.out, "features_report.md"), "w", encoding="utf-8").write("\n".join(rep))
    con.close()
    shutil.rmtree(tmp, ignore_errors=True)
    print("\n".join(rep))
    print("готово за", round(time.time() - t0), "с")


if __name__ == "__main__":
    main()
