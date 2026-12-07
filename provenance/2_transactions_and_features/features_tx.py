"""Признаки адресов по их собственной истории транзакций (результат fetch_txs.py), без окна блоков.

Набор признаков тот же, что у experiments/features.py (базовые + --tx-extra), чтобы модели и таблицы
диссертации переносились без изменений. Отличия:
  * история адреса — до --max-txs последних транзакций за всё время, а не 6 000 блоков 2019 г.;
  * добавлены итоги за всю жизнь адреса из chain_stats (точные, даже если история обрезана):
    life_tx_count, life_funded_txo, life_spent_txo, life_recv_btc, life_sent_btc, life_balance_btc, truncated;
  * spent_by восстанавливается по входам скачанных транзакций (трата выхода адреса — всегда транзакция этого
    же адреса, поэтому для собственных выходов адреса оно полное в пределах скачанной истории);
  * n_cospend — число других адресов, тратившихся вместе с этим (эвристика общего входа), и рёбра
    cospend_edges.parquet для группировки адресов в сущности.

Вход:  --raw (папка fetch_txs.py), --targets (targets.parquet из sample_addresses.py).
Выход: --out/address_features.parquet (признаки + label_type, licit, entity, split),
       --out/cospend_edges.parquet (address, other), --out/features_report.md.

Запуск:  python features_tx.py --raw ds_v1/raw --targets ds_v1/targets.parquet --out ds_v1/features
"""
import argparse
import os
import time

import duckdb

ADDR_SQL = """
CREATE TABLE af AS
WITH recv AS (
  SELECT o.addr AS address, count(DISTINCT o.tx) n_recv, sum(o.value) recv_sum, avg(o.value) recv_mean,
         max(o.value) recv_max, min(t.time) r_first, max(t.time) r_last,
         avg(CASE WHEN o.value % 100000 = 0 THEN 1 ELSE 0 END) round_share,
         count(DISTINCT CAST(to_timestamp(t.time) AS DATE)) r_days,
         stddev_pop(extract(hour FROM to_timestamp(t.time))) recv_hour_std
  FROM outs o JOIN txs t USING (tx) JOIN target g ON g.address = o.addr GROUP BY o.addr),
spent AS (
  SELECT i.addr AS address, count(DISTINCT i.tx) n_spent, sum(i.value) sent_sum, min(t.time) s_first,
         max(t.time) s_last, count(DISTINCT CAST(to_timestamp(t.time) AS DATE)) s_days
  FROM ins i JOIN txs t USING (tx) JOIN target g ON g.address = i.addr GROUP BY i.addr),
fp AS (
  SELECT k.address, avg(t.rbf) rbf_share, avg(CASE WHEN t.lock_time > 0 THEN 1 ELSE 0 END) locktime_share,
         avg(CASE WHEN t.version = 2 THEN 1 ELSE 0 END) v2_share, avg(t.is_segwit) segwit_share,
         median(t.fee / greatest(t.vsize, 1)) fee_rate_med, median(t.n_in) n_in_med, median(t.n_out) n_out_med,
         count(*) n_tx
  FROM touched k JOIN txs t USING (tx) GROUP BY k.address),
selfchg AS (
  SELECT i.addr AS address, count(DISTINCT i.tx) n_self_change
  FROM ins i JOIN outs o ON o.tx = i.tx AND o.addr = i.addr JOIN target g ON g.address = i.addr GROUP BY i.addr)
SELECT g.address,
  coalesce(r.n_recv, 0) n_recv, coalesce(s.n_spent, 0) n_spent, coalesce(fp.n_tx, 0) n_tx,
  coalesce(r.recv_sum, 0) / 1e8 recv_btc, coalesce(s.sent_sum, 0) / 1e8 sent_btc,
  coalesce(r.recv_mean, 0) / 1e8 recv_mean_btc, coalesce(r.recv_max, 0) / 1e8 recv_max_btc,
  (coalesce(r.recv_sum, 0) - coalesce(s.sent_sum, 0)) / 1e8 balance_delta_btc,
  least(coalesce(r.r_first, s.s_first), coalesce(s.s_first, r.r_first)) first_seen,
  greatest(coalesce(r.r_last, s.s_last), coalesce(s.s_last, r.r_last)) last_seen,
  (greatest(coalesce(r.r_last, s.s_last), coalesce(s.s_last, r.r_last))
   - least(coalesce(r.r_first, s.s_first), coalesce(s.s_first, r.r_first))) / 3600.0 lifetime_h,
  coalesce(r.r_days, 0) + coalesce(s.s_days, 0) active_days,
  coalesce(r.round_share, 0) round_share, r.recv_hour_std,
  CASE WHEN coalesce(r.n_recv, 0) > 1 THEN 1 ELSE 0 END reuse,
  coalesce(c.n_self_change, 0) > 0 AS self_change,
  fp.rbf_share, fp.locktime_share, fp.v2_share, fp.segwit_share, fp.fee_rate_med, fp.n_in_med, fp.n_out_med,
  CASE WHEN g.address LIKE '1%' THEN 'p2pkh' WHEN g.address LIKE '3%' THEN 'p2sh'
       WHEN g.address LIKE 'bc1q%' AND length(g.address) = 42 THEN 'p2wpkh'
       WHEN g.address LIKE 'bc1q%' THEN 'p2wsh' WHEN g.address LIKE 'bc1p%' THEN 'p2tr' ELSE 'other' END address_type
FROM target g LEFT JOIN recv r USING (address) LEFT JOIN spent s USING (address)
LEFT JOIN fp USING (address) LEFT JOIN selfchg c USING (address)
"""

EXTRA_SQL = """
CREATE TABLE ax AS
WITH tt AS (SELECT tx, time, n_in, n_out, fee / greatest(vsize, 1) fr FROM txs),
touch AS (SELECT DISTINCT k.address, k.tx, t.time, t.fr FROM touched k JOIN tt t USING (tx)),
gaps AS (SELECT address, (time - lag(time) OVER (PARTITION BY address ORDER BY time)) / 3600.0 gap FROM touch),
gapagg AS (SELECT address, median(gap) gap_med_h, stddev_pop(gap) / nullif(avg(gap), 0) gap_cv
           FROM gaps WHERE gap IS NOT NULL GROUP BY address),
rhythm AS (SELECT address, avg(CASE WHEN extract(hour FROM to_timestamp(time)) < 6 THEN 1 ELSE 0 END) night_share,
           avg(CASE WHEN extract(isodow FROM to_timestamp(time)) >= 6 THEN 1 ELSE 0 END) weekend_share,
           stddev_pop(fr) fee_rate_std FROM touch GROUP BY address),
sp AS (SELECT DISTINCT i.addr AS address, i.tx FROM ins i JOIN target g ON g.address = i.addr),
spagg AS (SELECT sp.address, avg(CASE WHEN t.n_in >= 5 THEN 1 ELSE 0 END) consolidation_share,
          avg(CASE WHEN t.n_out >= 10 THEN 1 ELSE 0 END) batch_share,
          avg(CASE WHEN t.n_in = 1 THEN 1 ELSE 0 END) single_input_share FROM sp JOIN tt t USING (tx) GROUP BY sp.address),
rc AS (SELECT DISTINCT o.addr AS address, o.tx FROM outs o JOIN target g ON g.address = o.addr),
cpin AS (SELECT rc.address, approx_count_distinct(i.addr) n_senders FROM rc JOIN ins i USING (tx)
         WHERE i.addr <> rc.address GROUP BY rc.address),
cpout AS (SELECT sp.address, approx_count_distinct(o.addr) n_recipients FROM sp JOIN outs o USING (tx)
          WHERE o.addr <> sp.address GROUP BY sp.address),
hold AS (SELECT o.addr AS address, median((t2.time - t1.time) / 3600.0) hold_med_h,
         avg(CASE WHEN t2.time IS NOT NULL THEN 1 ELSE 0 END) spent_share,
         avg(CASE WHEN t2.time - t1.time < 3600 THEN 1 ELSE 0 END) quick_spend_share,
         avg(CASE WHEN o.value < 10000 THEN 1 ELSE 0 END) dust_share,
         avg(CASE WHEN o.value % 1000000 = 0 THEN 1 ELSE 0 END) round6_share
         FROM outs o JOIN target g ON g.address = o.addr JOIN tt t1 ON t1.tx = o.tx
         LEFT JOIN tt t2 ON t2.tx = o.spent_by GROUP BY o.addr)
SELECT g.address, gapagg.gap_med_h, gapagg.gap_cv, rhythm.night_share, rhythm.weekend_share, rhythm.fee_rate_std,
  spagg.consolidation_share, spagg.batch_share, spagg.single_input_share,
  coalesce(cpin.n_senders, 0) n_senders, coalesce(cpout.n_recipients, 0) n_recipients,
  hold.hold_med_h, hold.spent_share, hold.quick_spend_share, hold.dust_share, hold.round6_share
FROM target g LEFT JOIN gapagg USING (address) LEFT JOIN rhythm USING (address) LEFT JOIN spagg USING (address)
LEFT JOIN cpin USING (address) LEFT JOIN cpout USING (address) LEFT JOIN hold USING (address)
"""


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw", required=True)
    ap.add_argument("--targets", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    raw, out = args.raw.replace("\\", "/"), args.out.replace("\\", "/")
    t0 = time.time()
    con = duckdb.connect()
    con.execute("SET preserve_insertion_order=false")
    parts = f"{raw}/[pr]*[0-9]"  # part_00000, retry1_00000; незаконченные *.part не берутся
    con.execute(f"""CREATE TABLE txs AS SELECT DISTINCT * FROM read_csv('{parts}/txs.csv.gz', header=true,
        columns={{'tx':'VARCHAR','height':'INTEGER','time':'BIGINT','n_in':'INTEGER','n_out':'INTEGER','fee':'BIGINT',
                  'size':'INTEGER','vsize':'INTEGER','version':'INTEGER','lock_time':'BIGINT','is_coinbase':'INTEGER',
                  'is_segwit':'INTEGER','rbf':'INTEGER'}})""")
    con.execute(f"""CREATE TABLE ins AS SELECT DISTINCT tx, addr, value, prev_tx, prev_pos FROM read_csv('{parts}/inputs.csv.gz',
        header=true, columns={{'tx':'VARCHAR','addr':'VARCHAR','value':'BIGINT','type':'VARCHAR','prev_tx':'VARCHAR',
        'prev_pos':'INTEGER'}}) WHERE addr IS NOT NULL AND addr <> ''""")
    con.execute(f"""CREATE TABLE outs0 AS SELECT DISTINCT tx, n, addr, value FROM read_csv('{parts}/outputs.csv.gz',
        header=true, columns={{'tx':'VARCHAR','n':'INTEGER','addr':'VARCHAR','value':'BIGINT','type':'VARCHAR',
        'spent_by':'VARCHAR'}}) WHERE addr IS NOT NULL AND addr <> ''""")
    # трата выхода = вход, ссылающийся на (tx, n); берём из скачанных транзакций
    con.execute("""CREATE TABLE outs AS SELECT o.tx, o.addr, o.value, i.tx spent_by
                   FROM outs0 o LEFT JOIN (SELECT DISTINCT prev_tx, prev_pos, tx FROM ins) i
                   ON i.prev_tx = o.tx AND i.prev_pos = o.n""")
    # итоги за жизнь адреса; если адрес докачивался (retry), берём строку без ошибки
    con.execute(f"""CREATE TABLE st AS SELECT address,
        TRY_CAST(tx_count AS DOUBLE) tx_count, TRY_CAST(funded_txo_count AS DOUBLE) funded_txo_count,
        TRY_CAST(funded_sum AS DOUBLE) funded_sum, TRY_CAST(spent_txo_count AS DOUBLE) spent_txo_count,
        TRY_CAST(spent_sum AS DOUBLE) spent_sum, TRY_CAST(fetched_txs AS DOUBLE) fetched_txs,
        TRY_CAST(truncated AS DOUBLE) truncated, coalesce(error, '') <> '' is_err
        FROM read_csv('{parts}/addr_stats.csv', header=true, all_varchar=true)""")
    con.execute("""CREATE TABLE life AS SELECT address,
        arg_max(tx_count, NOT is_err) life_tx_count, arg_max(funded_txo_count, NOT is_err) life_funded_txo,
        arg_max(spent_txo_count, NOT is_err) life_spent_txo, arg_max(funded_sum, NOT is_err) / 1e8 life_recv_btc,
        arg_max(spent_sum, NOT is_err) / 1e8 life_sent_btc, arg_max(truncated, NOT is_err) truncated,
        bool_and(is_err) fetch_error
        FROM st GROUP BY address""")
    con.execute(f"CREATE TABLE lab AS SELECT * FROM '{args.targets}'")
    con.execute("CREATE TABLE target AS SELECT address FROM lab WHERE address IN (SELECT address FROM life)")
    con.execute("""CREATE TABLE touched AS
        SELECT o.addr AS address, o.tx FROM outs o JOIN target g ON g.address = o.addr
        UNION SELECT i.addr, i.tx FROM ins i JOIN target g ON g.address = i.addr""")
    print("транзакций", con.execute("SELECT count(*) FROM txs").fetchone()[0], "адресов",
          con.execute("SELECT count(*) FROM target").fetchone()[0], flush=True)
    con.execute(ADDR_SQL)
    con.execute(EXTRA_SQL)
    con.execute("""CREATE TABLE cos AS SELECT DISTINCT a.addr address, b.addr other
                   FROM ins a JOIN target g ON g.address = a.addr JOIN ins b ON a.tx = b.tx AND b.addr <> a.addr""")
    con.execute(f"COPY cos TO '{out}/cospend_edges.parquet' (FORMAT parquet)")
    con.execute(f"""COPY (
        SELECT af.*, ax.* EXCLUDE (address),
               coalesce(c.n_cospend, 0) n_cospend,
               life.* EXCLUDE (address, fetch_error),
               life.life_recv_btc - life.life_sent_btc life_balance_btc,
               l.label_type, l.licit, l.entity, l.entity_raw, l.source, l.sanctioned, l.split
        FROM af JOIN ax USING (address) JOIN life USING (address) JOIN lab l USING (address)
        LEFT JOIN (SELECT address, count(*) n_cospend FROM cos GROUP BY 1) c USING (address)
        WHERE NOT life.fetch_error) TO '{out}/address_features.parquet' (FORMAT parquet)""")
    f = f"'{out}/address_features.parquet'"
    rep = ["# Признаки по полной истории адресов", "",
           f"Транзакций: {con.execute('SELECT count(*) FROM txs').fetchone()[0]:,}. "
           f"Адресов с признаками: {con.execute(f'SELECT count(*) FROM {f}').fetchone()[0]:,} "
           f"(в targets {con.execute('SELECT count(*) FROM lab').fetchone()[0]:,}, "
           f"с ошибкой скачивания {con.execute('SELECT count(*) FROM life WHERE fetch_error').fetchone()[0]:,}).", "",
           con.execute(f"""SELECT label_type, count(*) "адресов", count(DISTINCT entity) "сущностей",
                 round(avg(CASE WHEN n_tx = 0 THEN 1 ELSE 0 END), 3) "без транзакций",
                 median(n_tx) "медиана транзакций", round(avg(truncated), 3) "история обрезана",
                 min(to_timestamp(first_seen))::DATE "с", max(to_timestamp(last_seen))::DATE "по"
                 FROM {f} GROUP BY 1 ORDER BY 2 DESC""").df().to_markdown(index=False), ""]
    open(os.path.join(args.out, "features_report.md"), "w", encoding="utf-8").write("\n".join(rep))
    print("\n".join(rep))
    print("готово за", round(time.time() - t0), "с")


if __name__ == "__main__":
    main()
