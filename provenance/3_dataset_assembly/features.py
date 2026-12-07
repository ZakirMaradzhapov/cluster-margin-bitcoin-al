"""Признаки адресов и сущностей по окну блоков (для экспериментов E3 и E4).

Вход: части prep_blocks.py (--blocks) и результат stage1_entities.py (--stage1).
Выход в --out:
  address_features.parquet  признаки каждого адреса, у которого есть метка (или всех, --all)
  entity_features.parquet   признаки сущностей, в которых есть хотя бы один такой адрес

Признаки адреса (раздел 1.3 data_schema_v1.md):
  объёмы    n_recv, n_spent, recv_sum, sent_sum, recv_mean, recv_max, balance_delta
  время     first_seen, last_seen, lifetime_h, active_days, recv_hour_std
  поведение round_share (круглые суммы), reuse (повторные поступления), self_change
  отпечаток кошелька (по транзакциям адреса) rbf_share, locktime_share, v2_share,
            segwit_share, fee_rate_med, n_in_med, n_out_med
  тип адреса address_type (p2pkh / p2sh / p2wpkh / p2wsh / p2tr)
Признаки сущности: число адресов, доли типов адресов, суммы, медианы и разбросы признаков адресов.

С --tx-extra добавляются признаки из транзакций (19.10.2026):
  ритм      gap_med_h, gap_cv (интервалы между транзакциями адреса и их разброс), night_share (0–6 ч UTC),
            weekend_share, fee_rate_std
  расходы   consolidation_share (≥5 входов), batch_share (≥10 выходов), single_input_share
  контрагенты n_senders (разных адресов-отправителей), n_recipients (разных получателей)
  хранение  hold_med_h (медиана времени от получения до траты внутри окна), spent_share, quick_spend_share (<1 ч)
  суммы     dust_share (<10 000 сат.), round6_share (кратно 0,01 BTC)
"""
import argparse
import os
import time

import duckdb


ADDR_SQL = """
CREATE TABLE af AS
WITH tx AS (SELECT * FROM txs),
recv AS (
  SELECT o.addr AS address, count(DISTINCT o.tx) n_recv, sum(o.value) recv_sum, avg(o.value) recv_mean,
         max(o.value) recv_max, min(t.time) r_first, max(t.time) r_last,
         avg(CASE WHEN o.value % 100000 = 0 THEN 1 ELSE 0 END) round_share,
         count(DISTINCT CAST(to_timestamp(t.time) AS DATE)) r_days,
         stddev_pop(extract(hour FROM to_timestamp(t.time))) recv_hour_std
  FROM outs o JOIN tx t USING (tx) WHERE o.addr IN (SELECT address FROM target) GROUP BY o.addr),
spent AS (
  SELECT i.addr AS address, count(DISTINCT i.tx) n_spent, sum(i.value) sent_sum, min(t.time) s_first,
         max(t.time) s_last, count(DISTINCT CAST(to_timestamp(t.time) AS DATE)) s_days
  FROM ins i JOIN tx t USING (tx) WHERE i.addr IN (SELECT address FROM target) GROUP BY i.addr),
fp AS (
  SELECT k.address, avg(t.rbf) rbf_share, avg(CASE WHEN t.lock_time > 0 THEN 1 ELSE 0 END) locktime_share,
         avg(CASE WHEN t.version = 2 THEN 1 ELSE 0 END) v2_share, avg(t.is_segwit) segwit_share,
         median(t.fee / greatest(t.vsize, 1)) fee_rate_med, median(t.n_in) n_in_med, median(t.n_out) n_out_med,
         count(*) n_tx
  FROM touched k JOIN tx t USING (tx) GROUP BY k.address),
selfchg AS (
  SELECT i.addr AS address, count(DISTINCT i.tx) n_self_change
  FROM ins i JOIN outs o ON o.tx = i.tx AND o.addr = i.addr
  WHERE i.addr IN (SELECT address FROM target) GROUP BY i.addr)
SELECT g.address, g.entity,
  coalesce(r.n_recv, 0) n_recv, coalesce(s.n_spent, 0) n_spent, fp.n_tx,
  coalesce(r.recv_sum, 0) / 1e8 recv_btc, coalesce(s.sent_sum, 0) / 1e8 sent_btc,
  coalesce(r.recv_mean, 0) / 1e8 recv_mean_btc, coalesce(r.recv_max, 0) / 1e8 recv_max_btc,
  (coalesce(r.recv_sum, 0) - coalesce(s.sent_sum, 0)) / 1e8 balance_delta_btc,
  least(coalesce(r.r_first, s.s_first), coalesce(s.s_first, r.r_first)) first_seen,
  greatest(coalesce(r.r_last, s.s_last), coalesce(s.s_last, r.r_last)) last_seen,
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
sp AS (SELECT DISTINCT i.addr AS address, i.tx FROM ins i WHERE i.addr IN (SELECT address FROM target)),
spagg AS (SELECT sp.address, avg(CASE WHEN t.n_in >= 5 THEN 1 ELSE 0 END) consolidation_share,
          avg(CASE WHEN t.n_out >= 10 THEN 1 ELSE 0 END) batch_share,
          avg(CASE WHEN t.n_in = 1 THEN 1 ELSE 0 END) single_input_share FROM sp JOIN tt t USING (tx) GROUP BY sp.address),
rc AS (SELECT DISTINCT o.addr AS address, o.tx FROM outs o WHERE o.addr IN (SELECT address FROM target)),
cpin AS (SELECT rc.address, approx_count_distinct(i.addr) n_senders FROM rc JOIN ins i USING (tx)
         WHERE i.addr <> rc.address GROUP BY rc.address),
cpout AS (SELECT sp.address, approx_count_distinct(o.addr) n_recipients FROM sp JOIN outs o USING (tx)
          WHERE o.addr <> sp.address GROUP BY sp.address),
hold AS (SELECT o.addr AS address, median((t2.time - t1.time) / 3600.0) hold_med_h,
         avg(CASE WHEN t2.time IS NOT NULL THEN 1 ELSE 0 END) spent_share,
         avg(CASE WHEN t2.time - t1.time < 3600 THEN 1 ELSE 0 END) quick_spend_share,
         avg(CASE WHEN o.value < 10000 THEN 1 ELSE 0 END) dust_share,
         avg(CASE WHEN o.value % 1000000 = 0 THEN 1 ELSE 0 END) round6_share
         FROM outs o JOIN tt t1 ON t1.tx = o.tx LEFT JOIN tt t2 ON t2.tx = o.spent_by
         WHERE o.addr IN (SELECT address FROM target) GROUP BY o.addr)
SELECT g.address, gapagg.gap_med_h, gapagg.gap_cv, rhythm.night_share, rhythm.weekend_share, rhythm.fee_rate_std,
  spagg.consolidation_share, spagg.batch_share, spagg.single_input_share,
  coalesce(cpin.n_senders, 0) n_senders, coalesce(cpout.n_recipients, 0) n_recipients,
  hold.hold_med_h, hold.spent_share, hold.quick_spend_share, hold.dust_share, hold.round6_share
FROM target g LEFT JOIN gapagg USING (address) LEFT JOIN rhythm USING (address) LEFT JOIN spagg USING (address)
LEFT JOIN cpin USING (address) LEFT JOIN cpout USING (address) LEFT JOIN hold USING (address)
"""
EXTRA_COLS = ["gap_med_h", "gap_cv", "night_share", "weekend_share", "fee_rate_std", "consolidation_share", "batch_share",
              "single_input_share", "n_senders", "n_recipients", "hold_med_h", "spent_share", "quick_spend_share",
              "dust_share", "round6_share"]

ENT_SQL = """
CREATE TABLE ef AS
SELECT entity,
  count(*) n_addr_labeled_window,
  any_value(ent_size) n_addr,
  avg(CASE WHEN address_type = 'p2pkh' THEN 1 ELSE 0 END) share_p2pkh,
  avg(CASE WHEN address_type = 'p2sh' THEN 1 ELSE 0 END) share_p2sh,
  avg(CASE WHEN address_type IN ('p2wpkh', 'p2wsh') THEN 1 ELSE 0 END) share_segwit_addr,
  sum(n_recv) n_recv_sum, sum(n_spent) n_spent_sum, sum(n_tx) n_tx_sum,
  sum(recv_btc) recv_btc_sum, sum(sent_btc) sent_btc_sum, sum(balance_delta_btc) balance_delta_sum,
  median(recv_btc) recv_btc_med, stddev_pop(recv_btc) recv_btc_std, max(recv_max_btc) recv_max_btc,
  min(first_seen) first_seen, max(last_seen) last_seen, (max(last_seen) - min(first_seen)) / 3600.0 lifetime_h,
  avg(active_days) active_days_mean, avg(round_share) round_share, avg(recv_hour_std) recv_hour_std,
  avg(reuse) reuse_share, avg(CAST(self_change AS INT)) self_change_share,
  avg(rbf_share) rbf_share, avg(locktime_share) locktime_share, avg(v2_share) v2_share,
  avg(segwit_share) segwit_share, median(fee_rate_med) fee_rate_med, median(n_in_med) n_in_med,
  median(n_out_med) n_out_med, stddev_pop(n_out_med) n_out_std
FROM af_all GROUP BY entity
"""


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--blocks", required=True)
    ap.add_argument("--stage1", required=True)
    ap.add_argument("--labels", required=True, help="labels.parquet из collect.py или папка с его частями")
    ap.add_argument("--out", required=True)
    ap.add_argument("--tx-extra", action="store_true", help="добавить признаки из транзакций (EXTRA_SQL)")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    t0 = time.time()
    con = duckdb.connect()
    con.execute("SET preserve_insertion_order=false")
    b = args.blocks
    con.execute(f"CREATE VIEW txs AS SELECT * FROM read_csv('{b}/txs_*.csv.gz', header=true)")
    con.execute(f"CREATE TABLE ins AS SELECT tx, addr, value FROM read_csv('{b}/inputs_*.csv.gz', header=true, "
                f"columns={{'tx':'VARCHAR','addr':'VARCHAR','value':'BIGINT','type':'VARCHAR','prev_tx':'VARCHAR','prev_pos':'INTEGER'}}) WHERE addr <> ''")
    out_cols = "tx, addr, value, NULLIF(spent_by, '') spent_by" if args.tx_extra else "tx, addr, value"
    con.execute(f"CREATE TABLE outs AS SELECT {out_cols} FROM read_csv('{b}/outputs_*.csv.gz', header=true, "
                f"columns={{'tx':'VARCHAR','n':'INTEGER','addr':'VARCHAR','value':'BIGINT','type':'VARCHAR','spent_by':'VARCHAR'}}) WHERE addr <> ''")
    con.execute(f"CREATE TABLE idx AS SELECT * FROM '{args.stage1}/addr_index.parquet'")
    con.execute("CREATE TABLE ent_size AS SELECT entity, count(*) ent_size FROM idx GROUP BY entity")
    lab_src = os.path.join(args.labels, "*.parquet") if os.path.isdir(args.labels) else args.labels
    con.execute(f"CREATE TABLE lab AS SELECT address FROM '{lab_src}' WHERE label_type IS NOT NULL")
    # адреса для признаков: размеченные адреса окна и все адреса их сущностей
    con.execute("""CREATE TABLE target AS
        SELECT i.address, i.entity FROM idx i WHERE i.entity IN
          (SELECT DISTINCT i2.entity FROM idx i2 JOIN lab USING (address))""")
    print("адресов для признаков:", con.execute("SELECT count(*) FROM target").fetchone()[0], flush=True)
    con.execute("""CREATE TABLE touched AS
        SELECT addr AS address, tx FROM outs WHERE addr IN (SELECT address FROM target)
        UNION SELECT addr, tx FROM ins WHERE addr IN (SELECT address FROM target)""")
    con.execute(ADDR_SQL)
    if args.tx_extra:
        con.execute(EXTRA_SQL)
        con.execute("CREATE TABLE af2 AS SELECT af.*, " + ", ".join(f"ax.{c}" for c in EXTRA_COLS) +
                    " FROM af JOIN ax USING (address)")
        con.execute("DROP TABLE af")
        con.execute("ALTER TABLE af2 RENAME TO af")
        print("признаки из транзакций готовы:", round(time.time() - t0), "с", flush=True)
    con.execute("CREATE TABLE af_all AS SELECT af.*, s.ent_size FROM af JOIN ent_size s USING (entity)")
    con.execute(ENT_SQL)
    if args.tx_extra:
        agg = ", ".join(f"{'avg' if c.endswith('share') else 'median'}({c}) {c}" for c in EXTRA_COLS)
        con.execute(f"CREATE TABLE ef2 AS SELECT ef.*, x.* EXCLUDE (entity) FROM ef JOIN "
                    f"(SELECT entity, {agg} FROM af_all GROUP BY entity) x USING (entity)")
        con.execute("DROP TABLE ef")
        con.execute("ALTER TABLE ef2 RENAME TO ef")
    con.execute(f"COPY (SELECT af.* FROM af JOIN lab USING (address)) TO '{args.out}/address_features.parquet' (FORMAT parquet)")
    con.execute(f"COPY ef TO '{args.out}/entity_features.parquet' (FORMAT parquet)")
    print("готово за", round(time.time() - t0), "с")


if __name__ == "__main__":
    main()
