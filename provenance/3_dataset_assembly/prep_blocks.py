"""Сжатие сырых блоков BABD (archive.zip, блоки 600000–605999) в компактные таблицы.

В архиве BABD-13 лежат JSON-ответы обозревателя блоков: по ~44 файла на блок, всего ~22 ГБ.
Для экспериментов нужны не все поля, поэтому скрипт пишет три таблицы (gzip CSV), по файлу
на каждые --chunk блоков, чтобы файлы было удобно переносить и обрабатывать частями:

  txs_<from>_<to>.csv.gz      tx, height, time, n_in, n_out, fee, size, vsize, version,
                              lock_time, is_coinbase, is_segwit, rbf
  inputs_<from>_<to>.csv.gz   tx, addr, value, type, prev_tx, prev_pos
  outputs_<from>_<to>.csv.gz  tx, n, addr, value, type, spent_by

tx — первые 16 символов хеша транзакции (коллизии в окне из 6000 блоков практически
исключены, а файлы получаются вдвое меньше). Адреса multisig и OP_RETURN без адреса
записываются пустой строкой.

Запуск (только стандартная библиотека Python):
    python prep_blocks.py archive.zip blocks_out
    python prep_blocks.py archive.zip blocks_out --from 600000 --to 600999
Уже готовые части пропускаются, поэтому скрипт можно прерывать и запускать снова.
"""
import argparse
import collections
import csv
import gzip
import io
import json
import os
import re
import sys
import time
import zipfile

H = 16  # длина укороченного хеша


def block_of(name):
    m = re.search(r"/(\d{6})/[^/]+\.json$", name)
    return int(m.group(1)) if m else None


def write_chunk(z, names, out, lo, hi):
    tag = f"{lo}_{hi}"
    paths = {k: os.path.join(out, f"{k}_{tag}.csv.gz") for k in ("txs", "inputs", "outputs")}
    if all(os.path.exists(p) for p in paths.values()):
        return 0
    files = {k: gzip.open(p + ".part", "wt", newline="", encoding="utf-8", compresslevel=6)
             for k, p in paths.items()}
    w = {k: csv.writer(f) for k, f in files.items()}
    w["txs"].writerow(["tx", "height", "time", "n_in", "n_out", "fee", "size", "vsize", "version",
                       "lock_time", "is_coinbase", "is_segwit", "rbf"])
    w["inputs"].writerow(["tx", "addr", "value", "type", "prev_tx", "prev_pos"])
    w["outputs"].writerow(["tx", "n", "addr", "value", "type", "spent_by"])
    seen, n = set(), 0
    for name in names:
        try:
            items = json.loads(z.read(name)).get("data", {}).get("list") or []
        except (ValueError, zipfile.BadZipFile) as e:
            print(f"  пропущен {name}: {e}", file=sys.stderr)
            continue
        for t in items:
            tx = t["hash"][:H]
            if tx in seen:
                continue
            seen.add(tx)
            n += 1
            ins = t.get("inputs") or []
            rbf = any((i.get("sequence") or 0xFFFFFFFF) < 0xFFFFFFFE for i in ins)
            # у части записей архива нет vsize/is_sw_tx: тогда vsize = size, is_segwit пусто
            w["txs"].writerow([tx, t["block_height"], t["block_time"], t.get("inputs_count"), t.get("outputs_count"),
                               t.get("fee"), t.get("size"), t.get("vsize", t.get("size")), t.get("version"),
                               t.get("lock_time"), int(bool(t.get("is_coinbase"))),
                               "" if t.get("is_sw_tx") is None else int(t["is_sw_tx"]), int(rbf)])
            if not t.get("is_coinbase"):
                for i in ins:
                    a = i.get("prev_addresses") or []
                    w["inputs"].writerow([tx, a[0] if len(a) == 1 else "", i.get("prev_value"),
                                          i.get("prev_type"), (i.get("prev_tx_hash") or "")[:H],
                                          i.get("prev_position")])
            for k, o in enumerate(t.get("outputs") or []):
                a = o.get("addresses") or []
                w["outputs"].writerow([tx, k, a[0] if len(a) == 1 else "", o.get("value"), o.get("type"),
                                       (o.get("spent_by_tx") or "")[:H]])
    for k, f in files.items():
        f.close()
        os.replace(paths[k] + ".part", paths[k])
    return n


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("archive")
    ap.add_argument("out")
    ap.add_argument("--from", dest="lo", type=int, default=600000)
    ap.add_argument("--to", dest="hi", type=int, default=605999)
    ap.add_argument("--chunk", type=int, default=100, help="блоков в одной части")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    z = zipfile.ZipFile(args.archive)
    by_block = collections.defaultdict(list)
    for name in z.namelist():
        b = block_of(name)
        if b is not None and args.lo <= b <= args.hi:
            by_block[b].append(name)
    print(f"блоков: {len(by_block)}, файлов: {sum(map(len, by_block.values()))}", file=sys.stderr)
    for lo in range(args.lo, args.hi + 1, args.chunk):
        hi = min(lo + args.chunk - 1, args.hi)
        names = [nm for b in range(lo, hi + 1) for nm in sorted(by_block.get(b, []))]
        t0 = time.time()
        n = write_chunk(z, names, args.out, lo, hi)
        if n:
            print(f"[{lo}-{hi}] транзакций {n:,}, {time.time() - t0:.0f} с", file=sys.stderr)
    print("готово", file=sys.stderr)


if __name__ == "__main__":
    main()
