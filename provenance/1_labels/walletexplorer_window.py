"""Догрузка адресов WalletExplorer, активных в окне блоков экспериментов.

walletexplorer.py берёт первые N адресов кошелька, а API отдаёт их по убыванию
last_used_in_block, то есть самые свежие (2024–2026). Для окна 600000–605999 (2019)
из них подходит меньшинство. Этот скрипт для каждого кошелька двоичным поиском по
смещению находит участок списка, где last_used_in_block попадает в [--lo, --hi],
и выкачивает его (не больше --max-per-wallet адресов).
Адрес с last_used_in_block в окне точно был активен в окне.

Запуск (из той же папки, что walletexplorer.py):
    python walletexplorer_window.py --wallets walletexplorer_out/wallets.csv --out walletexplorer_window_out --insecure
Уже скачанные кошельки пропускаются, скрипт можно прерывать и запускать снова.
"""
import argparse
import csv
import json
import os
import ssl
import sys
import time

import walletexplorer as we


def page(name, frm, count, delay):
    url = f"{we.BASE}/api/1/wallet-addresses?wallet={name}&from={frm}&count={count}"
    d = json.loads(we.get(url, delay))
    time.sleep(delay)
    return d


def last_used(name, frm, delay):
    d = page(name, frm, 100, delay)
    a = d.get("addresses") or []
    return (a[0].get("last_used_in_block") or 0) if a else None, d.get("addresses_count", 0)


def find_offset(name, hi, total, delay):
    """Наименьшее смещение (кратное 100), с которого last_used_in_block <= hi."""
    lo_i, hi_i = 0, (total + 99) // 100  # в сотнях
    while lo_i < hi_i:
        mid = (lo_i + hi_i) // 2
        lu, _ = last_used(name, mid * 100, delay)
        if lu is None or lu <= hi:
            hi_i = mid
        else:
            lo_i = mid + 1
    return max(0, (lo_i - 1) * 100)  # на страницу раньше: граница может быть внутри сотни


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--wallets", default="walletexplorer_out/wallets.csv")
    ap.add_argument("--out", default="walletexplorer_window_out")
    ap.add_argument("--lo", type=int, default=600000)
    ap.add_argument("--hi", type=int, default=605999)
    ap.add_argument("--delay", type=float, default=1.0)
    ap.add_argument("--max-per-wallet", type=int, default=20000)
    ap.add_argument("--insecure", "--http", action="store_true")
    args = ap.parse_args()
    if args.insecure:
        we.SSL_CTX = ssl._create_unverified_context()
    os.makedirs(os.path.join(args.out, "addresses"), exist_ok=True)
    wallets = list(csv.reader(open(args.wallets, encoding="utf-8")))[1:]
    with open(os.path.join(args.out, "wallets.csv"), "w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerows([["wallet", "section"], *wallets])
    log_path = os.path.join(args.out, "wallet_counts.csv")
    new_log = not os.path.exists(log_path)
    with open(log_path, "a", newline="", encoding="utf-8") as log:
        lw = csv.writer(log)
        if new_log:
            lw.writerow(["wallet", "section", "addresses_saved", "addresses_total", "offset", "fetched_at"])
        for i, (name, section) in enumerate(wallets, 1):
            path = os.path.join(args.out, "addresses", name + ".csv")
            if os.path.exists(path):
                continue
            first, total = last_used(name, 0, args.delay)
            rows, off = [], 0
            if first is not None and total:
                off = find_offset(name, args.hi, total, args.delay)
                frm = off
                while frm < total and len(rows) < args.max_per_wallet:
                    batch = page(name, frm, 1000, args.delay).get("addresses") or []
                    if not batch:
                        break
                    for a in batch:
                        lu = a.get("last_used_in_block") or 0
                        if args.lo <= lu <= args.hi:
                            rows.append([a.get("address"), name, a.get("balance"), a.get("incoming_txs"), lu])
                    if (batch[-1].get("last_used_in_block") or 0) < args.lo:
                        break
                    frm += 1000
            rows = rows[:args.max_per_wallet]
            with open(path + ".part", "w", newline="", encoding="utf-8") as f:
                w = csv.writer(f)
                w.writerow(["address", "wallet", "balance", "incoming_txs", "last_used_in_block"])
                w.writerows(rows)
            os.replace(path + ".part", path)
            lw.writerow([name, section, len(rows), total, off, time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())])
            log.flush()
            print(f"[{i}/{len(wallets)}] {section:16s} {name:35s} в окне {len(rows):>6} (всего {total}, смещение {off})",
                  file=sys.stderr)
    print("готово", file=sys.stderr)


if __name__ == "__main__":
    main()
