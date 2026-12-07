"""Сборщик адресов именованных кошельков WalletExplorer.com через их открытый API.

Запуск (нужен только Python 3, без сторонних библиотек):
    python walletexplorer.py --out walletexplorer_out
    python walletexplorer.py --out walletexplorer_out --max-per-wallet 0   # все адреса, долго

Что делает:
  1. Читает главную страницу и берёт список кошельков по разделам
     (Exchanges, Pools, Services/others, Gambling, Old/historic) -> wallets.csv.
  2. Для каждого кошелька выкачивает адреса через
     /api/1/wallet-addresses?wallet=<имя>&from=<N>&count=1000
     и пишет <out>/addresses/<имя>.csv. Уже скачанные кошельки пропускает,
     поэтому скрипт можно прервать и запустить снова.
  3. Между запросами ждёт --delay секунд; при ошибке или HTTP 429 ждёт дольше
     (так просит документация API).

По умолчанию берётся не больше 20 000 адресов на кошелёк: у крупных бирж их
миллионы, а для обучения важнее разнообразие сущностей, чем объём одной.
"""
import argparse
import csv
import json
import os
import re
import ssl
import sys
import time
import urllib.error
import urllib.request

BASE = "https://www.walletexplorer.com"
UA = "Mozilla/5.0 (academic research, KazNU master thesis; address-type classification)"
SSL_CTX = None  # None = обычная проверка сертификата
SECTIONS = ["Exchanges", "Pools", "Services/others", "Gambling", "Old/historic"]


def get(url, delay, tries=8):
    wait = delay
    for attempt in range(tries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": UA})
            with urllib.request.urlopen(req, timeout=60, context=SSL_CTX) as r:
                return r.read().decode("utf-8")
        except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
            if "CERTIFICATE_VERIFY_FAILED" in str(e):
                sys.exit(f"Сертификат сайта не прошёл проверку ({e}).\n"
                         "Запустите с флагом --insecure: проверка сертификата отключится только для этого скрипта.")
            wait = max(wait * 2, 5)
            print(f"  ошибка ({e}); жду {wait:.0f} с", file=sys.stderr)
            time.sleep(wait)
    raise RuntimeError(f"не удалось получить {url}")


def parse_wallets(html):
    # Раздел ссылки = ближайший предшествующий ей заголовок раздела в тексте страницы
    marks = sorted((m.start(), sec) for sec in SECTIONS for m in re.finditer(re.escape(sec), html))
    wallets, seen = [], set()
    for m in re.finditer(r'href="(?:https?://www\.walletexplorer\.com)?/wallet/([^"?#/]+)"', html):
        name = m.group(1)
        if name in seen:
            continue
        seen.add(name)
        before = [sec for pos, sec in marks if pos < m.start()]
        wallets.append((name, before[-1] if before else "unknown"))
    return wallets


def list_wallets(delay):
    return parse_wallets(get(BASE + "/", delay))


def fetch_wallet(name, path, delay, max_n):
    rows, frm, total = [], 0, None
    while True:
        url = f"{BASE}/api/1/wallet-addresses?wallet={name}&from={frm}&count=1000"
        data = json.loads(get(url, delay))
        if not data.get("found", False):
            print(f"  {name}: не найден ({data.get('error', '')})", file=sys.stderr)
            break
        total = data.get("addresses_count", total)
        batch = data.get("addresses", [])
        for a in batch:
            rows.append([a.get("address"), name, a.get("balance"), a.get("incoming_txs"),
                         a.get("last_used_in_block")])
        frm += 1000
        time.sleep(delay)
        if not batch or frm >= (total or 0) or (max_n and len(rows) >= max_n):
            break
    rows = rows[:max_n] if max_n else rows
    tmp = path + ".part"
    with open(tmp, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["address", "wallet", "balance", "incoming_txs", "last_used_in_block"])
        w.writerows(rows)
    os.replace(tmp, path)
    return len(rows), total


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="walletexplorer_out")
    ap.add_argument("--delay", type=float, default=1.0, help="пауза между запросами, с")
    ap.add_argument("--max-per-wallet", type=int, default=20000, help="0 = без ограничения")
    ap.add_argument("--insecure", "--http", action="store_true",
                    help="не проверять сертификат walletexplorer.com (если он истёк); "
                         "данные публичные и только читаются, ключей и паролей скрипт не отправляет")
    args = ap.parse_args()
    if args.insecure:
        global SSL_CTX
        SSL_CTX = ssl._create_unverified_context()

    os.makedirs(os.path.join(args.out, "addresses"), exist_ok=True)
    wallets = list_wallets(args.delay)
    with open(os.path.join(args.out, "wallets.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["wallet", "section"])
        w.writerows(wallets)
    print(f"кошельков на главной: {len(wallets)}", file=sys.stderr)

    log_path = os.path.join(args.out, "wallet_counts.csv")
    new_log = not os.path.exists(log_path)
    with open(log_path, "a", newline="", encoding="utf-8") as log:
        lw = csv.writer(log)
        if new_log:
            lw.writerow(["wallet", "section", "addresses_saved", "addresses_total", "fetched_at"])
        for i, (name, section) in enumerate(wallets, 1):
            path = os.path.join(args.out, "addresses", name + ".csv")
            if os.path.exists(path):
                continue
            n, total = fetch_wallet(name, path, args.delay, args.max_per_wallet)
            lw.writerow([name, section, n, total, time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())])
            log.flush()
            print(f"[{i}/{len(wallets)}] {section:16s} {name:35s} {n:>7} из {total}", file=sys.stderr)
    print("готово", file=sys.stderr)


if __name__ == "__main__":
    main()
