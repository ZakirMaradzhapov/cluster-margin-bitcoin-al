"""Сбор транзакций размеченных адресов за всё время через открытый Esplora API.

Источники (без ключа): mempool.space и blockstream.info, оба отдают один и тот же формат Esplora.
Запросы распределяются между ними, при HTTP 429 или ошибке хост «остывает» и запрос уходит на другой.

Для каждого адреса:
  GET /address/<a>                    итоги за всю жизнь адреса (chain_stats): число транзакций, получено,
                                      потрачено, число выходов — эти признаки точны даже при обрезке истории;
  GET /address/<a>/txs/chain[/<last>] транзакции страницами по 25, от новых к старым, до --max-txs штук.
Каждая транзакция приходит целиком, с адресами и суммами всех входов (prevout), поэтому для признаков
не нужны отдельные запросы.

Выход (--out) в том же формате, что prep_blocks.py, чтобы годились те же SQL-признаки:
  part_<NNNNN>/txs.csv.gz      tx, height, time, n_in, n_out, fee, size, vsize, version, lock_time,
                               is_coinbase, is_segwit, rbf
  part_<NNNNN>/inputs.csv.gz   tx, addr, value, type, prev_tx, prev_pos
  part_<NNNNN>/outputs.csv.gz  tx, n, addr, value, type, spent_by (пусто: Esplora отдаёт трату отдельным запросом)
  part_<NNNNN>/addr_stats.csv  address, tx_count, funded_txo_count, funded_sum, spent_txo_count, spent_sum,
                               fetched_txs, truncated, error
tx — первые 16 символов хеша, как в prep_blocks.py. Одна транзакция может встретиться в нескольких
частях (у двух адресов общая транзакция); при расчёте признаков дубли убираются.

Часть пишется целиком по --part адресов и переименовывается в конце, поэтому скрипт можно прервать
(Ctrl+C) и запустить снова той же командой: готовые части пропускаются.

Запуск (только стандартная библиотека Python 3.8+):
  python fetch_txs.py --addresses ds_v1/targets.csv --out ds_v1/raw
  python fetch_txs.py --addresses ds_v1/targets.csv --out ds_v1/raw --rate 3 --max-txs 100 --limit 2000   # проба
Оценка времени: около 2 запросов на адрес, при --rate 4 это ~14 часов на 100 тыс. адресов.
"""
import argparse
import csv
import gzip
import io
import json
import os
import shutil
import sys
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait

import socket
import ssl

try:  # в хранилище Windows для Python нет новых корней Let's Encrypt (ISRG Root YE), из-за них не проходил emzy
    import certifi
    CTX = ssl.create_default_context(cafile=certifi.where())
except ImportError:
    CTX = ssl.create_default_context()

# IPv6 в этой сети не работает, а часть IPv4-адресов mempool.space не принимает соединения: каждая такая
# попытка ждёт ~21 с таймаута. Поэтому берём только IPv4 и только адреса, которые ответили на проверку
# соединения (проверка повторяется раз в 5 минут).
_gai = socket.getaddrinfo
_good = {}
_good_lock = threading.Lock()


def _alive(sa):
    try:
        socket.create_connection(sa[:2], timeout=3).close()
        return True
    except OSError:
        return False


def _getaddrinfo(host, port, family=0, *a, **k):
    res = _gai(host, port, socket.AF_INET, *a, **k)
    if len(res) < 2:
        return res
    with _good_lock:
        t, ok = _good.get((host, port), (0, None))
        if time.time() - t > 300:
            ok = {r[4] for r in res if _alive(r[4])}
            _good[(host, port)] = (time.time(), ok)
    return [r for r in res if r[4] in ok] or res


socket.getaddrinfo = _getaddrinfo

H = 16
DEFAULT_HOSTS = ["https://mempool.space/api", "https://blockstream.info/api"]
UA = "Mozilla/5.0 (academic research, KazNU master thesis; bitcoin address classification)"
TYPE = {"p2pkh": "pubkeyhash", "p2sh": "scripthash", "v0_p2wpkh": "witness_v0_keyhash",
        "v0_p2wsh": "witness_v0_scripthash", "v1_p2tr": "witness_v1_taproot", "p2pk": "pubkey",
        "multisig": "multisig", "op_return": "nulldata"}


class BadAddress(Exception):
    """HTTP 400: адрес не принят API, повторять бесполезно."""


class Hosts:
    """Своё ограничение частоты у каждого хоста и «остывание» хоста после 429/ошибки.

    Хост задаётся как URL или URL=запр/с. После 429 частота хоста снижается в 1.5 раза (до 1/4 исходной),
    после 300 удачных запросов подряд понемногу возвращается к исходной.
    """

    def __init__(self, hosts, rate):
        self.base = {}
        for s in hosts:
            u, _, r = s.partition("=")
            self.base[u.rstrip("/")] = 1.0 / float(r or rate)
        self.hosts = list(self.base)
        self.gap = dict(self.base)
        self.next_t = {h: 0.0 for h in self.hosts}
        self.cool = {h: 0.0 for h in self.hosts}
        self.ok_run = {h: 0 for h in self.hosts}
        self.lock = threading.Lock()
        self.n_req = 0
        self.n_429 = 0
        self.n_fail = 0
        self.req = {h: 0 for h in self.hosts}
        self.r429 = {h: 0 for h in self.hosts}
        self.fail = {h: 0 for h in self.hosts}
        self.errs = {}          # текст ошибки -> сколько раз (для журнала)
        self.net_lock = threading.Lock()
        self.offline = threading.Event()

    def take(self, avoid=None):
        with self.lock:
            now = time.time()
            cand = [h for h in self.hosts if h != avoid] or self.hosts
            h = min(cand, key=lambda x: max(self.next_t[x], self.cool[x], now))
            t = max(self.next_t[h], self.cool[h], now)
            self.next_t[h] = t + self.gap[h]
            self.n_req += 1
            self.req[h] += 1
        if t > now:
            time.sleep(t - now)
        return h

    def ok(self, h):
        with self.lock:
            self.ok_run[h] += 1
            if self.ok_run[h] >= 300 and self.gap[h] > self.base[h]:
                self.gap[h] = max(self.base[h], self.gap[h] / 1.2)
                self.ok_run[h] = 0

    def too_many(self, h):
        with self.lock:
            self.n_429 += 1
            self.r429[h] += 1
            self.ok_run[h] = 0
            self.gap[h] = min(self.gap[h] * 1.5, self.base[h] * 4)
            self.cool[h] = max(self.cool[h], time.time() + 60)

    def failed(self, h, sec, err):
        with self.lock:
            self.n_fail += 1
            self.fail[h] += 1
            self.ok_run[h] = 0
            self.cool[h] = max(self.cool[h], time.time() + sec)
            k = f"{h.split('/')[2]}: {err}"
            self.errs[k] = self.errs.get(k, 0) + 1
            if self.errs[k] in (1, 10, 100, 1000):
                print(f"  ошибка ×{self.errs[k]}  {k}", flush=True)

    def net_up(self):
        for h in self.hosts:
            try:
                socket.create_connection((h.split("/")[2], 443), timeout=8).close()
                return True
            except OSError:
                pass
        return False

    def wait_net(self):
        """Если ни один хост не отвечает на TCP, ждём восстановления сети (без счёта попыток)."""
        with self.net_lock:
            if self.net_up():
                return False
            self.offline.set()
            t0 = time.time()
            print(f"  {time.strftime('%H:%M:%S')} сеть недоступна, жду…", flush=True)
            while not self.net_up():
                time.sleep(30)
            with self.lock:
                for h in self.hosts:
                    self.cool[h] = 0.0
            print(f"  {time.strftime('%H:%M:%S')} сеть вернулась через {(time.time() - t0) / 60:.0f} мин", flush=True)
            self.offline.clear()
            return True


def get_json(hosts, path, tries=8):
    back = 10
    last = None
    h = None
    n = 0
    while n < tries:
        h = hosts.take(avoid=h)
        req = urllib.request.Request(h + path, headers={"User-Agent": UA, "Accept": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=40, context=CTX) as r:
                data = json.loads(r.read().decode("utf-8"))
            hosts.ok(h)
            return data
        except urllib.error.HTTPError as e:
            last = f"HTTP {e.code}"
            if e.code == 400:   # неверный адрес — повторять бесполезно
                hosts.failed(h, 0, last)
                raise BadAddress(last)
            if e.code == 429:   # 429 не считается попыткой: просто идём на другой хост
                hosts.too_many(h)
                continue
            hosts.failed(h, back, last)
        except (urllib.error.URLError, TimeoutError, OSError, ValueError) as e:
            last = str(getattr(e, "reason", e))[:80]
            hosts.failed(h, back, last)
            if hosts.wait_net():   # сеть пропадала — попытку не считаем
                continue
        n += 1
        back = min(back * 2, 300)
    raise RuntimeError(last or "failed")


def fetch_address(hosts, a, max_txs):
    st = get_json(hosts, f"/address/{a}")
    cs = st.get("chain_stats", {})
    txs, last = [], None
    while len(txs) < max_txs and len(txs) < cs.get("tx_count", 0):
        page = get_json(hosts, f"/address/{a}/txs/chain" + (f"/{last}" if last else ""))
        page = [t for t in page if t.get("status", {}).get("confirmed")]
        if not page:
            break
        txs += page
        last = page[-1]["txid"]
        if len(page) < 25:
            break
    stats = [a, cs.get("tx_count", 0), cs.get("funded_txo_count", 0), cs.get("funded_txo_sum", 0),
             cs.get("spent_txo_count", 0), cs.get("spent_txo_sum", 0), len(txs[:max_txs]),
             int(cs.get("tx_count", 0) > len(txs[:max_txs])), ""]
    return stats, txs[:max_txs]


def tx_rows(t):
    tx = t["txid"][:H]
    vin, vout = t.get("vin") or [], t.get("vout") or []
    coinbase = any(i.get("is_coinbase") for i in vin)
    segwit = any(i.get("witness") for i in vin)
    rbf = any((i.get("sequence") if i.get("sequence") is not None else 0xFFFFFFFF) < 0xFFFFFFFE for i in vin)
    w = t.get("weight") or 0
    s = t.get("status", {})
    row = [tx, s.get("block_height"), s.get("block_time"), len(vin), len(vout), t.get("fee"), t.get("size"),
           (w + 3) // 4 if w else t.get("size"), t.get("version"), t.get("locktime"), int(coinbase), int(segwit),
           int(rbf)]
    ins = []
    if not coinbase:
        for i in vin:
            p = i.get("prevout") or {}
            ins.append([tx, p.get("scriptpubkey_address") or "", p.get("value"),
                        TYPE.get(p.get("scriptpubkey_type"), p.get("scriptpubkey_type")),
                        (i.get("txid") or "")[:H], i.get("vout")])
    outs = [[tx, k, o.get("scriptpubkey_address") or "", o.get("value"),
             TYPE.get(o.get("scriptpubkey_type"), o.get("scriptpubkey_type")), ""] for k, o in enumerate(vout)]
    return row, ins, outs


def write_part(path, results):
    tmp = path + ".part"
    shutil.rmtree(tmp, ignore_errors=True)
    os.makedirs(tmp)
    hdr = {"txs": ["tx", "height", "time", "n_in", "n_out", "fee", "size", "vsize", "version", "lock_time",
                   "is_coinbase", "is_segwit", "rbf"],
           "inputs": ["tx", "addr", "value", "type", "prev_tx", "prev_pos"],
           "outputs": ["tx", "n", "addr", "value", "type", "spent_by"]}
    fs = {k: gzip.open(os.path.join(tmp, f"{k}.csv.gz"), "wt", newline="", encoding="utf-8") for k in hdr}
    ws = {k: csv.writer(f) for k, f in fs.items()}
    for k, h in hdr.items():
        ws[k].writerow(h)
    seen = set()
    with open(os.path.join(tmp, "addr_stats.csv"), "w", newline="", encoding="utf-8") as fa:
        wa = csv.writer(fa)
        wa.writerow(["address", "tx_count", "funded_txo_count", "funded_sum", "spent_txo_count", "spent_sum",
                     "fetched_txs", "truncated", "error"])
        for stats, txs in results:
            wa.writerow(stats)
            for t in txs:
                if t["txid"] in seen:
                    continue
                seen.add(t["txid"])
                row, ins, outs = tx_rows(t)
                ws["txs"].writerow(row)
                ws["inputs"].writerows(ins)
                ws["outputs"].writerows(outs)
    for f in fs.values():
        f.close()
    os.replace(tmp, path)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--addresses", required=True, help="CSV со столбцом address (targets.csv)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-txs", type=int, default=100, help="транзакций на адрес (самые свежие)")
    ap.add_argument("--rate", type=float, default=2.0, help="запросов в секунду на хост, если у хоста не указана")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--part", type=int, default=500, help="адресов в одной части")
    ap.add_argument("--window", type=int, default=4, help="сколько частей скачивается одновременно")
    ap.add_argument("--limit", type=int, default=0, help="только первые N адресов (проба)")
    ap.add_argument("--reverse", action="store_true",
                    help="идти с конца списка (второй компьютер: части не пересекутся до встречи)")
    ap.add_argument("--done-list", action="append", default=[],
                    help="txt со списком частей (part_NNNNN), уже скачанных на другом компьютере: их пропускаем")
    ap.add_argument("--retry-errors", action="store_true",
                    help="докачать адреса, у которых в готовых частях записана ошибка (в части retryN_*)")
    ap.add_argument("--hosts", nargs="+", default=DEFAULT_HOSTS,
                    help="базовые URL Esplora, можно с частотой: https://mempool.space/api=0.5 "
                         "(без частоты берётся --rate, отдельно для каждого хоста)")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    with open(args.addresses, encoding="utf-8") as f:
        addrs = [r["address"].strip() for r in csv.DictReader(f) if r.get("address")]
    prefix = "part_"
    if args.retry_errors:
        ok, bad = set(), set()
        for d in sorted(os.listdir(args.out)):
            fp = os.path.join(args.out, d, "addr_stats.csv")
            if d.endswith(".part") or not os.path.exists(fp):
                continue
            with open(fp, encoding="utf-8") as f:
                for r in csv.DictReader(f):
                    (bad if r["error"] else ok).add(r["address"])
        addrs = [a for a in addrs if a in bad and a not in ok]
        n = 1 + sum(1 for d in os.listdir(args.out) if d.startswith("retry") and d.endswith("_00000"))
        prefix = f"retry{n}_"
    if args.limit:
        addrs = addrs[:args.limit]
    hosts = Hosts(args.hosts, args.rate)
    parts = [addrs[i:i + args.part] for i in range(0, len(addrs), args.part)]
    elsewhere = set()
    for fp in args.done_list:
        if os.path.exists(fp):
            elsewhere |= {x.strip() for x in open(fp, encoding="utf-8") if x.strip()}
    todo = [(k, p) for k, p in enumerate(parts)
            if not os.path.isdir(os.path.join(args.out, f"{prefix}{k:05d}")) and f"{prefix}{k:05d}" not in elsewhere]
    if args.reverse:
        todo.reverse()
    print(f"адресов {len(addrs):,}, частей {len(parts)}, осталось {len(todo)}", flush=True)
    t0 = time.time()
    done_addr = 0
    live = [0, 0]  # адресов готово / с ошибкой с начала запуска (для строки прогресса)
    total = len(todo) * args.part

    def one(a, count=True):
        try:
            r = fetch_address(hosts, a, args.max_txs)
        except Exception as e:  # адрес с ошибкой записывается, чтобы его можно было докачать
            live[1] += count
            r = [a, "", "", "", "", "", 0, "", str(e)[:100]], []
        live[0] += count
        return r

    def ticker():  # строка прогресса раз в 30 с, между итогами частей
        last = (time.time(), dict(hosts.req))
        while True:
            time.sleep(30)
            now = time.time()
            el = now - t0
            eta = (total - live[0]) * el / max(live[0], 1)
            per = ", ".join(f"{h.split('/')[2]} {(hosts.req[h] - last[1][h]) / (now - last[0]):.2f}"
                            f" (429:{hosts.r429[h]} сб:{hosts.fail[h]})" for h in hosts.hosts)
            last = (now, dict(hosts.req))
            print(f"  {time.strftime('%H:%M:%S')} адресов {live[0]:,}/{total:,} ({live[0] / max(total, 1):.1%}), "
                  f"{hosts.n_req / el:.2f} запр/с, {live[0] / el * 3600:,.0f} адр/ч, 429: {hosts.n_429}, "
                  f"сбоев запросов {hosts.n_fail}, адресов с ошибкой {live[1]}, осталось ~{eta / 3600:.1f} ч"
                  + (" [нет сети]" if hosts.offline.is_set() else ""), flush=True)
            print(f"      запр/с по хостам: {per}", flush=True)

    threading.Thread(target=ticker, daemon=True).start()

    # В работе сразу несколько частей (--window), чтобы медленный адрес не задерживал всё; каждая часть
    # пишется, как только готова (порядок записи не важен: готовые части при перезапуске пропускаются).
    with ThreadPoolExecutor(args.workers) as ex:
        queue = list(todo)[::-1]
        pending = []
        while queue or pending:
            while queue and len(pending) < args.window:
                k, p = queue.pop()
                pending.append((k, p, [ex.submit(one, a) for a in p]))
            wait([f for _, _, fs in pending for f in fs], timeout=5, return_when=FIRST_COMPLETED)
            ready = [x for x in pending if all(f.done() for f in x[2])]
            if not ready:
                continue
            k, p, fs = ready[0]
            pending.remove(ready[0])
            res = [f.result() for f in fs]
            # адреса с ошибкой (кроме HTTP 400) пробуем ещё раз до записи части
            again = [i for i, (s, _) in enumerate(res) if s[-1] and not s[-1].startswith("HTTP 400")]
            if again:
                hosts.wait_net()
                for i, r in zip(again, ex.map(lambda a: one(a, False), [p[i] for i in again])):
                    if not r[0][-1]:
                        live[1] -= 1
                    res[i] = r
            write_part(os.path.join(args.out, f"{prefix}{k:05d}"), res)
            done_addr += len(p)
            err = sum(1 for s, _ in res if s[-1])
            el = time.time() - t0
            left = (len(todo) * args.part - done_addr) * el / max(done_addr, 1)
            print(f"[{k + 1}/{len(parts)}] {done_addr:,} адресов, ошибок в части {err}, запросов {hosts.n_req:,}, "
                  f"{el / 60:.0f} мин, осталось ~{left / 3600:.1f} ч", flush=True)
    print("готово. Если были ошибки, запустите ту же команду с --retry-errors", flush=True)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        sys.exit("остановлено; запустите ту же команду, чтобы продолжить")
