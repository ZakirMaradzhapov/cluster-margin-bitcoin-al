"""Сбор и нормализация источников меток адресов Bitcoin.

Использование:
    python collect.py download   [--data-dir DIR] [--only src1,src2]
    python collect.py normalize  [--data-dir DIR] [--out-dir DIR]
    python collect.py all        (download + normalize)
    python collect.py status     (какие источники уже есть)

Результат (в --out-dir, по умолчанию DATA_DIR/processed):
    labels_raw.parquet       все метки всех источников в едином виде (адрес может повторяться)
    labels.parquet           одна строка на адрес после разрешения конфликтов (таблица labels из data_schema_v1.md)
    labels_conflicts.csv     адреса, у которых источники дают разные типы
    ellipticpp_addresses.parquet   метки licit/illicit Elliptic++ (если файл есть)
    report.md                число строк, источники, даты, лицензии, отброшенные адреса
"""
import argparse
import csv
import datetime as dt
import glob
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import urllib.request
import zipfile

import pandas as pd
import yaml

import btcaddr
import taxonomy as tx

HERE = os.path.dirname(os.path.abspath(__file__))
COLUMNS = ["address", "entity_name", "label_type", "sanctioned", "reliability",
           "label_date", "source", "source_label_raw", "source_detail"]


# --------------------------------------------------------------------------- utils

def log(*a):
    print("[collect]", *a, file=sys.stderr, flush=True)


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def http_get(url, dest, timeout=120):
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    req = urllib.request.Request(url, headers={"User-Agent": "diss-data-collection/1.0"})
    with urllib.request.urlopen(req, timeout=timeout) as r, open(dest + ".part", "wb") as f:
        shutil.copyfileobj(r, f)
    os.replace(dest + ".part", dest)
    return dest


def http_json(url, timeout=60):
    req = urllib.request.Request(url, headers={"User-Agent": "diss-data-collection/1.0"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.load(r)


def git_fetch(url, dest, branch=None):
    if os.path.isdir(os.path.join(dest, ".git")):
        args = ["git", "-C", dest, "fetch", "--depth", "1", "origin"] + ([branch] if branch else [])
        subprocess.run(args, check=True, capture_output=True)
        subprocess.run(["git", "-C", dest, "reset", "--hard", "FETCH_HEAD"], check=True, capture_output=True)
    else:
        args = ["git", "clone", "--depth", "1"] + (["--branch", branch] if branch else []) + [url, dest]
        subprocess.run(args, check=True, capture_output=True)
    rev = subprocess.run(["git", "-C", dest, "log", "-1", "--format=%H %cI"],
                         check=True, capture_output=True, text=True).stdout.split()
    return {"commit": rev[0], "commit_date": rev[1]}


def find_file(root, patterns):
    for p in patterns:
        hits = sorted(glob.glob(os.path.join(root, "**", p), recursive=True))
        if hits:
            return hits[0]
    return None


def frame(rows):
    df = pd.DataFrame(rows, columns=COLUMNS)
    df["sanctioned"] = df["sanctioned"].fillna(False).astype(bool)
    return df


# ------------------------------------------------------------------------- sources
# У каждого источника: url, лицензия, способ получения (auto/manual),
# download(raw_dir) -> dict с провенансом, parse(raw_dir) -> DataFrame[COLUMNS].
# Для источников, которые нельзя скачать автоматически, файл кладётся вручную в
# DATA_DIR/raw/<имя источника>/ (имя файла указано в manual_files).

class Source:
    name = ""
    title = ""
    url = ""
    license = ""
    manual_files = []
    manual_hint = ""

    def download(self, raw_dir):
        raise NotImplementedError

    def available(self, raw_dir):
        return any(find_file(raw_dir, [p]) for p in self.manual_files) if self.manual_files else os.path.isdir(raw_dir)

    def parse(self, raw_dir):
        raise NotImplementedError


class TagPacks(Source):
    name = "tagpacks"
    title = "GraphSense TagPacks (в т.ч. WalletExplorer, адреса бирж, майнинг-пулы, Ransomwhere, OFAC)"
    url = "https://github.com/graphsense/graphsense-tagpacks"
    license = "MIT (репозиторий); у отдельных TagPack указан свой source"

    def available(self, raw_dir):
        return os.path.isdir(os.path.join(raw_dir, "repo", "packs"))

    def download(self, raw_dir):
        return git_fetch(self.url, os.path.join(raw_dir, "repo"))

    def parse(self, raw_dir):
        rows = []
        for path in sorted(glob.glob(os.path.join(raw_dir, "repo", "packs", "**", "*.yaml"), recursive=True)):
            try:
                pack = yaml.safe_load(open(path, encoding="utf-8")) or {}
            except yaml.YAMLError as e:
                log(f"tagpacks: пропущен {os.path.basename(path)}: {e}")
                continue
            header = {k: v for k, v in pack.items() if k != "tags"}
            for tag in pack.get("tags") or []:
                t = {**header, **tag}
                if str(t.get("currency", "")).strip().upper() != "BTC" or not t.get("address"):
                    continue
                cat = (t.get("category") or "").strip().lower() or None
                abuse = (t.get("abuse") or "").strip().lower() or None
                label_type = tx.TAGPACK_CATEGORY_MAP.get(cat) if cat else None
                if label_type is None and abuse:
                    label_type = tx.TAGPACK_ABUSE_MAP.get(abuse)
                sanction_pack = os.path.basename(path) in tx.TAGPACK_SANCTION_PACKS
                if sanction_pack and cat == "user":
                    label_type = None
                conf = (t.get("confidence") or "").strip().lower()
                lastmod = t.get("lastmod")
                rows.append({
                    "address": str(t["address"]),
                    "entity_name": t.get("actor") or t.get("label"),
                    "label_type": label_type,
                    "sanctioned": sanction_pack or cat == "sanction" or abuse == "sanction",
                    "reliability": "strong" if conf in tx.TAGPACK_STRONG_CONFIDENCE else "weak",
                    "label_date": str(lastmod) if lastmod else None,
                    "source": self.name,
                    "source_label_raw": "|".join(x for x in [cat, abuse, str(t.get("label") or "")] if x),
                    "source_detail": f"{os.path.basename(path)}; confidence={conf or 'n/a'}",
                })
        return frame(rows)


class OFAC(Source):
    name = "ofac"
    title = "Санкционный список OFAC (SDN), адреса XBT"
    url = "https://github.com/0xB10C/ofac-sanctioned-digital-currency-addresses"
    license = "Официальные данные Минфина США (public domain); скрипт извлечения — MIT"

    # sdn.csv (treasury.gov, можно положить в raw_dir вручную) даёт имя субъекта и программу
    def available(self, raw_dir):
        return (os.path.exists(os.path.join(raw_dir, "repo", "sanctioned_addresses_XBT.json"))
                or os.path.exists(os.path.join(raw_dir, "sdn.csv")))

    def download(self, raw_dir):
        return git_fetch(self.url, os.path.join(raw_dir, "repo"), branch="lists")

    def parse(self, raw_dir):
        meta = read_manifest(os.path.dirname(raw_dir)).get(self.name, {})
        date = (meta.get("commit_date") or "")[:10] or None
        rows = {}
        sdn = os.path.join(raw_dir, "sdn.csv")
        if os.path.exists(sdn):
            sdn_date = dt.date.fromtimestamp(os.path.getmtime(sdn)).isoformat()
            for r in csv.reader(open(sdn, encoding="latin-1")):
                if len(r) < 12:
                    continue
                for a in re.findall(r"Digital Currency Address - XBT ([A-Za-z0-9]+)", r[11]):
                    rows[a] = {
                        "address": a, "entity_name": r[1], "label_type": tx.SDN_ENTITY_TYPES.get(r[1]),
                        "sanctioned": True, "reliability": "strong", "label_date": sdn_date,
                        "source": self.name, "source_label_raw": f"OFAC SDN|{r[3].strip()}",
                        "source_detail": f"sdn.csv; ent_num={r[0]}",
                    }
        repo = os.path.join(raw_dir, "repo", "sanctioned_addresses_XBT.json")
        if os.path.exists(repo):
            for a in json.load(open(repo)):
                rows.setdefault(a, {
                    "address": a, "entity_name": None, "label_type": None, "sanctioned": True,
                    "reliability": "strong", "label_date": date, "source": self.name,
                    "source_label_raw": "OFAC SDN", "source_detail": "sanctioned_addresses_XBT.json",
                })
        return frame(list(rows.values()))


class BABD13(Source):
    name = "babd13"
    title = "BABD-13 (Xiang et al., IEEE TIFS 2024)"
    url = "https://www.kaggle.com/datasets/lemonx/babd13"
    license = "Kaggle, условия страницы датасета; ссылаться на статью doi:10.1109/TIFS.2023.3347894"
    manual_files = ["BABD-13.csv", "*BABD*13*.csv"]
    manual_hint = "скачать BABD-13.csv со страницы Kaggle (нужен вход) или `kaggle datasets download lemonx/babd13`"

    def download(self, raw_dir):
        if shutil.which("kaggle"):
            subprocess.run(["kaggle", "datasets", "download", "lemonx/babd13", "-f", "BABD-13.csv",
                            "-p", raw_dir, "--unzip"], check=True)
            return {"via": "kaggle cli"}
        raise RuntimeError("нужен Kaggle: " + self.manual_hint)

    def parse(self, raw_dir):
        path = find_file(raw_dir, self.manual_files)
        head = pd.read_csv(path, nrows=0).columns
        acc = "account" if "account" in head else head[0]
        cols = [acc, "label"] + (["SW"] if "SW" in head else [])
        df = pd.read_csv(path, usecols=cols, dtype={acc: str})
        # номер класса -> название по размеру класса (размеры уникальны)
        sizes = df["label"].value_counts().to_dict()
        by_size = {v: k for k, v in tx.BABD13_CLASS_SIZES.items()}
        id2name = {}
        for cid, n in sizes.items():
            if n not in by_size:
                raise ValueError(f"BABD-13: класс {cid} размера {n} не совпадает с известными размерами; "
                                 f"проверьте версию файла и taxonomy.BABD13_CLASS_SIZES")
            id2name[cid] = by_size[n]
        log("babd13: номера классов ->", dict(sorted(id2name.items())))
        names = df["label"].map(id2name)
        out = pd.DataFrame({
            "address": df[acc],
            "entity_name": None,
            "label_type": names.map(tx.BABD13_MAP),
            "sanctioned": names.isin(tx.BABD13_SANCTIONED),
            "reliability": (df["SW"].astype(str).str.upper().str.startswith("W")
                            .map({True: "weak", False: "strong"}) if "SW" in df else "strong"),
            "label_date": "2021-05-26",  # конец периода сбора BABD-13
            "source": self.name,
            "source_label_raw": names,
            "source_detail": "class_id=" + df["label"].astype(str) + ("; SW=" + df["SW"].astype(str) if "SW" in df else ""),
        })
        return out[COLUMNS]


class Schnoering2025(Source):
    name = "schnoering2025"
    title = "Bitcoin entity graph (Schnoering & Vazirgiannis, Scientific Data 2025), файл addresses.csv"
    url = "https://doi.org/10.6084/m9.figshare.26305093.v3"
    license = "CC BY 4.0"
    manual_files = ["addresses.csv", "addresses.csv.gz", "*address*.csv"]
    manual_hint = "скачать только addresses.csv с Figshare (весь граф ~120 ГБ не нужен)"

    def download(self, raw_dir):
        meta = http_json("https://api.figshare.com/v2/articles/26305093")
        files = [f for f in meta.get("files", []) if "address" in f["name"].lower()]
        if not files:
            raise RuntimeError("на Figshare не найден файл с адресами")
        f = files[0]
        http_get(f["download_url"], os.path.join(raw_dir, f["name"]), timeout=600)
        return {"file": f["name"], "figshare_version": meta.get("version")}

    def parse(self, raw_dir):
        path = find_file(raw_dir, self.manual_files)
        df = pd.read_csv(path, dtype=str)
        lower = {c.lower(): c for c in df.columns}
        acol = next(lower[c] for c in lower if "address" in c)
        tcol = next((lower[c] for c in ("type", "label", "category", "tag", "entity_type") if c in lower), None)
        if tcol is None:
            raise ValueError(f"schnoering2025: не найден столбец типа среди {list(df.columns)}")
        ecol = next((lower[c] for c in ("entity", "entity_id", "cluster", "node_id", "name") if c in lower), None)
        scol = next((lower[c] for c in ("source", "origin") if c in lower), None)
        raw = df[tcol].fillna("").str.strip()
        key = raw.str.lower()
        if scol:
            weak = df[scol].fillna("").str.strip().str.lower().isin(tx.SCHNOERING_WEAK_SOURCES)
        else:
            weak = key.isin(tx.SCHNOERING_WEAK)
        out = pd.DataFrame({
            "address": df[acol],
            "entity_name": df[ecol] if ecol else None,
            "label_type": key.map(tx.SCHNOERING_MAP),
            "sanctioned": df[scol].str.contains("ofac|sdn", case=False, na=False) if scol else False,
            "reliability": weak.map({True: "weak", False: "strong"}),
            "label_date": "2021-09-11",  # блок 700 000, конец периода графа
            "source": self.name,
            "source_label_raw": raw,
            "source_detail": ("source=" + df[scol].fillna("")) if scol else "addresses.csv",
        })
        return out[COLUMNS]


class Ransomwhere(Source):
    name = "ransomwhere"
    title = "Ransomwhere (Cable et al.), адреса выплат вымогателям"
    url = "https://zenodo.org/records/13999026"
    license = "CC BY 4.0"
    manual_files = ["data.json", "*.json"]
    manual_hint = "скачать JSON с Zenodo (запись 13999026); снимок 2022 г. уже есть в TagPacks (ransomwhere.yaml)"

    def download(self, raw_dir):
        meta = http_json("https://zenodo.org/api/records/13999026")
        f = next(f for f in meta["files"] if f["key"].endswith(".json"))
        http_get(f["links"]["self"], os.path.join(raw_dir, f["key"]), timeout=600)
        return {"file": f["key"], "zenodo_version": meta.get("metadata", {}).get("version")}

    def parse(self, raw_dir):
        data = json.load(open(find_file(raw_dir, self.manual_files)))
        if isinstance(data, dict):
            data = data.get("result") or data.get("data") or next(v for v in data.values() if isinstance(v, list))
        rows = []
        for r in data:
            chain = str(r.get("blockchain", "bitcoin")).lower()
            if chain not in ("bitcoin", "btc"):
                continue
            ts = [t.get("time") for t in r.get("transactions") or [] if t.get("time")]
            date = dt.datetime.fromtimestamp(min(ts), dt.timezone.utc).date().isoformat() if ts else r.get("createdAt", "")[:10] or None
            rows.append({
                "address": r.get("address"), "entity_name": r.get("family"),
                "label_type": "ransomware_scam", "sanctioned": False, "reliability": "strong",
                "label_date": date, "source": self.name, "source_label_raw": f"ransomware|{r.get('family')}",
                "source_detail": "zenodo 13999026",
            })
        return frame(rows)


class BitcoinHeist(Source):
    name = "bitcoinheist"
    title = "BitcoinHeist (Akcora et al., UCI ML Repository)"
    url = "https://archive.ics.uci.edu/dataset/526/bitcoinheistransomwareaddressdataset"
    license = "CC BY 4.0"
    manual_files = ["BitcoinHeistData.csv", "*.zip"]
    manual_hint = "скачать архив с UCI ML Repository"

    def download(self, raw_dir):
        z = http_get("https://archive.ics.uci.edu/static/public/526/bitcoinheist+ransomware+address+dataset.zip",
                     os.path.join(raw_dir, "bitcoinheist.zip"), timeout=900)
        zipfile.ZipFile(z).extractall(raw_dir)
        return {"file": "bitcoinheist.zip"}

    def parse(self, raw_dir):
        path = find_file(raw_dir, ["BitcoinHeistData.csv"])
        if path is None:
            zipfile.ZipFile(find_file(raw_dir, ["*.zip"])).extractall(raw_dir)
            path = find_file(raw_dir, ["BitcoinHeistData.csv"])
        df = pd.read_csv(path, usecols=["address", "year", "day", "label"], dtype={"address": str})
        df = df[df["label"] != "white"]  # «белые» адреса — не метка типа, только отсутствие метки
        first = df.groupby(["address", "label"], as_index=False).agg(year=("year", "min"), day=("day", "min"))
        date = pd.to_datetime(first["year"].astype(str) + "-01-01") + pd.to_timedelta(first["day"] - 1, unit="D")
        out = pd.DataFrame({
            "address": first["address"], "entity_name": first["label"],
            "label_type": "ransomware_scam", "sanctioned": False, "reliability": "strong",
            "label_date": date.dt.date.astype(str), "source": self.name,
            "source_label_raw": "ransomware|" + first["label"], "source_detail": "BitcoinHeistData.csv",
        })
        return out[COLUMNS]


class Manual(Source):
    name = "manual"
    title = "Ручные списки (proof of reserves бирж и др.)"
    url = "—"
    license = "указывается в столбце source_detail каждого файла"
    manual_files = ["*.csv"]
    manual_hint = ("положить CSV со столбцами address, label_type или source_label_raw, "
                   "[entity_name, reliability, label_date, source_detail]")

    def download(self, raw_dir):
        raise RuntimeError("только ручные файлы: " + self.manual_hint)

    def parse(self, raw_dir):
        frames = []
        for path in sorted(glob.glob(os.path.join(raw_dir, "*.csv"))):
            df = pd.read_csv(path, dtype=str)
            for c in COLUMNS:
                if c not in df:
                    df[c] = None
            df["source"] = self.name
            df["reliability"] = df["reliability"].fillna("strong")
            df["sanctioned"] = df["sanctioned"].fillna("false").str.lower().isin(["1", "true", "yes"])
            df["source_detail"] = df["source_detail"].fillna(os.path.basename(path))
            bad = ~df["label_type"].isin(tx.LABEL_TYPES) & df["label_type"].notna()
            if bad.any():
                raise ValueError(f"{path}: неизвестные label_type {sorted(df.loc[bad, 'label_type'].unique())}")
            frames.append(df[COLUMNS])
        return pd.concat(frames) if frames else frame([])


class EllipticPP(Source):
    """Не метки типа, а licit/illicit: пишется в отдельную таблицу."""
    name = "ellipticpp"
    title = "Elliptic++ actors (Elmougy & Liu, KDD 2023)"
    url = "https://github.com/git-disl/EllipticPlusPlus"
    license = "не указана; ссылаться на статью arXiv:2306.06108"
    manual_files = ["wallets_classes.csv"]
    manual_hint = "скачать wallets_classes.csv (и при необходимости wallets_features.csv) с Google Drive по ссылке из README"

    def download(self, raw_dir):
        raise RuntimeError("Google Drive: " + self.manual_hint)

    def parse(self, raw_dir):
        df = pd.read_csv(find_file(raw_dir, self.manual_files), dtype={"address": str})
        df["class_name"] = df["class"].map({1: "illicit", 2: "licit", 3: "unknown"})
        return df



class RansomwarePC2019(Source):
    name = "ransomware_pc2019"
    title = "Ransomware seed/collector addresses (Paquet-Clouston, Haslhofer, Dupont 2019)"
    url = "https://github.com/behas/ransomware-dataset"
    license = "MIT (репозиторий); ссылаться на статью J. Cybersecurity 2019, doi:10.1093/cybsec/tyz003"
    manual_files = ["seed_addresses.*", "collector_addresses.*"]
    manual_hint = "скачать data/seed_addresses.csv и data/collector_addresses.csv (Git LFS, кнопка Download raw)"

    def download(self, raw_dir):
        raise RuntimeError("Git LFS: " + self.manual_hint)

    def parse(self, raw_dir):
        frames = []
        for pattern, kind, rel in [("seed_addresses.*", "seed", "strong"), ("collector_addresses.*", "collector", "weak")]:
            path = find_file(raw_dir, [pattern])
            if path is None:
                continue
            df = pd.read_csv(path, dtype=str)
            df.columns = [c.strip().lower() for c in df.columns]
            acol = next(c for c in df.columns if "address" in c)
            src = df["source"] if "source" in df else kind
            frames.append(pd.DataFrame({
                "address": df[acol].str.strip(), "entity_name": df["family"],
                "label_type": "ransomware_scam", "sanctioned": False,
                # seed — из отчётов (APWG, блоги), collector — найдены авторами по графу
                "reliability": rel, "label_date": None, "source": self.name,
                "source_label_raw": "ransomware|" + df["family"].fillna(""),
                "source_detail": kind + "; " + (src if isinstance(src, str) else src.fillna("")),
            }))
        return pd.concat(frames)[COLUMNS] if frames else frame([])


class MBAL(Source):
    name = "mbal"
    title = "MBAL: 10M crypto address label dataset (Kaggle, 2024), часть Bitcoin"
    url = "https://www.kaggle.com/datasets/yidongchaintoolai/mbal-10m-crypto-address-label-dataset"
    license = "условия страницы Kaggle; метки компании ChainTool, источник меток не раскрыт"
    manual_files = ["mbal_bitcoin_labels.csv"]
    manual_hint = ("скачать архив с Kaggle и выполнить "
                   "`python prep_mbal.py <архив.zip> data/raw/mbal/mbal_bitcoin_labels.csv`")

    def download(self, raw_dir):
        raise RuntimeError("Kaggle: " + self.manual_hint)

    def parse(self, raw_dir):
        df = pd.read_csv(find_file(raw_dir, self.manual_files), dtype=str).fillna("")
        cats = df["categories"].str.split(",")
        first = cats.map(lambda cs: next((c for c in tx.MBAL_ORDER if c in cs), None))
        out = pd.DataFrame({
            "address": df["address"],
            "entity_name": df["entity"].replace("", None),
            "label_type": first.map(tx.MBAL_MAP),
            "sanctioned": cats.map(lambda cs: bool(tx.MBAL_SANCTIONED & set(cs))),
            "reliability": df["mbal_source"].isin(tx.MBAL_STRONG_SOURCES).map({True: "strong", False: "weak"}),
            "label_date": "2024-02-08",  # дата файлов в архиве
            "source": self.name,
            "source_label_raw": df["categories"],
            "source_detail": "mbal_source=" + df["mbal_source"] + "; " + df["file"],
        })
        return out[COLUMNS]


class WalletExplorer(Source):
    name = "walletexplorer"
    title = "WalletExplorer.com: именованные кошельки (кластеры multi-input)"
    url = "https://www.walletexplorer.com"
    license = "открытый API без ключа; данные сайта, ссылаться на walletexplorer.com (A. Janda)"
    manual_files = ["wallets.csv"]
    manual_hint = ("запустить `python walletexplorer.py --out <папка>` там, где сайт доступен, "
                   "и положить папку в data/raw/walletexplorer/")

    def download(self, raw_dir):
        import walletexplorer
        sys.argv = ["walletexplorer.py", "--out", raw_dir]
        walletexplorer.main()
        return {"via": "walletexplorer api"}

    def parse(self, raw_dir):
        sections = dict(pd.read_csv(find_file(raw_dir, ["wallets.csv"])).values)
        counts_path = find_file(raw_dir, ["wallet_counts.csv"])
        fetched = (pd.read_csv(counts_path).set_index("wallet")["fetched_at"].str[:10].to_dict()
                   if counts_path else {})
        frames = []
        for path in sorted(glob.glob(os.path.join(raw_dir, "**", "addresses", "*.csv"), recursive=True)):
            df = pd.read_csv(path, dtype=str)
            if df.empty:
                continue
            wallet = os.path.basename(path)[:-4]
            section = sections.get(wallet, "unknown")
            # Kraken.com-old, Huobi.com-2, Just-Dice.com-cold -> одна сущность
            entity = re.sub(r"-(old\d*|cold\d*|\d+|output|incoming|original|hotwallet|old-hotwallet|fee)$", "",
                            wallet, flags=re.I)
            frames.append(pd.DataFrame({
                "address": df["address"], "entity_name": entity,
                "label_type": tx.walletexplorer_type(wallet, section), "sanctioned": False,
                "reliability": "strong",
                "label_date": fetched.get(wallet), "source": self.name,
                "source_label_raw": section + "|" + wallet,
                "source_detail": "wallet=" + wallet + "; incoming_txs=" + df["incoming_txs"].fillna(""),
            }))
        return pd.concat(frames)[COLUMNS] if frames else frame([])


class OKXPoR(Source):
    name = "okx_por"
    title = "OKX Proof of Reserves: BTC-адреса биржи, подписанные «I am an OKX address»"
    url = "https://www.okx.com/proof-of-reserves"
    license = "публикация биржи OKX"
    manual_files = ["okx_por_btc.csv"]
    manual_hint = ("скачать CSV снимков со страницы Proof of Reserves и выбрать строки BTC: "
                   "address,snapshot,height,amount,type → data/raw/okx_por/okx_por_btc.csv")

    def download(self, raw_dir):
        raise RuntimeError("OKX: " + self.manual_hint)

    def parse(self, raw_dir):
        df = pd.read_csv(find_file(raw_dir, self.manual_files), dtype=str).dropna(subset=["address"])
        df = df.sort_values("snapshot").groupby("address").agg(
            first=("snapshot", "first"), last=("snapshot", "last"), n=("snapshot", "nunique")).reset_index()
        return pd.DataFrame({
            "address": df["address"], "entity_name": "OKX", "label_type": "exchange", "sanctioned": False,
            "reliability": "strong",
            "label_date": pd.to_datetime(df["last"].str[:8]).dt.strftime("%Y-%m-%d"),
            "source": self.name, "source_label_raw": "OKX PoR",
            "source_detail": "snapshots " + df["first"].str[:8] + "–" + df["last"].str[:8] + ", n=" + df["n"].astype(str),
        })[COLUMNS]


class MiningPools(Source):
    name = "mining_pools"
    title = "Майнинг-пулы: адреса выплат из списков пулов и получатели coinbase в окне блоков"
    url = "https://github.com/bitcoin-data/mining-pools"
    license = "MIT (bitcoin-data/mining-pools, mempool/mining-pools); btccom/Blockchain-Known-Pools без лицензии"
    lists = {"bitcoin-data_pools.json": "bitcoin-data/mining-pools/generated/pools.json",
             "mempool_pools.json": "mempool/mining-pools/master/pools.json",
             "btccom_pools.json": "btccom/Blockchain-Known-Pools/master/pools.json"}
    manual_files = ["*pools.json", "coinbase_window.csv"]
    manual_hint = "python collect.py download --only mining_pools; coinbase_window.csv делает coinbase_labels.py"

    def download(self, raw_dir):
        os.makedirs(raw_dir, exist_ok=True)
        for f, path in self.lists.items():
            http_get("https://raw.githubusercontent.com/" + path, os.path.join(raw_dir, f))
        return {"via": "raw.githubusercontent.com"}

    def parse(self, raw_dir):
        named = {}
        for f in sorted(glob.glob(os.path.join(raw_dir, "*pools.json"))):
            date = dt.datetime.fromtimestamp(os.path.getmtime(f), dt.timezone.utc).strftime("%Y-%m-%d")
            for a, v in json.load(open(f, encoding="utf-8")).get("payout_addresses", {}).items():
                named.setdefault(a, (v.get("name"), date, os.path.basename(f)))
        rows = [{"address": a, "entity_name": n, "label_type": "mining", "sanctioned": False, "reliability": "strong",
                 "label_date": d, "source": self.name, "source_label_raw": "payout_address", "source_detail": f}
                for a, (n, d, f) in named.items()]
        # coinbase: выход coinbase-транзакции получает тот, кто нашёл блок, то есть пул (или соло-майнер)
        cb_path = find_file(raw_dir, ["coinbase_window.csv"])
        if cb_path:
            cb = pd.read_csv(cb_path, dtype={"addr": str})
            cb = cb[cb["addr"].notna() & (cb["value"] > 0)]
            g = cb.groupby("addr").agg(n=("tx", "nunique"), first=("height", "min"), last=("height", "max"),
                                       t=("time", "max")).reset_index()
            for r in g.itertuples():
                rows.append({"address": r.addr, "entity_name": named.get(r.addr, (None,))[0], "label_type": "mining",
                             "sanctioned": False, "reliability": "strong",
                             "label_date": dt.datetime.fromtimestamp(r.t, dt.timezone.utc).strftime("%Y-%m-%d"),
                             "source": self.name, "source_label_raw": "coinbase_output",
                             "source_detail": f"blocks {r.first}-{r.last}, coinbase n={r.n}"})
        return frame(rows)


SOURCES = [TagPacks(), OFAC(), BABD13(), Schnoering2025(), Ransomwhere(), BitcoinHeist(),
           RansomwarePC2019(), MBAL(), WalletExplorer(), OKXPoR(), MiningPools(), Manual(), EllipticPP()]
BY_NAME = {s.name: s for s in SOURCES}


# ------------------------------------------------------------------------ manifest

def read_manifest(raw_root):
    p = os.path.join(raw_root, "manifest.json")
    return json.load(open(p)) if os.path.exists(p) else {}


def write_manifest(raw_root, m):
    with open(os.path.join(raw_root, "manifest.json"), "w") as f:
        json.dump(m, f, ensure_ascii=False, indent=2)


def file_hashes(raw_dir):
    out = {}
    for p in sorted(glob.glob(os.path.join(raw_dir, "*"))):
        if os.path.isfile(p):
            out[os.path.basename(p)] = {"bytes": os.path.getsize(p), "sha256": sha256(p)}
    return out


# ---------------------------------------------------------------------------- steps

def cmd_download(args):
    raw_root = os.path.join(args.data_dir, "raw")
    os.makedirs(raw_root, exist_ok=True)
    manifest = read_manifest(raw_root)
    for s in pick(args.only):
        raw_dir = os.path.join(raw_root, s.name)
        os.makedirs(raw_dir, exist_ok=True)
        try:
            info = s.download(raw_dir)
            status = "downloaded"
        except Exception as e:  # noqa: BLE001 — недоступный источник не должен ронять весь сбор
            info, status = {"error": f"{type(e).__name__}: {e}"}, "failed"
            if s.available(raw_dir):
                status = "manual_present"
        entry = {"title": s.title, "url": s.url, "license": s.license, "status": status,
                 "checked_at": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"), **info}
        if status != "failed":
            entry["files"] = file_hashes(raw_dir)
        else:
            entry["manual"] = f"положите файл в {raw_dir}: {s.manual_hint}"
        manifest[s.name] = {**manifest.get(s.name, {}), **entry}
        log(f"{s.name}: {status}" + (f" — {entry.get('error')}" if status == "failed" else ""))
    write_manifest(raw_root, manifest)


def cmd_status(args):
    raw_root = os.path.join(args.data_dir, "raw")
    for s in SOURCES:
        ok = s.available(os.path.join(raw_root, s.name))
        print(f"{s.name:15s} {'есть' if ok else 'нет ':4s}  {s.title}" + ("" if ok else f"\n{'':21s}-> {s.manual_hint or 'python collect.py download'}"))


def normalize_addresses(df):
    parsed = df["address"].map(btcaddr.parse)
    df = df.assign(address=parsed.str[0], address_type=parsed.str[1])
    bad = df["address"].isna()
    dropped = df.loc[bad].groupby(["source", "address_type"]).size().rename("n").reset_index()
    return df.loc[~bad].copy(), dropped


def resolve(raw):
    """Одна строка на адрес: правило приоритета из data_schema_v1.md, раздел 3, п. 2."""
    typed = raw[raw["label_type"].notna()].copy()
    typed["_rel"] = (typed["reliability"] != "strong").astype(int)
    typed["_prio"] = typed["source"].map(tx.SOURCE_PRIORITY).fillna(9)
    typed["_date"] = pd.to_datetime(typed["label_date"], errors="coerce")
    typed = typed.sort_values(["address", "_rel", "_prio", "_date"], ascending=[True, True, True, False])

    agg = typed.groupby("address").agg(
        n_sources=("source", "nunique"),
        n_types=("label_type", "nunique"),
        all_types=("label_type", lambda s: "|".join(sorted(set(s)))),
        all_sources=("source", lambda s: "|".join(sorted(set(s)))),
    )
    strong_types = typed[typed["reliability"] == "strong"].groupby("address")["label_type"].nunique()
    best = typed.drop_duplicates("address").set_index("address")
    labels = best.join(agg)
    labels["conflict"] = labels["n_types"] > 1
    labels["strong_conflict"] = strong_types.reindex(labels.index).fillna(0) > 1

    sanct = raw.groupby("address")["sanctioned"].any()
    labels["sanctioned"] = sanct.reindex(labels.index).fillna(False)
    # адреса только с флагом sanctioned (без типа) тоже сохраняем: это признак
    only_sanct = sanct[sanct & ~sanct.index.isin(labels.index)].index
    extra = raw[raw["address"].isin(only_sanct)].drop_duplicates("address").set_index("address")
    extra = extra.assign(n_sources=1, n_types=0, all_types="", all_sources=extra["source"],
                         conflict=False, strong_conflict=False)
    labels = pd.concat([labels, extra])
    keep = ["address_type", "entity_name", "label_type", "sanctioned", "source", "reliability",
            "label_date", "source_label_raw", "n_sources", "all_sources", "all_types", "conflict", "strong_conflict"]
    return labels[keep].reset_index().rename(columns={"index": "address"})


def cmd_normalize(args):
    raw_root = os.path.join(args.data_dir, "raw")
    out = args.out_dir or os.path.join(args.data_dir, "processed")
    os.makedirs(out, exist_ok=True)
    manifest = read_manifest(raw_root)

    parts, used, ellpp = [], [], None
    for s in pick(args.only):
        raw_dir = os.path.join(raw_root, s.name)
        if not s.available(raw_dir):
            log(f"{s.name}: нет данных, пропускаю ({s.manual_hint or 'запустите download'})")
            continue
        df = s.parse(raw_dir)
        log(f"{s.name}: {len(df):,} строк")
        if s.name == "ellipticpp":
            ellpp = df
            continue
        parts.append(df)
        used.append(s.name)

    raw = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=COLUMNS)
    n_in = len(raw)
    raw, dropped = normalize_addresses(raw)
    raw = raw.drop_duplicates(["address", "source", "label_type", "entity_name", "sanctioned"])
    raw = raw[["address", "address_type"] + COLUMNS[1:]]
    for c in ["entity_name", "label_type", "label_date", "source_label_raw", "source_detail"]:
        raw[c] = raw[c].astype("string")
    labels = resolve(raw)

    raw.to_parquet(os.path.join(out, "labels_raw.parquet"), index=False)
    labels.to_parquet(os.path.join(out, "labels.parquet"), index=False)
    labels[labels["conflict"]].merge(raw, on="address", suffixes=("", "_src"))[
        ["address", "label_type_src", "source_src", "reliability_src", "source_label_raw_src", "strong_conflict"]
    ].to_csv(os.path.join(out, "labels_conflicts.csv"), index=False)
    if ellpp is not None:
        p = ellpp["address"].map(btcaddr.parse)
        ellpp = ellpp.assign(address_type=p.str[1], valid=p.str[0].notna())
        ellpp.to_parquet(os.path.join(out, "ellipticpp_addresses.parquet"), index=False)

    write_report(out, manifest, used, n_in, raw, labels, dropped, ellpp)
    log(f"готово: {len(labels):,} адресов -> {out}")


def write_report(out, manifest, used, n_in, raw, labels, dropped, ellpp):
    L = [f"# Отчёт о сборке меток\n", f"Сформирован {dt.datetime.now(dt.timezone.utc):%Y-%m-%d %H:%M} UTC скриптом `collect.py`.\n"]
    L.append("## Источники\n")
    L.append("| Источник | Статус | Версия / дата | Лицензия |\n|---|---|---|---|")
    for s in SOURCES:
        m = manifest.get(s.name, {})
        ver = m.get("commit", "")[:10] + (" от " + m["commit_date"][:10] if m.get("commit_date") else "")
        if not ver and m.get("files"):
            ver = ", ".join(f"{k} sha256:{v['sha256'][:12]}" for k, v in m["files"].items())
        st = "использован" if s.name in used or (s.name == "ellipticpp" and ellpp is not None) else {"failed": "нужен ручной файл", "manual_present": "файл есть"}.get(m.get("status"), "не скачан")
        L.append(f"| [{s.title}]({s.url}) | {st} | {ver or '—'} | {s.license} |")
    L.append(f"\n## Объём\n\n- Строк меток на входе: {n_in:,}\n- После проверки адресов и удаления дублей (`labels_raw`): {len(raw):,}\n"
             f"- Уникальных адресов в `labels`: {len(labels):,}, из них с типом: {labels['label_type'].notna().sum():,}, "
             f"с флагом sanctioned: {labels['sanctioned'].sum():,}\n"
             f"- Адресов с конфликтом типов: {labels['conflict'].sum():,} (между сильными метками: {labels['strong_conflict'].sum():,})\n")
    L.append("## Отброшенные адреса (не Bitcoin mainnet или ошибка контрольной суммы)\n")
    L.append(dropped.to_markdown(index=False) if len(dropped) else "Нет.")
    unm = raw[raw["label_type"].isna() & ~raw["sanctioned"]]
    if len(unm):
        L.append("\n## Метки без типа (не сопоставлены словарю, в `labels` не попадают)\n")
        L.append(unm.groupby(["source", "source_label_raw"]).size().sort_values(ascending=False)
                 .head(20).rename("n").reset_index().to_markdown(index=False))
    L.append("\n## Метки по источникам (`labels_raw`)\n")
    t = raw.assign(label_type=raw["label_type"].fillna("— (нет типа)")).pivot_table(
        index="label_type", columns="source", values="address", aggfunc="count", fill_value=0)
    L.append(t.to_markdown())
    L.append("\n## Итоговая таблица `labels`: тип × надёжность\n")
    t = labels.assign(label_type=labels["label_type"].fillna("— (только sanctioned)")).pivot_table(
        index="label_type", columns="reliability", values="address", aggfunc="count", fill_value=0)
    t["всего"] = t.sum(axis=1)
    L.append(t.to_markdown())
    L.append("\n## Концентрация по сущностям\n")
    L.append("Сколько разных сущностей (entity_name) в каждом типе и какую долю всех адресов типа даёт крупнейшая "
             "(адреса без имени сущности в долю не попадают). "
             "Если доля близка к 100 %, модель учится на одной сущности, а не на типе.\n")
    g = labels[labels["label_type"].notna()].groupby("label_type")
    conc = pd.DataFrame({
        "адресов": g.size(),
        "с именем, %": g["entity_name"].agg(lambda s: round(100 * s.notna().mean(), 1)),
        "сущностей": g["entity_name"].nunique(),
        "крупнейшая": g["entity_name"].agg(lambda s: s.value_counts().index[0] if s.notna().any() else "—"),
        "её доля, %": g["entity_name"].agg(lambda s: round(100 * s.value_counts().iloc[0] / len(s), 1) if s.notna().any() else 0),
    })
    L.append(conc.to_markdown())
    L.append("\n## Типы адресов (скрипт)\n")
    L.append(labels["address_type"].value_counts().to_frame("n").to_markdown())
    if ellpp is not None:
        L.append("\n## Elliptic++ (licit / illicit)\n")
        L.append(ellpp["class_name"].value_counts().to_frame("n").to_markdown())
    missing = [s for s in SOURCES if s.name not in used and not (s.name == "ellipticpp" and ellpp is not None)]
    if missing:
        L.append("\n## Чего не хватает\n")
        for s in missing:
            L.append(f"- **{s.name}** — {s.manual_hint or 'запустите download'}; положить в `raw/{s.name}/`.")
    open(os.path.join(out, "report.md"), "w").write("\n".join(L) + "\n")


def pick(only):
    if not only:
        return SOURCES
    names = [x.strip() for x in only.split(",") if x.strip()]
    unknown = set(names) - set(BY_NAME)
    if unknown:
        sys.exit(f"неизвестные источники: {sorted(unknown)}; есть: {list(BY_NAME)}")
    return [BY_NAME[n] for n in names]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["download", "normalize", "all", "status"])
    ap.add_argument("--data-dir", default=os.environ.get("DISS_DATA_DIR", os.path.join(HERE, "data")))
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--only", default=None, help="через запятую: " + ",".join(BY_NAME))
    args = ap.parse_args()
    if args.command in ("download", "all"):
        cmd_download(args)
    if args.command in ("normalize", "all"):
        cmd_normalize(args)
    if args.command == "status":
        cmd_status(args)


if __name__ == "__main__":
    main()
