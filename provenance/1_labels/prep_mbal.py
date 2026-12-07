"""Выжимка меток Bitcoin из архива MBAL (Kaggle, yidongchaintoolai) для collect.py.

Архив весит ~1 ГБ, поэтому его не копируют целиком, а превращают в небольшой CSV:
    python prep_mbal.py "MBAL 10 millions crypto address label dataset.zip" mbal_bitcoin_labels.csv
Результат кладётся в DATA_DIR/raw/mbal/.

Особенность MBAL: в основном файле dataset_10m_ads.csv все адреса Bitcoin приведены
к нижнему регистру. Для Bech32 (bc1...) это не важно, а адреса Base58 (1..., 3...)
регистрозависимы и в таком виде недействительны. Правильный регистр есть в файлах
эксперимента exp1_bitcoin_*_dd.csv, поэтому:
  - адрес берётся из exp1 (правильный регистр) или из основного файла, если это bech32;
  - категория, сущность и тип источника (ground_truth / external / heuristic)
    берутся из основного файла по совпадению адреса в нижнем регистре;
  - строки exp1 с категорией unknown пропускаются (это неразмеченные адреса).
"""
import csv
import io
import sys
import zipfile

MAIN = "dataset_10m_ads.csv"
EXP = ["exp1_bitcoin_sample_train_mbal_dd.csv", "exp1_bitcoin_sample_test_dd.csv"]


def rows(z, name):
    with z.open(name) as f:
        yield from csv.DictReader(io.TextIOWrapper(f, encoding="utf-8", errors="replace"))


def main(zip_path, out_path):
    z = zipfile.ZipFile(zip_path)
    main_by_lower = {}
    for r in rows(z, MAIN):
        if r["chain"] == "bitcoin_mainnet":
            main_by_lower[r["address"].lower()] = (r["categories"], r["entity"], r["source"])
    print("основной файл, Bitcoin:", len(main_by_lower), file=sys.stderr)

    out = {}
    for name in EXP:
        for r in rows(z, name):
            if r["category"] == "unknown":
                continue
            cat, ent, src = main_by_lower.get(r["address"].lower(), (r["category"], "", "exp1_only"))
            out.setdefault(r["address"], (cat, ent, src, name))
    n_exp = len(out)
    for low, (cat, ent, src) in main_by_lower.items():
        if low.startswith("bc1") and low not in out:
            out[low] = (cat, ent, src, MAIN)
    print("из exp1:", n_exp, "добавлено bech32 из основного:", len(out) - n_exp, file=sys.stderr)

    with open(out_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["address", "categories", "entity", "mbal_source", "file"])
        for a, v in out.items():
            w.writerow([a, *v])


if __name__ == "__main__":
    main(*sys.argv[1:3])
