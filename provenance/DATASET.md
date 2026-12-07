# How the datasets were built

The steps follow Section III.B–III.D of the paper. Every step is a script in this folder.

## 1. Labels (`1_labels/`)

`collect.py` downloads or reads the open sources (WalletExplorer, GraphSense TagPacks, BABD-13, Schnoering and Vazirgiannis 2025, MBAL, OFAC list, ransomware datasets, exchange proof-of-reserve lists, mining pool payout addresses) and writes one table with one row per address: address, owner name, original label, service type, label strength, source. For each downloaded file it records the source, date, commit and sha256 in `manifest.json`.

- `btcaddr.py` checks Base58Check / Bech32 / Bech32m checksums and drops invalid addresses.
- `taxonomy.py` maps the original labels to the eight service types and sets label strength (strong or weak).
- Duplicates are merged (strong before weak, then source priority, then the newer date). Addresses whose sources give different types are flagged as conflicts and excluded.
- `walletexplorer.py`, `walletexplorer_window.py`, `coinbase_labels.py`, `prep_mbal.py`: helpers for single sources.

Only strong, non-conflicting labels are used in the paper.

## 2. Transactions and features of the address dataset (`2_transactions_and_features/`)

1. `sample_addresses.py`: up to 1,000 labelled addresses per service from all years; 3,000 for the rare types (darknet market, mining, P2P service, ransomware or scam, mixer) and 3,000 per type for addresses with a type label only. Before sampling, whole services are set aside as the "unseen services" test set and about 20 (up to 30) addresses per remaining service as the "new addresses" test set.
2. `fetch_txs.py`: downloads the transaction history of every address from the public Esplora API (mempool.space, blockstream.info); resumable, with retries.
3. `features_tx.py` / `features_tx_safe.py`: computes the per-address features (activity, amounts, timing, wallet fingerprint, spending structure); `raw_feats.py`: counterparty features (shares of value exchanged with each service type, computed from pool labels only).
4. `merge_features.py`: merges the parts downloaded on two machines (no address appears in both).

## 3. Final assembly (`3_dataset_assembly/`)

- Addresses without any transaction are removed (no features can be computed for them).
- `fix_families.py`: wallets of one service listed under different names are merged (three BitPay wallets; two CryptoLocker sources), one ransomware family that is also an unseen service is removed from the pool, and BitPay is capped at 1,000 pool addresses like every other service.
- `e12_three_level.py` (`load_tx`, `feats`) and `feats_extra.py` select the 103 features; `build_al.py` writes the table used by the experiments (published as `address_features.parquet`).
- Entity dataset: `prep_blocks.py` exports blocks 600,000–605,999, `stage1_entities.py` merges addresses into entities by the multi-input heuristic with CoinJoin-like transactions excluded, `features.py` computes window features of entities. The labelled entities with at least 20 entities per type form `entity_features.parquet` (64,152 entities).

## What is not in the package and why

- Raw downloads of the label sources and raw transactions (several GB). They can be downloaded again by the scripts above; the raw transaction files are kept by the authors and are available on request.
- Bitcoin addresses and service names. Most labels come from sources without an open licence (WalletExplorer, BABD-13, MBAL, exchange proof-of-reserve lists), so the published table gives features, type, split and an anonymous service id only. 60 real addresses with openly licensed labels are given in `sample_addresses.csv` to check the features against the blockchain (`code/verify_sample.py`).

## Time zone of the timing features

All timing features (for example `night_share`, `weekend_share`, `recv_hour_std`, `active_days`) are computed from block times in UTC (`features_tx_safe.py --tz UTC`).
