# Data

The data are published separately: https://doi.org/10.5281/zenodo.24948812. Download into this folder:

- `address_features.parquet`: 313,380 addresses (pool, new addresses, unseen services) with 103 features, service type, split and an anonymous service id;
- `entity_features.parquet`: 64,152 labelled entities of blocks 600,000–605,999 with window features.

`sample_addresses.csv` (already here): 60 real addresses with openly licensed labels; `code/verify_sample.py` recomputes their features from the blockchain and compares them with `address_features.parquet`.
