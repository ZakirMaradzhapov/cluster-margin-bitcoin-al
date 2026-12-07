"""Единый словарь типов (data_schema_v1.md, раздел 2) и правила надёжности меток.

Каждая метка источника приводится к одному из типов LABEL_TYPES или к None
(метка сохраняется в labels_raw, но не участвует в обучении). Флаг sanctioned
по схеме — дополнительный признак, а не класс.
"""

LABEL_TYPES = [
    "exchange", "p2p_service", "gambling", "mining", "darknet",
    "mixer", "ransomware_scam", "individual", "service_other",
]

# ---- BABD-13 (Xiang et al., IEEE TIFS 2024) --------------------------------
# Номер класса в BABD-13.csv сопоставляется с названием по размеру класса:
# размеры всех 13 классов различны (см. статью и страницу Kaggle).
BABD13_CLASS_SIZES = {
    "Centralized Exchange": 300000,
    "Gambling": 105257,
    "Cyber-Security Service": 91617,
    "Darknet Market": 13861,
    "Tumbler": 12412,
    "P2P Financial Service": 9309,
    "Blackmail": 8686,
    "Mining Pool": 1580,
    "Individual Wallet": 1502,
    "P2P Financial Infrastructure": 180,
    "Government Criminal Blacklist": 27,
    "Money Laundering": 16,
    "Ponzi Scheme": 15,
}
BABD13_MAP = {
    "Centralized Exchange": "exchange",
    "Gambling": "gambling",
    "Cyber-Security Service": "service_other",
    "Darknet Market": "darknet",
    "Tumbler": "mixer",
    "P2P Financial Service": "p2p_service",
    "P2P Financial Infrastructure": "p2p_service",
    "Blackmail": "ransomware_scam",
    "Ponzi Scheme": "ransomware_scam",
    "Mining Pool": "mining",
    "Individual Wallet": "individual",
    "Government Criminal Blacklist": None,   # -> sanctioned
    "Money Laundering": None,                # -> sanctioned
}
BABD13_SANCTIONED = {"Government Criminal Blacklist", "Money Laundering"}

# ---- GraphSense TagPacks (таксономия INTERPOL/GraphSense) -----------------
TAGPACK_CATEGORY_MAP = {
    "exchange": "exchange",
    "miner": "mining",
    "mining_service": "mining",
    "coinjoin": "mixer",
    "mixing_service": "mixer",
    "market": "darknet",
    "shop": "service_other",
    "gambling": "gambling",
    "wallet_service": "service_other",
    "service": "service_other",
    "payment_processor": "service_other",
    "faucet": "service_other",
    "bridge": "service_other",
    "atm": "p2p_service",
    "otc_broker": "p2p_service",
    "user": "individual",
    "perpetrator": None,
    "organization": None,
    "sanction": None,  # -> sanctioned
}
# Если категории нет, тип берётся из поля abuse (вид злоупотребления).
TAGPACK_ABUSE_MAP = {
    "ransomware": "ransomware_scam",
    "sextortion": "ransomware_scam",
    "scam": "ransomware_scam",
    "ponzi_scheme": "ransomware_scam",
    "phishing": "ransomware_scam",
    "honeypot": "ransomware_scam",
}
# Пакеты, целиком состоящие из санкционных адресов: категория user в них — заглушка,
# а не «индивидуальный кошелёк», поэтому тип не ставится, только флаг sanctioned.
TAGPACK_SANCTION_PACKS = {"ofac.yaml", "aidecisions_ofac.yaml"}
# confidence в TagPacks: официальные данные сервиса, власти, расследования -> strong
TAGPACK_STRONG_CONFIDENCE = {"ownership", "override", "authority_data", "service_data", "forensic"}

# ---- Schnoering & Vazirgiannis 2025 (Scientific Data) ----------------------
SCHNOERING_MAP = {
    "individual": "individual",
    "mining": "mining",
    "exchange": "exchange",
    "marketplace": "darknet",
    "gambling": "gambling",
    "bet": "gambling",
    "faucet": "service_other",
    "bridge": "service_other",
    "mixer": "mixer",
    "ponzi": "ransomware_scam",
    "ransomware": "ransomware_scam",
}
# Метки из постов BitcoinTalk размечены LLM — авторы предупреждают об ошибках, поэтому
# они слабые; остальные источники (SDN, биржи, coinbase-сообщения, WBTC, наборы
# по вымогателям) — сильные. Если столбца source нет, слабыми считаются Individual.
SCHNOERING_WEAK_SOURCES = {"bitcointalk"}
SCHNOERING_WEAK = {"individual"}

# ---- MBAL (Kaggle yidongchaintoolai, 2024) --------------------------------
# У адреса может быть несколько категорий через запятую; берётся первая по этому
# порядку (сначала более специфичные и нелегальные типы, затем сервисы).
MBAL_ORDER = ["mixer", "darknet", "ransom", "scam", "phishing", "mining_pool", "gambling", "cex",
              "payments", "lending", "dex", "bridging", "wallet", "yield", "business_or_services",
              "merchant", "token_sale", "infra"]
MBAL_MAP = {
    "mixer": "mixer", "darknet": "darknet", "ransom": "ransomware_scam", "scam": "ransomware_scam",
    "phishing": "ransomware_scam", "mining_pool": "mining", "gambling": "gambling", "cex": "exchange",
    "payments": "service_other", "lending": "service_other", "dex": "service_other",
    "bridging": "service_other", "wallet": "service_other", "yield": "service_other",
    "business_or_services": "service_other", "merchant": "service_other", "token_sale": "service_other",
    "infra": "service_other",
    # theft, high_risk, terrorism — не тип, только исходная метка
}
MBAL_SANCTIONED = {"sanctioned", "terrorism"}
# mbal_source: ground_truth / external / heuristic / exp1_only (нет в основном файле)
MBAL_STRONG_SOURCES = {"ground_truth"}

# ---- WalletExplorer.com --------------------------------------------------
# Разделы главной страницы; для Services/others и Old/historic тип уточняется
# по ключевым словам в имени кошелька (первое совпадение по порядку).
WE_SECTION_MAP = {"Exchanges": "exchange", "Pools": "mining", "Gambling": "gambling"}
WE_KEYWORDS = [
    ("mixer", ["mixer", "fog", "launder", "coin-swap"]),
    ("darknet", ["market", "crimenet", "silkroad", "agora", "evolution", "abraxas", "alphabay",
                 "nucleus", "babylon", "vic-socks", "securevpn", "vip72"]),
    ("ransomware_scam", ["cryptolocker", "ponzi", "pirateat40", "10xbitco"]),
    ("gambling", ["dice", "bet", "casino", "roulette", "poker", "lucky", "mines", "chainroll", "playt.in",
                  "satoshi-karoshi", "royale", "bitzillions", "bitaces", "bitmillions", "pinballcoin",
                  "sealswithclubs", "updown", "bitoomba", "coin-sweeper", "bitelfin", "admiralcoin"]),
    ("mining", ["pool", "deepbit", "btcguild", "50btc", "polmine", "asicminer", "cloudhashing",
                "cryptominer", "cryptcominer", "cryptomine", "genesis-mining", "hashnest"]),
    ("exchange", ["mintpal", "mcxnow", "justcoin", "allcoin", "bitcoin-24", "cryptorush", "coin.mx",
                  "crypto-trade", "vaultofsatoshi", "bityes", "allcrypt", "bitcoinica", "masterxchange",
                  "comkort", "coinmkt", "btct.com", "dgex", "btcexchange", "smenarna", "europex", "brawker",
                  "bitcash.cz", "mpex", "paymium", "bitnz", "bitoex", "leancy", "dagensia", "actioncrypto", "birwo", "cryptostocks"]),
]
WE_DEFAULT = "service_other"   # кошельки, платёжные шлюзы, сокращатели ссылок и т.п.
# P2P-площадки (обмен между людьми) и P2P-кредитование: на сайте они лежат в Exchanges и Services/others,
# но по единому словарю (data_schema_v1, табл. 2) это p2p_service, как P2P Financial Service в BABD-13.
WE_P2P = ["localbitcoins", "paxful", "bitzlato", "bitbargain", "bitcoinp2p", "btcjam", "loanbase", "bitbond",
          "btclend"]


def walletexplorer_type(wallet, section):
    name = wallet.lower()
    if any(k in name for k in WE_P2P):
        return "p2p_service"
    if section in ("Services/others", "Old/historic", "unknown"):
        for t, keys in WE_KEYWORDS:
            if any(k in name for k in keys):
                return t
        return WE_DEFAULT
    return WE_SECTION_MAP.get(section, WE_DEFAULT)


# Приоритет источников при конфликте (меньше — важнее). Сначала сравнивается
# надёжность (strong > weak), затем приоритет, затем более свежая дата.
SOURCE_PRIORITY = {
    "ofac": 1,
    "manual": 2,          # proof of reserves и другие официальные публикации
    "tagpacks": 3,
    "babd13": 4,
    "ransomwhere": 4,
    "bitcoinheist": 5,
    "schnoering2025": 6,
    "ransomware_pc2019": 4,
    "mbal": 7,
    "walletexplorer": 3,
    "okx_por": 2,         # адреса подписаны ключом биржи
    "mining_pools": 2,    # списки пулов и получатели coinbase
}

# Санкционированные организации из sdn.csv, чей тип ясен из материалов OFAC.
# Остальные записи SDN (в основном физлица) получают только флаг sanctioned.
SDN_ENTITY_TYPES = {
    "SUEX OTC, S.R.O.": "exchange",
    "CHATEX": "exchange",
    "GARANTEX EUROPE OU": "exchange",
    "CRYPTEX": "exchange",
    "HYDRA MARKET": "darknet",
    "BLENDER.IO": "mixer",
    "SINBAD": "mixer",
}
