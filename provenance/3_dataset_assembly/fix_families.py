# v20: объединение одного сервиса/семейства под разными именами и устранение утечки в «незнакомые сервисы».
# bitpay, bitpaycomold2, bitpaycomold3 -> bitpay (один сервис BitPay; bitpaycomold2 был «незнакомым», но BitPay в обучении)
# montrealcryptolocker -> cryptolocker (одно семейство вымогателей из двух источников)
# paduacryptowall исключён: то же семейство, что отложенный целиком cryptowall
import pandas as pd, numpy as np
def fix(df):
    df = df.copy()
    df = df[df.entity != 'paduacryptowall']
    b2 = df.entity == 'bitpaycomold2'
    df.loc[b2, 'split'] = 'holdout_addr'
    df.loc[df.entity.isin(['bitpaycomold2', 'bitpaycomold3']), 'entity'] = 'bitpay'
    df.loc[df.entity == 'bitpay', 'entity_raw'] = 'BitPay.com'
    df.loc[df.entity == 'montrealcryptolocker', 'entity'] = 'cryptolocker'
    df.loc[df.entity == 'cryptolocker', 'entity_raw'] = 'CryptoLocker'
    # BitPay: не больше 1 000 адресов в обучении, как у остальных сервисов
    dev = df[(df.entity == 'bitpay') & df.split.isin(['train', 'test'])]
    keep = dev.sample(1000, random_state=0).index
    df = df.drop(dev.index.difference(keep))
    return df.reset_index(drop=True)
a = pd.read_parquet('pre_fix/address_features_nonempty.parquet'); fa = fix(a)
m = pd.read_parquet('pre_fix/merged_nonempty_rfp.parquet'); fm = fix(m)
assert (fa.address.values == fm.address.values).all()
fa.to_parquet('address_features_nonempty.parquet'); fm.to_parquet('merged_nonempty_rfp.parquet'); fa.to_parquet('e17/af.parquet')
x = fa[fa.label_type.notna() & (fa.label_type != 'individual')]
print(len(fa), x.split.value_counts().to_dict(), 'services dev', x[x.split.isin(['train','test'])].entity.nunique(),
      'unseen', x[x.split=='holdout_entity'].entity.nunique())
print(x[x.split.isin(['train','test'])].label_type.value_counts().to_dict())
print(x[x.split=='holdout_addr'].licit.value_counts().to_dict(), x[x.split=='holdout_entity'].licit.value_counts().to_dict())
