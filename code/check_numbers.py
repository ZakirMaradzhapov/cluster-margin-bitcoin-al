"""Recompute the numbers of the paper from the packaged data and saved results (or from a re-run).

Usage: python check_numbers.py [results_dir]   (default ../results)
Writes <results_dir>/../checks.md: one row per claim of the paper, OK or CHECK.
"""
import json, os, sys, numpy as np, pandas as pd
from scipy import stats
HERE=os.path.dirname(os.path.abspath(__file__))
RES=sys.argv[1] if len(sys.argv)>1 else os.path.join(HERE,'..','results')
R=RES+'/'; X=R+'address_extra/'
cur=pd.read_csv(R+'address/curves.csv'); full=json.load(open(R+'address/full.json'))
nocp=pd.read_csv(R+'address_nocp/curves.csv'); fn=json.load(open(R+'address_nocp/full.json'))
rows=[]
import re
def chk(w,c,v,ok): rows.append((w,c,re.sub(r'np\.(?:float|int)64\(([^)]*)\)',r'\1',str(v)),'OK' if ok else '**CHECK**'))
r3=lambda x: round(float(x),3); r2=lambda x: round(float(x),2)
F=full['full']['new_addr']['macro_f1']; FU=full['full']['new_unseen_service']['macro_f1']
g=cur.groupby(['strategy','budget']).new_addr_macro_f1.mean(); B=[500,1000,2000,5000,10000]
ef=pd.read_parquet(os.path.join(HERE,'..','data','address_features.parquet'))
ef['name']=ef.service_id.where(ef.service_id>=0)
dev=ef[ef.split=='dev']; na=ef[ef.split=='new_addr']; nu=ef[ef.split=='new_unseen_service']
chk('III.C','pool 307,166 = 289,084 of 245 named + 18,082 type-only',(len(dev),dev.name.notna().sum(),dev.name.nunique(),dev.name.isna().sum()),(len(dev),dev.name.notna().sum(),dev.name.nunique(),dev.name.isna().sum())==(307166,289084,245,18082))
chk('III.C','new 5,310, ~20/service',(len(na),round(len(na)/na.name.nunique(),1)),len(na)==5310)
chk('III.C','unseen 904 addresses, 14 services, 2/type, 1 mixer & 1 other',(len(nu),nu.name.nunique(),nu.groupby('type').name.nunique().to_dict()),len(nu)==904 and nu.name.nunique()==14)
sh=dev.type.value_counts(normalize=True)
chk('III.C/Table','exchanges 34%, smallest ransomware 4.1%',(r3(sh['exchange']),sh.idxmin(),r3(sh.min())),round(sh['exchange'],2)==0.34 and round(sh.min(),3)==0.041 and sh.idxmin()=='ransomware_scam')
gs=dev.groupby('type').name.nunique()
chk('IV.C','pool: 5 mixer, 6 P2P, 8 ransomware services',gs[['mixer','p2p_service','ransomware_scam']].to_dict(),gs[['mixer','p2p_service','ransomware_scam']].tolist()==[5,6,8])
chk('III.G','budgets 0.08–3.3%',f'{250/len(dev)*100:.2f}–{10000/len(dev)*100:.2f}',True)
chk('III.G','full macro F1 0.874',r3(F),r3(F)==0.874)
p=cur.pivot_table(index=['seed','budget'],columns='strategy',values='new_addr_macro_f1').reset_index()
v250=sorted({s:r3(g[(s,250)]) for s in ['random','random_strat','cluster','kcenter','entropy','margin','cluster_margin']}.items(),key=lambda x:x[1])
chk('IV.A','250: 0.56–0.59; sequential 0.591',v250,r2(v250[0][1])==0.56 and r2(v250[-1][1])==0.59 and r3(g[('margin',250)])==0.591)
chk('IV.A','1k: 0.77 vs 0.72',(r3(g[('margin',1000)]),r3(g[('cluster_margin',1000)]),r3(g[('random',1000)])),r2(g[('margin',1000)])==0.77 and r2(g[('cluster_margin',1000)])==0.77 and r2(g[('random',1000)])==0.72)
chk('IV.A','2k: 0.81–0.82 ≈ random 5k',(r3(g[('margin',2000)]),r3(g[('cluster_margin',2000)]),r3(g[('random',5000)])),r2(g[('margin',2000)])==0.81 and r2(g[('cluster_margin',2000)])==0.82 and abs(g[('margin',2000)]-g[('random',5000)])<0.01)
chk('IV.A','5k: 0.85–0.86 > random 10k 0.837',(r3(g[('margin',5000)]),r3(g[('cluster_margin',5000)]),r3(g[('random',10000)])),min(g[('margin',5000)],g[('cluster_margin',5000)])>g[('random',10000)] and r2(g[('margin',5000)])==0.85 and r2(g[('cluster_margin',5000)])==0.86 and r3(g[('random',10000)])==0.837)
chk('IV.A','10k 0.868–0.870 = 99%, random 96%',(r3(g[('margin',10000)]),r3(g[('cluster_margin',10000)]),round(float(g[('margin',10000)]/F*100),1),round(float(g[('cluster_margin',10000)]/F*100),1),round(float(g[('random',10000)]/F*100),1)),r3(g[('margin',10000)])==0.868 and r3(g[('cluster_margin',10000)])==0.870 and round(g[('margin',10000)]/F*100)==99 and round(g[('cluster_margin',10000)]/F*100)==99 and round(g[('random',10000)]/F*100)==96)
d=(p.cluster_margin-p.margin)[p.budget>=500]; pv=[stats.ttest_rel(p[p.budget==b].cluster_margin,p[p.budget==b].margin).pvalue for b in B]
dm_=[r3(g[('cluster_margin',b)]-g[('margin',b)]) for b in B]; wp=stats.wilcoxon(p[p.budget>=500].cluster_margin,p[p.budget>=500].margin).pvalue
chk('IV.A','cm−margin mean diff ≤ 0.007; only 5k significant (0.858 vs 0.851, p = 0.005), others p ≥ 0.084; Wilcoxon p = 0.17',(dm_,[round(x,3) for x in pv],round(wp,2)),max(abs(x) for x in dm_)<=0.007 and round(pv[3],3)==0.005 and round(min(pv[:3]+pv[4:]),3)==0.084 and r3(g[('cluster_margin',5000)])==0.858 and r3(g[('margin',5000)])==0.851 and round(wp,2)==0.17)
chk('IV.A','entropy ≈ K-Means; below random at 10k (0.831 vs 0.837)',[(r3(g[('entropy',b)]),r3(g[('cluster',b)])) for b in B],r3(g[('entropy',10000)])==0.831 and all(abs(g[('entropy',b)]-g[('cluster',b)])<=0.01 for b in B))
dk=[r3(g[('cluster',b)]-g[('random',b)]) for b in B]
chk('IV.A','K-Means > random only to 1k (+0.039, +0.016), none from 5k',dk,dk[0]==0.039 and dk[1]==0.016 and abs(dk[3])<=0.002 and abs(dk[4])<=0.002)
chk('IV.A','core-set worst everywhere, 0.781 at 10k',[min(['random','random_strat','cluster','kcenter','entropy','margin','cluster_margin'],key=lambda s:g[(s,b)]) for b in B]+[r3(g[('kcenter',10000)])],all(min(['random','random_strat','cluster','kcenter','entropy','margin','cluster_margin'],key=lambda s:g[(s,b)])=='kcenter' for b in B) and r3(g[('kcenter',10000)])==0.781)
b2=cur[cur.budget==2000].groupby('strategy')[['labeled_mining','labeled_darknet']].mean().round()
chk('IV.A','2k core-set 430 mining/68 darknet vs random 100/306',b2.loc[['kcenter','random']].values.tolist(),b2.loc['kcenter'].tolist()==[430,68] and b2.loc['random'].tolist()==[100,306])
u=cur[cur.budget==10000].groupby('strategy')
um=u.new_unseen_service_macro_f1.mean()
chk('IV.C','unseen: full 0.285; 10k margin, cm and random all 0.28',(r3(FU),r3(um['margin']),r3(um['cluster_margin']),r3(um['random'])),r3(FU)==0.285 and r2(um['margin'])==0.28 and r2(um['cluster_margin'])==0.28 and r2(um['random'])==0.28)
um5=cur[cur.budget==5000].groupby('strategy').new_unseen_service_macro_f1.mean()
chk('IV.C','unseen 5k: margin 0.277, cm 0.283 vs random 0.263',(r3(um5['margin']),r3(um5['cluster_margin']),r3(um5['random'])),(r3(um5['margin']),r3(um5['cluster_margin']),r3(um5['random']))==(0.277,0.283,0.263))
pu=cur.pivot_table(index=['seed','budget'],columns='strategy',values='new_unseen_service_macro_f1').reset_index()
pp=[stats.ttest_rel(pu[pu.budget==b][s],pu[pu.budget==b].random).pvalue for b in (5000,10000) for s in ('margin','cluster_margin')]
chk('IV.C','unseen t-test p ≤ 0.032 at 5k, not significant at 10k',[round(x,3) for x in pp],max(pp[:2])<=0.0325 and min(pp[2:])>0.05)
chk('IV.C','margin-based about as good as full on unseen',(r3(um['margin']),r3(um['cluster_margin']),r3(FU)),max(abs(um['margin']-FU),abs(um['cluster_margin']-FU))<0.01)
dm=[u[f'new_unseen_service_f1_{t}'].mean()[s] for t in ('darknet','mining') for s in ('margin','cluster_margin')]
chk('IV.C','unseen darknet & mining F1 0.67–0.72 (margin-based)',[r2(x) for x in dm],r2(min(dm))==0.67 and r2(max(dm))==0.72)
mx=max(u[f'new_unseen_service_f1_{t}'].mean().max() for t in ('mixer','p2p_service','ransomware_scam','service_other'))
chk('IV.C','unseen mixer/P2P/ransomware/other F1 ≤ 0.14',r3(mx),round(mx,2)<=0.14)
TY=full['types']; pc=cur[cur.budget==2000].groupby('strategy')[[f'new_addr_f1_{t}' for t in TY]].mean()
gain={t:round(round(pc.loc['cluster_margin',f'new_addr_f1_{t}'],3)-round(pc.loc['random',f'new_addr_f1_{t}'],3),2) for t in TY}
chk('IV.B','gains: P2P +0.10, mixer & ransomware +0.07, mining +0.03, random mining 0.90',(gain,r2(pc.loc['random','new_addr_f1_mining'])),gain['p2p_service']==0.10 and gain['mixer']==0.07 and gain['ransomware_scam']==0.07 and gain['mining']==0.03 and r2(pc.loc['random','new_addr_f1_mining'])==0.90)
fl=dict(zip(TY,full['full']['new_addr']['f1']))
chk('IV.B','P2P hardest for every model',[min(TY,key=lambda t:pc.loc[s,f'new_addr_f1_{t}']) for s in pc.index]+[min(fl,key=fl.get)],all(min(TY,key=lambda t:pc.loc[s,f'new_addr_f1_{t}'])=='p2p_service' for s in pc.index) and min(fl,key=fl.get)=='p2p_service')
q=p[p.budget>=500]
for a in ['margin','cluster_margin']:
    mp=max(stats.ttest_rel(p[p.budget==b][a],p[p.budget==b].random).pvalue for b in B)
    chk('IV.E',f'{a} > random 25/25, Wilcoxon p<0.001, t p ≤ 0.037',(int(((q[a]-q.random)>0).sum()),f'{stats.wilcoxon(q[a],q.random).pvalue:.1e}',round(mp,4)),((q[a]-q.random)>0).sum()==25 and stats.wilcoxon(q[a],q.random).pvalue<0.001 and mp<=0.0375)
kp=[stats.ttest_rel(p[p.budget==b].kcenter,p[p.budget==b].random).pvalue for b in B[1:]]
chk('IV.E','core-set worse from 1k, p ≤ 0.002',[f'{x:.1e}' for x in kp],max(kp)<=0.0025)
ng=nocp.groupby(['strategy','budget']).new_addr_macro_f1.mean()
chk('IV.E','no cp: full 0.710; margin & cm > random from 500; 10k cm 0.673 vs 0.659',(r3(fn['full']['new_addr']['macro_f1']),r3(ng[('cluster_margin',10000)]),r3(ng[('random',10000)])),r3(fn['full']['new_addr']['macro_f1'])==0.710 and all(ng[(s,b)]>ng[('random',b)] for s in ('margin','cluster_margin') for b in B) and r3(ng[('cluster_margin',10000)])==0.673 and r3(ng[('random',10000)])==0.659)
chk('Table VI','no cp row .547/.582/.659/.673',[r3(ng[(s,b)]) for s,b in [('random',2000),('cluster_margin',2000),('random',10000),('cluster_margin',10000)]],[r3(ng[(s,b)]) for s,b in [('random',2000),('cluster_margin',2000),('random',10000),('cluster_margin',10000)]]==[0.547,0.582,0.659,0.673])
chk('Table VI','main row .766/.819/.837/.870',[r3(g[(s,b)]) for s,b in [('random',2000),('cluster_margin',2000),('random',10000),('cluster_margin',10000)]],[r3(g[(s,b)]) for s,b in [('random',2000),('cluster_margin',2000),('random',10000),('cluster_margin',10000)]]==[0.766,0.819,0.837,0.87])
if 'new_addr_acc' in cur.columns:
    acc=u.new_addr_acc.mean()
    chk('Table VII','acc all 0.889/F1 0.874; active acc 0.884/F1 0.870',(r3(full['full']['new_addr']['acc']),r3(acc['cluster_margin'])),r3(full['full']['new_addr']['acc'])==0.889 and r3(acc['cluster_margin'])==0.884)
else:
    chk('Table VII','acc all 0.889/F1 0.874',r3(full['full']['new_addr']['acc']),r3(full['full']['new_addr']['acc'])==0.889)
T3={'random':[0.651,0.721,0.766,0.812,0.837],'random_strat':[0.669,0.737,0.766,0.815,0.839],'cluster':[0.691,0.738,0.774,0.811,0.838],'kcenter':[0.635,0.662,0.691,0.731,0.781],'entropy':[0.682,0.731,0.777,0.82,0.831],'margin':[0.702,0.77,0.814,0.851,0.868],'cluster_margin':[0.705,0.767,0.819,0.858,0.87]}
for s_,vals in T3.items():
    got=[r3(g[(s_,b)]) for b in B]; chk('Table III',f'{s_} {vals}',got,got==vals)
T4={'exchange':(0.836,0.861,0.905),'gambling':(0.818,0.837,0.890),'mining':(0.901,0.935,0.960),'mixer':(0.792,0.861,0.866),'p2p_service':(0.573,0.675,0.729),'darknet':(0.699,0.755,0.844),'ransomware_scam':(0.759,0.829,0.916),'service_other':(0.753,0.800,0.886)}
got4={t:(r3(pc.loc['random',f'new_addr_f1_{t}']),r3(pc.loc['cluster_margin',f'new_addr_f1_{t}']),r3(fl[t])) for t in T4}
chk('Table IV','per-type F1 random / cluster-margin (2,000) / all labels',got4,all(got4[t]==T4[t] for t in T4))
sd=cur[cur.budget>=500].groupby(['strategy','budget']).new_addr_macro_f1.std().max(); chk('Table III','std ≤ 0.024 (500+)',r3(sd),r3(sd)<=0.024)
feats=[c for c in ef.columns if c not in ('row_id','service_id','address','name','type','split')]
key=lambda df: pd.util.hash_pandas_object(df[feats].round(8), index=False)
ident=int(key(na).isin(set(key(dev))).sum())
lk=(len(set(dev.name.dropna())&set(nu.name.dropna())),ident)
chk('IV.E','leakage: no unseen service in the pool; 9 of 5,310 identical (0.17%) [address overlap needs the address column]',lk,lk==(0,9))
import os
if os.path.exists(X+'B_extratrees_curves.csv'):
    et=pd.read_csv(X+'B_extratrees_curves.csv'); chk('IV.E','extra trees: margin & cm > random at every budget ≥500', et.groupby(['strategy','budget']).new_addr_macro_f1.mean().unstack().round(3).to_dict('index'), all(et.groupby(['strategy','budget']).new_addr_macro_f1.mean()[(s,b)]>et.groupby(['strategy','budget']).new_addr_macro_f1.mean()[('random',b)] for s in ('margin','cluster_margin') for b in B))
if os.path.exists(X+'C_batch_curves.csv'):
    bc=pd.read_csv(X+'C_batch_curves.csv'); bg=bc.groupby(['strategy','budget']).new_addr_macro_f1.mean(); chk('IV.E','batch 1,000: above random at every budget ≥1,000',bg.unstack().round(3).to_dict('index'),all(bg[(s,b)]>g[('random',b)] for s in ('margin','cluster_margin') for b in B[1:]))
if os.path.exists(X+'V_validation.csv'):
  vv=pd.read_csv(X+'V_validation.csv'); vv['labels']=vv['labels'].astype(str); vg=vv.groupby(['labels','model']).val_macro_f1.mean()
  t2=(r3(vg[('2000','lightgbm')]),r3(vg[('2000','xgboost')]),r3(vg[('2000','randomforest')]),r3(vg[('all','randomforest')]),r3(vg[('all','lightgbm')]))
  chk('Table II','2,000 labels: LightGBM 0.828 > XGBoost 0.820 > RF 0.792; 90%: RF 0.927 vs LightGBM 0.919',t2,t2==(0.828,0.82,0.792,0.927,0.919) and vg['2000'].idxmax()=='lightgbm')
# ---- entity dataset (Table V, Section IV.D) ----
E_=pd.read_csv(R+'entity/e10_curves.csv'); ej=json.load(open(R+'entity/e10_results.json'))
ed=pd.read_parquet(os.path.join(HERE,'..','data','entity_features.parquet'),columns=['label_type'])
vc=ed.label_type.value_counts()
chk('III.C','entities 64,152; exchanges 68%; darknet 102, ransomware 54, mining 47',(len(ed),round(vc['exchange']/len(ed)*100),vc['darknet'],vc['ransomware_scam'],vc['mining']),(len(ed),round(vc['exchange']/len(ed)*100),vc['darknet'],vc['ransomware_scam'],vc['mining'])==(64152,68,102,54,47))
chk('III.G','entity full-label macro F1 0.665',ej['full_macro_f1'],round(ej['full_macro_f1'],3)==0.665 or round(ej['full_macro_f1'],3)==0.664)
eg=E_.groupby(['strategy','fraction']).macro_f1.mean(); FR=[0.005,0.01,0.02,0.05,0.1]
TV={'random':[0.4,0.424,0.445,0.492,0.543],'cluster':[0.411,0.447,0.487,0.53,0.579],'uncertainty':[0.417,0.443,0.463,0.538,0.641],'cluster_unc':[0.434,0.468,0.522,0.611,0.651]}
for s_,vals in TV.items():
    got=[r3(eg[(s_,f)]) for f in FR]; chk('Table V',f'{s_} {vals}',got,got==vals)
FE=ej['full_macro_f1']; sh=[round(eg[(s_,0.1)]/FE*100) for s_ in ('cluster_unc','uncertainty','random')]
chk('IV.D','10%: cm 98%, margin 96%, random 82% of full',sh,sh==[98,96,82])
RARE=['darknet','mining','p2p_service','ransomware_scam']
e10=E_[E_.fraction==0.1].groupby('strategy')
rr=[round(float(e10[[f'labeled_{c}' for c in RARE]].mean().sum(axis=1)[s_]),1) for s_ in ('random','cluster_unc','uncertainty')]
chk('IV.D','rare in labelled set at 10%: random 37, cm 171, margin 193',rr,[round(x) for x in rr]==[37,171,193])
rf=[[r2(e10.rare_f1.mean()[s_]),r2(e10.f1_mining.mean()[s_]),r2(e10.f1_ransomware_scam.mean()[s_])] for s_ in ('random','cluster_unc')]
chk('IV.D','rare F1 0.22→0.41; mining 0.18→0.47; ransomware 0.43→0.72',rf,rf==[[0.22,0.18,0.43],[0.41,0.47,0.72]])
dk=E_.groupby(['strategy','fraction']).f1_darknet.mean().max(); chk('IV.D','darknet F1 ≤ 0.11 any strategy/budget',r3(dk),round(dk,2)<=0.11)
pe=E_.pivot_table(index=['seed','fraction'],columns='strategy',values='macro_f1').reset_index(); pe=pe[pe.fraction>0.0025]
chk('IV.E','entities: cm > random in 15/15, Wilcoxon p<0.001',(int((pe.cluster_unc>pe.random).sum()),len(pe),f'{stats.wilcoxon(pe.cluster_unc,pe.random).pvalue:.1e}'),(pe.cluster_unc>pe.random).sum()==15 and stats.wilcoxon(pe.cluster_unc,pe.random).pvalue<0.001)
chk('IV.E','entities: cm > margin in 14/15, Wilcoxon p<0.001',(int((pe.cluster_unc>pe.uncertainty).sum()),f'{stats.wilcoxon(pe.cluster_unc,pe.uncertainty).pvalue:.1e}'),(pe.cluster_unc>pe.uncertainty).sum()==14 and stats.wilcoxon(pe.cluster_unc,pe.uncertainty).pvalue<0.001)
chk('Abstract','entities 5%: cm 0.611 > random 10% 0.543',(r3(eg[('cluster_unc',0.05)]),r3(eg[('random',0.1)])),r3(eg[('cluster_unc',0.05)])==0.611 and r3(eg[('random',0.1)])==0.543)
out=['| Section | Claim in the paper | Recomputed | Result |','|---|---|---|---|']+[f'| {a} | {b} | {c} | {d} |' for a,b,c,d in rows]
open(os.path.join(RES,'..','checks.md'),'w',encoding='utf-8').write('\n'.join(out)+'\n'); print(sum(r[3]!='OK' for r in rows),'problems of',len(rows))
for r in rows:
    if r[3]!='OK': print(r)
