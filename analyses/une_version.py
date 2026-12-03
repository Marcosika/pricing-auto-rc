"""Garder une seule version ou les trois (poids 1/3) : indicateurs, relativités BonusMalus, D² d'un GLM fréquence en validation croisée groupée.

À lancer depuis la racine du dépôt : python analyses/une_version.py
"""
import sys, numpy as np, pandas as pd
from sklearn.model_selection import GroupKFold
from sklearn.linear_model import PoissonRegressor
d=pd.read_parquet("data/pricing_train.parquet"); d["Year"]=d.Year.astype(int)
print("== Indicateurs selon la version gardée")
k=d.groupby("version").agg(freq=("nb_sinistres_RC","mean"),pp=("charge_RC","mean"),pp_ec=("charge_RC_ecretee","mean"))
k["recharg"]=d.groupby("version").charge_RC.sum()/d.groupby("version").charge_RC_ecretee.sum()
k.loc["moyenne 3 versions"]=[d.nb_sinistres_RC.mean(),d.charge_RC.mean(),d.charge_RC_ecretee.mean(),d.charge_RC.sum()/d.charge_RC_ecretee.sum()]
print(k.round(4))
print("== Relativités de fréquence (vs moyenne) selon la version, BonusMalus en tranches")
d["bm"]=pd.cut(d.BonusMalus,[0,50,60,70,85,100,999],labels=["50","51-60","61-70","71-85","86-100",">100"])
r=d.groupby(["bm","version"],observed=True).nb_sinistres_RC.mean().unstack()/d.groupby("version").nb_sinistres_RC.mean()
print(r.round(3))
print("== GLM Poisson fréquence, validation croisée groupée par IDpol (5 plis), test = les 3 versions des polices exclues")
feat_num=["DrivAge","BonusMalus","VehAge"]; feat_cat=["LicenceNb","PayFreq","VehClass","VehPower","VehGas","VehUsage","Garage","Area","Region","Channel","DrivGender"]
X=pd.get_dummies(d[feat_cat].astype(str),drop_first=True).astype(float)
for c in feat_num: X[c]=(d[c]-d[c].mean())/d[c].std()
y=d.nb_sinistres_RC.values
def dev(y,mu): mu=np.clip(mu,1e-12,None); t=np.zeros_like(mu); p=y>0; t[p]=y[p]*np.log(y[p]/mu[p]); return 2*np.sum(t-(y-mu))
res={k:[] for k in ["version a seule","version b seule","version c seule","3 versions, poids 1/3"]}
for tr,te in GroupKFold(5).split(X,y,groups=d.IDpol):
    d0=dev(y[te],np.full(len(te),y[tr].mean()))
    for nom in res:
        if nom.startswith("version"):
            v=nom.split()[1]; idx=tr[d.version.values[tr]==v]; w=None
        else: idx=tr; w=np.full(len(tr),1/3)
        m=PoissonRegressor(alpha=1e-4,max_iter=1000).fit(X.values[idx],y[idx],sample_weight=w)
        res[nom].append(1-dev(y[te],m.predict(X.values[te]))/d0)
for nom,v in res.items(): print(f"{nom:22s} D² moyen {np.mean(v):.5f}  (écart-type entre plis {np.std(v):.5f})")
