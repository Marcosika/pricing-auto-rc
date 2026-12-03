"""Impact d'ignorer la colonne version : rechargement, volume apparent, fuite d'un découpage ligne à ligne, D² LightGBM ligne à ligne vs groupé.

À lancer depuis la racine du dépôt : python analyses/sans_version.py
"""
import sys, numpy as np, pandas as pd, lightgbm as lgb
from sklearn.model_selection import GroupShuffleSplit, ShuffleSplit
d=pd.read_parquet("data/pricing_train.parquet"); d["Year"]=d.Year.astype(int)
print("== 1. Rechargement")
f=lambda g: g.charge_RC.sum()/g.charge_RC_ecretee.sum()
print("toutes lignes, version ignorée :", round(f(d),4))
for v,g in d.groupby("version"): print(" version",v,"seule :", round(f(g),4))
print("graves (>50000) vus si on ignore version :", (d.charge_RC>50000).sum(), "| distincts :", d.loc[d.charge_RC>50000,"charge_RC"].nunique())
print("== 2. Volume apparent")
print("lignes", len(d), "| polices-années réelles", d[["IDpol","Year"]].drop_duplicates().shape[0], "| sinistres vus", int(d.nb_sinistres_RC.sum()), "| sinistres par version ≈", round(d.nb_sinistres_RC.sum()/3))
for c,m in [("VehPower","P5"),("Area","A9")]:
    g=d[d[c]==m]; n=g.nb_sinistres_RC.sum(); e=len(g)
    print(f"{c}={m}: fréquence {n/e:.4f} | ±2σ en ignorant version {2*np.sqrt(n)/e:.4f} | ±2σ réel (÷3) {2*np.sqrt(n/3)/(e/3):.4f}")
print("== 3. Fuite si on découpe ligne à ligne (20 % en validation)")
tr,te=next(ShuffleSplit(1,test_size=0.2,random_state=0).split(d))
key=d.IDpol+"_"+d.Year.astype(str)
feat=["DrivAge","BonusMalus","LicenceNb","VehAge","DrivGender","PayFreq","VehClass","VehPower","VehGas","VehUsage","Garage","Area","Region","Channel"]
sig=d[feat+["nb_sinistres_RC"]].astype(str).agg("|".join,axis=1)+key
print("lignes de validation dont la même police-année est en apprentissage :", round(key.iloc[te].isin(set(key.iloc[tr])).mean()*100,1),"%")
print("lignes de validation avec une copie EXACTE (variables + sinistres) en apprentissage :", round(sig.iloc[te].isin(set(sig.iloc[tr])).mean()*100,1),"%")
X=d[feat].copy()
for c in X.select_dtypes("object"): X[c]=X[c].astype("category")
X["id"]=d.IDpol.str.split(".").str[0].astype(float)  # identifiant : ne devrait rien apprendre
y=d.nb_sinistres_RC
def dev(y,mu): mu=np.clip(mu,1e-9,None); return 2*np.sum(np.where(y>0,y*np.log(y/mu),0)-(y-mu))
print("== 4. Effet sur la validation d'un modèle LightGBM fréquence (même modèle, deux découpages)")
for nom,spl in [("ligne à ligne",ShuffleSplit(1,test_size=0.2,random_state=0)),("groupé par IDpol",GroupShuffleSplit(1,test_size=0.2,random_state=0))]:
    tr,te=next(spl.split(X,y,groups=d.IDpol))
    m=lgb.LGBMRegressor(objective="poisson",n_estimators=600,learning_rate=0.05,num_leaves=255,min_child_samples=5,verbose=-1)
    m.fit(X.iloc[tr],y.iloc[tr])
    p=m.predict(X.iloc[te]); d0=dev(y.iloc[te].values,np.full(len(te),y.iloc[tr].mean()))
    print(f"{nom:18s} D² validation = {1-dev(y.iloc[te].values,p)/d0:+.4f}")
