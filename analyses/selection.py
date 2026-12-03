"""Sélection des variables : GLM fréquence (Poisson) et prime pure écrêtée (Tweedie 1,5), validation croisée groupée par police, test « sans chaque variable ».

À lancer depuis la racine du dépôt : python analyses/selection.py
"""
import sys, warnings; sys.path.insert(0, "."); warnings.filterwarnings("ignore")
import numpy as np, pandas as pd, prep_rc as prep
from sklearn.linear_model import PoissonRegressor, TweedieRegressor
d=pd.read_parquet("data/pricing_train.parquet"); d["Year"]=d.Year.astype(int)
d[["MaritalStatus","JobCode"]]=d[["MaritalStatus","JobCode"]].fillna("Inconnu")
d["Garage_x_Marketing"]=prep.croiser(d,"Garage","Marketing")
d,_=prep.appliquer_regroupements(d)
d["poids"]=1/3; d["groupe_police"]=prep.groupe_police(d); d["pli"]=prep.plis_groupes(d.groupe_police)
d["BM_log"]=np.log(d.BonusMalus/50); d["BM_tr"]=pd.cut(d.BonusMalus,[0,50,60,70,85,100,999]).astype(str)
d["Age_tr"]=pd.cut(d.DrivAge,[0,25,30,35,40,45,50,60,70,200]).astype(str)
d["VehAge_tr"]=pd.cut(d.VehAge,[-1,1,3,5,7,9,11,14,200]).astype(str)
d["Year_c"]=d.Year.astype(str)
base_cat=["DrivGender","MaritalStatus_grp","PayFreq","JobCode_grp","VehClass_grp","VehPower_grp","VehGas","VehUsage_grp","Garage_x_Marketing","Area_grp","Region","Channel","LicenceNb_grp","Age_tr","VehAge_tr","Year_c"]
base_num=["BM_log"]
def X_of(cats,nums):
    X=pd.get_dummies(d[cats].astype(str),drop_first=True).astype(float) if cats else pd.DataFrame(index=d.index)
    for c in nums: X[c]=(d[c]-d[c].mean())/d[c].std()
    return X.values
def dev_p(y,mu,w): mu=np.clip(mu,1e-12,None); t=np.zeros_like(mu); p=y>0; t[p]=y[p]*np.log(y[p]/mu[p]); return 2*np.sum(w*(t-(y-mu)))
def dev_tw(y,mu,w,p=1.5): mu=np.clip(mu,1e-12,None); return 2*np.sum(w*(np.power(np.clip(y,0,None),2-p)/((1-p)*(2-p))-y*mu**(1-p)/(1-p)+mu**(2-p)/(2-p)))
def cv(cats,nums,cible="freq"):
    X=X_of(cats,nums); w=d.poids.values
    y=d.nb_sinistres_RC.values if cible=="freq" else d.charge_RC_ecretee.values
    num=den=0
    for k in range(5):
        tr,te=(d.pli!=k).values,(d.pli==k).values
        if cible=="freq": m=PoissonRegressor(alpha=1e-5,max_iter=3000); f=dev_p
        else: m=TweedieRegressor(power=1.5,link="log",alpha=1e-5,max_iter=3000); f=dev_tw
        m.fit(X[tr],y[tr],sample_weight=w[tr]); mu0=np.full(te.sum(),np.average(y[tr],weights=w[tr]))
        num+=f(y[te],m.predict(X[te]),w[te]); den+=f(y[te],mu0,w[te])
    return 1-num/den
for cible in ["freq","pp"]:
    full=cv(base_cat,base_num,cible); print(f"===== {cible}: D² complet = {full:.5f}")
    rows=[]
    for v in base_cat+base_num:
        c=[x for x in base_cat if x!=v]; n=[x for x in base_num if x!=v]
        rows.append((v, cv(c,n,cible)-full))
    for v,g in sorted(rows,key=lambda r:r[1]): print(f"  sans {v:20s} ΔD² = {g*100:+.3f} pts")
    if cible=="freq":
        alt={"BM en tranches (au lieu de log)":(base_cat+["BM_tr"],[]),
             "DrivAge numérique (au lieu de tranches)":([x for x in base_cat if x!="Age_tr"],base_num+["DrivAge"]),
             "VehAge numérique (au lieu de tranches)":([x for x in base_cat if x!="VehAge_tr"],base_num+["VehAge"]),
             "Garage+Marketing absents":([x for x in base_cat if x!="Garage_x_Marketing"],base_num),
             "sans Region ni Channel":([x for x in base_cat if x not in("Region","Channel")],base_num)}
        for k,(c,n) in alt.items(): print(f"  variante {k:40s} ΔD² = {(cv(c,n)-full)*100:+.3f} pts")
