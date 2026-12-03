"""Sélection des variables (suite) : ajout / retrait de chaque variable autour du noyau, D² par pli noyau vs modèle complet.

À lancer depuis la racine du dépôt : python analyses/selection2.py
"""
exec(open("analyses/selection.py",encoding="utf-8").read().split("for cible in")[0])
noyau_c=["Age_tr","Area_grp","VehUsage_grp","VehAge_tr","Year_c"]; noyau_n=["BM_log"]
for cible in ["freq","pp"]:
    b=cv(noyau_c,noyau_n,cible); print(f"===== {cible}: noyau (BM, âge, zone, usage, âge véhicule, année) D² = {b:.5f}")
    for v in ["VehGas","MaritalStatus_grp","LicenceNb_grp","VehClass_grp","DrivGender","Channel","Garage_x_Marketing","Region","PayFreq","JobCode_grp","VehPower_grp"]:
        print(f"  + {v:20s} ΔD² = {(cv(noyau_c+[v],noyau_n,cible)-b)*100:+.3f} pts")
    for v in noyau_c+noyau_n:
        c=[x for x in noyau_c if x!=v]; n=[x for x in noyau_n if x!=v]
        print(f"  - {v:20s} ΔD² = {(cv(c,n,cible)-b)*100:+.3f} pts")
# stabilité par pli du gain du noyau vs complet (fréquence)
X1=X_of(noyau_c,noyau_n); X2=X_of(base_cat,base_num); w=d.poids.values; y=d.nb_sinistres_RC.values
for k in range(5):
    tr,te=(d.pli!=k).values,(d.pli==k).values; mu0=np.full(te.sum(),np.average(y[tr],weights=w[tr])); den=dev_p(y[te],mu0,w[te])
    r=[1-dev_p(y[te],PoissonRegressor(alpha=1e-5,max_iter=3000).fit(X[tr],y[tr],sample_weight=w[tr]).predict(X[te]),w[te])/den for X in (X1,X2)]
    print(f"pli {k}: D² noyau {r[0]:.4f} | complet {r[1]:.4f}")
