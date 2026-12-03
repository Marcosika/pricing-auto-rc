"""2004 est-elle une vraie année de plus ? Compare, pour les mêmes polices, les lignes 2003 et 2004.

Constat (27/11/2026) : 99,98 % des polices 2004 sont déjà en 2003, VehAge identique dans 99 % des cas,
même nombre de sinistres dans 91 % des cas, charges multipliées par ≈ 1,020 (indexation de 2 %).

À lancer depuis la racine du dépôt : python analyses/annees_2003_2004.py
"""
import pandas as pd

d = pd.read_parquet("data/pricing_train.parquet")
for v in "abc":
    a = d[d.version == v]
    k = a.set_index(["IDpol", "Year"])
    communes = sorted(set(a[a.Year == 2003].IDpol) & set(a[a.Year == 2004].IDpol))
    x, y = k.xs(2003.0, level=1).loc[communes], k.xs(2004.0, level=1).loc[communes]
    print(f"== version {v} : {len(communes)} polices présentes les deux années "
          f"({100 * len(communes) / a[a.Year == 2004].IDpol.nunique():.2f} % des polices 2004)")
    print("  écart DrivAge 2004 - 2003 :", (y.DrivAge - x.DrivAge).value_counts().head(4).to_dict())
    print("  écart VehAge 2004 - 2003  :", (y.VehAge - x.VehAge).value_counts().head(4).to_dict())
    print("  même nombre de sinistres  :", round((y.nb_sinistres_RC == x.nb_sinistres_RC).mean(), 4))
    m = (x.charge_RC > 0) & (y.charge_RC > 0) & (x.nb_sinistres_RC == y.nb_sinistres_RC)
    r = y.charge_RC[m] / x.charge_RC[m]
    print("  charge 2004 / 2003 (médiane) :", round(r.median(), 4), "| part entre 1,015 et 1,025 :", round(r.between(1.015, 1.025).mean(), 3))
