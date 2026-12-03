"""Que représente la colonne version (a / b / c) ? Compare les trois versions d'une même police-année.

Constat (26/11/2026) : mêmes polices et mêmes années dans les trois versions, 76 % des lignes identiques,
écarts sur l'âge (±1), le bonus-malus (±3 à 5) et la sinistralité (sinistres déplacés entre suffixes d'un
même contrat, ou absents). Le suffixe lettre de IDpol n'a rien à voir avec version.

À lancer depuis la racine du dépôt : python analyses/versions_abc.py
"""
import pandas as pd

d = pd.read_parquet("data/pricing_train.parquet")
print(d.version.value_counts().to_dict())
k = ["IDpol", "Year"]
V = {v: g.set_index(k).sort_index().drop(columns="version") for v, g in d.groupby("version")}
for v in "bc":
    diff = (V["a"].astype(str) != V[v].astype(str))
    print(f"== a vs {v} : lignes différentes {diff.any(axis=1).mean():.3f}")
    print("  part identique par colonne :", (1 - diff.mean())[lambda s: s < 1].round(3).to_dict())
print("== indicateurs par version")
print(d.groupby("version").agg(frequence=("nb_sinistres_RC", "mean"), prime_pure=("charge_RC", "mean"),
                               prime_pure_ecretee=("charge_RC_ecretee", "mean")).round(4))
