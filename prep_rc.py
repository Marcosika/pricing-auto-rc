"""Préparation de la base de modélisation (auto RC) : variables construites et regroupements de modalités.

Chaque fonction renvoie une NOUVELLE colonne (ou table) et ne modifie jamais les colonnes d'origine, pour pouvoir
comparer avant / après. Les regroupements ne sont appliqués qu'après validation (voir le notebook).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from eda_rc import bins, ordre_modalites   # même découpage et même ordre des modalités que l'EDA


def croiser(d: pd.DataFrame, a: str, b: str, sep: str = " | ") -> pd.Series:
    """Variable croisée a × b : une modalité par combinaison observée, libellée « valeur_a | valeur_b »."""
    return (d[a].astype(str) + sep + d[b].astype(str)).rename(f"{a}_x_{b}")


def table_croisement(d: pd.DataFrame, a: str, b: str) -> pd.DataFrame:
    """Combinaisons a × b observées : nombre de lignes et part ; les combinaisons absentes n'apparaissent pas."""
    t = d.groupby([a, b], observed=True).size().rename("lignes").reset_index()
    t["part (%)"] = (100 * t.lignes / t.lignes.sum()).round(2)
    return t.sort_values("lignes", ascending=False).reset_index(drop=True)


def regrouper(s: pd.Series, mapping: dict, nom: str | None = None, ordre: list | None = None) -> pd.Series:
    """Remplace les modalités listées dans `mapping` (ancienne -> nouvelle) ; les autres restent inchangées.

    Les clés sont comparées en texte (« 5 » et 5.0 donnent la même chose). Avec `ordre`, le résultat est une
    catégorie ordonnée et toute modalité absente de `ordre` déclenche une erreur.
    """
    txt = s.astype(object).map(lambda v: f"{v:g}" if isinstance(v, float) else str(v))
    out = txt.replace({(f"{k:g}" if isinstance(k, float) else str(k)): v for k, v in mapping.items()})
    if ordre is not None:
        inconnues = set(out.unique()) - set(ordre)
        if inconnues:
            raise ValueError(f"modalités absentes de l'ordre : {sorted(inconnues)}")
        out = pd.Categorical(out, categories=ordre, ordered=True)
        out = pd.Series(out, index=s.index)
    return out.rename(nom or s.name)


# Regroupements validés le 27/11/2026 (ancienne modalité -> nouvelle)
REGROUPEMENTS = {
    "VehPower": {**{f"P{i}": "P2-P7" for i in (2, 3, 4, 5, 6, 7)}, **{f"P{i}": "P15-P17" for i in (15, 16, 17)}},
    "Area": {"A9": "A9-A12", "A10": "A9-A12", "A11": "A9-A12", "A12": "A9-A12"},
    "VehClass": {"Expensive": "Expensive+", "More expensive": "Expensive+", "Most expensive": "Expensive+"},
    "VehUsage": {"Professional run": "Professional"},
    "LicenceNb": {"4": "4+", "5": "4+", "6": "4+"},
    "JobCode": {"Retailer": "Other", "Farmer": "Other"},
    "MaritalStatus": {"Single": "Single/Divorced", "Divorced": "Single/Divorced"},
}
ORDRES = {
    "VehClass": ["Cheapest", "Cheaper", "Cheap", "Medium low", "Medium", "Medium high", "Expensive+"],
    "LicenceNb": ["1", "2", "3", "4+"],
}


def appliquer_regroupements(d: pd.DataFrame, regles: dict = REGROUPEMENTS, ordres: dict = ORDRES,
                            suffixe: str = "_grp") -> tuple[pd.DataFrame, list[str]]:
    """Ajoute une colonne `<variable>_grp` par règle ; renvoie la table et la liste des colonnes créées."""
    d = d.copy()
    crees = []
    for col, mapping in regles.items():
        d[col + suffixe] = regrouper(d[col], mapping, col + suffixe, ordres.get(col))
        crees.append(col + suffixe)
    return d, crees


def avant_apres(d: pd.DataFrame, avant: str, apres: str) -> pd.DataFrame:
    """Correspondance modalité d'origine -> modalité regroupée, avec le nombre de lignes de chacune."""
    t = d.groupby([apres, avant], observed=True).size().rename("lignes").reset_index()
    t["lignes du groupe"] = t.groupby(apres, observed=True).lignes.transform("sum")
    t["regroupée"] = t.groupby(apres, observed=True)[avant].transform("size") > 1
    return t.set_index([apres, avant])


# ============================================================================= cadre de modélisation (28/11/2026)
def groupe_police(d: pd.DataFrame, col: str = "IDpol") -> pd.Series:
    """Numéro de police = partie de IDpol avant le point (« 1000937.100b » -> « 1000937 »).

    On groupe sur ce numéro plutôt que sur IDpol complet : les sinistres d'un même contrat circulent entre
    ses suffixes (a, b, c…) selon la version, et 2004 recopie largement 2003 pour la même police.
    """
    return d[col].astype(str).str.split(".").str[0].rename("groupe_police")


def plis_groupes(groupes: pd.Series, n_plis: int = 5, graine: int = 2026) -> pd.Series:
    """Numéro de pli (0 à n_plis - 1) par ligne : chaque groupe entier tombe dans un seul pli.

    Les groupes sont mélangés (graine fixe, résultat reproductible), puis répartis du plus gros au plus petit
    dans le pli le moins rempli, pour équilibrer le nombre de lignes.
    """
    taille = groupes.value_counts()
    ordre = taille.sample(frac=1, random_state=graine)          # mélange des groupes
    charge = np.zeros(n_plis)
    pli_du_groupe = {}
    for g, n in ordre.sort_values(ascending=False, kind="stable").items():
        k = int(np.argmin(charge))                              # le pli le moins rempli reçoit le groupe
        pli_du_groupe[g] = k
        charge[k] += n
    return groupes.map(pli_du_groupe).astype(int).rename("pli")


def verifier_plis(groupes: pd.Series, plis: pd.Series) -> pd.Series:
    """Contrôle bloquant : aucun groupe n'est dans deux plis. Renvoie le nombre de plis par groupe (toujours 1)."""
    n = plis.groupby(groupes).nunique()
    if (n > 1).any():
        raise AssertionError(f"{int((n > 1).sum())} groupes répartis sur plusieurs plis")
    return n


def calage_global(observe: pd.Series, predit: pd.Series, poids: pd.Series | None = None) -> float:
    """Facteur de calage = Σ poids × observé / Σ poids × prédit.

    À calculer sur des prédictions HORS ÉCHANTILLON (validation croisée), avec observé = charge brute
    (non écrêtée) : le facteur recharge alors l'écrêtement et corrige le biais de niveau du modèle.
    """
    w = 1.0 if poids is None else poids
    return float((w * observe).sum() / (w * predit).sum())


def observe_vs_predit(d: pd.DataFrame, col: str, observe: str, predit: str, poids: str = "poids",
                      aligner: bool = True, n_bins: int = 10) -> pd.DataFrame:
    """Observé / prédit par modalité de `col` (contrôle de stabilité 2004).

    Avec aligner=True, les prédictions sont d'abord multipliées par Σ observé / Σ prédit : on compare alors les
    relativités, pas le niveau. Le ratio O/P est accompagné d'un intervalle ±2σ approché (Poisson, sur les
    sinistres de la modalité) quand la colonne `nb_sinistres_RC` est présente.
    """
    w = d[poids]
    k = (w * d[observe]).sum() / (w * d[predit]).sum() if aligner else 1.0
    x = bins(d, col, n_bins)
    g = d.assign(_x=x, _o=w * d[observe], _p=w * d[predit] * k, _e=w * d["Exposure"],
                 _n=w * d.get("nb_sinistres_RC", 0)).groupby("_x", observed=True)
    t = pd.DataFrame({"exposition": g._e.sum(), "observé": g._o.sum(), "prédit": g._p.sum(), "sinistres": g._n.sum()})
    t = t.loc[ordre_modalites(list(t.index), d, col)]
    t["observé / expo"] = t["observé"] / t.exposition
    t["prédit / expo"] = t["prédit"] / t.exposition
    t["O/P"] = t["observé"] / t["prédit"]
    t["±2σ"] = 2 / np.sqrt(t.sinistres.clip(lower=1))
    t["hors intervalle"] = (t["O/P"] - 1).abs() > t["±2σ"]
    t.index.name = col
    t.attrs["facteur_alignement"] = k
    return t
