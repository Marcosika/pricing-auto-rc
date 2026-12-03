"""Fonctions communes aux scripts d'analyse (chargement, préparation, déviances, validation croisée).

Les scripts de ce dossier importent tout d'ici : aucune fonction n'est recopiée d'un script à l'autre.
La préparation reprend exactement celle du notebook v2 (manquants « Inconnu », variable croisée, regroupements,
poids 1/3, groupes de police, plis), via le module `prep_rc` de la racine du dépôt.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import PoissonRegressor, TweedieRegressor

RACINE = Path(__file__).resolve().parents[1]
if str(RACINE) not in sys.path:                     # rend prep_rc et eda_rc importables depuis analyses/
    sys.path.insert(0, str(RACINE))

import prep_rc  # noqa: E402  (import après l'ajout de la racine au chemin)

CHEMIN_DONNEES = RACINE / "data" / "pricing_train.parquet"

# Variables testées pour la sélection (colonnes créées par `preparer_base_modele`)
VARIABLES_CATEGORIELLES = [
    "DrivGender", "MaritalStatus_grp", "PayFreq", "JobCode_grp", "VehClass_grp", "VehPower_grp", "VehGas",
    "VehUsage_grp", "Garage_x_Marketing", "Area_grp", "Region", "Channel", "LicenceNb_grp",
    "DrivAge_tranche", "VehAge_tranche", "Year_cat",
]
VARIABLES_NUMERIQUES = ["BonusMalus_log"]
# Noyau proposé le 28/11/2026
NOYAU_CATEGORIELLES = ["DrivAge_tranche", "Area_grp", "VehUsage_grp", "VehAge_tranche", "Year_cat"]
NOYAU_NUMERIQUES = ["BonusMalus_log"]

BORNES_AGE = [0, 25, 30, 35, 40, 45, 50, 60, 70, 200]
BORNES_AGE_VEHICULE = [-1, 1, 3, 5, 7, 9, 11, 14, 200]
BORNES_BONUS_MALUS = [0, 50, 60, 70, 85, 100, 999]


# ============================================================================= chargement et préparation
def parser_commun(description: str) -> argparse.ArgumentParser:
    """Analyseur de ligne de commande partagé : option --donnees pour choisir le fichier parquet."""
    p = argparse.ArgumentParser(description=description)
    p.add_argument("--donnees", type=Path, default=CHEMIN_DONNEES,
                   help=f"chemin du fichier parquet (défaut : {CHEMIN_DONNEES.relative_to(RACINE)})")
    return p


def charger_base(chemin: Path | str = CHEMIN_DONNEES) -> pd.DataFrame:
    """Lit la base brute ; `Year` est converti en entier (il est stocké en float dans le fichier)."""
    d = pd.read_parquet(chemin)
    d["Year"] = d["Year"].astype(int)
    return d


def preparer_base_modele(d: pd.DataFrame) -> pd.DataFrame:
    """Applique la préparation validée (notebook v2) et ajoute les formes de variables testées.

    Colonnes ajoutées : Garage_x_Marketing, <variable>_grp, poids, groupe_police, pli, BonusMalus_log,
    BonusMalus_tranche, DrivAge_tranche, VehAge_tranche, Year_cat. La table d'entrée n'est pas modifiée.
    """
    d = d.copy()
    d[["MaritalStatus", "JobCode"]] = d[["MaritalStatus", "JobCode"]].fillna("Inconnu")
    d["Garage_x_Marketing"] = prep_rc.croiser(d, "Garage", "Marketing")
    d, _ = prep_rc.appliquer_regroupements(d)
    d["poids"] = 1 / d["version"].nunique()
    d["groupe_police"] = prep_rc.groupe_police(d)
    d["pli"] = prep_rc.plis_groupes(d["groupe_police"])
    d["BonusMalus_log"] = np.log(d["BonusMalus"] / 50)          # 0 au bonus maximal
    d["BonusMalus_tranche"] = pd.cut(d["BonusMalus"], BORNES_BONUS_MALUS).astype(str)
    d["DrivAge_tranche"] = pd.cut(d["DrivAge"], BORNES_AGE).astype(str)
    d["VehAge_tranche"] = pd.cut(d["VehAge"], BORNES_AGE_VEHICULE).astype(str)
    d["Year_cat"] = d["Year"].astype(str)
    return d


def indicateurs_par_version(d: pd.DataFrame) -> pd.DataFrame:
    """Fréquence, prime pure brute et écrêtée, facteur de rechargement, par version et pour les 3 réunies."""
    g = d.groupby("version")
    t = pd.DataFrame({
        "fréquence": g["nb_sinistres_RC"].mean(),
        "prime_pure": g["charge_RC"].mean(),
        "prime_pure_ecretee": g["charge_RC_ecretee"].mean(),
        "rechargement": g["charge_RC"].sum() / g["charge_RC_ecretee"].sum(),
    })
    t.loc["3 versions"] = [d["nb_sinistres_RC"].mean(), d["charge_RC"].mean(), d["charge_RC_ecretee"].mean(),
                           d["charge_RC"].sum() / d["charge_RC_ecretee"].sum()]
    return t


# ============================================================================= déviances et validation croisée
def deviance_poisson(y: np.ndarray, mu: np.ndarray, poids: np.ndarray | None = None) -> float:
    """Déviance de Poisson totale (pondérée) : 2 Σ w [y log(y/μ) − (y − μ)], avec 0·log 0 = 0."""
    y, mu = np.asarray(y, float), np.clip(np.asarray(mu, float), 1e-12, None)
    w = np.ones_like(y) if poids is None else np.asarray(poids, float)
    terme = np.zeros_like(y)
    positif = y > 0
    terme[positif] = y[positif] * np.log(y[positif] / mu[positif])
    return float(2 * np.sum(w * (terme - (y - mu))))


def deviance_tweedie(y: np.ndarray, mu: np.ndarray, poids: np.ndarray | None = None, puissance: float = 1.5) -> float:
    """Déviance de Tweedie totale (pondérée) pour une puissance p strictement entre 1 et 2."""
    if not 1 < puissance < 2:
        raise ValueError("la puissance doit être strictement entre 1 et 2")
    p = puissance
    y, mu = np.clip(np.asarray(y, float), 0, None), np.clip(np.asarray(mu, float), 1e-12, None)
    w = np.ones_like(y) if poids is None else np.asarray(poids, float)
    unitaire = y ** (2 - p) / ((1 - p) * (2 - p)) - y * mu ** (1 - p) / (1 - p) + mu ** (2 - p) / (2 - p)
    return float(2 * np.sum(w * unitaire))


def matrice_explicative(d: pd.DataFrame, categorielles: list[str], numeriques: list[str]) -> np.ndarray:
    """Matrice X du GLM.

    Indicatrices des catégorielles (première modalité en référence), puis numériques centrées réduites.
    """
    blocs = []
    if categorielles:
        blocs.append(pd.get_dummies(d[categorielles].astype(str), drop_first=True).astype(float))
    for c in numeriques:
        blocs.append(((d[c] - d[c].mean()) / d[c].std()).rename(c).to_frame())
    if not blocs:
        return np.zeros((len(d), 0))
    return pd.concat(blocs, axis=1).to_numpy()


def _glm(cible: str):
    """GLM de la cible : Poisson pour la fréquence, Tweedie 1,5 (lien log) pour la prime pure écrêtée."""
    if cible == "frequence":
        return PoissonRegressor(alpha=1e-5, max_iter=3000), deviance_poisson
    if cible == "prime_pure":
        return TweedieRegressor(power=1.5, link="log", alpha=1e-5, max_iter=3000), deviance_tweedie
    raise ValueError("cible = 'frequence' ou 'prime_pure'")


def deviances_par_pli(d: pd.DataFrame, categorielles: list[str], numeriques: list[str], cible: str = "frequence",
                      lignes_apprentissage: np.ndarray | None = None) -> pd.DataFrame:
    """Validation croisée groupée par police (colonne `pli`) : déviances du GLM et de la référence par pli.

    Pour chaque pli k : apprentissage sur les autres plis, prédiction du pli k. La référence est la moyenne
    pondérée de la cible en apprentissage (modèle sans variable). Les déviances de validation sont pondérées
    par `poids`. `lignes_apprentissage` (booléens) restreint l'apprentissage, par exemple à une seule version :
    l'apprentissage n'est alors pas pondéré (une version = une ligne par police-année).
    """
    X = matrice_explicative(d, categorielles, numeriques)
    y = (d["nb_sinistres_RC"] if cible == "frequence" else d["charge_RC_ecretee"]).to_numpy()
    w = d["poids"].to_numpy()
    lignes = []
    for k in sorted(d["pli"].unique()):
        valid = (d["pli"] == k).to_numpy()
        appr = ~valid if lignes_apprentissage is None else (~valid & lignes_apprentissage)
        w_appr = w[appr] if lignes_apprentissage is None else None
        modele, deviance = _glm(cible)
        modele.fit(X[appr], y[appr], sample_weight=w_appr)
        reference = np.full(valid.sum(), np.average(y[appr], weights=w_appr))
        lignes.append({"pli": k,
                       "deviance_modele": deviance(y[valid], modele.predict(X[valid]), w[valid]),
                       "deviance_reference": deviance(y[valid], reference, w[valid])})
    return pd.DataFrame(lignes).set_index("pli")


def d2_par_pli(d: pd.DataFrame, categorielles: list[str], numeriques: list[str], cible: str = "frequence",
               lignes_apprentissage: np.ndarray | None = None) -> pd.Series:
    """D² de validation de chaque pli : 1 − déviance(modèle) / déviance(référence)."""
    t = deviances_par_pli(d, categorielles, numeriques, cible, lignes_apprentissage)
    return (1 - t["deviance_modele"] / t["deviance_reference"]).rename("D²")


def d2_validation_croisee(d: pd.DataFrame, categorielles: list[str], numeriques: list[str], cible: str = "frequence",
                          lignes_apprentissage: np.ndarray | None = None) -> float:
    """D² global des 5 plis réunis : 1 − Σ déviance(modèle) / Σ déviance(référence)."""
    t = deviances_par_pli(d, categorielles, numeriques, cible, lignes_apprentissage)
    return float(1 - t["deviance_modele"].sum() / t["deviance_reference"].sum())
