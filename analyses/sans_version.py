"""Impact d'ignorer la colonne `version` : rechargement, marges d'erreur, fuite d'un découpage ligne à ligne.

Constats (27/11/2026) :
- le facteur de rechargement ne change pas (1,065), mais on croit voir 11 graves au lieu de 5 ;
- les marges d'erreur paraissent ≈ 1,7 fois trop étroites ;
- avec un découpage ligne à ligne, 96 % des lignes de validation ont la même police-année en apprentissage, et
  un LightGBM sur-ajusté obtient D² = +0,38 au lieu de −0,07 en découpage groupé.

Usage (depuis la racine du dépôt) : python analyses/sans_version.py [--donnees chemin.parquet]
"""
from __future__ import annotations

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit, ShuffleSplit

from outils import charger_base, deviance_poisson, parser_commun

SEUIL_GRAVE = 50_000
VARIABLES_LGBM = ["DrivAge", "BonusMalus", "LicenceNb", "VehAge", "DrivGender", "PayFreq", "VehClass", "VehPower",
                  "VehGas", "VehUsage", "Garage", "Area", "Region", "Channel"]


def graves(d: pd.DataFrame) -> tuple[int, int]:
    """Nombre de lignes au-delà du seuil d'écrêtement, et nombre de montants distincts (vrais sinistres graves)."""
    au_dela = d.loc[d["charge_RC"] > SEUIL_GRAVE, "charge_RC"]
    return len(au_dela), au_dela.nunique()


def marge_erreur(d: pd.DataFrame, colonne: str, modalite: str) -> dict:
    """Fréquence d'une modalité et sa marge ±2σ (Poisson).

    La marge est calculée deux fois : en ignorant `version` (trop étroite), puis correctement (effectifs ÷ 3).
    """
    k = d["version"].nunique()
    g = d[d[colonne] == modalite]
    n, e = g["nb_sinistres_RC"].sum(), len(g)
    return {"frequence": n / e,
            "marge_version_ignoree": 2 * np.sqrt(n) / e,
            "marge_reelle": 2 * np.sqrt(n / k) / (e / k)}


def fuite_decoupage_ligne(d: pd.DataFrame, part_validation: float = 0.2, graine: int = 0) -> tuple[float, float]:
    """Découpage ligne à ligne : part des lignes de validation dont la police-année est aussi en apprentissage,
    et part qui y a une copie exacte (mêmes variables et même nombre de sinistres)."""
    appr, valid = next(ShuffleSplit(1, test_size=part_validation, random_state=graine).split(d))
    cle = d["IDpol"] + "_" + d["Year"].astype(str)
    copie = d[VARIABLES_LGBM + ["nb_sinistres_RC"]].astype(str).agg("|".join, axis=1) + cle
    meme_police = cle.iloc[valid].isin(set(cle.iloc[appr])).mean()
    meme_ligne = copie.iloc[valid].isin(set(copie.iloc[appr])).mean()
    return float(meme_police), float(meme_ligne)


def d2_lightgbm(d: pd.DataFrame, groupe: bool, graine: int = 0) -> float:
    """D² de validation d'un LightGBM fréquence volontairement sur-ajusté (identifiant de police en variable).

    groupe=False : découpage ligne à ligne (version ignorée) ; groupe=True : découpage groupé par IDpol.
    """
    X = d[VARIABLES_LGBM].copy()
    for c in X.select_dtypes("object"):
        X[c] = X[c].astype("category")
    X["identifiant"] = d["IDpol"].str.split(".").str[0].astype(float)   # ne devrait rien apprendre de généralisable
    y = d["nb_sinistres_RC"].to_numpy()
    if groupe:
        decoupe = GroupShuffleSplit(1, test_size=0.2, random_state=graine).split(X, y, groups=d["IDpol"])
    else:
        decoupe = ShuffleSplit(1, test_size=0.2, random_state=graine).split(X, y)
    appr, valid = next(decoupe)
    modele = lgb.LGBMRegressor(objective="poisson", n_estimators=600, learning_rate=0.05, num_leaves=255,
                               min_child_samples=5, verbose=-1)
    modele.fit(X.iloc[appr], y[appr])
    reference = np.full(len(valid), y[appr].mean())
    return 1 - deviance_poisson(y[valid], modele.predict(X.iloc[valid])) / deviance_poisson(y[valid], reference)


def main() -> None:
    """Affiche les quatre mesures d'impact."""
    args = parser_commun(__doc__.splitlines()[0]).parse_args()
    d = charger_base(args.donnees)

    print("== 1. Rechargement")
    print(f"toutes lignes, version ignorée : {d['charge_RC'].sum() / d['charge_RC_ecretee'].sum():.4f}")
    lignes, distincts = graves(d)
    print(f"lignes au-delà de {SEUIL_GRAVE:,} : {lignes} | sinistres graves distincts : {distincts}")

    print("\n== 2. Marges d'erreur")
    for colonne, modalite in (("VehPower", "P5"), ("Area", "A9")):
        m = marge_erreur(d, colonne, modalite)
        print(f"{colonne}={modalite} : fréquence {m['frequence']:.4f} | ±2σ version ignorée "
              f"{m['marge_version_ignoree']:.4f} | ±2σ réel {m['marge_reelle']:.4f}")

    print("\n== 3. Fuite d'un découpage ligne à ligne (20 % en validation)")
    meme_police, meme_ligne = fuite_decoupage_ligne(d)
    print(f"même police-année en apprentissage : {meme_police:.1%} | copie exacte : {meme_ligne:.1%}")

    print("\n== 4. D² d'un LightGBM sur-ajusté selon le découpage")
    print(f"ligne à ligne    : {d2_lightgbm(d, groupe=False):+.4f}")
    print(f"groupé par IDpol : {d2_lightgbm(d, groupe=True):+.4f}")


if __name__ == "__main__":
    main()
