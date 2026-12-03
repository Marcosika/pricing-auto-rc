"""Garder une seule version ou les trois avec un poids de 1/3 ?

Compare les indicateurs et les relativités selon la version gardée, puis le D² d'un GLM fréquence (noyau de
variables) appris sur une version ou sur les trois, en validation croisée groupée par police. La validation se fait
toujours sur les trois versions des polices exclues.

Usage (depuis la racine du dépôt) : python analyses/une_version.py [--donnees chemin.parquet]
"""
from __future__ import annotations

import pandas as pd

from outils import (NOYAU_CATEGORIELLES, NOYAU_NUMERIQUES, charger_base, d2_validation_croisee,
                    indicateurs_par_version, parser_commun, preparer_base_modele)
from eda_rc import ordre_modalites   # importable grâce à outils, qui ajoute la racine du dépôt au chemin


def relativites_bonus_malus(d: pd.DataFrame) -> pd.DataFrame:
    """Fréquence de chaque tranche de bonus-malus rapportée à la fréquence moyenne, version par version.

    Les tranches sont triées par valeur croissante de bonus-malus (et non par ordre alphabétique).
    """
    frequence = d.groupby(["BonusMalus_tranche", "version"])["nb_sinistres_RC"].mean().unstack()
    relativites = frequence / d.groupby("version")["nb_sinistres_RC"].mean()
    return relativites.loc[ordre_modalites(list(relativites.index))]


def d2_selon_versions(d: pd.DataFrame) -> pd.Series:
    """D² fréquence du noyau appris sur chaque version seule, puis sur les trois versions pondérées."""
    resultats = {}
    for v in sorted(d["version"].unique()):
        une_version = (d["version"] == v).to_numpy()
        resultats[f"version {v} seule"] = d2_validation_croisee(
            d, NOYAU_CATEGORIELLES, NOYAU_NUMERIQUES, lignes_apprentissage=une_version)
    resultats["3 versions, poids 1/3"] = d2_validation_croisee(d, NOYAU_CATEGORIELLES, NOYAU_NUMERIQUES)
    return pd.Series(resultats, name="D² fréquence")


def main() -> None:
    """Affiche indicateurs, relativités et D² selon la ou les versions gardées."""
    args = parser_commun(__doc__.splitlines()[0]).parse_args()
    d = preparer_base_modele(charger_base(args.donnees))
    print("== Indicateurs selon la version gardée")
    print(indicateurs_par_version(d).round(4).to_string())
    print("\n== Relativités de fréquence du bonus-malus selon la version")
    print(relativites_bonus_malus(d).round(3).to_string())
    print("\n== D² fréquence (GLM noyau, 5 plis groupés par police)")
    print(d2_selon_versions(d).round(5).to_string())


if __name__ == "__main__":
    main()
