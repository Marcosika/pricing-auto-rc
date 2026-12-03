"""Sélection des variables, étape 2 : ajout et retrait de chaque variable autour du noyau.

Noyau : BonusMalus (log), DrivAge (tranches), Area_grp, VehUsage_grp, VehAge (tranches), Year.
Pour chaque cible, on mesure la variation du D² quand on ajoute une variable hors noyau, ou qu'on retire une
variable du noyau ; puis on compare, pli par pli, le D² fréquence du noyau et du modèle complet.

Usage (depuis la racine du dépôt) : python analyses/selection2.py [--donnees chemin.parquet]
"""
from __future__ import annotations

import pandas as pd

from outils import (NOYAU_CATEGORIELLES, NOYAU_NUMERIQUES, VARIABLES_CATEGORIELLES, VARIABLES_NUMERIQUES,
                    charger_base, d2_par_pli, d2_validation_croisee, parser_commun, preparer_base_modele)


def test_ajout_retrait(d: pd.DataFrame, cible: str) -> tuple[float, pd.Series]:
    """D² du noyau, et variation du D² (points de %) quand on ajoute ou retire une variable.

    « + variable » : ajout d'une variable hors noyau ; « − variable » : retrait d'une variable du noyau.
    """
    base = d2_validation_croisee(d, NOYAU_CATEGORIELLES, NOYAU_NUMERIQUES, cible)
    hors_noyau = [v for v in VARIABLES_CATEGORIELLES if v not in NOYAU_CATEGORIELLES]
    ecarts = {f"+ {v}": d2_validation_croisee(d, NOYAU_CATEGORIELLES + [v], NOYAU_NUMERIQUES, cible) - base
              for v in hors_noyau}
    for v in NOYAU_CATEGORIELLES + NOYAU_NUMERIQUES:
        categorielles = [x for x in NOYAU_CATEGORIELLES if x != v]
        numeriques = [x for x in NOYAU_NUMERIQUES if x != v]
        ecarts[f"− {v}"] = d2_validation_croisee(d, categorielles, numeriques, cible) - base
    return base, 100 * pd.Series(ecarts, name="ΔD² (pts)")


def noyau_contre_complet(d: pd.DataFrame) -> pd.DataFrame:
    """D² fréquence pli par pli : noyau contre modèle avec toutes les variables."""
    return pd.DataFrame({
        "noyau": d2_par_pli(d, NOYAU_CATEGORIELLES, NOYAU_NUMERIQUES),
        "complet": d2_par_pli(d, VARIABLES_CATEGORIELLES, VARIABLES_NUMERIQUES),
    })


def main() -> None:
    """Affiche le test d'ajout / retrait pour les deux cibles, puis la comparaison par pli."""
    args = parser_commun(__doc__.splitlines()[0]).parse_args()
    d = preparer_base_modele(charger_base(args.donnees))
    for cible in ("frequence", "prime_pure"):
        base, ecarts = test_ajout_retrait(d, cible)
        print(f"===== {cible} : D² du noyau = {base:.5f}")
        print(ecarts.round(3).to_string())
    print("\n===== D² fréquence par pli")
    print(noyau_contre_complet(d).round(4).to_string())


if __name__ == "__main__":
    main()
