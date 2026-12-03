"""Sélection des variables, étape 1 : apport de chaque variable dans le modèle complet.

GLM fréquence (Poisson) et prime pure écrêtée (Tweedie 1,5), 2 années, poids 1/3, 5 plis groupés par police.
Pour chaque variable, on mesure la variation du D² quand on la retire du modèle complet (négatif = la variable
aide), puis on compare quelques formes alternatives (tranches ou numérique).

Usage (depuis la racine du dépôt) : python analyses/selection.py [--donnees chemin.parquet]
"""
from __future__ import annotations

import pandas as pd

from outils import (VARIABLES_CATEGORIELLES, VARIABLES_NUMERIQUES, charger_base, d2_validation_croisee,
                    parser_commun, preparer_base_modele)


def sans(liste: list[str], *retirees: str) -> list[str]:
    """Copie de `liste` sans les éléments `retirees`."""
    return [x for x in liste if x not in retirees]


def test_retrait(d: pd.DataFrame, categorielles: list[str], numeriques: list[str],
                 cible: str) -> tuple[float, pd.Series]:
    """D² du modèle complet et variation du D² (en points de %) quand on retire chaque variable."""
    complet = d2_validation_croisee(d, categorielles, numeriques, cible)
    ecarts = {v: d2_validation_croisee(d, sans(categorielles, v), sans(numeriques, v), cible) - complet
              for v in categorielles + numeriques}
    return complet, (100 * pd.Series(ecarts, name="ΔD² (pts)")).sort_values()


def variantes_de_forme(d: pd.DataFrame, categorielles: list[str], numeriques: list[str]) -> pd.Series:
    """Variation du D² fréquence (points de %) pour des formes alternatives, par rapport au modèle complet."""
    complet = d2_validation_croisee(d, categorielles, numeriques)
    variantes = {
        "BonusMalus en tranches (au lieu du log)":
            (categorielles + ["BonusMalus_tranche"], sans(numeriques, "BonusMalus_log")),
        "DrivAge numérique (au lieu des tranches)":
            (sans(categorielles, "DrivAge_tranche"), numeriques + ["DrivAge"]),
        "VehAge numérique (au lieu des tranches)":
            (sans(categorielles, "VehAge_tranche"), numeriques + ["VehAge"]),
        "sans Garage_x_Marketing": (sans(categorielles, "Garage_x_Marketing"), numeriques),
        "sans Region ni Channel": (sans(categorielles, "Region", "Channel"), numeriques),
    }
    ecarts = {nom: d2_validation_croisee(d, cat, num) - complet for nom, (cat, num) in variantes.items()}
    return 100 * pd.Series(ecarts, name="ΔD² (pts)")


def main() -> None:
    """Affiche le test de retrait pour les deux cibles, puis les variantes de forme."""
    args = parser_commun(__doc__.splitlines()[0]).parse_args()
    d = preparer_base_modele(charger_base(args.donnees))
    for cible in ("frequence", "prime_pure"):
        complet, ecarts = test_retrait(d, VARIABLES_CATEGORIELLES, VARIABLES_NUMERIQUES, cible)
        print(f"===== {cible} : D² du modèle complet = {complet:.5f}")
        print(ecarts.round(3).to_string())
    print("\n===== variantes de forme (fréquence)")
    print(variantes_de_forme(d, VARIABLES_CATEGORIELLES, VARIABLES_NUMERIQUES).round(3).to_string())


if __name__ == "__main__":
    main()
