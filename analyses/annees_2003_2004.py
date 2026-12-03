"""2004 est-elle une vraie année de plus ? Compare, pour les mêmes polices, les lignes 2003 et 2004.

Constat (27/11/2026) : 99,98 % des polices 2004 sont déjà en 2003, `VehAge` identique dans 99 % des cas
(il devrait augmenter de 1), même nombre de sinistres dans 91 % des cas, charges multipliées par ≈ 1,020
(mêmes sinistres revalorisés de 2 %).

Usage (depuis la racine du dépôt) : python analyses/annees_2003_2004.py [--donnees chemin.parquet]
"""
from __future__ import annotations

import pandas as pd

from outils import charger_base, parser_commun


def comparer_annees(d: pd.DataFrame, version: str) -> dict:
    """Pour une version, compare ligne à ligne 2003 et 2004 des polices présentes les deux années.

    Renvoie un dictionnaire : nombre et part de polices communes, écarts d'âge conducteur et véhicule,
    part de nombre de sinistres identique, ratio médian des charges 2004 / 2003 et part de ratios proches de 1,02.
    """
    v = d[d["version"] == version]
    t = v.set_index(["IDpol", "Year"])
    communes = sorted(set(v.loc[v["Year"] == 2003, "IDpol"]) & set(v.loc[v["Year"] == 2004, "IDpol"]))
    a2003 = t.xs(2003, level="Year").loc[communes]
    a2004 = t.xs(2004, level="Year").loc[communes]
    # même sinistre revalorisé : charges positives les deux ans et même nombre de sinistres
    charges_positives = (a2003["charge_RC"] > 0) & (a2004["charge_RC"] > 0)
    meme_sinistre = charges_positives & (a2003["nb_sinistres_RC"] == a2004["nb_sinistres_RC"])
    ratio = a2004.loc[meme_sinistre, "charge_RC"] / a2003.loc[meme_sinistre, "charge_RC"]
    return {
        "polices_communes": len(communes),
        "part_des_polices_2004": len(communes) / v.loc[v["Year"] == 2004, "IDpol"].nunique(),
        "ecart_age_conducteur": (a2004["DrivAge"] - a2003["DrivAge"]).value_counts().head(4).to_dict(),
        "ecart_age_vehicule": (a2004["VehAge"] - a2003["VehAge"]).value_counts().head(4).to_dict(),
        "meme_nb_sinistres": float((a2004["nb_sinistres_RC"] == a2003["nb_sinistres_RC"]).mean()),
        "ratio_charges_median": float(ratio.median()),
        "part_ratio_1_02": float(ratio.between(1.015, 1.025).mean()),
    }


def main() -> None:
    """Affiche la comparaison 2003 / 2004 pour chacune des trois versions."""
    args = parser_commun(__doc__.splitlines()[0]).parse_args()
    d = charger_base(args.donnees)
    for version in sorted(d["version"].unique()):
        r = comparer_annees(d, version)
        print(f"== version {version} : {r['polices_communes']} polices sur les deux années "
              f"({r['part_des_polices_2004']:.2%} des polices 2004)")
        print("  écart DrivAge 2004 - 2003 :", r["ecart_age_conducteur"])
        print("  écart VehAge 2004 - 2003  :", r["ecart_age_vehicule"])
        print(f"  même nombre de sinistres  : {r['meme_nb_sinistres']:.1%}")
        print(f"  charge 2004 / 2003        : médiane {r['ratio_charges_median']:.4f}, "
              f"{r['part_ratio_1_02']:.1%} entre 1,015 et 1,025")


if __name__ == "__main__":
    main()
