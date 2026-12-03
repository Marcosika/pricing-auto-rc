"""Que représente la colonne `version` (a / b / c) ? Compare les trois versions d'une même police-année.

Constat (26/11/2026) : mêmes polices et mêmes années dans les trois versions, 76 % des lignes identiques,
écarts sur l'âge (±1), le bonus-malus (±3 à 5) et la sinistralité (sinistres déplacés entre les suffixes d'un
même contrat, ou absents). Le suffixe lettre de `IDpol` n'a rien à voir avec `version`.

Usage (depuis la racine du dépôt) : python analyses/versions_abc.py [--donnees chemin.parquet]
"""
from __future__ import annotations

import pandas as pd

from outils import charger_base, indicateurs_par_version, parser_commun

CLE = ["IDpol", "Year"]


def tables_par_version(d: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Une table par version, indexée par (IDpol, Year) et triée, sans la colonne `version`."""
    return {v: g.set_index(CLE).sort_index().drop(columns="version") for v, g in d.groupby("version")}


def comparer_a(tables: dict[str, pd.DataFrame], autre: str) -> tuple[float, pd.Series]:
    """Compare la version `autre` à la version a.

    Renvoie la part des lignes qui diffèrent sur au moins une colonne, et la part de lignes identiques par
    colonne (seulement les colonnes qui ne sont pas identiques à 100 %).
    """
    differe = tables["a"].astype(str) != tables[autre].astype(str)
    part_identique = 1 - differe.mean()
    return float(differe.any(axis=1).mean()), part_identique[part_identique < 1]


def lignes_identiques_partout(tables: dict[str, pd.DataFrame]) -> float:
    """Part des polices-années strictement identiques dans les trois versions."""
    a = tables["a"].astype(str)
    identique_b = (a == tables["b"].astype(str)).all(axis=1)
    identique_c = (a == tables["c"].astype(str)).all(axis=1)
    return float((identique_b & identique_c).mean())


def main() -> None:
    """Affiche les effectifs, les écarts entre versions et les indicateurs par version."""
    args = parser_commun(__doc__.splitlines()[0]).parse_args()
    d = charger_base(args.donnees)
    print("lignes par version :", d["version"].value_counts().sort_index().to_dict())
    tables = tables_par_version(d)
    print(f"polices-années identiques dans les 3 versions : {lignes_identiques_partout(tables):.1%}")
    for autre in ("b", "c"):
        part, colonnes = comparer_a(tables, autre)
        print(f"\n== a vs {autre} : {part:.1%} des lignes diffèrent")
        print(colonnes.round(3).to_string())
    print("\n== indicateurs par version")
    print(indicateurs_par_version(d).round(4).to_string())


if __name__ == "__main__":
    main()
