"""Tests unitaires de eda_rc : tri et découpage des modalités, indicateurs, mesures de lien et de dérive.

Les graphiques sont testés seulement sur leur construction (une figure plotly est renvoyée sans erreur) :
leur rendu se vérifie à l'œil dans les notebooks.

Lancer depuis la racine du dépôt : python -m pytest
"""
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import pytest

import eda_rc as eda


@pytest.fixture
def petite_base():
    """12 lignes : 2 versions × 2 années × 3 polices, avec sinistres et charges connus."""
    return pd.DataFrame({
        "version": ["a"] * 6 + ["b"] * 6,
        "Year": [2003, 2003, 2003, 2004, 2004, 2004] * 2,
        "zone": ["A2", "A10", "A2", "A2", "A10", "A2"] * 2,
        "age": [20, 30, 40, 50, 60, 70] * 2,
        "nb_sinistres_RC": [1, 0, 0, 2, 0, 1] * 2,
        "charge_RC": [1000.0, 0, 0, 60000.0, 0, 500.0] * 2,
        "charge_RC_ecretee": [1000.0, 0, 0, 50000.0, 0, 500.0] * 2,
        "Exposure": 1.0,
    })


# ============================================================================= tri et découpage
@pytest.mark.parametrize("libelles, attendu", [
    (["P10", "P2", "P9"], ["P2", "P9", "P10"]),                                  # tri naturel
    (["A10", "A2", "A9-A12"], ["A2", "A9-A12", "A10"]),                          # groupe « A9-A12 » trié sur 9
    (["(2.0, 3.0]", "(-0.001, 2.0]", "(14.0, 89.0]"], ["(-0.001, 2.0]", "(2.0, 3.0]", "(14.0, 89.0]"]),
    ([">100", "51-60", "50", "86-100"], ["50", "51-60", "86-100", ">100"]),
    (["(manquant)", "10", "5"], ["5", "10", "(manquant)"]),                      # manquant toujours en dernier
])
def test_ordre_modalites(libelles, attendu):
    assert eda.ordre_modalites(libelles) == attendu


def test_ordre_modalites_respecte_une_categorie_ordonnee():
    d = pd.DataFrame({"c": pd.Categorical(["Cheap", "Cheapest"], categories=["Cheapest", "Cheap"], ordered=True)})
    assert eda.ordre_modalites(["Cheap", "Cheapest"], d, "c") == ["Cheapest", "Cheap"]


def test_bins_numerique_avec_peu_de_valeurs_reste_en_valeurs():
    d = pd.DataFrame({"x": [1.0, 2.0, 2.0, np.nan]})
    assert eda.bins(d, "x").tolist() == ["1", "2", "2", "(manquant)"]


def test_bins_numerique_avec_beaucoup_de_valeurs_en_quantiles():
    d = pd.DataFrame({"x": np.arange(100.0)})
    b = eda.bins(d, "x", n_bins=4)
    assert b.nunique() == 4
    assert b.value_counts().min() == 25


def test_is_numeric_exclut_les_booleens():
    assert eda.is_numeric(pd.Series([1.0, 2.0]))
    assert not eda.is_numeric(pd.Series([True, False]))
    assert not eda.is_numeric(pd.Series(["a"]))


# ============================================================================= indicateurs
def test_kpis_divise_les_sommes_par_le_nombre_de_versions(petite_base):
    t = eda.kpis(petite_base, "Year")
    assert t.loc[2003, "exposition"] == 3          # 6 lignes ÷ 2 versions
    assert t.loc[2004, "nb_sinistres"] == 3
    assert t.loc[2004, "fréquence"] == pytest.approx(1.0)
    assert t.loc[2004, "coût_moyen"] == pytest.approx(60500 / 3)
    assert t.loc[2004, "prime_pure_ecretee"] == pytest.approx(50500 / 3)
    assert t["part_expo"].sum() == pytest.approx(1.0)


def test_kpis_cout_moyen_vide_sans_sinistre():
    d = pd.DataFrame({"g": ["x"], "nb_sinistres_RC": [0], "charge_RC": [0.0], "charge_RC_ecretee": [0.0],
                      "Exposure": [1.0]})
    assert np.isnan(eda.kpis(d, "g").loc["x", "coût_moyen"])


def test_portfolio_et_one_way_coherents(petite_base):
    total = eda.portfolio(petite_base)
    t = eda.one_way(petite_base, "zone")
    assert t.index.tolist() == ["A2", "A10"]
    assert t["exposition"].sum() == pytest.approx(total["exposition"])
    assert t["nb_sinistres"].sum() == pytest.approx(total["nb_sinistres"])


def test_frequent_amounts_compte_les_lignes_a_un_sinistre(petite_base):
    t = eda.frequent_amounts(petite_base)
    assert t.loc[1000.0, "total"] == 1             # 2 lignes ÷ 2 versions
    assert 60000.0 not in t.index                   # ligne à 2 sinistres exclue


def test_mean_excess_croissant_pour_une_loi_de_pareto():
    rng = np.random.default_rng(1)
    me = eda.mean_excess(rng.pareto(1.5, 20_000) + 1)
    assert me["excès_moyen"].iloc[-10:].mean() > me["excès_moyen"].iloc[:10].mean()


# ============================================================================= liens et dérive
def test_cramers_v_lien_parfait_et_independance():
    x = pd.Series(list("ab") * 500)
    assert eda.cramers_v(x, x.map({"a": "M1", "b": "M2"})) == pytest.approx(1.0, abs=1e-3)
    rng = np.random.default_rng(0)
    assert eda.cramers_v(pd.Series(rng.choice(list("ab"), 5000)), pd.Series(rng.choice(list("xy"), 5000))) < 0.05


def test_cramers_v_une_seule_modalite_renvoie_nan():
    assert np.isnan(eda.cramers_v(pd.Series(["a"] * 10), pd.Series(list("xy") * 5)))


def test_top_pairs_trie_par_valeur_absolue():
    m = pd.DataFrame([[1, 0.2, -0.9], [0.2, 1, 0.5], [-0.9, 0.5, 1]], index=list("abc"), columns=list("abc"))
    t = eda.top_pairs(m, 2)
    assert t.iloc[0][["variable 1", "variable 2"]].tolist() == ["a", "c"]
    assert t.iloc[1]["valeur"] == 0.5


def test_psi_nul_pour_deux_distributions_identiques_et_positif_sinon():
    a = pd.Series(list("aabb"))
    assert eda.psi(a, a) == pytest.approx(0.0)
    assert eda.psi(a, pd.Series(list("aaab"))) > 0


def test_drift_table_lecture(petite_base):
    t = eda.drift_table(petite_base, ["zone"])
    assert t.loc["zone", "lecture"] == "stable"     # même répartition des zones en 2003 et 2004


# ============================================================================= graphiques (construction seulement)
def test_les_graphiques_principaux_se_construisent(petite_base):
    figures = [
        eda.plot_variable(petite_base, "zone"),
        eda.plot_crosstab(petite_base.assign(z2=petite_base["zone"]), "zone", "z2"),
        eda.plot_categorical_shares(petite_base, ["zone"]),
        eda.hist(petite_base["charge_RC"], "test", log=True),
    ]
    assert all(isinstance(f, go.Figure) for f in figures)
