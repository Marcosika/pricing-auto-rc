"""Tests des scripts d'analyse : fonctions communes (outils) et fonctions de chaque script.

Chaque script doit s'importer sans rien exécuter (tout est dans main()). Les fonctions de calcul sont testées sur
de petites tables ; les tests sur la vraie base sont ignorés si data/pricing_train.parquet est absent.
Les modules sont importés entiers (« import selection ») pour que pytest ne prenne pas leurs fonctions
`test_retrait` et `test_ajout_retrait` pour des tests.

Lancer depuis la racine du dépôt : python -m pytest
"""
import importlib
import inspect

import numpy as np
import pandas as pd
import pytest

import outils

SCRIPTS = ["versions_abc", "annees_2003_2004", "sans_version", "une_version", "selection", "selection2"]


# ============================================================================= structure des scripts
@pytest.mark.parametrize("nom", SCRIPTS)
def test_script_importable_sans_effet_et_avec_main(nom, capsys):
    module = importlib.import_module(nom)
    assert capsys.readouterr().out == ""                       # rien n'est exécuté à l'import
    assert callable(getattr(module, "main", None))
    assert module.__doc__ and "Usage" in module.__doc__
    fonctions = [f for _, f in inspect.getmembers(module, inspect.isfunction) if f.__module__ == nom]
    assert fonctions and all(f.__doc__ for f in fonctions)     # toutes les fonctions sont documentées


def test_toutes_les_fonctions_de_outils_sont_documentees():
    fonctions = [f for _, f in inspect.getmembers(outils, inspect.isfunction) if f.__module__ == "outils"]
    assert all(f.__doc__ for f in fonctions)


def test_option_donnees_par_defaut():
    args = outils.parser_commun("test").parse_args([])
    assert args.donnees == outils.CHEMIN_DONNEES


# ============================================================================= déviances
def test_deviance_poisson_nulle_si_prediction_parfaite():
    y = np.array([0.0, 1.0, 3.0])
    assert outils.deviance_poisson(y, y + 1e-15) == pytest.approx(0.0, abs=1e-9)


def test_deviance_poisson_valeur_connue_et_poids():
    # y = 0, μ = 0,5 : 2 × (0 − (0 − 0,5)) = 1 ; avec un poids de 3 : 3
    assert outils.deviance_poisson([0.0], [0.5]) == pytest.approx(1.0)
    assert outils.deviance_poisson([0.0], [0.5], [3.0]) == pytest.approx(3.0)


def test_deviance_tweedie_nulle_si_prediction_parfaite_et_positive_sinon():
    y = np.array([0.0, 100.0, 2000.0])
    assert outils.deviance_tweedie(y[1:], y[1:]) == pytest.approx(0.0, abs=1e-6)
    assert outils.deviance_tweedie(y, np.full(3, 700.0)) > 0


def test_deviance_tweedie_refuse_une_puissance_hors_intervalle():
    with pytest.raises(ValueError):
        outils.deviance_tweedie([1.0], [1.0], puissance=2.0)


# ============================================================================= matrice et validation croisée
def test_matrice_explicative_indicatrices_et_numeriques_reduites():
    d = pd.DataFrame({"c": ["x", "y", "z", "x"], "n": [1.0, 2.0, 3.0, 4.0]})
    X = outils.matrice_explicative(d, ["c"], ["n"])
    assert X.shape == (4, 3)                                    # 2 indicatrices (x en référence) + 1 numérique
    assert X[:, -1].mean() == pytest.approx(0.0) and X[:, -1].std(ddof=1) == pytest.approx(1.0)
    assert outils.matrice_explicative(d, [], []).shape == (4, 0)


@pytest.fixture
def base_synthetique():
    """3 000 lignes avec un vrai effet de la variable « risque » sur la fréquence, et une variable « bruit »."""
    rng = np.random.default_rng(0)
    n = 3000
    risque = rng.choice(["faible", "fort"], n)
    lam = np.where(risque == "fort", 0.3, 0.05)
    return pd.DataFrame({
        "risque": risque,
        "bruit": rng.choice(["u", "v"], n),
        "nb_sinistres_RC": rng.poisson(lam),
        "charge_RC_ecretee": rng.poisson(lam) * 1000.0,
        "poids": 1.0,
        "pli": np.arange(n) % 5,
    })


def test_validation_croisee_detecte_une_variable_utile(base_synthetique):
    d2_utile = outils.d2_validation_croisee(base_synthetique, ["risque"], [])
    d2_bruit = outils.d2_validation_croisee(base_synthetique, ["bruit"], [])
    assert d2_utile > 0.05
    assert d2_bruit < 0.005


def test_d2_par_pli_coherent_avec_le_d2_global(base_synthetique):
    par_pli = outils.d2_par_pli(base_synthetique, ["risque"], [])
    assert len(par_pli) == 5 and (par_pli > 0).all()
    t = outils.deviances_par_pli(base_synthetique, ["risque"], [])
    attendu = 1 - t["deviance_modele"].sum() / t["deviance_reference"].sum()
    assert outils.d2_validation_croisee(base_synthetique, ["risque"], []) == pytest.approx(attendu)


def test_cible_inconnue_refusee(base_synthetique):
    with pytest.raises(ValueError):
        outils.d2_validation_croisee(base_synthetique, ["risque"], [], cible="autre")


# ============================================================================= fonctions des scripts
def test_selection_sans():
    import selection
    assert selection.sans(["a", "b", "c"], "b", "z") == ["a", "c"]


def test_indicateurs_par_version():
    d = pd.DataFrame({"version": ["a", "a", "b", "b"], "nb_sinistres_RC": [1, 0, 0, 0],
                      "charge_RC": [60000.0, 0, 0, 0], "charge_RC_ecretee": [50000.0, 0, 0, 0]})
    t = outils.indicateurs_par_version(d)
    assert t.loc["a", "fréquence"] == 0.5 and t.loc["3 versions", "fréquence"] == 0.25
    assert t.loc["a", "rechargement"] == pytest.approx(1.2)


def test_marge_erreur_reelle_plus_large():
    import sans_version
    d = pd.DataFrame({"version": list("abc") * 100, "zone": "Z", "nb_sinistres_RC": [1, 0, 0] * 100})
    m = sans_version.marge_erreur(d, "zone", "Z")
    assert m["marge_reelle"] / m["marge_version_ignoree"] == pytest.approx(np.sqrt(3))


def test_comparer_annees_detecte_une_copie_revalorisee():
    import annees_2003_2004
    d = pd.DataFrame({
        "version": "a", "IDpol": ["p1", "p1", "p2", "p2"], "Year": [2003, 2004, 2003, 2004],
        "DrivAge": [30, 30, 40, 40], "VehAge": [5, 5, 2, 2],
        "nb_sinistres_RC": [1, 1, 0, 0], "charge_RC": [1000.0, 1020.0, 0, 0],
    })
    r = annees_2003_2004.comparer_annees(d, "a")
    assert r["polices_communes"] == 2 and r["part_des_polices_2004"] == 1.0
    assert r["ratio_charges_median"] == pytest.approx(1.02)
    assert r["ecart_age_vehicule"] == {0: 2}


def test_versions_comparer_a():
    import versions_abc
    base = pd.DataFrame({"IDpol": ["p1", "p2"], "Year": [2003, 2003], "x": [1, 2]})
    d = pd.concat([base.assign(version="a"), base.assign(version="b", x=[1, 9]), base.assign(version="c")])
    tables = versions_abc.tables_par_version(d)
    part, colonnes = versions_abc.comparer_a(tables, "b")
    assert part == 0.5 and colonnes["x"] == 0.5
    assert versions_abc.lignes_identiques_partout(tables) == 0.5


# ============================================================================= vraie base (ignoré si absente)
@pytest.mark.skipif(not outils.CHEMIN_DONNEES.exists(), reason="data/pricing_train.parquet absent")
def test_preparer_base_modele_sur_la_vraie_base():
    brute = outils.charger_base()
    d = outils.preparer_base_modele(brute)
    assert len(d) == len(brute) and "Garage_x_Marketing" not in brute.columns   # entrée non modifiée
    colonnes = outils.VARIABLES_CATEGORIELLES + outils.VARIABLES_NUMERIQUES + ["poids", "pli", "groupe_police"]
    assert d[colonnes].notna().all().all()
    assert d["poids"].sum() == pytest.approx(46_771)
    assert (d.groupby("groupe_police")["pli"].nunique() == 1).all()


def test_relativites_bonus_malus_triees_par_valeur():
    import une_version
    d = pd.DataFrame({"BonusMalus_tranche": ["(100, 999]", "(0, 50]", "(50, 60]"] * 2,
                      "version": ["a"] * 3 + ["b"] * 3, "nb_sinistres_RC": [2, 0, 1] * 2})
    t = une_version.relativites_bonus_malus(d)
    assert t.index.tolist() == ["(0, 50]", "(50, 60]", "(100, 999]"]
    assert t.loc["(100, 999]", "a"] == pytest.approx(2.0)
