"""Tests unitaires des fonctions critiques de prep_rc (celles qui alimentent le modèle).

Les tests utilisent de petites tables fabriquées à la main : ils sont rapides et ne dépendent pas de la vraie base.
Le dernier groupe de tests (marqué « donnees ») vérifie les règles sur la vraie base ; il est ignoré si le fichier
data/pricing_train.parquet est absent.

Lancer depuis la racine du dépôt : python -m pytest
"""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import prep_rc as prep

DONNEES = Path(__file__).resolve().parents[1] / "data" / "pricing_train.parquet"


# ============================================================================= variable croisée
def test_croiser_libelle_et_nom():
    d = pd.DataFrame({"Garage": ["Street", "Closed zbox"], "Marketing": ["M4", "M1"]})
    s = prep.croiser(d, "Garage", "Marketing")
    assert s.tolist() == ["Street | M4", "Closed zbox | M1"]
    assert s.name == "Garage_x_Marketing"


def test_table_croisement_ne_liste_que_les_combinaisons_observees():
    d = pd.DataFrame({"a": ["x", "x", "y", "y"], "b": ["1", "1", "2", "2"]})
    t = prep.table_croisement(d, "a", "b")
    assert len(t) == 2                                   # (x, 1) et (y, 2) ; (x, 2) et (y, 1) absentes
    assert t["lignes"].sum() == 4
    assert t["part (%)"].sum() == pytest.approx(100)


# ============================================================================= regroupements
def test_regrouper_remplace_seulement_les_modalites_listees():
    s = pd.Series(["P2", "P5", "P10", "P16"], name="VehPower")
    out = prep.regrouper(s, {"P2": "P2-P7", "P5": "P2-P7", "P16": "P15-P17"})
    assert out.tolist() == ["P2-P7", "P2-P7", "P10", "P15-P17"]
    assert out.name == "VehPower"


def test_regrouper_cles_numeriques_et_textes_equivalentes():
    # LicenceNb est stocké en float (4.0) : la clé texte « 4 » doit le reconnaître
    s = pd.Series([1.0, 4.0, 5.0, 6.0])
    out = prep.regrouper(s, {"4": "4+", "5": "4+", 6.0: "4+"})
    assert out.tolist() == ["1", "4+", "4+", "4+"]


def test_regrouper_avec_ordre_donne_une_categorie_ordonnee():
    s = pd.Series(["3", "1", "4+", "2"])
    out = prep.regrouper(s, {}, ordre=["1", "2", "3", "4+"])
    assert isinstance(out.dtype, pd.CategoricalDtype) and out.cat.ordered
    assert list(out.cat.categories) == ["1", "2", "3", "4+"]
    assert out.tolist() == ["3", "1", "4+", "2"]          # l'ordre des lignes est conservé


def test_regrouper_refuse_une_modalite_absente_de_l_ordre():
    with pytest.raises(ValueError, match="absentes de l'ordre"):
        prep.regrouper(pd.Series(["1", "inattendue"]), {}, ordre=["1", "2"])


def test_regrouper_garde_l_index():
    s = pd.Series(["a", "b"], index=[10, 20])
    assert prep.regrouper(s, {"a": "z"}, ordre=["b", "z"]).index.tolist() == [10, 20]


def test_appliquer_regroupements_cree_des_colonnes_sans_toucher_l_origine():
    d = pd.DataFrame({"VehUsage": ["Professional", "Professional run", "Private+trip to office"]})
    out, crees = prep.appliquer_regroupements(d, {"VehUsage": {"Professional run": "Professional"}}, ordres={})
    assert crees == ["VehUsage_grp"]
    assert out["VehUsage_grp"].tolist() == ["Professional", "Professional", "Private+trip to office"]
    assert out["VehUsage"].tolist() == d["VehUsage"].tolist()     # colonne d'origine intacte
    assert "VehUsage_grp" not in d.columns                       # la table d'entrée n'est pas modifiée


def test_regles_validees_sont_coherentes():
    r = prep.REGROUPEMENTS
    assert {r["VehPower"][f"P{i}"] for i in (2, 4, 5, 6, 7)} == {"P2-P7"}
    assert {r["VehPower"][f"P{i}"] for i in (15, 16, 17)} == {"P15-P17"}
    assert "P8" not in r["VehPower"] and "P14" not in r["VehPower"]
    assert {r["Area"][a] for a in ("A9", "A10", "A12")} == {"A9-A12"}
    assert set(r["VehClass"].values()) == {"Expensive+"}
    # chaque modalité regroupée ordonnée doit figurer dans l'ordre déclaré
    for col, ordre in prep.ORDRES.items():
        assert set(r[col].values()) <= set(ordre)


def test_avant_apres_signale_les_groupes():
    d = pd.DataFrame({"x": ["a", "b", "c", "c"], "x_grp": ["ab", "ab", "c", "c"]})
    t = prep.avant_apres(d, "x", "x_grp")
    assert t.loc[("ab", "a"), "regroupée"] and t.loc[("ab", "b"), "regroupée"]
    assert not t.loc[("c", "c"), "regroupée"]
    assert t.loc[("ab", "a"), "lignes du groupe"] == 2


# ============================================================================= groupes et plis
def test_groupe_police_prend_la_partie_avant_le_point():
    d = pd.DataFrame({"IDpol": ["1000937.100a", "1000937.100c", "90103543.10d", "557.100b"]})
    assert prep.groupe_police(d).tolist() == ["1000937", "1000937", "90103543", "557"]


@pytest.fixture
def groupes():
    """60 polices de tailles variées (3 à 24 lignes), comme dans la vraie base."""
    rng = np.random.default_rng(0)
    tailles = rng.choice([3, 6, 12, 24], size=60)
    return pd.Series(np.repeat([f"P{i}" for i in range(60)], tailles))


def test_plis_un_groupe_dans_un_seul_pli(groupes):
    plis = prep.plis_groupes(groupes, n_plis=5)
    assert (plis.groupby(groupes).nunique() == 1).all()
    assert sorted(plis.unique()) == [0, 1, 2, 3, 4]


def test_plis_reproductibles_et_dependants_de_la_graine(groupes):
    a = prep.plis_groupes(groupes, graine=2026)
    assert a.equals(prep.plis_groupes(groupes, graine=2026))
    assert not a.equals(prep.plis_groupes(groupes, graine=1))


def test_plis_equilibres_en_lignes(groupes):
    taille = prep.plis_groupes(groupes, n_plis=5).value_counts()
    assert taille.max() - taille.min() <= 24          # écart au plus égal à la taille du plus gros groupe


def test_verifier_plis_accepte_un_bon_decoupage(groupes):
    plis = prep.plis_groupes(groupes)
    assert (prep.verifier_plis(groupes, plis) == 1).all()


def test_verifier_plis_bloque_une_fuite():
    g = pd.Series(["A", "A", "B"])
    with pytest.raises(AssertionError, match="plusieurs plis"):
        prep.verifier_plis(g, pd.Series([0, 1, 1]))


# ============================================================================= calage
def test_calage_global_sans_poids():
    assert prep.calage_global(pd.Series([2.0, 4.0]), pd.Series([1.0, 2.0])) == pytest.approx(2.0)


def test_calage_global_pondere():
    obs, pred, w = pd.Series([10.0, 0.0]), pd.Series([5.0, 5.0]), pd.Series([1.0, 3.0])
    # (1×10 + 3×0) / (1×5 + 3×5) = 10 / 20
    assert prep.calage_global(obs, pred, w) == pytest.approx(0.5)


def test_calage_global_retrouve_la_charge_brute():
    brute = pd.Series([100.0, 60_000.0, 300.0])
    ecretee = brute.clip(upper=50_000)
    k = prep.calage_global(brute, ecretee)
    assert (k * ecretee).sum() == pytest.approx(brute.sum())


# ============================================================================= observé / prédit
@pytest.fixture
def table_op():
    return pd.DataFrame({
        "zone": ["A1", "A1", "A2", "A2", "A10", "A10"],
        "nb_sinistres_RC": [1.0, 0.0, 2.0, 1.0, 0.0, 1.0],
        "pred": [0.2, 0.2, 0.2, 0.2, 0.2, 0.2],
        "Exposure": 1.0,
        "poids": 1 / 3,
    })


def test_observe_vs_predit_aligne_le_niveau(table_op):
    t = prep.observe_vs_predit(table_op, "zone", "nb_sinistres_RC", "pred")
    assert t["observé"].sum() == pytest.approx(t["prédit"].sum())
    assert t.attrs["facteur_alignement"] == pytest.approx(5 / 1.2)


def test_observe_vs_predit_sans_alignement(table_op):
    t = prep.observe_vs_predit(table_op, "zone", "nb_sinistres_RC", "pred", aligner=False)
    assert t["prédit"].sum() == pytest.approx(0.2 * 6 / 3)
    assert t.attrs["facteur_alignement"] == 1.0


def test_observe_vs_predit_ordre_naturel_et_ratio(table_op):
    t = prep.observe_vs_predit(table_op, "zone", "nb_sinistres_RC", "pred")
    assert t.index.tolist() == ["A1", "A2", "A10"]      # A2 avant A10
    assert t.loc["A2", "O/P"] == pytest.approx(3 / 5 * 3)   # 3 sinistres sur 5, prédit 1/3 du total
    assert t["exposition"].sum() == pytest.approx(2.0)  # 6 lignes × poids 1/3


def test_observe_vs_predit_ratio_1_si_prediction_parfaite(table_op):
    d = table_op.assign(pred=table_op["nb_sinistres_RC"] + 1e-12)
    t = prep.observe_vs_predit(d, "zone", "nb_sinistres_RC", "pred")
    assert np.allclose(t["O/P"], 1.0)
    assert not t["hors intervalle"].any()


# ============================================================================= vraie base (ignoré si absente)
@pytest.fixture(scope="module")
def base():
    """La vraie base, avec MaritalStatus et JobCode manquants remplacés par « Inconnu » (comme le notebook v2)."""
    d = pd.read_parquet(DONNEES)
    d[["MaritalStatus", "JobCode"]] = d[["MaritalStatus", "JobCode"]].fillna("Inconnu")
    return d


@pytest.mark.skipif(not DONNEES.exists(), reason="data/pricing_train.parquet absent")
class TestSurLaVraieBase:

    def test_aucune_modalite_oubliee_ni_ligne_perdue(self, base):
        out, crees = prep.appliquer_regroupements(base)
        assert len(out) == len(base)
        assert out[crees].notna().all().all()

    def test_plus_de_modalite_sous_1_pourcent(self, base):
        out, crees = prep.appliquer_regroupements(base)
        for c in crees:
            assert out[c].value_counts(normalize=True).min() >= 0.01, c

    def test_garage_et_marketing_sont_en_correspondance_1_pour_1(self, base):
        assert len(prep.table_croisement(base, "Garage", "Marketing")) == 4

    def test_plis_sans_fuite_sur_la_vraie_base(self, base):
        g = prep.groupe_police(base)
        plis = prep.plis_groupes(g)
        prep.verifier_plis(g, plis)
        # les 3 versions et les 2 années d'une même police sont toujours dans le même pli
        assert (plis.groupby(base["IDpol"]).nunique() == 1).all()

    def test_facteur_de_rechargement(self, base):
        k = prep.calage_global(base["charge_RC"], base["charge_RC_ecretee"], pd.Series(1 / 3, index=base.index))
        assert k == pytest.approx(1.0649, abs=1e-4)
