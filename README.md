# Pricing auto RC — base `pricing_train.parquet`

Tarification de la **responsabilité civile automobile** à partir d'une base de 140 313 lignes (années 2003 et 2004).
Ce dépôt contient tout le travail fait du 26/11 au 04/12/2026 : nettoyage, exploration (EDA), préparation de la base
de modélisation, cadre de validation et proposition de variables. **Aucun modèle définitif n'est encore entraîné.**

## Sommaire

1. [Contenu du dépôt](#1-contenu-du-dépôt)
2. [Installation et exécution](#2-installation-et-exécution)
3. [Les données](#3-les-données)
4. [Ce qui a été fait, étape par étape](#4-ce-qui-a-été-fait-étape-par-étape)
5. [Constats importants sur la base](#5-constats-importants-sur-la-base)
6. [Journal des décisions](#6-journal-des-décisions)
7. [Proposition de variables (en attente de validation)](#7-proposition-de-variables-en-attente-de-validation)
8. [Prochaines étapes](#8-prochaines-étapes)

---

## 1. Contenu du dépôt

| Fichier | Rôle |
|---|---|
| `Pricng_project_v2.ipynb` | **Notebook principal.** `MaritalStatus` et `JobCode` conservés (manquants → « Inconnu »). EDA, préparation, cadre de modélisation. |
| `Pricng_project.ipynb` | Version 1 : `MaritalStatus` et `JobCode` supprimés (plus de 50 % de manquants). EDA et préparation, sans le cadre de modélisation. |
| `eda_rc.py` | Module d'exploration (lecture seule) : indicateurs, fiches variables, graphiques plotly. |
| `prep_rc.py` | Module de préparation : variable croisée, regroupements de modalités, poids, groupes de police, plis, calage, observé / prédit. |
| `analyses/` | Scripts qui ont servi aux décisions (versions a/b/c, années 2003/2004, sélection des variables) ; fonctions communes dans `analyses/outils.py`. |
| `tests/` | Tests unitaires pytest de `prep_rc.py`, `eda_rc.py` et des scripts d'analyse (71 tests). |
| `pytest.ini` | Configuration des tests (dossier `tests/`). |
| `CLAUDE.md` | Consignes lues automatiquement par Claude Code (règles de travail, décisions, état d'avancement). |
| `data/pricing_train.parquet` | La base (2,6 Mo). |
| `requirements.txt` | Bibliothèques Python et versions utilisées. |

Les notebooks sont **enregistrés avec leurs sorties** (tableaux et graphiques) : on peut les lire sans les relancer.

## 2. Installation et exécution

Python 3.11 recommandé.

```bash
git clone https://github.com/Marcosika/pricing-auto-rc.git
cd pricing-auto-rc
python -m venv .venv
# Windows : .venv\Scripts\activate   |   macOS / Linux : source .venv/bin/activate
pip install -r requirements.txt
jupyter lab
```

**Lancer Jupyter depuis la racine du dépôt** : les notebooks lisent `data/pricing_train.parquet` en chemin relatif et
importent `eda_rc` et `prep_rc` depuis le même dossier. Exécuter les cellules **dans l'ordre** (« Run All »).

Les scripts d'analyse se lancent aussi depuis la racine, par exemple :

```bash
python analyses/annees_2003_2004.py
```

Chaque script a un `main()` et accepte l'option `--donnees` pour lire un autre fichier (`python analyses/selection.py --help`). Tout le calcul commun (chargement, préparation identique au notebook v2, déviances, validation croisée groupée) est dans `analyses/outils.py`.

| Script | Question traitée |
|---|---|
| `analyses/versions_abc.py` | Que représente la colonne `version` ? |
| `analyses/sans_version.py` | Que se passe-t-il si on ignore `version` ? |
| `analyses/une_version.py` | Garder une seule version ou les trois ? |
| `analyses/annees_2003_2004.py` | 2004 est-elle une vraie année de plus ? |
| `analyses/selection.py` | Apport de chaque variable (test « sans la variable »). |
| `analyses/selection2.py` | Apport de chaque variable autour du noyau retenu. |

### Tests unitaires

```bash
python -m pytest
```

71 tests, exécutés en quelques secondes :

| Fichier | Ce qui est testé |
|---|---|
| `tests/test_prep_rc.py` (28) | variable croisée ; regroupements (correspondance, clés numériques, ordre, modalité inconnue refusée, colonne d'origine intacte) ; règles validées ; groupes de police ; plis (un groupe dans un seul pli, reproductibilité, équilibre, détection d'une fuite) ; calage global ; observé / prédit |
| `tests/test_eda_rc.py` (20) | tri des modalités (P2 < P10, intervalles négatifs, catégories ordonnées) ; découpage ; indicateurs divisés par le nombre de versions ; V de Cramér ; PSI ; excès moyen ; construction des graphiques |
| `tests/test_analyses.py` (23) | chaque script s'importe sans rien exécuter, a un `main()` et des fonctions toutes documentées ; déviances de Poisson et de Tweedie ; matrice du GLM ; la validation croisée détecte une variable utile et ignore une variable de bruit ; fonctions propres à chaque script |

La plupart des tests utilisent de petites tables fabriquées à la main ; ceux qui vérifient la vraie base sont ignorés si
`data/pricing_train.parquet` est absent. Les tests de `prep_rc.py` ont été contrôlés en introduisant volontairement des
bugs (calage non pondéré, plis qui fuient, ordre non vérifié) : chacun est détecté.

### Règles d'écriture du code

Toute modification doit laisser le code propre : fonctions avec docstring, une instruction par ligne et des noms
lisibles, lignes de 120 caractères au plus, pas de code dupliqué, scripts avec `main()`, et **tests pytest pour
toute nouvelle fonction** (`python -m pytest` doit passer avant chaque commit).

## 3. Les données

24 colonnes, une ligne par police × année × version.

| Groupe | Colonnes |
|---|---|
| Identifiants | `IDpol` (numéro de police + suffixe), `version` (a, b, c), `Year` (2003, 2004) |
| Conducteur | `DrivAge`, `DrivGender`, `MaritalStatus`, `BonusMalus`, `LicenceNb`, `JobCode` |
| Véhicule | `VehAge`, `VehClass`, `VehPower`, `VehGas`, `VehUsage`, `Garage` |
| Zone et distribution | `Area`, `Region`, `Channel`, `Marketing`, `PayFreq` |
| Cibles | `nb_sinistres_RC`, `charge_RC` (brute), `charge_RC_ecretee` (écrêtée à 50 000) |
| Exposition | `Exposure` (vaut toujours 1) |

Indicateurs du portefeuille (en polices-années, voir §5.1) : fréquence **0,070**, coût moyen **1 458**
(1 369 écrêté), prime pure **102** (96 écrêtée).

## 4. Ce qui a été fait, étape par étape

### 4.1 Correction du notebook d'origine (26/11)

Le notebook de départ chargeait la base, supprimait les colonnes à plus de 50 % de manquants et transformait
`BonusMalus` en texte. Points corrigés :

- cellules exécutées dans le désordre → notebooks reconstruits et exécutés dans l'ordre ;
- `BonusMalus` codé en texte (« CRM50.0 », 66 modalités, ordre perdu) → gardé **numérique**, plus une version en
  **tranches ordonnées** `BonusMalus_tranche` (50, 51-60, 61-70, 71-85, 86-100, >100) ;
- les cibles et `Exposure` étaient mélangées aux variables numériques (risque de fuite) → **séparées**, avec un
  contrôle bloquant ;
- imports inutilisés retirés, `Year` en entier.

Deux versions coexistent : **v1** supprime `MaritalStatus` et `JobCode`, **v2** les garde avec la modalité
« Inconnu ». Les manquants ne sont pas aléatoires : ils dépendent du canal (95 % pour le canal B) et la prime pure
vaut 113 quand l'information est renseignée contre 96 quand elle manque.

### 4.2 Exploration (EDA) — sections 1 à 9 des notebooks

Construite sur le modèle de l'EDA du projet IAA pricing (`eda_rc.py`).

1. Vue d'ensemble et qualité des variables.
2. Cibles : nombre de sinistres, coût par sinistre, montants répétés (forfaits), excès moyen, comparaison des versions.
3. Variables numériques : statistiques, distributions 2003 / 2004, boîtes à moustaches, corrélations Pearson et Spearman.
4. Variables catégorielles : répartition (modalités rares en rouge), fréquence ± 2σ, V de Cramér.
5. Liens numériques × catégorielles.
6. **Une fiche par variable** : part de l'exposition 2003 / 2004, fréquence, coût moyen, prime pure (brute et écrêtée).
7. Interactions croisées (âge × bonus-malus, etc.).
8. Stabilité 2003 → 2004 (PSI).
9. Classement des variables et synthèse.

Ordre logique imposé à `VehClass` (Cheapest → Most expensive) et `PayFreq` (Monthly → Annual).

### 4.3 Préparation de la base de modélisation (27/11)

Section « Préparation de la base de modélisation » des deux notebooks. Les colonnes d'origine ne sont jamais
écrasées : chaque transformation crée une **nouvelle colonne**.

**P1 — Variable croisée `Garage_x_Marketing`.** Seules 4 combinaisons sur 16 existent (Closed zbox ↔ M1, Opened
collective parking ↔ M2, Closed collective parking ↔ M3, Street ↔ M4) : les deux variables portent la même
information. Illustrations : carte du croisement, fiche variable, tableau comparatif des trois codages.

**P2 — Regroupement des modalités rares** (chaque regroupement a été validé un par un) :

| Variable | Regroupement | Modalités avant → après |
|---|---|---|
| `VehPower` | P2 à P7 → « P2-P7 » ; P15 à P17 → « P15-P17 » | 15 → 9 |
| `Area` | A9, A10, A12 → « A9-A12 » | 10 → 8 |
| `VehClass` | Expensive, More expensive, Most expensive → « Expensive+ » | 9 → 7 |
| `VehUsage` | Professional + Professional run → « Professional » | 3 → 2 |
| `LicenceNb` | 4, 5, 6 → « 4+ » | 6 → 4 |
| `JobCode` (v2) | Retailer et Farmer → « Other » | 8 → 6 |
| `MaritalStatus` (v2) | Single + Divorced → « Single/Divorced » | 6 → 5 |

Après regroupement, plus aucune modalité ne pèse moins de 1 % de l'exposition. Les règles sont écrites une seule fois
dans `prep_rc.REGROUPEMENTS` ; les colonnes créées portent le suffixe `_grp`.

### 4.4 Cadre de modélisation (28/11, notebook v2 uniquement)

| Section | Contenu |
|---|---|
| C1 | Colonne `poids` = 1/3 (la somme des poids = 46 771 polices-années). |
| C2 | Colonne `groupe_police` = numéro de police (partie de `IDpol` avant le point) : 16 293 groupes. |
| C3 | Colonne `pli` : 5 plis groupés par police, reproductibles (graine 2026), contrôle bloquant de non-fuite. |
| C4 | Fonction de calage global ; facteur de rechargement pur = 1,065, mais de 1,00 à 1,15 selon le pli. |
| C5 | Outil de contrôle observé / prédit par variable, niveau aligné, bande ±2σ (démonstration sans modèle). |

## 5. Constats importants sur la base

### 5.1 Les versions a / b / c

Chaque police-année apparaît **3 fois** (46 771 lignes par version). Ce ne sont ni des doublons, ni des années, ni
des produits : ce sont **trois réalisations plausibles du même portefeuille**.

- 76 % des lignes sont identiques dans les trois versions ;
- écarts : âge ±1 an, bonus-malus ±3 à 5 points, sinistres déplacés d'un suffixe à l'autre du même contrat ou absents ;
- les ratios sont stables (fréquence 0,070 dans les trois), mais la prime pure varie de 99,6 à 106,0.

**Ignorer la colonne `version`** ne change pas les moyennes mais fausse les incertitudes (marges d'erreur ≈ 1,7 fois
trop étroites) et surtout la validation : avec un découpage ligne à ligne, 96 % des lignes de validation ont la même
police-année dans l'apprentissage. Un modèle sur-ajusté obtient alors D² = +0,38 au lieu de −0,07 en découpage groupé.

### 5.2 2004 est presque une copie de 2003

- 99,98 % des polices 2004 sont déjà en 2003 ;
- `VehAge` identique d'une année à l'autre dans 99 % des cas (il devrait augmenter de 1), `DrivAge` dans 89 % ;
- même nombre de sinistres dans 91 % des cas ;
- quand une police est sinistrée les deux ans, la charge 2004 vaut **1,020 × la charge 2003** (mêmes sinistres
  revalorisés de 2 %).

Conséquence : une validation « entraîner sur 2003, tester sur 2004 » serait contaminée. 2004 sert seulement de
**contrôle de stabilité**.

### 5.3 Autres constats de l'EDA

- **Montants forfaitaires** : 897 représente 12 % des sinistres, 915 n'apparaît qu'en 2004, 1 121 revient souvent ;
  environ 4 % des sinistres ont une charge nulle.
- **Queue lourde** : 5 sinistres graves distincts au-dessus de 50 000 (88 511 à 212 184) font 6,1 % de la charge.
- `DrivAge` et `BonusMalus` sont liés (Spearman −0,62) : les jeunes conducteurs ont un bonus-malus plus élevé.
- Redondances : `Region` × `Channel` (V = 0,55), `VehClass` × `VehPower` (0,49), `Area` × `Region` (0,43).
- Composition du portefeuille stable entre 2003 et 2004 (PSI < 0,01), mais prime pure écrêtée +12 % en 2004.

## 6. Journal des décisions

| Date | Décision |
|---|---|
| 26/11 | Deux versions du notebook : v1 sans `MaritalStatus` / `JobCode`, v2 avec « Inconnu ». |
| 26/11 | `BonusMalus` numérique + tranches ordonnées. |
| 27/11 | Garder `Garage_x_Marketing` à la place de `Garage` et `Marketing`. |
| 27/11 | 7 regroupements de modalités (tableau §4.3), validés un par un. |
| 27/11 | Garder les **3 versions avec un poids de 1/3**. |
| 27/11 | **Validation croisée groupée par numéro de police** ; 2003 → 2004 en contrôle de stabilité seulement. |
| 27/11 | Rechargement de l'écrêtement par **calage global final**, calculé sur des prédictions hors échantillon. |
| 28/11 | Le travail continue dans le **notebook v2** uniquement (pas de nouveau notebook). |
| 04/12 | Code remis au propre immédiatement (scripts avec `main()`, `outils.py` commun, docstrings, tests de tous les modules) ; règle : chaque action à venir livre un code propre et testé. |
| 04/12 | Ajout de `CLAUDE.md` pour reprendre le travail avec Claude sur un autre appareil (MacBook). |

**Pourquoi un calage plutôt qu'un rechargement de la cible ?** On modélise la charge écrêtée, puis on multiplie les
prédictions par `Σ poids × charge brute / Σ poids × prédiction hors échantillon`. Avec un GLM à lien log, c'est
équivalent à recharger la cible ; avec LightGBM ou un modèle fréquence × coût, le calage corrige en plus le biais de
niveau. Un calage global est préféré à un calage par année (1,084 en 2003 contre 1,038 en 2004) car l'écart repose
sur un ou deux sinistres.

## 7. Proposition de variables (en attente de validation)

Test par GLM (fréquence en Poisson, prime pure écrêtée en Tweedie 1,5), 2 années, poids 1/3, 5 plis groupés
(`analyses/selection.py` et `selection2.py`). Le signal est faible (D² fréquence ≤ 0,7 %).

**Noyau proposé** — il bat le modèle avec toutes les variables sur chacun des 5 plis (D² fréquence 0,66 % contre 0,40 %) :

| Variable | Forme |
|---|---|
| `BonusMalus` | log(BM / 50) |
| `DrivAge` | tranches |
| `VehAge` | tranches |
| `Area_grp` | modalités regroupées |
| `Year` | 2003 / 2004 (selon la décision sur 2004) |

**Variables limites** : `VehGas` (améliore légèrement les deux cibles), `VehClass_grp` (fréquence seulement),
`VehUsage_grp` (apport nul).

**Variables à écarter** (dégradent la validation) : `JobCode_grp`, `PayFreq`, `Garage_x_Marketing`, `Region`,
`MaritalStatus_grp`, `Channel`, `VehPower_grp`, `LicenceNb_grp`, `DrivGender` (le sexe est en plus interdit comme
critère tarifaire dans l'UE depuis 2012).

## 8. Prochaines étapes

1. Valider la liste des variables (§7).
2. Choisir la structure : fréquence × coût moyen (recommandé, car `Area` aide la fréquence mais pas la prime pure) ou
   prime pure Tweedie.
3. Décider du traitement de 2004 dans le modèle final (`Year` en variable ou poids réduit).
4. Entraîner les modèles (GLM, puis LightGBM) en validation croisée groupée, comparer, contrôler la stabilité sur 2004.
5. Appliquer le calage global et produire le tarif.
