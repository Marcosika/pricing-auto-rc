# Consignes pour Claude — projet pricing auto RC

Ce fichier est lu automatiquement par Claude Code à l'ouverture du projet, sur n'importe quel appareil.
Le détail de la démarche, des constats et des décisions est dans `README.md` : le lire avant de commencer.

## Règles de travail (à respecter à chaque échange)

1. **Langue** : répondre en français.
2. **Demander avant d'agir** : quand une étape est finie, présenter le résultat et demander l'accord avant toute
   nouvelle action (modifier un notebook, appliquer une transformation, entraîner un modèle, committer, pousser).
3. **Valider chaque regroupement** : tout regroupement de modalités est proposé un par un, avec ses chiffres
   (exposition, sinistres, fréquence), et n'est appliqué qu'après accord. Respecter les noms de groupes donnés.
4. **Notebook de travail** : travailler dans `Pricng_project_v2.ipynb`. **Ne pas créer de nouveau notebook**, ni de
   copie de sauvegarde (l'historique Git en tient lieu). `Pricng_project.ipynb` (v1) n'est modifié que sur demande.
5. **Code propre à chaque action, jamais « à la fin »** :
   - fonctions avec docstring, commentaires utiles, une instruction par ligne, noms lisibles ;
   - lignes de 120 caractères au plus, pas de code dupliqué, pas de `exec` ;
   - scripts avec `main()`, `argparse` (option `--donnees`) et `if __name__ == "__main__"` ;
   - **tests pytest pour toute nouvelle fonction** ; `python -m pytest` doit passer avant chaque commit ;
   - les fonctions vont dans `eda_rc.py` (exploration, graphiques), `prep_rc.py` (préparation, cadre de
     modélisation) ou `analyses/outils.py` (calculs communs aux scripts) ; le notebook ne fait que les appeler.
6. **Vérifier avant d'affirmer** : chiffrer les constats sur les données, réexécuter les notebooks après une
   modification des modules, et dire franchement quand quelque chose est un oubli ou une erreur.
7. **Dépôt** : tenir `README.md` à jour (journal des décisions daté). Le `.gitignore` est une **liste blanche** :
   tout nouveau fichier du projet doit y être ajouté explicitement. Ne jamais versionner de clés ou secrets.

## Commandes utiles (depuis la racine du dépôt)

```bash
python -m pytest                       # 71 tests, quelques secondes
jupyter lab                            # lancer depuis la racine : chemins relatifs data/ et modules
python analyses/selection2.py --help   # chaque script d'analyse a un main() et l'option --donnees
```

## Ce qu'il faut savoir sur les données (détails : README §5)

- Chaque police-année apparaît en **3 versions a/b/c** presque identiques → poids 1/3, jamais de découpage ligne
  à ligne.
- **2004 est presque une copie de 2003** (mêmes polices, mêmes sinistres revalorisés de 2 %) → 2004 ne sert pas
  de base de validation, seulement de contrôle de stabilité.
- `Garage` et `Marketing` portent la même information ; montants forfaitaires (897, 915, 1 121) ; 5 sinistres graves
  au-delà de 50 000 (écrêtement à 50 000).

## Décisions validées

| Date | Décision |
|---|---|
| 26/11 | v1 sans `MaritalStatus` / `JobCode` ; v2 avec « Inconnu ». `BonusMalus` numérique + tranches ordonnées. |
| 27/11 | `Garage_x_Marketing` à la place de `Garage` et `Marketing`. |
| 27/11 | Regroupements (`prep_rc.REGROUPEMENTS`) : VehPower « P2-P7 » et « P15-P17 », Area « A9-A12 », VehClass « Expensive+ », VehUsage « Professional », LicenceNb « 4+ », JobCode Retailer et Farmer → Other, MaritalStatus « Single/Divorced ». |
| 27/11 | 3 versions avec un poids de 1/3. |
| 27/11 | Validation croisée **groupée par numéro de police** (partie de `IDpol` avant le point), 5 plis, graine 2026 ; 2003 → 2004 en contrôle de stabilité uniquement. |
| 27/11 | Rechargement de l'écrêtement par **calage global final** sur prédictions hors échantillon. |
| 28/11 | Travail dans le notebook v2 uniquement. |
| 04/12 | Code propre et testé à chaque action. |

## Où on en est (04/12/2026)

- Fait : EDA, préparation (variable croisée, regroupements), cadre de modélisation (poids, groupes, plis, calage,
  observé / prédit) dans le notebook v2 ; tests ; dépôt GitHub.
- **En attente de validation par l'utilisateur** : la liste des variables (README §7). Proposition : noyau
  `BonusMalus` (log), `DrivAge` (tranches), `VehAge` (tranches), `Area_grp`, `Year` ; ajouter `VehGas` ; écarter
  `JobCode_grp`, `PayFreq`, `Garage_x_Marketing`, `Region`, `MaritalStatus_grp`, `Channel`, `VehPower_grp`,
  `LicenceNb_grp`, `DrivGender` (interdit comme critère tarifaire dans l'UE).
- Ensuite, à faire valider une par une : structure du modèle (fréquence × coût moyen recommandé, ou Tweedie),
  traitement de 2004 dans le modèle final (`Year` en variable ou poids réduit), entraînement GLM puis LightGBM,
  contrôle de stabilité 2004, calage global, tarif.
