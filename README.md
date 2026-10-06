# Prédiction de la consommation énergétique Hilo (Hydro-Québec)



Un projet de science des données qui prédit, heure par heure, la consommation électrique totale des foyers abonnés au programme **Hilo** d'Hydro-Québec, à partir de données météo, temporelles et d'événements de pointe.

---

## 1. Contexte : c'est quoi, Hilo ?

**Hilo** est la filiale d'Hydro-Québec qui installe des thermostats et prises intelligentes chez les particuliers. En échange d'une récompense, Hilo peut réduire à distance le chauffage des foyers abonnés pendant les périodes de **pointe hivernale** (quand tout le monde chauffe en même temps et que le réseau électrique est sous tension), pour soulager le réseau.

Pour bien planifier ces événements de pointe, Hydro-Québec a besoin de savoir **à l'avance combien d'énergie l'ensemble des clients Hilo va consommer**, heure par heure. C'est le problème que ce projet essaie de résoudre : construire un modèle qui prédit cette consommation à partir de la météo, de l'heure, de la saison et de l'historique récent.

Les données proviennent du portail [donnees.hydroquebec.com](https://donnees.hydroquebec.com) (jeu de données « consommation-clients-evenements-pointe »), qui publie heure par heure, pour plusieurs postes (sous-stations), la consommation totale, le nombre de clients connectés, la météo locale et les indicateurs d'événements de pointe.

## 2. Le problème résolu

> **Étant donné l'heure, la saison, la météo et l'historique récent de consommation, prédire la consommation électrique totale (en kWh) du groupe de clients Hilo pour l'heure suivante.**

C'est un problème de **régression** sur une **série temporelle** : la variable à prédire (`energie_totale_consommee`) est un nombre continu, et l'ordre chronologique des données compte (on ne peut pas mélanger le passé et le futur n'importe comment).

## 3. Théorie et méthodologie

Le projet suit un pipeline classique en science des données : **nettoyage → analyse exploratoire → ingénierie des variables → modélisation → évaluation**. Voici les choix importants et pourquoi ils ont été faits.

### 3.1 Nettoyage des données et valeurs aberrantes

Le nombre de clients connectés a fortement augmenté avec le temps (d'environ 24 clients début 2022 à plus de 60 à partir de mi-2023). Comparer directement la consommation *totale* entre deux dates serait donc trompeur : une hausse pourrait simplement venir du fait qu'il y a plus de clients, pas d'une consommation individuelle plus élevée. Le projet calcule donc une variable normalisée :

```
consommation_par_client = energie_totale_consommee / clients_connectes
```

Cette variable sert à **détecter les erreurs de capteur** : certaines lignes affichaient plus de 1000 kWh/heure/client, une valeur physiquement impossible pour un foyer résidentiel (1 à 5 kWh/h est réaliste). Les lignes où `consommation_par_client > 20` sont donc retirées avant l'entraînement (voir `features.py`).

> ⚠️ `consommation_par_client` n'est **pas** une variable d'entrée du modèle : calculée à la même heure que la cible, elle revient à donner la réponse au modèle (fuite de la cible). Elle sert uniquement au filtrage ci-dessus et à construire ses **lags** (`conso_client_lag_1h`, `conso_client_lag_24h`, `conso_client_roll_mean_24h`), qui ne regardent que le passé. Pour la même raison, `column_1` (un simple numéro de ligne) est retiré.

### 3.2 Encodage cyclique du temps (transformation sinus/cosinus)

L'heure, le jour de la semaine et le mois sont des grandeurs **cycliques** : l'heure 23 est juste avant l'heure 0, tout comme décembre est juste avant janvier. Si on donnait ces valeurs telles quelles (0 à 23, 0 à 11...) à un modèle, il comprendrait que 23 et 0 sont très éloignés, ce qui est faux.

La solution standard est de projeter chaque variable cyclique sur un cercle, avec deux transformations :

```
x_sin = sin(2π · x / période)
x_cos = cos(2π · x / période)
```

où `période` vaut 24 pour l'heure, 7 pour le jour de la semaine et 12 pour le mois. Résultat : `heure_sin`/`heure_cos`, `jour_semaine_sin`/`jour_semaine_cos`, `mois_sin`/`mois_cos`. Avec ces deux nombres, 23h et 0h se retrouvent effectivement voisins dans l'espace transformé, ce que le modèle peut exploiter correctement.

### 3.3 Variables de décalage et moyennes mobiles (lags & rolling)

La consommation électrique est fortement **autocorrélée** : ce qui s'est passé il y a une heure, ou à la même heure hier, est un excellent indice de ce qui va se passer maintenant. Le projet ajoute donc :

- **Lags** : `energie_lag_1h`, `energie_lag_24h`, `conso_client_lag_1h`, `conso_client_lag_24h`, `temp_ext_lag_1h`, `temp_ext_lag_24h`, `event_lag_1h`, `event_lag_24h` — la valeur de chaque variable il y a 1h ou 24h.
- **Moyennes mobiles** : `energie_roll_mean_3h`, `energie_roll_mean_24h`, `conso_client_roll_mean_24h` — la tendance récente, calculée uniquement sur des valeurs passées (`shift(1)` avant le `rolling`) pour ne jamais laisser le modèle « voir le futur ».
- **Volatilité récente** : `energie_roll_std_24h`, l'écart-type des dernières 24h — une forte volatilité récente peut annoncer un pic de consommation.
- **Interaction froid × nuit** : `temp_x_night_interaction` (température × `heure_cos`), pour capturer l'effet combiné des nuits froides sur le chauffage.
- **Physique du chauffage** :
  - `hdd` (*heating degree*, degrés de chauffage) = `max(18 − température extérieure, 0)` : la consommation de chauffage croît à peu près linéairement avec cet écart ;
  - `temp_roll_mean_24h`, `temp_roll_min_24h` : le froid **cumulé** sur les 24 dernières heures (les pics extrêmes arrivent après plusieurs heures de grand froid, quand les bâtiments ont perdu leur chaleur) ;
  - `hdd_x_night` : degrés de chauffage × indicateur de nuit (1 à minuit, 0 à midi).
- **Poste** : `poste_code` (A, B, C encodés 0, 1, 2), traité comme une variable **catégorielle** par le modèle. Les postes ont des nombres de clients très différents (≈ 35, 50 et 100).

Les toutes premières lignes de chaque poste (qui n'ont pas encore 24h d'historique) sont retirées, puisqu'on ne peut pas calculer leurs lags.

### 3.4 Découpage entraînement / test

Le découpage est **temporel et commun aux trois postes** (voir `features.py`) :

- **Test** : la fenêtre du 1er décembre 2022 au 1er mars 2023 (hiver 2022-23), pour les trois postes. C'est l'hiver qui contient la quasi-totalité des pics > 800 kWh : c'est donc là qu'on peut mesurer honnêtement la capacité du modèle à prédire les pointes.
- **Entraînement** : tout le reste, en retirant une **marge de 48 h** de chaque côté de la fenêtre de test, pour que les lags et moyennes mobiles (jusqu'à 24 h) ne fassent pas « déborder » d'information entre les deux ensembles.

La fenêtre se règle avec `--test-start` / `--test-end` (et la marge avec `--gap-hours`).

> **Pourquoi ce changement ?** L'ancienne version triait par poste puis coupait les 80 % premières lignes. Résultat : le test ne contenait **que le poste C** (~100 clients) alors que l'entraînement contenait surtout A et B (30 à 43 clients), avec seulement ~28 heures > 800 kWh pour apprendre, contre 143 dans le test. Le modèle devait donc prédire des niveaux de consommation qu'il n'avait jamais vus.

### 3.5 Le modèle : Gradient Boosting sur la consommation *par client*

Le modèle utilisé est un **`HistGradientBoostingRegressor`** (scikit-learn), une implémentation rapide du *gradient boosting* — une famille de modèles qui construit une succession d'arbres de décision, où chaque nouvel arbre corrige les erreurs des arbres précédents. C'est un choix courant et performant pour des données tabulaires avec beaucoup d'interactions non linéaires (météo × heure × saison), sans nécessiter de normalisation préalable des variables.

**Limite importante des arbres : ils n'extrapolent pas.** Un arbre de décision prédit une moyenne des valeurs vues à l'entraînement : il ne peut jamais prédire plus que le maximum observé. Si on lui demande directement la consommation *totale*, il plafonne sur les pics extrêmes (poste avec beaucoup de clients + grand froid), d'où une sous-estimation systématique au-delà de 800 kWh.

Le projet contourne cette limite en trois points (voir `modeling/common.py`) :

1. **Cible par client** : le modèle apprend `energie_totale_consommee / clients_connectes`, puis la prédiction est multipliée par `clients_connectes`. La consommation par client varie peu d'un poste à l'autre, donc un poste plus gros ou une vague de nouveaux clients n'oblige plus le modèle à extrapoler.
2. **Contraintes monotones** (`monotonic_cst`) : la prédiction ne peut que **baisser** quand la température extérieure monte, et que **monter** quand `hdd` monte. Cela évite des comportements incohérents dans le grand froid, là où il y a peu d'exemples.
3. **Poste catégoriel** : le modèle peut apprendre les particularités de chaque poste.

Deux versions sont entraînées :

1. **Modèle de base** (`modeling/train.py`) : perte quadratique classique (le modèle apprend à prédire la **moyenne** de la consommation), `max_iter=500`, `learning_rate=0.08`, `max_depth=6`.
2. **Modèle optimisé** (`modeling/tune.py`) : les hyperparamètres (`learning_rate`, `max_depth`, `min_samples_leaf`, `l2_regularization`, `max_bins`, `max_iter`) sont recherchés automatiquement avec **Optuna**, un algorithme d'optimisation bayésienne qui teste intelligemment de nouvelles combinaisons en fonction des essais précédents (au lieu d'une recherche par grille, beaucoup plus lente). La validation se fait sur des **hivers entiers mis de côté** (janv.–févr. 2022 et déc. 2023–févr. 2024, avec une marge de 48 h). Le score à minimiser est `MAE + tail_weight × MAE sur les 2 % d'heures les plus fortes` de chaque hiver : on optimise donc explicitement la qualité sur les pointes.

### 3.6 Métriques d'évaluation

Le modèle est évalué sur l'ensemble de test avec trois métriques globales :

| Métrique | Formule (en mots) | Ce qu'elle mesure |
|---|---|---|
| **MAE** (erreur absolue moyenne) | Moyenne de \|valeur réelle − valeur prédite\| | L'erreur moyenne "typique", en kWh, facile à interpréter directement. |
| **RMSE** (racine de l'erreur quadratique moyenne) | Racine carrée de la moyenne de (réel − prédit)² | Comme le MAE, mais pénalise davantage les grosses erreurs (utile car une grosse erreur ponctuelle est plus grave qu'une petite erreur fréquente). |
| **R²** (coefficient de détermination) | 1 − (variance des erreurs du modèle / variance des données réelles) | La part de variation de la consommation que le modèle explique. 1.0 = prédiction parfaite, 0.0 = pas mieux qu'une simple moyenne constante. |

Les métriques globales cachent le comportement sur les pointes (elles ne représentent qu'environ 2 % des heures de test). `train.py` calcule donc aussi, **par tranche de consommation réelle** (≤ 400, 400–800, 800–1000, > 1000 kWh) :

- `MAE_<tranche>` : l'erreur moyenne dans la tranche ;
- `bias_<tranche>` : l'erreur **signée** moyenne (prédit − réel). Un biais négatif veut dire que le modèle **sous-estime** : c'est le cas dangereux pour planifier une pointe ;
- `MAPE_<tranche>` : l'erreur en pourcentage ;
- `MAE_tail_800` : l'erreur moyenne sur toutes les heures > 800 kWh.

Toutes ces valeurs sont enregistrées dans `models/metrics.json` (suivi DVC) et dans MLflow.

## 4. Résultats

Sur l'ensemble de test (hiver 2022-23, trois postes, 6 475 heures dont 148 > 800 kWh). Chaque case donne **MAE / biais**, en kWh :

| Modèle | MAE globale | R² | ≤ 400 | 400–800 | 800–1000 | > 1000 |
|---|---|---|---|---|---|---|
| Cible totale, sans poste (≈ ancienne approche, sans la fuite) | 31,0 | — | 16 / −4 | 45 / −34 | 263 / −263 | 500 / −500 |
| **Modèle de base : cible par client + monotone** (`train.py`) | **23,3** | **0,951** | 17 / −4 | 34 / −17 | **83 / −56** | **170 / −166** |
| Modèle optimisé (`tune.py`, Optuna 50 essais) | 24,3 | 0,948 | 17 / −5 | 37 / −22 | 93 / −67 | 158 / −152 |

**Interprétation :**
- Prédire la consommation **par client** divise l'erreur sur les pics par **~3** (de 500 à 170 kWh au-delà de 1000 kWh), sans dégrader les heures normales.
- **Le tuning n'apporte pas de gain net** : il améliore un peu la tranche > 1000 kWh (158 contre 170 kWh de MAE) mais dégrade toutes les autres. Les hivers utilisés pour valider le tuning (2022 et 2023-24) ne contiennent aucune heure > 800 kWh : le tuning optimise donc des « pointes » plus modestes, et ce choix ne se transpose pas aux pointes extrêmes. **Le modèle de base (`energy_model.pkl`) reste le modèle de référence.**
- Variables les plus importantes (importance par permutation, voir notebook 4.0) : `conso_client_lag_1h` (de loin), puis `temperature_consigne_moyenne` et `hdd_x_night`. Les nouvelles variables de froid (`hdd_x_night`, `temp_roll_min_24h`) sont bien exploitées.
- Il reste une sous-estimation au-delà de 1000 kWh (biais ≈ −166 kWh, soit ~15 %). C'est attendu : l'entraînement ne contient que **5 heures > 800 kWh**, toutes les autres étant dans l'hiver de test. Pistes : modèle hybride (régression linéaire sur `hdd` + gradient boosting sur le résidu), LightGBM avec `linear_tree=True`, ou pondération des heures très froides.

> **Note sur les anciens résultats** (R² ≈ 0,976–0,984) : ils étaient gonflés par la fuite de `consommation_par_client` (la réponse divisée par le nombre de clients, à la même heure) et mesurés sur un test ne contenant que le poste C. Le R² plus bas d'aujourd'hui est plus honnête, et les pointes sont bien mieux prédites.

Graphiques générés automatiquement, disponibles dans `reports/figures/` :
- `actual_vs_predicted.png` — consommation réelle vs prédite (modèle de base).
- `actual_vs_predicted_tuned.png` — consommation réelle vs prédite (modèle optimisé).
- `residual_analysis.png` — analyse des erreurs résiduelles (modèle optimisé).
- `bias_by_range.png` — biais moyen par tranche de consommation, modèle de base vs optimisé.

L'analyse détaillée (tableau par tranche, importance des variables, interprétation) est dans `notebooks/4.0-jqp-model-evaluation v2.ipynb`.

### 4.1 Validation croisée : ce qu'elle implique

Le tableau ci-dessus repose sur **un seul** découpage (l'hiver 2022-23). Pour savoir si ces chiffres tiennent sur d'autres périodes, `modeling/cv.py` met de côté à tour de rôle **chaque trimestre** de `train.csv` (10 plis, marge de 48 h de chaque côté) et réentraîne le modèle de base sur le reste. L'ensemble de test n'est jamais utilisé. Résultats dans `models/cv_metrics.json` :

| Métrique | Moyenne ± écart-type | Meilleur pli | Pire pli |
|---|---|---|---|
| MAE (kWh) | 12,6 ± 5,7 | 4,5 (avr.–juin 2022) | 26,1 (janv.–mars 2022) |
| RMSE (kWh) | 21,1 ± 10,1 | 6,2 (avr.–juin 2022) | 45,2 (janv.–mars 2022) |
| R² | 0,924 ± 0,046 | 0,978 (janv.–mars 2023) | 0,833 (juil.–sept. 2022) |

**Ce que cela implique :**
- **L'erreur dépend fortement de la saison.** La MAE varie d'un facteur ~6 entre le printemps et l'hiver. La MAE de 23,3 kWh du test est donc un chiffre de **saison froide**, pas une erreur « typique » sur l'année : hors hiver, le modèle se trompe plutôt de 5 à 15 kWh.
- **Le résultat du test n'est pas un coup de chance lié au découpage.** Le pli d'hiver 2022 donne une MAE de 26,1 kWh, du même ordre que les 23,3 kWh du test.
- **Un seul chiffre ne suffit pas à résumer le modèle.** Il faut annoncer la performance avec sa dispersion (± 5,7 kWh de MAE), et le R² est trompeur en été : 0,83 en juil.–sept. 2022 malgré une MAE de 6,4 kWh, parce que la consommation y varie peu et qu'une seule heure isolée à 1 212 kWh pèse lourd.
- **Point faible révélé : la tranche 400–800 kWh de l'hiver 2022.** Le modèle y sous-estime de 120 kWh en moyenne (444 heures), contre −17 kWh sur le test. Sur les autres plis, cette tranche reste entre 22 et 40 kWh de MAE. La cause reste à investiguer.
- **Les pointes isolées ne sont pas anticipées.** Les 5 heures > 800 kWh de `train.csv` sont sous-estimées de 70 à 90 %. Avec 5 heures seulement, ce chiffre n'a pas de valeur statistique, et l'ensemble de test (148 heures > 800 kWh) reste la seule référence pour les pointes.
- **Légère surestimation sur les plis les plus récents.** Le biais sur la tranche ≤ 400 kWh passe à +6 à +9 kWh d'octobre 2023 à juin 2024 : à surveiller comme une possible dérive.

**Limites de cette validation :** les plis sont *bloqués* et non chronologiques, donc le modèle s'entraîne aussi sur des données postérieures au trimestre évalué (comme pour le découpage train/test). Elle évalue le modèle de base ; `--use-best-params` évalue les paramètres d'Optuna, mais deux plis recoupent alors ceux utilisés pour le tuning.

> ⚠️ **Point d'attention :** `temperature_interieure_moyenne` et `temperature_consigne_moyenne` sont mesurées à la même heure que la cible. La consigne est pilotée par Hilo (donc connue à l'avance), mais la température intérieure ne serait pas disponible en prévision réelle : à vérifier avant un usage opérationnel.

Toutes les métriques, paramètres et modèles de chaque exécution sont aussi automatiquement enregistrés dans **MLflow** (voir section 6).

## 5. Organisation du projet

```
├── LICENSE            <- Licence open-source (MIT)
├── Makefile            <- Commandes pratiques (make data, make train, ...)
├── README.md           <- Ce fichier
├── Dockerfile           <- Image Docker pour l'entraînement
├── docker-compose.yml   <- Orchestration MLflow + entraînement
├── dvc.yaml              <- Pipeline DVC (download_data → features → train / tune)
├── dvc.lock              <- Empreintes (hash) des données/code de la dernière exécution
├── .dvc/                 <- Configuration DVC (remote Google Drive, cache local)
├── data
│   ├── external        <- Données de sources tierces
│   ├── interim          <- Données intermédiaires transformées
│   ├── processed        <- Jeux de données finaux (train.csv, test.csv)
│   └── raw               <- Données brutes, telles que téléchargées
│
├── models              <- Modèles entraînés (.pkl) et métriques sauvegardées
│
├── notebooks            <- Notebooks Jupyter d'exploration et d'évaluation
│
├── reports
│   └── figures          <- Graphiques générés (résultats, résidus, etc.)
│
├── requirements.txt     <- Dépendances Python du projet
│
└── hilo_quebec_energy_prediction   <- Code source du projet
    ├── config.py                    <- Chemins et configuration (dont MLflow)
    ├── dataset.py                   <- Téléchargement des données brutes (API Hydro-Québec)
    ├── features.py                  <- Nettoyage et ingénierie des variables
    ├── plots.py                     <- Fonctions de visualisation des résultats
    └── modeling
        ├── common.py                <- Cible par client, contraintes monotones, métriques par tranche
        ├── train.py                 <- Entraînement du modèle de base
        ├── cv.py                    <- Validation croisée temporelle bloquée (par trimestre)
        ├── tune.py                  <- Recherche d'hyperparamètres (Optuna)
        └── predict.py                <- Génération de prédictions avec un modèle entraîné
```

## 6. Installation et exécution

Deux façons d'exécuter le projet : **avec Docker** (recommandé, aucune installation Python nécessaire) ou **en local** avec un environnement virtuel Python.

### Option A — Avec Docker (recommandé)

Prérequis : [Docker Desktop](https://www.docker.com/products/docker-desktop/) installé et lancé.

```bash
# 1. Télécharger les données brutes depuis l'API Hydro-Québec
docker compose run --rm train python -m hilo_quebec_energy_prediction.dataset --limit -1

# 2. Nettoyer les données et créer les variables (train.csv / test.csv)
docker compose run --rm train python -m hilo_quebec_energy_prediction.features

# 3. Démarrer MLflow (suivi des expériences) et entraîner le modèle de base
docker compose up --build

# 4. (Optionnel) Optimiser les hyperparamètres avec Optuna (50 essais)
docker compose run --rm train python -m hilo_quebec_energy_prediction.modeling.tune --n-trials 50

# 5. (Optionnel) Générer des prédictions sur le test (utilisées par le notebook 4.0)
docker compose run --rm train python -m hilo_quebec_energy_prediction.modeling.predict --output-file test_predictions.csv
docker compose run --rm train python -m hilo_quebec_energy_prediction.modeling.predict --model-name energy_model_tuned.pkl --output-file test_predictions_tuned.csv
```

Une fois lancé, le tableau de bord MLflow est accessible sur **http://localhost:5000**, et permet de comparer les différentes exécutions (métriques, paramètres, modèles).

Pour tout arrêter : `docker compose down`.

### Option B — En local (environnement Python)

Prérequis : Python 3.12.

```bash
# 1. Créer et activer un environnement virtuel, puis installer les dépendances
python -m venv .venv
.venv\Scripts\activate        # Windows
pip install -r requirements.txt

# 2. Démarrer le serveur MLflow (dans un terminal séparé, via Docker)
docker compose up -d mlflow

# 3. Télécharger les données brutes
python -m hilo_quebec_energy_prediction.dataset --limit -1
# (équivalent : make data)

# 4. Nettoyer les données et créer les variables
python -m hilo_quebec_energy_prediction.features
# (équivalent : make features)

# 5. Entraîner le modèle de base
python -m hilo_quebec_energy_prediction.modeling.train
# (équivalent : make train)

# (Optionnel) Validation croisée temporelle : chaque trimestre de train.csv est
# tenu à l'écart à tour de rôle (tampon de 48 h), métriques par pli + moyenne ± écart-type
# dans models/cv_metrics.json. Ajouter --use-best-params pour évaluer les paramètres d'Optuna.
python -m hilo_quebec_energy_prediction.modeling.cv
# (équivalent : make cv)

# 6. (Optionnel) Optimiser les hyperparamètres
python -m hilo_quebec_energy_prediction.modeling.tune --n-trials 50
# (équivalent : make tune)

# 7. (Optionnel) Générer des prédictions sur le test (utilisées par le notebook 4.0)
python -m hilo_quebec_energy_prediction.modeling.predict --output-file test_predictions.csv
python -m hilo_quebec_energy_prediction.modeling.predict --model-name energy_model_tuned.pkl --output-file test_predictions_tuned.csv
```

> Toutes les commandes `make ...` du `Makefile` font exactement la même chose que les commandes `python -m ...` correspondantes — c'est juste un raccourci.

## 7. Suivi des expériences avec MLflow

Chaque exécution de `train.py` ou `tune.py` crée une **run MLflow** qui enregistre automatiquement :
- les hyperparamètres utilisés,
- les métriques (MAE, RMSE, R², et MAE / biais / MAPE par tranche de consommation),
- le modèle entraîné (réutilisable directement depuis l'interface MLflow),
- les métadonnées de l'exécution (date, durée, etc.).

Cela permet de comparer facilement plusieurs entraînements entre eux et de retrouver le meilleur modèle sans avoir à tout relancer. L'interface est accessible sur **http://localhost:5000** une fois `docker compose up -d mlflow` (ou `docker compose up`) lancé.

## 8. Gestion des données et des modèles avec DVC

Les fichiers de données (`data/raw/`, `data/processed/`) et les modèles entraînés (`models/*.pkl`) sont trop volumineux pour être stockés dans Git. Le projet utilise **[DVC](https://dvc.org)** (Data Version Control) pour les versionner à part, sur un remote **Google Drive**, tout en gardant Git léger.

DVC définit aussi le pipeline complet dans `dvc.yaml` (mêmes étapes que la section 6 : `download_data → features → train / tune`), avec ses dépendances (code + données d'entrée) et ses sorties. Cela permet de savoir automatiquement quelles étapes doivent être relancées quand une donnée ou un script change, sans avoir à s'en souvenir soi-même.

### Récupérer les données/modèles déjà versionnés

Après un `git clone`, les dossiers `data/` et les fichiers `models/*.pkl` sont vides — il faut les télécharger depuis le remote :

```bash
dvc pull
# (équivalent : make dvc-pull)
```

### Relancer le pipeline si quelque chose a changé

```bash
dvc repro
# (équivalent : make dvc-repro)
```

`dvc repro` compare les empreintes (hash) du code et des données à celles enregistrées dans `dvc.lock`, et ne relance que les étapes réellement affectées (par exemple, modifier `features.py` relance `features`, `train` et `tune`, mais pas `download_data`).

### Envoyer de nouvelles données/modèles sur le remote

Après avoir généré de nouvelles données ou un nouveau modèle (via `dvc repro`, ou manuellement) :

```bash
dvc add data/raw/hydro_quebec_consumption_raw.csv   # si un fichier est modifié hors pipeline
dvc push
# (équivalent : make dvc-push)
git add dvc.lock
git commit -m "Mise à jour des données/modèle"
```

> **Première utilisation :** `dvc push`/`dvc pull` ouvre une page Google pour autoriser l'accès au dossier Drive configuré (`gdrive://1ShBxazjolg3RhmMKeiKIw0CJMAdKzye7`). Cette autorisation ne se fait qu'une seule fois par machine.

### Comparer les métriques entre expériences

```bash
dvc metrics show      # métriques de la version actuelle (models/metrics.json, models/best_params.json)
dvc metrics diff       # différence de métriques entre deux commits git
```

C'est complémentaire à MLflow (section 7) : MLflow garde l'historique de **toutes** les exécutions passées dans son interface web, alors que DVC synchronise les données/modèles avec Git de sorte que n'importe qui puisse reproduire exactement l'état d'un commit donné.

## 9. Prochaines étapes

### Monitoring du modèle avec Evidently (une fois un cycle de ré-entraînement périodique en place)

Actuellement, ce projet entraîne le modèle de façon ponctuelle (à la demande). Le jeu de données provient toutefois d'une API qui reçoit continuellement de nouvelles heures de consommation — dans un contexte où le modèle serait **ré-entraîné périodiquement** (par exemple chaque semaine ou chaque mois, avec les données les plus récentes), il deviendrait utile d'ajouter **[Evidently](https://www.evidentlyai.com/)**, une librairie Python dédiée au monitoring de modèles de machine learning, pour :

- **Détecter la dérive des données (data drift)** : comparer statistiquement la distribution des variables d'entrée (météo, consommation, etc.) entre les données d'entraînement d'origine et les nouvelles données reçues, pour repérer un changement de comportement (ex. un hiver anormalement doux, une nouvelle vague de clients Hilo) avant qu'il ne dégrade silencieusement les prédictions.
- **Suivre la dérive de la cible (target drift)** : vérifier si la distribution de `energie_totale_consommee` elle-même évolue dans le temps par rapport à ce que le modèle a appris.
- **Générer des rapports de performance automatisés** : produire des rapports HTML lisibles (erreurs, résidus, comparaison des métriques dans le temps) à chaque nouveau cycle d'entraînement, en complément des graphiques déjà produits par `plots.py`.
- **Déclencher une alerte de ré-entraînement** : si la dérive dépasse un seuil, cela peut signaler qu'il est temps de ré-entraîner le modèle plus tôt que prévu, plutôt que d'attendre le prochain cycle planifié.

**Pourquoi pas maintenant :** Evidently prend toute sa valeur quand il y a un historique de plusieurs cycles d'entraînement à comparer dans la durée ; avec un seul entraînement ponctuel, il n'y a pas encore de dérive à mesurer. C'est aussi une dépendance assez lourde (beaucoup de sous-dépendances) à n'ajouter que lorsque le besoin est réel. Ces rapports s'intégreraient naturellement comme artefacts dans MLflow (section 7), aux côtés des métriques et modèles déjà suivis.

### Intégration continue avec GitHub Actions

Le projet n'a pas encore de workflow CI (`.github/workflows/`). En ajouter un apporterait :

- **Lint et format automatiques** (`ruff check`, `ruff format --check`, déjà configurés dans `pyproject.toml` et le `Makefile`) sur chaque *pull request*, pour attraper les erreurs de style avant la revue.
- **Validation du build Docker** à chaque push : reconstruire l'image (`docker build .`) automatiquement aurait détecté immédiatement les deux bugs corrigés manuellement dans ce projet — le fichier `requirements.txt` encodé en UTF-16 (illisible par pip) et le mismatch entre la version Python du `Dockerfile` et celle de `pyproject.toml`. C'est le gain le plus concret à court terme.
- **Vérification du pipeline DVC** : `dvc dag`/`dvc status` pour s'assurer que `dvc.yaml` reste valide et cohérent avec le code, sans nécessairement exécuter les étapes lourdes (téléchargement, entraînement).

**Pourquoi pas maintenant :** le projet n'a pas encore de suite de tests unitaires, donc un CI ne pourrait pas valider la logique métier (feature engineering, entraînement) au-delà du style et du build — l'essentiel de la valeur viendrait du lint et de la validation Docker, pas d'une couverture de tests. De plus, automatiser `dvc push`/`dvc pull` en CI demanderait d'exposer le secret OAuth Google Drive comme secret GitHub, une étape de configuration supplémentaire à ajouter plus tard si le besoin s'en fait sentir.

## 10. Licence et auteurs

Projet sous licence **MIT** (voir `LICENSE`) — Eddy Kamboh & Rami Alrishan.

Structure de projet générée avec le gabarit [Cookiecutter Data Science](https://cookiecutter-data-science.drivendata.org/).
