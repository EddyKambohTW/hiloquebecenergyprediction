# Projet d'intégration responsable — Prédiction de la consommation Hilo (Hydro-Québec)

Travail pratique « Projet d'Intégration Responsable d'un Modèle ML » appliqué à ce dépôt.
Auteurs du projet : Eddy Kamboh & Rami Alrishan. Référence : [MLIP, ch. 23 — Responsible Engineering](https://mlip-cmu.github.io/book/23-responsible-engineering.html).

L'énoncé prend l'exemple d'une banque (approbation de prêts). Ici, le système prédit, heure par heure, la **consommation électrique totale d'un groupe de clients Hilo par poste** (A, B, C). Chaque étape est donc transposée :

| Énoncé (cas bancaire) | Transposition Hilo |
|---|---|
| Décision individuelle (prêt accordé / refusé) | Prévision agrégée par poste, qui sert à planifier les événements de pointe |
| Équité selon le sexe ou l'origine | Parité d'erreur entre postes et entre conditions (grand froid, événement, nuit) |
| Données personnelles de clients | Données ouvertes agrégées ; risque résiduel sur les petits groupes |
| Refus de prêt à contester | Événement de pointe (baisse de chauffage) à refuser ou contester |

**Statut des éléments de ce document :**

- ✅ **En place** : présent dans le dépôt (code, pipeline, métriques).
- 📏 **Mesuré** : calculé le 2026-10-01 sur le modèle de référence `models/energy_model.pkl` et l'ensemble de test (hiver 2022-23, 6 475 heures). Ces calculs sont reproductibles avec `notebooks/5.0-ia-responsable.ipynb` (voir annexe).
- 🔲 **À faire** : proposé, pas encore implémenté.

---

## 1. Définition des exigences

### 1.1 Parties prenantes

| Partie prenante | Rôle | Préoccupations |
|---|---|---|
| Hydro-Québec / Hilo (opérateur) | Utilise la prévision pour planifier les événements de pointe | Prévision fiable sur les pointes ; pas de sous-estimation ; traçabilité |
| Clients Hilo | Leur chauffage est réduit pendant les événements | Confort, santé par grand froid, confidentialité des habitudes, pouvoir refuser |
| Clients non-Hilo et réseau | Subissent une panne si la pointe est mal gérée | Stabilité du réseau |
| Régulateurs (Régie de l'énergie, Commission d'accès à l'information) | Encadrent tarifs et renseignements personnels | Conformité à la Loi 25, transparence des décisions automatisées |
| Équipe de développement | Conçoit et maintient le modèle | Reproductibilité, documentation, responsabilités claires |
| Enseignant / évaluateur | Audite le projet | Preuves vérifiables pour chaque exigence |

### 1.2 Exigences

| # | Domaine | Exigence | Critère vérifiable | Statut |
|---|---|---|---|---|
| E1 | Sécurité (safety) | Ne pas sous-estimer les pointes | Biais > 1000 kWh ≥ −10 % | ❌ −166 kWh (≈ −15 %) |
| E2 | Performance | Erreur faible sur les heures normales | MAE globale ≤ 25 kWh | ✅ 23,3 kWh |
| E3 | Équité | Erreur comparable entre postes | Écart de MAE par client ≤ 0,15 kWh | ✅ 0,13 (📏 section 3.3) |
| E4 | Confidentialité | Aucune donnée individuelle | Données agrégées seulement ; groupe ≥ 10 clients | ⚠️ poste B descend à 9 clients |
| E5 | Explicabilité | Chaque prévision est justifiable | Importance globale + explication locale | ✅ notebook 5.0 (permutation + SHAP) |
| E6 | Reproductibilité | Résultats régénérables à l'identique | `dvc repro` redonne les mêmes empreintes | ✅ données et modèle ; ⚠️ dépendances non figées |
| E7 | Transparence | L'usage du ML est annoncé | Mention dans l'interface + Model Card | 🔲 maquette section 5 |
| E8 | Responsabilité | Un humain valide les décisions à risque | Validation manuelle hors domaine | 🔲 section 4.4 |

### 1.3 Risques (STRIDE résumé, détail en section 4.1)

| Risque | Conséquence | Mesure préventive |
|---|---|---|
| Sous-estimation des pointes extrêmes | Événement de pointe mal dimensionné, réseau sous tension | Cible par client + contraintes monotones (✅) ; marge de sécurité et validation humaine (🔲) |
| Capteur en panne ou donnée falsifiée | Prévision fausse (📏 MAE 23 → 210 kWh si le lag 1 h vaut 0) | Validation des entrées avant prédiction (🔲) |
| Dérive (nouveaux clients, hiver atypique) | Dégradation silencieuse | Suivi Evidently prévu au README (🔲) |
| Ré-identification dans un petit groupe | Atteinte à la vie privée | Seuil minimal d'agrégation (🔲) |
| Modèle `.pkl` remplacé | Exécution de code arbitraire au chargement | Empreintes md5 DVC (✅) ; signature ou format `skops` (🔲) |

---

## 2. Versionnement et provenance des données

### 2.1 Outils (✅ en place)

| Objet | Outil | Où |
|---|---|---|
| Code | Git (GitHub, branche `main`) | 3 commits ; dernier `7cf9ac7` (2026-09-23) |
| Données et modèles | DVC 3.67.1, remote Google Drive | `dvc.yaml`, `dvc.lock`, `.dvc/config` |
| Expériences | MLflow 3.16.1 (serveur Docker, SQLite) | `docker-compose.yml`, `modeling/train.py` |
| Environnement | Docker (`python:3.12-slim`, utilisateur non-root) | `Dockerfile` |

### 2.2 Jeu de données

L'énoncé demande un jeu fictif ; le projet utilise un **jeu réel et public**, ce qui rend la provenance vérifiable.

- **Source** : portail [donnees.hydroquebec.com](https://donnees.hydroquebec.com), jeu « consommation-clients-evenements-pointe », téléchargé par `dataset.py` (point d'accès `/exports/json`).
- **Contenu** : 64 605 lignes × 30 colonnes ; 3 postes × 21 535 heures ; du 2022-01-01 au 2024-06-30.
- **Valeurs manquantes** : seulement `type_evenement` (63 888 lignes = aucun événement). 717 heures d'événement (705 CPR, 12 LCPR).

### 2.3 Journal de provenance

| Étape | Script | Transformation | Sortie (md5 dans `dvc.lock`) |
|---|---|---|---|
| `download_data` | `dataset.py` | Export complet de l'API, sans modification | `data/raw/hydro_quebec_consumption_raw.csv` (`938a2b23…`) |
| `features` | `features.py` | Retrait de 20 lignes aberrantes (> 20 kWh/client/h) ; tri par poste et heure ; lags 1 h et 24 h ; moyennes et écart-type mobiles ; `hdd` ; interactions froid × nuit ; retrait des colonnes à fuite (`consommation_par_client`, `column_1`) | `train.csv` (57 751 lignes, `3b4af951…`), `test.csv` (6 475 lignes, `903bace2…`) |
| `train` | `modeling/train.py` | Gradient boosting sur la consommation par client | `energy_model.pkl` (`d6e6da90…`), `metrics.json` |
| `tune` | `modeling/tune.py` | Optuna, 50 essais, validation sur hivers mis de côté | `energy_model_tuned.pkl`, `best_params.json` |

Découpage : test = 2022-12-01 → 2023-03-01 pour les trois postes ; entraînement = le reste, moins 48 h de marge de chaque côté.

### 2.4 Pipeline et reproductibilité

- ✅ `dvc repro` ne relance que les étapes dont le code ou les données ont changé.
- ✅ Graines fixées : `random_state=42` (`train.py`), `seed=42` (Optuna, `tune.py`).
- ✅ Image Docker figée sur Python 3.12, MLflow et DVC épinglés.

**Lacunes à corriger (🔲) :**

1. `requirements.txt` ne fige pas `pandas`, `numpy`, `scikit-learn`, `optuna` (environnement actuel : scikit-learn 1.9.1). Un `pip install` futur peut donner un autre modèle.
2. La date de téléchargement n'est enregistrée nulle part, alors que l'API évolue. Seul le md5 DVC identifie l'instantané.
3. `tune.py` n'écrit pas dans MLflow, contrairement à ce qu'indique le README (section 7) : seul `train.py` crée une run.
4. Historique Git court (3 commits, dont un « multiple change commit ») : les itérations du modèle ne sont pas traçables une à une.

---

## 3. Développement du modèle

### 3.1 Choix du modèle (✅)

`HistGradientBoostingRegressor` (scikit-learn), `max_iter=500`, `learning_rate=0.08`, `max_depth=6`. Trois choix le rendent plus sûr et plus interprétable :

- **Cible par client** : le modèle prédit `énergie / clients`, puis on multiplie par `clients_connectes`. Un arbre ne peut pas extrapoler ; cette cible évite de plafonner sur les gros postes.
- **Contraintes monotones** : la prédiction ne peut que baisser quand `temperature_exterieure_moyenne` monte, et que monter avec `hdd`.
- **Poste catégoriel** (`poste_code`).

Le modèle de base reste la référence : le modèle optimisé par Optuna n'apporte pas de gain net (MAE 24,3 contre 23,3).

### 3.2 Performance (✅ `models/metrics.json`)

| Tranche de consommation réelle | n | MAE (kWh) | Biais (kWh) | MAPE |
|---|---|---|---|---|
| ≤ 400 | 4 680 | 16,6 | −4,0 | 7,2 % |
| 400–800 | 1 647 | 34,5 | −16,8 | 6,3 % |
| 800–1000 | 101 | 83,3 | −55,7 | 9,3 % |
| > 1000 | 47 | 170,2 | −165,7 | 15,0 % |
| **Global** | 6 475 | **23,3** | −9,2 | 7,0 % |

R² = 0,951 ; RMSE = 41,6 kWh. Le biais est négatif partout : le modèle **sous-estime**, et de plus en plus quand la consommation monte. L'entraînement ne contient que 5 heures > 800 kWh, contre 148 dans le test.

### 3.3 Équité (📏)

Le jeu ne contient **aucun attribut protégé** (ni sexe, ni âge, ni origine) : les données sont agrégées par poste. La parité démographique de l'énoncé ne s'applique pas à une régression ; on mesure à la place la **parité d'erreur** entre groupes.

**Par poste** (le poste est aussi un indicateur géographique, donc un proxy possible de milieu socio-économique) :

| Poste | Clients (médiane) | MAE (kWh) | MAE par client | Biais par client | MAPE | Heures sous-estimées |
|---|---|---|---|---|---|---|
| A | 49 | 18,3 | 0,38 | −0,06 | 7,9 % | 56 % |
| B | 38 | 17,5 | 0,47 | −0,27 | 7,1 % | 67 % |
| C | 100 | 34,1 | 0,34 | −0,15 | 6,2 % | 66 % |

**Par condition :**

| Groupe | n | MAE (kWh) | Biais (kWh) | MAPE |
|---|---|---|---|---|
| Hors événement | 6 208 | 22,0 | −9,9 | 6,4 % |
| **Pendant un événement Hilo** | 267 | **52,7** | +7,1 | **21,2 %** |
| Température ≤ −20 °C | 231 | 70,9 | −33,8 | 14,6 % |
| −20 à −10 °C | 1 022 | 39,8 | −11,7 | 10,6 % |
| −10 à 0 °C | 3 713 | 19,1 | −8,4 | 5,9 % |
| > 0 °C | 1 509 | 15,2 | −5,8 | 6,3 % |
| Semaine / fin de semaine | 4 603 / 1 872 | 23,1 / 23,8 | −9,4 / −8,7 | 7,1 % / 6,9 % |

**Constats :**

- L'écart entre postes est modéré en MAE par client (0,34 à 0,47), mais le **poste B, le plus petit, est le plus sous-estimé** (biais par client 4 fois celui de A).
- Le modèle est **3 fois moins précis pendant les événements Hilo** (MAPE 21 % contre 6 %), soit exactement là où la prévision sert.
- L'erreur est 4,7 fois plus forte sous −20 °C qu'au-dessus de 0 °C. Ce sont les heures où une mauvaise décision touche le plus les clients vulnérables au froid.
- Aucun écart entre semaine et fin de semaine.

**Limite :** sans donnée socio-démographique par poste, on ne peut pas conclure sur l'équité envers des groupes de personnes. Ces tableaux sont produits avec `fairlearn.metrics.MetricFrame` (notebook 5.0, section 1). 🔲 Croiser les postes avec des données de recensement.

### 3.4 Explicabilité

**Globale (📏 importance par permutation, hausse de MAE en kWh quand la variable est mélangée) :**

| Variable | Hausse de MAE |
|---|---|
| `clients_connectes` | 136,2 |
| `conso_client_lag_1h` | 53,0 |
| `hdd_x_night` | 7,2 |
| `temperature_consigne_moyenne` | 5,7 |
| `heure_sin` | 3,9 |
| `conso_client_roll_mean_24h` | 3,8 |
| `poste_code` | 3,2 |
| `temperature_interieure_moyenne` | 2,0 |

`clients_connectes` domine pour une raison mécanique : la prédiction par client est multipliée par ce nombre. Parmi les vraies variables explicatives, la consommation de l'heure précédente pèse le plus, puis le froid nocturne.

**Globale (📏 SHAP, contribution absolue moyenne à la prédiction par client, échantillon de 500 heures) :**

| Variable | Contribution moyenne (kWh/client) |
|---|---|
| `conso_client_lag_1h` | 1,30 |
| `conso_client_roll_mean_24h` | 0,56 |
| `conso_client_lag_24h` | 0,24 |
| `hdd_x_night` | 0,20 |
| `temperature_interieure_moyenne` | 0,15 |
| `temperature_exterieure_moyenne` | 0,13 |

Les deux méthodes concordent : l'historique de consommation domine, le froid vient ensuite. `clients_connectes` n'apparaît pas en SHAP, car SHAP explique la sortie par client, avant la multiplication.

**Locale (📏 SHAP, pointe maximale du test : poste C, 2023-02-04 à 15 h, −22,4 °C) :**

- Réel : 1 414,9 kWh. Prédit : 12,32 kWh/client × 100 clients = 1 231,5 kWh (−13 %).
- Le modèle part d'une valeur de base de 2,73 kWh/client ; chaque variable ajoute sa contribution :

| Variable (valeur) | Contribution (kWh/client) |
|---|---|
| `conso_client_lag_1h` (11,8) | +3,12 |
| `conso_client_roll_mean_24h` (10,0) | +1,41 |
| `temp_roll_mean_24h` (−27,4 °C) | +0,74 |
| `conso_client_lag_24h` (13,1) | +0,74 |
| `temperature_consigne_moyenne` (18,9 °C) | +0,67 |
| `temperature_exterieure_moyenne` (−22,4 °C) | +0,57 |
| `temperature_interieure_moyenne` (18,8 °C) | +0,51 |
| Autres variables (35) | +1,83 |

L'historique de consommation explique un peu plus de la moitié de la hausse, le froid environ un quart. Pour une heure typique (poste A, 2023-01-30 à 3 h, erreur de −1,4 %), les mêmes variables arrivent en tête avec des contributions 2 à 3 fois plus faibles.

**Note de méthode :** `shap.TreeExplainer` gère mal la variable catégorielle `poste_code` de ce modèle (la somme des contributions s'écarte de la prédiction de 0,98 kWh/client en moyenne). Le notebook utilise donc l'explainer par permutation, qui est additif. Sa limite : il traite les variables comme indépendantes, alors que les lags de consommation sont très corrélés.

**Livrable ✅ :** `notebooks/5.0-ia-responsable.ipynb` (Fairlearn, permutation, SHAP, robustesse) ; figures dans `reports/figures/5.0-ia-responsable/`.

---

## 4. Sécurité et confidentialité

### 4.1 Analyse des menaces (STRIDE)

| Catégorie | Menace dans ce projet | Protection actuelle | À ajouter |
|---|---|---|---|
| **S**poofing | Fausse source de données ; faux remote DVC | HTTPS ; OAuth Google pour DVC | Vérifier le schéma et la plage de dates après téléchargement |
| **T**ampering | Empoisonnement du CSV brut ; remplacement du `.pkl` (un pickle exécute du code au chargement) | Empreintes md5 dans `dvc.lock` | Signer les modèles ; contrôles de plausibilité sur les entrées |
| **R**epudiation | Impossible de savoir qui a entraîné ou modifié quoi | Runs MLflow ; historique Git | Commits signés ; authentification MLflow |
| **I**nformation disclosure | Fuite du secret OAuth ; MLflow exposé sur le port 5000 sans authentification | `.dvc/config.local` ignoré par Git | Limiter MLflow à `127.0.0.1` ; retirer l'identifiant du dossier Drive du README |
| **D**enial of service | API indisponible (délai de 300 s, aucune reprise) ; capteur muet | Message d'erreur explicite | Reprises ; repli sur la dernière valeur valide |
| **E**levation of privilege | Conteneur compromis | Utilisateur non-root dans le `Dockerfile` | Volumes en lecture seule pour `data/raw` |

### 4.2 Tests de robustesse (📏)

Perturbations appliquées aux 6 475 heures de test ; la MAE de départ est 23,3 kWh.

| Perturbation | MAE (kWh) | Écart moyen de prédiction | Écart max (kWh) |
|---|---|---|---|
| Température ext. ± 1 °C (toutes variables dérivées recalculées) | 23,0 à 23,7 | 0,9 % | 92 |
| Température ext. −5 °C | 25,2 | 3,6 % | 228 |
| Bruit de 5 % sur la consommation de l'heure précédente | 25,3 | 2,7 % | 102 |
| Bruit de 10 % | 29,9 | 5,3 % | 194 |
| Bruit de 20 % | 41,5 | 10,3 % | 325 |
| Consigne −1 °C | 30,7 | 3,9 % | 213 |
| `clients_connectes` +10 % | 31,2 | 9,9 % | 125 |
| Indicateur d'événement inversé | 41,3 | 9,4 % | 237 |
| **Consommation précédente falsifiée de −30 %** | **80,9** | 22,1 % | 303 |
| **Consommation précédente manquante (= 0)** | **209,5** | 61,4 % | 855 |

**Constats :**

- Le modèle est **stable face aux erreurs de météo** (1 °C d'erreur change la prédiction de moins de 1 %).
- Il est **fragile sur la consommation de l'heure précédente**. Or `features.py` remplace toute valeur manquante par 0 (`fillna(0)`) : une panne de capteur produit donc silencieusement une prévision fausse de 61 %.
- Une erreur de 10 % sur le nombre de clients se reporte presque intégralement sur la prévision.
- Refroidir de 5 °C augmente la prédiction dans 85 % des heures seulement : la contrainte monotone ne couvre que deux variables, pas les lags de température.

### 4.3 Confidentialité

- ✅ Aucune donnée nominative : ni nom, ni adresse, ni compteur individuel. Données publiques agrégées par poste.
- ⚠️ **Petits groupes** : le poste B compte parfois 9 clients (6 723 lignes brutes sous 20 clients, tous postes confondus). Une moyenne de consigne ou de température intérieure sur 9 foyers peut révéler des habitudes (absence, heures de coucher).
- ⚠️ Les postes sont anonymisés (A, B, C), mais la météo horaire locale pourrait permettre de retrouver la région.

**Politique de confidentialité proposée (🔲) :**

1. Utiliser uniquement des données agrégées ; ne jamais joindre de données individuelles.
2. Ne pas publier de prédiction ni d'analyse pour un groupe de moins de 10 clients.
3. Ne pas tenter de localiser les postes.
4. Conserver les données brutes uniquement sur le remote DVC à accès restreint.
5. Cadre légal : Loi 25 du Québec (plutôt que le RGPD cité dans l'énoncé).

### 4.4 Garde-fous et supervision humaine (🔲)

La prévision passe en **validation manuelle** par un opérateur si l'une de ces conditions est vraie :

- température sous −20 °C (MAPE 14,6 %) ;
- prévision supérieure à 800 kWh (hors du domaine d'entraînement) ;
- entrée manquante ou incohérente (consommation précédente nulle, nombre de clients qui varie de plus de 10 % en une heure) ;
- événement Hilo en cours (MAPE 21 %).

Dans ces cas, ajouter une marge de sécurité égale au biais mesuré de la tranche (par exemple +15 % au-delà de 1000 kWh).

---

## 5. Transparence et responsabilité

### 5.1 Maquette d'interface (🔲)

**Vue opérateur (planification des pointes) :**

```
┌──────────────────────────────────────────────────────────────────┐
│ Prévision de consommation Hilo        ⓘ Générée par un modèle ML │
├──────────────────────────────────────────────────────────────────┤
│ Poste C — samedi 4 février, 15 h           100 clients connectés │
│                                                                  │
│ Prévision : 1 232 kWh       Fourchette probable : 1 230 – 1 420  │
│ ⚠ Hors domaine connu : le modèle sous-estime d'environ 15 %      │
│   au-delà de 1 000 kWh. Validation humaine requise.              │
│                                                                  │
│ Pourquoi cette valeur ?                                          │
│   ▲ Consommation de la dernière heure très élevée (11,8 kWh/cl.) │
│   ▲ Grand froid : −22 °C, minimum de −30 °C depuis 24 h          │
│   ▲ Consommation élevée depuis 24 h                              │
│                                                                  │
│ [ Valider ]   [ Corriger la prévision ]   [ Signaler une erreur ]│
│ Modèle energy_model.pkl d6e6da90 · données 938a2b23 · Model Card │
└──────────────────────────────────────────────────────────────────┘
```

**Vue client (avis d'événement) :**

```
┌──────────────────────────────────────────────────────────────────┐
│ Défi Hilo demain de 17 h à 21 h                                  │
│ Votre chauffage sera réduit de quelques degrés.                  │
│                                                                  │
│ ⓘ Ce défi est planifié à l'aide d'une prévision automatisée de   │
│   la consommation de votre secteur, fondée sur la météo et       │
│   l'historique du groupe. Aucune donnée individuelle utilisée.   │
│                                                                  │
│ [ Participer ]      [ Refuser ce défi ]      [ Poser une question ]│
└──────────────────────────────────────────────────────────────────┘
```

### 5.2 Mécanisme de recours (🔲)

| Qui | Recours | Délai visé |
|---|---|---|
| Client | Refuser un défi avant ou pendant, sans pénalité autre que la récompense | Immédiat |
| Client | Formulaire de contestation (inconfort, santé, événement jugé injustifié), traité par un humain | 5 jours ouvrables |
| Opérateur | Corriger une prévision ; la correction est journalisée avec le motif | Immédiat |
| Tous | Signaler une erreur du modèle ; le cas rejoint un jeu de tests de non-régression | Prochain ré-entraînement |

### 5.3 Responsabilités

| Élément | Responsable |
|---|---|
| Qualité et exactitude des données sources | Hydro-Québec (fournisseur des données) |
| Pipeline, modèle, documentation, limites déclarées | Équipe de développement |
| Décision de déclencher un événement de pointe | Opérateur humain — le modèle conseille, il ne décide pas |
| Conformité (Loi 25) et traitement des plaintes | Organisation exploitante |
| Suivi de dérive et ré-entraînement | Équipe de développement |

### 5.4 Cas d'assurance

**Affirmation principale : le système peut être utilisé comme aide à la planification, sous supervision humaine.**

| Sous-affirmation | Argument | Preuve |
|---|---|---|
| Précis en conditions normales | MAE de 16,6 kWh (7 %) sous 400 kWh | `models/metrics.json` |
| Limites connues et documentées | Sous-estimation de 15 % au-delà de 1000 kWh, mesurée par tranche | Section 3.2, notebook 4.0 |
| Pas de fuite de la cible | `consommation_par_client` retirée ; marge de 48 h entre entraînement et test | `features.py`, commit `1ac38e1` |
| Reproductible | Empreintes du code, des données et du modèle | `dvc.lock` |
| Pas d'écart majeur entre postes | MAE par client de 0,34 à 0,47 | Section 3.3 |
| Résistant aux erreurs de météo | 1 °C d'écart → moins de 1 % | Section 4.2 |

**Affirmations non soutenues à ce jour :** fiabilité pendant les événements (MAPE 21 %), robustesse à une panne de capteur, garde-fous opérationnels (non implémentés). Le système n'est donc **pas prêt pour un usage autonome**.

---

## 6. Audit et documentation finale

### 6.1 Rapport d'audit

| Dimension | Métrique | Résultat | Verdict |
|---|---|---|---|
| Performance | MAE / R² | 23,3 kWh / 0,951 | ✅ |
| Sécurité (pointes) | Biais > 1000 kWh | −166 kWh (−15 %) | ❌ |
| Équité entre postes | Écart de MAE par client | 0,13 kWh | ✅ |
| Équité entre conditions | MAPE événement / hors événement | 21 % / 6 % | ❌ |
| Explicabilité | Importance globale et cas local | Permutation et SHAP (notebook 5.0) | ✅ |
| Robustesse météo | Écart pour ±1 °C | < 1 % | ✅ |
| Robustesse capteurs | MAE si lag 1 h manquant | 209,5 kWh | ❌ |
| Confidentialité | Taille minimale de groupe | 9 clients | ⚠️ |
| Reproductibilité | Empreintes DVC, graines | Présentes ; dépendances non figées | ⚠️ |
| Transparence, recours | Interface, formulaire | Maquettes seulement | 🔲 |

**Actions prioritaires :**

1. Valider les entrées et remplacer `fillna(0)` par un repli sur la dernière valeur valide.
2. Réduire la sous-estimation des pointes (modèle hybride linéaire sur `hdd` + boosting sur le résidu, déjà évoqué au README).
3. Améliorer la prévision pendant les événements (variables décrivant le type et la durée de l'événement).
4. Figer les versions dans `requirements.txt` et journaliser `tune.py` dans MLflow.
5. Croiser les postes avec des données socio-démographiques pour compléter l'analyse d'équité.

### 6.2 Model Card

| Rubrique | Contenu |
|---|---|
| Modèle | `HistGradientBoostingRegressor` (scikit-learn 1.9.1), `models/energy_model.pkl`, md5 `d6e6da90…` |
| Auteurs, licence | Eddy Kamboh & Rami Alrishan ; MIT |
| Usage prévu | Prévoir la consommation totale (kWh) d'un groupe de clients Hilo pour l'heure suivante, en aide à la planification |
| Usages exclus | Prévision par foyer ; facturation ; déclenchement automatique d'événements ; postes non vus à l'entraînement |
| Entrées | 42 variables : météo, heure et calendrier, événements, consigne, historique de consommation (lags 1 h et 24 h) |
| Sortie | Consommation par client × `clients_connectes` |
| Entraînement | 57 751 heures (2022-01 → 2024-06, hors hiver 2022-23 et marges de 48 h) |
| Évaluation | 6 475 heures, hiver 2022-23, trois postes |
| Résultats | MAE 23,3 kWh ; RMSE 41,6 ; R² 0,951 ; détail par tranche en 3.2 et par groupe en 3.3 |
| Limites | Sous-estime les pointes (−15 % au-delà de 1000 kWh) ; MAPE de 21 % pendant les événements ; dépend fortement de la consommation de l'heure précédente ; `temperature_interieure_moyenne` n'est pas connue à l'avance en prévision réelle |
| Considérations éthiques | Une sous-estimation peut conduire à des événements mal dimensionnés par grand froid ; petits groupes (9 clients) |
| Recommandations | Supervision humaine sous −20 °C et au-delà de 800 kWh ; ré-entraîner après chaque hiver |

### 6.3 Datasheet (d'après Gebru et al.)

| Question | Réponse |
|---|---|
| Motivation | Jeu publié par Hydro-Québec en données ouvertes sur les clients Hilo et les événements de pointe |
| Composition | 64 605 observations horaires ; 3 postes (A, B, C) ; 30 colonnes : consommation totale, clients connectés, thermostats, consigne et température intérieure moyennes, météo, indicateurs d'événement, variables de calendrier |
| Période | 2022-01-01 → 2024-06-30 |
| Collecte | Thermostats et appareils connectés Hilo, agrégés par poste et par heure par le fournisseur |
| Données personnelles | Aucune donnée nominative ; agrégats sur 9 à 104 clients |
| Prétraitement | 20 lignes aberrantes retirées ; premières 24 h de chaque poste retirées (lags indisponibles) ; valeurs manquantes mises à 0 |
| Biais connus | Clients volontaires du programme Hilo, non représentatifs de la population ; nombre de clients en forte hausse en 2022 ; presque toutes les pointes > 800 kWh sont dans un seul hiver |
| Distribution | Brut sur le portail Hydro-Québec ; instantané versionné par DVC (md5 `938a2b23…`) |
| Licence | Celle du portail de données ouvertes d'Hydro-Québec (🔲 à citer précisément) |
| Maintenance | Mis à jour par le fournisseur ; date de téléchargement non enregistrée (🔲) |

### 6.4 Plan de présentation (10 minutes, 7 diapositives)

| # | Thème | Message clé |
|---|---|---|
| 1 | Introduction | Hilo, le problème, les parties prenantes, l'exigence critique : ne pas sous-estimer les pointes |
| 2 | Versionnement | Git + DVC + MLflow ; pipeline en 4 étapes ; lacunes de reproductibilité |
| 3 | Explicabilité | La dernière heure et le froid nocturne expliquent la prévision ; cas du 4 février 2023 |
| 4 | Équité | Pas d'attribut protégé ; parité d'erreur entre postes ; faiblesse pendant les événements |
| 5 | Sécurité | STRIDE ; stable face à la météo, fragile face à une panne de capteur |
| 6 | Confidentialité | Données agrégées ; seuil de 10 clients ; Loi 25 |
| 7 | Transparence et responsabilité | Maquettes, recours, cas d'assurance, verdict : aide à la décision sous supervision |

---

## Annexe — Reproduire les mesures 📏

Tous les tableaux des sections 3.3, 3.4 et 4.2 sortent de `notebooks/5.0-ia-responsable.ipynb` :

```bash
pip install -r requirements.txt      # inclut shap et fairlearn
make features && make train          # ou : dvc pull
```

Ouvrir ensuite le notebook dans VS Code avec le noyau `.venv` et exécuter toutes les cellules.

| Section du notebook | Contenu | Section de ce document |
|---|---|---|
| 1. Équité | `MetricFrame` Fairlearn par poste, événement, température, type de jour | 3.3 |
| 2. Explicabilité globale | Importance par permutation ; SHAP (barres, nuage de points) | 3.4 |
| 3. Explicabilité locale | SHAP en cascade pour la pointe maximale et une heure typique | 3.4, 5.1 |
| 4. Robustesse | 12 scénarios de perturbation des entrées | 4.2 |

Graine aléatoire : 42 partout. Tranches de température : `[-50, -20, -10, 0, 50]` °C ; `poste_code` 0, 1, 2 = postes A, B, C. L'exécution complète prend environ 4 minutes.
