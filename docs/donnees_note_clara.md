# Partie 1 — Données : note explicative (pour Clara)

Cette note explique ce qui a été fait, pourquoi, et ce qu'il faut savoir dire à l'oral. Toutes les vérifications ont été faites le 2 décembre 2026.

## 1. Les deux jeux de données en une phrase

1. **Images (réelles)** : 3 200 photos de 8 fruits, frais ou pourris, pour entraîner le CNN (partie 2).
2. **Tableau de durée de vie (synthétique)** : 20 000 lignes simulées (fruit, température, humidité, jours écoulés → jours restants) pour entraîner la régression (partie 3).

## 2. Jeu d'images retenu

| Élément | Valeur vérifiée |
|---|---|
| Titre | *Fresh and Rotten Fruits Dataset for Machine-Based Evaluation of Fruit Quality* |
| Auteurs | Nusrat Sultana, Musfika Jahan, Mohammad Shorif Uddin (Jahangirnagar University) |
| Dépôt | Mendeley Data, V1, 8 avril 2022, doi:[10.17632/bdd69gyhv8.1](https://data.mendeley.com/datasets/bdd69gyhv8/1) |
| Article | Sultana, Jahan, Uddin, « An extensive dataset for successful recognition of fresh and rotten fruits », *Data in Brief* 44 (2022) 108552, doi:10.1016/j.dib.2022.108552 ([PMC9469664](https://pmc.ncbi.nlm.nih.gov/articles/PMC9469664/)) |
| Licence | CC BY 4.0 (réutilisation libre en citant les auteurs) |
| Contenu | 16 classes = 8 fruits (pomme, banane, orange, raisin, goyave, jujube, grenade, fraise) × {frais, pourri}, 200 images originales par classe, soit 3 200 ; plus 12 335 images augmentées fournies à part |
| Acquisition (selon l'article) | appareil reflex Nikon D5600, magasins et champs à Savar (Dhaka, Bangladesh), 16–31 mars 2022, étiquettes validées avec un spécialiste agricole |

J'ai vérifié la structure de l'archive `Original Image.zip` (2,79 Go) sans la télécharger, en lisant son répertoire central : 16 dossiers (`FreshApple`, `RottenApple`, …) de 200 images chacun.

**Pourquoi celui-ci plutôt que le Kaggle « Fruits fresh and rotten for classification » (Sriram Reddy Kalluri) ?** Ce dernier est très utilisé (13,6 k fichiers, 3 fruits), mais sa page Kaggle indique **Licence : Unknown**, aucune description et aucune méthode de collecte. Le jeu Mendeley a une licence claire, un article publié et 8 fruits au lieu de 3.

### Prétraitement (`src/data/prepare_images.py`)

1. **On n'utilise que les 3 200 images originales.** Les images augmentées sont des copies tournées/zoomées des originales : si une version est en train et une autre en test, le score de test est artificiellement gonflé (*fuite de données*).
2. **Découpage stratifié 70 / 15 / 15** par classe, graine 42 (reproductible) → environ 140 / 30 / 30 images par classe.
3. **Doublons exacts** (même fichier binaire) regroupés dans le même split.
4. **Redimensionnement** : côté le plus court à 224 px puis recadrage central 224×224 (taille d'entrée standard de MobileNetV2 et EfficientNetB0).
5. **Normalisation au chargement**, pas sur disque, car elle dépend du réseau (documentation Keras) : MobileNetV2 attend des pixels ramenés dans [-1, 1] ; EfficientNet de Keras intègre sa normalisation et prend les pixels bruts [0, 255]. `stats.json` donne aussi la moyenne et l'écart-type RGB du train.
6. **Augmentation** (retournement, rotation, zoom, contraste) appliquée à la volée au train seulement (`src/data/load_images.py`).
7. `manifest.csv` donne pour chaque image le fruit et l'état séparément, ce qui permet à Daphné d'entraîner soit 16 classes, soit deux sorties (fruit + frais/pourri).

## 3. Existe-t-il un jeu public images + température/humidité + durée de vie ?

Réponse vérifiée : **pas sous une forme ouverte et complète.** Les jeux les plus proches :

| Jeu | Ce qu'il contient | Ce qui manque |
|---|---|---|
| [AgriFreshNET](https://data.mendeley.com/datasets/42m5tb7yv9/1) (Hossain et al., Mendeley, 30 juil. 2026, CC BY 4.0) | 14 500 images, 24 classes, étiquette de durée de vie **approximative par intervalles** (ex. 1–4, 4–7 jours) | pas de température ni d'humidité |
| [FreshLab-Tomato](https://ieee-dataport.org/documents/freshlab-tomato-longitudinal-shelf-life-dataset) (Njoku et al., IEEE DataPort, 2026, doi:10.21227/wvqh-5c80) | 1 080 images de 12 tomates sur 10 jours, 3 conditions de stockage, température + HR | **abonnement IEEE requis** ; les auteurs précisent que le score n'est pas une durée de vie restante exacte ; tomate seulement |
| [Multimodal perishable fruits and vegetables](https://pmc.ncbi.nlm.nih.gov/articles/PMC12925515/) (Unnikrishnan et al., *Data in Brief* 65, 2026) | images RGB + thermiques, capteur de méthane, 6 produits | HR non enregistrée, pas de durée en jours |

Conclusion : pour la régression nous **générons des données synthétiques**, et nous le disons clairement. AgriFreshNET pourrait servir plus tard à une validation grossière (intervalles de durée de vie), je ne l'ai pas intégré.

## 4. Jeu tabulaire synthétique (`src/data/make_shelf_life_dataset.py`)

### Sources
- **[S1] USDA FSIS FoodKeeper** (données ouvertes CC0, [catalog.data.gov](https://catalog.data.gov/dataset/fsis-foodkeeper-data), version 128 du 6 sept. 2018) : durées de conservation au réfrigérateur. Valeurs recopiées avec leur identifiant dans `data/reference/foodkeeper_produce.csv`.
- **[S2] USDA FSIS, *Refrigeration and Food Safety*** : « Refrigerators should be set to maintain a temperature of 40 °F or below. » On associe donc les durées FoodKeeper à 4,44 °C.
- **[S3] Kader & Rolle (2004), FAO Agricultural Services Bulletin 152** ([section 3.2](https://www.fao.org/4/y5431e/y5431e04.htm)) : la vitesse de détérioration est multipliée par 2 à 3 à chaque +10 °C ; tableau 1 : Q10 = 3,0 (0–10 °C), 2,5 (10–20 °C), 2,0 (20–30 °C), 1,5 (30–40 °C) pour un produit non sensible au froid ; HR conseillée pour les fruits 85–95 %.

### Valeurs FoodKeeper utilisées (réfrigérateur)

| Fruit | Durée FoodKeeper | En jours |
|---|---|---|
| Pomme | 4–6 semaines | 28–42 |
| Banane (mûre) | 3 jours | 3 |
| Raisin | 1 semaine | 7 |
| Goyave (mûre) | 2–4 jours | 2–4 |
| Orange (« Citrus fruit ») | 10–21 jours | 10–21 |
| Grenade | 1–3 mois | 30–90 |
| Fraise | 2–3 jours | 2–3 |
| Jujube | **absent de FoodKeeper** | exclu |

### Le calcul, pas à pas
1. On tire une durée de référence au frigo `D_ref` uniformément entre le min et le max FoodKeeper.
2. On la corrige pour la température T avec les Q10 FAO : facteur = L(T) / L(4,44 °C). Par exemple ×1,63 à 0 °C, ×0,54 à 10 °C, ×0,22 à 20 °C, ×0,11 à 30 °C.
3. **HYPOTHÈSE (non sourcée)** : facteur d'humidité = 1 entre 85 et 95 % (plage FAO), puis baisse linéaire jusqu'à 0,70 à 40 % et 0,90 à 100 %. La FAO décrit l'effet de l'humidité seulement de façon qualitative : ces coefficients sont un choix de modélisation à présenter comme tel.
4. **HYPOTHÈSE** : bruit log-normal (σ = 0,10) pour représenter la variabilité entre fruits.
5. On tire un nombre de jours déjà écoulés ; la cible est `remaining_days = max(0, durée totale − jours écoulés)`.
6. **HYPOTHÈSE** : `p_fresh` imite la probabilité « frais » que donnerait le CNN, avec du bruit (σ = 0,15).

Colonnes : `fruit, temperature_c, humidity_pct, days_elapsed, p_fresh, is_spoiled, remaining_days, total_shelf_life_days, split, synthetic`. **Attention Sygne** : `total_shelf_life_days` et `is_spoiled` sont dérivées de la cible, il ne faut pas les utiliser comme entrées.

### Contrôle de cohérence (et limite à assumer)
FoodKeeper donne aussi des durées « garde-manger » (pantry) sans préciser la température. Si l'on **suppose** 20 °C, le modèle prédit :

| Fruit | Modèle à 20 °C (frigo × 0,217) | FoodKeeper « pantry » |
|---|---|---|
| Pomme | 6,1–9,1 j | 21 j |
| Raisin | 1,5 j | 1 j |
| Orange | 2,2–4,6 j | 10 j |
| Grenade | 6,5–19,6 j | 2–5 j |

L'accord est bon pour le raisin, mais la courbe FAO générique **sous-estime** la pomme et l'orange et **surestime** la grenade. C'est attendu : les Q10 FAO sont génériques et non spécifiques à chaque fruit. Il faut le dire à l'oral comme limite.

### Autres limites
- Température et humidité supposées constantes pendant le stockage.
- Banane, goyave et agrumes sont sensibles au froid : le modèle ne représente pas les dommages dus au froid.
- Pour la banane et la goyave, FoodKeeper donne la durée au frigo d'un fruit **déjà mûr**.
- Conversion : 1 semaine = 7 j, 1 mois = 30 j.
- La régression apprendra **notre formule**, pas la réalité : ses scores mesurent sa capacité à retrouver le modèle, pas une précision réelle.

## 5. Questions probables à l'oral
- *Pourquoi synthétique ?* Parce qu'aucun jeu ouvert ne combine image, conditions de stockage et durée restante mesurée (voir §3).
- *D'où viennent les chiffres ?* FoodKeeper (USDA) pour la durée au frigo, FAO pour l'effet de la température ; le reste est signalé comme hypothèse.
- *Comment éviter la fuite de données ?* Seulement les images originales, split stratifié avant toute augmentation, doublons regroupés.
- *Comment le rendre réel ?* Mesurer nos propres fruits (photo quotidienne + capteur T/HR), ou calibrer avec AgriFreshNET / FreshLab-Tomato.

## 6. Commandes
```bash
pip install -r requirements-data.txt
python src/data/download_images.py --out data/raw
python src/data/prepare_images.py --src "data/raw/Original Image" --out data/processed
python src/data/make_shelf_life_dataset.py --n 20000
```
Ou bien tout exécuter dans `notebooks/01_donnees_colab.ipynb` sur Colab.
