# Travaux pratiques Spark MLlib

<p align="center">
  <a href="TP1-prise-en-main/IED-M2-AlgoBigData-TP-1-Maxime%20BRONNY-19009314.pdf"><img src="TP1-prise-en-main/Page_de_presentation_TP1.png" alt="Page de présentation du rapport du TP 1" width="31%"></a>
  <a href="TP2-apprentissage-supervise/IED-M2-AlgoBigData-TP-2-Maxime%20BRONNY-19009314.pdf"><img src="TP2-apprentissage-supervise/Page_de_presentation_TP2.png" alt="Page de présentation du rapport du TP 2" width="31%"></a>
  <a href="TP3-clustering/IED-M2-AlgoBigData-TP-3-Maxime%20BRONNY-19009314.pdf"><img src="TP3-clustering/Page_de_presentation_TP3.png" alt="Page de présentation du rapport du TP 3" width="31%"></a>
</p>

Trois TP du cours « Algorithmes distribués pour le Big Data » (Master 2 Big Data, Université Paris 8).
Maxime BRONNY, n° 19009314.

Chaque TP a son dossier, avec le notebook enregistré avec ses sorties et le rapport rendu en PDF. Les notebooks se lisent directement sur GitHub, sans rien installer. Ils ont été exécutés avec PySpark 4.3.0 en mode local (`local[*]`).

| TP | Sujet | Données | Notebook | Rapport |
|---|---|---|---|---|
| 1 | Prise en main : pipeline, arbre de décision, validation croisée, régression | Titanic, diamonds | [TP1_Spark_MLlib.ipynb](TP1-prise-en-main/TP1_Spark_MLlib.ipynb) | [PDF, 15 pages](TP1-prise-en-main/IED-M2-AlgoBigData-TP-1-Maxime%20BRONNY-19009314.pdf) |
| 2 | Apprentissage supervisé : classes déséquilibrées, régularisation, régression, texte | Adult, California Housing, SMS Spam Collection | [TP2_Apprentissage_supervise.ipynb](TP2-apprentissage-supervise/TP2_Apprentissage_supervise.ipynb) | [PDF, 25 pages](TP2-apprentissage-supervise/IED-M2-AlgoBigData-TP-2-Maxime%20BRONNY-19009314.pdf) |
| 3 | Clustering de profils de patients : ACP, k-means, bisecting k-means, mélange gaussien | Insurance | [IED-M2-AlgoBigData-TP-3-Notebook-Maxime BRONNY-19009314.ipynb](TP3-clustering/IED-M2-AlgoBigData-TP-3-Notebook-Maxime%20BRONNY-19009314.ipynb) | [PDF, 20 pages](TP3-clustering/IED-M2-AlgoBigData-TP-3-Maxime%20BRONNY-19009314.pdf) |

## TP 1 : prise en main de Spark MLlib

Prédire la survie des 891 passagers du Titanic. La préparation tient dans un `Pipeline` : `Imputer` sur l'âge, `StringIndexer` sur le sexe et le port d'embarquement, `OneHotEncoder` sur le port, puis `VectorAssembler`. Le découpage est de 80/20 avec `seed=42`.

Résultats sur le jeu de test :

| Modèle | Accuracy | AUC |
|---|---|---|
| Arbre de décision, profondeur 5 | 0,8069 | 0,8384 |
| Régression logistique | 0,8276 | 0,8631 |
| Forêt aléatoire, 100 arbres | 0,8207 | 0,8746 |

L'accuracy d'entraînement monte de 0,779 à 0,968 quand la profondeur de l'arbre passe de 1 à 20. Sur le test, elle atteint 0,848 à la profondeur 3 puis retombe à 0,759 : l'arbre apprend le jeu d'entraînement par cœur.

![Accuracy d'entraînement et de test selon la profondeur de l'arbre](TP1-prise-en-main/figures/courbe_maxdepth.png)

La validation croisée à 3 blocs sur 8 combinaisons de `maxDepth` et `minInstancesPerNode` retient la profondeur 5 et 1 instance par nœud (AUC moyenne 0,8302). Le notebook montre aussi un piège de `BinaryClassificationEvaluator` : sans `rawPredictionCol="probability"`, l'AUC de l'arbre tombe à 0,5137 au lieu de 0,8384.

La dernière partie prédit le prix de 53 940 diamants :

| Modèle | RMSE (dollars) | R² |
|---|---|---|
| Régression linéaire | 1 459,9 | 0,8690 |
| Arbre de régression | 759,1 | 0,9646 |
| Arbre de régression, `maxBins=64` | 721,1 | 0,9680 |

## TP 2 : apprentissage supervisé

### Classification déséquilibrée (Adult)

48 842 personnes, dont 23,9 % dans la classe positive. Le découpage est stratifié avec `sampleBy`, puis le jeu d'entraînement est recoupé en entraînement et validation. Résultats sur le jeu de test (9 715 personnes) :

| Modèle | Accuracy | Précision | Rappel | F1 | AUC-ROC | AUC-PR |
|---|---|---|---|---|---|---|
| Régression logistique | 0,8519 | 0,7412 | 0,5868 | 0,6550 | 0,9014 | 0,7486 |
| Régression logistique pondérée | 0,8055 | 0,5633 | 0,8376 | 0,6736 | 0,9013 | 0,7455 |
| Régression logistique, seuil 0,3 | 0,8257 | 0,6064 | 0,7771 | 0,6812 | 0,9014 | 0,7486 |
| Forêt aléatoire | 0,8547 | 0,7891 | 0,5369 | 0,6391 | 0,9072 | 0,7733 |
| GBT | 0,8634 | 0,7636 | 0,6229 | 0,6861 | 0,9153 | 0,7988 |

Le seuil de 0,3 est celui qui maximise le F1 sur la validation. La pondération des classes et le déplacement du seuil échangent de la précision contre du rappel ; l'AUC-ROC reste à 0,901.

### Régularisation et réglage

Avec une pénalité L1 et `regParam=0.1`, il reste 3 coefficients non nuls sur 104, pour une AUC-ROC de 0,8613 contre 0,9017 sans régularisation. Sur une grille de 12 combinaisons, `TrainValidationSplit` met 32,7 s avec `parallelism=1` et 13,8 s avec `parallelism=4`. `CrossValidator` à 3 blocs met 27,8 s avec `parallelism=4`.

### Régression (California Housing)

La cible est le prix médian d'un îlot, en centaines de milliers de dollars. Les îlots plafonnés à 500 001 dollars sont retirés.

| Modèle | RMSE | MAE | R² |
|---|---|---|---|
| Moyenne (référence) | 0,9669 | 0,7776 | -0,0001 |
| Régression linéaire | 0,6401 | 0,4731 | 0,5617 |
| Forêt aléatoire | 0,4713 | 0,3197 | 0,7624 |
| GBT | 0,4664 | 0,3131 | 0,7673 |

### Détection de spam (SMS Spam Collection)

Le jeu de test compte 1 071 SMS dont 147 spams : répondre toujours « ham » donne déjà une accuracy de 0,8627, ce qui rend cette mesure peu utile ici.

| Modèle (`CountVectorizer` + `IDF`) | F1 sur la classe spam | AUC-PR |
|---|---|---|
| Naive Bayes | 0,8903 | 0,9646 |
| Régression logistique | 0,9051 | 0,9440 |

Avec `HashingTF`, le F1 de Naive Bayes passe de 0,6503 pour 256 dimensions à 0,8896 pour 65 536. Le pipeline de la régression logistique est enregistré sur disque puis rechargé : les prédictions des 1 071 SMS de test sont identiques.

## TP 3 : clustering de profils de patients

1 338 patients décrits par l'âge, le sexe, l'IMC, le nombre d'enfants, le tabagisme, la région et les frais médicaux. Les variables sont encodées puis centrées et réduites avec `StandardScaler`.

L'ACP demande 5 axes pour garder au moins 70 % de la variance (75,7 %). Le premier axe oppose surtout les fumeurs aux non-fumeurs.

![Patients dans le plan principal et cercle des corrélations](TP3-clustering/figures/pca_plan.png)

Trois algorithmes sont comparés pour k de 2 à 8 : k-means, bisecting k-means et mélange gaussien.

![Inertie intra-classe et silhouette selon k](TP3-clustering/figures/choix_k.png)

Avec k = 5, le résultat de k-means dépend de l'initialisation et de la graine :

| Initialisation | Graine | Itérations | WSSSE | Silhouette |
|---|---|---|---|---|
| `k-means\|\|` | 1 | 12 | 6 560,8 | 0,3474 |
| `k-means\|\|` | 42 | 16 | 6 809,9 | 0,3118 |
| `random` | 1 | 6 | 8 247,4 | 0,2520 |
| `random` | 42 | 13 | 6 560,8 | 0,3474 |

Les cinq groupes retenus (`k-means||`, graine 1) se lisent ainsi : quatre groupes composés presque uniquement de non-fumeurs, un par région, avec des frais moyens de 8 000 à 9 200 dollars, et un groupe de 271 fumeurs répartis sur les quatre régions, avec des frais moyens de 32 239 dollars. Ce dernier groupe est le moins compact : sa silhouette moyenne est de 0,1569 et 68 de ses 271 points ont une silhouette négative.

Sur les données centrées, le bisecting k-means de Spark ne coupe pas : il rend un seul groupe pour tous les k de 2 à 8. Le notebook le fait donc tourner sur les mêmes variables, réduites mais non centrées, ce qui ne change pas les distances entre patients.

## Organisation

```
IED-M2-AlgoBigData-TP-Spark-MLlib/
├── README.md
├── requirements.txt
├── .gitignore
├── TP1-prise-en-main/
│   ├── TP1_Spark_MLlib.ipynb
│   ├── IED-M2-AlgoBigData-TP-1-Maxime BRONNY-19009314.pdf
│   ├── Page_de_presentation_TP1.png
│   ├── data/           titanic.csv, diamonds.csv
│   └── figures/        graphique produit par le notebook
├── TP2-apprentissage-supervise/
│   ├── TP2_Apprentissage_supervise.ipynb
│   ├── IED-M2-AlgoBigData-TP-2-Maxime BRONNY-19009314.pdf
│   └── Page_de_presentation_TP2.png
└── TP3-clustering/
    ├── IED-M2-AlgoBigData-TP-3-Notebook-Maxime BRONNY-19009314.ipynb
    ├── IED-M2-AlgoBigData-TP-3-Maxime BRONNY-19009314.pdf
    ├── Page_de_presentation_TP3.png
    ├── data/           insurance.csv
    └── figures/        graphiques produits par le notebook
```

## Données

| TP | Fichier | Source |
|---|---|---|
| 1 | `titanic.csv` | Data Science Dojo, dépôt GitHub `datasets` : https://raw.githubusercontent.com/datasciencedojo/datasets/master/titanic.csv |
| 1 | `diamonds.csv` | M. Waskom, dépôt GitHub `seaborn-data` : https://raw.githubusercontent.com/mwaskom/seaborn-data/master/diamonds.csv |
| 2 | `adult.csv` | B. Becker et R. Kohavi, « Adult », UCI Machine Learning Repository, 1996 : https://archive.ics.uci.edu/dataset/2/adult |
| 2 | `housing.csv` | A. Géron, « California Housing », dépôt GitHub `handson-ml2`, d'après R. K. Pace et R. Barry, 1997 |
| 2 | `sms.tsv` | T. Almeida et J. Hidalgo, « SMS Spam Collection », UCI Machine Learning Repository, 2011 : https://archive.ics.uci.edu/dataset/228/sms+spam+collection |
| 3 | `insurance.csv` | A. Nagesh, Kaggle : https://www.kaggle.com/datasets/arjunnagesh/insurance |

Les fichiers des TP 1 et 3 sont dans le dépôt. Ceux du TP 2 ne le sont pas : la première cellule du notebook les télécharge dans `TP2-apprentissage-supervise/data/` s'ils manquent.

## Relancer les notebooks

Prérequis : Python 3.11 ou plus (exigé par PySpark 4.3.0) et Java 17 ou 21.

Après avoir cloné le dépôt, se placer à sa racine :

```bash
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt

jupyter notebook
```

Ouvrir ensuite le notebook d'un TP et lancer toutes les cellules dans l'ordre. Chaque notebook lit ses données et écrit ses figures dans son propre dossier. Le TP 2 a besoin d'une connexion pour le premier téléchargement et écrit le pipeline de détection de spam dans `TP2-apprentissage-supervise/modeles/`.

Les durées affichées changent d'une exécution à l'autre.
