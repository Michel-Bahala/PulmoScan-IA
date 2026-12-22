# PulmoScan AI

## Problème adressé

L’analyse qualitative d’examens tomodensitométriques (CT) thoraciques
nécessite du temps, une expertise spécialisée et une revue attentive des
coupes anatomiques. Dans certains contextes, une aide expérimentale peut
être utile pour structurer la revue visuelle, mettre en évidence des
zones d’attention et proposer une première orientation automatisée.

PulmoScan AI étudie la question suivante : **dans quelle mesure un
réseau de vision entraîné sur des images CT peut-il aider à explorer
visuellement trois catégories — bénigne, maligne et normale — à partir
d’une série limitée de données ?**

La réponse apportée par ce projet reste exploratoire. Le modèle traite
des coupes CT avec une architecture MobileNetV3Small et produit une
probabilité associée à chacune des trois classes historiques du
notebook. Une carte Grad-CAM vise ensuite à illustrer les régions ayant
le plus influencé cette sortie.

Ce problème ne doit pas être confondu avec un diagnostic autonome :

- une prédiction probabiliste ne constitue pas une confirmation clinique ;
- une carte Grad-CAM n’est pas une segmentation pulmonaire ni une preuve
  d’anomalie ;
- les performances rapportées ne sont pas suffisantes pour établir une
  valeur clinique ;
- l’application doit être utilisée comme outil d’aide à l’exploration
  visuelle, avec une vérification humaine.

Les objectifs principaux sont donc de tester la faisabilité technique,
documenter les performances sur un jeu de test fixé, identifier les
confusions importantes et préparer une interface permettant de consulter
plusieurs coupes et leurs repères visuels.

## Vue d’ensemble

PulmoScan AI est un prototype de vision par ordinateur destiné à
explorer la classification automatique d’images CT thoraciques en trois
classes :

- `Bengin cases` (classe conservée sous son libellé historique dans le
  notebook) ;
- `Malignant cases` ;
- `Normal cases`.

Le projet étudie une approche de transfer learning puis de fine-tuning
avec **MobileNetV3Small** sous TensorFlow/Keras. Il est accompagné d’une
application Streamlit de démonstration permettant la revue visuelle,
la navigation entre plusieurs coupes et une visualisation Grad-CAM.

> **Statut du projet :** prototype expérimental de recherche.
> PulmoScan AI n’est pas un dispositif médical validé, ne pose pas de
> diagnostic et ne remplace pas l’examen ou l’avis d’un professionnel de
> santé.

## Résultats expérimentaux

Les résultats ci-dessous sont issus des sorties enregistrées dans
`CNN_Pulmonaire_SUCCESS.ipynb`. Ils concernent les checkpoints finalisés
sur le même jeu de test.

| Modèle | Accuracy test | Loss test | Prédictions correctes |
|---|---:|---:|---:|
| Transfer learning | 89,43 % | 0,2232 | 110 / 123 |
| Fine-tuning | **91,06 %** | **0,2143** | **112 / 123** |

Le fine-tuning améliore donc l’accuracy de **1,63 point** sur cet
échantillon de test. Il est néanmoins très réduit (123 images) : une
image représente environ 0,81 point d’accuracy. Cette différence ne
constitue pas une preuve de supériorité clinique ou statistique.

### Rapport du modèle fine-tuné

| Classe | Precision | Recall | F1-score | Support |
|---|---:|---:|---:|---:|
| `Bengin cases` | 86,67 % | 78,79 % | 82,54 % | 33 |
| `Malignant cases` | 100 % | 100 % | 100 % | 45 |
| `Normal cases` | 85,42 % | 91,11 % | 88,17 % | 45 |
| **Macro moyenne** | 90,69 % | 89,97 % | 90,24 % | 123 |
| **Moyenne pondérée** | 91,09 % | 91,06 % | 90,99 % | 123 |

### Matrice de confusion du modèle fine-tuné

Ordre des lignes et colonnes : `Bengin cases`, `Malignant cases`,
`Normal cases`.

| Réel \ Prédit | Bengin | Malignant | Normal |
|---|---:|---:|---:|
| Bengin | **26** | 0 | 7 |
| Malignant | 0 | **45** | 0 |
| Normal | 4 | 0 | **41** |

Les 11 erreurs enregistrées sont réparties entre 7 images `Bengin`
prédites `Normal` et 4 images `Normal` prédites `Bengin`. Aucun exemple
`Malignant` n’a été confondu avec une autre classe sur ce test set.

## Jeu de données et protocole

Le notebook recense 819 images réparties comme suit :

| Classe | Nombre d’images |
|---|---:|
| `Bengin cases` | 219 |
| `Malignant cases` | 300 |
| `Normal cases` | 300 |
| **Total** | **819** |

Une séparation stratifiée en 70 % / 15 % / 15 % est effectuée :

- entraînement : 573 images ;
- validation : 123 images ;
- test : 123 images.

Le notebook indique que les données d’entraînement sont augmentées avec
des transformations telles que rotation, translations, zoom et
retournement horizontal. Les ensembles de validation et de test sont
distincts de l’entraînement dans le protocole décrit.

Le notebook ne permet pas de vérifier, à partir des seules sources
disponibles, que les images sont liées à des patients distincts ni que
plusieurs coupes du même patient n’ont pas été réparties entre les
ensembles. Une validation groupée par patient reste donc nécessaire.

## Approche d’apprentissage

### Transfer learning

MobileNetV3Small est chargé avec les poids ImageNet et
`include_preprocessing=True`, la base étant initialement gelée. Une tête
de classification est ajoutée :

1. Global Average Pooling 2D ;
2. Dropout ;
3. Dense à 128 unités ;
4. Dropout ;
5. Dense à 3 unités avec Softmax.

La phase de transfer learning est exécutée sur 30 époques dans le
notebook.

### Fine-tuning

Après la phase de transfer learning, la base est partiellement dégelée :

- les couches à partir de l’index 139 sont entraînables ;
- les couches Batch Normalization restent gelées ;
- optimiseur Adam avec un learning rate de `1e-5`.

Une procédure d’early stopping sur la perte de validation est utilisée
avec un maximum de 20 époques. Dans la sortie enregistrée, l’entraînement
est arrêté à l’époque 9 (avec restauration des poids de la meilleure
époque) ; les sorties les plus proches indiquent une accuracy de
validation de 91,87 % à l’époque 4 et une val_loss d’environ 0,20256
pour le meilleur checkpoint visible.

Le README ne doit pas présenter 94,31 % ou une valeur de la vingtième
époque comme des résultats vérifiés : ces valeurs ne figurent pas dans
les sorties exploitées du notebook.

### Prétraitement d’inférence

Le notebook construit MobileNetV3Small avec preprocessing intégré. Les
images sont converties en RGB, redimensionnées en 224 × 224 et fournies
avec des pixels dans leur plage 0–255. Le code d’application ne doit pas
appliquer une seconde normalisation `/255` ou `preprocess_input` tant
que le même pipeline n’est pas explicitement modifié puis réentraîné.

## Application Streamlit

L’application fournit :

- une page d’accueil ;
- la collecte d’une identité de session attribuée automatiquement ;
- un visionneur multi-coupes ;
- la prédiction de la coupe active ;
- une visualisation Grad-CAM ;
- un zoom et un marquage de la zone la plus active ;
- des contrôles de seuil et d’opacité.

La coloration Grad-CAM est une visualisation d’attention. Elle ne
constitue ni une segmentation pulmonaire ni une localisation médicale
validée. Le marqueur rouge indique uniquement la zone la plus active
dans la carte calculée.

## Structure actuelle du projet

```text
PulmoScan_IA/
├── app.py
├── requirements.txt
├── models/
│   ├── pulmoscan_mobilenetv3small_final.keras
│   └── metadata.json
├── CNN_Pulmonaire_SUCCESS.ipynb
├── CT_Poumo_image.jpeg
└── README_PulmoScan_AI.md
```

Le dossier environnement virtuel `.venv/`, lorsqu’il est créé localement,
ne doit pas nécessairement être versionné.

## Installation et exécution

Depuis un environnement Python compatible :

```bash
python -m venv .venv
```

Activation sous Windows PowerShell :

```powershell
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
streamlit run app.py
```

Les versions exactes prises en charge doivent être vérifiées dans
`requirements.txt`, car un fichier `.keras` enregistré avec une version
plus récente de Keras peut demander des adaptations de compatibilité
au chargement.

## Limites et précautions

- le jeu de test contient 123 images ;
- la séparation patient/niveau coupe n’est pas démontrée par les seules
  sources disponibles ;
- les performances peuvent varier selon les scanners, les établissements
  et les populations ;
- les sorties Softmax ne sont pas des probabilités cliniques calibrées ;
- la visualisation d’attention ne prouve pas une lésion ou une région
  anatomique valide ;
- une validation externe indépendante et une revue médicale sont
  nécessaires avant toute utilisation réelle.

## Axes d’amélioration

- séparation des données au niveau patient ;
- contrôle des doublons et des fuites ;
- validation externe multi-centres ;
- calibration des probabilités ;
- segmentation pulmonaire validée si une délimitation anatomique est
  souhaitée ;
- tests de robustesse et reproductibilité ;
- journalisation, gestion des erreurs et tests automatisés ;
- évaluation clinique encadrée et multidisciplinaire.

## Technologies principales

- Python
- TensorFlow / Keras
- MobileNetV3Small
- NumPy
- scikit-learn
- Matplotlib
- Streamlit
- Google Colab

---

**PulmoScan AI — outil expérimental d’aide à l’exploration visuelle
d’images CT thoraciques ; la décision clinique relève des professionnels
de santé.**
