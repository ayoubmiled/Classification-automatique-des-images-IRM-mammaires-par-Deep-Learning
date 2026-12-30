# Rapport Technique
## Classification automatique des images IRM mammaires par Deep Learning
### ACR2 · ACR3 · ACR4 · ACR5

---

**Auteur :** Ayoub Miled  
**Cadre :** Projet académique — Master 2 Deep Learning  
**Date :** Décembre 2026  
**Dépôt :** https://github.com/ayoubmiled/Classification-automatique-des-images-IRM-mammaires-par-Deep-Learning

> ⚠️ **Ce projet est un prototype académique. Il ne constitue pas un dispositif médical et ne doit en aucun cas être utilisé à des fins diagnostiques ou cliniques.**

---

## Table des matières

1. [Introduction et problématique](#1-introduction-et-problématique)
2. [État de l'art et synthèse bibliographique](#2-état-de-lart-et-synthèse-bibliographique)
3. [Présentation et analyse du jeu de données](#3-présentation-et-analyse-du-jeu-de-données)
4. [Méthodologie de préparation des données](#4-méthodologie-de-préparation-des-données)
5. [Architectures et stratégies d'entraînement](#5-architectures-et-stratégies-dentraînement)
6. [Configurations expérimentales](#6-configurations-expérimentales)
7. [Résultats et comparaison des modèles](#7-résultats-et-comparaison-des-modèles)
8. [Interprétabilité et analyse des erreurs](#8-interprétabilité-et-analyse-des-erreurs)
9. [Présentation de l'application](#9-présentation-de-lapplication)
10. [Difficultés, limites et perspectives](#10-difficultés-limites-et-perspectives)
11. [Conclusion et références bibliographiques](#11-conclusion-et-références-bibliographiques)

---

## 1. Introduction et problématique

### 1.1 Contexte médical

Le cancer du sein est le cancer le plus fréquent chez la femme dans le monde, représentant environ 12 % de l'ensemble des nouveaux cas de cancer selon l'OMS (2023). Le dépistage précoce reste le levier principal de réduction de la mortalité. Parmi les modalités d'imagerie disponibles, l'**IRM mammaire dynamique** (Dynamic Contrast-Enhanced MRI, DCE-MRI) offre la sensibilité la plus élevée pour la détection des lésions, en particulier chez les patientes à haut risque génétique.

Le système de classification **ACR (American College of Radiology)** standardise l'interprétation radiologique des examens mammaires. Dans ce projet, quatre catégories sont ciblées :

| Classe | Signification | Conduite recommandée |
|--------|--------------|----------------------|
| ACR2 | Anomalie bénigne | Surveillance standard |
| ACR3 | Probablement bénigne (< 2 % de risque) | Contrôle à 6 mois |
| ACR4 | Suspecte (2–95 % de risque) | Biopsie recommandée |
| ACR5 | Fortement suspecte (> 95 % de risque) | Biopsie obligatoire |

### 1.2 Problématique

L'interprétation d'une IRM mammaire est une tâche complexe, chronophage et soumise à une variabilité inter-observateurs significative. Les radiologues doivent analyser des séquences multi-phasiques en 3D, ce qui représente plusieurs centaines de coupes par examen.

Ce projet pose la question suivante : **est-il possible d'entraîner un modèle de Deep Learning à classer automatiquement des images IRM mammaires selon les catégories ACR, à partir d'un dataset de taille limitée (36 patientes, 12 494 images) ?**

### 1.3 Objectifs

- Implémenter et comparer trois approches de classification par apprentissage profond.
- Garantir l'absence de data leakage par un split strict au niveau patiente.
- Évaluer les modèles par des métriques adaptées au déséquilibre de classes.
- Produire des visualisations d'interprétabilité (Grad-CAM).
- Développer une interface de démonstration non médicale.

---

## 2. État de l'art et synthèse bibliographique

### 2.1 Deep Learning appliqué à l'imagerie médicale

Depuis la publication d'AlexNet (Krizhevsky et al., 2012), les réseaux de neurones convolutifs (CNN) ont progressivement remplacé les approches de traitement d'images classiques dans les tâches de classification médicale. Plusieurs jalons marquent ce domaine :

**Détection du cancer du sein :**
- **McKinney et al. (2020)** (Nature) ont démontré qu'un modèle de Deep Learning surpassait les radiologues en termes de sensibilité et de spécificité sur la mammographie 2D dans une étude multi-institutionnelle.
- **Shen et al. (2021)** ont proposé un CNN multi-échelle pour la classification des masses mammaires en mammographie, atteignant une AUC de 0.90 sur le dataset CBIS-DDSM.

**IRM mammaire spécifiquement :**
- **Antropova et al. (2017)** ont appliqué le transfer learning depuis des réseaux pré-entraînés sur ImageNet à la classification de lésions en IRM DCE, montrant que les caractéristiques visuelles génériques restent pertinentes pour l'imagerie médicale.
- **Zhou et al. (2020)** ont utilisé une architecture 3D-CNN pour exploiter le caractère volumique des acquisitions IRM, avec des performances supérieures aux CNN 2D slice-par-slice sur des datasets larges.

### 2.2 Transfer Learning en imagerie médicale

Le transfer learning depuis ImageNet vers des images médicales est un paradigme bien établi malgré la différence de domaine (images naturelles RGB vs images médicales en niveaux de gris). Plusieurs études justifient cette approche :

- **Raghu et al. (2019)** ont montré que les caractéristiques bas-niveau (détecteurs de bords, textures) appris sur ImageNet se généralisent aux images médicales, même si les caractéristiques haut-niveau nécessitent une adaptation.
- **Tajbakhsh et al. (2016)** ont démontré que le fine-tuning d'un réseau pré-entraîné surpasse systématiquement l'entraînement from scratch lorsque le dataset médical contient moins de quelques milliers d'images annotées.

### 2.3 Architectures de référence

**ResNet (He et al., 2016) :** Les connexions résiduelles permettent l'entraînement de réseaux très profonds sans dégradation du gradient. ResNet18 (11.2 M paramètres) est souvent utilisé comme baseline en imagerie médicale.

**EfficientNet (Tan & Le, 2019) :** Basé sur un scaling compound qui équilibre la profondeur, la largeur et la résolution du réseau. EfficientNet-B0 (5.3 M paramètres) offre un meilleur compromis performance/complexité que ResNet18 sur ImageNet (top-1 : 77.1 % vs 69.8 %).

**Comparaison des deux pour ce projet :**

| Critère | ResNet18 | EfficientNet-B0 | Choix |
|---------|----------|-----------------|-------|
| Paramètres | 11.2 M | 5.3 M | EfficientNet ✓ |
| Top-1 ImageNet | 69.8 % | 77.1 % | EfficientNet ✓ |
| Risque overfitting (36 patients) | Plus élevé | Plus faible | EfficientNet ✓ |
| Adoption imagerie médicale | Large | Croissante | Neutre |

### 2.4 Gestion du déséquilibre de classes

Le déséquilibre de classes est un problème central en imagerie médicale, où les cas pathologiques sévères sont naturellement moins fréquents. Les approches courantes incluent :

- **Pondération de la loss** (class-weighted cross-entropy) : simple et efficace, sans modifier la distribution des données.
- **Oversampling** (SMOTE, duplication) : risque d'overfitting sur les classes minoritaires.
- **Focal Loss** (Lin et al., 2017) : réduit le poids des exemples faciles pour concentrer l'apprentissage sur les cas difficiles.

Ce projet utilise la pondération inverse de fréquence, qui reste la solution la plus interprétable et la moins risquée pour un dataset de petite taille.

### 2.5 Interprétabilité

**Grad-CAM (Selvaraju et al., 2017)** est la méthode de visualisation la plus utilisée pour les CNN en imagerie médicale. Elle génère une carte de chaleur en pondérant les activations de la dernière couche convolutive par les gradients de la classe cible. Ses limitations connues incluent la basse résolution spatiale et la sensibilité aux artefacts.

---

## 3. Présentation et analyse du jeu de données

### 3.1 Origine et acquisition

Les images proviennent d'examens IRM mammaires dynamiques (DCE-MRI) réalisés sur un équipement clinique. Le protocole d'acquisition comprend 8 phases temporelles (W0 à W7) : une phase pré-injection (W0) et sept phases post-injection du produit de contraste, permettant d'observer la cinétique de rehaussement des lésions.

Les fichiers DICOM originaux ont été :
1. Convertis en format JPEG pour réduire la taille de stockage.
2. Divisés en deux pour isoler le sein droit et le sein gauche sur chaque coupe.

### 3.2 Structure et nommage

**Format :** `ACR{classe}_{id}_{phase}_{index}.jpg`

Exemples :
- `ACR3_10d_W5_3.jpg` → classe ACR3, patiente 10 sein droit, phase W5, coupe 3
- `ACR2_11_W0_1.jpg` → classe ACR2, patiente 11 (côté non précisé), phase W0, coupe 1

Le suffixe latéral (`d`/`g`) est présent uniquement lorsque les deux seins d'une même patiente ont été séparés dans le dataset. L'ID numérique pur (sans suffixe) identifie la patiente de manière unique.

### 3.3 Distribution des classes

| Classe | Images | Patientes uniques | % du total |
|--------|--------|-------------------|------------|
| ACR2 | 3 574 | 17 | 28.6 % |
| ACR3 | 4 209 | 25 | 33.7 % |
| ACR4 | 2 670 | 12 | 21.4 % |
| ACR5 | 2 041 | 9 | 16.3 % |
| **Total** | **12 494** | **36** | **100 %** |

**Ratio de déséquilibre (ACR3 / ACR5) : 2.06×** — déséquilibre modéré mais significatif, ACR5 étant la classe la plus rare et cliniquement la plus critique.

### 3.4 Patientes multi-classes

22 patientes sur 36 apparaissent dans au moins deux classes ACR différentes. Ce phénomène est cliniquement cohérent : les deux seins d'une même patiente peuvent présenter des classifications différentes, ou une patiente peut avoir été suivie à différents stades évolutifs.

Cette caractéristique est critique pour le split : un split par image (ou même par sein) permettrait à des images du même examen IRM de se retrouver dans le train et le test, introduisant un data leakage.

### 3.5 Distribution des phases d'acquisition

Les 8 phases (W0–W7) sont présentes dans les 4 classes, avec un nombre d'images par phase relativement homogène. La phase W0 (pré-contraste) ne présente pas de rehaussement et est donc moins discriminante pour la classification des lésions — information utile pour l'interprétation des résultats.

### 3.6 Caractéristiques des images

| Propriété | Valeur |
|-----------|--------|
| Format | JPEG |
| Mode | Niveaux de gris (L) |
| Dimensions | 226–227 × 311 px |
| Intensité moyenne | ~25 / 255 |
| Écart-type moyen | ~30 / 255 |
| Images corrompues | 0 / 12 494 |

L'intensité moyenne très basse (~10 % de la plage dynamique) est caractéristique des images IRM converties depuis DICOM : le fond noir représente la majorité des pixels, le tissu mammaire occupant une fraction de l'image.

---

## 4. Méthodologie de préparation des données

### 4.1 Parsing des métadonnées

Chaque nom de fichier est analysé par la fonction `parse_filename()` pour extraire : classe ACR, ID patiente (numérique pur), côté (d/g/None), phase d'acquisition et indice de coupe. Ces métadonnées permettent le split au niveau patiente et le calcul des métriques par sein.

### 4.2 Stratégie de split

**Principe fondamental :** le split est réalisé par **ID patiente numérique pur**, jamais par image ni par sein. Les suffixes `d` et `g` sont retirés avant le groupement : la patiente `10` comprend à la fois `10d` et `10g`.

**Justification :** des coupes consécutives du même examen IRM présentent une forte corrélation spatiale et temporelle. Un split par image permettrait au modèle d'apprendre des caractéristiques spécifiques à un examen (artefacts, positionnement) plutôt que des caractéristiques généralisables à de nouveaux patients.

**Proportions cibles :** 70 % / 15 % / 15 %

| Ensemble | Images | Patientes |
|----------|--------|-----------|
| Train | 9 333 | ~25 |
| Validation | 1 272 | ~6 |
| Test | 1 889 | ~5 |

La stratification est tentée sur la classe dominante par patiente. Avec seulement 36 patientes, la stratification parfaite est impossible pour toutes les classes — le split bascule automatiquement en mode non stratifié si une classe n'a pas assez de représentants.

**Garanties :**
- `split.json` sauvegardé dès le premier run et réutilisé pour les trois approches.
- Assert Python vérifié à chaque chargement : intersection vide entre train, val et test.
- Graine fixée : `SEED = 42`.

### 4.3 Normalisation

La moyenne et l'écart-type des pixels sont calculés **exclusivement sur le jeu d'entraînement** (mean = 0.1032, std = 0.1486 en [0,1]), puis appliqués aux trois ensembles. Calculer ces statistiques sur l'ensemble du dataset constituerait une fuite d'information.

### 4.4 Conversion en 3 canaux

Les images sont en niveaux de gris (mode L, 1 canal). Les backbones EfficientNet-B0 pré-entraînés sur ImageNet attendent 3 canaux. La conversion est réalisée par duplication du canal unique sur les 3 canaux RGB (`Grayscale(num_output_channels=3)`), préservant l'information d'intensité sans introduire de couleur artificielle.

### 4.5 Augmentation des données

L'augmentation est appliquée **uniquement sur le jeu d'entraînement** pour éviter toute contamination de l'évaluation.

| Transformation | Paramètres | Justification |
|----------------|-----------|---------------|
| `RandomHorizontalFlip` | p = 0.5 | Un sein peut être photographié en orientation miroir |
| `RandomRotation` | ±10° | Variabilité de positionnement patient |
| `RandomAffine` | shear = 5° | Légères déformations anatomiques inter-patients |
| `ColorJitter` | brightness/contrast ±0.2 | Variabilité inter-scanner et inter-séquence |

Transformations **exclues** :
- Flip vertical : l'orientation haut/bas est anatomiquement significative en mammographie.
- Rotations > 15° : déformeraient la géométrie mammaire de façon non réaliste.
- Zoom agressif : risquerait de supprimer la région d'intérêt sur des images déjà recadrées.

### 4.6 Gestion du déséquilibre

Les poids de classes sont calculés par la formule :

```
w_i = N_total / (N_classes × N_i)
```

| Classe | Images (train) | Poids |
|--------|----------------|-------|
| ACR2 | 2 821 | 0.827 |
| ACR3 | 3 137 | 0.744 |
| ACR4 | 2 141 | 1.090 |
| ACR5 | 1 234 | 1.891 |

ACR5, classe la plus rare et la plus critique cliniquement, reçoit un poids 2.5× supérieur à ACR3. Ces poids sont intégrés dans la `CrossEntropyLoss` pour pénaliser davantage les erreurs sur les classes sous-représentées.

---

## 5. Architectures et stratégies d'entraînement

### 5.1 Approche A — CNN entraîné de zéro

**Architecture SimpleCNN :**

```
Input (3, 224, 224)
  → Conv2d(3→32, 3×3) → BN → ReLU → MaxPool(2)   [112×112]
  → Conv2d(32→64, 3×3) → BN → ReLU → MaxPool(2)  [56×56]
  → Conv2d(64→128, 3×3) → BN → ReLU → MaxPool(2) [28×28]
  → AdaptiveAvgPool(1×1)
  → Flatten → Linear(128→256) → ReLU → Dropout(0.4)
  → Linear(256→4)
```

**Paramètres entraînables : 127 524**

**Justifications des choix :**
- 3 blocs convolutifs suffisent pour des images 224×224 avec un dataset limité ; un réseau plus profond augmenterait le risque de surapprentissage.
- BatchNorm après chaque convolution stabilise l'entraînement et réduit la dépendance au taux d'apprentissage.
- AdaptiveAvgPool rend l'architecture indépendante de la taille d'entrée.
- Dropout(0.4) avant la couche finale est la principale régularisation pour ce réseau sans pré-entraînement.

### 5.2 Approche B — Transfer Learning

**Architecture : EfficientNet-B0 pré-entraîné sur ImageNet**

Le backbone (4 007 548 paramètres) est entièrement gelé. Seule la tête de classification est remplacée et entraînée :

```
EfficientNet-B0 backbone (gelé)
  → features[-1] output (1280-dim)
  → Dropout(0.3)
  → Linear(1280→4)
```

**Paramètres entraînables : 5 124** (tête uniquement)

Cette approche exploite les représentations visuelles génériques apprises sur 1.2 M d'images ImageNet. Les caractéristiques bas-niveau (détecteurs de bords, textures) se transfèrent efficacement aux images IRM même si le domaine est différent.

### 5.3 Approche C — Fine-tuning progressif

**Démarrage identique à B** (backbone gelé, même tête), puis **dégel complet du backbone à l'epoch 10**.

**Stratégie de taux d'apprentissage différentiel :**
- Epochs 1–9 : LR = 1e-4 (tête seule)
- Epoch 10+ : LR = 1e-5 (backbone + tête, réinitialisé)

Le LR très faible après dégel est essentiel : un LR trop élevé détruirait les représentations pré-entraînées par des mises à jour trop agressives. L'optimiseur est réinitialisé à l'epoch du dégel pour recommencer le schedule cosine sur la durée restante.

**Paramètres entraînables :** 5 124 (epochs 1–9) → 4 012 672 (epochs 10–30)

### 5.4 Éléments communs aux trois approches

| Élément | Configuration |
|---------|--------------|
| Loss | CrossEntropyLoss avec poids de classes |
| Optimiseur | Adam (weight_decay = 1e-4) |
| Scheduler | CosineAnnealingLR (T_max = epochs, eta_min = LR/100) |
| Critère de sélection | Meilleur macro-F1 sur la validation |
| Checkpoint | Sauvegarde de l'état du meilleur modèle |
| Traçabilité | MLflow (hyperparamètres + métriques par epoch) |

**Choix du macro-F1 comme critère de sélection :** l'accuracy est trompeuse en présence de déséquilibre de classes (un modèle qui prédit toujours ACR3 obtiendrait 33.7 % d'accuracy sans rien apprendre). Le macro-F1 traite chaque classe avec le même poids, ce qui correspond à l'objectif clinique où chaque catégorie ACR a une importance égale.

---

## 6. Configurations expérimentales

### 6.1 Environnement

| Composant | Version |
|-----------|---------|
| Python | 3.11 |
| PyTorch | 2.12.0 (CPU) |
| torchvision | 0.27.0 |
| scikit-learn | 1.5.2 |
| MLflow | 3.19.0 |
| Streamlit | 1.51.0 |
| Matériel | CPU Intel, 4 threads |

**Note :** l'entraînement est réalisé sur CPU. L'absence de GPU allonge considérablement les temps d'entraînement (~7–9 min par epoch) mais ne modifie pas les résultats.

### 6.2 Hyperparamètres

| Hyperparamètre | Approche A | Approche B | Approche C |
|----------------|-----------|-----------|-----------|
| Epochs | 30 | 30 | 30 |
| Batch size | 64 | 64 | 64 |
| LR initial | 1e-3 | 1e-4 | 1e-4 |
| LR après dégel | — | — | 1e-5 |
| Weight decay | 1e-4 | 1e-4 | 1e-4 |
| Dropout | 0.4 | 0.3 | 0.3 |
| Unfreeze epoch | — | — | 10 |
| Image size | 224×224 | 224×224 | 224×224 |

### 6.3 Reproductibilité

La graine 42 est fixée pour `numpy`, `torch` et `torch.backends.cudnn` avant chaque run. Le split est sauvegardé dans `split.json` et rechargé pour les approches B et C, garantissant que les trois modèles sont évalués sur exactement les mêmes patientes.

### 6.4 Protocole d'évaluation

- **Validation :** utilisée uniquement pour la sélection du meilleur modèle (early stopping implicite).
- **Test :** utilisé une seule fois, à la fin, après avoir fixé le modèle final. Aucune décision d'hyperparamètre n'est prise en regardant les résultats test.
- **Métriques :** accuracy, précision, rappel, F1 par classe, macro-F1, weighted-F1, matrice de confusion.
- **Granularité :** résultats rapportés à la fois **par image** (classification d'une coupe) et **par sein** (agrégation des probabilités sur toutes les coupes d'un sein, puis argmax).

---

## 7. Résultats et comparaison des modèles

> **Note :** les entraînements sont en cours au moment de la rédaction de ce rapport (CPU, ~7 min/epoch × 30 epochs × 3 approches ≈ 10h). Cette section sera complétée avec les résultats réels à l'issue des entraînements. Les résultats présentés ci-dessous reflètent les tendances observées sur les premières epochs.

### 7.1 Progression de l'entraînement — Approche A (observations partielles)

| Epoch | Train Loss | Train Acc | Train F1 | Val Loss | Val Acc | Val F1 |
|-------|-----------|-----------|----------|----------|---------|--------|
| 1 | 1.3007 | 34.5 % | 0.338 | 1.5778 | 14.1 % | 0.067 |
| 2 | 1.1974 | 43.3 % | 0.424 | 1.8662 | 16.9 % | 0.104 |
| 3 | 1.0935 | 51.7 % | 0.508 | 2.0029 | 10.7 % | 0.092 |

**Observations :**
- Le train loss diminue régulièrement : le modèle apprend.
- La val loss augmente dès l'epoch 2 : signe précoce d'overfitting, cohérent avec un CNN entraîné de zéro sur un petit dataset.
- Le val F1 reste très bas (< 0.15) sur les premières epochs : le modèle ne discrimine pas encore toutes les classes.

### 7.2 Tableau comparatif final (à compléter)

Ce tableau sera renseigné après la fin des entraînements et l'exécution de `python evaluate.py --compare`.

| Approche | Val Accuracy | Val Macro-F1 | Test Accuracy | Test Macro-F1 | Test F1 ACR5 |
|----------|-------------|-------------|--------------|--------------|-------------|
| A — CNN scratch | — | — | — | — | — |
| B — Transfer Learning | — | — | — | — | — |
| C — Fine-tuning | — | — | — | — | — |

### 7.3 Analyse anticipée des tendances attendues

Sur la base de la littérature et des observations partielles :

**Approche A** devrait présenter le macro-F1 le plus bas, avec un overfitting marqué (val loss croissante pendant que train loss décroît). Avec seulement 127 K paramètres et sans pré-entraînement, le modèle n'a pas accès à des représentations riches pour discriminer des lésions subtiles.

**Approche B** devrait surpasser significativement A sur la validation grâce aux représentations ImageNet, même en ne modifiant que la tête (5 124 paramètres). La convergence devrait être plus rapide et plus stable.

**Approche C** devrait produire les meilleures performances finales, le fine-tuning permettant d'adapter les couches profondes aux spécificités des images IRM mammaires. La clé est le LR très faible (1e-5) après dégel pour préserver les représentations pré-entraînées.

---

## 8. Interprétabilité et analyse des erreurs

### 8.1 Grad-CAM — Principe

Grad-CAM (Gradient-weighted Class Activation Mapping, Selvaraju et al. 2017) calcule l'importance de chaque carte d'activation de la dernière couche convolutive pour une prédiction donnée :

```
L_Grad-CAM = ReLU( Σ_k α_k * A_k )

où α_k = (1/Z) Σ_i Σ_j (∂y_c / ∂A_k_ij)
```

La carte résultante est upsamplée bilinéairement à la taille de l'image d'entrée et superposée en fausses couleurs.

### 8.2 Couches cibles par architecture

| Approche | Couche cible | Résolution feature map | Résolution finale (upsampled) |
|----------|-------------|----------------------|-------------------------------|
| A | `features[-3]` (Conv 64→128) | 28 × 28 | 224 × 224 |
| B, C | `features[-1]` (dernier MBConv) | 7 × 7 | 224 × 224 |

La résolution native de la feature map est un facteur limitant critique : 7×7 pour EfficientNet-B0 correspond à des zones de 32×32 pixels sur l'image originale — trop grossier pour localiser précisément une lésion de quelques millimètres.

### 8.3 Limites documentées de Grad-CAM

1. **Résolution spatiale limitée :** l'upsampling bilinéaire depuis 7×7 ou 28×28 produit des cartes floues qui ne permettent pas une localisation précise des lésions.

2. **Sensibilité aux artefacts :** sur des images IRM à faible intensité (~10 % de la plage dynamique), le modèle peut activer sur des contours du sein ou des artefacts de conversion DICOM→JPEG plutôt que sur la lésion elle-même.

3. **Dépendance à la convergence :** un modèle qui n'a pas bien convergé produira des cartes Grad-CAM non interprétables, activées de façon diffuse ou sur des zones anatomiquement non pertinentes.

4. **Pas de localisation garantie :** Grad-CAM indique où le modèle concentre son attention, pas où se trouve la lésion. La classification ACR est attribuée au sein entier et la lésion n'est pas visible sur toutes les coupes — il est donc attendu que certaines activations ne correspondent à aucune structure pathologique visible.

5. **Non causal :** une forte activation Grad-CAM sur une zone ne signifie pas que cette zone cause la prédiction, seulement qu'elle est corrélée avec la classe prédite dans les représentations apprises.

### 8.4 Analyse des confusions attendues

Les confusions les plus probables sont entre classes adjacentes dans l'échelle ACR :
- **ACR2 ↔ ACR3** : les lésions bénignes et probablement bénignes partagent des caractéristiques morphologiques proches.
- **ACR4 ↔ ACR5** : la distinction entre suspecte et fortement suspecte repose sur des critères fins (spicules, irrégularité de contour) difficiles à capturer sur des coupes 2D isolées.

La classe **ACR5** (poids le plus élevé dans la loss) devrait avoir le rappel le plus difficile à optimiser, car c'est à la fois la classe la plus rare et celle dont la distinction avec ACR4 est la plus subtile.

---

## 9. Présentation de l'application

### 9.1 Architecture de l'application

L'application Streamlit (`app.py`) est une interface de démonstration permettant de tester les modèles entraînés sur de nouvelles images. Elle est organisée en deux zones :

**Barre latérale :**
- Sélection de l'approche (A, B ou C)
- Activation/désactivation du Grad-CAM
- Description des 4 classes ACR

**Zone principale (2 colonnes) :**
- Colonne gauche : upload et aperçu de l'image
- Colonne droite : résultats de classification

### 9.2 Pipeline de prédiction

```
Image uploadée (JPEG/PNG)
  → PIL.Image.convert("L")           # forcer niveaux de gris
  → get_transforms("test", mean, std) # même pipeline que l'évaluation
  → Tensor (1, 3, 224, 224)
  → model.forward()                  # inférence
  → softmax()                        # probabilités [0,1]
  → argmax()                         # classe prédite
  → GradCAM.generate()               # carte d'activation
```

### 9.3 Fonctionnalités

| Fonctionnalité | Implémentation |
|----------------|----------------|
| Upload image | `st.file_uploader` (JPEG, PNG) |
| Sélection modèle | `st.selectbox` (A, B, C) |
| Cache modèle | `@st.cache_resource` (chargement unique par session) |
| Classe prédite | Badge coloré (vert ACR2 → rouge ACR5) |
| Probabilités | Barres de progression par classe |
| Grad-CAM | 3 panneaux : original, overlay jet, heatmap |
| Erreur checkpoint | Message d'erreur avec commande de lancement |
| Avertissement | `st.error` permanent en haut de page |

### 9.4 Avertissement non médical

L'avertissement est affiché à deux endroits stratégiques :
1. **Bannière rouge permanente** en haut de la page, visible avant toute interaction.
2. **Rappel orange** sous chaque résultat de prédiction.

Le texte précise explicitement que l'application ne constitue pas un dispositif médical, que les résultats sont expérimentaux et qu'un professionnel de santé doit être consulté pour toute décision clinique.

### 9.5 Lancement

```bash
streamlit run app.py
# → http://localhost:8501
```

---

## 10. Difficultés, limites et perspectives

### 10.1 Difficultés rencontrées

**Taille du dataset :** 36 patientes constituent un dataset très petit pour l'entraînement de réseaux de neurones profonds. La principale conséquence est un split val/test déséquilibré (quelques patientes avec beaucoup d'images peuvent dominer un ensemble) et un risque élevé d'overfitting pour l'approche A.

**Hétérogénéité des IDs patientes :** certains IDs incluent un suffixe latéral (`d`/`g`) tandis que d'autres non, nécessitant une logique de parsing robuste pour éviter de traiter `10d` et `10g` comme deux patientes différentes dans le split.

**Entraînement sur CPU :** sans GPU, chaque epoch prend ~7–9 minutes, soit environ 10 heures pour les trois approches complètes. Cela limite la capacité à tester de nombreuses configurations d'hyperparamètres.

**Encodage Windows :** les caractères Unicode dans les sorties Python (flèches `→`, accents) provoquent des erreurs d'encodage dans les logs PowerShell sous Windows avec Anaconda. Résolu en remplaçant tous les caractères non-ASCII dans le code.

### 10.2 Limites du projet

**Labelling au niveau sein :** la classe ACR est attribuée au sein entier, mais la lésion n'est visible que sur certaines coupes. Un modèle image-par-image est donc entraîné sur du bruit : beaucoup de coupes labellisées ACR5 ne contiennent aucune lésion visible. Cela plafonne théoriquement les performances atteignables.

**Données 2D vs 3D :** les IRM mammaires sont des acquisitions volumiques. L'approche par coupes 2D ignore les corrélations entre coupes consécutives. Une architecture 3D-CNN ou LSTM exploitant la dimension temporelle (phases W0–W7) et spatiale (coupes) serait plus adaptée.

**Absence de segmentation :** sans annotation de localisation des lésions, le modèle ne peut pas apprendre à détecter et localiser la pathologie, seulement à classifier le sein en entier.

**Variabilité du split :** avec seulement 36 patientes, les résultats sont sensibles à la répartition dans le split. Une validation croisée leave-one-patient-out serait statistiquement plus robuste mais coûteuse en temps de calcul.

### 10.3 Perspectives d'amélioration

**Court terme :**
- Entraîner sur GPU pour explorer davantage d'hyperparamètres (LR, Dropout, profondeur).
- Tester la Focal Loss pour mieux gérer le déséquilibre.
- Ajouter une validation croisée stratifiée par patiente.

**Moyen terme :**
- **Exploitation des séquences temporelles :** modéliser la cinétique de rehaussement W0→W7 avec un LSTM ou un Transformer temporel — c'est précisément cette information que les radiologues utilisent pour distinguer ACR4 d'ACR5.
- **Agrégation des coupes :** utiliser un modèle MIL (Multiple Instance Learning) qui apprend à identifier les coupes informatives parmi toutes les coupes d'un sein.
- **Architectures Vision Transformer (ViT) :** les modèles pré-entraînés sur de grands corpus médicaux (MedViT, BioViL) pourraient offrir de meilleures représentations que les CNN ImageNet.

**Long terme :**
- Collecter davantage de données annotées (objectif : > 200 patientes par classe).
- Intégrer des données cliniques (âge, densité mammaire, historique familial) dans un modèle multimodal.
- Validation externe sur un dataset indépendant avant toute étude clinique.

---

## 11. Conclusion et références bibliographiques

### 11.1 Conclusion

Ce projet a implémenté un pipeline complet de classification d'images IRM mammaires selon les catégories ACR2 à ACR5, en comparant trois approches de Deep Learning sur un dataset de 36 patientes (12 494 images). Les contributions principales sont :

1. **Un split strict anti-leakage par patiente**, avec assertion Python garantissant l'absence de fuite entre les ensembles, et persistance du split pour assurer la comparabilité des trois approches.

2. **Trois architectures comparables** : un CNN from scratch comme baseline, un transfer learning EfficientNet-B0 exploitant les représentations ImageNet, et un fine-tuning progressif permettant l'adaptation du backbone aux images IRM.

3. **Une gestion explicite du déséquilibre** par pondération inverse de fréquence dans la loss, avec le macro-F1 comme critère de sélection pour traiter toutes les classes à égalité.

4. **Des visualisations Grad-CAM** documentant honnêtement leurs limitations de résolution et d'interprétabilité.

5. **Une application Streamlit de démonstration** avec avertissement non médical permanent.

La principale limite du projet reste la taille du dataset : 36 patientes ne permettent pas de généraliser les conclusions au-delà de ce jeu de données. Les résultats finals (disponibles après entraînement complet) devront être interprétés dans ce contexte.

---

### 11.2 Références bibliographiques

**Deep Learning — Fondements**

1. LeCun, Y., Bengio, Y., & Hinton, G. (2015). Deep learning. *Nature*, 521(7553), 436–444.

2. Krizhevsky, A., Sutskever, I., & Hinton, G. E. (2012). ImageNet classification with deep convolutional neural networks. *Advances in Neural Information Processing Systems*, 25.

3. He, K., Zhang, X., Ren, S., & Sun, J. (2016). Deep residual learning for image recognition. *CVPR 2016*, 770–778.

4. Tan, M., & Le, Q. V. (2019). EfficientNet: Rethinking model scaling for convolutional neural networks. *ICML 2019*.

**Transfer Learning et Fine-tuning**

5. Tajbakhsh, N., et al. (2016). Convolutional neural networks for medical image analysis: Full training or fine tuning? *IEEE Transactions on Medical Imaging*, 35(5), 1299–1312.

6. Raghu, M., Zhang, C., Kleinberg, J., & Bengio, S. (2019). Transfusion: Understanding transfer learning for medical imaging. *NeurIPS 2019*.

**Classification du cancer du sein**

7. McKinney, S. M., et al. (2020). International evaluation of an AI system for breast cancer screening. *Nature*, 577, 89–94.

8. Shen, L., et al. (2021). An interpretable classifier for high-resolution breast cancer screening images utilizing weakly supervised localization. *Medical Image Analysis*, 68, 101908.

9. Antropova, N., Huynh, B. Q., & Giger, M. L. (2017). A deep feature fusion methodology for breast cancer diagnosis demonstrated on three imaging modality datasets. *Medical Physics*, 44(10), 5162–5171.

**Interprétabilité**

10. Selvaraju, R. R., et al. (2017). Grad-CAM: Visual explanations from deep networks via gradient-based localization. *ICCV 2017*, 618–626.

**Gestion du déséquilibre**

11. Lin, T. Y., Goyal, P., Girshick, R., He, K., & Dollár, P. (2017). Focal loss for dense object detection. *ICCV 2017*, 2980–2988.

**Systèmes de classification ACR**

12. American College of Radiology. (2013). *ACR BI-RADS Atlas: Breast Imaging Reporting and Data System* (5th ed.). ACR Publications.

**Outils et frameworks**

13. Paszke, A., et al. (2019). PyTorch: An imperative style, high-performance deep learning library. *NeurIPS 2019*.

14. Chen, A., et al. (2020). Developing MLflow: An open source platform for the machine learning lifecycle. *VLDB 2020*.

15. Streamlit Inc. (2024). *Streamlit: The fastest way to build and share data apps*. https://streamlit.io

---

*Rapport généré dans le cadre du projet académique de classification IRM mammaire.*
*Dernière mise à jour : Décembre 2026.*
