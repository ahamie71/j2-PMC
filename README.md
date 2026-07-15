# PMC sur donnees structurees (J2)

Pipeline Keras applique a trois datasets reels (regression, classification
binaire, multiclassification), avec diagnostic TensorBoard, regularisation
et recherche d'hyperparametres. Chaque phase est un script `phaseN_*.py`
(avec marqueurs `# %%` pour VS Code / Jupyter) et son notebook `.ipynb`
jumeau.

| Fichier | Contenu |
|---|---|
| `phase1_pipeline_california.py` / `.ipynb` | Chargement, split, normalisation California Housing |
| `phase2_baseline_regression.py` / `.ipynb` | Baseline PMC regression California Housing |
| `phase3_tensorboard_california.py` / `.ipynb` | Diagnostic TensorBoard (normalise vs brut) |
| `phase4_pima_baseline.py` / `.ipynb` | Baseline PMC classification binaire Pima |
| `phase5_pima_regularisation.py` / `.ipynb` | L2, Dropout, Early Stopping sur Pima |
| `phase6_pima_kerastuner.py` / `.ipynb` | RandomSearch keras-tuner sur Pima |
| `phase7_wine_baseline.py` / `.ipynb` | Baseline PMC multiclass Wine Quality |
| `phase8_wine_batchnorm.py` / `.ipynb` | BatchNorm + L2 sur Wine Quality (4 configs) |
| `phase9_synthesis.py` / `.ipynb` | Tableau comparatif + pipeline personnel (digits) |

## Hypotheses posees avant de remplir le tableau (Phase 9)

Trois hypotheses formulees **avant** de lancer les entrainements de synthese :

- **(a)** Pima est le dataset qui profite le plus de la regularisation :
  c'etait le seul a montrer un ecart train/val marque au baseline
  (train_accuracy ~0.90 vs val_accuracy ~0.77 en Phase 4).
- **(b)** California Housing profite le moins de la regularisation : avec
  13k+ exemples d'entrainement pour seulement 2689 parametres, le petit PMC
  est loin de pouvoir memoriser le train set.
- **(c)** Le facteur qui explique le plus l'ecart entre datasets est la
  taille du train set relative au nombre de parametres du modele.

## Tableau comparatif cross-dataset

| Dataset | Tache | val_accuracy / val_MAE | val_loss finale | Epochs reels | Meilleur lr | Meilleure taille couche | Regularisation |
|---|---|---|---|---|---|---|---|
| California Housing | Regression | MAE = 0.3541 | 0.2818 | 100 | N/A (non tune) | 64 / 32 (fixe, non tune) | Aucune (baseline) |
| Pima Diabetes | Classification binaire | acc = 0.7642 | 0.5213 | 120 | 0.01 (keras-tuner, trial #1) | 128 / 48 (keras-tuner, trial #1) | L2 + Early Stopping |
| Wine Quality | Multiclassification | acc = 0.8398 | 0.48 | 66 | N/A (non tune, Adam par defaut) | 64 / 32 (fixe, non tune) | L2 + BatchNorm |

Valeurs issues des runs reels des scripts `phase1` a `phase9` de ce repo
(voir `logs/` pour les courbes TensorBoard completes).

## Reponses aux 3 questions de reflexion

**1. Quel hyperparametre a eu le plus d'impact ?**
Le learning rate. Le meilleur trial keras-tuner sur Pima (Phase 6) utilise
`lr=0.01`, dix fois plus eleve que le defaut Adam (0.001), et fait gagner
plusieurs points de val_accuracy par rapport au baseline non tune. A
l'inverse, sur `load_digits` (Phase 9, Partie B), le tuner a retenu le
`lr` par defaut (0.001) comme meilleur choix : **le learning rate optimal
n'est pas transferable d'un dataset a l'autre**, il faut re-tuner a chaque
fois. C'est coherent avec la section 4 du cours (le LR est le levier
"impact majeur" a tester en premier).

**2. Sur quel dataset l'ecart train/val etait-il le plus grand ?**
Pima, nettement : au baseline (Phase 4), train_accuracy montait vers
0.89-0.90 pendant que val_accuracy stagnait a 0.73-0.77. Explication : avec
seulement ~491 exemples de train pour un modele a plusieurs milliers de
parametres, c'est le ratio exemples/parametres le plus defavorable des
trois datasets. **Ca confirme l'hypothese (a)**.

**3. Quel dataset a declenche l'early stopping le plus tot ?**
Wine Quality (66 epochs reels, plafond a 200) devant Pima (120 epochs
reels, plafond a 300). California n'a pas d'Early Stopping actif dans le
script de synthese (baseline volontairement non regularise, cf. Phase 2).
Wine converge plus vite que Pima malgre un probleme a 3 classes plus
complexe que le binaire de Pima : le signal chimique du vin (11 features
continues, peu de valeurs manquantes) est plus propre que les features
medicales de Pima (zeros suspects dans Glucose/BMI/Insulin/SkinThickness,
cf. Phase 4).

**Sur les hypotheses (b) et (c) :** confirmees. California n'a jamais
montre de signe d'overfitting sur les 9 phases (val_loss et train_loss
restent proches sur toute la Phase 2/3) : le petit reseau (2689 parametres)
est en realite plus proche de l'underfitting que de l'overfitting sur 13k
exemples. Le ratio exemples/parametres explique bien l'ordre observe
Pima (pire ratio, plus de regularisation utile) > Wine > California
(meilleur ratio, quasiment pas de risque d'overfitting).

## Partie B : pipeline personnel (`sklearn.datasets.load_digits`)

Choisi comme pont direct vers les CNN de J3 (10 classes, 1797 exemples,
images 8x8 aplaties en 64 features).

- **PMC baseline** : val_accuracy max = 0.9549, **test accuracy = 0.9694**,
  arret Early Stopping a l'epoch 32. Chiffre garde de cote pour comparer
  avec un CNN demain.
- **Adam vs SGD** (40 epochs, memes hyperparametres) : Adam converge
  nettement plus vite (0.93 de val_accuracy des l'epoch 5, contre 0.75 pour
  SGD) et finit plus haut (0.9653 vs 0.9201).
- **Impact de la normalisation** : 0.9653 (avec) vs 0.9479 (sans) —
  un gain reel mais **beaucoup plus modeste que sur California Housing**
  ou l'absence de normalisation faisait exploser la loss. Explication :
  les pixels de `load_digits` sont deja bornes 0-16, alors que California
  melangeait des echelles tres heterogenes (latitude ~37 vs AveRooms ~5).
- **keras-tuner (8 trials)** : meilleure config `units_1=128`,
  `learning_rate=0.001` (le defaut Adam) — a comparer avec Pima ou le
  tuner avait choisi `lr=0.01`. Confirme la conclusion de la question 1 :
  pas de hyperparametre universel, chaque dataset a son propre optimum.
- **Adversarial (entree hors distribution)** : une entree avec tous les
  pixels a 99999 est classee "3" avec une confiance de **1.0 (100%)**.
  Signal d'alarme classique : le modele extrapole totalement au hasard
  sur une donnee jamais vue, mais l'affiche avec une assurance totale —
  aucun mecanisme dans un PMC standard ne permet de detecter ce genre
  d'entree hors distribution.

## Partie C : post-mortem rapide

1. **Qu'est-ce qui m'a surpris ?** Que le classement `bn_avant_activation`
   vs `bn_apres_activation` (Phase 8) soit reste stable sur les 5 seeds
   testees (5/5 en faveur de "avant") alors que le cours pretendait que ce
   genre de comparaison est en general instable a seed unique. Egalement
   surprenant : le meilleur learning rate ne se transfere pas du tout d'un
   dataset a l'autre (0.01 pour Pima, 0.001 pour digits).
2. **Qu'est-ce que je referais differemment ?** Lancer keras-tuner (Phase 6)
   plus tot dans le processus, avant meme la regularisation manuelle
   (Phase 5) : ca aurait evite de tester des configs L2/Dropout a la main
   sur une architecture (64/32) qui n'etait peut-etre pas la bonne taille
   pour Pima des le depart.
3. **Qu'est-ce que je n'ai pas eu le temps d'explorer ?** L'optimisation
   bayesienne (Optuna) en alternative au RandomSearch de keras-tuner, la
   classification ordinale pour Wine Quality (au lieu de l'agregation
   3-classes qui perd l'information d'ordre), et un vrai dataset personnel
   (CSV Kaggle) a la place de `load_digits` qui reste un jeu de donnees
   "jouet" tres propre.
