# Reconstitution de données d'environnement spatial (OMNI)

Projet PMI 2026 – IPSA × ONERA (sujet T-E-03)
**Imputation de données manquantes dans des séries temporelles multivariées OMNI avec des modèles de Deep Learning (BRITS, CSDI) via [PyPOTS](https://github.com/WenjieDu/PyPOTS).**

Auteurs : Justine Garrau, Pierre Guéno, Arthur Lebas, Louann Monjarret
Tuteurs : Gautier Nguyen, Antoine Brunet, Guillerme Bernoux

---

## Contexte

La base [OMNI](https://omniweb.gsfc.nasa.gov/) (NASA/SPDF) regroupe depuis 1963 les mesures du vent solaire, du champ magnétique interplanétaire (IMF), de particules énergétiques et d'indices géomagnétiques (Kp, Dst, AE…), ramenées au nez du bow shock terrestre. Malgré un pré-traitement soigné, elle contient de nombreuses **données manquantes** (codées par des valeurs aberrantes de type `999.9`, `9999.`, etc.), ce qui gêne les analyses statistiques et la prévision de météorologie de l'espace.

L'objectif de ce dépôt est de **reconstituer ces valeurs manquantes** à l'aide de modèles d'imputation par Deep Learning, et d'évaluer leur performance sur des trous synthétiques (« carved »).

Le rapport complet (physique solaire, base OMNI, état de l'art de l'imputation, choix de PyPOTS) se trouve dans `RAPPORT_PMI2026_Sujet_T-E-03.pdf`.

## Contenu du dépôt

| Fichier | Rôle |
|---|---|
| `main_ONERA.ipynb` | Notebook principal : préparation des données, entraînement, imputation et export pour **BRITS** et **CSDI** |
| `functions.py` | Fonctions utilitaires : conversions, fenêtrage, découpage train/val, métriques, export, visualisation |
| `requirements.txt` | Dépendances Python (environnement `pypots-env`) |

> Les données (fichiers `.pkl`) ne sont **pas** fournies dans le dépôt : voir la section [Données](#données).

## Installation

```bash
# Environnement conseillé (le notebook utilise un kernel nommé "pypots-env")
conda create -n pypots-env python=3.11
conda activate pypots-env

pip install -r requirements.txt
```

Principales dépendances : `pypots`, `torch`, `numpy`, `pandas`, `matplotlib`, `plotly`, `scikit-learn`, `tensorboard`, `jupyterlab`.

Le calcul se fait par défaut sur **CPU** (`device = 'cpu'`). Pour utiliser un GPU, installer une version de PyTorch compatible CUDA et passer `device = 'cuda'` dans le notebook.

## Données

Le notebook charge des DataFrames pandas sérialisés (`.pkl`) depuis `DATA_DIR`. Les séries sont **horaires** (OMNI2, résolution LRO), découpées par cycle solaire (SC) :

| Cycle | Période | Fichiers attendus | Usage |
|---|---|---|---|
| SC22 | 1984-1995 | `omni_speasycda2_1h_19840101_19951231.pkl` | chargé, non utilisé dans la suite |
| SC23 | 1996-2007 | `omni_…_19960101_20071231.pkl`, `carvedv1_…`, `maskint_carvedv1_…` | **Entraînement + validation** |
| SC24 | 2008-2019 | `omni_…_20080101_20191231.pkl`, `carvedv1_…`, `maskint_carvedv1_…`, `carvedv2_…`, `maskint_carvedv2_…` | **Test** |

Types de fichiers :

- `omni_*` : série complète de référence (vérité terrain, avec les trous naturels d'OMNI).
- `carvedv*_*` : même série à laquelle on a ajouté des **trous synthétiques** (« carving », méthode inspirée de Kondrashov) pour pouvoir mesurer l'erreur d'imputation.
- `maskint_carvedv*_*` : masque entier associé, avec la convention suivante :
  - `1` : valeur observée
  - `-1` : trou naturel (imputé)
  - `-2` : trou synthétique (la vérité est connue)

Tous les DataFrames ont un `DatetimeIndex` horaire et une colonne par paramètre OMNI.

## Utilisation

1. Ouvrir `main_ONERA.ipynb` (placé dans le même dossier que `functions.py`).
2. Modifier les chemins dans la section **« A modifier »** :
   ```python
   DATA_DIR    = "chemin/vers/les/donnees/"     # contient les .pkl
   OUTPUTS_DIR = "chemin/vers/les/resultats/"   # dossier de sortie
   ```
3. Régler les paramètres généraux et ceux du/des modèle(s) :
   ```python
   methode_train_val = 1        # 1 = mois de validation chaque année ; 2 = années entières du cycle
   val_selection     = [11, 12] # mois (méthode 1) ou rang des années (méthode 2)
   n_steps           = 168      # taille d'une fenêtre en heures (168 h = 1 semaine)
   ```
4. Exécuter les cellules dans l'ordre. Penser à **changer `brits_test_name` / `csdi_test_name`** à chaque nouvelle expérience pour ne pas écraser les résultats précédents.

## Pipeline

```
 .pkl OMNI (SC23)                         .pkl OMNI carved (SC24)
      │                                          │
      ▼                                          ▼
 train_val_division                          df_to_windows
 (méthode 1 ou 2)                                │
      │                                          │
      ▼                                          │
 df_to_windows  (fenêtres de n_steps, stride = n_steps // 2)
      │
      ▼
 Normalisation (moyenne / écart-type calculés sur le train, NaN ignorés)
      │
      ▼
 PyPOTS : BRITS / CSDI  →  fit(train, val)  →  impute(test)
      │
      ▼
 Dénormalisation  →  export (.npy, .pypots, paramètres, logs)
```

Étapes principales :

1. **Découpage train / validation** (`train_val_division`) sur SC23 :
   - *méthode 1* : on réserve certains mois (ex. novembre et décembre) de chaque année pour la validation ;
   - *méthode 2* : on réserve des années entières du cycle (ex. années 5 et 11, proches du maximum et du minimum solaires).
2. **Fenêtrage** (`df_to_windows`) : séries découpées en fenêtres de `n_steps` heures avec un recouvrement de 50 % (`stride = n_steps // 2`), afin d'éviter de couper une fenêtre en pleine tempête ou phase de transition.
3. **Normalisation** (`normaliser` / `denormaliser`) : statistiques calculées **uniquement sur le jeu d'entraînement**, puis appliquées à tous les jeux.
4. **Format PyPOTS** : `train_set = {"X"}`, `val_set = {"X", "X_ori"}`, `test_set = {"X"}`. Le masque d'évaluation `indicating_mask` désigne les valeurs présentes dans la référence mais retirées dans l'entrée (trous synthétiques).
5. **Entraînement** puis **imputation** sur SC24, avec mesure des durées d'entraînement et d'imputation.
6. **Export** : modèle sauvegardé (`.pypots`), imputation normalisée et dénormalisée (`.npy`), hyperparamètres et durées (`parametres.txt`), logs d'entraînement (`*_training_outputs.log`) et fichiers TensorBoard.

## Modèles

| Modèle | Famille | Particularités |
|---|---|---|
| **BRITS** | RNN bidirectionnel (prédictif / déterministe) | Traite les valeurs manquantes comme des variables du RNN et lit la série dans les deux sens |
| **CSDI** | Modèle de diffusion (génératif / stochastique) | Conditionné sur les données observées ; `n_sampling_times` tirages par trou pour estimer l'incertitude |

Les hyperparamètres sont déclarés en tête du notebook (préfixes `brits_` et `csdi_`) avec la description officielle de PyPOTS en commentaire. Les valeurs par défaut du notebook (ex. `brits_epochs = 2`) sont des valeurs de **test rapide** : les augmenter pour un vrai entraînement.

Pour suivre l'entraînement :

```bash
tensorboard --logdir "chemin/vers/OUTPUTS_DIR/brits_v1"
```

## Référence des fonctions (`functions.py`)

**Normalisation et conversion**

- `normaliser(X, mu, sigma)` / `denormaliser(X, mu, sigma)`
- `df_to_3d_array(df)` / `array_3d_to_df(arr, ref_df)` : DataFrame ↔ array `(1, n_steps, n_features)`
- `rec_vers_array(rec, features)` : dictionnaire `{paramètre: {datetime: valeur}}` → array 3D (sortie SSA)

**Fenêtrage et découpage**

- `df_to_windows(df, n_steps, stride, max_missing_ratio)` : DataFrame → fenêtres `(n_windows, n_steps, n_features)`, avec filtrage optionnel des fenêtres trop vides
- `windows_to_3d_array(windows, stride, total_length)` : reconstruction de la série complète (moyenne dans les zones de recouvrement, NaN ignorés)
- `train_val_division(df1, df1_carved, methode, ...)` : retourne `df_train, df_val, df_val_ori`
- `split_contiguous(df, freq)` : découpe en segments sans saut temporel, pour qu'aucune fenêtre ne chevauche un trou créé par le retrait de mois/années

**Évaluation**

- `metrics(imputation, test_X_ori, indicating_mask, df_test)` : MAE, MSE, MRE, RMSE **par variable**, calculés uniquement sur les valeurs masquées (via `pypots.nn.functional`), avec le nombre de points évalués (`n_masked`)

**Export et visualisation**

- `export(imputation, df_test, df_test_ori, df_mask_test, IMPUT_DIR, name)` : écrit `.npy`, `.pkl`, `.csv` et un fichier **JSON par paramètre** (observé, imputé, vérité, liens de continuité) compatible SciQLop ; retourne le DataFrame imputé
- `plot_html_imputation(...)` : HTML interactif Plotly, un graphe par paramètre (bleu : observé, rouge : imputation, vert : vérité synthétique)
- `plot_timeseries_json(json_path, start, end, ...)` : trace un JSON exporté avec Matplotlib
- `ouvrir_html(chemin)` : ouvre le HTML dans le navigateur

### Exemple de post-traitement

Le notebook s'arrête à la sauvegarde des `.npy` ; pour évaluer et visualiser :

```python
from functions import (windows_to_3d_array, array_3d_to_df, metrics,
                       export, plot_html_imputation, ouvrir_html)

T = len(df_test)

# 1. Fenêtres → série continue (1, T, F)
imput_3d   = windows_to_3d_array(imputation_brits, stride=stride, total_length=T)
test_ori_3d = windows_to_3d_array(test_X_ori, stride=stride, total_length=T)
mask_3d    = windows_to_3d_array(indicating_mask.astype(float), stride=stride, total_length=T)

# 2. Métriques par variable (sur les trous synthétiques)
df_metrics = metrics(imput_3d, test_ori_3d, (mask_3d > 0).astype(float), df_test)
print(df_metrics)

# 3. Export + visualisation
df_imput = export(imput_3d, df_test, df_test_ori, df_mask_test, OUTPUTS_DIR, name="imputed_brits_v1")
html = plot_html_imputation(df_test, df_test_ori, df_imput, df_mask_test,
                            output_html=OUTPUTS_DIR + "imputation.html")
ouvrir_html(html)
```

> Cet exemple est indicatif : adapter les noms de variables et vérifier les formes des tableaux avant exécution.

## Structure des sorties

```
OUTPUTS_DIR/
└── brits_v1/
    ├── brits_v1_training_outputs.log   # logs PyPOTS
    ├── <horodatage>/                   # checkpoints + tensorboard (créés par PyPOTS)
    ├── brits_v1.pypots                 # modèle sauvegardé
    ├── imputation_norm.npy             # imputation (espace normalisé)
    ├── imputation.npy                  # imputation (unités physiques)
    └── parametres.txt                  # hyperparamètres + durées
```

Même structure pour `csdi_v1/`.

## Points d'attention

- **Chemins en dur** : `DATA_DIR` et `OUTPUTS_DIR` pointent vers un chemin local Windows ; à adapter.
- **Évaluation** : l'erreur n'est pertinente que sur les trous synthétiques (`indicating_mask`) ; les trous naturels d'OMNI n'ont pas de vérité terrain.
- **Événements extrêmes** : une bonne MAE/RMSE moyenne peut masquer un biais sur les tempêtes solaires et géomagnétiques ; il est recommandé de combiner plusieurs métriques (erreur, corrélation, biais) et d'inspecter visuellement ces périodes.
- **CSDI** est nettement plus coûteux en calcul que BRITS (100 époques et 50 pas de diffusion par défaut) : un GPU est recommandé.
- **`parametres.txt` (CSDI)** : la clé `n_diffusion_steps` y est écrite avec la valeur de `csdi_target_strategy` au lieu de `csdi_n_diffusion_steps` (coquille dans la cellule d'export) ; à corriger dans le notebook.
- Seul `SC23` sert à l'apprentissage, `SC24` au test ; `SC22` est chargé mais inutilisé, et `carvedv2` n'est pas encore exploité dans le notebook.

## Références

- Du et al. (2025), *PyPOTS: A Python Toolkit for Machine Learning on Partially-Observed Time Series*, arXiv:2305.18811
- Wang et al. (2025), *Deep Learning for Multivariate Time Series Imputation: A Survey*, arXiv:2402.04059
- Adhikari et al. (2023), *A Comprehensive Survey on Imputation of Missing Data in Internet of Things*, ACM Computing Surveys
- King & Papitashvili, *OMNI 2 data set documentation*, NASA/GSFC SPDF – <https://omniweb.gsfc.nasa.gov/>

## Licence

À préciser (projet pédagogique IPSA / ONERA).
