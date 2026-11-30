# Reconstruction de données OMNI par la méthode M-SSA

## Présentation du projet

Ce dossier contient une implémentation de la méthode **Multichannel
Singular Spectrum Analysis (M-SSA)** pour reconstruire des valeurs
manquantes dans des séries temporelles de l'environnement solaire, ainsi
qu'un notebook permettant de tester cette méthode sur les données OMNI.

Le travail s'appuie sur la méthodologie décrite dans **Kondrashov et
al. (2014)**. L'objectif du notebook est notamment de reproduire une
partie des résultats présentés dans cet article et d'évaluer la qualité
des reconstructions sur des lacunes synthétiques, dont les valeurs
originales sont connues.

La reconstruction d'une variable est réalisée conjointement avec trois
indices géomagnétiques : - AE : indice auroral, résolution horaire ; -
Kp : indice géomagnétique, résolution 3 heures ; - Dst : indice de
perturbation magnétique, résolution horaire.

Ces séries auxiliaires sont utilisées comme canaux complémentaires dans
la reconstruction M-SSA.

## Contenu du dossier

  -----------------------------------------------------------------------
  Fichier                             Description
  ----------------------------------- -----------------------------------
  `SSA_gapfill.py`                    Contient les fonctions de
                                      reconstruction M-SSA, ainsi que des
                                      fonctions d'évaluation et
                                      d'optimisation.

  `SSA_Kondrashov.ipynb`              Notebook de préparation des
                                      données, reconstruction,
                                      comparaison avec l'article,
                                      optimisation des paramètres et
                                      export pour SciQLop.
  -----------------------------------------------------------------------

## 1. Environnement nécessaire

Le code est écrit en Python. Les bibliothèques utilisées sont :

-   `numpy` : calcul matriciel et opérations numériques ;
-   `pandas` : manipulation des séries temporelles et des fichiers de
    données ;
-   `matplotlib` : visualisation des résultats.

Installation des dépendances :

``` bash
pip install numpy pandas matplotlib jupyter
```

Le notebook importe la fonction `mssa_fill` depuis `SSA_gapfill.py`. Les
deux fichiers doivent donc être placés dans le même dossier, ou le
dossier contenant `SSA_gapfill.py` doit être accessible depuis
l'environnement Python.

## 2. Données nécessaires

Le notebook utilise trois fichiers de données au format Pickle (`.pkl`).
Ils ne sont pas inclus dans ce dépôt et doivent être obtenus séparément.

  -------------------------------------------------------------------------------------------------
  Fichier                                                       Contenu
  ------------------------------------------------------------- -----------------------------------
  `omni_speasycda2_1h_19960101_20071231.pkl`                    Données OMNI originales, sans les
                                                                lacunes synthétiques ajoutées pour
                                                                le test.

  `carvedv1_omni_speasycda2_1h_19960101_20071231.pkl`           Données OMNI auxquelles des lacunes
                                                                synthétiques ont été ajoutées.

  `maskint_carvedv1_omni_speasycda2_1h_19960101_20071231.pkl`   Masque indiquant l'origine de
                                                                chaque valeur : mesurée,
                                                                naturellement manquante ou
                                                                supprimée artificiellement.
  -------------------------------------------------------------------------------------------------

Les trois jeux de données doivent être cohérents et posséder le même
index temporel.

### Signification du masque

Dans `maskint`, les valeurs sont interprétées comme suit :

  Valeur   Signification
  -------- --------------------------------------------
  `1`      Valeur mesurée
  `-1`     Valeur naturellement manquante
  `-2`     Lacune synthétique créée pour l'évaluation

Les lacunes synthétiques sont particulièrement utiles : les valeurs
originales étant conservées dans le jeu de données complet, il est
possible de comparer les valeurs reconstruites aux valeurs réelles.

### Chemin d'accès aux données

Dans la cellule d'import du notebook, adapter la variable `DATA_DIR` au
dossier contenant les trois fichiers `.pkl` :

``` python
DATA_DIR = 'chemin/vers/le/dossier/des/donnees/'
```

## 3. Fonctionnement de l'algorithme M-SSA

L'algorithme principal est implémenté dans la fonction `mssa_fill()` du
fichier `SSA_gapfill.py`.

Elle prend en entrée une matrice de séries temporelles contenant des
valeurs manquantes représentées par `NaN` et retourne une matrice
complétée.

### Paramètres principaux

  -----------------------------------------------------------------------
  Paramètre                           Description
  ----------------------------------- -----------------------------------
  `X`                                 Matrice des séries temporelles de
                                      dimension `(N, L)`, avec `N`
                                      instants et `L` variables.

  `M`                                 Longueur de la fenêtre
                                      d'encastrement (embedding window).

  `K`                                 Nombre de fonctions empiriques
                                      orthogonales (EOF) conservées pour
                                      la reconstruction.

  `tol`                               Seuil de convergence de la mise à
                                      jour des valeurs manquantes. Valeur
                                      par défaut : `0.025`.

  `max_inner`                         Nombre maximal d'itérations pour
                                      chaque valeur de `k`. Valeur par
                                      défaut : `200`.

  `verbose`                           Active ou désactive l'affichage des
                                      informations de convergence.

  `save_col`                          Indice de la variable dont
                                      l'historique de reconstruction doit
                                      être conservé. Par défaut : `None`.
  -----------------------------------------------------------------------

### Étapes de la reconstruction

1.  **Standardisation** : chaque variable est centrée et réduite à
    partir de ses valeurs disponibles.
2.  **Initialisation** : les valeurs manquantes sont initialisées à zéro
    dans l'espace standardisé, c'est-à-dire à la moyenne initiale de
    chaque variable.
3.  **Embedding** : construction de la matrice trajectoire à l'aide
    d'une fenêtre de longueur `M` (`embed()`).
4.  **Décomposition spectrale** : calcul de la matrice de covariance
    retardée, puis décomposition en valeurs propres et vecteurs propres.
5.  **Troncature** : conservation des `k` EOF associées aux plus grandes
    valeurs propres.
6.  **Reconstruction** : projection sur les EOF retenues, puis
    reconstruction des séries temporelles par moyennage diagonal
    (`diag_average()`).
7.  **Mise à jour** : seules les valeurs initialement manquantes sont
    remplacées par les estimations obtenues.
8.  **Recentrage et convergence** : les données sont recentrées et
    l'évolution des valeurs reconstruites est suivie jusqu'à ce que le
    changement RMS soit inférieur à `tol`, ou que `max_inner` soit
    atteint.

Le nombre de modes conservés augmente progressivement de `1` à `K`. La
reconstruction est ainsi affinée au fil des itérations externes.

À la fin, les données sont remises dans leurs unités d'origine et les
valeurs observées sont préservées exactement.

### Exemple d'utilisation

``` python
import numpy as np
from SSA_gapfill import mssa_fill

# X : matrice de données avec les valeurs manquantes représentées par NaN
X_reconstructed = mssa_fill(
    X,
    M=40,
    K=16,
    tol=0.025,
    verbose=True
)
```

Pour récupérer également l'historique de reconstruction d'une variable :

``` python
X_reconstructed, history = mssa_fill(
    X,
    M=40,
    K=16,
    tol=0.025,
    verbose=False,
    save_col=0
)
```

Dans ce cas, `history[k]` contient la reconstruction de la variable
sélectionnée après l'étape externe utilisant `k` EOF.

## 4. Utilisation du notebook

Le notebook `SSA_Kondrashov.ipynb` suit les étapes suivantes.

### 4.1 Import des données

Chargement des trois fichiers Pickle : - données originales (`orig`) ; -
données avec lacunes synthétiques (`carved`) ; - masque des valeurs
(`maskint`).

### 4.2 Configuration

Le dictionnaire `COLONNES` associe les noms courts utilisés dans le
notebook aux noms des variables dans les données OMNI.

Les variables considérées sont :

  Nom       Variable
  --------- ------------------------------------------------------
  `Np`      Densité de protons
  `Na/Np`   Rapport alpha/protons
  `Vsw`     Vitesse du vent solaire
  `Bz`      Composante Bz du champ magnétique en coordonnées GSM
  `By`      Composante By du champ magnétique en coordonnées GSM
  `P`       Pression dynamique

Les indices auxiliaires utilisés sont `1-h AE`, `3-h Kp*10` et
`1-h Dst`.

Le dictionnaire `PARAMS_ARTICLE` contient les couples `(M, K)` utilisés
pour les différentes variables dans l'article de Kondrashov et
al. (2014). Le seuil de convergence est défini par `TOL = 0.025`.

### 4.3 Reconstruction avec les paramètres de l'article

Chaque variable est reconstruite avec son propre couple `(M, K)`.

La pression dynamique `P` est ensuite recalculée à partir des variables
reconstruites, conformément à l'équation utilisée dans l'article :

\[ P ; (`\mathrm{nPa}`{=tex}) = 1.67 `\times 10`{=tex}\^{-6} , N_p ,
V\_{sw}\^{2} `\left`{=tex}(1 + 4
`\frac{N_\alpha}{N_p}`{=tex}`\right`{=tex}) \]

### 4.4 Évaluation des reconstructions

Les reconstructions sont comparées aux données originales uniquement aux
positions des lacunes synthétiques.

Deux métriques sont calculées :

**Corrélation (`Corr`)**

Elle mesure la similarité entre les valeurs originales et reconstruites
dans les lacunes.

**Erreur quadratique moyenne normalisée (`NRMSE`)**

\[ NRMSE =
`\frac{\sqrt{\frac{1}{n}\sum_{i=1}^{n}(y_i-\hat{y}_i)^2}}`{=tex}
{`\sigma`{=tex}\_y} \]

où `y` représente les valeurs originales, `ŷ` les valeurs reconstruites
et `σy` l'écart-type des valeurs originales évaluées.

Une corrélation élevée et une NRMSE faible indiquent une reconstruction
plus proche des données originales.

Le notebook compare notamment les résultats obtenus pour les petits
trous (durée inférieure ou égale à 3 heures) et les gros trous (durée
supérieure à 24 heures) avec les valeurs rapportées dans le tableau 2 de
l'article.

**Attention :** cette classification par durée est une simplification
utilisée dans le projet. Elle ne correspond pas exactement à la
classification de Qin et al. (2007) mentionnée dans l'article.

### 4.5 Visualisation

Le notebook produit une figure comparant : - les données originales ; -
les reconstructions M-SSA, affichées uniquement aux positions des
lacunes synthétiques ; - les indices géomagnétiques AE, Kp et Dst
utilisés comme variables auxiliaires.

La fenêtre temporelle affichée est définie par `J0` et `J1`.

La figure est enregistrée sous le nom :

``` text
figure_reconstruction_SSA.png
```

### 4.6 Optimisation des paramètres `(M, K)`

Une optimisation par grille peut être effectuée pour chaque variable.

Les grilles de valeurs sont définies dans `GRILLES`, et les variables à
optimiser sont sélectionnées dans `A_OPTIMISER`.

Pour chaque valeur de `M`, une seule exécution de `mssa_fill()` est
effectuée jusqu'à `K_haut`, en activant `save_col=0`. L'historique
permet ensuite d'évaluer les reconstructions pour chaque valeur de `K`,
sans relancer l'algorithme.

Le couple `(M, K)` retenu est celui qui minimise la NRMSE sur les
lacunes synthétiques. Il est ensuite comparé au couple indiqué dans
l'article.

**Cette étape peut nécessiter plusieurs minutes de calcul par
variable.**

## 5. Export pour SciQLop

La dernière partie du notebook prépare un fichier CSV contenant, pour
chaque variable : - les données originales (`*_original`) ; - les
données avec lacunes (`*_gappy`) ; - les données reconstruites par M-SSA
(`*_SSA`).

L'index temporel est exporté dans une colonne nommée `time`.

Le fichier généré est :

``` text
OMNI_SSA_for_SciQLop.csv
```

Le chemin de sortie est défini par `output_path` dans la dernière
cellule du notebook. Il doit être adapté à l'emplacement souhaité.

Ce fichier peut ensuite être utilisé pour visualiser et comparer les
différentes séries dans SciQLop.

## 6. Limites et précautions d'interprétation

Les résultats doivent être interprétés en tenant compte des limites
suivantes, identifiées dans le notebook :

-   **Seuil de convergence** : `TOL = 0.025` est un choix effectué dans
    le cadre du projet ; il n'est pas précisé dans les articles de
    référence et peut influencer le choix de `K`.
-   **Classification des lacunes** : les seuils de 3 h et 24 h utilisés
    pour distinguer les petits et les gros trous ne reproduisent pas
    exactement la classification de Qin et al. (2007).
-   **Jeu d'évaluation** : l'évaluation repose sur un seul jeu de
    lacunes synthétiques.
-   **Optimisation** : les paramètres optimaux sont sélectionnés et
    évalués sur les mêmes lacunes synthétiques. Les performances
    obtenues ne constituent donc pas une validation indépendante.
-   **Sensibilité des paramètres** : la surface d'erreur peut être
    relativement plate ; le minimum dépend notamment de `TOL`. Certains
    minima se situent aux limites des grilles testées et sont donc à
    interpréter avec prudence.
-   **Lissage des pics** : comme toute reconstruction de ce type, le
    M-SSA peut lisser certains pics.
-   **Valeurs négatives de Np** : le notebook signale que la
    reconstruction peut produire des valeurs négatives dans certaines
    lacunes. Elles ne sont pas corrigées afin de rester au plus proche
    de la méthode testée.

## 7. Références

-   Kondrashov et al. (2014) --- article de référence utilisé pour la
    reproduction de la méthode et la comparaison des résultats.
-   Qin et al. (2007) --- référence associée à la classification des
    lacunes mentionnée dans l'article.

Les références bibliographiques complètes (titre, revue, DOI) peuvent
être ajoutées ici à partir des articles utilisés dans le projet.
