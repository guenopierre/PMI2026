"""
Fonctions utilitaires pour l'imputation du dataset OMNI avec BRITS (PyPOTS).

Convention du masque (`df_mask`) :
     1 = valeur mesurée
    -2 = valeur cachée par le carving (la vérité est connue)
    -1 = valeur manquante dans OMNI (pas de vérité)
"""
import os
import pickle

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# ----------------------------------------------------------------------------
# Chargement
# ----------------------------------------------------------------------------
def load_pickle(path):
    with open(path, "rb") as file:
        return pickle.load(file)


def save_pickle(obj, path):
    with open(path, "wb") as file:
        pickle.dump(obj, file)


# ----------------------------------------------------------------------------
# Normalisation (les NaN sont conservés : PyPOTS déduit les valeurs manquantes des NaN)
# ----------------------------------------------------------------------------
def compute_norm_stats(X_raw):
    """Moyenne et écart-type par variable, en ignorant les NaN."""
    X64 = X_raw.astype(np.float64)
    mean = np.nanmean(X64, axis=0)
    std = np.nanstd(X64, axis=0) + 1e-8
    return mean, std


def normalize(X, mean, std):
    return ((X.astype(np.float64) - mean) / std).astype(np.float32)


def denormalize(X, mean, std):
    return (X.astype(np.float64) * std + mean).astype(np.float32)


# ----------------------------------------------------------------------------
# Fenêtrage
# ----------------------------------------------------------------------------
def make_windows(X, n_steps, stride):
    """Fenêtres glissantes de forme (N, n_steps, n_features)."""
    starts = np.arange(0, X.shape[0] - n_steps + 1, stride)
    return np.stack([X[s:s + n_steps] for s in starts]).astype(np.float32)


def drop_empty(*arrays):
    """Retire les fenêtres 100 % vides (d'après le 1er tableau), de façon alignée sur tous les tableaux."""
    keep = ~np.isnan(arrays[0]).all(axis=(1, 2))
    return tuple(A[keep] for A in arrays)


def make_test_windows(X, n_steps):
    """Fenêtres sans recouvrement ; la fin est complétée par des NaN si besoin. Renvoie (fenêtres, n_pad)."""
    n_pad = (-X.shape[0]) % n_steps
    Xp = np.concatenate([X, np.full((n_pad, X.shape[1]), np.nan, dtype=np.float32)])
    return Xp.reshape(-1, n_steps, X.shape[1]), n_pad


def merge_windows(W, n_pad):
    """Opération inverse de make_test_windows."""
    X = W.reshape(-1, W.shape[2])
    return X[:X.shape[0] - n_pad]


# ----------------------------------------------------------------------------
# Carving réaliste (motifs de trous issus du masque du test)
# ----------------------------------------------------------------------------
def carve_like_test(X, pattern, offset=0):
    """Cache dans X les valeurs indiquées par le motif de trous (booléen, True = caché), en bouclant si besoin."""
    idx = (np.arange(X.shape[0]) + offset) % pattern.shape[0]
    Xc = X.copy()
    Xc[pattern[idx]] = np.nan
    return Xc


def build_train_val(X_train, pattern, n_steps, val_len=2 * 365 * 24,
                    n_carve_copies=2, stride=24, seed=0):
    """
    Sépare chronologiquement le train (les `val_len` dernières heures vont en validation),
    puis carve avec les motifs de trous du test.

    Renvoie : X_train_win, X_val_win (carvé), X_val_ori_win (non carvé).
    """
    X_tr, X_va = X_train[:-val_len], X_train[-val_len:]

    # Validation : X_ori = non carvé (NaN naturels), X = carvé
    X_val_ori_win = make_windows(X_va, n_steps, stride=n_steps)
    X_val_win = make_windows(carve_like_test(X_va, pattern, offset=0), n_steps, stride=n_steps)
    X_val_win, X_val_ori_win = drop_empty(X_val_win, X_val_ori_win)

    # Train : plusieurs copies carvées avec des décalages aléatoires du motif
    rng = np.random.default_rng(seed)
    train_wins = []
    for _ in range(n_carve_copies):
        offset = int(rng.integers(0, pattern.shape[0]))
        Xc = carve_like_test(X_tr, pattern, offset=offset)
        train_wins.append(drop_empty(make_windows(Xc, n_steps, stride=stride))[0])
    X_train_win = np.concatenate(train_wins)

    return X_train_win, X_val_win, X_val_ori_win


# ----------------------------------------------------------------------------
# Imputation
# ----------------------------------------------------------------------------
def impute(model, X, n_steps):
    """Impute un tableau 2D (T, n_features) normalisé avec un modèle PyPOTS. Seuls les NaN sont remplacés."""
    W, n_pad = make_test_windows(X, n_steps)
    imputation = model.predict({"X": W})["imputation"]
    X_imp = merge_windows(imputation, n_pad)
    return np.where(np.isnan(X), X_imp, X)


def baseline_mean(X):
    """Baseline : remplace les NaN par la moyenne (0 une fois normalisé)."""
    return np.where(np.isnan(X), 0.0, X)


def baseline_linear(X):
    """Baseline : interpolation linéaire en temps, par variable."""
    X_lin = pd.DataFrame(X).interpolate(limit_direction="both").to_numpy()
    return np.where(np.isnan(X_lin), 0.0, X_lin)


# ----------------------------------------------------------------------------
# Évaluation et analyse des résultats
# Métriques de l'article BRITS (Cao et al., NeurIPS 2018, §5.2.1) :
#     MAE = sum_i |pred_i - label_i| / N
#     MRE = sum_i |pred_i - label_i| / sum_i |label_i|
# L'article évalue sur les données d'origine (qualité de l'air) ou normalisées
# (santé, activité) : on donne donc les deux, variable par variable.
# ----------------------------------------------------------------------------
def mae_mre(pred, truth):
    """MAE et MRE (en fraction) de l'article, sur des vecteurs de même taille."""
    err = np.abs(pred - truth)
    return err.mean(), err.sum() / np.abs(truth).sum()


def gap_lengths(gap_mask):
    """
    Pour chaque case True de gap_mask (T, n_features), longueur (en pas de temps) du trou
    consécutif auquel elle appartient, calculée variable par variable. 0 ailleurs.
    """
    L = np.zeros(gap_mask.shape, dtype=int)
    for j in range(gap_mask.shape[1]):
        x = gap_mask[:, j].astype(int)
        d = np.diff(np.r_[0, x, 0])
        for a, b in zip(np.where(d == 1)[0], np.where(d == -1)[0]):
            L[a:b, j] = b - a
    return L


def evaluate(X_pred, X_truth, eval_mask, cols, mean, std):
    """
    MAE / MRE par variable, uniquement aux positions de eval_mask (trous du carving).
      - "norm."  : données normalisées (convention de l'article pour santé / activité)
      - "unités" : données d'origine (convention de l'article pour la qualité de l'air)
    La ligne GLOBAL (norm.) regroupe toutes les variables (MAE moyenne sur toutes les valeurs cachées).
    """
    rows = []
    for j, col in enumerate(cols):
        m = eval_mask[:, j]
        if m.sum() == 0:
            continue                    # ex. Dst et Kp ne sont jamais carvées
        pred, truth = X_pred[m, j], X_truth[m, j]
        mae_n, mre_n = mae_mre(pred, truth)
        mae_u, mre_u = mae_mre(pred * std[j] + mean[j], truth * std[j] + mean[j])
        rows.append({"variable": col, "n_trous": int(m.sum()),
                     "MAE (norm.)": mae_n, "MRE (norm., %)": 100 * mre_n,
                     "MAE (unités)": mae_u, "MRE (unités, %)": 100 * mre_u})
    df = pd.DataFrame(rows).set_index("variable")
    mae_g, mre_g = mae_mre(X_pred[eval_mask], X_truth[eval_mask])
    df.loc["GLOBAL (norm.)"] = [int(eval_mask.sum()), mae_g, 100 * mre_g, np.nan, np.nan]
    return df


GAP_EDGES = (1, 2, 4, 7, 13, 25, 49, 97, 169, np.inf)   # 1 h, 2-3, 4-6, 7-12, 13-24, 25-48, 49-96, 97-168, > 168 h


def _gap_labels(edges):
    labels = []
    for a, b in zip(edges[:-1], edges[1:]):
        a = int(a)
        if np.isinf(b):
            labels.append(f">{a - 1} h")
        elif b - a == 1:
            labels.append(f"{a} h")
        else:
            labels.append(f"{a}-{int(b) - 1} h")
    return labels


def analyze_results(predictions, X_truth, eval_mask, cols, mean, std, input_mask=None,
                    baseline="Moyenne", gap_edges=GAP_EDGES, plot=True):
    """
    Analyse complète des performances de plusieurs méthodes d'imputation.

    predictions : dict {nom_méthode: tableau normalisé (T, n_features)}, ex. {"BRITS": X_imp, "Moyenne": X_mean}
    eval_mask   : booléen, True aux valeurs cachées dont on connaît la vérité (masque == -2)
    input_mask  : booléen, True aux valeurs manquantes vues par le modèle (np.isnan(X_test)). Sert à
                  mesurer la longueur réelle des trous (trou caché + trou naturel adjacent). Défaut : eval_mask.
    baseline    : méthode de référence pour le gain relatif (la moyenne dans l'article)

    Renvoie un dict de DataFrames :
      - "summary"          : une ligne par méthode, MAE / MRE globales (convention de l'article : "MAE (MRE%)")
                             et gain de MAE par rapport à la baseline
      - "per_variable"     : {méthode: evaluate(...)}
      - "mae_by_variable"  : MAE (norm.) par variable et par méthode
      - "mre_by_variable"  : MRE (unités, %) par variable et par méthode
      - "by_gap_mae"       : MAE (norm.) selon la longueur du trou, par méthode (+ nombre de valeurs)
      - "by_gap_mre"       : MRE (norm., %) selon la longueur du trou, par méthode
    """
    per_variable = {name: evaluate(X_pred, X_truth, eval_mask, cols, mean, std)
                    for name, X_pred in predictions.items()}

    # --- Résumé global (format du tableau 1 de l'article)
    summary = pd.DataFrame({
        name: {"MAE (norm.)": df.loc["GLOBAL (norm.)", "MAE (norm.)"],
               "MRE (norm., %)": df.loc["GLOBAL (norm.)", "MRE (norm., %)"]}
        for name, df in per_variable.items()
    }).T
    summary["MAE (MRE%)"] = [f"{r['MAE (norm.)']:.3f} ({r['MRE (norm., %)']:.2f}%)" for _, r in summary.iterrows()]
    if baseline in summary.index:
        base = summary.loc[baseline, "MAE (norm.)"]
        summary[f"gain MAE vs {baseline} (%)"] = 100 * (base - summary["MAE (norm.)"]) / base

    mae_by_variable = pd.DataFrame({n: d["MAE (norm.)"] for n, d in per_variable.items()}).drop("GLOBAL (norm.)")
    mre_by_variable = pd.DataFrame({n: d["MRE (unités, %)"] for n, d in per_variable.items()}).drop("GLOBAL (norm.)")

    # --- Erreur selon la longueur du trou
    L = gap_lengths(eval_mask if input_mask is None else input_mask)[eval_mask]
    labels = _gap_labels(gap_edges)
    gap_bin = pd.cut(L, bins=list(gap_edges), right=False, labels=labels)
    truth = X_truth[eval_mask]
    mae_cols, mre_cols = {}, {}
    for name, X_pred in predictions.items():
        d = pd.DataFrame({"err": np.abs(X_pred[eval_mask] - truth), "abs_truth": np.abs(truth), "bin": gap_bin})
        g = d.groupby("bin", observed=False)
        mae_cols[name] = g["err"].mean()
        mre_cols[name] = 100 * g["err"].sum() / g["abs_truth"].sum()
    by_gap_mae = pd.DataFrame(mae_cols)
    by_gap_mae.insert(0, "n_valeurs", pd.Series(gap_bin).value_counts().reindex(labels).to_numpy())
    by_gap_mre = pd.DataFrame(mre_cols)

    results = {"summary": summary, "per_variable": per_variable,
               "mae_by_variable": mae_by_variable, "mre_by_variable": mre_by_variable,
               "by_gap_mae": by_gap_mae, "by_gap_mre": by_gap_mre}

    if plot:
        plot_analysis(results)
    return results


def plot_analysis(results):
    """Deux graphiques : MAE (norm.) par variable, et MAE (norm.) selon la longueur du trou."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.5))

    mv = results["mae_by_variable"]
    mv.plot.bar(ax=axes[0], width=0.8)
    axes[0].set_ylabel("MAE (normalisée)")
    axes[0].set_title("Erreur par variable")
    axes[0].tick_params(axis="x", rotation=60)

    bg = results["by_gap_mae"].drop(columns="n_valeurs")
    for name in bg.columns:
        axes[1].plot(bg.index.astype(str), bg[name], marker="o", label=name)
    axes[1].set_xlabel("Longueur du trou")
    axes[1].set_ylabel("MAE (normalisée)")
    axes[1].set_title("Erreur selon la longueur du trou")
    axes[1].legend()

    plt.tight_layout()
    plt.show()


# ----------------------------------------------------------------------------
# Visualisation
# ----------------------------------------------------------------------------
def plot_gap(var, cols, index, eval_mask, mean, std, X_truth, predictions,
             min_len=12, max_len=40, margin=36):
    """
    Trace la vérité et les prédictions (dict {nom: tableau normalisé}) autour d'un trou caché de `var`.
    Le trou choisi est le premier de longueur comprise entre min_len et max_len (sinon le plus long).
    """
    j = cols.index(var)
    x = eval_mask[:, j].astype(int)
    d = np.diff(np.r_[0, x, 0])
    starts, ends = np.where(d == 1)[0], np.where(d == -1)[0]
    lengths = ends - starts
    cand = np.where((lengths >= min_len) & (lengths <= max_len))[0]
    k = cand[0] if len(cand) else int(np.argmax(lengths))
    s, e = starts[k], ends[k]

    lo, hi = max(0, s - margin), min(len(X_truth), e + margin)
    t = index[lo:hi]

    plt.figure(figsize=(11, 4))
    plt.plot(t, denormalize(X_truth, mean, std)[lo:hi, j], "k-", label="vérité terrain")
    styles = ["r--", "b:", "g-."]
    for (name, X_pred), style in zip(predictions.items(), styles):
        plt.plot(t, denormalize(X_pred, mean, std)[lo:hi, j], style, label=name)
    plt.axvspan(index[s], index[e - 1], color="grey", alpha=0.2, label="trou (carving)")
    plt.ylabel(var)
    plt.legend()
    plt.title(f"Imputation de « {var} » sur un trou de {e - s} h")
    plt.tight_layout()
    plt.show()


# ----------------------------------------------------------------------------
# Export
# ----------------------------------------------------------------------------
def export_imputed(X_imp, index, cols, mean, std, path):
    """Dénormalise et sauvegarde le jeu imputé (DataFrame pandas) en pickle."""
    df_imputed = pd.DataFrame(denormalize(X_imp, mean, std), index=index, columns=cols)
    save_pickle(df_imputed, path)
    return df_imputed

def test():
    print("Test function called.")