import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
import pandas as pd

#%% fonctions utilisées dans le main

def reconstruire(nom, M, K, COLONNES, INDICES, carved, orig, tol=0.025):
    """Reconstruit une variable : 4 séries (variable avec trous + AE, Kp, Dst) passées au M-SSA.
    Retourne la série complétée (pandas Series, même index que orig)."""
    col = COLONNES[nom]
    X = pd.concat([carved[col]] + [orig[c] for c in INDICES], axis=1)
    sortie = mssa_fill(X.to_numpy(), M=M, K=K, tol=tol, verbose=False)
    return pd.Series(sortie[:, 0], index=orig.index)


def masque_synthetique(nom, maskint, COLONNES):
    """True aux points cachés par le carving pour cette variable."""
    return (maskint[COLONNES[nom]] == -2).to_numpy()


def metriques(y, yh):
    """Corrélation et RMSE normalisé par l'écart-type des vraies valeurs y."""
    corr = np.corrcoef(y, yh)[0, 1]
    nrmse = np.sqrt(np.mean((y - yh) ** 2)) / y.std()
    return corr, nrmse


def duree_des_trous(syn):
    """Pour chaque point d'un trou synthétique, durée (en heures) du trou qui le contient."""
    d = np.diff(np.r_[0, syn.astype(int), 0])
    debuts, fins = np.where(d == 1)[0], np.where(d == -1)[0]
    taille = np.zeros(len(syn))
    for a, b in zip(debuts, fins):
        taille[a:b] = b - a
    return taille

#%% autres fonctions

def embed(Z, M):
    """
    Build the trajectory matrix used in M-SSA.

    Parameters
    ----------
    Z : ndarray, shape (N, L)
        Standardized multivariate time series.
    M : int
        Embedding window length.

    Returns
    -------
    D : ndarray, shape (N-M+1, L*M)
        Trajectory matrix.
    """
    N, L = Z.shape
    return sliding_window_view(Z, M, axis=0).reshape(N - M + 1, L * M)


def diag_average(Dhat, N, L, M):
    """
    Reconstruct the multivariate time series from its trajectory matrix
    using diagonal averaging (Hankelization).
    """
    N0 = N - M + 1
    D3 = Dhat.reshape(N0, L, M)

    R = np.zeros((N, L))
    count = np.zeros(N)

    for j in range(M):
        R[j:j + N0, :] += D3[:, :, j]
        count[j:j + N0] += 1

    return R / count[:, None]

def optimiser(col, M_values, K_max, tol):
    X = pd.concat([carved[col], orig['1-h AE'], orig['3-h Kp*10'], orig['1-h Dst']], axis=1).to_numpy()
    syn = (maskint[col] == -2).to_numpy()
    y = orig[col].to_numpy()[syn]
    rows = []
    for M in M_values:
        K_top = min(K_max, 4 * M)
        _, hist = mssa_fill(X, M=M, K=K_top, tol=tol, verbose=False, save_col=0)
        for K in range(1, K_top + 1):
            yh = hist[K][syn]
            rows.append({'M': M, 'K': K,
                         'corr': np.corrcoef(y, yh)[0, 1],
                         'nrmse': np.sqrt(np.mean((y - yh)**2)) / y.std()})
    return pd.DataFrame(rows)


def mssa_fill(
    X,
    M,
    K,
    tol=0.025,
    max_inner=200,
    verbose=True,
    save_col=None
):
    """
    Fill missing values in a multivariate time series using M-SSA.

    Parameters
    ----------
    X : ndarray, shape (N, L)
        Input data. Missing values must be represented by NaN.
    M : int
        Embedding window length.
    K : int
        Number of EOFs used for the reconstruction.
    tol : float, default=0.025
        Convergence threshold.
    max_inner : int, default=200
        Maximum number of iterations for each value of k.
    verbose : bool
        Display convergence information.
    save_col : int or None
        If specified, save the reconstructed history of this column
        after each outer iteration.

    Returns
    -------
    out : ndarray, shape (N, L)
        Reconstructed time series.
    hist : dict, optional
        Reconstruction history for save_col.
    """

    X = np.asarray(X, dtype=float)

    if X.ndim != 2:
        raise ValueError("X must be a 2D array.")

    N, L = X.shape

    if not (1 <= M <= N):
        raise ValueError("M must be between 1 and N.")

    if not (1 <= K <= 4 * M):
        raise ValueError("K must be between 1 and 4*M.")

    if tol <= 0:
        raise ValueError("tol must be positive.")

    if max_inner < 1:
        raise ValueError("max_inner must be at least 1.")

    # Identify missing values
    missing = np.isnan(X)

    # Compute initial mean and standard deviation for each variable
    mean0 = np.nanmean(X, axis=0)
    std0 = np.nanstd(X, axis=0)

    if np.any(~np.isfinite(mean0)) or np.any(std0 == 0):
        raise ValueError(
            "Each variable must contain valid values and have non-zero variance."
        )

    # Standardize the data
    Z = (X - mean0) / std0

    # Initialize missing values with zero (the mean in standardized space)
    Z[missing] = 0.0

    offset = np.zeros(L)
    history = {}

    # Outer loop: progressively increase the number of EOFs
    for k in range(1, K + 1):

        converged = False

        # Inner loop: iteratively update missing values
        for iteration in range(max_inner):

            # 1. Build trajectory matrix
            D = embed(Z, M)

            # 2. Compute lag-covariance matrix
            C = D.T @ D / D.shape[0]

            # 3. Eigenvalue decomposition
            eigenvalues, eigenvectors = np.linalg.eigh(C)

            # 4. Retain the k leading EOFs
            indices = np.argsort(eigenvalues)[::-1][:k]
            E = eigenvectors[:, indices]

            # 5. Project onto the retained EOFs
            D_reconstructed = (D @ E) @ E.T

            # 6. Reconstruct the time series using diagonal averaging
            R = diag_average(D_reconstructed, N, L, M)

            # 7. Update missing values
            previous = Z[missing].copy()
            estimate = R[missing]

            rms_change = np.sqrt(
                np.mean((estimate - previous) ** 2)
            )

            Z[missing] = estimate

            # 8. Recenter the data
            mean_iteration = Z.mean(axis=0)
            Z -= mean_iteration
            offset += mean_iteration

            # 9. Check convergence
            if rms_change < tol:
                converged = True
                break

        if verbose:
            print(
                f"k = {k:2d} | iterations = {iteration + 1:3d} "
                f"| RMS change = {rms_change:.6f} "
                f"| converged = {converged}"
            )

        # Save reconstruction history if requested
        if save_col is not None:
            history[k] = (
                (Z[:, save_col] + offset[save_col])
                * std0[save_col]
                + mean0[save_col]
            )

    # Return to original units
    output = (Z + offset) * std0 + mean0

    # Preserve original observed values exactly
    output[~missing] = X[~missing]

    if save_col is not None:
        return output, history

    return output



import numpy as np

def evaluate_mssa_metrics(X_true, X_gappy, missing_mask):
    """
    Calcule la correlation des anomalies (Corr) et la RMSE normalisee 
    conformement a Kondrashov et al. (2014).
    
    Parameters:
    - X_true : ndarray (N, L), donnees d'origine completes (verite terrain)
    - X_gappy : ndarray (N, L), donnees avec les lacunes synthetiques (NaN)
    - missing_mask : ndarray booleen (N, L), True la ou les lacunes ont ete ajoutees
    """
    X_filled = mssa_fill(X_gappy, M=40, K=16, verbose=False) # Exemple avec Vsw (M=40, K=16)
    
    N, L = X_true.shape
    results = {}
    
    for j in range(L):
        # Extraction des valeurs dans les lacunes synthetiques
        mask_j = missing_mask[:, j]
        if not np.any(mask_j):
            continue
            
        true_vals = X_true[mask_j, j]
        rec_vals = X_filled[mask_j, j]
        
        # Calcul des anomalies (soustraction de la moyenne locale)
        true_anom = true_vals - np.mean(true_vals)
        rec_anom = rec_vals - np.mean(rec_vals)
        
        # 1. Correlation des anomalies (Corr)
        corr = np.corrcoef(true_anom, rec_anom)[0, 1] if np.std(true_anom) > 0 and np.std(rec_anom) > 0 else np.nan
        
        # 2. RMSE normalisee par l'ecart-type des anomalies de reference
        rmse = np.sqrt(np.mean((rec_vals - true_vals) ** 2))
        std_anom = np.std(true_anom)
        norm_rmse = rmse / std_anom if std_anom > 0 else np.nan
        
        results[j] = {
            'Correlation': corr,
            'Normalized_RMSE': norm_rmse
        }
        
    return results
