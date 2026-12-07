
import numpy as np
import pandas as pd

def df_to_3d_array(df: pd.DataFrame) -> np.ndarray:
    """Convertit un DataFrame (n_steps, n_features) en array float32 (1, n_steps, n_features).
    Permet de convertir nos données en format compatible avec PyPOTS. 
    """
    arr_2d = df.to_numpy(dtype=np.float32)
    return np.expand_dims(arr_2d, axis=0)

def array_3d_to_df(
    arr: np.ndarray,
    ref_df: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Convertit un array 3D de forme (1, n_steps, n_features) en DataFrame (n_steps, n_features).

    Si `ref_df` est fourni et possède exactement la même forme (n_steps, n_features),
    reprend son `index` et ses `columns`.
    """
    if arr.ndim != 3 or arr.shape[0] != 1:
        raise ValueError(
            f"L'array attendu doit avoir la forme (1, n_steps, n_features), reçu {arr.shape}."
        )

    arr_2d = np.squeeze(arr, axis=0)

    if ref_df is not None and ref_df.shape == arr_2d.shape:
        return pd.DataFrame(arr_2d, index=ref_df.index, columns=ref_df.columns)

    return pd.DataFrame(arr_2d)

#%%

def train_val_division(df1, df1_carved, 
                       methode=1, methode1_mois=[11, 12]
                       ):
    """
    Sépare df1 en train / validation.

    Paramètres
    ----------
    df1 : pd.DataFrame (n_steps, n_features), index DatetimeIndex, non carvé
    df1_carved : pd.DataFrame, même index et mêmes colonnes que df1, carvé en amont
    methode : int
        1 : mois retirés du train et utilisés en validation (défaut)
        2 : (à venir) deux dernières années
        3 : (à venir) train et val identiques
    methode1_mois : list[int]
        Mois (1-12) réservés à la validation (méthode 1).

    Retourne
    -------
    df_train, df_val, df_val_ori
    """
    # --- Vérifications ---
    if not isinstance(df1.index, pd.DatetimeIndex):
        raise TypeError("L'index de df1 doit être un DatetimeIndex.")
    if not (df1.index.equals(df1_carved.index) and df1.columns.equals(df1_carved.columns)):
        raise ValueError("df1 et df1_carved doivent avoir le même index et les mêmes colonnes.")

    if methode == 1:
        mois = list(methode1_mois)
        if not all(1 <= m <= 12 for m in mois):
            raise ValueError("methode1_mois doit contenir des entiers entre 1 et 12.")

        mask_val = df1.index.month.isin(mois)

        df_train = df1.loc[~mask_val].copy()
        df_val_ori = df1.loc[mask_val].copy()
        df_val = df1_carved.loc[mask_val].copy()

    elif methode in (2, 3):
        raise NotImplementedError(f"Méthode {methode} pas encore implémentée.")
    else:
        raise ValueError("methode doit valoir 1, 2 ou 3.")

    return df_train, df_val, df_val_ori