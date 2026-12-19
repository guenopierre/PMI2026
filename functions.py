import os
import json
import re
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import matplotlib.dates as mdates
import webbrowser

#%% conversion 


def normaliser(X, mu, sigma):
    return (X - mu) / sigma         

def denormaliser(X, mu, sigma):
    return X * sigma + mu


#pour convertir le dictionnaire rec de la SSA en imputation (numpy 3D-array)
def rec_vers_array(rec: dict, features: list[str] | None = None) -> np.ndarray:
    """
    Convertit `rec` (dict {parametre: {datetime: valeur}}) en array de forme (1, n_steps, n_features).
    """
    if features is None:
        features = list(rec.keys())

    # On récupère et trie l'ensemble des timestamps (steps) présents dans les features
    steps = sorted({dt for feat in features for dt in rec[feat].keys()})

    # Matrice de forme (n_steps, n_features)
    matrice = np.array(
        [[rec[feat].get(dt, np.nan) for feat in features] for dt in steps],
        dtype=float,
    )

    # Ajoute la dimension batch -> (1, n_steps, n_features)
    return np.expand_dims(matrice, axis=0)

def windows_to_3d_array(
    windows: np.ndarray,
    stride: int | None = None,
    total_length: int | None = None,
) -> np.ndarray:
    """Reconstruit une série (1, T, n_features) à partir de fenêtres (n_windows, n_steps, n_features).

    stride       : le MÊME stride que celui utilisé dans df_to_windows (défaut = n_steps)
    total_length : longueur T de la série d'origine. Si elle est supérieure à la zone couverte
                   par les fenêtres (fin de série ignorée), le reste est complété par NaN.
                   Si None, on garde uniquement la zone couverte.

    Dans les zones de recouvrement, les valeurs sont moyennées (les NaN sont ignorés).
    """
    n_windows, n_steps, n_features = windows.shape
    stride = stride or n_steps

    covered = (n_windows - 1) * stride + n_steps          # longueur couverte par les fenêtres
    sums = np.zeros((covered, n_features), dtype=np.float64)
    counts = np.zeros((covered, n_features), dtype=np.int32)

    for i in range(n_windows):
        sl = slice(i * stride, i * stride + n_steps)
        w = windows[i]
        valid = ~np.isnan(w)
        sums[sl] += np.where(valid, w, 0.0)
        counts[sl] += valid

    with np.errstate(invalid="ignore", divide="ignore"):
        series = np.where(counts > 0, sums / counts, np.nan)   # (covered, F)

    if total_length is not None:
        if total_length > covered:                         # on complète la fin avec des NaN
            pad = np.full((total_length - covered, n_features), np.nan)
            series = np.vstack([series, pad])
        else:                                              # ou on tronque
            series = series[:total_length]

    return series[np.newaxis].astype(np.float32)          # (1, T, F)




def _runs(bool_arr):
    """Renvoie les (debut, fin_incluse) des suites contiguës de True."""
    runs, start = [], None
    for i, v in enumerate(bool_arr):
        if v and start is None:
            start = i
        elif not v and start is not None:
            runs.append((start, i - 1))
            start = None
    if start is not None:
        runs.append((start, len(bool_arr) - 1))
    return runs


def _iso(index):
    idx = index if isinstance(index, pd.DatetimeIndex) else pd.to_datetime(index)
    return idx.strftime("%Y-%m-%dT%H:%M:%S").tolist()


def _serie(label, color, marker, line_style, times, values, select):
    """Une série = liste de segments ; un trait n'est tracé qu'au sein d'un segment."""
    segments = []
    for a, b in _runs(select):
        segments.append({
            "t": times[a:b + 1],
            "y": [None if np.isnan(v) else float(v) for v in values[a:b + 1]],
        })
    return {
        "label": label,
        "color": color,
        "marker": marker,        # None, "cross", "circle"
        "line": line_style,      # "smooth" ou "straight"
        "segments": segments,    # relier les points seulement dans un segment
    }


def _liens_continuite(label, color, times, values, mask):
    """Traits de raccord bleu -> vert (avant chaque suite synthétique) et
    vert -> bleu (après). Un raccord n'existe que si le voisin est observé (mask == 1)."""
    n = len(mask)
    segments = []
    for a, b in _runs(mask == -2):
        # fin de la courbe bleue -> début de la verte
        if a - 1 >= 0 and mask[a - 1] == 1:
            segments.append({
                "t": times[a - 1:a + 1],
                "y": [None if np.isnan(v) else float(v) for v in values[a - 1:a + 1]],
            })
        # fin de la verte -> début de la bleue
        if b + 1 < n and mask[b + 1] == 1:
            segments.append({
                "t": times[b:b + 2],
                "y": [None if np.isnan(v) else float(v) for v in values[b:b + 2]],
            })
    return {
        "label": label,
        "color": color,
        "marker": None,      # trait seul, pas de rond sur le point observé
        "line": "straight",
        "segments": segments,
    }
    
def _liens_continuite_rouge(label, color, times, carved, imput, mask):
    """Traits de raccord bleu -> rouge (avant chaque suite de trous imputés)
    et rouge -> bleu (après). Un raccord n'existe que si le voisin est observé (mask == 1).
    Le point observé prend la valeur de df_test, le point imputé celle de df_imputation."""
    n = len(mask)

    def _f(v):
        return None if np.isnan(v) else float(v)

    segments = []
    for a, b in _runs(np.isin(mask, (-1, -2))):
        # fin de la courbe bleue -> début de la rouge
        if a - 1 >= 0 and mask[a - 1] == 1:
            segments.append({
                "t": [times[a - 1], times[a]],
                "y": [_f(carved[a - 1]), _f(imput[a])],
            })
        # fin de la rouge -> début de la bleue
        if b + 1 < n and mask[b + 1] == 1:
            segments.append({
                "t": [times[b], times[b + 1]],
                "y": [_f(imput[b]), _f(carved[b + 1])],
            })
    return {
        "label": label,
        "color": color,
        "marker": None,      # trait seul, pas de croix sur le point observé
        "line": "straight",
        "segments": segments,
    }

def export(imputation, df_test, df_test_ori, df_mask_test, IMPUT_DIR,
           name="imputed_brits_omni_speasycda2_1h_19960101_20071231"):
    # 1. Dossier de sortie
    out_dir = os.path.join(IMPUT_DIR, name)
    os.makedirs(out_dir, exist_ok=True)
    base = os.path.join(out_dir, name)

    # 2. Sauvegardes
    # 2.1 NumPy
    np.save(base + ".npy", imputation)

    # 2.2 Pickle (DataFrame)
    df_imputation = array_3d_to_df(imputation, df_test)
    df_imputation.to_pickle(base + ".pkl")

    # 2.3 CSV
    df_imputation.to_csv(base + ".csv", index=True)

    # 2.4 JSON SciQLop : un fichier par colonne
    times = _iso(df_test.index)
    for col in df_test.columns:
        mask = df_mask_test[col].to_numpy()
        carved = df_test[col].to_numpy(dtype=float)
        imput = df_imputation[col].to_numpy(dtype=float)
        orig = df_test_ori[col].to_numpy(dtype=float)

        observed = mask == 1             # donnée observée -> bleu
        imputed = np.isin(mask, (-1, -2))  # trou imputé (naturel ou synthétique) -> rouge
        synthetic = mask == -2           # trou synthétique -> vert (valeur originale)

        payload = {
            "parameter": str(col),
            "series": [
                _serie("carved (df_test)", "blue", None, "smooth",
                       times, carved, observed),
                _serie("imputed", "red", "cross", "straight",
                       times, imput, imputed),
                _serie("original (synthetic gaps)", "green", "circle", "straight",
                       times, orig, synthetic),
                _liens_continuite("continuity links (blue/green)", "green",
                                  times, orig, mask),
                _liens_continuite_rouge("continuity links (blue/red)", "red",
                                        times, carved, imput, mask),
            ],
        }

        safe_col = re.sub(r"[^\w.\-]+", "_", str(col))
        with open(f"{base}_{safe_col}.json", "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False)

    return df_imputation



def _runs(bool_arr):
    """Renvoie les (debut, fin_incluse) des suites contiguës de True."""
    runs, start = [], None
    for i, v in enumerate(bool_arr):
        if v and start is None:
            start = i
        elif not v and start is not None:
            runs.append((start, i - 1))
            start = None
    if start is not None:
        runs.append((start, len(bool_arr) - 1))
    return runs


def _series_arrays(carved, imput, orig, mask):
    """Cinq tableaux de même longueur, NaN partout où la série ne doit rien afficher."""
    n = len(mask)
    nan = np.full(n, np.nan)
    gap = np.isin(mask, (-1, -2))

    s = {
        "carved": np.where(mask == 1, carved, nan),    # bleu
        "imputed": np.where(gap, imput, nan),          # rouge (croix)
        "original": np.where(mask == -2, orig, nan),   # vert (ronds)
    }

    lg, lr = nan.copy(), nan.copy()
    for a, b in _runs(mask == -2):                     # raccords bleu/vert
        if a - 1 >= 0 and mask[a - 1] == 1:
            lg[a - 1], lg[a] = orig[a - 1], orig[a]
        if b + 1 < n and mask[b + 1] == 1:
            lg[b], lg[b + 1] = orig[b], orig[b + 1]
    for a, b in _runs(gap):                            # raccords bleu/rouge
        if a - 1 >= 0 and mask[a - 1] == 1:
            lr[a - 1], lr[a] = carved[a - 1], imput[a]
        if b + 1 < n and mask[b + 1] == 1:
            lr[b], lr[b + 1] = imput[b], carved[b + 1]
    s["link_green"], s["link_red"] = lg, lr
    return s

BLUE, RED, GREEN = "#1f77b4", "#d62728", "#2ca02c"


def plot_html_imputation(df_test, df_test_ori, df_imputation, df_mask_test,
                    output_html="imputation.html", columns=None,
                    start=None, stop=None, row_height=170, smooth=False):
    """
    Sauvegarde un HTML interactif : un graphe par paramètre, empilés, axe x commun.
      bleu  : données observées (df_test)
      rouge : imputation (croix)
      vert  : vérité (ronds) aux trous synthétiques
    Renvoie le chemin absolu du fichier HTML.
    """
    cols = list(columns) if columns is not None else list(df_test.columns)
    n = len(cols)
    idx = pd.to_datetime(df_test.index)

    fig = make_subplots(
        rows=n, cols=1, shared_xaxes=True,
        vertical_spacing=min(0.03, 0.5 / max(n - 1, 1)),
    )

    #Trace = go.Scatter if smooth else go.Scattergl
    #blue_line = dict(color=BLUE, width=1.2,({"shape": "spline", "smoothing": 0.6} if smooth else {}))

    for r, col in enumerate(cols, start=1):
        s = _series_arrays(df_test[col].to_numpy(float),
                           df_imputation[col].to_numpy(float),
                           df_test_ori[col].to_numpy(float),
                           df_mask_test[col].to_numpy())
        first = (r == 1)  # légende affichée une seule fois

        # raccords (traits lissés, sans marqueurs)
        fig.add_trace(go.Scatter(
            x=idx, y=s["link_green"], mode="lines", connectgaps=False,
            line=dict(color=GREEN, width=1.2, shape="spline", smoothing=0.6),
            legendgroup="orig", showlegend=False, hoverinfo="skip"),
            row=r, col=1)
        fig.add_trace(go.Scatter(
            x=idx, y=s["link_red"], mode="lines", connectgaps=False,
            line=dict(color=RED, width=1.2, shape="spline", smoothing=0.6),
            legendgroup="imp", showlegend=False, hoverinfo="skip"),
            row=r, col=1)
        
        # bleu :
        fig.add_trace(go.Scatter(
        x=idx, y=s["carved"], mode="lines", connectgaps=False,
        line=dict(color=BLUE, width=1.2, shape="spline", smoothing=0.6),
        name="Observé", legendgroup="obs",
        showlegend=first), row=r, col=1)

        # vert : vérité, courbe lisse sans ronds
        fig.add_trace(go.Scatter(
            x=idx, y=s["original"], mode="lines", connectgaps=False,
            line=dict(color=GREEN, width=1.2, shape="spline", smoothing=0.6),
            name="Vérité (synthétique)", legendgroup="orig",
            showlegend=first), row=r, col=1)

        # rouge : imputation, courbe lisse sans croix
        fig.add_trace(go.Scatter(
            x=idx, y=s["imputed"], mode="lines", connectgaps=False,
            line=dict(color=RED, width=1.2, shape="spline", smoothing=0.6),
            name="Imputation", legendgroup="imp",
            showlegend=first), row=r, col=1)

        fig.update_yaxes(title_text=str(col), title_font_size=10,
                         row=r, col=1)

    t0 = pd.Timestamp(start) if start is not None else idx[0]
    t1 = pd.Timestamp(stop) if stop is not None else t0 + pd.Timedelta(days=30)

    fig.update_xaxes(matches="x", showspikes=True, spikemode="across",
                     spikesnap="cursor", spikethickness=1)
    fig.update_xaxes(range=[t0, t1])
    fig.update_xaxes(
        rangeselector=dict(buttons=[
            dict(count=1, label="1 j", step="day", stepmode="backward"),
            dict(count=7, label="1 sem", step="day", stepmode="backward"),
            dict(count=1, label="1 mois", step="month", stepmode="backward"),
            dict(count=1, label="1 an", step="year", stepmode="backward"),
            dict(step="all", label="Tout"),
        ]), row=1, col=1)
    fig.update_xaxes(rangeslider=dict(visible=True, thickness=0.04),
                     row=n, col=1)

    fig.update_layout(
        height=n * row_height + 180,
        hovermode="x", dragmode="pan",
        legend=dict(orientation="h", y=1.0, yanchor="bottom"),
        margin=dict(l=70, r=20, t=60, b=40),
        template="plotly_white",
    )

    out_dir = os.path.dirname(os.path.abspath(output_html))
    os.makedirs(out_dir, exist_ok=True)
    fig.write_html(output_html, config={"scrollZoom": True})
    return os.path.abspath(output_html)



MARKER_MAP = {
    "cross": "+",
    "plus": "+",
    "x": "x",
    "circle": "o",
    "square": "s",
    "diamond": "D",
    "triangle": "^",
    "none": None,
}


def plot_timeseries_json(
    json_path: str | Path,
    start: str | pd.Timestamp | None = None,
    end: str | pd.Timestamp | None = None,
    figsize: tuple[int, int] = (12, 5),
    save_path: str | Path | None = None,
    show: bool = True,
) -> tuple[plt.Figure, plt.Axes]:
    """Charge un JSON de série temporelle segmentée et l'affiche, avec zoom optionnel."""
    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    parameter = data.get("parameter", "Série temporelle")
    series_list = data.get("series", [])

    start_ts = pd.Timestamp(start) if start is not None else None
    end_ts = pd.Timestamp(end) if end is not None else None

    # Normalisation UTC si les timestamps du JSON sont timezone-aware
    if start_ts is not None and start_ts.tzinfo is None:
        start_ts = start_ts.tz_localize("UTC")
    if end_ts is not None and end_ts.tzinfo is None:
        end_ts = end_ts.tz_localize("UTC")

    fig, ax = plt.subplots(figsize=figsize)

    for idx, serie in enumerate(series_list):
        label = serie.get("label") or f"Série {idx + 1}"
        color = serie.get("color") or None
        raw_marker = serie.get("marker")
        if isinstance(raw_marker, str):
            marker = MARKER_MAP.get(raw_marker.lower(), raw_marker)
        else:
            marker = raw_marker or None

        segments = serie.get("segments", [])
        label_used = False

        for seg in segments:
            t_raw = seg.get("t", [])
            y_vals = seg.get("y", [])
            if not t_raw or not y_vals:
                continue

            t_dt = pd.to_datetime(t_raw, utc=True)
            s = pd.Series(y_vals, index=t_dt)

            if start_ts is not None:
                s = s[s.index >= start_ts]
            if end_ts is not None:
                s = s[s.index <= end_ts]

            if s.empty:
                continue

            ax.plot(
                s.index,
                s.values,
                label=label if not label_used else "_nolegend_",
                color=color,
                marker=marker,
                linewidth=1.5,
            )
            label_used = True

    title = parameter
    if start_ts is not None or end_ts is not None:
        bornes = f"{start_ts.strftime('%Y-%m-%d') if start_ts else '...'} → {end_ts.strftime('%Y-%m-%d') if end_ts else '...'}"
        title = f"{parameter} ({bornes})"

    ax.set_title(title)
    ax.set_xlabel("Temps (UTC)")
    ax.set_ylabel(parameter)
    ax.grid(True, linestyle="--", alpha=0.4)

    if start_ts is not None and end_ts is not None:
        ax.set_xlim(start_ts, end_ts)

    if any(s.get("label") for s in series_list):
        ax.legend()

    locator = mdates.AutoDateLocator()
    ax.xaxis.set_major_locator(locator)
    ax.xaxis.set_major_formatter(mdates.ConciseDateFormatter(locator))
    fig.autofmt_xdate()
    fig.tight_layout()

    if save_path is not None:
        fig.savefig(save_path, dpi=300)

    if show:
        plt.show()

    return fig, ax


def ouvrir_html(chemin="imputation.html"):
    p = Path(chemin).expanduser().resolve()
    if not p.is_file():
        raise FileNotFoundError(f"Fichier introuvable : {p}")
    webbrowser.open(p.as_uri())   # ouvre dans le navigateur par défaut
    return p

def metrics(imputation, test_X_ori, indicating_mask, df_test):
    from pypots.nn.functional import calc_mae, calc_mre, calc_mse, calc_rmse
    targets = np.nan_to_num(test_X_ori) #convention pyPOTS pour ne pas causer d'erreurs lors du calcul des métriques
    feature_names = df_test.columns
    rows = []
    for j, name in enumerate(feature_names):
        pred_j = imputation[:, :, j]
        target_j = targets[:, :, j]
        mask_j = indicating_mask[:, :, j]

        # Sécurité au cas où une variable n'aurait aucune valeur masquée dans indicating_mask
        if np.sum(mask_j) == 0:
            mae_j, mse_j, mre_j, rmse_j = np.nan, np.nan, np.nan, np.nan
        else:
            mae_j = calc_mae(pred_j, target_j, mask_j)
            mse_j = calc_mse(pred_j, target_j, mask_j)
            mre_j = calc_mre(pred_j, target_j, mask_j)
            rmse_j = calc_rmse(pred_j, target_j, mask_j)

        rows.append({
            "variable": name,
            "mae": mae_j,
            "mse": mse_j,
            "mre": mre_j,
            "rmse": rmse_j,
            "n_masked": int(np.sum(mask_j)),
        })

    df_metrics = pd.DataFrame(rows)
    return df_metrics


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
    """Convertit un array 3D de forme (n_samples, n_steps, n_features) en DataFrame.

    - Si `n_samples == 1` : retourne un DataFrame de forme (n_steps, n_features).
      Si `ref_df` est fourni et possède exactement la même forme (n_steps, n_features),
      reprend son `index` et ses `columns`.
    - Si `n_samples > 1` : retourne un DataFrame de forme
      (n_samples * n_steps, n_features) indexé par un `MultiIndex`
      `("sample", "step")`. Si `ref_df` est fourni et que son nombre de colonnes
      correspond à `n_features`, reprend `ref_df.columns`.
    """
    if arr.ndim != 3 or arr.shape[0] < 1:
        raise ValueError(
            f"L'array attendu doit avoir la forme (n_samples, n_steps, n_features) "
            f"avec n_samples >= 1, reçu {arr.shape}."
        )

    n_samples, n_steps, n_features = arr.shape
    cols = (
        ref_df.columns
        if ref_df is not None and len(ref_df.columns) == n_features
        else None
    )

    if n_samples == 1:
        arr_2d = np.squeeze(arr, axis=0)
        if ref_df is not None and ref_df.shape == arr_2d.shape:
            return pd.DataFrame(arr_2d, index=ref_df.index, columns=ref_df.columns)
        return pd.DataFrame(arr_2d, columns=cols)

    arr_2d = arr.reshape(n_samples * n_steps, n_features)
    index = pd.MultiIndex.from_product(
        [range(n_samples), range(n_steps)],
        names=["sample", "step"],
    )
    return pd.DataFrame(arr_2d, index=index, columns=cols)

from numpy.lib.stride_tricks import sliding_window_view

def df_to_windows(
    df: pd.DataFrame,
    n_steps: int,
    stride: int | None = None,
    max_missing_ratio: float | None = None,
) -> np.ndarray:
    """Convertit un DataFrame (T, n_features) en fenêtres (n_windows, n_steps, n_features), float32.

    n_steps           : longueur d'une fenêtre (en pas de temps, ici des heures)
    stride            : décalage entre deux fenêtres (défaut = n_steps, sans recouvrement ;
                        stride < n_steps -> fenêtres recouvrantes)
    max_missing_ratio : si renseigné (ex. 0.8), écarte les fenêtres dont la part de NaN dépasse ce seuil
    """
    stride = stride or n_steps
    arr = df.to_numpy(dtype=np.float32)                      # (T, F)
    if arr.shape[0] < n_steps:
        raise ValueError(f"Série trop courte ({arr.shape[0]}) pour n_steps={n_steps}")

    # sliding_window_view -> (T - n_steps + 1, F, n_steps) ; on remet (N, n_steps, F)
    windows = sliding_window_view(arr, window_shape=n_steps, axis=0)
    windows = windows.transpose(0, 2, 1)[::stride]
    windows = np.ascontiguousarray(windows)                  # copie, indispensable pour PyTorch

    if max_missing_ratio is not None:
        ratio = np.isnan(windows).mean(axis=(1, 2))
        windows = windows[ratio <= max_missing_ratio]

    return windows

def windows_to_df(
    windows: np.ndarray,
    n_stride: int | None = None,
    ref_df: pd.DataFrame | None = None,
    total_length: int | None = None,
) -> pd.DataFrame:
    """Reconstruit un DataFrame à partir de fenêtres (n_windows, n_steps, n_features).

    Utilise `windows_to_3d_array` avec `stride=n_stride` (défaut = `n_steps` dans
    `windows_to_3d_array`) pour fusionner les fenêtres en une série `(1, T, n_features)`,
    puis `array_3d_to_df` pour obtenir le DataFrame final.

    Si `ref_df` est fourni et que `total_length` n'est pas précisé, `total_length`
    est calé sur `len(ref_df)` lorsque `ref_df` a la même longueur couverte ou supérieure.
    """
    if windows.ndim != 3 or windows.shape[0] < 1:
        raise ValueError(
            f"`windows` doit avoir la forme (n_windows, n_steps, n_features) "
            f"avec n_windows >= 1, reçu {windows.shape}."
        )

    n_windows, n_steps, _ = windows.shape
    stride = n_stride if n_stride is not None else n_steps
    covered = (n_windows - 1) * stride + n_steps

    target_len = total_length
    if target_len is None and ref_df is not None and len(ref_df) >= covered:
        target_len = len(ref_df)

    reconstructed_3d = windows_to_3d_array(
        windows,
        stride=n_stride,
        total_length=target_len,
    )
    return array_3d_to_df(reconstructed_3d, ref_df=ref_df)


def full_to_windows(
    arr: np.ndarray,
    n_steps: int,
    stride: int | None = None,
) -> np.ndarray:
    """Convertit un array 2D (T, n_features) ou 3D (1, T, n_features) en fenêtres
    (n_windows, n_steps, n_features), float32.

    n_steps : longueur d'une fenêtre (en pas de temps)
    stride  : décalage entre deux fenêtres (défaut = n_steps, sans recouvrement ;
              stride < n_steps -> fenêtres recouvrantes)

    Les derniers pas de temps qui ne remplissent pas une fenêtre entière sont ignorés.
    """
    if arr.ndim == 3 and arr.shape[0] == 1:                  # sortie de df_to_3d_array
        arr = arr[0]
    if arr.ndim != 2:
        raise ValueError(
            f"`arr` doit avoir la forme (T, n_features) ou (1, T, n_features), reçu {arr.shape}."
        )

    stride = stride or n_steps
    if n_steps < 1 or stride < 1:
        raise ValueError(f"n_steps et stride doivent être >= 1, reçu {n_steps} et {stride}.")
    if arr.shape[0] < n_steps:
        raise ValueError(f"Série trop courte ({arr.shape[0]}) pour n_steps={n_steps}")

    # sliding_window_view -> (T - n_steps + 1, F, n_steps) ; on remet (N, n_steps, F)
    windows = sliding_window_view(arr.astype(np.float32, copy=False), window_shape=n_steps, axis=0)
    windows = windows.transpose(0, 2, 1)[::stride]
    return np.ascontiguousarray(windows)                     # copie, indispensable pour PyTorch


#%%

def train_val_division(df1, df1_carved,
                       methode=1,
                       methode1_mois=[11, 12],
                       methode2_annees=[5, 11]):
    """
    Sépare df1 en train / validation.

    Paramètres
    ----------
    df1 : pd.DataFrame (n_steps, n_features), index DatetimeIndex, non carvé
    df1_carved : pd.DataFrame, même index et mêmes colonnes que df1, carvé en amont
    methode : int
        1 : mois retirés du train et utilisés en validation (défaut)
        2 : années du cycle solaire retirées du train et utilisées en validation
    methode1_mois : list[int]
        Mois (1-12) réservés à la validation (méthode 1).
    methode2_annees : list[int]
        Rang (à partir de 1) des années du cycle réservées à la validation (méthode 2).
        L'année 1 commence au premier timestamp de df1, l'année k couvre
        [début + (k-1) ans, début + k ans[. Défaut : [5, 11] = un an proche du
        maximum et un an proche du minimum (pour SC23 : ~2000-2001 et ~2007).

    Retourne
    -------
    df_train, df_val, df_val_ori
    """
    # --- Vérifications communes ---
    if not isinstance(df1.index, pd.DatetimeIndex):
        raise TypeError("L'index de df1 doit être un DatetimeIndex.")
    if not (df1.index.equals(df1_carved.index) and df1.columns.equals(df1_carved.columns)):
        raise ValueError("df1 et df1_carved doivent avoir le même index et les mêmes colonnes.")

    if methode == 1:
        mois = list(methode1_mois)
        if not all(1 <= m <= 12 for m in mois):
            raise ValueError("methode1_mois doit contenir des entiers entre 1 et 12.")
        mask_val = df1.index.month.isin(mois)

    elif methode == 2:
        annees = list(methode2_annees)
        debut = df1.index[0]
        n_annees = int(np.ceil((df1.index[-1] - debut) / pd.Timedelta(days=365.25)))
        if not all(isinstance(a, (int, np.integer)) and 1 <= a <= n_annees for a in annees):
            raise ValueError(f"methode2_annees doit contenir des entiers entre 1 et {n_annees}.")

        mask_val = np.zeros(len(df1), dtype=bool)
        for k in annees:
            t0 = debut + pd.DateOffset(years=k - 1)
            t1 = debut + pd.DateOffset(years=k)
            mask_val |= (df1.index >= t0) & (df1.index < t1)

    else:
        raise ValueError("methode doit valoir 1 ou 2.")

    df_train = df1.loc[~mask_val].copy()
    df_val_ori = df1.loc[mask_val].copy()
    df_val = df1_carved.loc[mask_val].copy()

    return df_train, df_val, df_val_ori


def split_contiguous(df, freq="1h"):
    """
    Découpe un DataFrame en segments temporellement contigus (sans saut dans l'index).
    À utiliser avant le fenêtrage, pour qu'aucune fenêtre ne chevauche un trou
    créé par le retrait des mois ou des années.
    """
    gap = df.index.to_series().diff() != pd.Timedelta(freq)
    seg_id = gap.cumsum().values
    return [g for _, g in df.groupby(seg_id)]