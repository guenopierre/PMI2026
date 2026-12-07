import os
import json
import re

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from data_preparation_functions import array_3d_to_df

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


def plot_imputation(df_test, df_test_ori, df_imputation, df_mask_test,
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