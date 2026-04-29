import re
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score


def vectorize_tfidf(
    train_texts: list[str],
    test_texts: list[str],
    **kwargs: Any,
) -> tuple[TfidfVectorizer, Any, Any]:
    """Fit un TfidfVectorizer sur train_texts, transforme train et test.

    Retourne (vectorizer, X_train, X_test).
    """
    params: dict[str, Any] = {
        "ngram_range": (1, 2),
        "max_features": 50000,
        "min_df": 2,
        "max_df": 0.95,
        "sublinear_tf": True,
    }
    params.update(kwargs)
    vec = TfidfVectorizer(**params)
    X_train = vec.fit_transform(train_texts)
    X_test = vec.transform(test_texts)
    return vec, X_train, X_test


def evaluate_classifier(
    y_true: list | np.ndarray,
    y_pred: list | np.ndarray,
    labels: list[str] | None = None,
) -> dict[str, float]:
    """Calcule accuracy, F1 macro et F1 weighted."""
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "f1_macro": f1_score(y_true, y_pred, average="macro", labels=labels),
        "f1_weighted": f1_score(y_true, y_pred, average="weighted", labels=labels),
    }


def plot_confusion_matrix(
    y_true: list | np.ndarray,
    y_pred: list | np.ndarray,
    labels: list[str],
    save_path: str | Path | None = None,
    normalize: bool = False,
) -> None:
    """Trace une heatmap seaborn de la matrice de confusion.

    Si normalize=True, normalise par ligne (recall par classe).
    """
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    if normalize:
        cm = cm.astype(float) / cm.sum(axis=1, keepdims=True)
        fmt = ".2f"
    else:
        fmt = "d"

    fig, ax = plt.subplots(figsize=(9, 7))
    sns.heatmap(
        cm,
        annot=True,
        fmt=fmt,
        cmap="Blues",
        xticklabels=labels,
        yticklabels=labels,
        ax=ax,
    )
    ax.set_xlabel("Prédit")
    ax.set_ylabel("Réel")
    ax.set_title(
        "Matrice de confusion (recall par classe)" if normalize else "Matrice de confusion"
    )
    fig.tight_layout()
    if save_path is not None:
        fig.savefig(save_path, dpi=120)
    plt.show()


def build_party_blacklist() -> list[str]:
    """Retourne les patterns regex des termes révélateurs (partis, leaders) à supprimer."""
    return [
        # acronymes
        r"\bPCF\b", r"\bPS\b", r"\bRPR\b", r"\bUDF\b", r"\bFN\b",
        r"\bLCR\b", r"\bPSU\b", r"\bMRG\b", r"\bNERNA\b",
        # noms de partis
        r"\bparti\s+communiste\b",
        r"\bcommuniste[s]?\b", r"\bcommunisme\b",
        r"\bparti\s+socialiste\b",
        r"\bsocialiste[s]?\b", r"\bsocialisme\b",
        r"\brassemblement\s+pour\s+la\s+r[eé]publique\b",
        r"\bgaulliste[s]?\b",
        r"\bunion\s+pour\s+la\s+d[eé]mocratie\s+fran[cç]aise\b",
        r"\bcentriste[s]?\b",
        r"\bfront\s+national\b",
        r"\bfrontiste[s]?\b",
        r"\b[eé]cologiste[s]?\b", r"\b[eé]cologie\b",
        r"\bverts\b",
        r"\blutte\s+ouvri[eè]re\b",
        r"\bligue\s+communiste\b",
        r"\bparti\s+socialiste\s+unifi[eé]\b",
        r"\bmouvement\s+des\s+radicaux\b",
        r"\bg[eé]n[eé]ration\s+[eé]cologie\b",
        # leaders
        r"\bMarchais\b", r"\bHu[eé]\b", r"\bKrasucki\b",
        r"\bMitterrand\b", r"\bRocard\b", r"\bJospin\b", r"\bFabius\b",
        r"\bChirac\b", r"\bPasqua\b", r"\bS[eé]guin\b", r"\bJupp[eé]\b",
        r"\bGiscard\b", r"\bLecanuet\b",
        r"\bLe\s+Pen\b", r"\bM[eé]gret\b",
        r"\bVoynet\b", r"\bLalonde\b", r"\bCohn.Bendit\b",
        r"\bLaguiller\b", r"\bKrivine\b", r"\bBesancenot\b",
    ]


def strip_partisan_terms(text: str, patterns: list[str]) -> str:
    """Supprime les termes révélateurs (partis, leaders) du texte avant vectorisation."""
    combined = re.compile("|".join(patterns), re.IGNORECASE)
    return re.sub(r"\s+", " ", combined.sub(" ", text)).strip()


def compute_proximity_matrix(
    y_true: list | np.ndarray,
    y_pred: list | np.ndarray,
    labels: list[str],
) -> np.ndarray:
    """Matrice de proximité symétrique entre classes.

    Entrée : prédictions brutes.
    Sortie : matrice n×n où P[i,j] = moyenne des taux de confusion dans les deux sens.
    Diagonale = recall par classe.
    """
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    cm_norm = cm.astype(float) / cm.sum(axis=1, keepdims=True)
    n = len(labels)
    prox = np.zeros((n, n))
    for i in range(n):
        for j in range(n):
            if i == j:
                prox[i, j] = cm_norm[i, i]
            else:
                prox[i, j] = (cm_norm[i, j] + cm_norm[j, i]) / 2
    return prox


def plot_proximity_heatmap(
    prox: np.ndarray,
    labels: list[str],
    title: str = "Matrice de proximité inter-classes",
    save_path: str | Path | None = None,
) -> None:
    """Heatmap de la matrice de proximité symétrique."""
    fig, ax = plt.subplots(figsize=(8, 6))
    sns.heatmap(
        prox,
        annot=True,
        fmt=".2f",
        cmap="YlOrRd",
        xticklabels=labels,
        yticklabels=labels,
        vmin=0,
        vmax=1,
        ax=ax,
    )
    ax.set_title(title)
    ax.set_xlabel("Classe")
    ax.set_ylabel("Classe")
    fig.tight_layout()
    if save_path is not None:
        fig.savefig(save_path, dpi=120)
    plt.show()


def plot_dendrogram(
    prox: np.ndarray,
    labels: list[str],
    title: str = "Dendrogramme des proximités inter-classes",
    save_path: str | Path | None = None,
) -> None:
    """Dendrogramme par clustering hiérarchique sur la matrice de proximité."""
    from scipy.cluster.hierarchy import dendrogram as _dendrogram, linkage
    from scipy.spatial.distance import squareform

    prox_off = prox.copy()
    np.fill_diagonal(prox_off, 0)
    dist = 1.0 - prox_off
    np.fill_diagonal(dist, 0.0)
    condensed = squareform(dist, checks=False)
    Z = linkage(condensed, method="average")

    fig, ax = plt.subplots(figsize=(8, 4))
    _dendrogram(Z, labels=labels, ax=ax, orientation="top", leaf_font_size=11)
    ax.set_title(title)
    ax.set_ylabel("Distance (1 − proximité)")
    fig.tight_layout()
    if save_path is not None:
        fig.savefig(save_path, dpi=120)
    plt.show()


def asymmetric_confusions(
    y_true: list | np.ndarray,
    y_pred: list | np.ndarray,
    labels: list[str],
    min_rate: float = 0.01,
) -> "pd.DataFrame":
    """Table des confusions asymétriques par paire de classes.

    Retourne les paires (i→j) où le taux de confusion est > min_rate,
    triées par asymétrie décroissante (|taux[i→j] - taux[j→i]|).
    """
    import pandas as pd

    cm = confusion_matrix(y_true, y_pred, labels=labels)
    cm_norm = cm.astype(float) / cm.sum(axis=1, keepdims=True)
    rows = []
    for i, li in enumerate(labels):
        for j, lj in enumerate(labels):
            if i == j:
                continue
            rate_ij = cm_norm[i, j]
            rate_ji = cm_norm[j, i]
            if rate_ij < min_rate and rate_ji < min_rate:
                continue
            rows.append({
                "de": li,
                "vers": lj,
                "taux": round(rate_ij, 4),
                "taux_inverse": round(rate_ji, 4),
                "asymétrie": round(rate_ij - rate_ji, 4),
                "n_erreurs": int(cm[i, j]),
            })
    return (
        pd.DataFrame(rows)
        .assign(abs_asym=lambda d: d["asymétrie"].abs())
        .sort_values("abs_asym", ascending=False)
        .drop(columns="abs_asym")
        .reset_index(drop=True)
    )


def compute_centroids(
    X: np.ndarray,
    y: np.ndarray,
) -> dict[str, np.ndarray]:
    """Calcule le centroïde (moyenne) des embeddings pour chaque classe."""
    labels = np.unique(y)
    return {label: X[y == label].mean(axis=0) for label in labels}


def find_outliers(
    X: np.ndarray,
    y: np.ndarray,
    top_k: int = 5,
) -> "pd.DataFrame":
    """Pour chaque classe, retourne les top_k indices les plus éloignés de leur centroïde.

    Distance cosinus = 1 − similarité cosinus. Suppose X normalisé L2.
    Retourne un DataFrame avec colonnes : family, rank, index, distance.
    """
    import pandas as pd

    centroids = compute_centroids(X, y)
    rows = []
    for label, centroid in centroids.items():
        norm = np.linalg.norm(centroid)
        centroid_n = centroid / norm if norm > 0 else centroid
        mask = y == label
        indices = np.where(mask)[0]
        sims = X[mask] @ centroid_n
        dists = 1.0 - sims
        top_idx = np.argsort(dists)[::-1][:top_k]
        for rank, idx in enumerate(top_idx):
            rows.append({
                "family": label,
                "rank": rank + 1,
                "index": int(indices[idx]),
                "distance": round(float(dists[idx]), 4),
            })
    return pd.DataFrame(rows).sort_values(["family", "rank"]).reset_index(drop=True)


def extract_embeddings(
    texts: list[str],
    model_name: str = "dangvantuan/sentence-camembert-base",
    batch_size: int = 32,
    max_seq_length: int | None = None,
) -> np.ndarray:
    """Encode les textes avec sentence-transformers, retourne les embeddings normalisés L2.

    max_seq_length : si fourni, écrase la valeur par défaut du modèle (128 pour camembert-base).
    """
    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer(model_name)
    if max_seq_length is not None:
        model.max_seq_length = max_seq_length
    return model.encode(
        texts,
        batch_size=batch_size,
        show_progress_bar=True,
        normalize_embeddings=True,
    )
