"""Evaluación: umbral, calibración, intervalos de confianza y pruebas de sesgo.

Regla de oro: umbral y calibración se ajustan SOLO con validación; el test se
mira una única vez, cuando ya está decidido el modelo.
"""

import warnings
from typing import Dict, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.stats import norm
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, brier_score_loss, confusion_matrix,
                             precision_recall_curve, roc_auc_score, roc_curve)


# ── Calibración y umbral (validación) ────────────────────────────────────────
class PlattScaler:
    """p = sigmoide(a·logit + b).

    El sobremuestreo de melanomas desplaza todas las probabilidades hacia arriba.
    Temperature scaling no puede corregirlo porque no tiene término `b`.
    """

    def __init__(self, a: float = 1.0, b: float = 0.0):
        self.a, self.b = a, b

    def fit(self, y: np.ndarray, logits: np.ndarray) -> "PlattScaler":
        lr = LogisticRegression(C=1e6).fit(logits.reshape(-1, 1), y)
        self.a, self.b = float(lr.coef_[0, 0]), float(lr.intercept_[0])
        if self.a <= 0:
            raise ValueError("El modelo ordena al revés en validación (a <= 0): no es utilizable.")
        return self

    def __call__(self, logits: np.ndarray) -> np.ndarray:
        return 1 / (1 + np.exp(-(self.a * logits + self.b)))


def select_threshold(y: np.ndarray, p: np.ndarray, sensitivity_target: float) -> float:
    """El umbral más alto (= más específico) que alcanza la sensibilidad pedida."""
    _, tpr, thresholds = roc_curve(y, p, drop_intermediate=False)
    return float(thresholds[np.argmax(tpr >= sensitivity_target)])


# ── Métricas ─────────────────────────────────────────────────────────────────
def compute_metrics(y: np.ndarray, p: np.ndarray, threshold: float) -> Dict[str, float]:
    tn, fp, fn, tp = (int(v) for v in confusion_matrix(y, p >= threshold, labels=[0, 1]).ravel())

    def ratio(a: int, b: int) -> float:
        return a / b if b else float("nan")

    return {
        "auc_roc": float(roc_auc_score(y, p)),
        "auc_pr": float(average_precision_score(y, p)),
        "sensitivity": ratio(tp, tp + fn),
        "specificity": ratio(tn, tn + fp),
        "ppv": ratio(tp, tp + fp),
        "npv": ratio(tn, tn + fn),
        "f1": ratio(2 * tp, 2 * tp + fp + fn),
        "brier": float(brier_score_loss(y, p)),
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        "threshold": float(threshold),
    }


CI_METRICS = ("auc_roc", "auc_pr", "sensitivity", "specificity", "ppv", "npv", "f1", "brier")


def patient_bootstrap(patients: np.ndarray, y: np.ndarray, p: np.ndarray, threshold: float,
                      n_bootstrap: int = 2000, seed: int = 42) -> Dict[str, Tuple[float, float]]:
    """IC del 95 % remuestreando PACIENTES.

    Las imágenes de un mismo paciente no son independientes; remuestrear imágenes
    sueltas daría intervalos artificialmente estrechos.
    """
    rng = np.random.default_rng(seed)
    groups = list(pd.Series(np.arange(len(y))).groupby(np.asarray(patients)).indices.values())
    samples = []
    for _ in range(n_bootstrap):
        idx = np.concatenate([groups[g] for g in rng.integers(0, len(groups), len(groups))])
        if 0 < y[idx].sum() < len(idx):
            m = compute_metrics(y[idx], p[idx], threshold)
            samples.append([m[k] for k in CI_METRICS])
    if len(samples) < n_bootstrap / 2:
        warnings.warn("Muy pocas remuestras válidas: los intervalos no son fiables.")
    lo, hi = np.nanpercentile(np.array(samples), [2.5, 97.5], axis=0)
    return {k: (float(a), float(b)) for k, a, b in zip(CI_METRICS, lo, hi)}


def delong_test(y: np.ndarray, p_a: np.ndarray, p_b: np.ndarray) -> Dict[str, float]:
    """Test de DeLong (1988) para comparar dos AUC sobre las mismas imágenes."""
    pos, neg = y == 1, y == 0
    m, n = int(pos.sum()), int(neg.sum())
    if m < 2 or n < 2:
        raise ValueError("DeLong necesita al menos 2 positivos y 2 negativos.")

    def components(p):
        wins = (p[pos][:, None] > p[neg]) + 0.5 * (p[pos][:, None] == p[neg])
        return wins.mean(axis=1), wins.mean(axis=0)

    (va, wa), (vb, wb) = components(p_a), components(p_b)
    delta = float(vb.mean() - va.mean())
    se = float(np.sqrt(np.var(vb - va, ddof=1) / m + np.var(wb - wa, ddof=1) / n))
    if se == 0:
        return {"delta_auc": delta, "se": 0.0, "p_value": 1.0 if delta == 0 else 0.0}
    return {"delta_auc": delta, "se": se, "p_value": float(2 * norm.sf(abs(delta / se)))}


# ── Sesgos ───────────────────────────────────────────────────────────────────
def stratified_auc(y: np.ndarray, p: np.ndarray, strata: np.ndarray) -> float:
    """AUC comparando solo imágenes del mismo estrato (p. ej. misma resolución).

    Si el modelo acierta reconociendo la procedencia de la foto, dentro de cada
    estrato ese truco no sirve y este valor cae muy por debajo del AUC normal.
    """
    total = weight = 0.0
    for idx in pd.Series(np.arange(len(y))).groupby(np.asarray(strata)).indices.values():
        pairs = y[idx].sum() * (1 - y[idx]).sum()
        if pairs:
            total += pairs * roc_auc_score(y[idx], p[idx])
            weight += pairs
    return float(total / weight) if weight else float("nan")


def subgroup_report(df: pd.DataFrame, y: np.ndarray, p: np.ndarray, threshold: float,
                    min_positives: int = 5) -> Dict[str, Dict]:
    """Rendimiento por sexo, edad y localización (solo grupos con melanomas suficientes)."""
    age = pd.cut(df["age"], [0, 40, 60, 200], labels=["<=40", "41-60", ">60"])
    report = {}
    for name, col in (("sex", df["sex"]), ("age", age), ("site", df["site"])):
        for value in col.dropna().unique():
            mask = (col == value).to_numpy()
            if y[mask].sum() >= min_positives and (1 - y[mask]).sum() > 0:
                m = compute_metrics(y[mask], p[mask], threshold)
                report[f"{name}={value}"] = {
                    "n": int(mask.sum()), "melanomas": int(y[mask].sum()),
                    **{k: m[k] for k in ("auc_roc", "sensitivity", "specificity")}}
    return report


# ── Figura ───────────────────────────────────────────────────────────────────
def plot_evaluation(y: np.ndarray, p: np.ndarray, metrics: Dict, cis: Dict, save_path,
                    histories: Optional[Dict[str, Dict]] = None) -> None:
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    fpr, tpr, _ = roc_curve(y, p)
    lo, hi = cis["auc_roc"]
    axes[0, 0].plot(fpr, tpr)
    axes[0, 0].plot([0, 1], [0, 1], "--", color="gray")
    axes[0, 0].plot(1 - metrics["specificity"], metrics["sensitivity"], "o", color="crimson",
                    label="umbral elegido en validación")
    axes[0, 0].set(title=f"ROC — AUC {metrics['auc_roc']:.3f} (IC 95 % {lo:.3f}–{hi:.3f})",
                   xlabel="1 − especificidad", ylabel="Sensibilidad")
    axes[0, 0].legend()

    precision, recall, _ = precision_recall_curve(y, p)
    axes[0, 1].plot(recall, precision)
    axes[0, 1].axhline(y.mean(), ls="--", color="gray", label=f"azar ({y.mean():.1%})")
    axes[0, 1].set(title=f"Precisión–recall — AP {metrics['auc_pr']:.3f}",
                   xlabel="Sensibilidad", ylabel="Precisión")
    axes[0, 1].legend()

    # Deciles de riesgo: con 2 % de prevalencia, bins uniformes quedarían vacíos.
    bins = pd.qcut(p, 10, duplicates="drop")
    grouped = pd.DataFrame({"p": p, "y": y}).groupby(bins, observed=True).mean()
    top = max(grouped.max().max() * 1.1, 1e-3)
    axes[1, 0].plot([0, top], [0, top], "--", color="gray")
    axes[1, 0].plot(grouped["p"], grouped["y"], "o-")
    axes[1, 0].set(title="Calibración por deciles de riesgo",
                   xlabel="Probabilidad predicha", ylabel="Frecuencia real de melanoma")

    for name, history in (histories or {}).items():
        axes[1, 1].plot(range(1, len(history["val_auc"]) + 1), history["val_auc"], ".-", label=name)
    axes[1, 1].set(title="Entrenamiento", xlabel="Época", ylabel="AUC en validación")
    if histories:
        axes[1, 1].legend()

    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)
