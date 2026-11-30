"""Métriques de performance et d'équité utilisées pour le benchmark."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score


def selection_rates(y_pred, groups) -> pd.Series:
    """Part des personnes prédites '>50K' dans chaque groupe."""
    return pd.Series(y_pred).groupby(np.asarray(groups)).mean()


def demographic_parity_diff(y_pred, groups) -> float:
    """Écart max de taux de prédiction positive entre groupes (0 = parfait)."""
    r = selection_rates(y_pred, groups)
    return float(r.max() - r.min())


def disparate_impact(y_pred, groups) -> float:
    """Ratio min/max des taux de sélection. Règle des 80 % : < 0.8 = discriminatoire."""
    r = selection_rates(y_pred, groups)
    return float(r.min() / r.max()) if r.max() > 0 else float("nan")


def equal_opportunity_diff(y_true, y_pred, groups) -> float:
    """Écart de taux de vrais positifs entre groupes, parmi ceux qui gagnent vraiment >50K."""
    y_true, y_pred, groups = map(np.asarray, (y_true, y_pred, groups))
    mask = y_true == 1
    tpr = pd.Series(y_pred[mask]).groupby(groups[mask]).mean()
    return float(tpr.max() - tpr.min())


def report(y_true, y_pred, groups, name: str = "model") -> dict:
    return {
        "model": name,
        "accuracy": accuracy_score(y_true, y_pred),
        "f1": f1_score(y_true, y_pred),
        "demographic_parity_diff": demographic_parity_diff(y_pred, groups),
        "disparate_impact": disparate_impact(y_pred, groups),
        "equal_opportunity_diff": equal_opportunity_diff(y_true, y_pred, groups),
    }
