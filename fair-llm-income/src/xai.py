"""Explicabilité (XAI) du LLM avec LIME et SHAP.

LIME et SHAP travaillent sur des nombres. On encode donc chaque colonne
catégorielle en entier, et la fonction de prédiction fait le chemin inverse :
entiers -> catégories -> texte -> LLM -> probabilité.
Les explications portent donc directement sur les variables du dataset
("Education", "Sex", ...) et pas sur des tokens.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


class TabularEncoder:
    def __init__(self, df: pd.DataFrame):
        self.columns = list(df.columns)
        self.cat_cols = [c for c in self.columns
                         if not pd.api.types.is_numeric_dtype(df[c])]
        self.categories = {c: sorted(df[c].unique()) for c in self.cat_cols}

    def encode(self, df: pd.DataFrame) -> np.ndarray:
        out = df[self.columns].copy()
        for c in self.cat_cols:
            out[c] = out[c].map({v: i for i, v in enumerate(self.categories[c])})
        return out.to_numpy(dtype=float)

    def decode(self, X: np.ndarray) -> pd.DataFrame:
        df = pd.DataFrame(X, columns=self.columns)
        for c in self.cat_cols:
            idx = df[c].round().clip(0, len(self.categories[c]) - 1).astype(int)
            df[c] = [self.categories[c][i] for i in idx]
        for c in self.columns:
            if c not in self.cat_cols:
                df[c] = df[c].round().astype(int)
        return df

    @property
    def cat_indices(self):
        return [self.columns.index(c) for c in self.cat_cols]


def make_predict_fn(clf, encoder: TabularEncoder):
    """Fonction numpy -> probabilités, attendue par LIME et SHAP."""
    return lambda X: clf.predict_proba(encoder.decode(X))


def explain_lime(clf, encoder, X_train_df, instance_df, num_features=8, num_samples=500):
    from lime.lime_tabular import LimeTabularExplainer

    explainer = LimeTabularExplainer(
        encoder.encode(X_train_df),
        feature_names=encoder.columns,
        categorical_features=encoder.cat_indices,
        categorical_names={encoder.columns.index(c): encoder.categories[c]
                           for c in encoder.cat_cols},
        class_names=["<=50K", ">50K"],
        discretize_continuous=True,
    )
    return explainer.explain_instance(
        encoder.encode(instance_df)[0], make_predict_fn(clf, encoder),
        num_features=num_features, num_samples=num_samples,
    )


def explain_shap(clf, encoder, X_background_df, instance_df, n_background=20, nsamples=300):
    """KernelSHAP : lent (beaucoup d'appels au LLM) -> petit fond + peu d'échantillons."""
    import shap

    background = shap.sample(encoder.encode(X_background_df), n_background, random_state=0)
    f = lambda X: make_predict_fn(clf, encoder)(X)[:, 1]
    explainer = shap.KernelExplainer(f, background)
    values = explainer.shap_values(encoder.encode(instance_df), nsamples=nsamples)
    return shap.Explanation(values=values[0], base_values=explainer.expected_value,
                            data=instance_df.iloc[0].values,
                            feature_names=encoder.columns)
