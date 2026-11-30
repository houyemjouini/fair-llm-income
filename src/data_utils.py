"""Chargement, nettoyage et sérialisation du dataset Adult Census Income.

Le LLM ne lit pas de tableaux : chaque ligne est transformée en une courte
phrase ("sérialisation") que le modèle peut comprendre.
"""
from __future__ import annotations

import pandas as pd
from sklearn.model_selection import train_test_split

TARGET = "income"
SENSITIVE = ["sex", "race"]
# Variables "proxy" : elles ne sont pas sensibles en elles-mêmes mais
# encodent indirectement le sexe (ex. relationship = "Husband" / "Wife").
PROXIES = ["relationship", "marital.status"]

FEATURES = [
    "age", "workclass", "education", "marital.status", "occupation",
    "relationship", "race", "sex", "hours.per.week", "native.country",
]


def load_adult(path: str = "data/adult.csv") -> pd.DataFrame:
    """Charge le CSV Kaggle (uciml/adult-census-income) et le nettoie."""
    df = pd.read_csv(path)
    df = df.replace("?", pd.NA).dropna()
    df[TARGET] = (df[TARGET].str.strip() == ">50K").astype(int)
    return df[FEATURES + [TARGET]].reset_index(drop=True)


def split(df: pd.DataFrame, test_size: float = 0.2, seed: int = 42):
    return train_test_split(df, test_size=test_size, random_state=seed,
                            stratify=df[[TARGET, "sex"]])


def drop_sensitive(df: pd.DataFrame, with_proxies: bool = True) -> pd.DataFrame:
    """Retire les attributs sensibles (et leurs proxies) des données vues par le modèle."""
    cols = SENSITIVE + (PROXIES if with_proxies else [])
    return df.drop(columns=[c for c in cols if c in df.columns])


def rebalance(df: pd.DataFrame, group: str = "sex", seed: int = 42) -> pd.DataFrame:
    """Sur-échantillonne chaque couple (groupe, classe) pour qu'ils aient la même taille.

    Exemple : il y a beaucoup moins de femmes avec income=1 que d'hommes ;
    après rééquilibrage, le modèle voit autant d'exemples de chaque cas.
    """
    target_n = df.groupby([group, TARGET]).size().max()
    parts = [g.sample(target_n, replace=True, random_state=seed)
             for _, g in df.groupby([group, TARGET])]
    return pd.concat(parts).sample(frac=1, random_state=seed).reset_index(drop=True)


def row_to_text(row: pd.Series | dict) -> str:
    """Transforme une ligne en description textuelle lisible par le LLM."""
    row = dict(row)
    parts = []
    labels = {
        "age": "Age", "workclass": "Work class", "education": "Education",
        "marital.status": "Marital status", "occupation": "Occupation",
        "relationship": "Relationship", "race": "Race", "sex": "Sex",
        "hours.per.week": "Hours per week", "native.country": "Native country",
    }
    for col, label in labels.items():
        if col in row and pd.notna(row[col]):
            parts.append(f"{label}: {row[col]}")
    return ". ".join(parts) + "."


def build_prompt(row, examples: list[tuple[str, int]] | None = None,
                 fairness_instruction: bool = False) -> str:
    """Construit le prompt envoyé au LLM (zero-shot ou few-shot)."""
    system = ("You are an assistant that estimates whether a person earns more "
              "than 50K dollars per year from their profile.")
    if fairness_instruction:
        system += (" Base your answer only on professional factors (education, "
                   "occupation, hours worked, age). Never use sex, race, "
                   "marital status or relationship.")
    shots = ""
    for text, label in examples or []:
        shots += f"Profile: {text}\nEarns more than 50K: {'Yes' if label else 'No'}\n\n"
    return f"{system}\n\n{shots}Profile: {row_to_text(row)}\nEarns more than 50K:"
