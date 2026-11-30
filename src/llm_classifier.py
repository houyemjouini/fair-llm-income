"""Le LLM utilisé comme classifieur.

Plutôt que de laisser le modèle générer du texte libre, on lit la probabilité
qu'il donne aux tokens " Yes" et " No" juste après le prompt.
On obtient ainsi P(income > 50K), indispensable pour le benchmark et pour
LIME / SHAP qui ont besoin d'une fonction predict_proba.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from .data_utils import build_prompt

DEFAULT_MODEL = "Qwen/Qwen2.5-0.5B-Instruct"  # petit, tient sur un GPU Colab T4


class LLMClassifier:
    def __init__(self, model_name: str = DEFAULT_MODEL, model=None, tokenizer=None,
                 examples=None, fairness_instruction: bool = False,
                 device: str | None = None):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.tokenizer = tokenizer or AutoTokenizer.from_pretrained(model_name)
        self.tokenizer.padding_side = "left"
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.model = (model or AutoModelForCausalLM.from_pretrained(model_name)).to(self.device)
        self.model.eval()
        self.examples = examples
        self.fairness_instruction = fairness_instruction
        self.yes_id = self.tokenizer.encode(" Yes", add_special_tokens=False)[0]
        self.no_id = self.tokenizer.encode(" No", add_special_tokens=False)[0]

    @torch.no_grad()
    def predict_proba(self, df: pd.DataFrame, batch_size: int = 16) -> np.ndarray:
        """Retourne un tableau (n, 2) : [P(<=50K), P(>50K)] pour chaque ligne."""
        prompts = [build_prompt(r, self.examples, self.fairness_instruction)
                   for _, r in df.iterrows()]
        probs = []
        for i in range(0, len(prompts), batch_size):
            enc = self.tokenizer(prompts[i:i + batch_size], return_tensors="pt",
                                 padding=True).to(self.device)
            logits = self.model(**enc).logits[:, -1, [self.no_id, self.yes_id]]
            probs.append(torch.softmax(logits.float(), dim=-1).cpu().numpy())
        return np.vstack(probs)

    def predict(self, df: pd.DataFrame, threshold: float = 0.5) -> np.ndarray:
        return (self.predict_proba(df)[:, 1] >= threshold).astype(int)
