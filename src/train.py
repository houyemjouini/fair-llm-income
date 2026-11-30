"""Entraînement du LLM : LoRA (M2) ou fine-tuning complet (M3).

On apprend au modèle à compléter le prompt par " Yes" ou " No".
La perte n'est calculée que sur ce token de réponse, pas sur le prompt.
"""
from __future__ import annotations

import time

import pandas as pd
import torch
from datasets import Dataset
from transformers import (AutoModelForCausalLM, AutoTokenizer, Trainer,
                          TrainingArguments, default_data_collator)

from .data_utils import TARGET, build_prompt
from .llm_classifier import DEFAULT_MODEL


def _tokenize(df: pd.DataFrame, tokenizer, fairness_instruction: bool, max_len: int = 192):
    def encode(row):
        prompt = build_prompt(row, fairness_instruction=fairness_instruction)
        answer = " Yes" if row[TARGET] == 1 else " No"
        p_ids = tokenizer(prompt, add_special_tokens=False)["input_ids"]
        a_ids = tokenizer(answer, add_special_tokens=False)["input_ids"]
        ids = (p_ids + a_ids)[-max_len:]
        labels = ([-100] * len(p_ids) + a_ids)[-max_len:]
        pad = max_len - len(ids)
        return {
            "input_ids": [tokenizer.pad_token_id] * pad + ids,
            "attention_mask": [0] * pad + [1] * len(ids),
            "labels": [-100] * pad + labels,
        }
    records = [encode(r) for _, r in df.iterrows()]
    return Dataset.from_list(records)


def train(df_train: pd.DataFrame, method: str = "lora", model_name: str = DEFAULT_MODEL,
          output_dir: str = "models/run", epochs: int = 1, lr: float | None = None,
          batch_size: int = 8, fairness_instruction: bool = False):
    """method = 'lora' (M2) ou 'full' (M3). Retourne (model, tokenizer, durée en s)."""
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
        # float32 obligatoire : le GPU T4 ne gère pas l'entraînement en bfloat16
    model = AutoModelForCausalLM.from_pretrained(model_name).float()

    if method == "lora":
        from peft import LoraConfig, get_peft_model
        model = get_peft_model(model, LoraConfig(
            r=16, lora_alpha=32, lora_dropout=0.05, task_type="CAUSAL_LM",
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj"]))
        model.print_trainable_parameters()
        lr = lr or 2e-4
    elif method == "full":
        lr = lr or 2e-5
    else:
        raise ValueError("method doit être 'lora' ou 'full'")

    ds = _tokenize(df_train, tokenizer, fairness_instruction)
    args = TrainingArguments(
        output_dir=output_dir, num_train_epochs=epochs, learning_rate=lr,
        per_device_train_batch_size=batch_size, gradient_accumulation_steps=2,
        logging_steps=20, save_strategy="no", report_to="none",
        fp16=torch.cuda.is_available(),
    )
    start = time.time()
    Trainer(model=model, args=args, train_dataset=ds,
            data_collator=default_data_collator).train()
    duration = time.time() - start

    if method == "lora":
        model = model.merge_and_unload()
    return model, tokenizer, duration
