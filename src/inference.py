"""Text -> embeddings -> emotion probabilities."""
from typing import Callable

import numpy as np
import torch
import torch.nn as nn

from src.config import BATCH_SIZE


@torch.inference_mode()
def embed(texts: list[str], art: dict, tokenizer, encoder,
          on_progress: Callable[[float, str], None] | None = None) -> np.ndarray:
    texts = [art["prefix"] + t for t in texts]
    chunks = []
    for i in range(0, len(texts), BATCH_SIZE):
        batch = tokenizer(texts[i:i + BATCH_SIZE], padding=True, truncation=True,
                          max_length=art["max_length"], return_tensors="pt")
        hidden = encoder(**batch).last_hidden_state
        if art["pooling"] == "cls":
            pooled = hidden[:, 0]
        else:
            mask = batch["attention_mask"].unsqueeze(-1).float()
            pooled = (hidden * mask).sum(1) / mask.sum(1).clamp(min=1e-9)
        chunks.append(pooled.float().numpy())
        if on_progress:
            done = min(i + BATCH_SIZE, len(texts))
            on_progress(done / len(texts), f"Analysing clips {done}/{len(texts)}")
    return np.vstack(chunks)


@torch.inference_mode()
def predict_proba(X: np.ndarray, art: dict, clf) -> np.ndarray:
    X = (X - art["scaler_mean"]) / art["scaler_scale"]
    if isinstance(clf, nn.Module):
        return torch.softmax(clf(torch.tensor(X, dtype=torch.float32)), dim=-1).numpy()
    P = np.zeros((len(X), len(art["classes"])))
    P[:, clf.classes_] = clf.predict_proba(X)
    return P
