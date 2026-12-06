"""Classifier definition and one-time (cached) model loading."""
import streamlit as st
import torch
import torch.nn as nn
from transformers import AutoModel, AutoTokenizer

from src.config import MODEL_PATH


class MLP(nn.Module):
    """Must match the MLP in the training notebook (cell 3.2)."""
    def __init__(self, in_dim: int, n_classes: int, hidden: int = 256, dropout: float = 0.3):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(in_dim, hidden), nn.GELU(), nn.Dropout(dropout),
                                 nn.Linear(hidden, n_classes))

    def forward(self, x):
        return self.net(x)


@st.cache_resource(show_spinner="Loading the text encoder and emotion model (first run downloads ~1 GB)...")
def load_models():
    """Returns (artifact dict, tokenizer, encoder, classifier). Runs once per server."""
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Model file not found: {MODEL_PATH}. Copy emotion_model.pt from Kaggle into models/.")
    art = torch.load(MODEL_PATH, map_location="cpu", weights_only=False)
    tokenizer = AutoTokenizer.from_pretrained(art["encoder_model"])
    encoder = AutoModel.from_pretrained(art["encoder_model"]).eval()
    if art.get("state_dict") is not None:
        clf = MLP(art["in_dim"], len(art["classes"]))
        clf.load_state_dict(art["state_dict"])
        clf.eval()
    else:                      # best model was logistic regression
        clf = art["sk_model"]
    return art, tokenizer, encoder, clf
