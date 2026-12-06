"""Optional live evaluation when the uploaded CSV has human labels."""
import pandas as pd
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score


def evaluate(df: pd.DataFrame, classes: list[str]) -> dict | None:
    if "human_label" not in df.columns:
        return None
    truth = df["human_label"].astype(str).str.strip().str.lower()
    mask = truth.isin(classes)
    if mask.sum() < 5:
        return None
    y, p = truth[mask], df.loc[mask, "predicted_emotion"]
    return {"n": int(mask.sum()), "macro_f1": f1_score(y, p, average="macro", zero_division=0),
            "uar": balanced_accuracy_score(y, p), "acc": accuracy_score(y, p)}
