"""Input checks and text cleaning (same cleaning as the training notebook)."""
import re

import pandas as pd

from src.config import REQUIRED_COLUMNS, TEXT_ALIASES, BIN_MINUTES

LOOP_RE = re.compile(r"(?<!\S)(\S+(?:\s+\S+){0,3}?)(?:\s+\1(?!\S)){2,}")


def clean_text(text: str) -> str:
    """Collapse whitespace and Whisper loops ("a b a b a b" -> "a b")."""
    text = re.sub(r"\s+", " ", str(text)).strip()
    prev = None
    while prev != text:
        prev, text = text, LOOP_RE.sub(r"\1", text)
    return text


def missing_columns(df: pd.DataFrame) -> list[str]:
    cols = set(df.columns)
    missing = []
    for c in REQUIRED_COLUMNS:
        if c not in cols and not (c == "transcript" and cols & set(TEXT_ALIASES)):
            missing.append(c)
    return missing


def prepare(df: pd.DataFrame) -> pd.DataFrame:
    """Return a clean, time-sorted copy with `transcript`, `start_min`, `time_bin`."""
    df = df.copy()
    if "transcript" not in df.columns:
        df["transcript"] = df[[c for c in TEXT_ALIASES if c in df.columns][0]]
    df["start_s"] = pd.to_numeric(df["start_s"], errors="coerce")
    df = df.dropna(subset=["start_s"])
    df["transcript"] = df["transcript"].fillna("").astype(str)
    df = df.sort_values("start_s").reset_index(drop=True)
    df["start_min"] = df["start_s"] / 60
    df["time_bin"] = (df["start_s"] // (BIN_MINUTES * 60)).astype(int)
    return df
