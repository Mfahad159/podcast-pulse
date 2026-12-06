"""All app settings in one place."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = ROOT / "models" / "emotion_model.pt"
SAMPLE_CSV = ROOT / "assets" / "sample_episode.csv"

REQUIRED_COLUMNS = ["start_s", "transcript"]
TEXT_ALIASES = ["human_transcript"]   # accepted in place of `transcript` (project CSV format)
BIN_MINUTES = 5                       # default trend bin (project requirement)
BIN_OPTIONS = [2, 5, 10]
BATCH_SIZE = 16

# one fixed colour per emotion, used by every chart
EMOTION_COLORS = {
    "neutral": "#9AA5B1", "anger": "#E03E3E", "happy": "#F2C94C", "sad": "#2F80ED",
    "fear": "#7B61FF", "surprise": "#F2994A", "disgust": "#6FA03C", "contempt": "#8D5A3B",
    "sarcastic": "#D6409F", "excited": "#FF7A59", "sympathetic": "#14A3A3", "hopeful": "#27AE60",
}

TEAM = "Muhammad Fahad (23F-0696) · Muhammad Haseeb (23F-0761)"
