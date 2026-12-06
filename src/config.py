"""All app settings in one place."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = ROOT / "models" / "emotion_model.pt"
SAMPLE_CSV = ROOT / "assets" / "sample_episode.csv"

REQUIRED_COLUMNS = ["start_s", "transcript"]
TEXT_ALIASES = ["human_transcript"]   # accepted in place of `transcript` (project CSV format)
BIN_MINUTES = 5
BATCH_SIZE = 16
