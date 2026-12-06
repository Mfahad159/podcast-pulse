# Urdu Podcast Emotion Analyser

Streamlit app for the Deep Learning Phase 2 project. Upload a transcribed episode CSV and get:

- the predicted emotion of every clip (downloadable CSV)
- the share of each emotion per 5-minute bin
- a per-clip emotion timeline

## Input format
CSV with at least `start_s` (clip start in seconds) and `transcript` (Urdu text). The project's `human_transcript` column is accepted too.

## Structure
```
app.py                 Streamlit UI
src/config.py          settings
src/preprocessing.py   column checks, text cleaning
src/model.py           classifier + cached model loading
src/inference.py       embeddings and predictions
src/plots.py           charts
models/emotion_model.pt  trained classifier (from the training notebook)
assets/sample_episode.csv  small made-up demo file (not project data)
```

## Run locally
```
python -m venv .venv
.venv\Scripts\activate          # Windows  (macOS/Linux: source .venv/bin/activate)
pip install -r requirements.txt
streamlit run app.py
```

The text encoder is downloaded from Hugging Face on the first run and cached.
No project data, audio or labels are included in this repository.
