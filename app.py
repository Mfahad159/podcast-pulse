"""Urdu Podcast Emotion Analyser — Streamlit entry point.

Run locally:  streamlit run app.py
"""
import pandas as pd
import streamlit as st

from src.config import SAMPLE_CSV, BIN_MINUTES
from src.inference import embed, predict_proba
from src.model import load_models
from src.plots import timeline_chart, trend_chart
from src.preprocessing import clean_text, missing_columns, prepare

st.set_page_config(page_title="Urdu Podcast Emotions", page_icon="🎙️", layout="wide")

# ---------- sidebar ----------
with st.sidebar:
    st.header("About")
    st.write("Predicts the emotion of every clip in a transcribed Urdu podcast episode and shows how "
             "emotions change over the episode.")
    st.markdown("**Input:** CSV with columns `start_s` (clip start, seconds) and `transcript` (Urdu text).")
    st.markdown(f"**Output:** per-clip emotion table (downloadable), {BIN_MINUTES}-minute emotion trend, "
                "and a per-clip timeline.")
    st.caption("Deep Learning course project, Phase 2.")

st.title("🎙️ Urdu Podcast Emotion Analyser")

# ---------- input ----------
uploaded = st.file_uploader("Upload an episode CSV", type=["csv"])
use_sample = st.button("Try a sample episode", disabled=not SAMPLE_CSV.exists())
if use_sample:
    st.session_state["use_sample"] = True
if uploaded is not None:
    st.session_state["use_sample"] = False

source = uploaded if uploaded is not None else (SAMPLE_CSV if st.session_state.get("use_sample") else None)
if source is None:
    st.info("Upload a CSV or click **Try a sample episode** to start.")
    st.stop()

try:
    raw = pd.read_csv(source, encoding="utf-8-sig")
except Exception as e:
    st.error(f"Could not read the file as CSV: {e}")
    st.stop()

missing = missing_columns(raw)
if missing:
    st.error(f"Missing required column(s): **{', '.join(missing)}**. "
             f"Columns found: {', '.join(map(str, raw.columns))}")
    st.stop()

data = prepare(raw)
if data.empty:
    st.error("No rows with a valid `start_s` value were found.")
    st.stop()

# ---------- model ----------
try:
    art, tokenizer, encoder, clf = load_models()
except FileNotFoundError as e:
    st.error(str(e))
    st.stop()

progress = st.progress(0.0, text="Starting...")
X = embed([clean_text(t) for t in data["transcript"]], art, tokenizer, encoder,
          on_progress=lambda frac, msg: progress.progress(frac, text=msg))
P = predict_proba(X, art, clf)
progress.empty()

classes = art["classes"]
data["predicted_emotion"] = [classes[i] for i in P.argmax(1)]
data["confidence"] = P.max(1).round(3)

# ---------- output ----------
c1, c2, c3 = st.columns(3)
c1.metric("Clips", len(data))
c2.metric("Length", f"{data['start_min'].max():.0f} min")
c3.metric("Most common emotion", data["predicted_emotion"].mode().iloc[0])

st.subheader("Per-clip predictions")
cols = [c for c in ["segment_id", "start_s", "transcript", "predicted_emotion", "confidence"] if c in data.columns]
st.dataframe(data[cols], width="stretch", height=320, hide_index=True)
st.download_button("⬇️ Download predictions (CSV)", data[cols].to_csv(index=False).encode("utf-8-sig"),
                   file_name="emotion_predictions.csv", mime="text/csv")

st.subheader(f"Emotion trend ({BIN_MINUTES}-minute bins)")
st.plotly_chart(trend_chart(data), width="stretch")

st.subheader("Per-clip emotion timeline")
st.plotly_chart(timeline_chart(data, classes), width="stretch")
