"""Podcast Pulse — Urdu podcast emotion analyser (Streamlit entry point).

Run locally:  streamlit run app.py
"""
import hashlib
import html
import time

import pandas as pd
import streamlit as st

from src import styles
from src.config import BIN_MINUTES, BIN_OPTIONS, EMOTION_COLORS, SAMPLE_CSV, TEAM
from src.evaluation import evaluate
from src.inference import embed, predict_proba
from src.model import load_models
from src.plots import donut_chart, proba_chart, speaker_chart, timeline_chart, trend_chart
from src.preprocessing import clean_text, missing_columns, prepare

st.set_page_config(page_title="Podcast Pulse · Urdu Emotions", page_icon="🎙️", layout="wide")
styles.inject()
styles.hero("🎙️ Podcast Pulse",
            "Emotion analysis for transcribed Urdu podcasts — per-clip emotions, trends over time and a timeline.",
            ["12 emotions", "multilingual-E5 + MLP", "runs on CPU"])


# ---------- helpers ----------
def analyse(df: pd.DataFrame, file_key: str) -> tuple[pd.DataFrame, float]:
    """Run the model once per uploaded file; results are kept in session_state."""
    cache = st.session_state.setdefault("results", {})
    if file_key in cache:
        return cache[file_key]
    art, tok, enc, clf = load_models()
    t0 = time.perf_counter()
    bar = st.progress(0.0, text="Starting…")
    X = embed([clean_text(t) for t in df["transcript"]], art, tok, enc,
              on_progress=lambda f, m: bar.progress(f, text=m))
    P = predict_proba(X, art, clf)
    bar.empty()
    out = df.copy()
    out["predicted_emotion"] = [art["classes"][i] for i in P.argmax(1)]
    out["confidence"] = P.max(1).round(3)
    cache[file_key] = (out, time.perf_counter() - t0)
    return cache[file_key]


def load_input():
    uploaded = st.file_uploader("Upload an episode CSV (columns: `start_s`, `transcript`)", type=["csv"])
    c1, _ = st.columns([1, 4])
    if c1.button("▶ Try a sample episode", disabled=not SAMPLE_CSV.exists(), width="stretch"):
        st.session_state["use_sample"] = True
    if uploaded is not None:
        st.session_state["use_sample"] = False
        return uploaded.getvalue(), uploaded.name
    if st.session_state.get("use_sample"):
        return SAMPLE_CSV.read_bytes(), "sample_episode.csv"
    return None, None


# ---------- sidebar ----------
with st.sidebar:
    st.markdown("### ⚙️ Controls")
    bin_minutes = st.select_slider("Trend bin size (minutes)", options=BIN_OPTIONS, value=BIN_MINUTES)
    min_conf = st.slider("Hide predictions below confidence", 0.0, 0.9, 0.0, 0.05)
    st.markdown("---")
    st.markdown("### ℹ️ About")
    st.caption("Clips are embedded with multilingual-E5-base and classified by an MLP trained on "
               "human-labelled Urdu podcast clips (focal loss + class-balanced sampling). "
               "Evaluation uses macro-F1 and UAR because ~60% of clips are neutral.")

tab_episode, tab_sentence, tab_about = st.tabs(["📊 Analyse an episode", "✍️ Try a sentence", "📘 About"])

# ================= episode analysis =================
def episode_view():
    raw_bytes, name = load_input()
    if raw_bytes is None:
        st.info("Upload a CSV or click **Try a sample episode** to start.")
        return
    if True:
        try:
            raw = pd.read_csv(pd.io.common.BytesIO(raw_bytes), encoding="utf-8-sig")
        except Exception as e:
            st.error(f"Could not read the file as CSV: {e}")
            return
        missing = missing_columns(raw)
        if missing:
            st.error(f"Missing required column(s): **{', '.join(missing)}**. Columns found: {', '.join(map(str, raw.columns))}")
            return
        data = prepare(raw)
        if data.empty:
            st.error("No rows with a valid `start_s` value were found.")
            return
        try:
            res, secs = analyse(data, hashlib.md5(raw_bytes).hexdigest())
        except FileNotFoundError as e:
            st.error(str(e))
            return
        classes = load_models()[0]["classes"]

        # ---- KPIs ----
        emo = res[res["predicted_emotion"] != "neutral"]
        b = (res["start_s"] // (bin_minutes * 60)).astype(int)
        peak_bin = (res["predicted_emotion"] != "neutral").groupby(b).mean().idxmax()
        k = st.columns(5)
        k[0].metric("Clips", len(res))
        k[1].metric("Length", f"{res['start_min'].max():.0f} min")
        k[2].metric("Emotional clips", f"{len(emo) / len(res):.0%}")
        k[3].metric("Dominant emotion", emo["predicted_emotion"].mode().iloc[0] if len(emo) else "neutral")
        k[4].metric("Most intense", f"{peak_bin * bin_minutes}–{(peak_bin + 1) * bin_minutes} min")
        st.caption(f"⏱️ Processed {len(res)} clips in **{secs:.1f} s** on CPU · file: `{name}`")

        # ---- filters ----
        chosen = st.multiselect("Show emotions", classes, default=[c for c in classes if c in set(res["predicted_emotion"])])
        view = res[res["predicted_emotion"].isin(chosen) & (res["confidence"] >= min_conf)]

        ov, tl, cl = st.tabs(["Overview", "Timeline", "Clips"])
        with ov:
            a, bcol = st.columns([2, 1])
            a.markdown(f"**Emotion trend · {bin_minutes}-minute bins**")
            a.plotly_chart(trend_chart(res, bin_minutes, classes), width="stretch")
            bcol.markdown("**Emotion mix**")
            bcol.plotly_chart(donut_chart(res), width="stretch")
            if "speaker" in res.columns and res["speaker"].nunique() > 1:
                st.markdown("**Emotions by speaker**")
                st.plotly_chart(speaker_chart(res), width="stretch")
            metrics = evaluate(res, classes)
            if metrics:
                st.markdown(f"**Live evaluation against `human_label`** ({metrics['n']} labelled clips)")
                m = st.columns(3)
                m[0].metric("Macro-F1", f"{metrics['macro_f1']:.3f}")
                m[1].metric("UAR", f"{metrics['uar']:.3f}")
                m[2].metric("Accuracy", f"{metrics['acc']:.3f}")

        with tl:
            st.markdown("**Per-clip emotion timeline** · bubble size = confidence · click a point to read the clip")
            event = st.plotly_chart(timeline_chart(view, classes), width="stretch",
                                    on_select="rerun", selection_mode="points", key="timeline")
            pts = event.selection.points if event and event.selection else []
            if pts:
                row = res.loc[int(pts[0]["customdata"][0])]
                color = EMOTION_COLORS.get(row["predicted_emotion"], "#999")
                st.markdown(f'<div class="card">{styles.badge(row["predicted_emotion"], color)} '
                            f'<span class="muted">&nbsp; {row["start_min"]:.1f} min · confidence {row["confidence"]:.2f}</span>'
                            f'<div class="urdu">{html.escape(str(row["transcript"]))}</div></div>', unsafe_allow_html=True)

        with cl:
            cols = [c for c in ["segment_id", "start_s", "speaker", "transcript", "predicted_emotion", "confidence"] if c in view.columns]
            st.dataframe(view[cols], width="stretch", height=420, hide_index=True,
                         column_config={"confidence": st.column_config.ProgressColumn("confidence", min_value=0, max_value=1, format="%.2f")})
            st.download_button("⬇️ Download predictions (CSV)", res[cols].to_csv(index=False).encode("utf-8-sig"),
                               file_name="emotion_predictions.csv", mime="text/csv")



with tab_episode:
    episode_view()

# ================= single sentence =================
with tab_sentence:
    st.markdown("Type or paste an Urdu sentence to see how the model reads it.")
    text = st.text_area("Urdu text", "مجھے امید ہے کہ آنے والا وقت ہم سب کے لیے بہتر ہوگا", height=110)
    if st.button("Analyse sentence", type="primary") and text.strip():
        try:
            art, tok, enc, clf = load_models()
        except FileNotFoundError as e:
            st.error(str(e))
            art = None
        if art is not None:
            P = predict_proba(embed([clean_text(text)], art, tok, enc), art, clf)[0]
            top = art["classes"][P.argmax()]
            st.markdown(f'<div class="card">Prediction: {styles.badge(top, EMOTION_COLORS.get(top, "#999"))} '
                        f'<span class="muted">&nbsp; confidence {P.max():.0%}</span>'
                        f'<div class="urdu">{html.escape(text)}</div></div>', unsafe_allow_html=True)
            st.plotly_chart(proba_chart(dict(zip(art["classes"], P))), width="stretch")

# ================= about =================
with tab_about:
    st.markdown("""
**What it does.** Predicts one of 12 emotions (neutral, anger, happy, sad, fear, surprise, disgust, contempt,
sarcastic, excited, sympathetic, hopeful) for every clip of a transcribed Urdu podcast and shows how emotions change over the episode.

**Input.** A CSV with `start_s` (clip start in seconds) and `transcript`. Optional: `speaker` (adds a speaker breakdown)
and `human_label` (adds live macro-F1 / UAR / accuracy).

**Model.** multilingual-E5-base sentence embeddings (mean pooling) → MLP trained with focal loss and a class-balanced
sampler on human-labelled clips, split by episode. Text only, so emotions carried by tone (sarcasm, sympathy) are the hardest.

**Privacy.** Uploaded files are processed in memory and not stored. The repository contains only code and model weights.
""")

st.markdown(f'<div class="footer">Podcast Pulse · Deep Learning Phase 2 · {TEAM}</div>', unsafe_allow_html=True)
