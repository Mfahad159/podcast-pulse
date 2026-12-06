# 🎙️ Podcast Pulse: Emotion, Genre and Time Trends in Urdu Podcasts

**Live app:** https://podcast-pulse-urdu.streamlit.app/
**Course:** Deep Learning (BS CS), Phase 2 project
**Team:** Muhammad Fahad (23F-0696) · Muhammad Haseeb (23F-0761)

We classify the emotion of every ~24-second clip of transcribed Urdu podcasts, predict each episode's genre, and study how emotions change over time across genres. Every experiment is run twice: once with **weak labels from an LLM (Qwen, 7 classes)** and once with **human labels (12 classes)**. Both are always evaluated against **human labels on held-out episodes**.

---

## 📊 Key results at a glance

| What | Result |
|---|---|
| Dataset | 50,490 clips · 305 episodes · ≈324 hours · split **by episode** (244 train / 61 test) |
| Qwen vs human agreement | Cohen's **κ = 0.176** (Qwen labels 90% of clips neutral vs 61% for humans) |
| Best emotion model, 12 classes | **Macro-F1 0.163**, **UAR 0.252** (E5 + MLP, class-weighted loss; random UAR = 0.083) |
| Deployed emotion model | E5 + MLP, focal loss + class-balanced sampler (chosen on validation): F1 0.157, UAR 0.197, accuracy 38% |
| Genre, clip level | Macro-F1 **0.343**, UAR 0.463 |
| Genre, episode level | Macro-F1 **≈0.63**, accuracy **≈0.78** |
| Emotion trends | No genre pair differs significantly with human labels; **3 of 21 pairs do with Qwen labels** |

> **Why not just accuracy?** About 60% of clips are neutral, so a model that always answers "neutral" already gets ~60% accuracy. We therefore report **macro-F1** and **UAR** (unweighted average recall), which count every emotion equally.

---

## 🧪 Method

1. **Data cleaning:** merged 308 CSVs, mapped free-text labels to the official 12 emotions, 7 Qwen classes and 13 genres, and removed Whisper repetition loops.
2. **Embeddings (Task 1):** `xlm-roberta-base` and `intfloat/multilingual-e5-base`, fp16 on a T4 GPU, mean and CLS pooling, cached to disk. A 2-D autoencoder is used for visualisation.
3. **Classifiers (Tasks 2–3):** logistic regression baseline and a PyTorch MLP (768→256→classes) trained with plain CE, class-weighted CE, or **focal loss + our own class-balanced sampler** (advanced component). Early stopping on validation macro-F1; **3 seeds** (42, 123, 2024).
4. **Trends (Task 4):** share of each emotion per 5-minute bin, mean ± 95% CI across episodes per genre, emotion-transition matrices, and a permutation test (2,000 permutations, Bonferroni α = 0.0024).
5. **App (Task 5):** Streamlit app that runs on a free CPU (this repository).

---

## 🎭 Emotion classification (macro-F1, mean ± std over 3 seeds)

Trained on Qwen labels (7 classes) or human labels (7 or 12 classes); **always tested on human labels** of the 61 held-out episodes.

| Encoder | Model | Qwen-7 | Human-7 | Human-12 | Human-12 UAR |
|---|---|---|---|---|---|
| E5 | Logistic regression | 0.211 ± 0.002 | 0.213 ± 0.004 | 0.134 ± 0.006 | 0.203 ± 0.009 |
| E5 | MLP, plain CE | 0.142 ± 0.002 | 0.229 ± 0.007 | 0.147 ± 0.002 | 0.137 ± 0.002 |
| E5 | MLP, weighted CE | **0.223 ± 0.010** | 0.234 ± 0.008 | **0.163 ± 0.003** | **0.252 ± 0.002** |
| E5 | MLP, focal + balanced sampler | 0.204 ± 0.015 | **0.237 ± 0.010** | 0.157 ± 0.003 | 0.197 ± 0.012 |
| XLM-R | Logistic regression | 0.204 ± 0.003 | 0.201 ± 0.002 | 0.132 ± 0.011 | 0.191 ± 0.017 |
| XLM-R | MLP, plain CE | 0.137 ± 0.003 | 0.200 ± 0.008 | 0.131 ± 0.003 | 0.126 ± 0.002 |
| XLM-R | MLP, weighted CE | 0.214 ± 0.006 | 0.213 ± 0.008 | 0.130 ± 0.002 | 0.201 ± 0.004 |
| XLM-R | MLP, focal + balanced sampler | 0.207 ± 0.013 | 0.226 ± 0.012 | 0.155 ± 0.003 | 0.200 ± 0.024 |

### Ablations (E5, MLP focal + balanced sampler, macro-F1)

| Variant | Qwen-7 | Human-7 | Human-12 |
|---|---|---|---|
| Cleaned text, mean pooling | 0.204 ± 0.015 | 0.237 ± 0.010 | 0.157 ± 0.003 |
| Cleaned text, CLS pooling | 0.196 ± 0.006 | 0.234 ± 0.003 | 0.155 ± 0.003 |
| Raw text, mean pooling | 0.203 ± 0.004 | 0.239 ± 0.006 | **0.168 ± 0.010** |

### Per-emotion F1 of the deployed model (test episodes)

| neutral | happy | hopeful | anger | sad | contempt | sarcastic | surprise | fear | sympathetic | excited | disgust |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 0.58 | 0.24 | 0.24 | 0.23 | 0.17 | 0.11 | 0.09 | 0.08 | 0.06 | 0.05 | 0.04 | 0.01 |

Every emotion leaks heavily into *neutral* (29–51% of each row of the confusion matrix). Disgust, contempt and sarcasm are mostly confused with anger.

### How well does Qwen match humans? (recall per human emotion)

| neutral | anger | sadness | fear | surprise | happiness | disgust |
|---|---|---|---|---|---|---|
| 0.96 | 0.39 | 0.13 | 0.09 | 0.09 | 0.08 | 0.01 |

---

## 🗂️ Genre classification

**Clip level** (macro-F1 / UAR, mean ± std):

| Encoder | Model | Macro-F1 | UAR |
|---|---|---|---|
| E5 | Logistic regression | 0.319 ± 0.015 | 0.425 ± 0.007 |
| E5 | MLP, weighted CE | **0.343 ± 0.011** | **0.463 ± 0.011** |
| E5 | MLP, focal + balanced sampler | 0.342 ± 0.015 | 0.446 ± 0.018 |
| XLM-R | Logistic regression | 0.290 ± 0.015 | 0.398 ± 0.006 |
| XLM-R | MLP, weighted CE | 0.304 ± 0.014 | 0.436 ± 0.003 |
| XLM-R | MLP, focal + balanced sampler | 0.310 ± 0.012 | 0.416 ± 0.010 |

**Episode level** (clip predictions combined, macro-F1):

| Encoder | Model | Majority vote | Averaged probabilities | Accuracy (avg) |
|---|---|---|---|---|
| E5 | Logistic regression | 0.639 ± 0.020 | 0.641 ± 0.016 | 0.767 |
| E5 | MLP, weighted CE | 0.600 ± 0.026 | 0.625 ± 0.034 | 0.780 |
| E5 | MLP, focal + balanced sampler | 0.609 ± 0.030 | 0.632 ± 0.045 | 0.786 |
| XLM-R | MLP, weighted CE | 0.628 ± 0.088 | **0.675 ± 0.065** | 0.780 |

Best per-genre F1: politics 0.66 · showbiz 0.59 · business 0.58. Hardest: information technology 0.18 (39% predicted as business) and social cultural issues 0.19 (a catch-all genre).

---

## ⏱️ Emotion trends over time

| Genre | Emotional clips (human) | Emotional clips (Qwen) | Trend correlation |
|---|---|---|---|
| Politics | 37% | 9% | 0.88 |
| Business | 42% | 7% | 0.70 |
| Social cultural issues | 50% | 13% | 0.32 |
| Showbiz | 50% | 13% | 0.57 |
| Religious | 31% | 14% | 0.96 |
| Health | 43% | 7% | 0.51 |
| Crime | 46% | 14% | 0.84 |

- Most genres open with a more emotional first 5 minutes (introductions), then settle.
- Neutral is the stickiest state (P(neutral→neutral) = 0.68–0.84). An emotional clip is more often followed by neutral than by the same emotion.
- **Permutation test:** with human labels, no genre pair differs after Bonferroni correction (lowest p = 0.008, politics vs social). With Qwen labels, business differs from social (p = 0.0005), showbiz (p = 0.0010) and religious (p = 0.0015). **The conclusion depends on the label source.**

---

## 💡 Findings

1. **Weak labels are a decent training signal:** models trained on Qwen labels are only slightly worse than models trained on human labels (0.223 vs 0.234 macro-F1, 7 classes), even though κ = 0.18.
2. **But weak labels distort analysis:** Qwen's trends make genres look different when human labels show they are not.
3. **Imbalance handling is essential:** plain cross-entropy collapses to "neutral" (UAR 0.137 vs 0.252 with class weights).
4. **Negative results:** focal loss + balanced sampler did not beat simple class weighting on 12 classes. Removing Whisper loops did not help.
5. **Text is not enough for tone-based emotions** (sarcasm, sympathy, disgust): audio features are the natural next step.

---

## 🖥️ The app

Upload a CSV with `start_s` and `transcript` (optional: `speaker`, `human_label`) and get:
- a plain-language summary of the episode
- an emotion trend chart (2/5/10-minute windows), an emotion mix and a speaker breakdown
- a clickable per-clip timeline and a downloadable prediction table
- single-sentence analysis and a model-results page

### Run locally
```bash
python -m venv .venv
.venv\Scripts\activate            # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

## 📁 Repository structure
```
app.py                    Streamlit app (pages + navbar)
src/                      config, preprocessing, model, inference, plots, summary, styles, model_card
models/emotion_model.pt   trained classifier + scaler (text encoder downloads from Hugging Face)
notebooks/DLP_Phase2.ipynb  full training and analysis notebook (Kaggle, T4 GPU)
assets/sample_episode.csv made-up demo file (not project data)
```

**Data policy:** this repository contains only code, model weights and a made-up sample. No project data, audio or labels are included.
