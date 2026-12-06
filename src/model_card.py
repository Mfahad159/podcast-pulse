"""Results of the trained models (from the Phase 2 notebook, held-out test episodes)."""

DATASET = {"clips": "50,490", "episodes": "305", "test_episodes": "61", "test_clips": "9,331", "hours": "≈324"}

# deployed model: E5 + MLP, focal loss + class-balanced sampler (chosen on validation), 12 classes
DEPLOYED = {"macro_f1": 0.157, "macro_f1_std": 0.003, "uar": 0.197, "uar_std": 0.012, "accuracy": 0.38, "random_uar": 1 / 12}

# per-class F1 of the deployed model on test episodes (seed 42)
PER_CLASS_F1 = {"neutral": 0.58, "happy": 0.24, "hopeful": 0.24, "anger": 0.23, "sad": 0.17, "contempt": 0.11,
                "sarcastic": 0.09, "surprise": 0.08, "fear": 0.06, "sympathetic": 0.05, "excited": 0.04, "disgust": 0.01}

# 12-class results, multilingual-E5 encoder (mean ± std over 3 seeds)
MODEL_TABLE = [
    {"Model": "Logistic regression (baseline)", "Macro-F1": "0.134 ± 0.006", "UAR": "0.203 ± 0.009"},
    {"Model": "MLP, plain loss", "Macro-F1": "0.147 ± 0.002", "UAR": "0.137 ± 0.002"},
    {"Model": "MLP, class-weighted loss", "Macro-F1": "0.163 ± 0.003", "UAR": "0.252 ± 0.002"},
    {"Model": "MLP, focal loss + balanced sampler (deployed)", "Macro-F1": "0.157 ± 0.003", "UAR": "0.197 ± 0.012"},
]

# trained on Qwen (LLM) labels vs on human labels, both tested on human labels, 7 classes, E5 MLP weighted
QWEN_VS_HUMAN = {"kappa": 0.176, "qwen_trained_f1": 0.223, "human_trained_f1": 0.234,
                 "qwen_neutral_share": 0.90, "human_neutral_share": 0.605}
QWEN_RECALL = {"neutral": 0.96, "anger": 0.39, "sadness": 0.13, "fear": 0.09, "surprise": 0.09,
               "happiness": 0.08, "disgust": 0.01}
GENRE = {"clip_f1": 0.343, "episode_f1": 0.63, "episode_acc": 0.78}
