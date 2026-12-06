"""Turn predictions into plain-language sentences for non-experts."""
import pandas as pd

TONE = {"anger": "angry", "happy": "happy", "sad": "sad", "fear": "fearful", "surprise": "surprised",
        "disgust": "disapproving", "contempt": "contemptuous", "sarcastic": "sarcastic", "excited": "excited",
        "sympathetic": "sympathetic", "hopeful": "hopeful", "neutral": "calm/neutral"}


def episode_story(res: pd.DataFrame, bin_minutes: int) -> list[str]:
    n = len(res)
    emo_mask = res["predicted_emotion"] != "neutral"
    share = emo_mask.mean()
    lines = []
    mood = "mostly calm and informational" if share < 0.35 else "fairly emotional" if share < 0.6 else "highly emotional"
    lines.append(f"This episode is <b>{mood}</b>: about <b>{share:.0%}</b> of its {n} clips carry a clear emotion; the rest sound neutral.")
    if emo_mask.any():
        top = res.loc[emo_mask, "predicted_emotion"].value_counts()
        first = top.index[0]
        lines.append(f"The most common emotion is <b>{first}</b> ({top.iloc[0]} clips)"
                     + (f", followed by <b>{top.index[1]}</b> ({top.iloc[1]} clips)." if len(top) > 1 else "."))
        b = (res["start_s"] // (bin_minutes * 60)).astype(int)
        peak = emo_mask.groupby(b).mean()
        pb = peak.idxmax()
        lines.append(f"The conversation is most intense between <b>minute {pb * bin_minutes} and {(pb + 1) * bin_minutes}</b>, "
                     f"where {peak.max():.0%} of clips are emotional.")
        half = len(res) // 2
        a, z = emo_mask.iloc[:half].mean(), emo_mask.iloc[half:].mean()
        if abs(a - z) >= 0.08:
            lines.append(f"The episode becomes <b>{'more' if z > a else 'less'} emotional</b> in its second half "
                         f"({a:.0%} → {z:.0%} emotional clips).")
    low = (res["confidence"] < 0.35).mean()
    lines.append(f"The model is unsure (confidence below 35%) on <b>{low:.0%}</b> of clips — treat those predictions as rough guesses.")
    return lines
