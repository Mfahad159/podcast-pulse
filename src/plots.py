"""Charts. Every chart uses the same colour per emotion (config.EMOTION_COLORS)."""
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from src.config import EMOTION_COLORS

LAYOUT = dict(template="plotly_white", margin=dict(l=10, r=10, t=30, b=10),
              font=dict(family="Source Sans Pro, sans-serif", size=13, color="#31333F"), legend_title_text="")


def trend_chart(df: pd.DataFrame, bin_minutes: int, classes: list[str]):
    b = (df["start_s"] // (bin_minutes * 60)).astype(int)
    shares = (pd.crosstab(b, df["predicted_emotion"], normalize="index")
              .reindex(columns=[c for c in classes if c in df["predicted_emotion"].unique()], fill_value=0)
              .reset_index().rename(columns={"start_s": "bin"}))
    shares = shares.melt(id_vars=shares.columns[0], var_name="emotion", value_name="share")
    shares["minute"] = shares.iloc[:, 0] * bin_minutes
    fig = px.area(shares, x="minute", y="share", color="emotion", color_discrete_map=EMOTION_COLORS,
                  labels={"minute": "minutes from start", "share": "share of clips"})
    fig.update_layout(**LAYOUT, yaxis_tickformat=".0%", height=380, hovermode="x unified")
    return fig


def timeline_chart(df: pd.DataFrame, classes: list[str]):
    d = df.assign(snippet=df["transcript"].str.slice(0, 80) + "…", row=df.index)
    fig = px.scatter(d, x="start_min", y="predicted_emotion", color="predicted_emotion",
                     size="confidence", size_max=16, color_discrete_map=EMOTION_COLORS,
                     custom_data=["row"], hover_data={"confidence": ":.2f", "snippet": True, "row": False,
                                                       "start_min": ":.1f", "predicted_emotion": False},
                     labels={"start_min": "minutes from start", "predicted_emotion": ""},
                     category_orders={"predicted_emotion": classes[::-1]})
    fig.update_layout(**LAYOUT, showlegend=False, height=430)
    return fig


def donut_chart(df: pd.DataFrame):
    counts = df["predicted_emotion"].value_counts()
    fig = go.Figure(go.Pie(labels=counts.index, values=counts.values, hole=.62, sort=False,
                           marker=dict(colors=[EMOTION_COLORS.get(e, "#999") for e in counts.index])))
    fig.update_layout(**{**LAYOUT, "margin": dict(l=10, r=10, t=10, b=10)}, height=330,
                      annotations=[dict(text=f"<b>{len(df)}</b><br>clips", showarrow=False, font_size=16)])
    return fig


def speaker_chart(df: pd.DataFrame):
    s = pd.crosstab(df["speaker"], df["predicted_emotion"], normalize="index").reset_index()
    s = s.melt(id_vars="speaker", var_name="emotion", value_name="share")
    fig = px.bar(s, x="share", y="speaker", color="emotion", orientation="h", color_discrete_map=EMOTION_COLORS)
    fig.update_layout(**LAYOUT, xaxis_tickformat=".0%", height=120 + 45 * df["speaker"].nunique(), barmode="stack")
    return fig


def proba_chart(probs: dict[str, float]):
    s = pd.Series(probs).sort_values()
    fig = go.Figure(go.Bar(x=s.values, y=s.index, orientation="h",
                           marker_color=[EMOTION_COLORS.get(e, "#999") for e in s.index],
                           text=[f"{v:.0%}" for v in s.values], textposition="outside"))
    fig.update_layout(**LAYOUT, height=420, xaxis=dict(tickformat=".0%", range=[0, min(1, s.max() * 1.25 + .05)]))
    return fig
