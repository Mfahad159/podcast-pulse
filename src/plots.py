"""Charts: emotion share per time bin, and a per-clip timeline."""
import pandas as pd
import plotly.express as px

from src.config import BIN_MINUTES


def trend_chart(df: pd.DataFrame):
    shares = (pd.crosstab(df["time_bin"], df["predicted_emotion"], normalize="index")
              .reset_index().melt(id_vars="time_bin", var_name="emotion", value_name="share"))
    shares["minute"] = shares["time_bin"] * BIN_MINUTES
    fig = px.area(shares, x="minute", y="share", color="emotion",
                  labels={"minute": "minutes from start", "share": "share of clips"})
    fig.update_layout(yaxis_tickformat=".0%", legend_title_text="")
    return fig


def timeline_chart(df: pd.DataFrame, classes: list[str]):
    fig = px.scatter(df, x="start_min", y="predicted_emotion", color="predicted_emotion",
                     hover_data={"confidence": True, "start_min": ":.1f"},
                     labels={"start_min": "minutes from start", "predicted_emotion": "emotion"},
                     category_orders={"predicted_emotion": classes})
    fig.update_traces(marker={"size": 9})
    fig.update_layout(showlegend=False)
    return fig
