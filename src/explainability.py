"""Explainable recommendation summaries and lightweight plots."""

import pandas as pd
import plotly.graph_objects as go
from sklearn.inspection import permutation_importance


def create_feature_summary(model, data: pd.DataFrame, target_column: str = "k_level") -> pd.DataFrame:
    if target_column not in data:
        return pd.DataFrame(columns=["feature", "importance"])
    X = data.drop(columns=[target_column])
    y = data[target_column]
    result = permutation_importance(model, X, y, n_repeats=5, random_state=42)
    feature_names = X.columns
    return pd.DataFrame({
        "feature": feature_names,
        "importance": result.importances_mean,
    }).sort_values("importance", ascending=False)


def create_waterfall(patient_row: dict, probabilities: dict) -> go.Figure:
    labels = list(probabilities)
    values = [round(probability * 100, 1) for probability in probabilities.values()]
    figure = go.Figure(go.Bar(
        x=labels,
        y=values,
        marker_color=["#16a34a" if value == max(values) else "#94a3b8" for value in values],
        text=[f"{value:.1f}%" for value in values],
        textposition="outside",
    ))
    figure.update_layout(
        title="ML mobility-level probabilities",
        yaxis_title="Probability (%)",
        xaxis_title="Medicare K-Level",
        template="plotly_white",
        height=360,
        margin=dict(l=40, r=20, t=60, b=40),
    )
    return figure
