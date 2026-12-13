"""Interactive Plotly visualization builders for the Streamlit dashboard."""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from src.data_preprocessing import FEATURE_LABELS, NUMERICAL_FEATURES, POSITIVE_CLASS, TARGET_COLUMN

PLACED_COLOR = "#10B981"
NOT_PLACED_COLOR = "#EF4444"
ACCENT_BLUE = "#3B82F6"
ACCENT_PURPLE = "#8B5CF6"
COLOR_MAP = {"Placed": PLACED_COLOR, "Not Placed": NOT_PLACED_COLOR}


def _apply_clean_layout(fig: go.Figure, title: str, height: int = 400) -> go.Figure:
    fig.update_layout(
        title=dict(text=title, font=dict(size=16)),
        height=height,
        margin=dict(l=30, r=20, t=55, b=35),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    return fig


def plot_placement_distribution(df: pd.DataFrame) -> go.Figure:
    """Donut chart showing Placed vs Not Placed student counts."""
    counts = df[TARGET_COLUMN].value_counts().reset_index()
    counts.columns = ["Status", "Count"]
    fig = px.pie(
        counts,
        names="Status",
        values="Count",
        hole=0.52,
        color="Status",
        color_discrete_map=COLOR_MAP,
    )
    fig.update_traces(textinfo="label+percent+value", textposition="outside")
    return _apply_clean_layout(fig, "Overall Placement Distribution", height=380)


def plot_academic_boxplot(df: pd.DataFrame, feature: str) -> go.Figure:
    """Box + strip plot of a numerical academic/test score split by placement status."""
    label = FEATURE_LABELS.get(feature, feature)
    fig = px.box(
        df,
        x=TARGET_COLUMN,
        y=feature,
        color=TARGET_COLUMN,
        color_discrete_map=COLOR_MAP,
        points="all",
        labels={TARGET_COLUMN: "Placement Status", feature: label},
    )
    return _apply_clean_layout(fig, f"{label} vs Placement Status", height=400)


def plot_categorical_placement_bar(df: pd.DataFrame, col: str, title: str | None = None) -> go.Figure:
    """Grouped bar chart of placement counts and rate annotation for a categorical feature."""
    ct = (
        df.groupby([col, TARGET_COLUMN], observed=False)
        .size()
        .reset_index(name="Count")
    )
    totals = ct.groupby(col)["Count"].transform("sum")
    ct["Percentage"] = (ct["Count"] / totals * 100).round(1)
    label = FEATURE_LABELS.get(col, col)

    fig = px.bar(
        ct,
        x=col,
        y="Count",
        color=TARGET_COLUMN,
        barmode="group",
        text=ct.apply(lambda r: f"{int(r['Count'])} ({r['Percentage']}%)", axis=1),
        color_discrete_map=COLOR_MAP,
        labels={col: label, "Count": "Students", TARGET_COLUMN: "Status"},
    )
    fig.update_traces(textposition="outside")
    return _apply_clean_layout(fig, title or f"Placement Outcome by {label}", height=400)


def plot_numerical_histogram(df: pd.DataFrame, feature: str) -> go.Figure:
    """Overlaid histogram of a numerical feature by placement status."""
    label = FEATURE_LABELS.get(feature, feature)
    fig = px.histogram(
        df,
        x=feature,
        color=TARGET_COLUMN,
        nbins=20,
        barmode="overlay",
        opacity=0.72,
        color_discrete_map=COLOR_MAP,
        labels={feature: label, TARGET_COLUMN: "Status"},
    )
    return _apply_clean_layout(fig, f"Distribution of {label}", height=380)


def plot_salary_distribution(df: pd.DataFrame) -> go.Figure:
    """Histogram with marginal box plot for placed students' salaries."""
    placed = df[df[TARGET_COLUMN] == POSITIVE_CLASS].dropna(subset=["salary"])
    fig = px.histogram(
        placed,
        x="salary",
        nbins=22,
        marginal="box",
        color_discrete_sequence=[ACCENT_BLUE],
        labels={"salary": "Annual Salary (INR)"},
    )
    return _apply_clean_layout(
        fig, f"Salary Distribution Among Placed Students (n = {len(placed)})", height=420
    )


def plot_salary_by_category(df: pd.DataFrame, col: str) -> go.Figure:
    """Box plot comparing placed students' salaries across a categorical feature."""
    placed = df[df[TARGET_COLUMN] == POSITIVE_CLASS].dropna(subset=["salary"])
    label = FEATURE_LABELS.get(col, col)
    fig = px.box(
        placed,
        x=col,
        y="salary",
        color=col,
        points="all",
        labels={col: label, "salary": "Annual Salary (INR)"},
    )
    return _apply_clean_layout(fig, f"Placed Salary by {label}", height=400)


def plot_correlation_heatmap(df: pd.DataFrame) -> go.Figure:
    """Interactive correlation heatmap for numerical features and placement indicator."""
    corr_df = df[NUMERICAL_FEATURES].copy()
    corr_df["is_placed"] = (df[TARGET_COLUMN] == POSITIVE_CLASS).astype(int)
    corr = corr_df.corr().round(2)

    labels = [FEATURE_LABELS.get(c, "Placed (1/0)") for c in corr.columns]
    fig = px.imshow(
        corr.values,
        x=labels,
        y=labels,
        text_auto=True,
        color_continuous_scale="RdBu_r",
        zmin=-1,
        zmax=1,
    )
    return _apply_clean_layout(fig, "Correlation Matrix (Numerical Features & Placement)", height=460)


def plot_model_comparison(results_df: pd.DataFrame) -> go.Figure:
    """Grouped bar chart comparing Accuracy, Precision, Recall, F1, and ROC-AUC across models."""
    metrics = ["test_accuracy", "test_precision", "test_recall", "test_f1", "test_roc_auc"]
    melted = results_df.melt(
        id_vars=["model_name"],
        value_vars=metrics,
        var_name="Metric",
        value_name="Score",
    )
    metric_names = {
        "test_accuracy": "Accuracy",
        "test_precision": "Precision",
        "test_recall": "Recall",
        "test_f1": "F1-Score",
        "test_roc_auc": "ROC-AUC",
    }
    melted["Metric"] = melted["Metric"].map(metric_names)
    fig = px.bar(
        melted,
        x="model_name",
        y="Score",
        color="Metric",
        barmode="group",
        text=melted["Score"].round(3),
        labels={"model_name": "Model", "Score": "Test Score"},
    )
    fig.update_yaxes(range=[0, 1.08])
    fig.update_traces(textposition="outside")
    return _apply_clean_layout(fig, "Model Performance Comparison on Held-Out Test Set", height=440)


def plot_confusion_matrix(cm: list[list[int]] | np.ndarray, model_name: str) -> go.Figure:
    """Annotated confusion matrix heatmap."""
    labels = ["Not Placed (0)", "Placed (1)"]
    fig = px.imshow(
        cm,
        x=labels,
        y=labels,
        text_auto=True,
        color_continuous_scale="Blues",
        labels=dict(x="Predicted Label", y="Actual Label", color="Count"),
    )
    return _apply_clean_layout(fig, f"Confusion Matrix — {model_name}", height=380)
