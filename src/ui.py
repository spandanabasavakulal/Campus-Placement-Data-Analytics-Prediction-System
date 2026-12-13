"""Shared Streamlit UI styling, cached loaders, and KPI card helpers."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import streamlit as st

from src.data_preprocessing import load_dataset
from src.prediction import load_model_metrics, load_trained_model

PROJECT_ROOT = Path(__file__).resolve().parent.parent
LOGO_PATH = PROJECT_ROOT / "assets" / "logo.png"

CUSTOM_CSS = """
<style>
    .block-container {
        padding-top: 1.8rem;
        padding-bottom: 2.5rem;
    }
    .kpi-card {
        background: linear-gradient(135deg, rgba(30, 41, 59, 0.85), rgba(15, 23, 42, 0.95));
        border: 1px solid rgba(148, 163, 184, 0.2);
        border-radius: 12px;
        padding: 1.1rem 1.25rem;
        box-shadow: 0 4px 14px rgba(0, 0, 0, 0.12);
    }
    .kpi-label {
        font-size: 0.82rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.04em;
        color: #94A3B8;
        margin-bottom: 0.35rem;
    }
    .kpi-value {
        font-size: 1.75rem;
        font-weight: 700;
        color: #F8FAFC;
        line-height: 1.2;
    }
    .kpi-sub {
        font-size: 0.8rem;
        color: #38BDF8;
        margin-top: 0.3rem;
    }
    .section-divider {
        border-top: 1px solid rgba(148, 163, 184, 0.2);
        margin: 1.5rem 0;
    }
    .insight-box {
        background: rgba(15, 118, 110, 0.10);
        border-left: 4px solid #10B981;
        padding: 0.9rem 1.1rem;
        border-radius: 6px;
        margin-bottom: 0.75rem;
    }
    .warning-box {
        background: rgba(245, 158, 11, 0.10);
        border-left: 4px solid #F59E0B;
        padding: 0.9rem 1.1rem;
        border-radius: 6px;
        margin-bottom: 0.75rem;
    }
</style>
"""


def setup_page(title: str, icon: str = "🎓") -> None:
    """Configure page metadata, inject shared CSS, and render sidebar footer."""
    st.set_page_config(
        page_title=f"{title} | Campus Placement Analytics",
        page_icon=icon,
        layout="wide",
        initial_sidebar_state="expanded",
    )
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

    with st.sidebar:
        if LOGO_PATH.exists():
            st.image(str(LOGO_PATH), width=140)
        st.markdown("### Campus Placement Analytics")
        st.caption("Data Analytics & ML Prediction System")
        st.divider()
        st.caption("Dataset: Kaggle Campus Recruitment (n = 215)")
        st.caption("Built with Python, Scikit-learn, Plotly & Streamlit")


@st.cache_data
def get_cached_dataset() -> pd.DataFrame:
    """Load and cache the validated campus placement dataset."""
    return load_dataset()


@st.cache_resource
def get_cached_model():
    """Load and cache the persisted Joblib ML pipeline."""
    return load_trained_model()


@st.cache_data
def get_cached_metrics() -> dict:
    """Load and cache saved model comparison metrics."""
    return load_model_metrics()


def render_kpi_card(label: str, value: str, subtext: str = "") -> None:
    """Render a styled SaaS-style KPI metric card."""
    sub_html = f'<div class="kpi-sub">{subtext}</div>' if subtext else ""
    st.markdown(
        f"""
        <div class="kpi-card">
            <div class="kpi-label">{label}</div>
            <div class="kpi-value">{value}</div>
            {sub_html}
        </div>
        """,
        unsafe_allow_html=True,
    )
