"""Premium Streamlit dashboard for the FastAPI sentiment analysis service."""

from __future__ import annotations

import os
from typing import Any

import plotly.graph_objects as go
import requests
import streamlit as st


API_URL = os.getenv("SENTIMENT_API_URL", "http://127.0.0.1:8000/analyze")


st.set_page_config(
    page_title="Sentiment Analysis Dashboard",
    page_icon="✨",
    layout="centered",
    initial_sidebar_state="collapsed",
)


CUSTOM_CSS = """
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

    :root {
        --bg-0: #02040a;
        --bg-1: #06152d;
        --bg-2: #0b2448;
        --panel: rgba(7, 18, 38, 0.78);
        --panel-border: rgba(98, 179, 255, 0.22);
        --text: #f5f9ff;
        --muted: #9fb7d4;
        --accent: #62b3ff;
        --accent-strong: #2f8cff;
        --positive: #21d07a;
        --negative: #ff4d67;
    }

    html, body, [data-testid="stAppViewContainer"] {
        font-family: 'Inter', sans-serif;
        color: var(--text);
        background:
            radial-gradient(circle at 20% 12%, rgba(47, 140, 255, 0.28), transparent 34%),
            linear-gradient(135deg, var(--bg-0) 0%, var(--bg-1) 48%, var(--bg-2) 100%);
    }

    [data-testid="stHeader"],
    [data-testid="stToolbar"],
    [data-testid="stDecoration"] {
        background: transparent;
    }

    .block-container {
        max-width: 980px;
        padding-top: 3rem;
        padding-bottom: 2rem;
    }

    .container {
        text-align: center;
        padding: 2.5rem 1.25rem 1.25rem;
    }

    .eyebrow {
        color: var(--accent);
        font-size: 0.78rem;
        font-weight: 700;
        letter-spacing: 0.16em;
        text-transform: uppercase;
        margin-bottom: 0.8rem;
    }

    .title {
        color: var(--text);
        font-size: clamp(2.4rem, 6vw, 4.8rem);
        font-weight: 800;
        line-height: 1.02;
        margin: 0;
    }

    .subtitle {
        max-width: 680px;
        color: var(--muted);
        font-size: 1.08rem;
        line-height: 1.65;
        margin: 1rem auto 0;
    }

    .card {
        border: 1px solid var(--panel-border);
        background: var(--panel);
        border-radius: 22px;
        padding: 1.5rem;
        box-shadow: 0 24px 70px rgba(0, 0, 0, 0.36);
        backdrop-filter: blur(18px);
    }

    .result-card {
        margin-top: 1.5rem;
        text-align: center;
    }

    .result-label {
        color: var(--muted);
        font-size: 0.78rem;
        font-weight: 700;
        letter-spacing: 0.14em;
        text-transform: uppercase;
    }

    .sentiment {
        font-size: clamp(2rem, 5vw, 3.8rem);
        font-weight: 800;
        margin: 0.25rem 0;
    }

    .positive {
        color: var(--positive);
        text-shadow: 0 0 32px rgba(33, 208, 122, 0.28);
    }

    .negative {
        color: var(--negative);
        text-shadow: 0 0 32px rgba(255, 77, 103, 0.28);
    }

    .confidence {
        color: var(--text);
        font-size: 1.15rem;
        font-weight: 600;
    }

    .footer {
        color: var(--muted);
        font-size: 0.9rem;
        text-align: center;
        margin-top: 2rem;
    }

    .button {
        border-radius: 999px;
        font-weight: 800;
    }

    [data-testid="stForm"] {
        border: 1px solid var(--panel-border);
        background: var(--panel);
        border-radius: 22px;
        padding: 1.5rem;
        box-shadow: 0 24px 70px rgba(0, 0, 0, 0.36);
        backdrop-filter: blur(18px);
    }

    div[data-testid="stTextArea"] textarea {
        min-height: 170px;
        color: var(--text);
        caret-color: var(--accent);
        background: rgba(2, 8, 20, 0.72);
        border: 1px solid rgba(98, 179, 255, 0.28);
        border-radius: 20px;
        padding: 1.15rem 1.2rem;
        font-size: 1rem;
        line-height: 1.6;
        box-shadow: inset 0 0 0 1px rgba(255, 255, 255, 0.02);
    }

    div[data-testid="stTextArea"] textarea:focus {
        border-color: var(--accent);
        box-shadow: 0 0 0 3px rgba(98, 179, 255, 0.16);
    }

    div[data-testid="stTextArea"] label {
        color: var(--text);
        font-weight: 700;
    }

    div.stButton > button,
    div[data-testid="stFormSubmitButton"] button {
        width: 100%;
        min-height: 3.35rem;
        color: #ffffff;
        background: linear-gradient(135deg, var(--accent-strong), #68c7ff);
        border: 0;
        border-radius: 999px;
        font-size: 1rem;
        font-weight: 800;
        letter-spacing: 0.02em;
        box-shadow: 0 16px 42px rgba(47, 140, 255, 0.35);
        transition: transform 160ms ease, box-shadow 160ms ease, filter 160ms ease;
    }

    div.stButton > button:hover,
    div[data-testid="stFormSubmitButton"] button:hover {
        color: #ffffff;
        transform: translateY(-2px);
        filter: brightness(1.05);
        box-shadow: 0 22px 52px rgba(47, 140, 255, 0.45);
    }

    div.stButton > button:active,
    div[data-testid="stFormSubmitButton"] button:active {
        transform: translateY(0);
    }

    [data-testid="stAlert"] {
        border-radius: 16px;
        background: rgba(7, 18, 38, 0.88);
        border: 1px solid rgba(98, 179, 255, 0.22);
        color: var(--text);
    }
</style>
"""


def clamp_probability(value: float) -> float:
    """Keep model confidence within a safe 0 to 1 range for visualization."""
    return max(0.0, min(1.0, value))


def call_sentiment_api(text: str) -> dict[str, Any]:
    """Send user text to the FastAPI sentiment endpoint."""
    response = requests.post(API_URL, json={"text": text}, timeout=20)
    response.raise_for_status()
    return response.json()


def confidence_by_class(sentiment: str, confidence: float) -> tuple[float, float]:
    """Infer positive and negative probabilities from the API confidence."""
    confidence = clamp_probability(confidence)
    if sentiment == "positive":
        return confidence, 1.0 - confidence
    return 1.0 - confidence, confidence


def build_bar_chart(positive_score: float, negative_score: float) -> go.Figure:
    """Create a horizontal confidence bar chart."""
    fig = go.Figure(
        data=[
            go.Bar(
                x=[positive_score * 100, negative_score * 100],
                y=["Positive", "Negative"],
                orientation="h",
                marker=dict(color=["#21d07a", "#ff4d67"], line=dict(width=0)),
                text=[f"{positive_score * 100:.1f}%", f"{negative_score * 100:.1f}%"],
                textposition="auto",
                hovertemplate="%{y}: %{x:.1f}%<extra></extra>",
            )
        ]
    )
    fig.update_layout(
        height=280,
        margin=dict(l=10, r=10, t=20, b=10),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#f5f9ff", family="Inter"),
        xaxis=dict(range=[0, 100], showgrid=True, gridcolor="rgba(98,179,255,0.12)", ticksuffix="%"),
        yaxis=dict(showgrid=False),
        bargap=0.34,
    )
    return fig


def build_gauge(confidence: float, sentiment: str) -> go.Figure:
    """Create a gauge-style confidence visualization."""
    color = "#21d07a" if sentiment == "positive" else "#ff4d67"
    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=confidence * 100,
            number={"suffix": "%", "font": {"size": 42, "color": "#f5f9ff"}},
            gauge={
                "axis": {"range": [0, 100], "tickcolor": "#9fb7d4"},
                "bar": {"color": color, "thickness": 0.28},
                "bgcolor": "rgba(255,255,255,0.04)",
                "borderwidth": 0,
                "steps": [
                    {"range": [0, 40], "color": "rgba(255, 77, 103, 0.18)"},
                    {"range": [40, 70], "color": "rgba(98, 179, 255, 0.14)"},
                    {"range": [70, 100], "color": "rgba(33, 208, 122, 0.18)"},
                ],
            },
            title={"text": "Confidence", "font": {"size": 16, "color": "#9fb7d4"}},
        )
    )
    fig.update_layout(
        height=280,
        margin=dict(l=20, r=20, t=35, b=5),
        paper_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Inter"),
    )
    return fig


def render_result(sentiment: str, confidence: float) -> None:
    """Render sentiment result card and visualizations."""
    sentiment = sentiment.lower()
    confidence = clamp_probability(confidence)
    emoji = "😊" if sentiment == "positive" else "⚠️"
    sentiment_class = "positive" if sentiment == "positive" else "negative"
    positive_score, negative_score = confidence_by_class(sentiment, confidence)

    st.markdown(
        f"""
        <section class="card result-card">
            <div class="result-label">Prediction</div>
            <div class="sentiment {sentiment_class}">{emoji} {sentiment.title()}</div>
            <div class="confidence">Confidence: {confidence * 100:.2f}%</div>
        </section>
        """,
        unsafe_allow_html=True,
    )

    chart_left, chart_right = st.columns(2, gap="large")
    with chart_left:
        st.plotly_chart(
            build_bar_chart(positive_score, negative_score),
            use_container_width=True,
            config={"displayModeBar": False},
        )
    with chart_right:
        st.plotly_chart(
            build_gauge(confidence, sentiment),
            use_container_width=True,
            config={"displayModeBar": False},
        )


st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

st.markdown(
    """
    <section class="container">
        <div class="eyebrow">Deep Learning Inference</div>
        <h1 class="title">Sentiment Analysis Dashboard</h1>
        <p class="subtitle">
            Analyze customer feedback, reviews, and short-form text with a trained LSTM model
            served through your FastAPI backend.
        </p>
    </section>
    """,
    unsafe_allow_html=True,
)

with st.form("sentiment_form", clear_on_submit=False):
    user_input = st.text_area(
        "Enter text to analyze",
        placeholder="Example: The product experience was smooth, polished, and surprisingly delightful.",
        label_visibility="visible",
    )
    analyze_clicked = st.form_submit_button("Analyze Sentiment", type="primary")

if analyze_clicked:
    if not user_input.strip():
        st.warning("Please enter some text before analyzing.")
    else:
        try:
            with st.spinner("Analyzing sentiment..."):
                result = call_sentiment_api(user_input.strip())
            render_result(
                sentiment=str(result.get("sentiment", "negative")),
                confidence=float(result.get("confidence", 0.0)),
            )
        except requests.exceptions.ConnectionError:
            st.error(
                "Could not connect to the FastAPI server. Start it with `uvicorn main:app --reload`."
            )
        except requests.exceptions.Timeout:
            st.error("The sentiment API took too long to respond. Please try again.")
        except requests.exceptions.HTTPError as exc:
            detail = exc.response.text if exc.response is not None else str(exc)
            st.error(f"The sentiment API returned an error: {detail}")
        except (TypeError, ValueError):
            st.error("The API response was not in the expected format.")

st.markdown(
    '<div class="footer">Built using LSTM + FastAPI + Streamlit</div>',
    unsafe_allow_html=True,
)
