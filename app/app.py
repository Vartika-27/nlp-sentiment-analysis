"""
NLP Analysis Dashboard — Streamlit App
=======================================
Combines text preprocessing, sentiment analysis (VADER), toxicity detection
(TF-IDF + Logistic Regression), and insight generation into a single
interactive demo interface.
"""

import streamlit as st

# ── Page config (must be first Streamlit call) ─────────────────────────────
st.set_page_config(
    page_title="NLP Insight Engine",
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Imports ─────────────────────────────────────────────────────────────────
import sys
from pathlib import Path

# Allow running from the project root where the sibling modules live
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.data.pipeline import clean_text
from src.models.sentiment_baseline import predict_sentiment as predict_sentiment_base, POSITIVE, NEGATIVE, NEUTRAL
from src.models.toxicity_baseline import predict_toxicity as predict_toxicity_base, train_model, TOXIC, NON_TOXIC
from src.layers.combined_insight import generate_insight

from src.models.sentiment_transformer import predict_sentiment as predict_sentiment_hf
from src.models.toxicity_transformer import predict_toxicity as predict_toxicity_hf

from src.models.sentiment_bilstm import predict_sentiment as predict_sentiment_bilstm

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use("Agg")  # non-interactive backend for Streamlit

# ── Theme Toggle Logic ──────────────────────────────────────────────────────
if "theme" not in st.session_state:
    st.session_state.theme = "light"

with st.sidebar:
    st.markdown("<h3 style='font-family: \"Plus Jakarta Sans\", sans-serif; font-weight: 700; font-size: 1.1rem; color: var(--text-main); margin-bottom: 0.8rem;'>🎨 Appearance</h3>", unsafe_allow_html=True)
    
    # Modern Toggle Switch instead of Radio
    is_dark_toggled = st.toggle(
        "🌙 Dark Mode", 
        value=(st.session_state.theme == "dark"),
        key="theme_toggle"
    )
    
    new_theme = "dark" if is_dark_toggled else "light"
    if new_theme != st.session_state.theme:
        st.session_state.theme = new_theme
        st.rerun()

is_dark = st.session_state.theme == "dark"

# ── Dynamic CSS Variables ───────────────────────────────────────────────────
if is_dark:
    theme_vars = """
    :root {
        --bg-main: #0b0f19;
        --bg-card: #151b2b;
        --bg-card-alt: #1a2235;
        --text-main: #f8fafc;
        --text-muted: #94a3b8;
        --border-color: #1e293b;
        --primary: #818cf8;
        --primary-hover: #6366f1;
        --primary-light: #3730a3;
        --accent: #a78bfa;
        --positive: #34d399;
        --negative: #f87171;
        --neutral: #60a5fa;
        --toxic: #fb923c;
        --insight-bg: linear-gradient(135deg, #1e1b4b 0%, #172554 100%);
        --card-shadow: 0 10px 25px -5px rgba(0,0,0,0.5), 0 8px 10px -6px rgba(0,0,0,0.3);
        --card-shadow-hover: 0 20px 25px -5px rgba(0,0,0,0.6), 0 8px 10px -6px rgba(0,0,0,0.4);
        --hero-gradient: linear-gradient(135deg, #f8fafc 20%, #818cf8 100%);
    }
    """
else:
    theme_vars = """
    :root {
        --bg-main: #f8fafc;
        --bg-card: #ffffff;
        --bg-card-alt: #f1f5f9;
        --text-main: #0f172a;
        --text-muted: #64748b;
        --border-color: #e2e8f0;
        --primary: #6366f1;
        --primary-hover: #4f46e5;
        --primary-light: #e0e7ff;
        --accent: #8b5cf6;
        --positive: #10b981;
        --negative: #ef4444;
        --neutral: #3b82f6;
        --toxic: #f97316;
        --insight-bg: linear-gradient(135deg, #eff6ff 0%, #e0e7ff 100%);
        --card-shadow: 0 4px 6px -1px rgba(0,0,0,0.05), 0 2px 4px -2px rgba(0,0,0,0.05);
        --card-shadow-hover: 0 10px 15px -3px rgba(0,0,0,0.08), 0 4px 6px -4px rgba(0,0,0,0.05);
        --hero-gradient: linear-gradient(135deg, #0f172a 20%, #6366f1 100%);
    }
    """

# ── Styles ──────────────────────────────────────────────────────────────────
st.markdown(
    f"""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&family=DM+Mono:wght@400;500;600&display=swap');

    {theme_vars}

    html, body, [class*="css"], .stApp {{
        font-family: 'Plus Jakarta Sans', sans-serif !important;
    }}

    /* ── Theming Streamlit Base Components ── */
    [data-testid="stAppViewContainer"] {{
        background: var(--bg-main) !important;
        color: var(--text-main) !important;
        transition: background 0.3s ease, color 0.3s ease;
    }}
    [data-testid="stSidebar"] {{
        background: var(--bg-card) !important;
        border-right: 1px solid var(--border-color) !important;
    }}
    .stMarkdown p, .stMarkdown h1, .stMarkdown h2, .stMarkdown h3, .stMarkdown li {{
        color: var(--text-main);
    }}
    [data-baseweb="tab"] {{
        color: var(--text-muted) !important;
    }}
    [aria-selected="true"] {{
        color: var(--primary) !important;
    }}

    /* ── Toggle Switch Customization ── */
    [data-baseweb="checkbox"] label {{
        color: var(--text-main) !important;
        font-weight: 600 !important;
        font-family: 'Plus Jakarta Sans', sans-serif !important;
    }}

    /* ── Hide default Streamlit chrome ── */
    #MainMenu, footer, header {{ visibility: hidden; }}

    /* ── Hero banner ── */
    .hero {{
        text-align: center;
        padding: 3.5rem 1rem 2.5rem;
        animation: fadeIn 0.8s ease-out;
    }}
    @keyframes fadeIn {{
        from {{ opacity: 0; transform: translateY(-10px); }}
        to {{ opacity: 1; transform: translateY(0); }}
    }}
    .hero-eyebrow {{
        font-family: 'DM Mono', monospace;
        font-size: 0.8rem;
        letter-spacing: 0.25em;
        color: var(--primary);
        text-transform: uppercase;
        margin-bottom: 0.8rem;
        font-weight: 600;
    }}
    .hero-title {{
        font-size: clamp(2.2rem, 5vw, 4rem);
        font-weight: 800;
        line-height: 1.1;
        background: var(--hero-gradient);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        background-clip: text;
        margin: 0 0 1rem;
        letter-spacing: -0.02em;
    }}
    .hero-sub {{
        color: var(--text-muted);
        font-size: 1.1rem;
        font-weight: 500;
        max-width: 580px;
        margin: 0 auto;
        line-height: 1.6;
    }}

    /* ── Input card ── */
    .input-card {{
        background: var(--bg-card);
        border: 1px solid var(--border-color);
        border-radius: 20px;
        padding: 2.2rem 2.5rem;
        margin: 1.5rem 0;
        box-shadow: var(--card-shadow);
        transition: transform 0.3s ease, box-shadow 0.3s ease;
    }}
    .input-card:hover {{
        transform: translateY(-2px);
        box-shadow: var(--card-shadow-hover);
    }}
    .card-label {{
        font-family: 'DM Mono', monospace;
        font-size: 0.75rem;
        letter-spacing: 0.15em;
        color: var(--text-muted);
        text-transform: uppercase;
        margin-bottom: 0.8rem;
        font-weight: 600;
    }}

    /* ── Streamlit textarea override ── */
    .stTextArea textarea {{
        background: var(--bg-main) !important;
        border: 2px solid var(--border-color) !important;
        border-radius: 14px !important;
        color: var(--text-main) !important;
        font-family: 'Plus Jakarta Sans', sans-serif !important;
        font-size: 1rem !important;
        padding: 1rem !important;
        resize: none !important;
        caret-color: var(--primary);
        transition: all 0.3s ease !important;
    }}
    .stTextArea textarea:focus {{
        border-color: var(--primary) !important;
        box-shadow: 0 0 0 4px rgba(99, 102, 241, 0.15) !important;
    }}

    /* ── Analyze button ── */
    .stButton > button {{
        width: 100%;
        background: linear-gradient(135deg, var(--primary), var(--accent)) !important;
        color: #ffffff !important;
        border: none !important;
        border-radius: 12px !important;
        font-family: 'Plus Jakarta Sans', sans-serif !important;
        font-weight: 700 !important;
        font-size: 1rem !important;
        letter-spacing: 0.02em;
        padding: 0.8rem 1.5rem !important;
        transition: all 0.3s ease !important;
        box-shadow: 0 4px 14px rgba(99, 102, 241, 0.25);
    }}
    .stButton > button:hover {{
        transform: translateY(-2px);
        box-shadow: 0 6px 20px rgba(99, 102, 241, 0.35);
        opacity: 0.95 !important;
    }}

    /* ── Divider ── */
    .section-divider {{
        border: none;
        border-top: 1px solid var(--border-color);
        margin: 2.5rem 0 2rem;
    }}

    /* ── Result grid cards ── */
    .result-card {{
        background: var(--bg-card);
        border: 1px solid var(--border-color);
        border-radius: 18px;
        padding: 1.8rem 1.5rem;
        height: 100%;
        box-shadow: var(--card-shadow);
        text-align: center;
        display: flex;
        flex-direction: column;
        justify-content: center;
        align-items: center;
        transition: transform 0.3s ease;
    }}
    .result-card:hover {{
        transform: translateY(-3px);
    }}
    .result-card-label {{
        font-family: 'DM Mono', monospace;
        font-size: 0.75rem;
        letter-spacing: 0.15em;
        color: var(--text-muted);
        text-transform: uppercase;
        margin-bottom: 0.8rem;
        font-weight: 600;
    }}
    .result-value {{
        font-size: 1.8rem;
        font-weight: 800;
        line-height: 1.2;
        margin-bottom: 0.5rem;
    }}
    .result-score {{
        font-family: 'DM Mono', monospace;
        font-size: 0.8rem;
        font-weight: 500;
        color: var(--text-muted);
        background: var(--bg-main);
        padding: 0.3rem 0.8rem;
        border-radius: 20px;
    }}

    /* ── Sentiment/Toxicity colours ── */
    .val-positive {{ color: var(--positive); }}
    .val-negative {{ color: var(--negative); }}
    .val-neutral  {{ color: var(--neutral); }}
    .val-toxic    {{ color: var(--toxic); }}
    .val-nontoxic {{ color: var(--positive); }}

    /* ── Insight block ── */
    .insight-block {{
        background: var(--insight-bg);
        border: 1px solid var(--primary-light);
        border-left: 5px solid var(--primary);
        border-radius: 16px;
        padding: 1.8rem 2rem;
        margin: 2rem 0;
        box-shadow: var(--card-shadow);
    }}
    .insight-tag {{
        display: inline-block;
        background: var(--primary);
        color: #ffffff;
        font-family: 'DM Mono', monospace;
        font-size: 0.7rem;
        letter-spacing: 0.15em;
        text-transform: uppercase;
        font-weight: 600;
        border-radius: 6px;
        padding: 0.3rem 0.7rem;
        margin-bottom: 1rem;
    }}
    .insight-text {{
        font-size: 1.05rem;
        font-weight: 600;
        line-height: 1.6;
        color: var(--text-main);
    }}

    /* ── Cleaned text expandable ── */
    .clean-text-box {{
        background: var(--bg-main);
        border: 1px dashed var(--border-color);
        border-radius: 12px;
        padding: 1.2rem;
        font-family: 'DM Mono', monospace;
        font-size: 0.85rem;
        color: var(--text-muted);
        line-height: 1.6;
        word-break: break-word;
    }}

    /* ── Modern EDA Section ── */
    .eda-stat-card {{
        background: linear-gradient(160deg, var(--bg-card) 0%, var(--bg-card-alt) 100%);
        border: 1px solid var(--border-color);
        border-top: 4px solid var(--primary);
        border-radius: 16px;
        padding: 1.8rem 1.2rem;
        text-align: center;
        height: 100%;
        box-shadow: var(--card-shadow);
        transition: transform 0.3s ease, box-shadow 0.3s ease;
    }}
    .eda-stat-card:hover {{
        transform: translateY(-5px);
        box-shadow: var(--card-shadow-hover);
    }}
    .eda-stat-value {{
        font-size: 2.2rem;
        font-weight: 800;
        color: var(--primary);
        line-height: 1.2;
    }}
    .eda-stat-label {{
        font-family: 'DM Mono', monospace;
        font-size: 0.7rem;
        color: var(--text-muted);
        letter-spacing: 0.12em;
        text-transform: uppercase;
        margin-top: 0.6rem;
        font-weight: 600;
    }}
    .eda-section-title {{
        font-family: 'Plus Jakarta Sans', sans-serif;
        font-size: 1.25rem;
        font-weight: 800;
        color: var(--text-main);
        margin: 3rem 0 1.2rem;
        display: flex;
        align-items: center;
        gap: 0.6rem;
        border-bottom: 2px solid var(--border-color);
        padding-bottom: 0.6rem;
    }}

    /* ── Progress bars ── */
    .stProgress > div > div > div > div {{
        background: linear-gradient(90deg, var(--primary), var(--accent)) !important;
        border-radius: 99px !important;
    }}

    /* ── Expander ── */
    .streamlit-expanderHeader {{
        font-family: 'DM Mono', monospace !important;
        font-size: 0.8rem !important;
        color: var(--text-muted) !important;
        letter-spacing: 0.1em;
        font-weight: 600;
    }}
    .streamlit-expanderContent {{
        border-color: var(--border-color) !important;
    }}

    /* ── Footer ── */
    .app-footer {{
        text-align: center;
        padding: 3rem 0 1.5rem;
        font-family: 'DM Mono', monospace;
        font-size: 0.75rem;
        color: var(--text-muted);
        letter-spacing: 0.1em;
        font-weight: 500;
    }}
    </style>
    """,
    unsafe_allow_html=True,
)


# ── Helper Function: Render Analysis Results ──────────────────────────────────
def render_analysis_results(sent_result, tox_result, insight_result, cleaned, model_choice_labels):
    st.markdown('<hr class="section-divider">', unsafe_allow_html=True)
    st.markdown(
        '<p class="card-label" style="margin-bottom:1rem;">Analysis results</p>',
        unsafe_allow_html=True,
    )

    col_sent, col_tox = st.columns(2, gap="medium")

    sent_css = {
        POSITIVE: "val-positive",
        NEGATIVE: "val-negative",
        NEUTRAL:  "val-neutral",
    }.get(sent_result.label, "val-neutral")

    sent_bar_pct = int((sent_result.score + 1) / 2 * 100)
    sent_sign    = "+" if sent_result.score >= 0 else ""

    with col_sent:
        st.markdown(
            f'''
            <div class="result-card">
                <div class="result-card-label">😶 Sentiment</div>
                <div class="result-value {sent_css}">{sent_result.label}</div>
                <div class="result-score">compound {sent_sign}{sent_result.score:.4f}</div>
            </div>
            ''',
            unsafe_allow_html=True,
        )
        st.progress(sent_bar_pct)

    tox_css = "val-toxic" if tox_result.label == TOXIC else "val-nontoxic"
    tox_bar_pct = int(tox_result.probability * 100)

    with col_tox:
        st.markdown(
            f'''
            <div class="result-card">
                <div class="result-card-label">☣️ Toxicity</div>
                <div class="result-value {tox_css}">{tox_result.label}</div>
                <div class="result-score">P(toxic) {tox_result.probability:.4f}</div>
            </div>
            ''',
            unsafe_allow_html=True,
        )
        st.progress(tox_bar_pct)

    st.markdown(
        f'''
        <div class="insight-block">
            <span class="insight-tag">{insight_result.tag}</span>
            <div class="insight-text">💡 {insight_result.insight}</div>
        </div>
        ''',
        unsafe_allow_html=True,
    )

    with st.expander("VIEW PREPROCESSED TEXT", expanded=False):
        display_cleaned = cleaned if cleaned else "⚠️ Nothing remained after preprocessing."
        st.markdown(
            f'<div class="clean-text-box">{display_cleaned}</div>',
            unsafe_allow_html=True,
        )

    with st.expander("VIEW RAW SCORES", expanded=False):
        import pandas as pd
        score_df = pd.DataFrame(
            {
                "Module": model_choice_labels,
                "Predicted Label": [sent_result.label, tox_result.label],
                "Score": [
                    f"{sent_result.score:+.4f} (compound)",
                    f"{tox_result.probability:.4f} P(toxic)",
                ],
            }
        )
        st.dataframe(score_df, use_container_width=True, hide_index=True)


# ── Hero ────────────────────────────────────────────────────────────────────
st.markdown(
    """
    <div class="hero">
        <div class="hero-eyebrow">✨ NLP Analysis Suite</div>
        <h1 class="hero-title">Insight Engine</h1>
        <p class="hero-sub">
            Paste any text below. The pipeline preprocesses it, scores
            sentiment &amp; toxicity, and surfaces a behavioural insight
            in under a second.
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)

tab_single, tab_compare, tab_eda = st.tabs(["🎯 Single Analysis", "⚖️ Model Comparison", "📊 Dataset EDA"])

with tab_single:
    st.markdown('<div class="input-card">', unsafe_allow_html=True)
    st.markdown('<div class="card-label">⚙️ Model Engine</div>', unsafe_allow_html=True)
    model_choice = st.radio(
        "Choose Prediction Backend:",
        ["Baseline (VADER + LogReg)", "Advanced (Hugging Face Transformers)", "Deep Learning (BiLSTM + LogReg)"],
        horizontal=True,
        label_visibility="collapsed",
        key="single_radio"
    )

    st.markdown('<div class="card-label" style="margin-top: 1.5rem;">✍️ Input text</div>', unsafe_allow_html=True)

    user_text_single = st.text_area(
        label="input_text_single",
        label_visibility="collapsed",
        placeholder='e.g. "Your product is absolutely fantastic - just kidding, it\'s terrible."',
        height=130,
        key="user_input_single",
    )

    analyze_clicked_single = st.button("⚡ Analyse Text", use_container_width=True, key="btn_single")
    st.markdown("</div>", unsafe_allow_html=True)

    if analyze_clicked_single:
        raw = user_text_single.strip()
        if not raw:
            st.warning("Please enter some text before analysing.")
        else:
            with st.spinner("Running pipeline…"):
                cleaned = clean_text(raw)
                if "Advanced" in model_choice:
                    sent_result = predict_sentiment_hf(raw)
                    tox_result = predict_toxicity_hf(cleaned)
                    module_labels = ["RoBERTa HF Sentiment", "Transformer Toxicity"]
                elif "BiLSTM" in model_choice:
                    sent_result = predict_sentiment_bilstm(raw)
                    tox_result = predict_toxicity_base(cleaned)
                    module_labels = ["BiLSTM Sentiment", "LogReg Classifier"]
                else:
                    sent_result = predict_sentiment_base(raw)
                    tox_result = predict_toxicity_base(cleaned)
                    module_labels = ["VADER Sentiment", "LogReg Classifier"]
                insight_result = generate_insight(
                    sent_result.label, tox_result.label,
                    raw_text=raw,
                    sentiment_score=sent_result.score,
                    toxicity_probability=tox_result.probability,
                )
            
            render_analysis_results(sent_result, tox_result, insight_result, cleaned, module_labels)


with tab_compare:
    st.markdown('<div class="input-card">', unsafe_allow_html=True)
    st.markdown('<div class="card-label" style="margin-top: 0.5rem;">✍️ Input text for comparison</div>', unsafe_allow_html=True)

    user_text_comp = st.text_area(
        label="input_text_comp",
        label_visibility="collapsed",
        placeholder='e.g. "Your product is absolutely fantastic - just kidding, it\'s terrible."',
        height=130,
        key="user_input_comp",
    )

    compare_clicked = st.button("⚡ Compare Models", use_container_width=True, key="btn_compare")
    st.markdown("</div>", unsafe_allow_html=True)

    if compare_clicked:
        raw = user_text_comp.strip()
        if not raw:
            st.warning("Please enter some text before analysing.")
        else:
            with st.spinner("Running both pipelines simultaneously…"):
                cleaned = clean_text(raw)
                
                # Run Baseline
                base_sent = predict_sentiment_base(raw)
                base_tox = predict_toxicity_base(cleaned)
                base_insight = generate_insight(
                    base_sent.label, base_tox.label,
                    raw_text=raw,
                    sentiment_score=base_sent.score,
                    toxicity_probability=base_tox.probability,
                )
                
                # Run Transformers
                hf_sent = predict_sentiment_hf(raw)
                hf_tox = predict_toxicity_hf(cleaned)
                hf_insight = generate_insight(
                    hf_sent.label, hf_tox.label,
                    raw_text=raw,
                    sentiment_score=hf_sent.score,
                    toxicity_probability=hf_tox.probability,
                )

            col_left, col_right = st.columns(2, gap="large")
            
            with col_left:
                st.markdown("<h3 style='text-align: center; color: var(--text-main); font-family: \"Plus Jakarta Sans\", sans-serif; font-weight: 700; margin-top: 1rem;'>Baseline Pipeline</h3>", unsafe_allow_html=True)
                render_analysis_results(base_sent, base_tox, base_insight, cleaned, ["VADER Sentiment", "LogReg Classifier"])
                
            with col_right:
                st.markdown("<h3 style='text-align: center; color: var(--text-main); font-family: \"Plus Jakarta Sans\", sans-serif; font-weight: 700; margin-top: 1rem;'>Transformer Pipeline</h3>", unsafe_allow_html=True)
                render_analysis_results(hf_sent, hf_tox, hf_insight, cleaned, ["RoBERTa HF Sentiment", "Transformer Toxicity"])

# ── Dataset EDA Tab ──────────────────────────────────────────────────────────
@st.cache_data(show_spinner=False)
def _load_eda_data():
    sent_df  = pd.read_csv(Path(__file__).parent.parent / "data" / "sentimentdataset.csv")
    tox_df   = pd.read_csv(Path(__file__).parent.parent / "data" / "toxicitydataset.csv")

    # Map raw sentiment labels → Positive / Negative / Neutral using BiLSTM mapping
    _pos = ["positive","joy","love","happiness","gratitude","admiration","hope",
            "enthusiasm","pride","optimism","happy","excited","elation","euphoria",
            "contentment","playful","inspired","empowerment","hopeful"]
    _neg = ["negative","anger","fear","sadness","grief","jealousy","resentment",
            "frustration","despair","regret","hate","bad","loneliness","bitterness",
            "melancholy","disturbed","depressed","devastated","desolation"]

    def _map(label):
        l = str(label).strip().lower()
        if any(w in l for w in _pos): return "Positive"
        if any(w in l for w in _neg): return "Negative"
        return "Neutral"

    sent_df["Mapped_Sentiment"] = sent_df["Sentiment"].apply(_map)
    sent_df["Text_len"]         = sent_df["Text"].str.split().str.len()
    tox_df["Text_len"]          = tox_df["Text"].str.split().str.len()
    return sent_df, tox_df

def _make_dark_fig(figsize=(7, 3.5)):
    """Return a modernized figure depending on session state."""
    fig, ax = plt.subplots(figsize=figsize)
    _is_dark = st.session_state.get('theme', 'dark') == 'dark'
    
    bg_color = "#151b2b" if _is_dark else "#ffffff"
    fig_bg   = "#0b0f19" if _is_dark else "#f8fafc"
    text_col = "#94a3b8" if _is_dark else "#64748b"
    spine_col= "#1e293b" if _is_dark else "#e2e8f0"
    title_col= "#f8fafc" if _is_dark else "#0f172a"

    fig.patch.set_facecolor(fig_bg)
    ax.set_facecolor(bg_color)
    ax.tick_params(colors=text_col, labelsize=8, length=0) # Removing tick marks for cleaner look
    
    # Modernizing the spines (removing top and right)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.spines['left'].set_color(spine_col)
    ax.spines['bottom'].set_color(spine_col)
    
    # Adding subtle horizontal grid
    ax.grid(axis='y', color=spine_col, linestyle='-', linewidth=0.5, alpha=0.5)
    
    ax.xaxis.label.set_color(text_col)
    ax.yaxis.label.set_color(text_col)
    ax.title.set_color(title_col)
    return fig, ax

# Determine colors for EDA based on theme
PURPLE = "#818cf8" if is_dark else "#6366f1"
TEAL   = "#34d399" if is_dark else "#10b981"
ORANGE = "#fb923c" if is_dark else "#f97316"
RED    = "#f87171" if is_dark else "#ef4444"
BLUE   = "#60a5fa" if is_dark else "#3b82f6"

plot_bg    = "#0b0f19" if is_dark else "#f8fafc"
plot_text  = "#f8fafc" if is_dark else "#0f172a"
plot_card  = "#151b2b" if is_dark else "#ffffff"
plot_spine = "#1e293b" if is_dark else "#e2e8f0"

with tab_eda:
    sent_df, tox_df = _load_eda_data()

    # ── Section 1: High-Level KPI Cards ─────────────────────────────────────
    st.markdown('<p class="eda-section-title">📊 Dataset Overview</p>', unsafe_allow_html=True)

    k1, k2, k3, k4, k5 = st.columns(5, gap="small")
    _cards = [
        (k1, str(len(sent_df)),         "📝 Sent. Samples"),
        (k2, str(sent_df["Mapped_Sentiment"].nunique()), "🏷️ Sent. Classes"),
        (k3, str(len(tox_df)),          "⚠️ Tox. Samples"),
        (k4, str(int(sent_df["Likes"].mean())),  "❤️ Avg Likes"),
        (k5, str(int(sent_df["Retweets"].mean())), "🔁 Avg Retweets"),
    ]
    for col, val, lbl in _cards:
        with col:
            st.markdown(
                f'<div class="eda-stat-card">'
                f'<div class="eda-stat-value">{val}</div>'
                f'<div class="eda-stat-label">{lbl}</div>'
                f'</div>',
                unsafe_allow_html=True,
            )

    # ── Section 2: Sentiment Distribution + Toxicity Split ──────────────────
    st.markdown('<p class="eda-section-title">⚖️ Label Distributions</p>', unsafe_allow_html=True)
    col_s, col_t = st.columns(2, gap="large")

    with col_s:
        sent_counts = sent_df["Mapped_Sentiment"].value_counts()
        fig, ax = _make_dark_fig()
        colors = [TEAL, RED, BLUE]
        # Flat modern bars (removed borders)
        bars = ax.bar(sent_counts.index, sent_counts.values, color=colors, width=0.55, alpha=0.95)
        ax.bar_label(bars, fmt="%d", color=plot_text, fontsize=9, padding=4, weight="bold")
        ax.set_title("Sentiment Label Distribution", fontsize=11, pad=15, weight="bold")
        ax.set_ylabel("Count")
        plt.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

    with col_t:
        tox_counts = tox_df["Label"].value_counts()
        fig, ax = _make_dark_fig()
        # Modernizing into a Donut Chart
        wedge_colors = [ORANGE, TEAL]
        wedges, texts, autotexts = ax.pie(
            tox_counts.values,
            labels=tox_counts.index,
            autopct="%1.1f%%",
            colors=wedge_colors,
            startangle=140,
            textprops={"color": plot_text, "fontsize": 9, "weight": "bold"},
            wedgeprops={"edgecolor": plot_card, "linewidth": 3, "width": 0.45}, # width parameter makes it a donut
        )
        for at in autotexts: at.set_fontsize(9)
        ax.set_title("Toxicity Label Split", fontsize=11, pad=15, weight="bold")
        plt.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

    # ── Section 3: Text Length Distribution ────────────────────────────────
    st.markdown('<p class="eda-section-title">📏 Text Length Analysis</p>', unsafe_allow_html=True)
    col_sl, col_tl = st.columns(2, gap="large")

    with col_sl:
        fig, ax = _make_dark_fig()
        for label, color in zip(["Positive", "Negative", "Neutral"], [TEAL, RED, BLUE]):
            subset = sent_df[sent_df["Mapped_Sentiment"] == label]["Text_len"]
            if not subset.empty:
                ax.hist(subset, bins=20, alpha=0.65, color=color, label=label, edgecolor=plot_card, linewidth=1.2)
        ax.set_title("Sentiment: Text Word-Count", fontsize=11, pad=15, weight="bold")
        ax.set_xlabel("Word Count")
        ax.set_ylabel("Frequency")
        ax.legend(fontsize=8, facecolor=plot_card, edgecolor=plot_spine, labelcolor=plot_text, framealpha=1)
        plt.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

    with col_tl:
        fig, ax = _make_dark_fig()
        for label, color in zip(["Toxic", "Non-Toxic"], [ORANGE, TEAL]):
            subset = tox_df[tox_df["Label"] == label]["Text_len"]
            if not subset.empty:
                ax.hist(subset, bins=25, alpha=0.65, color=color, label=label, edgecolor=plot_card, linewidth=1.2)
        ax.set_title("Toxicity: Text Word-Count", fontsize=11, pad=15, weight="bold")
        ax.set_xlabel("Word Count")
        ax.set_ylabel("Frequency")
        ax.legend(fontsize=8, facecolor=plot_card, edgecolor=plot_spine, labelcolor=plot_text, framealpha=1)
        plt.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

    # ── Section 4: Engagement Over Time (Sentiment) ─────────────────────────
    st.markdown('<p class="eda-section-title">📈 Engagement Statistics</p>', unsafe_allow_html=True)
    col_time, col_plat = st.columns(2, gap="large")

    with col_time:
        monthly = sent_df.groupby("Month")[["Likes", "Retweets"]].mean().reset_index()
        fig, ax = _make_dark_fig()
        # Thicker lines and stronger markers for modern aesthetic
        ax.plot(monthly["Month"], monthly["Likes"],    color=PURPLE, marker="o", linewidth=3, markersize=6, label="Avg Likes")
        ax.plot(monthly["Month"], monthly["Retweets"], color=TEAL,   marker="s", linewidth=3, markersize=6, label="Avg Retweets")
        ax.set_title("Avg Likes & Retweets by Month", fontsize=11, pad=15, weight="bold")
        ax.set_xticks(range(1, 13))
        ax.set_xticklabels(["Jan","Feb","Mar","Apr","May","Jun","Jul","Aug","Sep","Oct","Nov","Dec"], fontsize=8)
        ax.legend(fontsize=8, facecolor=plot_card, edgecolor=plot_spine, labelcolor=plot_text, framealpha=1)
        plt.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

    with col_plat:
        if "Platform" in sent_df.columns:
            plat_counts = sent_df["Platform"].value_counts().head(6)
            fig, ax = _make_dark_fig()
            # Clean horizontal bars without outlines
            bar_colors = [PURPLE, TEAL, ORANGE, BLUE, RED, "#a78bfa" if is_dark else "#8b5cf6"]
            bars = ax.barh(plat_counts.index[::-1], plat_counts.values[::-1],
                           color=bar_colors[:len(plat_counts)], height=0.6, alpha=0.95)
            ax.bar_label(bars, fmt="%d", color=plot_text, fontsize=9, padding=5, weight="bold")
            ax.set_title("Posts by Platform", fontsize=11, pad=15, weight="bold")
            plt.tight_layout()
            st.pyplot(fig)
            plt.close(fig)

    # ── Section 5: Descriptive Statistics Table ──────────────────────────────
    st.markdown('<p class="eda-section-title">📋 Descriptive Statistics</p>', unsafe_allow_html=True)
    col_ds1, col_ds2 = st.columns(2, gap="large")

    with col_ds1:
        st.caption("Sentiment Dataset — Numerical Summary")
        num_cols = ["Likes", "Retweets", "Text_len"]
        stats_df = sent_df[num_cols].describe().round(2).T
        stats_df.index.name = "Feature"
        st.dataframe(stats_df, use_container_width=True)

    with col_ds2:
        st.caption("Toxicity Dataset — Word Count Summary by Label")
        tox_stats = tox_df.groupby("Label")["Text_len"].describe().round(2)
        st.dataframe(tox_stats, use_container_width=True)

    # ── Section 6: Top Countries ─────────────────────────────────────────────
    if "Country" in sent_df.columns:
        st.markdown('<p class="eda-section-title">🌍 Geographic Distribution</p>', unsafe_allow_html=True)
        country_counts = sent_df["Country"].value_counts().head(10)
        fig, ax = _make_dark_fig(figsize=(12, 3.5))
        bar_colors = [PURPLE if i == 0 else ("#3730a3" if is_dark else "#c7d2fe") for i in range(len(country_counts))]
        bars = ax.bar(country_counts.index, country_counts.values, color=bar_colors, width=0.6, alpha=0.95)
        ax.bar_label(bars, fmt="%d", color=plot_text, fontsize=9, padding=4, weight="bold")
        ax.set_title("Top 10 Countries by Post Volume", fontsize=11, pad=15, weight="bold")
        ax.set_ylabel("Count")
        plt.xticks(rotation=30, ha="right", fontsize=8)
        plt.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

    # ── Section 7: Sentiment Breakdown per Sentiment Category ────────────────
    st.markdown('<p class="eda-section-title">🧩 Sentiment Class Breakdown</p>', unsafe_allow_html=True)
    breakdown = sent_df.groupby(["Mapped_Sentiment"])[["Likes", "Retweets", "Text_len"]].mean().round(2)
    breakdown.index.name = "Sentiment"
    breakdown.columns = ["Avg Likes", "Avg Retweets", "Avg Word Count"]
    st.dataframe(breakdown, use_container_width=True)

# ── Footer ───────────────────────────────────────────────────────────────────
st.markdown(
    '<div class="app-footer" style="margin-top: 4rem;">NLP INSIGHT ENGINE &nbsp;·&nbsp; CUSTOMIZABLE ML & HF PIPELINE</div>',
    unsafe_allow_html=True,
)