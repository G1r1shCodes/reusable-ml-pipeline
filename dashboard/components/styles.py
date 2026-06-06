"""
Shared Styles & Helpers
=======================
Common CSS and utility functions for all dashboard pages.
"""

SHARED_CSS = """
<style>
    /* ===== GOOGLE FONTS ===== */
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

    html, body, [class*="css"] {
        font-family: 'Inter', sans-serif;
    }

    /* ===== GRADIENT HEADER ===== */
    .page-header {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 2rem 2.5rem;
        border-radius: 16px;
        color: white;
        margin-bottom: 1.8rem;
        box-shadow: 0 8px 32px rgba(102, 126, 234, 0.25);
    }
    .page-header h1 {
        color: white !important;
        margin: 0 0 0.3rem 0;
        font-size: 2rem;
        font-weight: 700;
    }
    .page-header p {
        color: rgba(255,255,255,0.88);
        font-size: 1.05rem;
        margin: 0;
        line-height: 1.5;
    }

    /* ===== STAT CARDS ===== */
    .stat-card {
        background: linear-gradient(145deg, #1e1e2e, #2a2a3e);
        padding: 1.4rem 1rem;
        border-radius: 14px;
        border: 1px solid rgba(255,255,255,0.06);
        text-align: center;
        transition: transform 0.2s ease, box-shadow 0.2s ease;
    }
    .stat-card:hover {
        transform: translateY(-3px);
        box-shadow: 0 6px 20px rgba(0,0,0,0.3);
    }
    .stat-card .stat-value {
        color: #a78bfa;
        font-size: 2rem;
        font-weight: 700;
        margin: 0;
    }
    .stat-card .stat-label {
        color: rgba(255,255,255,0.55);
        font-size: 0.85rem;
        margin: 0.4rem 0 0 0;
        text-transform: uppercase;
        letter-spacing: 0.5px;
    }

    /* ===== INFO CARDS ===== */
    .info-card {
        background: rgba(255,255,255,0.03);
        border: 1px solid rgba(255,255,255,0.08);
        border-radius: 14px;
        padding: 1.6rem;
        transition: border-color 0.2s;
    }
    .info-card:hover {
        border-color: rgba(167, 139, 250, 0.3);
    }
    .info-card h4 {
        color: #a78bfa;
        margin: 0 0 0.6rem 0;
        font-size: 1.1rem;
    }
    .info-card p {
        color: rgba(255,255,255,0.65);
        margin: 0;
        font-size: 0.92rem;
        line-height: 1.55;
    }

    /* ===== STEP INDICATOR ===== */
    .step-badge {
        display: inline-block;
        background: linear-gradient(135deg, #667eea, #764ba2);
        color: white;
        font-weight: 700;
        font-size: 0.8rem;
        padding: 0.25rem 0.75rem;
        border-radius: 20px;
        margin-bottom: 0.5rem;
    }

    /* ===== TOOLTIP / HELP TEXT ===== */
    .help-text {
        background: rgba(167, 139, 250, 0.08);
        border-left: 3px solid #a78bfa;
        padding: 0.8rem 1rem;
        border-radius: 0 8px 8px 0;
        margin: 0.5rem 0 1rem 0;
        font-size: 0.88rem;
        color: rgba(255,255,255,0.7);
        line-height: 1.55;
    }

    /* ===== SECTION DIVIDER ===== */
    .section-divider {
        border: none;
        height: 1px;
        background: linear-gradient(90deg, transparent, rgba(167,139,250,0.3), transparent);
        margin: 2rem 0;
    }

    /* ===== SUCCESS CARD ===== */
    .success-card {
        background: linear-gradient(135deg, rgba(34,197,94,0.12), rgba(34,197,94,0.04));
        border: 1px solid rgba(34,197,94,0.25);
        border-radius: 14px;
        padding: 1.5rem;
    }
    .success-card h4 {
        color: #22c55e;
        margin: 0 0 0.5rem 0;
    }

    /* ===== SIDEBAR ===== */
    section[data-testid="stSidebar"] {
        background: linear-gradient(180deg, #1a1a2e 0%, #16213e 100%);
    }
    section[data-testid="stSidebar"] .stMarkdown p {
        font-size: 0.9rem;
    }
</style>
"""


def inject_styles():
    """Inject shared CSS into any Streamlit page."""
    import streamlit as st
    st.markdown(SHARED_CSS, unsafe_allow_html=True)


def page_header(title: str, subtitle: str):
    """Render a gradient page header."""
    import streamlit as st
    st.markdown(f"""
    <div class="page-header">
        <h1>{title}</h1>
        <p>{subtitle}</p>
    </div>
    """, unsafe_allow_html=True)


def stat_card(value: str, label: str):
    """Render a stat card."""
    import streamlit as st
    st.markdown(f"""
    <div class="stat-card">
        <div class="stat-value">{value}</div>
        <div class="stat-label">{label}</div>
    </div>
    """, unsafe_allow_html=True)


def info_card(title: str, body: str):
    """Render an info card."""
    import streamlit as st
    st.markdown(f"""
    <div class="info-card">
        <h4>{title}</h4>
        <p>{body}</p>
    </div>
    """, unsafe_allow_html=True)


def help_text(text: str):
    """Render a help/tip block."""
    import streamlit as st
    st.markdown(f'<div class="help-text">{text}</div>', unsafe_allow_html=True)


def step_badge(number: int, label: str):
    """Render a step indicator badge."""
    import streamlit as st
    st.markdown(
        f'<span class="step-badge">STEP {number}</span> &nbsp; <b>{label}</b>',
        unsafe_allow_html=True
    )


def section_divider():
    """Render a subtle gradient divider."""
    import streamlit as st
    st.markdown('<hr class="section-divider">', unsafe_allow_html=True)
