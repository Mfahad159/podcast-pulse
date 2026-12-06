"""Custom CSS: header banner, KPI cards, Urdu text, tabs."""
import streamlit as st

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=Noto+Nastaliq+Urdu&display=swap');
html, body, [class*="css"], .stMarkdown, .stText { font-family: 'Inter', sans-serif; }
.block-container { padding-top: 1.6rem; max-width: 1250px; }

.hero { background: linear-gradient(120deg, #0f172a 0%, #1e3a5f 60%, #24527a 100%);
        color: #fff; padding: 26px 32px; border-radius: 18px; margin-bottom: 18px;
        box-shadow: 0 10px 30px rgba(15,23,42,.18); }
.hero h1 { color:#fff; font-size: 2.0rem; font-weight: 700; margin: 0 0 4px 0; letter-spacing:-.5px; }
.hero p  { color:#cbd5e1; margin: 0; font-size: .98rem; }
.hero .pill { display:inline-block; background:rgba(255,255,255,.12); border:1px solid rgba(255,255,255,.18);
              padding:3px 10px; border-radius:999px; font-size:.78rem; margin:10px 6px 0 0; color:#e2e8f0; }

div[data-testid="stMetric"] { background:#fff; border:1px solid #e5e7eb; border-radius:14px;
        padding:14px 16px; box-shadow:0 2px 8px rgba(15,23,42,.05); }
div[data-testid="stMetricLabel"] p { color:#64748b; font-size:.8rem; text-transform:uppercase; letter-spacing:.4px; }
div[data-testid="stMetricValue"] { font-size:1.5rem; font-weight:700; color:#0f172a; }

.stTabs [data-baseweb="tab-list"] { gap: 6px; }
.stTabs [data-baseweb="tab"] { background:#f1f5f9; border-radius:10px 10px 0 0; padding:8px 18px; font-weight:600; }
.stTabs [aria-selected="true"] { background:#1e3a5f !important; color:#fff !important; }

.card { background:#fff; border:1px solid #e5e7eb; border-radius:14px; padding:16px 18px;
        box-shadow:0 2px 8px rgba(15,23,42,.05); margin-bottom:12px; }
.urdu { font-family:'Noto Nastaliq Urdu', serif; direction:rtl; text-align:right;
        font-size:1.15rem; line-height:2.3; color:#0f172a; }
.badge { display:inline-block; padding:3px 12px; border-radius:999px; color:#fff; font-weight:600; font-size:.85rem; }
.muted { color:#64748b; font-size:.85rem; }
.footer { text-align:center; color:#94a3b8; font-size:.8rem; margin-top:28px; padding-top:12px; border-top:1px solid #e5e7eb; }
</style>
"""


def inject():
    st.markdown(CSS, unsafe_allow_html=True)


def hero(title: str, subtitle: str, pills: list[str]):
    pills_html = "".join(f'<span class="pill">{p}</span>' for p in pills)
    st.markdown(f'<div class="hero"><h1>{title}</h1><p>{subtitle}</p>{pills_html}</div>', unsafe_allow_html=True)


def badge(emotion: str, color: str) -> str:
    return f'<span class="badge" style="background:{color}">{emotion}</span>'
