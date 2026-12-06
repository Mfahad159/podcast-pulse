"""Styling aligned with the Streamlit Design System (Figma community kit):
Source Sans Pro, primary #FF4B4B, text #31333F, secondary surface #F0F2F6, 0.5rem radii, light 1px borders."""
import streamlit as st

PRIMARY = "#FF4B4B"
TEXT = "#31333F"
MUTED = "#808495"
SURFACE = "#F0F2F6"
BORDER = "rgba(49, 51, 63, 0.2)"

CSS = f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Source+Sans+Pro:wght@400;600;700&family=Noto+Nastaliq+Urdu&display=swap');
html, body, [class*="css"] {{ font-family: 'Source Sans Pro', sans-serif; color: {TEXT}; }}
.block-container {{ padding-top: 2rem; max-width: 1200px; }}

/* page header: Streamlit DS style, white with a primary accent bar */
.hero {{ border-left: 6px solid {PRIMARY}; background: {SURFACE}; border-radius: 0.5rem;
         padding: 1.1rem 1.4rem; margin-bottom: 1.2rem; }}
.hero h1 {{ font-size: 2.1rem; font-weight: 700; color: {TEXT}; margin: 0 0 .2rem 0; padding: 0; }}
.hero p  {{ color: {MUTED}; margin: 0; font-size: 1rem; }}
.hero .pill {{ display:inline-block; background:#fff; border:1px solid {BORDER}; color:{TEXT};
               padding:.1rem .6rem; border-radius:1rem; font-size:.8rem; margin:.6rem .4rem 0 0; }}

/* metric cards */
div[data-testid="stMetric"] {{ background:#fff; border:1px solid {BORDER}; border-radius:0.5rem; padding:.8rem 1rem; }}
div[data-testid="stMetricLabel"] p {{ color:{MUTED}; font-size:.85rem; }}
div[data-testid="stMetricValue"] {{ font-size:1.6rem; font-weight:600; color:{TEXT}; }}

.card {{ background:#fff; border:1px solid {BORDER}; border-radius:0.5rem; padding:1rem 1.2rem; margin:.4rem 0 1rem 0; }}
.urdu {{ font-family:'Noto Nastaliq Urdu', serif; direction:rtl; text-align:right; font-size:1.15rem; line-height:2.3; color:{TEXT}; margin-top:.4rem; }}
.badge {{ display:inline-block; padding:.15rem .7rem; border-radius:1rem; color:#fff; font-weight:600; font-size:.85rem; }}
.muted {{ color:{MUTED}; font-size:.9rem; }}
.footer {{ text-align:center; color:{MUTED}; font-size:.8rem; margin-top:2rem; padding-top:.8rem; border-top:1px solid {BORDER}; }}
</style>
"""


def inject():
    st.markdown(CSS, unsafe_allow_html=True)


def hero(title: str, subtitle: str, pills: list[str]):
    pills_html = "".join(f'<span class="pill">{p}</span>' for p in pills)
    st.markdown(f'<div class="hero"><h1>{title}</h1><p>{subtitle}</p>{pills_html}</div>', unsafe_allow_html=True)


def badge(emotion: str, color: str) -> str:
    return f'<span class="badge" style="background:{color}">{emotion}</span>'
