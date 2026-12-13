"""VerityLab — a source-grounded AI research and study workspace.

Run locally:
    pip install -r requirements.txt
    streamlit run app.py

Set GEMINI_API_KEY in your environment or enter it in the sidebar.
Notebook data is stored locally in ./data (JSON files, including embeddings).
"""
from __future__ import annotations

import hashlib
import html
import io
import json
import os
import re
import shutil
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import streamlit as st
from docx import Document
from google import genai
from google.genai import types
from pypdf import PdfReader

APP_NAME = "VerityLab"
TAGLINE = "Research with receipts. Learn with confidence."
DATA_DIR = Path("data")
NOTEBOOKS_DIR = DATA_DIR / "notebooks"
UPLOADS_DIR = DATA_DIR / "uploads"
DEFAULT_MODEL = "gemini-2.5-flash"
EMBED_MODEL = "gemini-embedding-001"
CHUNK_SIZE = 1100
CHUNK_OVERLAP = 180

for folder in (NOTEBOOKS_DIR, UPLOADS_DIR):
    folder.mkdir(parents=True, exist_ok=True)

st.set_page_config(page_title=APP_NAME, page_icon="◈", layout="wide", initial_sidebar_state="expanded")

# ------------------------------ Visual system -------------------------------
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@400;500;600;700;800&display=swap');
:root { --ink:#e9edf7; --muted:#9aa6bd; --panel:#111a2b; --panel2:#172238; --line:rgba(173,190,220,.14); --accent:#8b9cff; --mint:#69e0c0; }
html, body, [class*="css"] { font-family:'DM Sans',sans-serif; }
.stApp { background: radial-gradient(ellipse at 12% 0%, rgba(91,111,205,.17), transparent 34%), radial-gradient(ellipse at 88% 8%, rgba(48,190,164,.09), transparent 28%), #080e19; color:var(--ink); }
.block-container { max-width:1440px; padding-top:2.1rem; padding-bottom:3rem; }
[data-testid="stSidebar"] { background:linear-gradient(180deg,#101a2c 0%,#0c1422 100%); border-right:1px solid var(--line); }
[data-testid="stSidebar"] .block-container { padding-top:1.6rem; }
[data-testid="stHeader"] { background:rgba(8,14,25,.65); }
h1,h2,h3,h4 { font-family:'Manrope',sans-serif !important; letter-spacing:-.035em; color:#f3f5fb; }
h1 { font-weight:800 !important; }
p,li,label { color:#c7d0e1; }
.small-muted { color:var(--muted); font-size:.88rem; }
.brand-mark { display:inline-flex; align-items:center; justify-content:center; width:42px; height:42px; border-radius:14px; background:linear-gradient(135deg,#899bff,#5c6de0); color:white; font-size:23px; font-weight:800; box-shadow:0 8px 30px rgba(105,123,255,.25); }
.hero { padding:30px 32px; border:1px solid rgba(160,177,255,.2); border-radius:24px; background:linear-gradient(120deg,rgba(41,55,94,.82),rgba(17,31,48,.9) 58%,rgba(20,55,58,.72)); box-shadow:0 18px 60px rgba(0,0,0,.18); margin-bottom:22px; }
.hero-kicker { text-transform:uppercase; letter-spacing:.16em; color:#aebaff; font-size:.72rem; font-weight:700; }
.hero h1 { font-size:2.25rem; margin:.45rem 0 .35rem; }
.hero p { color:#b9c5dc; max-width:700px; margin:0; font-size:1rem; }
.panel { background:linear-gradient(145deg,rgba(24,36,57,.94),rgba(15,25,41,.96)); border:1px solid var(--line); border-radius:18px; padding:20px 22px; }
.metric { background:rgba(20,32,51,.86); border:1px solid var(--line); border-radius:16px; padding:16px 18px; }
.metric-label { color:var(--muted); font-size:.78rem; text-transform:uppercase; letter-spacing:.08em; }
.metric-value { color:#f3f5fb; font:800 1.65rem 'Manrope',sans-serif; margin-top:3px; }
.metric-note { color:#8291ac; font-size:.78rem; }
div[data-testid="stTabs"] button { border-radius:10px; padding:10px 15px; font-weight:600; }
div[data-testid="stTabs"] button[aria-selected="true"] { background:rgba(133,151,255,.14); color:#cbd2ff; }
.stButton > button, .stDownloadButton > button { border-radius:11px; border:1px solid rgba(145,161,255,.3); background:linear-gradient(135deg,#6578e8,#5366cf); color:white; font-weight:700; padding:.55rem 1rem; transition:all .18s ease; }
.stButton > button:hover, .stDownloadButton > button:hover { border-color:#aab5ff; transform:translateY(-1px); box-shadow:0 8px 24px rgba(87,105,220,.22); color:white; }
.stButton > button[kind="secondary"] { background:rgba(255,255,255,.04); border:1px solid var(--line); color:#d7deec; }
input,textarea,[data-baseweb="select"] > div { border-radius:10px !important; }
[data-testid="stFileUploader"] { background:rgba(255,255,255,.025); border:1px dashed rgba(153,170,211,.3); border-radius:14px; padding:12px; }
[data-testid="stExpander"] { border:1px solid var(--line); border-radius:12px; background:rgba(255,255,255,.018); }
hr { border-color:var(--line); }
div[data-testid="stChatMessage"] { background:rgba(20,32,51,.65); border:1px solid var(--line); border-radius:15px; padding:14px; }
.stAlert { border-radius:12px; }
footer { visibility:hidden; }
</style>
""", unsafe_allow_html=True)

# ------------------------------- Persistence --------------------------------
def read_json(path: Path, default: Any) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (FileNotFoundError, json.JSONDecodeError, OSError):
        return default


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
