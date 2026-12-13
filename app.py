"""
Lumen Studio — a Streamlit-based, source-grounded AI research assistant.

Run:
    pip install -r requirements.txt
    streamlit run app.py

Set GEMINI_API_KEY in your environment, or enter it in the app sidebar.
Local data is stored in ./data at runtime.
Put .streamlit/config.toml next to this file to get the intended dark theme.
"""
from __future__ import annotations

import csv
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

APP_NAME = "Lumen Studio"
APP_TAGLINE = "Ask, summarize, quiz and listen, all grounded in your own documents."
DATA_DIR = Path("data")
NOTEBOOKS_DIR = DATA_DIR / "notebooks"
UPLOADS_DIR = DATA_DIR / "uploads"
DEFAULT_MODEL = "gemini-3.5-flash-lite"
EMBED_MODEL = "gemini-embedding-001"
CHUNK_SIZE = 1100
CHUNK_OVERLAP = 180

for folder in (NOTEBOOKS_DIR, UPLOADS_DIR):
    folder.mkdir(parents=True, exist_ok=True)

st.set_page_config(page_title=APP_NAME, page_icon="💡", layout="wide")


# ----------------------------- Styling -------------------------------------
CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Bricolage+Grotesque:opsz,wght@12..96,500;12..96,700;12..96,800&family=DM+Sans:ital,opsz,wght@0,9..40,400;0,9..40,500;0,9..40,600;1,9..40,400&display=swap');

:root {
  --ink: #E8ECFA;          /* main text */
  --ink-soft: #9AA5CE;     /* secondary text */
  --mist: #0A0F1F;         /* page background */
  --paper: #121936;        /* cards and sidebar */
  --raised: #1D2750;       /* active tab, raised surfaces */
  --block: #18214A;        /* hero panel */
  --line: #263056;
  --line-strong: #3A4780;
  --tab-bg: #0F1530;
  --accent: #3F5FFF;       /* buttons */
  --accent-text: #9DB0FF;  /* accent used as text */
  --accent-soft: rgba(99, 130, 255, 0.16);
  --amber: #FFC23D;
  --good: #3DDBA8;
  --good-soft: rgba(61, 219, 168, 0.15);
  --bad: #FF7A8C;
  --bad-soft: rgba(255, 122, 140, 0.15);
  --radius-lg: 22px;
  --radius-md: 14px;
  --radius-sm: 10px;
}

html, body, [class*="css"], .stApp {
  font-family: 'DM Sans', system-ui, sans-serif;
  color: var(--ink);
}
.stApp { background: var(--mist); }

h1, h2, h3, h4 {
  font-family: 'Bricolage Grotesque', 'DM Sans', sans-serif;
  letter-spacing: -0.015em;
  color: var(--ink);
}
h3 { font-weight: 700; font-size: 1.45rem; }

[data-testid="stHeader"] { background: transparent; }
#MainMenu, footer { visibility: hidden; }
.block-container { max-width: 1080px; padding-top: 1.4rem; padding-bottom: 4rem; }

/* ---------- Sidebar ---------- */
[data-testid="stSidebar"] {
  background: var(--paper);
  border-right: 1px solid var(--line);
}
[data-testid="stSidebar"] .block-container { padding-top: 1.2rem; }
.brand { display: flex; align-items: center; gap: 12px; margin: 0 0 4px; }
.brand-mark {
  width: 40px; height: 40px; border-radius: 12px; flex: none;
  background: var(--amber); color: #0A0F1F;
  display: grid; place-items: center;
  font-family: 'Bricolage Grotesque', sans-serif; font-weight: 800; font-size: 1.35rem;
}
.brand-name { font-family: 'Bricolage Grotesque', sans-serif; font-weight: 800; font-size: 1.3rem; line-height: 1.1; }
.brand-tag { color: var(--ink-soft); font-size: 0.82rem; line-height: 1.35; margin: 8px 0 4px; }
.side-stats { display: flex; gap: 8px; flex-wrap: wrap; margin: 4px 0 2px; }
.side-stats span {
  background: var(--accent-soft); color: var(--accent-text); font-weight: 600;
  font-size: 0.78rem; padding: 4px 10px; border-radius: 999px;
}

/* ---------- Hero ---------- */
.hero {
  display: flex; gap: 22px; align-items: center;
  background: var(--block); color: #fff; border: 1px solid var(--line-strong);
  border-radius: var(--radius-lg); padding: 28px 32px; margin-bottom: 18px;
}
.hero-mark {
  width: 68px; height: 68px; border-radius: 20px; flex: none;
  background: var(--amber); color: #0A0F1F;
  display: grid; place-items: center;
  font-family: 'Bricolage Grotesque', sans-serif; font-weight: 800; font-size: 2.1rem;
}
.hero h1 {
  color: #fff; margin: 0; padding: 0;
  font-weight: 800; font-size: clamp(1.6rem, 3.2vw, 2.4rem); line-height: 1.1;
}
.hero p { color: #B9C1E6; margin: 6px 0 14px; font-size: 0.98rem; max-width: 60ch; }
.chips { display: flex; gap: 8px; flex-wrap: wrap; }
.chips span {
  background: rgba(255,255,255,0.10); color: #fff; font-size: 0.82rem; font-weight: 500;
  padding: 5px 12px; border-radius: 999px;
}

/* ---------- Tabs as a segmented control ---------- */
.stTabs [data-baseweb="tab-list"] {
  gap: 4px; background: var(--tab-bg); padding: 5px; border-radius: 16px;
  overflow-x: auto; border: none;
}
.stTabs [data-baseweb="tab"] {
  height: 40px; padding: 0 18px; border-radius: 12px; background: transparent;
  font-weight: 600; color: var(--ink-soft); white-space: nowrap;
  transition: background .15s ease, color .15s ease;
}
.stTabs [data-baseweb="tab"]:hover { color: var(--ink); }
.stTabs [aria-selected="true"] {
  background: var(--raised) !important; color: var(--ink) !important;
  box-shadow: 0 1px 2px rgba(0,0,0,.4);
}
.stTabs [data-baseweb="tab-highlight"], .stTabs [data-baseweb="tab-border"] { display: none; }
.stTabs [data-baseweb="tab-panel"] { padding-top: 1.4rem; }

/* ---------- Buttons ---------- */
.stButton > button, .stDownloadButton > button {
  border-radius: var(--radius-md); font-weight: 600; padding: 0.55rem 1.1rem;
  border: 1px solid var(--line); background: var(--paper); color: var(--ink);
  transition: transform .12s ease, border-color .12s ease, background .12s ease;
}
.stButton > button:hover, .stDownloadButton > button:hover {
  border-color: var(--accent-text); color: var(--accent-text);
}
.stButton > button:active { transform: scale(0.98); }
.stButton > button[kind="primary"], .stDownloadButton > button[kind="primary"] {
  background: var(--accent); border-color: var(--accent); color: #fff;
}
.stButton > button[kind="primary"]:hover { background: #2441D9; border-color: #2441D9; color: #fff; }
.stButton > button:focus-visible, [data-baseweb="tab"]:focus-visible {
  outline: 3px solid var(--amber); outline-offset: 2px;
}

/* ---------- Inputs ---------- */
[data-baseweb="input"], [data-baseweb="textarea"], [data-baseweb="select"] > div {
  border-radius: var(--radius-sm) !important;
}
[data-testid="stFileUploaderDropzone"] {
  background: var(--paper); border: 2px dashed var(--line-strong); border-radius: var(--radius-lg);
  padding: 1.6rem;
}
[data-testid="stFileUploaderDropzone"]:hover { border-color: var(--accent-text); }
[data-testid="stExpander"] {
  background: var(--paper); border: 1px solid var(--line) !important; border-radius: var(--radius-md);
}
[data-testid="stExpander"] summary { font-weight: 600; }

/* ---------- Chat ---------- */
[data-testid="stChatMessage"] {
  background: var(--paper); border: 1px solid var(--line); border-radius: 18px;
  padding: 1rem 1.2rem; margin-bottom: 0.8rem;
}
[data-testid="stChatMessage"] p { line-height: 1.65; }
[data-testid="stChatInput"] { border-radius: 16px; }

/* ---------- Cards and rows ---------- */
.src-row {
  display: flex; align-items: center; gap: 14px;
  background: var(--paper); border: 1px solid var(--line); border-radius: var(--radius-md);
  padding: 12px 16px;
}
.src-badge {
  flex: none; min-width: 46px; text-align: center; padding: 6px 8px; border-radius: 10px;
  font-weight: 700; font-size: 0.78rem; background: var(--accent-soft); color: var(--accent-text);
}
.src-badge.pdf { background: rgba(255,122,140,.16); color: #FF8FA0; }
.src-badge.docx { background: rgba(99,130,255,.18); color: #9DB0FF; }
.src-badge.txt, .src-badge.md, .src-badge.markdown { background: rgba(61,219,168,.15); color: #5BE3B7; }
.src-name { font-weight: 600; overflow-wrap: anywhere; }
.src-meta { color: var(--ink-soft); font-size: 0.82rem; }

.empty {
  background: var(--paper); border: 1px dashed var(--line); border-radius: var(--radius-lg);
  padding: 2.2rem 1.6rem; text-align: center; color: var(--ink-soft);
}
.empty b { display: block; color: var(--ink); font-family: 'Bricolage Grotesque', sans-serif; font-size: 1.2rem; margin-bottom: 4px; }

.welcome { text-align: center; padding: 3.5rem 1rem 1rem; }
.welcome .hero-mark { margin: 0 auto 18px; }
.welcome h1 { font-weight: 800; font-size: 2.4rem; margin-bottom: 6px; }
.welcome p { color: var(--ink-soft); max-width: 46ch; margin: 0 auto; }

.q-card {
  background: var(--paper); border: 1px solid var(--line); border-radius: var(--radius-md);
  padding: 14px 18px 6px; margin-bottom: 6px;
}
.verdict { display: inline-block; padding: 3px 12px; border-radius: 999px; font-weight: 700; font-size: 0.85rem; }
.verdict.ok { background: var(--good-soft); color: var(--good); }
.verdict.no { background: var(--bad-soft); color: var(--bad); }
.score {
  background: var(--accent); color: #fff; border-radius: var(--radius-lg); padding: 18px 24px;
  font-family: 'Bricolage Grotesque', sans-serif; font-size: 1.5rem; font-weight: 800; margin-top: 12px;
}
.score small { font-family: 'DM Sans', sans-serif; font-weight: 400; font-size: 0.95rem; color: #DCE4FF; margin-left: 10px; }

[data-testid="stMetric"] {
  background: var(--paper); border: 1px solid var(--line); border-radius: var(--radius-md); padding: 14px 18px;
}
[data-testid="stMetricValue"] { font-family: 'Bricolage Grotesque', sans-serif; font-weight: 800; }

/* ---------- Flashcards (the one showpiece) ---------- */
.fc-bar { height: 8px; background: var(--tab-bg); border-radius: 999px; overflow: hidden; margin: 2px 0 6px; }
.fc-bar div { height: 100%; background: var(--good); border-radius: 999px; transition: width .3s ease; }
.fc-meta { display: flex; justify-content: space-between; color: var(--ink-soft); font-size: 0.85rem; margin-bottom: 12px; }
.fc-stage {
  position: relative; min-height: 270px; display: flex; flex-direction: column; justify-content: center;
  align-items: center; text-align: center; gap: 14px;
  background: var(--paper); border: 1px solid var(--line); border-radius: 28px;
  padding: 3rem 2.4rem; margin-bottom: 14px;
  box-shadow: 0 22px 44px -26px rgba(0,0,0,.7);
  animation: fc-in .22s ease-out;
}
.fc-stage.back { background: var(--accent); border-color: var(--accent); color: #fff; }
.fc-side {
  position: absolute; top: 18px; left: 22px; font-size: 0.82rem; font-weight: 600;
  background: var(--accent-soft); color: var(--accent-text); padding: 4px 12px; border-radius: 999px;
}
.fc-stage.back .fc-side { background: var(--amber); color: #0A0F1F; }
.fc-text {
  font-family: 'Bricolage Grotesque', sans-serif; font-weight: 700;
  font-size: clamp(1.25rem, 2.6vw, 1.85rem); line-height: 1.3; max-width: 34ch;
}
.fc-stage.back .fc-text { font-family: 'DM Sans', sans-serif; font-weight: 500; font-size: clamp(1.05rem, 2vw, 1.3rem); line-height: 1.55; max-width: 46ch; }
.fc-cite { color: var(--ink-soft); font-size: 0.82rem; }
.fc-stage.back .fc-cite { color: #DCE4FF; }
@keyframes fc-in { from { opacity: 0; transform: translateY(6px) scale(.99); } to { opacity: 1; transform: none; } }

@media (max-width: 720px) {
  .hero { flex-direction: column; align-items: flex-start; padding: 22px; }
  .fc-stage { padding: 3rem 1.2rem 2rem; }
}
@media (prefers-reduced-motion: reduce) {
  * { animation: none !important; transition: none !important; }
}
</style>
"""


def esc(value: Any) -> str:
    """Escape text for safe HTML and keep line breaks."""
    return html.escape(str(value or "")).replace("\n", "<br>")


def inject_css() -> None:
    st.markdown(CSS, unsafe_allow_html=True)


def empty_state(title: str, body: str) -> None:
    st.markdown(f'<div class="empty"><b>{esc(title)}</b>{esc(body)}</div>', unsafe_allow_html=True)


inject_css()


# ----------------------------- Persistence ---------------------------------
def read_json(path: Path, default: Any) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (FileNotFoundError, json.JSONDecodeError, OSError):
        return default


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")


def notebook_path(notebook_id: str) -> Path:
    return NOTEBOOKS_DIR / f"{notebook_id}.json"


def load_notebooks() -> list[dict]:
    items = []
    for path in NOTEBOOKS_DIR.glob("*.json"):
        data = read_json(path, {})
        if data.get("id"):
            items.append(data)
    return sorted(items, key=lambda x: x.get("updated_at", ""), reverse=True)


def save_notebook(nb: dict) -> None:
    nb["updated_at"] = datetime.now().isoformat(timespec="seconds")
    write_json(notebook_path(nb["id"]), nb)


def new_notebook(name: str) -> dict:
    now = datetime.now().isoformat(timespec="seconds")
    nb = {
        "id": uuid.uuid4().hex[:12],
        "name": name.strip() or "Untitled notebook",
        "created_at": now,
        "updated_at": now,
        "sources": [],
        "chunks": [],
        "messages": [],
        "summaries": [],
        "quizzes": [],
        "podcasts": [],
        "flashcards": [],
    }
    save_notebook(nb)
    return nb


# ----------------------------- Document parsing ----------------------------
def extract_text(filename: str, content: bytes) -> str:
    suffix = Path(filename).suffix.lower()
    if suffix == ".pdf":
        reader = PdfReader(io.BytesIO(content))
        pages = []
        for i, page in enumerate(reader.pages, start=1):
            text = page.extract_text() or ""
            if text.strip():
                pages.append(f"[Page {i}]\n{text}")
        return "\n\n".join(pages)
    if suffix == ".docx":
        doc = Document(io.BytesIO(content))
        paragraphs = [p.text for p in doc.paragraphs if p.text.strip()]
        for table in doc.tables:
            for row in table.rows:
                paragraphs.append(" | ".join(cell.text.strip() for cell in row.cells))
        return "\n".join(paragraphs)
    if suffix in {".txt", ".md", ".markdown"}:
        return content.decode("utf-8", errors="replace")
    raise ValueError("Supported formats: PDF, DOCX, TXT and Markdown.")


def split_into_chunks(text: str, size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> list[str]:
    text = re.sub(r"\s+", " ", text).strip()
    if not text:
        return []
    chunks, start = [], 0
    while start < len(text):
        end = min(start + size, len(text))
        if end < len(text):
            boundary = text.rfind(" ", start + int(size * 0.65), end)
            if boundary > start:
                end = boundary
        piece = text[start:end].strip()
        if piece:
            chunks.append(piece)
        if end >= len(text):
            break
        start = max(end - overlap, start + 1)
    return chunks


def source_id(filename: str, content: bytes) -> str:
    return hashlib.sha256(filename.encode() + content).hexdigest()[:16]


# ----------------------------- Gemini helpers ------------------------------
def get_client(api_key: str):
    if not api_key:
        raise ValueError("Add your Gemini API key in the sidebar.")
    return genai.Client(api_key=api_key)


def generate(client, prompt: str, model: str = DEFAULT_MODEL) -> str:
    response = client.models.generate_content(
        model=model,
        contents=prompt,
        config=types.GenerateContentConfig(temperature=0.25),
    )
    return (response.text or "").strip()


def parse_json_object(raw: str) -> dict:
    """Pull the first JSON object out of a model reply, tolerating code fences."""
    cleaned = re.sub(r"^```(?:json)?|```$", "", raw.strip(), flags=re.M).strip()
    match = re.search(r"\{.*\}", cleaned, re.S)
    return json.loads(match.group(0) if match else cleaned)


def embed_texts(client, texts: list[str]) -> list[list[float]]:
    vectors = []
    # Small batches avoid oversized requests.
    for start in range(0, len(texts), 16):
        batch = texts[start:start + 16]
        response = client.models.embed_content(
            model=EMBED_MODEL,
            contents=batch,
            config=types.EmbedContentConfig(task_type="RETRIEVAL_DOCUMENT"),
        )
        vectors.extend([item.values for item in response.embeddings])
    return vectors


def embed_query(client, query: str) -> list[float]:
    response = client.models.embed_content(
        model=EMBED_MODEL,
        contents=query,
        config=types.EmbedContentConfig(task_type="RETRIEVAL_QUERY"),
    )
    return response.embeddings[0].values


def retrieve_chunks(client, nb: dict, question: str, limit: int = 6,
                    source_ids: set[str] | None = None) -> list[dict]:
    chunks = nb.get("chunks", [])
    if source_ids:
        chunks = [c for c in chunks if c.get("source_id") in source_ids]
    if not chunks:
        return []
    query_vector = np.asarray(embed_query(client, question), dtype=np.float32)
    scored = []
    for chunk in chunks:
        vector = chunk.get("embedding")
        if not vector:
            continue
        candidate = np.asarray(vector, dtype=np.float32)
        denom = float(np.linalg.norm(query_vector) * np.linalg.norm(candidate))
        score = float(np.dot(query_vector, candidate) / denom) if denom else 0.0
        scored.append((score, chunk))
    scored.sort(key=lambda pair: pair[0], reverse=True)
    return [dict(item, similarity=score) for score, item in scored[:limit]]


def sample_chunks(nb: dict, limit: int = 40) -> list[dict]:
    """Evenly spaced chunks across the whole notebook, so later sources are not ignored."""
    chunks = nb.get("chunks", [])
    if len(chunks) <= limit:
        return chunks
    step = len(chunks) / limit
    return [chunks[int(i * step)] for i in range(limit)]


def source_context(chunks: list[dict]) -> str:
    sections = []
    for i, chunk in enumerate(chunks, start=1):
        sections.append(
            f"[S{i}] Source: {chunk.get('source_name')} | Chunk: {chunk.get('chunk_index')}\n"
            f"{chunk.get('text', '')}"
        )
    return "\n\n".join(sections)


def citation_legend(chunks: list[dict]) -> str:
    lines = []
    for i, chunk in enumerate(chunks, start=1):
        lines.append(f"- [S{i}] {chunk.get('source_name')} (chunk {chunk.get('chunk_index')})")
    return "\n".join(lines)


def require_sources(nb: dict):
    if not nb.get("chunks"):
        st.warning("Add at least one source document to this notebook first.")
        st.stop()


# ----------------------------- UI state -------------------------------------
if "active_notebook_id" not in st.session_state:
    st.session_state.active_notebook_id = None

with st.sidebar:
    st.markdown(
        f'<div class="brand"><div class="brand-mark">L</div>'
        f'<div class="brand-name">{esc(APP_NAME)}</div></div>'
        f'<div class="brand-tag">{esc(APP_TAGLINE)}</div>',
        unsafe_allow_html=True,
    )
    api_key = st.text_input(
        "Gemini API key",
        value=os.getenv("GEMINI_API_KEY", ""),
        type="password",
        help="Used only by this running app. For deployment, set GEMINI_API_KEY as a secret.",
    )
    st.caption(f"Model: {DEFAULT_MODEL}")
    st.divider()

    notebooks = load_notebooks()
    notebook_labels = {n["id"]: n["name"] for n in notebooks}
    if st.session_state.active_notebook_id not in notebook_labels:
        st.session_state.active_notebook_id = notebooks[0]["id"] if notebooks else None

    if notebooks:
        selected_id = st.selectbox(
            "Your notebooks",
            options=list(notebook_labels),
            format_func=lambda key: notebook_labels[key],
            index=list(notebook_labels).index(st.session_state.active_notebook_id),
        )
        st.session_state.active_notebook_id = selected_id
    else:
        st.info("Create your first notebook to get started.")

    with st.expander("New notebook", expanded=not notebooks):
        new_name = st.text_input("Notebook name", placeholder="e.g. Data Science Notes")
        if st.button("Create notebook", use_container_width=True, type="primary"):
            nb_new = new_notebook(new_name)
            st.session_state.active_notebook_id = nb_new["id"]
            st.rerun()

    if st.session_state.active_notebook_id:
        active = next(n for n in load_notebooks() if n["id"] == st.session_state.active_notebook_id)
        st.markdown(
            f'<div class="side-stats"><span>{len(active.get("sources", []))} sources</span>'
            f'<span>{len(active.get("messages", []))} messages</span></div>',
            unsafe_allow_html=True,
        )
        with st.expander("Notebook settings"):
            renamed = st.text_input("Rename notebook", value=active["name"])
            if st.button("Save name"):
                active["name"] = renamed.strip() or active["name"]
                save_notebook(active)
                st.rerun()
            confirm_delete = st.checkbox("I understand this permanently deletes this notebook")
            if st.button("Delete notebook", disabled=not confirm_delete):
                notebook_path(active["id"]).unlink(missing_ok=True)
                shutil.rmtree(UPLOADS_DIR / active["id"], ignore_errors=True)
                st.session_state.active_notebook_id = None
                st.rerun()

if not st.session_state.active_notebook_id:
    st.markdown(
        f'<div class="welcome"><div class="hero-mark">L</div>'
        f'<h1>Welcome to {esc(APP_NAME)}</h1>'
        f'<p>Create a notebook in the sidebar, add your documents, and start asking questions. '
        f'Every answer points back to the passage it came from.</p></div>',
        unsafe_allow_html=True,
    )
    st.stop()

nb = read_json(notebook_path(st.session_state.active_notebook_id), {})
if not nb:
    st.error("This notebook could not be loaded. Refresh the page.")
    st.stop()

# ----------------------------- Hero ----------------------------------------
st.markdown(
    f'<div class="hero"><div class="hero-mark">L</div><div>'
    f'<h1>{esc(nb["name"])}</h1>'
    f'<p>{esc(APP_TAGLINE)}</p>'
    f'<div class="chips"><span>{len(nb.get("sources", []))} sources</span>'
    f'<span>{len(nb.get("chunks", []))} indexed passages</span>'
    f'<span>{len(nb.get("flashcards", []))} flashcard decks</span>'
    f'<span>{len(nb.get("quizzes", []))} quizzes</span></div>'
    f'</div></div>',
    unsafe_allow_html=True,
)

tab_sources, tab_chat, tab_summary, tab_quiz, tab_cards, tab_audio, tab_history = st.tabs(
    ["Sources", "Ask", "Summary", "Quiz", "Flashcards", "Audio overview", "History"]
)

# -------------------------------- Sources -----------------------------------
with tab_sources:
    st.subheader("Add knowledge to this notebook")
    st.write("Upload documents or paste text. Lumen Studio extracts the text, splits it into passages and indexes them with Gemini embeddings.")
    uploads = st.file_uploader(
        "Upload sources (PDF, DOCX, TXT, Markdown)",
        type=["pdf", "docx", "txt", "md", "markdown"],
        accept_multiple_files=True,
        key=f"upload_{nb['id']}",
    )
    if st.button("Process uploaded files", disabled=not uploads, type="primary"):
        try:
            client = get_client(api_key)
            existing_ids = {s["id"] for s in nb.get("sources", [])}
            added = 0
            for uploaded in uploads or []:
                raw = uploaded.getvalue()
                sid = source_id(uploaded.name, raw)
                if sid in existing_ids:
                    st.info(f"Skipped duplicate: {uploaded.name}")
                    continue
                text = extract_text(uploaded.name, raw)
                pieces = split_into_chunks(text)
                if not pieces:
                    st.warning(f"No readable text found in {uploaded.name}. Scanned PDFs may need OCR.")
                    continue
                with st.spinner(f"Indexing {uploaded.name}..."):
                    vectors = embed_texts(client, pieces)
                source_record = {
                    "id": sid, "name": uploaded.name, "characters": len(text),
                    "chunks": len(pieces), "added_at": datetime.now().isoformat(timespec="seconds"),
                }
                nb.setdefault("sources", []).append(source_record)
                for index, (piece, vector) in enumerate(zip(pieces, vectors), start=1):
                    nb.setdefault("chunks", []).append({
                        "id": f"{sid}_{index}", "source_id": sid, "source_name": uploaded.name,
                        "chunk_index": index, "text": piece, "embedding": vector,
                    })
                added += 1
            save_notebook(nb)
            st.success(f"Processed {added} new source(s).")
            st.rerun()
        except Exception as exc:
            st.error(f"Could not process documents: {exc}")

    with st.expander("Paste text instead"):
        pasted_title = st.text_input("Source title", value="Pasted notes")
        pasted_text = st.text_area("Paste your text here", height=160)
        if st.button("Add pasted text", disabled=not pasted_text.strip()):
            try:
                client = get_client(api_key)
                raw = pasted_text.encode("utf-8")
                sid = source_id(pasted_title, raw)
                if any(s["id"] == sid for s in nb.get("sources", [])):
                    st.info("This source already exists.")
                else:
                    pieces = split_into_chunks(pasted_text)
                    with st.spinner("Creating embeddings..."):
                        vectors = embed_texts(client, pieces)
                    nb.setdefault("sources", []).append({
                        "id": sid, "name": pasted_title, "characters": len(pasted_text),
                        "chunks": len(pieces), "added_at": datetime.now().isoformat(timespec="seconds"),
                    })
                    for index, (piece, vector) in enumerate(zip(pieces, vectors), start=1):
                        nb.setdefault("chunks", []).append({
                            "id": f"{sid}_{index}", "source_id": sid, "source_name": pasted_title,
                            "chunk_index": index, "text": piece, "embedding": vector,
                        })
                    save_notebook(nb)
                    st.success("Text source added.")
                    st.rerun()
            except Exception as exc:
                st.error(f"Could not add text: {exc}")

    st.divider()
    st.subheader(f"Your sources ({len(nb.get('sources', []))})")
    if not nb.get("sources"):
        empty_state("No sources yet", "Upload a document above and it will show up here.")
    for source in list(nb.get("sources", [])):
        ext = Path(source["name"]).suffix.lower().lstrip(".") or "txt"
        col_a, col_c = st.columns([12, 1], vertical_alignment="center")
        col_a.markdown(
            f'<div class="src-row"><span class="src-badge {esc(ext)}">{esc(ext.upper())}</span>'
            f'<div><div class="src-name">{esc(source["name"])}</div>'
            f'<div class="src-meta">{source["chunks"]} passages, {source["characters"]:,} characters</div></div></div>',
            unsafe_allow_html=True,
        )
        if col_c.button("✕", key=f"remove_{source['id']}", help="Remove source"):
            nb["sources"] = [s for s in nb["sources"] if s["id"] != source["id"]]
            nb["chunks"] = [c for c in nb["chunks"] if c["source_id"] != source["id"]]
            save_notebook(nb)
            st.rerun()

# -------------------------------- Chat --------------------------------------
with tab_chat:
    st.subheader("Ask questions about your sources")
    st.caption("Answers are generated from retrieved document passages. Check the citations before relying on an answer.")

    source_options = {s["id"]: s["name"] for s in nb.get("sources", [])}
    scope = st.multiselect(
        "Search in",
        options=list(source_options),
        format_func=lambda key: source_options[key],
        placeholder="All sources",
        key=f"scope_{nb['id']}",
        help="Pick one or more sources to limit answers to them. Leave empty to search everything.",
    ) if source_options else []

    if not nb.get("messages"):
        empty_state("Ask your first question", "Try something specific, like \"What are the main arguments in chapter 2?\"")
    for message in nb.get("messages", []):
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            if message.get("citations"):
                with st.expander("Sources used"):
                    st.markdown(message["citations"])

    prompt = st.chat_input("Ask something about your documents...")
    if prompt:
        try:
            require_sources(nb)
            client = get_client(api_key)
            nb.setdefault("messages", []).append({"role": "user", "content": prompt, "created_at": datetime.now().isoformat()})
            with st.chat_message("user"):
                st.markdown(prompt)
            with st.chat_message("assistant"):
                with st.spinner("Searching your sources and preparing an answer..."):
                    matches = retrieve_chunks(client, nb, prompt, source_ids=set(scope) or None)
                    context = source_context(matches)
                    answer = generate(
                        client,
                        "You are a careful research assistant. Answer ONLY using the source excerpts below. "
                        "If the excerpts do not contain enough information, clearly say so. Do not invent facts. "
                        "Cite every substantive claim using [S1], [S2], etc. Preserve important nuance.\n\n"
                        f"SOURCE EXCERPTS:\n{context}\n\nQUESTION:\n{prompt}\n\nANSWER:"
                    )
                    legend = citation_legend(matches)
                    st.markdown(answer)
                    with st.expander("Sources used"):
                        st.markdown(legend or "No matching sources.")
            nb["messages"].append({
                "role": "assistant", "content": answer, "citations": legend,
                "created_at": datetime.now().isoformat(),
            })
            save_notebook(nb)
        except Exception as exc:
            st.error(f"Chat failed: {exc}")

# -------------------------------- Summary -----------------------------------
with tab_summary:
    st.subheader("Generate a source-grounded summary")
    depth = st.radio("Summary depth", ["Brief", "Standard", "Detailed"], index=1, horizontal=True)
    if st.button("Generate summary", type="primary"):
        try:
            require_sources(nb)
            client = get_client(api_key)
            with st.spinner("Summarizing your sources..."):
                # Evenly spaced passages keep the summary representative of the whole notebook.
                context = source_context(sample_chunks(nb, 40))
                summary = generate(
                    client,
                    "Create a useful study summary using ONLY the source excerpts. "
                    "Do not add outside facts. Use headings, bullet points, key terms and important details. "
                    "Include source markers such as [S1] wherever relevant. "
                    f"Depth: {depth}. If the excerpts are incomplete, say so.\n\n{context}"
                )
            record = {"depth": depth, "content": summary, "created_at": datetime.now().isoformat()}
            nb.setdefault("summaries", []).append(record)
            save_notebook(nb)
            st.success("Summary generated.")
        except Exception as exc:
            st.error(f"Summary failed: {exc}")

    if nb.get("summaries"):
        latest = nb["summaries"][-1]
        with st.container(border=True):
            st.markdown(latest["content"])
        st.download_button(
            "Download summary (.md)", latest["content"],
            file_name=f"{nb['name'].replace(' ', '_')}_summary.md",
            mime="text/markdown",
        )
    else:
        empty_state("No summary yet", "Choose a depth and generate one from your sources.")

# -------------------------------- Quiz --------------------------------------
with tab_quiz:
    st.subheader("Test your understanding")
    qa, qb = st.columns(2)
    quiz_count = qa.select_slider("Number of questions", options=[5, 6, 7, 8, 9, 10], value=5)
    difficulty = qb.selectbox("Difficulty", ["Easy", "Medium", "Hard"])
    if st.button("Generate quiz", type="primary"):
        try:
            require_sources(nb)
            client = get_client(api_key)
            context = source_context(sample_chunks(nb, 40))
            with st.spinner("Creating your quiz..."):
                raw = generate(
                    client,
                    "Create a multiple-choice quiz based ONLY on these source excerpts. "
                    "Return valid JSON only, no markdown fences, with this shape: "
                    '{"questions":[{"question":"...","options":["A...","B...","C...","D..."],'
                    '"correct_index":0,"explanation":"...","citation":"[S1]"}]}. '
                    f"Create exactly {quiz_count} questions at {difficulty} difficulty. "
                    "correct_index must be an integer from 0 to 3. Avoid ambiguous questions.\n\n"
                    f"SOURCES:\n{context}"
                )
            quiz_data = parse_json_object(raw)
            quiz_record = {
                "id": uuid.uuid4().hex[:8], "difficulty": difficulty,
                "questions": quiz_data["questions"], "created_at": datetime.now().isoformat(),
            }
            nb.setdefault("quizzes", []).append(quiz_record)
            save_notebook(nb)
            st.session_state.current_quiz_id = quiz_record["id"]
            st.rerun()
        except Exception as exc:
            st.error(f"Quiz generation failed: {exc}")

    quizzes = nb.get("quizzes", [])
    current_id = st.session_state.get("current_quiz_id")
    quiz = next((q for q in reversed(quizzes) if q["id"] == current_id), quizzes[-1] if quizzes else None)
    if quiz:
        st.caption(f"{quiz['difficulty']} difficulty, {len(quiz['questions'])} questions")
        with st.form(f"quiz_form_{quiz['id']}"):
            answers = {}
            for i, question in enumerate(quiz["questions"]):
                st.markdown(f'<div class="q-card"><b>{i + 1}. {esc(question["question"])}</b></div>', unsafe_allow_html=True)
                options = question.get("options", [])
                answers[i] = st.radio(
                    "Choose one", options, index=None, key=f"{quiz['id']}_q{i}",
                    label_visibility="collapsed",
                )
            submitted = st.form_submit_button("Submit answers", type="primary")
        if submitted:
            correct = 0
            for i, question in enumerate(quiz["questions"]):
                options = question.get("options", [])
                selected = answers.get(i)
                correct_index = int(question.get("correct_index", 0))
                is_correct = selected is not None and options.index(selected) == correct_index
                correct += int(is_correct)
                verdict = '<span class="verdict ok">Correct</span>' if is_correct else '<span class="verdict no">Incorrect</span>'
                st.markdown(f"**Question {i + 1}** {verdict}", unsafe_allow_html=True)
                st.caption(question.get("explanation", ""))
                if question.get("citation"):
                    st.caption(f"Reference: {question['citation']}")
            total = max(len(quiz["questions"]), 1)
            st.markdown(
                f'<div class="score">{correct}/{len(quiz["questions"])}<small>{correct / total * 100:.0f}% correct</small></div>',
                unsafe_allow_html=True,
            )

# -------------------------------- Flashcards --------------------------------
with tab_cards:
    st.subheader("Flashcards")
    st.caption("Short question-and-answer cards built from your sources. Mark what you know and keep drilling the rest.")
    card_count = st.select_slider("Cards per deck", options=[8, 10, 15, 20, 25, 30], value=10)
    deck_select_key = f"deck_select_{nb['id']}"
    if st.button("Generate flashcards", type="primary"):
        try:
            require_sources(nb)
            client = get_client(api_key)
            context = source_context(sample_chunks(nb, 40))
            with st.spinner("Writing your flashcards..."):
                raw = generate(
                    client,
                    "Create study flashcards based ONLY on these source excerpts. "
                    "Return valid JSON only, no markdown fences, with this shape: "
                    '{"cards":[{"front":"a clear question or key term","back":"a concise, accurate answer",'
                    '"citation":"[S1]"}]}. '
                    f"Create exactly {card_count} cards. Cover different ideas, keep each back under 40 words, "
                    "and do not use outside facts.\n\n"
                    f"SOURCES:\n{context}"
                )
            data = parse_json_object(raw)
            cards = [c for c in data.get("cards", []) if c.get("front") and c.get("back")]
            if not cards:
                raise ValueError("The model returned no usable cards. Try generating again.")
            deck = {"id": uuid.uuid4().hex[:8], "cards": cards, "known": [],
                    "created_at": datetime.now().isoformat(timespec="seconds")}
            nb.setdefault("flashcards", []).append(deck)
            save_notebook(nb)
            st.session_state[deck_select_key] = deck["id"]
            st.rerun()
        except Exception as exc:
            st.error(f"Flashcard generation failed: {exc}")

    decks = nb.get("flashcards", [])
    if not decks:
        empty_state("No flashcards yet", "Generate a deck and it will appear here, ready to study.")
    else:
        labels = {d["id"]: f"Deck {i + 1}: {len(d['cards'])} cards, {d['created_at'][:10]}" for i, d in enumerate(decks)}
        deck_ids = list(labels)
        if st.session_state.get(deck_select_key) not in deck_ids:
            st.session_state[deck_select_key] = deck_ids[-1]
        if len(deck_ids) > 1:
            deck_id = st.selectbox("Deck", deck_ids, format_func=labels.get, key=deck_select_key)
        else:
            deck_id = deck_ids[0]
        deck = next(d for d in decks if d["id"] == deck_id)
        cards = deck["cards"]
        known = set(deck.get("known", []))

        mode = st.radio("Study", ["All cards", "Still learning"], horizontal=True, key=f"fc_mode_{deck_id}")
        visible = [i for i in range(len(cards)) if mode == "All cards" or i not in known]

        pct = int(len(known) / len(cards) * 100)
        st.markdown(
            f'<div class="fc-bar"><div style="width:{pct}%"></div></div>'
            f'<div class="fc-meta"><span>{len(known)} of {len(cards)} known</span><span>{pct}%</span></div>',
            unsafe_allow_html=True,
        )

        if not visible:
            st.success("Every card in this deck is marked as known. Nice work.")
            if st.button("Reset progress", key=f"fc_reset_{deck_id}"):
                deck["known"] = []
                save_notebook(nb)
                st.session_state[f"fc_pos_{deck_id}"] = 0
                st.rerun()
        else:
            pos_key, show_key = f"fc_pos_{deck_id}", f"fc_show_{deck_id}"
            pos = max(0, min(st.session_state.get(pos_key, 0), len(visible) - 1))
            show = st.session_state.get(show_key, False)
            card_index = visible[pos]
            card = cards[card_index]

            side, text = ("Answer", card["back"]) if show else ("Question", card["front"])
            st.markdown(
                f'<div class="fc-stage{" back" if show else ""}">'
                f'<span class="fc-side">{side}</span>'
                f'<div class="fc-text">{esc(text)}</div>'
                f'<span class="fc-cite">Card {pos + 1} of {len(visible)} {esc(card.get("citation", ""))}</span></div>',
                unsafe_allow_html=True,
            )

            def go(new_pos: int) -> None:
                st.session_state[pos_key] = new_pos
                st.session_state[show_key] = False
                st.rerun()

            b1, b2, b3 = st.columns(3)
            if b1.button("Previous", key=f"fc_prev_{deck_id}", disabled=pos == 0, use_container_width=True):
                go(pos - 1)
            if b2.button("Show question" if show else "Show answer", key=f"fc_flip_{deck_id}",
                         type="primary", use_container_width=True):
                st.session_state[show_key] = not show
                st.rerun()
            if b3.button("Next", key=f"fc_next_{deck_id}", disabled=pos >= len(visible) - 1, use_container_width=True):
                go(pos + 1)

            if show:
                k1, k2 = st.columns(2)
                if k1.button("I knew this", key=f"fc_known_{deck_id}", use_container_width=True):
                    known.add(card_index)
                    deck["known"] = sorted(known)
                    save_notebook(nb)
                    # In "Still learning" the card leaves the list, so the next one slides into place.
                    go(pos if mode == "Still learning" else min(pos + 1, len(visible) - 1))
                if k2.button("Review again", key=f"fc_again_{deck_id}", use_container_width=True):
                    known.discard(card_index)
                    deck["known"] = sorted(known)
                    save_notebook(nb)
                    go(min(pos + 1, len(visible) - 1))

        # CSV opens in Anki, Quizlet and spreadsheets.
        buffer = io.StringIO()
        writer = csv.writer(buffer)
        writer.writerow(["front", "back", "source"])
        for c in cards:
            writer.writerow([c.get("front", ""), c.get("back", ""), c.get("citation", "")])
        st.download_button(
            "Export deck (.csv)", buffer.getvalue(),
            file_name=f"{nb['name'].replace(' ', '_')}_flashcards.csv", mime="text/csv",
        )

# -------------------------------- Audio -------------------------------------
with tab_audio:
    st.subheader("Audio overview")
    st.write("Generate a two-host conversational study overview from your sources, then convert it to speech.")
    audio_length = st.selectbox("Podcast length", ["Short (2–3 minutes)", "Medium (4–6 minutes)", "Long (7–10 minutes)"])
    if st.button("Generate podcast script", type="primary"):
        try:
            require_sources(nb)
            client = get_client(api_key)
            context = source_context(sample_chunks(nb, 35))
            with st.spinner("Writing a two-host discussion..."):
                script = generate(
                    client,
                    "Write an engaging educational podcast conversation between HOST 1 and HOST 2. "
                    "Use ONLY the provided sources; do not invent facts. Explain concepts clearly, "
                    "use natural transitions, and include source markers in a short show-notes section. "
                    f"Target length: {audio_length}.\n\nSOURCES:\n{context}"
                )
            record = {"id": uuid.uuid4().hex[:8], "script": script, "audio": None,
                      "created_at": datetime.now().isoformat()}
            nb.setdefault("podcasts", []).append(record)
            save_notebook(nb)
            st.session_state.current_podcast_id = record["id"]
            st.rerun()
        except Exception as exc:
            st.error(f"Podcast script generation failed: {exc}")

    podcasts = nb.get("podcasts", [])
    podcast_id = st.session_state.get("current_podcast_id")
    podcast = next((p for p in reversed(podcasts) if p["id"] == podcast_id), podcasts[-1] if podcasts else None)
    if podcast:
        with st.container(border=True):
            st.markdown(podcast["script"])
        st.download_button(
            "Download transcript (.md)", podcast["script"],
            file_name=f"{nb['name'].replace(' ', '_')}_podcast.md", mime="text/markdown",
        )
        if st.button("Convert script to MP3"):
            try:
                import asyncio
                import edge_tts
                # A simple alternating-host implementation; split on host labels.
                lines = re.split(r"(?=HOST\s*[12]\s*:)", podcast["script"], flags=re.I)

                async def make_audio():
                    combined = bytearray()
                    for line in lines:
                        clean = re.sub(r"^HOST\s*[12]\s*:\s*", "", line.strip(), flags=re.I)
                        clean = re.sub(r"\[[^\]]+\]", "", clean).strip()
                        if not clean:
                            continue
                        host_two = bool(re.match(r"HOST\s*2", line.strip(), re.I))
                        voice = "en-US-GuyNeural" if host_two else "en-US-JennyNeural"
                        communicate = edge_tts.Communicate(clean, voice)
                        async for chunk in communicate.stream():
                            if chunk["type"] == "audio":
                                combined.extend(chunk["data"])
                    return bytes(combined)

                with st.spinner("Generating speech audio..."):
                    audio_bytes = asyncio.run(make_audio())
                st.audio(audio_bytes, format="audio/mp3")
                st.download_button(
                    "Download podcast (.mp3)", audio_bytes,
                    file_name=f"{nb['name'].replace(' ', '_')}_podcast.mp3",
                    mime="audio/mpeg",
                )
            except Exception as exc:
                st.error(f"Audio generation failed: {exc}. You can still download the transcript.")
    else:
        empty_state("No audio overview yet", "Generate a script first, then turn it into an MP3.")

# -------------------------------- History -----------------------------------
with tab_history:
    st.subheader("Notebook activity")
    m1, m2, m3, m4, m5, m6 = st.columns(6)
    m1.metric("Sources", len(nb.get("sources", [])))
    m2.metric("Messages", len(nb.get("messages", [])))
    m3.metric("Summaries", len(nb.get("summaries", [])))
    m4.metric("Quizzes", len(nb.get("quizzes", [])))
    m5.metric("Decks", len(nb.get("flashcards", [])))
    m6.metric("Scripts", len(nb.get("podcasts", [])))
    if nb.get("messages"):
        st.divider()
        st.markdown("#### Conversation history")
        for msg in nb["messages"]:
            with st.expander(f"{msg['role'].title()}, {msg.get('created_at', '')[:16].replace('T', ' ')}"):
                st.markdown(msg["content"])
                if msg.get("citations"):
                    st.caption(msg["citations"])
    if st.button("Clear chat history"):
        nb["messages"] = []
        save_notebook(nb)
        st.rerun()

st.caption(f"{APP_NAME} is a local-first prototype. AI output can be incorrect; verify important information against the original sources.")
