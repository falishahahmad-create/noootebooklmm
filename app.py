import io
import os
import streamlit as st
import fitz
from docx import Document
from google import genai
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

st.set_page_config(page_title="StudyLM AI", page_icon="🍓", layout="wide")

st.markdown("""
<style>
.stApp{background:#fffafd}
[data-testid="stSidebar"]{background:#fce8f2}
.block-container{padding-top:1.8rem}
.hero{padding:1.5rem;border-radius:18px;background:linear-gradient(120deg,#ffe5f1,#f0eaff);border:1px solid #f2d5e5}
</style>
""", unsafe_allow_html=True)

DEFAULTS = {
    "api_key": "", "model": "gemini-2.5-flash", "chunks": [],
    "vectorizer": None, "matrix": None, "sources": [],
    "history": [], "notes": ""
}
for k, v in DEFAULTS.items():
    if k not in st.session_state:
        st.session_state[k] = v

def get_api_key():
    try:
        secret = st.secrets.get("GEMINI_API_KEY", "")
    except Exception:
        secret = ""
    return (secret or os.getenv("GEMINI_API_KEY", "") or st.session_state.api_key).strip()

def get_client():
    key = get_api_key()
    if not key:
        raise RuntimeError("Add GEMINI_API_KEY in Streamlit Secrets or enter it in the sidebar.")
    return genai.Client(api_key=key)

def generate(prompt):
    response = get_client().models.generate_content(
        model=st.session_state.model,
        contents=prompt,
    )
    return response.text or ""

def extract(upload):
    name, raw = upload.name, upload.getvalue()
    ext = name.rsplit(".", 1)[-1].lower()
    pages = []
    if ext == "pdf":
        pdf = fitz.open(stream=raw, filetype="pdf")
        for i, page in enumerate(pdf):
            text = page.get_text("text").strip()
            if text:
                pages.append({"source": name, "page": i + 1, "text": text})
    elif ext == "docx":
        doc = Document(io.BytesIO(raw))
        text = "\n".join(p.text for p in doc.paragraphs if p.text.strip())
        if text:
            pages.append({"source": name, "page": None, "text": text})
    elif ext in ("txt", "md"):
        text = raw.decode("utf-8", errors="replace").strip()
        if text:
            pages.append({"source": name, "page": None, "text": text})
    else:
        raise ValueError("Supported files: PDF, DOCX, TXT, MD.")
    return pages

def make_chunks(pages, size=350, overlap=60):
    chunks = []
    for page in pages:
        words = page["text"].split()
        start = 0
        while start < len(words):
            part = " ".join(words[start:start + size])
            if part.strip():
                chunks.append({**page, "text": part})
            if start + size >= len(words):
                break
            start += size - overlap
    return chunks

def retrieve(question, top_k=6):
    if not st.session_state.chunks or st.session_state.matrix is None:
        return []
    query = st.session_state.vectorizer.transform([question])
    scores = cosine_similarity(query, st.session_state.matrix).flatten()
    indices = scores.argsort()[::-1][:top_k]
    return [(st.session_state.chunks[i], float(scores[i]))
            for i in indices if scores[i] > 0]

def generate_from_sources(instruction, top_k=8):
