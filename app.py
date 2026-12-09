import os
import io
import re
import json
import hashlib
from typing import List, Dict, Any

import numpy as np
import streamlit as st
from openai import OpenAI
import fitz  # PyMuPDF
from docx import Document

st.set_page_config(
    page_title="StudyLM AI",
    page_icon="🍓",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ----------------------------- Styling ---------------------------------------
st.markdown("""
<style>
:root { --pink: #f4c4dc; --ink: #28243a; }
.stApp { background: #fffafd; color: var(--ink); }
[data-testid="stSidebar"] { background: #fce8f2; }
.block-container { padding-top: 2rem; }
.hero {
  padding: 1.4rem 1.6rem; border-radius: 18px;
  background: linear-gradient(120deg,#ffe5f1,#f0eaff);
  border: 1px solid #f2d5e5; margin-bottom: 1rem;
}
.hero h1 { margin: 0; color: #29243b; }
.small-muted { color: #746b7b; font-size: .9rem; }
.stButton > button { border-radius: 12px; }
</style>
""", unsafe_allow_html=True)

# ----------------------------- Helpers ---------------------------------------
def get_api_key() -> str:
    key = ""
    try:
        key = st.secrets.get("OPENAI_API_KEY", "")
    except Exception:
        pass
    return key or os.getenv("OPENAI_API_KEY", "") or st.session_state.get("manual_api_key", "")

def get_client() -> OpenAI:
    key = get_api_key()
    if not key:
        raise RuntimeError("Add your OpenAI API key in the sidebar or Streamlit Secrets.")
    return OpenAI(api_key=key)

def extract_file(uploaded_file) -> List[Dict[str, Any]]:
    name = uploaded_file.name
    data = uploaded_file.getvalue()
    ext = name.lower().rsplit(".", 1)[-1] if "." in name else ""
    pages = []
    if ext == "pdf":
        pdf = fitz.open(stream=data, filetype="pdf")
        for i, page in enumerate(pdf):
            text = page.get_text("text").strip()
            if text:
                pages.append({"source": name, "page": i + 1, "text": text})
    elif ext == "docx":
        doc = Document(io.BytesIO(data))
        text = "\n".join(p.text for p in doc.paragraphs if p.text.strip())
        if text:
            pages.append({"source": name, "page": None, "text": text})
    elif ext in {"txt", "md"}:
        text = data.decode("utf-8", errors="replace").strip()
        if text:
            pages.append({"source": name, "page": None, "text": text})
    else:
        raise ValueError(f"Unsupported file type: .{ext}")
    return pages

def make_chunks(pages: List[Dict[str, Any]], chunk_words: int = 420, overlap: int = 70):
    chunks = []
    for page in pages:
        words = page["text"].split()
        if not words:
            continue
        start = 0
        while start < len(words):
            part = words[start:start + chunk_words]
            chunks.append({
                "source": page["source"],
                "page": page["page"],
                "text": " ".join(part),
            })
            if start + chunk_words >= len(words):
                break
            start += chunk_words - overlap
    return chunks

def embed_texts(client: OpenAI, texts: List[str], model: str) -> np.ndarray:
    vectors = []
    batch_size = 64
    for i in range(0, len(texts), batch_size):
        response = client.embeddings.create(
            model=model,
            input=texts[i:i + batch_size],
        )
        vectors.extend([item.embedding for item in response.data])
    arr = np.array(vectors, dtype=np.float32)
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    return arr / np.maximum(norms, 1e-12)

def retrieve(question: str, client: OpenAI, top_k: int = 6):
    if not st.session_state.get("chunks") or st.session_state.get("vectors") is None:
        return []
    q_resp = client.embeddings.create(
        model=st.session_state.embedding_model,
        input=[question],
    )
    q = np.array(q_resp.data[0].embedding, dtype=np.float32)
    q = q / max(float(np.linalg.norm(q)), 1e-12)
    scores = st.session_state.vectors @ q
    indices = np.argsort(scores)[::-1][:top_k]
    return [(st.session_state.chunks[int(i)], float(scores[int(i)])) for i in indices]

def answer_with_sources(question: str, client: OpenAI, history=None):
    matches = retrieve(question, client)
    if not matches:
        raise RuntimeError("Please upload and process at least one source first.")
    context = "\n\n".join(
        f"[Source {i+1}: {c['source']}, page {c['page'] if c['page'] else 'not available'}]\n{c['text']}"
        for i, (c, _) in enumerate(matches)
    )
    messages = [
        {"role": "system", "content":
         "You are StudyLM AI, a careful study assistant. Answer using only the supplied source excerpts. "
         "If the excerpts do not contain the answer, say that the uploaded sources do not provide enough information. "
         "Do not invent citations. Cite supporting statements inline using [Source 1], [Source 2], etc. "
         "At the end, add a short 'Sources' list using only the supplied source labels."},
    ]
    if history:
        messages.extend(history[-6:])
    messages.append({"role": "user", "content": f"Question: {question}\n\nSOURCE EXCERPTS:\n{context}"})
    result = client.chat.completions.create(
        model=st.session_state.chat_model,
        messages=messages,
        temperature=0.2,
    )
    return result.choices[0].message.content, matches

def generate_from_sources(instruction: str, client: OpenAI):
    matches = retrieve(instruction, client, top_k=8)
    if not matches:
        raise RuntimeError("Please upload and process sources first.")
    context = "\n\n".join(
        f"[{c['source']}, page {c['page'] if c['page'] else 'not available'}]\n{c['text']}"
        for c, _ in matches
    )
    result = client.chat.completions.create(
        model=st.session_state.chat_model,
        messages=[
            {"role": "system", "content":
             "Create accurate study material using only the provided excerpts. "
             "Do not invent facts. If the source material is insufficient, say so."},
            {"role": "user", "content": f"{instruction}\n\nSOURCE MATERIAL:\n{context}"},
        ],
        temperature=0.3,
    )
    return result.choices[0].message.content

def reset_notebook():
    st.session_state.chunks = []
    st.session_state.vectors = None
    st.session_state.pages = []
    st.session_state.chat_history = []
    st.session_state.processed_names = []

for key, default in {
    "chunks": [], "vectors": None, "pages": [], "chat_history": [],
    "processed_names": [], "manual_api_key": "",
    "chat_model": "gpt-4.1-mini", "embedding_model": "text-embedding-3-small",
    "notes": "",
}.items():
    if key not in st.session_state:
        st.session_state[key] = default

# ----------------------------- Sidebar ---------------------------------------
with st.sidebar:
    st.markdown("## 🍓 StudyLM AI")
    st.caption("Your AI-powered learning notebook")
    st.divider()
    st.markdown("### 🔐 AI connection")
    manual_key = st.text_input(
        "OpenAI API key",
        type="password",
        value=st.session_state.manual_api_key,
        help="Optional for local testing. For deployment, use Streamlit Secrets.",
    )
    st.session_state.manual_api_key = manual_key
    st.caption("Your key is used by this app session. Never paste it into public code or GitHub.")
    st.session_state.chat_model = st.text_input("Chat model", value=st.session_state.chat_model)
    st.session_state.embedding_model = st.text_input(
        "Embedding model", value=st.session_state.embedding_model
    )
    st.divider()
    st.markdown("### 📚 Sources")
    uploads = st.file_uploader(
        "Upload PDF, DOCX, TXT or MD",
        type=["pdf", "docx", "txt", "md"],
        accept_multiple_files=True,
    )
    if st.button("✨ Process my sources", use_container_width=True, type="primary"):
        if not uploads:
            st.warning("Upload at least one document.")
        else:
            try:
                client = get_client()
                with st.spinner("Reading documents and creating searchable chunks..."):
                    all_pages = []
                    for f in uploads:
                        all_pages.extend(extract_file(f))
                    chunks = make_chunks(all_pages)
                    if not chunks:
                        raise RuntimeError("No readable text found. Scanned PDFs may need OCR.")
                    vectors = embed_texts(client, [c["text"] for c in chunks], st.session_state.embedding_model)
                    st.session_state.pages = all_pages
                    st.session_state.chunks = chunks
                    st.session_state.vectors = vectors
                    st.session_state.processed_names = sorted(set(c["source"] for c in chunks))
                    st.session_state.chat_history = []
                st.success(f"Processed {len(st.session_state.processed_names)} source(s) into {len(chunks)} searchable sections.")
            except Exception as e:
                st.error(f"Could not process sources: {e}")
    if st.session_state.processed_names:
        st.markdown("**Processed sources**")
        for source in st.session_state.processed_names:
            st.caption("📄 " + source)
    if st.button("🗑️ Clear notebook", use_container_width=True):
        reset_notebook()
        st.rerun()

# ----------------------------- Main UI ---------------------------------------
st.markdown("""
<div class="hero">
  <h1>🍓 StudyLM AI</h1>
  <p><b>Your little AI-powered learning world</b></p>
  <span class="small-muted">Upload sources, ask questions, and turn your documents into study materials.</span>
</div>
""", unsafe_allow_html=True)

if st.session_state.processed_names:
    a, b, c = st.columns(3)
    a.metric("Sources", len(st.session_state.processed_names))
    b.metric("Searchable sections", len(st.session_state.chunks))
    c.metric("Chat messages", len(st.session_state.chat_history))
else:
    st.info("Start by adding an OpenAI API key and uploading sources in the left sidebar.")

tab_chat, tab_summary, tab_studio, tab_notes = st.tabs(
    ["💬 AI Chat", "📝 Summary", "✨ Study Studio", "📒 Notes"]
)

with tab_chat:
    st.subheader("Chat with your sources")
    for item in st.session_state.chat_history:
        with st.chat_message(item["role"]):
            st.markdown(item["content"])
    prompt = st.chat_input("Ask your notebook anything...")
    if prompt:
        try:
            client = get_client()
            st.session_state.chat_history.append({"role": "user", "content": prompt})
            with st.spinner("Searching your sources and preparing an answer..."):
                answer, matches = answer_with_sources(prompt, client, st.session_state.chat_history[:-1])
            st.session_state.chat_history.append({"role": "assistant", "content": answer})
            st.rerun()
        except Exception as e:
            st.error(str(e))
    if st.session_state.chat_history and st.button("Clear chat history"):
        st.session_state.chat_history = []
        st.rerun()

with tab_summary:
    st.subheader("Source summary")
    st.write("Create a source-grounded summary of the documents you've processed.")
    summary_type = st.selectbox("Summary style", ["Concise overview", "Detailed chapter summary", "Key concepts and definitions", "Exam revision notes"])
    if st.button("Generate summary", type="primary", key="summary_btn"):
        try:
            client = get_client()
            with st.spinner("Generating summary..."):
                output = generate_from_sources(
                    f"Create a {summary_type.lower()} of the provided material. Use headings and bullet points. Include important details and terminology.",
                    client,
                )
            st.markdown(output)
            st.download_button("Download summary", output, file_name="studylm_summary.md")
        except Exception as e:
            st.error(str(e))

with tab_studio:
    st.subheader("Study Studio")
    tool = st.selectbox(
        "Choose a study tool",
        ["Flashcards", "Quiz", "Study guide", "Mind map outline", "Slide deck outline", "Audio overview script"],
    )
    level = st.selectbox("Difficulty / detail", ["Beginner", "Intermediate", "Advanced"])
    if st.button("Generate", type="primary", key="studio_generate"):
        prompts = {
            "Flashcards": f"Create 12 useful flashcards at {level} level. Format each as 'Q:' and 'A:'. Cover distinct ideas.",
            "Quiz": f"Create a 10-question multiple-choice quiz at {level} level. Give four options per question, then an answer key with brief explanations at the end.",
            "Study guide": f"Create a well-organized study guide at {level} level with headings, key terms, explanations, and a quick revision checklist.",
            "Mind map outline": f"Create a hierarchical mind map outline at {level} level. Use indented branches and concise labels.",
            "Slide deck outline": f"Create a 8-slide presentation outline at {level} level. For each slide provide a title and 3-5 bullets.",
            "Audio overview script": f"Write a friendly two-host educational audio discussion script at {level} level based on the source. Do not add facts absent from the source.",
        }
        try:
            client = get_client()
            with st.spinner(f"Creating {tool.lower()}..."):
                output = generate_from_sources(prompts[tool], client)
            st.markdown(output)
            st.download_button("Download study material", output, file_name=f"studylm_{tool.lower().replace(' ', '_')}.md")
        except Exception as e:
            st.error(str(e))
    st.caption("These tools generate text-based learning materials. Audio/video file production and interactive flashcard/quiz modes can be added in later versions.")

with tab_notes:
    st.subheader("Notebook notes")
    st.session_state.notes = st.text_area(
        "Write and save your notes for this session",
        value=st.session_state.notes,
        height=300,
        placeholder="Write your ideas, reminders, and revision notes here...",
    )
    st.download_button(
        "Download notes",
        st.session_state.notes,
        file_name="studylm_notes.txt",
        disabled=not bool(st.session_state.notes.strip()),
    )

st.divider()
st.caption("StudyLM AI is an independent learning project, not an official Google NotebookLM product.")
