import os
from io import BytesIO
from typing import List, Dict, Any, Optional

import numpy as np
import streamlit as st
import faiss
from groq import Groq
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer

# =====================================
# 1) GLOBAL CONFIG
# =====================================

st.set_page_config(
    page_title="RAG AI Assistant",
    page_icon="✨",
    layout="wide",
)

# =====================================
# Custom UI Styling
# =====================================

st.markdown(
    """
    <style>
    
    /* Hide Streamlit footer / menu */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}

    body {
        background: #f6f7fb;
    }

    /* Hero Section */
    .hero-title {
        font-size: 48px;
        font-weight: 900;
        text-align: center;
        background: linear-gradient(90deg, #6a5af9, #ff4d94);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: -10px;
    }
    .hero-subtitle {
        text-align: center;
        color: #525252;
        font-size: 20px;
        margin-bottom: 30px;
    }

    /* Chat bubble styling */
    .chat-bubble-user {
        background: #6a5af9;
        padding: 15px 18px;
        border-radius: 18px;
        color: white;
        margin: 8px 0;
        max-width: 78%;
        float: right;
        box-shadow: 0px 4px 14px rgba(0,0,0,0.1);
    }

    .chat-bubble-assistant {
        background: white;
        padding: 15px 18px;
        border-radius: 18px;
        color: #333;
        margin: 8px 0;
        max-width: 78%;
        float: left;
        border: 1px solid #e5e5e5;
        box-shadow: 0px 4px 12px rgba(0,0,0,0.04);
    }

    /* Chat container */
    .chat-container {
        height: 58vh;
        overflow-y: auto;
        padding: 20px;
        border-radius: 20px;
        background: #ffffff80;
        backdrop-filter: blur(8px);
        border: 1px solid #eaeaea;
    }

    /* Input box floating */
    .floating-input {
        width: 100%;
        position: fixed;
        bottom: 20px;
        left: 50%;
        transform: translateX(-50%);
    }

    </style>
    """,
    unsafe_allow_html=True,
)

# =====================================
# SYSTEM & MODEL CONFIG
# =====================================

BASE_SYSTEM_PROMPT = (
    "You are a helpful AI assistant. "
    "Use the provided PDF context when relevant. If unsure, say you don’t know. "
    "Be clear, structured, and concise."
)

GROQ_MODEL_NAME = "llama-3.3-70b-versatile"
EMBED_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
DATA_FOLDER = "data"

GROQ_API_KEY = st.secrets.get("GROQ_API_KEY", "")

if not GROQ_API_KEY:
    st.error("🚨 Missing GROQ_API_KEY in Streamlit Secrets.")
    st.stop()

groq_client = Groq(api_key=GROQ_API_KEY)

# =====================================
# Load embedding model once
# =====================================

@st.cache_resource(show_spinner=True)
def load_embeddings():
    return SentenceTransformer(EMBED_MODEL_NAME)

embedding_model = load_embeddings()

# =====================================
# Helper functions
# =====================================

def estimate_tokens(text):
    return len(text.split())


def clean_think(raw):
    while True:
        s = raw.find("<think>")
        if s == -1:
            return raw
        e = raw.find("</think>", s)
        if e == -1:
            return raw[:s]
        raw = raw[:s] + raw[e + len("</think>") :]


def split_text(text, size=800, overlap=200):
    chunks = []
    start = 0
    text = text.replace("\r", "").replace("\n", " ")
    while start < len(text):
        end = min(start + size, len(text))
        chunks.append(text[start:end])
        start += size - overlap
    return chunks


def load_pdf(path, src):
    docs = []
    try:
        reader = PdfReader(path)
    except:
        return docs

    for i, page in enumerate(reader.pages, 1):
        text = (page.extract_text() or "").strip()
        if not text:
            continue
        for chunk in split_text(text):
            docs.append({"text": chunk, "source": f"{src} - page {i}"})
    return docs


def load_pdfs_from_dir(folder):
    docs = []
    if not os.path.isdir(folder):
        return docs
    for f in os.listdir(folder):
        if f.lower().endswith(".pdf"):
            docs.extend(load_pdf(os.path.join(folder, f), f"data/{f}"))
    return docs


def load_uploaded(files):
    docs = []
    for up in files:
        try:
            reader = PdfReader(BytesIO(up.read()))
        except:
            continue
        for i, page in enumerate(reader.pages, 1):
            text = (page.extract_text() or "").strip()
            for chunk in split_text(text):
                docs.append({"text": chunk, "source": f"upload/{up.name} - page {i}"})
    return docs


def build_index(docs):
    if not docs:
        return None, [], []
    texts = [d["text"] for d in docs]
    meta = [{"source": d["source"]} for d in docs]
    enc = embedding_model.encode(texts, normalize_embeddings=True)
    enc = np.asarray(enc, dtype="float32")
    idx = faiss.IndexFlatIP(enc.shape[1])
    idx.add(enc)
    return idx, texts, meta


# =====================================
# Index building (cached in session)
# =====================================

def ensure_index(uploaded):
    uploaded_tag = [(f.name, f.size) for f in uploaded]
    prev = st.session_state.get("file_ids")

    if "index" not in st.session_state or uploaded_tag != prev:
        with st.spinner("🔍 Building vector index..."):
            docs = load_pdfs_from_dir(DATA_FOLDER)
            docs += load_uploaded(uploaded)
            idx, texts, meta = build_index(docs)
            st.session_state.index = idx
            st.session_state.texts = texts
            st.session_state.meta = meta
            st.session_state.file_ids = uploaded_tag


def search(query, k=4):
    idx = st.session_state.get("index")
    texts = st.session_state.get("texts", [])
    meta = st.session_state.get("meta", [])
    if idx is None:
        return []
    q = embedding_model.encode([query], normalize_embeddings=True)
    q = np.asarray(q, dtype="float32")
    dists, ids = idx.search(q, min(k, len(texts)))
    results = []
    for score, i in zip(dists[0], ids[0]):
        if 0 <= i < len(texts):
            results.append({"text": texts[i], "source": meta[i]["source"], "score": float(score)})
    return results


def build_messages(query, chunks):
    msgs = [{"role": "system", "content": BASE_SYSTEM_PROMPT}]
    if chunks:
        context = "\n\n---\n\n".join(c["text"] for c in chunks)
        msgs.append({"role": "system", "content": f"Relevant PDF context:\n{context}"})
    for m in st.session_state.history:
        msgs.append(m)
    return msgs


# =====================================
# UI – HERO SECTION
# =====================================

st.markdown("<h1 class='hero-title'>✨ RAG AI Assistant</h1>", unsafe_allow_html=True)
st.markdown("<p class='hero-subtitle'>Chat intelligently with your PDFs using Groq + HuggingFace embeddings</p>", unsafe_allow_html=True)

# =====================================
# Sidebar UI
# =====================================

st.sidebar.title("📂 Documents & Settings")

uploaded_files = st.sidebar.file_uploader(
    "Upload PDFs",
    type=["pdf"],
    accept_multiple_files=True,
    help="Add additional PDFs for retrieval."
)

ensure_index(uploaded_files)

# Indexed info
st.sidebar.info(f"📄 Chunks indexed: **{len(st.session_state.get('texts', []))}**")

if st.sidebar.button("Reset Chat"):
    st.session_state.history = []
    st.experimental_rerun()

# =====================================
# Chat container
# =====================================

if "history" not in st.session_state:
    st.session_state.history = []

st.markdown("<div class='chat-container'>", unsafe_allow_html=True)

# show messages
for msg in st.session_state.history:
    bubble_class = "chat-bubble-user" if msg["role"] == "user" else "chat-bubble-assistant"
    st.markdown(f"<div class='{bubble_class}'>{msg['content']}</div>", unsafe_allow_html=True)

st.markdown("</div>", unsafe_allow_html=True)


# =====================================
# Input Box
# =====================================

user_input = st.chat_input("Type a message...")

if user_input:
    # save user msg
    st.session_state.history.append({"role": "user", "content": user_input})

    # retrieve
    chunks = search(user_input)

    # prepare messages
    msgs = build_messages(user_input, chunks)

    # stream reply
    with st.chat_message("assistant"):
        placeholder = st.empty()
        raw = ""
        try:
            stream = groq_client.chat.completions.create(
                model=GROQ_MODEL_NAME,
                messages=msgs,
                max_tokens=800,
                temperature=0.2,
                stream=True,
            )
            for chunk in stream:
                delta = chunk.choices[0].delta
                if delta and delta.content:
                    raw += delta.content
                    placeholder.markdown(clean_think(raw))
        except Exception as e:
            raw = f"⚠️ Error: {e}"
            placeholder.markdown(raw)

    st.session_state.history.append({"role": "assistant", "content": clean_think(raw)})
    st.experimental_rerun()
