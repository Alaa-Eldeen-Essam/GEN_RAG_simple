import os
from io import BytesIO
from typing import List, Dict, Any, Optional
import base64

import numpy as np
import streamlit as st
import faiss
from groq import Groq
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer


# =========================================================
# 🔧 CONFIG
# =========================================================
st.set_page_config(
    page_title="RAG AI Assistant",
    page_icon="🤖",
    layout="wide",
)

GROQ_MODEL_NAME = "llama-3.3-70b-versatile"
EMBED_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
DATA_FOLDER = "data"

BASE_SYSTEM_PROMPT = (
    "You are a helpful AI assistant. Use PDF context if useful. "
    "If unsure, say you don't know. Be clear and concise."
)

# Load API Key
GROQ_API_KEY = st.secrets.get("GROQ_API_KEY", "")
if not GROQ_API_KEY:
    st.error("🚨 Missing GROQ_API_KEY in secrets.")
    st.stop()

groq_client = Groq(api_key=GROQ_API_KEY)


# =========================================================
# 🌗 THEME TOGGLE
# =========================================================
if "theme" not in st.session_state:
    st.session_state.theme = "light"

theme = st.session_state.theme


def toggle_theme():
    st.session_state.theme = "dark" if st.session_state.theme == "light" else "light"
    st.rerun()


theme_button_label = "🌙 Dark Mode" if theme == "light" else "☀️ Light Mode"
st.sidebar.button(theme_button_label, on_click=toggle_theme)


# =========================================================
# 🎨 DYNAMIC CSS (depends on theme)
# =========================================================

LIGHT_COLORS = {
    "background": "#f5f6fa",
    "chat_user": "#6a5af9",
    "chat_assistant": "linear-gradient(135deg, #ff9a8b, #ff6a88, #ff99ac)",
    "text": "#222",
}

DARK_COLORS = {
    "background": "#0e1117",
    "chat_user": "#4b39ef",
    "chat_assistant": "linear-gradient(135deg, #7a1fa2, #c2185b)",
    "text": "#f5f5f5",
}

COL = DARK_COLORS if theme == "dark" else LIGHT_COLORS

st.markdown(
    f"""
    <style>
    body {{
        background: {COL['background']} !important;
        color: {COL['text']} !important;
    }}

    .chat-message {{
        margin-bottom: 25px;
        display: flex;
        gap: 15px;
        align-items: flex-start;
    }}

    .avatar {{
        width: 42px;
        height: 42px;
        border-radius: 50%;
        display: flex;
        align-items: center;
        justify-content: center;
        font-size: 22px;
        background: #ffffff22;
    }}

    .bubble-user {{
        max-width: 70%;
        padding: 14px 18px;
        background: {COL['chat_user']};
        color: white;
        border-radius: 18px 18px 4px 18px;
        box-shadow: 0 3px 12px #00000020;
    }}

    .bubble-assistant {{
        max-width: 70%;
        padding: 14px 18px;
        background: {COL['chat_assistant']};
        color: white;
        border-radius: 18px 18px 18px 4px;
        box-shadow: 0 3px 12px #00000030;
    }}

    /* Typing animation */
    .typing {{
        width: 45px;
        height: 20px;
        display: flex;
        justify-content: space-between;
    }}

    .typing span {{
        width: 8px;
        height: 8px;
        background: #ffffffaa;
        border-radius: 50%;
        animation: bounce 1.3s infinite;
    }}

    @keyframes bounce {{
        0%, 80%, 100% {{ transform: scale(0); }}
        40% {{ transform: scale(1); }}
    }}

    .typing span:nth-child(2) {{ animation-delay: .2s; }}
    .typing span:nth-child(3) {{ animation-delay: .4s; }}
    </style>
    """,
    unsafe_allow_html=True,
)


# =========================================================
# 🚀 Load Embeddings
# =========================================================

@st.cache_resource(show_spinner=True)
def load_embeddings():
    return SentenceTransformer(EMBED_MODEL_NAME)

embedding_model = load_embeddings()


# =========================================================
# 🔧 Utility Functions
# =========================================================
def clean_think(raw):
    while True:
        s = raw.find("<think>")
        if s == -1:
            return raw
        e = raw.find("</think>", s)
        if e == -1:
            return raw[:s]
        raw = raw[:s] + raw[e + 8:]


def split_text(text, size=800, overlap=200):
    text = text.replace("\r", "").replace("\n", " ")
    out = []
    start = 0
    while start < len(text):
        out.append(text[start:start + size])
        start += size - overlap
    return out


def parse_pdf_from_path(path, src):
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
            docs.append({"text": chunk, "source": f"{src} - p{i}"})
    return docs


def load_pdfs_from_dir(folder):
    docs = []
    if not os.path.isdir(folder):
        return docs
    for f in os.listdir(folder):
        if f.lower().endswith(".pdf"):
            docs += parse_pdf_from_path(os.path.join(folder, f), f"data/{f}")
    return docs


def load_uploaded(files):
    docs = []
    for f in files:
        try:
            reader = PdfReader(BytesIO(f.read()))
        except:
            continue

        for i, page in enumerate(reader.pages, 1):
            text = (page.extract_text() or "").strip()
            for chunk in split_text(text):
                docs.append({"text": chunk, "source": f"upload/{f.name} - p{i}"})
    return docs


def build_faiss(docs):
    if not docs:
        return None, [], []

    texts = [d["text"] for d in docs]
    meta = [{"source": d["source"]} for d in docs]

    emb = embedding_model.encode(texts, normalize_embeddings=True)
    emb = np.asarray(emb, dtype="float32")

    idx = faiss.IndexFlatIP(emb.shape[1])
    idx.add(emb)

    return idx, texts, meta


# =========================================================
# 🧠 Build Vector Index (cached)
# =========================================================

def ensure_index(uploaded):
    files_tag = [(f.name, f.size) for f in uploaded]
    prev = st.session_state.get("file_ids")

    if "faiss" not in st.session_state or files_tag != prev:
        with st.spinner("Building embeddings..."):
            docs = load_pdfs_from_dir(DATA_FOLDER)
            docs += load_uploaded(uploaded)

            idx, texts, meta = build_faiss(docs)

            st.session_state.faiss = idx
            st.session_state.texts = texts
            st.session_state.meta = meta
            st.session_state.file_ids = files_tag


def search(query, k=4):
    idx = st.session_state.get("faiss")
    txt = st.session_state.get("texts", [])
    meta = st.session_state.get("meta", [])

    if idx is None:
        return []

    q = embedding_model.encode([query], normalize_embeddings=True)
    q = np.asarray(q, dtype="float32")

    d, i = idx.search(q, min(k, len(txt)))
    results = []

    for score, idx in zip(d[0], i[0]):
        if 0 <= idx < len(txt):
            results.append(
                {
                    "text": txt[idx],
                    "source": meta[idx]["source"],
                    "score": float(score),
                }
            )
    return results


def build_messages(user_input, chunks):
    msgs = [{"role": "system", "content": BASE_SYSTEM_PROMPT}]
    if chunks:
        joined = "\n\n---\n\n".join(c["text"] for c in chunks)
        msgs.append({"role": "system", "content": f"PDF Context:\n{joined}"})

    for m in st.session_state.history:
        msgs.append(m)

    return msgs


# =========================================================
# 📘 Sidebar Document Preview
# =========================================================
st.sidebar.subheader("📄 Document Preview")

uploaded_files = st.sidebar.file_uploader(
    "Upload PDFs",
    type=["pdf"],
    accept_multiple_files=True,
)

ensure_index(uploaded_files)


def pdf_to_images(file_bytes):
    """Return base64-encoded PNG previews."""
    try:
        import fitz  # PyMuPDF
    except:
        st.warning("Install PyMuPDF for thumbnails.")
        return []

    doc = fitz.open(stream=file_bytes, filetype="pdf")
    thumbs = []
    for page in doc:
        pix = page.get_pixmap(matrix=fitz.Matrix(0.4, 0.4))
        img_bytes = pix.tobytes("png")
        b64 = base64.b64encode(img_bytes).decode()
        thumbs.append(b64)
    return thumbs


# Preview PDFs
if uploaded_files:
    for uf in uploaded_files:
        st.sidebar.write(f"**{uf.name}**")
        thumbs = pdf_to_images(uf.read())
        for img_b64 in thumbs[:4]:
            st.sidebar.image(f"data:image/png;base64,{img_b64}", use_container_width=True)
        st.sidebar.markdown("---")


# =========================================================
# 💬 CHAT UI
# =========================================================

st.markdown(
    "<h1 style='text-align:center; margin-top:-20px;'>🤖 RAG AI Assistant</h1>",
    unsafe_allow_html=True,
)

if "history" not in st.session_state:
    st.session_state.history = []

# Display history
for msg in st.session_state.history:
    avatar = "😎" if msg["role"] == "user" else "🤖"
    bubble = "bubble-user" if msg["role"] == "user" else "bubble-assistant"

    st.markdown(
        f"""
        <div class="chat-message">
            <div class="avatar">{avatar}</div>
            <div class="{bubble}">{msg['content']}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


# =========================================================
# 📝 User Input
# =========================================================

user_input = st.chat_input("Type your message here...")

if user_input:
    # Save user message
    st.session_state.history.append({"role": "user", "content": user_input})

    # Retrieve context
    chunks = search(user_input)

    # Build LLM input
    msgs = build_messages(user_input, chunks)

    # Typing animation bubble
    typing_placeholder = st.empty()
    typing_placeholder.markdown(
        """
        <div class="chat-message">
            <div class="avatar">🤖</div>
            <div class="bubble-assistant">
                <div class="typing">
                    <span></span><span></span><span></span>
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Stream reply
    final = ""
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
                final += delta.content
                cleaned = clean_think(final)
                typing_placeholder.markdown(
                    f"""
                    <div class="chat-message">
                        <div class="avatar">🤖</div>
                        <div class="bubble-assistant">{cleaned}</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

    except Exception as e:
        final = f"⚠️ Error: {e}"

    # Save assistant response
    st.session_state.history.append(
        {"role": "assistant", "content": clean_think(final)}
    )

    st.rerun()
