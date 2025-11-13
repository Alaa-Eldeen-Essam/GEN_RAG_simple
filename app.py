import os
import streamlit as st
import tempfile
import pdfplumber
import docx
import uuid
from datetime import datetime
from dotenv import load_dotenv
from langchain_community.embeddings import HuggingFaceInferenceAPIEmbeddings

from langchain_text_splitters import CharacterTextSplitter
from langchain_community.vectorstores import FAISS
# from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_groq import ChatGroq
from langchain.chains import RetrievalQA
from langchain_core.prompts import PromptTemplate


# ==========================================================
# 1) STREAMLIT CONFIG + GLOBAL CSS
# ==========================================================

st.set_page_config(
    page_title="AI RAG Knowledge Chat",
    page_icon="📚",
    layout="wide",
)

# Load environment variables from .env if present (useful locally)
load_dotenv()

st.markdown(
    """
    <style>
    .stApp {
        background: radial-gradient(circle at 10% 20%, #1e293b 0, #0f172a 45%, #020617 100%);
        color: #e5e7eb;
    }
    header {visibility: hidden;}
    footer {visibility: hidden;}

    .rag-title {
        text-align:center;
        font-size: 3.1rem;
        font-weight: 900;
        letter-spacing: -1px;
        background: linear-gradient(90deg, #0ea5e9, #a855f7, #fb923c);
        -webkit-background-clip: text;
        color: transparent;
        margin-bottom: 0.2rem;
        animation: fadeDown 1s ease-out;
    }

    @keyframes fadeDown {
        from {opacity:0; transform: translateY(-20px);}
        to {opacity:1; transform: translateY(0);}
    }

    .bubble-user {
        background: linear-gradient(135deg, #22c55e, #16a34a);
        padding: 0.9rem 1rem;
        border-radius: 1rem;
        border-bottom-right-radius: 0.2rem;
        animation: slideRight 0.4s ease-out;
        color: #ecfdf5;
    }

    .bubble-assistant {
        background: radial-gradient(circle at top left, #0f172a, #020617);
        padding: 0.9rem 1rem;
        border-radius: 1rem;
        border-bottom-left-radius: 0.2rem;
        border: 1px solid rgba(148,163,184,0.25);
        animation: slideLeft 0.4s ease-out;
        color: #e5e7eb;
    }

    @keyframes slideRight {
        from {opacity:0; transform: translateX(40px);}
        to {opacity:1; transform: translateX(0);}
    }
    @keyframes slideLeft {
        from {opacity:0; transform: translateX(-40px);}
        to {opacity:1; transform: translateX(0);}
    }

    .source-chip {
        background: rgba(148,163,184,0.2);
        padding: 0.25rem 0.55rem;
        border-radius: 999px;
        font-size: 0.75rem;
        margin-right: 0.3rem;
        border: 1px solid rgba(148,163,184,0.3);
    }
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown("<div class='rag-title'>RAG Knowledge Chat</div>", unsafe_allow_html=True)
st.markdown(
    "<p style='text-align:center;color:#cbd5e1;'>Answering from your PDF/TXT/DOCX documents with memory, edits, and animations ✨</p>",
    unsafe_allow_html=True,
)


# ==========================================================
# 2) BACKEND SETTINGS
# ==========================================================

def _get_secret(key: str):
    try:
        return st.secrets[key]
    except Exception:
        return None

GROQ_API_KEY = os.getenv("GROQ_API_KEY") or _get_secret("GROQ_API_KEY") or ""
if not GROQ_API_KEY:
    st.error("❌ Missing GROQ_API_KEY (set in Streamlit secrets or environment).")
    st.stop()

# Make sure langchain_groq can see it too
os.environ["GROQ_API_KEY"] = GROQ_API_KEY

# ---- Memory Object ----
if "memory" not in st.session_state:
    st.session_state.memory = {
        "name": None,
        "language": "arabic_or_english",
        "topics": {}
    }


# ==========================================================
# 3) SYSTEM PROMPT (with Memory)
# ==========================================================

BASE_SYSTEM_PROMPT = """
You are an AI RAG assistant. You ONLY answer using the given document context unless clearly general knowledge.

MEMORY:
- User name: {name}
- Language preference: {lang}
- Frequently asked topics: {topics}

You fully understand Arabic, Egyptian dialect (العامية المصرية), and English.
If user speaks Arabic → answer in Arabic.
If user says “my name is …” you store it.
If user repeatedly asks about a topic → you store it.

If answer is NOT found in context → politely say: 
"المعلومة مش موجودة في الملفات اللي رفعتها".
"""

PROMPT_TEMPLATE = """
{system_prompt}

---------------------
📚 Context:
{context}
---------------------

❓ Question:
{question}

🧠 Final Answer:
"""


# ==========================================================
# 4) FILE READING HELPERS
# ==========================================================

def read_pdf(path):
    text = ""
    with pdfplumber.open(path) as pdf:
        for page in pdf.pages:
            page_text = page.extract_text()
            if page_text:
                text += page_text + "\n"
    return text


def read_docx_file(path):
    doc = docx.Document(path)
    return "\n".join([p.text for p in doc.paragraphs])


def process_files(uploaded_files):
    combined = ""

    for file in uploaded_files:
        temp_path = os.path.join(tempfile.gettempdir(), file.name)
        with open(temp_path, "wb") as f:
            f.write(file.read())

        if file.name.endswith(".pdf"):
            combined += read_pdf(temp_path)

        elif file.name.endswith(".txt"):
            with open(temp_path, "r", encoding="utf-8", errors="ignore") as f:
                combined += f.read()

        elif file.name.endswith(".docx"):
            combined += read_docx_file(temp_path)

    return combined


# ==========================================================
# 5) VECTORSTORE (RAG STORAGE)
# ==========================================================

@st.cache_resource(show_spinner="🔍 Building knowledge index...")
def build_vectorstore(text: str):
    if not text or not text.strip():
        raise ValueError("No extractable text found in uploaded files.")

    splitter = CharacterTextSplitter(chunk_size=300, chunk_overlap=50)
    docs = splitter.create_documents([text])
    docs = [d for d in docs if getattr(d, "page_content", "").strip()]

    if not docs:
        raise ValueError("No chunks were created from your files.")

    HF_API_KEY = st.secrets.get("HF_API_KEY", os.getenv("HF_API_KEY"))
    embedder = HuggingFaceInferenceAPIEmbeddings(
        api_key=HF_API_KEY,
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )

    return FAISS.from_documents(docs, embedder)


def clean_think(raw: str) -> str:
    """Remove <think>...</think> blocks (if model ever outputs them)."""
    while "<think>" in raw:
        s = raw.find("<think>")
        e = raw.find("</think>", s)
        if e == -1:
            return raw[:s]
        raw = raw[:s] + raw[e + len("</think>"):]
    return raw


# ==========================================================
# 6) SIDEBAR
# ==========================================================

with st.sidebar:
    st.markdown("### 📁 Upload knowledge files")
    uploaded = st.file_uploader(
        "PDF / TXT / DOCX",
        type=["pdf", "txt", "docx"],
        accept_multiple_files=True,
    )

    st.write("---")
    st.markdown("### 🧠 Memory Settings")

    if st.button("🧹 Reset memory"):
        st.session_state.memory = {"name": None, "language": "arabic_or_english", "topics": {}}
        st.success("Memory cleared.")

    if st.button("🧹 Reset chat"):
        st.session_state.chat = []
        st.rerun()


# ==========================================================
# 7) LOAD DOCUMENTS → BUILD VECTORSTORE
# ==========================================================

if not uploaded:
    st.info("📥 Upload files from the sidebar to activate RAG.")
    st.stop()

full_text = process_files(uploaded)
try:
    vectorstore = build_vectorstore(full_text)
except ValueError as e:
    st.error(str(e))
    st.stop()

retriever = vectorstore.as_retriever(search_kwargs={"k": 4})

# Groq LLM
llm = ChatGroq(
    model="openai/gpt-oss-20b",   # or e.g. "llama-3.1-8b-instant" if you prefer
    groq_api_key=GROQ_API_KEY,
    temperature=0,
)


# ==========================================================
# 8) CHAT SESSION (with Edit + Memory learning)
# ==========================================================

if "chat" not in st.session_state:
    st.session_state.chat = []


def learn_memory(question: str):
    """Extract simple memory items from user questions."""
    q = question.lower()

    # Detect name
    if "my name is" in q:
        name = q.split("my name is", 1)[-1].replace(".", "").strip()
        st.session_state.memory["name"] = name
    elif "انا اسمي" in q:
        name = q.split("انا اسمي", 1)[-1].replace(".", "").strip()
        st.session_state.memory["name"] = name

    # Detect language preference
    if any(a in q for a in ["عربي", "arabic"]):
        st.session_state.memory["language"] = "arabic"
    if any(a in q for a in ["english", "انجليزي"]):
        st.session_state.memory["language"] = "english"

    # Detect recurring topics (very simple frequency counter)
    for word in q.split():
        st.session_state.memory["topics"][word] = st.session_state.memory["topics"].get(word, 0) + 1


# ---- Render chat history ----
for item in st.session_state.chat:
    with st.chat_message(item["role"], avatar="🧑" if item["role"] == "user" else "🤖"):
        bubble_class = "bubble-user" if item["role"] == "user" else "bubble-assistant"
        st.markdown(
            f"<div class='{bubble_class}'>{item['content']}</div>",
            unsafe_allow_html=True,
        )

    if item["role"] == "assistant" and item.get("sources"):
        with st.expander("📚 Source chunks"):
            for i, doc in enumerate(item["sources"], 1):
                snippet = doc.page_content[:300].replace("\n", " ")
                st.markdown(
                    f"<span class='source-chip'>Chunk {i}</span> {snippet}",
                    unsafe_allow_html=True,
                )


# ==========================================================
# 9) EDIT LAST MESSAGE FEATURE
# ==========================================================

if st.session_state.chat and st.session_state.chat[-1]["role"] == "user":
    if st.button("✏️ Edit last message"):
        st.session_state.edit_text = st.session_state.chat[-1]["content"]
else:
    st.session_state.edit_text = None

if "edit_text" in st.session_state and st.session_state.edit_text:
    new_text = st.text_area("Edit your message:", value=st.session_state.edit_text)
    if st.button("Save edit"):
        st.session_state.chat[-1]["content"] = new_text
        st.session_state.edit_text = None
        st.experimental_rerun()


# ==========================================================
# 10) USER INPUT → RAG ANSWER
# ==========================================================

query = st.chat_input("Ask your question about the uploaded files...")

if query:
    learn_memory(query)
    st.session_state.chat.append({"role": "user", "content": query})

    system_prompt = BASE_SYSTEM_PROMPT.format(
        name=st.session_state.memory["name"],
        lang=st.session_state.memory["language"],
        topics=st.session_state.memory["topics"],
    )

    with st.chat_message("assistant", avatar="🤖"):
        with st.spinner("🔎 Thinking with your documents..."):
            qa_prompt = PromptTemplate(
                template=PROMPT_TEMPLATE,
                input_variables=["context", "question"],
                partial_variables={"system_prompt": system_prompt},
            )

            qa = RetrievalQA.from_chain_type(
                llm=llm,
                chain_type="stuff",
                retriever=retriever,
                return_source_documents=True,
                chain_type_kwargs={"prompt": qa_prompt},
            )

            response = qa.invoke({"query": query})

        answer = clean_think(response["result"])
        sources = response.get("source_documents", [])

        st.markdown(
            f"<div class='bubble-assistant'>{answer}</div>",
            unsafe_allow_html=True,
        )

        if sources:
            with st.expander("📚 Source chunks used"):
                for i, doc in enumerate(sources, 1):
                    snippet = doc.page_content[:300].replace("\n", " ")
                    st.markdown(
                        f"<span class='source-chip'>Chunk {i}</span> {snippet}",
                        unsafe_allow_html=True,
                    )

    st.session_state.chat.append(
        {"role": "assistant", "content": answer, "sources": sources}
    )
