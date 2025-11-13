import os
import streamlit as st
import tempfile
import pdfplumber
import docx
from dotenv import load_dotenv
from datetime import datetime

from langchain_text_splitters import CharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_groq import ChatGroq
from langchain.chains import RetrievalQA
from langchain_core.prompts import PromptTemplate

# ⭐ Local CPU Embeddings (NO Torch, NO HF, 100% Streamlit Cloud Safe)
from langchain_community.embeddings import HuggingFaceBgeEmbeddings


# ==========================================================
# ENV + CONFIG
# ==========================================================
st.set_page_config(
    page_title="AI RAG Knowledge Chat",
    page_icon="📚",
    layout="wide",
)

load_dotenv()


# ==========================================================
# GROQ KEY
# ==========================================================
GROQ_API_KEY = (
    st.secrets.get("GROQ_API_KEY") or
    os.getenv("GROQ_API_KEY")
)

if not GROQ_API_KEY:
    st.error("❌ Missing GROQ_API_KEY.")
    st.stop()


# ==========================================================
# MEMORY STORAGE
# ==========================================================
if "memory" not in st.session_state:
    st.session_state.memory = {
        "name": None,
        "language": "arabic_or_english",
        "topics": {}
    }

if "chat" not in st.session_state:
    st.session_state.chat = []


# ==========================================================
# STYLES
# ==========================================================
st.markdown(
    """
    <style>
    .stApp { background: #0f172a; color: #e5e7eb; }
    .bubble-user {
        background: #22c55e;
        color:white;
        padding: 0.8rem 1rem;
        border-radius: 1rem;
        margin-bottom:6px;
    }
    .bubble-assistant {
        border: 1px solid rgba(255,255,255,0.1);
        background: #1e293b;
        padding: 0.8rem 1rem;
        border-radius: 1rem;
        margin-bottom:6px;
    }
    .source-chip {
        background: rgba(255,255,255,0.1);
        padding: 0.25rem 0.5rem;
        border-radius: 10px;
        margin-right: 4px;
        font-size: 0.75rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ==========================================================
# FILE READING
# ==========================================================
def read_pdf(path):
    text = ""
    with pdfplumber.open(path) as pdf:
        for p in pdf.pages:
            t = p.extract_text()
            if t: text += t + "\n"
    return text

def read_docx(path):
    doc = docx.Document(path)
    return "\n".join([p.text for p in doc.paragraphs])

def process_files(files):
    all_text = ""
    for f in files:
        temp = os.path.join(tempfile.gettempdir(), f.name)
        with open(temp, "wb") as out:
            out.write(f.read())

        if f.name.endswith(".pdf"):
            all_text += read_pdf(temp)

        elif f.name.endswith(".txt"):
            with open(temp, "r", encoding="utf-8", errors="ignore") as t:
                all_text += t.read()

        elif f.name.endswith(".docx"):
            all_text += read_docx(temp)

    return all_text


# ==========================================================
# VECTORSTORE (FIXED)
# ==========================================================
@st.cache_resource(show_spinner="🔍 Indexing your documents...")
def build_vectorstore(text):
    splitter = CharacterTextSplitter(chunk_size=300, chunk_overlap=50)
    docs = splitter.create_documents([text])
    docs = [d for d in docs if d.page_content.strip()]

    if not docs:
        raise ValueError("No valid text found in files.")

    # ⭐ LOCAL CPU EMBEDDING MODEL (Best Option)
    embedder = HuggingFaceBgeEmbeddings(
        model_name="BAAI/bge-small-en-v1.5",
        model_kwargs={"device": "cpu"}
    )

    return FAISS.from_documents(docs, embedder)


# ==========================================================
# MEMORY LEARNING
# ==========================================================
def learn_memory(text):
    q = text.lower()
    if "my name is" in q:
        st.session_state.memory["name"] = q.split("my name is", 1)[1].strip()

    if "انا اسمي" in q:
        st.session_state.memory["name"] = q.split("انا اسمي", 1)[1].strip()

    if "english" in q or "انجليزي" in q:
        st.session_state.memory["language"] = "english"

    if "arabic" in q or "عربي" in q:
        st.session_state.memory["language"] = "arabic"


# ==========================================================
# UI SIDEBAR
# ==========================================================
with st.sidebar:
    st.markdown("### Upload Files for RAG")
    files = st.file_uploader("PDF / TXT / DOCX", type=["pdf","txt","docx"], accept_multiple_files=True)

    if st.button("Clear Memory"):
        st.session_state.memory = {"name": None, "language": "arabic_or_english", "topics": {}}
        st.success("Memory cleared!")

    if st.button("Clear Chat"):
        st.session_state.chat = []
        st.rerun()


# ==========================================================
# BUILD INDEX
# ==========================================================
if not files:
    st.info("📥 Upload your documents to begin.")
    st.stop()

text = process_files(files)
vectorstore = build_vectorstore(text)
retriever = vectorstore.as_retriever(search_kwargs={"k": 4})

llm = ChatGroq(
    model="openai/gpt-oss-20b",
    groq_api_key=GROQ_API_KEY,
    temperature=0,
)


# ==========================================================
# RENDER CHAT HISTORY
# ==========================================================
for msg in st.session_state.chat:
    with st.chat_message(msg["role"], avatar="🧑" if msg["role"]=="user" else "🤖"):
        bubble = "bubble-user" if msg["role"]=="user" else "bubble-assistant"
        st.markdown(f"<div class='{bubble}'>{msg['content']}</div>", unsafe_allow_html=True)

    if msg["role"]=="assistant" and msg.get("sources"):
        with st.expander("Sources"):
            for i, doc in enumerate(msg["sources"], 1):
                st.markdown(f"<span class='source-chip'>Chunk {i}</span> {doc.page_content[:200]}", unsafe_allow_html=True)


# ==========================================================
# CHAT INPUT
# ==========================================================
query = st.chat_input("Ask a question...")

if query:
    learn_memory(query)
    st.session_state.chat.append({"role":"user","content":query})

    system_prompt = f"""
You are an AI assistant. Use ONLY the documents provided to answer.
User memory:
- name: {st.session_state.memory['name']}
- language: {st.session_state.memory['language']}

If answer is not found: say "المعلومة مش موجودة في الملفات اللي رفعتها".
"""

    qa_prompt = PromptTemplate(
        template="""
{system_prompt}

Context:
{context}

Question:
{question}

Answer:
""",
        input_variables=["context","question"],
        partial_variables={"system_prompt": system_prompt}
    )

    qa = RetrievalQA.from_chain_type(
        llm=llm,
        chain_type="stuff",
        retriever=retriever,
        return_source_documents=True,
        chain_type_kwargs={"prompt": qa_prompt},
    )

    result = qa.invoke({"query": query})
    answer = result["result"]
    sources = result.get("source_documents", [])

    st.session_state.chat.append({"role":"assistant","content":answer,"sources":sources})
    st.rerun()
