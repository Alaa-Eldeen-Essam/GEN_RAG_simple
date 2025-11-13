import os
import streamlit as st
import tempfile
import pdfplumber
import docx
import requests
from dotenv import load_dotenv

from langchain_text_splitters import CharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain.embeddings.base import Embeddings
from langchain_groq import ChatGroq
from langchain.chains import RetrievalQA
from langchain_core.prompts import PromptTemplate


# ==========================================================
# 1) STREAMLIT CONFIG + STYLES
# ==========================================================

st.set_page_config(
    page_title="AI RAG Knowledge Chat",
    page_icon="📚",
    layout="wide",
)

load_dotenv()

st.markdown(
    """
    <style>
    .stApp {
        background: radial-gradient(circle at 10% 20%, #1e293b 0, #0f172a 45%, #020617 100%);
        color: #e5e7eb;
    }
    header, footer {visibility: hidden;}

    .rag-title {
        text-align:center;
        font-size: 3.1rem;
        font-weight: 900;
        background: linear-gradient(90deg, #0ea5e9, #a855f7, #fb923c);
        -webkit-background-clip: text;
        color: transparent;
        margin-bottom: 0.2rem;
    }

    .bubble-user {
        background: linear-gradient(135deg, #22c55e, #16a34a);
        padding: 0.9rem 1rem;
        border-radius: 1rem;
        border-bottom-right-radius: 0.2rem;
    }

    .bubble-assistant {
        background: radial-gradient(circle at top left, #0f172a, #020617);
        padding: 0.9rem 1rem;
        border-radius: 1rem;
        border-bottom-left-radius: 0.2rem;
        border: 1px solid rgba(148,163,184,0.25);
    }

    .source-chip {
        background: rgba(148,163,184,0.2);
        padding: 0.25rem 0.55rem;
        border-radius: 999px;
        font-size: 0.75rem;
        margin-right: 0.3rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown("<div class='rag-title'>RAG Knowledge Chat</div>", unsafe_allow_html=True)
st.caption("Answering from your PDF/TXT/DOCX documents with memory, edits, and animations ✨")


# ==========================================================
# 2) API KEYS
# ==========================================================

def _secret(key: str):
    # Try Streamlit secrets first, then environment variables
    try:
        return st.secrets[key]
    except Exception:
        return os.getenv(key)

GROQ_API_KEY = _secret("GROQ_API_KEY")
HF_API_KEY = _secret("HF_API_KEY")

if not GROQ_API_KEY:
    st.error("❌ Missing GROQ_API_KEY (set in .env or Streamlit secrets)")
    st.stop()

if not HF_API_KEY:
    st.error("❌ Missing HF_API_KEY (set in .env or Streamlit secrets)")
    st.stop()


# ==========================================================
# 3) CUSTOM HF EMBEDDINGS USING NEW ROUTER ENDPOINT
# ==========================================================

class HFRouterEmbeddings(Embeddings):
    """
    Custom embedding class that calls the *new* Hugging Face router endpoint:

    POST https://router.huggingface.co/hf-inference/embeddings/{model}

    This completely avoids the deprecated api-inference feature-extraction pipeline.
    """

    def __init__(self, model: str, api_key: str):
        self.model = model
        self.api_key = api_key
        self.url = f"https://router.huggingface.co/hf-inference/embeddings/{model}"

    def _embed(self, texts):
        headers = {"Authorization": f"Bearer {self.api_key}"}
        payload = {"inputs": texts}

        resp = requests.post(self.url, headers=headers, json=payload, timeout=60)

        if resp.status_code != 200:
            raise RuntimeError(f"HF embeddings error {resp.status_code}: {resp.text}")

        data = resp.json()
        # Router usually returns {"embeddings": [[...], [...]]}
        if isinstance(data, dict) and "embeddings" in data:
            return data["embeddings"]
        # Fallback: sometimes might return a raw list of vectors
        if isinstance(data, list):
            return data

        raise RuntimeError(f"Unexpected HF embeddings response format: {data}")

    def embed_query(self, text: str):
        return self._embed([text])[0]

    def embed_documents(self, texts):
        return self._embed(texts)


# ==========================================================
# 4) MEMORY
# ==========================================================

if "memory" not in st.session_state:
    st.session_state.memory = {
        "name": None,
        "language": "arabic_or_english",
        "topics": {}
    }


# ==========================================================
# 5) SYSTEM PROMPT
# ==========================================================

BASE_SYSTEM_PROMPT = """
You are an AI RAG assistant that ONLY answers using the given document context.

MEMORY:
- User name: {name}
- Language: {lang}
- Frequent topics: {topics}

You fully understand Arabic, Egyptian dialect, and English.

If answer is not found in the context → say:
"المعلومة مش موجودة في الملفات اللي رفعتها"
"""

PROMPT_TEMPLATE = """
{system_prompt}

---------------------
📚 CONTEXT:
{context}
---------------------
❓ QUESTION:
{question}

🧠 FINAL ANSWER:
"""


# ==========================================================
# 6) FILE PROCESSORS
# ==========================================================

def read_pdf(path: str) -> str:
    text = ""
    with pdfplumber.open(path) as pdf:
        for page in pdf.pages:
            t = page.extract_text()
            if t:
                text += t + "\n"
    return text

def read_docx(path: str) -> str:
    doc = docx.Document(path)
    return "\n".join([p.text for p in doc.paragraphs])

def process_files(files) -> str:
    combined = ""
    for f in files:
        temp_path = os.path.join(tempfile.gettempdir(), f.name)
        with open(temp_path, "wb") as out:
            out.write(f.read())

        if f.name.lower().endswith(".pdf"):
            combined += read_pdf(temp_path)
        elif f.name.lower().endswith(".docx"):
            combined += read_docx(temp_path)
        elif f.name.lower().endswith(".txt"):
            with open(temp_path, encoding="utf-8", errors="ignore") as txt:
                combined += txt.read()

    return combined


# ==========================================================
# 7) VECTORSTORE (FAISS + HF ROUTER EMBEDDINGS)
# ==========================================================

@st.cache_resource(show_spinner="🔍 Building embeddings and FAISS index...")
def build_vectorstore(text: str):
    if not text or not text.strip():
        raise ValueError("Uploaded files did not contain any readable text.")

    splitter = CharacterTextSplitter(chunk_size=300, chunk_overlap=50)
    docs = splitter.create_documents([text])

    # HF model: you can change to any embedding-capable model you like
    embedder = HFRouterEmbeddings(
        model="sentence-transformers/all-MiniLM-L6-v2",
        api_key=HF_API_KEY,
    )

    # quick sanity check
    test_vec = embedder.embed_query("hello world")
    if not test_vec or len(test_vec) == 0:
        raise RuntimeError("Empty embedding from HF router. Check HF_API_KEY or model.")

    return FAISS.from_documents(docs, embedder)


# ==========================================================
# 8) SIDEBAR
# ==========================================================

with st.sidebar:
    st.subheader("📁 Upload Files")
    uploaded_files = st.file_uploader(
        "Upload PDF, DOCX, TXT",
        type=["pdf", "txt", "docx"],
        accept_multiple_files=True,
    )

    st.write("---")

    if st.button("Reset Memory"):
        st.session_state.memory = {
            "name": None,
            "language": "arabic_or_english",
            "topics": {},
        }
        st.success("Memory reset.")

    if st.button("Reset Chat"):
        st.session_state.chat = []
        st.rerun()


# ==========================================================
# 9) LOAD & VECTORIZE
# ==========================================================

if not uploaded_files:
    st.info("📥 Upload files to start your RAG chatbot.")
    st.stop()

full_text = process_files(uploaded_files)

try:
    vectorstore = build_vectorstore(full_text)
except Exception as e:
    st.error(f"❌ Error while building vector store: {e}")
    st.stop()

retriever = vectorstore.as_retriever(search_kwargs={"k": 4})

llm = ChatGroq(
    model="openai/gpt-oss-20b",
    groq_api_key=GROQ_API_KEY,
    temperature=0,
)


# ==========================================================
# 10) CHAT SESSION + MEMORY
# ==========================================================

if "chat" not in st.session_state:
    st.session_state.chat = []


def learn_memory(q: str):
    ql = q.lower()

    # Name extraction (simple heuristic)
    if "my name is" in ql:
        st.session_state.memory["name"] = ql.split("my name is", 1)[1].strip().strip(".")
    if "انا اسمي" in ql:
        st.session_state.memory["name"] = ql.split("انا اسمي", 1)[1].strip().strip(".")

    # Language preference
    if "arabic" in ql or "عربي" in ql:
        st.session_state.memory["language"] = "arabic"
    if "english" in ql or "انجليزي" in ql:
        st.session_state.memory["language"] = "english"

    # Track topics
    for w in ql.split():
        st.session_state.memory["topics"][w] = st.session_state.memory["topics"].get(w, 0) + 1


# Render chat history
for msg in st.session_state.chat:
    with st.chat_message(msg["role"], avatar="🧑" if msg["role"] == "user" else "🤖"):
        bubble = "bubble-user" if msg["role"] == "user" else "bubble-assistant"
        st.markdown(f"<div class='{bubble}'>{msg['content']}</div>", unsafe_allow_html=True)

    if msg.get("sources"):
        with st.expander("📚 Sources"):
            for i, doc in enumerate(msg["sources"], 1):
                snippet = doc.page_content[:200].replace("\n", " ")
                st.markdown(
                    f"<span class='source-chip'>Chunk {i}</span> {snippet}",
                    unsafe_allow_html=True,
                )


# ==========================================================
# 11) INPUT → RAG ANSWER
# ==========================================================

query = st.chat_input("Ask anything about your documents...")

if query:
    learn_memory(query)

    st.session_state.chat.append({"role": "user", "content": query})

    system_prompt = BASE_SYSTEM_PROMPT.format(
        name=st.session_state.memory["name"],
        lang=st.session_state.memory["language"],
        topics=st.session_state.memory["topics"],
    )

    prompt = PromptTemplate(
        template=PROMPT_TEMPLATE,
        input_variables=["context", "question"],
        partial_variables={"system_prompt": system_prompt},
    )

    qa = RetrievalQA.from_chain_type(
        llm=llm,
        chain_type="stuff",
        retriever=retriever,
        return_source_documents=True,
        chain_type_kwargs={"prompt": prompt},
    )

    result = qa.invoke({"query": query})
    answer = result["result"]
    sources = result.get("source_documents", [])

    st.session_state.chat.append(
        {
            "role": "assistant",
            "content": answer,
            "sources": sources,
        }
    )

    st.rerun()
