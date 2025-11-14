# RAG Knowledge Chat (Streamlit)

A minimal Retrieval-Augmented Generation (RAG) app built with Streamlit. Upload your PDF/TXT/DOCX files, then chat with an LLM that answers using only the indexed document chunks. The app supports Arabic and English, simple session memory (name/language), and editing the last message.

## Features
- Upload PDF, TXT, and DOCX files
- Chunking via LangChain text splitters + FAISS vector store
- Sentence-Transformer embeddings (all-MiniLM-L6-v2)
- Groq LLM backend (configurable model)
- Basic memory: remembers name and language preference
- Edit last user message, view source chunks

## Quick Start
1) Prerequisites
- Python 3.10 recommended
- A Groq API key

2) Clone and install
```
python -m venv .venv && source .venv/bin/activate   # or use conda
pip install -r requirements.txt
```

Conda alternative:
```
conda create -n gen-iti-rag python=3.10 -y
conda activate gen-iti-rag
pip install -r requirements.txt
```

3) Configure environment
- Create a `.env` file (or use Streamlit secrets) and set:
```
GROQ_API_KEY=your_groq_api_key
```
You can copy from `.env.example`:
```
cp .env.example .env
# then edit .env and add your key
```

4) Run
```
streamlit run app.py
```
Open the local URL shown in the terminal.

## Usage
- Use the sidebar to upload PDF/TXT/DOCX files.
- Ask questions in the chat input; the assistant answers using your documents.
- Click “Reset memory” to clear stored name/language/topics.
- Click “Reset chat” to clear the chat history.
- Expand “Source chunks” under answers to see which text pieces were used.

## Model Configuration
The app defaults to `openai/gpt-oss-20b`. If your Groq key does not have access, change the model in `app.py`:
- File: `app.py:246` (search for `ChatGroq` init)
- Examples: `llama3-8b-8192`, `llama3-70b-8192`, `mixtral-8x7b-32768`

## Troubleshooting
- No secrets found: Ensure `.env` has `GROQ_API_KEY` or set Streamlit secrets in `.streamlit/secrets.toml`.
- Model not found: Switch to a model your Groq key supports (see Model Configuration).
- Torch missing for embeddings: Install CPU torch
  - `pip install torch --index-url https://download.pytorch.org/whl/cpu`
- “No extractable text” / empty chunks: Your PDFs might be scanned images. Use OCR or provide text-based files.
- FAISS/NumPy issues: The requirements pin `numpy<2.0` and a compatible `faiss-cpu`. If you still see errors, reinstall FAISS or ensure your Python version is 3.10.

Environment conflicts (LangChain 1.x):
- If you previously installed `langchain-classic` or `langgraph-prebuilt`, they target LangChain >=1.0 and can cause solver warnings. If not needed, remove them:
```
pip uninstall -y langchain-classic langgraph-prebuilt
```

Secrets via Streamlit instead of .env:
- Create `.streamlit/secrets.toml` and add:
```
[general]
GROQ_API_KEY = "your_groq_api_key"
```
The app already prefers `GROQ_API_KEY` from environment; secrets are optional.

Add OCR (optional):
- For scanned PDFs, install OCR tools and wire them in `process_files`:
```
pip install pytesseract pdf2image
# and install Tesseract binary for your OS
```
I can add this pipeline on request.

## Project Structure
- `app.py` — Streamlit app
- `requirements.txt` — Pinned dependencies
- `.env.example` — Example environment variables
- `data/` — Optional data folder for your docs

## Notes
- The embeddings class is imported from `langchain_community.embeddings`. You may see a deprecation warning on newer LangChain versions; the current pins are compatible. To move to `langchain-huggingface`, the whole LangChain stack needs upgrading to >= 0.3.

Caching: The vector index is cached with `st.cache_resource`. If you upload new files and want a rebuild, use the “Reset chat” control or rerun the app.
