# StudySphere AI

StudySphere AI is a local-first RAG study workspace. The anime-styled React interface uses FastAPI, ChromaDB and Ollama. A separate optional Streamlit demo shows the Hugging Face + Sentence Transformers + FAISS version.

## Main anime interface: ChromaDB + Ollama

The React interface uploads documents to FastAPI. Ollama's `nomic-embed-text` creates vectors stored in ChromaDB; `llama3.2:latest` answers from the retrieved passages and performs the evidence check. Keep Ollama running and pull these models once if needed: `ollama pull nomic-embed-text` and `ollama pull llama3.2`.

Install the Python requirements and start the anime-styled React app:

~~~powershell
cd backend
python -m venv .venv-hf
.\.venv-hf\Scripts\python.exe -m pip install -r requirements-streamlit.txt
cd ..\frontend
npm install
cd ..
.\scripts\start-all.ps1
~~~

Open http://localhost:5173. The optional Streamlit demo uses Sentence Transformers, FAISS and Hugging Face FLAN-T5; launch it with `scripts/start-streamlit.ps1`. The Colab notebook is `docs/studysphere-hf-faiss-colab.ipynb`.

## Run the main app

Run `scripts/start-all.ps1` from the repository root. It starts FastAPI and the React UI. API health is http://localhost:8001/api/health; API docs are at http://localhost:8001/docs.

## Evaluation and limitations

Retrieval evaluation reports Precision@K, Recall@K, MRR and measured latency from supplied relevance labels. Answer quality still requires human review. The LLM evidence checker is an additional model pass, not a formal proof. OCR for scanned PDFs and multi-user authentication are not included. The optional Streamlit demo uses a separate FAISS index from the main ChromaDB app.

## Local data

SQLite, ChromaDB and FAISS data, uploads and environment files are excluded from Git. See .gitignore. Do not commit private documents or model secrets.
