# StudySphere AI

StudySphere AI is a local-first RAG study workspace. This repository includes two runnable front ends:

1. The existing React + FastAPI edition, using Ollama embeddings and ChromaDB.
2. The requested Python learning edition, using Streamlit, Hugging Face Transformers, Sentence Transformers, and FAISS.

## Requested Python / Hugging Face / FAISS stack

The Streamlit edition is implemented in backend/streamlit_app.py and backend/hf_rag.py. Sentence Transformers converts document chunks and questions into normalized vectors. FAISS performs cosine-style retrieval using inner product over normalized vectors. Hugging Face Transformers runs google/flan-t5-base to draft answers from the retrieved passages. The index and source metadata persist locally in backend/hf_data/.

Run locally from the repository root:

~~~powershell
cd backend
python -m venv .venv-hf
.\.venv-hf\Scripts\Activate.ps1
pip install -r requirements-streamlit.txt
streamlit run streamlit_app.py
~~~

Open the local Streamlit URL, normally http://localhost:8501. First startup downloads the Sentence Transformers embedding model and Hugging Face generation model. For faster model loading, use Google Colab with a GPU runtime and the notebook docs/studysphere-hf-faiss-colab.ipynb. The notebook demonstrates embedding, FAISS retrieval and Hugging Face generation using original demo passages.

## Existing React + Ollama edition

The React edition remains available. It uses FastAPI, Ollama (llama3.2 and nomic-embed-text), ChromaDB, page-aware document extraction, citations, comparison, tutor and exam-preparation workflows, presentations and evaluation. Run it using the existing commands below.

### Models

~~~powershell
ollama pull llama3.2
ollama pull nomic-embed-text
~~~

### Run the API

~~~powershell
cd backend
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python -m uvicorn app.main:app --reload
~~~

### Run the React frontend in a second terminal

~~~powershell
cd frontend
npm ci
npm run dev
~~~

Open http://localhost:5173. API health is http://localhost:8000/api/health; API docs are at http://localhost:8000/docs.

## Evaluation and limitations

Retrieval evaluation reports Precision@K, Recall@K, MRR and measured latency from supplied relevance labels. Answer quality still requires human review. The LLM evidence checker is an additional model pass, not a formal proof. OCR for scanned PDFs and multi-user authentication are not included. The Streamlit Hugging Face edition and React Ollama edition persist separate indexes and use different models.

## Local data

SQLite, ChromaDB and FAISS data, uploads and environment files are excluded from Git. See .gitignore. Do not commit private documents or model secrets.
