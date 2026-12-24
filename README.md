# StudySphere AI

A local-first research and exam-preparation workspace. Upload notes and papers, search them with RAG, inspect cited passages, and study with AI Sensei.

## Features

- PDF, DOCX, TXT and CSV upload with page-aware text extraction.
- Ollama embeddings (nomic-embed-text) stored in persistent ChromaDB.
- Ollama answer generation (llama3.2 recommended) with retrieved source passages, page citations, and an evidence-check/retry step.
- English, Hindi and Japanese query support against English documents. Non-English questions are translated for retrieval; responses are requested in the question language.
- Multi-document source comparison, study materials, exam preparation and answer feedback.
- AI Sensei with document-grounded explanations, hints, viva prompts, and spoken answer transcription/evaluation where browser speech support is available.
- PowerPoint generation from uploaded source documents, with AI summaries, RAG workflow diagram, citations and speaker notes.
- Retrieval evaluation: Precision@K, Recall@K, MRR and measured latency. Answer quality requires human review.
- Light, dark and Neo Tokyo themes.

## Requirements

- Python 3.12 or compatible version supported by the listed packages.
- Node.js 20 or newer.
- Ollama running locally.

Pull the generation and embedding models:

```powershell
ollama pull llama3.2
ollama pull nomic-embed-text
```

## Run on Windows

Open two PowerShell terminals in the project root.

Terminal 1 — API:

```powershell
cd backend
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python -m uvicorn app.main:app --reload
```

Terminal 2 — frontend:

```powershell
cd frontend
npm ci
npm run dev
```

Open http://localhost:5173. API health: http://localhost:8000/api/health. Interactive API docs: http://localhost:8000/docs.

If Python packages are already installed in the backend virtual environment, skip the venv creation and install commands. Keep Ollama, the API and Vite running while using the app.

## Configuration

Optional environment variables in the backend process:

- OLLAMA_URL — defaults to http://localhost:11434.
- OLLAMA_MODEL — answer model; defaults to llama3.2:latest and auto-selects an installed chat model if needed.
- OLLAMA_EMBED_MODEL — defaults to nomic-embed-text.

## Data and privacy

SQLite metadata is stored in backend/studysphere.db; vectors are stored in backend/chroma_data/; uploaded documents are handled locally. These generated data paths are ignored by Git. The application currently has no multi-user authentication or user isolation; run it as a personal local workspace.

## Architecture

```mermaid
flowchart LR
  U[React + Vite UI] --> A[FastAPI]
  A --> E[PDF / DOCX / TXT / CSV extraction]
  E --> C[Page-aware chunks]
  C --> O[Ollama nomic-embed-text]
  O --> V[Persistent ChromaDB]
  Q[User question] --> QE[Question embedding]
  QE --> V
  V --> R[Retrieved passages + pages]
  R --> G[Ollama llama3.2]
  G --> X[Evidence verification / correction]
  X --> UI[Answer + source citations]
```

## Notes

The evidence checker is an additional LLM pass, not a formal proof of correctness. Review citations and original documents for important work. OCR for scanned PDFs and multi-user authentication are not included. Evaluation metrics are only meaningful when relevant documents are labeled accurately. Browser speech input depends on browser support and microphone permission.
