# 📚 StudySphere AI

### Your Personal AI-Powered Research & Study Workspace

**Study smarter. Understand deeper. Learn without limits.**

StudySphere AI is a local-first AI-powered study workspace designed to transform the way students interact with their learning materials. It combines Retrieval-Augmented Generation (RAG), semantic search, and locally running Large Language Models (LLMs) to create an intelligent research and learning environment.

Upload your study materials, ask questions in natural language, explore research papers, and turn your documents into meaningful learning experiences — all through an anime-inspired interface.

---

## 🖥️ Application Preview

### 1. Overview Dashboard

Your central workspace for accessing study tools, monitoring document activity, and exploring your research library.

![StudySphere Dashboard](docs/screenshots/overview.webp)

### 2. Document Management

Upload and manage your learning materials. StudySphere processes documents and prepares them for semantic retrieval.

![StudySphere Documents](docs/screenshots/documents.webp)

### 3. AI ChatSensei

Meet Sensei, your AI research companion. Ask questions in English, Hindi, or Japanese and receive context-grounded responses from your uploaded documents.

![StudySphere AI ChatSensei](docs/screenshots/ai-chatsensei.webp)

---

## ✨ Key Features

### 📄 Document Intelligence
- Upload and manage study documents.
- Process documents into smaller text passages.
- Generate vector embeddings for semantic retrieval.
- Maintain a searchable local knowledge base.

### 🤖 AI ChatSensei
- Ask questions about your uploaded documents.
- Retrieve relevant passages using semantic search.
- Generate context-aware answers using local LLMs.
- Display source-grounded responses.
- Perform an additional evidence-checking pass.

### 📑 Research Workspace
The interface brings multiple study and research tools together:

- Presentations
- Exam Preparation
- Compare Papers
- Study Mode
- Evaluation
- Analytics

### 📊 Retrieval Evaluation
Evaluate the retrieval pipeline using:

| Metric | Description |
|---|---|
| Precision@K | Measures the proportion of retrieved results that are relevant. |
| Recall@K | Measures how many relevant results are successfully retrieved. |
| MRR | Measures the ranking quality of the first relevant result. |
| Latency | Measures retrieval response time. |

### 🔒 Local-First AI
- Uses Ollama for local LLM inference.
- Stores vector embeddings using ChromaDB.
- Keeps document uploads and vector data on the local system.
- Avoids requiring a hosted LLM API for the main Ollama-based workflow.

---

## 🧠 System Architecture

StudySphere AI contains two implementations.

### 1. Main Application — React + FastAPI + ChromaDB + Ollama

The primary application uses a React frontend, FastAPI backend, ChromaDB vector store, and Ollama for local language model inference.

```mermaid
flowchart TD
    A[User] --> B[React + TypeScript Frontend]
    B --> C[FastAPI Backend]
    C --> D[Document Processing]
    D --> E[Text Chunking]
    E --> F[nomic-embed-text]
    F --> G[(ChromaDB)]
    H[User Question] --> C
    C --> G
    G --> I[Relevant Passages]
    I --> J[Llama 3.2 via Ollama]
    J --> K[Evidence Checking]
    K --> L[Grounded Response]
    L --> B
```

**Workflow:**

1. User uploads study documents.
2. FastAPI processes the documents.
3. Document content is converted into text passages.
4. `nomic-embed-text` generates vector embeddings.
5. ChromaDB stores the embeddings.
6. User submits a natural-language question.
7. Relevant passages are retrieved from ChromaDB.
8. Llama 3.2 generates an answer using the retrieved context.
9. An additional evidence-checking pass evaluates the generated response.

### 2. Experimental Implementation — Hugging Face + FAISS

An alternative implementation is available using:

- Streamlit
- Hugging Face FLAN-T5
- Sentence Transformers
- FAISS

This implementation uses a separate vector index from the main ChromaDB application.

---

## 🛠️ Technology Stack

| Layer | Technology |
|---|---|
| Frontend | React |
| Programming Language | TypeScript |
| Frontend Build Tool | Vite |
| Backend | Python |
| API Framework | FastAPI |
| Local LLM Runtime | Ollama |
| Main Language Model | Llama 3.2 |
| Embedding Model | nomic-embed-text |
| Main Vector Database | ChromaDB |
| Experimental Vector Search | FAISS |
| Experimental Embeddings | Sentence Transformers |
| Experimental LLM | Hugging Face FLAN-T5 |
| Experimental UI | Streamlit |

---

## 🚀 Getting Started

### Prerequisites

Install the following before running StudySphere AI:

- Python
- Node.js and npm
- Ollama
- Git

### 1. Clone the repository

```bash
git clone https://github.com/B-Tarun-kumar07/studysphereAi.git

cd studysphereAi
```

### 2. Install and configure Ollama

Download Ollama:

https://ollama.com/

Pull the required models:

```bash
ollama pull nomic-embed-text
ollama pull llama3.2
```

Ensure Ollama is running before launching the application.

### 3. Set up the backend environment

From the project root:

```powershell
cd backend

python -m venv .venv-hf

.\.venv-hf\Scripts\python.exe -m pip install -r requirements-streamlit.txt

cd ..
```

### 4. Set up the frontend

```bash
cd frontend

npm install

cd ..
```

### 5. Start StudySphere AI

Run the startup script from the project root:

```powershell
.\scripts\start-all.ps1
```

This starts the FastAPI backend and React frontend.

### 6. Access the application

| Service | URL |
|---|---|
| Frontend | http://localhost:5173 |
| Backend Health | http://localhost:8001/api/health |
| API Documentation | http://localhost:8001/docs |

---

## 🧪 Experimental Streamlit Application

StudySphere AI also includes an experimental implementation based on Hugging Face and FAISS.

To launch it:

```powershell
.\scripts\start-streamlit.ps1
```

A Google Colab notebook is available at:

`docs/studysphere-hf-faiss-colab.ipynb`

---

## 📊 Evaluation & Limitations

The retrieval evaluation framework reports:

- Precision@K
- Recall@K
- Mean Reciprocal Rank (MRR)
- Retrieval latency

**Current limitations:**

- OCR for scanned PDFs is not included.
- Multi-user authentication is not included.
- Generated answers still require human verification.
- The experimental FAISS implementation maintains a separate index from the primary ChromaDB application.
- The evidence-checking stage is an additional model-based check, not a guarantee of factual correctness.

---

## 📁 Project Structure

```text
studysphereAi/
│
├── backend/
│   ├── FastAPI application
│   ├── RAG implementation
│   ├── Document processing
│   └── Experimental Streamlit implementation
│
├── frontend/
│   ├── assets/
│   ├── src.tsx
│   ├── style.css
│   ├── index.html
│   ├── package.json
│   └── vite.config.ts
│
├── docs/
│   ├── screenshots/
│   │   ├── overview.webp
│   │   ├── documents.webp
│   │   └── ai-chatsensei.webp
│   ├── demo-script.md
│   ├── stack-overview.md
│   ├── technical-design.md
│   └── studysphere-hf-faiss-colab.ipynb
│
├── outputs/
│
├── scripts/
│   ├── start-all.ps1
│   └── start-streamlit.ps1
│
├── work/
│
├── .gitignore
└── README.md
```

---

## 🔐 Privacy & Data Management

StudySphere AI follows a local-first approach.

- Language model inference runs locally through Ollama.
- Document embeddings are stored in a local ChromaDB instance.
- Uploaded files and generated vector data remain in local storage.
- Environment files and sensitive configuration are excluded from version control.

Do not commit API keys, credentials, private documents, or personal study materials to the public repository.

---

## 🔮 Future Improvements

Some areas for further development:

- Advanced multilingual learning support.
- Interactive AI-generated quizzes and flashcards.
- Personalized study recommendations.
- Improved PDF processing and OCR.
- Enhanced research paper comparison.
- Study progress tracking and analytics.
- Voice-based AI learning assistance.
- Exportable study notes and revision materials.

---

## 👨‍💻 Author

**B. Tarun Kumar**

Software Engineer | AI/ML & Generative AI Enthusiast

- GitHub: [@B-Tarun-kumar07](https://github.com/B-Tarun-kumar07)
- Repository: [StudySphere AI](https://github.com/B-Tarun-kumar07/studysphereAi)

---

## ⭐ Support

If you find StudySphere AI interesting, consider giving this repository a star!

Contributions, suggestions, and feedback are always welcome.

**Built with ❤️, curiosity, and a passion for AI-powered learning.**