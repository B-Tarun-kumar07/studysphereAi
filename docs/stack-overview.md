# StudySphere AI stack

## Main anime interface

- React and TypeScript: anime-styled user interface.
- FastAPI: uploads, questions and study features.
- Ollama `nomic-embed-text`: document and question embeddings.
- ChromaDB: persistent vector retrieval.
- Ollama `llama3.2:latest`: source-grounded answers and evidence checks.
- SQLite: document metadata, extracted passages and app analytics.

Start the main app with `scripts/start-all.ps1`.

## Optional Streamlit demo

`backend/streamlit_app.py` demonstrates the alternate Hugging Face + Sentence Transformers + FAISS stack. It has a separate index and is not used by the anime interface.

## Google Colab

`studysphere-hf-faiss-colab.ipynb` demonstrates embeddings, FAISS retrieval and Hugging Face generation with a GPU-backed Colab runtime.
