# Stack overview

## Streamlit / Hugging Face / FAISS edition

- Python: application language.
- Streamlit: user interface.
- Sentence Transformers: text embeddings using all-MiniLM-L6-v2.
- FAISS: local dense vector similarity search.
- Hugging Face Transformers: answer model google/flan-t5-base.
- Google Colab: optional GPU development and experimentation; notebook at studysphere-hf-faiss-colab.ipynb.

## React / Ollama edition

- FastAPI backend and React + TypeScript frontend.
- Ollama answer and embedding models.
- ChromaDB vector persistence.

The editions are alternatives in one repo. Their model stores are separate.
