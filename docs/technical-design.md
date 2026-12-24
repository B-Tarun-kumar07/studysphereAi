# StudySphere AI technical design

## Abstract
A local document-grounded research assistant for studying and comparing papers.

## Problem and objectives
Students need to compare methodologies, findings and limitations while retaining source provenance. The app extracts documents, ranks passages, exposes evidence, generates study material and measures retrieval against labels.

## Data flow
React UI -> FastAPI -> PDF/DOCX/TXT/CSV extraction -> page-aware chunking -> SQLite. Query -> TF-IDF -> cosine ranking -> extractive answer and visible citations.

## Data model
Documents contain ID, name, kind and creation time. Chunks contain ID, document ID, page and text. Questions contain ID, text, retrieval latency and time.

## Evaluation
Precision@K is relevant retrieved documents divided by K. Recall@K is relevant retrieved divided by all labeled relevant. MRR is reciprocal rank of the first relevant result. Latency is timed around retrieval. Answer quality requires human review.

## Limitations and future work
TF-IDF is lexical and can miss paraphrases. The answer mode is extractive. Add sentence-transformer embeddings, Ollama, OCR, authentication and human-labeled answer quality evaluation as future extensions. Lewis et al. (2020), Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks.
