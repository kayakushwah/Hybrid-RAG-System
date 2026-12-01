# Hybrid-RAG Project (FAISS + BM25 + RRF)

A production-style Retrieval-Augmented Generation (RAG) pipeline built for low-resource environments.

## Features

- **Hybrid Retrieval:** Combines Dense (FAISS) and Sparse (BM25) retrieval to catch both semantic meaning and exact keywords.
- **Reciprocal Rank Fusion (RRF):** Fuses ranked lists from both retrievers to improve context precision.
- **Local & Private:** Runs entirely locally using Llama 3.2 via Ollama and HuggingFace embeddings.
- **Low-RAM Optimized:** Implemented custom context windows and CPU-thread limits to bypass GPU memory crashes on consumer hardware.
- **Strict Grounding:** Uses a custom QA prompt template to prevent hallucinations and enforce citations.

## Architecture

1. **Data Ingestion:** PDFs -> HuggingFace Embeddings (all-MiniLM-L6-v2) -> FAISS Vector Store.
2. **Retrieval:** Query goes to FAISS (top-10) and BM25 (top-10).
3. **Fusion:** RRF combines both lists -> top-5 final chunks.
4. **Generation:** Llama 3.2 3B generates the answer using only the retrieved context.

## How to Run

1. `pip install -r requirements.txt`
2. Ensure Ollama is running (`ollama serve`) and `llama3.2:3b` is pulled.
3. Add PDFs to the `data/` folder.
4. Run `python main.py`.
