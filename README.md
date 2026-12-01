# Hybrid RAG Pipeline (FAISS + BM25 + RRF + Cross-Encoder)

A production-style, domain-agnostic Retrieval-Augmented Generation (RAG) pipeline optimized for local, low-resource environments.

This project was built to solve the common failure modes of naive vector-search RAG by implementing a dual-retriever architecture, Reciprocal Rank Fusion, and Cross-Encoder re-ranking.

## 🧠 Architecture

1. **Data Ingestion:** Uses **PyMuPDF** to extract clean text from complex PDFs (bypassing standard PDF parsing errors).
2. **Hybrid Retrieval:**
   - **Dense (FAISS):** Captures semantic meaning using HuggingFace `all-MiniLM-L6-v2` embeddings.
   - **Sparse (BM25):** Captures exact keyword matches (e.g., "BLEU", "ReAct").
3. **Fusion (RRF):** Merges both ranked lists using Reciprocal Rank Fusion to balance semantic and keyword relevance.
4. **Re-ranking:** Uses a **Cross-Encoder (SBERT `ms-marco-MiniLM-L-2-v2`)** to strictly re-order the top chunks and prevent context dilution.
5. **Generation:** Local **Llama 3.2 3B** via Ollama, using a strict QA prompt to eliminate hallucinations.

## ⚡ Low-RAM Optimization

Running local LLMs on consumer hardware (7GB RAM) often results in Out-Of-Memory (OOM) crashes. This project solves that by:

- Forcing CPU execution (`num_gpu: 0`) to avoid integrated GPU crashes.
- Setting strict thread limits and context windows (`num_ctx: 1024`).
- Using lightweight HuggingFace embeddings instead of relying on Ollama for embeddings.

## 🚀 How to Run

1. **Clone the repo and set up environment:**
   ```bash
   python -m venv .venv
   # Windows: .venv\Scripts\activate
   # Mac/Linux: source .venv/bin/activate
   pip install -r requirements.txt
   ```
2. **Start Ollama and pull the model:**
   ```bash
   ollama serve
   ollama pull llama3.2:3b
   ```
3. **Add Data:**

Place any PDF(s) inside the data/ folder.

4. **Run the pipeline:**
   ```bash
   python main.py
   ```
