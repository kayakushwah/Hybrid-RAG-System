import os
import sys

# --- MEMORY & DEADLOCK FIXES ---
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import pymupdf
from pathlib import Path
from llama_index.core import (
    Settings,
    VectorStoreIndex,
    StorageContext,
    load_index_from_storage,
    PromptTemplate,
    Document
)
from llama_index.llms.ollama import Ollama
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.core.retrievers import VectorIndexRetriever, QueryFusionRetriever
from llama_index.retrievers.bm25 import BM25Retriever
from llama_index.core.query_engine import RetrieverQueryEngine
from llama_index.vector_stores.faiss import FaissVectorStore
from llama_index.core.postprocessor import SentenceTransformerRerank

# --- CONFIG ---
OLLAMA_URL    = "http://localhost:11434"
LLM_MODEL     = "llama3.2:3b"
DATA_DIR      = "data"
PERSIST_DIR   = "./storage"
TOP_K_RETR    = 10    
TOP_K_FINAL   = 5     

def log(msg):
    print(f"[LOG] {msg}", flush=True)

def build_or_load_index():
    log("Step 1: Checking storage...")
    if os.path.exists(PERSIST_DIR):
        log("Found existing index. Loading...")
        try:
            vector_store = FaissVectorStore.from_persist_dir(PERSIST_DIR)
            storage_context = StorageContext.from_defaults(vector_store=vector_store, persist_dir=PERSIST_DIR)
            return load_index_from_storage(storage_context)
        except Exception as e:
            log(f"Failed to load: {e}. Rebuilding...")

    log("Step 2: Loading PDFs using PyMuPDF...")
    data_path = Path(DATA_DIR)
    if not data_path.exists() or not any(data_path.iterdir()):
        log("ERROR: No PDFs found in ./data folder.")
        sys.exit(1)

    documents = []
    for pdf_file in data_path.glob("*.pdf"):
        log(f"Reading: {pdf_file.name}")
        doc = pymupdf.open(pdf_file)
        for page_num, page in enumerate(doc):
            text = page.get_text()
            if text.strip():
                documents.append(Document(text=text, metadata={"file_name": pdf_file.name, "page": page_num + 1}))
    
    if not documents:
        log("ERROR: Could not extract any text from the PDFs.")
        sys.exit(1)
        
    log(f"Successfully loaded {len(documents)} pages. Starting embedding...")
    
    Settings.embed_model = HuggingFaceEmbedding(
        model_name="sentence-transformers/all-MiniLM-L6-v2",
        embed_batch_size=1
    )

    try:
        index = VectorStoreIndex.from_documents(documents)
        index.storage_context.persist(persist_dir=PERSIST_DIR)
        log("Index saved.")
        return index
    except Exception as e:
        log(f"ERROR embedding: {e}")
        sys.exit(1)

def build_query_engine(index):
    log("Building Hybrid Retriever...")
    vector_retriever = VectorIndexRetriever(index=index, similarity_top_k=TOP_K_RETR)
    bm25_retriever = BM25Retriever.from_defaults(index=index, similarity_top_k=TOP_K_RETR)

    hybrid_retriever = QueryFusionRetriever(
        retrievers=[vector_retriever, bm25_retriever],
        similarity_top_k=TOP_K_FINAL,
        num_queries=1,
        mode="reciprocal_rerank",
        use_async=False,
        verbose=False,
    )

    log("Building Re-ranker (Cross-Encoder)...")
    reranker = SentenceTransformerRerank(
        model="cross-encoder/ms-marco-MiniLM-L-2-v2", top_n=3
    )

    qa_prompt_tmpl_str = (
        "You are a strict RAG assistant.\n"
        "Context information is below.\n"
        "---------------------\n"
        "{context_str}\n"
        "---------------------\n"
        "Given the context information and not prior knowledge, answer the query.\n"
        "If the answer is not in the context, say 'I don't know based on the document.'\n"
        "Query: {query_str}\n"
        "Answer: "
    )
    
    query_engine = RetrieverQueryEngine.from_args(
        retriever=hybrid_retriever,
        node_postprocessors=[reranker],
        text_qa_template=PromptTemplate(qa_prompt_tmpl_str)
    )
    return query_engine

def main():
    print("==================================================")
    print("=== ULTIMATE RAG (Hybrid + RRF + Rerank) ===")
    print("==================================================")
    
    Settings.llm = Ollama(
        model=LLM_MODEL, 
        base_url=OLLAMA_URL, 
        request_timeout=300.0,
        context_window=1024,
        additional_kwargs={
            "num_ctx": 1024,
            "num_gpu": 0,
            "num_thread": 4,
            "low_vram": True
        } 
    )
    
    index = build_or_load_index()
    query_engine = build_query_engine(index)

    print("\n✅ SYSTEM READY! Type a question. Type 'exit' to quit.")
    
    while True:
        try:
            q = input("\n> ").strip()
        except KeyboardInterrupt:
            break
            
        if q.lower() in ("exit", "quit"):
            break
        if not q:
            continue

        print("\n[Thinking... (please wait)]")
        try:
            response = query_engine.query(q)
            print("\n--- FINAL ANSWER ---")
            print(response)
            
            print("\n--- TOP SOURCES (After Reranking) ---")
            for i, node in enumerate(response.source_nodes, 1):
                snippet = node.get_content()[:200].replace("\n", " ")
                print(f"[{i}] {snippet}...")
        except Exception as e:
            print(f"\n[ERROR]: {e}")

if __name__ == "__main__":
    main()