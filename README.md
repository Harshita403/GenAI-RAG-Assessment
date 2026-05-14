# Local Context-Aware Retrieval Engine: Benchmarking Report

This repository contains a modular Python implementation of a local Retrieval-Augmented Generation (RAG) pipeline designed to evaluate and benchmark different retrieval strategies. The core focus is to compare traditional raw vector search against an AI-enhanced query expansion technique.

## Project Structure
```text
GenAI-RAG-Assessment/
├── data/
│   └── corpus.txt            # Source technical paragraphs for ingestion
├── src/
│   ├── __init__.py
│   ├── ingestion.py          # Document chunking logic
│   ├── embedding_engine.py   # Local sentence-transformers setup
│   ├── vector_store.py       # FAISS integration for local vector storage
│   ├── mocks.py              # Mocking framework for Vertex AI SDK
│   └── retrieval.py          # Implementation of Strategy A and Strategy B
├── tests/
│   └── test_rag.py           # Pytest suite for components and mocking
├── main.py                   # System orchestrator and benchmarking execution
├── retrieval_benchmark.md    # Formatted Strategy A vs Strategy B comparison
└── README.md                 # System documentation