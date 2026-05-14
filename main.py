import json
from src.ingestion import DataIngestor
from src.embedding_engine import LocalEmbeddingEngine
from src.vector_store import VectorStore
from src.mocks import MockVertexAI
from src.retrieval import RetrievalEngine

def run_benchmark():
    # 1. Initialize Components
    ingestor = DataIngestor("data/corpus.txt")
    ee = LocalEmbeddingEngine()
    mock_model = MockVertexAI.get_generative_model()
    
    # 2. Ingest & Embed Data
    chunks = ingestor.load_and_chunk()
    embeddings = ee.get_embeddings_bulk(chunks)
    
    # 3. Setup Vector Store
    # all-MiniLM-L6-v2 model ka dimension 384 hota hai
    vector_db = VectorStore(dimension=384)
    vector_db.add_data(chunks, embeddings)
    
    # 4. Initialize Retrieval Engine
    engine = RetrievalEngine(ee, vector_db, mock_model)
    
    # 5. Benchmark Queries
    queries = [
        "How does the system handle peak load?",
        "Explain the storage architecture and replicas.",
        "What happens when CPU usage is high?"
    ]
    
    benchmark_results = []

    print("\n--- Running RAG Benchmark ---\n")
    for q in queries:
        res_a = engine.strategy_a(q)
        res_b = engine.strategy_b(q)
        
        comparison = {
            "query": q,
            "strategy_a_results": res_a,
            "strategy_b_results": res_b
        }
        benchmark_results.append(comparison)
        
        print(f"Query: {q}")
        print(f"Strategy A (Direct) found {len(res_a)} chunks.")
        print(f"Strategy B (AI-Enhanced) found {len(res_b)} chunks.\n")

    # Save results to a JSON file for the report
    with open("retrieval_benchmark.json", "w") as f:
        json.dump(benchmark_results, f, indent=4)
    print("Benchmark complete! Results saved to retrieval_benchmark.json")

if __name__ == "__main__":
    run_benchmark()