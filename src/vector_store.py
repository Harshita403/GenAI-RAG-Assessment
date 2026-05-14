import faiss
import numpy as np

class VectorStore:
    def __init__(self, dimension: int):
        # Hum L2 (Euclidean) distance use kar rahe hain index banane ke liye
        # Agar Cosine chahiye toh vectors ko normalize karna padega 
        self.index = faiss.IndexFlatL2(dimension)
        self.chunks = []

    def add_data(self, chunks: list[str], embeddings: list[list[float]]):
        """Chunks aur unke embeddings ko index mein add karta hai."""
        self.chunks.extend(chunks)
        vector_np = np.array(embeddings).astype('float32')
        self.index.add(vector_np)

    def search(self, query_embedding: list[float], k: int = 3) -> list[str]:
        """Query embedding ke basis par Top K results dhoondta hai[cite: 18, 19]."""
        query_np = np.array([query_embedding]).astype('float32')
        distances, indices = self.index.search(query_np, k)
        
        # Sirf vahi chunks return karenge jo database mein exist karte hain
        results = [self.chunks[idx] for idx in indices[0] if idx != -1]
        return results