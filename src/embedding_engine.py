from sentence_transformers import SentenceTransformer

class LocalEmbeddingEngine:
    def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
        # Ye ek lightweight aur fast standard model hai text embeddings ke liye
        self.model = SentenceTransformer(model_name)

    def get_embedding(self, text: str) -> list[float]:
        """Generates embedding for a single string (like a user query)."""
        return self.model.encode(text).tolist()

    def get_embeddings_bulk(self, texts: list[str]) -> list[list[float]]:
        """Generates embeddings for a list of paragraph chunks."""
        return self.model.encode(texts).tolist()