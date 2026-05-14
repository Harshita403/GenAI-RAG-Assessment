class RetrievalEngine:
    def __init__(self, embedding_engine, vector_store, mock_model):
        self.ee = embedding_engine
        self.vs = vector_store
        self.mock_model = mock_model

    def strategy_a(self, query: str) -> list[str]:
        """Raw Vector Search: Direct embedding[cite: 8]."""
        q_emb = self.ee.get_embedding(query)
        return self.vs.search(q_emb, k=3)

    def strategy_b(self, query: str) -> list[str]:
        """AI-Enhanced Retrieval: Expand query first, then search[cite: 9, 19]."""
        # Step 1: Mocked Query Expansion
        expansion_prompt = f"Rewrite this technical query for better semantic search: {query}"
        expanded_query = self.mock_model.generate_content(expansion_prompt).text
        
        # Step 2: Use expanded query to get embeddings
        q_emb = self.ee.get_embedding(expanded_query)
        return self.vs.search(q_emb, k=3)