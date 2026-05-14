import pytest
from src.mocks import MockVertexAI
from src.embedding_engine import LocalEmbeddingEngine

def test_mock_model_expansion():
    """Verify that the mock model actually rewrites the query."""
    mock_model = MockVertexAI.get_generative_model()
    original_query = "peak load"
    response = mock_model.generate_content(original_query)
    
    assert "Scaling strategies" in response.text
    assert response.text != original_query

def test_embedding_dimensions():
    """Check if the local embedding engine returns the correct vector size."""
    ee = LocalEmbeddingEngine()
    vector = ee.get_embedding("Test text")
    
    # all-MiniLM-L6-v2 returns 384-dimensional vectors
    assert len(vector) == 384

def test_data_chunking():
    """Ensure the ingestor splits text into multiple chunks."""
    from src.ingestion import DataIngestor
    # Mock file read behavior or use a temporary file
    # This is a simplified check
    ingestor = DataIngestor("data/corpus.txt")
    chunks = ingestor.load_and_chunk()
    assert len(chunks) >= 5