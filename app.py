import streamlit as st
from src.ingestion import DataIngestor
from src.embedding_engine import LocalEmbeddingEngine
from src.vector_store import VectorStore
from src.mocks import MockVertexAI
from src.retrieval import RetrievalEngine

# --- Page Config ---
st.set_page_config(page_title="GenAI RAG Explorer", layout="wide")

st.title("🚀 Semantic RAG & Vector Search Benchmarking")
st.markdown("Compare **Strategy A (Raw)** vs **Strategy B (AI-Enhanced)** in real-time.")

# --- Sidebar: Setup ---
st.sidebar.header("Pipeline Status")
with st.sidebar:
    if st.button("Initialize System"):
        # Loading logic
        ingestor = DataIngestor("data/corpus.txt")
        ee = LocalEmbeddingEngine()
        mock_model = MockVertexAI.get_generative_model()
        chunks = ingestor.load_and_chunk()
        embeddings = ee.get_embeddings_bulk(chunks)
        
        st.session_state.vector_db = VectorStore(dimension=384)
        st.session_state.vector_db.add_data(chunks, embeddings)
        st.session_state.engine = RetrievalEngine(ee, st.session_state.vector_db, mock_model)
        st.success("System Ready!")

# --- Main UI ---
query = st.text_input("Enter your technical query:", placeholder="e.g., How does the system handle peak load?")

if st.button("Compare Strategies") and 'engine' in st.session_state:
    col1, col2 = st.columns(2)
    
    # Strategy A
    with col1:
        st.subheader("📍 Strategy A: Raw Vector Search")
        st.info("Traditional embedding-based similarity search [cite: 8]")
        results_a = st.session_state.engine.strategy_a(query)
        for i, chunk in enumerate(results_a):
            st.markdown(f"**Chunk {i+1}:**\n{chunk}")
            st.divider()

    # Strategy B
    with col2:
        st.subheader("✨ Strategy B: AI-Enhanced Retrieval")
        st.success("Using AI to rewrite/expand the query [cite: 9]")
        results_b = st.session_state.engine.strategy_b(query)
        for i, chunk in enumerate(results_b):
            st.markdown(f"**Chunk {i+1}:**\n{chunk}")
            st.divider()
    
    st.balloons()
else:
    if 'engine' not in st.session_state:
        st.warning("Please click 'Initialize System' in the sidebar first.")