"""
Configuration settings for the Semantic RAG system
"""

class Config:
    # Chunking settings
    CHUNK_SIZE = 1000
    CHUNK_OVERLAP = 200
    
    # Embedding model
    EMBEDDING_MODEL = "all-MiniLM-L6-v2"
    
    # Retrieval settings
    TOP_K_INITIAL = 20  # Number of initial results before reranking
    TOP_K_FINAL = 5     # Number of final results after reranking
    
    # Reranking settings
    RERANKER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    
    # File paths
    VECTOR_STORE_PATH = "vector_store"
    UPLOAD_FOLDER = "uploads"
    
    # Supported file types
    SUPPORTED_EXTENSIONS = {'.txt', '.pdf', '.docx', '.md'}

# Create instance
config = Config()