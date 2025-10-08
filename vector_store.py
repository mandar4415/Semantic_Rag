"""
Vector store management for storing and retrieving document embeddings
"""
import os
import pickle
from typing import List, Dict, Any
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_core.documents import Document
from config import config


class VectorStoreManager:
    def __init__(self):
        self.embeddings = HuggingFaceEmbeddings(
            model_name=config.EMBEDDING_MODEL,
            model_kwargs={'device': 'cpu'}
        )
        self.vector_store = None
        self.vector_store_path = config.VECTOR_STORE_PATH
    
    def create_vector_store(self, documents: List[Document]) -> None:
        """Create a new vector store from documents"""
        print("Creating vector store...")
        self.vector_store = FAISS.from_documents(documents, self.embeddings)
        print(f"Vector store created with {len(documents)} documents")
    
    def save_vector_store(self) -> None:
        """Save the vector store to disk"""
        if self.vector_store is not None:
            self.vector_store.save_local(self.vector_store_path)
            print(f"Vector store saved to {self.vector_store_path}")
        else:
            print("No vector store to save")
    
    def load_vector_store(self) -> bool:
        """Load the vector store from disk"""
        try:
            if os.path.exists(self.vector_store_path):
                self.vector_store = FAISS.load_local(
                    self.vector_store_path, 
                    self.embeddings, 
                    allow_dangerous_deserialization=True
                )
                print("Vector store loaded successfully")
                return True
            else:
                print("No existing vector store found")
                return False
        except Exception as e:
            print(f"Error loading vector store: {str(e)}")
            return False
    
    def similarity_search(self, query: str, k: int = config.TOP_K_INITIAL) -> List[Document]:
        """Perform similarity search on the vector store"""
        if self.vector_store is None:
            print("Vector store not initialized")
            return []
        
        print(f"Performing similarity search for: '{query}'")
        results = self.vector_store.similarity_search(query, k=k)
        print(f"Found {len(results)} initial results")
        return results
    
    def get_detailed_metadata(self, documents: List[Document]) -> List[Dict[str, Any]]:
        """Get detailed metadata for search results"""
        detailed_results = []
        
        for i, doc in enumerate(documents):
            metadata = {
                'result_index': i + 1,
                'file_name': doc.metadata.get('file_name', 'Unknown'),
                'chunk_index': doc.metadata.get('chunk_index', -1),
                'total_chunks_in_file': doc.metadata.get('total_chunks', -1),
                'source_path': doc.metadata.get('source_path', 'Unknown'),
                'page_number': doc.metadata.get('page', 1),
                'similarity_score': getattr(doc, 'metadata', {}).get('score', 0.0),
                'content': doc.page_content,
                'content_preview': doc.page_content[:150] + '...' if len(doc.page_content) > 150 else doc.page_content
            }
            detailed_results.append(metadata)
        
        return detailed_results
    
    def get_vector_store_info(self) -> Dict[str, Any]:
        """Get information about the current vector store"""
        if self.vector_store is None:
            return {'status': 'not_initialized'}
        
        try:
            # Get approximate document count
            doc_count = self.vector_store.index.ntotal if hasattr(self.vector_store, 'index') else 0
            
            return {
                'status': 'loaded',
                'document_count': doc_count,
                'embedding_model': config.EMBEDDING_MODEL,
                'storage_path': self.vector_store_path
            }
        except Exception as e:
            return {'status': 'error', 'error': str(e)}


if __name__ == "__main__":
    # Test the vector store manager
    vector_mgr = VectorStoreManager()
    print("Vector store manager initialized successfully!")
    
    # Try to load existing vector store
    if vector_mgr.load_vector_store():
        info = vector_mgr.get_vector_store_info()
        print(f"Vector store info: {info}")
    else:
        print("No existing vector store found")