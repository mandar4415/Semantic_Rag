"""
Reranker for improving search result relevance using cross-encoder models
"""
from typing import List, Dict, Any
from langchain_core.documents import Document
from config import config


class Reranker:
    def __init__(self):
        try:
            from sentence_transformers import CrossEncoder
            self.reranker_model = CrossEncoder(config.RERANKER_MODEL)
            print(f"Reranker model '{config.RERANKER_MODEL}' loaded successfully")
        except ImportError as e:
            print(f"Warning: Could not load reranker: {e}")
            print("Falling back to simple similarity-based ranking")
            self.reranker_model = None
    
    def rerank_results(self, query: str, documents: List[Document], top_k: int = config.TOP_K_FINAL) -> List[Document]:
        """Rerank search results using cross-encoder or fallback to similarity"""
        if not documents:
            return []
        
        print(f"Reranking {len(documents)} results to get top {top_k}...")
        
        if self.reranker_model is None:
            # Fallback: just take top_k based on original similarity
            print("Using fallback ranking (no reranker available)")
            return documents[:top_k]
        
        # Prepare pairs for cross-encoder (query, document_content)
        pairs = [(query, doc.page_content) for doc in documents]
        
        # Get scores from cross-encoder
        scores = self.reranker_model.predict(pairs)
        
        # Combine documents with their scores
        scored_documents = list(zip(documents, scores))
        
        # Sort by score in descending order
        scored_documents.sort(key=lambda x: x[1], reverse=True)
        
        # Take top_k results
        reranked_documents = scored_documents[:top_k]
        
        # Add reranking score to metadata
        for doc, score in reranked_documents:
            doc.metadata['reranking_score'] = float(score)
            doc.metadata['original_score'] = doc.metadata.get('score', 0.0)
        
        print(f"Reranking completed. Top {len(reranked_documents)} results selected")
        return [doc for doc, _ in reranked_documents]


class SemanticRetriever:
    def __init__(self, vector_store_manager):
        self.vector_store = vector_store_manager
        self.reranker = Reranker()  # Create reranker instance internally
    
    def retrieve(self, query: str) -> List[Dict[str, Any]]:
        """Complete retrieval pipeline: similarity search + reranking"""
        print(f"\n=== Starting retrieval for query: '{query}' ===")
        
        # Step 1: Initial similarity search
        initial_results = self.vector_store.similarity_search(
            query, 
            k=config.TOP_K_INITIAL
        )
        
        if not initial_results:
            print("No results found for the query")
            return []
        
        # Step 2: Rerank results
        reranked_results = self.reranker.rerank_results(query, initial_results)
        
        # Step 3: Prepare detailed metadata for final results
        final_results = self.vector_store.get_detailed_metadata(reranked_results)
        
        # Add reranking information to metadata
        for i, result in enumerate(final_results):
            result['final_rank'] = i + 1
            # Get the original document to access reranking score
            original_doc = reranked_results[i]
            result['reranking_score'] = original_doc.metadata.get('reranking_score', 0.0)
            result['similarity_score'] = original_doc.metadata.get('original_score', 0.0)
        
        print(f"=== Retrieval completed. Found {len(final_results)} relevant results ===\n")
        return final_results
    
    def print_results(self, results: List[Dict[str, Any]]):
        """Print results in a formatted way"""
        if not results:
            print("No results to display")
            return
        
        print("\n" + "="*80)
        print("FINAL SEARCH RESULTS")
        print("="*80)
        
        for i, result in enumerate(results, 1):
            print(f"\n📄 RESULT {i}:")
            print(f"   📁 File: {result['file_name']}")
            print(f"   🔢 Chunk: {result['chunk_index'] + 1}/{result['total_chunks_in_file']}")
            print(f"   📄 Page: {result['page_number']}")
            print(f"   🎯 Reranking Score: {result['reranking_score']:.4f}")
            print(f"   📊 Similarity Score: {result.get('similarity_score', 0.0):.4f}")
            print(f"   📍 Source: {result['source_path']}")
            print(f"   📝 Content Preview: {result['content_preview']}")
            print("-" * 80)


if __name__ == "__main__":
    # Test the retriever
    from vector_store import VectorStoreManager
    
    print("Testing retriever components...")
    
    # Initialize components
    vector_mgr = VectorStoreManager()
    retriever = SemanticRetriever(vector_mgr)
    
    print("Retriever components initialized successfully!")
    
    # Test with a sample query if vector store exists
    if vector_mgr.load_vector_store():
        test_query = "artificial intelligence"
        results = retriever.retrieve(test_query)
        retriever.print_results(results)
    else:
        print("No vector store available for testing")