"""
Basic test to verify all components work
"""
import os
from document_processor import DocumentProcessor, setup_directories

def test_all_imports():
    """Test that all imports work"""
    try:
        from vector_store import VectorStoreManager
        from retriever import Reranker, SemanticRetriever
        from config import config
        print("✅ All imports successful!")
        return True
    except ImportError as e:
        print(f"❌ Import error: {e}")
        return False

def test_document_processing():
    """Test document processing"""
    try:
        setup_directories()
        
        # Create test file
        test_content = "This is a test document about AI and machine learning."
        test_file = "uploads/test.txt"
        
        with open(test_file, "w", encoding="utf-8") as f:
            f.write(test_content)
        
        # Process document
        processor = DocumentProcessor()
        documents = processor.process_documents([test_file])
        
        if documents:
            print(f"✅ Document processing successful! Created {len(documents)} chunks")
            return True
        else:
            print("❌ Document processing failed")
            return False
            
    except Exception as e:
        print(f"❌ Document processing error: {e}")
        return False

if __name__ == "__main__":
    print("Testing Semantic RAG system...")
    
    success1 = test_all_imports()
    success2 = test_document_processing()
    
    if success1 and success2:
        print("\n🎉 All tests passed! You can now run main.py")
    else:
        print("\n❌ Some tests failed. Please check the errors above.")