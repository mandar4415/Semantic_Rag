"""
Main application for Semantic RAG system
"""
import os
import glob
from typing import List
from document_processor import DocumentProcessor, setup_directories
from vector_store import VectorStoreManager
from retriever import Reranker, SemanticRetriever
from config import config


class SemanticRAGSystem:
    def __init__(self):
        setup_directories()
        self.document_processor = DocumentProcessor()
        self.vector_store = VectorStoreManager()
        self.reranker = Reranker()
        self.retriever = SemanticRetriever(self.vector_store)
        print("🚀 Semantic RAG System Initialized!")
    
    def process_files(self, file_paths: List[str]) -> bool:
        """Process files and create vector store"""
        if not file_paths:
            print("❌ No files provided")
            return False
        
        # Check if files exist
        valid_files = []
        for file_path in file_paths:
            if os.path.exists(file_path):
                valid_files.append(file_path)
            else:
                print(f"❌ File not found: {file_path}")
        
        if not valid_files:
            print("❌ No valid files found")
            return False
        
        print(f"📂 Processing {len(valid_files)} files...")
        
        try:
            # Process documents
            chunks = self.document_processor.process_documents(valid_files)
            
            if not chunks:
                print("❌ No content extracted from files")
                return False
            
            # Create vector store
            self.vector_store.create_vector_store(chunks)
            self.vector_store.save_vector_store()
            
            print(f"✅ Successfully processed {len(chunks)} chunks from {len(valid_files)} files")
            return True
            
        except Exception as e:
            print(f"❌ Error processing files: {str(e)}")
            return False
    
    def search(self, query: str) -> List[dict]:
        """Search for relevant documents"""
        if self.vector_store.vector_store is None:
            print("❌ Vector store not loaded. Please process files first.")
            return []
        
        return self.retriever.retrieve(query)
    
    def get_system_status(self) -> dict:
        """Get current system status"""
        vector_info = self.vector_store.get_vector_store_info()
        
        status = {
            'vector_store': vector_info,
            'embedding_model': config.EMBEDDING_MODEL,
            'reranker_model': config.RERANKER_MODEL,
            'chunk_size': config.CHUNK_SIZE,
            'upload_folder': config.UPLOAD_FOLDER
        }
        
        return status


def display_menu():
    """Display the main menu"""
    print("\n" + "="*60)
    print("           SEMANTIC RAG SYSTEM")
    print("="*60)
    print("1. Process files and create vector store")
    print("2. Load existing vector store")
    print("3. Search documents")
    print("4. System status")
    print("5. Clear vector store")
    print("6. Exit")
    print("="*60)


def get_file_paths() -> List[str]:
    """Get file paths from user input"""
    print("\n📁 Enter file paths (separated by commas):")
    print("   Example: document1.pdf, data.txt, folder/document2.pdf")
    print("   Or enter 'uploads' to process all files in uploads folder")
    
    user_input = input("File paths: ").strip()
    
    if user_input.lower() == 'uploads':
        # Process all files in uploads folder
        file_patterns = [os.path.join(config.UPLOAD_FOLDER, f"*{ext}") for ext in config.SUPPORTED_EXTENSIONS]
        file_paths = []
        for pattern in file_patterns:
            file_paths.extend(glob.glob(pattern))
        
        if not file_paths:
            print("❌ No supported files found in uploads folder")
            return []
        
        print(f"📂 Found {len(file_paths)} files in uploads folder")
        return file_paths
    
    else:
        # Process specific file paths
        file_paths = [path.strip() for path in user_input.split(',')]
        return file_paths


def main():
    """Main application loop"""
    rag_system = SemanticRAGSystem()
    
    while True:
        display_menu()
        choice = input("\nEnter your choice (1-6): ").strip()
        
        if choice == '1':
            # Process files
            file_paths = get_file_paths()
            if file_paths:
                rag_system.process_files(file_paths)
        
        elif choice == '2':
            # Load existing vector store
            if rag_system.vector_store.load_vector_store():
                print("✅ Vector store loaded successfully!")
            else:
                print("❌ No vector store found. Please process files first.")
        
        elif choice == '3':
            # Search documents
            if rag_system.vector_store.vector_store is None:
                print("❌ Vector store not loaded. Please load or create one first.")
                continue
            
            query = input("\n🔍 Enter your search query: ").strip()
            if query:
                results = rag_system.search(query)
                if results:
                    rag_system.retriever.print_results(results)
                else:
                    print("❌ No results found for your query.")
            else:
                print("❌ Please enter a valid query.")
        
        elif choice == '4':
            # System status
            status = rag_system.get_system_status()
            print("\n📊 SYSTEM STATUS:")
            print(f"   Vector Store: {status['vector_store']['status']}")
            if status['vector_store']['status'] == 'loaded':
                print(f"   Documents: {status['vector_store'].get('document_count', 0)}")
            print(f"   Embedding Model: {status['embedding_model']}")
            print(f"   Reranker Model: {status['reranker_model']}")
            print(f"   Chunk Size: {status['chunk_size']}")
            print(f"   Upload Folder: {status['upload_folder']}")
        
        elif choice == '5':
            # Clear vector store
            if os.path.exists(config.VECTOR_STORE_PATH):
                import shutil
                shutil.rmtree(config.VECTOR_STORE_PATH)
                rag_system.vector_store.vector_store = None
                print("✅ Vector store cleared successfully!")
            else:
                print("ℹ️  No vector store to clear.")
        
        elif choice == '6':
            # Exit
            print("👋 Thank you for using Semantic RAG System!")
            break
        
        else:
            print("❌ Invalid choice. Please enter a number between 1-6.")


if __name__ == "__main__":
    # Create uploads directory and add sample instruction
    setup_directories()
    
    print("📝 INSTRUCTIONS:")
    print("1. Place your documents (PDF, TXT) in the 'uploads' folder")
    print("2. Use option 1 to process files and create vector store")
    print("3. Use option 3 to search through your documents")
    print("4. The system will show detailed metadata for each result")
    
    # Check if uploads folder has files
    upload_files = glob.glob(os.path.join(config.UPLOAD_FOLDER, "*"))
    supported_files = [f for f in upload_files 
                      if os.path.splitext(f)[1].lower() in config.SUPPORTED_EXTENSIONS]
    
    if supported_files:
        print(f"\n📂 Found {len(supported_files)} supported files in uploads folder:")
        for file in supported_files:
            print(f"   - {os.path.basename(file)}")
    
    input("\nPress Enter to continue to the main menu...")
    main()