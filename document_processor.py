"""
Document processor for loading and chunking files with metadata
"""
import os
from typing import List, Dict, Any
from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document
from config import config


class DocumentProcessor:
    def __init__(self):
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=config.CHUNK_SIZE,
            chunk_overlap=config.CHUNK_OVERLAP,
            length_function=len,
        )
    
    def load_document(self, file_path: str) -> List[Document]:
        """Load a single document based on file extension"""
        file_extension = os.path.splitext(file_path)[1].lower()
        file_name = os.path.basename(file_path)
        
        try:
            if file_extension == '.pdf':
                loader = PyPDFLoader(file_path)
            elif file_extension == '.txt':
                loader = TextLoader(file_path, encoding='utf-8')
            else:
                raise ValueError(f"Unsupported file type: {file_extension}")
            
            documents = loader.load()
            
            # Add file name to metadata for each document
            for doc in documents:
                doc.metadata['file_name'] = file_name
                doc.metadata['source'] = file_path
            
            return documents
            
        except Exception as e:
            print(f"Error loading document {file_path}: {str(e)}")
            return []
    
    def process_documents(self, file_paths: List[str]) -> List[Document]:
        """Process multiple documents and split into chunks with metadata"""
        all_chunks = []
        
        for file_path in file_paths:
            print(f"Processing: {file_path}")
            
            # Load document
            documents = self.load_document(file_path)
            
            if documents:
                # Split into chunks
                chunks = self.text_splitter.split_documents(documents)
                
                # Add chunk-specific metadata
                for i, chunk in enumerate(chunks):
                    chunk.metadata.update({
                        'chunk_index': i,
                        'total_chunks': len(chunks),
                        'file_name': os.path.basename(file_path),
                        'source_path': file_path
                    })
                
                all_chunks.extend(chunks)
                print(f"Created {len(chunks)} chunks from {file_path}")
            else:
                print(f"No content extracted from {file_path}")
        
        print(f"Total chunks created: {len(all_chunks)}")
        return all_chunks
    
    def get_chunk_metadata(self, chunk: Document) -> Dict[str, Any]:
        """Extract metadata from a chunk for display"""
        return {
            'file_name': chunk.metadata.get('file_name', 'Unknown'),
            'chunk_index': chunk.metadata.get('chunk_index', -1),
            'total_chunks': chunk.metadata.get('total_chunks', -1),
            'source_path': chunk.metadata.get('source_path', 'Unknown'),
            'page_number': chunk.metadata.get('page', 1),
            'chunk_content_preview': chunk.page_content[:100] + '...' if len(chunk.page_content) > 100 else chunk.page_content
        }


# Helper function to create uploads directory
def setup_directories():
    """Create necessary directories"""
    os.makedirs(config.UPLOAD_FOLDER, exist_ok=True)
    os.makedirs(config.VECTOR_STORE_PATH, exist_ok=True)


if __name__ == "__main__":
    # Test the document processor
    setup_directories()
    processor = DocumentProcessor()
    print("Document processor initialized successfully!")