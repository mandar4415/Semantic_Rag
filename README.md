# Semantic RAG System

A powerful **Retrieval-Augmented Generation (RAG)** system that enables semantic search and retrieval of documents using state-of-the-art embedding models and reranking techniques.

## 🌟 Features

- **Multi-format Document Processing**: Support for PDF, TXT, DOCX, DOC, and Markdown files
- **Semantic Search**: Uses sentence transformers for high-quality document embeddings
- **Advanced Reranking**: Cross-encoder models for improved search relevance
- **Persistent Vector Storage**: FAISS-based vector store with save/load functionality
- **Interactive CLI**: User-friendly command-line interface
- **Configurable Settings**: Easy-to-modify configuration for all system parameters
- **Metadata Preservation**: Maintains document source information and custom metadata

## 🚀 Quick Start

### Prerequisites

- Python 3.8 or higher
- pip package manager

### Installation

1. **Clone the repository**:
   ```bash
   git clone <your-repository-url>
   cd semantic_rag
   ```

2. **Create a virtual environment** (recommended):
   ```bash
   python -m venv rag_env
   # On Windows
   rag_env\Scripts\activate
   # On macOS/Linux
   source rag_env/bin/activate
   ```

3. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

### Usage

1. **Run the application**:
   ```bash
   python main.py
   ```

2. **Follow the interactive menu**:
   - Process files and create vector store
   - Load existing vector store
   - Search documents
   - View system status
   - Clear vector store

## 📁 Project Structure

```
semantic_rag/
├── config.py              # Configuration settings
├── document_processor.py  # Document loading and chunking
├── vector_store.py        # Vector store management
├── retriever.py           # Search and reranking logic
├── main.py                # Main application interface
├── test_basic.py          # Basic functionality tests
├── requirements.txt       # Python dependencies
├── uploads/               # Directory for uploaded files
├── vector_store/          # Persistent vector storage
└── README.md             # This file
```

## ⚙️ Configuration

The system is highly configurable through `config.py`:

### Vector Store Settings
- `VECTOR_STORE_PATH`: Directory for storing vector embeddings
- `COLLECTION_NAME`: Name of the document collection

### Text Processing
- `CHUNK_SIZE`: Size of text chunks (default: 1000)
- `CHUNK_OVERLAP`: Overlap between chunks (default: 200)

### Retrieval Settings
- `TOP_K_SIMILARITY`: Initial similarity search results (default: 10)
- `TOP_K_FINAL`: Final reranked results (default: 5)

### Models
- `EMBEDDING_MODEL`: Sentence transformer model for embeddings
- `RERANKER_MODEL`: Cross-encoder model for reranking

### Supported File Types
- `.txt` - Plain text files
- `.pdf` - PDF documents
- `.docx/.doc` - Microsoft Word documents
- `.md` - Markdown files

## 🔧 Core Components

### DocumentProcessor
Handles loading and chunking of various document formats:
- Automatic file type detection
- Metadata preservation
- Configurable text splitting

### VectorStoreManager
Manages FAISS vector storage:
- Document embedding creation
- Persistent storage and loading
- Similarity search functionality

### Reranker
Improves search result relevance:
- Cross-encoder based reranking
- Fallback to similarity-based ranking
- Score metadata preservation

### SemanticRetriever
Orchestrates the search process:
- Initial similarity search
- Reranking of results
- Result formatting and metadata

## 📊 Usage Examples

### Processing Documents
```python
from main import SemanticRAGSystem

# Initialize the system
rag = SemanticRAGSystem()

# Process documents
file_paths = ["document1.pdf", "document2.txt"]
success = rag.process_files(file_paths)
```

### Searching Documents
```python
# Search for relevant content
results = rag.search("machine learning algorithms")

# Results include content, metadata, and relevance scores
for result in results:
    print(f"Content: {result['content']}")
    print(f"Source: {result['metadata']['source']}")
    print(f"Score: {result['metadata']['reranking_score']}")
```

## 🧪 Testing

Run the basic functionality tests:
```bash
python test_basic.py
```

## 📦 Dependencies

Core dependencies include:
- **LangChain**: Document processing and text splitting
- **Sentence Transformers**: Embedding and reranking models
- **FAISS**: Vector similarity search
- **PyPDF**: PDF document processing
- **Transformers**: Model loading and inference

See `requirements.txt` for complete dependency list with versions.

## 🛠️ Advanced Configuration

### Custom Models
You can modify the models in `config.py`:
```python
# Use different embedding model
EMBEDDING_MODEL = "sentence-transformers/all-mpnet-base-v2"

# Use different reranker
RERANKER_MODEL = "cross-encoder/ms-marco-TinyBERT-L-2-v2"
```

### Chunking Strategy
Adjust text splitting parameters:
```python
# Larger chunks for better context
CHUNK_SIZE = 2000
CHUNK_OVERLAP = 400
```

### Retrieval Tuning
Modify search parameters:
```python
# Get more initial results
TOP_K_SIMILARITY = 20

# Return more final results
TOP_K_FINAL = 10
```

## 🚨 Troubleshooting

### Common Issues

1. **Memory Issues**: If you encounter memory problems, try:
   - Reducing `CHUNK_SIZE` and `TOP_K_SIMILARITY`
   - Using smaller embedding models
   - Processing fewer documents at once

2. **Model Download**: First run will download models (may take time)

3. **File Encoding**: For text files, ensure UTF-8 encoding

4. **Path Issues**: Use absolute paths for better reliability

### Performance Tips

- Use CPU-optimized models for faster inference
- Batch process multiple documents
- Consider using smaller models for testing
- Clear vector store periodically to save space

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests if applicable
5. Submit a pull request

## 📄 License

This project is licensed under the MIT License - see the LICENSE file for details.

## 🙏 Acknowledgments

- [LangChain](https://github.com/hwchase17/langchain) for document processing
- [Sentence Transformers](https://www.sbert.net/) for embedding models
- [FAISS](https://github.com/facebookresearch/faiss) for vector search
- [Hugging Face](https://huggingface.co/) for model hosting

## 📞 Support

For questions or issues:
1. Check the troubleshooting section
2. Review existing issues in the repository
3. Create a new issue with detailed information

---

**Happy RAG-ing! 🎯**