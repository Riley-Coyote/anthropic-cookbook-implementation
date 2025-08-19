# Pinecone Vector Database RAG Integration

A comprehensive, production-ready implementation of Retrieval-Augmented Generation (RAG) using Pinecone vector database, based on the Anthropic Cookbook.

## Features

### Core Functionality
- **Document Processing**: Advanced chunking with overlap and metadata preservation
- **Vector Storage**: Pinecone integration with index management
- **Embedding Generation**: Support for multiple embedding providers (OpenAI, Voyage AI, etc.)
- **Semantic Search**: High-quality vector similarity search
- **Hybrid Search**: Combining vector similarity with metadata filtering
- **Query Augmentation**: Automatic query expansion and synonym handling
- **Result Reranking**: Intelligent result reordering based on relevance signals

### Production Features
- **Batch Operations**: Efficient processing of large document sets
- **Error Handling**: Comprehensive retry logic and graceful degradation
- **Performance Optimization**: Rate limiting, caching, and parallel processing
- **Mock Components**: Complete testing infrastructure with mock services
- **Monitoring**: Detailed logging and performance metrics
- **Configurability**: Extensive configuration options for all components

## Installation

### Basic Installation
```bash
# Install core dependencies
pip install numpy pandas

# For testing (mock components work without API keys)
pip install pytest pytest-mock

# For production use
pip install pinecone-client openai sentence-transformers
```

### Full Installation
```bash
pip install -r requirements_pinecone.txt
```

## Quick Start

### Basic Usage with Mock Components

```python
from pinecone_rag import PineconeRAG, PineconeConfig, Document

# Initialize with mock components (no API keys needed)
config = PineconeConfig(
    index_name="my-rag-index",
    top_k=5,
    chunk_size=1000
)
rag = PineconeRAG(config=config, use_mock=True)

# Setup index
rag.create_index()
rag.connect_to_index()

# Add documents
documents = [
    Document(
        id="doc1",
        content="Artificial Intelligence is transforming industries...",
        metadata={"category": "technology", "year": 2024}
    ),
    Document(
        id="doc2", 
        content="Climate change requires urgent action...",
        metadata={"category": "environment", "year": 2024}
    )
]

stats = rag.add_documents(documents)
print(f"Added {stats['documents']} documents, {stats['chunks']} chunks")

# Search for relevant content
results = rag.search("AI applications", top_k=3)
for result in results:
    print(f"Score: {result.score:.3f}")
    print(f"Content: {result.content[:200]}...")
    print(f"Metadata: {result.metadata}")
    print("-" * 50)
```

### Production Usage with Real APIs

```python
import os
from pinecone_rag import PineconeRAG, PineconeConfig

# Set API keys
os.environ["PINECONE_API_KEY"] = "your-pinecone-key"
os.environ["OPENAI_API_KEY"] = "your-openai-key"

# Initialize with real components
config = PineconeConfig(
    index_name="production-rag",
    embedding_model="text-embedding-ada-002",
    embedding_dimension=1536,
    similarity_metric="cosine"
)
rag = PineconeRAG(config=config, use_mock=False)

# Use the same API as above...
```

## Advanced Usage

### Document Chunking

```python
from pinecone_rag import DocumentChunker, Document

# Configure chunking strategy
chunker = DocumentChunker(
    chunk_size=800,      # Target words per chunk
    overlap=100          # Overlap between chunks
)

# Chunk a large document
large_doc = Document(
    id="large-doc",
    content="Very long document content...",
    metadata={"source": "research_paper", "pages": 50}
)

chunks = chunker.chunk_document(large_doc)
print(f"Created {len(chunks)} chunks from document")

for chunk in chunks:
    print(f"Chunk {chunk.chunk_index}: {len(chunk.content.split())} words")
```

### Hybrid Search with Multiple Filters

```python
# Define multiple search criteria
metadata_filters = [
    {"category": "technology"},           # Technology documents
    {"importance": {"$gte": 0.8}},       # High importance
    {"year": {"$gte": 2023}}             # Recent documents
]

# Assign weights to each filter
weights = [0.5, 0.3, 0.2]  # Technology most important

# Perform hybrid search
results = rag.hybrid_search(
    query="machine learning algorithms",
    metadata_filters=metadata_filters,
    weights=weights,
    top_k=10
)

print(f"Found {len(results)} results")
for result in results:
    print(f"Rank {result.rank}: {result.score:.3f} - {result.metadata}")
```

### Batch Processing

```python
# Process large document collections efficiently
documents = [
    Document(f"doc-{i}", f"Content for document {i}", {"batch": i//100})
    for i in range(1000)
]

# Add documents in batches
stats = rag.add_documents(documents, batch_size=50)
print(f"Processed {stats['documents']} documents in batches")

# Batch search multiple queries
queries = [
    "artificial intelligence applications",
    "climate change solutions", 
    "quantum computing advances",
    "renewable energy technologies"
]

batch_results = rag.batch_search(queries, top_k=5, max_workers=4)
print(f"Processed {len(queries)} queries in parallel")
```

### Query Augmentation and Reranking

```python
from pinecone_rag import QueryAugmenter, ResultReranker

# Initialize augmentation and reranking
augmenter = QueryAugmenter()
reranker = ResultReranker()

# Augment query with synonyms and variations
original_query = "machine learning algorithms"
augmented_queries = augmenter.augment_query(original_query)
print(f"Original: {original_query}")
print(f"Augmented: {augmented_queries}")

# Search with augmentation and reranking enabled
results = rag.search(
    original_query,
    top_k=10,
    use_augmentation=True,
    use_reranking=True
)

# Results are automatically reranked based on relevance signals
for result in results:
    print(f"Rank {result.rank}: Score {result.score:.3f}")
```

### Index Management

```python
# Create index with custom settings
created = rag.create_index("custom-index")
if created:
    print("New index created")
else:
    print("Index already exists")

# Connect to specific index
rag.connect_to_index("custom-index")

# Get index statistics
stats = rag.get_index_stats()
print(f"Total vectors: {stats['total_vector_count']}")
print(f"Dimension: {stats['dimension']}")

# Delete index when done
rag.delete_index("custom-index")
```

### Performance Optimization

```python
# Configure for high-performance scenarios
config = PineconeConfig(
    # Optimize batch processing
    batch_size=200,
    max_retries=5,
    retry_delay=0.5,
    rate_limit_delay=0.05,
    
    # Optimize search
    top_k=20,
    rerank_top_k=10,
    similarity_threshold=0.75,
    
    # Optimize chunking
    chunk_size=1200,
    chunk_overlap=150
)

rag = PineconeRAG(config=config, use_mock=False)
```

## Configuration Reference

### PineconeConfig Options

```python
@dataclass
class PineconeConfig:
    # Index settings
    index_name: str = "rag-index"
    embedding_dimension: int = 1536
    similarity_metric: str = "cosine"  # "cosine", "dotproduct", "euclidean"
    cloud_provider: str = "aws"
    cloud_region: str = "us-east-1"
    
    # Embedding settings
    embedding_model: str = "text-embedding-ada-002"
    max_tokens_per_chunk: int = 8192
    chunk_size: int = 1000
    chunk_overlap: int = 200
    
    # Search settings
    top_k: int = 10
    rerank_top_k: int = 5
    similarity_threshold: float = 0.7
    
    # Performance settings
    batch_size: int = 100
    max_retries: int = 3
    retry_delay: float = 1.0
    rate_limit_delay: float = 0.1
    
    # Generation settings
    max_context_length: int = 16000
    temperature: float = 0.1
```

## API Reference

### Core Classes

#### PineconeRAG
Main class for RAG operations.

**Methods:**
- `create_index(index_name=None) -> bool`: Create Pinecone index
- `connect_to_index(index_name=None)`: Connect to existing index
- `add_documents(documents: List[Document]) -> Dict`: Add documents to index
- `add_texts(texts: List[str], metadatas=None, ids=None) -> Dict`: Add raw texts
- `search(query: str, top_k=None, filter=None) -> List[SearchResult]`: Semantic search
- `hybrid_search(query: str, metadata_filters: List, weights=None) -> List[SearchResult]`: Hybrid search
- `batch_search(queries: List[str]) -> List[List[SearchResult]]`: Batch search
- `get_index_stats() -> Dict`: Get index statistics
- `delete_index(index_name=None)`: Delete index

#### Document
Document data structure.

**Fields:**
- `id: str`: Unique document identifier
- `content: str`: Document text content
- `metadata: Dict[str, Any]`: Document metadata
- `embedding: List[float]`: Document embedding (optional)
- `created_at: datetime`: Creation timestamp

#### SearchResult
Search result data structure.

**Fields:**
- `document_id: str`: Source document ID
- `chunk_id: str`: Chunk identifier
- `content: str`: Chunk content
- `score: float`: Similarity score
- `metadata: Dict[str, Any]`: Chunk metadata
- `rank: int`: Result rank (after reranking)

### Utility Classes

#### DocumentChunker
Advanced document chunking with overlap.

**Methods:**
- `chunk_document(document: Document) -> List[Chunk]`: Chunk document
- `chunk_text(text: str, document_id=None) -> List[Chunk]`: Chunk raw text

#### QueryAugmenter
Query expansion and augmentation.

**Methods:**
- `augment_query(query: str) -> List[str]`: Generate query variations

#### ResultReranker
Intelligent result reranking.

**Methods:**
- `rerank(results: List[SearchResult], query: str) -> List[SearchResult]`: Rerank results

## Testing

The implementation includes comprehensive tests covering all functionality:

### Running Tests

```bash
# Run all tests
python -m pytest test_pinecone_rag.py -v

# Run only unit tests
python test_pinecone_rag.py unit

# Run only integration tests  
python test_pinecone_rag.py integration

# Run specific test class
python -m pytest test_pinecone_rag.py::TestPineconeRAG -v
```

### Test Coverage

- **Unit Tests**: Individual component testing
- **Integration Tests**: End-to-end workflow testing
- **Performance Tests**: Large-scale document processing
- **Error Handling**: Edge cases and failure scenarios
- **Mock Testing**: Complete functionality without API dependencies

## Performance Considerations

### Optimization Tips

1. **Batch Size**: Adjust `batch_size` based on your rate limits and memory
2. **Chunking Strategy**: Balance `chunk_size` and `overlap` for your content type
3. **Search Parameters**: Tune `similarity_threshold` to filter low-quality results
4. **Parallel Processing**: Use `batch_search` for multiple queries
5. **Index Configuration**: Choose appropriate `similarity_metric` for your use case

### Memory Usage

- Documents are processed in batches to manage memory
- Embeddings are generated in chunks to avoid memory overflow
- Mock components use minimal memory for testing

### Rate Limiting

- Built-in retry logic with exponential backoff
- Configurable rate limiting delays
- Batch processing to optimize API usage

## Error Handling

The implementation includes comprehensive error handling:

- **Network Errors**: Automatic retry with exponential backoff
- **Rate Limiting**: Intelligent delay and retry strategies
- **Invalid Input**: Graceful validation and error messages
- **API Failures**: Fallback to alternative approaches
- **Memory Issues**: Batch processing and cleanup

## Contributing

This implementation follows the patterns established in the Anthropic Cookbook:

1. **Modular Design**: Clear separation of concerns
2. **Comprehensive Testing**: High test coverage with mocks
3. **Production Ready**: Error handling and performance optimization
4. **Documentation**: Extensive examples and API documentation

## License

MIT License - see the Anthropic Cookbook for details.

## Support

For issues and questions:
1. Check the test files for usage examples
2. Review the configuration options
3. Test with mock components first
4. Verify API key configuration for production use