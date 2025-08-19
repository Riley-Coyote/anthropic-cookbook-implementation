# MongoDB RAG Implementation

A comprehensive MongoDB Atlas Vector Search implementation for Retrieval-Augmented Generation (RAG) applications. This implementation provides production-ready document storage, vector similarity search, full-text search, and advanced querying capabilities.

## Features

- **Document Storage**: Store documents with automatic vector embedding generation
- **Vector Similarity Search**: Perform semantic similarity searches using MongoDB Atlas Vector Search
- **Full-Text Search**: Traditional text-based search with MongoDB's text indexing
- **Hybrid Search**: Combine vector and text search for enhanced relevance
- **Faceted Search**: Aggregation-based search with facet counts
- **Geospatial Search**: Location-based document filtering and search
- **Real-time Updates**: Change streams for monitoring document modifications
- **Performance Optimization**: Automatic index creation and query optimization
- **Mock Client**: Built-in mock MongoDB client for testing and development

## Installation

```bash
pip install -r requirements.txt
```

### Requirements

- Python 3.8+
- MongoDB Atlas cluster with Vector Search enabled
- OpenAI API key (optional, for OpenAI embeddings)

## Quick Start

### Basic Usage

```python
import asyncio
from mongodb_rag import MongoDBRAG, Document, SearchQuery

async def main():
    # Initialize RAG system
    rag = MongoDBRAG(
        connection_string="mongodb+srv://username:password@cluster.mongodb.net/",
        database_name="my_rag_db",
        collection_name="documents"
    )
    
    try:
        # Add a document
        doc = Document(
            id="doc1",
            content="Artificial intelligence is transforming healthcare through machine learning.",
            metadata={"category": "technology", "tags": ["AI", "healthcare"]}
        )
        
        await rag.add_document(doc)
        
        # Perform hybrid search
        query = SearchQuery(
            text="artificial intelligence healthcare",
            limit=5
        )
        
        results = await rag.hybrid_search(query)
        
        for result in results:
            print(f"Score: {result.score:.3f}")
            print(f"Content: {result.document.content}")
            print("---")
            
    finally:
        rag.close()

# Run the example
asyncio.run(main())
```

### Using Mock Client for Testing

```python
from mongodb_rag import MongoDBRAG, Document

# Initialize with mock client (no MongoDB connection required)
rag = MongoDBRAG(
    connection_string="mongodb://localhost:27017",
    database_name="test_db",
    collection_name="test_docs",
    mock_client=True
)

# Use normally - all operations work with in-memory storage
doc = Document(id="test1", content="Test document")
await rag.add_document(doc)
```

## Advanced Usage

### Batch Document Processing

```python
# Add multiple documents efficiently
documents = [
    Document(id="doc1", content="Content 1", metadata={"category": "A"}),
    Document(id="doc2", content="Content 2", metadata={"category": "B"}),
    Document(id="doc3", content="Content 3", metadata={"category": "A"})
]

doc_ids = await rag.add_documents_batch(documents)
print(f"Added {len(doc_ids)} documents")
```

### Vector Search

```python
# Direct vector search
query_vector = rag.embedding_model.embed_text("machine learning algorithms")

results = await rag.vector_search(
    query_vector=query_vector,
    limit=10,
    min_score=0.7,
    filters={"metadata.category": "technology"}
)
```

### Faceted Search

```python
# Search with facets for analytics
query = SearchQuery(text="technology", limit=20)
results, facet_counts = await rag.faceted_search(
    query, 
    facets=["category", "author", "tags"]
)

print("Facet counts:")
for facet_name, counts in facet_counts.items():
    print(f"{facet_name}: {counts}")
```

### Geospatial Search

```python
# Add document with location
doc_with_location = Document(
    id="sf_doc",
    content="San Francisco tech company",
    metadata={
        "city": "San Francisco",
        "location": [-122.4194, 37.7749]  # [longitude, latitude]
    }
)

await rag.add_document(doc_with_location)

# Search near San Francisco
sf_results = await rag.geospatial_search(
    location=(37.7749, -122.4194),  # (latitude, longitude)
    radius_km=50,
    query=SearchQuery(text="tech company", limit=10)
)
```

### Real-time Updates with Change Streams

```python
# Monitor document changes
async for change in rag.watch_changes():
    print(f"Change detected: {change['operationType']}")
    if change['operationType'] == 'insert':
        print(f"New document: {change['fullDocument']['_id']}")
```

### Custom Embedding Models

```python
from mongodb_rag import OpenAIEmbedding, SentenceTransformerEmbedding

# Use OpenAI embeddings
openai_embedding = OpenAIEmbedding(
    model="text-embedding-3-small",
    api_key="your-openai-api-key"
)

rag = MongoDBRAG(
    connection_string="your-connection-string",
    database_name="my_db",
    embedding_model=openai_embedding
)

# Or use different Sentence Transformer model
st_embedding = SentenceTransformerEmbedding("all-mpnet-base-v2")
```

## MongoDB Atlas Setup

### 1. Create Vector Search Index

In MongoDB Atlas, create a vector search index on your collection:

```json
{
  "fields": [
    {
      "type": "vector",
      "path": "vector",
      "numDimensions": 384,
      "similarity": "cosine"
    },
    {
      "type": "filter",
      "path": "metadata"
    }
  ]
}
```

Note: Adjust `numDimensions` based on your embedding model:
- Sentence Transformers (all-MiniLM-L6-v2): 384
- OpenAI text-embedding-3-small: 1536
- OpenAI text-embedding-3-large: 3072

### 2. Connection String

Get your connection string from MongoDB Atlas:

```
mongodb+srv://username:password@cluster.mongodb.net/?retryWrites=true&w=majority
```

## Configuration Options

### MongoDBRAG Constructor Parameters

- `connection_string`: MongoDB Atlas connection string
- `database_name`: Name of the database
- `collection_name`: Name of the collection (default: "documents")
- `embedding_model`: Vector embedding model instance
- `vector_index_name`: Name of the vector search index (default: "vector_index")
- `mock_client`: Use mock client for testing (default: False)

### SearchQuery Parameters

- `text`: Text query for search
- `vector`: Pre-computed query vector
- `filters`: MongoDB query filters
- `limit`: Maximum number of results (default: 10)
- `min_score`: Minimum similarity score (default: 0.0)
- `location`: Tuple of (latitude, longitude) for geo search
- `radius_km`: Search radius in kilometers
- `facets`: List of fields for faceted search
- `sort_by`: Field to sort by
- `sort_order`: Sort order (1 for ascending, -1 for descending)

## Testing

Run the comprehensive test suite:

```bash
# Install test dependencies
pip install pytest pytest-asyncio

# Run all tests
pytest test_mongodb_rag.py -v

# Run specific test class
pytest test_mongodb_rag.py::TestMongoDBRAG -v

# Run with coverage
pytest test_mongodb_rag.py --cov=mongodb_rag
```

### Test Categories

The test suite includes:

1. **Unit Tests**: Individual component testing
2. **Integration Tests**: End-to-end workflow testing
3. **Performance Tests**: Large batch and concurrent operations
4. **Error Handling Tests**: Exception and edge case handling
5. **Mock Client Tests**: Testing without MongoDB connection

## Performance Considerations

### Indexing Strategy

The implementation automatically creates these indexes:

- Text index on `content` field for full-text search
- Compound indexes on metadata fields for filtering
- Geospatial index on `metadata.location` for geo queries
- Vector index (must be created manually in Atlas)

### Batch Operations

- Use `add_documents_batch()` for adding multiple documents
- Batch size of 100-1000 documents is typically optimal
- Vector embeddings are generated in batches for efficiency

### Vector Dimensions

Choose embedding model based on your needs:

- **Smaller models** (384d): Faster search, less storage, slightly lower accuracy
- **Larger models** (1536d+): Higher accuracy, more storage, slower search

## Error Handling

The implementation includes comprehensive error handling:

```python
from pymongo.errors import DuplicateKeyError, ConnectionFailure

try:
    await rag.add_document(document)
except DuplicateKeyError:
    print("Document with this ID already exists")
except ConnectionFailure:
    print("Cannot connect to MongoDB")
except Exception as e:
    print(f"Unexpected error: {e}")
```

## API Reference

### Core Classes

#### MongoDBRAG

Main RAG system class providing all functionality.

**Methods:**
- `add_document(document)`: Add single document
- `add_documents_batch(documents)`: Add multiple documents
- `vector_search(query_vector, limit, min_score, filters)`: Vector similarity search
- `text_search(query, limit, filters)`: Full-text search
- `hybrid_search(query)`: Combined vector and text search
- `geospatial_search(location, radius_km, query)`: Location-based search
- `faceted_search(query, facets)`: Search with aggregations
- `get_document(doc_id)`: Retrieve document by ID
- `update_document(doc_id, updates)`: Update document
- `delete_document(doc_id)`: Delete document
- `watch_changes()`: Monitor real-time changes
- `get_collection_stats()`: Get collection statistics

#### Document

Document structure for storage.

**Attributes:**
- `id`: Unique document identifier
- `content`: Document text content
- `metadata`: Dictionary of metadata fields
- `vector`: Embedding vector (auto-generated if None)
- `created_at`: Creation timestamp
- `updated_at`: Last update timestamp

#### SearchQuery

Comprehensive search query structure.

**Attributes:**
- `text`: Text query string
- `vector`: Query vector
- `filters`: MongoDB query filters
- `limit`: Maximum results
- `min_score`: Minimum similarity score
- `location`: Geographic coordinates
- `radius_km`: Search radius
- `facets`: Fields for faceted search

#### SearchResult

Search result with relevance score.

**Attributes:**
- `document`: Found document
- `score`: Relevance score
- `search_type`: Type of search performed

## Contributing

This implementation is part of the Anthropic Cookbook. For improvements or bug reports, please refer to the cookbook repository.

## License

This implementation follows the Anthropic Cookbook license terms.