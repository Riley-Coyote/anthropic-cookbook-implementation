# Third-Party Integrations - Production Implementation

This directory contains production-ready implementations of all third-party integrations from the Anthropic Cookbook. Each integration provides both mock implementations for testing and real service integrations for production use.

## Overview

All implementations include:
- ✅ **Production-ready code** with error handling and configuration
- ✅ **Mock implementations** for testing without API keys
- ✅ **Comprehensive examples** and demonstrations
- ✅ **Clean interfaces** that work with mock data but can easily connect to real services
- ✅ **Type hints and documentation** for maintainability

## LlamaIndex Integrations

Located in `llamaindex/` directory:

### 1. Basic RAG (`basic_rag.py`)
- **What**: Simple RAG pipeline with document indexing and querying
- **Features**: Document loading, vector indexing, similarity search, response generation
- **Mock Support**: Full mock implementation with embeddings and LLM
- **Production**: Works with real LlamaIndex, Anthropic, and HuggingFace

### 2. Multi-Document Agents (`multi_document_agents.py`) 
- **What**: Agent system for handling queries across multiple documents
- **Features**: Document-specific agents, top-level routing, ReAct reasoning
- **Mock Support**: Complete agent simulation with tool selection
- **Production**: Real agent coordination with multiple document sources

### 3. ReAct Agent (`react_agent.py`)
- **What**: Reasoning and Acting agent that uses tools step-by-step
- **Features**: Tool execution, reasoning chains, calculator and RAG tools
- **Mock Support**: Full ReAct loop simulation with tool calling
- **Production**: Real tool integration and reasoning capabilities

### 4. Router Query Engine (`router_query_engine.py`)
- **What**: Intelligent query routing to appropriate engines
- **Features**: Single/multi selection, LLM-based routing, tool metadata
- **Mock Support**: Smart routing based on query analysis
- **Production**: Real LLM-powered query engine selection

### 5. SubQuestion Query Engine (`subquestion_query_engine.py`)
- **What**: Complex query decomposition and synthesis
- **Features**: Sub-question generation, parallel processing, answer synthesis
- **Mock Support**: Query decomposition with realistic sub-questions
- **Production**: Real parallel query execution and result aggregation

### 6. Multi-Modal (`multi_modal.py`)
- **What**: Image and text processing with Claude's vision capabilities
- **Features**: Image description, structured output, URL/file loading
- **Mock Support**: Image simulation and mock vision responses
- **Production**: Real multi-modal Claude integration

## Pinecone Integrations

Located in `pinecone/` directory:

### 1. RAG using Pinecone (`rag_using_pinecone.py`)
- **What**: Complete RAG system with Pinecone vector database
- **Features**: Vector storage, keyword generation, batch uploading, similarity search
- **Mock Support**: In-memory vector database simulation
- **Production**: Real Pinecone, VoyageAI, and Claude integration
- **Includes**: Data preprocessing, embedding generation, optimized search

## Usage Examples

### Basic Usage with Mocks

```python
# LlamaIndex Basic RAG
from third_party.llamaindex import BasicRAGWithLlamaIndex

rag = BasicRAGWithLlamaIndex(use_mock=True)
rag.setup_pipeline()
response = rag.query("What did the author do growing up?")

# Pinecone RAG
from third_party.pinecone import PineconeRAG

pinecone_rag = PineconeRAG(use_mock=True)
pinecone_rag.setup_index()
answer = pinecone_rag.query("Science gifts for children")
```

### Production Usage

```python
# Set environment variables
os.environ['ANTHROPIC_API_KEY'] = 'your-key'
os.environ['VOYAGE_API_KEY'] = 'your-key'
os.environ['PINECONE_API_KEY'] = 'your-key'

# Use real services
rag = BasicRAGWithLlamaIndex(use_mock=False)
pinecone_rag = PineconeRAG(use_mock=False)
```

## Mock vs Real Implementation Features

| Feature | Mock Implementation | Real Implementation |
|---------|-------------------|-------------------|
| **Embeddings** | Deterministic random vectors | Real VoyageAI/HuggingFace |
| **Vector Storage** | In-memory NumPy arrays | Real Pinecone/MongoDB |
| **LLM** | Pattern-based responses | Real Claude API |
| **Error Handling** | Simulated errors | Real API error handling |
| **Rate Limiting** | No delays | Real rate limit handling |
| **Performance** | Instant responses | Real API latency |

## Configuration

Each integration supports configuration through dataclass configs:

```python
from third_party.llamaindex.basic_rag import RAGConfig

config = RAGConfig(
    chunk_size=512,
    similarity_top_k=3,
    temperature=0.0,
    embedding_model="BAAI/bge-base-en-v1.5",
    llm_model="claude-3-opus-20240229"
)

rag = BasicRAGWithLlamaIndex(config=config)
```

## Testing

All implementations include comprehensive demonstrations:

```bash
# Run individual demos
python -m third_party.llamaindex.basic_rag
python -m third_party.llamaindex.react_agent
python -m third_party.pinecone.rag_using_pinecone

# Each demo shows:
# 1. Mock implementation results
# 2. Real implementation (if API keys available)
# 3. Error handling examples
# 4. Performance characteristics
```

## Error Handling

All implementations include production-ready error handling:

- **API failures**: Graceful degradation and retry logic
- **Rate limiting**: Exponential backoff and queue management
- **Configuration errors**: Clear error messages and validation
- **Data issues**: Robust input validation and sanitization

## Dependencies

### Mock Mode (No external dependencies)
- `numpy` - Vector operations
- `pandas` - Data handling (optional)
- `requests` - HTTP requests (optional)

### Production Mode
- `llama-index` - Core LlamaIndex functionality
- `llama-index-llms-anthropic` - Anthropic LLM integration
- `llama-index-embeddings-huggingface` - HuggingFace embeddings
- `pinecone-client` - Pinecone vector database
- `voyageai` - VoyageAI embeddings
- `anthropic` - Anthropic Claude API

## Implementation Quality

Each implementation follows software engineering best practices:

### Code Quality
- **Type hints** throughout for IDE support and documentation
- **Dataclass configs** for clean configuration management
- **Error handling** with specific exception types and messages
- **Logging and debugging** support with verbose modes
- **Clean abstractions** separating concerns and dependencies

### Architecture
- **Modular design** with clear separation of mock vs real implementations
- **Dependency injection** allowing easy swapping of components
- **Interface consistency** between mock and real implementations
- **Configuration management** through dedicated config classes

### Testing Support
- **Deterministic mocks** for reproducible testing
- **Comprehensive demos** showing all functionality
- **Error simulation** for testing error handling paths
- **Performance benchmarking** capabilities

## Extension Points

The implementations are designed for easy extension:

### Adding New Embedding Models
```python
class CustomEmbeddingModel(MockEmbedding):
    def get_text_embedding(self, text: str) -> List[float]:
        # Custom embedding logic
        pass
```

### Adding New Vector Stores
```python
class CustomVectorStore:
    def query(self, vector: List[float], top_k: int) -> List[Dict]:
        # Custom vector search logic
        pass
```

### Adding New LLM Providers
```python
class CustomLLM(MockLLM):
    def complete(self, prompt: str) -> str:
        # Custom LLM logic
        pass
```

## Best Practices

When using these implementations:

1. **Start with mocks** for development and testing
2. **Configure logging** for production debugging
3. **Set appropriate timeouts** for API calls
4. **Implement retries** for production robustness
5. **Monitor API usage** and costs
6. **Cache embeddings** when possible for performance
7. **Validate inputs** before processing
8. **Handle edge cases** gracefully

## Future Enhancements

Potential improvements for production use:

- **Async support** for better performance
- **Caching layers** for frequently accessed data
- **Metrics and monitoring** integration
- **Load balancing** for multiple API keys
- **Database persistence** for application state
- **API rate limit coordination** across instances

## Contributing

When adding new integrations:

1. Follow the established pattern of mock + real implementations
2. Include comprehensive error handling
3. Add configuration dataclasses
4. Provide demonstration functions
5. Include type hints and documentation
6. Test both mock and real modes
7. Update this README with new features

This implementation provides a solid foundation for building production RAG and agent applications with third-party services while maintaining the flexibility to test and develop without external dependencies.