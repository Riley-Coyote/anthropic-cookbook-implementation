# VoyageAI Embeddings Integration

A comprehensive production-ready implementation of VoyageAI embeddings for the Anthropic Cookbook, featuring advanced text embedding generation, semantic search, clustering, and cross-lingual support.

## 🚀 Features

### Core Functionality
- **Multi-Model Support**: Support for multiple VoyageAI embedding models
- **Batch Processing**: Efficient batch processing with configurable rate limiting
- **Smart Caching**: Memory and disk-based caching with persistence
- **Error Handling**: Robust retry mechanisms and error recovery

### Advanced Capabilities
- **Semantic Search**: High-performance similarity search and ranking
- **Clustering**: K-means clustering with visualization support
- **Dimension Reduction**: PCA and t-SNE for embedding visualization
- **Cross-lingual Support**: Multi-language embedding and similarity analysis
- **Text Preprocessing**: Intelligent tokenization and text normalization

### Analysis & Visualization
- **Similarity Analysis**: Comprehensive embedding distribution analysis
- **Visualization Tools**: 2D/3D embedding plots with clustering overlays
- **Persistence**: Save/load embeddings in multiple formats (NPZ, Pickle)
- **Performance Metrics**: Detailed analytics and comparison tools

## 📦 Installation

### Requirements

```bash
pip install -r requirements_voyageai.txt
```

### Core Dependencies
- `numpy>=1.21.0` - Numerical computing
- `pandas>=1.3.0` - Data manipulation
- `scikit-learn>=1.0.0` - Machine learning utilities
- `matplotlib>=3.4.0` - Visualization
- `seaborn>=0.11.0` - Statistical visualization
- `pytest>=6.0.0` - Testing framework
- `pytest-asyncio>=0.21.0` - Async testing support

## 🔧 Quick Start

### Basic Usage

```python
import asyncio
from voyageai_embeddings import VoyageAIEmbeddings

async def basic_example():
    # Initialize with mock client (for testing)
    embedder = VoyageAIEmbeddings(use_mock=True)
    
    # Generate embeddings
    texts = [
        "Machine learning revolutionizes data analysis",
        "Climate change affects global weather patterns",
        "Python is excellent for AI development"
    ]
    
    result = await embedder.embed_texts(texts)
    print(f"Generated embeddings: {result.embeddings.shape}")
    
    # Compute similarities
    similarities = embedder.compute_similarity(result.embeddings)
    print(f"Similarity matrix: {similarities.shape}")

# Run example
asyncio.run(basic_example())
```

### Production Usage with Real API

```python
from voyageai_embeddings import VoyageAIEmbeddings, EmbeddingConfig

# Configure for production
config = EmbeddingConfig(
    model="voyage-large-2",
    batch_size=32,
    cache_dir="./embeddings_cache",
    rate_limit_delay=0.1
)

# Initialize with real API key
embedder = VoyageAIEmbeddings(
    api_key="your-voyage-api-key",
    config=config
)
```

## 📊 Core Classes

### VoyageAIEmbeddings

Main class for embedding generation and manipulation.

```python
class VoyageAIEmbeddings:
    def __init__(
        self,
        api_key: Optional[str] = None,
        config: Optional[EmbeddingConfig] = None,
        use_mock: bool = False
    )
    
    async def embed_texts(
        self,
        texts: Union[str, List[str]],
        model: Optional[str] = None,
        input_type: Optional[str] = None,
        use_cache: bool = True
    ) -> EmbeddingResult
    
    def compute_similarity(
        self,
        embeddings1: np.ndarray,
        embeddings2: Optional[np.ndarray] = None
    ) -> np.ndarray
    
    def find_similar(
        self,
        query_embedding: np.ndarray,
        corpus_embeddings: np.ndarray,
        corpus_texts: List[str],
        top_k: int = 5
    ) -> List[Tuple[str, float]]
```

### SemanticSearch

High-performance semantic search implementation.

```python
class SemanticSearch:
    async def index_documents(
        self,
        documents: List[str],
        metadata: Optional[List[Dict[str, Any]]] = None
    )
    
    async def search(
        self,
        query: str,
        top_k: int = 5,
        threshold: float = 0.0
    ) -> List[Dict[str, Any]]
```

### CrossLingualEmbeddings

Cross-lingual embedding utilities.

```python
class CrossLingualEmbeddings:
    async def embed_multilingual(
        self,
        texts: Dict[str, List[str]]
    ) -> Dict[str, EmbeddingResult]
    
    def find_cross_lingual_similarities(
        self,
        embeddings1: np.ndarray,
        embeddings2: np.ndarray,
        texts1: List[str],
        texts2: List[str],
        top_k: int = 5
    ) -> List[Tuple[str, str, float]]
```

## 🔍 Advanced Examples

### Semantic Search System

```python
import asyncio
from voyageai_embeddings import VoyageAIEmbeddings, SemanticSearch

async def build_search_system():
    embedder = VoyageAIEmbeddings(use_mock=True)
    search = SemanticSearch(embedder)
    
    # Index knowledge base
    documents = [
        "Python is a versatile programming language",
        "Machine learning enables predictive analytics",
        "Data science combines statistics and computing",
        "AI systems can process natural language"
    ]
    
    await search.index_documents(documents)
    
    # Search for relevant documents
    results = await search.search("programming languages", top_k=3)
    
    for result in results:
        print(f"Score: {result['score']:.3f}")
        print(f"Text: {result['text']}")
        print("---")

asyncio.run(build_search_system())
```

### Clustering and Visualization

```python
import matplotlib.pyplot as plt
from voyageai_embeddings import VoyageAIEmbeddings

async def cluster_and_visualize():
    embedder = VoyageAIEmbeddings(use_mock=True)
    
    # Mixed topic texts
    texts = [
        "Machine learning algorithms",
        "Weather prediction models",
        "Deep neural networks",
        "Climate change analysis",
        "Computer vision systems",
        "Atmospheric data processing"
    ]
    
    result = await embedder.embed_texts(texts)
    
    # Perform clustering
    labels, _ = embedder.cluster_embeddings(result.embeddings, n_clusters=2)
    
    # Visualize embeddings with clusters
    embedder.visualize_embeddings(
        result.embeddings,
        texts,
        labels=labels,
        title="Text Embeddings Clustering",
        method="pca"
    )

asyncio.run(cluster_and_visualize())
```

### Cross-lingual Analysis

```python
from voyageai_embeddings import VoyageAIEmbeddings, CrossLingualEmbeddings

async def cross_lingual_analysis():
    embedder = VoyageAIEmbeddings(use_mock=True)
    cross_lingual = CrossLingualEmbeddings(embedder)
    
    # Multilingual texts
    texts = {
        "english": ["Hello world", "Machine learning"],
        "spanish": ["Hola mundo", "Aprendizaje automático"],
        "french": ["Bonjour monde", "Apprentissage automatique"]
    }
    
    # Generate embeddings
    results = await cross_lingual.embed_multilingual(texts)
    
    # Find similarities across languages
    similarities = cross_lingual.find_cross_lingual_similarities(
        results["english"].embeddings,
        results["spanish"].embeddings,
        texts["english"],
        texts["spanish"],
        top_k=2
    )
    
    for en_text, es_text, score in similarities:
        print(f"EN: {en_text} ↔ ES: {es_text} (Score: {score:.3f})")

asyncio.run(cross_lingual_analysis())
```

### Caching and Persistence

```python
from voyageai_embeddings import (
    VoyageAIEmbeddings, 
    EmbeddingConfig,
    save_embeddings,
    load_embeddings
)

async def caching_example():
    # Configure caching
    config = EmbeddingConfig(cache_dir="./cache", batch_size=16)
    embedder = VoyageAIEmbeddings(config=config, use_mock=True)
    
    texts = ["Cached text example", "Another cached text"]
    
    # First call - generates embeddings
    result = await embedder.embed_texts(texts)
    
    # Second call - uses cache (faster)
    cached_result = await embedder.embed_texts(texts)
    
    # Save embeddings to file
    save_embeddings(result, "embeddings.npz", format="npz")
    
    # Load embeddings from file
    loaded_result = load_embeddings("embeddings.npz", format="npz")
    
    print(f"Original: {result.embeddings.shape}")
    print(f"Loaded: {loaded_result.embeddings.shape}")

asyncio.run(caching_example())
```

## 🧪 Testing

The implementation includes comprehensive tests covering all functionality:

### Run Tests

```bash
# Run all tests
python -m pytest test_voyageai_embeddings.py -v

# Run specific test categories
python -m pytest test_voyageai_embeddings.py::TestVoyageAIEmbeddings -v
python -m pytest test_voyageai_embeddings.py::TestSemanticSearch -v
python -m pytest test_voyageai_embeddings.py::TestCrossLingualEmbeddings -v

# Run with coverage
python -m pytest test_voyageai_embeddings.py --cov=voyageai_embeddings
```

### Test Categories

1. **MockVoyageAIClient Tests**: Mock client behavior and deterministic embeddings
2. **TextPreprocessor Tests**: Text cleaning and tokenization
3. **EmbeddingCache Tests**: Memory and disk caching functionality
4. **VoyageAIEmbeddings Tests**: Core embedding generation and similarity
5. **SemanticSearch Tests**: Document indexing and search functionality
6. **CrossLingualEmbeddings Tests**: Multi-language support
7. **EmbeddingAnalyzer Tests**: Distribution analysis and statistics
8. **Utility Function Tests**: Save/load and format handling
9. **Integration Tests**: End-to-end workflow scenarios
10. **Edge Case Tests**: Error handling and boundary conditions

## 📊 Demo Script

Run the comprehensive demo to see all features:

```bash
python demo_voyageai_embeddings.py
```

The demo showcases:
- Basic embedding generation
- Similarity calculations and search
- Clustering with visualization
- Semantic search system
- Cross-lingual embeddings
- Dimension reduction techniques
- Caching mechanisms
- Embedding analysis
- Save/load functionality

## 🔧 Configuration

### EmbeddingConfig Options

```python
@dataclass
class EmbeddingConfig:
    model: str = "voyage-large-2"           # VoyageAI model name
    batch_size: int = 32                    # Batch processing size
    max_retries: int = 3                    # API retry attempts
    retry_delay: float = 1.0                # Retry delay in seconds
    rate_limit_delay: float = 0.1           # Rate limiting delay
    cache_dir: Optional[str] = None         # Cache directory path
    truncate: bool = True                   # Truncate long texts
    input_type: str = "document"            # Input type for embeddings
```

### Supported Models

- `voyage-large-2` - High-performance general-purpose model
- `voyage-code-2` - Optimized for code embeddings
- `voyage-2` - Standard general-purpose model
- `voyage-lite-02-instruct` - Lightweight instruction-following model

### Input Types

- `document` - For general document embeddings
- `query` - For search query embeddings
- `classification` - For classification tasks

## 🚀 Performance Optimization

### Batch Processing

```python
config = EmbeddingConfig(
    batch_size=64,           # Larger batches for better throughput
    rate_limit_delay=0.05,   # Reduce delay for faster processing
    max_retries=5            # More retries for reliability
)
```

### Memory Management

```python
# Enable disk caching for large datasets
config = EmbeddingConfig(
    cache_dir="./large_cache",
    batch_size=16  # Smaller batches to conserve memory
)
```

### Async Processing

```python
import asyncio

async def process_large_dataset(texts_batches):
    embedder = VoyageAIEmbeddings(use_mock=True)
    
    # Process multiple batches concurrently
    tasks = [
        embedder.embed_texts(batch)
        for batch in texts_batches
    ]
    
    results = await asyncio.gather(*tasks)
    return results
```

## 🤝 Integration Examples

### With Langchain

```python
from voyageai_embeddings import VoyageAIEmbeddings

class VoyageAIEmbeddingWrapper:
    def __init__(self, api_key: str):
        self.embedder = VoyageAIEmbeddings(api_key=api_key)
    
    async def embed_documents(self, texts: List[str]) -> List[List[float]]:
        result = await self.embedder.embed_texts(texts, input_type="document")
        return result.embeddings.tolist()
    
    async def embed_query(self, text: str) -> List[float]:
        result = await self.embedder.embed_texts(text, input_type="query")
        return result.embeddings[0].tolist()
```

### With Vector Databases

```python
import asyncio
from voyageai_embeddings import VoyageAIEmbeddings

async def index_to_vector_db(documents: List[str]):
    embedder = VoyageAIEmbeddings(use_mock=True)
    result = await embedder.embed_texts(documents)
    
    # Example integration with a vector database
    for i, (text, embedding) in enumerate(zip(result.texts, result.embeddings)):
        # vector_db.insert(id=i, vector=embedding, text=text)
        pass
```

## 📈 Monitoring and Logging

The implementation includes comprehensive logging:

```python
import logging

# Enable debug logging
logging.getLogger('voyageai_embeddings').setLevel(logging.DEBUG)

# Custom logging configuration
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
```

## 🔒 Security Considerations

- API keys are handled securely without logging
- Input validation for all text inputs
- Error handling prevents information leakage
- Caching respects data privacy requirements

## 🐛 Troubleshooting

### Common Issues

1. **Import Errors**: Ensure all dependencies are installed
2. **API Limits**: Configure appropriate rate limiting
3. **Memory Issues**: Use smaller batch sizes for large datasets
4. **Cache Issues**: Clear cache directory if corrupted

### Debug Mode

```python
import logging
logging.getLogger('voyageai_embeddings').setLevel(logging.DEBUG)

embedder = VoyageAIEmbeddings(use_mock=True)
# Detailed logging will show processing steps
```

## 📝 License

This implementation is part of the Anthropic Cookbook and follows the same licensing terms.

## 🤖 Mock Client for Testing

The implementation includes a sophisticated mock client that:
- Generates deterministic embeddings based on text content
- Simulates API delays and behavior
- Tracks API calls for testing
- Produces normalized unit vectors
- Supports all VoyageAI API parameters

Perfect for development and testing without API costs.

## 🎯 Use Cases

- **Document Similarity**: Find similar documents in large corpora
- **Semantic Search**: Build intelligent search systems
- **Content Clustering**: Automatically group related content
- **Cross-lingual Analysis**: Compare texts across languages
- **Recommendation Systems**: Content-based recommendations
- **Data Deduplication**: Identify duplicate or similar content
- **Knowledge Base Construction**: Organize information by similarity

This implementation provides a robust foundation for any text embedding application using VoyageAI's powerful models.