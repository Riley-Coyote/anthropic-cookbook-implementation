"""
VoyageAI Embeddings Integration

A comprehensive implementation for text embedding generation using VoyageAI,
including support for multiple models, batch processing, similarity search,
clustering, and various embedding utilities.

Features:
- Multiple VoyageAI embedding models
- Batch processing with rate limiting
- Dimension reduction (PCA, t-SNE)
- Similarity search and clustering
- Cross-lingual embeddings
- Embedding caching and persistence
- Semantic search implementation
- Text preprocessing and tokenization
- Cosine similarity calculations
- Embedding visualization
- Mock client for testing

Author: Anthropic Cookbook Implementation
"""

import asyncio
import json
import logging
import pickle
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt
import seaborn as sns

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@dataclass
class EmbeddingConfig:
    """Configuration for VoyageAI embeddings."""
    model: str = "voyage-large-2"
    batch_size: int = 32
    max_retries: int = 3
    retry_delay: float = 1.0
    rate_limit_delay: float = 0.1
    cache_dir: Optional[str] = None
    truncate: bool = True
    input_type: str = "document"  # "document", "query", "classification"


@dataclass
class EmbeddingResult:
    """Result container for embeddings."""
    embeddings: np.ndarray
    texts: List[str]
    model: str
    dimensions: int
    metadata: Dict[str, Any] = field(default_factory=dict)


class VoyageAIClient(ABC):
    """Abstract base class for VoyageAI client."""
    
    @abstractmethod
    async def embed(
        self,
        texts: List[str],
        model: str = "voyage-large-2",
        input_type: str = "document"
    ) -> List[List[float]]:
        """Generate embeddings for texts."""
        pass


class MockVoyageAIClient(VoyageAIClient):
    """Mock VoyageAI client for testing."""
    
    def __init__(self, embedding_dim: int = 1024):
        self.embedding_dim = embedding_dim
        self.call_count = 0
        self.last_request = None
        
    async def embed(
        self,
        texts: List[str],
        model: str = "voyage-large-2",
        input_type: str = "document"
    ) -> List[List[float]]:
        """Generate mock embeddings."""
        self.call_count += 1
        self.last_request = {
            "texts": texts,
            "model": model,
            "input_type": input_type
        }
        
        # Simulate processing time
        await asyncio.sleep(0.01)
        
        # Generate deterministic mock embeddings based on text content
        embeddings = []
        for text in texts:
            # Create a pseudo-random but deterministic embedding
            np.random.seed(hash(text) % 2**32)
            embedding = np.random.normal(0, 1, self.embedding_dim)
            # Normalize to unit vector
            embedding = embedding / np.linalg.norm(embedding)
            embeddings.append(embedding.tolist())
            
        return embeddings


class RealVoyageAIClient(VoyageAIClient):
    """Real VoyageAI client implementation."""
    
    def __init__(self, api_key: str):
        self.api_key = api_key
        # In a real implementation, you would import and initialize the actual client
        # import voyageai
        # self.client = voyageai.Client(api_key=api_key)
        raise NotImplementedError("Real VoyageAI client requires voyageai package")
    
    async def embed(
        self,
        texts: List[str],
        model: str = "voyage-large-2",
        input_type: str = "document"
    ) -> List[List[float]]:
        """Generate embeddings using real VoyageAI API."""
        # Real implementation would call the VoyageAI API
        # result = await self.client.embed(texts, model=model, input_type=input_type)
        # return result.embeddings
        raise NotImplementedError("Real VoyageAI client not implemented")


class TextPreprocessor:
    """Text preprocessing utilities."""
    
    def __init__(self, max_tokens: int = 8192):
        self.max_tokens = max_tokens
    
    def preprocess(self, text: str) -> str:
        """Preprocess text for embedding."""
        # Basic preprocessing
        text = text.strip()
        text = ' '.join(text.split())  # Normalize whitespace
        
        # Truncate if necessary (rough token estimation)
        if len(text.split()) > self.max_tokens:
            text = ' '.join(text.split()[:self.max_tokens])
            
        return text
    
    def batch_preprocess(self, texts: List[str]) -> List[str]:
        """Preprocess a batch of texts."""
        return [self.preprocess(text) for text in texts]


class EmbeddingCache:
    """Cache for storing embeddings."""
    
    def __init__(self, cache_dir: Optional[str] = None):
        self.cache_dir = Path(cache_dir) if cache_dir else None
        self.memory_cache = {}
        
        if self.cache_dir:
            self.cache_dir.mkdir(parents=True, exist_ok=True)
    
    def _get_cache_key(self, text: str, model: str, input_type: str) -> str:
        """Generate cache key for text and model."""
        import hashlib
        content = f"{text}|{model}|{input_type}"
        return hashlib.md5(content.encode()).hexdigest()
    
    def get(self, text: str, model: str, input_type: str) -> Optional[np.ndarray]:
        """Get embedding from cache."""
        key = self._get_cache_key(text, model, input_type)
        
        # Check memory cache first
        if key in self.memory_cache:
            return self.memory_cache[key]
        
        # Check disk cache
        if self.cache_dir:
            cache_file = self.cache_dir / f"{key}.pkl"
            if cache_file.exists():
                try:
                    with open(cache_file, 'rb') as f:
                        embedding = pickle.load(f)
                    self.memory_cache[key] = embedding
                    return embedding
                except Exception as e:
                    logger.warning(f"Failed to load cache file {cache_file}: {e}")
        
        return None
    
    def set(self, text: str, model: str, input_type: str, embedding: np.ndarray):
        """Store embedding in cache."""
        key = self._get_cache_key(text, model, input_type)
        
        # Store in memory cache
        self.memory_cache[key] = embedding
        
        # Store in disk cache
        if self.cache_dir:
            cache_file = self.cache_dir / f"{key}.pkl"
            try:
                with open(cache_file, 'wb') as f:
                    pickle.dump(embedding, f)
            except Exception as e:
                logger.warning(f"Failed to save cache file {cache_file}: {e}")


class VoyageAIEmbeddings:
    """Main VoyageAI embeddings class."""
    
    def __init__(
        self,
        api_key: Optional[str] = None,
        config: Optional[EmbeddingConfig] = None,
        use_mock: bool = False
    ):
        self.config = config or EmbeddingConfig()
        self.preprocessor = TextPreprocessor()
        self.cache = EmbeddingCache(self.config.cache_dir)
        
        # Initialize client
        if use_mock or api_key is None:
            self.client = MockVoyageAIClient()
        else:
            self.client = RealVoyageAIClient(api_key)
    
    async def embed_texts(
        self,
        texts: Union[str, List[str]],
        model: Optional[str] = None,
        input_type: Optional[str] = None,
        use_cache: bool = True
    ) -> EmbeddingResult:
        """Generate embeddings for texts."""
        if isinstance(texts, str):
            texts = [texts]
        
        model = model or self.config.model
        input_type = input_type or self.config.input_type
        
        # Preprocess texts
        processed_texts = self.preprocessor.batch_preprocess(texts)
        
        # Check cache for each text
        embeddings = []
        texts_to_embed = []
        indices_to_embed = []
        
        if use_cache:
            for i, text in enumerate(processed_texts):
                cached_embedding = self.cache.get(text, model, input_type)
                if cached_embedding is not None:
                    embeddings.append(cached_embedding)
                else:
                    embeddings.append(None)
                    texts_to_embed.append(text)
                    indices_to_embed.append(i)
        else:
            texts_to_embed = processed_texts
            indices_to_embed = list(range(len(processed_texts)))
            embeddings = [None] * len(processed_texts)
        
        # Generate embeddings for uncached texts
        if texts_to_embed:
            new_embeddings = await self._batch_embed(
                texts_to_embed, model, input_type
            )
            
            # Store new embeddings in cache and result
            for i, (idx, embedding) in enumerate(zip(indices_to_embed, new_embeddings)):
                embedding_array = np.array(embedding)
                embeddings[idx] = embedding_array
                
                if use_cache:
                    self.cache.set(texts_to_embed[i], model, input_type, embedding_array)
        
        # Convert to numpy array
        embeddings_array = np.vstack(embeddings)
        
        return EmbeddingResult(
            embeddings=embeddings_array,
            texts=texts,
            model=model,
            dimensions=embeddings_array.shape[1],
            metadata={
                "input_type": input_type,
                "processed_texts": processed_texts
            }
        )
    
    async def _batch_embed(
        self,
        texts: List[str],
        model: str,
        input_type: str
    ) -> List[List[float]]:
        """Embed texts in batches with rate limiting."""
        all_embeddings = []
        
        for i in range(0, len(texts), self.config.batch_size):
            batch = texts[i:i + self.config.batch_size]
            
            # Retry logic
            for attempt in range(self.config.max_retries):
                try:
                    batch_embeddings = await self.client.embed(
                        batch, model=model, input_type=input_type
                    )
                    all_embeddings.extend(batch_embeddings)
                    break
                except Exception as e:
                    if attempt == self.config.max_retries - 1:
                        raise e
                    logger.warning(f"Attempt {attempt + 1} failed: {e}")
                    await asyncio.sleep(self.config.retry_delay * (2 ** attempt))
            
            # Rate limiting
            if i + self.config.batch_size < len(texts):
                await asyncio.sleep(self.config.rate_limit_delay)
        
        return all_embeddings
    
    def compute_similarity(
        self,
        embeddings1: np.ndarray,
        embeddings2: Optional[np.ndarray] = None
    ) -> np.ndarray:
        """Compute cosine similarity between embeddings."""
        if embeddings2 is None:
            embeddings2 = embeddings1
        
        return cosine_similarity(embeddings1, embeddings2)
    
    def find_similar(
        self,
        query_embedding: np.ndarray,
        corpus_embeddings: np.ndarray,
        corpus_texts: List[str],
        top_k: int = 5
    ) -> List[Tuple[str, float]]:
        """Find most similar texts to query."""
        if query_embedding.ndim == 1:
            query_embedding = query_embedding.reshape(1, -1)
        
        similarities = cosine_similarity(query_embedding, corpus_embeddings)[0]
        top_indices = np.argsort(similarities)[::-1][:top_k]
        
        return [
            (corpus_texts[i], similarities[i])
            for i in top_indices
        ]
    
    def cluster_embeddings(
        self,
        embeddings: np.ndarray,
        n_clusters: int = 5,
        random_state: int = 42
    ) -> Tuple[np.ndarray, KMeans]:
        """Cluster embeddings using K-means."""
        kmeans = KMeans(n_clusters=n_clusters, random_state=random_state)
        cluster_labels = kmeans.fit_predict(embeddings)
        
        return cluster_labels, kmeans
    
    def reduce_dimensions(
        self,
        embeddings: np.ndarray,
        method: str = "pca",
        n_components: int = 2,
        random_state: int = 42
    ) -> np.ndarray:
        """Reduce embedding dimensions for visualization."""
        if method.lower() == "pca":
            reducer = PCA(n_components=n_components, random_state=random_state)
        elif method.lower() == "tsne":
            reducer = TSNE(n_components=n_components, random_state=random_state)
        else:
            raise ValueError(f"Unknown method: {method}")
        
        return reducer.fit_transform(embeddings)
    
    def visualize_embeddings(
        self,
        embeddings: np.ndarray,
        texts: List[str],
        labels: Optional[np.ndarray] = None,
        method: str = "pca",
        title: str = "Embedding Visualization",
        save_path: Optional[str] = None
    ):
        """Visualize embeddings in 2D space."""
        # Reduce dimensions
        reduced_embeddings = self.reduce_dimensions(embeddings, method=method)
        
        # Create plot
        plt.figure(figsize=(12, 8))
        
        if labels is not None:
            # Color by labels
            unique_labels = np.unique(labels)
            colors = plt.cm.Set3(np.linspace(0, 1, len(unique_labels)))
            
            for i, label in enumerate(unique_labels):
                mask = labels == label
                plt.scatter(
                    reduced_embeddings[mask, 0],
                    reduced_embeddings[mask, 1],
                    c=[colors[i]],
                    label=f"Cluster {label}",
                    alpha=0.7
                )
            plt.legend()
        else:
            plt.scatter(
                reduced_embeddings[:, 0],
                reduced_embeddings[:, 1],
                alpha=0.7
            )
        
        # Add text annotations for a subset of points
        if len(texts) <= 20:
            for i, text in enumerate(texts):
                plt.annotate(
                    text[:30] + "..." if len(text) > 30 else text,
                    (reduced_embeddings[i, 0], reduced_embeddings[i, 1]),
                    xytext=(5, 5),
                    textcoords='offset points',
                    fontsize=8,
                    alpha=0.7
                )
        
        plt.title(title)
        plt.xlabel(f"{method.upper()} Component 1")
        plt.ylabel(f"{method.upper()} Component 2")
        plt.grid(True, alpha=0.3)
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
        plt.show()


class SemanticSearch:
    """Semantic search implementation using VoyageAI embeddings."""
    
    def __init__(self, voyage_embeddings: VoyageAIEmbeddings):
        self.voyage_embeddings = voyage_embeddings
        self.corpus_embeddings = None
        self.corpus_texts = None
        self.corpus_metadata = None
    
    async def index_documents(
        self,
        documents: List[str],
        metadata: Optional[List[Dict[str, Any]]] = None
    ):
        """Index documents for search."""
        logger.info(f"Indexing {len(documents)} documents...")
        
        result = await self.voyage_embeddings.embed_texts(
            documents, input_type="document"
        )
        
        self.corpus_embeddings = result.embeddings
        self.corpus_texts = documents
        self.corpus_metadata = metadata or [{} for _ in documents]
        
        logger.info("Indexing completed.")
    
    async def search(
        self,
        query: str,
        top_k: int = 5,
        threshold: float = 0.0
    ) -> List[Dict[str, Any]]:
        """Search for similar documents."""
        if self.corpus_embeddings is None:
            raise ValueError("No documents indexed. Call index_documents() first.")
        
        # Embed query
        query_result = await self.voyage_embeddings.embed_texts(
            query, input_type="query"
        )
        query_embedding = query_result.embeddings[0]
        
        # Find similar documents
        similar_results = self.voyage_embeddings.find_similar(
            query_embedding,
            self.corpus_embeddings,
            self.corpus_texts,
            top_k=top_k
        )
        
        # Format results with metadata
        results = []
        for i, (text, score) in enumerate(similar_results):
            if score >= threshold:
                doc_index = self.corpus_texts.index(text)
                results.append({
                    "text": text,
                    "score": float(score),
                    "rank": i + 1,
                    "metadata": self.corpus_metadata[doc_index]
                })
        
        return results


class CrossLingualEmbeddings:
    """Cross-lingual embedding utilities."""
    
    def __init__(self, voyage_embeddings: VoyageAIEmbeddings):
        self.voyage_embeddings = voyage_embeddings
    
    async def embed_multilingual(
        self,
        texts: Dict[str, List[str]]
    ) -> Dict[str, EmbeddingResult]:
        """Embed texts in multiple languages."""
        results = {}
        
        for language, lang_texts in texts.items():
            logger.info(f"Embedding {len(lang_texts)} texts in {language}")
            result = await self.voyage_embeddings.embed_texts(lang_texts)
            results[language] = result
        
        return results
    
    def find_cross_lingual_similarities(
        self,
        embeddings1: np.ndarray,
        embeddings2: np.ndarray,
        texts1: List[str],
        texts2: List[str],
        top_k: int = 5
    ) -> List[Tuple[str, str, float]]:
        """Find cross-lingual similarities between two sets of embeddings."""
        similarities = cosine_similarity(embeddings1, embeddings2)
        
        results = []
        for i in range(len(texts1)):
            top_indices = np.argsort(similarities[i])[::-1][:top_k]
            for j in top_indices:
                results.append((
                    texts1[i],
                    texts2[j],
                    similarities[i, j]
                ))
        
        # Sort by similarity score
        results.sort(key=lambda x: x[2], reverse=True)
        
        return results[:top_k * len(texts1)]


class EmbeddingAnalyzer:
    """Analyze and compare embeddings."""
    
    def __init__(self, voyage_embeddings: VoyageAIEmbeddings):
        self.voyage_embeddings = voyage_embeddings
    
    def analyze_embedding_distribution(
        self,
        embeddings: np.ndarray,
        texts: List[str]
    ) -> Dict[str, Any]:
        """Analyze the distribution of embeddings."""
        # Basic statistics
        stats = {
            "shape": embeddings.shape,
            "mean": np.mean(embeddings, axis=0),
            "std": np.std(embeddings, axis=0),
            "min": np.min(embeddings, axis=0),
            "max": np.max(embeddings, axis=0),
        }
        
        # Pairwise similarities
        similarities = cosine_similarity(embeddings)
        np.fill_diagonal(similarities, 0)  # Remove self-similarities
        
        stats.update({
            "avg_similarity": np.mean(similarities),
            "std_similarity": np.std(similarities),
            "max_similarity": np.max(similarities),
            "min_similarity": np.min(similarities),
        })
        
        # Most and least similar pairs
        similarity_pairs = []
        for i in range(len(texts)):
            for j in range(i + 1, len(texts)):
                similarity_pairs.append((
                    texts[i], texts[j], similarities[i, j]
                ))
        
        similarity_pairs.sort(key=lambda x: x[2], reverse=True)
        
        stats.update({
            "most_similar_pairs": similarity_pairs[:5],
            "least_similar_pairs": similarity_pairs[-5:],
        })
        
        return stats
    
    def compare_models(
        self,
        texts: List[str],
        models: List[str]
    ) -> Dict[str, Any]:
        """Compare embeddings from different models."""
        # This would require implementing multiple model support
        # For now, return a placeholder
        return {
            "comparison": "Model comparison not implemented",
            "models": models,
            "text_count": len(texts)
        }


# Utility functions
def save_embeddings(
    embedding_result: EmbeddingResult,
    filepath: str,
    format: str = "npz"
):
    """Save embeddings to file."""
    if format == "npz":
        np.savez(
            filepath,
            embeddings=embedding_result.embeddings,
            texts=embedding_result.texts,
            model=embedding_result.model,
            dimensions=embedding_result.dimensions,
            metadata=embedding_result.metadata
        )
    elif format == "pickle":
        with open(filepath, 'wb') as f:
            pickle.dump(embedding_result, f)
    else:
        raise ValueError(f"Unsupported format: {format}")


def load_embeddings(filepath: str, format: str = "npz") -> EmbeddingResult:
    """Load embeddings from file."""
    if format == "npz":
        data = np.load(filepath, allow_pickle=True)
        return EmbeddingResult(
            embeddings=data['embeddings'],
            texts=data['texts'].tolist(),
            model=str(data['model']),
            dimensions=int(data['dimensions']),
            metadata=data['metadata'].item()
        )
    elif format == "pickle":
        with open(filepath, 'rb') as f:
            return pickle.load(f)
    else:
        raise ValueError(f"Unsupported format: {format}")


# Example usage
async def main():
    """Example usage of VoyageAI embeddings."""
    # Initialize with mock client
    embedder = VoyageAIEmbeddings(use_mock=True)
    
    # Sample texts
    texts = [
        "The quick brown fox jumps over the lazy dog.",
        "Machine learning is a subset of artificial intelligence.",
        "Python is a popular programming language for data science.",
        "The weather is beautiful today with clear blue skies.",
        "Deep learning models require large amounts of training data."
    ]
    
    # Generate embeddings
    result = await embedder.embed_texts(texts)
    print(f"Generated embeddings with shape: {result.embeddings.shape}")
    
    # Compute similarities
    similarities = embedder.compute_similarity(result.embeddings)
    print(f"Similarity matrix shape: {similarities.shape}")
    
    # Find similar texts
    query_embedding = result.embeddings[0]  # Use first text as query
    similar = embedder.find_similar(
        query_embedding,
        result.embeddings[1:],  # Exclude self
        texts[1:],
        top_k=2
    )
    print(f"Most similar to '{texts[0]}': {similar}")
    
    # Cluster embeddings
    labels, kmeans = embedder.cluster_embeddings(result.embeddings, n_clusters=2)
    print(f"Cluster labels: {labels}")
    
    # Semantic search
    search = SemanticSearch(embedder)
    await search.index_documents(texts)
    
    search_results = await search.search("artificial intelligence", top_k=3)
    print(f"Search results: {search_results}")


if __name__ == "__main__":
    asyncio.run(main())