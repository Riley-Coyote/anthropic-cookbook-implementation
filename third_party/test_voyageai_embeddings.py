"""
Comprehensive test suite for VoyageAI Embeddings implementation.

Tests cover all major functionality including:
- Basic embedding generation
- Batch processing
- Caching mechanisms
- Similarity calculations
- Clustering and dimension reduction
- Semantic search
- Cross-lingual embeddings
- Mock client behavior
- Error handling and edge cases
"""

import asyncio
import tempfile
import pytest
import numpy as np
from pathlib import Path
from unittest.mock import Mock, patch

from voyageai_embeddings import (
    VoyageAIEmbeddings,
    EmbeddingConfig,
    EmbeddingResult,
    MockVoyageAIClient,
    TextPreprocessor,
    EmbeddingCache,
    SemanticSearch,
    CrossLingualEmbeddings,
    EmbeddingAnalyzer,
    save_embeddings,
    load_embeddings
)


class TestMockVoyageAIClient:
    """Test the mock VoyageAI client."""
    
    @pytest.mark.asyncio
    async def test_mock_client_basic_functionality(self):
        """Test basic mock client functionality."""
        client = MockVoyageAIClient(embedding_dim=512)
        
        texts = ["Hello world", "Test embedding"]
        embeddings = await client.embed(texts)
        
        assert len(embeddings) == 2
        assert len(embeddings[0]) == 512
        assert len(embeddings[1]) == 512
        assert client.call_count == 1
        assert client.last_request["texts"] == texts
    
    @pytest.mark.asyncio
    async def test_mock_client_deterministic_embeddings(self):
        """Test that mock client generates deterministic embeddings."""
        client = MockVoyageAIClient(embedding_dim=128)
        
        text = "Consistent embedding test"
        embeddings1 = await client.embed([text])
        embeddings2 = await client.embed([text])
        
        np.testing.assert_array_equal(embeddings1[0], embeddings2[0])
    
    @pytest.mark.asyncio
    async def test_mock_client_normalized_embeddings(self):
        """Test that mock embeddings are normalized."""
        client = MockVoyageAIClient(embedding_dim=256)
        
        embeddings = await client.embed(["Test normalization"])
        embedding = np.array(embeddings[0])
        
        # Check if embedding is normalized (unit vector)
        norm = np.linalg.norm(embedding)
        assert abs(norm - 1.0) < 1e-6


class TestTextPreprocessor:
    """Test text preprocessing functionality."""
    
    def test_basic_preprocessing(self):
        """Test basic text preprocessing."""
        preprocessor = TextPreprocessor(max_tokens=10)
        
        text = "  This   is   a   test   with   extra   spaces  "
        processed = preprocessor.preprocess(text)
        
        assert processed == "This is a test with extra spaces"
    
    def test_token_truncation(self):
        """Test token truncation functionality."""
        preprocessor = TextPreprocessor(max_tokens=3)
        
        text = "This is a very long text that should be truncated"
        processed = preprocessor.preprocess(text)
        
        assert processed == "This is a"
    
    def test_batch_preprocessing(self):
        """Test batch preprocessing."""
        preprocessor = TextPreprocessor()
        
        texts = ["  Text one  ", "  Text   two  ", "Text three"]
        processed = preprocessor.batch_preprocess(texts)
        
        assert processed == ["Text one", "Text two", "Text three"]


class TestEmbeddingCache:
    """Test embedding caching functionality."""
    
    def test_memory_cache(self):
        """Test in-memory caching."""
        cache = EmbeddingCache()
        
        text = "Test text"
        model = "voyage-large-2"
        input_type = "document"
        embedding = np.random.rand(100)
        
        # Test cache miss
        result = cache.get(text, model, input_type)
        assert result is None
        
        # Store in cache
        cache.set(text, model, input_type, embedding)
        
        # Test cache hit
        cached_embedding = cache.get(text, model, input_type)
        np.testing.assert_array_equal(cached_embedding, embedding)
    
    def test_disk_cache(self):
        """Test disk-based caching."""
        with tempfile.TemporaryDirectory() as temp_dir:
            cache = EmbeddingCache(cache_dir=temp_dir)
            
            text = "Test disk cache"
            model = "voyage-large-2"
            input_type = "document"
            embedding = np.random.rand(50)
            
            # Store in cache
            cache.set(text, model, input_type, embedding)
            
            # Create new cache instance (clears memory cache)
            new_cache = EmbeddingCache(cache_dir=temp_dir)
            
            # Should load from disk
            cached_embedding = new_cache.get(text, model, input_type)
            np.testing.assert_array_equal(cached_embedding, embedding)


class TestVoyageAIEmbeddings:
    """Test main VoyageAI embeddings functionality."""
    
    @pytest.mark.asyncio
    async def test_single_text_embedding(self):
        """Test embedding a single text."""
        embedder = VoyageAIEmbeddings(use_mock=True)
        
        result = await embedder.embed_texts("Hello, world!")
        
        assert isinstance(result, EmbeddingResult)
        assert result.embeddings.shape[0] == 1
        assert len(result.texts) == 1
        assert result.texts[0] == "Hello, world!"
    
    @pytest.mark.asyncio
    async def test_batch_text_embedding(self):
        """Test embedding multiple texts."""
        embedder = VoyageAIEmbeddings(use_mock=True)
        
        texts = ["Text one", "Text two", "Text three"]
        result = await embedder.embed_texts(texts)
        
        assert result.embeddings.shape[0] == 3
        assert len(result.texts) == 3
        assert result.texts == texts
    
    @pytest.mark.asyncio
    async def test_embedding_with_caching(self):
        """Test that caching works correctly."""
        with tempfile.TemporaryDirectory() as temp_dir:
            config = EmbeddingConfig(cache_dir=temp_dir)
            embedder = VoyageAIEmbeddings(config=config, use_mock=True)
            
            text = "Cacheable text"
            
            # First call - should generate embedding
            result1 = await embedder.embed_texts(text)
            call_count1 = embedder.client.call_count
            
            # Second call - should use cache
            result2 = await embedder.embed_texts(text)
            call_count2 = embedder.client.call_count
            
            # Should have same embeddings but no additional API call
            np.testing.assert_array_equal(result1.embeddings, result2.embeddings)
            assert call_count1 == call_count2
    
    def test_cosine_similarity_calculation(self):
        """Test cosine similarity calculation."""
        embedder = VoyageAIEmbeddings(use_mock=True)
        
        # Create test embeddings
        embeddings = np.array([
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [1.0, 0.0, 0.0]  # Same as first
        ])
        
        similarities = embedder.compute_similarity(embeddings)
        
        # Check shape
        assert similarities.shape == (3, 3)
        
        # Check diagonal (self-similarity should be 1)
        np.testing.assert_array_almost_equal(np.diag(similarities), [1.0, 1.0, 1.0])
        
        # Check specific similarities
        assert abs(similarities[0, 1]) < 1e-10  # Orthogonal vectors
        assert abs(similarities[0, 2] - 1.0) < 1e-10  # Identical vectors
    
    @pytest.mark.asyncio
    async def test_find_similar_texts(self):
        """Test finding similar texts."""
        embedder = VoyageAIEmbeddings(use_mock=True)
        
        # Create embeddings for known similar texts
        texts = [
            "machine learning algorithms",
            "artificial intelligence systems",
            "weather forecast today",
            "deep learning models"
        ]
        
        result = await embedder.embed_texts(texts)
        
        # Find texts similar to first one
        similar = embedder.find_similar(
            result.embeddings[0],
            result.embeddings[1:],
            texts[1:],
            top_k=2
        )
        
        assert len(similar) == 2
        assert all(isinstance(score, float) for _, score in similar)
        assert all(isinstance(text, str) for text, _ in similar)
    
    def test_clustering_embeddings(self):
        """Test clustering functionality."""
        embedder = VoyageAIEmbeddings(use_mock=True)
        
        # Create sample embeddings
        embeddings = np.random.rand(10, 50)
        
        labels, kmeans = embedder.cluster_embeddings(embeddings, n_clusters=3)
        
        assert len(labels) == 10
        assert len(np.unique(labels)) <= 3  # Should have at most 3 clusters
        assert hasattr(kmeans, 'cluster_centers_')
    
    def test_dimension_reduction(self):
        """Test dimension reduction methods."""
        embedder = VoyageAIEmbeddings(use_mock=True)
        
        # Create high-dimensional embeddings
        embeddings = np.random.rand(20, 100)
        
        # Test PCA
        reduced_pca = embedder.reduce_dimensions(embeddings, method="pca", n_components=2)
        assert reduced_pca.shape == (20, 2)
        
        # Test t-SNE
        reduced_tsne = embedder.reduce_dimensions(embeddings, method="tsne", n_components=2)
        assert reduced_tsne.shape == (20, 2)
    
    def test_dimension_reduction_invalid_method(self):
        """Test dimension reduction with invalid method."""
        embedder = VoyageAIEmbeddings(use_mock=True)
        
        embeddings = np.random.rand(10, 50)
        
        with pytest.raises(ValueError):
            embedder.reduce_dimensions(embeddings, method="invalid")


class TestSemanticSearch:
    """Test semantic search functionality."""
    
    @pytest.mark.asyncio
    async def test_document_indexing(self):
        """Test document indexing."""
        embedder = VoyageAIEmbeddings(use_mock=True)
        search = SemanticSearch(embedder)
        
        documents = [
            "Artificial intelligence and machine learning",
            "Weather patterns and climate change",
            "Programming languages and software development"
        ]
        
        await search.index_documents(documents)
        
        assert search.corpus_embeddings is not None
        assert search.corpus_embeddings.shape[0] == 3
        assert search.corpus_texts == documents
        assert len(search.corpus_metadata) == 3
    
    @pytest.mark.asyncio
    async def test_search_functionality(self):
        """Test search functionality."""
        embedder = VoyageAIEmbeddings(use_mock=True)
        search = SemanticSearch(embedder)
        
        documents = [
            "Machine learning algorithms for data analysis",
            "Weather forecast for tomorrow",
            "Deep learning neural networks",
            "Climate change impacts on agriculture"
        ]
        
        await search.index_documents(documents)
        
        results = await search.search("artificial intelligence", top_k=2)
        
        assert len(results) <= 2
        assert all("text" in result for result in results)
        assert all("score" in result for result in results)
        assert all("rank" in result for result in results)
    
    @pytest.mark.asyncio
    async def test_search_with_threshold(self):
        """Test search with similarity threshold."""
        embedder = VoyageAIEmbeddings(use_mock=True)
        search = SemanticSearch(embedder)
        
        documents = ["Test document one", "Test document two"]
        await search.index_documents(documents)
        
        results = await search.search("query", top_k=5, threshold=0.9)
        
        # With high threshold, might get fewer results
        assert all(result["score"] >= 0.9 for result in results)
    
    @pytest.mark.asyncio
    async def test_search_without_indexing(self):
        """Test search without indexing documents first."""
        embedder = VoyageAIEmbeddings(use_mock=True)
        search = SemanticSearch(embedder)
        
        with pytest.raises(ValueError):
            await search.search("query")


class TestCrossLingualEmbeddings:
    """Test cross-lingual embedding functionality."""
    
    @pytest.mark.asyncio
    async def test_multilingual_embedding(self):
        """Test embedding texts in multiple languages."""
        embedder = VoyageAIEmbeddings(use_mock=True)
        cross_lingual = CrossLingualEmbeddings(embedder)
        
        texts = {
            "english": ["Hello world", "Machine learning"],
            "spanish": ["Hola mundo", "Aprendizaje automático"],
            "french": ["Bonjour le monde", "Apprentissage automatique"]
        }
        
        results = await cross_lingual.embed_multilingual(texts)
        
        assert len(results) == 3
        assert "english" in results
        assert "spanish" in results
        assert "french" in results
        
        for lang, result in results.items():
            assert isinstance(result, EmbeddingResult)
            assert result.embeddings.shape[0] == 2  # 2 texts per language
    
    def test_cross_lingual_similarity_search(self):
        """Test cross-lingual similarity search."""
        embedder = VoyageAIEmbeddings(use_mock=True)
        cross_lingual = CrossLingualEmbeddings(embedder)
        
        # Create sample embeddings
        embeddings1 = np.random.rand(3, 50)
        embeddings2 = np.random.rand(2, 50)
        texts1 = ["Text A", "Text B", "Text C"]
        texts2 = ["Texto X", "Texto Y"]
        
        similarities = cross_lingual.find_cross_lingual_similarities(
            embeddings1, embeddings2, texts1, texts2, top_k=2
        )
        
        assert len(similarities) <= 6  # 3 * 2
        assert all(len(item) == 3 for item in similarities)  # (text1, text2, score)


class TestEmbeddingAnalyzer:
    """Test embedding analysis functionality."""
    
    def test_embedding_distribution_analysis(self):
        """Test embedding distribution analysis."""
        embedder = VoyageAIEmbeddings(use_mock=True)
        analyzer = EmbeddingAnalyzer(embedder)
        
        embeddings = np.random.rand(5, 10)
        texts = ["Text 1", "Text 2", "Text 3", "Text 4", "Text 5"]
        
        stats = analyzer.analyze_embedding_distribution(embeddings, texts)
        
        assert "shape" in stats
        assert "mean" in stats
        assert "std" in stats
        assert "avg_similarity" in stats
        assert "most_similar_pairs" in stats
        assert "least_similar_pairs" in stats
        
        assert stats["shape"] == (5, 10)
        assert len(stats["most_similar_pairs"]) <= 5
        assert len(stats["least_similar_pairs"]) <= 5
    
    def test_model_comparison_placeholder(self):
        """Test model comparison functionality (placeholder)."""
        embedder = VoyageAIEmbeddings(use_mock=True)
        analyzer = EmbeddingAnalyzer(embedder)
        
        texts = ["Test text 1", "Test text 2"]
        models = ["voyage-large-2", "voyage-code-2"]
        
        comparison = analyzer.compare_models(texts, models)
        
        assert "comparison" in comparison
        assert "models" in comparison
        assert "text_count" in comparison


class TestUtilityFunctions:
    """Test utility functions."""
    
    @pytest.mark.asyncio
    async def test_save_and_load_embeddings_npz(self):
        """Test saving and loading embeddings in NPZ format."""
        embedder = VoyageAIEmbeddings(use_mock=True)
        
        texts = ["Test text 1", "Test text 2"]
        result = await embedder.embed_texts(texts)
        
        with tempfile.NamedTemporaryFile(suffix=".npz", delete=False) as temp_file:
            temp_path = temp_file.name
        
        try:
            # Save embeddings
            save_embeddings(result, temp_path, format="npz")
            
            # Load embeddings
            loaded_result = load_embeddings(temp_path, format="npz")
            
            # Compare
            np.testing.assert_array_equal(result.embeddings, loaded_result.embeddings)
            assert result.texts == loaded_result.texts
            assert result.model == loaded_result.model
            assert result.dimensions == loaded_result.dimensions
        finally:
            Path(temp_path).unlink()
    
    @pytest.mark.asyncio
    async def test_save_and_load_embeddings_pickle(self):
        """Test saving and loading embeddings in pickle format."""
        embedder = VoyageAIEmbeddings(use_mock=True)
        
        texts = ["Test text A", "Test text B"]
        result = await embedder.embed_texts(texts)
        
        with tempfile.NamedTemporaryFile(suffix=".pkl", delete=False) as temp_file:
            temp_path = temp_file.name
        
        try:
            # Save embeddings
            save_embeddings(result, temp_path, format="pickle")
            
            # Load embeddings
            loaded_result = load_embeddings(temp_path, format="pickle")
            
            # Compare
            np.testing.assert_array_equal(result.embeddings, loaded_result.embeddings)
            assert result.texts == loaded_result.texts
            assert result.model == loaded_result.model
            assert result.dimensions == loaded_result.dimensions
        finally:
            Path(temp_path).unlink()
    
    def test_save_load_invalid_format(self):
        """Test saving/loading with invalid format."""
        embedder = VoyageAIEmbeddings(use_mock=True)
        
        # Create a dummy result
        result = EmbeddingResult(
            embeddings=np.random.rand(2, 10),
            texts=["Text 1", "Text 2"],
            model="test-model",
            dimensions=10
        )
        
        with pytest.raises(ValueError):
            save_embeddings(result, "test.txt", format="invalid")
        
        with pytest.raises(ValueError):
            load_embeddings("test.txt", format="invalid")


class TestIntegrationScenarios:
    """Test integration scenarios combining multiple components."""
    
    @pytest.mark.asyncio
    async def test_full_workflow_scenario(self):
        """Test a complete workflow scenario."""
        # Initialize components
        config = EmbeddingConfig(batch_size=2)
        embedder = VoyageAIEmbeddings(config=config, use_mock=True)
        search = SemanticSearch(embedder)
        
        # Sample documents
        documents = [
            "Introduction to machine learning and artificial intelligence",
            "Climate change and environmental sustainability",
            "Python programming for data science applications",
            "Weather patterns and meteorological predictions",
            "Deep learning architectures and neural networks"
        ]
        
        # Index documents
        await search.index_documents(documents)
        
        # Perform searches
        ml_results = await search.search("machine learning", top_k=3)
        weather_results = await search.search("weather", top_k=2)
        
        # Verify results
        assert len(ml_results) <= 3
        assert len(weather_results) <= 2
        assert all("score" in result for result in ml_results)
        assert all("score" in result for result in weather_results)
    
    @pytest.mark.asyncio
    async def test_clustering_and_visualization_workflow(self):
        """Test clustering and visualization workflow."""
        embedder = VoyageAIEmbeddings(use_mock=True)
        
        texts = [
            "Machine learning algorithms",
            "Weather forecast systems",
            "Deep learning models",
            "Climate change data",
            "Neural network architectures",
            "Meteorological predictions"
        ]
        
        # Generate embeddings
        result = await embedder.embed_texts(texts)
        
        # Perform clustering
        labels, kmeans = embedder.cluster_embeddings(result.embeddings, n_clusters=2)
        
        # Reduce dimensions
        reduced_embeddings = embedder.reduce_dimensions(result.embeddings, method="pca")
        
        # Verify results
        assert len(labels) == len(texts)
        assert reduced_embeddings.shape == (len(texts), 2)
        assert len(np.unique(labels)) <= 2


class TestEdgeCases:
    """Test edge cases and error handling."""
    
    @pytest.mark.asyncio
    async def test_empty_text_list(self):
        """Test embedding empty text list."""
        embedder = VoyageAIEmbeddings(use_mock=True)
        
        result = await embedder.embed_texts([])
        
        assert result.embeddings.shape[0] == 0
        assert len(result.texts) == 0
    
    @pytest.mark.asyncio
    async def test_very_long_text(self):
        """Test embedding very long text."""
        embedder = VoyageAIEmbeddings(use_mock=True)
        
        # Create a very long text
        long_text = " ".join(["word"] * 10000)
        
        result = await embedder.embed_texts(long_text)
        
        # Should handle without error
        assert result.embeddings.shape[0] == 1
        assert len(result.texts) == 1
    
    @pytest.mark.asyncio
    async def test_batch_processing_with_small_batch_size(self):
        """Test batch processing with very small batch size."""
        config = EmbeddingConfig(batch_size=1)
        embedder = VoyageAIEmbeddings(config=config, use_mock=True)
        
        texts = ["Text 1", "Text 2", "Text 3", "Text 4", "Text 5"]
        result = await embedder.embed_texts(texts)
        
        assert result.embeddings.shape[0] == 5
        assert embedder.client.call_count == 5  # Each text processed separately


# Run tests
if __name__ == "__main__":
    pytest.main([__file__, "-v"])