"""
VoyageAI Embeddings Demo

Comprehensive demonstration of VoyageAI embeddings functionality including:
- Basic text embedding generation
- Batch processing with caching
- Similarity search and clustering
- Semantic search implementation
- Cross-lingual embeddings
- Dimension reduction and visualization
- Embedding analysis and comparison

Run this script to see all features in action.
"""

import asyncio
import tempfile
import numpy as np
from pathlib import Path

from voyageai_embeddings import (
    VoyageAIEmbeddings,
    EmbeddingConfig,
    SemanticSearch,
    CrossLingualEmbeddings,
    EmbeddingAnalyzer,
    save_embeddings,
    load_embeddings
)


async def demo_basic_embeddings():
    """Demonstrate basic embedding functionality."""
    print("🔸 Demo: Basic Text Embeddings")
    print("=" * 50)
    
    # Initialize embedder with mock client
    embedder = VoyageAIEmbeddings(use_mock=True)
    
    # Sample texts
    texts = [
        "Machine learning is transforming how we process data.",
        "The weather today is sunny with clear blue skies.",
        "Python is an excellent language for AI development.",
        "Climate change affects global weather patterns.",
        "Deep learning models require extensive computational resources."
    ]
    
    print(f"Generating embeddings for {len(texts)} texts...")
    result = await embedder.embed_texts(texts)
    
    print(f"✅ Generated embeddings with shape: {result.embeddings.shape}")
    print(f"✅ Model used: {result.model}")
    print(f"✅ Embedding dimensions: {result.dimensions}")
    
    return result


async def demo_similarity_and_search():
    """Demonstrate similarity calculations and text search."""
    print("\n🔸 Demo: Similarity Calculations")
    print("=" * 50)
    
    embedder = VoyageAIEmbeddings(use_mock=True)
    
    # Technology-related texts
    tech_texts = [
        "Artificial intelligence and machine learning algorithms",
        "Deep neural networks for computer vision tasks",
        "Natural language processing with transformer models",
        "Data science applications in business analytics",
        "Cloud computing infrastructure and services"
    ]
    
    result = await embedder.embed_texts(tech_texts)
    
    # Compute similarity matrix
    similarities = embedder.compute_similarity(result.embeddings)
    print(f"✅ Computed similarity matrix: {similarities.shape}")
    
    # Find most similar texts to the first one
    query_text = tech_texts[0]
    similar_texts = embedder.find_similar(
        result.embeddings[0],
        result.embeddings[1:],  # Exclude self
        tech_texts[1:],
        top_k=2
    )
    
    print(f"\nMost similar to: '{query_text}'")
    for i, (text, score) in enumerate(similar_texts, 1):
        print(f"{i}. {text[:60]}... (similarity: {score:.3f})")
    
    return result


async def demo_clustering():
    """Demonstrate clustering functionality."""
    print("\n🔸 Demo: Embedding Clustering")
    print("=" * 50)
    
    embedder = VoyageAIEmbeddings(use_mock=True)
    
    # Mixed topic texts for clustering
    mixed_texts = [
        "Machine learning algorithms for pattern recognition",
        "Weather forecasting and meteorological data analysis",
        "Deep learning architectures and neural networks",
        "Climate change impacts on global ecosystems",
        "Artificial intelligence in autonomous vehicles",
        "Atmospheric science and weather prediction models",
        "Computer vision applications in robotics",
        "Environmental monitoring using satellite data"
    ]
    
    result = await embedder.embed_texts(mixed_texts)
    
    # Perform clustering
    n_clusters = 3
    labels, kmeans = embedder.cluster_embeddings(
        result.embeddings, 
        n_clusters=n_clusters
    )
    
    print(f"✅ Clustered {len(mixed_texts)} texts into {n_clusters} clusters")
    
    # Show cluster assignments
    for cluster_id in range(n_clusters):
        cluster_texts = [text for i, text in enumerate(mixed_texts) if labels[i] == cluster_id]
        print(f"\nCluster {cluster_id} ({len(cluster_texts)} texts):")
        for text in cluster_texts:
            print(f"  • {text}")
    
    return result, labels


async def demo_semantic_search():
    """Demonstrate semantic search functionality."""
    print("\n🔸 Demo: Semantic Search")
    print("=" * 50)
    
    embedder = VoyageAIEmbeddings(use_mock=True)
    search = SemanticSearch(embedder)
    
    # Knowledge base documents
    documents = [
        "Python is a high-level programming language known for its simplicity and readability.",
        "Machine learning algorithms can automatically learn patterns from data without explicit programming.",
        "Climate change refers to long-term shifts in global temperatures and weather patterns.",
        "Artificial intelligence enables machines to perform tasks that typically require human intelligence.",
        "Data science combines statistical analysis, machine learning, and domain expertise to extract insights.",
        "Neural networks are computing systems inspired by biological neural networks in animal brains.",
        "Cloud computing provides on-demand access to computing resources over the internet.",
        "Natural language processing helps computers understand and interpret human language."
    ]
    
    print(f"Indexing {len(documents)} documents...")
    await search.index_documents(documents)
    print("✅ Documents indexed successfully")
    
    # Perform searches
    search_queries = [
        "programming languages",
        "artificial intelligence",
        "environmental issues",
        "data analysis"
    ]
    
    for query in search_queries:
        print(f"\nSearching for: '{query}'")
        results = await search.search(query, top_k=3)
        
        for result in results:
            print(f"  📄 Score: {result['score']:.3f} | {result['text'][:70]}...")


async def demo_cross_lingual():
    """Demonstrate cross-lingual embeddings."""
    print("\n🔸 Demo: Cross-lingual Embeddings")
    print("=" * 50)
    
    embedder = VoyageAIEmbeddings(use_mock=True)
    cross_lingual = CrossLingualEmbeddings(embedder)
    
    # Multilingual texts (conceptually similar across languages)
    multilingual_texts = {
        "english": [
            "Good morning, how are you today?",
            "Machine learning and artificial intelligence",
            "The weather is beautiful and sunny"
        ],
        "spanish": [
            "Buenos días, ¿cómo estás hoy?",
            "Aprendizaje automático e inteligencia artificial",
            "El clima está hermoso y soleado"
        ],
        "french": [
            "Bonjour, comment allez-vous aujourd'hui?",
            "Apprentissage automatique et intelligence artificielle",
            "Le temps est beau et ensoleillé"
        ]
    }
    
    print("Generating embeddings for multilingual texts...")
    results = await cross_lingual.embed_multilingual(multilingual_texts)
    
    for language, result in results.items():
        print(f"✅ {language.capitalize()}: {result.embeddings.shape[0]} embeddings generated")
    
    # Find cross-lingual similarities
    print("\nFinding cross-lingual similarities (English-Spanish):")
    similarities = cross_lingual.find_cross_lingual_similarities(
        results["english"].embeddings,
        results["spanish"].embeddings,
        multilingual_texts["english"],
        multilingual_texts["spanish"],
        top_k=2
    )
    
    for en_text, es_text, score in similarities[:3]:
        print(f"  EN: {en_text}")
        print(f"  ES: {es_text}")
        print(f"  Similarity: {score:.3f}\n")


async def demo_dimension_reduction():
    """Demonstrate dimension reduction and visualization."""
    print("\n🔸 Demo: Dimension Reduction")
    print("=" * 50)
    
    embedder = VoyageAIEmbeddings(use_mock=True)
    
    # Generate embeddings for a larger set of texts
    texts = [
        f"This is sample text number {i} for dimension reduction demo"
        for i in range(20)
    ]
    
    result = await embedder.embed_texts(texts)
    original_dims = result.embeddings.shape[1]
    
    print(f"Original embedding dimensions: {original_dims}")
    
    # Test different reduction methods
    methods = ["pca", "tsne"]
    target_dims = 2
    
    for method in methods:
        reduced = embedder.reduce_dimensions(
            result.embeddings, 
            method=method, 
            n_components=target_dims
        )
        print(f"✅ {method.upper()}: Reduced to {reduced.shape[1]}D")
        print(f"   Shape: {reduced.shape}")


async def demo_caching():
    """Demonstrate embedding caching."""
    print("\n🔸 Demo: Embedding Caching")
    print("=" * 50)
    
    with tempfile.TemporaryDirectory() as temp_dir:
        # Configure embedder with caching
        config = EmbeddingConfig(cache_dir=temp_dir, batch_size=2)
        embedder = VoyageAIEmbeddings(config=config, use_mock=True)
        
        texts = [
            "Cacheable text example one",
            "Cacheable text example two",
            "Cacheable text example three"
        ]
        
        print("First embedding generation (no cache)...")
        start_calls = embedder.client.call_count
        result1 = await embedder.embed_texts(texts)
        calls_after_first = embedder.client.call_count
        
        print("Second embedding generation (with cache)...")
        result2 = await embedder.embed_texts(texts)
        calls_after_second = embedder.client.call_count
        
        print(f"✅ API calls first time: {calls_after_first - start_calls}")
        print(f"✅ API calls second time: {calls_after_second - calls_after_first}")
        print(f"✅ Embeddings match: {np.allclose(result1.embeddings, result2.embeddings)}")
        
        # Test persistence across instances
        new_embedder = VoyageAIEmbeddings(config=config, use_mock=True)
        result3 = await new_embedder.embed_texts(texts)
        print(f"✅ Cache persists across instances: {np.allclose(result1.embeddings, result3.embeddings)}")


async def demo_analysis():
    """Demonstrate embedding analysis."""
    print("\n🔸 Demo: Embedding Analysis")
    print("=" * 50)
    
    embedder = VoyageAIEmbeddings(use_mock=True)
    analyzer = EmbeddingAnalyzer(embedder)
    
    # Generate diverse embeddings
    diverse_texts = [
        "Technology and innovation in the digital age",
        "Environmental conservation and sustainability",
        "Health and wellness in modern society",
        "Education and learning methodologies",
        "Economic trends and financial markets"
    ]
    
    result = await embedder.embed_texts(diverse_texts)
    
    # Analyze distribution
    print("Analyzing embedding distribution...")
    stats = analyzer.analyze_embedding_distribution(result.embeddings, diverse_texts)
    
    print(f"✅ Embedding shape: {stats['shape']}")
    print(f"✅ Average similarity: {stats['avg_similarity']:.3f}")
    print(f"✅ Similarity std: {stats['std_similarity']:.3f}")
    
    print("\nMost similar pairs:")
    for text1, text2, score in stats['most_similar_pairs'][:2]:
        print(f"  • {text1[:30]}... ↔ {text2[:30]}... ({score:.3f})")


async def demo_save_load():
    """Demonstrate saving and loading embeddings."""
    print("\n🔸 Demo: Save/Load Embeddings")
    print("=" * 50)
    
    embedder = VoyageAIEmbeddings(use_mock=True)
    
    texts = ["Text to save", "Another text to save"]
    result = await embedder.embed_texts(texts)
    
    with tempfile.TemporaryDirectory() as temp_dir:
        # Test NPZ format
        npz_path = Path(temp_dir) / "embeddings.npz"
        save_embeddings(result, str(npz_path), format="npz")
        loaded_npz = load_embeddings(str(npz_path), format="npz")
        
        print(f"✅ NPZ format: Saved and loaded successfully")
        print(f"   Original shape: {result.embeddings.shape}")
        print(f"   Loaded shape: {loaded_npz.embeddings.shape}")
        print(f"   Data matches: {np.allclose(result.embeddings, loaded_npz.embeddings)}")
        
        # Test pickle format
        pkl_path = Path(temp_dir) / "embeddings.pkl"
        save_embeddings(result, str(pkl_path), format="pickle")
        loaded_pkl = load_embeddings(str(pkl_path), format="pickle")
        
        print(f"✅ Pickle format: Saved and loaded successfully")
        print(f"   Data matches: {np.allclose(result.embeddings, loaded_pkl.embeddings)}")


async def main():
    """Run all demonstrations."""
    print("🚀 VoyageAI Embeddings Comprehensive Demo")
    print("=" * 80)
    print("This demo showcases all features of the VoyageAI embeddings implementation.")
    print("Note: Using mock client for demonstration purposes.\n")
    
    try:
        await demo_basic_embeddings()
        await demo_similarity_and_search()
        await demo_clustering()
        await demo_semantic_search()
        await demo_cross_lingual()
        await demo_dimension_reduction()
        await demo_caching()
        await demo_analysis()
        await demo_save_load()
        
        print("\n🎉 All demos completed successfully!")
        print("\nKey features demonstrated:")
        print("  ✅ Text embedding generation")
        print("  ✅ Batch processing with rate limiting")
        print("  ✅ Similarity calculations and search")
        print("  ✅ Clustering and dimension reduction")
        print("  ✅ Semantic search implementation")
        print("  ✅ Cross-lingual embeddings")
        print("  ✅ Caching and persistence")
        print("  ✅ Embedding analysis")
        print("  ✅ Save/load functionality")
        
    except Exception as e:
        print(f"❌ Demo failed with error: {e}")
        raise


if __name__ == "__main__":
    asyncio.run(main())