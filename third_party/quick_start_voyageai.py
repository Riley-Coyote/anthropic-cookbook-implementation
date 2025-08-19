#!/usr/bin/env python3
"""
Quick Start Guide for VoyageAI Embeddings

This script demonstrates the essential features of the VoyageAI embeddings
implementation in a simple, easy-to-follow format.

Run with: python quick_start_voyageai.py

Note: This example uses the mock client to demonstrate functionality
without requiring API credentials or external dependencies.
"""

import asyncio
import sys
import tempfile
from pathlib import Path

# Add current directory to path to import our module
sys.path.append(str(Path(__file__).parent))

try:
    from voyageai_embeddings import (
        VoyageAIEmbeddings,
        EmbeddingConfig,
        SemanticSearch,
        save_embeddings,
        load_embeddings
    )
except ImportError as e:
    print(f"❌ Import error: {e}")
    print("💡 Make sure to install dependencies: pip install -r requirements_voyageai.txt")
    sys.exit(1)


async def quick_start_demo():
    """Demonstrate essential VoyageAI embeddings features."""
    
    print("🚀 VoyageAI Embeddings Quick Start")
    print("=" * 50)
    
    # 1. Basic Setup
    print("\n1️⃣ Basic Setup")
    embedder = VoyageAIEmbeddings(use_mock=True)  # Using mock for demo
    print("✅ VoyageAI embeddings initialized (using mock client)")
    
    # 2. Generate Embeddings
    print("\n2️⃣ Generate Text Embeddings")
    sample_texts = [
        "Artificial intelligence is transforming technology",
        "Machine learning algorithms process vast amounts of data",
        "The weather today is sunny and beautiful",
        "Climate change affects global weather patterns"
    ]
    
    result = await embedder.embed_texts(sample_texts)
    print(f"✅ Generated embeddings: {result.embeddings.shape}")
    print(f"   Model: {result.model}")
    print(f"   Dimensions: {result.dimensions}")
    
    # 3. Similarity Analysis
    print("\n3️⃣ Similarity Analysis")
    similarities = embedder.compute_similarity(result.embeddings)
    print(f"✅ Computed similarity matrix: {similarities.shape}")
    
    # Find most similar pair
    max_sim_idx = None
    max_sim_score = -1
    for i in range(len(sample_texts)):
        for j in range(i + 1, len(sample_texts)):
            if similarities[i, j] > max_sim_score:
                max_sim_score = similarities[i, j]
                max_sim_idx = (i, j)
    
    if max_sim_idx:
        i, j = max_sim_idx
        print(f"📊 Most similar texts (score: {max_sim_score:.3f}):")
        print(f"   • {sample_texts[i]}")
        print(f"   • {sample_texts[j]}")
    
    # 4. Semantic Search
    print("\n4️⃣ Semantic Search")
    search = SemanticSearch(embedder)
    
    # Create a larger knowledge base
    knowledge_base = [
        "Python programming language for data science",
        "Machine learning models and algorithms",
        "Weather forecasting and climate analysis",
        "Artificial intelligence applications",
        "Data visualization and analysis techniques",
        "Natural language processing systems",
        "Cloud computing infrastructure",
        "Renewable energy and sustainability"
    ]
    
    await search.index_documents(knowledge_base)
    print(f"✅ Indexed {len(knowledge_base)} documents")
    
    # Perform searches
    search_queries = ["programming", "weather", "artificial intelligence"]
    
    for query in search_queries:
        results = await search.search(query, top_k=2)
        print(f"\n🔍 Search: '{query}'")
        for i, result in enumerate(results, 1):
            print(f"   {i}. {result['text'][:50]}... (score: {result['score']:.3f})")
    
    # 5. Clustering
    print("\n5️⃣ Clustering Analysis")
    labels, _ = embedder.cluster_embeddings(result.embeddings, n_clusters=2)
    print(f"✅ Clustered texts into 2 groups")
    
    # Show clusters
    for cluster_id in [0, 1]:
        cluster_texts = [text for i, text in enumerate(sample_texts) if labels[i] == cluster_id]
        if cluster_texts:
            print(f"\n   Cluster {cluster_id}:")
            for text in cluster_texts:
                print(f"     • {text}")
    
    # 6. Caching Demo
    print("\n6️⃣ Caching Performance")
    with tempfile.TemporaryDirectory() as temp_dir:
        config = EmbeddingConfig(cache_dir=temp_dir)
        cached_embedder = VoyageAIEmbeddings(config=config, use_mock=True)
        
        test_text = "This text will be cached"
        
        # First call - generates embedding
        print("   First call (generates embedding)...")
        start_calls = cached_embedder.client.call_count
        await cached_embedder.embed_texts(test_text)
        first_calls = cached_embedder.client.call_count - start_calls
        
        # Second call - uses cache
        print("   Second call (uses cache)...")
        start_calls = cached_embedder.client.call_count
        await cached_embedder.embed_texts(test_text)
        second_calls = cached_embedder.client.call_count - start_calls
        
        print(f"✅ API calls - First: {first_calls}, Second: {second_calls}")
        print(f"   Cache working: {second_calls == 0}")
    
    # 7. Save and Load
    print("\n7️⃣ Save and Load Embeddings")
    with tempfile.NamedTemporaryFile(suffix=".npz", delete=False) as temp_file:
        temp_path = temp_file.name
    
    try:
        # Save embeddings
        save_embeddings(result, temp_path, format="npz")
        print(f"✅ Saved embeddings to {Path(temp_path).name}")
        
        # Load embeddings
        loaded_result = load_embeddings(temp_path, format="npz")
        print(f"✅ Loaded embeddings: {loaded_result.embeddings.shape}")
        
        # Verify data integrity
        import numpy as np
        data_match = np.allclose(result.embeddings, loaded_result.embeddings)
        print(f"   Data integrity: {data_match}")
        
    finally:
        Path(temp_path).unlink(missing_ok=True)
    
    # 8. Summary
    print("\n🎉 Quick Start Complete!")
    print("\nKey features demonstrated:")
    print("  ✅ Text embedding generation")
    print("  ✅ Similarity analysis")
    print("  ✅ Semantic search")
    print("  ✅ Clustering")
    print("  ✅ Caching optimization")
    print("  ✅ Data persistence")
    
    print("\n📚 Next steps:")
    print("  • Run full demo: python demo_voyageai_embeddings.py")
    print("  • Run tests: python -m pytest test_voyageai_embeddings.py")
    print("  • Read docs: README_voyageai.md")
    print("  • For production: Set up real VoyageAI API key")


def main():
    """Main function to run the quick start demo."""
    try:
        asyncio.run(quick_start_demo())
    except KeyboardInterrupt:
        print("\n\n🛑 Demo interrupted by user")
    except Exception as e:
        print(f"\n❌ Demo failed: {e}")
        print("\nTroubleshooting:")
        print("  • Check Python version (3.8+ required)")
        print("  • Install dependencies: pip install -r requirements_voyageai.txt")
        print("  • Check file permissions")
        raise


if __name__ == "__main__":
    main()