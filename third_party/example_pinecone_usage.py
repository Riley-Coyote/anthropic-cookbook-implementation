#!/usr/bin/env python3
"""
Pinecone RAG Example Usage Script

This script demonstrates comprehensive usage of the Pinecone RAG implementation
with practical examples and real-world scenarios.

Run with: python example_pinecone_usage.py
"""

import time
import json
from datetime import datetime
from typing import List, Dict, Any

from pinecone_rag import (
    PineconeRAG, PineconeConfig, Document, 
    create_sample_documents
)


def example_basic_usage():
    """Demonstrate basic RAG functionality."""
    print("=" * 80)
    print("EXAMPLE 1: Basic RAG Usage")
    print("=" * 80)
    
    # Initialize with custom configuration
    config = PineconeConfig(
        index_name="basic-example",
        chunk_size=800,
        chunk_overlap=100,
        top_k=3
    )
    
    rag = PineconeRAG(config=config, use_mock=True)
    
    print("1. Setting up index...")
    rag.create_index()
    rag.connect_to_index()
    
    print("2. Adding sample documents...")
    documents = create_sample_documents()
    stats = rag.add_documents(documents)
    
    print(f"   - Added {stats['documents']} documents")
    print(f"   - Created {stats['chunks']} chunks")
    print(f"   - Generated {stats['vectors']} vectors")
    
    print("\n3. Performing searches...")
    queries = [
        "What is artificial intelligence?",
        "How can we address climate change?",
        "What are the applications of quantum computing?"
    ]
    
    for i, query in enumerate(queries, 1):
        print(f"\n   Query {i}: {query}")
        results = rag.search(query, top_k=2)
        
        for j, result in enumerate(results, 1):
            print(f"     Result {j} (Score: {result.score:.3f}):")
            print(f"       Content: {result.content[:150]}...")
            print(f"       Category: {result.metadata.get('category', 'N/A')}")
    
    print(f"\n4. Index statistics:")
    stats = rag.get_index_stats()
    print(f"   - Total vectors: {stats['total_vector_count']}")
    print(f"   - Dimension: {stats['dimension']}")


def example_document_processing():
    """Demonstrate advanced document processing features."""
    print("\n\n" + "=" * 80)
    print("EXAMPLE 2: Advanced Document Processing")
    print("=" * 80)
    
    config = PineconeConfig(
        index_name="document-processing",
        chunk_size=300,  # Smaller chunks for demonstration
        chunk_overlap=50,
        top_k=5
    )
    
    rag = PineconeRAG(config=config, use_mock=True)
    rag.create_index()
    rag.connect_to_index()
    
    print("1. Processing documents with rich metadata...")
    
    # Create documents with comprehensive metadata
    research_papers = [
        Document(
            id="paper-ai-2024",
            content="""
            Recent advances in artificial intelligence have led to breakthrough applications
            in natural language processing, computer vision, and robotics. Large language
            models demonstrate emergent capabilities in reasoning, code generation, and
            creative tasks. Transfer learning techniques enable rapid adaptation to new
            domains with minimal training data. The integration of multimodal AI systems
            allows for more comprehensive understanding of complex real-world scenarios.
            Ethical considerations around AI safety, bias mitigation, and responsible
            deployment remain critical challenges for the field.
            """,
            metadata={
                "title": "Advances in Artificial Intelligence 2024",
                "authors": ["Dr. Smith", "Dr. Johnson"],
                "journal": "AI Research Quarterly",
                "year": 2024,
                "category": "research",
                "field": "artificial_intelligence",
                "citation_count": 127,
                "importance": 0.95,
                "keywords": ["AI", "machine learning", "neural networks"]
            }
        ),
        Document(
            id="paper-quantum-2024",
            content="""
            Quantum computing represents a paradigm shift in computational capabilities,
            offering exponential speedups for specific problem classes. Recent developments
            in quantum error correction, qubit coherence, and quantum algorithms have
            brought practical quantum advantage closer to reality. Applications in
            cryptography, optimization, and molecular simulation show promising results.
            Hybrid quantum-classical algorithms demonstrate immediate practical value
            while full-scale quantum computers continue development. The quantum internet
            concept promises secure communication networks based on quantum entanglement.
            """,
            metadata={
                "title": "Quantum Computing Breakthroughs",
                "authors": ["Dr. Chen", "Dr. Williams"],
                "journal": "Quantum Physics Today",
                "year": 2024,
                "category": "research",
                "field": "quantum_computing",
                "citation_count": 89,
                "importance": 0.88,
                "keywords": ["quantum", "computing", "algorithms"]
            }
        ),
        Document(
            id="report-climate-2024",
            content="""
            Climate change mitigation requires urgent action across multiple sectors.
            Renewable energy adoption has accelerated, with solar and wind power becoming
            cost-competitive with fossil fuels. Carbon capture and storage technologies
            show promise for reducing atmospheric CO2 levels. Nature-based solutions
            including reforestation and wetland restoration provide co-benefits for
            biodiversity. Policy frameworks like carbon pricing and green finance are
            driving sustainable investment. International cooperation through climate
            agreements remains essential for coordinated global action.
            """,
            metadata={
                "title": "Climate Action Report 2024",
                "authors": ["Dr. Green", "Dr. Eco"],
                "organization": "Environmental Institute",
                "year": 2024,
                "category": "policy",
                "field": "climate_science",
                "urgency": "high",
                "importance": 0.92,
                "keywords": ["climate", "environment", "sustainability"]
            }
        )
    ]
    
    stats = rag.add_documents(research_papers)
    print(f"   - Processed {stats['documents']} research documents")
    print(f"   - Created {stats['chunks']} chunks with metadata")
    
    print("\n2. Searching with metadata filters...")
    
    # Search for high-importance research papers
    results = rag.search(
        "computational breakthroughs",
        top_k=5,
        filter={"importance": {"$gte": 0.9}}
    )
    
    print(f"   High-importance papers ({len(results)} found):")
    for result in results:
        title = result.metadata.get('title', 'Unknown')
        importance = result.metadata.get('importance', 0)
        print(f"     - {title} (Importance: {importance})")
    
    # Search by research field
    ai_results = rag.search(
        "machine learning applications",
        filter={"field": "artificial_intelligence"}
    )
    
    print(f"\n   AI field papers ({len(ai_results)} found):")
    for result in ai_results:
        title = result.metadata.get('title', 'Unknown')
        citations = result.metadata.get('citation_count', 0)
        print(f"     - {title} (Citations: {citations})")


def example_hybrid_search():
    """Demonstrate hybrid search combining multiple criteria."""
    print("\n\n" + "=" * 80)
    print("EXAMPLE 3: Hybrid Search")
    print("=" * 80)
    
    config = PineconeConfig(index_name="hybrid-search", top_k=8)
    rag = PineconeRAG(config=config, use_mock=True)
    rag.create_index()
    rag.connect_to_index()
    
    print("1. Setting up diverse document collection...")
    
    # Create a diverse set of documents
    documents = []
    categories = ["technology", "science", "business", "healthcare"]
    importance_levels = [0.6, 0.7, 0.8, 0.9, 0.95]
    
    for i in range(20):
        category = categories[i % len(categories)]
        importance = importance_levels[i % len(importance_levels)]
        
        content_templates = {
            "technology": f"Advanced technology solution {i} featuring innovative algorithms and cutting-edge hardware design.",
            "science": f"Scientific research {i} exploring fundamental principles and experimental methodologies.",
            "business": f"Business strategy {i} focusing on market analysis and competitive advantages.",
            "healthcare": f"Healthcare innovation {i} improving patient outcomes through evidence-based practices."
        }
        
        doc = Document(
            id=f"doc-{i}",
            content=content_templates[category],
            metadata={
                "category": category,
                "importance": importance,
                "year": 2024 - (i % 3),  # Years 2022-2024
                "complexity": "high" if i % 3 == 0 else "medium",
                "verified": i % 2 == 0
            }
        )
        documents.append(doc)
    
    stats = rag.add_documents(documents)
    print(f"   - Added {stats['documents']} diverse documents")
    
    print("\n2. Performing hybrid search with multiple criteria...")
    
    # Define search filters and weights
    search_filters = [
        {"category": "technology"},           # Technology focus
        {"importance": {"$gte": 0.8}},       # High importance
        {"year": {"$gte": 2023}},            # Recent documents
        {"verified": True}                    # Verified content
    ]
    
    filter_weights = [0.4, 0.3, 0.2, 0.1]  # Weighted combination
    
    query = "innovative algorithms and solutions"
    
    print(f"   Query: '{query}'")
    print("   Filters:")
    print("     - Technology category (40% weight)")
    print("     - High importance ≥0.8 (30% weight)")
    print("     - Recent (≥2023) (20% weight)")
    print("     - Verified content (10% weight)")
    
    results = rag.hybrid_search(
        query=query,
        metadata_filters=search_filters,
        weights=filter_weights,
        top_k=5
    )
    
    print(f"\n   Results ({len(results)} found):")
    for result in results:
        print(f"     Rank {result.rank}: Score {result.score:.3f}")
        print(f"       Category: {result.metadata.get('category')}")
        print(f"       Importance: {result.metadata.get('importance')}")
        print(f"       Year: {result.metadata.get('year')}")
        print(f"       Verified: {result.metadata.get('verified')}")
        print(f"       Content: {result.content[:100]}...")
        print()


def example_batch_operations():
    """Demonstrate batch processing for efficiency."""
    print("\n\n" + "=" * 80)
    print("EXAMPLE 4: Batch Operations")
    print("=" * 80)
    
    config = PineconeConfig(
        index_name="batch-operations",
        batch_size=10,  # Small batches for demonstration
        top_k=3
    )
    
    rag = PineconeRAG(config=config, use_mock=True)
    rag.create_index()
    rag.connect_to_index()
    
    print("1. Batch document processing...")
    
    # Create a large set of documents
    document_topics = [
        "machine learning algorithms",
        "climate change solutions", 
        "quantum computing applications",
        "renewable energy systems",
        "artificial intelligence ethics",
        "sustainable agriculture",
        "space exploration missions",
        "biotechnology advances",
        "cybersecurity frameworks",
        "clean transportation"
    ]
    
    documents = []
    for i in range(50):  # 50 documents
        topic = document_topics[i % len(document_topics)]
        content = f"Comprehensive analysis of {topic} including current developments, challenges, and future prospects. This document {i} covers technical specifications, implementation strategies, and real-world applications."
        
        doc = Document(
            id=f"batch-doc-{i}",
            content=content,
            metadata={
                "topic": topic,
                "doc_number": i,
                "batch_id": i // 10,  # 5 batches of 10 documents
                "processing_date": datetime.now().isoformat()
            }
        )
        documents.append(doc)
    
    start_time = time.time()
    stats = rag.add_documents(documents, batch_size=config.batch_size)
    processing_time = time.time() - start_time
    
    print(f"   - Processed {stats['documents']} documents in {processing_time:.2f} seconds")
    print(f"   - Created {stats['chunks']} chunks")
    print(f"   - Batch size: {config.batch_size}")
    
    print("\n2. Batch search queries...")
    
    search_queries = [
        "machine learning techniques",
        "environmental sustainability",
        "quantum computing research",
        "AI safety considerations",
        "renewable energy innovations"
    ]
    
    start_time = time.time()
    batch_results = rag.batch_search(search_queries, top_k=3, max_workers=3)
    search_time = time.time() - start_time
    
    print(f"   - Processed {len(search_queries)} queries in {search_time:.2f} seconds")
    print(f"   - Parallel workers: 3")
    
    for i, (query, results) in enumerate(zip(search_queries, batch_results)):
        print(f"\n   Query {i+1}: '{query}'")
        print(f"     Found {len(results)} results:")
        for j, result in enumerate(results[:2], 1):  # Show top 2
            topic = result.metadata.get('topic', 'Unknown')
            print(f"       {j}. {topic} (Score: {result.score:.3f})")


def example_performance_monitoring():
    """Demonstrate performance monitoring and optimization."""
    print("\n\n" + "=" * 80)
    print("EXAMPLE 5: Performance Monitoring")
    print("=" * 80)
    
    # High-performance configuration
    config = PineconeConfig(
        index_name="performance-test",
        chunk_size=1200,        # Larger chunks
        chunk_overlap=150,      # Optimal overlap
        batch_size=25,          # Larger batches
        top_k=10,
        similarity_threshold=0.75,
        rate_limit_delay=0.05   # Faster processing
    )
    
    rag = PineconeRAG(config=config, use_mock=True)
    rag.create_index()
    rag.connect_to_index()
    
    print("1. Performance test setup...")
    print(f"   - Chunk size: {config.chunk_size} words")
    print(f"   - Chunk overlap: {config.chunk_overlap} words")
    print(f"   - Batch size: {config.batch_size}")
    print(f"   - Similarity threshold: {config.similarity_threshold}")
    
    # Create performance test documents
    print("\n2. Loading test documents...")
    
    test_documents = []
    for i in range(100):  # 100 documents for performance testing
        # Generate longer content for realistic testing
        content = f"""
        Document {i} - Comprehensive Technical Analysis
        
        This document provides an in-depth analysis of advanced technological systems
        and their applications in modern industrial environments. The research covers
        fundamental principles, implementation strategies, performance optimization
        techniques, and real-world deployment scenarios.
        
        Key topics include: system architecture design, scalability considerations,
        security frameworks, integration protocols, monitoring strategies, and
        future development roadmaps. Each section provides detailed technical
        specifications, best practices, and lessons learned from production deployments.
        
        The analysis includes case studies from various industry sectors including
        healthcare, finance, manufacturing, and telecommunications. Performance
        metrics demonstrate significant improvements in efficiency, reliability,
        and cost-effectiveness compared to traditional approaches.
        
        Conclusion: The implementation of these advanced systems represents a
        significant advancement in technological capabilities with broad applications
        across multiple domains.
        """
        
        doc = Document(
            id=f"perf-doc-{i}",
            content=content,
            metadata={
                "document_type": "technical_analysis",
                "complexity": "high" if i % 3 == 0 else "medium",
                "sector": ["healthcare", "finance", "manufacturing", "telecom"][i % 4],
                "performance_score": 0.5 + (i % 5) * 0.1,
                "test_batch": i // 20
            }
        )
        test_documents.append(doc)
    
    # Measure document processing performance
    start_time = time.time()
    stats = rag.add_documents(test_documents)
    processing_time = time.time() - start_time
    
    print(f"   - Processed {stats['documents']} documents")
    print(f"   - Generated {stats['chunks']} chunks")
    print(f"   - Total processing time: {processing_time:.2f} seconds")
    print(f"   - Documents per second: {stats['documents']/processing_time:.2f}")
    print(f"   - Chunks per second: {stats['chunks']/processing_time:.2f}")
    
    # Performance search testing
    print("\n3. Search performance testing...")
    
    test_queries = [
        "technical analysis and implementation",
        "system architecture and design",
        "performance optimization techniques",
        "security frameworks and protocols",
        "industrial applications and deployments"
    ]
    
    search_times = []
    result_counts = []
    
    for query in test_queries:
        start_time = time.time()
        results = rag.search(query, top_k=10)
        search_time = time.time() - start_time
        
        search_times.append(search_time)
        result_counts.append(len(results))
    
    avg_search_time = sum(search_times) / len(search_times)
    avg_results = sum(result_counts) / len(result_counts)
    
    print(f"   - Average search time: {avg_search_time:.3f} seconds")
    print(f"   - Average results per query: {avg_results:.1f}")
    print(f"   - Search throughput: {1/avg_search_time:.2f} queries/second")
    
    # Index efficiency metrics
    final_stats = rag.get_index_stats()
    print(f"\n4. Index efficiency:")
    print(f"   - Total vectors: {final_stats['total_vector_count']}")
    print(f"   - Vector dimension: {final_stats['dimension']}")
    print(f"   - Storage efficiency: {stats['documents']/final_stats['total_vector_count']:.2f} docs/vector")


def main():
    """Run all examples."""
    print("Pinecone RAG Implementation - Comprehensive Examples")
    print("=" * 80)
    print("This script demonstrates the full capabilities of the Pinecone RAG system")
    print("using mock components (no API keys required).")
    print()
    
    try:
        # Run all examples
        example_basic_usage()
        example_document_processing()
        example_hybrid_search()
        example_batch_operations()
        example_performance_monitoring()
        
        print("\n\n" + "=" * 80)
        print("ALL EXAMPLES COMPLETED SUCCESSFULLY!")
        print("=" * 80)
        print("The Pinecone RAG system demonstrated:")
        print("  ✓ Basic document storage and search")
        print("  ✓ Advanced metadata filtering")
        print("  ✓ Hybrid search with weighted criteria")
        print("  ✓ Efficient batch processing")
        print("  ✓ Performance optimization")
        print()
        print("Next steps:")
        print("  1. Set up real API keys for production use")
        print("  2. Customize configuration for your specific use case")
        print("  3. Integrate with your document processing pipeline")
        print("  4. Run the test suite: python -m pytest test_pinecone_rag.py")
        
    except Exception as e:
        print(f"\nError during example execution: {e}")
        print("Please check the implementation and try again.")
        raise


if __name__ == "__main__":
    main()