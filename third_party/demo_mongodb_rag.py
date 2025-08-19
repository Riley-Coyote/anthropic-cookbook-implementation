#!/usr/bin/env python3
"""
MongoDB RAG Implementation Demo

This script demonstrates the MongoDB RAG implementation without requiring
external dependencies. It uses the mock client and shows the key features
and API usage patterns.

Run: python3 demo_mongodb_rag.py
"""

import asyncio
import json
from datetime import datetime, timezone
from typing import List, Dict, Any


# Simple mock implementations for demo purposes
class SimpleMockEmbedding:
    """Simple mock embedding model for demo"""
    
    def embed_text(self, text: str) -> List[float]:
        """Generate simple hash-based embedding"""
        # Simple hash-based embedding for demo
        hash_val = hash(text)
        return [float((hash_val >> i) & 1) for i in range(8)]
    
    def embed_batch(self, texts: List[str]) -> List[List[float]]:
        """Generate batch embeddings"""
        return [self.embed_text(text) for text in texts]


class Document:
    """Document structure for MongoDB storage"""
    
    def __init__(self, id: str, content: str, metadata: Dict[str, Any] = None, vector: List[float] = None):
        self.id = id
        self.content = content
        self.metadata = metadata or {}
        self.vector = vector
        self.created_at = datetime.now(timezone.utc)
        self.updated_at = datetime.now(timezone.utc)
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "_id": self.id,
            "content": self.content,
            "metadata": self.metadata,
            "vector": self.vector,
            "created_at": self.created_at.isoformat(),
            "updated_at": self.updated_at.isoformat()
        }


class SearchQuery:
    """Search query structure"""
    
    def __init__(self, text: str = None, vector: List[float] = None, 
                 filters: Dict[str, Any] = None, limit: int = 10):
        self.text = text
        self.vector = vector
        self.filters = filters or {}
        self.limit = limit


class SearchResult:
    """Search result with relevance score"""
    
    def __init__(self, document: Document, score: float, search_type: str = "hybrid"):
        self.document = document
        self.score = score
        self.search_type = search_type


class SimpleMongoDBRAG:
    """Simplified MongoDB RAG for demo purposes"""
    
    def __init__(self):
        self.documents = {}  # In-memory storage
        self.embedding_model = SimpleMockEmbedding()
        print("✓ MongoDB RAG system initialized with mock storage")
    
    async def add_document(self, document: Document) -> str:
        """Add a document with automatic vectorization"""
        if document.vector is None:
            document.vector = self.embedding_model.embed_text(document.content)
        
        self.documents[document.id] = document
        print(f"✓ Added document: {document.id}")
        return document.id
    
    async def add_documents_batch(self, documents: List[Document]) -> List[str]:
        """Add multiple documents in batch"""
        doc_ids = []
        for doc in documents:
            doc_id = await self.add_document(doc)
            doc_ids.append(doc_id)
        
        print(f"✓ Added batch of {len(documents)} documents")
        return doc_ids
    
    async def hybrid_search(self, query: SearchQuery) -> List[SearchResult]:
        """Perform hybrid search"""
        results = []
        
        # Simple search logic for demo
        query_vector = None
        if query.text:
            query_vector = self.embedding_model.embed_text(query.text)
        elif query.vector:
            query_vector = query.vector
        
        for doc in self.documents.values():
            # Apply filters
            if query.filters:
                match = True
                for key, value in query.filters.items():
                    if key.startswith("metadata."):
                        field = key[9:]  # Remove "metadata." prefix
                        if field not in doc.metadata or doc.metadata[field] != value:
                            match = False
                            break
                if not match:
                    continue
            
            # Calculate score (simplified)
            score = 0.0
            if query.text and query.text.lower() in doc.content.lower():
                score += 0.5
            if query_vector and doc.vector:
                # Simple dot product similarity
                score += sum(a * b for a, b in zip(query_vector, doc.vector)) / len(query_vector)
            
            if score > 0:
                results.append(SearchResult(doc, score))
        
        # Sort by score and limit
        results.sort(key=lambda x: x.score, reverse=True)
        return results[:query.limit]
    
    def get_stats(self) -> Dict[str, Any]:
        """Get collection statistics"""
        return {
            "document_count": len(self.documents),
            "categories": list(set(
                doc.metadata.get("category", "unknown") 
                for doc in self.documents.values()
            ))
        }


async def demo_basic_usage():
    """Demonstrate basic MongoDB RAG usage"""
    print("\n" + "="*60)
    print("MongoDB RAG Implementation Demo")
    print("="*60)
    
    # Initialize RAG system
    rag = SimpleMongoDBRAG()
    
    # Create sample documents
    documents = [
        Document(
            id="doc1",
            content="Artificial intelligence is transforming healthcare through machine learning algorithms and predictive analytics.",
            metadata={"category": "technology", "tags": ["AI", "healthcare"], "author": "Dr. Smith"}
        ),
        Document(
            id="doc2",
            content="Climate change poses significant challenges to global agriculture and food security systems.",
            metadata={"category": "environment", "tags": ["climate", "agriculture"], "author": "Prof. Johnson"}
        ),
        Document(
            id="doc3",
            content="Quantum computing represents a paradigm shift in computational capabilities and cryptography.",
            metadata={"category": "technology", "tags": ["quantum", "computing"], "author": "Dr. Chen"}
        ),
        Document(
            id="doc4",
            content="Renewable energy sources like solar and wind are becoming more cost-effective and efficient.",
            metadata={"category": "environment", "tags": ["renewable", "energy"], "author": "Engineer Davis"}
        ),
        Document(
            id="doc5",
            content="Natural language processing enables machines to understand and generate human language effectively.",
            metadata={"category": "technology", "tags": ["NLP", "AI"], "author": "Dr. Wilson"}
        )
    ]
    
    # Add documents in batch
    print("\n1. Adding Documents")
    print("-" * 30)
    doc_ids = await rag.add_documents_batch(documents)
    
    # Show document details
    for doc in documents[:2]:  # Show first 2 for brevity
        print(f"   Document {doc.id}: {doc.content[:50]}...")
        print(f"   Metadata: {doc.metadata}")
        print(f"   Vector: {doc.vector}")
        print()
    
    # Perform searches
    print("\n2. Search Examples")
    print("-" * 30)
    
    # Search 1: Technology-related content
    print("🔍 Search: 'artificial intelligence'")
    query1 = SearchQuery(text="artificial intelligence", limit=3)
    results1 = await rag.hybrid_search(query1)
    
    for i, result in enumerate(results1, 1):
        print(f"   {i}. Score: {result.score:.3f} | {result.document.content[:60]}...")
    
    print()
    
    # Search 2: With category filter
    print("🔍 Search: 'technology' in 'technology' category")
    query2 = SearchQuery(
        text="technology",
        filters={"metadata.category": "technology"},
        limit=3
    )
    results2 = await rag.hybrid_search(query2)
    
    for i, result in enumerate(results2, 1):
        print(f"   {i}. Score: {result.score:.3f} | Category: {result.document.metadata['category']}")
        print(f"      Content: {result.document.content[:50]}...")
    
    print()
    
    # Search 3: Environmental content
    print("🔍 Search: 'climate energy'")
    query3 = SearchQuery(text="climate energy", limit=3)
    results3 = await rag.hybrid_search(query3)
    
    for i, result in enumerate(results3, 1):
        print(f"   {i}. Score: {result.score:.3f} | Author: {result.document.metadata['author']}")
        print(f"      Content: {result.document.content[:50]}...")
    
    # Show statistics
    print("\n3. Collection Statistics")
    print("-" * 30)
    stats = rag.get_stats()
    print(f"   Total documents: {stats['document_count']}")
    print(f"   Categories: {', '.join(stats['categories'])}")
    
    # Demonstrate document structure
    print("\n4. Document Structure Example")
    print("-" * 30)
    sample_doc = documents[0]
    doc_dict = sample_doc.to_dict()
    print("   MongoDB document structure:")
    print(json.dumps({
        "_id": doc_dict["_id"],
        "content": doc_dict["content"][:50] + "...",
        "metadata": doc_dict["metadata"],
        "vector": f"[{len(doc_dict['vector'])} dimensions]",
        "created_at": doc_dict["created_at"],
        "updated_at": doc_dict["updated_at"]
    }, indent=4))
    
    print("\n" + "="*60)
    print("Demo completed successfully! 🎉")
    print("\nKey features demonstrated:")
    print("• Document storage with automatic vectorization")
    print("• Hybrid text and vector search")
    print("• Metadata filtering")
    print("• Batch document processing")
    print("• Collection statistics")
    print("="*60)


async def demo_advanced_features():
    """Demonstrate advanced features"""
    print("\n" + "="*60)
    print("Advanced Features Demo")
    print("="*60)
    
    rag = SimpleMongoDBRAG()
    
    # Add documents with rich metadata
    advanced_docs = [
        Document(
            id="research1",
            content="Deep learning neural networks are revolutionizing computer vision and image recognition tasks.",
            metadata={
                "category": "research",
                "field": "computer_vision",
                "year": 2023,
                "citations": 150,
                "authors": ["Dr. Smith", "Prof. Lee"],
                "location": {"country": "USA", "institution": "Stanford"}
            }
        ),
        Document(
            id="tutorial1",
            content="Python programming tutorial covering data structures, algorithms, and machine learning libraries.",
            metadata={
                "category": "tutorial",
                "field": "programming",
                "year": 2023,
                "difficulty": "beginner",
                "duration_hours": 8,
                "location": {"country": "Canada", "institution": "UofT"}
            }
        )
    ]
    
    await rag.add_documents_batch(advanced_docs)
    
    # Demonstrate complex filtering
    print("\n1. Complex Metadata Filtering")
    print("-" * 30)
    
    # Filter by year and category
    complex_query = SearchQuery(
        text="learning",
        filters={"metadata.year": 2023},
        limit=5
    )
    
    results = await rag.hybrid_search(complex_query)
    print(f"🔍 Search: 'learning' published in 2023")
    for result in results:
        meta = result.document.metadata
        print(f"   Score: {result.score:.3f} | Year: {meta['year']} | Field: {meta['field']}")
    
    print("\n2. API Usage Patterns")
    print("-" * 30)
    print("Key MongoDB RAG API methods:")
    print("• rag.add_document(doc) - Add single document")
    print("• rag.add_documents_batch(docs) - Add multiple documents")
    print("• rag.hybrid_search(query) - Combined text/vector search")
    print("• rag.vector_search(vector, filters) - Pure vector search")
    print("• rag.text_search(text, filters) - Full-text search")
    print("• rag.geospatial_search(location, radius) - Location-based search")
    print("• rag.faceted_search(query, facets) - Search with aggregations")
    print("• rag.get_document(id) - Retrieve by ID")
    print("• rag.update_document(id, updates) - Update document")
    print("• rag.delete_document(id) - Delete document")
    print("• rag.watch_changes() - Real-time change monitoring")
    
    print("\n3. Production Considerations")
    print("-" * 30)
    print("For production deployment:")
    print("• Set up MongoDB Atlas with Vector Search index")
    print("• Configure appropriate embedding model (OpenAI, Sentence Transformers)")
    print("• Implement proper error handling and retry logic")
    print("• Use connection pooling and optimize batch sizes")
    print("• Monitor performance and index effectiveness")
    print("• Set up proper authentication and security")
    
    print("\n" + "="*60)
    print("Advanced demo completed! 🚀")
    print("="*60)


def main():
    """Main demo function"""
    print("MongoDB RAG Implementation")
    print("Anthropic Cookbook Implementation")
    print("\nThis demo showcases the key features without requiring external dependencies.")
    print("For full functionality, install: pymongo, numpy, sentence-transformers, openai")
    
    try:
        # Run basic demo
        asyncio.run(demo_basic_usage())
        
        # Run advanced demo
        asyncio.run(demo_advanced_features())
        
    except KeyboardInterrupt:
        print("\n\nDemo interrupted by user.")
    except Exception as e:
        print(f"\nError during demo: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()