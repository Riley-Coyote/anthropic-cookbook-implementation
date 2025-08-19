"""
Comprehensive test suite for MongoDB RAG implementation

Tests cover all major functionality including:
- Document storage and retrieval
- Vector similarity search
- Full-text search
- Hybrid search
- Geospatial search
- Faceted search with aggregations
- Change streams
- Error handling
- Performance optimization

Author: Anthropic Cookbook Implementation
"""

import pytest
import asyncio
import numpy as np
from datetime import datetime, timezone
from typing import List, Dict, Any
from unittest.mock import Mock, patch, AsyncMock

# Import the classes we're testing
from mongodb_rag import (
    MongoDBRAG,
    Document,
    SearchQuery,
    SearchResult,
    OpenAIEmbedding,
    SentenceTransformerEmbedding,
    MockMongoClient,
    MongoDBRAGExample
)


class TestDocument:
    """Test Document class functionality"""
    
    def test_document_creation(self):
        """Test basic document creation"""
        doc = Document(
            id="test_doc_1",
            content="This is a test document",
            metadata={"category": "test", "tags": ["testing", "unit"]}
        )
        
        assert doc.id == "test_doc_1"
        assert doc.content == "This is a test document"
        assert doc.metadata["category"] == "test"
        assert len(doc.metadata["tags"]) == 2
        assert doc.vector is None
        assert isinstance(doc.created_at, datetime)
        assert isinstance(doc.updated_at, datetime)
    
    def test_document_to_dict(self):
        """Test document serialization to dictionary"""
        doc = Document(
            id="test_doc_2",
            content="Another test document",
            metadata={"author": "test_user"},
            vector=[0.1, 0.2, 0.3]
        )
        
        doc_dict = doc.to_dict()
        
        assert doc_dict["_id"] == "test_doc_2"
        assert doc_dict["content"] == "Another test document"
        assert doc_dict["metadata"]["author"] == "test_user"
        assert doc_dict["vector"] == [0.1, 0.2, 0.3]
        assert "created_at" in doc_dict
        assert "updated_at" in doc_dict
    
    def test_document_from_dict(self):
        """Test document deserialization from dictionary"""
        doc_dict = {
            "_id": "test_doc_3",
            "content": "Deserialized document",
            "metadata": {"status": "active"},
            "vector": [0.4, 0.5, 0.6],
            "created_at": datetime.now(timezone.utc),
            "updated_at": datetime.now(timezone.utc)
        }
        
        doc = Document.from_dict(doc_dict)
        
        assert doc.id == "test_doc_3"
        assert doc.content == "Deserialized document"
        assert doc.metadata["status"] == "active"
        assert doc.vector == [0.4, 0.5, 0.6]


class TestSearchQuery:
    """Test SearchQuery class functionality"""
    
    def test_search_query_creation(self):
        """Test basic search query creation"""
        query = SearchQuery(
            text="test query",
            vector=[0.1, 0.2, 0.3],
            filters={"category": "test"},
            limit=5,
            min_score=0.5
        )
        
        assert query.text == "test query"
        assert query.vector == [0.1, 0.2, 0.3]
        assert query.filters["category"] == "test"
        assert query.limit == 5
        assert query.min_score == 0.5
    
    def test_search_query_defaults(self):
        """Test search query default values"""
        query = SearchQuery(text="simple query")
        
        assert query.text == "simple query"
        assert query.vector is None
        assert query.filters == {}
        assert query.limit == 10
        assert query.min_score == 0.0
        assert query.location is None
        assert query.radius_km is None
        assert query.facets == []


class TestEmbeddingModels:
    """Test embedding model implementations"""
    
    def test_sentence_transformer_embedding(self):
        """Test SentenceTransformer embedding model"""
        model = SentenceTransformerEmbedding("all-MiniLM-L6-v2")
        
        # Test single text embedding
        text = "This is a test sentence for embedding"
        embedding = model.embed_text(text)
        
        assert isinstance(embedding, list)
        assert len(embedding) > 0
        assert all(isinstance(x, float) for x in embedding)
    
    def test_sentence_transformer_batch_embedding(self):
        """Test SentenceTransformer batch embedding"""
        model = SentenceTransformerEmbedding("all-MiniLM-L6-v2")
        
        texts = [
            "First test sentence",
            "Second test sentence",
            "Third test sentence"
        ]
        
        embeddings = model.embed_batch(texts)
        
        assert len(embeddings) == 3
        assert all(isinstance(emb, list) for emb in embeddings)
        assert all(len(emb) > 0 for emb in embeddings)
    
    @pytest.mark.skip(reason="Requires OpenAI API key")
    def test_openai_embedding(self):
        """Test OpenAI embedding model (requires API key)"""
        model = OpenAIEmbedding()
        
        text = "This is a test sentence for OpenAI embedding"
        embedding = model.embed_text(text)
        
        assert isinstance(embedding, list)
        assert len(embedding) > 0
        assert all(isinstance(x, float) for x in embedding)


class TestMockMongoClient:
    """Test mock MongoDB client functionality"""
    
    def test_mock_client_creation(self):
        """Test mock client creation and basic operations"""
        client = MockMongoClient()
        
        assert client.connected is True
        assert len(client.databases) == 0
        
        # Test database access
        db = client["test_db"]
        assert "test_db" in client.databases
        assert db.name == "test_db"
    
    def test_mock_collection_operations(self):
        """Test mock collection CRUD operations"""
        client = MockMongoClient()
        collection = client["test_db"]["test_collection"]
        
        # Test insert
        doc = {"_id": "test1", "content": "test content", "value": 42}
        result = collection.insert_one(doc)
        assert result.inserted_id == "test1"
        
        # Test find_one
        found_doc = collection.find_one({"_id": "test1"})
        assert found_doc["content"] == "test content"
        assert found_doc["value"] == 42
        
        # Test update
        update_result = collection.update_one(
            {"_id": "test1"},
            {"$set": {"value": 100}}
        )
        assert update_result.modified_count == 1
        
        # Verify update
        updated_doc = collection.find_one({"_id": "test1"})
        assert updated_doc["value"] == 100
        
        # Test delete
        delete_result = collection.delete_one({"_id": "test1"})
        assert delete_result.deleted_count == 1
        
        # Verify deletion
        deleted_doc = collection.find_one({"_id": "test1"})
        assert deleted_doc is None
    
    def test_mock_collection_filtering(self):
        """Test mock collection filtering capabilities"""
        client = MockMongoClient()
        collection = client["test_db"]["test_collection"]
        
        # Insert test documents
        docs = [
            {"_id": "doc1", "category": "A", "value": 10},
            {"_id": "doc2", "category": "B", "value": 20},
            {"_id": "doc3", "category": "A", "value": 30}
        ]
        
        for doc in docs:
            collection.insert_one(doc)
        
        # Test filtering
        a_docs = collection.find({"category": "A"})
        assert len(a_docs) == 2
        
        # Test count
        count = collection.count_documents({"category": "A"})
        assert count == 2


class TestMongoDBRAG:
    """Test MongoDBRAG main functionality"""
    
    @pytest.fixture
    def rag_system(self):
        """Create a test RAG system with mock client"""
        return MongoDBRAG(
            connection_string="mongodb://localhost:27017",
            database_name="test_db",
            collection_name="test_docs",
            mock_client=True
        )
    
    @pytest.fixture
    def sample_documents(self):
        """Create sample documents for testing"""
        return [
            Document(
                id="doc1",
                content="Artificial intelligence and machine learning are transforming technology",
                metadata={"category": "technology", "tags": ["AI", "ML"], "author": "alice"}
            ),
            Document(
                id="doc2",
                content="Climate change is affecting global weather patterns and agriculture",
                metadata={"category": "environment", "tags": ["climate", "weather"], "author": "bob"}
            ),
            Document(
                id="doc3",
                content="Quantum computing promises to revolutionize computational capabilities",
                metadata={"category": "technology", "tags": ["quantum", "computing"], "author": "charlie"}
            ),
            Document(
                id="doc4",
                content="Renewable energy sources are becoming more efficient and cost-effective",
                metadata={
                    "category": "environment", 
                    "tags": ["renewable", "energy"],
                    "author": "diana",
                    "location": [-122.4194, 37.7749]  # San Francisco
                }
            )
        ]
    
    @pytest.mark.asyncio
    async def test_add_document(self, rag_system, sample_documents):
        """Test adding a single document"""
        doc = sample_documents[0]
        
        doc_id = await rag_system.add_document(doc)
        
        assert doc_id == "doc1"
        assert doc.vector is not None
        assert len(doc.vector) > 0
        
        # Verify document was stored
        retrieved_doc = await rag_system.get_document("doc1")
        assert retrieved_doc is not None
        assert retrieved_doc.content == doc.content
    
    @pytest.mark.asyncio
    async def test_add_documents_batch(self, rag_system, sample_documents):
        """Test adding multiple documents in batch"""
        doc_ids = await rag_system.add_documents_batch(sample_documents)
        
        assert len(doc_ids) == 4
        assert all(doc.vector is not None for doc in sample_documents)
        
        # Verify all documents were stored
        for doc_id in doc_ids:
            retrieved_doc = await rag_system.get_document(doc_id)
            assert retrieved_doc is not None
    
    @pytest.mark.asyncio
    async def test_vector_search(self, rag_system, sample_documents):
        """Test vector similarity search"""
        # Add documents first
        await rag_system.add_documents_batch(sample_documents)
        
        # Create query vector
        query_text = "artificial intelligence technology"
        query_vector = rag_system.embedding_model.embed_text(query_text)
        
        # Perform vector search
        results = await rag_system.vector_search(query_vector, limit=2)
        
        assert len(results) <= 2
        assert all(isinstance(result, SearchResult) for result in results)
        assert all(result.search_type == "vector" for result in results)
        assert all(result.score >= 0 for result in results)
    
    @pytest.mark.asyncio
    async def test_text_search(self, rag_system, sample_documents):
        """Test full-text search"""
        # Add documents first
        await rag_system.add_documents_batch(sample_documents)
        
        # Perform text search
        results = await rag_system.text_search("artificial intelligence", limit=2)
        
        assert len(results) <= 2
        assert all(isinstance(result, SearchResult) for result in results)
        assert all(result.search_type == "text" for result in results)
    
    @pytest.mark.asyncio
    async def test_hybrid_search(self, rag_system, sample_documents):
        """Test hybrid search combining text and vector"""
        # Add documents first
        await rag_system.add_documents_batch(sample_documents)
        
        # Create hybrid search query
        query = SearchQuery(
            text="artificial intelligence",
            limit=3,
            filters={"metadata.category": "technology"}
        )
        
        # Perform hybrid search
        results = await rag_system.hybrid_search(query)
        
        assert len(results) <= 3
        assert all(isinstance(result, SearchResult) for result in results)
        assert all(result.search_type == "hybrid" for result in results)
    
    @pytest.mark.asyncio
    async def test_geospatial_search(self, rag_system, sample_documents):
        """Test geospatial search functionality"""
        # Add documents first
        await rag_system.add_documents_batch(sample_documents)
        
        # Search near San Francisco
        sf_location = (37.7749, -122.4194)
        results = await rag_system.geospatial_search(
            location=sf_location,
            radius_km=50  # 50km radius
        )
        
        assert isinstance(results, list)
        # Should find at least the document with SF location
        if results:
            assert all(isinstance(result, SearchResult) for result in results)
            assert all(result.search_type == "geo" for result in results)
    
    @pytest.mark.asyncio
    async def test_faceted_search(self, rag_system, sample_documents):
        """Test faceted search with aggregations"""
        # Add documents first
        await rag_system.add_documents_batch(sample_documents)
        
        # Create search query
        query = SearchQuery(text="technology", limit=10)
        facets = ["category", "author"]
        
        # Perform faceted search
        results, facet_counts = await rag_system.faceted_search(query, facets)
        
        assert isinstance(results, list)
        assert isinstance(facet_counts, dict)
        assert "category" in facet_counts
        assert "author" in facet_counts
        
        # Check facet structure
        for facet_name, counts in facet_counts.items():
            assert isinstance(counts, dict)
            assert all(isinstance(k, str) for k in counts.keys())
            assert all(isinstance(v, int) for v in counts.values())
    
    @pytest.mark.asyncio
    async def test_document_crud_operations(self, rag_system):
        """Test document CRUD operations"""
        # Create test document
        doc = Document(
            id="crud_test",
            content="This is a CRUD test document",
            metadata={"test": True, "version": 1}
        )
        
        # Create
        doc_id = await rag_system.add_document(doc)
        assert doc_id == "crud_test"
        
        # Read
        retrieved_doc = await rag_system.get_document("crud_test")
        assert retrieved_doc is not None
        assert retrieved_doc.content == doc.content
        
        # Update
        updates = {"content": "Updated CRUD test document", "metadata.version": 2}
        success = await rag_system.update_document("crud_test", updates)
        assert success is True
        
        # Verify update
        updated_doc = await rag_system.get_document("crud_test")
        assert updated_doc.content == "Updated CRUD test document"
        assert updated_doc.vector != doc.vector  # Vector should be regenerated
        
        # Delete
        success = await rag_system.delete_document("crud_test")
        assert success is True
        
        # Verify deletion
        deleted_doc = await rag_system.get_document("crud_test")
        assert deleted_doc is None
    
    @pytest.mark.asyncio
    async def test_search_with_filters(self, rag_system, sample_documents):
        """Test search with metadata filtering"""
        # Add documents first
        await rag_system.add_documents_batch(sample_documents)
        
        # Search with category filter
        query = SearchQuery(
            text="technology",
            filters={"metadata.category": "technology"},
            limit=5
        )
        
        results = await rag_system.hybrid_search(query)
        
        # Should only return technology documents
        for result in results:
            assert result.document.metadata["category"] == "technology"
    
    @pytest.mark.asyncio
    async def test_search_score_filtering(self, rag_system, sample_documents):
        """Test search with minimum score filtering"""
        # Add documents first
        await rag_system.add_documents_batch(sample_documents)
        
        query_vector = rag_system.embedding_model.embed_text("unrelated content xyz")
        
        # Search with high minimum score
        results = await rag_system.vector_search(
            query_vector, 
            limit=10, 
            min_score=0.9  # Very high threshold
        )
        
        # Should return fewer or no results due to high threshold
        assert len(results) <= len(sample_documents)
        assert all(result.score >= 0.9 for result in results)
    
    def test_collection_stats(self, rag_system):
        """Test collection statistics"""
        stats = rag_system.get_collection_stats()
        
        assert isinstance(stats, dict)
        assert "document_count" in stats
        assert "indexes" in stats
        assert "database" in stats
        assert "collection" in stats
        assert stats["database"] == "test_db"
        assert stats["collection"] == "test_docs"
    
    @pytest.mark.asyncio
    async def test_error_handling_duplicate_document(self, rag_system):
        """Test error handling for duplicate document IDs"""
        doc = Document(id="duplicate_test", content="First document")
        
        # Add first document
        await rag_system.add_document(doc)
        
        # Try to add document with same ID
        duplicate_doc = Document(id="duplicate_test", content="Second document")
        
        with pytest.raises(Exception):  # Should raise DuplicateKeyError
            await rag_system.add_document(duplicate_doc)
    
    @pytest.mark.asyncio
    async def test_error_handling_nonexistent_document(self, rag_system):
        """Test error handling for operations on nonexistent documents"""
        # Try to get nonexistent document
        doc = await rag_system.get_document("nonexistent")
        assert doc is None
        
        # Try to update nonexistent document
        success = await rag_system.update_document("nonexistent", {"content": "new"})
        assert success is False
        
        # Try to delete nonexistent document
        success = await rag_system.delete_document("nonexistent")
        assert success is False
    
    def test_context_manager(self):
        """Test RAG system as context manager"""
        with MongoDBRAG(
            connection_string="mongodb://localhost:27017",
            database_name="test_db",
            mock_client=True
        ) as rag:
            assert rag.client.connected is True
            stats = rag.get_collection_stats()
            assert isinstance(stats, dict)
        
        # Connection should be closed after context
        assert rag.client.connected is False


class TestMongoDBRAGAdvanced:
    """Test advanced MongoDB RAG functionality"""
    
    @pytest.fixture
    def rag_system(self):
        """Create a test RAG system with mock client"""
        return MongoDBRAG(
            connection_string="mongodb://localhost:27017",
            database_name="test_db",
            collection_name="test_docs",
            mock_client=True
        )
    
    @pytest.mark.asyncio
    async def test_large_batch_processing(self, rag_system):
        """Test processing large batches of documents"""
        # Create large batch of documents
        large_batch = []
        for i in range(100):
            doc = Document(
                id=f"batch_doc_{i}",
                content=f"This is batch document number {i} with unique content",
                metadata={"batch": True, "number": i, "category": f"category_{i % 5}"}
            )
            large_batch.append(doc)
        
        # Add batch
        doc_ids = await rag_system.add_documents_batch(large_batch)
        
        assert len(doc_ids) == 100
        assert all(doc.vector is not None for doc in large_batch)
        
        # Test search on large collection
        query = SearchQuery(text="batch document", limit=10)
        results = await rag_system.hybrid_search(query)
        
        assert len(results) <= 10
        assert all("batch document" in result.document.content.lower() for result in results)
    
    @pytest.mark.asyncio
    async def test_complex_aggregation_pipeline(self, rag_system):
        """Test complex aggregation pipelines"""
        # Add test documents with rich metadata
        docs = []
        for i in range(20):
            doc = Document(
                id=f"agg_doc_{i}",
                content=f"Document {i} about topic {i % 3}",
                metadata={
                    "topic": f"topic_{i % 3}",
                    "priority": i % 5,
                    "created_month": (i % 12) + 1,
                    "author": f"author_{i % 4}"
                }
            )
            docs.append(doc)
        
        await rag_system.add_documents_batch(docs)
        
        # Test faceted search with multiple facets
        query = SearchQuery(text="document", limit=20)
        facets = ["topic", "priority", "author"]
        
        results, facet_counts = await rag_system.faceted_search(query, facets)
        
        # Verify facet counts
        assert len(facet_counts["topic"]) == 3  # topic_0, topic_1, topic_2
        assert len(facet_counts["priority"]) == 5  # 0, 1, 2, 3, 4
        assert len(facet_counts["author"]) == 4  # author_0, author_1, author_2, author_3
    
    @pytest.mark.asyncio
    async def test_performance_with_large_vectors(self, rag_system):
        """Test performance with large vector dimensions"""
        # Create documents with large vectors
        large_vector_docs = []
        for i in range(10):
            # Simulate large vector (1536 dimensions like OpenAI)
            large_vector = np.random.rand(1536).tolist()
            doc = Document(
                id=f"large_vec_doc_{i}",
                content=f"Document {i} with large vector",
                vector=large_vector,
                metadata={"dimension": 1536}
            )
            large_vector_docs.append(doc)
        
        # Add documents
        doc_ids = await rag_system.add_documents_batch(large_vector_docs)
        assert len(doc_ids) == 10
        
        # Test vector search with large query vector
        query_vector = np.random.rand(1536).tolist()
        results = await rag_system.vector_search(query_vector, limit=5)
        
        assert len(results) <= 5
        assert all(result.document.vector is not None for result in results)
    
    @pytest.mark.asyncio
    async def test_concurrent_operations(self, rag_system):
        """Test concurrent document operations"""
        # Create tasks for concurrent document addition
        async def add_doc_batch(start_idx, count):
            docs = []
            for i in range(count):
                doc = Document(
                    id=f"concurrent_doc_{start_idx + i}",
                    content=f"Concurrent document {start_idx + i}",
                    metadata={"batch": start_idx // count}
                )
                docs.append(doc)
            return await rag_system.add_documents_batch(docs)
        
        # Run concurrent operations
        tasks = [
            add_doc_batch(0, 10),
            add_doc_batch(10, 10),
            add_doc_batch(20, 10)
        ]
        
        results = await asyncio.gather(*tasks)
        
        # Verify all documents were added
        total_docs = sum(len(result) for result in results)
        assert total_docs == 30
        
        # Verify concurrent search operations
        search_tasks = [
            rag_system.hybrid_search(SearchQuery(text="concurrent", limit=5)),
            rag_system.hybrid_search(SearchQuery(text="document", limit=5)),
            rag_system.hybrid_search(SearchQuery(text="batch", limit=5))
        ]
        
        search_results = await asyncio.gather(*search_tasks)
        assert all(isinstance(results, list) for results in search_results)


class TestMongoDBRAGExample:
    """Test the example usage class"""
    
    @pytest.mark.asyncio
    async def test_basic_example(self):
        """Test the basic example runs without errors"""
        try:
            await MongoDBRAGExample.basic_example()
            # If we get here, the example ran successfully
            assert True
        except Exception as e:
            pytest.fail(f"Basic example failed with error: {e}")


class TestIntegration:
    """Integration tests for the complete RAG system"""
    
    @pytest.mark.asyncio
    async def test_end_to_end_workflow(self):
        """Test complete end-to-end RAG workflow"""
        # Initialize system
        rag = MongoDBRAG(
            connection_string="mongodb://localhost:27017",
            database_name="integration_test",
            collection_name="documents",
            mock_client=True
        )
        
        try:
            # 1. Add diverse documents
            documents = [
                Document(
                    id="research_1",
                    content="Machine learning algorithms are used in natural language processing for text analysis",
                    metadata={
                        "category": "research",
                        "field": "AI",
                        "year": 2023,
                        "author": "Dr. Smith",
                        "location": [-74.0060, 40.7128]  # New York
                    }
                ),
                Document(
                    id="tutorial_1",
                    content="Python programming tutorial for beginners covering basic syntax and data structures",
                    metadata={
                        "category": "tutorial", 
                        "field": "programming",
                        "year": 2023,
                        "author": "Jane Doe",
                        "location": [-122.4194, 37.7749]  # San Francisco
                    }
                ),
                Document(
                    id="news_1",
                    content="Recent advances in quantum computing show promising results for cryptography applications",
                    metadata={
                        "category": "news",
                        "field": "quantum",
                        "year": 2024,
                        "author": "Tech Reporter",
                        "location": [-71.0589, 42.3601]  # Boston
                    }
                )
            ]
            
            # 2. Batch add documents
            doc_ids = await rag.add_documents_batch(documents)
            assert len(doc_ids) == 3
            
            # 3. Test various search types
            
            # Vector search
            query_vector = rag.embedding_model.embed_text("machine learning artificial intelligence")
            vector_results = await rag.vector_search(query_vector, limit=2)
            assert len(vector_results) <= 2
            
            # Text search
            text_results = await rag.text_search("programming tutorial", limit=2)
            assert len(text_results) <= 2
            
            # Hybrid search with filters
            hybrid_query = SearchQuery(
                text="quantum computing",
                filters={"metadata.year": 2024},
                limit=5
            )
            hybrid_results = await rag.hybrid_search(hybrid_query)
            assert all(result.document.metadata["year"] == 2024 for result in hybrid_results)
            
            # Geospatial search
            geo_results = await rag.geospatial_search(
                location=(37.7749, -122.4194),  # San Francisco
                radius_km=100
            )
            assert isinstance(geo_results, list)
            
            # Faceted search
            facet_query = SearchQuery(text="programming", limit=10)
            facet_results, facet_counts = await rag.faceted_search(
                facet_query, 
                ["category", "field", "year"]
            )
            assert isinstance(facet_results, list)
            assert isinstance(facet_counts, dict)
            
            # 4. Test document updates
            update_success = await rag.update_document(
                "research_1",
                {"metadata.updated": True, "content": "Updated machine learning content"}
            )
            assert update_success is True
            
            # Verify update
            updated_doc = await rag.get_document("research_1")
            assert updated_doc.metadata.get("updated") is True
            assert "Updated" in updated_doc.content
            
            # 5. Test collection statistics
            stats = rag.get_collection_stats()
            assert stats["document_count"] == 3
            
            # 6. Test document deletion
            delete_success = await rag.delete_document("news_1")
            assert delete_success is True
            
            # Verify deletion
            deleted_doc = await rag.get_document("news_1")
            assert deleted_doc is None
            
            # Final stats check
            final_stats = rag.get_collection_stats()
            assert final_stats["document_count"] == 2
            
        finally:
            rag.close()


# Test runner for standalone execution
if __name__ == "__main__":
    # Run specific test classes
    pytest.main([
        __file__,
        "-v",
        "--tb=short",
        "--asyncio-mode=auto"
    ])