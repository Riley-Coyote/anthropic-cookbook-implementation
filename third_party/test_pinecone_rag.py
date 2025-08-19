"""
Comprehensive test suite for Pinecone RAG implementation.

This module contains extensive tests covering all aspects of the RAG system:
- Document chunking and processing
- Embedding generation and vector operations
- Search functionality (semantic and hybrid)
- Index management
- Error handling and edge cases
- Performance optimization features

Run with: python -m pytest test_pinecone_rag.py -v
"""

import pytest
import numpy as np
from unittest.mock import Mock, patch
from typing import List, Dict, Any
import tempfile
import json

from pinecone_rag import (
    PineconeRAG, PineconeConfig, Document, Chunk, SearchResult,
    DocumentChunker, QueryAugmenter, ResultReranker,
    MockPineconeClient, MockPineconeIndex, MockEmbeddingClient,
    create_sample_documents
)


class TestPineconeConfig:
    """Test configuration class."""
    
    def test_default_config(self):
        """Test default configuration values."""
        config = PineconeConfig()
        
        assert config.index_name == "rag-index"
        assert config.embedding_dimension == 1536
        assert config.similarity_metric == "cosine"
        assert config.top_k == 10
        assert config.chunk_size == 1000
        assert config.chunk_overlap == 200
        assert config.batch_size == 100
    
    def test_custom_config(self):
        """Test custom configuration values."""
        config = PineconeConfig(
            index_name="custom-index",
            embedding_dimension=768,
            similarity_metric="dotproduct",
            top_k=5,
            chunk_size=500
        )
        
        assert config.index_name == "custom-index"
        assert config.embedding_dimension == 768
        assert config.similarity_metric == "dotproduct"
        assert config.top_k == 5
        assert config.chunk_size == 500


class TestDocument:
    """Test Document data structure."""
    
    def test_document_creation(self):
        """Test basic document creation."""
        doc = Document(
            id="test-doc",
            content="This is test content",
            metadata={"category": "test"}
        )
        
        assert doc.id == "test-doc"
        assert doc.content == "This is test content"
        assert doc.metadata["category"] == "test"
        assert doc.embedding is None
        assert doc.created_at is not None
    
    def test_document_with_embedding(self):
        """Test document with embedding."""
        embedding = [0.1, 0.2, 0.3]
        doc = Document(
            id="test-doc",
            content="Test content",
            embedding=embedding
        )
        
        assert doc.embedding == embedding


class TestDocumentChunker:
    """Test document chunking functionality."""
    
    def test_chunker_initialization(self):
        """Test chunker initialization."""
        chunker = DocumentChunker(chunk_size=100, overlap=20)
        
        assert chunker.chunk_size == 100
        assert chunker.overlap == 20
    
    def test_small_document_chunking(self):
        """Test chunking of small document that fits in one chunk."""
        chunker = DocumentChunker(chunk_size=100, overlap=20)
        doc = Document(id="small-doc", content="This is a small document.")
        
        chunks = chunker.chunk_document(doc)
        
        assert len(chunks) == 1
        assert chunks[0].id == "small-doc_chunk_0"
        assert chunks[0].document_id == "small-doc"
        assert chunks[0].content == "This is a small document."
        assert chunks[0].chunk_index == 0
        assert chunks[0].metadata["total_chunks"] == 1
    
    def test_large_document_chunking(self):
        """Test chunking of large document requiring multiple chunks."""
        chunker = DocumentChunker(chunk_size=10, overlap=3)
        
        # Create document with 25 words
        words = [f"word{i}" for i in range(25)]
        content = " ".join(words)
        doc = Document(id="large-doc", content=content)
        
        chunks = chunker.chunk_document(doc)
        
        assert len(chunks) > 1
        assert all(chunk.document_id == "large-doc" for chunk in chunks)
        assert all(f"large-doc_chunk_{i}" == chunks[i].id for i in range(len(chunks)))
        assert all(chunk.metadata["total_chunks"] == len(chunks) for chunk in chunks)
    
    def test_chunk_text_method(self):
        """Test direct text chunking method."""
        chunker = DocumentChunker(chunk_size=5, overlap=2)
        text = "This is a test text for chunking."
        
        chunks = chunker.chunk_text(text)
        
        assert len(chunks) > 1
        assert all(chunk.document_id for chunk in chunks)
        assert chunks[0].chunk_index == 0
    
    def test_chunk_overlap(self):
        """Test that chunks have proper overlap."""
        chunker = DocumentChunker(chunk_size=5, overlap=2)
        text = "word1 word2 word3 word4 word5 word6 word7 word8"
        
        chunks = chunker.chunk_text(text)
        
        if len(chunks) > 1:
            # Check that there's overlap between consecutive chunks
            words_chunk1 = chunks[0].content.split()
            words_chunk2 = chunks[1].content.split()
            
            # Should have some overlapping words
            overlap_words = set(words_chunk1[-2:]).intersection(set(words_chunk2[:2]))
            assert len(overlap_words) > 0


class TestMockEmbeddingClient:
    """Test mock embedding client."""
    
    def test_embedding_creation(self):
        """Test single embedding creation."""
        client = MockEmbeddingClient(dimension=10)
        
        embedding = client.create_embedding("test text")
        
        assert len(embedding) == 10
        assert isinstance(embedding, list)
        assert all(isinstance(x, float) for x in embedding)
        
        # Test reproducibility
        embedding2 = client.create_embedding("test text")
        assert embedding == embedding2
    
    def test_batch_embedding_creation(self):
        """Test batch embedding creation."""
        client = MockEmbeddingClient(dimension=5)
        texts = ["text1", "text2", "text3"]
        
        embeddings = client.create_embeddings(texts)
        
        assert len(embeddings) == 3
        assert all(len(emb) == 5 for emb in embeddings)
        
        # Different texts should have different embeddings
        assert embeddings[0] != embeddings[1]
        assert embeddings[1] != embeddings[2]
    
    def test_embedding_normalization(self):
        """Test that embeddings are normalized."""
        client = MockEmbeddingClient(dimension=100)
        
        embedding = client.create_embedding("test")
        norm = np.linalg.norm(embedding)
        
        # Should be approximately normalized (within floating point precision)
        assert abs(norm - 1.0) < 1e-10


class TestMockPineconeIndex:
    """Test mock Pinecone index."""
    
    def test_index_creation(self):
        """Test index creation."""
        index = MockPineconeIndex("test-index", 10, "cosine")
        
        assert index.name == "test-index"
        assert index.dimension == 10
        assert index.metric == "cosine"
        assert len(index.vectors) == 0
    
    def test_vector_upsert(self):
        """Test vector upsert operation."""
        index = MockPineconeIndex("test-index", 3, "cosine")
        
        vectors = [
            ("id1", [0.1, 0.2, 0.3], {"text": "first"}),
            ("id2", [0.4, 0.5, 0.6], {"text": "second"})
        ]
        
        index.upsert(vectors)
        
        assert len(index.vectors) == 2
        assert "id1" in index.vectors
        assert "id2" in index.vectors
        assert index.metadata["id1"]["text"] == "first"
        assert index.metadata["id2"]["text"] == "second"
    
    def test_vector_query(self):
        """Test vector query operation."""
        index = MockPineconeIndex("test-index", 3, "cosine")
        
        # Add vectors
        vectors = [
            ("id1", [1.0, 0.0, 0.0], {"text": "first"}),
            ("id2", [0.0, 1.0, 0.0], {"text": "second"}),
            ("id3", [0.0, 0.0, 1.0], {"text": "third"})
        ]
        index.upsert(vectors)
        
        # Query with vector similar to first
        query_vector = [0.9, 0.1, 0.0]
        results = index.query(query_vector, top_k=2, include_metadata=True)
        
        assert len(results["matches"]) == 2
        assert results["matches"][0]["id"] == "id1"  # Should be most similar
        assert results["matches"][0]["score"] > results["matches"][1]["score"]
        assert "metadata" in results["matches"][0]
    
    def test_vector_query_with_filter(self):
        """Test vector query with metadata filter."""
        index = MockPineconeIndex("test-index", 2, "cosine")
        
        vectors = [
            ("id1", [1.0, 0.0], {"category": "A", "value": 10}),
            ("id2", [0.8, 0.2], {"category": "B", "value": 20}),
            ("id3", [0.9, 0.1], {"category": "A", "value": 30})
        ]
        index.upsert(vectors)
        
        # Query with filter
        query_vector = [1.0, 0.0]
        filter_dict = {"category": "A"}
        results = index.query(query_vector, top_k=5, filter=filter_dict)
        
        assert len(results["matches"]) == 2  # Only category A results
        matching_ids = [match["id"] for match in results["matches"]]
        assert "id1" in matching_ids
        assert "id3" in matching_ids
        assert "id2" not in matching_ids
    
    def test_vector_deletion(self):
        """Test vector deletion."""
        index = MockPineconeIndex("test-index", 2, "cosine")
        
        vectors = [
            ("id1", [1.0, 0.0], {"text": "first"}),
            ("id2", [0.0, 1.0], {"text": "second"})
        ]
        index.upsert(vectors)
        
        assert len(index.vectors) == 2
        
        index.delete(["id1"])
        
        assert len(index.vectors) == 1
        assert "id1" not in index.vectors
        assert "id2" in index.vectors
    
    def test_index_stats(self):
        """Test index statistics."""
        index = MockPineconeIndex("test-index", 5, "cosine")
        
        stats = index.describe_index_stats()
        assert stats["total_vector_count"] == 0
        assert stats["dimension"] == 5
        
        # Add vectors and check stats update
        vectors = [("id1", [1, 0, 0, 0, 0], {})]
        index.upsert(vectors)
        
        stats = index.describe_index_stats()
        assert stats["total_vector_count"] == 1


class TestMockPineconeClient:
    """Test mock Pinecone client."""
    
    def test_client_creation(self):
        """Test client creation."""
        client = MockPineconeClient()
        
        assert len(client.indexes) == 0
        assert client.list_indexes() == []
    
    def test_index_creation_and_listing(self):
        """Test index creation and listing."""
        client = MockPineconeClient()
        
        client.create_index("test-index", 10, "cosine")
        
        indexes = client.list_indexes()
        assert "test-index" in indexes
        
        # Test duplicate creation
        with pytest.raises(ValueError, match="already exists"):
            client.create_index("test-index", 10, "cosine")
    
    def test_index_description(self):
        """Test index description."""
        client = MockPineconeClient()
        
        client.create_index("test-index", 10, "cosine")
        description = client.describe_index("test-index")
        
        assert description["name"] == "test-index"
        assert description["status"]["ready"] is True
        
        # Test non-existent index
        with pytest.raises(ValueError, match="not found"):
            client.describe_index("non-existent")
    
    def test_index_deletion(self):
        """Test index deletion."""
        client = MockPineconeClient()
        
        client.create_index("test-index", 10, "cosine")
        assert "test-index" in client.list_indexes()
        
        client.delete_index("test-index")
        assert "test-index" not in client.list_indexes()
    
    def test_index_access(self):
        """Test index access."""
        client = MockPineconeClient()
        
        client.create_index("test-index", 10, "cosine")
        index = client.Index("test-index")
        
        assert isinstance(index, MockPineconeIndex)
        assert index.name == "test-index"
        
        # Test non-existent index
        with pytest.raises(ValueError, match="not found"):
            client.Index("non-existent")


class TestQueryAugmenter:
    """Test query augmentation functionality."""
    
    def test_basic_augmentation(self):
        """Test basic query augmentation."""
        augmenter = QueryAugmenter()
        
        queries = augmenter.augment_query("science research")
        
        assert "science research" in queries
        assert len(queries) <= 5
        assert all(isinstance(q, str) for q in queries)
    
    def test_synonym_replacement(self):
        """Test synonym replacement in queries."""
        augmenter = QueryAugmenter()
        
        queries = augmenter.augment_query("science education")
        
        # Should include original query
        assert "science education" in queries
        
        # Should include variations with synonyms
        augmented = [q for q in queries if q != "science education"]
        assert len(augmented) > 0
    
    def test_question_variations(self):
        """Test question variations."""
        augmenter = QueryAugmenter()
        
        queries = augmenter.augment_query("machine learning")
        
        # Should include question variations
        question_queries = [q for q in queries if "?" in q]
        assert len(question_queries) > 0


class TestResultReranker:
    """Test result reranking functionality."""
    
    def test_basic_reranking(self):
        """Test basic result reranking."""
        reranker = ResultReranker()
        
        results = [
            SearchResult("doc1", "chunk1", "important scientific research", 0.8),
            SearchResult("doc2", "chunk2", "minor details about research", 0.9),
            SearchResult("doc3", "chunk3", "key findings in science", 0.7)
        ]
        
        reranked = reranker.rerank(results, "science research")
        
        assert len(reranked) == 3
        assert all(hasattr(r, 'rank') for r in reranked)
        assert reranked[0].rank == 1
        assert reranked[1].rank == 2
        assert reranked[2].rank == 3
    
    def test_keyword_boosting(self):
        """Test keyword boosting in reranking."""
        reranker = ResultReranker()
        
        results = [
            SearchResult("doc1", "chunk1", "some unrelated content", 0.9),
            SearchResult("doc2", "chunk2", "important key findings", 0.7)
        ]
        
        reranked = reranker.rerank(results, "findings")
        
        # Result with boost keywords should rank higher despite lower initial score
        assert reranked[0].document_id == "doc2"
    
    def test_metadata_boosting(self):
        """Test metadata-based boosting."""
        reranker = ResultReranker()
        
        results = [
            SearchResult("doc1", "chunk1", "content", 0.8, {"importance": 2.0}),
            SearchResult("doc2", "chunk2", "content", 0.9, {"importance": 0.5})
        ]
        
        reranked = reranker.rerank(results, "content")
        
        # Higher importance should boost ranking
        assert reranked[0].document_id == "doc1"


class TestPineconeRAG:
    """Test main PineconeRAG class."""
    
    def test_rag_initialization(self):
        """Test RAG system initialization."""
        config = PineconeConfig(index_name="test-index")
        rag = PineconeRAG(config=config, use_mock=True)
        
        assert rag.config.index_name == "test-index"
        assert rag.use_mock is True
        assert rag.pinecone_client is not None
        assert rag.embedding_client is not None
        assert isinstance(rag.chunker, DocumentChunker)
    
    def test_index_creation(self):
        """Test index creation."""
        rag = PineconeRAG(use_mock=True)
        
        # Test creating new index
        created = rag.create_index("new-index")
        assert created is True
        
        # Test creating existing index
        created_again = rag.create_index("new-index")
        assert created_again is False
    
    def test_index_connection(self):
        """Test index connection."""
        rag = PineconeRAG(use_mock=True)
        
        rag.create_index("test-index")
        rag.connect_to_index("test-index")
        
        assert rag.index is not None
        assert rag.index.name == "test-index"
    
    def test_add_documents(self):
        """Test adding documents to index."""
        rag = PineconeRAG(use_mock=True)
        rag.create_index()
        rag.connect_to_index()
        
        documents = [
            Document("doc1", "This is the first document", {"category": "test"}),
            Document("doc2", "This is the second document", {"category": "test"})
        ]
        
        stats = rag.add_documents(documents)
        
        assert stats["documents"] == 2
        assert stats["chunks"] >= 2  # At least one chunk per document
        assert stats["vectors"] >= 2
    
    def test_add_texts(self):
        """Test adding texts directly."""
        rag = PineconeRAG(use_mock=True)
        rag.create_index()
        rag.connect_to_index()
        
        texts = ["First text", "Second text"]
        metadatas = [{"type": "test1"}, {"type": "test2"}]
        ids = ["text1", "text2"]
        
        stats = rag.add_texts(texts, metadatas, ids)
        
        assert stats["documents"] == 2
        assert stats["vectors"] >= 2
    
    def test_search_functionality(self):
        """Test basic search functionality."""
        rag = PineconeRAG(use_mock=True)
        rag.create_index()
        rag.connect_to_index()
        
        # Add sample documents
        documents = create_sample_documents()[:3]  # Use first 3 for faster testing
        rag.add_documents(documents)
        
        # Perform search
        results = rag.search("artificial intelligence", top_k=2)
        
        assert len(results) <= 2
        assert all(isinstance(r, SearchResult) for r in results)
        assert all(r.score > 0 for r in results)
    
    def test_search_with_filter(self):
        """Test search with metadata filter."""
        rag = PineconeRAG(use_mock=True)
        rag.create_index()
        rag.connect_to_index()
        
        documents = create_sample_documents()[:3]
        rag.add_documents(documents)
        
        # Search with category filter
        results = rag.search(
            "technology",
            top_k=5,
            filter={"category": "technology"}
        )
        
        # All results should have technology category
        for result in results:
            assert result.metadata.get("category") == "technology"
    
    def test_hybrid_search(self):
        """Test hybrid search functionality."""
        rag = PineconeRAG(use_mock=True)
        rag.create_index()
        rag.connect_to_index()
        
        documents = create_sample_documents()
        rag.add_documents(documents)
        
        # Perform hybrid search
        filters = [
            {"category": "technology"},
            {"importance": {"$gte": 0.8}}
        ]
        
        results = rag.hybrid_search(
            "computing systems",
            metadata_filters=filters,
            weights=[0.6, 0.4],
            top_k=3
        )
        
        assert len(results) <= 3
        assert all(isinstance(r, SearchResult) for r in results)
    
    def test_batch_search(self):
        """Test batch search functionality."""
        rag = PineconeRAG(use_mock=True)
        rag.create_index()
        rag.connect_to_index()
        
        documents = create_sample_documents()[:2]  # Smaller set for faster testing
        rag.add_documents(documents)
        
        queries = ["artificial intelligence", "climate change"]
        
        results = rag.batch_search(queries, top_k=2, max_workers=2)
        
        assert len(results) == 2
        assert all(isinstance(r, list) for r in results)
    
    def test_index_stats(self):
        """Test getting index statistics."""
        rag = PineconeRAG(use_mock=True)
        rag.create_index()
        rag.connect_to_index()
        
        stats = rag.get_index_stats()
        
        assert "total_vector_count" in stats
        assert "dimension" in stats
        assert stats["total_vector_count"] >= 0
    
    def test_error_handling_no_index(self):
        """Test error handling when index is not connected."""
        rag = PineconeRAG(use_mock=True)
        
        with pytest.raises(ValueError, match="Index not connected"):
            rag.search("test query")
        
        with pytest.raises(ValueError, match="Index not connected"):
            rag.add_documents([])
        
        with pytest.raises(ValueError, match="Index not connected"):
            rag.get_index_stats()


class TestIntegration:
    """Integration tests for the complete system."""
    
    def test_end_to_end_workflow(self):
        """Test complete end-to-end workflow."""
        # Initialize system
        config = PineconeConfig(
            index_name="integration-test",
            chunk_size=100,
            top_k=3
        )
        rag = PineconeRAG(config=config, use_mock=True)
        
        # Setup index
        rag.create_index()
        rag.connect_to_index()
        
        # Add documents
        documents = create_sample_documents()
        stats = rag.add_documents(documents)
        
        assert stats["documents"] == len(documents)
        assert stats["vectors"] > 0
        
        # Perform various searches
        basic_results = rag.search("artificial intelligence")
        assert len(basic_results) > 0
        
        filtered_results = rag.search(
            "technology",
            filter={"category": "technology"}
        )
        assert all(r.metadata.get("category") == "technology" 
                  for r in filtered_results)
        
        # Test hybrid search
        hybrid_results = rag.hybrid_search(
            "advanced computing",
            metadata_filters=[{"category": "technology"}, {"importance": {"$gte": 0.8}}],
            top_k=2
        )
        assert len(hybrid_results) <= 2
        
        # Check final stats
        final_stats = rag.get_index_stats()
        assert final_stats["total_vector_count"] > 0
    
    def test_large_document_processing(self):
        """Test processing of large documents with multiple chunks."""
        config = PineconeConfig(chunk_size=50, chunk_overlap=10)  # Small chunks
        rag = PineconeRAG(config=config, use_mock=True)
        
        rag.create_index()
        rag.connect_to_index()
        
        # Create large document
        large_content = " ".join([f"This is sentence number {i} in a very long document." 
                                for i in range(100)])
        large_doc = Document("large-doc", large_content, {"type": "large"})
        
        stats = rag.add_documents([large_doc])
        
        # Should create multiple chunks
        assert stats["chunks"] > 1
        assert stats["vectors"] > 1
        
        # Search should find relevant chunks
        results = rag.search("sentence number", top_k=5)
        assert len(results) > 0
    
    def test_performance_with_many_documents(self):
        """Test performance with many documents."""
        rag = PineconeRAG(use_mock=True)
        rag.create_index()
        rag.connect_to_index()
        
        # Create many small documents
        documents = []
        for i in range(50):  # Reduced for testing speed
            doc = Document(
                f"doc-{i}",
                f"This is document {i} about topic {i % 5}",
                {"topic": i % 5, "doc_num": i}
            )
            documents.append(doc)
        
        # Add in batches
        stats = rag.add_documents(documents, batch_size=10)
        
        assert stats["documents"] == 50
        assert stats["vectors"] >= 50
        
        # Search should work efficiently
        results = rag.search("topic", top_k=10)
        assert len(results) <= 10
        
        # Filtered search should work
        filtered_results = rag.search("document", filter={"topic": 1}, top_k=20)
        assert all(r.metadata.get("topic") == 1 for r in filtered_results)


def test_create_sample_documents():
    """Test sample document creation function."""
    documents = create_sample_documents()
    
    assert len(documents) == 5
    assert all(isinstance(doc, Document) for doc in documents)
    assert all(doc.id for doc in documents)
    assert all(doc.content for doc in documents)
    assert all(doc.metadata for doc in documents)
    
    # Check unique IDs
    ids = [doc.id for doc in documents]
    assert len(set(ids)) == len(ids)


if __name__ == "__main__":
    # Run specific test groups
    import sys
    
    if len(sys.argv) > 1:
        test_class = sys.argv[1]
        if test_class == "unit":
            pytest.main(["-v", "-k", "not Integration"])
        elif test_class == "integration":
            pytest.main(["-v", "-k", "Integration"])
        else:
            pytest.main(["-v"])
    else:
        # Run all tests
        pytest.main(["-v", __file__])