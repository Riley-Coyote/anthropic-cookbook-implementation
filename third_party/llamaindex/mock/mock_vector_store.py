"""
Mock vector store implementations for testing and development.
"""

import numpy as np
from typing import Any, Dict, List, Optional, Union
import time

from .mock_embeddings import MockEmbedding
from .mock_documents import MockDocument


class MockVectorStore:
    """
    Mock vector store implementation for testing.
    
    This provides the basic functionality of a vector store without
    requiring external dependencies or storage systems.
    """
    
    def __init__(self, embed_model: Optional[MockEmbedding] = None):
        """
        Initialize mock vector store.
        
        Args:
            embed_model: Embedding model to use
        """
        self.embed_model = embed_model or MockEmbedding()
        self.vectors = []
        self.documents = []
        self.metadata = []
        self.id_to_index = {}
    
    def add(self, documents: List[MockDocument]) -> List[str]:
        """
        Add documents to the vector store.
        
        Args:
            documents: List of documents to add
            
        Returns:
            List of document IDs
        """
        doc_ids = []
        
        for doc in documents:
            # Generate embedding
            embedding = self.embed_model.get_text_embedding(doc.text)
            
            # Store document and vector
            doc_id = doc.id_ if hasattr(doc, 'id_') else str(len(self.documents))
            
            self.vectors.append(embedding)
            self.documents.append(doc)
            self.metadata.append(doc.metadata if hasattr(doc, 'metadata') else {})
            self.id_to_index[doc_id] = len(self.documents) - 1
            
            doc_ids.append(doc_id)
        
        return doc_ids
    
    def query(self, query_text: str, top_k: int = 5) -> List[Dict[str, Any]]:
        """
        Query the vector store for similar documents.
        
        Args:
            query_text: Query text
            top_k: Number of top results to return
            
        Returns:
            List of query results with documents and scores
        """
        if not self.vectors:
            return []
        
        # Get query embedding
        query_embedding = self.embed_model.get_text_embedding(query_text)
        
        # Calculate similarities
        similarities = []
        for i, doc_vector in enumerate(self.vectors):
            similarity = self._cosine_similarity(query_embedding, doc_vector)
            similarities.append((i, similarity))
        
        # Sort by similarity and get top k
        similarities.sort(key=lambda x: x[1], reverse=True)
        top_results = similarities[:top_k]
        
        # Format results
        results = []
        for idx, score in top_results:
            result = {
                'document': self.documents[idx],
                'score': score,
                'metadata': self.metadata[idx],
                'id': list(self.id_to_index.keys())[idx] if self.id_to_index else str(idx)
            }
            results.append(result)
        
        return results
    
    def _cosine_similarity(self, vec1: List[float], vec2: List[float]) -> float:
        """Calculate cosine similarity between two vectors."""
        vec1_np = np.array(vec1)
        vec2_np = np.array(vec2)
        
        dot_product = np.dot(vec1_np, vec2_np)
        norm1 = np.linalg.norm(vec1_np)
        norm2 = np.linalg.norm(vec2_np)
        
        if norm1 == 0 or norm2 == 0:
            return 0.0
        
        return dot_product / (norm1 * norm2)
    
    def get_by_id(self, doc_id: str) -> Optional[MockDocument]:
        """Get document by ID."""
        if doc_id in self.id_to_index:
            idx = self.id_to_index[doc_id]
            return self.documents[idx]
        return None
    
    def delete(self, doc_id: str) -> bool:
        """Delete document by ID."""
        if doc_id in self.id_to_index:
            idx = self.id_to_index[doc_id]
            
            # Remove from all lists
            del self.vectors[idx]
            del self.documents[idx]
            del self.metadata[idx]
            del self.id_to_index[doc_id]
            
            # Update indices
            for key, value in self.id_to_index.items():
                if value > idx:
                    self.id_to_index[key] = value - 1
            
            return True
        
        return False
    
    def get_stats(self) -> Dict[str, Any]:
        """Get vector store statistics."""
        return {
            'num_documents': len(self.documents),
            'num_vectors': len(self.vectors),
            'embedding_dimension': len(self.vectors[0]) if self.vectors else 0,
            'storage_type': 'mock'
        }


class MockVectorStoreIndex:
    """
    Mock vector store index that mimics LlamaIndex's VectorStoreIndex.
    
    This provides the interface and behavior expected by LlamaIndex
    patterns without requiring the actual library.
    """
    
    def __init__(self, documents: List[MockDocument], 
                 embed_model: Optional[MockEmbedding] = None,
                 vector_store: Optional[MockVectorStore] = None):
        """
        Initialize mock vector store index.
        
        Args:
            documents: List of documents to index
            embed_model: Embedding model to use
            vector_store: Vector store to use (creates new if None)
        """
        self.embed_model = embed_model or MockEmbedding()
        self.vector_store = vector_store or MockVectorStore(self.embed_model)
        self.documents = documents
        
        # Index documents
        if documents:
            self.vector_store.add(documents)
    
    @classmethod
    def from_documents(cls, documents: List[MockDocument], 
                      embed_model: Optional[MockEmbedding] = None,
                      **kwargs) -> 'MockVectorStoreIndex':
        """
        Create index from documents.
        
        Args:
            documents: List of documents to index
            embed_model: Embedding model to use
            **kwargs: Additional arguments (ignored in mock)
            
        Returns:
            MockVectorStoreIndex instance
        """
        return cls(documents, embed_model)
    
    def as_query_engine(self, similarity_top_k: int = 3, 
                       **kwargs) -> 'MockQueryEngine':
        """
        Create a query engine from the index.
        
        Args:
            similarity_top_k: Number of top similar documents to retrieve
            **kwargs: Additional arguments
            
        Returns:
            MockQueryEngine instance
        """
        return MockQueryEngine(
            vector_store=self.vector_store,
            embed_model=self.embed_model,
            similarity_top_k=similarity_top_k,
            **kwargs
        )
    
    def insert(self, document: MockDocument) -> str:
        """Insert a new document into the index."""
        return self.vector_store.add([document])[0]
    
    def update(self, document: MockDocument):
        """Update an existing document in the index."""
        # Simple implementation: delete and re-add
        if hasattr(document, 'id_'):
            self.vector_store.delete(document.id_)
        self.vector_store.add([document])
    
    def delete(self, doc_id: str) -> bool:
        """Delete a document from the index."""
        return self.vector_store.delete(doc_id)
    
    def get_stats(self) -> Dict[str, Any]:
        """Get index statistics."""
        stats = self.vector_store.get_stats()
        stats.update({
            'index_type': 'mock_vector_store',
            'embedding_model': self.embed_model.model_name
        })
        return stats


class MockQueryEngine:
    """
    Mock query engine that performs retrieval and generation.
    """
    
    def __init__(self, vector_store: MockVectorStore, 
                 embed_model: MockEmbedding,
                 similarity_top_k: int = 3,
                 llm: Optional[Any] = None,
                 response_mode: str = "compact",
                 **kwargs):
        """
        Initialize mock query engine.
        
        Args:
            vector_store: Vector store for retrieval
            embed_model: Embedding model
            similarity_top_k: Number of documents to retrieve
            llm: Language model for generation
            response_mode: Response generation mode
            **kwargs: Additional arguments
        """
        self.vector_store = vector_store
        self.embed_model = embed_model
        self.similarity_top_k = similarity_top_k
        self.response_mode = response_mode
        
        # Import and use mock LLM if none provided
        if llm is None:
            from .mock_llm import MockAnthropicLLM
            self.llm = MockAnthropicLLM()
        else:
            self.llm = llm
        
        # Performance tracking
        self.query_count = 0
        self.total_time = 0.0
    
    def query(self, query_str: str, **kwargs) -> 'MockQueryResponse':
        """
        Execute a query.
        
        Args:
            query_str: Query string
            **kwargs: Additional arguments
            
        Returns:
            MockQueryResponse object
        """
        start_time = time.time()
        
        # Retrieve relevant documents
        results = self.vector_store.query(query_str, self.similarity_top_k)
        
        # Extract documents and create context
        retrieved_docs = [result['document'] for result in results]
        context_parts = []
        
        for i, result in enumerate(results):
            doc = result['document']
            score = result['score']
            context_parts.append(f"Document {i+1} (score: {score:.3f}):\n{doc.text}")
        
        context = "\n\n".join(context_parts)
        
        # Generate response using LLM
        if context:
            prompt = f"Context:\n{context}\n\nQuery: {query_str}\n\nAnswer based on the provided context:"
        else:
            prompt = f"Query: {query_str}\n\nAnswer:"
        
        if hasattr(self.llm, 'complete'):
            response_obj = self.llm.complete(prompt)
            response_text = str(response_obj)
        else:
            response_text = self.llm.generate(prompt)
        
        # Track performance
        execution_time = time.time() - start_time
        self.query_count += 1
        self.total_time += execution_time
        
        return MockQueryResponse(
            response=response_text,
            source_nodes=retrieved_docs,
            metadata={
                'query': query_str,
                'num_retrieved': len(retrieved_docs),
                'execution_time': execution_time,
                'retrieval_scores': [r['score'] for r in results]
            }
        )
    
    async def aquery(self, query_str: str, **kwargs) -> 'MockQueryResponse':
        """Async version of query (just calls regular query in mock)."""
        return self.query(query_str, **kwargs)
    
    def get_stats(self) -> Dict[str, Any]:
        """Get query engine statistics."""
        avg_time = self.total_time / max(1, self.query_count)
        
        return {
            'total_queries': self.query_count,
            'total_time': self.total_time,
            'average_time': avg_time,
            'similarity_top_k': self.similarity_top_k,
            'response_mode': self.response_mode,
            'vector_store_stats': self.vector_store.get_stats()
        }


class MockQueryResponse:
    """Mock query response object."""
    
    def __init__(self, response: str, source_nodes: List[MockDocument] = None,
                 metadata: Optional[Dict[str, Any]] = None):
        """
        Initialize mock query response.
        
        Args:
            response: Response text
            source_nodes: Source documents used
            metadata: Additional metadata
        """
        self.response = response
        self.source_nodes = source_nodes or []
        self.metadata = metadata or {}
    
    def __str__(self) -> str:
        return self.response
    
    def __repr__(self) -> str:
        return f"MockQueryResponse(response='{self.response[:50]}...', sources={len(self.source_nodes)})"
    
    def get_formatted_sources(self) -> str:
        """Get formatted source information."""
        if not self.source_nodes:
            return "No sources available."
        
        formatted = []
        for i, doc in enumerate(self.source_nodes, 1):
            metadata_str = ""
            if hasattr(doc, 'metadata') and doc.metadata:
                metadata_str = f" ({doc.metadata})"
            
            text_preview = doc.text[:100] + "..." if len(doc.text) > 100 else doc.text
            formatted.append(f"Source {i}{metadata_str}: {text_preview}")
        
        return "\n\n".join(formatted)


class MockSummaryIndex:
    """Mock summary index for summarization queries."""
    
    def __init__(self, documents: List[MockDocument]):
        """Initialize mock summary index."""
        self.documents = documents
    
    @classmethod
    def from_documents(cls, documents: List[MockDocument], **kwargs):
        """Create summary index from documents."""
        return cls(documents)
    
    def as_query_engine(self, response_mode: str = "tree_summarize", 
                       use_async: bool = False, **kwargs) -> 'MockSummaryQueryEngine':
        """Create summary query engine."""
        return MockSummaryQueryEngine(
            documents=self.documents,
            response_mode=response_mode,
            use_async=use_async
        )


class MockSummaryQueryEngine:
    """Mock summary query engine."""
    
    def __init__(self, documents: List[MockDocument], 
                 response_mode: str = "tree_summarize",
                 use_async: bool = False):
        """Initialize mock summary query engine."""
        self.documents = documents
        self.response_mode = response_mode
        self.use_async = use_async
        
        # Import mock LLM
        from .mock_llm import MockAnthropicLLM
        self.llm = MockAnthropicLLM()
    
    def query(self, query_str: str) -> MockQueryResponse:
        """Execute summary query."""
        # Combine all document texts
        combined_text = "\n\n".join([doc.text for doc in self.documents])
        
        # Generate summary
        prompt = f"Summarize the following content in response to the query: {query_str}\n\nContent:\n{combined_text}"
        
        if hasattr(self.llm, 'complete'):
            response_obj = self.llm.complete(prompt)
            response_text = str(response_obj)
        else:
            response_text = self.llm.generate(prompt)
        
        return MockQueryResponse(
            response=response_text,
            source_nodes=self.documents,
            metadata={'query_type': 'summary', 'response_mode': self.response_mode}
        )
    
    async def aquery(self, query_str: str) -> MockQueryResponse:
        """Async version of query."""
        return self.query(query_str)