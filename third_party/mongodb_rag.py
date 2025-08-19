"""
MongoDB RAG (Retrieval-Augmented Generation) Implementation

A comprehensive MongoDB Atlas Vector Search implementation for RAG applications,
featuring document storage, vector similarity search, full-text search, aggregation
pipelines, and real-time updates.

Features:
- Document ingestion with automatic vectorization
- Hybrid search (text + vector similarity)
- Faceted search with aggregations
- Geospatial search support
- Change streams for real-time updates
- Performance optimization with indexes
- Mock client for testing

Author: Anthropic Cookbook Implementation
"""

import logging
import asyncio
from typing import Dict, List, Optional, Any, Union, Tuple, AsyncGenerator
from datetime import datetime, timezone
from dataclasses import dataclass, field
from abc import ABC, abstractmethod
import json
import numpy as np
from pymongo import MongoClient, ASCENDING, DESCENDING, GEO2D, TEXT
from pymongo.collection import Collection
from pymongo.database import Database
from pymongo.errors import DuplicateKeyError, OperationFailure, ConnectionFailure
import openai
from sentence_transformers import SentenceTransformer
import tiktoken


# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@dataclass
class Document:
    """Document structure for MongoDB storage"""
    id: str
    content: str
    metadata: Dict[str, Any] = field(default_factory=dict)
    vector: Optional[List[float]] = None
    created_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))
    updated_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert document to dictionary for MongoDB storage"""
        return {
            "_id": self.id,
            "content": self.content,
            "metadata": self.metadata,
            "vector": self.vector,
            "created_at": self.created_at,
            "updated_at": self.updated_at
        }
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "Document":
        """Create document from MongoDB dictionary"""
        return cls(
            id=data["_id"],
            content=data["content"],
            metadata=data.get("metadata", {}),
            vector=data.get("vector"),
            created_at=data.get("created_at", datetime.now(timezone.utc)),
            updated_at=data.get("updated_at", datetime.now(timezone.utc))
        )


@dataclass
class SearchResult:
    """Search result with relevance score"""
    document: Document
    score: float
    search_type: str = "hybrid"  # "vector", "text", "hybrid", "geo"


@dataclass
class SearchQuery:
    """Comprehensive search query structure"""
    text: Optional[str] = None
    vector: Optional[List[float]] = None
    filters: Dict[str, Any] = field(default_factory=dict)
    limit: int = 10
    min_score: float = 0.0
    location: Optional[Tuple[float, float]] = None  # (lat, lng)
    radius_km: Optional[float] = None
    facets: List[str] = field(default_factory=list)
    sort_by: Optional[str] = None
    sort_order: int = -1  # -1 for descending, 1 for ascending


class VectorEmbedding(ABC):
    """Abstract base class for vector embedding models"""
    
    @abstractmethod
    def embed_text(self, text: str) -> List[float]:
        """Generate vector embedding for text"""
        pass
    
    @abstractmethod
    def embed_batch(self, texts: List[str]) -> List[List[float]]:
        """Generate vector embeddings for batch of texts"""
        pass


class OpenAIEmbedding(VectorEmbedding):
    """OpenAI embedding model implementation"""
    
    def __init__(self, model: str = "text-embedding-3-small", api_key: Optional[str] = None):
        self.model = model
        self.client = openai.OpenAI(api_key=api_key)
        self.encoding = tiktoken.get_encoding("cl100k_base")
    
    def embed_text(self, text: str) -> List[float]:
        """Generate vector embedding for text using OpenAI"""
        try:
            # Truncate text if too long
            tokens = self.encoding.encode(text)
            if len(tokens) > 8000:
                text = self.encoding.decode(tokens[:8000])
            
            response = self.client.embeddings.create(
                model=self.model,
                input=text
            )
            return response.data[0].embedding
        except Exception as e:
            logger.error(f"Error generating embedding: {e}")
            raise
    
    def embed_batch(self, texts: List[str]) -> List[List[float]]:
        """Generate vector embeddings for batch of texts"""
        try:
            # Truncate texts if too long
            processed_texts = []
            for text in texts:
                tokens = self.encoding.encode(text)
                if len(tokens) > 8000:
                    text = self.encoding.decode(tokens[:8000])
                processed_texts.append(text)
            
            response = self.client.embeddings.create(
                model=self.model,
                input=processed_texts
            )
            return [item.embedding for item in response.data]
        except Exception as e:
            logger.error(f"Error generating batch embeddings: {e}")
            raise


class SentenceTransformerEmbedding(VectorEmbedding):
    """Sentence Transformer embedding model implementation"""
    
    def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
        self.model = SentenceTransformer(model_name)
    
    def embed_text(self, text: str) -> List[float]:
        """Generate vector embedding for text using Sentence Transformers"""
        embedding = self.model.encode(text)
        return embedding.tolist()
    
    def embed_batch(self, texts: List[str]) -> List[List[float]]:
        """Generate vector embeddings for batch of texts"""
        embeddings = self.model.encode(texts)
        return embeddings.tolist()


class MockMongoClient:
    """Mock MongoDB client for testing purposes"""
    
    def __init__(self):
        self.databases = {}
        self.connected = True
    
    def __getitem__(self, db_name: str):
        if db_name not in self.databases:
            self.databases[db_name] = MockDatabase(db_name)
        return self.databases[db_name]
    
    def close(self):
        self.connected = False
    
    def server_info(self):
        return {"version": "7.0.0"}


class MockDatabase:
    """Mock MongoDB database for testing"""
    
    def __init__(self, name: str):
        self.name = name
        self.collections = {}
    
    def __getitem__(self, collection_name: str):
        if collection_name not in self.collections:
            self.collections[collection_name] = MockCollection(collection_name)
        return self.collections[collection_name]
    
    def list_collection_names(self):
        return list(self.collections.keys())


class MockCollection:
    """Mock MongoDB collection for testing"""
    
    def __init__(self, name: str):
        self.name = name
        self.documents = {}
        self.indexes = []
    
    def insert_one(self, document: Dict[str, Any]):
        doc_id = document.get("_id")
        if doc_id in self.documents:
            raise DuplicateKeyError(f"Document with _id {doc_id} already exists")
        self.documents[doc_id] = document.copy()
        return type('InsertResult', (), {'inserted_id': doc_id})()
    
    def find_one(self, filter_dict: Dict[str, Any] = None):
        if not filter_dict:
            return next(iter(self.documents.values())) if self.documents else None
        
        for doc in self.documents.values():
            if self._matches_filter(doc, filter_dict):
                return doc
        return None
    
    def find(self, filter_dict: Dict[str, Any] = None):
        if not filter_dict:
            return list(self.documents.values())
        
        results = []
        for doc in self.documents.values():
            if self._matches_filter(doc, filter_dict):
                results.append(doc)
        return results
    
    def update_one(self, filter_dict: Dict[str, Any], update: Dict[str, Any]):
        for doc_id, doc in self.documents.items():
            if self._matches_filter(doc, filter_dict):
                if "$set" in update:
                    doc.update(update["$set"])
                return type('UpdateResult', (), {'modified_count': 1})()
        return type('UpdateResult', (), {'modified_count': 0})()
    
    def delete_one(self, filter_dict: Dict[str, Any]):
        for doc_id, doc in list(self.documents.items()):
            if self._matches_filter(doc, filter_dict):
                del self.documents[doc_id]
                return type('DeleteResult', (), {'deleted_count': 1})()
        return type('DeleteResult', (), {'deleted_count': 0})()
    
    def aggregate(self, pipeline: List[Dict[str, Any]]):
        # Simplified aggregation for testing
        results = list(self.documents.values())
        
        for stage in pipeline:
            if "$vectorSearch" in stage:
                # Mock vector search - return top results
                results = results[:stage["$vectorSearch"].get("limit", 10)]
            elif "$match" in stage:
                match_filter = stage["$match"]
                results = [doc for doc in results if self._matches_filter(doc, match_filter)]
            elif "$limit" in stage:
                results = results[:stage["$limit"]]
            elif "$sort" in stage:
                # Simplified sorting
                pass
        
        return results
    
    def create_index(self, keys, **kwargs):
        index_spec = {"keys": keys, "options": kwargs}
        self.indexes.append(index_spec)
        return f"index_{len(self.indexes)}"
    
    def list_indexes(self):
        return self.indexes
    
    def count_documents(self, filter_dict: Dict[str, Any] = None):
        if not filter_dict:
            return len(self.documents)
        
        count = 0
        for doc in self.documents.values():
            if self._matches_filter(doc, filter_dict):
                count += 1
        return count
    
    def _matches_filter(self, document: Dict[str, Any], filter_dict: Dict[str, Any]) -> bool:
        """Simple filter matching for mock implementation"""
        for key, value in filter_dict.items():
            if key not in document:
                return False
            if isinstance(value, dict) and "$in" in value:
                if document[key] not in value["$in"]:
                    return False
            elif document[key] != value:
                return False
        return True
    
    def watch(self, pipeline=None, **kwargs):
        """Mock change stream - returns empty generator"""
        return iter([])


class MongoDBRAG:
    """
    MongoDB Atlas Vector Search RAG Implementation
    
    Provides comprehensive document storage and retrieval capabilities including:
    - Vector similarity search
    - Full-text search
    - Hybrid search combining text and vector
    - Faceted search with aggregations
    - Geospatial search
    - Real-time updates via change streams
    """
    
    def __init__(
        self,
        connection_string: str,
        database_name: str,
        collection_name: str = "documents",
        embedding_model: Optional[VectorEmbedding] = None,
        vector_index_name: str = "vector_index",
        mock_client: bool = False
    ):
        """
        Initialize MongoDB RAG system
        
        Args:
            connection_string: MongoDB Atlas connection string
            database_name: Name of the database
            collection_name: Name of the collection for documents
            embedding_model: Vector embedding model instance
            vector_index_name: Name of the vector search index
            mock_client: Use mock client for testing
        """
        self.database_name = database_name
        self.collection_name = collection_name
        self.vector_index_name = vector_index_name
        
        # Initialize embedding model
        self.embedding_model = embedding_model or SentenceTransformerEmbedding()
        
        # Initialize MongoDB client
        try:
            if mock_client:
                self.client = MockMongoClient()
            else:
                self.client = MongoClient(connection_string)
                # Test connection
                self.client.server_info()
            
            self.database = self.client[database_name]
            self.collection = self.database[collection_name]
            
            logger.info(f"Connected to MongoDB database: {database_name}")
            
            # Setup indexes if not using mock client
            if not mock_client:
                self._setup_indexes()
            
        except ConnectionFailure as e:
            logger.error(f"Failed to connect to MongoDB: {e}")
            raise
        except Exception as e:
            logger.error(f"Error initializing MongoDB RAG: {e}")
            raise
    
    def _setup_indexes(self):
        """Setup required indexes for optimal performance"""
        try:
            # Text index for full-text search
            self.collection.create_index([("content", TEXT)], name="text_index")
            
            # Compound indexes for common queries
            self.collection.create_index([("metadata.category", ASCENDING), ("created_at", DESCENDING)])
            self.collection.create_index([("metadata.tags", ASCENDING)])
            
            # Geospatial index if location data is present
            self.collection.create_index([("metadata.location", GEO2D)], name="geo_index")
            
            logger.info("Indexes created successfully")
            
        except Exception as e:
            logger.warning(f"Some indexes may already exist: {e}")
    
    async def add_document(self, document: Document) -> str:
        """
        Add a document to the collection with automatic vectorization
        
        Args:
            document: Document to add
            
        Returns:
            Document ID
        """
        try:
            # Generate vector embedding if not provided
            if document.vector is None:
                document.vector = self.embedding_model.embed_text(document.content)
            
            # Set timestamps
            document.created_at = datetime.now(timezone.utc)
            document.updated_at = document.created_at
            
            # Insert document
            result = self.collection.insert_one(document.to_dict())
            
            logger.info(f"Document added with ID: {document.id}")
            return document.id
            
        except DuplicateKeyError:
            logger.error(f"Document with ID {document.id} already exists")
            raise
        except Exception as e:
            logger.error(f"Error adding document: {e}")
            raise
    
    async def add_documents_batch(self, documents: List[Document]) -> List[str]:
        """
        Add multiple documents in batch with automatic vectorization
        
        Args:
            documents: List of documents to add
            
        Returns:
            List of document IDs
        """
        try:
            # Generate embeddings for documents without vectors
            texts_to_embed = []
            embed_indices = []
            
            for i, doc in enumerate(documents):
                if doc.vector is None:
                    texts_to_embed.append(doc.content)
                    embed_indices.append(i)
            
            # Batch generate embeddings
            if texts_to_embed:
                embeddings = self.embedding_model.embed_batch(texts_to_embed)
                for i, embedding in enumerate(embeddings):
                    documents[embed_indices[i]].vector = embedding
            
            # Set timestamps
            current_time = datetime.now(timezone.utc)
            for doc in documents:
                doc.created_at = current_time
                doc.updated_at = current_time
            
            # Insert documents
            doc_dicts = [doc.to_dict() for doc in documents]
            self.collection.insert_many(doc_dicts)
            
            doc_ids = [doc.id for doc in documents]
            logger.info(f"Added {len(documents)} documents in batch")
            return doc_ids
            
        except Exception as e:
            logger.error(f"Error adding documents batch: {e}")
            raise
    
    async def vector_search(
        self,
        query_vector: List[float],
        limit: int = 10,
        min_score: float = 0.0,
        filters: Optional[Dict[str, Any]] = None
    ) -> List[SearchResult]:
        """
        Perform vector similarity search
        
        Args:
            query_vector: Query vector for similarity search
            limit: Maximum number of results
            min_score: Minimum similarity score
            filters: Additional filters to apply
            
        Returns:
            List of search results with similarity scores
        """
        try:
            pipeline = [
                {
                    "$vectorSearch": {
                        "index": self.vector_index_name,
                        "path": "vector",
                        "queryVector": query_vector,
                        "numCandidates": limit * 10,
                        "limit": limit
                    }
                }
            ]
            
            # Add filters if provided
            if filters:
                pipeline.append({"$match": filters})
            
            # Add score projection
            pipeline.append({
                "$addFields": {
                    "score": {"$meta": "vectorSearchScore"}
                }
            })
            
            # Filter by minimum score
            if min_score > 0:
                pipeline.append({"$match": {"score": {"$gte": min_score}}})
            
            results = list(self.collection.aggregate(pipeline))
            
            search_results = []
            for result in results:
                document = Document.from_dict(result)
                score = result.get("score", 0.0)
                search_results.append(SearchResult(document, score, "vector"))
            
            logger.info(f"Vector search returned {len(search_results)} results")
            return search_results
            
        except Exception as e:
            logger.error(f"Error in vector search: {e}")
            raise
    
    async def text_search(
        self,
        query: str,
        limit: int = 10,
        filters: Optional[Dict[str, Any]] = None
    ) -> List[SearchResult]:
        """
        Perform full-text search
        
        Args:
            query: Text query for search
            limit: Maximum number of results
            filters: Additional filters to apply
            
        Returns:
            List of search results with text scores
        """
        try:
            search_filter = {"$text": {"$search": query}}
            
            # Add additional filters
            if filters:
                search_filter.update(filters)
            
            projection = {"score": {"$meta": "textScore"}}
            
            cursor = self.collection.find(
                search_filter,
                projection
            ).sort([("score", {"$meta": "textScore"})]).limit(limit)
            
            search_results = []
            for result in cursor:
                document = Document.from_dict(result)
                score = result.get("score", 0.0)
                search_results.append(SearchResult(document, score, "text"))
            
            logger.info(f"Text search returned {len(search_results)} results")
            return search_results
            
        except Exception as e:
            logger.error(f"Error in text search: {e}")
            raise
    
    async def hybrid_search(
        self,
        query: SearchQuery
    ) -> List[SearchResult]:
        """
        Perform hybrid search combining vector and text search
        
        Args:
            query: Comprehensive search query
            
        Returns:
            Combined and ranked search results
        """
        try:
            results = []
            
            # Vector search if query vector provided or text can be embedded
            if query.vector or query.text:
                vector = query.vector
                if not vector and query.text:
                    vector = self.embedding_model.embed_text(query.text)
                
                if vector:
                    vector_results = await self.vector_search(
                        vector, query.limit * 2, query.min_score, query.filters
                    )
                    results.extend(vector_results)
            
            # Text search if query text provided
            if query.text:
                text_results = await self.text_search(
                    query.text, query.limit * 2, query.filters
                )
                results.extend(text_results)
            
            # Remove duplicates and combine scores
            seen_docs = {}
            for result in results:
                doc_id = result.document.id
                if doc_id in seen_docs:
                    # Combine scores (weighted average)
                    existing = seen_docs[doc_id]
                    combined_score = (existing.score + result.score) / 2
                    seen_docs[doc_id] = SearchResult(
                        result.document, combined_score, "hybrid"
                    )
                else:
                    result.search_type = "hybrid"
                    seen_docs[doc_id] = result
            
            # Sort by combined score and limit results
            final_results = sorted(
                seen_docs.values(),
                key=lambda x: x.score,
                reverse=True
            )[:query.limit]
            
            logger.info(f"Hybrid search returned {len(final_results)} results")
            return final_results
            
        except Exception as e:
            logger.error(f"Error in hybrid search: {e}")
            raise
    
    async def geospatial_search(
        self,
        location: Tuple[float, float],
        radius_km: float,
        query: Optional[SearchQuery] = None
    ) -> List[SearchResult]:
        """
        Perform geospatial search with optional text/vector filtering
        
        Args:
            location: (latitude, longitude) for center point
            radius_km: Search radius in kilometers
            query: Optional additional search criteria
            
        Returns:
            List of geographically filtered search results
        """
        try:
            lat, lng = location
            
            # Convert km to radians (Earth radius ≈ 6371 km)
            radius_radians = radius_km / 6371
            
            geo_filter = {
                "metadata.location": {
                    "$geoWithin": {
                        "$centerSphere": [[lng, lat], radius_radians]
                    }
                }
            }
            
            if query:
                # Combine with existing filters
                if query.filters:
                    query.filters.update(geo_filter)
                else:
                    query.filters = geo_filter
                
                # Perform hybrid search with geo filtering
                return await self.hybrid_search(query)
            else:
                # Simple geo search
                cursor = self.collection.find(geo_filter)
                results = []
                for doc_data in cursor:
                    document = Document.from_dict(doc_data)
                    # Calculate distance for scoring
                    doc_location = doc_data.get("metadata", {}).get("location")
                    if doc_location:
                        distance = self._calculate_distance(location, doc_location)
                        score = max(0, 1 - (distance / radius_km))
                    else:
                        score = 0.5
                    
                    results.append(SearchResult(document, score, "geo"))
                
                # Sort by distance (score)
                results.sort(key=lambda x: x.score, reverse=True)
                return results[:query.limit if query else 10]
            
        except Exception as e:
            logger.error(f"Error in geospatial search: {e}")
            raise
    
    def _calculate_distance(self, loc1: Tuple[float, float], loc2: List[float]) -> float:
        """Calculate distance between two points in kilometers"""
        from math import radians, cos, sin, asin, sqrt
        
        lat1, lon1 = radians(loc1[0]), radians(loc1[1])
        lat2, lon2 = radians(loc2[1]), radians(loc2[0])  # Note: MongoDB stores as [lng, lat]
        
        dlat = lat2 - lat1
        dlon = lon2 - lon1
        a = sin(dlat/2)**2 + cos(lat1) * cos(lat2) * sin(dlon/2)**2
        return 2 * 6371 * asin(sqrt(a))
    
    async def faceted_search(
        self,
        query: SearchQuery,
        facets: List[str]
    ) -> Tuple[List[SearchResult], Dict[str, Dict[str, int]]]:
        """
        Perform faceted search with aggregations
        
        Args:
            query: Search query
            facets: List of fields to generate facets for
            
        Returns:
            Tuple of (search results, facet counts)
        """
        try:
            # Build aggregation pipeline
            pipeline = []
            
            # Add vector search if applicable
            if query.vector or query.text:
                vector = query.vector
                if not vector and query.text:
                    vector = self.embedding_model.embed_text(query.text)
                
                if vector:
                    pipeline.append({
                        "$vectorSearch": {
                            "index": self.vector_index_name,
                            "path": "vector",
                            "queryVector": vector,
                            "numCandidates": query.limit * 10,
                            "limit": query.limit * 5
                        }
                    })
            
            # Add filters
            if query.filters:
                pipeline.append({"$match": query.filters})
            
            # Add facet aggregation
            facet_stage = {"$facet": {}}
            
            # Add main results
            facet_stage["$facet"]["results"] = [
                {"$limit": query.limit}
            ]
            
            # Add facet counts
            for facet_field in facets:
                facet_stage["$facet"][f"{facet_field}_counts"] = [
                    {"$group": {
                        "_id": f"$metadata.{facet_field}",
                        "count": {"$sum": 1}
                    }},
                    {"$sort": {"count": -1}}
                ]
            
            pipeline.append(facet_stage)
            
            # Execute aggregation
            agg_results = list(self.collection.aggregate(pipeline))
            
            if not agg_results:
                return [], {}
            
            result_data = agg_results[0]
            
            # Process main results
            search_results = []
            for doc_data in result_data.get("results", []):
                document = Document.from_dict(doc_data)
                score = doc_data.get("score", 1.0)
                search_results.append(SearchResult(document, score, "faceted"))
            
            # Process facet counts
            facet_counts = {}
            for facet_field in facets:
                field_counts = {}
                for item in result_data.get(f"{facet_field}_counts", []):
                    if item["_id"] is not None:
                        field_counts[str(item["_id"])] = item["count"]
                facet_counts[facet_field] = field_counts
            
            logger.info(f"Faceted search returned {len(search_results)} results")
            return search_results, facet_counts
            
        except Exception as e:
            logger.error(f"Error in faceted search: {e}")
            raise
    
    async def get_document(self, doc_id: str) -> Optional[Document]:
        """
        Retrieve a document by ID
        
        Args:
            doc_id: Document identifier
            
        Returns:
            Document if found, None otherwise
        """
        try:
            doc_data = self.collection.find_one({"_id": doc_id})
            if doc_data:
                return Document.from_dict(doc_data)
            return None
            
        except Exception as e:
            logger.error(f"Error retrieving document {doc_id}: {e}")
            raise
    
    async def update_document(self, doc_id: str, updates: Dict[str, Any]) -> bool:
        """
        Update a document
        
        Args:
            doc_id: Document identifier
            updates: Fields to update
            
        Returns:
            True if document was updated, False otherwise
        """
        try:
            # Add updated timestamp
            updates["updated_at"] = datetime.now(timezone.utc)
            
            # If content is updated, regenerate vector
            if "content" in updates:
                updates["vector"] = self.embedding_model.embed_text(updates["content"])
            
            result = self.collection.update_one(
                {"_id": doc_id},
                {"$set": updates}
            )
            
            success = result.modified_count > 0
            if success:
                logger.info(f"Document {doc_id} updated successfully")
            
            return success
            
        except Exception as e:
            logger.error(f"Error updating document {doc_id}: {e}")
            raise
    
    async def delete_document(self, doc_id: str) -> bool:
        """
        Delete a document
        
        Args:
            doc_id: Document identifier
            
        Returns:
            True if document was deleted, False otherwise
        """
        try:
            result = self.collection.delete_one({"_id": doc_id})
            success = result.deleted_count > 0
            
            if success:
                logger.info(f"Document {doc_id} deleted successfully")
            
            return success
            
        except Exception as e:
            logger.error(f"Error deleting document {doc_id}: {e}")
            raise
    
    async def watch_changes(self) -> AsyncGenerator[Dict[str, Any], None]:
        """
        Watch for real-time changes using MongoDB change streams
        
        Yields:
            Change events as they occur
        """
        try:
            # Setup change stream
            pipeline = [
                {"$match": {"operationType": {"$in": ["insert", "update", "delete"]}}}
            ]
            
            with self.collection.watch(pipeline) as stream:
                for change in stream:
                    logger.info(f"Change detected: {change['operationType']}")
                    yield change
                    
        except Exception as e:
            logger.error(f"Error in change stream: {e}")
            raise
    
    def get_collection_stats(self) -> Dict[str, Any]:
        """
        Get collection statistics
        
        Returns:
            Dictionary containing collection statistics
        """
        try:
            stats = {
                "document_count": self.collection.count_documents({}),
                "indexes": len(self.collection.list_indexes()),
                "database": self.database_name,
                "collection": self.collection_name
            }
            
            return stats
            
        except Exception as e:
            logger.error(f"Error getting collection stats: {e}")
            raise
    
    def close(self):
        """Close MongoDB connection"""
        try:
            self.client.close()
            logger.info("MongoDB connection closed")
        except Exception as e:
            logger.error(f"Error closing MongoDB connection: {e}")
    
    def __enter__(self):
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()


# Example usage and testing utilities
class MongoDBRAGExample:
    """Example usage of MongoDB RAG system"""
    
    @staticmethod
    async def basic_example():
        """Basic usage example"""
        # Initialize with mock client for demonstration
        rag = MongoDBRAG(
            connection_string="mongodb://localhost:27017",
            database_name="rag_demo",
            collection_name="documents",
            mock_client=True
        )
        
        try:
            # Add sample documents
            docs = [
                Document(
                    id="doc1",
                    content="Artificial intelligence is transforming healthcare through machine learning algorithms.",
                    metadata={"category": "technology", "tags": ["AI", "healthcare"]}
                ),
                Document(
                    id="doc2", 
                    content="Climate change poses significant challenges to global agriculture and food security.",
                    metadata={"category": "environment", "tags": ["climate", "agriculture"]}
                ),
                Document(
                    id="doc3",
                    content="Quantum computing represents a paradigm shift in computational capabilities.",
                    metadata={"category": "technology", "tags": ["quantum", "computing"]}
                )
            ]
            
            # Add documents
            for doc in docs:
                await rag.add_document(doc)
            
            # Perform searches
            query = SearchQuery(
                text="artificial intelligence",
                limit=2
            )
            
            results = await rag.hybrid_search(query)
            
            print(f"Found {len(results)} results:")
            for result in results:
                print(f"- {result.document.content[:50]}... (score: {result.score:.3f})")
            
            # Get statistics
            stats = rag.get_collection_stats()
            print(f"Collection stats: {stats}")
            
        finally:
            rag.close()


if __name__ == "__main__":
    # Run example
    asyncio.run(MongoDBRAGExample.basic_example())