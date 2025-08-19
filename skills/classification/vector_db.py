"""
Vector database implementation for semantic similarity search.

This module provides a production-ready vector database using VoyageAI embeddings
for retrieving semantically similar examples for classification.
"""

import os
import numpy as np
import pickle
import json
import logging
from typing import List, Dict, Any, Optional

logger = logging.getLogger(__name__)

try:
    import voyageai
    VOYAGE_AVAILABLE = True
except ImportError:
    VOYAGE_AVAILABLE = False
    logger.warning("VoyageAI not available. Vector database will use mock embeddings.")


class VectorDB:
    """
    Vector database for storing and searching text embeddings.
    
    Supports both VoyageAI embeddings and mock embeddings for testing.
    """
    
    def __init__(self, api_key: Optional[str] = None, db_path: Optional[str] = None):
        """
        Initialize vector database.
        
        Args:
            api_key: VoyageAI API key. If None, will use VOYAGE_API_KEY env var.
            db_path: Path to store/load the vector database file.
        """
        self.api_key = api_key or os.getenv("VOYAGE_API_KEY")
        self.embeddings: List[List[float]] = []
        self.metadata: List[Dict[str, Any]] = []
        self.query_cache: Dict[str, List[float]] = {}
        self.db_path = db_path or "./data/vector_db.pkl"
        
        # Initialize VoyageAI client if available
        if VOYAGE_AVAILABLE and self.api_key:
            self.client = voyageai.Client(api_key=self.api_key)
            self.use_mock = False
        else:
            self.client = None
            self.use_mock = True
            logger.warning("Using mock embeddings. Install voyageai and set API key for real embeddings.")
    
    def _get_mock_embedding(self, text: str) -> List[float]:
        """Generate a simple mock embedding for testing purposes."""
        # Simple hash-based embedding for testing
        import hashlib
        hash_obj = hashlib.md5(text.encode())
        hash_hex = hash_obj.hexdigest()
        # Convert hex to list of floats between -1 and 1
        embedding = []
        for i in range(0, len(hash_hex), 2):
            val = int(hash_hex[i:i+2], 16) / 127.5 - 1.0
            embedding.append(val)
        # Pad or truncate to 16 dimensions for simplicity
        while len(embedding) < 16:
            embedding.append(0.0)
        return embedding[:16]
    
    def _get_embeddings(self, texts: List[str]) -> List[List[float]]:
        """Get embeddings for a list of texts."""
        if self.use_mock:
            return [self._get_mock_embedding(text) for text in texts]
        
        if not self.client:
            raise ValueError("VoyageAI client not initialized")
            
        # Handle batching for large requests
        batch_size = 128
        all_embeddings = []
        
        for i in range(0, len(texts), batch_size):
            batch = texts[i:i + batch_size]
            try:
                result = self.client.embed(batch, model="voyage-2")
                all_embeddings.extend(result.embeddings)
            except Exception as e:
                logger.error(f"Error getting embeddings for batch {i//batch_size}: {e}")
                # Fallback to mock embeddings for this batch
                all_embeddings.extend([self._get_mock_embedding(text) for text in batch])
        
        return all_embeddings
    
    def load_data(self, data: List[Dict[str, Any]]) -> None:
        """
        Load data into the vector database.
        
        Args:
            data: List of dictionaries with 'text' and 'label' keys.
        """
        # Check if already loaded
        if self.embeddings and self.metadata:
            logger.info("Vector database already loaded. Skipping data loading.")
            return
            
        # Try to load from disk first
        if os.path.exists(self.db_path):
            logger.info("Loading vector database from disk.")
            self.load_db()
            return
        
        logger.info(f"Creating new vector database with {len(data)} items.")
        texts = [item["text"] for item in data]
        
        # Get embeddings
        self.embeddings = self._get_embeddings(texts)
        self.metadata = data.copy()
        
        # Save to disk
        self.save_db()
        logger.info("Vector database created and saved.")
    
    def search(self, query: str, k: int = 5, similarity_threshold: float = 0.75) -> List[Dict[str, Any]]:
        """
        Search for similar examples.
        
        Args:
            query: Query text to search for.
            k: Maximum number of results to return.
            similarity_threshold: Minimum similarity score (0-1).
            
        Returns:
            List of similar examples with metadata and similarity scores.
        """
        if not self.embeddings:
            raise ValueError("No data loaded in vector database.")
        
        # Get query embedding (with caching)
        if query in self.query_cache:
            query_embedding = self.query_cache[query]
        else:
            query_embedding = self._get_embeddings([query])[0]
            self.query_cache[query] = query_embedding
        
        # Calculate similarities
        similarities = np.dot(self.embeddings, query_embedding)
        
        # Get top results above threshold
        top_indices = np.argsort(similarities)[::-1]
        top_examples = []
        
        for idx in top_indices:
            if similarities[idx] >= similarity_threshold:
                example = {
                    "metadata": self.metadata[idx],
                    "similarity": float(similarities[idx])
                }
                top_examples.append(example)
                
                if len(top_examples) >= k:
                    break
        
        return top_examples
    
    def save_db(self) -> None:
        """Save vector database to disk."""
        try:
            os.makedirs(os.path.dirname(self.db_path), exist_ok=True)
            data = {
                "embeddings": self.embeddings,
                "metadata": self.metadata,
                "query_cache": json.dumps(self.query_cache)
            }
            with open(self.db_path, "wb") as file:
                pickle.dump(data, file)
            logger.info(f"Vector database saved to {self.db_path}")
        except Exception as e:
            logger.error(f"Error saving vector database: {e}")
    
    def load_db(self) -> None:
        """Load vector database from disk."""
        if not os.path.exists(self.db_path):
            raise FileNotFoundError(f"Vector database file not found: {self.db_path}")
        
        try:
            with open(self.db_path, "rb") as file:
                data = pickle.load(file)
            
            self.embeddings = data["embeddings"]
            self.metadata = data["metadata"]
            self.query_cache = json.loads(data["query_cache"])
            logger.info(f"Vector database loaded from {self.db_path}")
        except Exception as e:
            logger.error(f"Error loading vector database: {e}")
            raise
    
    def clear(self) -> None:
        """Clear all data from the vector database."""
        self.embeddings = []
        self.metadata = []
        self.query_cache = {}
        if os.path.exists(self.db_path):
            os.remove(self.db_path)
        logger.info("Vector database cleared.")