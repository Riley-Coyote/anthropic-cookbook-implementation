"""
Vector database implementations for RAG systems.

This module provides vector database classes that support both basic
and summary-indexed approaches for document retrieval.
"""

import os
import pickle
import json
import numpy as np
import logging
from typing import List, Dict, Any, Optional, Union
from pathlib import Path

logger = logging.getLogger(__name__)

try:
    import voyageai
    VOYAGE_AVAILABLE = True
except ImportError:
    VOYAGE_AVAILABLE = False
    logger.warning("VoyageAI not available. Vector database will use mock embeddings.")


class VectorDB:
    """
    Basic vector database for document storage and retrieval.
    
    Uses VoyageAI embeddings for semantic similarity search.
    """
    
    def __init__(self, name: str, api_key: Optional[str] = None, db_path: Optional[str] = None):
        """
        Initialize vector database.
        
        Args:
            name: Name of the database for file storage.
            api_key: VoyageAI API key. If None, uses VOYAGE_API_KEY env var.
            db_path: Custom path for database storage.
        """
        self.name = name
        self.api_key = api_key or os.getenv("VOYAGE_API_KEY")
        self.embeddings: List[List[float]] = []
        self.metadata: List[Dict[str, Any]] = []
        self.query_cache: Dict[str, List[float]] = {}
        
        # Set database path
        if db_path:
            self.db_path = db_path
        else:
            self.db_path = f"./data/{name}/vector_db.pkl"
        
        # Initialize VoyageAI client
        if VOYAGE_AVAILABLE and self.api_key:
            self.client = voyageai.Client(api_key=self.api_key)
            self.use_mock = False
        else:
            self.client = None
            self.use_mock = True
            logger.warning("Using mock embeddings. Install voyageai and set API key for real embeddings.")
    
    def _get_mock_embedding(self, text: str) -> List[float]:
        """Generate a simple mock embedding for testing purposes."""
        import hashlib
        hash_obj = hashlib.md5(text.encode())
        hash_hex = hash_obj.hexdigest()
        # Convert hex to list of floats between -1 and 1
        embedding = []
        for i in range(0, len(hash_hex), 2):
            val = int(hash_hex[i:i+2], 16) / 127.5 - 1.0
            embedding.append(val)
        # Pad or truncate to 1024 dimensions to match Voyage
        while len(embedding) < 1024:
            embedding.append(0.0)
        return embedding[:1024]
    
    def _embed_texts(self, texts: List[str]) -> List[List[float]]:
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
            data: List of documents with text and metadata.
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
        
        logger.info(f"Creating new vector database with {len(data)} documents.")
        
        # Prepare texts for embedding
        texts = self._prepare_texts_for_embedding(data)
        
        # Get embeddings
        self.embeddings = self._embed_texts(texts)
        self.metadata = data.copy()
        
        # Save to disk
        self.save_db()
        logger.info("Vector database created and saved.")
    
    def _prepare_texts_for_embedding(self, data: List[Dict[str, Any]]) -> List[str]:
        """Prepare texts for embedding. Override in subclasses for different formats."""
        texts = []
        for item in data:
            # Combine heading and text
            heading = item.get('chunk_heading', item.get('heading', ''))
            text = item.get('text', item.get('content', ''))
            combined = f"Heading: {heading}\n\nChunk Text: {text}"
            texts.append(combined)
        return texts
    
    def search(self, query: str, k: int = 5, similarity_threshold: float = 0.75) -> List[Dict[str, Any]]:
        """
        Search for similar documents.
        
        Args:
            query: Query text to search for.
            k: Maximum number of results to return.
            similarity_threshold: Minimum similarity score (0-1).
            
        Returns:
            List of similar documents with metadata and similarity scores.
        """
        if not self.embeddings:
            raise ValueError("No data loaded in vector database.")
        
        # Get query embedding (with caching)
        if query in self.query_cache:
            query_embedding = self.query_cache[query]
        else:
            query_embedding = self._embed_texts([query])[0]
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
        
        # Save cache updates
        self.save_db()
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
            logger.debug(f"Vector database saved to {self.db_path}")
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
    
    def get_stats(self) -> Dict[str, Any]:
        """Get database statistics."""
        return {
            "num_documents": len(self.embeddings),
            "embedding_dim": len(self.embeddings[0]) if self.embeddings else 0,
            "cache_size": len(self.query_cache),
            "db_path": self.db_path,
            "using_mock": self.use_mock
        }


class SummaryIndexedVectorDB(VectorDB):
    """
    Summary-indexed vector database that includes document summaries.
    
    Embeds documents along with their generated summaries for better retrieval.
    """
    
    def __init__(self, name: str, api_key: Optional[str] = None, db_path: Optional[str] = None):
        """
        Initialize summary-indexed vector database.
        
        Args:
            name: Name of the database for file storage.
            api_key: VoyageAI API key.
            db_path: Custom path for database storage.
        """
        super().__init__(name, api_key, db_path)
        
        # Override default path for summary-indexed DB
        if not db_path:
            self.db_path = f"./data/{name}/summary_indexed_vector_db.pkl"
    
    def _prepare_texts_for_embedding(self, data: List[Dict[str, Any]]) -> List[str]:
        """Prepare texts with summaries for embedding."""
        texts = []
        for item in data:
            heading = item.get('chunk_heading', item.get('heading', ''))
            text = item.get('text', item.get('content', ''))
            summary = item.get('summary', '')
            
            # Combine heading, text, and summary
            combined = f"{heading}\n\n{text}\n\n{summary}"
            texts.append(combined)
        return texts
    
    def load_data_from_file(self, data_file: str) -> None:
        """
        Load data from a JSON file containing summaries.
        
        Args:
            data_file: Path to JSON file with document data including summaries.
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
        
        # Load data from file
        with open(data_file, 'r') as f:
            data = json.load(f)
        
        self.load_data(data)
    
    def generate_summaries(self, client, knowledge_base_context: str = "") -> None:
        """
        Generate summaries for all documents in the database.
        
        Args:
            client: Anthropic client for generating summaries.
            knowledge_base_context: Context about the knowledge base.
        """
        if not self.metadata:
            raise ValueError("No documents loaded. Load documents first.")
        
        logger.info(f"Generating summaries for {len(self.metadata)} documents...")
        
        for i, doc in enumerate(self.metadata):
            if 'summary' in doc and doc['summary']:
                continue  # Skip if summary already exists
            
            heading = doc.get('chunk_heading', doc.get('heading', ''))
            text = doc.get('text', doc.get('content', ''))
            
            prompt = f"""
            You are tasked with creating a short summary of the following content.

            {f"Context about the knowledge base: {knowledge_base_context}" if knowledge_base_context else ""}

            Content to summarize:
            Heading: {heading}
            {text}

            Please provide a brief summary of the above content in 2-3 sentences. The summary should capture the key points and be concise. We will be using it as a key part of our search pipeline when answering user queries about this content.

            Avoid using any preamble whatsoever in your response. Statements such as 'here is the summary' or 'the summary is as follows' are prohibited. You should get straight into the summary itself and be concise. Every word matters.
            """

            try:
                response = client.messages.create(
                    model="claude-3-haiku-20240307",
                    max_tokens=150,
                    messages=[{"role": "user", "content": prompt}],
                    temperature=0
                )
                
                summary = response.content[0].text.strip()
                doc['summary'] = summary
                
                logger.debug(f"Generated summary for document {i+1}/{len(self.metadata)}")
                
            except Exception as e:
                logger.error(f"Error generating summary for document {i}: {e}")
                doc['summary'] = ""  # Set empty summary on error
        
        # Re-embed documents with summaries
        self.embeddings = []  # Clear existing embeddings
        texts = self._prepare_texts_for_embedding(self.metadata)
        self.embeddings = self._embed_texts(texts)
        
        # Save updated database
        self.save_db()
        logger.info("Summary generation complete.")