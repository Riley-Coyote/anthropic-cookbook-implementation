"""
Mock embedding implementations for testing and development.
"""

import numpy as np
import hashlib
from typing import List, Optional, Dict, Any


class MockEmbedding:
    """
    Mock embedding model that generates consistent embeddings for testing.
    
    This class generates deterministic embeddings based on text content,
    making it useful for testing without requiring actual embedding models.
    """
    
    def __init__(self, model_name: str = "mock-bge-base-en-v1.5", embed_dim: int = 768):
        """
        Initialize mock embedding model.
        
        Args:
            model_name: Name of the mock model
            embed_dim: Dimension of embedding vectors
        """
        self.model_name = model_name
        self.embed_dim = embed_dim
        
        # Set base seed for reproducibility
        np.random.seed(42)
        
        # Create a mapping of common words to consistent embeddings
        self.word_embeddings = self._create_word_embeddings()
    
    def _create_word_embeddings(self) -> Dict[str, np.ndarray]:
        """Create consistent embeddings for common words."""
        common_words = [
            # General words
            "the", "a", "an", "and", "or", "but", "in", "on", "at", "to", "for", "of", "with", "by",
            
            # Tech/Programming words
            "computer", "programming", "code", "algorithm", "software", "hardware", "system",
            "data", "information", "technology", "digital", "artificial", "intelligence",
            
            # Business/Finance words
            "revenue", "growth", "company", "business", "financial", "profit", "market",
            "investment", "economics", "strategy", "performance", "analysis",
            
            # Academic/Research words
            "research", "study", "analysis", "experiment", "hypothesis", "theory", "method",
            "result", "conclusion", "evidence", "academic", "scientific",
            
            # Domain-specific words
            "uber", "lyft", "rideshare", "transportation", "mobility", "vehicle", "driver",
            "author", "writing", "story", "narrative", "creative", "literature"
        ]
        
        embeddings = {}
        for i, word in enumerate(common_words):
            # Create consistent embedding for each word
            seed = hash(word) % (2**32)
            np.random.seed(seed)
            
            # Generate embedding with some structure
            base_vector = np.random.normal(0, 0.1, self.embed_dim)
            
            # Add some semantic clustering
            if word in ["uber", "lyft", "rideshare", "transportation", "mobility"]:
                base_vector[:50] += 0.5  # Transportation cluster
            elif word in ["programming", "computer", "code", "algorithm", "software"]:
                base_vector[50:100] += 0.5  # Tech cluster
            elif word in ["revenue", "growth", "financial", "business", "profit"]:
                base_vector[100:150] += 0.5  # Business cluster
            elif word in ["writing", "story", "author", "literature", "creative"]:
                base_vector[150:200] += 0.5  # Creative cluster
            
            # Normalize
            base_vector = base_vector / np.linalg.norm(base_vector)
            embeddings[word] = base_vector
        
        return embeddings
    
    def get_text_embedding(self, text: str) -> List[float]:
        """
        Generate embedding for a single text.
        
        Args:
            text: Input text
            
        Returns:
            Embedding vector as list of floats
        """
        if not text:
            return [0.0] * self.embed_dim
        
        # Use hash of text as seed for consistent embeddings
        text_hash = hashlib.md5(text.encode('utf-8')).hexdigest()
        seed = int(text_hash[:8], 16) % (2**32)
        np.random.seed(seed)
        
        # Tokenize and create weighted average of word embeddings
        words = text.lower().split()
        
        if not words:
            return [0.0] * self.embed_dim
        
        # Start with base embedding
        embedding = np.zeros(self.embed_dim)
        weight_sum = 0
        
        for word in words:
            # Clean word (remove punctuation)
            clean_word = ''.join(c for c in word if c.isalnum())
            
            if clean_word in self.word_embeddings:
                # Use pre-computed embedding
                word_emb = self.word_embeddings[clean_word]
                weight = 1.0
            else:
                # Generate consistent embedding for unknown words
                word_seed = hash(clean_word) % (2**32)
                np.random.seed(word_seed)
                word_emb = np.random.normal(0, 0.1, self.embed_dim)
                word_emb = word_emb / np.linalg.norm(word_emb)
                weight = 0.5  # Lower weight for unknown words
            
            embedding += word_emb * weight
            weight_sum += weight
        
        # Average and normalize
        if weight_sum > 0:
            embedding = embedding / weight_sum
        
        # Add small random component based on full text
        np.random.seed(seed)
        noise = np.random.normal(0, 0.01, self.embed_dim)
        embedding += noise
        
        # Final normalization
        embedding = embedding / np.linalg.norm(embedding)
        
        return embedding.tolist()
    
    def get_text_embeddings(self, texts: List[str]) -> List[List[float]]:
        """
        Generate embeddings for multiple texts.
        
        Args:
            texts: List of input texts
            
        Returns:
            List of embedding vectors
        """
        return [self.get_text_embedding(text) for text in texts]
    
    def embed(self, text: str) -> List[float]:
        """Alternative interface for single text embedding."""
        return self.get_text_embedding(text)
    
    def embed_batch(self, texts: List[str]) -> List[List[float]]:
        """Alternative interface for batch embedding."""
        return self.get_text_embeddings(texts)
    
    def similarity(self, embedding1: List[float], embedding2: List[float]) -> float:
        """
        Calculate cosine similarity between two embeddings.
        
        Args:
            embedding1: First embedding vector
            embedding2: Second embedding vector
            
        Returns:
            Cosine similarity score
        """
        vec1 = np.array(embedding1)
        vec2 = np.array(embedding2)
        
        # Calculate cosine similarity
        dot_product = np.dot(vec1, vec2)
        norm1 = np.linalg.norm(vec1)
        norm2 = np.linalg.norm(vec2)
        
        if norm1 == 0 or norm2 == 0:
            return 0.0
        
        return dot_product / (norm1 * norm2)
    
    def find_similar_texts(self, query_text: str, candidate_texts: List[str], 
                          top_k: int = 5) -> List[tuple]:
        """
        Find most similar texts to a query.
        
        Args:
            query_text: Query text
            candidate_texts: List of candidate texts
            top_k: Number of top results to return
            
        Returns:
            List of (text, similarity_score) tuples
        """
        query_embedding = self.get_text_embedding(query_text)
        candidate_embeddings = self.get_text_embeddings(candidate_texts)
        
        similarities = []
        for i, candidate_emb in enumerate(candidate_embeddings):
            similarity = self.similarity(query_embedding, candidate_emb)
            similarities.append((candidate_texts[i], similarity))
        
        # Sort by similarity (descending) and return top k
        similarities.sort(key=lambda x: x[1], reverse=True)
        return similarities[:top_k]
    
    def get_model_info(self) -> Dict[str, Any]:
        """Get information about the mock model."""
        return {
            "model_name": self.model_name,
            "embedding_dimension": self.embed_dim,
            "type": "mock",
            "vocab_size": len(self.word_embeddings),
            "supported_languages": ["en"]
        }
    
    def __repr__(self) -> str:
        return f"MockEmbedding(model={self.model_name}, dim={self.embed_dim})"


class MockHuggingFaceEmbedding(MockEmbedding):
    """Mock implementation compatible with HuggingFace embedding interface."""
    
    def __init__(self, model_name: str = "BAAI/bge-base-en-v1.5", **kwargs):
        """Initialize mock HuggingFace embedding model."""
        # Map common HuggingFace models to appropriate dimensions
        model_dims = {
            "BAAI/bge-base-en-v1.5": 768,
            "BAAI/bge-large-en-v1.5": 1024,
            "sentence-transformers/all-MiniLM-L6-v2": 384,
            "sentence-transformers/all-mpnet-base-v2": 768
        }
        
        embed_dim = model_dims.get(model_name, 768)
        super().__init__(model_name, embed_dim)
    
    def encode(self, texts: List[str], **kwargs) -> np.ndarray:
        """
        Encode texts to embeddings (HuggingFace interface).
        
        Args:
            texts: List of texts to encode
            **kwargs: Additional parameters (ignored in mock)
            
        Returns:
            Numpy array of embeddings
        """
        embeddings = self.get_text_embeddings(texts)
        return np.array(embeddings)


class MockOpenAIEmbedding(MockEmbedding):
    """Mock implementation compatible with OpenAI embedding interface."""
    
    def __init__(self, model_name: str = "text-embedding-ada-002", **kwargs):
        """Initialize mock OpenAI embedding model."""
        # OpenAI embedding dimensions
        model_dims = {
            "text-embedding-ada-002": 1536,
            "text-embedding-3-small": 1536,
            "text-embedding-3-large": 3072
        }
        
        embed_dim = model_dims.get(model_name, 1536)
        super().__init__(model_name, embed_dim)
    
    def create(self, input: List[str], **kwargs) -> Dict[str, Any]:
        """
        Create embeddings (OpenAI interface).
        
        Args:
            input: List of texts to embed
            **kwargs: Additional parameters
            
        Returns:
            OpenAI-style response dictionary
        """
        embeddings = self.get_text_embeddings(input)
        
        return {
            "data": [
                {
                    "embedding": emb,
                    "index": i,
                    "object": "embedding"
                }
                for i, emb in enumerate(embeddings)
            ],
            "model": self.model_name,
            "object": "list",
            "usage": {
                "prompt_tokens": sum(len(text.split()) for text in input),
                "total_tokens": sum(len(text.split()) for text in input)
            }
        }