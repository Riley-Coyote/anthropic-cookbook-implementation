"""
RAG using Pinecone Vector Database - Production Implementation

This module implements a complete RAG pipeline using Pinecone for vector storage,
VoyageAI for embeddings, and Claude for generation.
"""

import os
import json
import time
import pandas as pd
from typing import List, Dict, Any, Optional, Union
from dataclasses import dataclass, field
import numpy as np
import requests
from urllib.parse import quote

@dataclass
class PineconeConfig:
    """Configuration for Pinecone RAG system."""
    embedding_model: str = "voyage-2"
    embedding_dimension: int = 1024
    similarity_metric: str = "dotproduct"
    index_name: str = "amazon-products"
    top_k: int = 5
    cloud_provider: str = "aws"
    cloud_region: str = "us-west-2"
    batch_size: int = 100

class MockPinecone:
    """Mock Pinecone client for testing."""
    
    def __init__(self, api_key: str):
        self.api_key = api_key
        self.indexes = {}
    
    def list_indexes(self) -> List[Dict[str, Any]]:
        """List available indexes."""
        return [{"name": name} for name in self.indexes.keys()]
    
    def create_index(self, name: str, dimension: int, metric: str, spec: Any):
        """Create a new index."""
        self.indexes[name] = MockPineconeIndex(name, dimension, metric)
        print(f"Created mock Pinecone index: {name}")
    
    def describe_index(self, name: str) -> Dict[str, Any]:
        """Describe an index."""
        if name in self.indexes:
            return {"status": {"ready": True}}
        raise ValueError(f"Index {name} not found")
    
    def Index(self, name: str) -> 'MockPineconeIndex':
        """Get index by name."""
        if name not in self.indexes:
            self.indexes[name] = MockPineconeIndex(name, 1024, "dotproduct")
        return self.indexes[name]

class MockPineconeIndex:
    """Mock Pinecone index for testing."""
    
    def __init__(self, name: str, dimension: int, metric: str):
        self.name = name
        self.dimension = dimension
        self.metric = metric
        self.vectors = {}
        self.metadata = {}
    
    def upsert(self, vectors: List[tuple]):
        """Upsert vectors to the index."""
        for vector_data in vectors:
            id_, embedding, metadata = vector_data
            self.vectors[id_] = np.array(embedding)
            self.metadata[id_] = metadata
        print(f"Upserted {len(vectors)} vectors to index {self.name}")
    
    def query(self, vector: List[float], top_k: int = 5, include_metadata: bool = True) -> Dict[str, Any]:
        """Query the index for similar vectors."""
        query_vector = np.array(vector)
        
        if not self.vectors:
            return {"matches": []}
        
        # Calculate similarities
        similarities = []
        for id_, stored_vector in self.vectors.items():
            if self.metric == "dotproduct":
                similarity = np.dot(query_vector, stored_vector)
            else:  # cosine similarity
                similarity = np.dot(query_vector, stored_vector) / (
                    np.linalg.norm(query_vector) * np.linalg.norm(stored_vector)
                )
            similarities.append((id_, similarity))
        
        # Sort by similarity and get top-k
        similarities.sort(key=lambda x: x[1], reverse=True)
        top_results = similarities[:top_k]
        
        # Format results
        matches = []
        for id_, score in top_results:
            match = {
                "id": id_,
                "score": float(score),
                "values": []
            }
            if include_metadata and id_ in self.metadata:
                match["metadata"] = self.metadata[id_]
            matches.append(match)
        
        return {
            "matches": matches,
            "namespace": "",
            "usage": {"read_units": top_k}
        }
    
    def describe_index_stats(self) -> Dict[str, Any]:
        """Describe index statistics."""
        return {
            "total_vector_count": len(self.vectors),
            "dimension": self.dimension
        }

class MockServerlessSpec:
    """Mock Pinecone serverless spec."""
    
    def __init__(self, cloud: str, region: str):
        self.cloud = cloud
        self.region = region

class MockVoyageClient:
    """Mock Voyage AI client for testing."""
    
    def __init__(self, api_key: str):
        self.api_key = api_key
        np.random.seed(42)  # For reproducible embeddings
    
    def embed(self, texts: List[str], model: str = "voyage-2", input_type: str = "document") -> 'MockEmbeddingResult':
        """Create embeddings for texts."""
        embeddings = []
        for text in texts:
            # Create deterministic embeddings based on text hash
            seed = hash(text) % (2**32)
            np.random.seed(seed)
            embedding = np.random.normal(0, 1, 1024).tolist()
            # Normalize for dot product similarity
            norm = np.linalg.norm(embedding)
            embedding = (np.array(embedding) / norm).tolist()
            embeddings.append(embedding)
        
        return MockEmbeddingResult(embeddings)

class MockEmbeddingResult:
    """Mock embedding result."""
    
    def __init__(self, embeddings: List[List[float]]):
        self.embeddings = embeddings

class MockAnthropicClient:
    """Mock Anthropic client for testing."""
    
    def __init__(self, api_key: str):
        self.api_key = api_key
    
    def completions_create(self, model: str, prompt: str, max_tokens_to_sample: int) -> 'MockCompletion':
        """Create completion (legacy API)."""
        response_text = self._generate_response(prompt)
        return MockCompletion(response_text)
    
    def messages_create(self, model: str, messages: List[Dict], max_tokens: int) -> 'MockMessage':
        """Create message (modern API)."""
        # Extract the last user message
        user_message = ""
        for msg in reversed(messages):
            if msg.get("role") == "user":
                user_message = msg.get("content", "")
                break
        
        response_text = self._generate_response(user_message)
        return MockMessage(response_text)
    
    def _generate_response(self, prompt: str) -> str:
        """Generate response based on prompt content."""
        prompt_lower = prompt.lower()
        
        if "science" in prompt_lower and "daughter" in prompt_lower:
            return (
                "To get your daughter more interested in science, I would recommend science kits "
                "that allow for hands-on exploration. Look for age-appropriate chemistry sets, "
                "microscope kits, or crystal growing kits. The key is choosing something that "
                "sparks curiosity and allows active investigation through experiments and discovery."
            )
        elif "search results" in prompt_lower and "science" in prompt_lower:
            return (
                "Based on the search results, I recommend getting your daughter science kits and "
                "educational toys that encourage hands-on experimentation. Science kits with "
                "experiments, microscopes, and crystal growing activities are excellent choices "
                "to spark scientific curiosity and learning."
            )
        else:
            return f"Based on the provided context, here is relevant information for your query."

class MockCompletion:
    """Mock completion response."""
    
    def __init__(self, completion: str):
        self.completion = completion

class MockMessage:
    """Mock message response."""
    
    def __init__(self, content: str):
        self.content = [MockContentBlock(content)]

class MockContentBlock:
    """Mock content block."""
    
    def __init__(self, text: str):
        self.text = text

class PineconeRAG:
    """
    Production-ready RAG system using Pinecone vector database.
    
    This implementation provides:
    - Vector storage with Pinecone
    - Embeddings with VoyageAI
    - Text generation with Claude
    - Production-ready error handling and batching
    """
    
    def __init__(self, config: Optional[PineconeConfig] = None, use_mock: bool = True):
        """
        Initialize Pinecone RAG system.
        
        Args:
            config: Configuration for the system
            use_mock: Whether to use mock services for testing
        """
        self.config = config or PineconeConfig()
        self.use_mock = use_mock
        
        # Initialize clients
        self.pinecone_client = None
        self.voyage_client = None
        self.anthropic_client = None
        self.index = None
        
        self._setup_clients()
    
    def _setup_clients(self):
        """Setup API clients."""
        if self.use_mock:
            # Mock clients for testing
            self.pinecone_client = MockPinecone("mock-api-key")
            self.voyage_client = MockVoyageClient("mock-api-key")
            self.anthropic_client = MockAnthropicClient("mock-api-key")
        else:
            # Real clients
            try:
                import pinecone
                import voyageai
                import anthropic
                
                # Initialize real clients
                pinecone_api_key = os.getenv("PINECONE_API_KEY")
                voyage_api_key = os.getenv("VOYAGE_API_KEY")
                anthropic_api_key = os.getenv("ANTHROPIC_API_KEY")
                
                if not all([pinecone_api_key, voyage_api_key, anthropic_api_key]):
                    raise ValueError("Missing required API keys")
                
                self.pinecone_client = pinecone.Pinecone(api_key=pinecone_api_key)
                self.voyage_client = voyageai.Client(api_key=voyage_api_key)
                self.anthropic_client = anthropic.Anthropic(api_key=anthropic_api_key)
                
            except ImportError as e:
                raise ImportError(f"Required packages not installed: {e}")
    
    def setup_index(self):
        """Setup Pinecone index."""
        
        # Check if index exists
        existing_indexes = [idx["name"] for idx in self.pinecone_client.list_indexes()]
        
        if self.config.index_name not in existing_indexes:
            # Create index
            if self.use_mock:
                spec = MockServerlessSpec(
                    cloud=self.config.cloud_provider,
                    region=self.config.cloud_region
                )
            else:
                from pinecone import ServerlessSpec
                spec = ServerlessSpec(
                    cloud=self.config.cloud_provider,
                    region=self.config.cloud_region
                )
            
            self.pinecone_client.create_index(
                self.config.index_name,
                dimension=self.config.embedding_dimension,
                metric=self.config.similarity_metric,
                spec=spec
            )
            
            # Wait for index to be ready
            if not self.use_mock:
                while not self.pinecone_client.describe_index(self.config.index_name)["status"]["ready"]:
                    time.sleep(1)
        
        # Connect to index
        self.index = self.pinecone_client.Index(self.config.index_name)
        
        # Check index stats
        stats = self.index.describe_index_stats()
        print(f"Index '{self.config.index_name}' ready. Vector count: {stats['total_vector_count']}")
    
    def create_sample_dataset(self) -> pd.DataFrame:
        """Create sample product dataset for demonstration."""
        sample_data = [
            {
                "text": "Scientific Explorer My First Science Kids Science Experiment Kit - Experiments to spark creativity and curiosity, grow watery crystals, create a rainbow in a plate, explore the science of color and more. Represents STEM principles. Includes various materials and instructions. Recommended for children 4 years and older with adult supervision."
            },
            {
                "text": "Super Science Magnet Kit - Educational magnetic science kit for learning about magnetism and magnetic fields. Perfect for young scientists."
            },
            {
                "text": "BRIGHT Atom Model - Student molecular model kit for learning chemistry and atomic structure. Hands-on educational tool."
            },
            {
                "text": "Thames & Kosmos Biology Genetics and DNA - Learn the basics of genetics and DNA. Assemble a model to see the double-stranded helical structure of DNA. 20 experiments in the 48 page manual."
            },
            {
                "text": "Educational Insights Nancy B's Science Club Binoculars and Wildlife Activity Journal - 4x magnification binoculars and 22-page activity journal packed with scientific activities. Supports STEM learning for ages 8-11."
            }
        ]
        
        return pd.DataFrame(sample_data)
    
    def upload_data_to_pinecone(self, df: pd.DataFrame):
        """Upload data to Pinecone index with batching."""
        
        descriptions = df["text"].tolist()
        
        print(f"Uploading {len(descriptions)} items to Pinecone...")
        
        for i in range(0, len(descriptions), self.config.batch_size):
            batch_end = min(len(descriptions), i + self.config.batch_size)
            batch_descriptions = descriptions[i:batch_end]
            
            # Create embeddings
            try:
                embeddings_result = self.voyage_client.embed(
                    batch_descriptions,
                    model=self.config.embedding_model,
                    input_type="document"
                )
                embeddings = embeddings_result.embeddings
            except Exception as e:
                if not self.use_mock:
                    print(f"Rate limit hit, waiting 5 seconds...")
                    time.sleep(5)
                    embeddings_result = self.voyage_client.embed(
                        batch_descriptions,
                        model=self.config.embedding_model,
                        input_type="document"
                    )
                    embeddings = embeddings_result.embeddings
                else:
                    raise e
            
            # Prepare vectors for upsert
            vectors_to_upsert = []
            for j, (description, embedding) in enumerate(zip(batch_descriptions, embeddings)):
                vector_id = f"description_{i + j}"
                metadata = {"description": description}
                vectors_to_upsert.append((vector_id, embedding, metadata))
            
            # Upsert to Pinecone
            self.index.upsert(vectors=vectors_to_upsert)
            
            print(f"Uploaded batch {i//self.config.batch_size + 1}/{(len(descriptions)-1)//self.config.batch_size + 1}")
        
        print("Data upload completed!")
    
    def generate_search_keywords(self, question: str) -> List[str]:
        """Generate diverse search keywords from a question using Claude."""
        
        prompt = f"""Given a question, generate a list of 5 very diverse search keywords that can be used to search for products.

The question is: {question}

Output your keywords as a JSON array of strings. Only output valid JSON."""
        
        try:
            if hasattr(self.anthropic_client, 'messages'):
                # Modern API
                response = self.anthropic_client.messages_create(
                    model="claude-2.1",
                    messages=[{"role": "user", "content": prompt}],
                    max_tokens=200
                )
                content = response.content[0].text
            else:
                # Legacy API
                response = self.anthropic_client.completions_create(
                    model="claude-2.1",
                    prompt=f"\n\nHuman: {prompt}\n\nAssistant:",
                    max_tokens_to_sample=200
                )
                content = response.completion
            
            # Parse JSON response
            try:
                keywords = json.loads(content)
                if isinstance(keywords, list):
                    return keywords[:5]  # Limit to 5 keywords
            except json.JSONDecodeError:
                pass
            
        except Exception as e:
            print(f"Error generating keywords: {e}")
        
        # Fallback: simple keyword extraction
        return [question]
    
    def search_pinecone(self, query: str, use_keywords: bool = True) -> List[str]:
        """Search Pinecone for relevant documents."""
        
        if use_keywords:
            # Generate diverse keywords
            keywords = self.generate_search_keywords(query)
        else:
            keywords = [query]
        
        all_results = []
        
        for keyword in keywords:
            # Create embedding for keyword
            embedding_result = self.voyage_client.embed(
                [keyword],
                model=self.config.embedding_model,
                input_type="query"
            )
            query_embedding = embedding_result.embeddings[0]
            
            # Search Pinecone
            search_results = self.index.query(
                vector=query_embedding,
                top_k=3,  # Get top 3 per keyword
                include_metadata=True
            )
            
            # Extract descriptions
            for match in search_results["matches"]:
                if "metadata" in match and "description" in match["metadata"]:
                    all_results.append(match["metadata"]["description"])
        
        # Remove duplicates while preserving order
        unique_results = []
        seen = set()
        for result in all_results:
            if result not in seen:
                unique_results.append(result)
                seen.add(result)
        
        return unique_results[:self.config.top_k]
    
    def generate_answer(self, question: str, search_results: List[str]) -> str:
        """Generate answer using Claude based on search results."""
        
        # Format search results
        formatted_results = ""
        for i, result in enumerate(search_results, 1):
            formatted_results += f"<item index=\"{i}\">\n<page_content>\n{result}\n</page_content>\n</item>\n"
        
        formatted_results = f"<search_results>\n{formatted_results}</search_results>"
        
        prompt = f"""{formatted_results}

Using the search results provided within the <search_results></search_results> tags, please answer the following question: {question}

Do not reference the search results in your answer."""
        
        try:
            if hasattr(self.anthropic_client, 'messages'):
                # Modern API
                response = self.anthropic_client.messages_create(
                    model="claude-2.1",
                    messages=[{"role": "user", "content": prompt}],
                    max_tokens=500
                )
                return response.content[0].text
            else:
                # Legacy API
                response = self.anthropic_client.completions_create(
                    model="claude-2.1",
                    prompt=f"\n\nHuman: {prompt}\n\nAssistant:",
                    max_tokens_to_sample=500
                )
                return response.completion
                
        except Exception as e:
            print(f"Error generating answer: {e}")
            return "I apologize, but I encountered an error generating a response."
    
    def query(self, question: str, use_keywords: bool = True) -> str:
        """
        Query the RAG system.
        
        Args:
            question: User question
            use_keywords: Whether to use keyword generation for search
            
        Returns:
            Generated answer
        """
        if self.index is None:
            raise ValueError("Index not setup. Call setup_index() first.")
        
        print(f"Processing query: {question}")
        
        # Search for relevant documents
        search_results = self.search_pinecone(question, use_keywords)
        
        print(f"Found {len(search_results)} relevant results")
        
        # Generate answer
        answer = self.generate_answer(question, search_results)
        
        return answer
    
    def demo(self):
        """Run a demonstration of the Pinecone RAG system."""
        
        print("=" * 60)
        print("Pinecone RAG Demo")
        print("=" * 60)
        
        # Setup index
        print("Setting up Pinecone index...")
        self.setup_index()
        
        # Check if index is empty
        stats = self.index.describe_index_stats()
        if stats["total_vector_count"] == 0:
            print("Index is empty. Uploading sample data...")
            
            # Create and upload sample data
            df = self.create_sample_dataset()
            self.upload_data_to_pinecone(df)
        else:
            print(f"Index already contains {stats['total_vector_count']} vectors")
        
        # Test queries
        test_queries = [
            "I want to get my daughter more interested in science. What kind of gifts should I get her?",
            "What science experiments can kids do at home?",
            "What educational toys teach about DNA and genetics?"
        ]
        
        for i, query in enumerate(test_queries, 1):
            print(f"\n--- Query {i} ---")
            print(f"Question: {query}")
            print("-" * 40)
            
            try:
                answer = self.query(query)
                print(f"Answer: {answer}")
            except Exception as e:
                print(f"Error: {e}")
        
        print("\n" + "=" * 60)
        print("Pinecone RAG Demo completed!")

def main():
    """Main function to demonstrate Pinecone RAG."""
    
    print("Testing Pinecone RAG with Mock Components:")
    print("=" * 60)
    
    # Test with mock components
    rag_system = PineconeRAG(use_mock=True)
    rag_system.demo()
    
    # Optionally test with real components if API keys are available
    try:
        print("\n\nTesting with Real Components:")
        print("=" * 60)
        
        required_keys = ["PINECONE_API_KEY", "VOYAGE_API_KEY", "ANTHROPIC_API_KEY"]
        if all(os.getenv(key) for key in required_keys):
            real_rag = PineconeRAG(use_mock=False)
            real_rag.demo()
        else:
            missing_keys = [key for key in required_keys if not os.getenv(key)]
            print(f"Missing API keys: {missing_keys}. Skipping real component test.")
            
    except ImportError as e:
        print(f"Real components not available: {e}")
    except Exception as e:
        print(f"Error with real components: {e}")

if __name__ == "__main__":
    main()