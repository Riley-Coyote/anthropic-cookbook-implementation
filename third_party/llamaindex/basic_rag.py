"""
Basic RAG Pipeline with LlamaIndex - Production Implementation

This module provides a production-ready implementation of a basic RAG pipeline
using LlamaIndex with Claude models and mock embeddings for testing.
"""

import os
import tempfile
from typing import List, Optional, Dict, Any
from pathlib import Path
import numpy as np
from dataclasses import dataclass

# Mock LlamaIndex classes for when the library isn't installed
class MockEmbedding:
    """Mock embedding model that generates random embeddings for testing."""
    
    def __init__(self, model_name: str = "mock-bge-base-en-v1.5", embed_dim: int = 768):
        self.model_name = model_name
        self.embed_dim = embed_dim
        np.random.seed(42)  # For reproducible mock embeddings
    
    def get_text_embedding(self, text: str) -> List[float]:
        """Generate mock embedding for text."""
        # Use hash of text as seed for consistent embeddings per text
        seed = hash(text) % (2**32)
        np.random.seed(seed)
        return np.random.normal(0, 1, self.embed_dim).tolist()
    
    def get_text_embeddings(self, texts: List[str]) -> List[List[float]]:
        """Generate mock embeddings for multiple texts."""
        return [self.get_text_embedding(text) for text in texts]

class MockDocument:
    """Mock document class."""
    
    def __init__(self, text: str, metadata: Optional[Dict] = None):
        self.text = text
        self.metadata = metadata or {}
        self.id_ = str(hash(text))

class MockLLM:
    """Mock LLM that simulates Claude responses."""
    
    def __init__(self, model: str = "claude-3-opus-20240229", temperature: float = 0.0):
        self.model = model
        self.temperature = temperature
    
    def complete(self, prompt: str) -> str:
        """Generate mock completion."""
        # Simple mock response based on prompt content
        if "what did author do growing up" in prompt.lower():
            return ("Based on the provided context, the author worked on writing and programming "
                   "while growing up. For writing, he wrote short stories, though he felt they were "
                   "not very good. For programming, in 9th grade he tried writing programs on an "
                   "IBM 1401 computer using Fortran and punch cards.")
        elif "population" in prompt.lower():
            return "Based on the context, I can provide information about population from the retrieved documents."
        else:
            return f"Based on the provided context about the query '{prompt[:50]}...', here is the relevant information."

class MockVectorStoreIndex:
    """Mock vector store index."""
    
    def __init__(self, documents: List[MockDocument], embed_model: MockEmbedding):
        self.documents = documents
        self.embed_model = embed_model
        self.embeddings = [embed_model.get_text_embedding(doc.text) for doc in documents]
    
    def as_query_engine(self, similarity_top_k: int = 3, **kwargs):
        """Create a mock query engine."""
        return MockQueryEngine(self.documents, self.embeddings, self.embed_model, similarity_top_k)
    
    @classmethod
    def from_documents(cls, documents: List[MockDocument], embed_model: MockEmbedding = None, **kwargs):
        """Create index from documents."""
        if embed_model is None:
            embed_model = MockEmbedding()
        return cls(documents, embed_model)

class MockQueryEngine:
    """Mock query engine that performs semantic search."""
    
    def __init__(self, documents: List[MockDocument], embeddings: List[List[float]], 
                 embed_model: MockEmbedding, similarity_top_k: int = 3):
        self.documents = documents
        self.embeddings = np.array(embeddings)
        self.embed_model = embed_model
        self.similarity_top_k = similarity_top_k
        self.llm = MockLLM()
    
    def query(self, query_str: str) -> 'MockResponse':
        """Execute query and return response."""
        # Get query embedding
        query_embedding = np.array(self.embed_model.get_text_embedding(query_str))
        
        # Calculate similarities (cosine similarity)
        similarities = []
        for doc_embedding in self.embeddings:
            doc_embedding = np.array(doc_embedding)
            similarity = np.dot(query_embedding, doc_embedding) / (
                np.linalg.norm(query_embedding) * np.linalg.norm(doc_embedding)
            )
            similarities.append(similarity)
        
        # Get top-k most similar documents
        top_indices = np.argsort(similarities)[::-1][:self.similarity_top_k]
        relevant_docs = [self.documents[i] for i in top_indices]
        
        # Create context from relevant documents
        context = "\n\n".join([doc.text for doc in relevant_docs])
        
        # Generate response
        prompt = f"Context:\n{context}\n\nQuery: {query_str}\n\nAnswer:"
        response_text = self.llm.complete(prompt)
        
        return MockResponse(response_text, relevant_docs)

class MockResponse:
    """Mock response object."""
    
    def __init__(self, response: str, source_nodes: List[MockDocument]):
        self.response = response
        self.source_nodes = source_nodes
    
    def __str__(self):
        return self.response

@dataclass
class RAGConfig:
    """Configuration for RAG pipeline."""
    chunk_size: int = 512
    similarity_top_k: int = 3
    temperature: float = 0.0
    embedding_model: str = "BAAI/bge-base-en-v1.5"
    llm_model: str = "claude-3-opus-20240229"

class BasicRAGWithLlamaIndex:
    """
    Production-ready Basic RAG Pipeline with LlamaIndex.
    
    This implementation provides a complete RAG system that can work with
    mock data for testing or real LlamaIndex components for production use.
    """
    
    def __init__(self, config: Optional[RAGConfig] = None, use_mock: bool = True):
        """
        Initialize the RAG pipeline.
        
        Args:
            config: RAG configuration
            use_mock: Whether to use mock implementations for testing
        """
        self.config = config or RAGConfig()
        self.use_mock = use_mock
        
        # Initialize components
        self.embed_model = None
        self.llm = None
        self.index = None
        self.query_engine = None
        
        self._setup_components()
    
    def _setup_components(self):
        """Setup LLM and embedding components."""
        if self.use_mock:
            self.embed_model = MockEmbedding(self.config.embedding_model)
            self.llm = MockLLM(self.config.llm_model, self.config.temperature)
        else:
            # Real LlamaIndex components (requires actual installation)
            try:
                from llama_index.llms.anthropic import Anthropic
                from llama_index.embeddings.huggingface import HuggingFaceEmbedding
                from llama_index.core import Settings
                
                self.llm = Anthropic(
                    temperature=self.config.temperature, 
                    model=self.config.llm_model
                )
                self.embed_model = HuggingFaceEmbedding(
                    model_name=self.config.embedding_model
                )
                
                # Set global settings
                Settings.llm = self.llm
                Settings.embed_model = self.embed_model
                Settings.chunk_size = self.config.chunk_size
                
            except ImportError:
                raise ImportError(
                    "LlamaIndex not installed. Set use_mock=True for testing or "
                    "install with: pip install llama-index llama-index-llms-anthropic "
                    "llama-index-embeddings-huggingface"
                )
    
    def load_documents_from_directory(self, directory_path: str) -> List[MockDocument]:
        """
        Load documents from a directory.
        
        Args:
            directory_path: Path to directory containing documents
            
        Returns:
            List of loaded documents
        """
        documents = []
        directory = Path(directory_path)
        
        if not directory.exists():
            raise FileNotFoundError(f"Directory not found: {directory_path}")
        
        for file_path in directory.glob("*.txt"):
            try:
                with open(file_path, 'r', encoding='utf-8') as f:
                    text = f.read()
                    doc = MockDocument(
                        text=text,
                        metadata={"file_path": str(file_path), "file_name": file_path.name}
                    )
                    documents.append(doc)
            except Exception as e:
                print(f"Error loading {file_path}: {e}")
        
        return documents
    
    def create_sample_documents(self) -> List[MockDocument]:
        """Create sample documents for testing."""
        sample_texts = [
            """Paul Graham grew up working on two main things outside of school: writing and programming. 
            For writing, he wrote short stories, though he acknowledges they were not very good and lacked plot. 
            For programming, in 9th grade he started working with an IBM 1401 computer that his school district used, 
            programming in an early version of Fortran using punch cards.""",
            
            """The author's early experiences with computers were challenging. The IBM 1401 computer used punch cards 
            and an early version of Fortran. Despite having access to this computer, he found it difficult to figure 
            out what to do with it, as the only inputs available were simple card readers.""",
            
            """During his youth, the author pursued creative writing alongside programming. He wrote short stories 
            but was critical of his own work, noting that his stories had little plot and were mainly character 
            studies with strong emotions. This early writing experience shaped his later appreciation for narrative structure.""",
            
            """The transition from school to practical programming was significant for the author. Moving from 
            theoretical computer science concepts to actual programming on real hardware like the IBM 1401 presented 
            unique challenges and learning opportunities."""
        ]
        
        return [MockDocument(text=text, metadata={"source": f"sample_{i}"}) 
                for i, text in enumerate(sample_texts)]
    
    def build_index(self, documents: List[MockDocument]):
        """
        Build vector store index from documents.
        
        Args:
            documents: List of documents to index
        """
        if self.use_mock:
            self.index = MockVectorStoreIndex.from_documents(documents, self.embed_model)
        else:
            from llama_index.core import VectorStoreIndex
            self.index = VectorStoreIndex.from_documents(documents)
    
    def create_query_engine(self):
        """Create query engine from the index."""
        if self.index is None:
            raise ValueError("Index not built. Call build_index() first.")
        
        self.query_engine = self.index.as_query_engine(
            similarity_top_k=self.config.similarity_top_k
        )
    
    def query(self, query_str: str) -> str:
        """
        Execute a query against the RAG pipeline.
        
        Args:
            query_str: Query string
            
        Returns:
            Response string
        """
        if self.query_engine is None:
            raise ValueError("Query engine not created. Call create_query_engine() first.")
        
        response = self.query_engine.query(query_str)
        return str(response)
    
    def setup_pipeline(self, documents: Optional[List[MockDocument]] = None):
        """
        Setup the complete RAG pipeline.
        
        Args:
            documents: Optional list of documents. If None, uses sample documents.
        """
        if documents is None:
            documents = self.create_sample_documents()
        
        self.build_index(documents)
        self.create_query_engine()
    
    def run_demo(self):
        """Run a demonstration of the RAG pipeline."""
        print("Setting up Basic RAG Pipeline with LlamaIndex...")
        
        # Setup pipeline with sample documents
        self.setup_pipeline()
        
        # Test queries
        test_queries = [
            "What did the author do growing up?",
            "What challenges did the author face with early computers?",
            "Tell me about the author's writing experience.",
        ]
        
        print(f"\nTesting RAG pipeline with {len(test_queries)} queries:")
        print("=" * 60)
        
        for i, query in enumerate(test_queries, 1):
            print(f"\nQuery {i}: {query}")
            print("-" * 40)
            try:
                response = self.query(query)
                print(f"Response: {response}")
            except Exception as e:
                print(f"Error: {e}")
        
        print("\n" + "=" * 60)
        print("Demo completed successfully!")

def main():
    """Main function to demonstrate the Basic RAG pipeline."""
    
    # Test with mock components
    print("Testing with Mock Components:")
    print("=" * 50)
    
    rag_system = BasicRAGWithLlamaIndex(use_mock=True)
    rag_system.run_demo()
    
    # Optionally test with real components if available
    try:
        print("\n\nTesting with Real LlamaIndex Components:")
        print("=" * 50)
        
        # Only attempt if environment is configured
        if os.getenv('ANTHROPIC_API_KEY'):
            real_rag = BasicRAGWithLlamaIndex(use_mock=False)
            real_rag.run_demo()
        else:
            print("ANTHROPIC_API_KEY not set. Skipping real component test.")
            
    except ImportError as e:
        print(f"Real components not available: {e}")
    except Exception as e:
        print(f"Error with real components: {e}")

if __name__ == "__main__":
    main()