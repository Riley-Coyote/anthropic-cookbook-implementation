"""
Multi-Document Agents with LlamaIndex - Production Implementation

This module implements a multi-document agent system that can handle queries
across multiple documents using ReAct agents and document-specific tools.
"""

import os
import asyncio
from typing import List, Dict, Any, Optional, Tuple
from dataclasses import dataclass
import numpy as np
from pathlib import Path

# Mock implementations for testing
class MockTool:
    """Mock tool for query engines."""
    
    def __init__(self, name: str, description: str, query_engine):
        self.name = name
        self.description = description
        self.query_engine = query_engine
    
    def call(self, query: str) -> str:
        """Call the tool with a query."""
        return str(self.query_engine.query(query))

class MockReActAgent:
    """Mock ReAct Agent implementation."""
    
    def __init__(self, tools: List[MockTool], llm=None, verbose: bool = True):
        self.tools = tools
        self.llm = llm
        self.verbose = verbose
        self.tool_map = {tool.name: tool for tool in tools}
    
    def chat(self, message: str) -> str:
        """Chat with the agent."""
        if self.verbose:
            print(f"Agent received query: {message}")
        
        # Simple logic to select appropriate tool based on keywords
        selected_tool = self._select_tool(message)
        
        if selected_tool:
            if self.verbose:
                print(f"Using tool: {selected_tool.name}")
            result = selected_tool.call(message)
            return f"Using {selected_tool.name}: {result}"
        else:
            return f"I don't have specific information about that query in my available documents."
    
    def _select_tool(self, message: str) -> Optional[MockTool]:
        """Select the most appropriate tool based on the message."""
        message_lower = message.lower()
        
        # Simple keyword matching for tool selection
        for tool in self.tools:
            tool_keywords = tool.name.lower().split('_')
            if any(keyword in message_lower for keyword in tool_keywords):
                return tool
        
        # Default to first tool if no specific match
        return self.tools[0] if self.tools else None

class MockIndexNode:
    """Mock IndexNode for representing document indices."""
    
    def __init__(self, text: str, index_id: str, obj: Any):
        self.text = text
        self.index_id = index_id
        self.obj = obj

# Import mock classes from basic_rag
from .basic_rag import MockDocument, MockEmbedding, MockVectorStoreIndex, MockLLM, MockQueryEngine

@dataclass
class MultiDocConfig:
    """Configuration for multi-document agents."""
    chunk_size: int = 512
    similarity_top_k: int = 3
    temperature: float = 0.0
    embedding_model: str = "BAAI/bge-base-en-v1.5"
    llm_model: str = "claude-3-opus-20240229"
    verbose: bool = True

class WikipediaDataLoader:
    """Mock Wikipedia data loader for testing."""
    
    @staticmethod
    def create_sample_city_data() -> Dict[str, List[MockDocument]]:
        """Create sample city data for testing."""
        city_data = {
            "Toronto": [
                MockDocument(
                    text="""Toronto is the capital city of Ontario and the most populous city in Canada. 
                    With a recorded population of 2,794,356 in 2021, it is the fourth-most populous city in North America. 
                    Toronto is an international centre of business, finance, arts, and culture, and is recognized as one of 
                    the most multicultural and cosmopolitan cities in the world.""",
                    metadata={"source": "wikipedia", "city": "Toronto"}
                )
            ],
            "Seattle": [
                MockDocument(
                    text="""Seattle is a seaport city on the West Coast of the United States. It is the seat of King County, Washington. 
                    With a 2020 population of 737,015, it is the largest city in both the state of Washington and the Pacific Northwest 
                    region of North America. Seattle is home to many major technology companies including Amazon and Microsoft.""",
                    metadata={"source": "wikipedia", "city": "Seattle"}
                )
            ],
            "Chicago": [
                MockDocument(
                    text="""Chicago is the most populous city in the U.S. state of Illinois and the third-most populous in the United States. 
                    With a population of 2,746,388 in the 2020 census, it is the most populous city in the Midwest. 
                    Chicago is an international hub for finance, culture, commerce, industry, education, technology, 
                    telecommunications, and transportation.""",
                    metadata={"source": "wikipedia", "city": "Chicago"}
                )
            ],
            "Boston": [
                MockDocument(
                    text="""Boston is the capital and most populous city of the Commonwealth of Massachusetts in the United States. 
                    The city proper covers about 48.4 square miles with a population of 675,647 in 2020. 
                    Boston has many professional sports teams including the Red Sox (baseball), Celtics (basketball), 
                    Bruins (hockey), and Patriots (football).""",
                    metadata={"source": "wikipedia", "city": "Boston"}
                )
            ],
            "Houston": [
                MockDocument(
                    text="""Houston is the most populous city in Texas, fourth-most populous city in the United States. 
                    Houston was founded by land investors on August 30, 1836, at the confluence of Buffalo Bayou and White Oak Bayou. 
                    The city was incorporated on June 5, 1837, and named after Sam Houston, who was president of the Republic of Texas 
                    at the time.""",
                    metadata={"source": "wikipedia", "city": "Houston"}
                )
            ]
        }
        return city_data

class MultiDocumentAgents:
    """
    Multi-Document Agent system using LlamaIndex.
    
    This system creates specialized agents for different documents/topics
    and uses a top-level retriever to route queries to the appropriate agent.
    """
    
    def __init__(self, config: Optional[MultiDocConfig] = None, use_mock: bool = True):
        """
        Initialize the multi-document agent system.
        
        Args:
            config: Configuration for the system
            use_mock: Whether to use mock implementations
        """
        self.config = config or MultiDocConfig()
        self.use_mock = use_mock
        
        # Initialize components
        self.embed_model = None
        self.llm = None
        self.agents = {}
        self.top_level_index = None
        self.top_level_query_engine = None
        
        self._setup_components()
    
    def _setup_components(self):
        """Setup LLM and embedding components."""
        if self.use_mock:
            self.embed_model = MockEmbedding(self.config.embedding_model)
            self.llm = MockLLM(self.config.llm_model, self.config.temperature)
        else:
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
                
                Settings.llm = self.llm
                Settings.embed_model = self.embed_model
                Settings.chunk_size = self.config.chunk_size
                
            except ImportError:
                raise ImportError("LlamaIndex not installed. Set use_mock=True for testing.")
    
    def create_document_agent(self, title: str, documents: List[MockDocument]) -> MockReActAgent:
        """
        Create a ReAct agent for a specific set of documents.
        
        Args:
            title: Title/identifier for the document set
            documents: List of documents for this agent
            
        Returns:
            ReAct agent configured for these documents
        """
        # Create vector index for documents
        vector_index = MockVectorStoreIndex.from_documents(documents, self.embed_model)
        
        # Create summary index (simplified as another vector index for mock)
        summary_index = MockVectorStoreIndex.from_documents(documents, self.embed_model)
        
        # Create query engines
        vector_query_engine = vector_index.as_query_engine(
            similarity_top_k=self.config.similarity_top_k
        )
        summary_query_engine = summary_index.as_query_engine(
            similarity_top_k=self.config.similarity_top_k
        )
        
        # Create tools
        tools = [
            MockTool(
                name="vector_tool",
                description=f"Useful for retrieving specific context from {title}",
                query_engine=vector_query_engine
            ),
            MockTool(
                name="summary_tool", 
                description=f"Useful for summarization questions related to {title}",
                query_engine=summary_query_engine
            )
        ]
        
        # Create ReAct agent
        agent = MockReActAgent(
            tools=tools,
            llm=self.llm,
            verbose=self.config.verbose
        )
        
        return agent
    
    def build_agents(self, documents_dict: Dict[str, List[MockDocument]]):
        """
        Build ReAct agents for each document set.
        
        Args:
            documents_dict: Dictionary mapping titles to document lists
        """
        if self.config.verbose:
            print(f"Building agents for {len(documents_dict)} document sets...")
        
        for title, documents in documents_dict.items():
            if self.config.verbose:
                print(f"Creating agent for: {title}")
            
            agent = self.create_document_agent(title, documents)
            self.agents[title] = agent
    
    def create_top_level_retriever(self):
        """Create top-level retriever to choose appropriate agent."""
        
        # Create IndexNodes for each agent
        objects = []
        for title, agent in self.agents.items():
            summary = (
                f"This content contains information about {title}. Use this index if you need to "
                f"lookup specific facts about {title}. Do not use this index if you want to "
                f"analyze multiple cities."
            )
            
            node = MockIndexNode(
                text=summary,
                index_id=title,
                obj=agent
            )
            objects.append(node)
        
        # Create top-level vector index
        self.top_level_index = MockVectorStoreIndex(
            documents=[MockDocument(obj.text, {"title": obj.index_id}) for obj in objects],
            embed_model=self.embed_model
        )
        
        # Create query engine
        self.top_level_query_engine = TopLevelQueryEngine(
            objects=objects,
            embed_model=self.embed_model,
            similarity_top_k=1,
            verbose=self.config.verbose
        )
    
    def query(self, query_str: str) -> str:
        """
        Query the multi-document system.
        
        Args:
            query_str: Query string
            
        Returns:
            Response from the appropriate agent
        """
        if self.top_level_query_engine is None:
            raise ValueError("Top-level retriever not created. Call setup_system() first.")
        
        response = self.top_level_query_engine.query(query_str)
        return str(response)
    
    def setup_system(self, documents_dict: Optional[Dict[str, List[MockDocument]]] = None):
        """
        Setup the complete multi-document agent system.
        
        Args:
            documents_dict: Optional document dictionary. Uses sample data if None.
        """
        if documents_dict is None:
            documents_dict = WikipediaDataLoader.create_sample_city_data()
        
        self.build_agents(documents_dict)
        self.create_top_level_retriever()
    
    def run_demo(self):
        """Run a demonstration of the multi-document agent system."""
        print("Setting up Multi-Document Agent System...")
        print("=" * 60)
        
        # Setup system with sample data
        self.setup_system()
        
        # Test queries
        test_queries = [
            "What is the population of Toronto?",
            "Who and when was Houston founded?", 
            "Summarize about the sports teams in Boston",
            "Give me a summary on all the positive aspects of Chicago",
            "Tell me about technology companies in Seattle"
        ]
        
        print(f"\nTesting multi-document system with {len(test_queries)} queries:")
        print("=" * 60)
        
        for i, query in enumerate(test_queries, 1):
            print(f"\nQuery {i}: {query}")
            print("-" * 50)
            try:
                response = self.query(query)
                print(f"Response: {response}")
            except Exception as e:
                print(f"Error: {e}")
        
        print("\n" + "=" * 60)
        print("Multi-document demo completed successfully!")

class TopLevelQueryEngine:
    """Top-level query engine that routes to appropriate agents."""
    
    def __init__(self, objects: List[MockIndexNode], embed_model: MockEmbedding, 
                 similarity_top_k: int = 1, verbose: bool = True):
        self.objects = objects
        self.embed_model = embed_model
        self.similarity_top_k = similarity_top_k
        self.verbose = verbose
        
        # Pre-compute embeddings for object descriptions
        self.object_embeddings = [
            embed_model.get_text_embedding(obj.text) for obj in objects
        ]
    
    def query(self, query_str: str) -> str:
        """
        Route query to appropriate agent.
        
        Args:
            query_str: Query string
            
        Returns:
            Response from selected agent
        """
        # Get query embedding
        query_embedding = np.array(self.embed_model.get_text_embedding(query_str))
        
        # Calculate similarities with object descriptions
        similarities = []
        for obj_embedding in self.object_embeddings:
            obj_embedding = np.array(obj_embedding)
            similarity = np.dot(query_embedding, obj_embedding) / (
                np.linalg.norm(query_embedding) * np.linalg.norm(obj_embedding)
            )
            similarities.append(similarity)
        
        # Select best matching agent
        best_idx = np.argmax(similarities)
        selected_object = self.objects[best_idx]
        
        if self.verbose:
            print(f"Retrieval entering {selected_object.index_id}: ReActAgent")
            print(f"Retrieving from object ReActAgent with query {query_str}")
        
        # Query the selected agent
        response = selected_object.obj.chat(query_str)
        
        return response

def main():
    """Main function to demonstrate the Multi-Document Agent system."""
    
    print("Testing Multi-Document Agents with Mock Components:")
    print("=" * 60)
    
    # Test with mock components
    multi_doc_system = MultiDocumentAgents(use_mock=True)
    multi_doc_system.run_demo()
    
    # Optionally test with real components if available
    try:
        print("\n\nTesting with Real LlamaIndex Components:")
        print("=" * 60)
        
        if os.getenv('ANTHROPIC_API_KEY'):
            real_system = MultiDocumentAgents(use_mock=False)
            real_system.run_demo()
        else:
            print("ANTHROPIC_API_KEY not set. Skipping real component test.")
            
    except ImportError as e:
        print(f"Real components not available: {e}")
    except Exception as e:
        print(f"Error with real components: {e}")

if __name__ == "__main__":
    main()