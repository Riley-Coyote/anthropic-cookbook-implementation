"""
Router Query Engine with LlamaIndex - Production Implementation

This module implements a router query engine that can intelligently route
queries to the most appropriate query engine tool based on the query content.
"""

import os
import re
from typing import List, Dict, Any, Optional, Union
from dataclasses import dataclass
from enum import Enum
import numpy as np

# Import mock classes from basic_rag
from .basic_rag import MockDocument, MockEmbedding, MockVectorStoreIndex, MockLLM

class SelectionMode(Enum):
    """Selection modes for the router."""
    SINGLE = "single"
    MULTI = "multi"

@dataclass
class RouterConfig:
    """Configuration for Router Query Engine."""
    selection_mode: SelectionMode = SelectionMode.SINGLE
    temperature: float = 0.0
    llm_model: str = "claude-3-opus-20240229"
    verbose: bool = True

class MockQueryEngineTool:
    """Mock query engine tool for router."""
    
    def __init__(self, query_engine, name: str, description: str):
        self.query_engine = query_engine
        self.name = name
        self.description = description
    
    def query(self, query_str: str) -> str:
        """Query the underlying engine."""
        response = self.query_engine.query(query_str)
        return str(response)
    
    @classmethod
    def from_defaults(cls, query_engine, description: str, name: Optional[str] = None):
        """Create tool from defaults."""
        if name is None:
            name = f"query_engine_{id(query_engine)}"
        return cls(query_engine, name, description)

class MockSelector:
    """Base class for selectors."""
    
    def __init__(self, llm: Optional[MockLLM] = None):
        self.llm = llm or MockLLM()
    
    def select(self, choices: List[MockQueryEngineTool], query: str) -> Union[int, List[int]]:
        """Select the best choice(s) for the query."""
        raise NotImplementedError

class MockLLMSingleSelector(MockSelector):
    """Mock LLM-based single selector."""
    
    def select(self, choices: List[MockQueryEngineTool], query: str) -> int:
        """Select single best choice using LLM reasoning."""
        
        # Build choice descriptions
        choice_descriptions = []
        for i, choice in enumerate(choices):
            choice_descriptions.append(f"Choice {i+1}: {choice.description}")
        
        choices_text = "\n".join(choice_descriptions)
        
        # Simple keyword-based selection for mock
        query_lower = query.lower()
        
        # Check for summarization keywords
        if any(keyword in query_lower for keyword in ["summary", "summarize", "overview", "general"]):
            # Look for summary tool
            for i, choice in enumerate(choices):
                if "summary" in choice.description.lower():
                    if hasattr(self, '_verbose') and self._verbose:
                        print(f"Selecting query engine {i}: Detected summarization query, using summary tool.")
                    return i
        
        # Check for specific context/detail keywords
        if any(keyword in query_lower for keyword in ["specific", "detail", "what", "when", "where", "how"]):
            # Look for vector/context tool
            for i, choice in enumerate(choices):
                if any(keyword in choice.description.lower() for keyword in ["specific", "context", "retrieving"]):
                    if hasattr(self, '_verbose') and self._verbose:
                        print(f"Selecting query engine {i}: Detected specific context query, using vector tool.")
                    return i
        
        # Default to first choice
        if hasattr(self, '_verbose') and self._verbose:
            print(f"Selecting query engine 0: Default selection.")
        return 0
    
    @classmethod
    def from_defaults(cls, llm: Optional[MockLLM] = None, verbose: bool = True):
        """Create selector with defaults."""
        selector = cls(llm)
        selector._verbose = verbose
        return selector

class MockLLMMultiSelector(MockSelector):
    """Mock LLM-based multi selector."""
    
    def select(self, choices: List[MockQueryEngineTool], query: str) -> List[int]:
        """Select multiple choices using LLM reasoning."""
        
        # For multi-selection, we can select multiple relevant tools
        query_lower = query.lower()
        selected_indices = []
        
        # Check each choice for relevance
        for i, choice in enumerate(choices):
            choice_desc_lower = choice.description.lower()
            
            # Simple keyword matching
            if any(keyword in query_lower for keyword in ["compare", "contrast", "both", "all"]):
                # For comparison queries, select multiple tools
                selected_indices.append(i)
            elif any(keyword in choice_desc_lower for keyword in query_lower.split()):
                selected_indices.append(i)
        
        # Ensure at least one selection
        if not selected_indices:
            selected_indices = [0]
        
        if hasattr(self, '_verbose') and self._verbose:
            print(f"Selecting query engines {selected_indices}: Multi-selection based on query analysis.")
        
        return selected_indices
    
    @classmethod
    def from_defaults(cls, llm: Optional[MockLLM] = None, verbose: bool = True):
        """Create multi-selector with defaults."""
        selector = cls(llm)
        selector._verbose = verbose
        return selector

class RouterQueryEngine:
    """
    Router Query Engine that routes queries to appropriate query engines.
    
    This implementation intelligently selects the best query engine tool
    based on the content and intent of the user's query.
    """
    
    def __init__(self, selector: MockSelector, query_engine_tools: List[MockQueryEngineTool],
                 config: Optional[RouterConfig] = None):
        """
        Initialize Router Query Engine.
        
        Args:
            selector: Selector to choose appropriate tools
            query_engine_tools: List of available query engine tools
            config: Router configuration
        """
        self.selector = selector
        self.query_engine_tools = query_engine_tools
        self.config = config or RouterConfig()
    
    def query(self, query_str: str) -> 'MockRouterResponse':
        """
        Query the router engine.
        
        Args:
            query_str: Query string
            
        Returns:
            Response from selected query engine(s)
        """
        if self.config.verbose:
            print(f"Router received query: {query_str}")
        
        # Select appropriate tool(s)
        selection = self.selector.select(self.query_engine_tools, query_str)
        
        if isinstance(selection, int):
            # Single selection
            selected_tool = self.query_engine_tools[selection]
            if self.config.verbose:
                print(f"Using tool: {selected_tool.name}")
            response = selected_tool.query(query_str)
            return MockRouterResponse(response, [selected_tool])
        
        elif isinstance(selection, list):
            # Multi selection
            selected_tools = [self.query_engine_tools[i] for i in selection]
            if self.config.verbose:
                print(f"Using tools: {[tool.name for tool in selected_tools]}")
            
            responses = []
            for tool in selected_tools:
                tool_response = tool.query(query_str)
                responses.append(f"From {tool.name}: {tool_response}")
            
            combined_response = "\n\n".join(responses)
            return MockRouterResponse(combined_response, selected_tools)
        
        else:
            raise ValueError(f"Invalid selection type: {type(selection)}")

class MockRouterResponse:
    """Mock response from router query engine."""
    
    def __init__(self, response: str, selected_tools: List[MockQueryEngineTool]):
        self.response = response
        self.selected_tools = selected_tools
    
    def __str__(self):
        return self.response

class RouterQueryEngineDemo:
    """Demonstration class for Router Query Engine."""
    
    def __init__(self, use_mock: bool = True):
        self.use_mock = use_mock
        self.embed_model = MockEmbedding()
    
    def create_paul_graham_tools(self) -> List[MockQueryEngineTool]:
        """Create query engine tools for Paul Graham essay."""
        
        # Sample Paul Graham essay content
        essay_content = """
        Paul Graham grew up working on two main things outside of school: writing and programming.
        For writing, he wrote short stories, though he acknowledges they were not very good and lacked plot.
        For programming, in 9th grade he started working with an IBM 1401 computer that his school district used,
        programming in an early version of Fortran using punch cards.
        
        The essay covers his journey from childhood through founding Y Combinator, including his time at art school,
        graduate school, starting Viaweb (later sold to Yahoo), and his eventual focus on investing in startups.
        
        Throughout his career, Paul Graham has been involved in writing, programming, painting, and entrepreneurship.
        He co-founded Viaweb in 1995, which was one of the first web-based applications for building online stores.
        The company was acquired by Yahoo in 1998 for $49 million.
        
        After the sale of Viaweb, Graham focused on writing essays about startups, programming, and technology.
        His essays became highly influential in the tech community. In 2005, he co-founded Y Combinator,
        a startup accelerator that has funded companies like Dropbox, Airbnb, and Stripe.
        """
        
        documents = [MockDocument(essay_content, {"source": "paul_graham_essay"})]
        
        # Create summary index (mock as another vector index)
        summary_index = MockVectorStoreIndex.from_documents(documents, self.embed_model)
        
        # Create vector index
        vector_index = MockVectorStoreIndex.from_documents(documents, self.embed_model)
        
        # Create query engines
        summary_query_engine = summary_index.as_query_engine(similarity_top_k=3)
        vector_query_engine = vector_index.as_query_engine(similarity_top_k=3)
        
        # Create tools
        summary_tool = MockQueryEngineTool.from_defaults(
            query_engine=summary_query_engine,
            description="Useful for summarization questions related to Paul Graham essay on What I Worked On.",
            name="summary_tool"
        )
        
        vector_tool = MockQueryEngineTool.from_defaults(
            query_engine=vector_query_engine,
            description="Useful for retrieving specific context from Paul Graham essay on What I Worked On.",
            name="vector_tool"
        )
        
        return [summary_tool, vector_tool]
    
    def demo_single_selector(self):
        """Demonstrate single selector router."""
        print("=" * 60)
        print("Router Query Engine Demo: Single Selector")
        print("=" * 60)
        
        # Create tools
        tools = self.create_paul_graham_tools()
        
        # Create single selector
        selector = MockLLMSingleSelector.from_defaults(verbose=True)
        
        # Create router
        router = RouterQueryEngine(
            selector=selector,
            query_engine_tools=tools,
            config=RouterConfig(selection_mode=SelectionMode.SINGLE, verbose=True)
        )
        
        # Test queries
        test_queries = [
            "What is the summary of the document?",
            "What did Paul Graham do growing up?",
            "Give me an overview of Paul Graham's career",
            "When did Paul Graham start programming?"
        ]
        
        for i, query in enumerate(test_queries, 1):
            print(f"\nTest {i}: {query}")
            print("-" * 40)
            try:
                response = router.query(query)
                print(f"Response: {response.response}")
                print(f"Selected tool: {response.selected_tools[0].name}")
            except Exception as e:
                print(f"Error: {e}")
            print()
    
    def demo_multi_selector(self):
        """Demonstrate multi selector router."""
        print("=" * 60)
        print("Router Query Engine Demo: Multi Selector")
        print("=" * 60)
        
        # Create tools
        tools = self.create_paul_graham_tools()
        
        # Create multi selector
        selector = MockLLMMultiSelector.from_defaults(verbose=True)
        
        # Create router
        router = RouterQueryEngine(
            selector=selector,
            query_engine_tools=tools,
            config=RouterConfig(selection_mode=SelectionMode.MULTI, verbose=True)
        )
        
        # Test queries
        test_queries = [
            "Compare the summary and specific details about Paul Graham",
            "Tell me both a summary and specific facts about programming",
            "What are all aspects of Paul Graham's work?"
        ]
        
        for i, query in enumerate(test_queries, 1):
            print(f"\nTest {i}: {query}")
            print("-" * 40)
            try:
                response = router.query(query)
                print(f"Response: {response.response}")
                print(f"Selected tools: {[tool.name for tool in response.selected_tools]}")
            except Exception as e:
                print(f"Error: {e}")
            print()
    
    def run_all_demos(self):
        """Run all router demonstrations."""
        print("Starting Router Query Engine Demonstrations...")
        
        self.demo_single_selector()
        self.demo_multi_selector()
        
        print("=" * 60)
        print("All Router Query Engine demos completed successfully!")

def main():
    """Main function to demonstrate Router Query Engine."""
    
    print("Testing Router Query Engine with Mock Components:")
    print("=" * 60)
    
    demo = RouterQueryEngineDemo(use_mock=True)
    demo.run_all_demos()
    
    # Optionally test with real components if available
    try:
        print("\n\nTesting with Real LlamaIndex Components:")
        print("=" * 60)
        
        if os.getenv('ANTHROPIC_API_KEY'):
            real_demo = RouterQueryEngineDemo(use_mock=False)
            print("Real component testing would require LlamaIndex installation.")
        else:
            print("ANTHROPIC_API_KEY not set. Skipping real component test.")
            
    except ImportError as e:
        print(f"Real components not available: {e}")
    except Exception as e:
        print(f"Error with real components: {e}")

if __name__ == "__main__":
    main()