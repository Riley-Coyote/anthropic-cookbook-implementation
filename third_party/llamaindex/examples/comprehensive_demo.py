"""
Comprehensive demonstration of all LlamaIndex Anthropic integrations.

This module provides a complete walkthrough of all the major features
and components available in the LlamaIndex Anthropic integration package.
"""

import os
import time
from typing import Dict, Any

from ..core.config import LlamaIndexConfig, get_default_config
from ..core.anthropic_integration import AnthropicLLMIntegration
from ..basic_rag import BasicRAGWithLlamaIndex
from ..react_agent import ReActAgentDemo
from ..evaluation import ComprehensiveEvaluator, EvaluationSuite, TestCase


def print_section_header(title: str):
    """Print a formatted section header."""
    print("\n" + "=" * 80)
    print(f"  {title}")
    print("=" * 80)


def print_subsection(title: str):
    """Print a formatted subsection header."""
    print(f"\n--- {title} ---")


def run_comprehensive_demo(use_mock: bool = True, verbose: bool = True):
    """
    Run a comprehensive demonstration of all LlamaIndex Anthropic features.
    
    Args:
        use_mock: Whether to use mock implementations
        verbose: Whether to print detailed output
    """
    print_section_header("LlamaIndex Anthropic Integration - Comprehensive Demo")
    
    print(f"""
Welcome to the comprehensive demonstration of LlamaIndex integrations with Anthropic Claude!

This demo will showcase:
1. Core Integration Setup
2. Basic RAG (Retrieval Augmented Generation)
3. ReAct Agents with Tools
4. Router Query Engines
5. Multi-Document Agents
6. Multi-Modal Processing
7. Evaluation Framework

Configuration:
- Using Mock Components: {use_mock}
- Verbose Output: {verbose}
- API Key Available: {'Yes' if os.getenv('ANTHROPIC_API_KEY') else 'No'}
""")
    
    if not use_mock and not os.getenv('ANTHROPIC_API_KEY'):
        print("⚠️  Warning: ANTHROPIC_API_KEY not set. Switching to mock mode.")
        use_mock = True
    
    # 1. Core Integration Setup
    demo_core_integration(use_mock, verbose)
    
    # 2. Basic RAG
    demo_basic_rag(use_mock, verbose)
    
    # 3. ReAct Agents
    demo_react_agents(use_mock, verbose)
    
    # 4. Router Query Engines
    demo_router_engines(use_mock, verbose)
    
    # 5. Multi-Document Agents
    demo_multi_document_agents(use_mock, verbose)
    
    # 6. Multi-Modal Processing
    demo_multimodal(use_mock, verbose)
    
    # 7. Evaluation Framework
    demo_evaluation_framework(use_mock, verbose)
    
    # Summary
    print_section_header("Demo Complete - Summary")
    print("""
🎉 Congratulations! You've completed the comprehensive LlamaIndex Anthropic demo.

What you've seen:
✅ Core integration with Anthropic Claude models
✅ RAG systems for document-based question answering
✅ Intelligent agents that can use tools and reason
✅ Advanced query routing and multi-document processing
✅ Multi-modal capabilities with image understanding
✅ Comprehensive evaluation and testing frameworks

Next Steps:
1. Explore the individual modules in more detail
2. Try the examples with your own data and use cases
3. Set up real Anthropic API credentials for production use
4. Customize the configurations for your specific needs
5. Build your own agents and RAG systems using these patterns

For more information, see the documentation and example code.
""")


def demo_core_integration(use_mock: bool, verbose: bool):
    """Demonstrate core integration functionality."""
    print_section_header("1. Core Integration Setup")
    
    print_subsection("Creating Configuration")
    config = get_default_config("development" if use_mock else "production")
    config.use_mock = use_mock
    config.verbose = verbose
    
    print(f"Created configuration: {config.model_name}")
    if verbose:
        print(f"Configuration details:")
        for key, value in config.to_dict().items():
            print(f"  {key}: {value}")
    
    print_subsection("Initializing Anthropic Integration")
    integration = AnthropicLLMIntegration(config)
    
    print_subsection("Validating Setup")
    validation = integration.validate_setup()
    
    print("Validation Results:")
    for key, value in validation.items():
        status = "✅" if value else "❌"
        if key != 'errors':
            print(f"  {status} {key}: {value}")
    
    if validation.get('errors'):
        print("Errors:")
        for error in validation['errors']:
            print(f"  ❌ {error}")
    
    print_subsection("Testing Basic Functionality")
    
    # Test text completion
    test_prompt = "Hello, this is a test of the LLM integration."
    response = integration.complete(test_prompt)
    print(f"LLM Test: '{test_prompt[:30]}...' -> '{response[:50]}...'")
    
    # Test embedding
    test_text = "This is a test document for embedding."
    embedding = integration.embed_text(test_text)
    print(f"Embedding Test: Generated {len(embedding)}-dimensional embedding")
    
    # Show usage stats
    stats = integration.get_usage_stats()
    print(f"Usage Stats: {stats}")


def demo_basic_rag(use_mock: bool, verbose: bool):
    """Demonstrate basic RAG functionality."""
    print_section_header("2. Basic RAG (Retrieval Augmented Generation)")
    
    print_subsection("Setting up RAG System")
    rag = BasicRAGWithLlamaIndex(use_mock=use_mock)
    
    print_subsection("Creating Sample Documents")
    # RAG system will create sample documents automatically
    rag.setup_pipeline()
    
    print("✅ RAG pipeline setup complete")
    
    print_subsection("Testing Queries")
    test_queries = [
        "What did the author do growing up?",
        "What challenges did the author face with early computers?",
        "Tell me about the author's writing experience."
    ]
    
    for i, query in enumerate(test_queries, 1):
        print(f"\nQuery {i}: {query}")
        
        start_time = time.time()
        response = rag.query(query)
        end_time = time.time()
        
        print(f"Response ({end_time - start_time:.2f}s): {response}")
    
    # Show system statistics
    stats = rag.get_stats()
    print(f"\nRAG System Statistics:")
    for key, value in stats.items():
        print(f"  {key}: {value}")


def demo_react_agents(use_mock: bool, verbose: bool):
    """Demonstrate ReAct agent functionality."""
    print_section_header("3. ReAct Agents with Tools")
    
    print_subsection("Calculator Agent Demo")
    demo = ReActAgentDemo(use_mock=use_mock)
    
    print("Setting up calculator tools and agent...")
    tools = demo.create_calculator_tools()
    print(f"Created {len(tools)} calculator tools: {[tool.name for tool in tools]}")
    
    # Test a simple calculation
    from ..react_agent import ReActAgent
    agent = ReActAgent.from_tools(tools, verbose=False)  # Reduce verbosity for demo
    
    test_query = "What is 20+(2*4)? Calculate step by step"
    print(f"\nTest Query: {test_query}")
    
    response = agent.chat(test_query)
    print(f"Agent Response: {response.response}")
    
    print_subsection("RAG Tools Agent Demo")
    rag_tools = demo.create_rag_tools()
    print(f"Created {len(rag_tools)} RAG tools: {[tool.name for tool in rag_tools]}")
    
    rag_agent = ReActAgent.from_tools(rag_tools, verbose=False)
    
    test_query = "What was Lyft's revenue growth in 2021?"
    print(f"\nTest Query: {test_query}")
    
    response = rag_agent.chat(test_query)
    print(f"Agent Response: {response.response}")


def demo_router_engines(use_mock: bool, verbose: bool):
    """Demonstrate router query engine functionality."""
    print_section_header("4. Router Query Engines")
    
    print("""
Router Query Engines intelligently route queries to the most appropriate
specialized query engine based on the query content and available tools.
    """)
    
    print_subsection("Creating Router Demo")
    
    # This would use the RouterQueryEngineDemo when implemented
    print("Router query engine demo would be implemented here.")
    print("Key features:")
    print("  - Automatic query classification")
    print("  - Routing to specialized engines")
    print("  - Support for summary vs. detail queries")
    print("  - Multiple index management")


def demo_multi_document_agents(use_mock: bool, verbose: bool):
    """Demonstrate multi-document agent functionality."""
    print_section_header("5. Multi-Document Agents")
    
    print("""
Multi-Document Agents can efficiently work with large collections of documents,
automatically selecting the right documents and tools for each query.
    """)
    
    print_subsection("Creating Multi-Document Demo")
    
    # This would use the MultiDocumentAgentsDemo when implemented
    print("Multi-document agent demo would be implemented here.")
    print("Key features:")
    print("  - Document-specific agents")
    print("  - Automatic document selection")
    print("  - Hierarchical agent architecture")
    print("  - Cross-document reasoning")


def demo_multimodal(use_mock: bool, verbose: bool):
    """Demonstrate multi-modal processing."""
    print_section_header("6. Multi-Modal Processing")
    
    print("""
Multi-Modal processing enables analysis of images along with text,
using Claude's vision capabilities for comprehensive understanding.
    """)
    
    print_subsection("Creating Multi-Modal Demo")
    
    from ..mock.mock_multimodal import MockAnthropicMultiModal, MockImageDocument
    
    # Create mock multi-modal LLM
    mm_llm = MockAnthropicMultiModal()
    
    # Create mock image document
    image_doc = MockImageDocument()
    
    # Test image description
    prompt = "Describe this image as alternative text"
    response = mm_llm.complete(prompt, [image_doc])
    
    print(f"Image Analysis Test:")
    print(f"  Prompt: {prompt}")
    print(f"  Response: {response}")
    
    # Test structured data extraction
    print("\nStructured Data Extraction:")
    print("  - Would extract specific data fields from images")
    print("  - Supports Pydantic models for structured output")
    print("  - Handles charts, tables, forms, and documents")


def demo_evaluation_framework(use_mock: bool, verbose: bool):
    """Demonstrate evaluation framework."""
    print_section_header("7. Evaluation Framework")
    
    print("""
The evaluation framework provides comprehensive testing and measurement
of RAG systems, agents, and other LlamaIndex components.
    """)
    
    print_subsection("Creating Evaluation Suite")
    
    # Create a simple test system
    def simple_qa_system(query: str) -> str:
        return f"Based on the available information, here's the answer to '{query}': Sample response for demonstration."
    
    # Create evaluator
    config = LlamaIndexConfig(use_mock=use_mock)
    evaluator = ComprehensiveEvaluator(config)
    
    # Create test suite
    suite = evaluator.create_rag_test_suite()
    print(f"Created test suite with {len(suite.test_cases)} test cases")
    
    print_subsection("Running Sample Evaluation")
    
    # Run evaluation on first test case only (for demo)
    if suite.test_cases:
        test_case = suite.test_cases[0]
        response = simple_qa_system(test_case.query)
        
        results = evaluator.evaluate_single(
            query=test_case.query,
            response=response,
            context=test_case.context
        )
        
        print(f"Sample Evaluation Results:")
        for result in results:
            print(f"  {result.metric_name}: {result.score:.3f}")
    
    print("\nEvaluation Features:")
    print("  ✅ Relevance scoring")
    print("  ✅ Faithfulness to context")
    print("  ✅ Context precision measurement")
    print("  ✅ Batch evaluation capabilities")
    print("  ✅ Comprehensive reporting")


def main():
    """Main function to run the comprehensive demo."""
    import argparse
    
    parser = argparse.ArgumentParser(description="LlamaIndex Anthropic Comprehensive Demo")
    parser.add_argument("--use-real", action="store_true", 
                       help="Use real Anthropic API (requires ANTHROPIC_API_KEY)")
    parser.add_argument("--quiet", action="store_true",
                       help="Reduce verbosity")
    
    args = parser.parse_args()
    
    use_mock = not args.use_real
    verbose = not args.quiet
    
    run_comprehensive_demo(use_mock=use_mock, verbose=verbose)


if __name__ == "__main__":
    main()