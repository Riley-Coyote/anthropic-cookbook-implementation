"""
LlamaIndex Integration with Anthropic Claude

This package provides production-ready implementations of LlamaIndex patterns
using Anthropic's Claude models. It includes:

- Basic RAG (Retrieval Augmented Generation) systems
- ReAct agents with tool calling
- Router and SubQuestion query engines
- Multi-document agents
- Multi-modal capabilities
- Evaluation frameworks

The implementations focus on:
- Production readiness with proper error handling
- Mock implementations for development/testing
- Comprehensive documentation and examples
- Type safety and validation

Examples:
    Basic RAG usage:
    >>> from llamaindex import BasicRAGWithLlamaIndex
    >>> rag = BasicRAGWithLlamaIndex(use_mock=True)
    >>> rag.setup_pipeline()
    >>> response = rag.query("What did the author do growing up?")
    
    ReAct Agent usage:
    >>> from llamaindex.react_agent import ReActAgentDemo
    >>> demo = ReActAgentDemo()
    >>> demo.run_all_demos()
"""

# Core components
from .core.anthropic_integration import AnthropicLLMIntegration
from .core.base_classes import BaseRAGSystem, BaseAgent, BaseQueryEngine
from .core.config import LlamaIndexConfig, get_default_config

# Main implementations
from .basic_rag import BasicRAGWithLlamaIndex
from .react_agent import ReActAgent, ReActAgentDemo
from .router_query_engine import RouterQueryEngine, RouterQueryEngineDemo
from .subquestion_query_engine import SubQuestionQueryEngine, SubQuestionQueryEngineDemo
from .multi_document_agents import MultiDocumentAgents, MultiDocumentAgentsDemo
from .multi_modal import AnthropicMultiModalSystem, MultiModalDemo

# Evaluation framework
from .evaluation import (
    ComprehensiveEvaluator, 
    EvaluationSuite, 
    TestCase,
    run_comprehensive_evaluation
)

# Mock implementations for testing
from .mock import (
    MockAnthropicLLM,
    MockEmbedding,
    MockAnthropicMultiModal,
    MockDocument,
    MockSimpleDirectoryReader
)

__version__ = "1.0.0"
__all__ = [
    # Core
    "AnthropicLLMIntegration",
    "BaseRAGSystem",
    "BaseAgent", 
    "BaseQueryEngine",
    "LlamaIndexConfig",
    "get_default_config",
    
    # Implementations
    "BasicRAGWithLlamaIndex",
    "ReActAgent",
    "ReActAgentDemo",
    "RouterQueryEngine",
    "RouterQueryEngineDemo", 
    "SubQuestionQueryEngine",
    "SubQuestionQueryEngineDemo",
    "MultiDocumentAgents",
    "MultiDocumentAgentsDemo",
    "AnthropicMultiModalSystem",
    "MultiModalDemo",
    
    # Evaluation
    "ComprehensiveEvaluator",
    "EvaluationSuite",
    "TestCase", 
    "run_comprehensive_evaluation",
    
    # Mock components
    "MockAnthropicLLM",
    "MockEmbedding",
    "MockAnthropicMultiModal", 
    "MockDocument",
    "MockSimpleDirectoryReader"
]