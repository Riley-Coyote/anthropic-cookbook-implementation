"""
Base classes for LlamaIndex integrations.

This module defines abstract base classes that provide a consistent interface
for different LlamaIndex components and patterns.
"""

from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional, Union, Callable
from dataclasses import dataclass
import logging
import time

from .config import LlamaIndexConfig


@dataclass
class QueryResult:
    """Standard result object for queries."""
    
    response: str
    source_documents: List[Any] = None
    metadata: Dict[str, Any] = None
    execution_time: float = 0.0
    confidence_score: Optional[float] = None
    
    def __post_init__(self):
        if self.source_documents is None:
            self.source_documents = []
        if self.metadata is None:
            self.metadata = {}


@dataclass
class EvaluationResult:
    """Standard result object for evaluations."""
    
    metric_name: str
    score: float
    details: Dict[str, Any] = None
    timestamp: float = None
    
    def __post_init__(self):
        if self.details is None:
            self.details = {}
        if self.timestamp is None:
            self.timestamp = time.time()


class BaseRAGSystem(ABC):
    """
    Abstract base class for RAG (Retrieval Augmented Generation) systems.
    
    This class defines the core interface that all RAG implementations should follow,
    whether using mock components for testing or real LlamaIndex components for production.
    """
    
    def __init__(self, config: LlamaIndexConfig):
        self.config = config
        self.logger = logging.getLogger(self.__class__.__name__)
        self._setup_logging()
        
        # Core components
        self.llm = None
        self.embed_model = None
        self.index = None
        self.query_engine = None
        
        # Performance tracking
        self.query_count = 0
        self.total_execution_time = 0.0
    
    def _setup_logging(self):
        """Setup logging configuration."""
        if self.config.verbose:
            self.logger.setLevel(logging.INFO)
        else:
            self.logger.setLevel(logging.WARNING)
    
    @abstractmethod
    def setup_components(self):
        """Setup LLM and embedding components."""
        pass
    
    @abstractmethod
    def load_documents(self, source: Union[str, List[str]]) -> List[Any]:
        """Load documents from various sources."""
        pass
    
    @abstractmethod
    def build_index(self, documents: List[Any]) -> Any:
        """Build vector store index from documents."""
        pass
    
    @abstractmethod
    def create_query_engine(self, **kwargs) -> Any:
        """Create query engine from the index."""
        pass
    
    @abstractmethod
    def query(self, query_str: str, **kwargs) -> QueryResult:
        """Execute a query and return results."""
        pass
    
    def get_stats(self) -> Dict[str, Any]:
        """Get system performance statistics."""
        avg_time = (self.total_execution_time / self.query_count 
                   if self.query_count > 0 else 0.0)
        
        return {
            'total_queries': self.query_count,
            'total_execution_time': self.total_execution_time,
            'average_execution_time': avg_time,
            'config': self.config.to_dict()
        }
    
    def reset_stats(self):
        """Reset performance statistics."""
        self.query_count = 0
        self.total_execution_time = 0.0


class BaseAgent(ABC):
    """
    Abstract base class for agent systems.
    
    This class defines the interface for ReAct agents and other autonomous
    agent implementations that can use tools to solve complex problems.
    """
    
    def __init__(self, config: LlamaIndexConfig):
        self.config = config
        self.logger = logging.getLogger(self.__class__.__name__)
        self._setup_logging()
        
        # Core components
        self.llm = None
        self.tools = []
        self.tool_map = {}
        
        # Conversation tracking
        self.conversation_history = []
        self.iteration_count = 0
    
    def _setup_logging(self):
        """Setup logging configuration."""
        if self.config.verbose:
            self.logger.setLevel(logging.INFO)
        else:
            self.logger.setLevel(logging.WARNING)
    
    @abstractmethod
    def setup_components(self):
        """Setup LLM and tool components."""
        pass
    
    @abstractmethod
    def add_tool(self, tool: Any):
        """Add a tool to the agent's toolkit."""
        pass
    
    @abstractmethod
    def chat(self, message: str, **kwargs) -> Any:
        """Have a conversation with the agent."""
        pass
    
    @abstractmethod
    def execute_tool(self, tool_name: str, tool_input: Dict[str, Any]) -> Any:
        """Execute a specific tool with given input."""
        pass
    
    def get_conversation_history(self) -> List[Dict[str, Any]]:
        """Get the conversation history."""
        return self.conversation_history.copy()
    
    def clear_conversation_history(self):
        """Clear the conversation history."""
        self.conversation_history.clear()
        self.iteration_count = 0
    
    def get_available_tools(self) -> List[str]:
        """Get list of available tool names."""
        return list(self.tool_map.keys())


class BaseQueryEngine(ABC):
    """
    Abstract base class for query engines.
    
    This class defines the interface for different types of query engines
    including router engines, sub-question engines, and basic query engines.
    """
    
    def __init__(self, config: LlamaIndexConfig):
        self.config = config
        self.logger = logging.getLogger(self.__class__.__name__)
        self._setup_logging()
        
        # Core components
        self.llm = None
        self.query_engines = []
        
        # Performance tracking
        self.query_count = 0
        self.total_execution_time = 0.0
    
    def _setup_logging(self):
        """Setup logging configuration."""
        if self.config.verbose:
            self.logger.setLevel(logging.INFO)
        else:
            self.logger.setLevel(logging.WARNING)
    
    @abstractmethod
    def setup_components(self):
        """Setup LLM and query engine components."""
        pass
    
    @abstractmethod
    def query(self, query_str: str, **kwargs) -> QueryResult:
        """Execute a query and return results."""
        pass
    
    def add_query_engine(self, engine: Any, metadata: Optional[Dict[str, Any]] = None):
        """Add a query engine to the collection."""
        self.query_engines.append({
            'engine': engine,
            'metadata': metadata or {}
        })
    
    def get_stats(self) -> Dict[str, Any]:
        """Get query engine statistics."""
        avg_time = (self.total_execution_time / self.query_count 
                   if self.query_count > 0 else 0.0)
        
        return {
            'total_queries': self.query_count,
            'total_execution_time': self.total_execution_time,
            'average_execution_time': avg_time,
            'num_engines': len(self.query_engines),
            'config': self.config.to_dict()
        }


class BaseEvaluation(ABC):
    """
    Abstract base class for evaluation frameworks.
    
    This class defines the interface for evaluating the performance
    of RAG systems, agents, and other LlamaIndex components.
    """
    
    def __init__(self, config: LlamaIndexConfig):
        self.config = config
        self.logger = logging.getLogger(self.__class__.__name__)
        self._setup_logging()
        
        # Evaluation components
        self.metrics = []
        self.results = []
    
    def _setup_logging(self):
        """Setup logging configuration."""
        if self.config.verbose:
            self.logger.setLevel(logging.INFO)
        else:
            self.logger.setLevel(logging.WARNING)
    
    @abstractmethod
    def setup_evaluators(self):
        """Setup evaluation metrics and evaluators."""
        pass
    
    @abstractmethod
    def evaluate_single(self, query: str, response: str, 
                       expected_response: Optional[str] = None,
                       context: Optional[List[str]] = None) -> List[EvaluationResult]:
        """Evaluate a single query-response pair."""
        pass
    
    @abstractmethod
    def evaluate_batch(self, test_cases: List[Dict[str, Any]]) -> List[List[EvaluationResult]]:
        """Evaluate multiple test cases."""
        pass
    
    def add_metric(self, metric_name: str, evaluator_fn: Callable):
        """Add a custom evaluation metric."""
        self.metrics.append({
            'name': metric_name,
            'evaluator': evaluator_fn
        })
    
    def get_results_summary(self) -> Dict[str, Any]:
        """Get summary of evaluation results."""
        if not self.results:
            return {'message': 'No evaluation results available'}
        
        # Flatten all results
        all_results = []
        for result_set in self.results:
            if isinstance(result_set, list):
                all_results.extend(result_set)
            else:
                all_results.append(result_set)
        
        # Group by metric
        metric_scores = {}
        for result in all_results:
            if result.metric_name not in metric_scores:
                metric_scores[result.metric_name] = []
            metric_scores[result.metric_name].append(result.score)
        
        # Calculate summary statistics
        summary = {}
        for metric, scores in metric_scores.items():
            summary[metric] = {
                'mean': sum(scores) / len(scores),
                'min': min(scores),
                'max': max(scores),
                'count': len(scores)
            }
        
        return summary
    
    def save_results(self, filepath: str):
        """Save evaluation results to file."""
        import json
        
        results_data = {
            'config': self.config.to_dict(),
            'metrics': [m['name'] for m in self.metrics],
            'results': [
                {
                    'metric_name': r.metric_name,
                    'score': r.score,
                    'details': r.details,
                    'timestamp': r.timestamp
                }
                for result_set in self.results
                for r in (result_set if isinstance(result_set, list) else [result_set])
            ],
            'summary': self.get_results_summary()
        }
        
        with open(filepath, 'w') as f:
            json.dump(results_data, f, indent=2)
        
        self.logger.info(f"Evaluation results saved to {filepath}")


class BaseMultiModal(ABC):
    """
    Abstract base class for multi-modal systems.
    
    This class defines the interface for systems that can process
    both text and images using Anthropic's vision capabilities.
    """
    
    def __init__(self, config: LlamaIndexConfig):
        self.config = config
        self.logger = logging.getLogger(self.__class__.__name__)
        self._setup_logging()
        
        # Multi-modal components
        self.multimodal_llm = None
    
    def _setup_logging(self):
        """Setup logging configuration."""
        if self.config.verbose:
            self.logger.setLevel(logging.INFO)
        else:
            self.logger.setLevel(logging.WARNING)
    
    @abstractmethod
    def setup_components(self):
        """Setup multi-modal LLM components."""
        pass
    
    @abstractmethod
    def process_image(self, image_source: Union[str, bytes], 
                     prompt: str, **kwargs) -> QueryResult:
        """Process an image with a text prompt."""
        pass
    
    @abstractmethod
    def process_images(self, image_sources: List[Union[str, bytes]], 
                      prompt: str, **kwargs) -> QueryResult:
        """Process multiple images with a text prompt."""
        pass
    
    @abstractmethod
    def extract_structured_data(self, image_source: Union[str, bytes],
                               schema_class: type, prompt: str, **kwargs) -> Any:
        """Extract structured data from an image using a Pydantic schema."""
        pass