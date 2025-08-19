"""
Evaluation Framework for LlamaIndex Integrations.

This module provides a comprehensive evaluation framework for testing
the performance and quality of RAG systems, agents, and other LlamaIndex components.
"""

import json
import time
from typing import Any, Dict, List, Optional, Union, Callable
from dataclasses import dataclass, field
from pathlib import Path
import statistics

from .core.base_classes import BaseEvaluation, EvaluationResult
from .core.config import LlamaIndexConfig, EvaluationConfig
from .mock.mock_llm import MockAnthropicLLM


@dataclass
class TestCase:
    """Individual test case for evaluation."""
    
    query: str
    expected_response: Optional[str] = None
    context: Optional[List[str]] = None
    metadata: Dict[str, Any] = field(default_factory=dict)
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {
            'query': self.query,
            'expected_response': self.expected_response,
            'context': self.context,
            'metadata': self.metadata
        }
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'TestCase':
        """Create from dictionary."""
        return cls(**data)


@dataclass
class EvaluationSuite:
    """Collection of test cases for evaluation."""
    
    name: str
    description: str
    test_cases: List[TestCase] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)
    
    def add_test_case(self, test_case: TestCase):
        """Add a test case to the suite."""
        self.test_cases.append(test_case)
    
    def save(self, filepath: Union[str, Path]):
        """Save evaluation suite to file."""
        data = {
            'name': self.name,
            'description': self.description,
            'test_cases': [tc.to_dict() for tc in self.test_cases],
            'metadata': self.metadata
        }
        
        with open(filepath, 'w') as f:
            json.dump(data, f, indent=2)
    
    @classmethod
    def load(cls, filepath: Union[str, Path]) -> 'EvaluationSuite':
        """Load evaluation suite from file."""
        with open(filepath, 'r') as f:
            data = json.load(f)
        
        suite = cls(
            name=data['name'],
            description=data['description'],
            metadata=data.get('metadata', {})
        )
        
        for tc_data in data['test_cases']:
            suite.add_test_case(TestCase.from_dict(tc_data))
        
        return suite


class RelevanceEvaluator:
    """Evaluator for response relevance to the query."""
    
    def __init__(self, llm: Optional[Any] = None):
        """Initialize relevance evaluator."""
        self.llm = llm or MockAnthropicLLM()
    
    def evaluate(self, query: str, response: str, **kwargs) -> EvaluationResult:
        """
        Evaluate relevance of response to query.
        
        Args:
            query: Original query
            response: Generated response
            **kwargs: Additional arguments
            
        Returns:
            EvaluationResult with relevance score
        """
        prompt = f"""
        Evaluate the relevance of the response to the query on a scale of 1-5:
        1 = Not relevant at all
        2 = Slightly relevant
        3 = Moderately relevant
        4 = Highly relevant
        5 = Perfectly relevant
        
        Query: {query}
        Response: {response}
        
        Provide only a number from 1-5 as your evaluation.
        """
        
        if hasattr(self.llm, 'complete'):
            result = self.llm.complete(prompt)
            score_text = str(result).strip()
        else:
            score_text = self.llm.generate(prompt).strip()
        
        # Extract score (simple parsing)
        try:
            score = float(score_text.split()[0])
            score = max(1.0, min(5.0, score))  # Clamp to 1-5 range
        except (ValueError, IndexError):
            score = 3.0  # Default to moderate relevance
        
        return EvaluationResult(
            metric_name="relevance",
            score=score / 5.0,  # Normalize to 0-1
            details={
                'raw_score': score,
                'evaluation_text': score_text,
                'query': query,
                'response': response[:200] + "..." if len(response) > 200 else response
            }
        )


class FaithfulnessEvaluator:
    """Evaluator for response faithfulness to provided context."""
    
    def __init__(self, llm: Optional[Any] = None):
        """Initialize faithfulness evaluator."""
        self.llm = llm or MockAnthropicLLM()
    
    def evaluate(self, query: str, response: str, context: Optional[List[str]] = None, 
                **kwargs) -> EvaluationResult:
        """
        Evaluate faithfulness of response to context.
        
        Args:
            query: Original query
            response: Generated response
            context: Context documents used
            **kwargs: Additional arguments
            
        Returns:
            EvaluationResult with faithfulness score
        """
        if not context:
            return EvaluationResult(
                metric_name="faithfulness",
                score=0.5,  # Neutral score when no context available
                details={'message': 'No context provided for faithfulness evaluation'}
            )
        
        context_text = "\n\n".join(context)
        
        prompt = f"""
        Evaluate how faithful the response is to the provided context on a scale of 1-5:
        1 = Contradicts context or completely unsupported
        2 = Mostly unsupported by context
        3 = Partially supported by context
        4 = Well supported by context
        5 = Perfectly faithful to context
        
        Context: {context_text}
        Response: {response}
        
        Provide only a number from 1-5 as your evaluation.
        """
        
        if hasattr(self.llm, 'complete'):
            result = self.llm.complete(prompt)
            score_text = str(result).strip()
        else:
            score_text = self.llm.generate(prompt).strip()
        
        # Extract score
        try:
            score = float(score_text.split()[0])
            score = max(1.0, min(5.0, score))
        except (ValueError, IndexError):
            score = 3.0
        
        return EvaluationResult(
            metric_name="faithfulness",
            score=score / 5.0,
            details={
                'raw_score': score,
                'evaluation_text': score_text,
                'context_length': len(context),
                'response': response[:200] + "..." if len(response) > 200 else response
            }
        )


class ContextPrecisionEvaluator:
    """Evaluator for context precision (relevance of retrieved context)."""
    
    def __init__(self, llm: Optional[Any] = None):
        """Initialize context precision evaluator."""
        self.llm = llm or MockAnthropicLLM()
    
    def evaluate(self, query: str, response: str, context: Optional[List[str]] = None,
                **kwargs) -> EvaluationResult:
        """
        Evaluate precision of retrieved context.
        
        Args:
            query: Original query
            response: Generated response (not used for this metric)
            context: Retrieved context documents
            **kwargs: Additional arguments
            
        Returns:
            EvaluationResult with context precision score
        """
        if not context:
            return EvaluationResult(
                metric_name="context_precision",
                score=0.0,
                details={'message': 'No context provided for precision evaluation'}
            )
        
        relevant_contexts = 0
        total_contexts = len(context)
        
        for i, ctx in enumerate(context):
            prompt = f"""
            Evaluate if this context is relevant to the query on a scale of 1-5:
            1 = Not relevant
            2 = Slightly relevant
            3 = Moderately relevant
            4 = Highly relevant
            5 = Very relevant
            
            Query: {query}
            Context: {ctx}
            
            Provide only a number from 1-5.
            """
            
            if hasattr(self.llm, 'complete'):
                result = self.llm.complete(prompt)
                score_text = str(result).strip()
            else:
                score_text = self.llm.generate(prompt).strip()
            
            try:
                score = float(score_text.split()[0])
                if score >= 3.0:  # Consider 3+ as relevant
                    relevant_contexts += 1
            except (ValueError, IndexError):
                relevant_contexts += 0.5  # Partial credit for unclear evaluation
        
        precision = relevant_contexts / total_contexts
        
        return EvaluationResult(
            metric_name="context_precision",
            score=precision,
            details={
                'relevant_contexts': relevant_contexts,
                'total_contexts': total_contexts,
                'precision': precision
            }
        )


class ComprehensiveEvaluator(BaseEvaluation):
    """
    Comprehensive evaluation framework that combines multiple metrics.
    """
    
    def __init__(self, config: LlamaIndexConfig, eval_config: Optional[EvaluationConfig] = None):
        """
        Initialize comprehensive evaluator.
        
        Args:
            config: Main configuration
            eval_config: Evaluation-specific configuration
        """
        super().__init__(config)
        self.eval_config = eval_config or EvaluationConfig()
        
        # Initialize evaluators
        self.evaluators = {}
        self.setup_evaluators()
    
    def setup_evaluators(self):
        """Setup evaluation metrics and evaluators."""
        llm = MockAnthropicLLM(
            model=self.eval_config.eval_model.value,
            temperature=self.eval_config.eval_temperature
        )
        
        # Standard evaluators
        self.evaluators['relevance'] = RelevanceEvaluator(llm)
        self.evaluators['faithfulness'] = FaithfulnessEvaluator(llm)
        self.evaluators['context_precision'] = ContextPrecisionEvaluator(llm)
        
        # Add custom evaluators from metrics list
        for metric in self.eval_config.metrics:
            if metric not in self.evaluators:
                self.logger.warning(f"Evaluator for metric '{metric}' not implemented")
    
    def evaluate_single(self, query: str, response: str, 
                       expected_response: Optional[str] = None,
                       context: Optional[List[str]] = None) -> List[EvaluationResult]:
        """
        Evaluate a single query-response pair.
        
        Args:
            query: Query string
            response: Generated response
            expected_response: Expected/ground truth response
            context: Context documents used
            
        Returns:
            List of evaluation results for each metric
        """
        results = []
        
        for metric_name in self.eval_config.metrics:
            if metric_name in self.evaluators:
                try:
                    evaluator = self.evaluators[metric_name]
                    result = evaluator.evaluate(
                        query=query,
                        response=response,
                        context=context,
                        expected_response=expected_response
                    )
                    results.append(result)
                    
                except Exception as e:
                    self.logger.error(f"Error evaluating {metric_name}: {e}")
                    # Add error result
                    results.append(EvaluationResult(
                        metric_name=metric_name,
                        score=0.0,
                        details={'error': str(e)}
                    ))
            else:
                self.logger.warning(f"No evaluator found for metric: {metric_name}")
        
        return results
    
    def evaluate_batch(self, test_cases: List[TestCase], 
                      query_system: Callable[[str], str]) -> List[List[EvaluationResult]]:
        """
        Evaluate multiple test cases.
        
        Args:
            test_cases: List of test cases to evaluate
            query_system: Function that takes a query and returns a response
            
        Returns:
            List of evaluation results for each test case
        """
        all_results = []
        
        for i, test_case in enumerate(test_cases):
            self.logger.info(f"Evaluating test case {i+1}/{len(test_cases)}")
            
            try:
                # Generate response using the system
                response = query_system(test_case.query)
                
                # Evaluate the response
                results = self.evaluate_single(
                    query=test_case.query,
                    response=response,
                    expected_response=test_case.expected_response,
                    context=test_case.context
                )
                
                all_results.append(results)
                
            except Exception as e:
                self.logger.error(f"Error evaluating test case {i+1}: {e}")
                # Add error results for all metrics
                error_results = []
                for metric in self.eval_config.metrics:
                    error_results.append(EvaluationResult(
                        metric_name=metric,
                        score=0.0,
                        details={'error': str(e), 'test_case_index': i}
                    ))
                all_results.append(error_results)
        
        # Store results
        self.results.extend(all_results)
        
        return all_results
    
    def evaluate_suite(self, suite: EvaluationSuite, 
                      query_system: Callable[[str], str]) -> Dict[str, Any]:
        """
        Evaluate an entire test suite.
        
        Args:
            suite: Evaluation suite to run
            query_system: Function that takes a query and returns a response
            
        Returns:
            Comprehensive evaluation report
        """
        self.logger.info(f"Starting evaluation of suite: {suite.name}")
        start_time = time.time()
        
        # Run evaluation
        batch_results = self.evaluate_batch(suite.test_cases, query_system)
        
        # Calculate summary statistics
        summary = self.get_results_summary()
        
        # Create comprehensive report
        report = {
            'suite_name': suite.name,
            'suite_description': suite.description,
            'total_test_cases': len(suite.test_cases),
            'evaluation_time': time.time() - start_time,
            'summary_statistics': summary,
            'detailed_results': [
                {
                    'test_case': tc.to_dict(),
                    'results': [
                        {
                            'metric': r.metric_name,
                            'score': r.score,
                            'details': r.details
                        }
                        for r in results
                    ]
                }
                for tc, results in zip(suite.test_cases, batch_results)
            ],
            'config': self.config.to_dict(),
            'eval_config': {
                'metrics': self.eval_config.metrics,
                'eval_model': self.eval_config.eval_model.value
            }
        }
        
        return report
    
    def create_rag_test_suite(self) -> EvaluationSuite:
        """Create a standard test suite for RAG systems."""
        suite = EvaluationSuite(
            name="RAG System Evaluation",
            description="Standard test cases for evaluating RAG systems"
        )
        
        # Add test cases based on common scenarios
        test_cases = [
            TestCase(
                query="What did the author do growing up?",
                context=["Paul Graham grew up working on writing and programming outside of school."],
                metadata={'type': 'factual', 'difficulty': 'easy'}
            ),
            TestCase(
                query="What was the revenue growth for Lyft in 2021?",
                context=["Lyft's revenue increased by $843.6 million, or 36%, in 2021."],
                metadata={'type': 'numerical', 'difficulty': 'medium'}
            ),
            TestCase(
                query="Compare the performance of Uber and Lyft in 2021",
                context=[
                    "Uber's revenue grew by 57% to $22.6 billion in 2021.",
                    "Lyft's revenue grew by 36% to $3.2 billion in 2021."
                ],
                metadata={'type': 'comparison', 'difficulty': 'hard'}
            ),
            TestCase(
                query="What are the key factors for successful programming?",
                context=["Programming requires logical thinking, problem-solving skills, and practice."],
                metadata={'type': 'conceptual', 'difficulty': 'medium'}
            ),
            TestCase(
                query="Explain the business model of ridesharing companies",
                context=[
                    "Ridesharing companies connect riders with drivers through mobile apps.",
                    "They generate revenue through commissions on rides and surge pricing."
                ],
                metadata={'type': 'explanatory', 'difficulty': 'hard'}
            )
        ]
        
        for test_case in test_cases:
            suite.add_test_case(test_case)
        
        return suite
    
    def create_agent_test_suite(self) -> EvaluationSuite:
        """Create a test suite for agent systems."""
        suite = EvaluationSuite(
            name="Agent System Evaluation", 
            description="Test cases for evaluating agent reasoning and tool use"
        )
        
        test_cases = [
            TestCase(
                query="Calculate 20 + (2 * 4)",
                expected_response="28",
                metadata={'type': 'calculation', 'requires_tools': True}
            ),
            TestCase(
                query="What was Uber's revenue in 2021 and how does it compare to Lyft?",
                metadata={'type': 'multi_step', 'requires_tools': True}
            ),
            TestCase(
                query="Find the population of Toronto and explain why it's significant",
                metadata={'type': 'research', 'requires_tools': True}
            )
        ]
        
        for test_case in test_cases:
            suite.add_test_case(test_case)
        
        return suite


def create_default_evaluation_config() -> EvaluationConfig:
    """Create default evaluation configuration."""
    return EvaluationConfig(
        metrics=['relevance', 'faithfulness', 'context_precision'],
        batch_size=10,
        output_dir='./evaluation_results'
    )


def run_comprehensive_evaluation(system_under_test: Callable[[str], str],
                               test_suite: EvaluationSuite,
                               config: LlamaIndexConfig,
                               eval_config: Optional[EvaluationConfig] = None) -> Dict[str, Any]:
    """
    Run comprehensive evaluation on a system.
    
    Args:
        system_under_test: Function that takes query and returns response
        test_suite: Test suite to evaluate
        config: Main configuration
        eval_config: Evaluation configuration
        
    Returns:
        Evaluation report
    """
    evaluator = ComprehensiveEvaluator(config, eval_config)
    return evaluator.evaluate_suite(test_suite, system_under_test)