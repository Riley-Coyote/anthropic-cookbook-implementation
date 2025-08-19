"""Building Automated Evaluation Systems.

This module provides a comprehensive framework for building, running, and
analyzing evaluations for LLM applications with multiple grading methods
and extensive metrics collection.
"""

import re
import json
import csv
import time
import logging
from typing import List, Dict, Optional, Any, Callable, Union, Tuple
from dataclasses import dataclass, asdict
from enum import Enum
from abc import ABC, abstractmethod
import anthropic


class GradingMethod(Enum):
    """Evaluation grading method enumeration."""
    CODE_BASED = "code_based"
    HUMAN = "human"
    MODEL_BASED = "model_based"


class EvalStatus(Enum):
    """Evaluation status enumeration."""
    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"


@dataclass
class EvalQuestion:
    """Represents a single evaluation question."""
    question_id: str
    input_prompt: str
    golden_answer: str
    metadata: Optional[Dict[str, Any]] = None
    category: Optional[str] = None
    difficulty: Optional[str] = None
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return asdict(self)


@dataclass
class EvalResult:
    """Represents the result of evaluating a single question."""
    question_id: str
    input_prompt: str
    model_output: str
    golden_answer: str
    score: Union[bool, float, str]
    grading_method: GradingMethod
    execution_time: float
    metadata: Optional[Dict[str, Any]] = None
    grader_reasoning: Optional[str] = None
    error: Optional[str] = None
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        result = asdict(self)
        result['grading_method'] = self.grading_method.value
        return result


@dataclass
class EvalSummary:
    """Summary of evaluation run results."""
    eval_id: str
    total_questions: int
    completed_questions: int
    failed_questions: int
    overall_score: float
    grading_method: GradingMethod
    execution_time: float
    metadata: Optional[Dict[str, Any]] = None


class BaseGrader(ABC):
    """Abstract base class for evaluation graders."""
    
    @abstractmethod
    def grade(self, output: str, golden_answer: str, question: EvalQuestion) -> Tuple[Union[bool, float, str], Optional[str]]:
        """Grade a model output.
        
        Args:
            output: Model output to grade.
            golden_answer: Expected/golden answer.
            question: Original question context.
            
        Returns:
            Tuple of (score, reasoning).
        """
        pass
    
    @property
    @abstractmethod
    def grading_method(self) -> GradingMethod:
        """Return the grading method type."""
        pass


class CodeBasedGrader(BaseGrader):
    """Code-based grader using exact matching and regex patterns."""
    
    def __init__(self, case_sensitive: bool = True, strip_whitespace: bool = True):
        """Initialize code-based grader.
        
        Args:
            case_sensitive: Whether comparisons are case sensitive.
            strip_whitespace: Whether to strip whitespace before comparison.
        """
        self.case_sensitive = case_sensitive
        self.strip_whitespace = strip_whitespace
        self.logger = logging.getLogger(__name__)
    
    def grade(self, output: str, golden_answer: str, question: EvalQuestion) -> Tuple[bool, Optional[str]]:
        """Grade using exact string matching.
        
        Args:
            output: Model output.
            golden_answer: Expected answer.
            question: Question context.
            
        Returns:
            Tuple of (is_correct, reasoning).
        """
        # Preprocess strings
        processed_output = output
        processed_answer = golden_answer
        
        if self.strip_whitespace:
            processed_output = processed_output.strip()
            processed_answer = processed_answer.strip()
        
        if not self.case_sensitive:
            processed_output = processed_output.lower()
            processed_answer = processed_answer.lower()
        
        is_correct = processed_output == processed_answer
        reasoning = f"Exact match: {'✓' if is_correct else '✗'}"
        
        return is_correct, reasoning
    
    def grade_regex(self, output: str, pattern: str, question: EvalQuestion) -> Tuple[bool, Optional[str]]:
        """Grade using regex pattern matching.
        
        Args:
            output: Model output.
            pattern: Regex pattern to match.
            question: Question context.
            
        Returns:
            Tuple of (matches, reasoning).
        """
        try:
            matches = bool(re.search(pattern, output, re.IGNORECASE if not self.case_sensitive else 0))
            reasoning = f"Regex pattern '{pattern}': {'✓' if matches else '✗'}"
            return matches, reasoning
        except re.error as e:
            self.logger.error(f"Invalid regex pattern '{pattern}': {e}")
            return False, f"Invalid regex pattern: {e}"
    
    def grade_contains(self, output: str, required_phrases: List[str], question: EvalQuestion) -> Tuple[bool, Optional[str]]:
        """Grade by checking if output contains required phrases.
        
        Args:
            output: Model output.
            required_phrases: List of phrases that must be present.
            question: Question context.
            
        Returns:
            Tuple of (contains_all, reasoning).
        """
        processed_output = output.lower() if not self.case_sensitive else output
        missing_phrases = []
        
        for phrase in required_phrases:
            processed_phrase = phrase.lower() if not self.case_sensitive else phrase
            if processed_phrase not in processed_output:
                missing_phrases.append(phrase)
        
        contains_all = len(missing_phrases) == 0
        reasoning = f"Required phrases: {len(required_phrases) - len(missing_phrases)}/{len(required_phrases)} found"
        
        if missing_phrases:
            reasoning += f" (missing: {missing_phrases})"
        
        return contains_all, reasoning
    
    @property
    def grading_method(self) -> GradingMethod:
        return GradingMethod.CODE_BASED


class ModelBasedGrader(BaseGrader):
    """Model-based grader using LLM to evaluate responses."""
    
    def __init__(
        self,
        client: Optional[anthropic.Anthropic] = None,
        model: str = "claude-3-5-sonnet-20241022",
        grader_prompt: Optional[str] = None
    ):
        """Initialize model-based grader.
        
        Args:
            client: Anthropic client instance.
            model: Model to use for grading.
            grader_prompt: Custom grader prompt template.
        """
        self.client = client or anthropic.Anthropic()
        self.model = model
        self.grader_prompt = grader_prompt or self._default_grader_prompt()
        self.logger = logging.getLogger(__name__)
    
    def _default_grader_prompt(self) -> str:
        """Default grader prompt template."""
        return """You will evaluate an assistant's answer against the expected answer and rubric.

Answer to evaluate: {answer}

Expected answer/rubric: {rubric}

Original question: {question}

Evaluate if the assistant's answer is correct according to the rubric. Consider:
1. Accuracy of information
2. Completeness of response  
3. Following any specific formatting requirements
4. Meeting the intent of the question

First, think through your evaluation step by step inside <thinking></thinking> tags.
Then, provide your verdict inside <correctness></correctness> tags using ONLY these values:
- "correct" if the answer fully meets the rubric requirements
- "incorrect" if the answer does not meet the requirements
- "partial" if the answer partially meets requirements (if applicable)

Example:
<thinking>
The answer provides accurate information but misses a key requirement...
</thinking>

<correctness>incorrect</correctness>"""
    
    def grade(self, output: str, golden_answer: str, question: EvalQuestion) -> Tuple[str, Optional[str]]:
        """Grade using model evaluation.
        
        Args:
            output: Model output to grade.
            golden_answer: Expected answer or rubric.
            question: Original question.
            
        Returns:
            Tuple of (correctness, reasoning).
        """
        try:
            # Build grader prompt
            prompt = self.grader_prompt.format(
                answer=output,
                rubric=golden_answer,
                question=question.input_prompt
            )
            
            # Make grading call
            response = self.client.messages.create(
                model=self.model,
                max_tokens=1024,
                messages=[{"role": "user", "content": prompt}],
                temperature=0.1
            )
            
            grader_response = response.content[0].text
            
            # Extract reasoning and verdict
            reasoning = self._extract_xml(grader_response, "thinking")
            correctness = self._extract_xml(grader_response, "correctness").lower()
            
            # Normalize correctness values
            if correctness not in ["correct", "incorrect", "partial"]:
                self.logger.warning(f"Unexpected correctness value: {correctness}")
                correctness = "incorrect"  # Default to incorrect for safety
            
            return correctness, reasoning
            
        except Exception as e:
            self.logger.error(f"Model grading failed: {str(e)}")
            return "error", f"Grading failed: {str(e)}"
    
    def _extract_xml(self, text: str, tag: str) -> str:
        """Extract content from XML tags."""
        pattern = f'<{tag}>(.*?)</{tag}>'
        match = re.search(pattern, text, re.DOTALL)
        return match.group(1).strip() if match else ""
    
    @property
    def grading_method(self) -> GradingMethod:
        return GradingMethod.MODEL_BASED


class HumanGrader(BaseGrader):
    """Human grader for manual evaluation."""
    
    def __init__(self, interface_callback: Optional[Callable] = None):
        """Initialize human grader.
        
        Args:
            interface_callback: Optional callback for custom grading interface.
        """
        self.interface_callback = interface_callback
        self.logger = logging.getLogger(__name__)
    
    def grade(self, output: str, golden_answer: str, question: EvalQuestion) -> Tuple[str, Optional[str]]:
        """Grade using human evaluation.
        
        Args:
            output: Model output.
            golden_answer: Expected answer or criteria.
            question: Original question.
            
        Returns:
            Tuple of (score, reasoning).
        """
        if self.interface_callback:
            return self.interface_callback(output, golden_answer, question)
        else:
            return self._console_grading(output, golden_answer, question)
    
    def _console_grading(self, output: str, golden_answer: str, question: EvalQuestion) -> Tuple[str, Optional[str]]:
        """Simple console-based grading interface."""
        print("\n" + "="*80)
        print("HUMAN GRADING INTERFACE")
        print("="*80)
        print(f"Question: {question.input_prompt}")
        print(f"\nModel Output:\n{output}")
        print(f"\nExpected Answer/Criteria:\n{golden_answer}")
        print("\nPlease evaluate this response:")
        print("1. correct")
        print("2. incorrect") 
        print("3. partial")
        
        while True:
            try:
                choice = input("\nEnter your evaluation (1-3): ").strip()
                if choice == "1":
                    score = "correct"
                    break
                elif choice == "2":
                    score = "incorrect"
                    break
                elif choice == "3":
                    score = "partial"
                    break
                else:
                    print("Invalid choice. Please enter 1, 2, or 3.")
            except KeyboardInterrupt:
                return "skipped", "Human grading interrupted"
        
        reasoning = input("Optional reasoning (press Enter to skip): ").strip()
        return score, reasoning if reasoning else None
    
    @property
    def grading_method(self) -> GradingMethod:
        return GradingMethod.HUMAN


class EvaluationSystem:
    """Comprehensive evaluation system for LLM applications."""
    
    def __init__(
        self,
        client: Optional[anthropic.Anthropic] = None,
        model: str = "claude-3-5-sonnet-20241022",
        logger: Optional[logging.Logger] = None
    ):
        """Initialize evaluation system.
        
        Args:
            client: Anthropic client for model calls.
            model: Model to evaluate.
            logger: Optional logger instance.
        """
        self.client = client or anthropic.Anthropic()
        self.model = model
        self.logger = logger or logging.getLogger(__name__)
        
        # Initialize graders
        self.code_grader = CodeBasedGrader()
        self.model_grader = ModelBasedGrader(self.client, model)
        self.human_grader = HumanGrader()
    
    def create_question(
        self,
        question_id: str,
        input_prompt: str,
        golden_answer: str,
        category: Optional[str] = None,
        difficulty: Optional[str] = None,
        **metadata
    ) -> EvalQuestion:
        """Create an evaluation question.
        
        Args:
            question_id: Unique identifier.
            input_prompt: The prompt/question.
            golden_answer: Expected answer or criteria.
            category: Optional category classification.
            difficulty: Optional difficulty level.
            **metadata: Additional metadata.
            
        Returns:
            EvalQuestion object.
        """
        return EvalQuestion(
            question_id=question_id,
            input_prompt=input_prompt,
            golden_answer=golden_answer,
            category=category,
            difficulty=difficulty,
            metadata=metadata
        )
    
    def get_model_response(self, prompt: str, **kwargs) -> str:
        """Get response from the model being evaluated.
        
        Args:
            prompt: Input prompt.
            **kwargs: Additional parameters.
            
        Returns:
            Model response text.
        """
        try:
            response = self.client.messages.create(
                model=self.model,
                max_tokens=kwargs.get('max_tokens', 1024),
                messages=[{"role": "user", "content": prompt}],
                temperature=kwargs.get('temperature', 0.1)
            )
            return response.content[0].text
        except Exception as e:
            self.logger.error(f"Model response failed: {str(e)}")
            raise
    
    def run_single_eval(
        self,
        question: EvalQuestion,
        grader: BaseGrader,
        get_response_func: Optional[Callable[[str], str]] = None
    ) -> EvalResult:
        """Run evaluation on a single question.
        
        Args:
            question: Question to evaluate.
            grader: Grader to use.
            get_response_func: Optional custom function to get model response.
            
        Returns:
            EvalResult object.
        """
        start_time = time.time()
        
        try:
            # Get model response
            if get_response_func:
                model_output = get_response_func(question.input_prompt)
            else:
                model_output = self.get_model_response(question.input_prompt)
            
            # Grade the response
            score, reasoning = grader.grade(model_output, question.golden_answer, question)
            
            execution_time = time.time() - start_time
            
            return EvalResult(
                question_id=question.question_id,
                input_prompt=question.input_prompt,
                model_output=model_output,
                golden_answer=question.golden_answer,
                score=score,
                grading_method=grader.grading_method,
                execution_time=execution_time,
                grader_reasoning=reasoning,
                metadata=question.metadata
            )
            
        except Exception as e:
            execution_time = time.time() - start_time
            self.logger.error(f"Evaluation failed for question {question.question_id}: {str(e)}")
            
            return EvalResult(
                question_id=question.question_id,
                input_prompt=question.input_prompt,
                model_output="",
                golden_answer=question.golden_answer,
                score=False,
                grading_method=grader.grading_method,
                execution_time=execution_time,
                error=str(e),
                metadata=question.metadata
            )
    
    def run_evaluation(
        self,
        questions: List[EvalQuestion],
        grading_method: GradingMethod = GradingMethod.CODE_BASED,
        custom_grader: Optional[BaseGrader] = None,
        get_response_func: Optional[Callable[[str], str]] = None,
        eval_id: Optional[str] = None
    ) -> Tuple[EvalSummary, List[EvalResult]]:
        """Run complete evaluation on a set of questions.
        
        Args:
            questions: List of questions to evaluate.
            grading_method: Grading method to use.
            custom_grader: Optional custom grader.
            get_response_func: Optional custom response function.
            eval_id: Optional evaluation identifier.
            
        Returns:
            Tuple of (summary, detailed_results).
        """
        start_time = time.time()
        eval_id = eval_id or f"eval_{int(time.time())}"
        
        # Select grader
        if custom_grader:
            grader = custom_grader
        elif grading_method == GradingMethod.CODE_BASED:
            grader = self.code_grader
        elif grading_method == GradingMethod.MODEL_BASED:
            grader = self.model_grader
        elif grading_method == GradingMethod.HUMAN:
            grader = self.human_grader
        else:
            raise ValueError(f"Unsupported grading method: {grading_method}")
        
        self.logger.info(f"Starting evaluation {eval_id} with {len(questions)} questions")
        
        # Run evaluations
        results = []
        for i, question in enumerate(questions, 1):
            self.logger.debug(f"Evaluating question {i}/{len(questions)}: {question.question_id}")
            result = self.run_single_eval(question, grader, get_response_func)
            results.append(result)
        
        # Calculate summary statistics
        completed_results = [r for r in results if r.error is None]
        failed_results = [r for r in results if r.error is not None]
        
        # Calculate overall score based on grading method
        if grading_method == GradingMethod.CODE_BASED:
            correct_results = [r for r in completed_results if r.score is True]
            overall_score = len(correct_results) / len(completed_results) * 100 if completed_results else 0
        elif grading_method == GradingMethod.MODEL_BASED:
            correct_results = [r for r in completed_results if r.score == "correct"]
            overall_score = len(correct_results) / len(completed_results) * 100 if completed_results else 0
        else:
            overall_score = 0  # Human grading requires manual calculation
        
        execution_time = time.time() - start_time
        
        summary = EvalSummary(
            eval_id=eval_id,
            total_questions=len(questions),
            completed_questions=len(completed_results),
            failed_questions=len(failed_results),
            overall_score=overall_score,
            grading_method=grader.grading_method,
            execution_time=execution_time
        )
        
        self.logger.info(f"Evaluation {eval_id} completed: {overall_score:.1f}% score")
        
        return summary, results
    
    def export_results(
        self,
        results: List[EvalResult],
        filepath: str,
        format: str = "json",
        include_metadata: bool = True
    ) -> None:
        """Export evaluation results to file.
        
        Args:
            results: List of evaluation results.
            filepath: Output file path.
            format: Export format ("json" or "csv").
            include_metadata: Whether to include metadata fields.
        """
        try:
            if format.lower() == "json":
                data = [r.to_dict() for r in results]
                with open(filepath, 'w') as f:
                    json.dump(data, f, indent=2, default=str)
            
            elif format.lower() == "csv":
                if not results:
                    return
                
                # Get fieldnames
                fieldnames = list(results[0].to_dict().keys())
                if not include_metadata:
                    fieldnames = [f for f in fieldnames if f != 'metadata']
                
                with open(filepath, 'w', newline='') as f:
                    writer = csv.DictWriter(f, fieldnames=fieldnames)
                    writer.writeheader()
                    
                    for result in results:
                        row = result.to_dict()
                        if not include_metadata:
                            row.pop('metadata', None)
                        writer.writerow(row)
            
            else:
                raise ValueError(f"Unsupported format: {format}")
            
            self.logger.info(f"Results exported to {filepath}")
            
        except Exception as e:
            self.logger.error(f"Failed to export results: {str(e)}")
            raise
    
    def analyze_results(self, results: List[EvalResult]) -> Dict[str, Any]:
        """Analyze evaluation results and provide insights.
        
        Args:
            results: List of evaluation results.
            
        Returns:
            Dictionary containing analysis insights.
        """
        if not results:
            return {"error": "No results to analyze"}
        
        # Basic statistics
        total_results = len(results)
        completed_results = [r for r in results if r.error is None]
        failed_results = [r for r in results if r.error is not None]
        
        # Performance by category
        category_performance = {}
        if any(r.metadata and 'category' in r.metadata for r in results):
            categories = set()
            for r in results:
                if r.metadata and 'category' in r.metadata:
                    categories.add(r.metadata['category'])
            
            for category in categories:
                category_results = [r for r in completed_results 
                                 if r.metadata and r.metadata.get('category') == category]
                if category_results:
                    if results[0].grading_method == GradingMethod.CODE_BASED:
                        correct = sum(1 for r in category_results if r.score is True)
                    else:
                        correct = sum(1 for r in category_results if r.score == "correct")
                    
                    category_performance[category] = {
                        "total": len(category_results),
                        "correct": correct,
                        "accuracy": correct / len(category_results) * 100
                    }
        
        # Timing analysis
        execution_times = [r.execution_time for r in completed_results]
        
        analysis = {
            "summary": {
                "total_questions": total_results,
                "completed": len(completed_results),
                "failed": len(failed_results),
                "completion_rate": len(completed_results) / total_results * 100
            },
            "performance": {
                "by_category": category_performance
            },
            "timing": {
                "average_time": sum(execution_times) / len(execution_times) if execution_times else 0,
                "min_time": min(execution_times) if execution_times else 0,
                "max_time": max(execution_times) if execution_times else 0,
                "total_time": sum(execution_times)
            }
        }
        
        return analysis