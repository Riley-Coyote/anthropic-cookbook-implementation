"""Evaluator-Optimizer Workflow for Self-Improving Agent Patterns.

This module implements a feedback loop where one LLM generates responses
while another evaluates and provides feedback for iterative improvement.
"""

import logging
import time
from typing import List, Dict, Optional, Any, Tuple
from dataclasses import dataclass
from enum import Enum

from .utils import LLMClient, extract_xml, WorkflowError, ValidationError


class EvaluationStatus(Enum):
    """Evaluation status enumeration."""
    PASS = "PASS"
    NEEDS_IMPROVEMENT = "NEEDS_IMPROVEMENT"
    FAIL = "FAIL"


@dataclass
class GenerationStep:
    """Record of a single generation step."""
    step_number: int
    thoughts: str
    result: str
    execution_time: float


@dataclass
class EvaluationStep:
    """Record of a single evaluation step."""
    step_number: int
    status: EvaluationStatus
    feedback: str
    execution_time: float


@dataclass
class OptimizationResult:
    """Result of the optimization process."""
    final_result: str
    iterations: int
    generation_steps: List[GenerationStep]
    evaluation_steps: List[EvaluationStep]
    total_execution_time: float
    success: bool
    error: Optional[str] = None


class EvaluatorOptimizer:
    """Self-improving agent using evaluator-optimizer pattern.
    
    This class implements a workflow where:
    1. A generator LLM produces a solution
    2. An evaluator LLM assesses the solution
    3. If not satisfactory, feedback is provided to improve the solution
    4. The process repeats until criteria are met or max iterations reached
    """
    
    def __init__(
        self,
        client: Optional[LLMClient] = None,
        max_iterations: int = 5,
        timeout_seconds: float = 300.0
    ):
        """Initialize the evaluator-optimizer.
        
        Args:
            client: LLM client instance. If None, creates a new one.
            max_iterations: Maximum number of optimization iterations.
            timeout_seconds: Maximum total execution time.
        """
        self.client = client or LLMClient()
        self.max_iterations = max_iterations
        self.timeout_seconds = timeout_seconds
        self.logger = logging.getLogger(self.__class__.__name__)
    
    def generate(
        self,
        prompt: str,
        task: str,
        context: str = "",
        require_thoughts: bool = True
    ) -> Tuple[str, str]:
        """Generate a solution based on the task and context.
        
        Args:
            prompt: The generator prompt template.
            task: The task to solve.
            context: Previous attempts and feedback context.
            require_thoughts: Whether to require <thoughts> tags in output.
            
        Returns:
            Tuple of (thoughts, result).
        """
        start_time = time.time()
        
        try:
            # Build the full prompt
            if context:
                full_prompt = f"{prompt}\n{context}\nTask: {task}"
            else:
                full_prompt = f"{prompt}\nTask: {task}"
            
            # Make the LLM call
            response = self.client.call_with_retries(full_prompt)
            
            # Extract thoughts and result
            if require_thoughts:
                thoughts = extract_xml(response, "thoughts")
                result = extract_xml(response, "response")
                
                if not thoughts and not result:
                    # Fallback: try to parse the response differently
                    lines = response.strip().split('\n')
                    thoughts = "No explicit thoughts provided"
                    result = response
            else:
                thoughts = "Thoughts extraction disabled"
                result = response
            
            execution_time = time.time() - start_time
            
            self.logger.info(f"Generation completed in {execution_time:.2f}s")
            self.logger.debug(f"Thoughts: {thoughts[:100]}...")
            self.logger.debug(f"Result: {result[:100]}...")
            
            return thoughts, result
            
        except Exception as e:
            self.logger.error(f"Generation failed: {str(e)}")
            raise WorkflowError(f"Generation failed: {str(e)}")
    
    def evaluate(
        self,
        prompt: str,
        content: str,
        task: str,
        criteria: Optional[List[str]] = None
    ) -> Tuple[EvaluationStatus, str]:
        """Evaluate if a solution meets requirements.
        
        Args:
            prompt: The evaluator prompt template.
            content: The content to evaluate.
            task: The original task.
            criteria: Optional evaluation criteria.
            
        Returns:
            Tuple of (evaluation_status, feedback).
        """
        start_time = time.time()
        
        try:
            # Build evaluation prompt
            criteria_text = ""
            if criteria:
                criteria_text = f"\nEvaluation criteria:\n" + "\n".join(f"- {c}" for c in criteria)
            
            full_prompt = f"{prompt}{criteria_text}\nOriginal task: {task}\nContent to evaluate: {content}"
            
            # Make the LLM call
            response = self.client.call_with_retries(full_prompt)
            
            # Extract evaluation and feedback
            evaluation_text = extract_xml(response, "evaluation")
            feedback = extract_xml(response, "feedback")
            
            # Parse evaluation status
            evaluation_text = evaluation_text.upper()
            if "PASS" in evaluation_text:
                status = EvaluationStatus.PASS
            elif "FAIL" in evaluation_text:
                status = EvaluationStatus.FAIL
            else:
                status = EvaluationStatus.NEEDS_IMPROVEMENT
            
            execution_time = time.time() - start_time
            
            self.logger.info(f"Evaluation completed in {execution_time:.2f}s: {status.value}")
            self.logger.debug(f"Feedback: {feedback[:100]}...")
            
            return status, feedback
            
        except Exception as e:
            self.logger.error(f"Evaluation failed: {str(e)}")
            raise WorkflowError(f"Evaluation failed: {str(e)}")
    
    def optimize(
        self,
        task: str,
        evaluator_prompt: str,
        generator_prompt: str,
        evaluation_criteria: Optional[List[str]] = None,
        initial_context: str = ""
    ) -> OptimizationResult:
        """Run the optimization loop until requirements are met.
        
        Args:
            task: The task to solve.
            evaluator_prompt: Prompt for the evaluator LLM.
            generator_prompt: Prompt for the generator LLM.
            evaluation_criteria: Optional list of evaluation criteria.
            initial_context: Optional initial context.
            
        Returns:
            OptimizationResult containing the final solution and metadata.
        """
        start_time = time.time()
        
        try:
            if not task:
                raise ValidationError("Task cannot be empty")
            if not evaluator_prompt:
                raise ValidationError("Evaluator prompt cannot be empty")
            if not generator_prompt:
                raise ValidationError("Generator prompt cannot be empty")
            
            generation_steps = []
            evaluation_steps = []
            memory = []
            context = initial_context
            
            self.logger.info(f"Starting optimization for task: {task[:100]}...")
            
            for iteration in range(1, self.max_iterations + 1):
                # Check timeout
                if time.time() - start_time > self.timeout_seconds:
                    raise WorkflowError(f"Optimization timed out after {self.timeout_seconds} seconds")
                
                self.logger.info(f"Starting iteration {iteration}/{self.max_iterations}")
                
                # Generation step
                gen_start = time.time()
                thoughts, result = self.generate(generator_prompt, task, context)
                gen_time = time.time() - gen_start
                
                generation_step = GenerationStep(
                    step_number=iteration,
                    thoughts=thoughts,
                    result=result,
                    execution_time=gen_time
                )
                generation_steps.append(generation_step)
                memory.append(result)
                
                # Evaluation step
                eval_start = time.time()
                status, feedback = self.evaluate(
                    evaluator_prompt, 
                    result, 
                    task, 
                    evaluation_criteria
                )
                eval_time = time.time() - eval_start
                
                evaluation_step = EvaluationStep(
                    step_number=iteration,
                    status=status,
                    feedback=feedback,
                    execution_time=eval_time
                )
                evaluation_steps.append(evaluation_step)
                
                # Check if we're done
                if status == EvaluationStatus.PASS:
                    total_time = time.time() - start_time
                    self.logger.info(f"Optimization completed successfully in {iteration} iterations")
                    
                    return OptimizationResult(
                        final_result=result,
                        iterations=iteration,
                        generation_steps=generation_steps,
                        evaluation_steps=evaluation_steps,
                        total_execution_time=total_time,
                        success=True
                    )
                
                # Prepare context for next iteration
                context = self._build_context(memory, feedback, iteration)
            
            # Max iterations reached
            total_time = time.time() - start_time
            final_result = generation_steps[-1].result if generation_steps else ""
            
            self.logger.warning(f"Optimization reached max iterations ({self.max_iterations})")
            
            return OptimizationResult(
                final_result=final_result,
                iterations=self.max_iterations,
                generation_steps=generation_steps,
                evaluation_steps=evaluation_steps,
                total_execution_time=total_time,
                success=False,
                error=f"Reached maximum iterations ({self.max_iterations}) without passing evaluation"
            )
            
        except Exception as e:
            total_time = time.time() - start_time
            self.logger.error(f"Optimization failed: {str(e)}")
            
            return OptimizationResult(
                final_result="",
                iterations=len(generation_steps),
                generation_steps=generation_steps,
                evaluation_steps=evaluation_steps,
                total_execution_time=total_time,
                success=False,
                error=str(e)
            )
    
    def _build_context(self, memory: List[str], feedback: str, iteration: int) -> str:
        """Build context string for the next iteration.
        
        Args:
            memory: List of previous attempts.
            feedback: Latest feedback.
            iteration: Current iteration number.
            
        Returns:
            Context string for the next generation.
        """
        context_parts = []
        
        if memory:
            context_parts.append("Previous attempts:")
            for i, attempt in enumerate(memory, 1):
                context_parts.append(f"Attempt {i}: {attempt[:200]}{'...' if len(attempt) > 200 else ''}")
        
        if feedback:
            context_parts.append(f"\nFeedback from iteration {iteration}: {feedback}")
        
        return "\n".join(context_parts)
    
    def get_optimization_summary(self, result: OptimizationResult) -> Dict[str, Any]:
        """Get a summary of the optimization process.
        
        Args:
            result: The optimization result.
            
        Returns:
            Dictionary containing summary statistics.
        """
        return {
            "success": result.success,
            "iterations": result.iterations,
            "total_time": result.total_execution_time,
            "average_generation_time": (
                sum(step.execution_time for step in result.generation_steps) / len(result.generation_steps)
                if result.generation_steps else 0
            ),
            "average_evaluation_time": (
                sum(step.execution_time for step in result.evaluation_steps) / len(result.evaluation_steps)
                if result.evaluation_steps else 0
            ),
            "final_status": (
                result.evaluation_steps[-1].status.value 
                if result.evaluation_steps else "UNKNOWN"
            ),
            "error": result.error
        }


# Convenience function for backward compatibility
def loop(
    task: str,
    evaluator_prompt: str,
    generator_prompt: str,
    client: Optional[LLMClient] = None,
    max_iterations: int = 5
) -> Tuple[str, List[Dict]]:
    """Execute an optimization loop (backward compatibility function).
    
    Args:
        task: The task to solve.
        evaluator_prompt: Prompt for evaluation.
        generator_prompt: Prompt for generation.
        client: Optional LLM client.
        max_iterations: Maximum iterations.
        
    Returns:
        Tuple of (final_result, chain_of_thought).
    """
    optimizer = EvaluatorOptimizer(client, max_iterations)
    result = optimizer.optimize(task, evaluator_prompt, generator_prompt)
    
    if not result.success and result.error:
        raise WorkflowError(f"Optimization failed: {result.error}")
    
    # Build chain of thought for backward compatibility
    chain_of_thought = []
    for i, (gen_step, eval_step) in enumerate(zip(result.generation_steps, result.evaluation_steps)):
        chain_of_thought.append({
            "thoughts": gen_step.thoughts,
            "result": gen_step.result,
            "evaluation": eval_step.status.value,
            "feedback": eval_step.feedback
        })
    
    return result.final_result, chain_of_thought