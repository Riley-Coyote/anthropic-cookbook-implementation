"""Orchestrator-Workers Workflow for Multi-Agent Coordination.

This module implements a flexible orchestrator pattern where a central LLM
dynamically breaks down tasks, delegates them to worker LLMs, and synthesizes results.
"""

import logging
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Dict, List, Optional, Any, Tuple
from dataclasses import dataclass

from .utils import LLMClient, extract_xml, WorkflowError, ValidationError


@dataclass
class Task:
    """Represents a single task for a worker."""
    task_id: str
    task_type: str
    description: str
    priority: int = 1
    metadata: Optional[Dict[str, Any]] = None


@dataclass
class WorkerResult:
    """Result from a worker execution."""
    task_id: str
    task_type: str
    description: str
    result: str
    execution_time: float
    success: bool
    error: Optional[str] = None
    metadata: Optional[Dict[str, Any]] = None


@dataclass
class OrchestrationResult:
    """Complete result from orchestration."""
    analysis: str
    worker_results: List[WorkerResult]
    total_execution_time: float
    successful_tasks: int
    failed_tasks: int
    success: bool
    error: Optional[str] = None
    metadata: Optional[Dict[str, Any]] = None


class TaskParser:
    """Parses orchestrator responses into tasks."""
    
    @staticmethod
    def parse_tasks(tasks_xml: str) -> List[Task]:
        """Parse XML tasks into a list of Task objects.
        
        Args:
            tasks_xml: XML string containing task definitions.
            
        Returns:
            List of Task objects.
        """
        tasks = []
        current_task = {}
        task_counter = 1
        
        for line in tasks_xml.split('\n'):
            line = line.strip()
            if not line:
                continue
                
            if line.startswith("<task>"):
                current_task = {"task_id": f"task_{task_counter}"}
                task_counter += 1
            elif line.startswith("<type>"):
                current_task["task_type"] = line[6:-7].strip()
            elif line.startswith("<description>"):
                current_task["description"] = line[13:-14].strip()
            elif line.startswith("<priority>"):
                try:
                    current_task["priority"] = int(line[10:-11].strip())
                except (ValueError, IndexError):
                    current_task["priority"] = 1
            elif line.startswith("</task>"):
                if "description" in current_task:
                    if "task_type" not in current_task:
                        current_task["task_type"] = "default"
                    if "priority" not in current_task:
                        current_task["priority"] = 1
                    
                    task = Task(
                        task_id=current_task["task_id"],
                        task_type=current_task["task_type"],
                        description=current_task["description"],
                        priority=current_task["priority"]
                    )
                    tasks.append(task)
        
        # Sort by priority (higher priority first)
        tasks.sort(key=lambda t: t.priority, reverse=True)
        return tasks
    
    @staticmethod
    def validate_tasks(tasks: List[Task]) -> None:
        """Validate parsed tasks.
        
        Args:
            tasks: List of tasks to validate.
            
        Raises:
            ValidationError: If tasks are invalid.
        """
        if not tasks:
            raise ValidationError("No valid tasks found in orchestrator response")
        
        for task in tasks:
            if not task.description:
                raise ValidationError(f"Task {task.task_id} has empty description")


class FlexibleOrchestrator:
    """Central orchestrator for dynamic task breakdown and coordination.
    
    This class implements a workflow where:
    1. An orchestrator LLM analyzes the input and breaks it into subtasks
    2. Worker LLMs process the subtasks in parallel
    3. Results are collected and can be optionally synthesized
    """
    
    def __init__(
        self,
        orchestrator_prompt: str,
        worker_prompt: str,
        client: Optional[LLMClient] = None,
        max_workers: int = 3,
        enable_synthesis: bool = False,
        synthesis_prompt: Optional[str] = None
    ):
        """Initialize the orchestrator.
        
        Args:
            orchestrator_prompt: Prompt template for task breakdown.
            worker_prompt: Prompt template for worker execution.
            client: LLM client instance. If None, creates a new one.
            max_workers: Maximum number of parallel workers.
            enable_synthesis: Whether to synthesize worker results.
            synthesis_prompt: Optional prompt for result synthesis.
        """
        self.orchestrator_prompt = orchestrator_prompt
        self.worker_prompt = worker_prompt
        self.synthesis_prompt = synthesis_prompt
        self.client = client or LLMClient()
        self.max_workers = max_workers
        self.enable_synthesis = enable_synthesis
        self.logger = logging.getLogger(self.__class__.__name__)
        self.task_parser = TaskParser()
    
    def _format_prompt(self, template: str, **kwargs) -> str:
        """Format a prompt template with variables.
        
        Args:
            template: Prompt template string.
            **kwargs: Variables to substitute.
            
        Returns:
            Formatted prompt string.
            
        Raises:
            ValidationError: If required variables are missing.
        """
        try:
            return template.format(**kwargs)
        except KeyError as e:
            raise ValidationError(f"Missing required prompt variable: {e}")
    
    def _orchestrate_tasks(self, task: str, context: Dict[str, Any]) -> Tuple[str, List[Task]]:
        """Break down the main task into subtasks.
        
        Args:
            task: The main task to break down.
            context: Additional context for the orchestrator.
            
        Returns:
            Tuple of (analysis, tasks).
        """
        start_time = time.time()
        
        try:
            # Format orchestrator prompt
            orchestrator_input = self._format_prompt(
                self.orchestrator_prompt,
                task=task,
                **context
            )
            
            # Get orchestrator response
            orchestrator_response = self.client.call_with_retries(orchestrator_input)
            
            # Parse response
            analysis = extract_xml(orchestrator_response, "analysis")
            tasks_xml = extract_xml(orchestrator_response, "tasks")
            
            if not analysis:
                analysis = "No analysis provided by orchestrator"
            
            if not tasks_xml:
                # Fallback: try to extract tasks without XML tags
                tasks_xml = orchestrator_response
            
            # Parse tasks
            tasks = self.task_parser.parse_tasks(tasks_xml)
            self.task_parser.validate_tasks(tasks)
            
            execution_time = time.time() - start_time
            
            self.logger.info(f"Orchestration completed in {execution_time:.2f}s")
            self.logger.info(f"Generated {len(tasks)} tasks")
            self.logger.debug(f"Analysis: {analysis[:100]}...")
            
            return analysis, tasks
            
        except Exception as e:
            self.logger.error(f"Task orchestration failed: {str(e)}")
            raise WorkflowError(f"Task orchestration failed: {str(e)}")
    
    def _execute_worker_task(
        self,
        task: Task,
        original_task: str,
        context: Dict[str, Any]
    ) -> WorkerResult:
        """Execute a single worker task.
        
        Args:
            task: The task to execute.
            original_task: The original main task.
            context: Additional context.
            
        Returns:
            WorkerResult containing the execution result.
        """
        start_time = time.time()
        
        try:
            # Format worker prompt
            worker_input = self._format_prompt(
                self.worker_prompt,
                original_task=original_task,
                task_type=task.task_type,
                task_description=task.description,
                task_id=task.task_id,
                **context
            )
            
            # Execute task
            worker_response = self.client.call_with_retries(worker_input)
            result = extract_xml(worker_response, "response")
            
            if not result:
                result = worker_response
            
            execution_time = time.time() - start_time
            
            self.logger.debug(f"Worker task {task.task_id} completed in {execution_time:.2f}s")
            
            return WorkerResult(
                task_id=task.task_id,
                task_type=task.task_type,
                description=task.description,
                result=result,
                execution_time=execution_time,
                success=True,
                metadata={"priority": task.priority}
            )
            
        except Exception as e:
            execution_time = time.time() - start_time
            self.logger.error(f"Worker task {task.task_id} failed: {str(e)}")
            
            return WorkerResult(
                task_id=task.task_id,
                task_type=task.task_type,
                description=task.description,
                result="",
                execution_time=execution_time,
                success=False,
                error=str(e),
                metadata={"priority": task.priority}
            )
    
    def _execute_workers_parallel(
        self,
        tasks: List[Task],
        original_task: str,
        context: Dict[str, Any]
    ) -> List[WorkerResult]:
        """Execute multiple worker tasks in parallel.
        
        Args:
            tasks: List of tasks to execute.
            original_task: The original main task.
            context: Additional context.
            
        Returns:
            List of WorkerResult objects.
        """
        results = []
        
        with ThreadPoolExecutor(max_workers=self.max_workers) as executor:
            # Submit all tasks
            future_to_task = {
                executor.submit(self._execute_worker_task, task, original_task, context): task
                for task in tasks
            }
            
            # Collect results as they complete
            for future in as_completed(future_to_task):
                task = future_to_task[future]
                try:
                    result = future.result()
                    results.append(result)
                except Exception as e:
                    # Create error result
                    error_result = WorkerResult(
                        task_id=task.task_id,
                        task_type=task.task_type,
                        description=task.description,
                        result="",
                        execution_time=0.0,
                        success=False,
                        error=str(e)
                    )
                    results.append(error_result)
        
        # Sort results by task priority and task_id for consistent ordering
        results.sort(key=lambda r: (r.metadata.get("priority", 1) if r.metadata else 1, r.task_id), reverse=True)
        return results
    
    def _synthesize_results(
        self,
        worker_results: List[WorkerResult],
        original_task: str,
        analysis: str,
        context: Dict[str, Any]
    ) -> str:
        """Synthesize worker results into a final response.
        
        Args:
            worker_results: List of worker results.
            original_task: The original task.
            analysis: Orchestrator analysis.
            context: Additional context.
            
        Returns:
            Synthesized result string.
        """
        if not self.synthesis_prompt:
            return "Synthesis not configured"
        
        try:
            # Build results summary
            results_summary = []
            for result in worker_results:
                status = "✓" if result.success else "✗"
                results_summary.append(f"{status} {result.task_type}: {result.result[:200]}...")
            
            synthesis_input = self._format_prompt(
                self.synthesis_prompt,
                original_task=original_task,
                analysis=analysis,
                results_summary="\n".join(results_summary),
                worker_count=len(worker_results),
                **context
            )
            
            return self.client.call_with_retries(synthesis_input)
            
        except Exception as e:
            self.logger.error(f"Result synthesis failed: {str(e)}")
            return f"Synthesis failed: {str(e)}"
    
    def process(self, task: str, context: Optional[Dict] = None) -> OrchestrationResult:
        """Process a task through orchestration and worker execution.
        
        Args:
            task: The main task to process.
            context: Optional additional context.
            
        Returns:
            OrchestrationResult containing all results and metadata.
        """
        start_time = time.time()
        
        try:
            if not task:
                raise ValidationError("Task cannot be empty")
            
            context = context or {}
            
            self.logger.info(f"Starting orchestration for task: {task[:100]}...")
            
            # Step 1: Orchestrate tasks
            analysis, tasks = self._orchestrate_tasks(task, context)
            
            # Step 2: Execute worker tasks
            worker_results = self._execute_workers_parallel(tasks, task, context)
            
            # Step 3: Optional synthesis
            synthesized_result = None
            if self.enable_synthesis and self.synthesis_prompt:
                synthesized_result = self._synthesize_results(worker_results, task, analysis, context)
            
            # Calculate statistics
            successful_tasks = sum(1 for r in worker_results if r.success)
            failed_tasks = len(worker_results) - successful_tasks
            total_execution_time = time.time() - start_time
            
            self.logger.info(f"Orchestration completed in {total_execution_time:.2f}s")
            self.logger.info(f"Tasks: {successful_tasks} successful, {failed_tasks} failed")
            
            return OrchestrationResult(
                analysis=analysis,
                worker_results=worker_results,
                total_execution_time=total_execution_time,
                successful_tasks=successful_tasks,
                failed_tasks=failed_tasks,
                success=failed_tasks == 0,
                metadata={
                    "total_tasks": len(tasks),
                    "max_workers": self.max_workers,
                    "synthesis_enabled": self.enable_synthesis,
                    "synthesized_result": synthesized_result
                }
            )
            
        except Exception as e:
            total_execution_time = time.time() - start_time
            self.logger.error(f"Orchestration process failed: {str(e)}")
            
            return OrchestrationResult(
                analysis="",
                worker_results=[],
                total_execution_time=total_execution_time,
                successful_tasks=0,
                failed_tasks=0,
                success=False,
                error=str(e)
            )
    
    def get_performance_metrics(self, result: OrchestrationResult) -> Dict[str, Any]:
        """Calculate performance metrics for the orchestration.
        
        Args:
            result: The orchestration result.
            
        Returns:
            Dictionary containing performance metrics.
        """
        if not result.worker_results:
            return {"error": "No worker results to analyze"}
        
        execution_times = [r.execution_time for r in result.worker_results if r.success]
        
        return {
            "total_execution_time": result.total_execution_time,
            "successful_tasks": result.successful_tasks,
            "failed_tasks": result.failed_tasks,
            "success_rate": result.successful_tasks / len(result.worker_results) * 100,
            "average_task_time": sum(execution_times) / len(execution_times) if execution_times else 0,
            "min_task_time": min(execution_times) if execution_times else 0,
            "max_task_time": max(execution_times) if execution_times else 0,
            "parallel_efficiency": (
                sum(execution_times) / result.total_execution_time * 100
                if result.total_execution_time > 0 and execution_times else 0
            )
        }


# Convenience function for backward compatibility
def parse_tasks(tasks_xml: str) -> List[Dict]:
    """Parse XML tasks into a list of dictionaries (backward compatibility).
    
    Args:
        tasks_xml: XML string containing task definitions.
        
    Returns:
        List of task dictionaries.
    """
    tasks = TaskParser.parse_tasks(tasks_xml)
    return [
        {
            "type": task.task_type,
            "description": task.description,
            "priority": task.priority
        }
        for task in tasks
    ]