"""Basic Multi-LLM Workflows: Chaining, Parallelization, and Routing.

This module implements three fundamental multi-LLM workflow patterns:
1. ChainWorkflow - Sequential processing with prompt chaining
2. ParallelWorkflow - Concurrent processing of independent tasks  
3. RouteWorkflow - Dynamic routing based on input characteristics
"""

import logging
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import List, Dict, Callable, Optional, Any, Union
from dataclasses import dataclass
from abc import ABC, abstractmethod

from .utils import LLMClient, extract_xml, WorkflowError, ValidationError


@dataclass
class WorkflowResult:
    """Result object for workflow operations."""
    result: Any
    metadata: Dict[str, Any]
    execution_time: float
    success: bool
    error: Optional[str] = None


class BaseWorkflow(ABC):
    """Abstract base class for all workflow patterns."""
    
    def __init__(self, client: Optional[LLMClient] = None):
        """Initialize the workflow.
        
        Args:
            client: LLM client instance. If None, creates a new one.
        """
        self.client = client or LLMClient()
        self.logger = logging.getLogger(self.__class__.__name__)
    
    @abstractmethod
    def execute(self, *args, **kwargs) -> WorkflowResult:
        """Execute the workflow."""
        pass
    
    def _validate_input(self, input_data: Any) -> None:
        """Validate input data."""
        if not input_data:
            raise ValidationError("Input data cannot be empty")


class ChainWorkflow(BaseWorkflow):
    """Sequential prompt chaining workflow.
    
    Processes input through a series of sequential LLM calls,
    where each step builds on the results of the previous step.
    """
    
    def __init__(self, client: Optional[LLMClient] = None):
        super().__init__(client)
        self.steps = []
    
    def add_step(self, prompt: str, description: str = "") -> 'ChainWorkflow':
        """Add a step to the chain.
        
        Args:
            prompt: The prompt template for this step.
            description: Optional description of what this step does.
            
        Returns:
            Self for method chaining.
        """
        self.steps.append({
            'prompt': prompt,
            'description': description
        })
        return self
    
    def execute(self, input_text: str, prompts: Optional[List[str]] = None) -> WorkflowResult:
        """Execute the chain workflow.
        
        Args:
            input_text: Initial input text.
            prompts: Optional list of prompts to use instead of pre-configured steps.
            
        Returns:
            WorkflowResult containing the final result and metadata.
        """
        import time
        
        start_time = time.time()
        
        try:
            self._validate_input(input_text)
            
            # Use provided prompts or configured steps
            if prompts:
                steps_to_use = [{'prompt': p, 'description': f'Step {i+1}'} 
                              for i, p in enumerate(prompts)]
            else:
                steps_to_use = self.steps
                
            if not steps_to_use:
                raise ValidationError("No steps configured for chain workflow")
            
            result = input_text
            step_results = []
            
            for i, step in enumerate(steps_to_use, 1):
                self.logger.info(f"Executing step {i}: {step.get('description', 'Unnamed step')}")
                
                # Format the prompt with the current result
                full_prompt = f"{step['prompt']}\nInput: {result}"
                
                # Make the LLM call
                step_result = self.client.call_with_retries(full_prompt)
                
                step_results.append({
                    'step': i,
                    'description': step.get('description', ''),
                    'input': result,
                    'output': step_result
                })
                
                result = step_result
                self.logger.debug(f"Step {i} completed. Output length: {len(step_result)}")
            
            execution_time = time.time() - start_time
            
            return WorkflowResult(
                result=result,
                metadata={
                    'steps_executed': len(steps_to_use),
                    'step_results': step_results,
                    'workflow_type': 'chain'
                },
                execution_time=execution_time,
                success=True
            )
            
        except Exception as e:
            execution_time = time.time() - start_time
            self.logger.error(f"Chain workflow failed: {str(e)}")
            
            return WorkflowResult(
                result=None,
                metadata={'workflow_type': 'chain'},
                execution_time=execution_time,
                success=False,
                error=str(e)
            )


class ParallelWorkflow(BaseWorkflow):
    """Parallel processing workflow.
    
    Processes multiple inputs concurrently using the same prompt,
    distributing work across multiple worker threads.
    """
    
    def __init__(self, client: Optional[LLMClient] = None, max_workers: int = 3):
        super().__init__(client)
        self.max_workers = max_workers
    
    def execute(
        self,
        prompt: str,
        inputs: List[str],
        max_workers: Optional[int] = None
    ) -> WorkflowResult:
        """Execute the parallel workflow.
        
        Args:
            prompt: The prompt template to use for all inputs.
            inputs: List of input strings to process.
            max_workers: Optional override for number of workers.
            
        Returns:
            WorkflowResult containing all results and metadata.
        """
        import time
        
        start_time = time.time()
        
        try:
            self._validate_input(inputs)
            
            if not prompt:
                raise ValidationError("Prompt cannot be empty")
            
            workers = max_workers or self.max_workers
            results = []
            errors = []
            
            def process_input(input_text: str, index: int) -> Dict[str, Any]:
                """Process a single input."""
                try:
                    full_prompt = f"{prompt}\nInput: {input_text}"
                    result = self.client.call_with_retries(full_prompt)
                    return {
                        'index': index,
                        'input': input_text,
                        'result': result,
                        'success': True,
                        'error': None
                    }
                except Exception as e:
                    self.logger.error(f"Failed to process input {index}: {str(e)}")
                    return {
                        'index': index,
                        'input': input_text,
                        'result': None,
                        'success': False,
                        'error': str(e)
                    }
            
            # Execute in parallel
            with ThreadPoolExecutor(max_workers=workers) as executor:
                # Submit all tasks
                future_to_index = {
                    executor.submit(process_input, inp, i): i 
                    for i, inp in enumerate(inputs)
                }
                
                # Collect results as they complete
                for future in as_completed(future_to_index):
                    result = future.result()
                    if result['success']:
                        results.append(result)
                    else:
                        errors.append(result)
            
            # Sort results by original index
            results.sort(key=lambda x: x['index'])
            errors.sort(key=lambda x: x['index'])
            
            execution_time = time.time() - start_time
            
            return WorkflowResult(
                result=[r['result'] for r in results],
                metadata={
                    'total_inputs': len(inputs),
                    'successful_results': len(results),
                    'failed_results': len(errors),
                    'workers_used': workers,
                    'detailed_results': results,
                    'errors': errors,
                    'workflow_type': 'parallel'
                },
                execution_time=execution_time,
                success=len(errors) == 0
            )
            
        except Exception as e:
            execution_time = time.time() - start_time
            self.logger.error(f"Parallel workflow failed: {str(e)}")
            
            return WorkflowResult(
                result=None,
                metadata={'workflow_type': 'parallel'},
                execution_time=execution_time,
                success=False,
                error=str(e)
            )


class RouteWorkflow(BaseWorkflow):
    """Dynamic routing workflow.
    
    Routes input to specialized prompts based on content classification,
    using an LLM to determine the most appropriate processing path.
    """
    
    def __init__(self, client: Optional[LLMClient] = None):
        super().__init__(client)
        self.routes = {}
    
    def add_route(self, route_name: str, prompt: str, description: str = "") -> 'RouteWorkflow':
        """Add a route to the workflow.
        
        Args:
            route_name: Name of the route.
            prompt: Prompt template for this route.
            description: Optional description of this route.
            
        Returns:
            Self for method chaining.
        """
        self.routes[route_name.lower()] = {
            'prompt': prompt,
            'description': description
        }
        return self
    
    def execute(
        self,
        input_text: str,
        routes: Optional[Dict[str, str]] = None,
        routing_criteria: Optional[str] = None
    ) -> WorkflowResult:
        """Execute the routing workflow.
        
        Args:
            input_text: Input text to route and process.
            routes: Optional routes dict to use instead of configured ones.
            routing_criteria: Optional custom routing criteria.
            
        Returns:
            WorkflowResult containing the routed result and metadata.
        """
        import time
        
        start_time = time.time()
        
        try:
            self._validate_input(input_text)
            
            # Use provided routes or configured ones
            routes_to_use = routes or {k: v['prompt'] for k, v in self.routes.items()}
            
            if not routes_to_use:
                raise ValidationError("No routes configured for routing workflow")
            
            # Step 1: Determine the appropriate route
            route_names = list(routes_to_use.keys())
            
            routing_prompt = f"""
            Analyze the input and select the most appropriate route from these options: {route_names}
            
            {routing_criteria or "Consider the content, intent, and context of the input."}
            
            First explain your reasoning, then provide your selection in this XML format:

            <reasoning>
            Brief explanation of why this input should be routed to a specific handler.
            Consider key terms, user intent, and content characteristics.
            </reasoning>

            <selection>
            The chosen route name (must be one of: {route_names})
            </selection>

            Input: {input_text}
            """.strip()
            
            routing_response = self.client.call_with_retries(routing_prompt)
            reasoning = extract_xml(routing_response, 'reasoning')
            selected_route = extract_xml(routing_response, 'selection').strip().lower()
            
            self.logger.info(f"Selected route: {selected_route}")
            self.logger.debug(f"Routing reasoning: {reasoning}")
            
            # Validate route selection
            if selected_route not in routes_to_use:
                self.logger.warning(f"Invalid route selected: {selected_route}. Using first available route.")
                selected_route = list(routes_to_use.keys())[0]
            
            # Step 2: Process with selected route
            selected_prompt = routes_to_use[selected_route]
            full_prompt = f"{selected_prompt}\nInput: {input_text}"
            
            final_result = self.client.call_with_retries(full_prompt)
            
            execution_time = time.time() - start_time
            
            return WorkflowResult(
                result=final_result,
                metadata={
                    'selected_route': selected_route,
                    'available_routes': route_names,
                    'routing_reasoning': reasoning,
                    'routing_response': routing_response,
                    'workflow_type': 'route'
                },
                execution_time=execution_time,
                success=True
            )
            
        except Exception as e:
            execution_time = time.time() - start_time
            self.logger.error(f"Route workflow failed: {str(e)}")
            
            return WorkflowResult(
                result=None,
                metadata={'workflow_type': 'route'},
                execution_time=execution_time,
                success=False,
                error=str(e)
            )


# Convenience functions for backward compatibility
def chain(input_text: str, prompts: List[str], client: Optional[LLMClient] = None) -> str:
    """Execute a chain workflow (backward compatibility function).
    
    Args:
        input_text: Initial input.
        prompts: List of prompts to chain.
        client: Optional LLM client.
        
    Returns:
        Final result string.
    """
    workflow = ChainWorkflow(client)
    result = workflow.execute(input_text, prompts)
    if not result.success:
        raise WorkflowError(f"Chain workflow failed: {result.error}")
    return result.result


def parallel(prompt: str, inputs: List[str], n_workers: int = 3, client: Optional[LLMClient] = None) -> List[str]:
    """Execute a parallel workflow (backward compatibility function).
    
    Args:
        prompt: Prompt to use for all inputs.
        inputs: List of inputs to process.
        n_workers: Number of worker threads.
        client: Optional LLM client.
        
    Returns:
        List of results.
    """
    workflow = ParallelWorkflow(client, n_workers)
    result = workflow.execute(prompt, inputs)
    if not result.success:
        raise WorkflowError(f"Parallel workflow failed: {result.error}")
    return result.result


def route(input_text: str, routes: Dict[str, str], client: Optional[LLMClient] = None) -> str:
    """Execute a route workflow (backward compatibility function).
    
    Args:
        input_text: Input to route.
        routes: Dictionary of route names to prompts.
        client: Optional LLM client.
        
    Returns:
        Final result string.
    """
    workflow = RouteWorkflow(client)
    result = workflow.execute(input_text, routes)
    if not result.success:
        raise WorkflowError(f"Route workflow failed: {result.error}")
    return result.result