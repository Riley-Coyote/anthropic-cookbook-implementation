"""Demo script for evaluator-optimizer pattern."""

import logging
from patterns.agents import EvaluatorOptimizer, LLMClient

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def demo_code_optimization():
    """Demonstrate iterative code optimization."""
    print("\n" + "="*60)
    print("EVALUATOR-OPTIMIZER DEMO: Iterative Code Optimization")
    print("="*60)
    
    # Initialize optimizer
    client = LLMClient()
    optimizer = EvaluatorOptimizer(client, max_iterations=3)
    
    # Define task
    task = """
    Implement a Stack with:
    1. push(x) - add element to top
    2. pop() - remove and return top element  
    3. getMin() - return minimum element
    All operations should be O(1) time complexity.
    """
    
    # Evaluator prompt
    evaluator_prompt = """
    Evaluate this code implementation for:
    1. Correctness of functionality
    2. O(1) time complexity requirement
    3. Code quality and best practices
    4. Error handling
    5. Documentation
    
    Only output "PASS" if ALL criteria are fully met.
    
    <evaluation>PASS, NEEDS_IMPROVEMENT, or FAIL</evaluation>
    <feedback>
    Specific feedback on what needs improvement and why.
    </feedback>
    """
    
    # Generator prompt
    generator_prompt = """
    Implement the requested data structure based on the task requirements.
    If there's feedback from previous attempts, incorporate those improvements.
    
    <thoughts>
    [Your analysis of the task and any feedback, planning your approach]
    </thoughts>
    
    <response>
    [Your complete code implementation with comments]
    </response>
    """
    
    print(f"Task: {task}")
    print("\nStarting optimization process...")
    
    # Run optimization
    result = optimizer.optimize(task, evaluator_prompt, generator_prompt)
    
    # Display results
    print(f"\nOptimization completed!")
    print(f"Success: {result.success}")
    print(f"Iterations: {result.iterations}")
    print(f"Total time: {result.total_execution_time:.2f}s")
    
    if result.success:
        print(f"\nFinal solution:\n{result.final_result}")
    else:
        print(f"Failed to reach acceptable solution: {result.error}")
    
    # Show optimization process
    print(f"\nOptimization Process:")
    print("-" * 40)
    for i, (gen_step, eval_step) in enumerate(zip(result.generation_steps, result.evaluation_steps), 1):
        print(f"\nIteration {i}:")
        print(f"  Generation time: {gen_step.execution_time:.2f}s")
        print(f"  Evaluation: {eval_step.status.value}")
        print(f"  Feedback: {eval_step.feedback[:100]}...")
    
    # Performance summary
    summary = optimizer.get_optimization_summary(result)
    print(f"\nPerformance Summary:")
    print(f"  Average generation time: {summary['average_generation_time']:.2f}s")
    print(f"  Average evaluation time: {summary['average_evaluation_time']:.2f}s")
    print(f"  Final status: {summary['final_status']}")


def demo_writing_optimization():
    """Demonstrate iterative writing optimization."""
    print("\n" + "="*60)
    print("WRITING OPTIMIZATION DEMO: Product Description")
    print("="*60)
    
    client = LLMClient()
    optimizer = EvaluatorOptimizer(client, max_iterations=3)
    
    task = """
    Write a compelling product description for a new eco-friendly water bottle.
    Target audience: environmentally conscious millennials
    Key features: plastic-free, insulated, lifetime warranty
    Requirements: engaging tone, highlight environmental benefits, include call-to-action
    """
    
    evaluator_prompt = """
    Evaluate this product description for:
    1. Engagement and compelling language
    2. Clear environmental benefits
    3. Target audience appeal (millennials)
    4. Product feature coverage
    5. Strong call-to-action
    6. Appropriate length (100-200 words)
    
    <evaluation>PASS, NEEDS_IMPROVEMENT, or FAIL</evaluation>
    <feedback>
    Specific suggestions for improvement.
    </feedback>
    """
    
    generator_prompt = """
    Write a product description that meets all the specified requirements.
    Use feedback from previous attempts to improve.
    
    <thoughts>
    [Your strategy for this description and how you'll address any feedback]
    </thoughts>
    
    <response>
    [Your product description]
    </response>
    """
    
    print(f"Task: Writing product description for eco-friendly water bottle")
    print("Target: Environmentally conscious millennials")
    
    result = optimizer.optimize(task, evaluator_prompt, generator_prompt)
    
    print(f"\nWriting optimization completed!")
    print(f"Success: {result.success}")
    print(f"Iterations: {result.iterations}")
    
    if result.success:
        print(f"\nFinal product description:")
        print("-" * 40)
        print(result.final_result)
    
    # Show iterative improvements
    print(f"\nIterative Improvements:")
    print("-" * 40)
    for i, step in enumerate(result.generation_steps, 1):
        print(f"\nVersion {i}:")
        preview = step.result[:150] + "..." if len(step.result) > 150 else step.result
        print(f"  {preview}")
        
        if i < len(result.evaluation_steps):
            eval_step = result.evaluation_steps[i-1]
            print(f"  Status: {eval_step.status.value}")


def main():
    """Run optimization demos."""
    try:
        demo_code_optimization()
        demo_writing_optimization()
        
        print("\n" + "="*60)
        print("All optimization demos completed!")
        print("="*60)
        
    except Exception as e:
        logger.error(f"Demo failed: {str(e)}")
        print(f"\nDemo failed: {str(e)}")
        print("Make sure ANTHROPIC_API_KEY environment variable is set.")


if __name__ == "__main__":
    main()