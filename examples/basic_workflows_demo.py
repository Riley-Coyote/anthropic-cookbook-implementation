"""Demo script for basic workflow patterns."""

import os
import logging
from patterns.agents import ChainWorkflow, ParallelWorkflow, RouteWorkflow, LLMClient

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def demo_chain_workflow():
    """Demonstrate chain workflow for data processing."""
    print("\n" + "="*60)
    print("CHAIN WORKFLOW DEMO: Data Processing Pipeline")
    print("="*60)
    
    # Initialize client and workflow
    client = LLMClient()
    workflow = ChainWorkflow(client)
    
    # Configure processing steps
    workflow.add_step(
        "Extract only numerical values and their metrics from the text. Format as 'value: metric' per line.",
        "Extract values"
    ).add_step(
        "Convert values to percentages where possible. Sort by value descending.",
        "Normalize and sort"
    ).add_step(
        "Format as a markdown table with columns: | Metric | Value |",
        "Create table"
    )
    
    # Sample business report
    report = """
    Q3 Performance Summary:
    Customer satisfaction rose to 92 points this quarter.
    Revenue grew by 45% compared to last year.
    Market share is now at 23%.
    Customer churn decreased to 5%.
    Employee satisfaction is at 87 points.
    """
    
    print(f"Input report:\n{report}")
    
    # Execute workflow
    result = workflow.execute(report)
    
    if result.success:
        print(f"\nFinal result:\n{result.result}")
        print(f"\nMetadata: {result.metadata['steps_executed']} steps completed in {result.execution_time:.2f}s")
    else:
        print(f"Workflow failed: {result.error}")


def demo_parallel_workflow():
    """Demonstrate parallel workflow for stakeholder analysis."""
    print("\n" + "="*60)
    print("PARALLEL WORKFLOW DEMO: Stakeholder Impact Analysis")
    print("="*60)
    
    client = LLMClient()
    workflow = ParallelWorkflow(client, max_workers=3)
    
    # Stakeholder groups to analyze
    stakeholders = [
        "Customers: Price sensitive, want better tech, environmental concerns",
        "Employees: Job security worries, need new skills, want clear direction", 
        "Investors: Expect growth, want cost control, risk concerns",
        "Suppliers: Capacity constraints, price pressures, tech transitions"
    ]
    
    analysis_prompt = """
    Analyze how market changes will impact this stakeholder group.
    Provide specific impacts and recommended actions.
    Format with clear sections and priorities.
    Keep response under 200 words.
    """
    
    print(f"Analyzing {len(stakeholders)} stakeholder groups...")
    
    # Execute parallel processing
    result = workflow.execute(analysis_prompt, stakeholders)
    
    if result.success:
        print(f"\nProcessed {len(result.result)} stakeholder groups in {result.execution_time:.2f}s")
        for i, analysis in enumerate(result.result):
            stakeholder_name = stakeholders[i].split(':')[0]
            print(f"\n{stakeholder_name.upper()} ANALYSIS:")
            print("-" * 40)
            print(analysis[:300] + "..." if len(analysis) > 300 else analysis)
    else:
        print(f"Parallel processing failed: {result.error}")


def demo_route_workflow():
    """Demonstrate routing workflow for customer support."""
    print("\n" + "="*60)
    print("ROUTE WORKFLOW DEMO: Customer Support Ticket Routing")
    print("="*60)
    
    client = LLMClient()
    workflow = RouteWorkflow(client)
    
    # Configure support routes
    workflow.add_route(
        "billing",
        "You are a billing support specialist. Address billing issues with specific steps and timeline. Be professional but friendly.",
        "Billing and payment issues"
    ).add_route(
        "technical", 
        "You are a technical support engineer. Provide numbered troubleshooting steps and escalation path if needed.",
        "Technical problems and how-to questions"
    ).add_route(
        "account",
        "You are an account security specialist. Prioritize security verification and provide clear recovery steps.",
        "Account access and security issues"
    )
    
    # Test support tickets
    tickets = [
        "I can't log into my account - getting invalid password error for the past hour",
        "Why was I charged $49.99 when I'm on the $29.99 plan?",
        "How do I export my project data to Excel? I've looked but can't find the option"
    ]
    
    for i, ticket in enumerate(tickets, 1):
        print(f"\nTicket {i}: {ticket}")
        print("-" * 40)
        
        result = workflow.execute(ticket)
        
        if result.success:
            print(f"Routed to: {result.metadata['selected_route']}")
            print(f"Response: {result.result[:200]}...")
        else:
            print(f"Routing failed: {result.error}")


def main():
    """Run all workflow demos."""
    try:
        demo_chain_workflow()
        demo_parallel_workflow()
        demo_route_workflow()
        
        print("\n" + "="*60)
        print("All workflow demos completed successfully!")
        print("="*60)
        
    except Exception as e:
        logger.error(f"Demo failed: {str(e)}")
        print(f"\nDemo failed: {str(e)}")
        print("Make sure ANTHROPIC_API_KEY environment variable is set.")


if __name__ == "__main__":
    main()