"""
Extended Thinking Examples

This module provides comprehensive examples demonstrating advanced reasoning
capabilities including complex problem solving, multi-step analysis,
creative thinking, and tool integration scenarios.
"""

import json
import time
from typing import Dict, List, Optional, Any

from .core import ExtendedThinking
from .patterns import ThinkingPatterns, ProblemType
from .tool_integration import ExtendedThinkingWithTools, create_sample_tools
from .utils import ReasoningUtils, ValidationLevel


class ExtendedThinkingExamples:
    """
    Comprehensive examples demonstrating extended thinking capabilities.
    
    This class provides real-world scenarios showcasing different types
    of reasoning patterns and problem-solving approaches.
    """
    
    def __init__(self, api_key: Optional[str] = None):
        """Initialize with extended thinking components"""
        self.thinking = ExtendedThinking(api_key=api_key)
        self.patterns = ThinkingPatterns(self.thinking)
        self.tool_thinking = ExtendedThinkingWithTools(api_key=api_key)
        self.utils = ReasoningUtils()
        
        # Register sample tools
        self._setup_sample_tools()
    
    def _setup_sample_tools(self):
        """Setup sample tools for demonstrations"""
        
        def calculator(expression: str) -> Dict[str, Any]:
            """Calculate mathematical expressions"""
            try:
                # Safe evaluation for basic math
                allowed_chars = set('0123456789+-*/.() ')
                if all(c in allowed_chars for c in expression):
                    result = eval(expression)
                    return {
                        "result": result,
                        "expression": expression,
                        "success": True
                    }
                else:
                    return {
                        "error": "Invalid characters in expression",
                        "expression": expression,
                        "success": False
                    }
            except Exception as e:
                return {
                    "error": str(e),
                    "expression": expression,
                    "success": False
                }
        
        def weather_lookup(location: str) -> Dict[str, Any]:
            """Mock weather lookup service"""
            weather_data = {
                "new york": {"temperature": 72, "condition": "Sunny", "humidity": 45},
                "london": {"temperature": 62, "condition": "Cloudy", "humidity": 70},
                "paris": {"temperature": 65, "condition": "Rainy", "humidity": 80},
                "tokyo": {"temperature": 78, "condition": "Clear", "humidity": 55},
                "sydney": {"temperature": 85, "condition": "Partly Cloudy", "humidity": 60}
            }
            
            location_key = location.lower().strip()
            if location_key in weather_data:
                return {
                    "location": location,
                    "data": weather_data[location_key],
                    "success": True
                }
            else:
                return {
                    "error": f"Weather data not available for {location}",
                    "location": location,
                    "success": False
                }
        
        def research_assistant(topic: str) -> Dict[str, Any]:
            """Mock research assistant for information gathering"""
            research_data = {
                "climate change": {
                    "summary": "Global climate change driven by human activities",
                    "key_points": [
                        "Rising global temperatures due to greenhouse gases",
                        "Impacts on weather patterns and ecosystems",
                        "Need for mitigation and adaptation strategies"
                    ],
                    "recent_developments": "Paris Agreement progress and renewable energy growth"
                },
                "artificial intelligence": {
                    "summary": "AI technology advancement and applications",
                    "key_points": [
                        "Machine learning and deep learning breakthroughs",
                        "Applications in healthcare, finance, and automation", 
                        "Ethical considerations and safety concerns"
                    ],
                    "recent_developments": "Large language models and generative AI"
                },
                "quantum computing": {
                    "summary": "Quantum computing technology and potential",
                    "key_points": [
                        "Quantum bits (qubits) for parallel processing",
                        "Potential for cryptography and optimization",
                        "Current limitations and error correction challenges"
                    ],
                    "recent_developments": "Progress in quantum supremacy demonstrations"
                }
            }
            
            topic_key = topic.lower().strip()
            for key in research_data:
                if key in topic_key or topic_key in key:
                    return {
                        "topic": topic,
                        "research": research_data[key],
                        "success": True
                    }
            
            return {
                "error": f"No research data available for {topic}",
                "topic": topic,
                "success": False
            }
        
        # Register tools
        self.tool_thinking.register_tool("calculator", calculator)
        self.tool_thinking.register_tool("weather", weather_lookup)
        self.tool_thinking.register_tool("research", research_assistant)
    
    def mathematical_reasoning_example(self) -> Dict[str, Any]:
        """Demonstrate mathematical reasoning with verification"""
        print("\n=== Mathematical Reasoning Example ===")
        
        problem = """
        A company's profit follows this pattern: In the first year, they made $50,000.
        Each subsequent year, their profit increased by 15% from the previous year.
        However, they also had fixed costs of $8,000 per year.
        
        If they want to reach a net profit of $100,000 in some year,
        which year will that be, and what will their gross profit be that year?
        """
        
        print(f"Problem: {problem}")
        
        # Use mathematical pattern
        result = self.patterns.apply_pattern(
            problem,
            problem_type=ProblemType.MATHEMATICAL,
            custom_instructions="Show all calculations step by step and verify the answer."
        )
        
        print(f"\nReasoning Steps: {len(result.reasoning_steps)}")
        for step in result.reasoning_steps:
            print(f"  {step['step']}: {step['summary']}")
        
        print(f"\nFinal Answer: {result.final_answer}")
        print(f"Confidence: {result.confidence_score:.2f}")
        print(f"Verification Passed: {result.verification_passed}")
        
        # Validate the reasoning
        validation = self.utils.validate_reasoning(result, ValidationLevel.COMPREHENSIVE)
        print(f"\nValidation Score: {validation.score:.2f}")
        if validation.issues:
            print(f"Issues: {validation.issues}")
        if validation.recommendations:
            print(f"Recommendations: {validation.recommendations}")
        
        return {
            "problem": problem,
            "result": result.to_dict(),
            "validation": validation.__dict__
        }
    
    def logical_puzzle_example(self) -> Dict[str, Any]:
        """Demonstrate logical reasoning with classic puzzles"""
        print("\n=== Logical Puzzle Example ===")
        
        puzzle = """
        You have 12 balls that look identical. One of them is either heavier or lighter
        than the others (you don't know which). You have a balance scale that can compare
        the weight of balls on each side. What is the minimum number of weighings needed
        to identify the different ball AND determine whether it's heavier or lighter?
        
        Provide the strategy for the weighings.
        """
        
        print(f"Puzzle: {puzzle}")
        
        # Use logical pattern
        result = self.patterns.apply_pattern(
            puzzle,
            problem_type=ProblemType.LOGICAL,
            custom_instructions="Think through this systematically. Consider what information each weighing provides."
        )
        
        print(f"\nReasoning Steps: {len(result.reasoning_steps)}")
        for step in result.reasoning_steps:
            print(f"  {step['step']} ({step['type']}): {step['summary']}")
        
        print(f"\nFinal Answer: {result.final_answer}")
        print(f"Confidence: {result.confidence_score:.2f}")
        
        return {
            "puzzle": puzzle,
            "result": result.to_dict()
        }
    
    def creative_problem_solving_example(self) -> Dict[str, Any]:
        """Demonstrate creative problem solving"""
        print("\n=== Creative Problem Solving Example ===")
        
        challenge = """
        Design an innovative solution to reduce food waste in restaurants while
        also addressing food insecurity in the community. The solution should be
        economically viable for restaurants and have measurable social impact.
        Consider technological, operational, and partnership approaches.
        """
        
        print(f"Challenge: {challenge}")
        
        # Use creative pattern
        result = self.patterns.apply_pattern(
            challenge,
            problem_type=ProblemType.CREATIVE,
            custom_instructions="Explore multiple innovative approaches. Consider both technological and social solutions."
        )
        
        print(f"\nReasoning Steps: {len(result.reasoning_steps)}")
        for step in result.reasoning_steps:
            print(f"  {step['step']}: {step['summary']}")
        
        print(f"\nFinal Answer: {result.final_answer}")
        print(f"Processing Time: {result.processing_time:.2f}s")
        
        return {
            "challenge": challenge,
            "result": result.to_dict()
        }
    
    def tool_integration_example(self) -> Dict[str, Any]:
        """Demonstrate tool integration with reasoning"""
        print("\n=== Tool Integration Example ===")
        
        task = """
        I'm planning a business trip to Paris next month. I need to:
        1. Calculate the total cost if flights are $800, hotel is $150/night for 4 nights,
           meals are estimated at $60/day, and miscellaneous expenses are $200
        2. Check what the weather is typically like in Paris
        3. Research current business climate and economic conditions in France
        
        Provide a comprehensive analysis for trip planning.
        """
        
        print(f"Task: {task}")
        
        # Define tools
        tools = [
            {
                "name": "calculator",
                "description": "Perform mathematical calculations",
                "input_schema": {
                    "type": "object",
                    "properties": {
                        "expression": {"type": "string", "description": "Mathematical expression"}
                    },
                    "required": ["expression"]
                }
            },
            {
                "name": "weather",
                "description": "Get weather information for a location",
                "input_schema": {
                    "type": "object",
                    "properties": {
                        "location": {"type": "string", "description": "Location name"}
                    },
                    "required": ["location"]
                }
            },
            {
                "name": "research",
                "description": "Research information on a topic",
                "input_schema": {
                    "type": "object",
                    "properties": {
                        "topic": {"type": "string", "description": "Research topic"}
                    },
                    "required": ["topic"]
                }
            }
        ]
        
        # Execute with tools
        result = self.tool_thinking.think_and_use_tools(
            task,
            tools,
            custom_instructions="Use tools systematically to gather all required information."
        )
        
        print(f"\nTool Calls Made: {len(result.tool_calls)}")
        for i, call in enumerate(result.tool_calls):
            print(f"  {i+1}. {call.name}: {call.input_data}")
        
        print(f"\nTool Results:")
        for i, tool_result in enumerate(result.tool_results):
            success = "✓" if tool_result.success else "✗"
            print(f"  {i+1}. {success} {tool_result.interpretation}")
        
        print(f"\nFinal Analysis: {result.final_answer}")
        print(f"Tool Success Rate: {result.tool_success_rate:.2f}")
        
        # Analyze tool usage
        usage_analysis = self.tool_thinking.analyze_tool_usage(result)
        print(f"\nTool Usage Analysis: {usage_analysis['tool_statistics']}")
        
        return {
            "task": task,
            "result": result.to_dict(),
            "usage_analysis": usage_analysis
        }
    
    def complex_multi_step_example(self) -> Dict[str, Any]:
        """Demonstrate complex multi-step reasoning"""
        print("\n=== Complex Multi-Step Analysis Example ===")
        
        scenario = """
        A tech startup is considering whether to pivot their business model.
        
        Current situation:
        - They have a mobile app with 50,000 users
        - Monthly revenue is $25,000 (mostly from in-app purchases)
        - Monthly costs are $35,000 (including $20,000 in salaries)
        - They have $300,000 in the bank
        - User growth has slowed from 30% monthly to 5% monthly
        
        Pivot option:
        - Shift to B2B SaaS model targeting enterprises
        - Estimated development cost: $150,000
        - Projected time to market: 6 months
        - Estimated monthly revenue potential: $80,000 after 12 months
        - Would require hiring 2 enterprise sales people ($120,000 total annual cost)
        
        Should they pivot? Provide a comprehensive analysis considering financial,
        strategic, and risk factors.
        """
        
        print(f"Scenario: {scenario}")
        
        # First, decompose the problem
        decomposition = self.utils.decompose_problem(scenario, max_steps=8)
        
        print(f"\nProblem Decomposition:")
        print(f"Complexity: {decomposition.total_complexity.value}")
        print(f"Steps: {len(decomposition.steps)}")
        for step in decomposition.steps:
            print(f"  {step.step_id}: {step.description} (effort: {step.estimated_effort})")
        
        # Apply comprehensive reasoning
        result = self.thinking.think_and_respond(
            scenario,
            custom_instructions="""
            Analyze this systematically:
            1. Evaluate the current financial trajectory
            2. Assess the pivot opportunity
            3. Calculate financial projections for both paths
            4. Consider risks and mitigation strategies
            5. Make a recommendation with reasoning
            """
        )
        
        print(f"\nReasoning Process:")
        for step in result.reasoning_steps:
            print(f"  {step['step']} ({step['type']}): {step['summary']}")
        
        print(f"\nRecommendation: {result.final_answer}")
        print(f"Confidence: {result.confidence_score:.2f}")
        
        # Validate the comprehensive analysis
        validation = self.utils.validate_reasoning(result, ValidationLevel.COMPREHENSIVE)
        print(f"\nValidation Results:")
        print(f"  Score: {validation.score:.2f}")
        print(f"  Passed: {validation.passed}")
        if validation.recommendations:
            print(f"  Recommendations: {validation.recommendations}")
        
        return {
            "scenario": scenario,
            "decomposition": {
                "steps": [
                    {
                        "id": step.step_id,
                        "description": step.description,
                        "effort": step.estimated_effort
                    }
                    for step in decomposition.steps
                ],
                "complexity": decomposition.total_complexity.value
            },
            "result": result.to_dict(),
            "validation": validation.__dict__
        }
    
    def pattern_comparison_example(self) -> Dict[str, Any]:
        """Demonstrate comparing different reasoning patterns"""
        print("\n=== Pattern Comparison Example ===")
        
        ambiguous_problem = """
        How can we make cities more sustainable while ensuring economic growth?
        """
        
        print(f"Ambiguous Problem: {ambiguous_problem}")
        
        # Try different patterns
        patterns_to_test = [
            ProblemType.ANALYTICAL,
            ProblemType.CREATIVE,
            ProblemType.LOGICAL
        ]
        
        results = self.patterns.compare_patterns(ambiguous_problem, patterns_to_test)
        
        print(f"\nPattern Comparison Results:")
        for pattern_type, result in results.items():
            print(f"\n{pattern_type.value.title()} Pattern:")
            print(f"  Steps: {len(result.reasoning_steps)}")
            print(f"  Confidence: {result.confidence_score:.2f}")
            print(f"  Processing Time: {result.processing_time:.2f}s")
            print(f"  Answer Preview: {result.final_answer[:150]}...")
        
        # Compare approaches
        comparison = self.utils.compare_reasoning_approaches(results)
        
        print(f"\nBest Approaches:")
        for metric, best in comparison['best_approach'].items():
            print(f"  {metric}: {best['approach'].value} ({best['value']:.2f})")
        
        return {
            "problem": ambiguous_problem,
            "results": {k.value: v.to_dict() for k, v in results.items()},
            "comparison": comparison
        }
    
    def run_all_examples(self) -> Dict[str, Any]:
        """Run all examples and return comprehensive results"""
        print("=== Extended Thinking Comprehensive Examples ===")
        
        all_results = {}
        
        try:
            all_results['mathematical'] = self.mathematical_reasoning_example()
        except Exception as e:
            print(f"Mathematical example failed: {e}")
            all_results['mathematical'] = {"error": str(e)}
        
        try:
            all_results['logical'] = self.logical_puzzle_example()
        except Exception as e:
            print(f"Logical example failed: {e}")
            all_results['logical'] = {"error": str(e)}
        
        try:
            all_results['creative'] = self.creative_problem_solving_example()
        except Exception as e:
            print(f"Creative example failed: {e}")
            all_results['creative'] = {"error": str(e)}
        
        try:
            all_results['tool_integration'] = self.tool_integration_example()
        except Exception as e:
            print(f"Tool integration example failed: {e}")
            all_results['tool_integration'] = {"error": str(e)}
        
        try:
            all_results['complex_analysis'] = self.complex_multi_step_example()
        except Exception as e:
            print(f"Complex analysis example failed: {e}")
            all_results['complex_analysis'] = {"error": str(e)}
        
        try:
            all_results['pattern_comparison'] = self.pattern_comparison_example()
        except Exception as e:
            print(f"Pattern comparison example failed: {e}")
            all_results['pattern_comparison'] = {"error": str(e)}
        
        print(f"\n=== Summary ===")
        print(f"Examples completed: {len([r for r in all_results.values() if 'error' not in r])}")
        print(f"Examples failed: {len([r for r in all_results.values() if 'error' in r])}")
        
        return all_results


def demonstrate_examples():
    """Main demonstration function"""
    examples = ExtendedThinkingExamples()
    
    print("Extended Thinking Examples - Demonstrating Advanced Reasoning Capabilities")
    print("=" * 80)
    
    # Run a subset of examples for demonstration
    try:
        # Mathematical reasoning
        math_result = examples.mathematical_reasoning_example()
        
        # Creative problem solving
        creative_result = examples.creative_problem_solving_example()
        
        print("\n" + "=" * 80)
        print("Examples completed successfully!")
        
    except Exception as e:
        print(f"Demonstration failed: {e}")
        print("Note: These examples require a valid Anthropic API key")


if __name__ == "__main__":
    demonstrate_examples()