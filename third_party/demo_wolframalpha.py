"""
WolframAlpha Integration Demo

A comprehensive demonstration of the WolframAlpha integration capabilities
including natural language processing, mathematical computations, visualizations,
and educational step-by-step solutions.

This demo showcases all major features using the mock API for easy testing.

Author: Anthropic Cookbook Implementation
License: MIT
"""

import asyncio
import json
import time
from datetime import datetime
from typing import List, Dict, Any

# Import the WolframAlpha integration
from wolframalpha_integration import (
    WolframAlphaClient,
    format_result_for_display,
    extract_mathematical_steps,
    create_mathematical_visualization
)


class WolframAlphaDemo:
    """Comprehensive demo of WolframAlpha integration features"""
    
    def __init__(self):
        """Initialize demo with mock API client"""
        self.client = WolframAlphaClient(use_mock=True)
        self.demo_results = []
    
    def print_section_header(self, title: str):
        """Print formatted section header"""
        print("\n" + "="*80)
        print(f" {title}")
        print("="*80)
    
    def print_subsection(self, title: str):
        """Print formatted subsection header"""
        print(f"\n--- {title} ---")
    
    async def demo_basic_queries(self):
        """Demonstrate basic query functionality"""
        self.print_section_header("BASIC QUERY FUNCTIONALITY")
        
        basic_queries = [
            "2 + 2 * 3",
            "What is the square root of 144?",
            "Convert 100 fahrenheit to celsius",
            "What is pi to 10 decimal places?"
        ]
        
        for query in basic_queries:
            self.print_subsection(f"Query: {query}")
            result = await self.client.query(query)
            
            if result.success:
                print(f"Primary Result: {result.get_primary_result()}")
                print(f"Query Time: {result.query_time:.3f}s")
                if result.related_queries:
                    print(f"Related: {', '.join(result.related_queries[:3])}")
            else:
                print(f"Error: {result.error_message}")
    
    async def demo_mathematical_operations(self):
        """Demonstrate mathematical computation capabilities"""
        self.print_section_header("MATHEMATICAL OPERATIONS")
        
        # Integration
        self.print_subsection("Integration")
        integral_result = await self.client.integrate("x^2 + 3x")
        print(f"∫(x² + 3x) dx = {integral_result.get_primary_result()}")
        
        steps = integral_result.get_step_by_step()
        if steps:
            print("Step-by-step solution:")
            for i, step in enumerate(steps, 1):
                print(f"  {i}. {step}")
        
        # Differentiation
        self.print_subsection("Differentiation")
        derivative_result = await self.client.differentiate("x^3 + 2x^2 + x")
        print(f"d/dx(x³ + 2x² + x) = {derivative_result.get_primary_result()}")
        
        # Equation Solving
        self.print_subsection("Equation Solving")
        solve_result = await self.client.solve("x^2 + 5x + 6 = 0")
        print(f"Solution to x² + 5x + 6 = 0: {solve_result.get_primary_result()}")
        
        # Show mathematical steps if available
        math_steps = extract_mathematical_steps(solve_result)
        if math_steps:
            print("Detailed steps:")
            for step in math_steps:
                print(f"  Step {step['step_number']}: {step['description']}")
    
    async def demo_plotting_and_visualization(self):
        """Demonstrate plotting and visualization features"""
        self.print_section_header("PLOTTING AND VISUALIZATION")
        
        plot_queries = [
            "plot x^2 from -5 to 5",
            "graph sin(x) + cos(x)",
            "3D plot of x^2 + y^2"
        ]
        
        for query in plot_queries:
            self.print_subsection(f"Plot: {query}")
            result = await self.client.plot(query)
            
            plots = result.get_plots()
            if plots:
                print(f"Plot generated: {len(plots)} image(s)")
                for i, plot_url in enumerate(plots, 1):
                    print(f"  Plot {i}: {plot_url}")
            else:
                print("No plots generated")
            
            # Demonstrate local visualization creation
            if "x^2" in query:
                local_plot = create_mathematical_visualization("x**2", "x", (-5, 5))
                if local_plot:
                    print("  Local matplotlib visualization created")
                else:
                    print("  Local visualization not available (requires matplotlib)")
    
    async def demo_unit_conversions(self):
        """Demonstrate unit conversion capabilities"""
        self.print_section_header("UNIT CONVERSIONS")
        
        conversions = [
            ("100", "celsius", "fahrenheit"),
            ("1", "mile", "kilometers"),
            ("10", "pounds", "kilograms"),
            ("1", "gallon", "liters")
        ]
        
        for value, from_unit, to_unit in conversions:
            self.print_subsection(f"Convert {value} {from_unit} to {to_unit}")
            result = await self.client.convert(value, from_unit, to_unit)
            
            if result.success:
                print(f"Result: {result.get_primary_result()}")
                
                # Show additional information if available
                for pod in result.pods:
                    if "comparison" in pod.get("title", "").lower():
                        print(f"Context: {pod.get('plaintext', '')}")
            else:
                print(f"Conversion failed: {result.error_message}")
    
    async def demo_natural_language_processing(self):
        """Demonstrate natural language query processing"""
        self.print_section_header("NATURAL LANGUAGE PROCESSING")
        
        natural_queries = [
            "What is the integral of x squared plus three x?",
            "How do you solve x squared equals nine?",
            "Show me a graph of sine x from negative pi to pi",
            "Convert fifty miles per hour to kilometers per hour",
            "What is the derivative of e to the x?"
        ]
        
        for query in natural_queries:
            self.print_subsection(f"Natural Language: {query}")
            
            # Parse with NLP processor first
            parsed_query = self.client.nlp.parse_query(query)
            print(f"Detected Type: {parsed_query.query_type}")
            print(f"Processed Text: {parsed_query.input_text}")
            if parsed_query.assumptions:
                print(f"Assumptions: {', '.join(parsed_query.assumptions)}")
            
            # Execute query
            result = await self.client.query(query)
            if result.success:
                print(f"Result: {result.get_primary_result()}")
                
                # Show related suggestions
                if result.related_queries:
                    print(f"Try next: {result.related_queries[0]}")
    
    async def demo_educational_features(self):
        """Demonstrate educational and step-by-step features"""
        self.print_section_header("EDUCATIONAL FEATURES")
        
        educational_queries = [
            ("solve x^2 - 4 = 0", "Quadratic Equation"),
            ("integrate sin(x) cos(x) dx", "Integration by Substitution"),
            ("factor x^2 + 7x + 12", "Polynomial Factoring"),
            ("simplify (x^2 - 9)/(x - 3)", "Algebraic Simplification")
        ]
        
        for query, topic in educational_queries:
            self.print_subsection(f"{topic}: {query}")
            
            result = await self.client.query(query, include_steps=True)
            
            if result.success:
                # Format for educational display
                formatted = format_result_for_display(result)
                print(formatted)
            else:
                print(f"Query failed: {result.error_message}")
    
    async def demo_caching_and_performance(self):
        """Demonstrate caching and performance features"""
        self.print_section_header("CACHING AND PERFORMANCE")
        
        # Test caching with repeated queries
        test_query = "integrate x^2"
        
        self.print_subsection("First Query (No Cache)")
        start_time = time.time()
        result1 = await self.client.query(test_query)
        first_time = time.time() - start_time
        print(f"Query Time: {first_time:.3f}s")
        print(f"Cache Hit: {result1.cache_hit}")
        
        self.print_subsection("Second Query (From Cache)")
        start_time = time.time()
        result2 = await self.client.query(test_query)
        second_time = time.time() - start_time
        print(f"Query Time: {second_time:.3f}s")
        print(f"Cache Hit: {result2.cache_hit}")
        
        # Performance comparison
        if result2.cache_hit:
            speedup = first_time / second_time if second_time > 0 else float('inf')
            print(f"Cache Speedup: {speedup:.1f}x faster")
        
        # Show statistics
        self.print_subsection("Client Statistics")
        stats = self.client.get_stats()
        for key, value in stats.items():
            if isinstance(value, float):
                print(f"{key}: {value:.3f}")
            else:
                print(f"{key}: {value}")
    
    async def demo_advanced_features(self):
        """Demonstrate advanced features and customization"""
        self.print_section_header("ADVANCED FEATURES")
        
        # Query with custom parameters
        self.print_subsection("Custom Query Parameters")
        from wolframalpha_integration import WolframQuery
        
        custom_query = WolframQuery(
            input_text="solve x^2 + 3x + 2 = 0",
            query_type="solve",
            assumptions=["x is real"],
            include_pod_ids=["Result", "StepByStep"],
            format="plaintext",
            timeout=30
        )
        
        result = await self.client.api.query(custom_query)
        print(f"Custom query result: {result.get_primary_result()}")
        print(f"Assumptions used: {len(result.assumptions)}")
        
        # Batch processing demonstration
        self.print_subsection("Batch Processing")
        batch_queries = [
            "2^8",
            "sqrt(256)", 
            "log(256, 2)",
            "256^(1/8)"
        ]
        
        batch_results = []
        start_time = time.time()
        
        for query in batch_queries:
            result = await self.client.query(query)
            batch_results.append((query, result.get_primary_result()))
        
        batch_time = time.time() - start_time
        print(f"Processed {len(batch_queries)} queries in {batch_time:.3f}s")
        
        for query, result in batch_results:
            print(f"  {query} = {result}")
    
    async def demo_error_handling(self):
        """Demonstrate error handling and edge cases"""
        self.print_section_header("ERROR HANDLING")
        
        # Test various error conditions
        error_cases = [
            ("", "Empty Query"),
            ("undefined_function(x)", "Invalid Function"),
            ("solve unsolvable equation", "Complex Query"),
        ]
        
        for query, description in error_cases:
            self.print_subsection(f"{description}: '{query}'")
            
            try:
                if query == "":
                    # This should raise ValueError
                    from wolframalpha_integration import WolframQuery
                    WolframQuery(query)
                else:
                    result = await self.client.query(query)
                    print(f"Success: {result.success}")
                    if not result.success:
                        print(f"Error: {result.error_message}")
                    else:
                        print(f"Result: {result.get_primary_result()}")
                        
            except Exception as e:
                print(f"Exception caught: {type(e).__name__}: {e}")
    
    def demo_query_history(self):
        """Demonstrate query history functionality"""
        self.print_section_header("QUERY HISTORY")
        
        history = self.client.get_history(limit=10)
        
        if history:
            print(f"Recent queries ({len(history)} shown):")
            for i, entry in enumerate(history, 1):
                status = "✓" if entry["success"] else "✗"
                print(f"{i:2d}. {status} {entry['query']} ({entry['query_time']:.3f}s)")
        else:
            print("No query history available")
    
    async def demo_integration_examples(self):
        """Demonstrate practical integration examples"""
        self.print_section_header("INTEGRATION EXAMPLES")
        
        # Educational assistant example
        self.print_subsection("Educational Assistant")
        student_question = "I need help with calculus. How do I find the area under y = x^2 from 0 to 3?"
        
        # Break down the problem
        integral_result = await self.client.integrate("x^2", "x")
        definite_result = await self.client.query("integrate x^2 from 0 to 3")
        plot_result = await self.client.plot("x^2 from 0 to 3")
        
        print("Student Question:", student_question)
        print("Steps to solve:")
        print("1. Find the indefinite integral:", integral_result.get_primary_result())
        print("2. Evaluate the definite integral:", definite_result.get_primary_result())
        print("3. Visualize the area:", "Plot available" if plot_result.get_plots() else "No plot")
        
        # Scientific computing example
        self.print_subsection("Scientific Computing")
        science_queries = [
            "speed of light in vacuum",
            "Planck constant",
            "convert 1 eV to joules",
            "mass of electron"
        ]
        
        print("Physical constants and conversions:")
        for query in science_queries:
            result = await self.client.query(query)
            print(f"  {query}: {result.get_primary_result()}")
    
    async def run_full_demo(self):
        """Run the complete demonstration"""
        print("WolframAlpha Integration - Comprehensive Demo")
        print("=" * 80)
        print(f"Demo started at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        
        # Run all demo sections
        demo_sections = [
            self.demo_basic_queries,
            self.demo_mathematical_operations,
            self.demo_plotting_and_visualization,
            self.demo_unit_conversions,
            self.demo_natural_language_processing,
            self.demo_educational_features,
            self.demo_caching_and_performance,
            self.demo_advanced_features,
            self.demo_error_handling,
            self.demo_integration_examples
        ]
        
        for demo_section in demo_sections:
            try:
                await demo_section()
                await asyncio.sleep(0.5)  # Brief pause between sections
            except Exception as e:
                print(f"\nError in demo section: {e}")
        
        # Show final statistics and history
        self.demo_query_history()
        
        self.print_section_header("DEMO COMPLETE")
        final_stats = self.client.get_stats()
        print(f"Total Queries Executed: {final_stats['total_queries']}")
        print(f"Success Rate: {final_stats['success_rate']:.1f}%")
        print(f"Cache Hit Rate: {final_stats['cache_hit_rate']:.1f}%")
        print(f"Average Response Time: {final_stats['average_response_time']:.3f}s")
        
        print(f"\nDemo completed at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")


async def quick_demo():
    """Quick demonstration of key features"""
    print("WolframAlpha Integration - Quick Demo")
    print("=" * 50)
    
    client = WolframAlphaClient(use_mock=True)
    
    # Quick test of major features
    test_cases = [
        ("Basic Math", "2^10 + sqrt(144)"),
        ("Calculus", "integrate x^2 + 3x"),
        ("Algebra", "solve x^2 + 5x + 6 = 0"),
        ("Conversion", "100 fahrenheit to celsius"),
        ("Plotting", "plot sin(x) from -pi to pi")
    ]
    
    for category, query in test_cases:
        print(f"\n{category}: {query}")
        result = await client.query(query)
        
        if result.success:
            print(f"  Result: {result.get_primary_result()}")
            print(f"  Time: {result.query_time:.3f}s")
        else:
            print(f"  Error: {result.error_message}")
    
    # Show final stats
    stats = client.get_stats()
    print(f"\nQuick Demo Stats:")
    print(f"  Queries: {stats['total_queries']}")
    print(f"  Success Rate: {stats['success_rate']:.1f}%")


def main():
    """Main demo entry point"""
    import sys
    
    if len(sys.argv) > 1 and sys.argv[1] == "--quick":
        # Quick demo
        asyncio.run(quick_demo())
    else:
        # Full comprehensive demo
        demo = WolframAlphaDemo()
        asyncio.run(demo.run_full_demo())


if __name__ == "__main__":
    main()