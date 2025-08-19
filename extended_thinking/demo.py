"""
Extended Thinking Demonstration Script

This script provides comprehensive demonstrations of extended thinking capabilities
with real-world scenarios, showcasing advanced reasoning patterns and tool integration.
"""

import os
import json
import time
from typing import Dict, List, Any, Optional

from .core import ExtendedThinking
from .patterns import ThinkingPatterns, ProblemType
from .tool_integration import ExtendedThinkingWithTools
from .utils import ReasoningUtils, ValidationLevel
from .examples import ExtendedThinkingExamples


class ExtendedThinkingDemo:
    """
    Interactive demonstration of extended thinking capabilities.
    
    This class provides a comprehensive showcase of advanced reasoning
    patterns, tool integration, and real-world problem solving.
    """
    
    def __init__(self, api_key: Optional[str] = None):
        """Initialize demonstration components"""
        self.api_key = api_key or os.getenv("ANTHROPIC_API_KEY")
        
        if not self.api_key:
            print("⚠️  Warning: No API key provided. Running in demonstration mode only.")
            print("   Set ANTHROPIC_API_KEY environment variable for full functionality.")
        
        self.thinking = ExtendedThinking(api_key=self.api_key)
        self.patterns = ThinkingPatterns(self.thinking)
        self.tool_thinking = ExtendedThinkingWithTools(api_key=self.api_key)
        self.utils = ReasoningUtils()
        self.examples = ExtendedThinkingExamples(api_key=self.api_key)
    
    def display_header(self):
        """Display demo header"""
        print("=" * 80)
        print("🧠 EXTENDED THINKING DEMONSTRATION")
        print("Advanced Reasoning Capabilities for Claude")
        print("=" * 80)
        print()
        
        print("This demonstration showcases:")
        print("• Chain-of-thought reasoning with transparency")
        print("• Pattern-specific problem solving approaches") 
        print("• Tool integration with reasoning")
        print("• Step-by-step verification and validation")
        print("• Real-world complex problem scenarios")
        print()
    
    def demo_basic_reasoning(self):
        """Demonstrate basic extended thinking"""
        print("🔍 BASIC EXTENDED THINKING")
        print("-" * 40)
        
        problem = """
        A restaurant bill comes to $87.50 for 4 people. They want to leave a 20% tip
        and split everything equally. However, one person only had the appetizer ($12)
        and doesn't want to pay for others' meals. How should they split the bill fairly?
        """
        
        print(f"Problem: {problem.strip()}")
        print()
        
        if self.api_key:
            try:
                result = self.thinking.think_and_respond(
                    problem,
                    custom_instructions="Think through this step by step, considering fairness and different approaches."
                )
                
                self._display_reasoning_result(result)
                
            except Exception as e:
                print(f"❌ Error: {e}")
                self._show_mock_reasoning()
        else:
            self._show_mock_reasoning()
        
        print()
    
    def demo_pattern_detection(self):
        """Demonstrate automatic pattern detection"""
        print("🎯 PATTERN DETECTION & SPECIALIZED REASONING")
        print("-" * 40)
        
        test_problems = [
            ("What is the compound interest on $5000 at 8% annually for 10 years?", "Mathematical"),
            ("If all birds can fly and penguins are birds, but penguins cannot fly, what's wrong with this logic?", "Logical"),
            ("Design an innovative app that helps people reduce food waste in their homes.", "Creative"),
            ("Analyze the potential market impact of self-driving cars on the transportation industry.", "Analytical")
        ]
        
        for problem, expected_type in test_problems:
            print(f"Problem: {problem}")
            
            detected_type = self.patterns.detect_problem_type(problem)
            print(f"Detected Pattern: {detected_type.value}")
            print(f"Expected: {expected_type}")
            print(f"Match: {'✓' if detected_type.value.lower() in expected_type.lower() else '?'}")
            
            recommendations = self.patterns.get_pattern_recommendations(problem)
            print(f"Confidence: {recommendations['confidence']:.1f}")
            
            if recommendations['alternative_patterns']:
                print(f"Alternatives: {', '.join(recommendations['alternative_patterns'])}")
            
            print()
    
    def demo_mathematical_reasoning(self):
        """Demonstrate mathematical reasoning pattern"""
        print("🔢 MATHEMATICAL REASONING")
        print("-" * 40)
        
        math_problem = """
        A company is growing at a rate where their user base doubles every 18 months.
        They currently have 50,000 users. Their revenue per user is $15/month.
        
        However, as they scale, their revenue per user decreases by 5% for every 
        100,000 additional users due to pricing pressure.
        
        What will their monthly revenue be after 3 years?
        """
        
        print(f"Problem: {math_problem.strip()}")
        print()
        
        if self.api_key:
            try:
                result = self.patterns.apply_pattern(
                    math_problem,
                    problem_type=ProblemType.MATHEMATICAL
                )
                
                self._display_reasoning_result(result)
                
                # Validate the mathematical reasoning
                validation = self.utils.validate_reasoning(result, ValidationLevel.COMPREHENSIVE)
                self._display_validation_result(validation)
                
            except Exception as e:
                print(f"❌ Error: {e}")
                self._show_mock_mathematical_result()
        else:
            self._show_mock_mathematical_result()
        
        print()
    
    def demo_tool_integration(self):
        """Demonstrate tool integration with reasoning"""
        print("🛠️ TOOL INTEGRATION WITH REASONING")
        print("-" * 40)
        
        # Setup sample tools
        def calculator(expression: str) -> Dict[str, Any]:
            try:
                result = eval(expression.replace('^', '**'))
                return {"result": result, "expression": expression}
            except:
                return {"error": "Invalid expression", "expression": expression}
        
        def unit_converter(value: float, from_unit: str, to_unit: str) -> Dict[str, Any]:
            conversions = {
                ('celsius', 'fahrenheit'): lambda x: x * 9/5 + 32,
                ('fahrenheit', 'celsius'): lambda x: (x - 32) * 5/9,
                ('meters', 'feet'): lambda x: x * 3.28084,
                ('feet', 'meters'): lambda x: x / 3.28084
            }
            
            key = (from_unit.lower(), to_unit.lower())
            if key in conversions:
                result = conversions[key](value)
                return {"result": result, "from": f"{value} {from_unit}", "to": f"{result:.2f} {to_unit}"}
            else:
                return {"error": f"Conversion from {from_unit} to {to_unit} not supported"}
        
        # Register tools
        self.tool_thinking.register_tool("calculator", calculator)
        self.tool_thinking.register_tool("unit_converter", unit_converter)
        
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
                "name": "unit_converter", 
                "description": "Convert between different units",
                "input_schema": {
                    "type": "object",
                    "properties": {
                        "value": {"type": "number", "description": "Value to convert"},
                        "from_unit": {"type": "string", "description": "Source unit"},
                        "to_unit": {"type": "string", "description": "Target unit"}
                    },
                    "required": ["value", "from_unit", "to_unit"]
                }
            }
        ]
        
        task = """
        I need to calculate the energy efficiency of a heating system. 
        
        The system uses 2.5 kW of power and heats a room from 18°C to 24°C.
        The room is 4 meters by 5 meters by 3 meters high.
        
        Calculate:
        1. The room volume in cubic feet
        2. The temperature change in Fahrenheit
        3. The power consumption in BTU/hour (1 kW = 3412 BTU/hour)
        
        Then analyze if this is an efficient heating system.
        """
        
        print(f"Task: {task.strip()}")
        print()
        
        if self.api_key:
            try:
                result = self.tool_thinking.think_and_use_tools(task, tools)
                
                print(f"🔧 Tools Used: {len(result.tool_calls)}")
                for i, call in enumerate(result.tool_calls):
                    print(f"   {i+1}. {call.name}: {call.input_data}")
                
                print(f"📊 Tool Success Rate: {result.tool_success_rate:.1%}")
                print(f"⏱️ Total Tool Time: {result.total_tool_time:.2f}s")
                print()
                
                self._display_reasoning_result(result)
                
                # Analyze tool usage
                usage_analysis = self.tool_thinking.analyze_tool_usage(result)
                print("🔍 Tool Usage Analysis:")
                print(f"   Total Calls: {usage_analysis['tool_statistics']['total_calls']}")
                print(f"   Unique Tools: {usage_analysis['tool_statistics']['unique_tools']}")
                print(f"   Avg Execution Time: {usage_analysis['tool_statistics']['average_execution_time']:.3f}s")
                
                if usage_analysis['recommendations']:
                    print(f"   Recommendations: {', '.join(usage_analysis['recommendations'])}")
                
            except Exception as e:
                print(f"❌ Error: {e}")
                self._show_mock_tool_result()
        else:
            self._show_mock_tool_result()
        
        print()
    
    def demo_complex_analysis(self):
        """Demonstrate complex multi-step analysis"""
        print("🎭 COMPLEX MULTI-STEP ANALYSIS")
        print("-" * 40)
        
        complex_scenario = """
        A tech startup wants to decide between two growth strategies:
        
        Strategy A - Organic Growth:
        • Current: 10,000 users, $5 ARPU (Average Revenue Per User)
        • Growth: 15% monthly user growth, ARPU stays constant
        • Costs: $30,000/month fixed costs, $1 variable cost per user
        
        Strategy B - Aggressive Expansion:
        • Invest $500,000 in marketing over 6 months
        • Expected: 40% monthly user growth for 6 months, then 10%
        • ARPU drops to $4 due to lower-tier users
        • Costs: $50,000/month fixed costs, $1.20 variable cost per user
        
        They have $800,000 in the bank. Which strategy should they choose
        considering 18-month projections and risk factors?
        """
        
        print(f"Scenario: {complex_scenario.strip()}")
        print()
        
        # First, decompose the problem
        decomposition = self.utils.decompose_problem(complex_scenario, max_steps=6)
        
        print("📋 Problem Decomposition:")
        print(f"   Complexity: {decomposition.total_complexity.value}")
        print(f"   Estimated Effort: {decomposition.estimated_total_effort:.1f}")
        print(f"   Critical Path: {decomposition.critical_path}")
        print()
        print("   Steps:")
        for step in decomposition.steps:
            print(f"   {step.step_id}. {step.description}")
            print(f"      Effort: {step.estimated_effort}, Dependencies: {step.dependencies}")
        print()
        
        if self.api_key:
            try:
                result = self.thinking.think_and_respond(
                    complex_scenario,
                    custom_instructions="""
                    Analyze this systematically:
                    1. Calculate financial projections for both strategies
                    2. Assess risks and assumptions
                    3. Consider qualitative factors
                    4. Make a recommendation with reasoning
                    """
                )
                
                self._display_reasoning_result(result)
                
                # Comprehensive validation
                validation = self.utils.validate_reasoning(result, ValidationLevel.COMPREHENSIVE)
                self._display_validation_result(validation)
                
            except Exception as e:
                print(f"❌ Error: {e}")
                self._show_mock_complex_result()
        else:
            self._show_mock_complex_result()
        
        print()
    
    def demo_pattern_comparison(self):
        """Demonstrate comparing different reasoning patterns"""
        print("⚖️ PATTERN COMPARISON")
        print("-" * 40)
        
        ambiguous_problem = """
        How can we address the global water crisis while promoting economic development
        in developing countries?
        """
        
        print(f"Ambiguous Problem: {ambiguous_problem.strip()}")
        print()
        
        print("🔍 Testing Multiple Patterns:")
        
        patterns_to_test = [ProblemType.ANALYTICAL, ProblemType.CREATIVE, ProblemType.LOGICAL]
        
        if self.api_key:
            try:
                results = self.patterns.compare_patterns(ambiguous_problem, patterns_to_test)
                
                for pattern_type, result in results.items():
                    print(f"\n📊 {pattern_type.value.title()} Pattern:")
                    print(f"   Reasoning Steps: {len(result.reasoning_steps)}")
                    print(f"   Confidence: {result.confidence_score:.2f}")
                    print(f"   Processing Time: {result.processing_time:.2f}s")
                    print(f"   Verification Passed: {result.verification_passed}")
                    print(f"   Preview: {result.final_answer[:100]}...")
                
                # Compare approaches
                comparison = self.utils.compare_reasoning_approaches(results)
                
                print(f"\n🏆 Best Approaches:")
                for metric, best in comparison['best_approach'].items():
                    print(f"   {metric}: {best['approach'].value} ({best['value']:.2f})")
                
            except Exception as e:
                print(f"❌ Error: {e}")
                self._show_mock_comparison()
        else:
            self._show_mock_comparison()
        
        print()
    
    def demo_real_world_scenarios(self):
        """Demonstrate real-world reasoning scenarios"""
        print("🌍 REAL-WORLD SCENARIOS")
        print("-" * 40)
        
        scenarios = [
            {
                "title": "Business Decision",
                "problem": "Should a small restaurant switch to a delivery-only model post-pandemic?",
                "type": ProblemType.ANALYTICAL
            },
            {
                "title": "Technical Challenge",
                "problem": "Design a system to reduce server costs by 40% while maintaining performance.",
                "type": ProblemType.CREATIVE
            },
            {
                "title": "Ethical Dilemma",
                "problem": "A company discovers their AI hiring tool has gender bias. How should they respond?",
                "type": ProblemType.LOGICAL
            }
        ]
        
        for i, scenario in enumerate(scenarios, 1):
            print(f"{i}. {scenario['title']}")
            print(f"   Problem: {scenario['problem']}")
            print(f"   Recommended Pattern: {scenario['type'].value}")
            
            if self.api_key:
                try:
                    result = self.patterns.apply_pattern(
                        scenario['problem'],
                        problem_type=scenario['type']
                    )
                    
                    print(f"   Reasoning Steps: {len(result.reasoning_steps)}")
                    print(f"   Confidence: {result.confidence_score:.2f}")
                    print(f"   Solution Preview: {result.final_answer[:80]}...")
                    
                except Exception as e:
                    print(f"   ❌ Error: {e}")
            else:
                print(f"   💡 Mock analysis would apply {scenario['type'].value} pattern")
            
            print()
    
    def _display_reasoning_result(self, result):
        """Display a reasoning result"""
        print("🧠 Reasoning Process:")
        for step in result.reasoning_steps:
            confidence_emoji = "🟢" if step.get('confidence', 0.5) > 0.7 else "🟡" if step.get('confidence', 0.5) > 0.5 else "🔴"
            print(f"   {step['step']}. [{step['type']}] {confidence_emoji} {step['summary']}")
        
        print(f"\n✅ Final Answer:")
        print(f"   {result.final_answer}")
        
        print(f"\n📊 Metrics:")
        print(f"   Confidence: {result.confidence_score:.2f}")
        print(f"   Thinking Tokens: {result.total_thinking_tokens}")
        print(f"   Processing Time: {result.processing_time:.2f}s")
        print(f"   Verification: {'✓' if result.verification_passed else '✗'}")
    
    def _display_validation_result(self, validation):
        """Display validation results"""
        print(f"\n🔍 Validation Results:")
        print(f"   Score: {validation.score:.2f}")
        print(f"   Passed: {'✓' if validation.passed else '✗'}")
        
        if validation.issues:
            print(f"   Issues: {', '.join(validation.issues)}")
        
        if validation.recommendations:
            print(f"   Recommendations: {', '.join(validation.recommendations)}")
    
    def _show_mock_reasoning(self):
        """Show mock reasoning for demo purposes"""
        print("🧠 Mock Reasoning Process:")
        print("   1. [analysis] 🟢 Calculate base bill split: $87.50 ÷ 4 = $21.88 per person")
        print("   2. [analysis] 🟢 Add 20% tip: $87.50 × 0.20 = $17.50 tip")
        print("   3. [analysis] 🟡 Consider fair split options for appetizer-only person")
        print("   4. [conclusion] 🟢 Recommend proportional payment based on individual orders")
        
        print(f"\n✅ Mock Final Answer:")
        print("   The fairest approach is proportional payment. The person with only the appetizer")
        print("   should pay their $12 appetizer + proportional tip ($12/$87.50 × $17.50 = $2.40)")
        print("   = $14.40 total. The other three split the remaining $90.60 = $30.20 each.")
        
        print(f"\n📊 Mock Metrics:")
        print(f"   Confidence: 0.85")
        print(f"   Thinking Tokens: 150")
        print(f"   Processing Time: 2.3s")
        print(f"   Verification: ✓")
    
    def _show_mock_mathematical_result(self):
        """Show mock mathematical reasoning result"""
        print("🧠 Mock Mathematical Reasoning:")
        print("   1. [analysis] 🟢 Current users: 50,000, Revenue/user: $15/month")
        print("   2. [calculation] 🟢 User growth: doubles every 18 months = 41.4% annual growth")
        print("   3. [calculation] 🟡 After 3 years: 50,000 × (1.414)^3 = 141,421 users")
        print("   4. [calculation] 🟢 Revenue per user adjustment for scale")
        print("   5. [conclusion] 🟢 Final monthly revenue calculation")
        
        print(f"\n✅ Mock Answer: Expected monthly revenue after 3 years: ~$1.7M")
        print(f"\n🔍 Mock Validation: Score 0.92, Mathematical reasoning verified")
    
    def _show_mock_tool_result(self):
        """Show mock tool integration result"""
        print("🔧 Mock Tools Used:")
        print("   1. calculator: Room volume = 4 × 5 × 3 = 60 cubic meters")
        print("   2. unit_converter: 60 m³ = 2,119 cubic feet")
        print("   3. unit_converter: 6°C difference = 10.8°F")
        print("   4. calculator: 2.5 kW = 8,530 BTU/hour")
        
        print(f"\n📊 Mock Tool Success Rate: 100%")
        print(f"\n✅ Mock Analysis: Moderately efficient system for room size")
    
    def _show_mock_complex_result(self):
        """Show mock complex analysis result"""
        print("🧠 Mock Complex Analysis:")
        print("   Strategy A 18-month projection: Break-even month 8, $2.1M total revenue")
        print("   Strategy B 18-month projection: Break-even month 12, $3.8M total revenue")
        print("   Risk analysis: Strategy B higher risk but higher reward")
        print("   Recommendation: Strategy B if risk tolerance allows, Strategy A for conservative approach")
    
    def _show_mock_comparison(self):
        """Show mock pattern comparison"""
        print("📊 Mock Pattern Comparison:")
        print("   Analytical: Systematic evaluation, 8 steps, confidence 0.82")
        print("   Creative: Innovation focus, 6 steps, confidence 0.75")
        print("   Logical: Structured reasoning, 7 steps, confidence 0.88")
        print("🏆 Best for confidence: Logical pattern")
    
    def interactive_demo(self):
        """Run interactive demonstration"""
        self.display_header()
        
        demos = [
            ("Basic Extended Thinking", self.demo_basic_reasoning),
            ("Pattern Detection", self.demo_pattern_detection),
            ("Mathematical Reasoning", self.demo_mathematical_reasoning),
            ("Tool Integration", self.demo_tool_integration),
            ("Complex Analysis", self.demo_complex_analysis),
            ("Pattern Comparison", self.demo_pattern_comparison),
            ("Real-World Scenarios", self.demo_real_world_scenarios)
        ]
        
        print("🎯 Select a demonstration:")
        for i, (name, _) in enumerate(demos, 1):
            print(f"   {i}. {name}")
        print(f"   {len(demos) + 1}. Run All Demonstrations")
        print("   0. Exit")
        print()
        
        while True:
            try:
                choice = input("Enter your choice (0-8): ").strip()
                
                if choice == "0":
                    print("👋 Thank you for exploring Extended Thinking!")
                    break
                elif choice == str(len(demos) + 1):
                    print("\n🚀 Running All Demonstrations...")
                    print()
                    for name, demo_func in demos:
                        print(f"Starting: {name}")
                        demo_func()
                        time.sleep(1)  # Brief pause between demos
                    break
                elif choice.isdigit() and 1 <= int(choice) <= len(demos):
                    demo_index = int(choice) - 1
                    name, demo_func = demos[demo_index]
                    print(f"\n🚀 Running: {name}")
                    print()
                    demo_func()
                    
                    # Ask if user wants to continue
                    continue_choice = input("\nPress Enter to return to menu, or 'q' to quit: ").strip()
                    if continue_choice.lower() == 'q':
                        break
                    print()
                else:
                    print("❌ Invalid choice. Please try again.")
                    
            except KeyboardInterrupt:
                print("\n\n👋 Demonstration interrupted. Goodbye!")
                break
            except Exception as e:
                print(f"❌ Error: {e}")
                print("Returning to menu...")
                print()


def main():
    """Main demonstration function"""
    # Check for API key
    api_key = os.getenv("ANTHROPIC_API_KEY")
    
    if not api_key:
        print("⚠️  No ANTHROPIC_API_KEY found in environment variables.")
        print("   You can still run the demo to see the structure and mock results.")
        print("   For full functionality, set your API key:")
        print("   export ANTHROPIC_API_KEY='your-api-key-here'")
        print()
        
        proceed = input("Continue with demo mode? (y/n): ").strip().lower()
        if proceed != 'y':
            print("Exiting...")
            return
    
    # Create and run demo
    demo = ExtendedThinkingDemo(api_key)
    demo.interactive_demo()


if __name__ == "__main__":
    main()