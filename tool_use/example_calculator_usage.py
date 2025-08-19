#!/usr/bin/env python3
"""
Example usage of the Calculator Tool with Claude
"""

import os
from calculator_tool import ClaudeCalculatorTool, SafeCalculator


def demo_standalone_calculator():
    """Demonstrate standalone calculator usage without Claude"""
    print("\n" + "="*60)
    print("Standalone Calculator Demo")
    print("="*60)
    
    calculator = SafeCalculator()
    
    # Example calculations
    examples = [
        "2 + 2",
        "(10 + 5) * 3",
        "100 / 4",
        "2 ** 10",
        "17 % 5",
        "3.14159 * (5 ** 2)",
        "((8 + 2) * (6 - 1)) / 10",
        "10 / 0",  # This will error
    ]
    
    for expr in examples:
        result = calculator.calculate(expr)
        if result.error:
            print(f"❌ {expr} = ERROR: {result.error}")
        else:
            print(f"✅ {expr} = {result.result}")
    
    print(f"\nTotal calculations in history: {len(calculator.get_history())}")


def demo_claude_integration():
    """Demonstrate Claude integration with calculator tool"""
    
    # Check for API key
    if not os.getenv("ANTHROPIC_API_KEY"):
        print("\n⚠️  Warning: ANTHROPIC_API_KEY not set")
        print("Set your API key to enable Claude integration:")
        print("  export ANTHROPIC_API_KEY='your-api-key-here'")
        return
    
    print("\n" + "="*60)
    print("Claude Calculator Integration Demo")
    print("="*60)
    
    try:
        # Initialize the tool
        tool = ClaudeCalculatorTool()
        
        # Example questions for Claude
        questions = [
            "What is 1234 multiplied by 5678?",
            "Can you calculate (100 - 37) * 12 + 89?",
            "What's 2 to the power of 16?",
            "Calculate the sum of 1/2 + 1/3 + 1/4",
            "If I have 1000 dollars and spend 37%, how much do I have left?",
        ]
        
        for question in questions:
            print(f"\n{'='*60}")
            print(f"Question: {question}")
            print('='*60)
            response = tool.chat(question, verbose=True)
            print(f"\nAnswer: {response}\n")
        
        # Show calculation history
        print("\n" + "="*60)
        print("Calculation History from This Session")
        print("="*60)
        
        for i, calc in enumerate(tool.calculator.get_history(), 1):
            if calc.error:
                print(f"{i}. {calc.expression} = ERROR")
            else:
                print(f"{i}. {calc.expression} = {calc.result}")
                
    except Exception as e:
        print(f"\n❌ Error: {e}")
        print("Make sure your ANTHROPIC_API_KEY is valid")


def demo_batch_processing():
    """Demonstrate batch calculation processing"""
    print("\n" + "="*60)
    print("Batch Processing Demo")
    print("="*60)
    
    calculator = SafeCalculator()
    
    # Batch of expressions to calculate
    batch_expressions = [
        "100 + 200",
        "500 - 123",
        "25 * 4",
        "1000 / 8",
        "3 ** 3",
        "45 % 7",
        "2.5 * 3.5",
        "(10 + 20) * (30 - 15)",
    ]
    
    print(f"\nProcessing {len(batch_expressions)} calculations...")
    
    results = []
    for expr in batch_expressions:
        result = calculator.calculate(expr)
        results.append(result)
    
    # Display results in a table format
    print("\n" + "-"*50)
    print(f"{'Expression':<30} | {'Result':<15}")
    print("-"*50)
    
    for result in results:
        expr = result.expression[:30]
        if result.error:
            print(f"{expr:<30} | ERROR")
        else:
            print(f"{expr:<30} | {result.result:<15.2f}")
    
    print("-"*50)
    
    # Statistics
    successful = sum(1 for r in results if r.error is None)
    failed = len(results) - successful
    
    print(f"\nStatistics:")
    print(f"  Total: {len(results)}")
    print(f"  Successful: {successful}")
    print(f"  Failed: {failed}")
    
    if successful > 0:
        values = [r.result for r in results if r.result is not None]
        print(f"  Sum of results: {sum(values):.2f}")
        print(f"  Average result: {sum(values)/len(values):.2f}")
        print(f"  Min result: {min(values):.2f}")
        print(f"  Max result: {max(values):.2f}")


def interactive_calculator():
    """Run an interactive calculator session"""
    print("\n" + "="*60)
    print("Interactive Calculator")
    print("="*60)
    print("Enter mathematical expressions (or 'quit' to exit)")
    print("Examples: 2+2, (10-5)*3, 2**8, 17%5")
    print("="*60)
    
    calculator = SafeCalculator()
    
    while True:
        try:
            expr = input("\n> ").strip()
            
            if expr.lower() in ['quit', 'exit', 'q']:
                break
            
            if expr.lower() == 'history':
                print("\nCalculation History:")
                for i, calc in enumerate(calculator.get_history(), 1):
                    if calc.error:
                        print(f"  {i}. {calc.expression} = ERROR")
                    else:
                        print(f"  {i}. {calc.expression} = {calc.result}")
                continue
            
            if expr.lower() == 'clear':
                calculator.clear_history()
                print("History cleared.")
                continue
            
            if expr.lower() == 'help':
                print("\nCommands:")
                print("  <expression> - Calculate a mathematical expression")
                print("  history      - Show calculation history")
                print("  clear        - Clear calculation history")
                print("  help         - Show this help message")
                print("  quit         - Exit the calculator")
                continue
            
            if expr:
                result = calculator.calculate(expr)
                if result.error:
                    print(f"❌ Error: {result.error}")
                else:
                    print(f"= {result.result}")
                    
        except KeyboardInterrupt:
            print("\n\nGoodbye!")
            break
        except Exception as e:
            print(f"Error: {e}")
    
    print(f"\nTotal calculations: {len(calculator.get_history())}")


def main():
    """Main function to run all demos"""
    print("\n" + "="*60)
    print("Calculator Tool Demonstration")
    print("="*60)
    
    while True:
        print("\nSelect a demo:")
        print("1. Standalone Calculator")
        print("2. Claude Integration (requires API key)")
        print("3. Batch Processing")
        print("4. Interactive Calculator")
        print("5. Run All Demos")
        print("0. Exit")
        
        try:
            choice = input("\nEnter your choice (0-5): ").strip()
            
            if choice == "0":
                print("Goodbye!")
                break
            elif choice == "1":
                demo_standalone_calculator()
            elif choice == "2":
                demo_claude_integration()
            elif choice == "3":
                demo_batch_processing()
            elif choice == "4":
                interactive_calculator()
            elif choice == "5":
                demo_standalone_calculator()
                demo_claude_integration()
                demo_batch_processing()
            else:
                print("Invalid choice. Please try again.")
                
        except KeyboardInterrupt:
            print("\n\nGoodbye!")
            break
        except Exception as e:
            print(f"Error: {e}")


if __name__ == "__main__":
    main()