#!/usr/bin/env python3
"""
Calculator Tool Implementation for Claude
Based on the Anthropic Cookbook calculator_tool.ipynb example

This module provides a production-ready calculator tool that Claude can use
to perform arithmetic operations based on user input.
"""

import re
import os
import logging
import json
from typing import Dict, Any, Optional, List
from dataclasses import dataclass
from enum import Enum
import ast
import operator
from anthropic import Anthropic
from dotenv import load_dotenv

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Load environment variables
load_dotenv()


class CalculatorError(Exception):
    """Custom exception for calculator errors"""
    pass


class OperationType(Enum):
    """Supported arithmetic operations"""
    ADD = "addition"
    SUBTRACT = "subtraction"
    MULTIPLY = "multiplication"
    DIVIDE = "division"
    POWER = "exponentiation"
    MODULO = "modulo"


@dataclass
class CalculationResult:
    """Data class for calculation results"""
    expression: str
    result: Optional[float]
    error: Optional[str] = None
    operations_used: List[OperationType] = None


class SafeCalculator:
    """
    A safe calculator that evaluates mathematical expressions without using eval().
    Uses AST parsing for secure evaluation.
    """
    
    # Supported operators
    OPERATORS = {
        ast.Add: operator.add,
        ast.Sub: operator.sub,
        ast.Mult: operator.mul,
        ast.Div: operator.truediv,
        ast.Pow: operator.pow,
        ast.Mod: operator.mod,
        ast.USub: operator.neg,
        ast.UAdd: operator.pos,
    }
    
    def __init__(self, max_expression_length: int = 1000):
        """
        Initialize the calculator with safety limits
        
        Args:
            max_expression_length: Maximum allowed expression length
        """
        self.max_expression_length = max_expression_length
        self.calculation_history: List[CalculationResult] = []
    
    def sanitize_expression(self, expression: str) -> str:
        """
        Sanitize the input expression
        
        Args:
            expression: Raw mathematical expression
            
        Returns:
            Sanitized expression string
        """
        # Remove whitespace
        expression = expression.strip()
        
        # Check length
        if len(expression) > self.max_expression_length:
            raise CalculatorError(f"Expression too long (max {self.max_expression_length} characters)")
        
        # Remove any characters that aren't digits, operators, or parentheses
        # Include % for modulo and ** for power
        sanitized = re.sub(r'[^0-9+\-*/().\s%*]', '', expression)
        
        # Remove extra spaces
        sanitized = re.sub(r'\s+', ' ', sanitized)
        
        return sanitized
    
    def _evaluate_ast(self, node):
        """
        Safely evaluate an AST node
        
        Args:
            node: AST node to evaluate
            
        Returns:
            Evaluation result
        """
        if isinstance(node, ast.Constant):  # Python 3.8+
            return node.value
        elif isinstance(node, ast.Num):  # Python < 3.8
            return node.n
        elif isinstance(node, ast.BinOp):
            left = self._evaluate_ast(node.left)
            right = self._evaluate_ast(node.right)
            operator_func = self.OPERATORS.get(type(node.op))
            if operator_func:
                # Handle division by zero
                if isinstance(node.op, ast.Div) and right == 0:
                    raise CalculatorError("Division by zero")
                return operator_func(left, right)
            else:
                raise CalculatorError(f"Unsupported operator: {type(node.op).__name__}")
        elif isinstance(node, ast.UnaryOp):
            operand = self._evaluate_ast(node.operand)
            operator_func = self.OPERATORS.get(type(node.op))
            if operator_func:
                return operator_func(operand)
            else:
                raise CalculatorError(f"Unsupported unary operator: {type(node.op).__name__}")
        else:
            raise CalculatorError(f"Unsupported expression type: {type(node).__name__}")
    
    def calculate(self, expression: str) -> CalculationResult:
        """
        Calculate the result of a mathematical expression
        
        Args:
            expression: Mathematical expression to evaluate
            
        Returns:
            CalculationResult object with the result or error
        """
        try:
            # Sanitize the expression
            sanitized = self.sanitize_expression(expression)
            logger.info(f"Evaluating expression: {sanitized}")
            
            # Parse the expression into an AST
            tree = ast.parse(sanitized, mode='eval')
            
            # Evaluate the AST
            result = self._evaluate_ast(tree.body)
            
            # Create result object
            calc_result = CalculationResult(
                expression=expression,
                result=float(result)
            )
            
            # Store in history
            self.calculation_history.append(calc_result)
            
            logger.info(f"Calculation successful: {expression} = {result}")
            return calc_result
            
        except CalculatorError as e:
            error_msg = str(e)
            logger.error(f"Calculator error: {error_msg}")
            calc_result = CalculationResult(
                expression=expression,
                result=None,
                error=error_msg
            )
            self.calculation_history.append(calc_result)
            return calc_result
            
        except Exception as e:
            error_msg = f"Invalid expression: {str(e)}"
            logger.error(f"Unexpected error: {error_msg}")
            calc_result = CalculationResult(
                expression=expression,
                result=None,
                error=error_msg
            )
            self.calculation_history.append(calc_result)
            return calc_result
    
    def get_history(self) -> List[CalculationResult]:
        """Get calculation history"""
        return self.calculation_history
    
    def clear_history(self):
        """Clear calculation history"""
        self.calculation_history = []


class ClaudeCalculatorTool:
    """
    Main class for integrating the calculator tool with Claude
    """
    
    def __init__(self, api_key: Optional[str] = None, model_name: str = "claude-3-sonnet-20240229"):
        """
        Initialize the Claude calculator tool
        
        Args:
            api_key: Anthropic API key (uses env var if not provided)
            model_name: Claude model to use
        """
        self.api_key = api_key or os.getenv("ANTHROPIC_API_KEY")
        if not self.api_key:
            raise ValueError("Anthropic API key not provided")
        
        self.client = Anthropic(api_key=self.api_key)
        self.model_name = model_name
        self.calculator = SafeCalculator()
        
        # Define the tool schema
        self.tools = [
            {
                "name": "calculator",
                "description": "A safe calculator that performs basic arithmetic operations including addition, subtraction, multiplication, division, exponentiation, and modulo.",
                "input_schema": {
                    "type": "object",
                    "properties": {
                        "expression": {
                            "type": "string",
                            "description": "The mathematical expression to evaluate (e.g., '2 + 3 * 4', '(10 - 5) / 2', '2 ** 8')"
                        }
                    },
                    "required": ["expression"]
                }
            }
        ]
    
    def process_tool_call(self, tool_name: str, tool_input: Dict[str, Any]) -> str:
        """
        Process a tool call from Claude
        
        Args:
            tool_name: Name of the tool to call
            tool_input: Input parameters for the tool
            
        Returns:
            Tool result as a string
        """
        if tool_name == "calculator":
            expression = tool_input.get("expression", "")
            result = self.calculator.calculate(expression)
            
            if result.error:
                return f"Error: {result.error}"
            else:
                return str(result.result)
        else:
            return f"Error: Unknown tool '{tool_name}'"
    
    def chat(self, user_message: str, verbose: bool = True) -> str:
        """
        Chat with Claude using the calculator tool
        
        Args:
            user_message: User's message/question
            verbose: Whether to print detailed output
            
        Returns:
            Claude's final response
        """
        if verbose:
            print(f"\n{'='*60}")
            print(f"User: {user_message}")
            print('='*60)
        
        try:
            # Send initial message to Claude
            message = self.client.messages.create(
                model=self.model_name,
                max_tokens=4096,
                messages=[{"role": "user", "content": user_message}],
                tools=self.tools,
            )
            
            if verbose:
                print(f"\nClaude's Initial Response:")
                print(f"Stop Reason: {message.stop_reason}")
            
            # Check if Claude wants to use a tool
            if message.stop_reason == "tool_use":
                # Find the tool use block
                tool_use = next(
                    (block for block in message.content if block.type == "tool_use"),
                    None
                )
                
                if tool_use:
                    tool_name = tool_use.name
                    tool_input = tool_use.input
                    
                    if verbose:
                        print(f"\nTool Request:")
                        print(f"  Tool: {tool_name}")
                        print(f"  Input: {tool_input}")
                    
                    # Process the tool call
                    tool_result = self.process_tool_call(tool_name, tool_input)
                    
                    if verbose:
                        print(f"  Result: {tool_result}")
                    
                    # Send tool result back to Claude
                    response = self.client.messages.create(
                        model=self.model_name,
                        max_tokens=4096,
                        messages=[
                            {"role": "user", "content": user_message},
                            {"role": "assistant", "content": message.content},
                            {
                                "role": "user",
                                "content": [
                                    {
                                        "type": "tool_result",
                                        "tool_use_id": tool_use.id,
                                        "content": tool_result,
                                    }
                                ],
                            },
                        ],
                        tools=self.tools,
                    )
                else:
                    response = message
            else:
                response = message
            
            # Extract final text response
            final_response = next(
                (block.text for block in response.content if hasattr(block, "text")),
                "No response generated"
            )
            
            if verbose:
                print(f"\nClaude's Final Response:")
                print(final_response)
                print('='*60)
            
            return final_response
            
        except Exception as e:
            error_msg = f"Error during chat: {str(e)}"
            logger.error(error_msg)
            if verbose:
                print(f"\nError: {error_msg}")
            return error_msg
    
    def batch_calculate(self, expressions: List[str]) -> List[CalculationResult]:
        """
        Calculate multiple expressions
        
        Args:
            expressions: List of mathematical expressions
            
        Returns:
            List of CalculationResult objects
        """
        results = []
        for expr in expressions:
            result = self.calculator.calculate(expr)
            results.append(result)
        return results


def main():
    """
    Main function demonstrating the calculator tool usage
    """
    # Initialize the calculator tool
    tool = ClaudeCalculatorTool()
    
    # Example calculations
    examples = [
        "What is the result of 1,984,135 * 9,343,116?",
        "Calculate (12851 - 593) * 301 + 76",
        "What is 15910385 divided by 193053?",
        "What's 2 raised to the power of 10?",
        "Calculate the remainder when 17 is divided by 5",
    ]
    
    print("\n" + "="*60)
    print("Claude Calculator Tool Demo")
    print("="*60)
    
    for example in examples:
        tool.chat(example)
        print()
    
    # Show calculation history
    print("\n" + "="*60)
    print("Calculation History")
    print("="*60)
    
    for i, calc in enumerate(tool.calculator.get_history(), 1):
        if calc.error:
            print(f"{i}. {calc.expression} = ERROR: {calc.error}")
        else:
            print(f"{i}. {calc.expression} = {calc.result}")


if __name__ == "__main__":
    main()