#!/usr/bin/env python3
"""
Test suite for the Calculator Tool Implementation
"""

import pytest
import sys
import os
from unittest.mock import Mock, patch, MagicMock

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from calculator_tool import (
    SafeCalculator,
    CalculatorError,
    CalculationResult,
    ClaudeCalculatorTool
)


class TestSafeCalculator:
    """Test suite for SafeCalculator class"""
    
    def setup_method(self):
        """Set up test fixtures"""
        self.calculator = SafeCalculator()
    
    def test_basic_addition(self):
        """Test basic addition"""
        result = self.calculator.calculate("2 + 3")
        assert result.result == 5.0
        assert result.error is None
    
    def test_basic_subtraction(self):
        """Test basic subtraction"""
        result = self.calculator.calculate("10 - 7")
        assert result.result == 3.0
        assert result.error is None
    
    def test_basic_multiplication(self):
        """Test basic multiplication"""
        result = self.calculator.calculate("4 * 5")
        assert result.result == 20.0
        assert result.error is None
    
    def test_basic_division(self):
        """Test basic division"""
        result = self.calculator.calculate("15 / 3")
        assert result.result == 5.0
        assert result.error is None
    
    def test_power_operation(self):
        """Test power operation"""
        result = self.calculator.calculate("2 ** 8")
        assert result.result == 256.0
        assert result.error is None
    
    def test_modulo_operation(self):
        """Test modulo operation"""
        result = self.calculator.calculate("17 % 5")
        assert result.result == 2.0
        assert result.error is None
    
    def test_complex_expression(self):
        """Test complex expression with parentheses"""
        result = self.calculator.calculate("(10 + 5) * 2 - 8 / 4")
        assert result.result == 28.0
        assert result.error is None
    
    def test_decimal_numbers(self):
        """Test decimal number operations"""
        result = self.calculator.calculate("3.14 * 2.0")
        assert abs(result.result - 6.28) < 0.001
        assert result.error is None
    
    def test_negative_numbers(self):
        """Test negative number operations"""
        result = self.calculator.calculate("-5 + 3")
        assert result.result == -2.0
        assert result.error is None
    
    def test_division_by_zero(self):
        """Test division by zero handling"""
        result = self.calculator.calculate("10 / 0")
        assert result.result is None
        assert "Division by zero" in result.error
    
    def test_invalid_expression(self):
        """Test invalid expression handling"""
        # Note: "2 ++ 3" gets sanitized to "2 + 3" which is valid
        # Let's use a truly invalid expression
        result = self.calculator.calculate("2 + + 3")
        # The sanitizer will keep this as is, but AST parsing should fail
        # Actually, let's use something that will definitely fail
        result = self.calculator.calculate("2 +")
        assert result.result is None
        assert result.error is not None
    
    def test_expression_sanitization(self):
        """Test expression sanitization"""
        # Should remove letters and special characters
        sanitized = self.calculator.sanitize_expression("2a + 3b * 4@")
        assert sanitized == "2 + 3 * 4"
    
    def test_expression_too_long(self):
        """Test expression length limit"""
        long_expr = "1 + " * 500 + "1"
        result = self.calculator.calculate(long_expr)
        assert result.result is None
        assert "Expression too long" in result.error
    
    def test_calculation_history(self):
        """Test calculation history tracking"""
        self.calculator.clear_history()
        
        self.calculator.calculate("1 + 1")
        self.calculator.calculate("2 * 3")
        self.calculator.calculate("10 / 0")  # This will error
        
        history = self.calculator.get_history()
        assert len(history) == 3
        assert history[0].result == 2.0
        assert history[1].result == 6.0
        assert history[2].error is not None
    
    def test_clear_history(self):
        """Test clearing calculation history"""
        self.calculator.calculate("1 + 1")
        assert len(self.calculator.get_history()) > 0
        
        self.calculator.clear_history()
        assert len(self.calculator.get_history()) == 0
    
    def test_order_of_operations(self):
        """Test correct order of operations (PEMDAS)"""
        result = self.calculator.calculate("2 + 3 * 4")
        assert result.result == 14.0  # Not 20
        
        result = self.calculator.calculate("(2 + 3) * 4")
        assert result.result == 20.0
        
        result = self.calculator.calculate("2 ** 3 * 4")
        assert result.result == 32.0  # 8 * 4, not 2 ** 12
    
    def test_nested_parentheses(self):
        """Test nested parentheses evaluation"""
        result = self.calculator.calculate("((2 + 3) * (4 - 1)) / 5")
        assert result.result == 3.0
        assert result.error is None
    
    def test_large_numbers(self):
        """Test calculations with large numbers"""
        result = self.calculator.calculate("1984135 * 9343116")
        assert result.result == 18538003464660.0
        assert result.error is None
    
    def test_floating_point_precision(self):
        """Test floating point precision"""
        result = self.calculator.calculate("0.1 + 0.2")
        # Due to floating point representation, we check with tolerance
        assert abs(result.result - 0.3) < 0.0000001
        assert result.error is None


class TestClaudeCalculatorTool:
    """Test suite for ClaudeCalculatorTool class"""
    
    def test_initialization_without_api_key(self):
        """Test initialization without API key raises error"""
        with patch.dict(os.environ, {}, clear=True):
            with pytest.raises(ValueError, match="API key not provided"):
                ClaudeCalculatorTool(api_key=None)
    
    @patch('calculator_tool.Anthropic')
    def test_initialization_with_api_key(self, mock_anthropic):
        """Test successful initialization with API key"""
        tool = ClaudeCalculatorTool(api_key="test_key")
        assert tool.api_key == "test_key"
        assert tool.calculator is not None
        assert len(tool.tools) == 1
        assert tool.tools[0]["name"] == "calculator"
    
    @patch('calculator_tool.Anthropic')
    def test_process_tool_call_calculator(self, mock_anthropic):
        """Test processing calculator tool call"""
        tool = ClaudeCalculatorTool(api_key="test_key")
        
        result = tool.process_tool_call("calculator", {"expression": "2 + 3"})
        assert result == "5.0"
        
        result = tool.process_tool_call("calculator", {"expression": "10 / 0"})
        assert "Division by zero" in result
    
    @patch('calculator_tool.Anthropic')
    def test_process_tool_call_unknown_tool(self, mock_anthropic):
        """Test processing unknown tool call"""
        tool = ClaudeCalculatorTool(api_key="test_key")
        
        result = tool.process_tool_call("unknown_tool", {})
        assert "Unknown tool" in result
    
    @patch('calculator_tool.Anthropic')
    def test_batch_calculate(self, mock_anthropic):
        """Test batch calculation functionality"""
        tool = ClaudeCalculatorTool(api_key="test_key")
        
        expressions = ["1 + 1", "2 * 3", "10 / 2", "3 ** 2"]
        results = tool.batch_calculate(expressions)
        
        assert len(results) == 4
        assert results[0].result == 2.0
        assert results[1].result == 6.0
        assert results[2].result == 5.0
        assert results[3].result == 9.0
    
    @patch('calculator_tool.Anthropic')
    def test_chat_with_tool_use(self, mock_anthropic):
        """Test chat functionality with tool use"""
        # Create mock client
        mock_client = MagicMock()
        mock_anthropic.return_value = mock_client
        
        # Create mock message with tool use
        mock_tool_use = Mock()
        mock_tool_use.type = "tool_use"
        mock_tool_use.name = "calculator"
        mock_tool_use.input = {"expression": "2 + 3"}
        mock_tool_use.id = "test_id"
        
        mock_message = Mock()
        mock_message.stop_reason = "tool_use"
        mock_message.content = [mock_tool_use]
        
        # Create mock response
        mock_response_block = Mock()
        mock_response_block.text = "The result is 5.0"
        
        mock_response = Mock()
        mock_response.content = [mock_response_block]
        
        # Configure mock client
        mock_client.messages.create.side_effect = [mock_message, mock_response]
        
        # Test chat
        tool = ClaudeCalculatorTool(api_key="test_key")
        result = tool.chat("What is 2 + 3?", verbose=False)
        
        assert result == "The result is 5.0"
        assert mock_client.messages.create.call_count == 2
    
    @patch('calculator_tool.Anthropic')
    def test_chat_without_tool_use(self, mock_anthropic):
        """Test chat functionality without tool use"""
        # Create mock client
        mock_client = MagicMock()
        mock_anthropic.return_value = mock_client
        
        # Create mock message without tool use
        mock_response_block = Mock()
        mock_response_block.text = "I can help you with calculations."
        
        mock_message = Mock()
        mock_message.stop_reason = "end_turn"
        mock_message.content = [mock_response_block]
        
        # Configure mock client
        mock_client.messages.create.return_value = mock_message
        
        # Test chat
        tool = ClaudeCalculatorTool(api_key="test_key")
        result = tool.chat("Hello", verbose=False)
        
        assert result == "I can help you with calculations."
        assert mock_client.messages.create.call_count == 1
    
    @patch('calculator_tool.Anthropic')
    def test_chat_error_handling(self, mock_anthropic):
        """Test chat error handling"""
        # Create mock client that raises an exception
        mock_client = MagicMock()
        mock_anthropic.return_value = mock_client
        mock_client.messages.create.side_effect = Exception("API Error")
        
        # Test chat
        tool = ClaudeCalculatorTool(api_key="test_key")
        result = tool.chat("What is 2 + 3?", verbose=False)
        
        assert "Error during chat" in result
        assert "API Error" in result


@pytest.fixture
def calculator():
    """Fixture for SafeCalculator instance"""
    return SafeCalculator()


def test_integration_complex_calculation(calculator):
    """Integration test for complex calculation scenario"""
    # Simulate a series of calculations
    expressions = [
        "((10 + 5) * 3 - 20) / 5",
        "2 ** 8 - 100",
        "3.14159 * (10 ** 2)",
        "1000000 / 1000",
        "17 % 5 + 10"
    ]
    
    expected_results = [5.0, 156.0, 314.159, 1000.0, 12.0]
    
    for expr, expected in zip(expressions, expected_results):
        result = calculator.calculate(expr)
        assert result.error is None
        assert abs(result.result - expected) < 0.001
    
    # Verify history
    history = calculator.get_history()
    assert len(history) >= len(expressions)


def test_integration_error_recovery(calculator):
    """Integration test for error recovery"""
    # Mix valid and invalid calculations
    calculator.clear_history()
    
    calculator.calculate("10 + 5")  # Valid
    calculator.calculate("10 / 0")  # Error
    calculator.calculate("20 - 8")  # Valid
    calculator.calculate("abc")     # Error
    calculator.calculate("3 * 7")   # Valid
    
    history = calculator.get_history()
    assert len(history) == 5
    
    # Check that valid calculations worked despite errors
    assert history[0].result == 15.0
    assert history[0].error is None
    
    assert history[1].result is None
    assert history[1].error is not None
    
    assert history[2].result == 12.0
    assert history[2].error is None
    
    assert history[3].result is None
    assert history[3].error is not None
    
    assert history[4].result == 21.0
    assert history[4].error is None


if __name__ == "__main__":
    # Run tests with pytest
    pytest.main([__file__, "-v"])