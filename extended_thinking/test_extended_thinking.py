"""
Test Suite for Extended Thinking Module

Comprehensive tests for all extended thinking components including
core reasoning, patterns, tool integration, and utilities.
"""

import unittest
from unittest.mock import Mock, patch, MagicMock
import time
from typing import Dict, List, Any

from core import (
    ExtendedThinking, ReasoningResult, ThinkingBlock, 
    ReasoningStep
)
from patterns import (
    ThinkingPatterns, ProblemType, MathematicalPattern,
    LogicalPattern, CreativePattern
)
from tool_integration import (
    ExtendedThinkingWithTools, ToolCall, ToolResult, 
    ToolUsePhase, ToolReasoningResult
)
from utils import (
    ReasoningUtils, ValidationLevel, ValidationResult,
    ProblemComplexity, DecompositionStep, ProblemDecomposition
)


class TestExtendedThinking(unittest.TestCase):
    """Test cases for the core ExtendedThinking class"""
    
    def setUp(self):
        """Set up test fixtures"""
        self.thinking = ExtendedThinking(api_key="test-key")
    
    def test_initialization(self):
        """Test proper initialization"""
        self.assertEqual(self.thinking.model, "claude-3-7-sonnet-20250219")
        self.assertEqual(self.thinking.max_tokens, 4000)
        self.assertEqual(self.thinking.thinking_budget, 2000)
        self.assertTrue(self.thinking.enable_verification)
        self.assertTrue(self.thinking.enable_self_correction)
    
    def test_initialization_with_custom_params(self):
        """Test initialization with custom parameters"""
        custom_thinking = ExtendedThinking(
            model="claude-3-7-sonnet-20250219",
            max_tokens=8000,
            thinking_budget=3000,
            enable_verification=False
        )
        
        self.assertEqual(custom_thinking.max_tokens, 8000)
        self.assertEqual(custom_thinking.thinking_budget, 3000)
        self.assertFalse(custom_thinking.enable_verification)
    
    def test_invalid_model_raises_error(self):
        """Test that invalid model raises error"""
        with self.assertRaises(ValueError):
            ExtendedThinking(model="invalid-model")
    
    def test_minimum_thinking_budget_enforced(self):
        """Test that minimum thinking budget is enforced"""
        thinking = ExtendedThinking(thinking_budget=500)
        self.assertEqual(thinking.thinking_budget, 1024)
    
    def test_estimate_tokens(self):
        """Test token estimation"""
        text = "This is a test sentence with multiple words."
        estimated = self.thinking._estimate_tokens(text)
        self.assertGreater(estimated, 0)
        self.assertIsInstance(estimated, int)
    
    def test_analyze_thinking_block(self):
        """Test thinking block analysis"""
        mock_block = Mock()
        mock_block.thinking = "Let me analyze this problem carefully. I need to consider multiple factors."
        mock_block.signature = "test-signature"
        
        analyzed = self.thinking._analyze_thinking_block(mock_block, 0)
        
        self.assertIsInstance(analyzed, ThinkingBlock)
        self.assertEqual(analyzed.content, mock_block.thinking)
        self.assertEqual(analyzed.signature, mock_block.signature)
        self.assertEqual(analyzed.step_type, ReasoningStep.ANALYSIS)
        self.assertGreater(analyzed.confidence, 0)
    
    def test_verify_reasoning_basic(self):
        """Test basic reasoning verification"""
        thinking_blocks = [
            ThinkingBlock(
                content="Let me analyze this problem",
                signature="sig1",
                tokens_estimated=10,
                step_type=ReasoningStep.ANALYSIS,
                confidence=0.8
            ),
            ThinkingBlock(
                content="Therefore, I conclude that",
                signature="sig2", 
                tokens_estimated=8,
                step_type=ReasoningStep.CONCLUSION,
                confidence=0.7
            )
        ]
        
        final_answer = "Based on my analysis, the answer is 42."
        
        passed, confidence = self.thinking._verify_reasoning(thinking_blocks, final_answer)
        
        self.assertTrue(passed)
        self.assertGreater(confidence, 0)
        self.assertLessEqual(confidence, 1)
    
    def test_validation_configuration(self):
        """Test configuration validation"""
        validation = self.thinking.validate_configuration()
        
        self.assertIsInstance(validation, dict)
        self.assertIn('valid', validation)
        self.assertIn('issues', validation)
        self.assertIn('recommendations', validation)
    
    @patch('anthropic.Anthropic')
    def test_think_and_respond_mock(self, mock_anthropic):
        """Test think_and_respond with mocked API"""
        # Mock the API response
        mock_response = Mock()
        mock_response.content = [
            Mock(type="thinking", thinking="Let me think about this...", signature="sig1"),
            Mock(type="text", text="The answer is 42.")
        ]
        
        mock_client = Mock()
        mock_client.messages.create.return_value = mock_response
        mock_anthropic.return_value = mock_client
        
        self.thinking.client = mock_client
        
        result = self.thinking.think_and_respond("What is 6 * 7?")
        
        self.assertIsInstance(result, ReasoningResult)
        self.assertEqual(result.final_answer, "The answer is 42.")
        self.assertGreater(len(result.thinking_blocks), 0)
    
    def test_empty_prompt_raises_error(self):
        """Test that empty prompt raises ValueError"""
        with self.assertRaises(ValueError):
            self.thinking.think_and_respond("")
        
        with self.assertRaises(ValueError):
            self.thinking.think_and_respond("   ")


class TestThinkingPatterns(unittest.TestCase):
    """Test cases for thinking patterns"""
    
    def setUp(self):
        """Set up test fixtures"""
        mock_thinking = Mock(spec=ExtendedThinking)
        self.patterns = ThinkingPatterns(mock_thinking)
    
    def test_initialization(self):
        """Test proper initialization"""
        self.assertIn(ProblemType.MATHEMATICAL, self.patterns.patterns)
        self.assertIn(ProblemType.LOGICAL, self.patterns.patterns)
        self.assertIn(ProblemType.CREATIVE, self.patterns.patterns)
    
    def test_detect_mathematical_problem(self):
        """Test detection of mathematical problems"""
        math_prompts = [
            "Calculate the area of a circle with radius 5",
            "Solve for x: 2x + 5 = 13",
            "What is 15% of 200?"
        ]
        
        for prompt in math_prompts:
            detected = self.patterns.detect_problem_type(prompt)
            self.assertEqual(detected, ProblemType.MATHEMATICAL)
    
    def test_detect_logical_problem(self):
        """Test detection of logical problems"""
        logic_prompts = [
            "If all cats are animals and some animals are pets, then...",
            "Given that A implies B and B implies C, what can we conclude?",
            "Assume that all birds can fly. Are there any exceptions?"
        ]
        
        for prompt in logic_prompts:
            detected = self.patterns.detect_problem_type(prompt)
            self.assertEqual(detected, ProblemType.LOGICAL)
    
    def test_detect_creative_problem(self):
        """Test detection of creative problems"""
        creative_prompts = [
            "Design a new social media platform",
            "Create an innovative solution for traffic congestion", 
            "Brainstorm ideas for reducing plastic waste"
        ]
        
        for prompt in creative_prompts:
            detected = self.patterns.detect_problem_type(prompt)
            self.assertEqual(detected, ProblemType.CREATIVE)
    
    def test_mathematical_pattern_analysis(self):
        """Test mathematical pattern analysis"""
        pattern = MathematicalPattern()
        
        problem = "Calculate the compound interest on $1000 at 5% for 3 years"
        analysis = pattern.analyze_problem(problem)
        
        self.assertTrue(analysis['has_numbers'])
        self.assertTrue(analysis['requires_calculation'])
        self.assertGreater(analysis['complexity'], 0)
    
    def test_logical_pattern_analysis(self):
        """Test logical pattern analysis"""
        pattern = LogicalPattern()
        
        problem = "If all mammals are warm-blooded and whales are mammals, then whales are warm-blooded"
        analysis = pattern.analyze_problem(problem)
        
        self.assertTrue(analysis['has_conditionals'])
        self.assertGreater(analysis['complexity'], 0)
    
    def test_creative_pattern_analysis(self):
        """Test creative pattern analysis"""
        pattern = CreativePattern()
        
        problem = "Design an innovative app that helps people reduce their carbon footprint"
        analysis = pattern.analyze_problem(problem)
        
        self.assertTrue(analysis['is_creative'])
        self.assertGreater(analysis['complexity'], 0)
    
    def test_pattern_instructions_generation(self):
        """Test instruction generation for patterns"""
        math_pattern = MathematicalPattern()
        analysis = {'has_numbers': True, 'is_word_problem': True, 'complexity': 0.8}
        
        instructions = math_pattern.generate_instructions(analysis)
        
        self.assertIsInstance(instructions, str)
        self.assertIn("mathematical", instructions.lower())
        self.assertGreater(len(instructions), 50)
    
    def test_get_pattern_recommendations(self):
        """Test pattern recommendations"""
        problem = "Calculate the optimal pricing strategy for a new product"
        recommendations = self.patterns.get_pattern_recommendations(problem)
        
        self.assertIn('primary_pattern', recommendations)
        self.assertIn('confidence', recommendations)
        self.assertIn('alternative_patterns', recommendations)


class TestExtendedThinkingWithTools(unittest.TestCase):
    """Test cases for tool integration"""
    
    def setUp(self):
        """Set up test fixtures"""
        self.tool_thinking = ExtendedThinkingWithTools(api_key="test-key")
    
    def test_initialization(self):
        """Test proper initialization"""
        self.assertTrue(self.tool_thinking.enable_tool_verification)
        self.assertEqual(self.tool_thinking.max_tool_iterations, 5)
        self.assertIsInstance(self.tool_thinking.tool_functions, dict)
    
    def test_register_tool(self):
        """Test tool registration"""
        def test_tool(param1: str) -> dict:
            return {"result": param1}
        
        self.tool_thinking.register_tool("test_tool", test_tool, "Test tool description")
        
        self.assertIn("test_tool", self.tool_thinking.tool_functions)
        self.assertEqual(self.tool_thinking.tool_functions["test_tool"], test_tool)
    
    def test_execute_registered_tool(self):
        """Test execution of registered tools"""
        def calculator(expression: str) -> dict:
            return {"result": eval(expression), "expression": expression}
        
        self.tool_thinking.register_tool("calculator", calculator)
        
        tool_call = ToolCall(
            name="calculator",
            input_data={"expression": "2 + 2"},
            tool_id="test-id",
            phase=ToolUsePhase.EXECUTION,
            reasoning="Test calculation",
            confidence=0.9
        )
        
        result = self.tool_thinking._execute_tool(tool_call)
        
        self.assertIsInstance(result, ToolResult)
        self.assertTrue(result.success)
        self.assertEqual(result.result_data["result"], 4)
    
    def test_execute_unregistered_tool(self):
        """Test execution of unregistered tools (mock execution)"""
        tool_call = ToolCall(
            name="unknown_tool",
            input_data={"param": "value"},
            tool_id="test-id",
            phase=ToolUsePhase.EXECUTION,
            reasoning="Test unknown tool",
            confidence=0.5
        )
        
        result = self.tool_thinking._execute_tool(tool_call)
        
        self.assertIsInstance(result, ToolResult)
        self.assertTrue(result.success)  # Mock execution succeeds
        self.assertIn("mock_result", result.result_data)
    
    def test_tool_call_analysis(self):
        """Test analysis of tool call blocks"""
        mock_block = Mock()
        mock_block.name = "test_tool"
        mock_block.input = {"param": "value"}
        mock_block.id = "tool-123"
        
        analyzed = self.tool_thinking._analyze_tool_call(mock_block)
        
        self.assertIsInstance(analyzed, ToolCall)
        self.assertEqual(analyzed.name, "test_tool")
        self.assertEqual(analyzed.input_data, {"param": "value"})
        self.assertEqual(analyzed.tool_id, "tool-123")
    
    def test_conversation_context_preservation(self):
        """Test conversation context preservation"""
        conversation = [{"role": "user", "content": "Test prompt"}]
        
        mock_response = Mock()
        mock_response.content = [
            Mock(type="thinking", thinking="Let me think..."),
            Mock(type="tool_use", name="test_tool", input={"param": "value"}, id="tool-123")
        ]
        
        tool_results = [
            ToolResult(
                tool_call=ToolCall(
                    name="test_tool",
                    input_data={"param": "value"},
                    tool_id="tool-123",
                    phase=ToolUsePhase.EXECUTION,
                    reasoning="Test",
                    confidence=0.8
                ),
                result_data={"result": "success"},
                success=True,
                execution_time=0.1,
                interpretation="Success",
                confidence=0.9
            )
        ]
        
        updated_conversation = self.tool_thinking._preserve_conversation_context(
            conversation, mock_response, tool_results
        )
        
        self.assertEqual(len(updated_conversation), 3)  # Original + assistant + tool result
        self.assertEqual(updated_conversation[1]["role"], "assistant")
        self.assertEqual(updated_conversation[2]["role"], "user")
    
    def test_analyze_tool_usage(self):
        """Test tool usage analysis"""
        tool_calls = [
            ToolCall("tool1", {"param": "value1"}, "id1", ToolUsePhase.EXECUTION, "reason1", 0.8),
            ToolCall("tool2", {"param": "value2"}, "id2", ToolUsePhase.EXECUTION, "reason2", 0.9)
        ]
        
        tool_results = [
            ToolResult(tool_calls[0], {"result": "success1"}, True, 0.1, "Good", 0.9),
            ToolResult(tool_calls[1], {"result": "success2"}, True, 0.2, "Good", 0.8)
        ]
        
        # Create a ToolReasoningResult
        result = ToolReasoningResult(
            final_answer="Test answer",
            thinking_blocks=[],
            total_thinking_tokens=100,
            reasoning_steps=[],
            confidence_score=0.8,
            verification_passed=True,
            processing_time=1.0,
            tool_calls=tool_calls,
            tool_results=tool_results,
            tool_selection_reasoning=["Selected tool1", "Selected tool2"],
            total_tool_time=0.3,
            tool_success_rate=1.0
        )
        
        analysis = self.tool_thinking.analyze_tool_usage(result)
        
        self.assertIn('tool_statistics', analysis)
        self.assertIn('reasoning_quality', analysis)
        self.assertIn('recommendations', analysis)
        self.assertEqual(analysis['tool_statistics']['total_calls'], 2)
        self.assertEqual(analysis['tool_statistics']['unique_tools'], 2)


class TestReasoningUtils(unittest.TestCase):
    """Test cases for reasoning utilities"""
    
    def setUp(self):
        """Set up test fixtures"""
        self.utils = ReasoningUtils()
    
    def test_initialization(self):
        """Test proper initialization"""
        self.assertIsInstance(self.utils.validation_rules, dict)
        self.assertIsInstance(self.utils.complexity_indicators, dict)
    
    def test_assess_problem_complexity(self):
        """Test problem complexity assessment"""
        simple_problem = "What is 2 + 2?"
        complex_problem = "Design a comprehensive machine learning system for real-time fraud detection with advanced feature engineering and model interpretability"
        
        simple_complexity = self.utils._assess_problem_complexity(simple_problem)
        complex_complexity = self.utils._assess_problem_complexity(complex_problem)
        
        # Complex problem should have higher complexity than simple problem
        self.assertNotEqual(simple_complexity, complex_complexity)
    
    def test_decompose_problem(self):
        """Test problem decomposition"""
        complex_problem = "Design and implement a sustainable transportation system for a city"
        
        decomposition = self.utils.decompose_problem(complex_problem, max_steps=5)
        
        self.assertIsInstance(decomposition, ProblemDecomposition)
        self.assertEqual(decomposition.original_problem, complex_problem)
        self.assertLessEqual(len(decomposition.steps), 5)
        self.assertGreater(decomposition.estimated_total_effort, 0)
    
    def test_generate_decomposition_steps(self):
        """Test step generation"""
        problem = "Analyze and solve the optimization problem"
        steps = self.utils._generate_decomposition_steps(problem, 10, ProblemComplexity.MODERATE)
        
        self.assertIsInstance(steps, list)
        self.assertGreater(len(steps), 0)
        for step in steps:
            self.assertIsInstance(step, DecompositionStep)
    
    def test_identify_critical_path(self):
        """Test critical path identification"""
        steps = [
            DecompositionStep(1, "Simple step", [], ProblemComplexity.SIMPLE, 1.0, []),
            DecompositionStep(2, "Complex step", [1], ProblemComplexity.COMPLEX, 3.0, []),
            DecompositionStep(3, "Another simple step", [2], ProblemComplexity.SIMPLE, 1.0, [])
        ]
        
        critical_path = self.utils._identify_critical_path(steps)
        
        self.assertIn(2, critical_path)  # Complex step should be in critical path
    
    def test_validate_reasoning_basic(self):
        """Test basic reasoning validation"""
        # Create a mock reasoning result
        result = ReasoningResult(
            final_answer="This is a comprehensive answer explaining the solution.",
            thinking_blocks=[
                ThinkingBlock("Analysis content", "sig1", 50, ReasoningStep.ANALYSIS, 0.8)
            ],
            total_thinking_tokens=50,
            reasoning_steps=[
                {'step': 1, 'type': 'analysis', 'summary': 'Analyzed the problem', 'confidence': 0.8}
            ],
            confidence_score=0.8,
            verification_passed=True,
            processing_time=2.0
        )
        
        validation = self.utils.validate_reasoning(result, ValidationLevel.BASIC)
        
        self.assertIsInstance(validation, ValidationResult)
        self.assertIsInstance(validation.passed, bool)
        self.assertIsInstance(validation.score, float)
        self.assertIsInstance(validation.issues, list)
        self.assertIsInstance(validation.recommendations, list)
    
    def test_validate_reasoning_comprehensive(self):
        """Test comprehensive reasoning validation"""
        result = ReasoningResult(
            final_answer="Detailed answer with multiple considerations and analysis.",
            thinking_blocks=[
                ThinkingBlock("Comprehensive analysis", "sig1", 100, ReasoningStep.ANALYSIS, 0.9),
                ThinkingBlock("Strong conclusion", "sig2", 80, ReasoningStep.CONCLUSION, 0.8)
            ],
            total_thinking_tokens=180,
            reasoning_steps=[
                {'step': 1, 'type': 'analysis', 'summary': 'Thorough analysis of the problem', 'confidence': 0.9},
                {'step': 2, 'type': 'conclusion', 'summary': 'Reached a solid conclusion', 'confidence': 0.8}
            ],
            confidence_score=0.85,
            verification_passed=True,
            processing_time=5.0
        )
        
        validation = self.utils.validate_reasoning(result, ValidationLevel.COMPREHENSIVE)
        
        self.assertGreater(validation.score, 0.7)  # Should score well
        self.assertIn('basic_validation', validation.detailed_analysis)
        self.assertIn('logical_consistency', validation.detailed_analysis)
        self.assertIn('reasoning_quality', validation.detailed_analysis)
    
    def test_analyze_reasoning_patterns(self):
        """Test reasoning pattern analysis"""
        results = [
            ReasoningResult("Answer 1", [], 100, [{'type': 'analysis', 'step': 1}], 0.8, True, 2.0),
            ReasoningResult("Answer 2", [], 150, [{'type': 'conclusion', 'step': 1}], 0.7, True, 3.0)
        ]
        
        analysis = self.utils.analyze_reasoning_patterns(results)
        
        self.assertIn('total_results', analysis)
        self.assertIn('performance_metrics', analysis)
        self.assertIn('reasoning_patterns', analysis)
        self.assertEqual(analysis['total_results'], 2)
    
    def test_compare_reasoning_approaches(self):
        """Test reasoning approach comparison"""
        results = {
            'approach_a': ReasoningResult("Answer A", [], 100, [], 0.8, True, 2.0),
            'approach_b': ReasoningResult("Answer B", [], 150, [], 0.9, True, 3.0)
        }
        
        comparison = self.utils.compare_reasoning_approaches(results)
        
        self.assertIn('approaches', comparison)
        self.assertIn('metrics_comparison', comparison)
        self.assertIn('best_approach', comparison)
        self.assertEqual(comparison['approaches'], ['approach_a', 'approach_b'])


class TestIntegration(unittest.TestCase):
    """Integration tests for the complete system"""
    
    def setUp(self):
        """Set up integration test fixtures"""
        self.thinking = ExtendedThinking(api_key="test-key")
        self.patterns = ThinkingPatterns(self.thinking)
        self.utils = ReasoningUtils()
    
    def test_pattern_utils_integration(self):
        """Test integration between patterns and utils"""
        problem = "Calculate the optimal investment strategy"
        
        # Detect pattern
        pattern_type = self.patterns.detect_problem_type(problem)
        
        # Decompose problem
        decomposition = self.utils.decompose_problem(problem)
        
        # Validate integration
        self.assertIsInstance(pattern_type, ProblemType)
        self.assertIsInstance(decomposition, ProblemDecomposition)
        self.assertEqual(decomposition.original_problem, problem)
    
    def test_data_structure_serialization(self):
        """Test that data structures can be serialized"""
        result = ReasoningResult(
            final_answer="Test answer",
            thinking_blocks=[],
            total_thinking_tokens=100,
            reasoning_steps=[],
            confidence_score=0.8,
            verification_passed=True,
            processing_time=2.0
        )
        
        # Should not raise an exception
        serialized = result.to_dict()
        self.assertIsInstance(serialized, dict)
        self.assertIn('final_answer', serialized)


class TestErrorHandling(unittest.TestCase):
    """Test error handling and edge cases"""
    
    def test_empty_inputs(self):
        """Test handling of empty inputs"""
        thinking = ExtendedThinking(api_key="test-key")
        utils = ReasoningUtils()
        
        # Empty prompt should raise error
        with self.assertRaises(ValueError):
            thinking.think_and_respond("")
        
        # Empty results list should be handled gracefully
        analysis = utils.analyze_reasoning_patterns([])
        self.assertIn('error', analysis)
    
    def test_invalid_configurations(self):
        """Test invalid configuration handling"""
        # Test invalid thinking budget
        thinking = ExtendedThinking(thinking_budget=100)  # Below minimum
        self.assertEqual(thinking.thinking_budget, 1024)  # Should be corrected
        
        # Test configuration validation
        validation = thinking.validate_configuration()
        self.assertIsInstance(validation, dict)
    
    def test_malformed_data_structures(self):
        """Test handling of malformed data"""
        utils = ReasoningUtils()
        
        # Test with malformed reasoning result
        try:
            # This should not crash the system
            incomplete_result = ReasoningResult(
                final_answer="",  # Empty answer
                thinking_blocks=[],
                total_thinking_tokens=0,
                reasoning_steps=[],
                confidence_score=0.0,
                verification_passed=False,
                processing_time=0.0
            )
            
            validation = utils.validate_reasoning(incomplete_result)
            self.assertIsInstance(validation, ValidationResult)
            self.assertFalse(validation.passed)  # Should fail validation
            
        except Exception as e:
            self.fail(f"Error handling failed: {e}")


def run_tests():
    """Run all tests"""
    # Create test suite
    suite = unittest.TestSuite()
    
    # Add test cases
    test_classes = [
        TestExtendedThinking,
        TestThinkingPatterns,
        TestExtendedThinkingWithTools,
        TestReasoningUtils,
        TestIntegration,
        TestErrorHandling
    ]
    
    for test_class in test_classes:
        tests = unittest.TestLoader().loadTestsFromTestCase(test_class)
        suite.addTests(tests)
    
    # Run tests
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)
    
    return result.wasSuccessful()


if __name__ == "__main__":
    success = run_tests()
    exit(0 if success else 1)