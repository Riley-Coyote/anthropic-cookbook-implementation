"""Test suite for agent patterns."""

import pytest
import time
import logging
from unittest.mock import Mock, patch

from agents.basic_workflows import ChainWorkflow, ParallelWorkflow, RouteWorkflow
from agents.evaluator_optimizer import EvaluatorOptimizer, EvaluationStatus
from agents.orchestrator_workers import FlexibleOrchestrator, TaskParser
from agents.utils import LLMClient, extract_xml


class TestBasicWorkflows:
    """Test basic workflow patterns."""
    
    def setup_method(self):
        """Set up test fixtures."""
        # Mock LLM client
        self.mock_client = Mock(spec=LLMClient)
        self.mock_client.call_with_retries.return_value = "Test response"
        
    def test_chain_workflow(self):
        """Test chain workflow execution."""
        workflow = ChainWorkflow(self.mock_client)
        workflow.add_step("Step 1 prompt", "First step")
        workflow.add_step("Step 2 prompt", "Second step")
        
        result = workflow.execute("Initial input")
        
        assert result.success is True
        assert result.result == "Test response"
        assert result.metadata['steps_executed'] == 2
        assert len(result.metadata['step_results']) == 2
    
    def test_parallel_workflow(self):
        """Test parallel workflow execution."""
        workflow = ParallelWorkflow(self.mock_client, max_workers=2)
        
        inputs = ["Input 1", "Input 2", "Input 3"]
        result = workflow.execute("Test prompt", inputs)
        
        assert result.success is True
        assert len(result.result) == 3
        assert result.metadata['total_inputs'] == 3
        assert result.metadata['successful_results'] == 3
    
    def test_route_workflow(self):
        """Test routing workflow execution."""
        workflow = RouteWorkflow(self.mock_client)
        workflow.add_route("route1", "Route 1 prompt", "First route")
        workflow.add_route("route2", "Route 2 prompt", "Second route")
        
        # Mock routing response
        self.mock_client.call_with_retries.side_effect = [
            "<reasoning>Test reasoning</reasoning><selection>route1</selection>",
            "Final response"
        ]
        
        result = workflow.execute("Test input")
        
        assert result.success is True
        assert result.result == "Final response"
        assert result.metadata['selected_route'] == "route1"


class TestEvaluatorOptimizer:
    """Test evaluator-optimizer pattern."""
    
    def setup_method(self):
        """Set up test fixtures."""
        self.mock_client = Mock(spec=LLMClient)
        self.optimizer = EvaluatorOptimizer(self.mock_client, max_iterations=3)
    
    def test_successful_optimization(self):
        """Test optimization that succeeds."""
        # Mock responses: generation, evaluation (pass)
        self.mock_client.call_with_retries.side_effect = [
            "<thoughts>Initial thoughts</thoughts><response>Initial solution</response>",
            "<evaluation>PASS</evaluation><feedback>Good solution</feedback>"
        ]
        
        result = self.optimizer.optimize(
            "Test task",
            "Evaluator prompt",
            "Generator prompt"
        )
        
        assert result.success is True
        assert result.final_result == "Initial solution"
        assert result.iterations == 1
        assert len(result.generation_steps) == 1
        assert len(result.evaluation_steps) == 1
    
    def test_iterative_optimization(self):
        """Test optimization requiring multiple iterations."""
        # Mock responses: gen1, eval1 (fail), gen2, eval2 (pass)
        self.mock_client.call_with_retries.side_effect = [
            "<thoughts>First thoughts</thoughts><response>First attempt</response>",
            "<evaluation>NEEDS_IMPROVEMENT</evaluation><feedback>Needs work</feedback>",
            "<thoughts>Second thoughts</thoughts><response>Second attempt</response>",
            "<evaluation>PASS</evaluation><feedback>Much better</feedback>"
        ]
        
        result = self.optimizer.optimize(
            "Test task",
            "Evaluator prompt", 
            "Generator prompt"
        )
        
        assert result.success is True
        assert result.final_result == "Second attempt"
        assert result.iterations == 2
        assert len(result.generation_steps) == 2
        assert len(result.evaluation_steps) == 2


class TestOrchestratorWorkers:
    """Test orchestrator-workers pattern."""
    
    def setup_method(self):
        """Set up test fixtures."""
        self.mock_client = Mock(spec=LLMClient)
        self.orchestrator = FlexibleOrchestrator(
            "Orchestrator prompt: {task}",
            "Worker prompt: {task_description}",
            self.mock_client,
            max_workers=2
        )
    
    def test_task_parsing(self):
        """Test XML task parsing."""
        tasks_xml = """
        <task>
        <type>analysis</type>
        <description>Analyze the data</description>
        <priority>1</priority>
        </task>
        <task>
        <type>summary</type>
        <description>Summarize findings</description>
        </task>
        """
        
        tasks = TaskParser.parse_tasks(tasks_xml)
        
        assert len(tasks) == 2
        assert tasks[0].task_type == "analysis"
        assert tasks[0].description == "Analyze the data"
        assert tasks[0].priority == 1
        assert tasks[1].task_type == "summary"
        assert tasks[1].priority == 1  # Default priority
    
    def test_orchestration_process(self):
        """Test complete orchestration process."""
        # Mock orchestrator response
        orchestrator_response = """
        <analysis>Breaking down the task</analysis>
        <tasks>
        <task>
        <type>research</type>
        <description>Research the topic</description>
        </task>
        <task>
        <type>write</type>
        <description>Write the report</description>
        </task>
        </tasks>
        """
        
        # Mock worker responses
        worker_responses = [
            "<response>Research completed</response>",
            "<response>Report written</response>"
        ]
        
        self.mock_client.call_with_retries.side_effect = [orchestrator_response] + worker_responses
        
        result = self.orchestrator.process("Test task", {})
        
        assert result.success is True
        assert result.analysis == "Breaking down the task"
        assert len(result.worker_results) == 2
        assert result.successful_tasks == 2
        assert result.failed_tasks == 0


class TestUtilities:
    """Test utility functions."""
    
    def test_extract_xml(self):
        """Test XML extraction."""
        text = "<test>Hello World</test>"
        result = extract_xml(text, "test")
        assert result == "Hello World"
        
        # Test missing tag
        result = extract_xml(text, "missing")
        assert result == ""
    
    def test_llm_client_initialization(self):
        """Test LLM client initialization."""
        with patch.dict('os.environ', {'ANTHROPIC_API_KEY': 'test-key'}):
            client = LLMClient()
            assert client.api_key == 'test-key'
            assert client.model == "claude-3-5-sonnet-20241022"


if __name__ == "__main__":
    # Run tests
    pytest.main([__file__, "-v"])