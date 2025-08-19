#!/usr/bin/env python3
"""
Test Parallel Tools Implementation
"""

import pytest
import time
from unittest.mock import Mock, patch
from concurrent.futures import Future
from parallel_tools import (
    ParallelToolExecutor, BatchToolManager, ToolCall, ToolResult, 
    BatchToolResult, ToolRegistry
)


class TestToolCall:
    """Test ToolCall data class"""
    
    def test_tool_call_creation(self):
        """Test creating a ToolCall"""
        call = ToolCall("test_tool", {"arg1": "value1"})
        
        assert call.name == "test_tool"
        assert call.arguments == {"arg1": "value1"}
        assert call.call_id is not None
        assert "test_tool_" in call.call_id
    
    def test_tool_call_with_custom_id(self):
        """Test creating ToolCall with custom ID"""
        call = ToolCall("test_tool", {"arg1": "value1"}, call_id="custom_id")
        
        assert call.call_id == "custom_id"


class TestToolResult:
    """Test ToolResult data class"""
    
    def test_tool_result_success(self):
        """Test successful ToolResult"""
        result = ToolResult(
            call_id="test_id",
            tool_name="test_tool",
            success=True,
            result="Success result",
            execution_time=0.1
        )
        
        assert result.call_id == "test_id"
        assert result.tool_name == "test_tool"
        assert result.success is True
        assert result.result == "Success result"
        assert result.error is None
        assert result.execution_time == 0.1
    
    def test_tool_result_failure(self):
        """Test failed ToolResult"""
        result = ToolResult(
            call_id="test_id",
            tool_name="test_tool",
            success=False,
            error="Test error"
        )
        
        assert result.success is False
        assert result.error == "Test error"
        assert result.result is None


class TestToolRegistry:
    """Test ToolRegistry functionality"""
    
    @pytest.fixture
    def registry(self):
        """Create a ToolRegistry instance"""
        return ToolRegistry()
    
    def test_register_tool(self, registry):
        """Test registering a tool"""
        def test_func(arg1):
            return f"Result: {arg1}"
        
        schema = {"name": "test_tool", "description": "Test tool"}
        registry.register_tool("test_tool", test_func, schema)
        
        assert "test_tool" in registry.tools
        assert registry.get_tool("test_tool") == test_func
        assert registry.get_tool_schema("test_tool") == schema
    
    def test_unregister_tool(self, registry):
        """Test unregistering a tool"""
        def test_func():
            return "test"
        
        schema = {"name": "test_tool"}
        registry.register_tool("test_tool", test_func, schema)
        
        assert "test_tool" in registry.tools
        registry.unregister_tool("test_tool")
        assert "test_tool" not in registry.tools
    
    def test_get_nonexistent_tool(self, registry):
        """Test getting non-existent tool"""
        assert registry.get_tool("nonexistent") is None
        assert registry.get_tool_schema("nonexistent") is None
    
    def test_list_tools(self, registry):
        """Test listing tools"""
        def func1():
            return "1"
        def func2():
            return "2"
        
        registry.register_tool("tool1", func1, {"name": "tool1"})
        registry.register_tool("tool2", func2, {"name": "tool2"})
        
        tools = registry.list_tools()
        assert "tool1" in tools
        assert "tool2" in tools
        assert len(tools) == 2
    
    def test_get_all_schemas(self, registry):
        """Test getting all schemas"""
        schema1 = {"name": "tool1", "description": "First tool"}
        schema2 = {"name": "tool2", "description": "Second tool"}
        
        registry.register_tool("tool1", lambda: None, schema1)
        registry.register_tool("tool2", lambda: None, schema2)
        
        schemas = registry.get_all_schemas()
        assert len(schemas) == 2
        assert schema1 in schemas
        assert schema2 in schemas


class TestParallelToolExecutor:
    """Test ParallelToolExecutor functionality"""
    
    @pytest.fixture
    def executor(self):
        """Create a ParallelToolExecutor instance"""
        executor = ParallelToolExecutor(max_workers=2, timeout=1.0)
        
        # Register a test tool
        def test_tool(message):
            return f"Test result: {message}"
        
        test_schema = {
            "name": "test_tool",
            "description": "Test tool for testing",
            "input_schema": {
                "type": "object",
                "properties": {
                    "message": {"type": "string"}
                },
                "required": ["message"]
            }
        }
        
        executor.registry.register_tool("test_tool", test_tool, test_schema)
        return executor
    
    def test_execute_single_tool_success(self, executor):
        """Test successful single tool execution"""
        call = ToolCall("test_tool", {"message": "hello"})
        result = executor.execute_single_tool(call)
        
        assert result.success is True
        assert result.result == "Test result: hello"
        assert result.error is None
        assert result.execution_time >= 0
    
    def test_execute_single_tool_not_found(self, executor):
        """Test single tool execution with non-existent tool"""
        call = ToolCall("nonexistent_tool", {})
        result = executor.execute_single_tool(call)
        
        assert result.success is False
        assert "not found" in result.error
        assert result.result is None
    
    def test_execute_single_tool_exception(self, executor):
        """Test single tool execution with exception"""
        def failing_tool():
            raise ValueError("Test error")
        
        executor.registry.register_tool("failing_tool", failing_tool, {"name": "failing_tool"})
        
        call = ToolCall("failing_tool", {})
        result = executor.execute_single_tool(call)
        
        assert result.success is False
        assert "Test error" in result.error
        assert result.result is None
    
    def test_execute_parallel_tools_empty(self, executor):
        """Test parallel execution with empty list"""
        result = executor.execute_parallel_tools([])
        
        assert result.total_calls == 0
        assert result.successful_calls == 0
        assert result.failed_calls == 0
        assert len(result.results) == 0
    
    def test_execute_parallel_tools_success(self, executor):
        """Test successful parallel execution"""
        calls = [
            ToolCall("test_tool", {"message": "first"}),
            ToolCall("test_tool", {"message": "second"}),
        ]
        
        batch_result = executor.execute_parallel_tools(calls)
        
        assert batch_result.total_calls == 2
        assert batch_result.successful_calls == 2
        assert batch_result.failed_calls == 0
        assert len(batch_result.results) == 2
        
        # Check results
        results = {r.result for r in batch_result.results}
        assert "Test result: first" in results
        assert "Test result: second" in results
    
    def test_execute_parallel_tools_mixed_results(self, executor):
        """Test parallel execution with mixed success/failure"""
        calls = [
            ToolCall("test_tool", {"message": "success"}),
            ToolCall("nonexistent_tool", {}),
        ]
        
        batch_result = executor.execute_parallel_tools(calls)
        
        assert batch_result.total_calls == 2
        assert batch_result.successful_calls == 1
        assert batch_result.failed_calls == 1
        assert len(batch_result.results) == 2
    
    def test_execution_history(self, executor):
        """Test execution history tracking"""
        assert len(executor.execution_history) == 0
        
        calls = [ToolCall("test_tool", {"message": "test"})]
        executor.execute_parallel_tools(calls)
        
        assert len(executor.execution_history) == 1
        assert executor.execution_history[0].total_calls == 1


class TestBatchToolManager:
    """Test BatchToolManager functionality"""
    
    @pytest.fixture
    def mock_client(self):
        """Mock Anthropic client"""
        with patch('parallel_tools.Anthropic') as mock_client:
            # Mock response structure
            mock_response = Mock()
            mock_response.content = [Mock()]
            mock_response.content[0].text = "Test response"
            mock_response.stop_reason = "end_turn"
            
            mock_client.return_value.messages.create.return_value = mock_response
            yield mock_client
    
    @pytest.fixture
    def manager(self, mock_client):
        """Create a BatchToolManager instance"""
        return BatchToolManager(api_key="test_key")
    
    def test_init_with_api_key(self, mock_client):
        """Test initialization with API key"""
        manager = BatchToolManager(api_key="test_key")
        assert manager.api_key == "test_key"
        assert manager.model_name == "claude-3-7-sonnet-20250219"
    
    def test_get_tools_for_claude(self, manager):
        """Test getting tool definitions for Claude"""
        tools = manager.get_tools_for_claude()
        
        # Should include individual tools + batch tool
        tool_names = [tool["name"] for tool in tools]
        assert "batch_tool" in tool_names
        assert "get_weather" in tool_names
        assert "get_time" in tool_names
        assert "get_news" in tool_names
        assert "get_stock_price" in tool_names
    
    def test_process_individual_tool_call(self, manager):
        """Test processing individual tool call"""
        result = manager.process_tool_call("get_weather", {"location": "San Francisco"})
        
        assert isinstance(result, str)
        assert "San Francisco" in result
    
    def test_process_batch_tool_call(self, manager):
        """Test processing batch tool call"""
        tool_input = {
            "invocations": [
                {
                    "name": "get_weather",
                    "arguments": '{"location": "San Francisco"}'
                },
                {
                    "name": "get_time",
                    "arguments": '{"location": "New York"}'
                }
            ]
        }
        
        result = manager.process_tool_call("batch_tool", tool_input)
        
        assert isinstance(result, str)
        assert "Batch execution completed" in result
        assert "San Francisco" in result
        assert "New York" in result
    
    def test_process_batch_tool_no_invocations(self, manager):
        """Test processing batch tool with no invocations"""
        result = manager.process_tool_call("batch_tool", {})
        
        assert "No tool invocations provided" in result
    
    def test_process_batch_tool_invalid_json(self, manager):
        """Test processing batch tool with invalid JSON"""
        tool_input = {
            "invocations": [
                {
                    "name": "get_weather",
                    "arguments": 'invalid json'
                }
            ]
        }
        
        result = manager.process_tool_call("batch_tool", tool_input)
        
        assert "Error parsing" in result
    
    def test_process_unknown_tool(self, manager):
        """Test processing unknown tool"""
        result = manager.process_tool_call("unknown_tool", {})
        
        # Should fall back to individual tool processing
        assert "Error" in result or "not found" in result
    
    def test_get_execution_statistics_no_history(self, manager):
        """Test getting statistics with no execution history"""
        stats = manager.get_execution_statistics()
        
        assert "No executions recorded" in stats["message"]
    
    def test_get_execution_statistics_with_history(self, manager):
        """Test getting statistics with execution history"""
        # Execute some tools to create history
        manager.process_tool_call("get_weather", {"location": "Test"})
        
        stats = manager.get_execution_statistics()
        
        assert "total_batches" in stats
        assert "registered_tools" in stats
        assert isinstance(stats["registered_tools"], list)


class TestIntegration:
    """Integration tests"""
    
    def test_end_to_end_parallel_execution(self):
        """Test end-to-end parallel tool execution"""
        executor = ParallelToolExecutor()
        
        # Register multiple test tools
        def add_tool(a, b):
            return a + b
        
        def multiply_tool(a, b):
            return a * b
        
        def sleep_tool(seconds):
            time.sleep(seconds)
            return f"Slept for {seconds} seconds"
        
        executor.registry.register_tool("add", add_tool, {"name": "add"})
        executor.registry.register_tool("multiply", multiply_tool, {"name": "multiply"})
        executor.registry.register_tool("sleep", sleep_tool, {"name": "sleep"})
        
        # Create parallel calls
        calls = [
            ToolCall("add", {"a": 5, "b": 3}),
            ToolCall("multiply", {"a": 4, "b": 7}),
            ToolCall("sleep", {"seconds": 0.1}),  # Short sleep to test parallelism
        ]
        
        start_time = time.time()
        batch_result = executor.execute_parallel_tools(calls)
        end_time = time.time()
        
        # Verify results
        assert batch_result.total_calls == 3
        assert batch_result.successful_calls == 3
        assert batch_result.failed_calls == 0
        
        # Check that parallel execution was faster than sequential would be
        # (should be less than 0.3 seconds if truly parallel, vs 0.1+ if sequential)
        assert end_time - start_time < 0.3
        
        # Verify specific results
        results = {r.tool_name: r.result for r in batch_result.results}
        assert results["add"] == 8
        assert results["multiply"] == 28
        assert "Slept for 0.1" in results["sleep"]


if __name__ == "__main__":
    pytest.main([__file__])