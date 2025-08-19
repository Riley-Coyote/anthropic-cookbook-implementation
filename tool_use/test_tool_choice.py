#!/usr/bin/env python3
"""
Test Tool Choice Implementation
"""

import pytest
from unittest.mock import Mock, patch
from tool_choice import (
    ToolChoiceManager, ToolRepository, ToolChoiceStrategy,
    ToolExecutionResult, ConversationTurn
)


class TestToolRepository:
    """Test ToolRepository functionality"""
    
    @pytest.fixture
    def repository(self):
        """Create a ToolRepository instance"""
        return ToolRepository()
    
    def test_default_tools_registered(self, repository):
        """Test that default tools are registered"""
        expected_tools = [
            "web_search", "calculator", "analyze_sentiment", 
            "save_note", "get_weather"
        ]
        
        for tool_name in expected_tools:
            assert tool_name in repository.tools
            assert "function" in repository.tools[tool_name]
            assert "schema" in repository.tools[tool_name]
    
    def test_register_tool(self, repository):
        """Test registering a custom tool"""
        def custom_tool(arg1):
            return f"Custom result: {arg1}"
        
        schema = {
            "name": "custom_tool",
            "description": "A custom test tool",
            "input_schema": {
                "type": "object",
                "properties": {
                    "arg1": {"type": "string"}
                },
                "required": ["arg1"]
            }
        }
        
        repository.register_tool("custom_tool", custom_tool, schema)
        
        assert "custom_tool" in repository.tools
        assert repository.tools["custom_tool"]["function"] == custom_tool
        assert repository.tools["custom_tool"]["schema"] == schema
    
    def test_get_tool_schemas_all(self, repository):
        """Test getting all tool schemas"""
        schemas = repository.get_tool_schemas()
        
        assert len(schemas) == 5  # Default tools
        tool_names = [schema["name"] for schema in schemas]
        assert "web_search" in tool_names
        assert "calculator" in tool_names
    
    def test_get_tool_schemas_specific(self, repository):
        """Test getting specific tool schemas"""
        schemas = repository.get_tool_schemas(["web_search", "calculator"])
        
        assert len(schemas) == 2
        tool_names = [schema["name"] for schema in schemas]
        assert "web_search" in tool_names
        assert "calculator" in tool_names
        assert "analyze_sentiment" not in tool_names
    
    def test_execute_tool_success(self, repository):
        """Test successful tool execution"""
        result = repository.execute_tool("calculator", {"expression": "2 + 3"})
        
        assert result.success is True
        assert result.tool_name == "calculator"
        assert "5" in str(result.result)
        assert result.error is None
        assert result.execution_time >= 0
    
    def test_execute_tool_not_found(self, repository):
        """Test executing non-existent tool"""
        result = repository.execute_tool("nonexistent", {})
        
        assert result.success is False
        assert result.tool_name == "nonexistent"
        assert "not found" in result.error
        assert result.result is None
    
    def test_execute_tool_exception(self, repository):
        """Test tool execution with exception"""
        # Calculator with invalid expression should raise exception
        result = repository.execute_tool("calculator", {"expression": "invalid"})
        
        assert result.success is False
        assert result.tool_name == "calculator"
        assert result.error is not None
        assert result.result is None
    
    def test_web_search_tool(self, repository):
        """Test web search tool functionality"""
        result = repository.execute_tool("web_search", {"topic": "AI"})
        
        assert result.success is True
        assert "AI" in str(result.result)
        assert "developments" in str(result.result)
    
    def test_sentiment_analysis_tool(self, repository):
        """Test sentiment analysis tool functionality"""
        # Positive sentiment
        result = repository.execute_tool("analyze_sentiment", {"text": "This is amazing and wonderful!"})
        assert result.success is True
        assert "POSITIVE" in str(result.result)
        
        # Negative sentiment
        result = repository.execute_tool("analyze_sentiment", {"text": "This is terrible and awful!"})
        assert result.success is True
        assert "NEGATIVE" in str(result.result)
        
        # Neutral sentiment
        result = repository.execute_tool("analyze_sentiment", {"text": "The weather is okay today."})
        assert result.success is True
        assert "NEUTRAL" in str(result.result)
    
    def test_save_note_tool(self, repository):
        """Test save note tool functionality"""
        result = repository.execute_tool("save_note", {
            "title": "Test Note",
            "content": "Test content",
            "category": "test"
        })
        
        assert result.success is True
        assert "saved successfully" in str(result.result)
        assert "Test Note" in str(result.result)
    
    def test_weather_tool(self, repository):
        """Test weather tool functionality"""
        result = repository.execute_tool("get_weather", {"location": "San Francisco"})
        
        assert result.success is True
        assert "San Francisco" in str(result.result)
        assert "°F" in str(result.result)


class TestToolChoiceManager:
    """Test ToolChoiceManager functionality"""
    
    @pytest.fixture
    def mock_client(self):
        """Mock Anthropic client"""
        with patch('tool_choice.Anthropic') as mock_client:
            # Mock response structure
            mock_response = Mock()
            mock_response.content = [Mock()]
            mock_response.content[0].text = "Test response from Claude"
            mock_response.stop_reason = "end_turn"
            
            mock_client.return_value.messages.create.return_value = mock_response
            yield mock_client
    
    @pytest.fixture
    def manager(self, mock_client):
        """Create a ToolChoiceManager instance"""
        return ToolChoiceManager(api_key="test_key")
    
    def test_init_with_api_key(self, mock_client):
        """Test initialization with API key"""
        manager = ToolChoiceManager(api_key="test_key")
        assert manager.api_key == "test_key"
        assert manager.model_name == "claude-3-sonnet-20240229"
    
    def test_get_tool_choice_param_auto(self, manager):
        """Test getting tool choice parameter for AUTO strategy"""
        param = manager._get_tool_choice_param(ToolChoiceStrategy.AUTO)
        assert param == {"type": "auto"}
    
    def test_get_tool_choice_param_tool(self, manager):
        """Test getting tool choice parameter for TOOL strategy"""
        param = manager._get_tool_choice_param(ToolChoiceStrategy.TOOL, "calculator")
        assert param == {"type": "tool", "name": "calculator"}
    
    def test_get_tool_choice_param_tool_no_name(self, manager):
        """Test getting tool choice parameter for TOOL strategy without tool name"""
        with pytest.raises(ValueError, match="forced_tool must be specified"):
            manager._get_tool_choice_param(ToolChoiceStrategy.TOOL)
    
    def test_get_tool_choice_param_any(self, manager):
        """Test getting tool choice parameter for ANY strategy"""
        param = manager._get_tool_choice_param(ToolChoiceStrategy.ANY)
        assert param == {"type": "any"}
    
    def test_get_system_prompt(self, manager):
        """Test getting system prompt for different strategies"""
        # AUTO strategy
        prompt = manager._get_system_prompt(ToolChoiceStrategy.AUTO)
        assert "helpful assistant" in prompt.lower()
        assert "current date" in prompt.lower()
        
        # TOOL strategy
        prompt = manager._get_system_prompt(ToolChoiceStrategy.TOOL)
        assert "must use the specified tool" in prompt.lower()
        
        # ANY strategy
        prompt = manager._get_system_prompt(ToolChoiceStrategy.ANY)
        assert "must use one of the available tools" in prompt.lower()
    
    def test_get_system_prompt_with_custom_instructions(self, manager):
        """Test system prompt with custom instructions"""
        custom_instructions = "Always be very detailed in responses."
        prompt = manager._get_system_prompt(ToolChoiceStrategy.AUTO, custom_instructions)
        
        assert custom_instructions in prompt
        assert "Today's date" in prompt
    
    def test_chat_with_auto_choice(self, manager):
        """Test chat with AUTO choice strategy"""
        response = manager.chat_with_auto_choice(
            "What's 5 + 3?",
            verbose=False
        )
        
        assert isinstance(response, str)
        assert len(response) > 0
        
        # Check conversation history
        assert len(manager.conversation_history) == 1
        turn = manager.conversation_history[0]
        assert turn.user_message == "What's 5 + 3?"
        assert turn.strategy_used == ToolChoiceStrategy.AUTO
    
    def test_chat_with_forced_tool(self, manager):
        """Test chat with TOOL choice strategy"""
        response = manager.chat_with_forced_tool(
            "Analyze the sentiment of this happy message!",
            forced_tool="analyze_sentiment",
            verbose=False
        )
        
        assert isinstance(response, str)
        assert len(response) > 0
        
        # Check conversation history
        assert len(manager.conversation_history) == 1
        turn = manager.conversation_history[0]
        assert turn.strategy_used == ToolChoiceStrategy.TOOL
    
    def test_chat_with_any_tool(self, manager):
        """Test chat with ANY tool choice strategy"""
        response = manager.chat_with_any_tool(
            "Calculate something for me",
            verbose=False
        )
        
        assert isinstance(response, str)
        assert len(response) > 0
        
        # Check conversation history
        assert len(manager.conversation_history) == 1
        turn = manager.conversation_history[0]
        assert turn.strategy_used == ToolChoiceStrategy.ANY
    
    def test_chat_with_tool_use_response(self, manager):
        """Test chat with tool use in Claude's response"""
        # Mock a response that includes tool use
        mock_response = Mock()
        mock_response.stop_reason = "tool_use"
        
        # Mock tool use block
        mock_tool_use = Mock()
        mock_tool_use.type = "tool_use"
        mock_tool_use.name = "calculator"
        mock_tool_use.input = {"expression": "5 + 3"}
        mock_tool_use.id = "tool_123"
        
        mock_response.content = [mock_tool_use]
        
        # Mock final response after tool execution
        mock_final_response = Mock()
        mock_final_response.stop_reason = "end_turn"
        mock_final_text = Mock()
        mock_final_text.text = "The result is 8"
        mock_final_response.content = [mock_final_text]
        
        # Set up the mock to return tool use first, then final response
        manager.client.messages.create.side_effect = [mock_response, mock_final_response]
        
        response = manager.chat_with_auto_choice("What's 5 + 3?", verbose=False)
        
        assert response == "The result is 8"
        
        # Verify tool was recorded in conversation history
        turn = manager.conversation_history[0]
        assert "calculator" in turn.tools_used
    
    def test_demonstrate_all_strategies(self, manager):
        """Test demonstrating all strategies with same message"""
        message = "Analyze this happy text!"
        
        # Mock different responses for different strategies
        responses = [
            "AUTO response",
            "TOOL response", 
            "ANY response"
        ]
        
        mock_responses = []
        for response_text in responses:
            mock_response = Mock()
            mock_response.stop_reason = "end_turn"
            mock_content = Mock()
            mock_content.text = response_text
            mock_response.content = [mock_content]
            mock_responses.append(mock_response)
        
        manager.client.messages.create.side_effect = mock_responses
        
        results = manager.demonstrate_all_strategies(message)
        
        assert "auto" in results
        assert "tool_sentiment" in results  
        assert "any" in results
        assert results["auto"] == "AUTO response"
        assert results["tool_sentiment"] == "TOOL response"
        assert results["any"] == "ANY response"
    
    def test_get_conversation_stats_empty(self, manager):
        """Test getting conversation stats with no history"""
        stats = manager.get_conversation_stats()
        
        assert "No conversations recorded" in stats["message"]
    
    def test_get_conversation_stats_with_history(self, manager):
        """Test getting conversation stats with conversation history"""
        # Add some mock conversation history
        turn1 = ConversationTurn(
            user_message="Test 1",
            claude_response="Response 1",
            tools_used=["calculator"],
            strategy_used=ToolChoiceStrategy.AUTO
        )
        turn2 = ConversationTurn(
            user_message="Test 2", 
            claude_response="Response 2",
            tools_used=["web_search", "analyze_sentiment"],
            strategy_used=ToolChoiceStrategy.ANY
        )
        
        manager.conversation_history.extend([turn1, turn2])
        
        stats = manager.get_conversation_stats()
        
        assert stats["total_conversations"] == 2
        assert stats["strategy_distribution"]["auto"] == 1
        assert stats["strategy_distribution"]["any"] == 1
        assert stats["tool_usage"]["calculator"] == 1
        assert stats["tool_usage"]["web_search"] == 1
        assert stats["tool_usage"]["analyze_sentiment"] == 1
    
    def test_run_comparative_analysis(self, manager):
        """Test running comparative analysis"""
        # Mock responses for all test scenarios
        mock_responses = []
        num_scenarios = 4  # From the test scenarios in the method
        strategies_per_scenario = 3  # AUTO, TOOL, ANY
        
        for i in range(num_scenarios * strategies_per_scenario):
            mock_response = Mock()
            mock_response.stop_reason = "end_turn" 
            mock_content = Mock()
            mock_content.text = f"Response {i}"
            mock_response.content = [mock_content]
            mock_responses.append(mock_response)
        
        manager.client.messages.create.side_effect = mock_responses
        
        analysis = manager.run_comparative_analysis()
        
        assert "scenarios" in analysis
        assert "summary" in analysis
        assert len(analysis["scenarios"]) == 4
        
        # Check summary statistics
        summary = analysis["summary"]
        assert "auto_used_tools" in summary
        assert "tool_forced_correctly" in summary
        assert "any_used_tools" in summary


class TestDataModels:
    """Test data models"""
    
    def test_tool_execution_result(self):
        """Test ToolExecutionResult model"""
        result = ToolExecutionResult(
            tool_name="test_tool",
            success=True,
            result="Test result",
            execution_time=0.5
        )
        
        assert result.tool_name == "test_tool"
        assert result.success is True
        assert result.result == "Test result"
        assert result.error is None
        assert result.execution_time == 0.5
        assert result.timestamp is not None
    
    def test_conversation_turn(self):
        """Test ConversationTurn model"""
        turn = ConversationTurn(
            user_message="Test message",
            claude_response="Test response",
            tools_used=["tool1", "tool2"],
            strategy_used=ToolChoiceStrategy.AUTO
        )
        
        assert turn.user_message == "Test message"
        assert turn.claude_response == "Test response"
        assert turn.tools_used == ["tool1", "tool2"]
        assert turn.strategy_used == ToolChoiceStrategy.AUTO
        assert turn.timestamp is not None


class TestIntegration:
    """Integration tests"""
    
    def test_end_to_end_tool_execution(self):
        """Test end-to-end tool execution flow"""
        repository = ToolRepository()
        
        # Test calculator
        result = repository.execute_tool("calculator", {"expression": "(10 + 5) * 2"})
        assert result.success is True
        assert "30" in str(result.result)
        
        # Test sentiment analysis with different inputs
        positive_result = repository.execute_tool(
            "analyze_sentiment", 
            {"text": "I love this amazing wonderful product!"}
        )
        assert positive_result.success is True
        assert "POSITIVE" in str(positive_result.result)
        
        negative_result = repository.execute_tool(
            "analyze_sentiment",
            {"text": "I hate this terrible awful experience!"}
        )
        assert negative_result.success is True
        assert "NEGATIVE" in str(negative_result.result)
        
        # Test web search
        search_result = repository.execute_tool("web_search", {"topic": "cryptocurrency"})
        assert search_result.success is True
        assert "cryptocurrency" in str(search_result.result).lower()
    
    def test_strategy_comparison_simulation(self):
        """Test comparing different strategies in a simulated environment"""
        # This test simulates how different strategies would behave
        # without actually calling the Anthropic API
        
        repository = ToolRepository()
        
        # Simulate AUTO strategy decision making
        # AUTO should use calculator for math questions
        math_query = "What's 15% of 250?"
        calc_result = repository.execute_tool("calculator", {"expression": "250 * 0.15"})
        assert calc_result.success is True
        assert "37.5" in str(calc_result.result)
        
        # AUTO should use sentiment analysis for emotion-related queries  
        emotion_query = "I'm feeling really excited about this!"
        sentiment_result = repository.execute_tool("analyze_sentiment", {"text": emotion_query})
        assert sentiment_result.success is True
        assert "POSITIVE" in str(sentiment_result.result)
        
        # TOOL strategy would force use of specified tool regardless of query
        # (This would be handled by the ToolChoiceManager in real usage)
        
        # ANY strategy would pick the most appropriate available tool
        # (Similar to AUTO but must pick something)


if __name__ == "__main__":
    pytest.main([__file__])