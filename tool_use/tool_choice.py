#!/usr/bin/env python3
"""
Tool Choice Implementation for Claude
Based on the Anthropic Cookbook tool_choice.ipynb example

This module provides production-ready tool choice strategies that control
how Claude selects and uses tools. It implements three main strategies:
- AUTO: Let Claude decide whether to use tools
- TOOL: Force Claude to use a specific tool
- ANY: Force Claude to use one of the provided tools
"""

import os
import json
import logging
from typing import Dict, Any, Optional, List, Callable, Union
from dataclasses import dataclass, field
from enum import Enum
from datetime import datetime, date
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


class ToolChoiceStrategy(Enum):
    """Tool choice strategies"""
    AUTO = "auto"
    TOOL = "tool" 
    ANY = "any"


@dataclass
class ToolExecutionResult:
    """Result of tool execution"""
    tool_name: str
    success: bool
    result: Optional[Any] = None
    error: Optional[str] = None
    execution_time: float = 0.0
    timestamp: str = field(default_factory=lambda: datetime.now().isoformat())


@dataclass
class ConversationTurn:
    """Single conversation turn record"""
    user_message: str
    claude_response: str
    tools_used: List[str]
    strategy_used: ToolChoiceStrategy
    timestamp: str = field(default_factory=lambda: datetime.now().isoformat())


class ToolRepository:
    """Repository of available tools with their implementations"""
    
    def __init__(self):
        self.tools: Dict[str, Dict[str, Any]] = {}
        self._register_default_tools()
    
    def _register_default_tools(self):
        """Register default demonstration tools"""
        
        # Web search tool (simulated)
        def web_search(topic: str) -> str:
            """Simulate web search"""
            search_results = {
                "ai": "Latest AI developments show significant progress in language models and computer vision.",
                "weather": "Current weather patterns show seasonal variations across different regions.",
                "stock": "Stock markets are showing mixed signals with tech stocks performing variably.",
                "news": "Breaking news: Various significant events are developing worldwide.",
                "crypto": "Cryptocurrency markets are experiencing typical volatility with regulatory discussions ongoing."
            }
            
            topic_lower = topic.lower()
            for key, result in search_results.items():
                if key in topic_lower:
                    return f"Search results for '{topic}': {result}"
            
            return f"Search results for '{topic}': Found general information about your query."
        
        web_search_schema = {
            "name": "web_search",
            "description": "A tool to retrieve up-to-date information on a given topic by searching the web. Use when current/recent information is needed.",
            "input_schema": {
                "type": "object",
                "properties": {
                    "topic": {
                        "type": "string",
                        "description": "The topic to search the web for"
                    },
                },
                "required": ["topic"]
            }
        }
        
        # Calculator tool
        def calculator(expression: str) -> str:
            """Safe calculator for basic arithmetic"""
            try:
                # Basic safety check - only allow numbers and basic operators
                allowed_chars = "0123456789+-*/.() "
                if not all(c in allowed_chars for c in expression):
                    return "Error: Only basic arithmetic operations are allowed"
                
                result = eval(expression)
                return f"Result: {result}"
            except Exception as e:
                return f"Error: {str(e)}"
        
        calculator_schema = {
            "name": "calculator",
            "description": "Performs basic arithmetic calculations. Use for mathematical computations.",
            "input_schema": {
                "type": "object",
                "properties": {
                    "expression": {
                        "type": "string",
                        "description": "Mathematical expression to evaluate (e.g., '2 + 3 * 4')"
                    },
                },
                "required": ["expression"]
            }
        }
        
        # Sentiment analysis tool
        def analyze_sentiment(text: str) -> str:
            """Simulate sentiment analysis"""
            positive_words = ["good", "great", "excellent", "amazing", "wonderful", "fantastic", "love", "happy"]
            negative_words = ["bad", "terrible", "awful", "hate", "sad", "angry", "disappointed"]
            
            text_lower = text.lower()
            positive_count = sum(1 for word in positive_words if word in text_lower)
            negative_count = sum(1 for word in negative_words if word in text_lower)
            
            if positive_count > negative_count:
                return f"Sentiment Analysis: POSITIVE (confidence: {min(positive_count * 0.3, 1.0):.1f})"
            elif negative_count > positive_count:
                return f"Sentiment Analysis: NEGATIVE (confidence: {min(negative_count * 0.3, 1.0):.1f})"
            else:
                return "Sentiment Analysis: NEUTRAL (confidence: 0.8)"
        
        sentiment_schema = {
            "name": "analyze_sentiment",
            "description": "Analyzes the sentiment of a given text. Use to determine emotional tone of text.",
            "input_schema": {
                "type": "object",
                "properties": {
                    "text": {
                        "type": "string",
                        "description": "The text to analyze for sentiment"
                    },
                },
                "required": ["text"]
            }
        }
        
        # Note taking tool
        def save_note(title: str, content: str, category: str = "general") -> str:
            """Simulate saving a note"""
            note_id = f"note_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
            return f"Note saved successfully! ID: {note_id}, Title: '{title}', Category: {category}"
        
        note_schema = {
            "name": "save_note",
            "description": "Saves a note with a title and content. Use when user wants to store information.",
            "input_schema": {
                "type": "object",
                "properties": {
                    "title": {
                        "type": "string",
                        "description": "Title of the note"
                    },
                    "content": {
                        "type": "string",
                        "description": "Content of the note"
                    },
                    "category": {
                        "type": "string",
                        "description": "Category for the note (optional)",
                        "default": "general"
                    }
                },
                "required": ["title", "content"]
            }
        }
        
        # Weather tool (simulated)
        def get_weather(location: str) -> str:
            """Simulate weather information"""
            import random
            temperatures = [65, 70, 75, 80, 85, 72, 68]
            conditions = ["sunny", "cloudy", "partly cloudy", "light rain", "clear"]
            
            temp = random.choice(temperatures)
            condition = random.choice(conditions)
            return f"Weather in {location}: {temp}°F, {condition}"
        
        weather_schema = {
            "name": "get_weather",
            "description": "Gets current weather information for a location.",
            "input_schema": {
                "type": "object",
                "properties": {
                    "location": {
                        "type": "string",
                        "description": "The city/location to get weather for"
                    },
                },
                "required": ["location"]
            }
        }
        
        # Register all tools
        self.register_tool("web_search", web_search, web_search_schema)
        self.register_tool("calculator", calculator, calculator_schema)
        self.register_tool("analyze_sentiment", analyze_sentiment, sentiment_schema)
        self.register_tool("save_note", save_note, note_schema)
        self.register_tool("get_weather", get_weather, weather_schema)
    
    def register_tool(self, name: str, func: Callable, schema: Dict[str, Any]):
        """Register a tool with its function and schema"""
        self.tools[name] = {
            "function": func,
            "schema": schema
        }
        logger.info(f"Registered tool: {name}")
    
    def get_tool_schemas(self, tool_names: Optional[List[str]] = None) -> List[Dict[str, Any]]:
        """Get schemas for specified tools or all tools"""
        if tool_names is None:
            return [tool["schema"] for tool in self.tools.values()]
        
        schemas = []
        for name in tool_names:
            if name in self.tools:
                schemas.append(self.tools[name]["schema"])
        return schemas
    
    def execute_tool(self, tool_name: str, tool_input: Dict[str, Any]) -> ToolExecutionResult:
        """Execute a tool with given input"""
        start_time = datetime.now()
        
        if tool_name not in self.tools:
            return ToolExecutionResult(
                tool_name=tool_name,
                success=False,
                error=f"Tool '{tool_name}' not found"
            )
        
        try:
            tool_func = self.tools[tool_name]["function"]
            result = tool_func(**tool_input)
            
            execution_time = (datetime.now() - start_time).total_seconds()
            
            return ToolExecutionResult(
                tool_name=tool_name,
                success=True,
                result=result,
                execution_time=execution_time
            )
            
        except Exception as e:
            execution_time = (datetime.now() - start_time).total_seconds()
            return ToolExecutionResult(
                tool_name=tool_name,
                success=False,
                error=str(e),
                execution_time=execution_time
            )


class ToolChoiceManager:
    """
    Manager for different tool choice strategies
    """
    
    def __init__(self, api_key: Optional[str] = None, model_name: str = "claude-3-sonnet-20240229"):
        """
        Initialize the tool choice manager
        
        Args:
            api_key: Anthropic API key (uses env var if not provided)
            model_name: Claude model to use
        """
        self.api_key = api_key or os.getenv("ANTHROPIC_API_KEY")
        if not self.api_key:
            raise ValueError("Anthropic API key not provided")
        
        self.client = Anthropic(api_key=self.api_key)
        self.model_name = model_name
        self.tool_repository = ToolRepository()
        self.conversation_history: List[ConversationTurn] = []
    
    def chat_with_auto_choice(self, user_message: str, available_tools: Optional[List[str]] = None, 
                             custom_instructions: str = "", verbose: bool = True) -> str:
        """
        Chat with AUTO tool choice - let Claude decide whether to use tools
        
        Args:
            user_message: User's message
            available_tools: List of available tool names (None for all)
            custom_instructions: Additional instructions for Claude
            verbose: Whether to print detailed output
            
        Returns:
            Claude's final response
        """
        return self._chat_with_strategy(
            user_message=user_message,
            strategy=ToolChoiceStrategy.AUTO,
            available_tools=available_tools,
            custom_instructions=custom_instructions,
            verbose=verbose
        )
    
    def chat_with_forced_tool(self, user_message: str, forced_tool: str, 
                             available_tools: Optional[List[str]] = None,
                             custom_instructions: str = "", verbose: bool = True) -> str:
        """
        Chat with TOOL choice - force Claude to use a specific tool
        
        Args:
            user_message: User's message
            forced_tool: Name of the tool Claude must use
            available_tools: List of available tool names (None for all)
            custom_instructions: Additional instructions for Claude
            verbose: Whether to print detailed output
            
        Returns:
            Claude's final response
        """
        return self._chat_with_strategy(
            user_message=user_message,
            strategy=ToolChoiceStrategy.TOOL,
            forced_tool=forced_tool,
            available_tools=available_tools,
            custom_instructions=custom_instructions,
            verbose=verbose
        )
    
    def chat_with_any_tool(self, user_message: str, available_tools: Optional[List[str]] = None,
                          custom_instructions: str = "", verbose: bool = True) -> str:
        """
        Chat with ANY tool choice - force Claude to use one of the available tools
        
        Args:
            user_message: User's message
            available_tools: List of available tool names (None for all)
            custom_instructions: Additional instructions for Claude
            verbose: Whether to print detailed output
            
        Returns:
            Claude's final response
        """
        return self._chat_with_strategy(
            user_message=user_message,
            strategy=ToolChoiceStrategy.ANY,
            available_tools=available_tools,
            custom_instructions=custom_instructions,
            verbose=verbose
        )
    
    def _chat_with_strategy(self, user_message: str, strategy: ToolChoiceStrategy,
                           forced_tool: Optional[str] = None,
                           available_tools: Optional[List[str]] = None,
                           custom_instructions: str = "", verbose: bool = True) -> str:
        """
        Internal method to handle different tool choice strategies
        """
        if verbose:
            print(f"\n{'='*70}")
            print(f"Strategy: {strategy.value.upper()}")
            if forced_tool:
                print(f"Forced Tool: {forced_tool}")
            print(f"User: {user_message}")
            print('='*70)
        
        # Prepare tools
        tool_schemas = self.tool_repository.get_tool_schemas(available_tools)
        
        if not tool_schemas:
            return "Error: No tools available"
        
        # Prepare tool choice parameter
        tool_choice = self._get_tool_choice_param(strategy, forced_tool)
        
        # Prepare system prompt
        system_prompt = self._get_system_prompt(strategy, custom_instructions)
        
        try:
            # Send initial message to Claude
            response = self.client.messages.create(
                model=self.model_name,
                max_tokens=4096,
                system=system_prompt,
                messages=[{"role": "user", "content": user_message}],
                tools=tool_schemas,
                tool_choice=tool_choice
            )
            
            if verbose:
                print(f"\nClaude's Initial Response:")
                print(f"Stop Reason: {response.stop_reason}")
            
            # Process tool calls if any
            messages = [{"role": "user", "content": user_message}]
            messages.append({"role": "assistant", "content": response.content})
            tools_used = []
            
            while response.stop_reason == "tool_use":
                # Find the tool use block
                tool_use = next(
                    (block for block in response.content if block.type == "tool_use"),
                    None
                )
                
                if tool_use:
                    tool_name = tool_use.name
                    tool_input = tool_use.input
                    tools_used.append(tool_name)
                    
                    if verbose:
                        print(f"\nTool Request:")
                        print(f"  Tool: {tool_name}")
                        print(f"  Input: {json.dumps(tool_input, indent=2)}")
                    
                    # Execute the tool
                    tool_result = self.tool_repository.execute_tool(tool_name, tool_input)
                    
                    if verbose:
                        print(f"  Success: {tool_result.success}")
                        print(f"  Result: {tool_result.result or tool_result.error}")
                        print(f"  Execution time: {tool_result.execution_time:.3f}s")
                    
                    # Send tool result back to Claude
                    messages.append({
                        "role": "user",
                        "content": [
                            {
                                "type": "tool_result",
                                "tool_use_id": tool_use.id,
                                "content": str(tool_result.result or tool_result.error),
                            }
                        ],
                    })
                    
                    response = self.client.messages.create(
                        model=self.model_name,
                        max_tokens=4096,
                        system=system_prompt,
                        messages=messages,
                        tools=tool_schemas,
                        tool_choice=tool_choice
                    )
                    
                    if response.stop_reason == "tool_use":
                        messages.append({"role": "assistant", "content": response.content})
                else:
                    break
            
            # Extract final text response
            final_response = next(
                (block.text for block in response.content if hasattr(block, "text")),
                "No response generated"
            )
            
            # Record conversation turn
            turn = ConversationTurn(
                user_message=user_message,
                claude_response=final_response,
                tools_used=tools_used,
                strategy_used=strategy
            )
            self.conversation_history.append(turn)
            
            if verbose:
                print(f"\nClaude's Final Response:")
                print(final_response)
                print(f"\nTools Used: {tools_used or ['None']}")
                print('='*70)
            
            return final_response
            
        except Exception as e:
            error_msg = f"Error during chat: {str(e)}"
            logger.error(error_msg)
            if verbose:
                print(f"\nError: {error_msg}")
            return error_msg
    
    def _get_tool_choice_param(self, strategy: ToolChoiceStrategy, forced_tool: Optional[str] = None) -> Dict[str, Any]:
        """Get the tool_choice parameter for the API call"""
        if strategy == ToolChoiceStrategy.AUTO:
            return {"type": "auto"}
        elif strategy == ToolChoiceStrategy.TOOL:
            if not forced_tool:
                raise ValueError("forced_tool must be specified for TOOL strategy")
            return {"type": "tool", "name": forced_tool}
        elif strategy == ToolChoiceStrategy.ANY:
            return {"type": "any"}
        else:
            return {"type": "auto"}
    
    def _get_system_prompt(self, strategy: ToolChoiceStrategy, custom_instructions: str = "") -> str:
        """Get appropriate system prompt for the strategy"""
        base_prompts = {
            ToolChoiceStrategy.AUTO: """You are a helpful assistant with access to various tools.
Use tools when they would be helpful to answer the user's question, but don't feel obligated to use them if you can answer adequately without them.
Consider the current date and whether up-to-date information might be needed.""",
            
            ToolChoiceStrategy.TOOL: """You are a helpful assistant that must use the specified tool to process the user's request.
Focus on using the tool effectively and interpret the results for the user.""",
            
            ToolChoiceStrategy.ANY: """You are a helpful assistant that must use one of the available tools to process each request.
Choose the most appropriate tool based on what the user is asking for."""
        }
        
        prompt = base_prompts.get(strategy, base_prompts[ToolChoiceStrategy.AUTO])
        
        if custom_instructions:
            prompt += f"\n\nAdditional instructions: {custom_instructions}"
        
        # Add current date context
        today = date.today().strftime("%B %d, %Y")
        prompt += f"\n\nToday's date is {today}."
        
        return prompt
    
    def demonstrate_all_strategies(self, user_message: str) -> Dict[str, str]:
        """
        Demonstrate all three tool choice strategies with the same message
        
        Args:
            user_message: Message to test with all strategies
            
        Returns:
            Dictionary with strategy names as keys and responses as values
        """
        results = {}
        
        print(f"\n{'='*80}")
        print(f"DEMONSTRATING ALL STRATEGIES WITH: '{user_message}'")
        print('='*80)
        
        # Test AUTO strategy
        results["auto"] = self.chat_with_auto_choice(user_message, verbose=True)
        
        # Test TOOL strategy with sentiment analysis
        results["tool_sentiment"] = self.chat_with_forced_tool(
            user_message, 
            forced_tool="analyze_sentiment", 
            verbose=True
        )
        
        # Test ANY strategy
        results["any"] = self.chat_with_any_tool(user_message, verbose=True)
        
        return results
    
    def get_conversation_stats(self) -> Dict[str, Any]:
        """Get statistics about conversation history"""
        if not self.conversation_history:
            return {"message": "No conversations recorded"}
        
        total_turns = len(self.conversation_history)
        strategy_counts = {}
        tool_usage = {}
        
        for turn in self.conversation_history:
            # Count strategies
            strategy = turn.strategy_used.value
            strategy_counts[strategy] = strategy_counts.get(strategy, 0) + 1
            
            # Count tool usage
            for tool in turn.tools_used:
                tool_usage[tool] = tool_usage.get(tool, 0) + 1
        
        return {
            "total_conversations": total_turns,
            "strategy_distribution": strategy_counts,
            "tool_usage": tool_usage,
            "available_tools": list(self.tool_repository.tools.keys())
        }
    
    def run_comparative_analysis(self) -> Dict[str, Any]:
        """Run a comparative analysis of different tool choice strategies"""
        
        test_scenarios = [
            {
                "message": "What's 25 * 47?",
                "expected_tool": "calculator",
                "description": "Simple calculation"
            },
            {
                "message": "I'm feeling really excited about my new job!",
                "expected_tool": "analyze_sentiment",
                "description": "Sentiment analysis"
            },
            {
                "message": "Can you save a note about my meeting tomorrow?",
                "expected_tool": "save_note", 
                "description": "Note taking"
            },
            {
                "message": "Tell me about the weather in Paris",
                "expected_tool": "get_weather",
                "description": "Weather inquiry"
            }
        ]
        
        results = {
            "scenarios": [],
            "summary": {
                "auto_used_tools": 0,
                "tool_forced_correctly": 0,
                "any_used_tools": 0
            }
        }
        
        for scenario in test_scenarios:
            print(f"\n{'='*60}")
            print(f"SCENARIO: {scenario['description']}")
            print(f"Message: {scenario['message']}")
            print('='*60)
            
            scenario_results = {}
            
            # Test AUTO
            auto_response = self.chat_with_auto_choice(scenario["message"], verbose=False)
            auto_used_tools = len([t for t in self.conversation_history[-1].tools_used])
            scenario_results["auto"] = {
                "tools_used": self.conversation_history[-1].tools_used,
                "used_expected_tool": scenario["expected_tool"] in self.conversation_history[-1].tools_used
            }
            
            # Test TOOL (forced)
            tool_response = self.chat_with_forced_tool(
                scenario["message"], 
                scenario["expected_tool"], 
                verbose=False
            )
            scenario_results["tool"] = {
                "tools_used": self.conversation_history[-1].tools_used,
                "used_expected_tool": scenario["expected_tool"] in self.conversation_history[-1].tools_used
            }
            
            # Test ANY
            any_response = self.chat_with_any_tool(scenario["message"], verbose=False)
            scenario_results["any"] = {
                "tools_used": self.conversation_history[-1].tools_used,
                "used_expected_tool": scenario["expected_tool"] in self.conversation_history[-1].tools_used
            }
            
            results["scenarios"].append({
                "description": scenario["description"],
                "expected_tool": scenario["expected_tool"],
                "results": scenario_results
            })
            
            # Update summary
            if scenario_results["auto"]["tools_used"]:
                results["summary"]["auto_used_tools"] += 1
            if scenario_results["tool"]["used_expected_tool"]:
                results["summary"]["tool_forced_correctly"] += 1
            if scenario_results["any"]["tools_used"]:
                results["summary"]["any_used_tools"] += 1
        
        return results


def main():
    """
    Main function demonstrating tool choice strategies
    """
    # Initialize the tool choice manager
    manager = ToolChoiceManager()
    
    print("\n" + "="*70)
    print("Tool Choice Strategies Demo")
    print("="*70)
    
    # Example 1: Demonstrate AUTO strategy
    print("\n1. AUTO Strategy Examples")
    print("-" * 40)
    
    auto_examples = [
        "What's the weather like today?",  # Should NOT use web search
        "What are the latest developments in AI for 2024?",  # SHOULD use web search
        "Calculate 234 * 567",  # Should use calculator
        "How are you doing today?",  # Should NOT use tools
    ]
    
    for example in auto_examples:
        manager.chat_with_auto_choice(example)
        print("\n" + "-" * 30)
    
    # Example 2: Demonstrate TOOL strategy (forced)
    print("\n2. TOOL Strategy Examples (Forced)")
    print("-" * 40)
    
    # Force sentiment analysis on different types of text
    sentiment_examples = [
        "This is the best day ever!",
        "I'm really disappointed with the service",
        "The meeting went okay, nothing special",
    ]
    
    for example in sentiment_examples:
        manager.chat_with_forced_tool(example, "analyze_sentiment")
        print("\n" + "-" * 30)
    
    # Example 3: Demonstrate ANY strategy
    print("\n3. ANY Strategy Examples (Must Use Some Tool)")
    print("-" * 40)
    
    any_examples = [
        "Tell me about the stock market",  # Should pick web_search
        "Save this important reminder",  # Should pick save_note
        "What's 15% of 250?",  # Should pick calculator
    ]
    
    for example in any_examples:
        manager.chat_with_any_tool(example)
        print("\n" + "-" * 30)
    
    # Example 4: Comparative demonstration
    print("\n4. Strategy Comparison")
    print("-" * 40)
    
    comparison_message = "I love the new AI features! They're amazing and make my work so much easier."
    manager.demonstrate_all_strategies(comparison_message)
    
    # Show conversation statistics
    print(f"\n{'='*70}")
    print("Conversation Statistics")
    print('='*70)
    stats = manager.get_conversation_stats()
    print(json.dumps(stats, indent=2))
    
    # Run comparative analysis
    print(f"\n{'='*70}")
    print("Comparative Analysis")
    print('='*70)
    analysis = manager.run_comparative_analysis()
    
    print("\nAnalysis Summary:")
    print(f"AUTO strategy used tools: {analysis['summary']['auto_used_tools']}/4 scenarios")
    print(f"TOOL strategy worked correctly: {analysis['summary']['tool_forced_correctly']}/4 scenarios")
    print(f"ANY strategy used tools: {analysis['summary']['any_used_tools']}/4 scenarios")
    
    print("\nDetailed Results:")
    for scenario in analysis["scenarios"]:
        print(f"\n{scenario['description']}:")
        print(f"  Expected tool: {scenario['expected_tool']}")
        for strategy, result in scenario["results"].items():
            tools = result["tools_used"] or ["None"]
            correct = "✓" if result["used_expected_tool"] else "✗"
            print(f"  {strategy.upper()}: {tools} {correct}")


if __name__ == "__main__":
    main()