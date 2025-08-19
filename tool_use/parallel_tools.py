#!/usr/bin/env python3
"""
Parallel Tools Implementation for Claude
Based on the Anthropic Cookbook parallel_tools_claude_3_7_sonnet.ipynb example

This module provides a production-ready parallel tool execution system that allows
Claude to make multiple tool calls simultaneously using a batch tool approach.
This is particularly useful for Claude 3.7 Sonnet which may be less likely to 
make parallel tool calls naturally.
"""

import os
import json
import logging
import asyncio
from typing import Dict, Any, Optional, List, Callable, Union
from dataclasses import dataclass, field
from enum import Enum
from datetime import datetime
from concurrent.futures import ThreadPoolExecutor, as_completed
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


class ToolExecutionStatus(Enum):
    """Status of tool execution"""
    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"


@dataclass
class ToolCall:
    """Individual tool call definition"""
    name: str
    arguments: Dict[str, Any]
    call_id: Optional[str] = None
    
    def __post_init__(self):
        if not self.call_id:
            self.call_id = f"{self.name}_{datetime.now().strftime('%Y%m%d_%H%M%S_%f')}"


@dataclass 
class ToolResult:
    """Result of a tool execution"""
    call_id: str
    tool_name: str
    success: bool
    result: Optional[Any] = None
    error: Optional[str] = None
    execution_time: float = 0.0
    timestamp: str = field(default_factory=lambda: datetime.now().isoformat())


@dataclass
class BatchToolResult:
    """Result of a batch tool execution"""
    batch_id: str
    total_calls: int
    successful_calls: int
    failed_calls: int
    results: List[ToolResult]
    total_execution_time: float
    timestamp: str = field(default_factory=lambda: datetime.now().isoformat())


class ToolRegistry:
    """Registry for managing available tools"""
    
    def __init__(self):
        self.tools: Dict[str, Callable] = {}
        self.tool_schemas: Dict[str, Dict[str, Any]] = {}
    
    def register_tool(self, name: str, func: Callable, schema: Dict[str, Any]):
        """Register a tool with its function and schema"""
        self.tools[name] = func
        self.tool_schemas[name] = schema
        logger.info(f"Registered tool: {name}")
    
    def unregister_tool(self, name: str):
        """Unregister a tool"""
        if name in self.tools:
            del self.tools[name]
            del self.tool_schemas[name]
            logger.info(f"Unregistered tool: {name}")
    
    def get_tool(self, name: str) -> Optional[Callable]:
        """Get a tool function by name"""
        return self.tools.get(name)
    
    def get_tool_schema(self, name: str) -> Optional[Dict[str, Any]]:
        """Get a tool schema by name"""
        return self.tool_schemas.get(name)
    
    def list_tools(self) -> List[str]:
        """List all registered tool names"""
        return list(self.tools.keys())
    
    def get_all_schemas(self) -> List[Dict[str, Any]]:
        """Get all tool schemas for Claude integration"""
        return list(self.tool_schemas.values())


class ParallelToolExecutor:
    """
    Executor for running tools in parallel with proper error handling and logging
    """
    
    def __init__(self, max_workers: int = 5, timeout: float = 30.0):
        """
        Initialize the parallel tool executor
        
        Args:
            max_workers: Maximum number of concurrent tool executions
            timeout: Timeout for individual tool execution in seconds
        """
        self.max_workers = max_workers
        self.timeout = timeout
        self.registry = ToolRegistry()
        self.execution_history: List[BatchToolResult] = []
    
    def execute_single_tool(self, tool_call: ToolCall) -> ToolResult:
        """
        Execute a single tool call
        
        Args:
            tool_call: Tool call to execute
            
        Returns:
            ToolResult with execution results
        """
        start_time = datetime.now()
        
        try:
            tool_func = self.registry.get_tool(tool_call.name)
            if not tool_func:
                return ToolResult(
                    call_id=tool_call.call_id,
                    tool_name=tool_call.name,
                    success=False,
                    error=f"Tool '{tool_call.name}' not found",
                    execution_time=0.0
                )
            
            logger.info(f"Executing tool: {tool_call.name} with args: {tool_call.arguments}")
            
            # Execute the tool function
            result = tool_func(**tool_call.arguments)
            
            execution_time = (datetime.now() - start_time).total_seconds()
            
            return ToolResult(
                call_id=tool_call.call_id,
                tool_name=tool_call.name,
                success=True,
                result=result,
                execution_time=execution_time
            )
            
        except Exception as e:
            execution_time = (datetime.now() - start_time).total_seconds()
            error_msg = str(e)
            logger.error(f"Tool execution failed: {tool_call.name} - {error_msg}")
            
            return ToolResult(
                call_id=tool_call.call_id,
                tool_name=tool_call.name,
                success=False,
                error=error_msg,
                execution_time=execution_time
            )
    
    def execute_parallel_tools(self, tool_calls: List[ToolCall]) -> BatchToolResult:
        """
        Execute multiple tools in parallel
        
        Args:
            tool_calls: List of tool calls to execute
            
        Returns:
            BatchToolResult with all execution results
        """
        if not tool_calls:
            return BatchToolResult(
                batch_id=f"batch_{datetime.now().strftime('%Y%m%d_%H%M%S_%f')}",
                total_calls=0,
                successful_calls=0,
                failed_calls=0,
                results=[],
                total_execution_time=0.0
            )
        
        batch_id = f"batch_{datetime.now().strftime('%Y%m%d_%H%M%S_%f')}"
        start_time = datetime.now()
        
        logger.info(f"Starting parallel execution of {len(tool_calls)} tools (batch: {batch_id})")
        
        results = []
        
        # Execute tools in parallel using ThreadPoolExecutor
        with ThreadPoolExecutor(max_workers=self.max_workers) as executor:
            # Submit all tool calls
            future_to_call = {
                executor.submit(self.execute_single_tool, call): call 
                for call in tool_calls
            }
            
            # Collect results as they complete
            for future in as_completed(future_to_call, timeout=self.timeout * len(tool_calls)):
                try:
                    result = future.result(timeout=self.timeout)
                    results.append(result)
                except Exception as e:
                    call = future_to_call[future]
                    logger.error(f"Tool execution timeout or error: {call.name} - {str(e)}")
                    results.append(ToolResult(
                        call_id=call.call_id,
                        tool_name=call.name,
                        success=False,
                        error=f"Execution timeout or error: {str(e)}",
                        execution_time=self.timeout
                    ))
        
        total_execution_time = (datetime.now() - start_time).total_seconds()
        successful_calls = sum(1 for r in results if r.success)
        failed_calls = len(results) - successful_calls
        
        batch_result = BatchToolResult(
            batch_id=batch_id,
            total_calls=len(tool_calls),
            successful_calls=successful_calls,
            failed_calls=failed_calls,
            results=results,
            total_execution_time=total_execution_time
        )
        
        self.execution_history.append(batch_result)
        
        logger.info(f"Batch execution completed: {successful_calls}/{len(tool_calls)} successful in {total_execution_time:.2f}s")
        
        return batch_result


class BatchToolManager:
    """
    Manager for the batch tool that allows Claude to make multiple tool calls simultaneously
    """
    
    def __init__(self, api_key: Optional[str] = None, model_name: str = "claude-3-7-sonnet-20250219"):
        """
        Initialize the batch tool manager
        
        Args:
            api_key: Anthropic API key (uses env var if not provided)
            model_name: Claude model to use
        """
        self.api_key = api_key or os.getenv("ANTHROPIC_API_KEY")
        if not self.api_key:
            raise ValueError("Anthropic API key not provided")
        
        self.client = Anthropic(api_key=self.api_key)
        self.model_name = model_name
        self.executor = ParallelToolExecutor()
        
        # Register example tools
        self._register_example_tools()
    
    def _register_example_tools(self):
        """Register some example tools for demonstration"""
        
        # Weather tool
        def get_weather(location: str) -> str:
            """Simulate getting weather information"""
            import random
            temperatures = [65, 72, 78, 85, 68, 75, 80]
            conditions = ["sunny", "cloudy", "partly cloudy", "rainy", "windy"]
            temp = random.choice(temperatures)
            condition = random.choice(conditions)
            return f"The weather in {location} is {temp}°F and {condition}."
        
        weather_schema = {
            "name": "get_weather",
            "description": "Gets the weather for a given location",
            "input_schema": {
                "type": "object",
                "properties": {
                    "location": {
                        "type": "string",
                        "description": "The city and state, e.g. San Francisco, CA",
                    },
                },
                "required": ["location"]
            }
        }
        
        # Time tool
        def get_time(location: str) -> str:
            """Simulate getting time information"""
            import random
            hours = random.randint(1, 12)
            minutes = random.randint(0, 59)
            am_pm = random.choice(["AM", "PM"])
            return f"The time in {location} is {hours}:{minutes:02d} {am_pm}."
        
        time_schema = {
            "name": "get_time",
            "description": "Gets the time in a given location",
            "input_schema": {
                "type": "object",
                "properties": {
                    "location": {
                        "type": "string",
                        "description": "The city and state, e.g. San Francisco, CA",
                    },
                },
                "required": ["location"]
            }
        }
        
        # News tool
        def get_news(topic: str) -> str:
            """Simulate getting news information"""
            return f"Latest news about {topic}: Breaking developments continue to emerge in this important story."
        
        news_schema = {
            "name": "get_news",
            "description": "Gets the latest news about a topic",
            "input_schema": {
                "type": "object",
                "properties": {
                    "topic": {
                        "type": "string",
                        "description": "The news topic to search for",
                    },
                },
                "required": ["topic"]
            }
        }
        
        # Stock price tool
        def get_stock_price(symbol: str) -> str:
            """Simulate getting stock price"""
            import random
            price = round(random.uniform(10.0, 500.0), 2)
            change = round(random.uniform(-5.0, 5.0), 2)
            direction = "up" if change >= 0 else "down"
            return f"Stock {symbol}: ${price} ({'+' if change >= 0 else ''}{change}, {direction})"
        
        stock_schema = {
            "name": "get_stock_price",
            "description": "Gets the current stock price for a symbol",
            "input_schema": {
                "type": "object",
                "properties": {
                    "symbol": {
                        "type": "string",
                        "description": "The stock symbol, e.g. AAPL, GOOGL",
                    },
                },
                "required": ["symbol"]
            }
        }
        
        # Register all tools
        self.executor.registry.register_tool("get_weather", get_weather, weather_schema)
        self.executor.registry.register_tool("get_time", get_time, time_schema)
        self.executor.registry.register_tool("get_news", get_news, news_schema)
        self.executor.registry.register_tool("get_stock_price", get_stock_price, stock_schema)
    
    def get_tools_for_claude(self) -> List[Dict[str, Any]]:
        """
        Get tool definitions for Claude, including the batch tool
        
        Returns:
            List of tool schemas for Claude
        """
        # Get all individual tool schemas
        individual_tools = self.executor.registry.get_all_schemas()
        
        # Add the batch tool schema
        batch_tool_schema = {
            "name": "batch_tool",
            "description": "Invoke multiple other tool calls simultaneously to improve efficiency. Use this when you need to call multiple tools for the same request.",
            "input_schema": {
                "type": "object",
                "properties": {
                    "invocations": {
                        "type": "array",
                        "description": "The tool calls to invoke in parallel",
                        "items": {
                            "type": "object",
                            "properties": {
                                "name": {
                                    "type": "string",
                                    "description": "The name of the tool to invoke"
                                },
                                "arguments": {
                                    "type": "string",
                                    "description": "The arguments to the tool as a JSON string"
                                }
                            },
                            "required": ["name", "arguments"]
                        }
                    }
                },
                "required": ["invocations"]
            }
        }
        
        # Return all tools (individual + batch)
        return individual_tools + [batch_tool_schema]
    
    def process_tool_call(self, tool_name: str, tool_input: Dict[str, Any]) -> Union[str, BatchToolResult]:
        """
        Process a tool call, handling both individual tools and batch tool
        
        Args:
            tool_name: Name of the tool to call
            tool_input: Input parameters for the tool
            
        Returns:
            Tool result or batch result
        """
        if tool_name == "batch_tool":
            return self._process_batch_tool(tool_input)
        else:
            return self._process_individual_tool(tool_name, tool_input)
    
    def _process_batch_tool(self, tool_input: Dict[str, Any]) -> str:
        """Process the batch tool call"""
        invocations = tool_input.get("invocations", [])
        
        if not invocations:
            return "Error: No tool invocations provided"
        
        # Convert invocations to ToolCall objects
        tool_calls = []
        for inv in invocations:
            try:
                name = inv.get("name")
                arguments_str = inv.get("arguments", "{}")
                
                # Parse JSON arguments
                if isinstance(arguments_str, str):
                    arguments = json.loads(arguments_str)
                else:
                    arguments = arguments_str
                
                tool_calls.append(ToolCall(name=name, arguments=arguments))
                
            except Exception as e:
                logger.error(f"Error parsing tool invocation: {e}")
                return f"Error parsing tool invocation: {e}"
        
        # Execute tools in parallel
        batch_result = self.executor.execute_parallel_tools(tool_calls)
        
        # Format results for Claude
        result_lines = []
        for result in batch_result.results:
            if result.success:
                result_lines.append(f"{result.tool_name}: {result.result}")
            else:
                result_lines.append(f"{result.tool_name}: ERROR - {result.error}")
        
        summary = f"Batch execution completed: {batch_result.successful_calls}/{batch_result.total_calls} successful in {batch_result.total_execution_time:.2f}s"
        
        return f"{summary}\n\nResults:\n" + "\n".join(result_lines)
    
    def _process_individual_tool(self, tool_name: str, tool_input: Dict[str, Any]) -> str:
        """Process an individual tool call"""
        tool_call = ToolCall(name=tool_name, arguments=tool_input)
        result = self.executor.execute_single_tool(tool_call)
        
        if result.success:
            return str(result.result)
        else:
            return f"Error: {result.error}"
    
    def chat_with_parallel_tools(self, user_message: str, verbose: bool = True) -> str:
        """
        Chat with Claude using parallel tool capabilities
        
        Args:
            user_message: User's message/question
            verbose: Whether to print detailed output
            
        Returns:
            Claude's final response
        """
        if verbose:
            print(f"\n{'='*70}")
            print(f"User: {user_message}")
            print('='*70)
        
        try:
            # Send initial message to Claude
            response = self.client.messages.create(
                model=self.model_name,
                max_tokens=4096,
                messages=[{"role": "user", "content": user_message}],
                tools=self.get_tools_for_claude(),
            )
            
            if verbose:
                print(f"\nClaude's Initial Response:")
                print(f"Stop Reason: {response.stop_reason}")
            
            # Process tool calls if any
            messages = [{"role": "user", "content": user_message}]
            messages.append({"role": "assistant", "content": response.content})
            
            while response.stop_reason == "tool_use":
                # Find the tool use block
                tool_use = next(
                    (block for block in response.content if block.type == "tool_use"),
                    None
                )
                
                if tool_use:
                    tool_name = tool_use.name
                    tool_input = tool_use.input
                    
                    if verbose:
                        print(f"\nTool Request:")
                        print(f"  Tool: {tool_name}")
                        print(f"  Input: {json.dumps(tool_input, indent=2)}")
                    
                    # Process the tool call
                    tool_result = self.process_tool_call(tool_name, tool_input)
                    
                    if verbose:
                        print(f"  Result: {tool_result}")
                    
                    # Send tool result back to Claude
                    messages.append({
                        "role": "user",
                        "content": [
                            {
                                "type": "tool_result",
                                "tool_use_id": tool_use.id,
                                "content": str(tool_result),
                            }
                        ],
                    })
                    
                    response = self.client.messages.create(
                        model=self.model_name,
                        max_tokens=4096,
                        messages=messages,
                        tools=self.get_tools_for_claude(),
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
            
            if verbose:
                print(f"\nClaude's Final Response:")
                print(final_response)
                print('='*70)
            
            return final_response
            
        except Exception as e:
            error_msg = f"Error during chat: {str(e)}"
            logger.error(error_msg)
            if verbose:
                print(f"\nError: {error_msg}")
            return error_msg
    
    def get_execution_statistics(self) -> Dict[str, Any]:
        """Get statistics about tool execution"""
        if not self.executor.execution_history:
            return {"message": "No executions recorded"}
        
        total_batches = len(self.executor.execution_history)
        total_calls = sum(batch.total_calls for batch in self.executor.execution_history)
        total_successful = sum(batch.successful_calls for batch in self.executor.execution_history)
        total_failed = sum(batch.failed_calls for batch in self.executor.execution_history)
        avg_execution_time = sum(batch.total_execution_time for batch in self.executor.execution_history) / total_batches
        
        return {
            "total_batches": total_batches,
            "total_tool_calls": total_calls,
            "successful_calls": total_successful,
            "failed_calls": total_failed,
            "success_rate": total_successful / total_calls if total_calls > 0 else 0,
            "average_execution_time": avg_execution_time,
            "registered_tools": self.executor.registry.list_tools()
        }


def main():
    """
    Main function demonstrating parallel tools capabilities
    """
    # Initialize the batch tool manager
    manager = BatchToolManager()
    
    print("\n" + "="*70)
    print("Parallel Tools Demo")
    print("="*70)
    
    # Example queries that benefit from parallel execution
    examples = [
        "What's the weather and time in San Francisco?",
        "Can you get the weather in New York, the time in London, and the latest tech news?",
        "I need the stock prices for AAPL and GOOGL, plus the weather in Seattle.",
        "Get me the time in Tokyo, weather in Paris, and news about AI.",
    ]
    
    for example in examples:
        response = manager.chat_with_parallel_tools(example)
        print("\n" + "-"*50)
    
    # Show execution statistics
    print(f"\n{'='*70}")
    print("Execution Statistics")
    print('='*70)
    stats = manager.get_execution_statistics()
    print(json.dumps(stats, indent=2))
    
    # Test direct batch execution
    print(f"\n{'='*70}")
    print("Direct Batch Execution Test")
    print('='*70)
    
    # Create some tool calls
    tool_calls = [
        ToolCall("get_weather", {"location": "Boston, MA"}),
        ToolCall("get_time", {"location": "Boston, MA"}),
        ToolCall("get_stock_price", {"symbol": "TSLA"}),
    ]
    
    batch_result = manager.executor.execute_parallel_tools(tool_calls)
    print(f"Batch ID: {batch_result.batch_id}")
    print(f"Success rate: {batch_result.successful_calls}/{batch_result.total_calls}")
    print(f"Execution time: {batch_result.total_execution_time:.2f}s")
    
    for result in batch_result.results:
        status = "✓" if result.success else "✗"
        print(f"  {status} {result.tool_name}: {result.result or result.error}")


if __name__ == "__main__":
    main()