"""
Extended Thinking with Tool Integration

This module provides advanced tool integration capabilities with extended thinking,
enabling transparent reasoning about tool selection, usage, and result interpretation.
"""

import json
import time
from typing import Dict, List, Optional, Union, Any, Callable, Tuple
from dataclasses import dataclass, field
from enum import Enum

import anthropic

from .core import ExtendedThinking, ReasoningResult, ThinkingBlock, ReasoningStep


class ToolUsePhase(Enum):
    """Phases of tool usage with thinking"""
    PLANNING = "planning"
    SELECTION = "selection"
    EXECUTION = "execution"
    INTERPRETATION = "interpretation"
    VERIFICATION = "verification"


@dataclass
class ToolCall:
    """Information about a tool call"""
    name: str
    input_data: Dict[str, Any]
    tool_id: str
    phase: ToolUsePhase
    reasoning: str
    confidence: float
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for serialization"""
        return {
            'name': self.name,
            'input_data': self.input_data,
            'tool_id': self.tool_id,
            'phase': self.phase.value,
            'reasoning': self.reasoning,
            'confidence': self.confidence
        }


@dataclass
class ToolResult:
    """Tool execution result with analysis"""
    tool_call: ToolCall
    result_data: Any
    success: bool
    execution_time: float
    interpretation: str
    confidence: float
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for serialization"""
        return {
            'tool_call': self.tool_call.to_dict(),
            'result_data': self.result_data,
            'success': self.success,
            'execution_time': self.execution_time,
            'interpretation': self.interpretation,
            'confidence': self.confidence
        }


@dataclass
class ToolReasoningResult(ReasoningResult):
    """Extended reasoning result with tool usage analysis"""
    tool_calls: List[ToolCall] = field(default_factory=list)
    tool_results: List[ToolResult] = field(default_factory=list)
    tool_selection_reasoning: List[str] = field(default_factory=list)
    total_tool_time: float = 0.0
    tool_success_rate: float = 1.0
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for serialization"""
        base_dict = super().to_dict()
        base_dict.update({
            'tool_calls': [call.to_dict() for call in self.tool_calls],
            'tool_results': [result.to_dict() for result in self.tool_results],
            'tool_selection_reasoning': self.tool_selection_reasoning,
            'total_tool_time': self.total_tool_time,
            'tool_success_rate': self.tool_success_rate
        })
        return base_dict


class ExtendedThinkingWithTools:
    """
    Advanced tool integration with extended thinking capabilities.
    
    This class provides transparent reasoning about tool selection, usage,
    and result interpretation, with comprehensive verification mechanisms.
    """
    
    def __init__(
        self,
        api_key: Optional[str] = None,
        model: str = "claude-3-7-sonnet-20250219",
        max_tokens: int = 4000,
        thinking_budget: int = 2000,
        enable_tool_verification: bool = True,
        max_tool_iterations: int = 5
    ):
        """
        Initialize with tool integration capabilities.
        
        Args:
            api_key: Anthropic API key
            model: Claude model to use
            max_tokens: Maximum tokens for response
            thinking_budget: Token budget for thinking blocks
            enable_tool_verification: Enable tool result verification
            max_tool_iterations: Maximum tool call iterations
        """
        self.thinking = ExtendedThinking(
            api_key=api_key,
            model=model,
            max_tokens=max_tokens,
            thinking_budget=thinking_budget
        )
        self.enable_tool_verification = enable_tool_verification
        self.max_tool_iterations = max_tool_iterations
        
        # Tool execution registry
        self.tool_functions: Dict[str, Callable] = {}
    
    def register_tool(self, name: str, function: Callable, description: str = None):
        """
        Register a tool function for execution.
        
        Args:
            name: Tool name
            function: Function to execute for this tool
            description: Optional description
        """
        self.tool_functions[name] = function
        if description:
            function.__doc__ = description
    
    def _execute_tool(self, tool_call: ToolCall) -> ToolResult:
        """
        Execute a tool call and return the result.
        
        Args:
            tool_call: Tool call to execute
            
        Returns:
            ToolResult with execution data
        """
        start_time = time.time()
        
        try:
            if tool_call.name in self.tool_functions:
                # Execute registered function
                result_data = self.tool_functions[tool_call.name](**tool_call.input_data)
                success = True
                interpretation = f"Successfully executed {tool_call.name}"
                confidence = 0.9
            else:
                # Mock execution for demonstration
                result_data = {"mock_result": f"Executed {tool_call.name} with {tool_call.input_data}"}
                success = True
                interpretation = f"Mock execution of {tool_call.name}"
                confidence = 0.7
                
        except Exception as e:
            result_data = {"error": str(e)}
            success = False
            interpretation = f"Failed to execute {tool_call.name}: {e}"
            confidence = 0.1
        
        execution_time = time.time() - start_time
        
        return ToolResult(
            tool_call=tool_call,
            result_data=result_data,
            success=success,
            execution_time=execution_time,
            interpretation=interpretation,
            confidence=confidence
        )
    
    def _analyze_tool_call(self, block: Any) -> ToolCall:
        """
        Analyze a tool use block to extract reasoning information.
        
        Args:
            block: Tool use block from API response
            
        Returns:
            ToolCall with extracted information
        """
        return ToolCall(
            name=block.name,
            input_data=block.input,
            tool_id=block.id,
            phase=ToolUsePhase.EXECUTION,
            reasoning="Tool selected by Claude",
            confidence=0.8
        )
    
    def _preserve_conversation_context(
        self,
        conversation: List[Dict[str, Any]],
        response: Any,
        tool_results: List[ToolResult]
    ) -> List[Dict[str, Any]]:
        """
        Preserve conversation context including thinking blocks.
        
        Args:
            conversation: Current conversation
            response: API response with thinking blocks
            tool_results: Tool execution results
            
        Returns:
            Updated conversation with proper context preservation
        """
        # Extract all blocks including thinking
        assistant_blocks = []
        for block in response.content:
            if block.type in ["thinking", "redacted_thinking", "tool_use"]:
                assistant_blocks.append(block)
        
        # Add assistant response with thinking blocks
        conversation.append({
            "role": "assistant", 
            "content": assistant_blocks
        })
        
        # Add tool results
        for tool_result in tool_results:
            conversation.append({
                "role": "user",
                "content": [{
                    "type": "tool_result",
                    "tool_use_id": tool_result.tool_call.tool_id,
                    "content": json.dumps(tool_result.result_data)
                }]
            })
        
        return conversation
    
    def think_and_use_tools(
        self,
        prompt: str,
        tools: List[Dict[str, Any]],
        context: Optional[List[Dict[str, str]]] = None,
        custom_instructions: Optional[str] = None
    ) -> ToolReasoningResult:
        """
        Solve a problem using tools with extended thinking transparency.
        
        Args:
            prompt: Problem to solve
            tools: Available tools definition
            context: Optional conversation context
            custom_instructions: Optional custom instructions
            
        Returns:
            ToolReasoningResult with complete analysis
        """
        if not prompt.strip():
            raise ValueError("Prompt cannot be empty")
        
        start_time = time.time()
        
        # Build initial conversation
        conversation = []
        if context:
            conversation.extend(context)
        
        # Add enhanced prompt with tool reasoning instructions
        enhanced_instructions = """
        When using tools, please think through:
        1. Which tools are available and what they do
        2. Which tool(s) are most appropriate for this task
        3. What input parameters to provide
        4. How to interpret the results
        5. Whether additional tool calls are needed
        """
        
        if custom_instructions:
            enhanced_instructions += f"\n\nAdditional Instructions:\n{custom_instructions}"
        
        full_prompt = f"{enhanced_instructions}\n\nTask: {prompt}"
        conversation.append({"role": "user", "content": full_prompt})
        
        # Track tool usage
        all_tool_calls = []
        all_tool_results = []
        tool_selection_reasoning = []
        iteration_count = 0
        
        # Initial request
        response = self.thinking.client.messages.create(
            model=self.thinking.model,
            max_tokens=self.thinking.max_tokens,
            thinking={
                "type": "enabled",
                "budget_tokens": self.thinking.thinking_budget
            },
            tools=tools,
            messages=conversation
        )
        
        # Process thinking blocks
        thinking_blocks = []
        reasoning_steps = []
        
        for i, block in enumerate(response.content):
            if block.type == "thinking":
                thinking_block = self.thinking._analyze_thinking_block(block, i)
                thinking_blocks.append(thinking_block)
                
                reasoning_steps.append({
                    'step': i + 1,
                    'type': thinking_block.step_type.value,
                    'summary': thinking_block.content[:100] + "..." if len(thinking_block.content) > 100 else thinking_block.content,
                    'confidence': thinking_block.confidence
                })
                
                # Extract tool selection reasoning
                if 'tool' in thinking_block.content.lower():
                    tool_selection_reasoning.append(thinking_block.content)
        
        # Handle tool calls iteratively
        while response.stop_reason == "tool_use" and iteration_count < self.max_tool_iterations:
            iteration_count += 1
            
            # Find tool use blocks
            tool_use_blocks = [block for block in response.content if block.type == "tool_use"]
            
            if not tool_use_blocks:
                break
            
            # Execute tools
            current_tool_results = []
            for tool_block in tool_use_blocks:
                tool_call = self._analyze_tool_call(tool_block)
                all_tool_calls.append(tool_call)
                
                tool_result = self._execute_tool(tool_call)
                all_tool_results.append(tool_result)
                current_tool_results.append(tool_result)
            
            # Update conversation with proper context preservation
            conversation = self._preserve_conversation_context(
                conversation, response, current_tool_results
            )
            
            # Continue conversation
            response = self.thinking.client.messages.create(
                model=self.thinking.model,
                max_tokens=self.thinking.max_tokens,
                thinking={
                    "type": "enabled",
                    "budget_tokens": self.thinking.thinking_budget
                },
                tools=tools,
                messages=conversation
            )
            
            # Process additional thinking blocks
            for i, block in enumerate(response.content):
                if block.type == "thinking":
                    thinking_block = self.thinking._analyze_thinking_block(block, len(thinking_blocks) + i)
                    thinking_blocks.append(thinking_block)
                    
                    reasoning_steps.append({
                        'step': len(reasoning_steps) + 1,
                        'type': thinking_block.step_type.value,
                        'summary': thinking_block.content[:100] + "..." if len(thinking_block.content) > 100 else thinking_block.content,
                        'confidence': thinking_block.confidence
                    })
        
        # Extract final answer
        final_answer = ""
        for block in response.content:
            if block.type == "text":
                final_answer = block.text
                break
        
        # Calculate metrics
        total_thinking_tokens = sum(block.tokens_estimated for block in thinking_blocks)
        total_tool_time = sum(result.execution_time for result in all_tool_results)
        tool_success_rate = sum(1 for result in all_tool_results if result.success) / len(all_tool_results) if all_tool_results else 1.0
        
        # Verify reasoning
        verification_passed, confidence_score = self.thinking._verify_reasoning(thinking_blocks, final_answer)
        
        # Tool-specific verification
        if self.enable_tool_verification and all_tool_results:
            tool_verification = all(result.success for result in all_tool_results)
            verification_passed = verification_passed and tool_verification
        
        processing_time = time.time() - start_time
        
        return ToolReasoningResult(
            final_answer=final_answer,
            thinking_blocks=thinking_blocks,
            total_thinking_tokens=total_thinking_tokens,
            reasoning_steps=reasoning_steps,
            confidence_score=confidence_score,
            verification_passed=verification_passed,
            processing_time=processing_time,
            tool_calls=all_tool_calls,
            tool_results=all_tool_results,
            tool_selection_reasoning=tool_selection_reasoning,
            total_tool_time=total_tool_time,
            tool_success_rate=tool_success_rate
        )
    
    def stream_tool_reasoning(
        self,
        prompt: str,
        tools: List[Dict[str, Any]],
        on_thinking_chunk: Optional[Callable] = None,
        on_tool_call: Optional[Callable] = None,
        on_final_chunk: Optional[Callable] = None
    ) -> ToolReasoningResult:
        """
        Stream reasoning process with tool usage.
        
        Args:
            prompt: Problem to solve
            tools: Available tools
            on_thinking_chunk: Callback for thinking updates
            on_tool_call: Callback for tool calls
            on_final_chunk: Callback for final answer chunks
            
        Returns:
            ToolReasoningResult with complete analysis
        """
        # This would implement streaming with tool calls
        # For now, delegate to non-streaming version
        return self.think_and_use_tools(prompt, tools)
    
    def analyze_tool_usage(self, result: ToolReasoningResult) -> Dict[str, Any]:
        """
        Analyze tool usage patterns and effectiveness.
        
        Args:
            result: Tool reasoning result to analyze
            
        Returns:
            Dictionary with usage analysis
        """
        analysis = {
            'tool_statistics': {
                'total_calls': len(result.tool_calls),
                'unique_tools': len(set(call.name for call in result.tool_calls)),
                'success_rate': result.tool_success_rate,
                'average_execution_time': result.total_tool_time / len(result.tool_calls) if result.tool_calls else 0
            },
            'reasoning_quality': {
                'selection_reasoning_length': sum(len(reasoning) for reasoning in result.tool_selection_reasoning),
                'thinking_to_tool_ratio': result.total_thinking_tokens / len(result.tool_calls) if result.tool_calls else 0,
                'confidence_distribution': [call.confidence for call in result.tool_calls]
            },
            'recommendations': []
        }
        
        # Generate recommendations
        if result.tool_success_rate < 0.8:
            analysis['recommendations'].append("Consider improving tool input validation")
        
        if analysis['reasoning_quality']['thinking_to_tool_ratio'] < 100:
            analysis['recommendations'].append("Consider increasing thinking budget for better tool reasoning")
        
        return analysis


def create_sample_tools():
    """Create sample tools for demonstration"""
    return [
        {
            "name": "calculator",
            "description": "Perform basic mathematical calculations",
            "input_schema": {
                "type": "object",
                "properties": {
                    "expression": {
                        "type": "string",
                        "description": "Mathematical expression to evaluate"
                    }
                },
                "required": ["expression"]
            }
        },
        {
            "name": "weather",
            "description": "Get weather information for a location",
            "input_schema": {
                "type": "object",
                "properties": {
                    "location": {
                        "type": "string",
                        "description": "Location to get weather for"
                    }
                },
                "required": ["location"]
            }
        },
        {
            "name": "search",
            "description": "Search for information on a topic",
            "input_schema": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "Search query"
                    }
                },
                "required": ["query"]
            }
        }
    ]


def demonstrate_tool_integration():
    """Demonstrate extended thinking with tools"""
    tool_thinking = ExtendedThinkingWithTools()
    
    # Register some sample tools
    def calculator(expression: str) -> Dict[str, Any]:
        try:
            result = eval(expression)
            return {"result": result, "expression": expression}
        except Exception as e:
            return {"error": str(e), "expression": expression}
    
    def weather(location: str) -> Dict[str, Any]:
        # Mock weather data
        weather_data = {
            "New York": {"temperature": 72, "condition": "Sunny"},
            "London": {"temperature": 62, "condition": "Cloudy"},
            "Paris": {"temperature": 65, "condition": "Rainy"}
        }
        return weather_data.get(location, {"error": f"No data for {location}"})
    
    tool_thinking.register_tool("calculator", calculator)
    tool_thinking.register_tool("weather", weather)
    
    tools = create_sample_tools()[:2]  # Use calculator and weather
    
    # Test problem requiring both tools
    prompt = "What's 15% of 80? Also, what's the weather like in London?"
    
    result = tool_thinking.think_and_use_tools(prompt, tools)
    
    print("=== Extended Thinking with Tools Demonstration ===")
    print(f"Problem: {prompt}")
    print(f"\nTool Calls Made: {len(result.tool_calls)}")
    for i, call in enumerate(result.tool_calls):
        print(f"  Call {i+1}: {call.name} with {call.input_data}")
    
    print(f"\nTool Results:")
    for i, tool_result in enumerate(result.tool_results):
        print(f"  Result {i+1}: Success={tool_result.success}, Data={tool_result.result_data}")
    
    print(f"\nFinal Answer: {result.final_answer}")
    print(f"Tool Success Rate: {result.tool_success_rate:.2f}")
    print(f"Total Tool Time: {result.total_tool_time:.2f}s")
    
    # Analyze usage
    analysis = tool_thinking.analyze_tool_usage(result)
    print(f"\nTool Usage Analysis: {analysis}")


if __name__ == "__main__":
    demonstrate_tool_integration()