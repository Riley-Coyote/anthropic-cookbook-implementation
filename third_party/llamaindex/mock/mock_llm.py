"""
Mock LLM implementations for testing and development.
"""

import re
import json
import random
from typing import Any, Dict, List, Optional, Union
import time


class MockAnthropicLLM:
    """
    Mock implementation of Anthropic LLM for testing purposes.
    
    This class simulates the behavior of the real Anthropic LLM without
    making actual API calls, making it useful for testing and development.
    """
    
    def __init__(self, model: str = "claude-3-opus-20240229", 
                 temperature: float = 0.0, max_tokens: Optional[int] = None):
        """
        Initialize mock LLM.
        
        Args:
            model: Model name (for compatibility)
            temperature: Temperature parameter (affects randomness in mock responses)
            max_tokens: Maximum tokens to generate
        """
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens
        
        # Pre-defined responses for common queries
        self.response_patterns = {
            # RAG-related queries
            "what did.*author.*growing up": (
                "Based on the provided context, the author worked on writing and programming "
                "while growing up. For writing, he wrote short stories, though he felt they were "
                "not very good and lacked plot. For programming, in 9th grade he started working "
                "with an IBM 1401 computer using Fortran and punch cards."
            ),
            
            # Financial/revenue queries
            "revenue.*growth.*lyft.*2021": (
                "According to the financial data, Lyft's revenue increased by $843.6 million, "
                "or 36%, in 2021 compared to 2020. This growth was primarily driven by a "
                "significant increase in Active Riders as COVID-19 restrictions eased."
            ),
            
            "revenue.*growth.*uber.*2021": (
                "Based on the financial information, Uber's revenue grew by $8.5 billion, "
                "or 57%, from $14.1 billion in 2020 to $22.6 billion in 2021. This significant "
                "growth was driven by recovery in mobility demand and expansion of services."
            ),
            
            # Comparison queries
            "compare.*uber.*lyft": (
                "Comparing Uber and Lyft's 2021 performance: Uber had significantly higher "
                "revenue growth (57% vs 36%) and operates in more markets with diversified "
                "services including food delivery and freight, while Lyft focuses primarily "
                "on ridesharing in North America."
            ),
            
            # Math/calculation queries
            "20.*\\+.*\\(.*2.*\\*.*4.*\\)": (
                "To calculate 20+(2*4) step by step:\n"
                "1. First, calculate 2*4 = 8\n"
                "2. Then, add 20 + 8 = 28\n"
                "Therefore, 20+(2*4) = 28"
            ),
            
            # ReAct agent responses
            "thought.*action.*multiply": (
                "Thought: I need to use the multiply tool to calculate 2*4 first.\n"
                "Action: multiply\n"
                "Action Input: {\"a\": 2, \"b\": 4}"
            ),
            
            "thought.*action.*add": (
                "Thought: Now I can add 20 to the result of 2*4 which is 8.\n"
                "Action: add\n"
                "Action Input: {\"a\": 20, \"b\": 8}"
            ),
            
            # Summary queries
            "summary.*document": (
                "This document discusses the author's early experiences with writing and "
                "programming. Key points include: early attempts at writing short stories "
                "despite feeling they lacked plot structure, and initial programming "
                "experiences using an IBM 1401 computer with Fortran and punch cards."
            ),
            
            # Population queries
            "population.*toronto": (
                "According to the context information, the population of Toronto in 2021 "
                "was 2,794,356, making it the fourth-most populous city in North America."
            ),
            
            # General context-based responses
            "context.*information": (
                "Based on the provided context, I can extract the relevant information "
                "to answer your query. The documents contain specific details that address "
                "your question."
            )
        }
        
        # Default responses for different query types
        self.default_responses = {
            "question": "Based on the provided context, here is the relevant information to answer your question.",
            "calculation": "I can help you with that calculation. Let me work through it step by step.",
            "comparison": "Let me compare these items based on the available information.",
            "summary": "Here is a summary of the key points from the provided context.",
            "analysis": "Based on my analysis of the provided information, here are the key insights."
        }
    
    def complete(self, prompt: str, **kwargs) -> 'MockCompletionResponse':
        """
        Generate a completion for the given prompt.
        
        Args:
            prompt: Input prompt
            **kwargs: Additional parameters
            
        Returns:
            Mock completion response
        """
        # Simulate processing time
        time.sleep(0.1 if self.temperature == 0 else random.uniform(0.1, 0.3))
        
        # Check for pattern matches
        prompt_lower = prompt.lower()
        
        for pattern, response in self.response_patterns.items():
            if re.search(pattern, prompt_lower):
                # Add some randomness if temperature > 0
                if self.temperature > 0:
                    response = self._add_variation(response)
                
                return MockCompletionResponse(response)
        
        # Generate default response based on prompt characteristics
        response = self._generate_default_response(prompt)
        
        # Apply temperature-based variation
        if self.temperature > 0:
            response = self._add_variation(response)
        
        return MockCompletionResponse(response)
    
    def generate(self, prompt: str, **kwargs) -> str:
        """Alternative interface for completion."""
        response = self.complete(prompt, **kwargs)
        return str(response)
    
    def _generate_default_response(self, prompt: str) -> str:
        """Generate a default response based on prompt characteristics."""
        prompt_lower = prompt.lower()
        
        # Detect query type and respond accordingly
        if any(word in prompt_lower for word in ["calculate", "multiply", "add", "subtract", "math"]):
            return self.default_responses["calculation"]
        
        elif any(word in prompt_lower for word in ["compare", "contrast", "difference", "versus"]):
            return self.default_responses["comparison"]
        
        elif any(word in prompt_lower for word in ["summary", "summarize", "overview"]):
            return self.default_responses["summary"]
        
        elif any(word in prompt_lower for word in ["analyze", "analysis", "examine"]):
            return self.default_responses["analysis"]
        
        elif "?" in prompt:
            return self.default_responses["question"]
        
        else:
            return f"Based on the input '{prompt[:50]}...', here is my response."
    
    def _add_variation(self, response: str) -> str:
        """Add slight variations to responses based on temperature."""
        if self.temperature == 0:
            return response
        
        # Simple variations for non-zero temperature
        variations = [
            response,
            response.replace("Based on", "According to"),
            response.replace("the provided", "the available"),
            response.replace("information", "data"),
            response.replace("context", "source material")
        ]
        
        return random.choice(variations)
    
    def get_model_name(self) -> str:
        """Get the model name."""
        return self.model
    
    def get_parameters(self) -> Dict[str, Any]:
        """Get model parameters."""
        return {
            "model": self.model,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens
        }


class MockCompletionResponse:
    """Mock completion response object."""
    
    def __init__(self, text: str, metadata: Optional[Dict[str, Any]] = None):
        self.text = text
        self.metadata = metadata or {}
        
        # Simulate token usage
        self.usage = {
            "prompt_tokens": len(text.split()) // 2,  # Rough estimate
            "completion_tokens": len(text.split()),
            "total_tokens": len(text.split()) * 1.5
        }
    
    def __str__(self) -> str:
        return self.text
    
    def __repr__(self) -> str:
        return f"MockCompletionResponse(text='{self.text[:50]}...', tokens={self.usage['completion_tokens']})"


class MockChatLLM(MockAnthropicLLM):
    """Mock implementation for chat-based LLM interfaces."""
    
    def chat(self, messages: List[Dict[str, str]], **kwargs) -> 'MockChatResponse':
        """
        Process a chat conversation.
        
        Args:
            messages: List of message dictionaries with 'role' and 'content'
            **kwargs: Additional parameters
            
        Returns:
            Mock chat response
        """
        # Combine all messages into a single prompt
        prompt_parts = []
        for msg in messages:
            role = msg.get('role', 'user')
            content = msg.get('content', '')
            prompt_parts.append(f"{role}: {content}")
        
        full_prompt = "\n".join(prompt_parts)
        
        # Use the completion method to generate response
        completion = self.complete(full_prompt, **kwargs)
        
        return MockChatResponse(completion.text, messages)
    
    def stream_chat(self, messages: List[Dict[str, str]], **kwargs):
        """Mock streaming chat interface."""
        response = self.chat(messages, **kwargs)
        
        # Simulate streaming by yielding chunks
        words = response.message.split()
        for i, word in enumerate(words):
            chunk = MockChatStreamChunk(word + " ", i == len(words) - 1)
            yield chunk
            time.sleep(0.01)  # Simulate streaming delay


class MockChatResponse:
    """Mock chat response object."""
    
    def __init__(self, message: str, conversation_history: List[Dict[str, str]]):
        self.message = message
        self.conversation_history = conversation_history
        
        # Add the response to conversation history
        self.conversation_history.append({
            "role": "assistant",
            "content": message
        })
    
    def __str__(self) -> str:
        return self.message


class MockChatStreamChunk:
    """Mock streaming chat chunk."""
    
    def __init__(self, content: str, is_final: bool = False):
        self.content = content
        self.is_final = is_final
        self.delta = {"content": content}
    
    def __str__(self) -> str:
        return self.content