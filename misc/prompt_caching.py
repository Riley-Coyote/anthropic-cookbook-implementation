"""Prompt Caching for Performance Optimization.

This module provides production-ready prompt caching capabilities to reduce
latency and costs through intelligent cache management and optimization.
"""

import time
import logging
import hashlib
from typing import List, Dict, Optional, Any, Union, Tuple
from dataclasses import dataclass
from enum import Enum
import anthropic


class CacheType(Enum):
    """Cache type enumeration."""
    EPHEMERAL = "ephemeral"


@dataclass
class CacheBlock:
    """Represents a cacheable content block."""
    text: str
    cache_control: Optional[Dict[str, str]] = None
    block_type: str = "text"
    
    def to_api_format(self) -> Dict[str, Any]:
        """Convert to API format."""
        block = {
            "type": self.block_type,
            "text": self.text
        }
        
        if self.cache_control:
            block["cache_control"] = self.cache_control
            
        return block


@dataclass
class ConversationTurn:
    """Represents a conversation turn with caching metadata."""
    role: str
    content: List[CacheBlock]
    timestamp: float
    cached_tokens: int = 0
    
    def to_api_format(self) -> Dict[str, Any]:
        """Convert to API message format."""
        return {
            "role": self.role,
            "content": [block.to_api_format() for block in self.content]
        }


@dataclass
class CacheMetrics:
    """Caching performance metrics."""
    total_requests: int
    cache_hits: int
    cache_misses: int
    total_cached_tokens: int
    total_execution_time: float
    cache_hit_rate: float
    average_response_time: float
    cost_savings_estimate: float


class ConversationHistory:
    """Manages conversation history with intelligent caching."""
    
    def __init__(self, max_turns: int = 50):
        """Initialize conversation history.
        
        Args:
            max_turns: Maximum number of turns to keep in history.
        """
        self.turns: List[ConversationTurn] = []
        self.max_turns = max_turns
        self.logger = logging.getLogger(__name__)
    
    def add_turn(
        self,
        role: str,
        content: Union[str, List[str], List[CacheBlock]],
        enable_caching: bool = False,
        cache_type: CacheType = CacheType.EPHEMERAL
    ) -> None:
        """Add a turn to the conversation history.
        
        Args:
            role: The role ("user", "assistant", "system").
            content: Content as string, list of strings, or CacheBlocks.
            enable_caching: Whether to enable caching for this turn.
            cache_type: Type of caching to use.
        """
        # Convert content to CacheBlocks
        if isinstance(content, str):
            blocks = [CacheBlock(text=content)]
        elif isinstance(content, list):
            if all(isinstance(item, str) for item in content):
                blocks = [CacheBlock(text=item) for item in content]
            else:
                blocks = content
        else:
            blocks = [content] if isinstance(content, CacheBlock) else []
        
        # Apply caching to the last block if enabled
        if enable_caching and blocks:
            blocks[-1].cache_control = {"type": cache_type.value}
        
        turn = ConversationTurn(
            role=role,
            content=blocks,
            timestamp=time.time()
        )
        
        self.turns.append(turn)
        
        # Maintain max turns limit
        if len(self.turns) > self.max_turns:
            self.turns = self.turns[-self.max_turns:]
    
    def get_turns_for_api(self, include_system: bool = True) -> List[Dict[str, Any]]:
        """Get turns formatted for API calls.
        
        Args:
            include_system: Whether to include system messages.
            
        Returns:
            List of API-formatted messages.
        """
        turns = self.turns
        if not include_system:
            turns = [turn for turn in turns if turn.role != "system"]
        
        return [turn.to_api_format() for turn in turns]
    
    def get_cache_optimized_turns(self) -> List[Dict[str, Any]]:
        """Get turns optimized for caching efficiency.
        
        Applies caching to the most recent user turn for optimal performance.
        
        Returns:
            List of API-formatted messages with optimized caching.
        """
        if not self.turns:
            return []
        
        # Find the most recent user turn
        user_turns = [i for i, turn in enumerate(self.turns) if turn.role == "user"]
        
        if not user_turns:
            return self.get_turns_for_api()
        
        # Create a copy and apply caching to the last user turn
        turns_copy = []
        for i, turn in enumerate(self.turns):
            turn_dict = turn.to_api_format()
            
            # Apply caching to the last user turn
            if i == user_turns[-1] and turn_dict["content"]:
                # Apply cache control to the last content block
                if isinstance(turn_dict["content"][-1], dict):
                    turn_dict["content"][-1]["cache_control"] = {"type": "ephemeral"}
            
            turns_copy.append(turn_dict)
        
        return turns_copy
    
    def clear(self) -> None:
        """Clear conversation history."""
        self.turns.clear()
    
    def get_summary(self) -> Dict[str, Any]:
        """Get summary of conversation history."""
        return {
            "total_turns": len(self.turns),
            "user_turns": len([t for t in self.turns if t.role == "user"]),
            "assistant_turns": len([t for t in self.turns if t.role == "assistant"]),
            "system_turns": len([t for t in self.turns if t.role == "system"]),
            "cached_turns": len([t for t in self.turns if any(
                block.cache_control for block in t.content
            )])
        }


class CachingClient:
    """Enhanced Anthropic client with intelligent prompt caching.
    
    This client automatically manages prompt caching to optimize performance
    and reduce costs while maintaining conversation context.
    """
    
    def __init__(
        self,
        api_key: Optional[str] = None,
        model: str = "claude-3-5-sonnet-20241022",
        enable_auto_caching: bool = True,
        cache_large_content_threshold: int = 1000,
        logger: Optional[logging.Logger] = None
    ):
        """Initialize the caching client.
        
        Args:
            api_key: Anthropic API key.
            model: Model to use for completions.
            enable_auto_caching: Whether to automatically apply caching.
            cache_large_content_threshold: Minimum content length for auto-caching.
            logger: Optional logger instance.
        """
        self.client = anthropic.Anthropic(api_key=api_key)
        self.model = model
        self.enable_auto_caching = enable_auto_caching
        self.cache_threshold = cache_large_content_threshold
        self.logger = logger or logging.getLogger(__name__)
        
        # Metrics tracking
        self.metrics = {
            "total_requests": 0,
            "cache_hits": 0,
            "cache_misses": 0,
            "total_cached_tokens": 0,
            "total_execution_time": 0.0,
            "request_times": []
        }
    
    def create_cached_content(
        self,
        text: str,
        cache_type: CacheType = CacheType.EPHEMERAL
    ) -> Dict[str, Any]:
        """Create cached content block.
        
        Args:
            text: Text content to cache.
            cache_type: Type of cache to use.
            
        Returns:
            Cached content block in API format.
        """
        return {
            "type": "text",
            "text": text,
            "cache_control": {"type": cache_type.value}
        }
    
    def should_cache_content(self, content: str) -> bool:
        """Determine if content should be cached.
        
        Args:
            content: Content to evaluate.
            
        Returns:
            True if content should be cached.
        """
        if not self.enable_auto_caching:
            return False
        
        return len(content) >= self.cache_threshold
    
    def messages_create(
        self,
        messages: List[Dict[str, Any]],
        system: Optional[str] = None,
        system_cache: bool = False,
        max_tokens: int = 1024,
        temperature: float = 0.1,
        enable_caching: bool = True,
        **kwargs
    ) -> anthropic.types.Message:
        """Create a message with intelligent caching.
        
        Args:
            messages: List of message dictionaries.
            system: Optional system prompt.
            system_cache: Whether to cache the system prompt.
            max_tokens: Maximum tokens to generate.
            temperature: Sampling temperature.
            enable_caching: Whether to enable caching optimizations.
            **kwargs: Additional parameters.
            
        Returns:
            Anthropic Message response.
        """
        start_time = time.time()
        
        try:
            # Prepare system message with caching if requested
            system_content = None
            if system:
                if system_cache and self.should_cache_content(system):
                    system_content = [self.create_cached_content(system)]
                else:
                    system_content = system
            
            # Apply auto-caching to messages if enabled
            processed_messages = messages
            if enable_caching and self.enable_auto_caching:
                processed_messages = self._apply_auto_caching(messages)
            
            # Make API call with caching headers
            extra_headers = {"anthropic-beta": "prompt-caching-2024-07-31"}
            
            response = self.client.messages.create(
                model=self.model,
                max_tokens=max_tokens,
                temperature=temperature,
                system=system_content,
                messages=processed_messages,
                extra_headers=extra_headers,
                **kwargs
            )
            
            # Track metrics
            execution_time = time.time() - start_time
            self._update_metrics(response, execution_time)
            
            return response
            
        except Exception as e:
            self.logger.error(f"Message creation failed: {str(e)}")
            raise
    
    def _apply_auto_caching(self, messages: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Apply automatic caching to messages.
        
        Args:
            messages: Original messages.
            
        Returns:
            Messages with auto-caching applied.
        """
        if not messages:
            return messages
        
        processed_messages = []
        
        for message in messages:
            processed_message = message.copy()
            content = message.get("content", [])
            
            # Handle string content
            if isinstance(content, str):
                if self.should_cache_content(content):
                    processed_message["content"] = [self.create_cached_content(content)]
                else:
                    processed_message["content"] = [{"type": "text", "text": content}]
            
            # Handle list content
            elif isinstance(content, list):
                processed_content = []
                for item in content:
                    if isinstance(item, dict) and item.get("type") == "text":
                        text = item.get("text", "")
                        if self.should_cache_content(text) and not item.get("cache_control"):
                            item = self.create_cached_content(text)
                    processed_content.append(item)
                processed_message["content"] = processed_content
            
            processed_messages.append(processed_message)
        
        return processed_messages
    
    def _update_metrics(self, response: anthropic.types.Message, execution_time: float) -> None:
        """Update performance metrics.
        
        Args:
            response: API response.
            execution_time: Request execution time.
        """
        self.metrics["total_requests"] += 1
        self.metrics["total_execution_time"] += execution_time
        self.metrics["request_times"].append(execution_time)
        
        # Check for cache usage in response
        usage = getattr(response, 'usage', None)
        if usage:
            cache_read_tokens = getattr(usage, 'cache_read_input_tokens', 0)
            cache_creation_tokens = getattr(usage, 'cache_creation_input_tokens', 0)
            
            if cache_read_tokens > 0:
                self.metrics["cache_hits"] += 1
                self.metrics["total_cached_tokens"] += cache_read_tokens
            else:
                self.metrics["cache_misses"] += 1
            
            if cache_creation_tokens > 0:
                self.metrics["total_cached_tokens"] += cache_creation_tokens
    
    def conversation_create(
        self,
        history: ConversationHistory,
        system: Optional[str] = None,
        system_cache: bool = True,
        **kwargs
    ) -> anthropic.types.Message:
        """Create a message using conversation history.
        
        Args:
            history: ConversationHistory instance.
            system: Optional system prompt.
            system_cache: Whether to cache system prompt.
            **kwargs: Additional parameters.
            
        Returns:
            Anthropic Message response.
        """
        messages = history.get_cache_optimized_turns()
        
        return self.messages_create(
            messages=messages,
            system=system,
            system_cache=system_cache,
            **kwargs
        )
    
    def get_cache_metrics(self) -> CacheMetrics:
        """Get comprehensive cache performance metrics.
        
        Returns:
            CacheMetrics object with performance data.
        """
        total_requests = self.metrics["total_requests"]
        
        if total_requests == 0:
            return CacheMetrics(
                total_requests=0,
                cache_hits=0,
                cache_misses=0,
                total_cached_tokens=0,
                total_execution_time=0.0,
                cache_hit_rate=0.0,
                average_response_time=0.0,
                cost_savings_estimate=0.0
            )
        
        cache_hit_rate = (self.metrics["cache_hits"] / total_requests) * 100
        average_response_time = (
            self.metrics["total_execution_time"] / total_requests
        )
        
        # Estimate cost savings (cached tokens are 90% cheaper)
        cached_tokens = self.metrics["total_cached_tokens"]
        cost_savings_estimate = cached_tokens * 0.9  # 90% savings approximation
        
        return CacheMetrics(
            total_requests=total_requests,
            cache_hits=self.metrics["cache_hits"],
            cache_misses=self.metrics["cache_misses"],
            total_cached_tokens=cached_tokens,
            total_execution_time=self.metrics["total_execution_time"],
            cache_hit_rate=cache_hit_rate,
            average_response_time=average_response_time,
            cost_savings_estimate=cost_savings_estimate
        )
    
    def reset_metrics(self) -> None:
        """Reset performance metrics."""
        self.metrics = {
            "total_requests": 0,
            "cache_hits": 0,
            "cache_misses": 0,
            "total_cached_tokens": 0,
            "total_execution_time": 0.0,
            "request_times": []
        }
    
    def create_document_chat(
        self,
        document_content: str,
        question: str,
        document_cache: bool = True,
        **kwargs
    ) -> anthropic.types.Message:
        """Create a chat about a document with optimized caching.
        
        Args:
            document_content: Large document content to cache.
            question: Question about the document.
            document_cache: Whether to cache the document.
            **kwargs: Additional parameters.
            
        Returns:
            Anthropic Message response.
        """
        # Create messages with cached document
        content_blocks = []
        
        if document_cache:
            content_blocks.append(self.create_cached_content(document_content))
        else:
            content_blocks.append({"type": "text", "text": document_content})
        
        content_blocks.append({"type": "text", "text": question})
        
        messages = [{
            "role": "user", 
            "content": content_blocks
        }]
        
        return self.messages_create(messages=messages, **kwargs)
    
    def get_performance_summary(self) -> Dict[str, Any]:
        """Get a comprehensive performance summary.
        
        Returns:
            Dictionary with performance analysis.
        """
        metrics = self.get_cache_metrics()
        request_times = self.metrics["request_times"]
        
        summary = {
            "cache_performance": {
                "hit_rate": f"{metrics.cache_hit_rate:.1f}%",
                "total_hits": metrics.cache_hits,
                "total_misses": metrics.cache_misses,
                "cached_tokens": metrics.total_cached_tokens
            },
            "timing_performance": {
                "total_requests": metrics.total_requests,
                "total_time": f"{metrics.total_execution_time:.2f}s",
                "average_time": f"{metrics.average_response_time:.2f}s",
                "min_time": f"{min(request_times):.2f}s" if request_times else "N/A",
                "max_time": f"{max(request_times):.2f}s" if request_times else "N/A"
            },
            "cost_analysis": {
                "estimated_savings": f"{metrics.cost_savings_estimate:.0f} tokens",
                "cache_efficiency": (
                    f"{(metrics.total_cached_tokens / metrics.total_requests):.0f} tokens/request"
                    if metrics.total_requests > 0 else "N/A"
                )
            }
        }
        
        return summary