"""
Speculative Prompt Caching System
=================================

A production-ready system for optimizing Claude response times through speculative caching.
Reduces time-to-first-token by warming up caches while users are formulating queries.
"""

import asyncio
import aiohttp
import logging
import time
import hashlib
from datetime import datetime, timedelta
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Any, Union, Callable, Tuple
from anthropic import AsyncAnthropic
import json


@dataclass
class CacheWarmupResult:
    """Result of cache warmup operation"""
    success: bool
    warmup_time: float
    cache_key: str
    tokens_cached: int = 0
    error_message: Optional[str] = None


@dataclass
class CachedResponse:
    """Cached response with metadata"""
    response_text: str
    cache_hit: bool
    generation_time: float
    total_time: float  # Including any warmup time
    tokens_used: int
    cache_tokens_read: int = 0
    cache_tokens_created: int = 0
    warmup_result: Optional[CacheWarmupResult] = None


@dataclass
class CacheableContent:
    """Content that can be cached"""
    content: str
    cache_control: Dict[str, str] = field(default_factory=lambda: {"type": "ephemeral"})
    identifier: Optional[str] = None
    ttl_minutes: int = 60  # Time to live in minutes


class SpeculativeCachingSystem:
    """
    Production-ready speculative caching system for Claude.
    
    Features:
    - Automatic cache warming during user input
    - Intelligent cache key generation
    - Cache hit/miss tracking
    - Performance monitoring
    - TTL-based cache management
    - Multiple content source support
    - Error handling and fallbacks
    """
    
    def __init__(
        self,
        api_key: Optional[str] = None,
        model: str = "claude-3-5-sonnet-20241022",
        default_cache_ttl: int = 60,
        max_retries: int = 3,
        warmup_timeout: float = 30.0
    ):
        """
        Initialize the speculative caching system.
        
        Args:
            api_key: Anthropic API key
            model: Claude model to use (must support prompt caching)
            default_cache_ttl: Default cache TTL in minutes
            max_retries: Maximum retry attempts for API calls
            warmup_timeout: Timeout for warmup operations
        """
        self.client = AsyncAnthropic(api_key=api_key)
        self.model = model
        self.default_cache_ttl = default_cache_ttl
        self.max_retries = max_retries
        self.warmup_timeout = warmup_timeout
        
        # Cache management
        self.active_warmups: Dict[str, asyncio.Task] = {}
        self.cache_stats = {
            "warmups_started": 0,
            "warmups_completed": 0,
            "warmups_failed": 0,
            "cache_hits": 0,
            "cache_misses": 0,
            "total_requests": 0
        }
        
        # Setup logging
        self.logger = logging.getLogger(__name__)
        if not self.logger.handlers:
            handler = logging.StreamHandler()
            formatter = logging.Formatter(
                '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
            )
            handler.setFormatter(formatter)
            self.logger.addHandler(handler)
            self.logger.setLevel(logging.INFO)
    
    def _generate_cache_key(self, content: CacheableContent) -> str:
        """Generate a unique cache key for content"""
        if content.identifier:
            return content.identifier
        
        # Generate hash-based key
        content_hash = hashlib.sha256(content.content.encode()).hexdigest()[:16]
        timestamp = datetime.now().strftime("%Y%m%d_%H%M")
        return f"cache_{timestamp}_{content_hash}"
    
    def _create_cache_message(self, content: CacheableContent) -> Dict[str, Any]:
        """Create a message with cache control for warming"""
        return {
            "role": "user",
            "content": [
                {
                    "type": "text",
                    "text": content.content,
                    "cache_control": content.cache_control
                }
            ]
        }
    
    async def _warm_cache_single_token(self, content: CacheableContent) -> CacheWarmupResult:
        """Warm cache by requesting a single token"""
        start_time = time.time()
        cache_key = self._generate_cache_key(content)
        
        try:
            self.logger.info(f"Starting cache warmup for key: {cache_key}")
            
            message = self._create_cache_message(content)
            
            # Request single token to warm cache
            response = await self.client.messages.create(
                model=self.model,
                max_tokens=1,
                messages=[message],
                extra_headers={"anthropic-beta": "prompt-caching-2024-07-31"}
            )
            
            warmup_time = time.time() - start_time
            tokens_cached = getattr(response.usage, 'cache_creation_input_tokens', 0)
            
            self.cache_stats["warmups_completed"] += 1
            
            result = CacheWarmupResult(
                success=True,
                warmup_time=warmup_time,
                cache_key=cache_key,
                tokens_cached=tokens_cached
            )
            
            self.logger.info(f"Cache warmup completed for {cache_key}: {tokens_cached} tokens in {warmup_time:.2f}s")
            return result
            
        except Exception as e:
            warmup_time = time.time() - start_time
            self.cache_stats["warmups_failed"] += 1
            
            self.logger.error(f"Cache warmup failed for {cache_key}: {e}")
            return CacheWarmupResult(
                success=False,
                warmup_time=warmup_time,
                cache_key=cache_key,
                error_message=str(e)
            )
    
    async def start_speculative_warmup(
        self,
        content: CacheableContent,
        warmup_delay: float = 0.0
    ) -> str:
        """
        Start speculative cache warmup in background.
        
        Args:
            content: Content to cache
            warmup_delay: Delay before starting warmup (simulates user typing)
            
        Returns:
            Cache key for tracking the warmup
        """
        cache_key = self._generate_cache_key(content)
        
        # Cancel existing warmup for same key
        if cache_key in self.active_warmups:
            self.active_warmups[cache_key].cancel()
        
        async def warmup_task():
            if warmup_delay > 0:
                await asyncio.sleep(warmup_delay)
            
            result = await self._warm_cache_single_token(content)
            
            # Clean up from active warmups
            if cache_key in self.active_warmups:
                del self.active_warmups[cache_key]
            
            return result
        
        # Start warmup task
        task = asyncio.create_task(warmup_task())
        self.active_warmups[cache_key] = task
        self.cache_stats["warmups_started"] += 1
        
        self.logger.info(f"Started speculative warmup for {cache_key} with {warmup_delay}s delay")
        return cache_key
    
    async def query_with_cache(
        self,
        content: CacheableContent,
        question: str,
        system_prompt: Optional[str] = None,
        wait_for_warmup: bool = True,
        warmup_timeout: Optional[float] = None
    ) -> CachedResponse:
        """
        Query with cached content, optionally waiting for warmup completion.
        
        Args:
            content: Cached content to query
            question: Question to ask about the content
            system_prompt: Optional system prompt
            wait_for_warmup: Whether to wait for warmup to complete
            warmup_timeout: Timeout for waiting for warmup
            
        Returns:
            CachedResponse with query results and cache information
        """
        start_time = time.time()
        cache_key = self._generate_cache_key(content)
        warmup_result = None
        
        try:
            # Wait for warmup if requested
            if wait_for_warmup and cache_key in self.active_warmups:
                timeout = warmup_timeout or self.warmup_timeout
                try:
                    self.logger.info(f"Waiting for warmup completion for {cache_key}")
                    warmup_result = await asyncio.wait_for(
                        self.active_warmups[cache_key],
                        timeout=timeout
                    )
                except asyncio.TimeoutError:
                    self.logger.warning(f"Warmup timeout for {cache_key}")
                    self.active_warmups[cache_key].cancel()
                    del self.active_warmups[cache_key]
            
            # Prepare messages for query
            content_message = self._create_cache_message(content)
            question_message = {"role": "user", "content": [{"type": "text", "text": question}]}
            
            messages = [content_message, question_message]
            
            # Make query with retries
            query_start_time = time.time()
            for attempt in range(self.max_retries):
                try:
                    response = await self.client.messages.create(
                        model=self.model,
                        max_tokens=4096,
                        temperature=0.0,
                        system=system_prompt,
                        messages=messages,
                        extra_headers={"anthropic-beta": "prompt-caching-2024-07-31"}
                    )
                    break
                except Exception as e:
                    self.logger.warning(f"Query attempt {attempt + 1} failed: {e}")
                    if attempt == self.max_retries - 1:
                        raise
                    await asyncio.sleep(2 ** attempt)
            
            generation_time = time.time() - query_start_time
            total_time = time.time() - start_time
            
            # Extract response content
            response_text = ""
            for content_block in response.content:
                if content_block.type == "text":
                    response_text += content_block.text
            
            # Check for cache hit
            cache_tokens_read = getattr(response.usage, 'cache_read_input_tokens', 0)
            cache_tokens_created = getattr(response.usage, 'cache_creation_input_tokens', 0)
            cache_hit = cache_tokens_read > 0
            
            # Update stats
            self.cache_stats["total_requests"] += 1
            if cache_hit:
                self.cache_stats["cache_hits"] += 1
            else:
                self.cache_stats["cache_misses"] += 1
            
            result = CachedResponse(
                response_text=response_text,
                cache_hit=cache_hit,
                generation_time=generation_time,
                total_time=total_time,
                tokens_used=response.usage.output_tokens,
                cache_tokens_read=cache_tokens_read,
                cache_tokens_created=cache_tokens_created,
                warmup_result=warmup_result
            )
            
            self.logger.info(f"Query completed: cache_hit={cache_hit}, "
                           f"generation_time={generation_time:.2f}s, total_time={total_time:.2f}s")
            return result
            
        except Exception as e:
            self.logger.error(f"Error in cached query: {e}")
            return CachedResponse(
                response_text=f"Error: {str(e)}",
                cache_hit=False,
                generation_time=0.0,
                total_time=time.time() - start_time,
                tokens_used=0
            )
    
    async def simulate_user_typing_scenario(
        self,
        content: CacheableContent,
        question: str,
        typing_time: float = 3.0,
        system_prompt: Optional[str] = None
    ) -> Tuple[CachedResponse, CachedResponse]:
        """
        Simulate user typing scenario to demonstrate speculative caching benefits.
        
        Args:
            content: Content to cache
            question: Question user will ask
            typing_time: Time spent "typing" the question
            system_prompt: Optional system prompt
            
        Returns:
            Tuple of (standard_response, speculative_response) for comparison
        """
        self.logger.info(f"Starting typing scenario simulation with {typing_time}s typing time")
        
        # Scenario 1: Standard approach (no speculative caching)
        self.logger.info("Scenario 1: Standard approach")
        standard_start = time.time()
        
        # Simulate user typing time
        await asyncio.sleep(typing_time)
        
        # User submits question - now we need to process everything
        standard_response = await self.query_with_cache(
            content, question, system_prompt, wait_for_warmup=False
        )
        standard_response.total_time = time.time() - standard_start
        
        # Scenario 2: Speculative caching approach
        self.logger.info("Scenario 2: Speculative caching approach")
        speculative_start = time.time()
        
        # Start cache warming immediately when user starts typing
        cache_key = await self.start_speculative_warmup(content)
        
        # Simulate user typing while cache warms
        await asyncio.sleep(typing_time)
        
        # User submits question - cache should be warm
        speculative_response = await self.query_with_cache(
            content, question, system_prompt, wait_for_warmup=True
        )
        speculative_response.total_time = time.time() - speculative_start
        
        # Log comparison
        time_saved = standard_response.total_time - speculative_response.total_time
        percent_improvement = (time_saved / standard_response.total_time) * 100
        
        self.logger.info(f"Performance comparison:")
        self.logger.info(f"  Standard: {standard_response.total_time:.2f}s")
        self.logger.info(f"  Speculative: {speculative_response.total_time:.2f}s")
        self.logger.info(f"  Improvement: {time_saved:.2f}s ({percent_improvement:.1f}%)")
        
        return standard_response, speculative_response
    
    def get_cache_stats(self) -> Dict[str, Any]:
        """Get current cache statistics"""
        total_requests = self.cache_stats["total_requests"]
        cache_hit_rate = (self.cache_stats["cache_hits"] / total_requests * 100 
                         if total_requests > 0 else 0)
        
        warmup_success_rate = (self.cache_stats["warmups_completed"] / 
                              max(1, self.cache_stats["warmups_started"]) * 100)
        
        return {
            **self.cache_stats,
            "cache_hit_rate_percent": cache_hit_rate,
            "warmup_success_rate_percent": warmup_success_rate,
            "active_warmups": len(self.active_warmups)
        }
    
    async def cleanup_active_warmups(self):
        """Clean up any active warmup tasks"""
        for cache_key, task in list(self.active_warmups.items()):
            if not task.done():
                task.cancel()
                try:
                    await task
                except asyncio.CancelledError:
                    pass
            del self.active_warmups[cache_key]
        
        self.logger.info("Cleaned up all active warmup tasks")
    
    def create_large_content_sample(self, size_kb: int = 100) -> CacheableContent:
        """Create a large content sample for testing"""
        # Generate large text content
        base_text = """
        This is a comprehensive document about artificial intelligence and machine learning.
        It covers various topics including neural networks, deep learning, natural language processing,
        computer vision, and their applications across different industries.
        
        The field of artificial intelligence has evolved significantly over the past decades,
        with breakthrough developments in computational power, algorithmic improvements,
        and the availability of large datasets enabling more sophisticated AI systems.
        """
        
        # Repeat and expand to reach target size
        target_chars = size_kb * 1024
        current_text = base_text
        
        while len(current_text) < target_chars:
            current_text += f"\n\nSection {len(current_text) // 1000}: " + base_text
        
        return CacheableContent(
            content=current_text[:target_chars],
            identifier=f"large_content_{size_kb}kb_{int(time.time())}"
        )


# Helper functions for common use cases
async def create_document_reader_with_caching(
    document_content: str,
    api_key: Optional[str] = None
) -> SpeculativeCachingSystem:
    """Create a caching system optimized for document reading"""
    system = SpeculativeCachingSystem(api_key=api_key)
    
    # Pre-warm cache for document
    content = CacheableContent(
        content=document_content,
        identifier=f"doc_reader_{int(time.time())}"
    )
    
    await system.start_speculative_warmup(content)
    return system


async def simulate_chat_interface(
    caching_system: SpeculativeCachingSystem,
    content: CacheableContent,
    questions: List[str],
    typing_speed: float = 3.0
) -> List[CachedResponse]:
    """Simulate a chat interface with speculative caching"""
    responses = []
    
    for i, question in enumerate(questions):
        print(f"\nQuestion {i+1}: {question}")
        
        # Start warmup when user begins typing
        cache_key = await caching_system.start_speculative_warmup(content)
        
        # Simulate typing time
        print(f"User typing for {typing_speed}s...")
        await asyncio.sleep(typing_speed)
        
        # Process question
        response = await caching_system.query_with_cache(
            content, question, wait_for_warmup=True
        )
        
        responses.append(response)
        
        print(f"Response generated in {response.generation_time:.2f}s "
              f"(cache hit: {response.cache_hit})")
    
    return responses


# Example usage and testing
async def main():
    """Example usage of the speculative caching system"""
    
    # Note: You'll need to provide an actual API key for this to work
    ANTHROPIC_API_KEY = "your-anthropic-api-key"
    
    # Create caching system
    caching_system = SpeculativeCachingSystem(api_key=ANTHROPIC_API_KEY)
    
    # Create large content for testing
    large_content = caching_system.create_large_content_sample(50)  # 50KB
    
    print("Speculative Prompt Caching Examples:")
    print("=" * 60)
    
    # Test scenario 1: Typing simulation
    print("\n1. User Typing Simulation:")
    print("-" * 30)
    
    try:
        standard_resp, speculative_resp = await caching_system.simulate_user_typing_scenario(
            large_content,
            "What are the main applications of artificial intelligence?",
            typing_time=3.0
        )
        
        print(f"Standard approach: {standard_resp.total_time:.2f}s")
        print(f"Speculative approach: {speculative_resp.total_time:.2f}s")
        print(f"Time saved: {standard_resp.total_time - speculative_resp.total_time:.2f}s")
        
    except Exception as e:
        print(f"Error in typing simulation: {e}")
    
    # Test scenario 2: Multiple questions
    print("\n2. Multiple Questions with Caching:")
    print("-" * 30)
    
    questions = [
        "What is machine learning?",
        "How do neural networks work?",
        "What are the challenges in AI development?"
    ]
    
    try:
        responses = await simulate_chat_interface(
            caching_system, large_content, questions[:2], typing_speed=2.0
        )
        
        for i, resp in enumerate(responses, 1):
            print(f"Q{i}: Cache hit={resp.cache_hit}, Time={resp.generation_time:.2f}s")
        
    except Exception as e:
        print(f"Error in chat simulation: {e}")
    
    # Show cache statistics
    print("\n3. Cache Statistics:")
    print("-" * 30)
    stats = caching_system.get_cache_stats()
    for key, value in stats.items():
        print(f"{key}: {value}")
    
    # Cleanup
    await caching_system.cleanup_active_warmups()
    
    print("\nNote: This example requires valid API keys and may not work without them.")


if __name__ == "__main__":
    # For testing without async
    print("Speculative Prompt Caching System")
    print("=" * 40)
    print("This system optimizes Claude response times through speculative caching.")
    print("To test, run: python -m asyncio speculative_caching.main")
    print("\nRequired API key:")
    print("- Anthropic API key for Claude")
    print("\nNote: Set up your API key in the main() function before testing.")