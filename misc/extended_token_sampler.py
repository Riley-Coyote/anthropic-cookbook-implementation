"""
Extended Token Sampling System
==============================

A production-ready system for handling responses beyond the max tokens limit
using continuation prompts and intelligent text reconstruction.
"""

import logging
import time
import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Any, Union, Callable
from anthropic import Anthropic
from enum import Enum


class StopReason(Enum):
    """Reasons why generation stopped"""
    MAX_TOKENS = "max_tokens"
    STOP_SEQUENCE = "stop_sequence"
    END_TURN = "end_turn"
    NATURAL_END = "natural_end"


@dataclass
class TextSegment:
    """A segment of generated text"""
    content: str
    segment_number: int
    stop_reason: StopReason
    tokens_used: int
    generation_time: float
    metadata: Optional[Dict[str, Any]] = None


@dataclass
class ExtendedResponse:
    """Complete extended response from multiple segments"""
    full_text: str
    segments: List[TextSegment] = field(default_factory=list)
    total_tokens: int = 0
    total_time: float = 0.0
    num_continuations: int = 0
    completion_status: str = "completed"  # completed, max_continuations, error
    metadata: Optional[Dict[str, Any]] = None


class ExtendedTokenSampler:
    """
    Production-ready system for generating responses beyond max token limits.
    
    Features:
    - Automatic continuation when hitting token limits
    - Smart continuation prompt generation
    - Text coherence preservation
    - Configurable stopping conditions
    - Progress tracking and monitoring
    - Error handling and recovery
    """
    
    def __init__(
        self,
        api_key: Optional[str] = None,
        model: str = "claude-3-sonnet-20240229",
        max_tokens_per_request: int = 4096,
        max_continuations: int = 10,
        continuation_overlap: int = 50,
        max_retries: int = 3
    ):
        """
        Initialize the extended token sampler.
        
        Args:
            api_key: Anthropic API key
            model: Claude model to use
            max_tokens_per_request: Maximum tokens per individual request
            max_continuations: Maximum number of continuation requests
            continuation_overlap: Number of tokens to overlap for context
            max_retries: Maximum retry attempts for API calls
        """
        self.client = Anthropic(api_key=api_key)
        self.model = model
        self.max_tokens_per_request = max_tokens_per_request
        self.max_continuations = max_continuations
        self.continuation_overlap = continuation_overlap
        self.max_retries = max_retries
        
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
    
    def _estimate_tokens(self, text: str) -> int:
        """Rough token estimation (approximate)"""
        # Simple heuristic: ~1.3 tokens per word
        return int(len(text.split()) * 1.3)
    
    def _get_continuation_context(self, text: str, overlap_tokens: int) -> str:
        """Extract context for continuation from the end of existing text"""
        words = text.split()
        
        # Estimate how many words correspond to the overlap tokens
        overlap_words = int(overlap_tokens / 1.3)
        
        if len(words) <= overlap_words:
            return text
        
        # Take the last N words for context
        context_words = words[-overlap_words:]
        return " ".join(context_words)
    
    def _build_continuation_prompt(
        self,
        original_prompt: str,
        previous_text: str,
        continuation_strategy: str = "seamless"
    ) -> str:
        """Build prompt for continuing generation"""
        
        context = self._get_continuation_context(previous_text, self.continuation_overlap)
        
        if continuation_strategy == "seamless":
            # Continue seamlessly from where we left off
            continuation_prompt = f"""{original_prompt}

Here is what has been written so far:
{previous_text}

Please continue writing from where the text left off, maintaining the same style, tone, and structure. Do not repeat what has already been written. Continue seamlessly as if this is one continuous piece of writing."""
            
        elif continuation_strategy == "explicit":
            # Explicitly ask to continue
            continuation_prompt = f"""{original_prompt}

Previous content:
{context}...

Continue from where the previous content left off. Maintain consistency in style and content."""
            
        elif continuation_strategy == "summary_continue":
            # Provide summary and continue
            continuation_prompt = f"""{original_prompt}

What has been written so far (last part):
...{context}

Please continue the writing from this point, maintaining the established narrative flow and style."""
            
        else:
            # Default to seamless
            continuation_prompt = f"""{original_prompt}

Previous text:
{previous_text}

Continue writing from where this left off."""
        
        return continuation_prompt
    
    def _detect_natural_completion(self, text: str) -> bool:
        """Detect if the text appears to be naturally completed"""
        
        # Check for common ending patterns
        ending_patterns = [
            r'\.\s*$',  # Ends with period
            r'[.!?]\s*$',  # Ends with sentence-ending punctuation
            r'"\s*$',  # Ends with closing quote
            r'\)\s*$',  # Ends with closing parenthesis
            r'}\s*$',   # Ends with closing brace
            r'>\s*$',   # Ends with closing tag
        ]
        
        text_end = text.strip()[-50:]  # Check last 50 characters
        
        for pattern in ending_patterns:
            if re.search(pattern, text_end):
                return True
        
        # Check for completion words/phrases
        completion_phrases = [
            "the end", "conclusion", "in summary", "to conclude",
            "finally", "in closing", "that's all", "complete"
        ]
        
        text_lower = text.lower()
        for phrase in completion_phrases:
            if phrase in text_lower[-100:]:  # Check last 100 characters
                return True
        
        return False
    
    def _clean_continuation_overlap(self, previous_text: str, new_text: str) -> str:
        """Remove potential overlap between previous and new text"""
        
        # Get the ending of previous text
        prev_ending = previous_text.strip()[-200:]  # Last 200 characters
        
        # Check if new text starts with similar content
        new_beginning = new_text.strip()[:200]  # First 200 characters
        
        # Simple overlap detection (can be improved)
        words_prev = prev_ending.split()[-20:]  # Last 20 words
        words_new = new_text.split()[:50]  # First 50 words
        
        # Find overlap
        max_overlap = 0
        for i in range(len(words_prev)):
            for j in range(len(words_new)):
                overlap_len = 0
                while (i + overlap_len < len(words_prev) and 
                       j + overlap_len < len(words_new) and
                       words_prev[i + overlap_len] == words_new[j + overlap_len]):
                    overlap_len += 1
                if overlap_len > max_overlap:
                    max_overlap = overlap_len
        
        # Remove overlap if significant
        if max_overlap > 3:  # More than 3 words overlap
            words_to_remove = max_overlap
            cleaned_words = words_new[words_to_remove:]
            return " ".join(cleaned_words)
        
        return new_text
    
    def generate_extended_response(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        continuation_strategy: str = "seamless",
        stop_on_natural_end: bool = True,
        temperature: float = 0.7,
        custom_stop_sequences: Optional[List[str]] = None,
        progress_callback: Optional[Callable[[int, str], None]] = None
    ) -> ExtendedResponse:
        """
        Generate an extended response that can exceed max token limits.
        
        Args:
            prompt: Initial prompt for generation
            system_prompt: Optional system prompt
            continuation_strategy: Strategy for continuation prompts
            stop_on_natural_end: Whether to stop if natural completion is detected
            temperature: Generation temperature
            custom_stop_sequences: Custom stop sequences
            progress_callback: Optional callback for progress updates
            
        Returns:
            ExtendedResponse with full generated text
        """
        start_time = time.time()
        segments = []
        full_text = ""
        total_tokens = 0
        continuation_count = 0
        
        try:
            self.logger.info(f"Starting extended generation with max {self.max_continuations} continuations")
            
            # Initial generation
            current_prompt = prompt
            messages = [{"role": "user", "content": current_prompt}]
            
            while continuation_count <= self.max_continuations:
                segment_start_time = time.time()
                
                # Make API call with retries
                for attempt in range(self.max_retries):
                    try:
                        response = self.client.messages.create(
                            model=self.model,
                            max_tokens=self.max_tokens_per_request,
                            temperature=temperature,
                            system=system_prompt,
                            messages=messages,
                            stop_sequences=custom_stop_sequences
                        )
                        break
                    except Exception as e:
                        self.logger.warning(f"API call attempt {attempt + 1} failed: {e}")
                        if attempt == self.max_retries - 1:
                            raise
                        time.sleep(2 ** attempt)
                
                # Extract response content
                segment_text = response.content[0].text
                segment_time = time.time() - segment_start_time
                
                # Determine stop reason
                if response.stop_reason == "max_tokens":
                    stop_reason = StopReason.MAX_TOKENS
                elif response.stop_reason == "stop_sequence":
                    stop_reason = StopReason.STOP_SEQUENCE
                else:
                    stop_reason = StopReason.END_TURN
                
                # Clean overlap if this is a continuation
                if continuation_count > 0:
                    segment_text = self._clean_continuation_overlap(full_text, segment_text)
                
                # Create segment
                segment = TextSegment(
                    content=segment_text,
                    segment_number=continuation_count + 1,
                    stop_reason=stop_reason,
                    tokens_used=response.usage.output_tokens,
                    generation_time=segment_time,
                    metadata={
                        "input_tokens": response.usage.input_tokens,
                        "continuation_number": continuation_count
                    }
                )
                
                segments.append(segment)
                full_text += segment_text
                total_tokens += segment.tokens_used
                
                # Progress callback
                if progress_callback:
                    progress_callback(continuation_count + 1, segment_text)
                
                self.logger.info(f"Segment {continuation_count + 1}: {segment.tokens_used} tokens, "
                               f"stop reason: {stop_reason.value}")
                
                # Check stopping conditions
                if stop_reason != StopReason.MAX_TOKENS:
                    # Stopped for reason other than max tokens
                    break
                
                if stop_on_natural_end and self._detect_natural_completion(full_text):
                    # Natural completion detected
                    self.logger.info("Natural completion detected, stopping generation")
                    break
                
                if continuation_count >= self.max_continuations:
                    # Hit max continuations
                    self.logger.info(f"Hit maximum continuations ({self.max_continuations})")
                    break
                
                # Prepare for continuation
                continuation_count += 1
                continuation_prompt = self._build_continuation_prompt(
                    prompt, full_text, continuation_strategy
                )
                messages = [{"role": "user", "content": continuation_prompt}]
            
            # Determine completion status
            if continuation_count > self.max_continuations:
                completion_status = "max_continuations"
            elif stop_on_natural_end and self._detect_natural_completion(full_text):
                completion_status = "natural_end"
            else:
                completion_status = "completed"
            
            total_time = time.time() - start_time
            
            result = ExtendedResponse(
                full_text=full_text,
                segments=segments,
                total_tokens=total_tokens,
                total_time=total_time,
                num_continuations=continuation_count,
                completion_status=completion_status,
                metadata={
                    "model_used": self.model,
                    "max_tokens_per_request": self.max_tokens_per_request,
                    "continuation_strategy": continuation_strategy,
                    "initial_prompt_length": len(prompt),
                    "final_text_length": len(full_text),
                    "average_tokens_per_segment": total_tokens / len(segments) if segments else 0
                }
            )
            
            self.logger.info(f"Extended generation completed: {total_tokens} total tokens, "
                           f"{continuation_count} continuations, {total_time:.2f}s")
            return result
            
        except Exception as e:
            self.logger.error(f"Error in extended generation: {e}")
            return ExtendedResponse(
                full_text=full_text,  # Return what we have so far
                segments=segments,
                total_tokens=total_tokens,
                total_time=time.time() - start_time,
                num_continuations=continuation_count,
                completion_status="error",
                metadata={"error": str(e)}
            )
    
    def generate_with_streaming_callback(
        self,
        prompt: str,
        callback: Callable[[str], None],
        **kwargs
    ) -> ExtendedResponse:
        """Generate with streaming callback for real-time updates"""
        
        def progress_callback(segment_num: int, segment_text: str):
            callback(segment_text)
        
        return self.generate_extended_response(
            prompt,
            progress_callback=progress_callback,
            **kwargs
        )
    
    def estimate_total_length(self, prompt: str, target_tokens: int) -> Dict[str, Any]:
        """Estimate how many continuations will be needed for target length"""
        
        estimated_continuations = max(0, (target_tokens - self.max_tokens_per_request) // self.max_tokens_per_request)
        estimated_time = estimated_continuations * 30  # Rough estimate: 30s per continuation
        
        return {
            "target_tokens": target_tokens,
            "tokens_per_request": self.max_tokens_per_request,
            "estimated_continuations": estimated_continuations,
            "estimated_time_seconds": estimated_time,
            "feasible": estimated_continuations <= self.max_continuations
        }
    
    def save_extended_response(self, response: ExtendedResponse, filepath: str):
        """Save extended response to file with metadata"""
        import json
        
        data = {
            "full_text": response.full_text,
            "total_tokens": response.total_tokens,
            "total_time": response.total_time,
            "num_continuations": response.num_continuations,
            "completion_status": response.completion_status,
            "segments": [
                {
                    "segment_number": seg.segment_number,
                    "content": seg.content,
                    "stop_reason": seg.stop_reason.value,
                    "tokens_used": seg.tokens_used,
                    "generation_time": seg.generation_time
                }
                for seg in response.segments
            ],
            "metadata": response.metadata
        }
        
        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(data, f, indent=2, ensure_ascii=False)
        
        self.logger.info(f"Saved extended response to {filepath}")


# Helper functions
def create_story_prompt(topic: str, length: str = "long") -> str:
    """Create a prompt for generating long stories"""
    return f"""Please write a {length} story about {topic}. 
    
Make sure to include:
- Rich character development
- Detailed world-building
- An engaging plot with multiple scenes
- Descriptive language and dialogue
- A satisfying conclusion

Take your time to develop the story fully with multiple chapters or sections."""


def create_analysis_prompt(subject: str) -> str:
    """Create a prompt for generating comprehensive analysis"""
    return f"""Please provide a comprehensive analysis of {subject}.

Include the following sections:
1. Introduction and overview
2. Historical background and context
3. Key concepts and principles
4. Current state and developments
5. Challenges and limitations
6. Future prospects and implications
7. Detailed examples and case studies
8. Conclusion and summary

Make sure each section is thoroughly developed with specific details, examples, and analysis."""


# Example usage and testing
if __name__ == "__main__":
    # Example usage
    sampler = ExtendedTokenSampler(max_tokens_per_request=1000, max_continuations=5)  # Smaller for testing
    
    # Test prompts
    test_prompts = [
        create_story_prompt("a time traveler who keeps changing the same day"),
        create_analysis_prompt("artificial intelligence and its impact on society"),
        "Write a detailed technical guide for building a web application from scratch",
        "Create a comprehensive business plan for a sustainable technology startup"
    ]
    
    print("Extended Token Sampling Examples:")
    print("=" * 60)
    
    for i, prompt in enumerate(test_prompts, 1):
        print(f"\nPrompt {i}: {prompt[:80]}...")
        print("-" * 40)
        
        try:
            # Estimate requirements
            estimation = sampler.estimate_total_length(prompt, 5000)  # Target 5000 tokens
            print(f"Estimation: {estimation['estimated_continuations']} continuations, "
                 f"{estimation['estimated_time_seconds']}s")
            
            # Simple progress callback
            def progress(segment_num, text):
                print(f"  Segment {segment_num}: {len(text)} characters")
            
            # Generate extended response
            response = sampler.generate_extended_response(
                prompt,
                progress_callback=progress,
                stop_on_natural_end=True
            )
            
            print(f"\nResults:")
            print(f"  Total tokens: {response.total_tokens}")
            print(f"  Segments: {len(response.segments)}")
            print(f"  Continuations: {response.num_continuations}")
            print(f"  Status: {response.completion_status}")
            print(f"  Total time: {response.total_time:.2f}s")
            print(f"  Text length: {len(response.full_text)} characters")
            
            # Show text preview
            preview = response.full_text[:300] + "..." if len(response.full_text) > 300 else response.full_text
            print(f"  Preview: {preview}")
            
            # Break after first example to avoid long output
            break
            
        except Exception as e:
            print(f"Error: {e}")
    
    print(f"\nNote: This example uses small token limits for testing. "
          f"For real usage, provide your Anthropic API key and use larger limits.")