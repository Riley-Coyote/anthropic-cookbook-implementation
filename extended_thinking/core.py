"""
Core Extended Thinking Implementation

This module provides the core ExtendedThinking class that demonstrates Claude's advanced
reasoning capabilities with chain-of-thought processing, verification mechanisms,
and transparent step-by-step problem solving.
"""

import anthropic
import json
import time
from typing import Dict, List, Optional, Union, Any, Tuple
from dataclasses import dataclass
from enum import Enum


class ReasoningStep(Enum):
    """Enumeration of reasoning step types"""
    ANALYSIS = "analysis"
    HYPOTHESIS = "hypothesis"
    VERIFICATION = "verification"
    CONCLUSION = "conclusion"
    SELF_CORRECTION = "self_correction"


@dataclass
class ThinkingBlock:
    """Data structure for thinking block analysis"""
    content: str
    signature: Optional[str]
    tokens_estimated: int
    step_type: ReasoningStep
    confidence: float
    
    def __post_init__(self):
        """Validate thinking block data"""
        if not self.content:
            raise ValueError("Thinking block content cannot be empty")
        if not 0 <= self.confidence <= 1:
            raise ValueError("Confidence must be between 0 and 1")


@dataclass
class ReasoningResult:
    """Complete reasoning result with analysis"""
    final_answer: str
    thinking_blocks: List[ThinkingBlock]
    total_thinking_tokens: int
    reasoning_steps: List[Dict[str, Any]]
    confidence_score: float
    verification_passed: bool
    processing_time: float
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert result to dictionary for serialization"""
        return {
            'final_answer': self.final_answer,
            'thinking_blocks': [
                {
                    'content': block.content[:200] + "..." if len(block.content) > 200 else block.content,
                    'step_type': block.step_type.value,
                    'confidence': block.confidence,
                    'tokens_estimated': block.tokens_estimated
                }
                for block in self.thinking_blocks
            ],
            'total_thinking_tokens': self.total_thinking_tokens,
            'reasoning_steps': self.reasoning_steps,
            'confidence_score': self.confidence_score,
            'verification_passed': self.verification_passed,
            'processing_time': self.processing_time
        }


class ExtendedThinking:
    """
    Core class for extended thinking capabilities with advanced reasoning patterns.
    
    This class provides transparent access to Claude's step-by-step reasoning process,
    including chain-of-thought analysis, verification mechanisms, and self-correction.
    """
    
    def __init__(
        self,
        api_key: Optional[str] = None,
        model: str = "claude-3-7-sonnet-20250219",
        max_tokens: int = 4000,
        thinking_budget: int = 2000,
        enable_verification: bool = True,
        enable_self_correction: bool = True
    ):
        """
        Initialize ExtendedThinking with configuration options.
        
        Args:
            api_key: Anthropic API key (uses environment variable if None)
            model: Claude model to use (must support extended thinking)
            max_tokens: Maximum tokens for response
            thinking_budget: Token budget for thinking blocks
            enable_verification: Enable reasoning verification
            enable_self_correction: Enable self-correction mechanisms
        """
        self.client = anthropic.Anthropic(api_key=api_key)
        self.model = model
        self.max_tokens = max_tokens
        self.thinking_budget = max(thinking_budget, 1024)  # Enforce minimum
        self.enable_verification = enable_verification
        self.enable_self_correction = enable_self_correction
        
        # Validate model compatibility
        if "claude-3-7-sonnet" not in model.lower():
            raise ValueError(f"Model {model} may not support extended thinking")
    
    def _estimate_tokens(self, text: str) -> int:
        """Estimate token count for text (rough approximation)"""
        return int(len(text.split()) * 1.3)
    
    def _analyze_thinking_block(self, block: Any, step_index: int) -> ThinkingBlock:
        """
        Analyze a thinking block to extract reasoning information.
        
        Args:
            block: Raw thinking block from API response
            step_index: Index of this thinking step
            
        Returns:
            ThinkingBlock with analyzed data
        """
        content = block.thinking if hasattr(block, 'thinking') else str(block)
        signature = getattr(block, 'signature', None)
        
        # Estimate reasoning step type based on content
        content_lower = content.lower()
        if any(word in content_lower for word in ['analyze', 'examine', 'consider']):
            step_type = ReasoningStep.ANALYSIS
        elif any(word in content_lower for word in ['hypothesis', 'assume', 'suppose']):
            step_type = ReasoningStep.HYPOTHESIS
        elif any(word in content_lower for word in ['verify', 'check', 'validate']):
            step_type = ReasoningStep.VERIFICATION
        elif any(word in content_lower for word in ['therefore', 'conclude', 'final']):
            step_type = ReasoningStep.CONCLUSION
        elif any(word in content_lower for word in ['correct', 'revise', 'actually']):
            step_type = ReasoningStep.SELF_CORRECTION
        else:
            step_type = ReasoningStep.ANALYSIS
        
        # Estimate confidence based on language certainty
        confidence_indicators = {
            'certain': 0.9, 'definitely': 0.9, 'clearly': 0.8,
            'likely': 0.7, 'probably': 0.7, 'seems': 0.6,
            'might': 0.5, 'possibly': 0.4, 'uncertain': 0.3
        }
        
        confidence = 0.6  # Default
        for indicator, score in confidence_indicators.items():
            if indicator in content_lower:
                confidence = max(confidence, score)
                break
        
        return ThinkingBlock(
            content=content,
            signature=signature,
            tokens_estimated=self._estimate_tokens(content),
            step_type=step_type,
            confidence=confidence
        )
    
    def _verify_reasoning(self, thinking_blocks: List[ThinkingBlock], final_answer: str) -> Tuple[bool, float]:
        """
        Verify the reasoning process for consistency and correctness.
        
        Args:
            thinking_blocks: List of thinking blocks to verify
            final_answer: Final answer to check against reasoning
            
        Returns:
            Tuple of (verification_passed, confidence_score)
        """
        if not self.enable_verification:
            return True, 1.0
        
        # Check for logical consistency
        has_analysis = any(block.step_type == ReasoningStep.ANALYSIS for block in thinking_blocks)
        has_conclusion = any(block.step_type == ReasoningStep.CONCLUSION for block in thinking_blocks)
        
        # Calculate average confidence
        avg_confidence = sum(block.confidence for block in thinking_blocks) / len(thinking_blocks) if thinking_blocks else 0.0
        
        # Basic verification checks
        verification_passed = (
            has_analysis and  # Must have analysis
            has_conclusion and  # Must have conclusion
            len(final_answer.strip()) > 10 and  # Answer must be substantial
            avg_confidence > 0.3  # Minimum confidence threshold
        )
        
        return verification_passed, avg_confidence
    
    def think_and_respond(
        self,
        prompt: str,
        context: Optional[List[Dict[str, str]]] = None,
        custom_instructions: Optional[str] = None
    ) -> ReasoningResult:
        """
        Generate a response with extended thinking and comprehensive analysis.
        
        Args:
            prompt: The input prompt to reason about
            context: Optional conversation context
            custom_instructions: Optional custom reasoning instructions
            
        Returns:
            ReasoningResult with complete analysis
            
        Raises:
            ValueError: If prompt is empty or invalid
            anthropic.APIError: If API request fails
        """
        if not prompt.strip():
            raise ValueError("Prompt cannot be empty")
        
        start_time = time.time()
        
        # Build messages
        messages = []
        if context:
            messages.extend(context)
        
        # Add custom instructions if provided
        if custom_instructions:
            enhanced_prompt = f"{custom_instructions}\n\nTask: {prompt}"
        else:
            enhanced_prompt = prompt
        
        messages.append({"role": "user", "content": enhanced_prompt})
        
        try:
            # Make API request with extended thinking
            response = self.client.messages.create(
                model=self.model,
                max_tokens=self.max_tokens,
                thinking={
                    "type": "enabled",
                    "budget_tokens": self.thinking_budget
                },
                messages=messages
            )
            
            # Process response
            thinking_blocks = []
            final_answer = ""
            reasoning_steps = []
            
            for i, block in enumerate(response.content):
                if block.type == "thinking":
                    thinking_block = self._analyze_thinking_block(block, i)
                    thinking_blocks.append(thinking_block)
                    
                    reasoning_steps.append({
                        'step': i + 1,
                        'type': thinking_block.step_type.value,
                        'summary': thinking_block.content[:100] + "..." if len(thinking_block.content) > 100 else thinking_block.content,
                        'confidence': thinking_block.confidence
                    })
                    
                elif block.type == "text":
                    final_answer = block.text
                elif block.type == "redacted_thinking":
                    # Handle redacted blocks
                    reasoning_steps.append({
                        'step': i + 1,
                        'type': 'redacted',
                        'summary': '[Redacted thinking block]',
                        'confidence': 0.5
                    })
            
            # Calculate metrics
            total_thinking_tokens = sum(block.tokens_estimated for block in thinking_blocks)
            verification_passed, confidence_score = self._verify_reasoning(thinking_blocks, final_answer)
            processing_time = time.time() - start_time
            
            return ReasoningResult(
                final_answer=final_answer,
                thinking_blocks=thinking_blocks,
                total_thinking_tokens=total_thinking_tokens,
                reasoning_steps=reasoning_steps,
                confidence_score=confidence_score,
                verification_passed=verification_passed,
                processing_time=processing_time
            )
            
        except anthropic.APIError as e:
            raise anthropic.APIError(f"Extended thinking request failed: {e}")
    
    def stream_reasoning(
        self,
        prompt: str,
        context: Optional[List[Dict[str, str]]] = None,
        on_thinking_chunk: Optional[callable] = None,
        on_final_chunk: Optional[callable] = None
    ) -> ReasoningResult:
        """
        Stream the reasoning process with real-time thinking updates.
        
        Args:
            prompt: The input prompt to reason about
            context: Optional conversation context
            on_thinking_chunk: Callback for thinking chunk updates
            on_final_chunk: Callback for final answer chunks
            
        Returns:
            ReasoningResult with complete analysis
        """
        if not prompt.strip():
            raise ValueError("Prompt cannot be empty")
        
        start_time = time.time()
        
        # Build messages
        messages = []
        if context:
            messages.extend(context)
        messages.append({"role": "user", "content": prompt})
        
        # Track streaming state
        current_block_type = None
        current_content = ""
        thinking_blocks = []
        final_answer = ""
        reasoning_steps = []
        
        try:
            with self.client.messages.stream(
                model=self.model,
                max_tokens=self.max_tokens,
                thinking={
                    "type": "enabled",
                    "budget_tokens": self.thinking_budget
                },
                messages=messages
            ) as stream:
                
                for event in stream:
                    if event.type == "content_block_start":
                        current_block_type = event.content_block.type
                        current_content = ""
                        
                    elif event.type == "content_block_delta":
                        if event.delta.type == "thinking_delta":
                            chunk = event.delta.thinking
                            current_content += chunk
                            if on_thinking_chunk:
                                on_thinking_chunk(chunk, current_block_type)
                                
                        elif event.delta.type == "text_delta":
                            chunk = event.delta.text
                            current_content += chunk
                            if on_final_chunk:
                                on_final_chunk(chunk, current_block_type)
                                
                    elif event.type == "content_block_stop":
                        if current_block_type == "thinking":
                            # Analyze completed thinking block
                            mock_block = type('MockBlock', (), {'thinking': current_content})()
                            thinking_block = self._analyze_thinking_block(mock_block, len(thinking_blocks))
                            thinking_blocks.append(thinking_block)
                            
                            reasoning_steps.append({
                                'step': len(reasoning_steps) + 1,
                                'type': thinking_block.step_type.value,
                                'summary': thinking_block.content[:100] + "..." if len(thinking_block.content) > 100 else thinking_block.content,
                                'confidence': thinking_block.confidence
                            })
                            
                        elif current_block_type == "text":
                            final_answer = current_content
                        
                        current_block_type = None
                        current_content = ""
            
            # Calculate final metrics
            total_thinking_tokens = sum(block.tokens_estimated for block in thinking_blocks)
            verification_passed, confidence_score = self._verify_reasoning(thinking_blocks, final_answer)
            processing_time = time.time() - start_time
            
            return ReasoningResult(
                final_answer=final_answer,
                thinking_blocks=thinking_blocks,
                total_thinking_tokens=total_thinking_tokens,
                reasoning_steps=reasoning_steps,
                confidence_score=confidence_score,
                verification_passed=verification_passed,
                processing_time=processing_time
            )
            
        except anthropic.APIError as e:
            raise anthropic.APIError(f"Streaming reasoning request failed: {e}")
    
    def validate_configuration(self) -> Dict[str, Any]:
        """
        Validate the current configuration and return status.
        
        Returns:
            Dictionary with validation results
        """
        validation_result = {
            'valid': True,
            'issues': [],
            'recommendations': []
        }
        
        # Check thinking budget
        if self.thinking_budget < 1024:
            validation_result['valid'] = False
            validation_result['issues'].append("Thinking budget below minimum (1024 tokens)")
        elif self.thinking_budget < 2000:
            validation_result['recommendations'].append("Consider increasing thinking budget for complex reasoning")
        
        # Check model compatibility
        if "claude-3-7-sonnet" not in self.model.lower():
            validation_result['valid'] = False
            validation_result['issues'].append(f"Model {self.model} may not support extended thinking")
        
        # Check token limits
        if self.max_tokens + self.thinking_budget > 200000:
            validation_result['issues'].append("Total token usage may exceed context window")
        
        return validation_result


def demonstrate_basic_reasoning():
    """Demonstrate basic extended thinking capabilities"""
    thinking = ExtendedThinking()
    
    # Classic reasoning puzzle
    puzzle = """
    Solve this puzzle: Three people check into a hotel. They pay $30 to the manager. 
    The manager finds out that the room only costs $25 so he gives $5 to the bellboy 
    to return to the three people. The bellboy, however, decides to keep $2 and gives 
    $1 back to each person. Now, each person paid $10 and got back $1, so they paid 
    $9 each, totaling $27. The bellboy kept $2, which makes $29. Where is the missing $1?
    """
    
    result = thinking.think_and_respond(puzzle)
    
    print("=== Extended Thinking Demonstration ===")
    print(f"Problem: {puzzle}")
    print(f"\nReasoning Steps: {len(result.reasoning_steps)}")
    for step in result.reasoning_steps:
        print(f"  Step {step['step']} ({step['type']}): {step['summary']}")
    
    print(f"\nFinal Answer: {result.final_answer}")
    print(f"Confidence Score: {result.confidence_score:.2f}")
    print(f"Verification Passed: {result.verification_passed}")
    print(f"Processing Time: {result.processing_time:.2f}s")
    print(f"Thinking Tokens Used: {result.total_thinking_tokens}")


if __name__ == "__main__":
    demonstrate_basic_reasoning()