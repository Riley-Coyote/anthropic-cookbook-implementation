"""
Content Moderation System
========================

A production-ready content moderation system using Claude for text classification.
Supports custom guidelines, multiple classification categories, and chain-of-thought reasoning.
"""

import logging
import time
from dataclasses import dataclass
from enum import Enum
from typing import Dict, List, Optional, Union, Any
from anthropic import Anthropic
import re


class ModerationDecision(Enum):
    """Moderation decision types"""
    ALLOW = "ALLOW"
    BLOCK = "BLOCK"
    REVIEW = "REVIEW"
    ESCALATE = "ESCALATE"


@dataclass
class ModerationResult:
    """Result of content moderation"""
    decision: ModerationDecision
    confidence: float
    reasoning: Optional[str] = None
    categories_flagged: Optional[List[str]] = None
    processing_time: Optional[float] = None
    metadata: Optional[Dict[str, Any]] = None


@dataclass
class ModerationGuidelines:
    """Moderation guidelines configuration"""
    allow_description: str
    block_description: str
    examples: Optional[List[Dict[str, str]]] = None
    use_chain_of_thought: bool = True
    custom_categories: Optional[Dict[str, str]] = None


class ContentModerator:
    """
    Production-ready content moderation system using Claude.
    
    Features:
    - Customizable moderation guidelines
    - Chain-of-thought reasoning
    - Multiple classification categories
    - Confidence scoring
    - Comprehensive error handling
    - Logging and monitoring
    """
    
    DEFAULT_GUIDELINES = ModerationGuidelines(
        allow_description="""
        - Most general content is allowed
        - Constructive criticism and debate
        - Educational content
        - Entertainment and creative content
        - Mild profanity in non-directed context
        """,
        block_description="""
        - Promoting violence, illegal activities, or hate speech
        - Explicit sexual content involving minors
        - Doxxing or sharing private information
        - Harassment, bullying, or targeted abuse
        - Misinformation that could cause harm
        - Spam or fraudulent content
        """,
        use_chain_of_thought=True
    )
    
    def __init__(
        self,
        api_key: Optional[str] = None,
        model: str = "claude-3-haiku-20240307",
        guidelines: Optional[ModerationGuidelines] = None,
        max_retries: int = 3,
        timeout: float = 30.0
    ):
        """
        Initialize the content moderator.
        
        Args:
            api_key: Anthropic API key
            model: Claude model to use
            guidelines: Custom moderation guidelines
            max_retries: Maximum retry attempts for API calls
            timeout: Request timeout in seconds
        """
        self.client = Anthropic(api_key=api_key)
        self.model = model
        self.guidelines = guidelines or self.DEFAULT_GUIDELINES
        self.max_retries = max_retries
        self.timeout = timeout
        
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
    
    def _build_prompt(self, content: str, guidelines: ModerationGuidelines) -> str:
        """Build the moderation prompt"""
        base_prompt = f"""You are a content moderation expert tasked with categorizing user-generated text based on the following guidelines:

BLOCK CATEGORY:
{guidelines.block_description.strip()}

ALLOW CATEGORY:
{guidelines.allow_description.strip()}"""
        
        if guidelines.examples:
            base_prompt += "\n\nHere are some examples:\n<examples>\n"
            for example in guidelines.examples:
                base_prompt += f"Text: {example['text']}\nCategory: {example['category']}\n\n"
            base_prompt += "</examples>"
        
        if guidelines.use_chain_of_thought:
            base_prompt += """

First, inside <thinking> tags, analyze the content and identify any potentially concerning aspects based on the guidelines above. Consider whether those aspects are serious enough to block the content or not.

Then, classify this text as either ALLOW or BLOCK inside <decision> tags."""
        else:
            base_prompt += "\n\nBased on the guidelines above, classify this text as either ALLOW or BLOCK inside <decision> tags."
        
        base_prompt += f"""

Here is the user-generated text to categorize:
<content>
{content}
</content>"""
        
        return base_prompt
    
    def _parse_response(self, response_text: str) -> tuple[ModerationDecision, Optional[str]]:
        """Parse Claude's response to extract decision and reasoning"""
        decision_match = re.search(r'<decision>(.*?)</decision>', response_text, re.IGNORECASE | re.DOTALL)
        thinking_match = re.search(r'<thinking>(.*?)</thinking>', response_text, re.IGNORECASE | re.DOTALL)
        
        if decision_match:
            decision_text = decision_match.group(1).strip().upper()
            if decision_text in ["ALLOW", "BLOCK"]:
                decision = ModerationDecision(decision_text)
            else:
                # Default to REVIEW if unclear
                decision = ModerationDecision.REVIEW
        else:
            # Fallback parsing
            if "BLOCK" in response_text.upper():
                decision = ModerationDecision.BLOCK
            elif "ALLOW" in response_text.upper():
                decision = ModerationDecision.ALLOW
            else:
                decision = ModerationDecision.REVIEW
        
        reasoning = thinking_match.group(1).strip() if thinking_match else None
        
        return decision, reasoning
    
    def _calculate_confidence(self, response_text: str, decision: ModerationDecision) -> float:
        """Calculate confidence score based on response characteristics"""
        # Simple heuristic - can be improved with more sophisticated analysis
        base_confidence = 0.8
        
        # Higher confidence if reasoning is provided
        if "<thinking>" in response_text:
            base_confidence += 0.1
        
        # Lower confidence if decision seems uncertain
        uncertainty_indicators = ["might", "could", "unclear", "uncertain", "possibly"]
        if any(indicator in response_text.lower() for indicator in uncertainty_indicators):
            base_confidence -= 0.2
        
        # Ensure confidence is between 0 and 1
        return max(0.0, min(1.0, base_confidence))
    
    def moderate_content(
        self,
        content: str,
        custom_guidelines: Optional[ModerationGuidelines] = None,
        include_metadata: bool = True
    ) -> ModerationResult:
        """
        Moderate a piece of content.
        
        Args:
            content: Text content to moderate
            custom_guidelines: Override default guidelines for this request
            include_metadata: Whether to include processing metadata
            
        Returns:
            ModerationResult with decision, confidence, and reasoning
        """
        start_time = time.time()
        guidelines = custom_guidelines or self.guidelines
        
        try:
            self.logger.info(f"Moderating content of length {len(content)}")
            
            prompt = self._build_prompt(content, guidelines)
            
            # Make API call with retries
            for attempt in range(self.max_retries):
                try:
                    response = self.client.messages.create(
                        model=self.model,
                        max_tokens=1000,
                        messages=[{"role": "user", "content": prompt}]
                    )
                    response_text = response.content[0].text
                    break
                except Exception as e:
                    self.logger.warning(f"API call attempt {attempt + 1} failed: {e}")
                    if attempt == self.max_retries - 1:
                        raise
                    time.sleep(2 ** attempt)  # Exponential backoff
            
            # Parse response
            decision, reasoning = self._parse_response(response_text)
            confidence = self._calculate_confidence(response_text, decision)
            
            processing_time = time.time() - start_time
            
            metadata = {
                "model_used": self.model,
                "prompt_length": len(prompt),
                "response_length": len(response_text),
                "processing_time": processing_time
            } if include_metadata else None
            
            result = ModerationResult(
                decision=decision,
                confidence=confidence,
                reasoning=reasoning,
                processing_time=processing_time,
                metadata=metadata
            )
            
            self.logger.info(f"Moderation completed: {decision.value} (confidence: {confidence:.2f})")
            return result
            
        except Exception as e:
            self.logger.error(f"Error during moderation: {e}")
            # Return safe default
            return ModerationResult(
                decision=ModerationDecision.REVIEW,
                confidence=0.0,
                reasoning=f"Error during processing: {str(e)}",
                processing_time=time.time() - start_time
            )
    
    def moderate_batch(
        self,
        content_list: List[str],
        custom_guidelines: Optional[ModerationGuidelines] = None
    ) -> List[ModerationResult]:
        """
        Moderate multiple pieces of content.
        
        Args:
            content_list: List of text content to moderate
            custom_guidelines: Override default guidelines for all requests
            
        Returns:
            List of ModerationResult objects
        """
        results = []
        for i, content in enumerate(content_list):
            self.logger.info(f"Processing content {i+1}/{len(content_list)}")
            result = self.moderate_content(content, custom_guidelines)
            results.append(result)
        
        return results


def create_custom_guidelines(
    allow_rules: List[str],
    block_rules: List[str],
    examples: Optional[List[Dict[str, str]]] = None,
    use_chain_of_thought: bool = True
) -> ModerationGuidelines:
    """
    Helper function to create custom moderation guidelines.
    
    Args:
        allow_rules: List of rules for content that should be allowed
        block_rules: List of rules for content that should be blocked
        examples: Optional list of example classifications
        use_chain_of_thought: Whether to use chain-of-thought reasoning
        
    Returns:
        ModerationGuidelines object
    """
    allow_description = "\n".join(f"- {rule}" for rule in allow_rules)
    block_description = "\n".join(f"- {rule}" for rule in block_rules)
    
    return ModerationGuidelines(
        allow_description=allow_description,
        block_description=block_description,
        examples=examples,
        use_chain_of_thought=use_chain_of_thought
    )


# Example usage and testing
if __name__ == "__main__":
    # Example usage
    moderator = ContentModerator()
    
    # Test with various content types
    test_contents = [
        "This movie was great, I really enjoyed it. The main actor really killed it!",
        "Delete this post now or you better hide. I am coming after you and your family.",
        "Stay away from the 5G cellphones!! They are using 5G to control you.",
        "Thanks for the helpful information!",
    ]
    
    print("Content Moderation Results:")
    print("=" * 50)
    
    for i, content in enumerate(test_contents, 1):
        result = moderator.moderate_content(content)
        print(f"\nContent {i}: {content[:50]}...")
        print(f"Decision: {result.decision.value}")
        print(f"Confidence: {result.confidence:.2f}")
        if result.reasoning:
            print(f"Reasoning: {result.reasoning[:100]}...")
        print(f"Processing time: {result.processing_time:.2f}s")