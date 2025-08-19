"""Utility functions and classes for agent patterns."""

import os
import re
import logging
from typing import Optional, Dict, Any
from anthropic import Anthropic


class LLMClient:
    """A client for making LLM calls with error handling and retry logic."""
    
    def __init__(self, api_key: Optional[str] = None, model: str = "claude-3-5-sonnet-20241022"):
        """Initialize the LLM client.
        
        Args:
            api_key: Anthropic API key. If None, reads from ANTHROPIC_API_KEY env var.
            model: Model to use for completions.
        """
        self.api_key = api_key or os.getenv("ANTHROPIC_API_KEY")
        if not self.api_key:
            raise ValueError("ANTHROPIC_API_KEY environment variable must be set")
        
        self.client = Anthropic(api_key=self.api_key)
        self.model = model
        self.logger = logging.getLogger(__name__)
    
    def call(
        self,
        prompt: str,
        system_prompt: str = "",
        max_tokens: int = 4096,
        temperature: float = 0.1,
        **kwargs
    ) -> str:
        """Make an LLM call with error handling.
        
        Args:
            prompt: The user prompt.
            system_prompt: Optional system prompt.
            max_tokens: Maximum tokens to generate.
            temperature: Sampling temperature.
            **kwargs: Additional parameters for the API call.
            
        Returns:
            The response text from the model.
            
        Raises:
            Exception: If the API call fails after retries.
        """
        try:
            messages = [{"role": "user", "content": prompt}]
            
            response = self.client.messages.create(
                model=self.model,
                max_tokens=max_tokens,
                system=system_prompt if system_prompt else None,
                messages=messages,
                temperature=temperature,
                **kwargs
            )
            
            return response.content[0].text
            
        except Exception as e:
            self.logger.error(f"LLM call failed: {str(e)}")
            raise
    
    def call_with_retries(
        self,
        prompt: str,
        system_prompt: str = "",
        max_retries: int = 3,
        **kwargs
    ) -> str:
        """Make an LLM call with retry logic.
        
        Args:
            prompt: The user prompt.
            system_prompt: Optional system prompt.
            max_retries: Maximum number of retries.
            **kwargs: Additional parameters for the API call.
            
        Returns:
            The response text from the model.
            
        Raises:
            Exception: If all retries fail.
        """
        last_exception = None
        
        for attempt in range(max_retries + 1):
            try:
                return self.call(prompt, system_prompt, **kwargs)
            except Exception as e:
                last_exception = e
                if attempt < max_retries:
                    self.logger.warning(f"Attempt {attempt + 1} failed, retrying: {str(e)}")
                else:
                    self.logger.error(f"All {max_retries + 1} attempts failed")
        
        raise last_exception


def extract_xml(text: str, tag: str) -> str:
    """Extract content from XML tags in text.
    
    Args:
        text: The text containing XML tags.
        tag: The XML tag name to extract.
        
    Returns:
        The content between the XML tags, or empty string if not found.
    """
    pattern = f'<{tag}>(.*?)</{tag}>'
    match = re.search(pattern, text, re.DOTALL)
    return match.group(1).strip() if match else ""


def setup_logging(level: str = "INFO") -> None:
    """Set up logging configuration.
    
    Args:
        level: Logging level (DEBUG, INFO, WARNING, ERROR).
    """
    logging.basicConfig(
        level=getattr(logging, level.upper()),
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        handlers=[
            logging.StreamHandler(),
            logging.FileHandler('agent_patterns.log')
        ]
    )


class WorkflowError(Exception):
    """Custom exception for workflow errors."""
    pass


class ValidationError(Exception):
    """Custom exception for validation errors."""
    pass