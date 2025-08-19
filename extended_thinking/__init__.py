"""
Extended Thinking Module - Advanced Reasoning Capabilities for Claude

This module provides production-ready implementations for Claude's extended thinking capabilities,
featuring chain-of-thought reasoning, step-by-step problem solving, and verification mechanisms.

Key Features:
- Advanced reasoning patterns with transparency
- Tool integration with extended thinking
- Step-by-step problem decomposition
- Self-correction and verification mechanisms
- Comprehensive error handling and validation

Classes:
    ExtendedThinking: Core class for advanced reasoning patterns
    ThinkingPatterns: Structured reasoning pattern implementations
    ExtendedThinkingWithTools: Tool integration with reasoning capabilities
    ReasoningUtils: Utilities for problem solving and validation

Author: Claude Code Implementation
Version: 1.0.0
"""

from .core import ExtendedThinking
from .patterns import ThinkingPatterns
from .tool_integration import ExtendedThinkingWithTools
from .utils import ReasoningUtils

__all__ = [
    'ExtendedThinking',
    'ThinkingPatterns', 
    'ExtendedThinkingWithTools',
    'ReasoningUtils'
]

__version__ = "1.0.0"