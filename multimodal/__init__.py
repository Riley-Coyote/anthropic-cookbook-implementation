"""
Multimodal Claude Implementation Package

This package provides production-ready implementations for working with images 
and documents using Claude's vision capabilities. Based on the Anthropic Cookbook
multimodal examples.

Modules:
- basic_vision: Core image processing capabilities
- best_practices: Optimized techniques for vision tasks  
- text_transcription: Extract text from images and documents
- chart_reading: Analyze charts, graphs, and presentations
- sub_agents: Multi-agent coordination with vision
- utils: Common utilities and helpers
"""

from .basic_vision import VisionClient, ImageProcessor
from .best_practices import EnhancedVisionClient
from .text_transcription import TextTranscriber
from .chart_reading import ChartAnalyzer
from .sub_agents import SubAgentCoordinator
from .utils import ImageUtils, EncodingUtils

__all__ = [
    'VisionClient',
    'ImageProcessor', 
    'EnhancedVisionClient',
    'TextTranscriber',
    'ChartAnalyzer',
    'SubAgentCoordinator',
    'ImageUtils',
    'EncodingUtils'
]

__version__ = "1.0.0"