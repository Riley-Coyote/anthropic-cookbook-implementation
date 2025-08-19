"""
Summarization module for legal document summarization.

This module provides production-ready implementations of document summarization
using Claude with various techniques including basic, guided, and meta-summarization.
"""

from .summarizer import (
    BasicSummarizer,
    GuidedSummarizer,
    DomainSpecificSummarizer,
    MetaSummarizer,
    DocumentProcessor
)
from .rag_summarizer import SummaryIndexedDocuments
from .evaluator import SummarizationEvaluator

__all__ = [
    "BasicSummarizer",
    "GuidedSummarizer", 
    "DomainSpecificSummarizer",
    "MetaSummarizer",
    "DocumentProcessor",
    "SummaryIndexedDocuments",
    "SummarizationEvaluator"
]