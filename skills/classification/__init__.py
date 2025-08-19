"""
Classification module for insurance support ticket classification.

This module provides production-ready implementations of text classification
using Claude with various enhancement techniques including RAG and Chain of Thought.
"""

from .classifier import (
    InsuranceTicketClassifier,
    SimpleClassifier,
    RAGClassifier,
    RAGChainOfThoughtClassifier
)
from .vector_db import VectorDB
from .evaluator import ClassificationEvaluator

__all__ = [
    "InsuranceTicketClassifier",
    "SimpleClassifier", 
    "RAGClassifier",
    "RAGChainOfThoughtClassifier",
    "VectorDB",
    "ClassificationEvaluator"
]