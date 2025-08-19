"""
Retrieval Augmented Generation (RAG) module.

This module provides production-ready implementations of RAG systems
using vector databases, document summarization, and re-ranking techniques.
"""

from .rag_system import (
    BasicRAGSystem,
    SummaryIndexedRAGSystem,
    AdvancedRAGSystem
)
from .vector_db import VectorDB, SummaryIndexedVectorDB
from .evaluator import RAGEvaluator
from .document_processor import DocumentProcessor

__all__ = [
    "BasicRAGSystem",
    "SummaryIndexedRAGSystem", 
    "AdvancedRAGSystem",
    "VectorDB",
    "SummaryIndexedVectorDB",
    "RAGEvaluator",
    "DocumentProcessor"
]