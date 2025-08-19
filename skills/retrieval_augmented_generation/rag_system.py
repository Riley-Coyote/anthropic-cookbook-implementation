"""
RAG system implementations with different levels of sophistication.

This module provides three levels of RAG systems:
1. BasicRAGSystem - Simple vector similarity search
2. SummaryIndexedRAGSystem - Enhanced with document summaries
3. AdvancedRAGSystem - Includes re-ranking with Claude
"""

import logging
from typing import List, Dict, Any, Tuple, Optional
import anthropic
import os

from .vector_db import VectorDB, SummaryIndexedVectorDB

logger = logging.getLogger(__name__)


class BaseRAGSystem:
    """Base class for RAG systems."""
    
    def __init__(self, api_key: Optional[str] = None, model: str = "claude-3-haiku-20240307"):
        """
        Initialize RAG system.
        
        Args:
            api_key: Anthropic API key. If None, uses ANTHROPIC_API_KEY env var.
            model: Claude model to use for answer generation.
        """
        self.api_key = api_key or os.getenv("ANTHROPIC_API_KEY")
        if not self.api_key:
            raise ValueError("Anthropic API key is required")
            
        self.client = anthropic.Anthropic(api_key=self.api_key)
        self.model = model
    
    def retrieve(self, query: str, k: int = 3) -> Tuple[List[Dict[str, Any]], str]:
        """
        Retrieve relevant documents and format context.
        
        Args:
            query: Query to search for.
            k: Number of documents to retrieve.
            
        Returns:
            Tuple of (retrieved_documents, formatted_context).
        """
        raise NotImplementedError
    
    def answer_query(self, query: str, k: int = 3) -> str:
        """
        Answer a query using retrieved documents.
        
        Args:
            query: Question to answer.
            k: Number of documents to retrieve.
            
        Returns:
            Generated answer.
        """
        documents, context = self.retrieve(query, k)
        
        prompt = f"""
        You have been tasked with helping us to answer the following query: 
        <query>
        {query}
        </query>
        
        You have access to the following documents which are meant to provide context as you answer the query:
        <documents>
        {context}
        </documents>
        
        Please remain faithful to the underlying context, and only deviate from it if you are 100% sure that you know the answer already. 
        Answer the question now, and avoid providing preamble such as 'Here is the answer', etc.
        """
        
        try:
            response = self.client.messages.create(
                model=self.model,
                max_tokens=2500,
                messages=[{"role": "user", "content": prompt}],
                temperature=0
            )
            
            return response.content[0].text.strip()
            
        except Exception as e:
            logger.error(f"Error generating answer: {e}")
            raise


class BasicRAGSystem(BaseRAGSystem):
    """
    Basic RAG system using simple vector similarity search.
    
    This implements the "Level 1" approach from the cookbook.
    """
    
    def __init__(self, api_key: Optional[str] = None, model: str = "claude-3-haiku-20240307",
                 db_name: str = "basic_rag"):
        """
        Initialize basic RAG system.
        
        Args:
            api_key: Anthropic API key.
            model: Claude model to use.
            db_name: Name for the vector database.
        """
        super().__init__(api_key, model)
        self.db = VectorDB(db_name)
    
    def load_documents(self, documents: List[Dict[str, Any]]) -> None:
        """
        Load documents into the vector database.
        
        Args:
            documents: List of documents with text and metadata.
        """
        self.db.load_data(documents)
        logger.info(f"Loaded {len(documents)} documents into basic RAG system")
    
    def retrieve(self, query: str, k: int = 3) -> Tuple[List[Dict[str, Any]], str]:
        """
        Retrieve documents using basic vector similarity.
        
        Args:
            query: Query to search for.
            k: Number of documents to retrieve.
            
        Returns:
            Tuple of (retrieved_documents, formatted_context).
        """
        results = self.db.search(query, k=k)
        
        # Format context
        context = ""
        for result in results:
            chunk = result['metadata']
            context += f"\n{chunk.get('text', chunk.get('content', ''))}\n"
        
        return results, context


class SummaryIndexedRAGSystem(BaseRAGSystem):
    """
    Summary-indexed RAG system that embeds documents with summaries.
    
    This implements the "Level 2" approach from the cookbook.
    """
    
    def __init__(self, api_key: Optional[str] = None, model: str = "claude-3-haiku-20240307",
                 db_name: str = "summary_indexed_rag"):
        """
        Initialize summary-indexed RAG system.
        
        Args:
            api_key: Anthropic API key.
            model: Claude model to use.
            db_name: Name for the vector database.
        """
        super().__init__(api_key, model)
        self.db = SummaryIndexedVectorDB(db_name)
    
    def load_documents(self, documents: List[Dict[str, Any]], 
                      generate_summaries: bool = True,
                      knowledge_base_context: str = "") -> None:
        """
        Load documents and optionally generate summaries.
        
        Args:
            documents: List of documents with text and metadata.
            generate_summaries: Whether to generate summaries for documents.
            knowledge_base_context: Context about the knowledge base for summary generation.
        """
        self.db.load_data(documents)
        
        if generate_summaries:
            self.db.generate_summaries(self.client, knowledge_base_context)
        
        logger.info(f"Loaded {len(documents)} documents into summary-indexed RAG system")
    
    def load_documents_from_file(self, data_file: str) -> None:
        """
        Load documents from a JSON file that already contains summaries.
        
        Args:
            data_file: Path to JSON file with documents and summaries.
        """
        self.db.load_data_from_file(data_file)
        logger.info(f"Loaded documents from {data_file}")
    
    def retrieve(self, query: str, k: int = 3) -> Tuple[List[Dict[str, Any]], str]:
        """
        Retrieve documents using summary-enhanced embeddings.
        
        Args:
            query: Query to search for.
            k: Number of documents to retrieve.
            
        Returns:
            Tuple of (retrieved_documents, formatted_context).
        """
        results = self.db.search(query, k=k)
        
        # Format context with heading, text, and summary
        context = ""
        for result in results:
            chunk = result['metadata']
            heading = chunk.get('chunk_heading', chunk.get('heading', ''))
            text = chunk.get('text', chunk.get('content', ''))
            summary = chunk.get('summary', '')
            
            context += f"\n<document>\n{heading}\n\nText:\n{text}\n\nSummary:\n{summary}\n</document>\n"
        
        return results, context


class AdvancedRAGSystem(BaseRAGSystem):
    """
    Advanced RAG system with Claude-powered re-ranking.
    
    This implements the "Level 3" approach from the cookbook.
    """
    
    def __init__(self, api_key: Optional[str] = None, 
                 model: str = "claude-3-haiku-20240307",
                 rerank_model: str = "claude-3-haiku-20240307",
                 db_name: str = "advanced_rag"):
        """
        Initialize advanced RAG system.
        
        Args:
            api_key: Anthropic API key.
            model: Claude model to use for answer generation.
            rerank_model: Claude model to use for re-ranking.
            db_name: Name for the vector database.
        """
        super().__init__(api_key, model)
        self.rerank_model = rerank_model
        self.db = SummaryIndexedVectorDB(db_name)
    
    def load_documents(self, documents: List[Dict[str, Any]], 
                      generate_summaries: bool = True,
                      knowledge_base_context: str = "") -> None:
        """
        Load documents and optionally generate summaries.
        
        Args:
            documents: List of documents with text and metadata.
            generate_summaries: Whether to generate summaries for documents.
            knowledge_base_context: Context about the knowledge base for summary generation.
        """
        self.db.load_data(documents)
        
        if generate_summaries:
            self.db.generate_summaries(self.client, knowledge_base_context)
        
        logger.info(f"Loaded {len(documents)} documents into advanced RAG system")
    
    def load_documents_from_file(self, data_file: str) -> None:
        """
        Load documents from a JSON file that already contains summaries.
        
        Args:
            data_file: Path to JSON file with documents and summaries.
        """
        self.db.load_data_from_file(data_file)
        logger.info(f"Loaded documents from {data_file}")
    
    def _rerank_results(self, query: str, results: List[Dict[str, Any]], k: int = 3) -> List[Dict[str, Any]]:
        """
        Re-rank results using Claude.
        
        Args:
            query: Original query.
            results: Initial retrieval results.
            k: Number of results to return after re-ranking.
            
        Returns:
            Re-ranked results.
        """
        if len(results) <= k:
            return results
        
        # Prepare summaries with indices
        summaries = []
        for i, result in enumerate(results):
            summary = result['metadata'].get('summary', '')
            if not summary:
                # Fallback to text snippet if no summary
                text = result['metadata'].get('text', result['metadata'].get('content', ''))
                summary = text[:200] + "..." if len(text) > 200 else text
            summaries.append(f"[{i}] Document Summary: {summary}")
        
        joined_summaries = "\n\n".join(summaries)
        
        prompt = f"""
        Query: {query}
        
        You are about to be given a group of documents, each preceded by its index number in square brackets. Your task is to select the {k} most relevant documents from the list to help us answer the query.
        
        <documents>
        {joined_summaries}
        </documents>

        Output only the indices of the {k} most relevant documents in order of relevance, separated by commas, enclosed in XML tags:
        <relevant_indices>put the numbers of your indices here, separated by commas</relevant_indices>
        """
        
        try:
            response = self.client.messages.create(
                model=self.rerank_model,
                max_tokens=50,
                messages=[
                    {"role": "user", "content": prompt},
                    {"role": "assistant", "content": "<relevant_indices>"}
                ],
                temperature=0,
                stop_sequences=["</relevant_indices>"]
            )
            
            # Extract indices
            response_text = response.content[0].text.strip()
            relevant_indices = []
            
            for idx in response_text.split(','):
                try:
                    relevant_indices.append(int(idx.strip()))
                except ValueError:
                    continue
            
            logger.debug(f"Re-ranking indices: {relevant_indices}")
            
            # Ensure valid indices
            relevant_indices = [idx for idx in relevant_indices if 0 <= idx < len(results)]
            
            # If no valid indices, fall back to top k
            if not relevant_indices:
                relevant_indices = list(range(min(k, len(results))))
            
            # Return re-ranked results
            reranked_results = [results[idx] for idx in relevant_indices[:k]]
            
            # Assign relevance scores
            for i, result in enumerate(reranked_results):
                result['relevance_score'] = 100 - i
            
            return reranked_results
            
        except Exception as e:
            logger.error(f"Error in re-ranking: {e}")
            # Fall back to original order
            return results[:k]
    
    def retrieve(self, query: str, k: int = 3, initial_k: int = 20) -> Tuple[List[Dict[str, Any]], str]:
        """
        Retrieve documents with re-ranking.
        
        Args:
            query: Query to search for.
            k: Number of final documents to return.
            initial_k: Number of documents to retrieve before re-ranking.
            
        Returns:
            Tuple of (retrieved_documents, formatted_context).
        """
        # Step 1: Get initial results (more than needed)
        initial_results = self.db.search(query, k=initial_k)
        
        # Step 2: Re-rank results
        reranked_results = self._rerank_results(query, initial_results, k=k)
        
        # Step 3: Format context
        context = ""
        for result in reranked_results:
            chunk = result['metadata']
            heading = chunk.get('chunk_heading', chunk.get('heading', ''))
            text = chunk.get('text', chunk.get('content', ''))
            
            context += f"\n<document>\n{heading}\n\n{text}\n</document>\n"
        
        return reranked_results, context
    
    def get_retrieval_stats(self) -> Dict[str, Any]:
        """Get statistics about the retrieval system."""
        db_stats = self.db.get_stats()
        return {
            "system_type": "Advanced RAG with Re-ranking",
            "model": self.model,
            "rerank_model": self.rerank_model,
            "database_stats": db_stats
        }