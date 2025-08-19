"""
RAG-based summarization using Summary Indexed Documents.

This module implements an advanced RAG approach that operates at the document level,
using document summaries for efficient retrieval and ranking.
"""

import logging
import re
import numpy as np
from typing import List, Dict, Any, Tuple, Optional
import anthropic
import os

logger = logging.getLogger(__name__)


class SummaryIndexedDocuments:
    """
    Advanced RAG approach using document-level summaries for retrieval.
    
    This class implements Summary Indexed Documents, which:
    1. Generates summaries for each document
    2. Uses summaries for relevance ranking
    3. Extracts relevant clauses from top-ranked documents
    """
    
    def __init__(self, api_key: Optional[str] = None, 
                 summary_model: str = "claude-3-5-sonnet-20241022",
                 ranking_model: str = "claude-3-haiku-20240307"):
        """
        Initialize Summary Indexed Documents system.
        
        Args:
            api_key: Anthropic API key. If None, uses ANTHROPIC_API_KEY env var.
            summary_model: Model for generating summaries.
            ranking_model: Model for ranking relevance (cheaper/faster).
        """
        self.api_key = api_key or os.getenv("ANTHROPIC_API_KEY")
        if not self.api_key:
            raise ValueError("Anthropic API key is required")
            
        self.client = anthropic.Anthropic(api_key=self.api_key)
        self.summary_model = summary_model
        self.ranking_model = ranking_model
        
        self.documents: List[Dict[str, str]] = []
        self.summaries: List[str] = []
        self.summary_cache: Dict[str, str] = {}
    
    def add_document(self, doc_id: str, content: str) -> None:
        """
        Add a document to the index.
        
        Args:
            doc_id: Unique identifier for the document.
            content: Full content of the document.
        """
        self.documents.append({"id": doc_id, "content": content})
        logger.info(f"Added document {doc_id} ({len(content)} characters)")
    
    def add_documents(self, documents: List[Dict[str, str]]) -> None:
        """
        Add multiple documents to the index.
        
        Args:
            documents: List of dictionaries with 'id' and 'content' keys.
        """
        for doc in documents:
            self.add_document(doc["id"], doc["content"])
    
    def generate_summaries(self, max_summary_tokens: int = 500, 
                          document_type: str = "legal") -> None:
        """
        Generate summaries for all documents in the index.
        
        Args:
            max_summary_tokens: Maximum tokens for each summary.
            document_type: Type of documents for tailored summarization.
        """
        logger.info(f"Generating summaries for {len(self.documents)} documents")
        
        for doc in self.documents:
            if doc["id"] in self.summary_cache:
                summary = self.summary_cache[doc["id"]]
            else:
                summary = self._generate_document_summary(
                    doc["content"], 
                    max_summary_tokens, 
                    document_type
                )
                self.summary_cache[doc["id"]] = summary
            
            self.summaries.append(summary)
            logger.debug(f"Generated summary for document {doc['id']}")
        
        logger.info("Summary generation complete")
    
    def _generate_document_summary(self, content: str, max_tokens: int, 
                                 document_type: str) -> str:
        """
        Generate a summary for a single document.
        
        Args:
            content: Document content.
            max_tokens: Maximum tokens for the summary.
            document_type: Type of document.
            
        Returns:
            Generated summary.
        """
        # Truncate content for summary generation (we don't need full document)
        truncated_content = content[:8000]  # Roughly 2000 tokens
        
        if document_type.lower() in ["legal", "sublease", "contract"]:
            prompt = f"""
            Summarize the following {document_type} document. Focus on these key aspects:

            1. Parties involved (sublessor, sublessee, original lessor)
            2. Property details (address, description, permitted use)
            3. Term and rent (start date, end date, monthly rent, security deposit)
            4. Responsibilities (utilities, maintenance, repairs)
            5. Consent and notices (landlord's consent, notice requirements)
            6. Special provisions (furniture, parking, subletting restrictions)

            Provide the summary in bullet points nested within the XML header for each section.
            
            If any information is not explicitly stated in the document, note it as "Not specified".

            Document text:
            {truncated_content}...

            Summary:
            """
        else:
            prompt = f"""
            Summarize the following document in bullet points. Focus on:
            1. Main subject matter
            2. Key parties or entities
            3. Important terms and conditions
            4. Critical dates or deadlines
            5. Notable provisions or clauses

            Document text:
            {truncated_content}...

            Summary:
            """
        
        try:
            response = self.client.messages.create(
                model=self.summary_model,
                max_tokens=max_tokens,
                temperature=0.2,
                messages=[
                    {"role": "user", "content": prompt},
                    {"role": "assistant", "content": "Here is the summary of the document: <summary>"}
                ],
                stop_sequences=["</summary>"]
            )
            
            return response.content[0].text.strip()
            
        except Exception as e:
            logger.error(f"Error generating summary: {e}")
            return f"Error generating summary: {str(e)}"
    
    def rank_documents(self, query: str, top_k: int = 3) -> List[Tuple[str, float]]:
        """
        Rank documents based on their relevance to the given query.
        
        Args:
            query: Query to rank documents against.
            top_k: Number of top documents to return.
            
        Returns:
            List of tuples (doc_id, relevance_score).
        """
        if not self.summaries:
            raise ValueError("No summaries available. Call generate_summaries() first.")
        
        ranked_scores = []
        
        for i, summary in enumerate(self.summaries):
            score = self._rank_single_document(summary, query)
            ranked_scores.append(score)
            logger.debug(f"Document {self.documents[i]['id']}: score {score}")
        
        # Get top K results
        ranked_indices = np.argsort(ranked_scores)[::-1][:top_k]
        results = [(self.documents[i]["id"], ranked_scores[i]) for i in ranked_indices]
        
        logger.info(f"Ranked documents: {[(doc_id, f'{score:.2f}') for doc_id, score in results]}")
        return results
    
    def _rank_single_document(self, summary: str, query: str) -> float:
        """
        Rank a single document summary against a query.
        
        Args:
            summary: Document summary.
            query: Query to rank against.
            
        Returns:
            Relevance score (0-10).
        """
        prompt = f"""Document summary: {summary}

Query: {query}

Rate the relevance of this document to the query on a scale of 0 to 10. 
Consider how well the document content matches the query intent.
Only output the numeric value:"""
        
        try:
            response = self.client.messages.create(
                model=self.ranking_model,
                max_tokens=3,
                temperature=0,
                messages=[
                    {"role": "user", "content": prompt}
                ]
            )
            
            # Extract numeric score
            score_text = response.content[0].text.strip()
            # Handle potential decimal scores
            score = float(re.findall(r'\d+\.?\d*', score_text)[0])
            return min(max(score, 0), 10)  # Clamp to 0-10 range
            
        except Exception as e:
            logger.error(f"Error ranking document: {e}")
            return 0.0
    
    def extract_relevant_clauses(self, doc_id: str, query: str, 
                               max_tokens: int = 1000) -> List[str]:
        """
        Extract relevant clauses from a document based on a query.
        
        Args:
            doc_id: Document ID to extract from.
            query: Query to find relevant clauses for.
            max_tokens: Maximum tokens for extraction.
            
        Returns:
            List of relevant clauses or sections.
        """
        # Find the document
        doc_content = None
        for doc in self.documents:
            if doc["id"] == doc_id:
                doc_content = doc["content"]
                break
        
        if doc_content is None:
            raise ValueError(f"Document {doc_id} not found")
        
        prompt = f"""
        Given the following query and document content, extract the most relevant clauses or sections 
        and provide an answer to the query. 
        
        Provide each relevant clause or section separately, preserving the original language.
        If the document doesn't contain information to answer the query, state that clearly.

        Query: {query}

        Document content: {doc_content}

        Relevant clauses or sections (separated by '---'):"""
        
        try:
            response = self.client.messages.create(
                model=self.summary_model,
                max_tokens=max_tokens,
                temperature=0,
                messages=[
                    {"role": "user", "content": prompt}
                ]
            )
            
            content = response.content[0].text.strip()
            
            # Split by separator and clean
            clauses = re.split(r'\n\s*---\s*\n', content)
            cleaned_clauses = [clause.strip() for clause in clauses if clause.strip()]
            
            logger.info(f"Extracted {len(cleaned_clauses)} relevant clauses")
            return cleaned_clauses
            
        except Exception as e:
            logger.error(f"Error extracting clauses: {e}")
            return [f"Error extracting clauses: {str(e)}"]
    
    def query(self, query: str, top_k: int = 3, 
             extract_clauses: bool = True) -> Dict[str, Any]:
        """
        Complete query pipeline: rank documents and optionally extract clauses.
        
        Args:
            query: Query to search for.
            top_k: Number of top documents to consider.
            extract_clauses: Whether to extract relevant clauses from top document.
            
        Returns:
            Dictionary with ranking results and extracted clauses.
        """
        # Rank documents
        ranked_results = self.rank_documents(query, top_k)
        
        result = {
            "query": query,
            "ranked_documents": ranked_results,
            "clauses": []
        }
        
        # Extract clauses from top document if requested
        if extract_clauses and ranked_results:
            top_doc_id = ranked_results[0][0]
            try:
                clauses = self.extract_relevant_clauses(top_doc_id, query)
                result["clauses"] = clauses
            except Exception as e:
                logger.error(f"Error extracting clauses: {e}")
                result["clauses"] = [f"Error extracting clauses: {str(e)}"]
        
        return result
    
    def get_document_summary(self, doc_id: str) -> Optional[str]:
        """
        Get the summary for a specific document.
        
        Args:
            doc_id: Document ID.
            
        Returns:
            Document summary if found, None otherwise.
        """
        for i, doc in enumerate(self.documents):
            if doc["id"] == doc_id:
                if i < len(self.summaries):
                    return self.summaries[i]
                break
        return None
    
    def clear(self) -> None:
        """Clear all documents and summaries."""
        self.documents.clear()
        self.summaries.clear()
        self.summary_cache.clear()
        logger.info("Cleared all documents and summaries")