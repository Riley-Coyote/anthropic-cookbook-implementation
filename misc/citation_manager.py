"""
Citation Management System
=========================

A production-ready citation management system that leverages Claude's citation capabilities
for document analysis with proper source attribution and verification.
"""

import base64
import json
import logging
import time
import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Any, Union
from pathlib import Path
from anthropic import Anthropic
from enum import Enum


class DocumentType(Enum):
    """Supported document types for citation"""
    TEXT = "text"
    PDF = "pdf" 
    CUSTOM_CONTENT = "custom_content"


class CitationType(Enum):
    """Types of citations based on document type"""
    CHAR_LOCATION = "char_location"
    PAGE_LOCATION = "page_location"
    CONTENT_BLOCK_LOCATION = "content_block_location"


@dataclass
class Citation:
    """Individual citation information"""
    type: CitationType
    cited_text: str
    document_title: str
    start_char_index: Optional[int] = None
    end_char_index: Optional[int] = None
    start_page_number: Optional[int] = None
    end_page_number: Optional[int] = None
    start_block_index: Optional[int] = None
    end_block_index: Optional[int] = None
    confidence: Optional[float] = None


@dataclass
class Document:
    """Document configuration for citation system"""
    title: str
    content: Union[str, bytes]
    document_type: DocumentType
    media_type: str = "text/plain"
    context: Optional[str] = None
    metadata: Optional[Dict[str, Any]] = None


@dataclass
class CitedResponse:
    """Response with citations from the citation system"""
    text_response: str
    citations: List[Citation] = field(default_factory=list)
    documents_used: List[str] = field(default_factory=list)
    generation_time: Optional[float] = None
    metadata: Optional[Dict[str, Any]] = None


class CitationManager:
    """
    Production-ready citation management system using Claude's citation capabilities.
    
    Features:
    - Multiple document type support (text, PDF, custom content)
    - Automatic citation extraction and formatting
    - Citation verification and validation
    - Structured citation output
    - Context-aware document handling
    - Comprehensive error handling
    """
    
    def __init__(
        self,
        api_key: Optional[str] = None,
        model: str = "claude-3-5-sonnet-latest",
        max_retries: int = 3
    ):
        """
        Initialize the citation manager.
        
        Args:
            api_key: Anthropic API key
            model: Claude model to use (must support citations)
            max_retries: Maximum retry attempts for API calls
        """
        self.client = Anthropic(api_key=api_key)
        self.model = model
        self.max_retries = max_retries
        
        # Validate model supports citations
        if "claude-3-5" not in model.lower() and "2024" not in model:
            logging.warning(f"Model {model} may not support citations feature")
        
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
    
    def _prepare_text_document(self, document: Document) -> Dict[str, Any]:
        """Prepare text document for citation API"""
        doc_config = {
            "type": "document",
            "source": {
                "type": "text",
                "media_type": document.media_type,
                "data": document.content
            },
            "title": document.title,
            "citations": {"enabled": True}
        }
        
        if document.context:
            doc_config["context"] = document.context
        
        return doc_config
    
    def _prepare_pdf_document(self, document: Document) -> Dict[str, Any]:
        """Prepare PDF document for citation API"""
        if isinstance(document.content, str):
            # Assume it's a file path
            with open(document.content, "rb") as f:
                pdf_data = base64.b64encode(f.read()).decode()
        elif isinstance(document.content, bytes):
            pdf_data = base64.b64encode(document.content).decode()
        else:
            raise ValueError("PDF content must be bytes or file path string")
        
        doc_config = {
            "type": "document",
            "source": {
                "type": "base64",
                "media_type": "application/pdf",
                "data": pdf_data
            },
            "title": document.title,
            "citations": {"enabled": True}
        }
        
        if document.context:
            doc_config["context"] = document.context
        
        return doc_config
    
    def _prepare_custom_content_document(self, document: Document) -> Dict[str, Any]:
        """Prepare custom content document for citation API"""
        if isinstance(document.content, str):
            content_blocks = [{"type": "text", "text": document.content}]
        elif isinstance(document.content, list):
            content_blocks = document.content
        else:
            raise ValueError("Custom content must be string or list of content blocks")
        
        doc_config = {
            "type": "document",
            "source": {
                "type": "content",
                "content": content_blocks
            },
            "title": document.title,
            "citations": {"enabled": True}
        }
        
        if document.context:
            doc_config["context"] = document.context
        
        return doc_config
    
    def _prepare_documents(self, documents: List[Document]) -> List[Dict[str, Any]]:
        """Prepare all documents for the citation API"""
        prepared_docs = []
        
        for doc in documents:
            try:
                if doc.document_type == DocumentType.TEXT:
                    prepared_doc = self._prepare_text_document(doc)
                elif doc.document_type == DocumentType.PDF:
                    prepared_doc = self._prepare_pdf_document(doc)
                elif doc.document_type == DocumentType.CUSTOM_CONTENT:
                    prepared_doc = self._prepare_custom_content_document(doc)
                else:
                    raise ValueError(f"Unsupported document type: {doc.document_type}")
                
                prepared_docs.append(prepared_doc)
                self.logger.info(f"Prepared document: {doc.title} ({doc.document_type.value})")
                
            except Exception as e:
                self.logger.error(f"Error preparing document {doc.title}: {e}")
                raise
        
        return prepared_docs
    
    def _extract_citations(self, response) -> List[Citation]:
        """Extract citations from Claude's response"""
        citations = []
        
        for content_block in response.content:
            if hasattr(content_block, 'citations') and content_block.citations:
                for citation in content_block.citations:
                    # Determine citation type
                    if hasattr(citation, 'start_char_index'):
                        citation_type = CitationType.CHAR_LOCATION
                    elif hasattr(citation, 'start_page_number'):
                        citation_type = CitationType.PAGE_LOCATION
                    elif hasattr(citation, 'start_block_index'):
                        citation_type = CitationType.CONTENT_BLOCK_LOCATION
                    else:
                        citation_type = CitationType.CHAR_LOCATION  # Default
                    
                    # Create Citation object
                    cite = Citation(
                        type=citation_type,
                        cited_text=citation.cited_text,
                        document_title=citation.document_title,
                        start_char_index=getattr(citation, 'start_char_index', None),
                        end_char_index=getattr(citation, 'end_char_index', None),
                        start_page_number=getattr(citation, 'start_page_number', None),
                        end_page_number=getattr(citation, 'end_page_number', None),
                        start_block_index=getattr(citation, 'start_block_index', None),
                        end_block_index=getattr(citation, 'end_block_index', None)
                    )
                    
                    citations.append(cite)
        
        return citations
    
    def query_documents(
        self,
        question: str,
        documents: List[Document],
        system_prompt: Optional[str] = None,
        include_metadata: bool = True
    ) -> CitedResponse:
        """
        Query documents with citation support.
        
        Args:
            question: Question to ask about the documents
            documents: List of Document objects to query
            system_prompt: Optional custom system prompt
            include_metadata: Whether to include generation metadata
            
        Returns:
            CitedResponse with answer and citations
        """
        start_time = time.time()
        
        try:
            self.logger.info(f"Querying {len(documents)} documents with: {question[:100]}...")
            
            # Prepare documents
            prepared_docs = self._prepare_documents(documents)
            
            # Build messages
            messages = [
                {"role": "user", "content": prepared_docs},
                {"role": "user", "content": [{"type": "text", "text": question}]}
            ]
            
            # Set default system prompt if none provided
            if not system_prompt:
                system_prompt = ("You are a helpful research assistant. Answer questions based on the provided documents. "
                               "Use citations to support your answers with specific references to the source material.")
            
            # Make API call with retries
            for attempt in range(self.max_retries):
                try:
                    response = self.client.messages.create(
                        model=self.model,
                        max_tokens=4096,
                        temperature=0.0,
                        system=system_prompt,
                        messages=messages
                    )
                    break
                except Exception as e:
                    self.logger.warning(f"API call attempt {attempt + 1} failed: {e}")
                    if attempt == self.max_retries - 1:
                        raise
                    time.sleep(2 ** attempt)
            
            # Extract text response
            text_response = ""
            for content_block in response.content:
                if content_block.type == "text":
                    text_response += content_block.text
            
            # Extract citations
            citations = self._extract_citations(response)
            
            generation_time = time.time() - start_time
            
            # Prepare metadata
            metadata = {
                "model_used": self.model,
                "num_documents": len(documents),
                "document_titles": [doc.title for doc in documents],
                "num_citations": len(citations),
                "generation_time": generation_time,
                "question_length": len(question)
            } if include_metadata else None
            
            result = CitedResponse(
                text_response=text_response,
                citations=citations,
                documents_used=[doc.title for doc in documents],
                generation_time=generation_time,
                metadata=metadata
            )
            
            self.logger.info(f"Generated response with {len(citations)} citations in {generation_time:.2f}s")
            return result
            
        except Exception as e:
            self.logger.error(f"Error querying documents: {e}")
            return CitedResponse(
                text_response=f"Error processing query: {str(e)}",
                citations=[],
                generation_time=time.time() - start_time
            )
    
    def format_citations_academic(self, response: CitedResponse) -> str:
        """Format citations in academic style with numbered references"""
        if not response.citations:
            return response.text_response
        
        # Create unique citations dictionary
        citations_dict = {}
        citation_counter = 1
        
        # Track citation numbers for each unique citation
        for citation in response.citations:
            citation_key = f"{citation.document_title}:{citation.cited_text}"
            if citation_key not in citations_dict:
                citations_dict[citation_key] = citation_counter
                citation_counter += 1
        
        # Build formatted response
        formatted_text = response.text_response
        
        # Add citation numbers (this is a simplified approach)
        for citation in response.citations:
            citation_key = f"{citation.document_title}:{citation.cited_text}"
            citation_num = citations_dict[citation_key]
            # In a real implementation, you'd need to match text segments to add numbers
            
        # Add reference list
        formatted_text += "\n\nReferences:\n"
        sorted_citations = sorted(citations_dict.items(), key=lambda x: x[1])
        
        for citation_key, num in sorted_citations:
            title, text = citation_key.split(":", 1)
            # Clean up citation text
            clean_text = text.replace('\n', ' ').replace('\r', ' ')
            clean_text = ' '.join(clean_text.split())
            formatted_text += f"[{num}] \"{clean_text}\" from \"{title}\"\n"
        
        return formatted_text
    
    def validate_citations(self, response: CitedResponse) -> Dict[str, Any]:
        """Validate citation quality and accuracy"""
        validation_results = {
            "total_citations": len(response.citations),
            "unique_documents": len(set(c.document_title for c in response.citations)),
            "citation_types": {},
            "average_citation_length": 0,
            "potential_issues": []
        }
        
        if not response.citations:
            validation_results["potential_issues"].append("No citations found")
            return validation_results
        
        # Analyze citation types
        for citation in response.citations:
            citation_type = citation.type.value
            validation_results["citation_types"][citation_type] = validation_results["citation_types"].get(citation_type, 0) + 1
        
        # Calculate average citation length
        citation_lengths = [len(c.cited_text) for c in response.citations]
        validation_results["average_citation_length"] = sum(citation_lengths) / len(citation_lengths)
        
        # Check for potential issues
        if validation_results["average_citation_length"] < 10:
            validation_results["potential_issues"].append("Citations are very short")
        
        if validation_results["average_citation_length"] > 500:
            validation_results["potential_issues"].append("Citations are very long")
        
        # Check for duplicate citations
        citation_texts = [c.cited_text for c in response.citations]
        if len(citation_texts) != len(set(citation_texts)):
            validation_results["potential_issues"].append("Duplicate citations found")
        
        return validation_results
    
    def export_citations(self, response: CitedResponse, format_type: str = "json") -> str:
        """Export citations in various formats"""
        if format_type == "json":
            citations_data = []
            for citation in response.citations:
                citation_dict = {
                    "type": citation.type.value,
                    "cited_text": citation.cited_text,
                    "document_title": citation.document_title
                }
                
                # Add location-specific fields
                if citation.start_char_index is not None:
                    citation_dict["start_char_index"] = citation.start_char_index
                    citation_dict["end_char_index"] = citation.end_char_index
                elif citation.start_page_number is not None:
                    citation_dict["start_page_number"] = citation.start_page_number
                    citation_dict["end_page_number"] = citation.end_page_number
                elif citation.start_block_index is not None:
                    citation_dict["start_block_index"] = citation.start_block_index
                    citation_dict["end_block_index"] = citation.end_block_index
                
                citations_data.append(citation_dict)
            
            return json.dumps({
                "response": response.text_response,
                "citations": citations_data,
                "metadata": response.metadata
            }, indent=2)
        
        elif format_type == "csv":
            import csv
            import io
            
            output = io.StringIO()
            writer = csv.writer(output)
            
            # Header
            writer.writerow(["Type", "Document Title", "Cited Text", "Location"])
            
            # Citations
            for citation in response.citations:
                location = ""
                if citation.start_char_index is not None:
                    location = f"chars {citation.start_char_index}-{citation.end_char_index}"
                elif citation.start_page_number is not None:
                    location = f"pages {citation.start_page_number}-{citation.end_page_number}"
                elif citation.start_block_index is not None:
                    location = f"blocks {citation.start_block_index}-{citation.end_block_index}"
                
                writer.writerow([
                    citation.type.value,
                    citation.document_title,
                    citation.cited_text[:100] + "..." if len(citation.cited_text) > 100 else citation.cited_text,
                    location
                ])
            
            return output.getvalue()
        
        else:
            raise ValueError(f"Unsupported export format: {format_type}")


# Helper functions
def create_text_document(title: str, content: str, context: Optional[str] = None) -> Document:
    """Create a text document for citation"""
    return Document(
        title=title,
        content=content,
        document_type=DocumentType.TEXT,
        media_type="text/plain",
        context=context
    )


def create_pdf_document(title: str, pdf_path: str, context: Optional[str] = None) -> Document:
    """Create a PDF document for citation"""
    return Document(
        title=title,
        content=pdf_path,
        document_type=DocumentType.PDF,
        media_type="application/pdf",
        context=context
    )


def create_custom_content_document(title: str, content_blocks: List[Dict], context: Optional[str] = None) -> Document:
    """Create a custom content document for citation"""
    return Document(
        title=title,
        content=content_blocks,
        document_type=DocumentType.CUSTOM_CONTENT,
        context=context
    )


# Example usage and testing
if __name__ == "__main__":
    # Example usage
    citation_manager = CitationManager()
    
    # Create sample documents
    sample_documents = [
        create_text_document(
            title="Product Return Policy",
            content="""
            Return Policy
            Items may be returned within 30 days of purchase with original receipt.
            Items must be unused and in original packaging.
            Shipping costs are non-refundable.
            Gift cards are non-returnable.
            
            Refund Processing
            Refunds will be processed within 5-7 business days.
            Original payment method will be credited.
            """,
            context="This is our current return policy as of 2024."
        ),
        create_text_document(
            title="Shipping Information",
            content="""
            Shipping Methods
            Standard shipping (5-7 business days): Free on orders over $50
            Express shipping (2-3 business days): $12.99
            Overnight shipping (next business day): $24.99
            
            Shipping Locations
            We ship to continental US only.
            Alaska and Hawaii orders incur additional $15 fee.
            International shipping is not available.
            """,
            context="Current shipping policies and rates."
        )
    ]
    
    # Test questions
    test_questions = [
        "What is the return policy timeframe?",
        "How much does express shipping cost?",
        "Do you ship internationally?",
        "What happens if I return an item without a receipt?"
    ]
    
    print("Citation Management System Examples:")
    print("=" * 60)
    
    for i, question in enumerate(test_questions, 1):
        print(f"\nQuestion {i}: {question}")
        print("-" * 40)
        
        try:
            # Query documents with citations
            response = citation_manager.query_documents(question, sample_documents)
            
            print("Response:")
            print(response.text_response)
            
            if response.citations:
                print(f"\nCitations ({len(response.citations)}):")
                for j, citation in enumerate(response.citations, 1):
                    print(f"  [{j}] \"{citation.cited_text[:100]}...\" from \"{citation.document_title}\"")
            else:
                print("\nNo citations found")
            
            # Format with academic citations
            formatted = citation_manager.format_citations_academic(response)
            print(f"\nFormatted with citations:")
            print(formatted[:300] + "..." if len(formatted) > 300 else formatted)
            
            # Validate citations
            validation = citation_manager.validate_citations(response)
            print(f"\nValidation: {validation['total_citations']} citations, {validation['unique_documents']} documents")
            if validation['potential_issues']:
                print(f"Issues: {', '.join(validation['potential_issues'])}")
            
            print(f"Generation time: {response.generation_time:.2f}s")
            
        except Exception as e:
            print(f"Error: {e}")
    
    print(f"\nNote: This example uses sample documents. For real usage, provide your Anthropic API key.")