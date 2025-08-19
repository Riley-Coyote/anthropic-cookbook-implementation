"""
Summarization implementations using various Claude techniques.

This module provides different summarization strategies from basic prompting
to domain-specific guided summarization and meta-summarization for long documents.
"""

import textwrap
import logging
import re
from abc import ABC, abstractmethod
from typing import List, Dict, Any, Optional
import anthropic
import os

from .document_processor import DocumentProcessor

logger = logging.getLogger(__name__)


class BaseSummarizer(ABC):
    """Base class for all summarizers."""
    
    def __init__(self, api_key: Optional[str] = None, model: str = "claude-3-5-sonnet-20241022"):
        """
        Initialize summarizer.
        
        Args:
            api_key: Anthropic API key. If None, will use ANTHROPIC_API_KEY env var.
            model: Claude model to use.
        """
        self.api_key = api_key or os.getenv("ANTHROPIC_API_KEY")
        if not self.api_key:
            raise ValueError("Anthropic API key is required")
            
        self.client = anthropic.Anthropic(api_key=self.api_key)
        self.model = model
        self.processor = DocumentProcessor()
    
    @abstractmethod
    def summarize(self, text: str, max_tokens: int = 1000) -> str:
        """Summarize the given text."""
        pass


class BasicSummarizer(BaseSummarizer):
    """Basic summarization using simple prompting."""
    
    def summarize(self, text: str, max_tokens: int = 1000) -> str:
        """
        Summarize text using basic prompting.
        
        Args:
            text: Text to summarize.
            max_tokens: Maximum tokens for the summary.
            
        Returns:
            Generated summary.
        """
        prompt = f"""Summarize the following text in bullet points. Focus on the main ideas and key details:
        {text}
        """
        
        try:
            response = self.client.messages.create(
                model=self.model,
                max_tokens=max_tokens,
                system="You are a legal analyst known for highly accurate and detailed summaries of legal documents.",
                messages=[
                    {"role": "user", "content": prompt},
                    {"role": "assistant", "content": "Here is the summary of the legal document: <summary>"}
                ],
                stop_sequences=["</summary>"]
            )
            
            return response.content[0].text.strip()
            
        except Exception as e:
            logger.error(f"Error in basic summarization: {e}")
            raise


class MultiShotSummarizer(BaseSummarizer):
    """Summarizer using few-shot examples for better structured output."""
    
    def __init__(self, api_key: Optional[str] = None, model: str = "claude-3-5-sonnet-20241022",
                 examples: Optional[List[Dict[str, str]]] = None):
        """
        Initialize multi-shot summarizer.
        
        Args:
            api_key: Anthropic API key.
            model: Claude model to use.
            examples: List of example documents and summaries.
        """
        super().__init__(api_key, model)
        self.examples = examples or self._get_default_examples()
    
    def _get_default_examples(self) -> List[Dict[str, str]]:
        """Get default examples for few-shot learning."""
        return [
            {
                "document": "Sample legal document 1...",
                "summary": "Sample structured summary 1..."
            },
            {
                "document": "Sample legal document 2...",
                "summary": "Sample structured summary 2..."
            }
        ]
    
    def summarize(self, text: str, max_tokens: int = 1000) -> str:
        """
        Summarize text using few-shot examples.
        
        Args:
            text: Text to summarize.
            max_tokens: Maximum tokens for the summary.
            
        Returns:
            Generated summary.
        """
        # Build examples string
        examples_str = ""
        for i, example in enumerate(self.examples, 1):
            examples_str += f"""
            <example{i}>
                <original{i}>
                    {example['document']}
                </original{i}>
                <summary{i}>
                    {example['summary']}
                </summary{i}>
            </example{i}>
            """
        
        prompt = f"""Summarize the following text in bullet points. Focus on the main ideas and key details:
        {text}

        Do not preamble.

        Use these examples for guidance in summarizing:
        {examples_str}
        """
        
        try:
            response = self.client.messages.create(
                model=self.model,
                max_tokens=max_tokens,
                system="You are a legal analyst known for highly accurate and detailed summaries of legal documents.",
                messages=[
                    {"role": "user", "content": prompt},
                    {"role": "assistant", "content": "Here is the summary of the legal document: <summary>"}
                ],
                stop_sequences=["</summary>"]
            )
            
            return response.content[0].text.strip()
            
        except Exception as e:
            logger.error(f"Error in multi-shot summarization: {e}")
            raise


class GuidedSummarizer(BaseSummarizer):
    """Guided summarization with specific aspects to focus on."""
    
    def __init__(self, api_key: Optional[str] = None, model: str = "claude-3-5-sonnet-20241022",
                 focus_areas: Optional[List[str]] = None):
        """
        Initialize guided summarizer.
        
        Args:
            api_key: Anthropic API key.
            model: Claude model to use.
            focus_areas: List of areas to focus on in the summary.
        """
        super().__init__(api_key, model)
        self.focus_areas = focus_areas or [
            "Parties involved",
            "Main subject matter",
            "Key terms and conditions",
            "Important dates or deadlines",
            "Any unusual or notable clauses"
        ]
    
    def summarize(self, text: str, max_tokens: int = 1000) -> str:
        """
        Summarize text with guided focus areas.
        
        Args:
            text: Text to summarize.
            max_tokens: Maximum tokens for the summary.
            
        Returns:
            Generated summary.
        """
        focus_list = "\n".join([f"{i+1}. {area}" for i, area in enumerate(self.focus_areas)])
        
        prompt = f"""Summarize the following legal document. Focus on these key aspects:

        {focus_list}

        Provide the summary in bullet points under each category.

        Document text:
        {text}
        """
        
        try:
            response = self.client.messages.create(
                model=self.model,
                max_tokens=max_tokens,
                system="You are a legal analyst known for highly accurate and detailed summaries of legal documents.",
                messages=[
                    {"role": "user", "content": prompt},
                    {"role": "assistant", "content": "Here is the summary of the legal document: <summary>"}
                ],
                stop_sequences=["</summary>"]
            )
            
            return response.content[0].text.strip()
            
        except Exception as e:
            logger.error(f"Error in guided summarization: {e}")
            raise


class DomainSpecificSummarizer(BaseSummarizer):
    """Domain-specific summarizer tailored for specific document types."""
    
    def __init__(self, api_key: Optional[str] = None, model: str = "claude-3-5-sonnet-20241022",
                 document_type: str = "sublease"):
        """
        Initialize domain-specific summarizer.
        
        Args:
            api_key: Anthropic API key.
            model: Claude model to use.
            document_type: Type of document (e.g., 'sublease', 'contract', 'agreement').
        """
        super().__init__(api_key, model)
        self.document_type = document_type
        self.templates = self._get_templates()
    
    def _get_templates(self) -> Dict[str, Dict[str, Any]]:
        """Get templates for different document types."""
        return {
            "sublease": {
                "focus_areas": [
                    "Parties involved (sublessor, sublessee, original lessor)",
                    "Property details (address, description, permitted use)",
                    "Term and rent (start date, end date, monthly rent, security deposit)",
                    "Responsibilities (utilities, maintenance, repairs)",
                    "Consent and notices (landlord's consent, notice requirements)",
                    "Special provisions (furniture, parking, subletting restrictions)"
                ],
                "system_prompt": "You are a legal analyst specializing in real estate law, known for highly accurate and detailed summaries of sublease agreements.",
                "output_format": """
                <parties involved>
                - Sublessor: [Name]
                // Add more details as needed
                </parties involved>
                """
            },
            "contract": {
                "focus_areas": [
                    "Contracting parties",
                    "Contract purpose and scope",
                    "Terms and conditions",
                    "Payment terms",
                    "Termination clauses",
                    "Dispute resolution"
                ],
                "system_prompt": "You are a legal analyst specializing in contract law, known for highly accurate and detailed contract summaries.",
                "output_format": """
                <contracting parties>
                - Party 1: [Name]
                // Add more details as needed
                </contracting parties>
                """
            }
        }
    
    def summarize(self, text: str, max_tokens: int = 1000) -> str:
        """
        Summarize text using domain-specific template.
        
        Args:
            text: Text to summarize.
            max_tokens: Maximum tokens for the summary.
            
        Returns:
            Generated summary.
        """
        template = self.templates.get(self.document_type, self.templates["contract"])
        
        focus_list = "\n".join([f"{i+1}. {area}" for i, area in enumerate(template["focus_areas"])])
        
        prompt = f"""Summarize the following {self.document_type} document. Focus on these key aspects:

        {focus_list}

        Provide the summary in bullet points nested within the XML header for each section. For example:

        {template["output_format"]}
        
        If any information is not explicitly stated in the document, note it as "Not specified". Do not preamble.

        {self.document_type.title()} document text:
        {text}
        """
        
        try:
            response = self.client.messages.create(
                model=self.model,
                max_tokens=max_tokens,
                system=template["system_prompt"],
                messages=[
                    {"role": "user", "content": prompt},
                    {"role": "assistant", "content": f"Here is the summary of the {self.document_type} document: <summary>"}
                ],
                stop_sequences=["</summary>"]
            )
            
            return response.content[0].text.strip()
            
        except Exception as e:
            logger.error(f"Error in domain-specific summarization: {e}")
            raise


class MetaSummarizer(BaseSummarizer):
    """Meta-summarizer for handling long documents through chunking."""
    
    def __init__(self, api_key: Optional[str] = None, 
                 model: str = "claude-3-5-sonnet-20241022",
                 chunk_model: str = "claude-3-haiku-20240307",
                 chunk_size: int = 2000):
        """
        Initialize meta-summarizer.
        
        Args:
            api_key: Anthropic API key.
            model: Primary model for final summarization.
            chunk_model: Model for chunked summarization (cheaper/faster).
            chunk_size: Size of text chunks.
        """
        super().__init__(api_key, model)
        self.chunk_model = chunk_model
        self.chunk_size = chunk_size
        self.domain_summarizer = DomainSpecificSummarizer(api_key, chunk_model)
    
    def summarize(self, text: str, max_tokens: int = 2000, document_type: str = "sublease") -> str:
        """
        Summarize long text using chunking and meta-summarization.
        
        Args:
            text: Text to summarize.
            max_tokens: Maximum tokens for final summary.
            document_type: Type of document for domain-specific chunking.
            
        Returns:
            Generated meta-summary.
        """
        # Check if chunking is needed
        if len(text) <= self.chunk_size:
            self.domain_summarizer.document_type = document_type
            return self.domain_summarizer.summarize(text, max_tokens)
        
        # Chunk the text
        chunks = self.processor.chunk_text(text, self.chunk_size)
        logger.info(f"Processing {len(chunks)} chunks")
        
        # Summarize each chunk
        chunk_summaries = []
        self.domain_summarizer.document_type = document_type
        
        for i, chunk in enumerate(chunks):
            try:
                summary = self.domain_summarizer.summarize(chunk, max_tokens//2)
                chunk_summaries.append(summary)
                logger.debug(f"Processed chunk {i+1}/{len(chunks)}")
            except Exception as e:
                logger.error(f"Error processing chunk {i+1}: {e}")
                continue
        
        if not chunk_summaries:
            raise ValueError("Failed to process any chunks")
        
        # Combine summaries
        combined_summaries = "\n\n".join(chunk_summaries)
        
        # Get template for final summary
        template = self.domain_summarizer.templates.get(document_type, 
                                                       self.domain_summarizer.templates["contract"])
        focus_list = "\n".join([f"{i+1}. {area}" for i, area in enumerate(template["focus_areas"])])
        
        final_prompt = f"""
        You are looking at the chunked summaries of multiple parts of a document that are all related. 
        Combine the following summaries into a coherent overall summary:

        {combined_summaries}

        Focus on these key aspects:
        {focus_list}

        Provide the summary in bullet points nested within the XML header for each section.
        
        If any information is not explicitly stated in the document, note it as "Not specified".

        Final Summary:
        """
        
        try:
            response = self.client.messages.create(
                model=self.model,
                max_tokens=max_tokens,
                system=f"You are a legal expert that summarizes {document_type} documents.",
                messages=[
                    {"role": "user", "content": final_prompt},
                    {"role": "assistant", "content": f"Here is the summary of the {document_type} document: <summary>"}
                ],
                stop_sequences=["</summary>"]
            )
            
            return response.content[0].text.strip()
            
        except Exception as e:
            logger.error(f"Error in meta-summarization: {e}")
            raise


def parse_xml_sections(text: str) -> Dict[str, List[str]]:
    """
    Parse XML sections from summarization output.
    
    Args:
        text: Text containing XML sections.
        
    Returns:
        Dictionary mapping section names to lists of items.
    """
    pattern = r'<(.*?)>(.*?)</\1>'
    matches = re.findall(pattern, text, re.DOTALL)
    
    parsed_sections = {}
    for tag, content in matches:
        # Clean and split content into items
        items = [item.strip('- ').strip() for item in content.strip().split('\n') if item.strip()]
        parsed_sections[tag] = items
    
    return parsed_sections