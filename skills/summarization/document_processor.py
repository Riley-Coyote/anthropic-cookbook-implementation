"""
Document processing utilities for text extraction and cleaning.

This module provides utilities for extracting text from PDFs,
cleaning text, and preparing documents for summarization.
"""

import re
import logging
from typing import List, Optional
from pathlib import Path

logger = logging.getLogger(__name__)

try:
    import pypdf
    PDF_AVAILABLE = True
except ImportError:
    PDF_AVAILABLE = False
    logger.warning("PyPDF not available. PDF processing will be disabled.")


class DocumentProcessor:
    """
    Document processor for extracting and cleaning text from various sources.
    """
    
    def __init__(self):
        self.max_tokens = 180000  # Conservative estimate for Claude's context window
    
    def extract_text_from_pdf(self, pdf_path: str) -> str:
        """
        Extract text from a PDF file.
        
        Args:
            pdf_path: Path to the PDF file.
            
        Returns:
            Extracted text from the PDF.
            
        Raises:
            ImportError: If PyPDF is not installed.
            FileNotFoundError: If PDF file doesn't exist.
        """
        if not PDF_AVAILABLE:
            raise ImportError("PyPDF is required for PDF processing. Install with: pip install pypdf")
        
        pdf_path = Path(pdf_path)
        if not pdf_path.exists():
            raise FileNotFoundError(f"PDF file not found: {pdf_path}")
        
        try:
            with open(pdf_path, 'rb') as file:
                reader = pypdf.PdfReader(file)
                text = ""
                for page_num, page in enumerate(reader.pages):
                    try:
                        text += page.extract_text() + "\n"
                    except Exception as e:
                        logger.warning(f"Error extracting text from page {page_num}: {e}")
                        continue
                
                logger.info(f"Extracted text from {len(reader.pages)} pages")
                return text
                
        except Exception as e:
            logger.error(f"Error reading PDF file {pdf_path}: {e}")
            raise
    
    def clean_text(self, text: str) -> str:
        """
        Clean and normalize text for better processing.
        
        Args:
            text: Raw text to clean.
            
        Returns:
            Cleaned text.
        """
        # Remove extra whitespace
        text = re.sub(r'\s+', ' ', text)
        
        # Remove page numbers (standalone numbers on lines)
        text = re.sub(r'\n\s*\d+\s*\n', '\n', text)
        
        # Remove excessive line breaks
        text = re.sub(r'\n{3,}', '\n\n', text)
        
        # Remove header/footer patterns (common in legal docs)
        text = re.sub(r'\n\s*(?:page|p\.)\s*\d+(?:\s*of\s*\d+)?\s*\n', '\n', text, flags=re.IGNORECASE)
        
        # Clean up common PDF artifacts
        text = re.sub(r'([a-z])([A-Z])', r'\1 \2', text)  # Fix missing spaces
        text = re.sub(r'\s*\|\s*', ' ', text)  # Remove table separators
        
        return text.strip()
    
    def prepare_for_llm(self, text: str, max_tokens: Optional[int] = None) -> str:
        """
        Prepare text for LLM processing by truncating if necessary.
        
        Args:
            text: Text to prepare.
            max_tokens: Maximum tokens to allow. Uses instance default if None.
            
        Returns:
            Text prepared for LLM processing.
        """
        if max_tokens is None:
            max_tokens = self.max_tokens
        
        # Rough approximation: 4 characters per token
        max_chars = max_tokens * 4
        
        if len(text) <= max_chars:
            return text
        
        # Truncate at word boundary
        truncated = text[:max_chars]
        last_space = truncated.rfind(' ')
        if last_space > max_chars * 0.9:  # If we're close to the limit
            truncated = truncated[:last_space]
        
        logger.warning(f"Text truncated from {len(text)} to {len(truncated)} characters")
        return truncated
    
    def chunk_text(self, text: str, chunk_size: int = 2000, overlap: int = 200) -> List[str]:
        """
        Split text into overlapping chunks for processing long documents.
        
        Args:
            text: Text to chunk.
            chunk_size: Size of each chunk in characters.
            overlap: Number of characters to overlap between chunks.
            
        Returns:
            List of text chunks.
        """
        if len(text) <= chunk_size:
            return [text]
        
        chunks = []
        start = 0
        
        while start < len(text):
            end = start + chunk_size
            
            # Try to break at sentence boundary
            if end < len(text):
                # Look for sentence endings within the last 20% of the chunk
                search_start = max(start, end - int(chunk_size * 0.2))
                sentence_break = text.rfind('.', search_start, end)
                
                if sentence_break > search_start:
                    end = sentence_break + 1
                else:
                    # Fall back to word boundary
                    word_break = text.rfind(' ', search_start, end)
                    if word_break > search_start:
                        end = word_break
            
            chunk = text[start:end].strip()
            if chunk:
                chunks.append(chunk)
            
            # Move start position considering overlap
            start = max(start + 1, end - overlap)
            
            # Prevent infinite loop
            if start >= len(text):
                break
        
        logger.info(f"Split text into {len(chunks)} chunks")
        return chunks
    
    def process_pdf(self, pdf_path: str) -> str:
        """
        Complete pipeline to process a PDF file for summarization.
        
        Args:
            pdf_path: Path to the PDF file.
            
        Returns:
            Processed text ready for summarization.
        """
        # Extract text
        raw_text = self.extract_text_from_pdf(pdf_path)
        
        # Clean text
        clean_text = self.clean_text(raw_text)
        
        # Prepare for LLM
        processed_text = self.prepare_for_llm(clean_text)
        
        logger.info(f"Processed PDF: {len(raw_text)} -> {len(processed_text)} characters")
        return processed_text
    
    def process_text_file(self, text_path: str, encoding: str = 'utf-8') -> str:
        """
        Process a plain text file for summarization.
        
        Args:
            text_path: Path to the text file.
            encoding: File encoding (default: utf-8).
            
        Returns:
            Processed text ready for summarization.
        """
        text_path = Path(text_path)
        if not text_path.exists():
            raise FileNotFoundError(f"Text file not found: {text_path}")
        
        try:
            with open(text_path, 'r', encoding=encoding) as file:
                raw_text = file.read()
            
            # Clean and prepare text
            clean_text = self.clean_text(raw_text)
            processed_text = self.prepare_for_llm(clean_text)
            
            logger.info(f"Processed text file: {len(raw_text)} -> {len(processed_text)} characters")
            return processed_text
            
        except Exception as e:
            logger.error(f"Error reading text file {text_path}: {e}")
            raise
    
    def validate_text_length(self, text: str, max_tokens: Optional[int] = None) -> bool:
        """
        Validate if text is within acceptable length limits.
        
        Args:
            text: Text to validate.
            max_tokens: Maximum tokens allowed. Uses instance default if None.
            
        Returns:
            True if text is within limits, False otherwise.
        """
        if max_tokens is None:
            max_tokens = self.max_tokens
        
        estimated_tokens = len(text) // 4  # Rough approximation
        return estimated_tokens <= max_tokens