"""PDF Processing and Summarization Pipeline.

This module provides comprehensive PDF processing capabilities including
upload simulation, content extraction, summarization, and analysis using
Anthropic's PDF support features.
"""

import base64
import hashlib
import logging
import time
from pathlib import Path
from typing import List, Dict, Optional, Any, Union, Callable
from dataclasses import dataclass
from enum import Enum
import anthropic


class ProcessingMode(Enum):
    """PDF processing mode enumeration."""
    SUMMARIZATION = "summarization"
    ANALYSIS = "analysis"
    QUESTION_ANSWERING = "question_answering"
    EXTRACTION = "extraction"


@dataclass
class PDFDocument:
    """Represents a PDF document with metadata."""
    file_path: str
    filename: str
    base64_data: str
    file_size: int
    page_count: Optional[int] = None
    document_hash: Optional[str] = None
    metadata: Optional[Dict[str, Any]] = None
    
    def __post_init__(self):
        """Calculate document hash after initialization."""
        if not self.document_hash:
            self.document_hash = hashlib.md5(self.base64_data.encode()).hexdigest()


@dataclass
class ProcessingResult:
    """Result of PDF processing operation."""
    document: PDFDocument
    mode: ProcessingMode
    result: str
    processing_time: float
    token_usage: Optional[Dict[str, int]] = None
    metadata: Optional[Dict[str, Any]] = None
    error: Optional[str] = None
    success: bool = True


class PDFProcessor:
    """Production-ready PDF processor with comprehensive analysis capabilities.
    
    This class provides:
    - PDF upload and encoding
    - Multiple processing modes (summarization, analysis, QA, extraction)
    - Batch processing capabilities
    - Content caching and optimization
    - Detailed metrics and logging
    """
    
    def __init__(
        self,
        api_key: Optional[str] = None,
        model: str = "claude-3-5-sonnet-20241022",
        max_file_size_mb: int = 100,
        logger: Optional[logging.Logger] = None
    ):
        """Initialize PDF processor.
        
        Args:
            api_key: Anthropic API key.
            model: Model to use for processing.
            max_file_size_mb: Maximum file size in MB.
            logger: Optional logger instance.
        """
        # PDF support requires specific headers
        self.client = anthropic.Anthropic(
            api_key=api_key,
            default_headers={"anthropic-beta": "pdfs-2024-09-25"}
        )
        self.model = model
        self.max_file_size = max_file_size_mb * 1024 * 1024  # Convert to bytes
        self.logger = logger or logging.getLogger(__name__)
        
        # Processing templates
        self.templates = self._initialize_templates()
        
        # Document cache
        self.document_cache: Dict[str, PDFDocument] = {}
    
    def _initialize_templates(self) -> Dict[str, str]:
        """Initialize processing prompt templates."""
        return {
            "summarization": """
            Please provide a comprehensive summary of this PDF document. Include:
            1. Main topic and purpose
            2. Key findings or arguments
            3. Important conclusions
            4. Any notable data or statistics
            
            Make the summary clear and well-structured for someone who hasn't read the original document.
            """,
            
            "analysis": """
            Please provide a detailed analysis of this PDF document including:
            1. Document structure and organization
            2. Key themes and concepts
            3. Strengths and weaknesses of the content
            4. Target audience and purpose
            5. Supporting evidence or data quality
            6. Conclusions and recommendations
            
            Provide specific examples and page references where possible.
            """,
            
            "extraction": """
            Please extract and organize the following key information from this PDF:
            1. Title and authors
            2. Abstract or executive summary
            3. Main headings and sections
            4. Key data points, statistics, or figures
            5. Important conclusions or recommendations
            6. References or citations (if applicable)
            
            Present the information in a structured, easy-to-read format.
            """,
            
            "question_answering": """
            Based on the content of this PDF document, please answer the following question: {question}
            
            Provide a comprehensive answer that:
            1. Directly addresses the question
            2. References specific parts of the document
            3. Includes relevant quotes or data
            4. Notes any limitations in the available information
            
            If the document doesn't contain information to answer the question, please state that clearly.
            """
        }
    
    def load_pdf(self, file_path: Union[str, Path]) -> PDFDocument:
        """Load and encode a PDF file.
        
        Args:
            file_path: Path to the PDF file.
            
        Returns:
            PDFDocument object.
            
        Raises:
            FileNotFoundError: If file doesn't exist.
            ValueError: If file is too large or not a PDF.
        """
        file_path = Path(file_path)
        
        if not file_path.exists():
            raise FileNotFoundError(f"PDF file not found: {file_path}")
        
        if not file_path.suffix.lower() == '.pdf':
            raise ValueError(f"File must be a PDF: {file_path}")
        
        # Check file size
        file_size = file_path.stat().st_size
        if file_size > self.max_file_size:
            raise ValueError(f"File too large: {file_size / 1024 / 1024:.1f}MB (max: {self.max_file_size / 1024 / 1024}MB)")
        
        try:
            # Read and encode file
            with open(file_path, "rb") as pdf_file:
                binary_data = pdf_file.read()
                base64_data = base64.standard_b64encode(binary_data).decode("utf-8")
            
            document = PDFDocument(
                file_path=str(file_path),
                filename=file_path.name,
                base64_data=base64_data,
                file_size=file_size
            )
            
            # Cache document
            self.document_cache[document.document_hash] = document
            
            self.logger.info(f"Loaded PDF: {file_path.name} ({file_size / 1024:.1f} KB)")
            return document
            
        except Exception as e:
            self.logger.error(f"Failed to load PDF {file_path}: {str(e)}")
            raise
    
    def process_document(
        self,
        document: PDFDocument,
        mode: ProcessingMode,
        custom_prompt: Optional[str] = None,
        question: Optional[str] = None,
        **kwargs
    ) -> ProcessingResult:
        """Process a PDF document using specified mode.
        
        Args:
            document: PDFDocument to process.
            mode: Processing mode to use.
            custom_prompt: Optional custom prompt override.
            question: Required for question_answering mode.
            **kwargs: Additional parameters for API call.
            
        Returns:
            ProcessingResult object.
        """
        start_time = time.time()
        
        try:
            # Build prompt
            if custom_prompt:
                prompt = custom_prompt
            elif mode == ProcessingMode.QUESTION_ANSWERING:
                if not question:
                    raise ValueError("Question is required for question_answering mode")
                prompt = self.templates["question_answering"].format(question=question)
            else:
                prompt = self.templates[mode.value]
            
            # Build message with PDF document
            messages = [{
                "role": "user",
                "content": [
                    {
                        "type": "document",
                        "source": {
                            "type": "base64",
                            "media_type": "application/pdf",
                            "data": document.base64_data
                        }
                    },
                    {
                        "type": "text",
                        "text": prompt
                    }
                ]
            }]
            
            # Make API call
            response = self.client.messages.create(
                model=self.model,
                max_tokens=kwargs.get('max_tokens', 4096),
                messages=messages,
                temperature=kwargs.get('temperature', 0.1)
            )
            
            processing_time = time.time() - start_time
            
            # Extract token usage
            token_usage = None
            if hasattr(response, 'usage'):
                token_usage = {
                    "input_tokens": response.usage.input_tokens,
                    "output_tokens": response.usage.output_tokens
                }
            
            result = ProcessingResult(
                document=document,
                mode=mode,
                result=response.content[0].text,
                processing_time=processing_time,
                token_usage=token_usage,
                metadata={
                    "model": self.model,
                    "prompt_length": len(prompt)
                }
            )
            
            self.logger.info(f"Processed {document.filename} in {processing_time:.2f}s ({mode.value})")
            return result
            
        except Exception as e:
            processing_time = time.time() - start_time
            self.logger.error(f"Processing failed for {document.filename}: {str(e)}")
            
            return ProcessingResult(
                document=document,
                mode=mode,
                result="",
                processing_time=processing_time,
                success=False,
                error=str(e)
            )
    
    def summarize_pdf(
        self,
        file_path: Union[str, Path],
        custom_prompt: Optional[str] = None,
        **kwargs
    ) -> ProcessingResult:
        """Summarize a PDF document.
        
        Args:
            file_path: Path to PDF file.
            custom_prompt: Optional custom summarization prompt.
            **kwargs: Additional API parameters.
            
        Returns:
            ProcessingResult with summary.
        """
        document = self.load_pdf(file_path)
        return self.process_document(
            document,
            ProcessingMode.SUMMARIZATION,
            custom_prompt,
            **kwargs
        )
    
    def analyze_pdf(
        self,
        file_path: Union[str, Path],
        custom_prompt: Optional[str] = None,
        **kwargs
    ) -> ProcessingResult:
        """Analyze a PDF document comprehensively.
        
        Args:
            file_path: Path to PDF file.
            custom_prompt: Optional custom analysis prompt.
            **kwargs: Additional API parameters.
            
        Returns:
            ProcessingResult with analysis.
        """
        document = self.load_pdf(file_path)
        return self.process_document(
            document,
            ProcessingMode.ANALYSIS,
            custom_prompt,
            **kwargs
        )
    
    def ask_question(
        self,
        file_path: Union[str, Path],
        question: str,
        **kwargs
    ) -> ProcessingResult:
        """Ask a question about a PDF document.
        
        Args:
            file_path: Path to PDF file.
            question: Question to ask about the document.
            **kwargs: Additional API parameters.
            
        Returns:
            ProcessingResult with answer.
        """
        document = self.load_pdf(file_path)
        return self.process_document(
            document,
            ProcessingMode.QUESTION_ANSWERING,
            question=question,
            **kwargs
        )
    
    def extract_information(
        self,
        file_path: Union[str, Path],
        custom_prompt: Optional[str] = None,
        **kwargs
    ) -> ProcessingResult:
        """Extract structured information from a PDF.
        
        Args:
            file_path: Path to PDF file.
            custom_prompt: Optional custom extraction prompt.
            **kwargs: Additional API parameters.
            
        Returns:
            ProcessingResult with extracted information.
        """
        document = self.load_pdf(file_path)
        return self.process_document(
            document,
            ProcessingMode.EXTRACTION,
            custom_prompt,
            **kwargs
        )
    
    def batch_process(
        self,
        file_paths: List[Union[str, Path]],
        mode: ProcessingMode,
        question: Optional[str] = None,
        custom_prompt: Optional[str] = None,
        **kwargs
    ) -> List[ProcessingResult]:
        """Process multiple PDF files in batch.
        
        Args:
            file_paths: List of PDF file paths.
            mode: Processing mode to use for all files.
            question: Question for question_answering mode.
            custom_prompt: Optional custom prompt.
            **kwargs: Additional API parameters.
            
        Returns:
            List of ProcessingResult objects.
        """
        results = []
        total_files = len(file_paths)
        
        self.logger.info(f"Starting batch processing of {total_files} PDFs")
        
        for i, file_path in enumerate(file_paths, 1):
            self.logger.debug(f"Processing file {i}/{total_files}: {Path(file_path).name}")
            
            try:
                document = self.load_pdf(file_path)
                result = self.process_document(
                    document,
                    mode,
                    custom_prompt,
                    question,
                    **kwargs
                )
                results.append(result)
                
            except Exception as e:
                self.logger.error(f"Failed to process {file_path}: {str(e)}")
                # Create error result
                error_result = ProcessingResult(
                    document=PDFDocument(
                        file_path=str(file_path),
                        filename=Path(file_path).name,
                        base64_data="",
                        file_size=0
                    ),
                    mode=mode,
                    result="",
                    processing_time=0.0,
                    success=False,
                    error=str(e)
                )
                results.append(error_result)
        
        successful_results = [r for r in results if r.success]
        self.logger.info(f"Batch processing completed: {len(successful_results)}/{total_files} successful")
        
        return results
    
    def create_multi_question_analysis(
        self,
        file_path: Union[str, Path],
        questions: List[str],
        **kwargs
    ) -> List[ProcessingResult]:
        """Ask multiple questions about a single PDF document.
        
        Args:
            file_path: Path to PDF file.
            questions: List of questions to ask.
            **kwargs: Additional API parameters.
            
        Returns:
            List of ProcessingResult objects, one per question.
        """
        document = self.load_pdf(file_path)
        results = []
        
        for i, question in enumerate(questions, 1):
            self.logger.debug(f"Processing question {i}/{len(questions)}")
            result = self.process_document(
                document,
                ProcessingMode.QUESTION_ANSWERING,
                question=question,
                **kwargs
            )
            # Add question to metadata
            if result.metadata:
                result.metadata["question"] = question
            else:
                result.metadata = {"question": question}
            
            results.append(result)
        
        return results
    
    def get_document_info(self, document: PDFDocument) -> Dict[str, Any]:
        """Get detailed information about a loaded document.
        
        Args:
            document: PDFDocument to analyze.
            
        Returns:
            Dictionary with document information.
        """
        return {
            "filename": document.filename,
            "file_size_kb": document.file_size / 1024,
            "file_size_mb": document.file_size / (1024 * 1024),
            "document_hash": document.document_hash,
            "base64_size_kb": len(document.base64_data) / 1024,
            "encoding_overhead": len(document.base64_data) / document.file_size,
            "metadata": document.metadata
        }
    
    def get_processing_metrics(self, results: List[ProcessingResult]) -> Dict[str, Any]:
        """Calculate metrics for processing results.
        
        Args:
            results: List of processing results.
            
        Returns:
            Dictionary with metrics.
        """
        if not results:
            return {"error": "No results to analyze"}
        
        successful_results = [r for r in results if r.success]
        failed_results = [r for r in results if not r.success]
        
        # Timing metrics
        processing_times = [r.processing_time for r in successful_results]
        
        # Token usage metrics
        total_input_tokens = 0
        total_output_tokens = 0
        for result in successful_results:
            if result.token_usage:
                total_input_tokens += result.token_usage.get("input_tokens", 0)
                total_output_tokens += result.token_usage.get("output_tokens", 0)
        
        # File size metrics
        file_sizes = [r.document.file_size for r in results]
        
        return {
            "summary": {
                "total_files": len(results),
                "successful": len(successful_results),
                "failed": len(failed_results),
                "success_rate": len(successful_results) / len(results) * 100
            },
            "timing": {
                "total_processing_time": sum(processing_times),
                "average_processing_time": sum(processing_times) / len(processing_times) if processing_times else 0,
                "min_processing_time": min(processing_times) if processing_times else 0,
                "max_processing_time": max(processing_times) if processing_times else 0
            },
            "tokens": {
                "total_input_tokens": total_input_tokens,
                "total_output_tokens": total_output_tokens,
                "average_input_tokens": total_input_tokens / len(successful_results) if successful_results else 0,
                "average_output_tokens": total_output_tokens / len(successful_results) if successful_results else 0
            },
            "files": {
                "total_size_mb": sum(file_sizes) / (1024 * 1024),
                "average_size_kb": sum(file_sizes) / len(file_sizes) / 1024 if file_sizes else 0,
                "min_size_kb": min(file_sizes) / 1024 if file_sizes else 0,
                "max_size_kb": max(file_sizes) / 1024 if file_sizes else 0
            }
        }
    
    def export_results(
        self,
        results: List[ProcessingResult],
        output_path: Union[str, Path],
        format: str = "json",
        include_full_content: bool = True
    ) -> None:
        """Export processing results to file.
        
        Args:
            results: List of processing results.
            output_path: Output file path.
            format: Export format ("json", "csv", "txt").
            include_full_content: Whether to include full result content.
        """
        import json
        import csv
        
        output_path = Path(output_path)
        
        try:
            if format.lower() == "json":
                data = []
                for result in results:
                    result_dict = {
                        "filename": result.document.filename,
                        "mode": result.mode.value,
                        "success": result.success,
                        "processing_time": result.processing_time,
                        "token_usage": result.token_usage,
                        "error": result.error
                    }
                    
                    if include_full_content:
                        result_dict["result"] = result.result
                    else:
                        result_dict["result_preview"] = result.result[:200] + "..." if len(result.result) > 200 else result.result
                    
                    data.append(result_dict)
                
                with open(output_path, 'w') as f:
                    json.dump(data, f, indent=2, default=str)
            
            elif format.lower() == "csv":
                fieldnames = ["filename", "mode", "success", "processing_time", "error"]
                if include_full_content:
                    fieldnames.append("result")
                else:
                    fieldnames.append("result_preview")
                
                with open(output_path, 'w', newline='') as f:
                    writer = csv.DictWriter(f, fieldnames=fieldnames)
                    writer.writeheader()
                    
                    for result in results:
                        row = {
                            "filename": result.document.filename,
                            "mode": result.mode.value,
                            "success": result.success,
                            "processing_time": result.processing_time,
                            "error": result.error
                        }
                        
                        if include_full_content:
                            row["result"] = result.result
                        else:
                            row["result_preview"] = result.result[:200] + "..." if len(result.result) > 200 else result.result
                        
                        writer.writerow(row)
            
            elif format.lower() == "txt":
                with open(output_path, 'w') as f:
                    for result in results:
                        f.write(f"{'='*80}\n")
                        f.write(f"File: {result.document.filename}\n")
                        f.write(f"Mode: {result.mode.value}\n")
                        f.write(f"Success: {result.success}\n")
                        f.write(f"Processing Time: {result.processing_time:.2f}s\n")
                        if result.error:
                            f.write(f"Error: {result.error}\n")
                        f.write(f"{'='*80}\n")
                        if include_full_content:
                            f.write(result.result)
                        else:
                            f.write(result.result[:500] + "..." if len(result.result) > 500 else result.result)
                        f.write(f"\n\n")
            
            else:
                raise ValueError(f"Unsupported format: {format}")
            
            self.logger.info(f"Results exported to {output_path}")
            
        except Exception as e:
            self.logger.error(f"Failed to export results: {str(e)}")
            raise
    
    def clear_cache(self) -> None:
        """Clear the document cache."""
        self.document_cache.clear()
        self.logger.info("Document cache cleared")
    
    def get_cache_info(self) -> Dict[str, Any]:
        """Get information about the document cache."""
        if not self.document_cache:
            return {"cached_documents": 0, "total_size_mb": 0}
        
        total_size = sum(doc.file_size for doc in self.document_cache.values())
        
        return {
            "cached_documents": len(self.document_cache),
            "total_size_mb": total_size / (1024 * 1024),
            "documents": [
                {
                    "filename": doc.filename,
                    "size_kb": doc.file_size / 1024,
                    "hash": doc.document_hash
                }
                for doc in self.document_cache.values()
            ]
        }