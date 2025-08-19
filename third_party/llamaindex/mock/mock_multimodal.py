"""
Mock multi-modal implementations for testing and development.
"""

import base64
import io
import json
import random
from typing import Any, Dict, List, Optional, Union, Type
from pathlib import Path

# Try to import PIL for image processing
try:
    from PIL import Image
    PIL_AVAILABLE = True
except ImportError:
    PIL_AVAILABLE = False
    Image = None

# Try to import Pydantic for structured output
try:
    from pydantic import BaseModel
    PYDANTIC_AVAILABLE = True
except ImportError:
    PYDANTIC_AVAILABLE = False
    BaseModel = object


class MockImageDocument:
    """Mock image document class."""
    
    def __init__(self, image_path: Optional[str] = None, 
                 image_data: Optional[bytes] = None,
                 image_url: Optional[str] = None,
                 metadata: Optional[Dict[str, Any]] = None):
        """
        Initialize mock image document.
        
        Args:
            image_path: Path to image file
            image_data: Raw image data
            image_url: URL to image
            metadata: Additional metadata
        """
        self.image_path = image_path
        self.image_data = image_data
        self.image_url = image_url
        self.metadata = metadata or {}
        
        # Generate mock image data if none provided
        if not image_data and not image_path and not image_url:
            self.image_data = self._create_mock_image_data()
        elif image_path and Path(image_path).exists():
            self.image_data = self._load_image_from_path(image_path)
        elif not image_data:
            # Create mock data if image source is not available
            self.image_data = self._create_mock_image_data()
    
    def _load_image_from_path(self, path: str) -> bytes:
        """Load image from file path."""
        try:
            with open(path, 'rb') as f:
                return f.read()
        except Exception:
            return self._create_mock_image_data()
    
    def _create_mock_image_data(self) -> bytes:
        """Create mock image data for testing."""
        if PIL_AVAILABLE:
            # Create a simple colored rectangle
            img = Image.new('RGB', (100, 100), color=(73, 109, 137))
            img_bytes = io.BytesIO()
            img.save(img_bytes, format='PNG')
            return img_bytes.getvalue()
        else:
            # Return a minimal PNG header for testing
            return b'\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00d\x00\x00\x00d\x08\x02\x00\x00\x00'
    
    def get_base64(self) -> str:
        """Get base64 encoded image data."""
        if self.image_data:
            return base64.b64encode(self.image_data).decode('utf-8')
        return ""
    
    def get_image_info(self) -> Dict[str, Any]:
        """Get information about the image."""
        info = {
            "has_data": bool(self.image_data),
            "size_bytes": len(self.image_data) if self.image_data else 0,
            "source": "mock_generated"
        }
        
        if self.image_path:
            info["source"] = "file"
            info["path"] = self.image_path
        elif self.image_url:
            info["source"] = "url"
            info["url"] = self.image_url
        
        return info


class MockAnthropicMultiModal:
    """
    Mock implementation of Anthropic multi-modal LLM.
    
    This class simulates the behavior of Claude's vision capabilities
    without making actual API calls.
    """
    
    def __init__(self, model: str = "claude-3-opus-20240229", 
                 max_tokens: int = 1000, temperature: float = 0.0):
        """
        Initialize mock multi-modal LLM.
        
        Args:
            model: Model name
            max_tokens: Maximum tokens to generate
            temperature: Temperature parameter
        """
        self.model = model
        self.max_tokens = max_tokens
        self.temperature = temperature
        
        # Pre-defined responses for common image analysis tasks
        self.response_patterns = {
            # Image description tasks
            "describe.*image": self._generate_image_description,
            "alternative.*text": self._generate_alt_text,
            "what.*see": self._generate_image_description,
            
            # Chart/diagram analysis
            "chart": self._generate_chart_analysis,
            "graph": self._generate_chart_analysis,
            "diagram": self._generate_diagram_analysis,
            "table": self._generate_table_analysis,
            
            # Text extraction
            "text.*image": self._generate_text_extraction,
            "read.*text": self._generate_text_extraction,
            "extract.*text": self._generate_text_extraction,
            
            # Specific content analysis
            "email": self._generate_email_analysis,
            "document": self._generate_document_analysis,
            "receipt": self._generate_receipt_analysis,
            "form": self._generate_form_analysis
        }
    
    def complete(self, prompt: str, image_documents: List[MockImageDocument], 
                 **kwargs) -> 'MockMultiModalResponse':
        """
        Generate completion with image and text input.
        
        Args:
            prompt: Text prompt
            image_documents: List of image documents
            **kwargs: Additional parameters
            
        Returns:
            Mock completion response
        """
        # Analyze prompt to determine response type
        prompt_lower = prompt.lower()
        
        # Find matching pattern
        for pattern, response_func in self.response_patterns.items():
            if pattern in prompt_lower:
                response_text = response_func(prompt, image_documents)
                break
        else:
            # Default response
            response_text = self._generate_default_response(prompt, image_documents)
        
        # Add variation based on temperature
        if self.temperature > 0:
            response_text = self._add_variation(response_text)
        
        return MockMultiModalResponse(response_text, image_documents)
    
    def process(self, prompt: str, image_documents: List[MockImageDocument], 
                **kwargs) -> str:
        """Alternative interface for processing."""
        response = self.complete(prompt, image_documents, **kwargs)
        return str(response)
    
    def _generate_image_description(self, prompt: str, 
                                  images: List[MockImageDocument]) -> str:
        """Generate image description."""
        if not images:
            return "No images provided to describe."
        
        descriptions = [
            "The image shows a document or diagram with text and visual elements arranged in a structured layout.",
            "This appears to be a technical diagram or infographic with various sections containing information.",
            "The image contains text blocks, possibly charts or graphs, and appears to be from a research paper or technical document.",
            "This looks like a screenshot or scan of a document with multiple sections and formatted text.",
            "The image displays what appears to be a business document or presentation slide with organized content."
        ]
        
        return random.choice(descriptions) if self.temperature > 0 else descriptions[0]
    
    def _generate_alt_text(self, prompt: str, 
                          images: List[MockImageDocument]) -> str:
        """Generate alternative text for accessibility."""
        return ("Document image containing structured text and visual elements, "
                "including headers, body text, and possibly charts or diagrams.")
    
    def _generate_chart_analysis(self, prompt: str, 
                                images: List[MockImageDocument]) -> str:
        """Generate chart analysis."""
        return ("The chart shows performance metrics across different categories. "
                "Key data points include comparative values between different models "
                "or systems, with scores presented as percentages or numerical values. "
                "The data suggests varying performance levels across the measured dimensions.")
    
    def _generate_diagram_analysis(self, prompt: str, 
                                  images: List[MockImageDocument]) -> str:
        """Generate diagram analysis."""
        return ("The diagram illustrates a system architecture or process flow. "
                "It shows interconnected components with labeled sections describing "
                "different aspects of the system. Key elements include data flow, "
                "processing steps, and result outputs.")
    
    def _generate_table_analysis(self, prompt: str, 
                                images: List[MockImageDocument]) -> str:
        """Generate table analysis."""
        return ("The table presents comparative data across multiple categories. "
                "Rows and columns are organized to show relationships between "
                "different variables or entities. Values appear to be numerical "
                "scores or measurements for evaluation purposes.")
    
    def _generate_text_extraction(self, prompt: str, 
                                 images: List[MockImageDocument]) -> str:
        """Generate text extraction results."""
        return ("Extracted text from image:\n"
                "Title: Document Analysis\n"
                "Content: This document contains structured information with "
                "headers, paragraphs, and data tables. Key sections include "
                "methodology, results, and conclusions.")
    
    def _generate_email_analysis(self, prompt: str, 
                                images: List[MockImageDocument]) -> str:
        """Generate email analysis."""
        return ("Email analysis:\n"
                "Subject: Business Communication\n"
                "Content: The email contains formal business correspondence "
                "with structured information including headers, body text, "
                "and possibly attachments or embedded data.")
    
    def _generate_document_analysis(self, prompt: str, 
                                   images: List[MockImageDocument]) -> str:
        """Generate document analysis."""
        return ("Document structure analysis:\n"
                "Type: Formal document (research paper, report, or presentation)\n"
                "Sections: Multiple organized sections with headers and content\n"
                "Content: Technical or business information with supporting data")
    
    def _generate_receipt_analysis(self, prompt: str, 
                                  images: List[MockImageDocument]) -> str:
        """Generate receipt analysis."""
        return ("Receipt information:\n"
                "Merchant: Business Name\n"
                "Date: Transaction Date\n"
                "Items: Various products or services\n"
                "Total: $XX.XX")
    
    def _generate_form_analysis(self, prompt: str, 
                               images: List[MockImageDocument]) -> str:
        """Generate form analysis."""
        return ("Form structure:\n"
                "Type: Structured input form\n"
                "Fields: Multiple input fields for data collection\n"
                "Layout: Organized sections with labels and input areas")
    
    def _generate_default_response(self, prompt: str, 
                                  images: List[MockImageDocument]) -> str:
        """Generate default response for unmatched patterns."""
        num_images = len(images)
        
        if num_images == 0:
            return "No images were provided for analysis."
        elif num_images == 1:
            return ("Based on the provided image, I can see structured content "
                   "that appears to be a document or visual material with text "
                   "and organizational elements.")
        else:
            return (f"Based on the {num_images} provided images, I can analyze "
                   f"the visual content which appears to contain structured "
                   f"information across multiple documents or views.")
    
    def _add_variation(self, response: str) -> str:
        """Add variation to responses based on temperature."""
        if self.temperature == 0:
            return response
        
        # Simple variations
        variations = [
            response,
            response.replace("appears to be", "seems to be"),
            response.replace("shows", "displays"),
            response.replace("contains", "includes"),
            response.replace("Based on", "Looking at")
        ]
        
        return random.choice(variations)


class MockMultiModalResponse:
    """Mock multi-modal response object."""
    
    def __init__(self, text: str, image_documents: List[MockImageDocument]):
        self.text = text
        self.image_documents = image_documents
        self.metadata = {
            "num_images": len(image_documents),
            "total_image_size": sum(
                len(img.image_data) if img.image_data else 0 
                for img in image_documents
            )
        }
    
    def __str__(self) -> str:
        return self.text
    
    def __repr__(self) -> str:
        return f"MockMultiModalResponse(text='{self.text[:50]}...', images={len(self.image_documents)})"


class MockMultiModalLLMCompletionProgram:
    """Mock completion program for structured output from images."""
    
    def __init__(self, output_cls: Type, image_documents: List[MockImageDocument],
                 prompt_template_str: str, multi_modal_llm: MockAnthropicMultiModal,
                 verbose: bool = False):
        """
        Initialize mock completion program.
        
        Args:
            output_cls: Pydantic model class for structured output
            image_documents: List of image documents
            prompt_template_str: Prompt template
            multi_modal_llm: Multi-modal LLM instance
            verbose: Whether to print verbose output
        """
        self.output_cls = output_cls
        self.image_documents = image_documents
        self.prompt_template = prompt_template_str
        self.llm = multi_modal_llm
        self.verbose = verbose
    
    def __call__(self, **kwargs) -> Any:
        """Execute the completion program."""
        # Generate the response
        response = self.llm.complete(self.prompt_template, self.image_documents)
        
        if self.verbose:
            print(f"> Raw output: {self._generate_mock_json()}")
        
        # Generate mock structured output
        return self._create_mock_output()
    
    def _generate_mock_json(self) -> str:
        """Generate mock JSON output."""
        if hasattr(self.output_cls, '__fields__'):
            # Pydantic model - generate mock data based on fields
            mock_data = {}
            
            # This is a simplified mock - in practice, you'd analyze the schema
            # For now, return a basic example
            return json.dumps({
                "fund": "ARKK",
                "tickers": [
                    {
                        "direction": "Buy",
                        "ticker": "TSLA", 
                        "company": "TESLA INC",
                        "shares_traded": 93664,
                        "percent_of_total_etf": 0.2453
                    }
                ]
            }, indent=2)
        else:
            return '{"result": "mock structured output"}'
    
    def _create_mock_output(self) -> Any:
        """Create mock structured output object."""
        if not PYDANTIC_AVAILABLE or not hasattr(self.output_cls, '__fields__'):
            # Return a simple mock object
            class MockOutput:
                def __str__(self):
                    return "MockOutput(structured data extracted from image)"
            
            return MockOutput()
        
        # For Pydantic models, create instance with mock data
        try:
            # This is a simplified example - in practice, you'd need to 
            # analyze the model schema and generate appropriate mock data
            if hasattr(self.output_cls, 'fund') or 'fund' in str(self.output_cls):
                # Stock ticker list example
                return self.output_cls(
                    fund="ARKK",
                    tickers=[
                        {
                            "direction": "Buy",
                            "ticker": "TSLA",
                            "company": "TESLA INC", 
                            "shares_traded": 93664,
                            "percent_of_total_etf": 0.2453
                        }
                    ]
                )
            else:
                # Generic mock object
                return self.output_cls()
        
        except Exception:
            # Fallback to simple mock
            class MockOutput:
                def __str__(self):
                    return "MockOutput(structured data)"
            
            return MockOutput()
    
    @classmethod
    def from_defaults(cls, output_cls: Type, image_documents: List[MockImageDocument],
                     prompt_template_str: str, multi_modal_llm: MockAnthropicMultiModal,
                     verbose: bool = False):
        """Create program with default settings."""
        return cls(output_cls, image_documents, prompt_template_str, 
                  multi_modal_llm, verbose)


def load_image_urls(urls: List[str]) -> List[MockImageDocument]:
    """
    Load image documents from URLs.
    
    Args:
        urls: List of image URLs
        
    Returns:
        List of mock image documents
    """
    documents = []
    for url in urls:
        doc = MockImageDocument(image_url=url)
        documents.append(doc)
    
    return documents