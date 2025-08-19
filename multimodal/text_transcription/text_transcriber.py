"""
Text transcription from images and documents using Claude's vision capabilities.
"""

from typing import List, Dict, Any, Union, Optional
from pathlib import Path
import json
from anthropic import Anthropic
from ..utils import EncodingUtils, ImageUtils


class TextTranscriber:
    """
    Advanced text transcription client for extracting text from images and documents.
    
    Based on how_to_transcribe_text.ipynb from the Anthropic Cookbook.
    Supports:
    - Typed text transcription
    - Handwritten text recognition
    - Form processing
    - Structured data extraction
    - Document Q&A
    """
    
    def __init__(self, api_key: Optional[str] = None, model: str = "claude-3-opus-20240229"):
        """
        Initialize the text transcriber.
        
        Args:
            api_key: Anthropic API key
            model: Claude model to use
        """
        self.client = Anthropic(api_key=api_key)
        self.model = model
    
    def transcribe_typed_text(self,
                             image_path: Union[str, Path],
                             text_type: str = "all",
                             preserve_formatting: bool = True) -> str:
        """
        Transcribe typed text from an image.
        
        Args:
            image_path: Path to the image
            text_type: Type of text to transcribe ("all", "code", "titles", "body")
            preserve_formatting: Whether to preserve original formatting
            
        Returns:
            Transcribed text
        """
        prompts = {
            "all": "Transcribe all text in this image. Only output the text and nothing else.",
            "code": "Transcribe the code in this image. Only output the code.",
            "titles": "Transcribe only the titles and headings in this image.",
            "body": "Transcribe the body text in this image, excluding titles and headings."
        }
        
        base_prompt = prompts.get(text_type, prompts["all"])
        
        if preserve_formatting:
            prompt = f"{base_prompt} Preserve the original formatting, spacing, and line breaks."
        else:
            prompt = base_prompt
        
        return self._send_vision_request(image_path, prompt)
    
    def transcribe_handwritten_text(self,
                                   image_path: Union[str, Path],
                                   context_hint: str = None) -> str:
        """
        Transcribe handwritten text from an image.
        
        Args:
            image_path: Path to the image
            context_hint: Optional context about the content (e.g., "school notes", "prescription")
            
        Returns:
            Transcribed handwritten text
        """
        base_prompt = "Transcribe this handwritten text. Only output the text and nothing else."
        
        if context_hint:
            prompt = f"This image contains handwritten {context_hint}. {base_prompt}"
        else:
            prompt = base_prompt
        
        return self._send_vision_request(image_path, prompt)
    
    def transcribe_form(self,
                       image_path: Union[str, Path],
                       output_format: str = "structured") -> Union[str, Dict[str, Any]]:
        """
        Transcribe a form with field names and values.
        
        Args:
            image_path: Path to the form image
            output_format: Output format ("structured", "json", "key_value")
            
        Returns:
            Transcribed form data
        """
        if output_format == "json":
            prompt = """Transcribe this form and output the data as JSON. 
Include both field names and their values. Use this format:
{
  "field_name": "field_value",
  "another_field": "another_value"
}
Only output the JSON and nothing else."""
        
        elif output_format == "key_value":
            prompt = """Transcribe this form as key-value pairs. Format:
Field Name: Field Value
Another Field: Another Value"""
        
        else:  # structured
            prompt = """Transcribe this form exactly as it appears, preserving the structure and layout. 
Include both the field labels and any filled-in values."""
        
        result = self._send_vision_request(image_path, prompt)
        
        if output_format == "json":
            try:
                return json.loads(result)
            except json.JSONDecodeError:
                return {"raw_response": result, "parse_error": "Failed to parse JSON"}
        
        return result
    
    def extract_structured_data(self,
                               image_path: Union[str, Path],
                               data_schema: Dict[str, str],
                               output_format: str = "json") -> Union[Dict[str, Any], str]:
        """
        Extract specific structured data from an image based on a schema.
        
        Args:
            image_path: Path to the image
            data_schema: Dictionary mapping field names to descriptions
            output_format: Output format ("json", "xml", "yaml")
            
        Returns:
            Extracted structured data
        """
        # Build field descriptions
        fields = []
        for field_name, description in data_schema.items():
            fields.append(f"- {field_name}: {description}")
        
        field_list = "\n".join(fields)
        
        prompt = f"""Extract the following information from this image and return it in {output_format.upper()} format:

{field_list}

Only return the {output_format.upper()} data, nothing else."""
        
        result = self._send_vision_request(image_path, prompt)
        
        if output_format == "json":
            try:
                return json.loads(result)
            except json.JSONDecodeError:
                return {"raw_response": result, "parse_error": "Failed to parse JSON"}
        
        return result
    
    def document_qa(self,
                   image_path: Union[str, Path],
                   question: str,
                   context_type: str = None) -> str:
        """
        Ask questions about the content of a document image.
        
        Args:
            image_path: Path to the document image
            question: Question about the document
            context_type: Type of document (e.g., "invoice", "report", "manual")
            
        Returns:
            Answer to the question
        """
        if context_type:
            prompt = f"This is a {context_type}. {question}"
        else:
            prompt = question
        
        return self._send_vision_request(image_path, prompt)
    
    def extract_tables(self,
                      image_path: Union[str, Path],
                      output_format: str = "csv") -> str:
        """
        Extract tables from an image in various formats.
        
        Args:
            image_path: Path to the image containing tables
            output_format: Output format ("csv", "markdown", "json", "html")
            
        Returns:
            Extracted table data
        """
        prompts = {
            "csv": "Extract all tables from this image and convert them to CSV format. Use commas as separators and include headers.",
            "markdown": "Extract all tables from this image and convert them to Markdown table format.",
            "json": "Extract all tables from this image and convert them to JSON format with proper structure.",
            "html": "Extract all tables from this image and convert them to HTML table format."
        }
        
        prompt = prompts.get(output_format, prompts["csv"])
        return self._send_vision_request(image_path, prompt)
    
    def transcribe_multilingual(self,
                               image_path: Union[str, Path],
                               target_language: str = "English",
                               translate: bool = False) -> str:
        """
        Transcribe text in multiple languages.
        
        Args:
            image_path: Path to the image
            target_language: Target language for output
            translate: Whether to translate to target language
            
        Returns:
            Transcribed and optionally translated text
        """
        if translate:
            prompt = f"Transcribe all text in this image and translate it to {target_language}. Provide both the original text and the translation."
        else:
            prompt = f"Transcribe all text in this image. The text may be in multiple languages. Output in {target_language} if the original is in {target_language}, otherwise preserve the original language."
        
        return self._send_vision_request(image_path, prompt)
    
    def extract_key_information(self,
                               image_path: Union[str, Path],
                               document_type: str) -> Dict[str, Any]:
        """
        Extract key information based on document type.
        
        Args:
            image_path: Path to the document image
            document_type: Type of document (receipt, invoice, business_card, id_card, etc.)
            
        Returns:
            Dictionary with extracted key information
        """
        schemas = {
            "receipt": {
                "business_name": "Name of the business",
                "date": "Date of transaction",
                "total_amount": "Total amount paid",
                "items": "List of items purchased",
                "payment_method": "Method of payment used"
            },
            "invoice": {
                "invoice_number": "Invoice number",
                "date": "Invoice date",
                "due_date": "Payment due date",
                "client_name": "Client/customer name",
                "total_amount": "Total amount due",
                "line_items": "List of services/products"
            },
            "business_card": {
                "name": "Person's name",
                "title": "Job title",
                "company": "Company name",
                "phone": "Phone number",
                "email": "Email address",
                "address": "Business address"
            },
            "id_card": {
                "name": "Full name",
                "id_number": "ID number",
                "date_of_birth": "Date of birth",
                "expiry_date": "Expiry date",
                "issuing_authority": "Issuing authority"
            }
        }
        
        schema = schemas.get(document_type)
        if not schema:
            raise ValueError(f"Unsupported document type: {document_type}")
        
        return self.extract_structured_data(image_path, schema, "json")
    
    def transcribe_with_confidence(self,
                                  image_path: Union[str, Path],
                                  text_type: str = "all") -> Dict[str, Any]:
        """
        Transcribe text with confidence assessment.
        
        Args:
            image_path: Path to the image
            text_type: Type of text to transcribe
            
        Returns:
            Dictionary with transcription and confidence assessment
        """
        prompt = f"""Transcribe the {text_type} text in this image. 

After transcription, assess your confidence level for each part:
1. Text that you're very confident about (clear, readable)
2. Text that you're somewhat confident about (slightly unclear)
3. Text that you're unsure about (very unclear, might be wrong)

Format your response as:
<transcription>
[transcribed text here]
</transcription>

<confidence_assessment>
High confidence: [list parts you're very confident about]
Medium confidence: [list parts you're somewhat confident about]  
Low confidence: [list parts you're unsure about]
</confidence_assessment>"""
        
        result = self._send_vision_request(image_path, prompt)
        
        # Parse the structured response
        try:
            transcription_start = result.find("<transcription>") + len("<transcription>")
            transcription_end = result.find("</transcription>")
            transcription = result[transcription_start:transcription_end].strip()
            
            confidence_start = result.find("<confidence_assessment>") + len("<confidence_assessment>")
            confidence_end = result.find("</confidence_assessment>")
            confidence = result[confidence_start:confidence_end].strip()
            
            return {
                "transcription": transcription,
                "confidence_assessment": confidence,
                "raw_response": result
            }
        except:
            return {
                "transcription": result,
                "confidence_assessment": "Unable to parse confidence assessment",
                "raw_response": result
            }
    
    def batch_transcribe(self,
                        image_paths: List[Union[str, Path]],
                        transcription_type: str = "all") -> List[Dict[str, Any]]:
        """
        Transcribe multiple images in batch.
        
        Args:
            image_paths: List of image paths
            transcription_type: Type of transcription to perform
            
        Returns:
            List of transcription results
        """
        results = []
        
        for image_path in image_paths:
            try:
                transcription = self.transcribe_typed_text(image_path, transcription_type)
                results.append({
                    "image_path": str(image_path),
                    "transcription": transcription,
                    "status": "success"
                })
            except Exception as e:
                results.append({
                    "image_path": str(image_path),
                    "error": str(e),
                    "status": "error"
                })
        
        return results
    
    def _send_vision_request(self, image_path: Union[str, Path], prompt: str) -> str:
        """
        Send a vision request to Claude.
        
        Args:
            image_path: Path to the image
            prompt: Text prompt
            
        Returns:
            Claude's response
        """
        image_data = EncodingUtils.encode_image_from_path(image_path)
        media_type = EncodingUtils.get_media_type(image_path)
        
        message_content = [
            EncodingUtils.create_image_message(image_data, media_type),
            {"type": "text", "text": prompt}
        ]
        
        messages = [{
            "role": "user",
            "content": message_content
        }]
        
        response = self.client.messages.create(
            model=self.model,
            max_tokens=4096,
            messages=messages
        )
        
        return response.content[0].text