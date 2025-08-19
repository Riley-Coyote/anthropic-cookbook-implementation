"""
Tests for text transcription capabilities.
"""

import pytest
import tempfile
import os
import json
from PIL import Image, ImageDraw, ImageFont
from unittest.mock import Mock, patch

from ..text_transcription import TextTranscriber


class TestTextTranscriber:
    """Test cases for TextTranscriber."""
    
    @pytest.fixture
    def mock_transcriber(self):
        """Mock TextTranscriber for testing."""
        with patch('anthropic.Anthropic') as mock_anthropic:
            mock_response = Mock()
            mock_response.content = [Mock(text="Transcribed text")]
            mock_anthropic.return_value.messages.create.return_value = mock_response
            
            transcriber = TextTranscriber(api_key="test_key")
            transcriber.client = mock_anthropic.return_value
            return transcriber
    
    @pytest.fixture
    def text_image_path(self):
        """Create a temporary image with text."""
        # Create image with text
        img = Image.new('RGB', (300, 100), color='white')
        draw = ImageDraw.Draw(img)
        
        # Use default font
        try:
            # Try to use a better font if available
            font = ImageFont.load_default()
        except:
            font = None
        
        draw.text((10, 10), "Hello World\nTest Text", fill='black', font=font)
        
        with tempfile.NamedTemporaryFile(suffix='.png', delete=False) as f:
            img.save(f, format='PNG')
            yield f.name
        
        os.unlink(f.name)
    
    def test_transcribe_typed_text_all(self, mock_transcriber, text_image_path):
        """Test transcribing all typed text."""
        result = mock_transcriber.transcribe_typed_text(text_image_path, "all")
        
        assert result == "Transcribed text"
        
        # Check that the correct prompt was used
        call_args = mock_transcriber.client.messages.create.call_args
        messages = call_args[1]['messages']
        prompt = messages[0]['content'][1]['text']
        assert "Transcribe all text" in prompt
    
    def test_transcribe_typed_text_code_only(self, mock_transcriber, text_image_path):
        """Test transcribing only code."""
        result = mock_transcriber.transcribe_typed_text(text_image_path, "code", preserve_formatting=False)
        
        assert result == "Transcribed text"
        
        call_args = mock_transcriber.client.messages.create.call_args
        messages = call_args[1]['messages']
        prompt = messages[0]['content'][1]['text']
        assert "code" in prompt.lower()
        assert "formatting" not in prompt
    
    def test_transcribe_handwritten_text_with_context(self, mock_transcriber, text_image_path):
        """Test transcribing handwritten text with context."""
        result = mock_transcriber.transcribe_handwritten_text(text_image_path, "school notes")
        
        assert result == "Transcribed text"
        
        call_args = mock_transcriber.client.messages.create.call_args
        messages = call_args[1]['messages']
        prompt = messages[0]['content'][1]['text']
        assert "school notes" in prompt
        assert "handwritten" in prompt
    
    def test_transcribe_form_json_format(self, mock_transcriber, text_image_path):
        """Test transcribing form in JSON format."""
        # Mock JSON response
        json_response = '{"name": "John Doe", "age": "30"}'
        mock_transcriber.client.messages.create.return_value.content[0].text = json_response
        
        result = mock_transcriber.transcribe_form(text_image_path, "json")
        
        assert isinstance(result, dict)
        assert result["name"] == "John Doe"
        assert result["age"] == "30"
    
    def test_transcribe_form_invalid_json(self, mock_transcriber, text_image_path):
        """Test handling invalid JSON response."""
        # Mock invalid JSON response
        mock_transcriber.client.messages.create.return_value.content[0].text = "Invalid JSON response"
        
        result = mock_transcriber.transcribe_form(text_image_path, "json")
        
        assert isinstance(result, dict)
        assert "raw_response" in result
        assert "parse_error" in result
        assert result["raw_response"] == "Invalid JSON response"
    
    def test_extract_structured_data(self, mock_transcriber, text_image_path):
        """Test extracting structured data with schema."""
        schema = {
            "title": "The title of the document",
            "date": "The date mentioned in the document",
            "amount": "Any monetary amount"
        }
        
        json_response = '{"title": "Invoice", "date": "2023-01-01", "amount": "$100"}'
        mock_transcriber.client.messages.create.return_value.content[0].text = json_response
        
        result = mock_transcriber.extract_structured_data(text_image_path, schema, "json")
        
        assert isinstance(result, dict)
        assert result["title"] == "Invoice"
        assert result["date"] == "2023-01-01"
        assert result["amount"] == "$100"
    
    def test_document_qa(self, mock_transcriber, text_image_path):
        """Test document Q&A functionality."""
        question = "What is the total amount?"
        result = mock_transcriber.document_qa(text_image_path, question, "invoice")
        
        assert result == "Transcribed text"
        
        call_args = mock_transcriber.client.messages.create.call_args
        messages = call_args[1]['messages']
        prompt = messages[0]['content'][1]['text']
        assert "invoice" in prompt
        assert question in prompt
    
    def test_extract_tables_csv(self, mock_transcriber, text_image_path):
        """Test extracting tables in CSV format."""
        result = mock_transcriber.extract_tables(text_image_path, "csv")
        
        assert result == "Transcribed text"
        
        call_args = mock_transcriber.client.messages.create.call_args
        messages = call_args[1]['messages']
        prompt = messages[0]['content'][1]['text']
        assert "CSV" in prompt
        assert "tables" in prompt.lower()
    
    def test_transcribe_multilingual_with_translation(self, mock_transcriber, text_image_path):
        """Test multilingual transcription with translation."""
        result = mock_transcriber.transcribe_multilingual(
            text_image_path, 
            target_language="Spanish", 
            translate=True
        )
        
        assert result == "Transcribed text"
        
        call_args = mock_transcriber.client.messages.create.call_args
        messages = call_args[1]['messages']
        prompt = messages[0]['content'][1]['text']
        assert "Spanish" in prompt
        assert "translate" in prompt.lower()
    
    def test_extract_key_information_receipt(self, mock_transcriber, text_image_path):
        """Test extracting key information from receipt."""
        json_response = '''{
            "business_name": "Coffee Shop",
            "date": "2023-01-01", 
            "total_amount": "$15.50",
            "items": ["Coffee", "Muffin"],
            "payment_method": "Credit Card"
        }'''
        mock_transcriber.client.messages.create.return_value.content[0].text = json_response
        
        result = mock_transcriber.extract_key_information(text_image_path, "receipt")
        
        assert isinstance(result, dict)
        assert result["business_name"] == "Coffee Shop"
        assert result["total_amount"] == "$15.50"
    
    def test_extract_key_information_unsupported_type(self, mock_transcriber, text_image_path):
        """Test error handling for unsupported document type."""
        with pytest.raises(ValueError, match="Unsupported document type"):
            mock_transcriber.extract_key_information(text_image_path, "unsupported_type")
    
    def test_transcribe_with_confidence(self, mock_transcriber, text_image_path):
        """Test transcription with confidence assessment."""
        structured_response = """<transcription>
Sample transcribed text here
</transcription>

<confidence_assessment>
High confidence: Sample text
Medium confidence: Some unclear parts
Low confidence: Very blurry sections
</confidence_assessment>"""
        
        mock_transcriber.client.messages.create.return_value.content[0].text = structured_response
        
        result = mock_transcriber.transcribe_with_confidence(text_image_path)
        
        assert isinstance(result, dict)
        assert "transcription" in result
        assert "confidence_assessment" in result
        assert "Sample transcribed text here" in result["transcription"]
        assert "High confidence" in result["confidence_assessment"]
    
    def test_transcribe_with_confidence_parse_error(self, mock_transcriber, text_image_path):
        """Test handling parse error in confidence assessment."""
        # Response without proper structure
        unstructured_response = "Just plain transcription text"
        mock_transcriber.client.messages.create.return_value.content[0].text = unstructured_response
        
        result = mock_transcriber.transcribe_with_confidence(text_image_path)
        
        assert isinstance(result, dict)
        assert result["transcription"] == unstructured_response
        assert "Unable to parse" in result["confidence_assessment"]
    
    def test_batch_transcribe(self, mock_transcriber):
        """Test batch transcription of multiple images."""
        # Create multiple test images
        image_paths = []
        for i in range(3):
            img = Image.new('RGB', (100, 50), color=['red', 'green', 'blue'][i])
            with tempfile.NamedTemporaryFile(suffix='.png', delete=False) as f:
                img.save(f, format='PNG')
                image_paths.append(f.name)
        
        try:
            results = mock_transcriber.batch_transcribe(image_paths, "all")
            
            assert len(results) == 3
            for result in results:
                assert result["status"] == "success"
                assert "transcription" in result
                assert "image_path" in result
        finally:
            # Cleanup
            for path in image_paths:
                os.unlink(path)


if __name__ == "__main__":
    pytest.main([__file__])