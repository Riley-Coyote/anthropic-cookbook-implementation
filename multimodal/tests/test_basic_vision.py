"""
Tests for basic vision capabilities.
"""

import pytest
import tempfile
import os
from pathlib import Path
from PIL import Image
import io
import base64
from unittest.mock import Mock, patch

from ..basic_vision import VisionClient, ImageProcessor
from ..utils import EncodingUtils


class TestVisionClient:
    """Test cases for VisionClient."""
    
    @pytest.fixture
    def mock_client(self):
        """Mock Anthropic client for testing."""
        with patch('anthropic.Anthropic') as mock_anthropic:
            mock_response = Mock()
            mock_response.content = [Mock(text="Test response")]
            mock_anthropic.return_value.messages.create.return_value = mock_response
            
            client = VisionClient(api_key="test_key")
            client.client = mock_anthropic.return_value
            return client
    
    @pytest.fixture
    def test_image_path(self):
        """Create a temporary test image."""
        # Create a simple test image
        img = Image.new('RGB', (100, 100), color='red')
        
        # Save to temporary file
        with tempfile.NamedTemporaryFile(suffix='.jpg', delete=False) as f:
            img.save(f, format='JPEG')
            yield f.name
        
        # Cleanup
        os.unlink(f.name)
    
    def test_analyze_image_from_path(self, mock_client, test_image_path):
        """Test analyzing an image from file path."""
        result = mock_client.analyze_image_from_path(test_image_path, "What do you see?")
        
        assert result == "Test response"
        mock_client.client.messages.create.assert_called_once()
    
    def test_describe_image_brief(self, mock_client, test_image_path):
        """Test brief image description."""
        result = mock_client.describe_image(test_image_path, "brief")
        
        assert result == "Test response"
        # Check that the prompt contains "one sentence"
        call_args = mock_client.client.messages.create.call_args
        messages = call_args[1]['messages']
        prompt = messages[0]['content'][1]['text']
        assert "one sentence" in prompt
    
    def test_generate_creative_content_sonnet(self, mock_client, test_image_path):
        """Test generating a sonnet from an image."""
        result = mock_client.generate_creative_content(test_image_path, "sonnet")
        
        assert result == "Test response"
        call_args = mock_client.client.messages.create.call_args
        messages = call_args[1]['messages']
        prompt = messages[0]['content'][1]['text']
        assert "sonnet" in prompt.lower()
    
    @patch('httpx.get')
    def test_analyze_image_from_url(self, mock_get, mock_client):
        """Test analyzing an image from URL."""
        # Mock HTTP response
        mock_response = Mock()
        mock_response.content = b"fake_image_data"
        mock_get.return_value = mock_response
        
        result = mock_client.analyze_image_from_url("https://example.com/image.jpg", "Describe this")
        
        assert result == "Test response"
        mock_get.assert_called_once_with("https://example.com/image.jpg")


class TestImageProcessor:
    """Test cases for ImageProcessor."""
    
    @pytest.fixture
    def mock_processor(self):
        """Mock ImageProcessor for testing."""
        with patch('anthropic.Anthropic') as mock_anthropic:
            mock_response = Mock()
            mock_response.content = [Mock(text="Test analysis")]
            mock_anthropic.return_value.messages.create.return_value = mock_response
            
            processor = ImageProcessor(api_key="test_key")
            processor.vision_client.client = mock_anthropic.return_value
            return processor
    
    @pytest.fixture
    def test_images_dir(self):
        """Create a temporary directory with test images."""
        with tempfile.TemporaryDirectory() as temp_dir:
            # Create test images
            for i in range(3):
                img = Image.new('RGB', (50, 50), color=['red', 'green', 'blue'][i])
                img.save(Path(temp_dir) / f"test_image_{i}.jpg", format='JPEG')
            
            yield temp_dir
    
    def test_analyze_image_collection(self, mock_processor, test_images_dir):
        """Test analyzing a collection of images."""
        result = mock_processor.analyze_image_collection(test_images_dir, "What do you see?")
        
        assert result["total_images"] == 3
        assert result["successful"] == 3
        assert result["failed"] == 0
        assert len(result["results"]) == 3
    
    def test_extract_structured_data_json(self, mock_processor):
        """Test extracting structured data in JSON format."""
        # Create test image
        img = Image.new('RGB', (100, 100), color='blue')
        with tempfile.NamedTemporaryFile(suffix='.jpg', delete=False) as f:
            img.save(f, format='JPEG')
            
            schema = {
                "color": "The dominant color in the image",
                "size": "The approximate size description"
            }
            
            # Mock JSON response
            mock_processor.vision_client.client.messages.create.return_value.content[0].text = '{"color": "blue", "size": "small"}'
            
            result = mock_processor.extract_structured_data(f.name, schema, "json")
            
            assert isinstance(result, dict)
            assert "color" in result
        
        os.unlink(f.name)
    
    def test_validate_image_quality(self, mock_processor):
        """Test image quality validation."""
        # Create test image
        img = Image.new('RGB', (200, 150), color='green')
        with tempfile.NamedTemporaryFile(suffix='.png', delete=False) as f:
            img.save(f, format='PNG')
            
            result = mock_processor.validate_image_quality(f.name)
            
            assert "technical" in result
            assert result["technical"]["valid_format"] is True
            assert result["technical"]["width"] == 200
            assert result["technical"]["height"] == 150
            assert "visual_assessment" in result
        
        os.unlink(f.name)


class TestEncodingUtils:
    """Test cases for EncodingUtils."""
    
    @pytest.fixture
    def test_image_path(self):
        """Create a temporary test image."""
        img = Image.new('RGB', (50, 50), color='yellow')
        with tempfile.NamedTemporaryFile(suffix='.png', delete=False) as f:
            img.save(f, format='PNG')
            yield f.name
        os.unlink(f.name)
    
    def test_encode_image_from_path(self, test_image_path):
        """Test encoding an image from file path."""
        encoded = EncodingUtils.encode_image_from_path(test_image_path)
        
        assert isinstance(encoded, str)
        assert len(encoded) > 0
        
        # Verify it's valid base64
        try:
            decoded = base64.b64decode(encoded)
            assert len(decoded) > 0
        except Exception:
            pytest.fail("Invalid base64 encoding")
    
    def test_get_media_type(self):
        """Test media type detection."""
        assert EncodingUtils.get_media_type("image.jpg") == "image/jpeg"
        assert EncodingUtils.get_media_type("image.png") == "image/png"
        assert EncodingUtils.get_media_type("doc.pdf") == "application/pdf"
        assert EncodingUtils.get_media_type("unknown.xyz") == "application/octet-stream"
    
    def test_create_image_message(self):
        """Test creating image message format."""
        message = EncodingUtils.create_image_message("test_data", "image/jpeg")
        
        expected = {
            "type": "image",
            "source": {
                "type": "base64",
                "media_type": "image/jpeg", 
                "data": "test_data"
            }
        }
        
        assert message == expected
    
    @patch('httpx.get')
    def test_encode_image_from_url(self, mock_get):
        """Test encoding image from URL."""
        # Create fake image data
        img = Image.new('RGB', (10, 10), color='red')
        img_bytes = io.BytesIO()
        img.save(img_bytes, format='JPEG')
        
        mock_response = Mock()
        mock_response.content = img_bytes.getvalue()
        mock_response.raise_for_status.return_value = None
        mock_get.return_value = mock_response
        
        encoded = EncodingUtils.encode_image_from_url("https://example.com/test.jpg")
        
        assert isinstance(encoded, str)
        assert len(encoded) > 0
        mock_get.assert_called_once_with("https://example.com/test.jpg")


if __name__ == "__main__":
    pytest.main([__file__])