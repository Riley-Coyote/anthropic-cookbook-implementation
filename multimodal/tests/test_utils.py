"""
Tests for utility functions.
"""

import pytest
import tempfile
import os
from pathlib import Path
from PIL import Image
import fitz  # PyMuPDF
import io
from unittest.mock import Mock, patch

from ..utils import ImageUtils, EncodingUtils


class TestImageUtils:
    """Test cases for ImageUtils."""
    
    @pytest.fixture
    def test_image(self):
        """Create a test PIL Image."""
        return Image.new('RGB', (200, 150), color='blue')
    
    @pytest.fixture
    def test_image_path(self):
        """Create a temporary test image file."""
        img = Image.new('RGB', (100, 100), color='red')
        with tempfile.NamedTemporaryFile(suffix='.jpg', delete=False) as f:
            img.save(f, format='JPEG')
            yield f.name
        os.unlink(f.name)
    
    @pytest.fixture
    def test_pdf_path(self):
        """Create a temporary test PDF file."""
        # Create a simple PDF with PyMuPDF
        doc = fitz.open()
        page = doc.new_page()
        page.insert_text((50, 50), "Test PDF Content", fontsize=12)
        
        with tempfile.NamedTemporaryFile(suffix='.pdf', delete=False) as f:
            doc.save(f.name)
            doc.close()
            yield f.name
        
        os.unlink(f.name)
    
    def test_resize_image_no_resize_needed(self, test_image):
        """Test resizing when image is already smaller than max size."""
        resized = ImageUtils.resize_image(test_image, (300, 300))
        
        # Should be the same size since original is smaller
        assert resized.size == (200, 150)
    
    def test_resize_image_resize_needed(self, test_image):
        """Test resizing when image exceeds max size."""
        resized = ImageUtils.resize_image(test_image, (100, 100))
        
        # Should be resized while maintaining aspect ratio
        assert resized.size[0] <= 100
        assert resized.size[1] <= 100
        # Check aspect ratio is maintained (approximately)
        original_ratio = test_image.size[0] / test_image.size[1]
        resized_ratio = resized.size[0] / resized.size[1]
        assert abs(original_ratio - resized_ratio) < 0.01
    
    def test_optimize_image_quality(self, test_image):
        """Test image quality optimization."""
        optimized_bytes = ImageUtils.optimize_image_quality(test_image, quality=80)
        
        assert isinstance(optimized_bytes, bytes)
        assert len(optimized_bytes) > 0
        
        # Verify it's a valid JPEG
        img_from_bytes = Image.open(io.BytesIO(optimized_bytes))
        assert img_from_bytes.format == 'JPEG'
    
    def test_load_image(self, test_image_path):
        """Test loading an image from file path."""
        loaded_image = ImageUtils.load_image(test_image_path)
        
        assert isinstance(loaded_image, Image.Image)
        assert loaded_image.size == (100, 100)
    
    def test_validate_image_format_valid(self, test_image_path):
        """Test validating a valid image format."""
        is_valid = ImageUtils.validate_image_format(test_image_path)
        assert is_valid is True
    
    def test_validate_image_format_invalid(self):
        """Test validating an invalid image format."""
        # Create a text file with image extension
        with tempfile.NamedTemporaryFile(suffix='.jpg', mode='w', delete=False) as f:
            f.write("This is not an image")
            invalid_path = f.name
        
        try:
            is_valid = ImageUtils.validate_image_format(invalid_path)
            assert is_valid is False
        finally:
            os.unlink(invalid_path)
    
    def test_get_image_dimensions(self, test_image_path):
        """Test getting image dimensions."""
        width, height = ImageUtils.get_image_dimensions(test_image_path)
        
        assert width == 100
        assert height == 100
    
    def test_create_thumbnail(self, test_image_path):
        """Test creating image thumbnail."""
        thumbnail = ImageUtils.create_thumbnail(test_image_path, (50, 50))
        
        assert isinstance(thumbnail, Image.Image)
        assert thumbnail.size[0] <= 50
        assert thumbnail.size[1] <= 50
    
    def test_pdf_to_images(self, test_pdf_path):
        """Test converting PDF to images."""
        images = ImageUtils.pdf_to_images(test_pdf_path, quality=75, max_size=(200, 200))
        
        assert isinstance(images, list)
        assert len(images) >= 1  # At least one page
        
        for img in images:
            assert isinstance(img, Image.Image)
            assert img.size[0] <= 200
            assert img.size[1] <= 200
    
    def test_pdf_to_base64_images(self, test_pdf_path):
        """Test converting PDF to base64 images."""
        base64_images = ImageUtils.pdf_to_base64_images(test_pdf_path)
        
        assert isinstance(base64_images, list)
        assert len(base64_images) >= 1
        
        for b64_img in base64_images:
            assert isinstance(b64_img, str)
            assert len(b64_img) > 0
            # Verify it's valid base64
            import base64
            try:
                decoded = base64.b64decode(b64_img)
                assert len(decoded) > 0
            except Exception:
                pytest.fail("Invalid base64 encoding")


class TestEncodingUtils:
    """Test cases for EncodingUtils."""
    
    @pytest.fixture
    def test_image_path(self):
        """Create a temporary test image file."""
        img = Image.new('RGB', (50, 50), color='green')
        with tempfile.NamedTemporaryFile(suffix='.png', delete=False) as f:
            img.save(f, format='PNG')
            yield f.name
        os.unlink(f.name)
    
    def test_encode_image_from_path(self, test_image_path):
        """Test encoding image from file path."""
        encoded = EncodingUtils.encode_image_from_path(test_image_path)
        
        assert isinstance(encoded, str)
        assert len(encoded) > 0
        
        # Verify it's valid base64
        import base64
        try:
            decoded = base64.b64decode(encoded)
            assert len(decoded) > 0
        except Exception:
            pytest.fail("Invalid base64 encoding")
    
    def test_encode_image_from_bytes(self):
        """Test encoding image from bytes."""
        # Create image bytes
        img = Image.new('RGB', (20, 20), color='yellow')
        img_bytes = io.BytesIO()
        img.save(img_bytes, format='PNG')
        
        encoded = EncodingUtils.encode_image_from_bytes(img_bytes.getvalue())
        
        assert isinstance(encoded, str)
        assert len(encoded) > 0
    
    @patch('httpx.get')
    def test_encode_image_from_url_success(self, mock_get):
        """Test encoding image from URL - success case."""
        # Mock successful HTTP response
        img = Image.new('RGB', (30, 30), color='purple')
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
    
    @patch('httpx.get')
    def test_encode_image_from_url_failure(self, mock_get):
        """Test encoding image from URL - failure case."""
        # Mock HTTP error
        mock_response = Mock()
        mock_response.raise_for_status.side_effect = Exception("HTTP Error")
        mock_get.return_value = mock_response
        
        with pytest.raises(Exception):
            EncodingUtils.encode_image_from_url("https://example.com/nonexistent.jpg")
    
    def test_get_media_type_known_extensions(self):
        """Test media type detection for known extensions."""
        test_cases = [
            ("image.jpg", "image/jpeg"),
            ("image.jpeg", "image/jpeg"),
            ("image.png", "image/png"),
            ("image.gif", "image/gif"),
            ("image.bmp", "image/bmp"),
            ("image.webp", "image/webp"),
            ("document.pdf", "application/pdf")
        ]
        
        for filename, expected_type in test_cases:
            assert EncodingUtils.get_media_type(filename) == expected_type
    
    def test_get_media_type_unknown_extension(self):
        """Test media type detection for unknown extension."""
        media_type = EncodingUtils.get_media_type("file.unknown")
        assert media_type == "application/octet-stream"
    
    def test_get_media_type_case_insensitive(self):
        """Test media type detection is case insensitive."""
        assert EncodingUtils.get_media_type("IMAGE.JPG") == "image/jpeg"
        assert EncodingUtils.get_media_type("Image.PNG") == "image/png"
    
    def test_create_image_message(self):
        """Test creating properly formatted image message."""
        message = EncodingUtils.create_image_message("test_base64_data", "image/png")
        
        expected = {
            "type": "image",
            "source": {
                "type": "base64",
                "media_type": "image/png",
                "data": "test_base64_data"
            }
        }
        
        assert message == expected
    
    def test_create_document_message(self):
        """Test creating properly formatted document message."""
        message = EncodingUtils.create_document_message("test_pdf_data", "application/pdf")
        
        expected = {
            "type": "document",
            "source": {
                "type": "base64",
                "media_type": "application/pdf",
                "data": "test_pdf_data"
            }
        }
        
        assert message == expected
    
    def test_encode_pdf_from_path(self):
        """Test encoding PDF from file path."""
        # Create a simple PDF
        doc = fitz.open()
        page = doc.new_page()
        page.insert_text((50, 50), "Test PDF", fontsize=12)
        
        with tempfile.NamedTemporaryFile(suffix='.pdf', delete=False) as f:
            doc.save(f.name)
            doc.close()
            
            try:
                encoded = EncodingUtils.encode_pdf_from_path(f.name)
                
                assert isinstance(encoded, str)
                assert len(encoded) > 0
                
                # Verify it's valid base64
                import base64
                try:
                    decoded = base64.b64decode(encoded)
                    assert len(decoded) > 0
                except Exception:
                    pytest.fail("Invalid base64 encoding")
            finally:
                os.unlink(f.name)


if __name__ == "__main__":
    pytest.main([__file__])