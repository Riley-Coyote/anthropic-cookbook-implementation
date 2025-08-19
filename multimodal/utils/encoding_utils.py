"""
Encoding utilities for image and document processing.
"""

import base64
from typing import Union, BinaryIO
from pathlib import Path
import httpx


class EncodingUtils:
    """Utilities for encoding images and documents for Claude API."""
    
    @staticmethod
    def encode_image_from_path(image_path: Union[str, Path]) -> str:
        """
        Encode an image file to base64.
        
        Args:
            image_path: Path to the image file
            
        Returns:
            Base64 encoded string
        """
        with open(image_path, "rb") as image_file:
            binary_data = image_file.read()
            base_64_encoded_data = base64.b64encode(binary_data)
            return base_64_encoded_data.decode('utf-8')
    
    @staticmethod
    def encode_image_from_url(image_url: str) -> str:
        """
        Download and encode an image from a URL.
        
        Args:
            image_url: URL of the image
            
        Returns:
            Base64 encoded string
        """
        response = httpx.get(image_url)
        response.raise_for_status()
        return base64.b64encode(response.content).decode("utf-8")
    
    @staticmethod
    def encode_image_from_bytes(image_bytes: bytes) -> str:
        """
        Encode image bytes to base64.
        
        Args:
            image_bytes: Raw image bytes
            
        Returns:
            Base64 encoded string
        """
        return base64.b64encode(image_bytes).decode('utf-8')
    
    @staticmethod
    def encode_pdf_from_path(pdf_path: Union[str, Path]) -> str:
        """
        Encode a PDF file to base64.
        
        Args:
            pdf_path: Path to the PDF file
            
        Returns:
            Base64 encoded string
        """
        with open(pdf_path, "rb") as pdf_file:
            binary_data = pdf_file.read()
            return base64.b64encode(binary_data).decode('utf-8')
    
    @staticmethod
    def get_media_type(file_path: Union[str, Path]) -> str:
        """
        Determine the media type based on file extension.
        
        Args:
            file_path: Path to the file
            
        Returns:
            Media type string (e.g., "image/jpeg", "application/pdf")
        """
        path = Path(file_path)
        extension = path.suffix.lower()
        
        media_types = {
            '.jpg': 'image/jpeg',
            '.jpeg': 'image/jpeg',
            '.png': 'image/png',
            '.gif': 'image/gif',
            '.bmp': 'image/bmp',
            '.webp': 'image/webp',
            '.pdf': 'application/pdf'
        }
        
        return media_types.get(extension, 'application/octet-stream')
    
    @staticmethod
    def create_image_message(image_data: str, media_type: str) -> dict:
        """
        Create a properly formatted image message for Claude API.
        
        Args:
            image_data: Base64 encoded image data
            media_type: Media type (e.g., "image/jpeg")
            
        Returns:
            Formatted image message dict
        """
        return {
            "type": "image",
            "source": {
                "type": "base64",
                "media_type": media_type,
                "data": image_data
            }
        }
    
    @staticmethod
    def create_document_message(document_data: str, media_type: str) -> dict:
        """
        Create a properly formatted document message for Claude API.
        
        Args:
            document_data: Base64 encoded document data
            media_type: Media type (e.g., "application/pdf")
            
        Returns:
            Formatted document message dict
        """
        return {
            "type": "document",
            "source": {
                "type": "base64",
                "media_type": media_type,
                "data": document_data
            }
        }