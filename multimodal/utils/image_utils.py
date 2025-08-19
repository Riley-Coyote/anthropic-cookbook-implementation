"""
Image processing utilities.
"""

from typing import List, Tuple, Union, Optional
from pathlib import Path
import io
from PIL import Image
import fitz  # PyMuPDF


class ImageUtils:
    """Utilities for image processing and manipulation."""
    
    @staticmethod
    def resize_image(image: Image.Image, max_size: Tuple[int, int] = (1024, 1024)) -> Image.Image:
        """
        Resize an image while maintaining aspect ratio.
        
        Args:
            image: PIL Image object
            max_size: Maximum dimensions (width, height)
            
        Returns:
            Resized PIL Image
        """
        if image.size[0] > max_size[0] or image.size[1] > max_size[1]:
            image.thumbnail(max_size, Image.Resampling.LANCZOS)
        return image
    
    @staticmethod
    def optimize_image_quality(image: Image.Image, quality: int = 85) -> bytes:
        """
        Optimize image quality and return as bytes.
        
        Args:
            image: PIL Image object
            quality: JPEG quality (1-100)
            
        Returns:
            Optimized image bytes
        """
        output = io.BytesIO()
        image.save(output, format='JPEG', optimize=True, quality=quality)
        return output.getvalue()
    
    @staticmethod
    def pdf_to_images(pdf_path: Union[str, Path], 
                     quality: int = 75, 
                     max_size: Tuple[int, int] = (1024, 1024),
                     dpi: int = 300) -> List[Image.Image]:
        """
        Convert PDF pages to PIL Images.
        
        Args:
            pdf_path: Path to PDF file
            quality: Image quality (1-100)
            max_size: Maximum image dimensions
            dpi: DPI for rendering
            
        Returns:
            List of PIL Images, one per page
        """
        doc = fitz.open(pdf_path)
        images = []
        
        for page_num in range(doc.page_count):
            page = doc.load_page(page_num)
            # Convert DPI to matrix scale
            scale = dpi / 72.0
            pix = page.get_pixmap(matrix=fitz.Matrix(scale, scale))
            
            # Convert to PIL Image
            image = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
            
            # Resize if needed
            image = ImageUtils.resize_image(image, max_size)
            images.append(image)
        
        doc.close()
        return images
    
    @staticmethod
    def pdf_to_base64_images(pdf_path: Union[str, Path],
                           quality: int = 75,
                           max_size: Tuple[int, int] = (1024, 1024),
                           dpi: int = 300) -> List[str]:
        """
        Convert PDF pages to base64 encoded images.
        
        Args:
            pdf_path: Path to PDF file
            quality: Image quality (1-100)
            max_size: Maximum image dimensions
            dpi: DPI for rendering
            
        Returns:
            List of base64 encoded PNG strings
        """
        import base64
        
        images = ImageUtils.pdf_to_images(pdf_path, quality, max_size, dpi)
        base64_images = []
        
        for image in images:
            image_data = io.BytesIO()
            image.save(image_data, format='PNG', optimize=True, quality=quality)
            image_data.seek(0)
            base64_encoded = base64.b64encode(image_data.getvalue()).decode('utf-8')
            base64_images.append(base64_encoded)
            
        return base64_images
    
    @staticmethod
    def load_image(image_path: Union[str, Path]) -> Image.Image:
        """
        Load an image from file path.
        
        Args:
            image_path: Path to image file
            
        Returns:
            PIL Image object
        """
        return Image.open(image_path)
    
    @staticmethod
    def validate_image_format(image_path: Union[str, Path]) -> bool:
        """
        Validate that the file is a supported image format.
        
        Args:
            image_path: Path to image file
            
        Returns:
            True if valid image format, False otherwise
        """
        try:
            with Image.open(image_path) as img:
                img.verify()
            return True
        except Exception:
            return False
    
    @staticmethod
    def get_image_dimensions(image_path: Union[str, Path]) -> Tuple[int, int]:
        """
        Get image dimensions without loading the full image.
        
        Args:
            image_path: Path to image file
            
        Returns:
            Tuple of (width, height)
        """
        with Image.open(image_path) as img:
            return img.size
    
    @staticmethod
    def create_thumbnail(image_path: Union[str, Path], 
                        size: Tuple[int, int] = (128, 128)) -> Image.Image:
        """
        Create a thumbnail of an image.
        
        Args:
            image_path: Path to image file
            size: Thumbnail size (width, height)
            
        Returns:
            Thumbnail PIL Image
        """
        image = Image.open(image_path)
        image.thumbnail(size, Image.Resampling.LANCZOS)
        return image