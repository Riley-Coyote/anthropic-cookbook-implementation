"""
Image processing pipeline for basic vision tasks.
"""

from typing import List, Dict, Any, Union, Optional, Tuple
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
from ..utils import ImageUtils, EncodingUtils
from .vision_client import VisionClient


class ImageProcessor:
    """
    High-level image processing pipeline using Claude's vision capabilities.
    """
    
    def __init__(self, api_key: Optional[str] = None, model: str = "claude-3-opus-20240229"):
        """
        Initialize the image processor.
        
        Args:
            api_key: Anthropic API key
            model: Claude model to use
        """
        self.vision_client = VisionClient(api_key, model)
    
    def process_image_batch(self,
                           image_paths: List[Union[str, Path]],
                           prompt: str,
                           max_workers: int = 3) -> List[Dict[str, Any]]:
        """
        Process multiple images in parallel.
        
        Args:
            image_paths: List of image file paths
            prompt: Prompt to apply to each image
            max_workers: Maximum number of concurrent workers
            
        Returns:
            List of results with image path and analysis
        """
        results = []
        
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            # Submit all tasks
            future_to_path = {
                executor.submit(
                    self.vision_client.analyze_image_from_path, 
                    image_path, 
                    prompt
                ): image_path 
                for image_path in image_paths
            }
            
            # Collect results as they complete
            for future in as_completed(future_to_path):
                image_path = future_to_path[future]
                try:
                    result = future.result()
                    results.append({
                        "image_path": str(image_path),
                        "analysis": result,
                        "status": "success"
                    })
                except Exception as exc:
                    results.append({
                        "image_path": str(image_path),
                        "error": str(exc),
                        "status": "error"
                    })
        
        return results
    
    def analyze_image_collection(self,
                                image_directory: Union[str, Path],
                                prompt: str,
                                file_patterns: List[str] = None) -> Dict[str, Any]:
        """
        Analyze all images in a directory.
        
        Args:
            image_directory: Directory containing images
            prompt: Prompt to apply to each image
            file_patterns: List of file patterns to match (default: common image types)
            
        Returns:
            Dictionary with summary and individual results
        """
        if file_patterns is None:
            file_patterns = ["*.jpg", "*.jpeg", "*.png", "*.gif", "*.bmp"]
        
        directory = Path(image_directory)
        image_paths = []
        
        for pattern in file_patterns:
            image_paths.extend(directory.glob(pattern))
        
        if not image_paths:
            return {
                "summary": "No images found in directory",
                "total_images": 0,
                "results": []
            }
        
        # Process images
        results = self.process_image_batch(image_paths, prompt)
        
        # Generate summary
        successful = [r for r in results if r["status"] == "success"]
        failed = [r for r in results if r["status"] == "error"]
        
        return {
            "summary": f"Processed {len(image_paths)} images. {len(successful)} successful, {len(failed)} failed.",
            "total_images": len(image_paths),
            "successful": len(successful),
            "failed": len(failed),
            "results": results
        }
    
    def extract_structured_data(self,
                               image_path: Union[str, Path],
                               schema: Dict[str, str],
                               output_format: str = "json") -> Union[Dict[str, Any], str]:
        """
        Extract structured data from an image based on a schema.
        
        Args:
            image_path: Path to the image
            schema: Dictionary describing the data to extract
            output_format: Output format ("json" or "xml")
            
        Returns:
            Extracted structured data
        """
        # Build prompt based on schema
        fields = []
        for field, description in schema.items():
            fields.append(f"- {field}: {description}")
        
        prompt = f"""
        Extract the following information from this image and return it in {output_format.upper()} format:
        
        {chr(10).join(fields)}
        
        Only return the {output_format.upper()} data, nothing else.
        """
        
        result = self.vision_client.analyze_image_from_path(image_path, prompt)
        
        if output_format == "json":
            try:
                return json.loads(result)
            except json.JSONDecodeError:
                # If JSON parsing fails, return raw text
                return {"raw_response": result}
        
        return result
    
    def compare_images(self,
                      image_paths: List[Union[str, Path]],
                      comparison_criteria: str = None) -> str:
        """
        Compare multiple images and identify similarities/differences.
        
        Args:
            image_paths: List of image paths to compare
            comparison_criteria: Specific criteria for comparison
            
        Returns:
            Comparison analysis
        """
        if len(image_paths) < 2:
            raise ValueError("At least 2 images are required for comparison")
        
        base_prompt = "Compare these images and identify their similarities and differences."
        
        if comparison_criteria:
            prompt = f"{base_prompt} Focus specifically on: {comparison_criteria}"
        else:
            prompt = base_prompt
        
        return self.vision_client.analyze_multiple_images(image_paths, prompt)
    
    def identify_objects(self, image_path: Union[str, Path]) -> str:
        """
        Identify and list objects in an image.
        
        Args:
            image_path: Path to the image
            
        Returns:
            List of identified objects
        """
        prompt = """
        Identify and list all objects visible in this image. 
        For each object, provide:
        1. The object name
        2. Its approximate location in the image
        3. Any notable characteristics
        
        Format your response as a numbered list.
        """
        
        return self.vision_client.analyze_image_from_path(image_path, prompt)
    
    def analyze_composition(self, image_path: Union[str, Path]) -> str:
        """
        Analyze the visual composition of an image.
        
        Args:
            image_path: Path to the image
            
        Returns:
            Composition analysis
        """
        prompt = """
        Analyze the visual composition of this image. Include:
        1. Color palette and color harmony
        2. Rule of thirds and focal points
        3. Lighting and shadows
        4. Texture and patterns
        5. Balance and symmetry
        6. Overall mood and aesthetic
        """
        
        return self.vision_client.analyze_image_from_path(image_path, prompt)
    
    def validate_image_quality(self, image_path: Union[str, Path]) -> Dict[str, Any]:
        """
        Validate image quality and provide recommendations.
        
        Args:
            image_path: Path to the image
            
        Returns:
            Quality assessment and recommendations
        """
        # Technical validation
        try:
            dimensions = ImageUtils.get_image_dimensions(image_path)
            is_valid = ImageUtils.validate_image_format(image_path)
            
            # Visual quality assessment
            prompt = """
            Assess the quality of this image and provide ratings (1-10) for:
            1. Overall clarity and sharpness
            2. Color accuracy and saturation
            3. Exposure (not too dark or bright)
            4. Composition quality
            5. Any visible artifacts or issues
            
            Also provide specific recommendations for improvement.
            """
            
            visual_assessment = self.vision_client.analyze_image_from_path(image_path, prompt)
            
            return {
                "technical": {
                    "valid_format": is_valid,
                    "dimensions": dimensions,
                    "width": dimensions[0],
                    "height": dimensions[1],
                    "aspect_ratio": round(dimensions[0] / dimensions[1], 2)
                },
                "visual_assessment": visual_assessment
            }
            
        except Exception as e:
            return {
                "error": f"Failed to validate image: {str(e)}",
                "technical": {"valid_format": False}
            }