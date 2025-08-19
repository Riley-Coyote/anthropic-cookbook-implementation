"""
Basic vision client for Claude API interactions.
"""

from typing import List, Dict, Any, Union, Optional
from pathlib import Path
from anthropic import Anthropic
from ..utils import EncodingUtils


class VisionClient:
    """
    Basic client for interacting with Claude's vision capabilities.
    
    Based on getting_started_with_vision.ipynb from the Anthropic Cookbook.
    """
    
    def __init__(self, api_key: Optional[str] = None, model: str = "claude-3-opus-20240229"):
        """
        Initialize the vision client.
        
        Args:
            api_key: Anthropic API key (uses environment variable if None)
            model: Claude model to use
        """
        self.client = Anthropic(api_key=api_key)
        self.model = model
    
    def analyze_image_from_path(self, 
                               image_path: Union[str, Path], 
                               prompt: str,
                               max_tokens: int = 2048) -> str:
        """
        Analyze an image from a file path.
        
        Args:
            image_path: Path to the image file
            prompt: Text prompt to ask about the image
            max_tokens: Maximum tokens in response
            
        Returns:
            Claude's analysis of the image
        """
        # Encode the image
        image_data = EncodingUtils.encode_image_from_path(image_path)
        media_type = EncodingUtils.get_media_type(image_path)
        
        # Create the message
        message_content = [
            EncodingUtils.create_image_message(image_data, media_type),
            {"type": "text", "text": prompt}
        ]
        
        return self._send_message(message_content, max_tokens)
    
    def analyze_image_from_url(self,
                              image_url: str,
                              prompt: str,
                              max_tokens: int = 2048) -> str:
        """
        Analyze an image from a URL.
        
        Args:
            image_url: URL of the image
            prompt: Text prompt to ask about the image
            max_tokens: Maximum tokens in response
            
        Returns:
            Claude's analysis of the image
        """
        # Download and encode the image
        image_data = EncodingUtils.encode_image_from_url(image_url)
        
        # Create the message (assume JPEG for URLs)
        message_content = [
            EncodingUtils.create_image_message(image_data, "image/jpeg"),
            {"type": "text", "text": prompt}
        ]
        
        return self._send_message(message_content, max_tokens)
    
    def analyze_multiple_images(self,
                               image_paths: List[Union[str, Path]],
                               prompt: str,
                               max_tokens: int = 2048) -> str:
        """
        Analyze multiple images together.
        
        Args:
            image_paths: List of paths to image files
            prompt: Text prompt to ask about the images
            max_tokens: Maximum tokens in response
            
        Returns:
            Claude's analysis of the images
        """
        message_content = []
        
        # Add all images to the message
        for image_path in image_paths:
            image_data = EncodingUtils.encode_image_from_path(image_path)
            media_type = EncodingUtils.get_media_type(image_path)
            message_content.append(
                EncodingUtils.create_image_message(image_data, media_type)
            )
        
        # Add the text prompt
        message_content.append({"type": "text", "text": prompt})
        
        return self._send_message(message_content, max_tokens)
    
    def describe_image(self, 
                      image_path: Union[str, Path],
                      detail_level: str = "medium") -> str:
        """
        Generate a description of an image.
        
        Args:
            image_path: Path to the image file
            detail_level: Level of detail ("brief", "medium", "detailed")
            
        Returns:
            Description of the image
        """
        prompts = {
            "brief": "Describe this image in one sentence.",
            "medium": "Describe this image in 2-3 sentences.",
            "detailed": "Provide a detailed description of this image, including all visible elements, colors, composition, and context."
        }
        
        prompt = prompts.get(detail_level, prompts["medium"])
        return self.analyze_image_from_path(image_path, prompt)
    
    def generate_creative_content(self,
                                 image_path: Union[str, Path],
                                 content_type: str = "story") -> str:
        """
        Generate creative content based on an image.
        
        Args:
            image_path: Path to the image file
            content_type: Type of content ("story", "poem", "sonnet", "haiku")
            
        Returns:
            Generated creative content
        """
        prompts = {
            "story": "Write a short story inspired by this image.",
            "poem": "Write a poem inspired by this image.",
            "sonnet": "Write a sonnet based on this image.",
            "haiku": "Write a haiku inspired by this image."
        }
        
        prompt = prompts.get(content_type, prompts["story"])
        return self.analyze_image_from_path(image_path, prompt)
    
    def _send_message(self, message_content: List[Dict[str, Any]], max_tokens: int) -> str:
        """
        Send a message to Claude and return the response.
        
        Args:
            message_content: List of message content items
            max_tokens: Maximum tokens in response
            
        Returns:
            Claude's response text
        """
        messages = [{
            "role": "user",
            "content": message_content
        }]
        
        response = self.client.messages.create(
            model=self.model,
            max_tokens=max_tokens,
            messages=messages
        )
        
        return response.content[0].text