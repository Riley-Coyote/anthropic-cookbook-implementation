"""
Illustrated Responses System
===========================

A production-ready system for generating text responses with AI-generated illustrations.
Supports multiple image generation APIs and intelligent prompt optimization.
"""

import re
import base64
import logging
import time
import asyncio
import aiohttp
import hashlib
import json
import os
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Any, Union, Callable, Tuple
from anthropic import Anthropic
from enum import Enum
from io import BytesIO
from PIL import Image, ImageDraw, ImageFont, ImageFilter, ImageEnhance
from pathlib import Path
import random
import uuid


class ImageProvider(Enum):
    """Supported image generation providers"""
    STABILITY_AI = "stability_ai"
    OPENAI_DALLE = "openai_dalle"
    REPLICATE = "replicate"
    MOCK = "mock"  # For testing


class ImageStyle(Enum):
    """Pre-defined image styles"""
    PHOTOREALISTIC = "photorealistic"
    ARTISTIC = "artistic"
    CARTOON = "cartoon"
    SKETCH = "sketch"
    MINIMALIST = "minimalist"
    VINTAGE = "vintage"
    CYBERPUNK = "cyberpunk"
    WATERCOLOR = "watercolor"
    OIL_PAINTING = "oil_painting"
    DIGITAL_ART = "digital_art"


class SafetyLevel(Enum):
    """Content safety levels"""
    STRICT = "strict"
    MODERATE = "moderate"
    PERMISSIVE = "permissive"


class ResponseFormat(Enum):
    """Response formatting options"""
    PLAIN = "plain"
    HTML = "html"
    MARKDOWN = "markdown"
    JSON = "json"


@dataclass
class ImageGenerationResult:
    """Result of image generation"""
    image_data: Optional[bytes] = None
    base64_data: Optional[str] = None
    prompt_used: Optional[str] = None
    provider: Optional[ImageProvider] = None
    generation_time: Optional[float] = None
    error_message: Optional[str] = None
    metadata: Optional[Dict[str, Any]] = None
    image_id: Optional[str] = None
    cached: bool = False
    safety_filtered: bool = False
    style_applied: Optional[ImageStyle] = None
    dimensions: Optional[Tuple[int, int]] = None
    file_size: Optional[int] = None


@dataclass
class IllustratedResponse:
    """Response with text and optional illustrations"""
    text_response: str
    images: List[ImageGenerationResult] = field(default_factory=list)
    generation_time: Optional[float] = None
    metadata: Optional[Dict[str, Any]] = None
    formatted_response: Optional[str] = None
    response_format: ResponseFormat = ResponseFormat.PLAIN
    safety_check_passed: bool = True
    composed_image: Optional[bytes] = None  # For multi-image composition


class SafetyFilter:
    """Content safety filter for prompts and images"""
    
    UNSAFE_KEYWORDS = [
        'nsfw', 'explicit', 'nude', 'violence', 'gore', 'hate', 
        'harmful', 'illegal', 'weapon', 'drug', 'suicide'
    ]
    
    def __init__(self, safety_level: SafetyLevel = SafetyLevel.MODERATE):
        self.safety_level = safety_level
    
    def filter_prompt(self, prompt: str) -> Tuple[bool, str]:
        """Filter text prompt for safety. Returns (is_safe, filtered_prompt)"""
        if self.safety_level == SafetyLevel.PERMISSIVE:
            return True, prompt
        
        prompt_lower = prompt.lower()
        
        # Check for unsafe keywords
        for keyword in self.UNSAFE_KEYWORDS:
            if keyword in prompt_lower:
                if self.safety_level == SafetyLevel.STRICT:
                    return False, "Prompt contains unsafe content"
                else:
                    # Moderate: remove unsafe terms
                    prompt = re.sub(keyword, '[filtered]', prompt, flags=re.IGNORECASE)
        
        return True, prompt
    
    def filter_image_data(self, image_data: bytes) -> Tuple[bool, Optional[str]]:
        """Basic image safety filtering (placeholder implementation)"""
        # In production, this would use actual image analysis
        # For now, we'll just check file size and format
        if len(image_data) > 10 * 1024 * 1024:  # 10MB limit
            return False, "Image too large"
        
        return True, None


class ImageCache:
    """Simple file-based image cache"""
    
    def __init__(self, cache_dir: str = "./image_cache", max_cache_size_mb: int = 1000):
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(exist_ok=True)
        self.max_cache_size_mb = max_cache_size_mb
        self.cache_index_file = self.cache_dir / "cache_index.json"
        self._load_cache_index()
    
    def _load_cache_index(self):
        """Load cache index from file"""
        try:
            if self.cache_index_file.exists():
                with open(self.cache_index_file, 'r') as f:
                    self.cache_index = json.load(f)
            else:
                self.cache_index = {}
        except Exception:
            self.cache_index = {}
    
    def _save_cache_index(self):
        """Save cache index to file"""
        try:
            with open(self.cache_index_file, 'w') as f:
                json.dump(self.cache_index, f, indent=2)
        except Exception:
            pass
    
    def _get_cache_key(self, prompt: str, generation_params: dict) -> str:
        """Generate cache key from prompt and parameters"""
        cache_data = {
            'prompt': prompt,
            'params': sorted(generation_params.items())
        }
        cache_string = json.dumps(cache_data, sort_keys=True)
        return hashlib.md5(cache_string.encode()).hexdigest()
    
    def get(self, prompt: str, generation_params: dict) -> Optional[ImageGenerationResult]:
        """Get cached image result"""
        cache_key = self._get_cache_key(prompt, generation_params)
        
        if cache_key not in self.cache_index:
            return None
        
        cache_entry = self.cache_index[cache_key]
        cache_file = self.cache_dir / f"{cache_key}.jpg"
        
        if not cache_file.exists():
            # Remove stale cache entry
            del self.cache_index[cache_key]
            self._save_cache_index()
            return None
        
        try:
            with open(cache_file, 'rb') as f:
                image_data = f.read()
            
            return ImageGenerationResult(
                image_data=image_data,
                base64_data=base64.b64encode(image_data).decode(),
                prompt_used=prompt,
                provider=ImageProvider(cache_entry['provider']),
                generation_time=0.0,  # Cached, so no generation time
                cached=True,
                image_id=cache_key,
                dimensions=tuple(cache_entry.get('dimensions', (1024, 1024))),
                file_size=len(image_data)
            )
        except Exception:
            return None
    
    def put(self, prompt: str, generation_params: dict, result: ImageGenerationResult):
        """Cache image result"""
        if not result.image_data:
            return
        
        cache_key = self._get_cache_key(prompt, generation_params)
        cache_file = self.cache_dir / f"{cache_key}.jpg"
        
        try:
            # Save image file
            with open(cache_file, 'wb') as f:
                f.write(result.image_data)
            
            # Update cache index
            self.cache_index[cache_key] = {
                'prompt': prompt,
                'provider': result.provider.value if result.provider else 'unknown',
                'timestamp': time.time(),
                'dimensions': result.dimensions or (1024, 1024),
                'file_size': len(result.image_data)
            }
            
            self._save_cache_index()
            self._cleanup_cache()
            
        except Exception:
            pass
    
    def _cleanup_cache(self):
        """Remove old cache entries if cache is too large"""
        # Simple cleanup: remove oldest entries if cache is too large
        total_size = sum(entry.get('file_size', 0) for entry in self.cache_index.values())
        max_size = self.max_cache_size_mb * 1024 * 1024
        
        if total_size <= max_size:
            return
        
        # Sort by timestamp and remove oldest
        sorted_entries = sorted(
            self.cache_index.items(),
            key=lambda x: x[1].get('timestamp', 0)
        )
        
        for cache_key, entry in sorted_entries:
            cache_file = self.cache_dir / f"{cache_key}.jpg"
            try:
                if cache_file.exists():
                    cache_file.unlink()
                del self.cache_index[cache_key]
                total_size -= entry.get('file_size', 0)
                
                if total_size <= max_size:
                    break
            except Exception:
                continue
        
        self._save_cache_index()


class ImageProcessor:
    """Image post-processing and composition utilities"""
    
    @staticmethod
    def apply_style(image_data: bytes, style: ImageStyle) -> bytes:
        """Apply style filters to image"""
        try:
            image = Image.open(BytesIO(image_data))
            
            if style == ImageStyle.VINTAGE:
                # Apply sepia tone
                image = image.convert('RGB')
                enhancer = ImageEnhance.Color(image)
                image = enhancer.enhance(0.5)
                
            elif style == ImageStyle.SKETCH:
                # Convert to grayscale and enhance edges
                image = image.convert('L')
                image = image.filter(ImageFilter.FIND_EDGES)
                
            elif style == ImageStyle.MINIMALIST:
                # High contrast, reduced colors
                image = image.convert('RGB')
                enhancer = ImageEnhance.Contrast(image)
                image = enhancer.enhance(2.0)
                
            elif style == ImageStyle.WATERCOLOR:
                # Soft blur and enhanced saturation
                image = image.filter(ImageFilter.GaussianBlur(1))
                enhancer = ImageEnhance.Color(image)
                image = enhancer.enhance(1.3)
            
            # Convert back to bytes
            output = BytesIO()
            image.save(output, format='JPEG', quality=90)
            return output.getvalue()
            
        except Exception:
            return image_data  # Return original if processing fails
    
    @staticmethod
    def add_text_overlay(image_data: bytes, text: str, position: str = 'bottom') -> bytes:
        """Add text overlay to image"""
        try:
            image = Image.open(BytesIO(image_data))
            draw = ImageDraw.Draw(image)
            
            # Try to load a font, fallback to default
            try:
                font = ImageFont.truetype("arial.ttf", 24)
            except:
                font = ImageFont.load_default()
            
            # Calculate text size and position
            bbox = draw.textbbox((0, 0), text, font=font)
            text_width = bbox[2] - bbox[0]
            text_height = bbox[3] - bbox[1]
            
            if position == 'bottom':
                x = (image.width - text_width) // 2
                y = image.height - text_height - 20
            elif position == 'top':
                x = (image.width - text_width) // 2
                y = 20
            else:  # center
                x = (image.width - text_width) // 2
                y = (image.height - text_height) // 2
            
            # Add text with outline for better visibility
            for adj in [-1, 0, 1]:
                for adj2 in [-1, 0, 1]:
                    draw.text((x + adj, y + adj2), text, font=font, fill='black')
            draw.text((x, y), text, font=font, fill='white')
            
            # Convert back to bytes
            output = BytesIO()
            image.save(output, format='JPEG', quality=90)
            return output.getvalue()
            
        except Exception:
            return image_data
    
    @staticmethod
    def compose_images(images: List[bytes], layout: str = 'grid') -> bytes:
        """Compose multiple images into a single image"""
        if not images:
            raise ValueError("No images to compose")
        
        if len(images) == 1:
            return images[0]
        
        try:
            pil_images = [Image.open(BytesIO(img_data)) for img_data in images]
            
            if layout == 'grid':
                # Create grid layout
                cols = 2 if len(pil_images) <= 4 else 3
                rows = (len(pil_images) + cols - 1) // cols
                
                # Resize all images to same size
                target_size = (512, 512)
                resized_images = [img.resize(target_size, Image.Resampling.LANCZOS) for img in pil_images]
                
                # Create composite image
                composite_width = cols * target_size[0]
                composite_height = rows * target_size[1]
                composite = Image.new('RGB', (composite_width, composite_height), 'white')
                
                for i, img in enumerate(resized_images):
                    row = i // cols
                    col = i % cols
                    x = col * target_size[0]
                    y = row * target_size[1]
                    composite.paste(img, (x, y))
            
            elif layout == 'horizontal':
                # Horizontal strip
                total_width = sum(img.width for img in pil_images)
                max_height = max(img.height for img in pil_images)
                composite = Image.new('RGB', (total_width, max_height), 'white')
                
                x_offset = 0
                for img in pil_images:
                    composite.paste(img, (x_offset, 0))
                    x_offset += img.width
            
            elif layout == 'vertical':
                # Vertical strip
                max_width = max(img.width for img in pil_images)
                total_height = sum(img.height for img in pil_images)
                composite = Image.new('RGB', (max_width, total_height), 'white')
                
                y_offset = 0
                for img in pil_images:
                    composite.paste(img, (0, y_offset))
                    y_offset += img.height
            
            # Convert to bytes
            output = BytesIO()
            composite.save(output, format='JPEG', quality=90)
            return output.getvalue()
            
        except Exception:
            return images[0]  # Return first image if composition fails


class ImageGenerator:
    """Base class for image generation providers"""
    
    def __init__(self, api_key: str, **kwargs):
        self.api_key = api_key
        self.kwargs = kwargs
    
    async def generate_image(self, prompt: str, **generation_params) -> ImageGenerationResult:
        """Generate image from text prompt"""
        raise NotImplementedError


class MockImageGenerator(ImageGenerator):
    """Mock image generator for testing"""
    
    def __init__(self, **kwargs):
        super().__init__("mock-api-key", **kwargs)
        self.generation_delay = kwargs.get('generation_delay', 0.5)
        self.failure_rate = kwargs.get('failure_rate', 0.0)
        self.mock_images_dir = Path(kwargs.get('mock_images_dir', './mock_images'))
        self.mock_images_dir.mkdir(exist_ok=True)
        self._ensure_mock_images()
    
    def _ensure_mock_images(self):
        """Create basic mock images if they don't exist"""
        colors = ['red', 'blue', 'green', 'yellow', 'purple']
        
        for color in colors:
            image_path = self.mock_images_dir / f"mock_{color}.jpg"
            if not image_path.exists():
                # Create a simple colored square
                image = Image.new('RGB', (512, 512), color)
                draw = ImageDraw.Draw(image)
                
                # Add some text
                try:
                    font = ImageFont.truetype("arial.ttf", 48)
                except:
                    font = ImageFont.load_default()
                
                text = f"Mock {color.title()} Image"
                bbox = draw.textbbox((0, 0), text, font=font)
                text_width = bbox[2] - bbox[0]
                text_height = bbox[3] - bbox[1]
                
                x = (512 - text_width) // 2
                y = (512 - text_height) // 2
                
                draw.text((x, y), text, fill='white', font=font)
                image.save(image_path, 'JPEG')
    
    async def generate_image(self, prompt: str, **generation_params) -> ImageGenerationResult:
        """Generate a mock image"""
        start_time = time.time()
        
        # Simulate generation delay
        await asyncio.sleep(self.generation_delay)
        
        # Simulate occasional failures
        if random.random() < self.failure_rate:
            return ImageGenerationResult(
                error_message="Mock generation failure",
                generation_time=time.time() - start_time,
                prompt_used=prompt
            )
        
        try:
            # Select a mock image based on prompt content
            prompt_lower = prompt.lower()
            if 'red' in prompt_lower:
                color = 'red'
            elif 'blue' in prompt_lower:
                color = 'blue'
            elif 'green' in prompt_lower:
                color = 'green'
            elif 'yellow' in prompt_lower:
                color = 'yellow'
            elif 'purple' in prompt_lower:
                color = 'purple'
            else:
                color = random.choice(['red', 'blue', 'green', 'yellow', 'purple'])
            
            image_path = self.mock_images_dir / f"mock_{color}.jpg"
            
            with open(image_path, 'rb') as f:
                image_data = f.read()
            
            return ImageGenerationResult(
                image_data=image_data,
                base64_data=base64.b64encode(image_data).decode(),
                prompt_used=prompt,
                provider=ImageProvider.MOCK,
                generation_time=time.time() - start_time,
                image_id=str(uuid.uuid4()),
                dimensions=(512, 512),
                file_size=len(image_data),
                metadata={
                    'mock_color': color,
                    'generation_params': generation_params
                }
            )
            
        except Exception as e:
            return ImageGenerationResult(
                error_message=f"Mock generation error: {str(e)}",
                generation_time=time.time() - start_time,
                prompt_used=prompt
            )


class StabilityAIGenerator(ImageGenerator):
    """Stability AI image generator"""
    
    def __init__(self, api_key: str, engine_id: str = "stable-diffusion-v1-6", **kwargs):
        super().__init__(api_key, **kwargs)
        self.engine_id = engine_id
        self.api_host = "https://api.stability.ai"
    
    async def generate_image(self, prompt: str, **generation_params) -> ImageGenerationResult:
        """Generate image using Stability AI API"""
        start_time = time.time()
        
        try:
            # Default parameters
            params = {
                "text_prompts": [{"text": prompt}],
                "cfg_scale": 7,
                "height": generation_params.get("height", 1024),
                "width": generation_params.get("width", 1024),
                "samples": generation_params.get("num_samples", 1),
                "steps": generation_params.get("steps", 30),
            }
            
            headers = {
                "Content-Type": "application/json",
                "Accept": "application/json",
                "Authorization": f"Bearer {self.api_key}"
            }
            
            async with aiohttp.ClientSession() as session:
                async with session.post(
                    f"{self.api_host}/v1/generation/{self.engine_id}/text-to-image",
                    headers=headers,
                    json=params
                ) as response:
                    if response.status != 200:
                        error_text = await response.text()
                        return ImageGenerationResult(
                            error_message=f"API error {response.status}: {error_text}",
                            generation_time=time.time() - start_time
                        )
                    
                    data = await response.json()
                    
                    # Extract first image
                    if data.get("artifacts") and len(data["artifacts"]) > 0:
                        base64_data = data["artifacts"][0]["base64"]
                        image_data = base64.b64decode(base64_data)
                        
                        return ImageGenerationResult(
                            image_data=image_data,
                            base64_data=base64_data,
                            prompt_used=prompt,
                            provider=ImageProvider.STABILITY_AI,
                            generation_time=time.time() - start_time,
                            metadata={
                                "engine_id": self.engine_id,
                                "generation_params": params
                            }
                        )
                    else:
                        return ImageGenerationResult(
                            error_message="No images returned from API",
                            generation_time=time.time() - start_time
                        )
        
        except Exception as e:
            return ImageGenerationResult(
                error_message=f"Generation failed: {str(e)}",
                generation_time=time.time() - start_time
            )


class OpenAIDALLEGenerator(ImageGenerator):
    """OpenAI DALL-E image generator"""
    
    def __init__(self, api_key: str, model: str = "dall-e-3", **kwargs):
        super().__init__(api_key, **kwargs)
        self.model = model
    
    async def generate_image(self, prompt: str, **generation_params) -> ImageGenerationResult:
        """Generate image using OpenAI DALL-E API"""
        start_time = time.time()
        
        try:
            import openai
            
            client = openai.AsyncOpenAI(api_key=self.api_key)
            
            response = await client.images.generate(
                model=self.model,
                prompt=prompt,
                size=generation_params.get("size", "1024x1024"),
                quality=generation_params.get("quality", "standard"),
                n=generation_params.get("n", 1),
                response_format="b64_json"
            )
            
            if response.data and len(response.data) > 0:
                base64_data = response.data[0].b64_json
                image_data = base64.b64decode(base64_data)
                
                return ImageGenerationResult(
                    image_data=image_data,
                    base64_data=base64_data,
                    prompt_used=prompt,
                    provider=ImageProvider.OPENAI_DALLE,
                    generation_time=time.time() - start_time,
                    metadata={
                        "model": self.model,
                        "revised_prompt": getattr(response.data[0], 'revised_prompt', None)
                    }
                )
            else:
                return ImageGenerationResult(
                    error_message="No images returned from OpenAI API",
                    generation_time=time.time() - start_time
                )
        
        except Exception as e:
            return ImageGenerationResult(
                error_message=f"OpenAI generation failed: {str(e)}",
                generation_time=time.time() - start_time
            )


class IllustratedResponseGenerator:
    """
    Production-ready system for generating illustrated responses.
    
    Features:
    - Text response generation with Claude
    - Intelligent image prompt extraction
    - Multiple image generation providers
    - Image prompt optimization
    - Async image generation
    - Comprehensive error handling
    """
    
    IMAGE_PROMPTING_GUIDELINES = """
Rule 1. Make Your Image Prompts Clear and Concise
Successful AI art generation relies heavily on clear and precise prompts. Choose words that eliminate ambiguity and concentrate the AI's attention on producing relevant and striking images.

Rule 2. Use Detailed Subjects and Scenes
Detail in a prompt should always serve a clear purpose, such as setting a mood, highlighting an aspect, or defining the setting. Provide prompts that are rich in context and imagery.

Rule 3. Provide Rich Detail Without Confusion
Contextualizing prompts is like painting a picture with words. Each detail adds layers of depth and texture, making AI-generated images more lifelike and resonant.

Rule 4. Do Not Overload Your Prompt Details
While detail is desirable, overloading prompts with excessive information can lead to ambiguous results. Be descriptive enough to guide the AI accurately, yet compact enough to avoid overwhelming it.

Examples:
- Good: "Bustling marketplace at sunset, vibrant stalls, lively crowds"
- Good: "Starry night, silhouette of mountains against a galaxy-filled sky"
- Good: "Ancient forest, moss-covered trees, dappled sunlight filtering through leaves"
"""
    
    def __init__(
        self,
        anthropic_api_key: Optional[str] = None,
        image_generators: Optional[Dict[ImageProvider, ImageGenerator]] = None,
        claude_model: str = "claude-3-opus-20240229",
        max_retries: int = 3,
        enable_caching: bool = True,
        cache_dir: str = "./image_cache",
        safety_level: SafetyLevel = SafetyLevel.MODERATE,
        default_style: Optional[ImageStyle] = None
    ):
        """
        Initialize the illustrated response generator.
        
        Args:
            anthropic_api_key: Anthropic API key for Claude
            image_generators: Dictionary of image generators by provider
            claude_model: Claude model to use for text generation
            max_retries: Maximum retry attempts for API calls
            enable_caching: Enable image caching
            cache_dir: Directory for image cache
            safety_level: Content safety filtering level
            default_style: Default image style to apply
        """
        self.client = Anthropic(api_key=anthropic_api_key)
        self.claude_model = claude_model
        self.image_generators = image_generators or {}
        self.max_retries = max_retries
        self.default_style = default_style
        
        # Initialize components
        self.image_cache = ImageCache(cache_dir) if enable_caching else None
        self.safety_filter = SafetyFilter(safety_level)
        self.image_processor = ImageProcessor()
        
        # Style enhancement prompts
        self.style_prompts = {
            ImageStyle.PHOTOREALISTIC: ", photorealistic, high quality, detailed",
            ImageStyle.ARTISTIC: ", artistic, creative, beautiful composition",
            ImageStyle.CARTOON: ", cartoon style, animated, colorful",
            ImageStyle.SKETCH: ", pencil sketch, hand-drawn, artistic lines",
            ImageStyle.MINIMALIST: ", minimalist, clean, simple, elegant",
            ImageStyle.VINTAGE: ", vintage, retro, aged, nostalgic",
            ImageStyle.CYBERPUNK: ", cyberpunk, neon, futuristic, digital",
            ImageStyle.WATERCOLOR: ", watercolor painting, soft, flowing",
            ImageStyle.OIL_PAINTING: ", oil painting, textured, classical",
            ImageStyle.DIGITAL_ART: ", digital art, modern, crisp, vibrant"
        }
        
        # Setup logging
        self.logger = logging.getLogger(__name__)
        if not self.logger.handlers:
            handler = logging.StreamHandler()
            formatter = logging.Formatter(
                '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
            )
            handler.setFormatter(formatter)
            self.logger.addHandler(handler)
            self.logger.setLevel(logging.INFO)
    
    def add_image_generator(self, provider: ImageProvider, generator: ImageGenerator):
        """Add an image generation provider"""
        self.image_generators[provider] = generator
        self.logger.info(f"Added image generator: {provider.value}")
    
    def _build_illustrated_system_prompt(self) -> str:
        """Build the system prompt for illustrated responses"""
        return f"""You are Claude, a helpful, honest, harmless AI assistant. 

One special thing about this conversation is that you have access to an image generation API, so you may create images for the user if they request you do so, or if you have an idea for an image that seems especially pertinent or profound. However, it's also totally fine to just respond to the human normally if that's what seems right!

If you do want to generate an image, write '<function_call>create_image(PROMPT)</function_call>', replacing PROMPT with a description of the image you want to create.

Here is some guidance for getting the best possible images:

<image_prompting_advice>
{self.IMAGE_PROMPTING_GUIDELINES}
</image_prompting_advice>

If you decide to make a function call:
- The call syntax will not be displayed to the user, but the image you create will be.
- Please place the call after your text response (if any).
- Only generate images that are relevant and add value to your response.
- Keep image prompts concise but descriptive."""
    
    def _extract_image_prompts(self, response_text: str) -> List[str]:
        """Extract image generation prompts from Claude's response"""
        pattern = r'<function_call>create_image\((.*?)\)</function_call>'
        matches = re.findall(pattern, response_text, re.IGNORECASE | re.DOTALL)
        
        # Clean up prompts
        prompts = []
        for match in matches:
            # Remove quotes if present
            prompt = match.strip().strip('"\'')
            if prompt:
                # Apply safety filtering
                is_safe, filtered_prompt = self.safety_filter.filter_prompt(prompt)
                if is_safe:
                    prompts.append(filtered_prompt)
                else:
                    self.logger.warning(f"Filtered unsafe prompt: {prompt[:100]}...")
        
        return prompts
    
    def _enhance_prompt_with_style(self, prompt: str, style: Optional[ImageStyle] = None) -> str:
        """Enhance prompt with style instructions"""
        style_to_use = style or self.default_style
        if style_to_use and style_to_use in self.style_prompts:
            return prompt + self.style_prompts[style_to_use]
        return prompt
    
    def _clean_text_response(self, response_text: str) -> str:
        """Remove function calls from text response"""
        # Remove function calls
        cleaned = re.sub(r'<function_call>.*?</function_call>', '', response_text, flags=re.IGNORECASE | re.DOTALL)
        return cleaned.strip()
    
    async def _generate_single_image(
        self,
        prompt: str,
        generator: ImageGenerator,
        style: Optional[ImageStyle] = None,
        **generation_params
    ) -> ImageGenerationResult:
        """Generate a single image with caching and post-processing"""
        
        # Enhance prompt with style
        enhanced_prompt = self._enhance_prompt_with_style(prompt, style)
        
        # Check cache first
        if self.image_cache:
            cached_result = self.image_cache.get(enhanced_prompt, generation_params)
            if cached_result:
                self.logger.info(f"Using cached image for prompt: {enhanced_prompt[:50]}...")
                return cached_result
        
        # Generate new image
        result = await generator.generate_image(enhanced_prompt, **generation_params)
        
        if result.image_data and not result.error_message:
            # Apply safety filtering
            is_safe, safety_error = self.safety_filter.filter_image_data(result.image_data)
            if not is_safe:
                result.safety_filtered = True
                result.error_message = safety_error
                return result
            
            # Apply style post-processing if specified
            if style and style != ImageStyle.PHOTOREALISTIC:
                try:
                    styled_data = self.image_processor.apply_style(result.image_data, style)
                    result.image_data = styled_data
                    result.base64_data = base64.b64encode(styled_data).decode()
                    result.style_applied = style
                except Exception as e:
                    self.logger.warning(f"Style processing failed: {e}")
            
            # Update dimensions and file size
            try:
                image = Image.open(BytesIO(result.image_data))
                result.dimensions = image.size
                result.file_size = len(result.image_data)
            except Exception:
                pass
            
            # Cache the result
            if self.image_cache:
                self.image_cache.put(enhanced_prompt, generation_params, result)
        
        return result
    
    async def _generate_images_parallel(
        self,
        prompts: List[str],
        preferred_provider: Optional[ImageProvider] = None,
        style: Optional[ImageStyle] = None,
        **generation_params
    ) -> List[ImageGenerationResult]:
        """Generate multiple images in parallel"""
        if not prompts:
            return []
        
        # Select provider
        if preferred_provider and preferred_provider in self.image_generators:
            generator = self.image_generators[preferred_provider]
        elif self.image_generators:
            # Use first available generator
            generator = next(iter(self.image_generators.values()))
        else:
            self.logger.error("No image generators available")
            return [ImageGenerationResult(error_message="No image generators configured") for _ in prompts]
        
        # Generate images in parallel
        tasks = []
        for prompt in prompts:
            task = self._generate_single_image(prompt, generator, style, **generation_params)
            tasks.append(task)
        
        results = await asyncio.gather(*tasks, return_exceptions=True)
        
        # Handle exceptions
        final_results = []
        for i, result in enumerate(results):
            if isinstance(result, Exception):
                final_results.append(ImageGenerationResult(
                    error_message=f"Generation failed: {str(result)}",
                    prompt_used=prompts[i]
                ))
            else:
                final_results.append(result)
        
        return final_results
    
    def _format_response(self, response: IllustratedResponse, format_type: ResponseFormat) -> str:
        """Format response according to specified format"""
        if format_type == ResponseFormat.PLAIN:
            return response.text_response
        
        elif format_type == ResponseFormat.HTML:
            html = f"<div class='illustrated-response'>\n<div class='text-content'>{response.text_response}</div>\n"
            
            if response.images:
                html += "<div class='images'>\n"
                for i, img in enumerate(response.images):
                    if img.image_data and not img.error_message:
                        html += f"<img src='data:image/jpeg;base64,{img.base64_data}' alt='Generated image {i+1}' />\n"
                html += "</div>\n"
            
            html += "</div>"
            return html
        
        elif format_type == ResponseFormat.MARKDOWN:
            md = response.text_response + "\n\n"
            
            if response.images:
                md += "## Generated Images\n\n"
                for i, img in enumerate(response.images):
                    if img.image_data and not img.error_message:
                        md += f"![Generated image {i+1}](data:image/jpeg;base64,{img.base64_data})\n\n"
                        if img.prompt_used:
                            md += f"*Prompt: {img.prompt_used}*\n\n"
            
            return md
        
        elif format_type == ResponseFormat.JSON:
            return json.dumps({
                'text_response': response.text_response,
                'images': [{
                    'prompt_used': img.prompt_used,
                    'base64_data': img.base64_data if img.image_data else None,
                    'error_message': img.error_message,
                    'generation_time': img.generation_time,
                    'provider': img.provider.value if img.provider else None,
                    'cached': img.cached,
                    'dimensions': img.dimensions,
                    'file_size': img.file_size
                } for img in response.images],
                'generation_time': response.generation_time,
                'metadata': response.metadata
            }, indent=2)
        
        return response.text_response
    
    async def generate_batch_responses(
        self,
        prompts: List[str],
        **kwargs
    ) -> List[IllustratedResponse]:
        """Generate multiple illustrated responses in batch"""
        self.logger.info(f"Generating batch of {len(prompts)} responses")
        
        tasks = []
        for prompt in prompts:
            task = self.generate_illustrated_response(prompt, **kwargs)
            tasks.append(task)
        
        results = await asyncio.gather(*tasks, return_exceptions=True)
        
        # Handle exceptions
        final_results = []
        for i, result in enumerate(results):
            if isinstance(result, Exception):
                final_results.append(IllustratedResponse(
                    text_response=f"Error generating response: {str(result)}",
                    images=[],
                    generation_time=0.0
                ))
            else:
                final_results.append(result)
        
        return final_results
    
    async def generate_illustrated_response(
        self,
        user_prompt: str,
        system_prompt: Optional[str] = None,
        image_provider: Optional[ImageProvider] = None,
        max_images: int = 3,
        response_format: ResponseFormat = ResponseFormat.PLAIN,
        image_style: Optional[ImageStyle] = None,
        compose_images: bool = False,
        composition_layout: str = 'grid',
        add_text_overlay: bool = False,
        **image_generation_params
    ) -> IllustratedResponse:
        """
        Generate an illustrated response to a user prompt.
        
        Args:
            user_prompt: User's question or request
            system_prompt: Optional custom system prompt
            image_provider: Preferred image generation provider
            max_images: Maximum number of images to generate
            response_format: Format for the final response
            image_style: Style to apply to generated images
            compose_images: Whether to compose multiple images into one
            composition_layout: Layout for image composition ('grid', 'horizontal', 'vertical')
            add_text_overlay: Whether to add text overlays to images
            **image_generation_params: Parameters for image generation
            
        Returns:
            IllustratedResponse with text and images
        """
        start_time = time.time()
        
        try:
            self.logger.info(f"Generating illustrated response for: {user_prompt[:100]}...")
            
            # Use custom system prompt or default
            system = system_prompt or self._build_illustrated_system_prompt()
            
            # Generate text response with Claude
            for attempt in range(self.max_retries):
                try:
                    response = self.client.messages.create(
                        model=self.claude_model,
                        max_tokens=2048,
                        system=system,
                        messages=[{"role": "user", "content": user_prompt}]
                    )
                    claude_response = response.content[0].text
                    break
                except Exception as e:
                    self.logger.warning(f"Claude API attempt {attempt + 1} failed: {e}")
                    if attempt == self.max_retries - 1:
                        raise
                    await asyncio.sleep(2 ** attempt)
            
            # Extract image prompts
            image_prompts = self._extract_image_prompts(claude_response)
            
            # Limit number of images
            if len(image_prompts) > max_images:
                image_prompts = image_prompts[:max_images]
                self.logger.info(f"Limited to {max_images} images")
            
            # Clean text response
            text_response = self._clean_text_response(claude_response)
            
            # Generate images if prompts were found
            images = []
            composed_image_data = None
            
            if image_prompts and self.image_generators:
                self.logger.info(f"Generating {len(image_prompts)} images")
                images = await self._generate_images_parallel(
                    image_prompts,
                    preferred_provider=image_provider,
                    style=image_style,
                    **image_generation_params
                )
                
                # Add text overlays if requested
                if add_text_overlay:
                    for i, img in enumerate(images):
                        if img.image_data and not img.error_message:
                            try:
                                overlay_text = f"Image {i+1}: {img.prompt_used[:50]}..." if len(img.prompt_used) > 50 else img.prompt_used
                                img.image_data = self.image_processor.add_text_overlay(img.image_data, overlay_text)
                                img.base64_data = base64.b64encode(img.image_data).decode()
                            except Exception as e:
                                self.logger.warning(f"Text overlay failed: {e}")
                
                # Compose images if requested and multiple images exist
                if compose_images and len([img for img in images if img.image_data and not img.error_message]) > 1:
                    try:
                        valid_images = [img.image_data for img in images if img.image_data and not img.error_message]
                        composed_image_data = self.image_processor.compose_images(valid_images, composition_layout)
                        self.logger.info(f"Composed {len(valid_images)} images into single image")
                    except Exception as e:
                        self.logger.warning(f"Image composition failed: {e}")
            
            generation_time = time.time() - start_time
            
            result = IllustratedResponse(
                text_response=text_response,
                images=images,
                generation_time=generation_time,
                composed_image=composed_image_data,
                response_format=response_format,
                safety_check_passed=all(not img.safety_filtered for img in images),
                metadata={
                    "claude_model": self.claude_model,
                    "num_image_prompts": len(image_prompts),
                    "image_prompts": image_prompts,
                    "generation_time": generation_time,
                    "image_provider_used": image_provider.value if image_provider else None,
                    "image_style": image_style.value if image_style else None,
                    "composed_images": compose_images,
                    "text_overlay_added": add_text_overlay,
                    "safety_filtered_count": sum(1 for img in images if img.safety_filtered)
                }
            )
            
            # Format response if requested
            if response_format != ResponseFormat.PLAIN:
                result.formatted_response = self._format_response(result, response_format)
            
            self.logger.info(f"Generated response with {len(images)} images in {generation_time:.2f}s")
            return result
            
        except Exception as e:
            self.logger.error(f"Error generating illustrated response: {e}")
            return IllustratedResponse(
                text_response=f"Error generating response: {str(e)}",
                images=[],
                generation_time=time.time() - start_time
            )
    
    def save_image(self, image_result: ImageGenerationResult, filepath: str):
        """Save generated image to file"""
        if not image_result.image_data:
            raise ValueError("No image data to save")
        
        with open(filepath, 'wb') as f:
            f.write(image_result.image_data)
        
        self.logger.info(f"Saved image to {filepath}")
    
    def display_image(self, image_result: ImageGenerationResult):
        """Display image (for Jupyter notebooks)"""
        if not image_result.image_data:
            print("No image data to display")
            return
        
        try:
            from IPython.display import Image as IPythonImage, display
            display(IPythonImage(data=image_result.image_data))
        except ImportError:
            # Fallback for non-Jupyter environments
            image = Image.open(BytesIO(image_result.image_data))
            image.show()


# Helper functions
def create_stability_ai_generator(api_key: str, **kwargs) -> StabilityAIGenerator:
    """Create a Stability AI image generator"""
    return StabilityAIGenerator(api_key, **kwargs)


def create_openai_dalle_generator(api_key: str, **kwargs) -> OpenAIDALLEGenerator:
    """Create an OpenAI DALL-E image generator"""
    return OpenAIDALLEGenerator(api_key, **kwargs)


def create_mock_generator(**kwargs) -> MockImageGenerator:
    """Create a mock image generator for testing"""
    return MockImageGenerator(**kwargs)


def create_production_generator(
    anthropic_api_key: str,
    stability_api_key: Optional[str] = None,
    openai_api_key: Optional[str] = None,
    **kwargs
) -> IllustratedResponseGenerator:
    """Create a production-ready illustrated response generator"""
    
    generator = IllustratedResponseGenerator(
        anthropic_api_key=anthropic_api_key,
        **kwargs
    )
    
    # Add available image generators
    if stability_api_key:
        generator.add_image_generator(
            ImageProvider.STABILITY_AI,
            create_stability_ai_generator(stability_api_key)
        )
    
    if openai_api_key:
        generator.add_image_generator(
            ImageProvider.OPENAI_DALLE,
            create_openai_dalle_generator(openai_api_key)
        )
    
    # Add mock generator for testing
    generator.add_image_generator(
        ImageProvider.MOCK,
        create_mock_generator()
    )
    
    return generator


# Example usage and testing
async def main():
    """Comprehensive example showcasing all features of the illustrated response system"""
    
    print("🎨 Illustrated Response System - Comprehensive Demo")
    print("=" * 60)
    
    # Note: Replace with your actual API keys for production use
    ANTHROPIC_API_KEY = "your-anthropic-api-key"
    STABILITY_API_KEY = "your-stability-api-key"
    OPENAI_API_KEY = "your-openai-api-key"
    
    # Create production generator with all features enabled
    generator = create_production_generator(
        anthropic_api_key=ANTHROPIC_API_KEY,
        stability_api_key=STABILITY_API_KEY,
        openai_api_key=OPENAI_API_KEY,
        enable_caching=True,
        safety_level=SafetyLevel.MODERATE,
        default_style=ImageStyle.PHOTOREALISTIC
    )
    
    print(f"✓ Generator initialized with {len(generator.image_generators)} image providers")
    print(f"✓ Caching enabled: {generator.image_cache is not None}")
    print(f"✓ Safety level: {generator.safety_filter.safety_level.value}")
    
    # Demo 1: Basic illustrated response
    print("\n1. Basic Illustrated Response")
    print("-" * 30)
    
    response = await generator.generate_illustrated_response(
        "Explain the lifecycle of a butterfly with illustrations",
        image_provider=ImageProvider.MOCK,  # Using mock for demo
        max_images=2
    )
    
    print(f"Text: {response.text_response[:200]}...")
    print(f"Images generated: {len(response.images)}")
    print(f"Generation time: {response.generation_time:.2f}s")


# Performance testing function
async def performance_test():
    """Performance testing with mock generators"""
    print("🚀 Performance Testing")
    print("=" * 30)
    
    generator = IllustratedResponseGenerator(anthropic_api_key="test")
    generator.add_image_generator(ImageProvider.MOCK, MockImageGenerator(generation_delay=0.1))
    
    with patch.object(generator.client, 'messages') as mock_messages:
        mock_response = Mock()
        mock_response.content = [Mock()]
        mock_response.content[0].text = "Test. <function_call>create_image(test image)</function_call>"
        mock_messages.create.return_value = mock_response
        
        # Test concurrent generations
        start_time = time.time()
        tasks = []
        for i in range(10):
            task = generator.generate_illustrated_response(f"Test {i}")
            tasks.append(task)
        
        responses = await asyncio.gather(*tasks)
        elapsed = time.time() - start_time
        
        print(f"Generated {len(responses)} responses in {elapsed:.2f}s")
        print(f"Average: {elapsed/len(responses):.2f}s per response")
        print(f"Throughput: {len(responses)/elapsed:.1f} responses/second")


if __name__ == "__main__":
    import argparse
    from unittest.mock import Mock, patch
    
    parser = argparse.ArgumentParser(description="Illustrated Response System")
    parser.add_argument("--demo", action="store_true", help="Run comprehensive demo")
    parser.add_argument("--test", action="store_true", help="Run basic tests")
    parser.add_argument("--performance", action="store_true", help="Run performance tests")
    parser.add_argument("--prompt", type=str, help="Single prompt to generate response for")
    
    args = parser.parse_args()
    
    print("🎨 Illustrated Response System v2.0")
    print("=" * 50)
    print("Production-ready system for generating illustrated responses with Claude and image AI.\n")
    
    if args.demo:
        print("Running comprehensive demo...")
        asyncio.run(main())
    elif args.performance:
        print("Running performance tests...")
        asyncio.run(performance_test())
    elif args.test:
        print("Running basic functionality tests...")
        async def run_basic_tests():
            print('Testing Mock Generator...')
            mock_gen = MockImageGenerator(generation_delay=0.1)
            result = await mock_gen.generate_image('A red car')
            print(f'✓ Generated image: {len(result.image_data)} bytes')
            
            print('Testing Safety Filter...')
            safety_filter = SafetyFilter(SafetyLevel.MODERATE)
            safe, filtered = safety_filter.filter_prompt('A beautiful landscape')
            print(f'✓ Safe prompt: {safe}')
            
            print('Testing Image Processor...')
            from PIL import Image
            from io import BytesIO
            img = Image.new('RGB', (100, 100), 'blue')
            buf = BytesIO()
            img.save(buf, 'JPEG')
            test_data = buf.getvalue()
            
            processor = ImageProcessor()
            styled = processor.apply_style(test_data, ImageStyle.VINTAGE)
            print(f'✓ Style applied: {len(styled)} bytes')
            
            print('✅ All basic tests passed!')
        
        asyncio.run(run_basic_tests())
    elif args.prompt:
        async def single_prompt_demo():
            generator = create_production_generator(anthropic_api_key="demo")
            response = await generator.generate_illustrated_response(
                args.prompt,
                image_provider=ImageProvider.MOCK
            )
            print(f"Response: {response.text_response}")
            print(f"Images: {len(response.images)}")
        
        asyncio.run(single_prompt_demo())
    else:
        print("✨ Features:")
        print("  • Multiple image generation providers (Stability AI, DALL-E, Mock)")
        print("  • Advanced prompt engineering with style transfer")
        print("  • Intelligent image caching and optimization")
        print("  • Multi-level safety filtering")
        print("  • Image composition and text overlays")
        print("  • Multiple response formats (HTML, Markdown, JSON)")
        print("  • Batch processing capabilities")
        print("  • Production-ready error handling and logging")
        print("\n🚀 Usage:")
        print("  python illustrated_responses.py --demo          # Full feature demo")
        print("  python illustrated_responses.py --test          # Basic tests")
        print("  python illustrated_responses.py --performance   # Performance tests")
        print("  python illustrated_responses.py --prompt \"text\" # Single prompt test")
        print("  pytest test_illustrated_responses.py -v        # Full test suite")
        print("\n⚙️  Setup:")
        print("  1. Install dependencies: pip install anthropic pillow aiohttp pytest")
        print("  2. Set API keys in create_production_generator() calls")
        print("  3. Run tests to verify functionality")
        print("\n📚 Documentation:")
        print("  - See docstrings for detailed API documentation")
        print("  - Check test file for usage examples")
        print("  - Refer to Anthropic Cookbook for integration patterns")