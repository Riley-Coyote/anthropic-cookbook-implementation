"""
Comprehensive Test Suite for Illustrated Responses System
========================================================

This test suite covers all aspects of the illustrated responses system including:
- Basic functionality
- Image generation with different providers
- Caching mechanisms
- Safety filtering
- Image processing and composition
- Response formatting
- Error handling
- Performance testing
"""

import asyncio
import base64
import json
import os
import tempfile
import shutil
import pytest
from unittest.mock import Mock, patch, AsyncMock
from pathlib import Path

from illustrated_responses import (
    IllustratedResponseGenerator,
    ImageProvider,
    ImageStyle,
    SafetyLevel,
    ResponseFormat,
    StabilityAIGenerator,
    OpenAIDALLEGenerator,
    MockImageGenerator,
    ImageCache,
    SafetyFilter,
    ImageProcessor,
    create_mock_generator,
    create_production_generator,
    ImageGenerationResult,
    IllustratedResponse
)


class TestSafetyFilter:
    """Test safety filtering functionality"""
    
    def test_init_default_level(self):
        """Test SafetyFilter initialization with default level"""
        filter = SafetyFilter()
        assert filter.safety_level == SafetyLevel.MODERATE
    
    def test_init_custom_level(self):
        """Test SafetyFilter initialization with custom level"""
        filter = SafetyFilter(SafetyLevel.STRICT)
        assert filter.safety_level == SafetyLevel.STRICT
    
    def test_filter_prompt_permissive(self):
        """Test prompt filtering with permissive level"""
        filter = SafetyFilter(SafetyLevel.PERMISSIVE)
        is_safe, filtered = filter.filter_prompt("Create an nsfw image")
        assert is_safe is True
        assert "nsfw" in filtered
    
    def test_filter_prompt_strict_unsafe(self):
        """Test prompt filtering with strict level and unsafe content"""
        filter = SafetyFilter(SafetyLevel.STRICT)
        is_safe, filtered = filter.filter_prompt("Create an nsfw image")
        assert is_safe is False
        assert "unsafe content" in filtered
    
    def test_filter_prompt_moderate_unsafe(self):
        """Test prompt filtering with moderate level and unsafe content"""
        filter = SafetyFilter(SafetyLevel.MODERATE)
        is_safe, filtered = filter.filter_prompt("Create an nsfw violent image")
        assert is_safe is True
        assert "[filtered]" in filtered
        assert "nsfw" not in filtered.lower()
    
    def test_filter_prompt_safe_content(self):
        """Test prompt filtering with safe content"""
        filter = SafetyFilter(SafetyLevel.STRICT)
        safe_prompt = "A beautiful sunset over mountains"
        is_safe, filtered = filter.filter_prompt(safe_prompt)
        assert is_safe is True
        assert filtered == safe_prompt
    
    def test_filter_image_data_valid(self):
        """Test image data filtering with valid image"""
        filter = SafetyFilter()
        image_data = b"fake_image_data" * 100  # Small fake image
        is_safe, error = filter.filter_image_data(image_data)
        assert is_safe is True
        assert error is None
    
    def test_filter_image_data_too_large(self):
        """Test image data filtering with oversized image"""
        filter = SafetyFilter()
        image_data = b"x" * (11 * 1024 * 1024)  # 11MB
        is_safe, error = filter.filter_image_data(image_data)
        assert is_safe is False
        assert "too large" in error


class TestImageCache:
    """Test image caching functionality"""
    
    def setUp(self):
        """Set up test cache directory"""
        self.temp_dir = tempfile.mkdtemp()
        self.cache = ImageCache(self.temp_dir, max_cache_size_mb=1)
    
    def tearDown(self):
        """Clean up test cache directory"""
        shutil.rmtree(self.temp_dir)
    
    def test_init_creates_directory(self):
        """Test cache initialization creates directory"""
        cache_dir = Path(self.temp_dir) / "new_cache"
        cache = ImageCache(str(cache_dir))
        assert cache_dir.exists()
    
    def test_cache_key_generation(self):
        """Test cache key generation is consistent"""
        self.setUp()
        prompt = "test prompt"
        params = {"width": 512, "height": 512}
        
        key1 = self.cache._get_cache_key(prompt, params)
        key2 = self.cache._get_cache_key(prompt, params)
        
        assert key1 == key2
        assert len(key1) == 32  # MD5 hash length
        self.tearDown()
    
    def test_cache_miss(self):
        """Test cache miss returns None"""
        self.setUp()
        result = self.cache.get("nonexistent prompt", {})
        assert result is None
        self.tearDown()
    
    def test_cache_put_and_get(self):
        """Test putting and getting from cache"""
        self.setUp()
        prompt = "test image"
        params = {"width": 512}
        image_data = b"fake_image_data"
        
        # Create a test result
        result = ImageGenerationResult(
            image_data=image_data,
            base64_data=base64.b64encode(image_data).decode(),
            prompt_used=prompt,
            provider=ImageProvider.MOCK,
            dimensions=(512, 512)
        )
        
        # Put in cache
        self.cache.put(prompt, params, result)
        
        # Get from cache
        cached_result = self.cache.get(prompt, params)
        
        assert cached_result is not None
        assert cached_result.cached is True
        assert cached_result.prompt_used == prompt
        assert cached_result.image_data == image_data
        self.tearDown()


class TestImageProcessor:
    """Test image processing functionality"""
    
    @pytest.fixture
    def sample_image_data(self):
        """Create sample image data for testing"""
        from PIL import Image
        from io import BytesIO
        
        # Create a simple 100x100 red image
        image = Image.new('RGB', (100, 100), 'red')
        buffer = BytesIO()
        image.save(buffer, format='JPEG')
        return buffer.getvalue()
    
    def test_apply_style_vintage(self, sample_image_data):
        """Test applying vintage style to image"""
        processor = ImageProcessor()
        styled_data = processor.apply_style(sample_image_data, ImageStyle.VINTAGE)
        assert styled_data is not None
        assert len(styled_data) > 0
    
    def test_apply_style_sketch(self, sample_image_data):
        """Test applying sketch style to image"""
        processor = ImageProcessor()
        styled_data = processor.apply_style(sample_image_data, ImageStyle.SKETCH)
        assert styled_data is not None
        assert len(styled_data) > 0
    
    def test_add_text_overlay(self, sample_image_data):
        """Test adding text overlay to image"""
        processor = ImageProcessor()
        text = "Test Overlay"
        result_data = processor.add_text_overlay(sample_image_data, text)
        assert result_data is not None
        assert len(result_data) > 0
    
    def test_compose_images_grid(self, sample_image_data):
        """Test composing images in grid layout"""
        processor = ImageProcessor()
        images = [sample_image_data] * 4
        composed = processor.compose_images(images, 'grid')
        assert composed is not None
        assert len(composed) > 0
    
    def test_compose_images_horizontal(self, sample_image_data):
        """Test composing images in horizontal layout"""
        processor = ImageProcessor()
        images = [sample_image_data] * 3
        composed = processor.compose_images(images, 'horizontal')
        assert composed is not None
        assert len(composed) > 0
    
    def test_compose_single_image(self, sample_image_data):
        """Test composing single image returns original"""
        processor = ImageProcessor()
        composed = processor.compose_images([sample_image_data])
        assert composed == sample_image_data
    
    def test_compose_empty_images(self):
        """Test composing empty image list raises error"""
        processor = ImageProcessor()
        with pytest.raises(ValueError):
            processor.compose_images([])


class TestMockImageGenerator:
    """Test mock image generator"""
    
    @pytest.mark.asyncio
    async def test_generate_image_success(self):
        """Test successful image generation with mock"""
        generator = MockImageGenerator(generation_delay=0.1)
        result = await generator.generate_image("red car")
        
        assert result.image_data is not None
        assert result.error_message is None
        assert result.provider == ImageProvider.MOCK
        assert result.prompt_used == "red car"
        assert result.generation_time > 0
    
    @pytest.mark.asyncio
    async def test_generate_image_with_color_detection(self):
        """Test mock generator detects colors in prompts"""
        generator = MockImageGenerator(generation_delay=0.1)
        
        # Test different colors
        colors = ['red', 'blue', 'green', 'yellow', 'purple']
        for color in colors:
            result = await generator.generate_image(f"A {color} object")
            assert result.image_data is not None
            assert result.metadata['mock_color'] == color
    
    @pytest.mark.asyncio
    async def test_generate_image_failure_rate(self):
        """Test mock generator failure rate"""
        generator = MockImageGenerator(failure_rate=1.0, generation_delay=0.1)
        result = await generator.generate_image("test")
        
        assert result.error_message is not None
        assert result.image_data is None
    
    @pytest.mark.asyncio
    async def test_generate_image_generation_delay(self):
        """Test mock generator respects generation delay"""
        import time
        
        delay = 0.5
        generator = MockImageGenerator(generation_delay=delay)
        
        start_time = time.time()
        result = await generator.generate_image("test")
        elapsed = time.time() - start_time
        
        assert elapsed >= delay
        assert result.generation_time >= delay


class TestIllustratedResponseGenerator:
    """Test main illustrated response generator"""
    
    @pytest.fixture
    def mock_anthropic_client(self):
        """Create mock Anthropic client"""
        mock_client = Mock()
        mock_response = Mock()
        mock_response.content = [Mock()]
        mock_response.content[0].text = "This is a test response. <function_call>create_image(A beautiful sunset)</function_call>"
        mock_client.messages.create.return_value = mock_response
        return mock_client
    
    @pytest.fixture
    def generator_with_mock(self, mock_anthropic_client):
        """Create generator with mocked dependencies"""
        with patch('illustrated_responses.Anthropic', return_value=mock_anthropic_client):
            generator = IllustratedResponseGenerator(
                anthropic_api_key="test_key",
                enable_caching=False  # Disable caching for simpler tests
            )
            # Add mock image generator
            generator.add_image_generator(ImageProvider.MOCK, MockImageGenerator(generation_delay=0.1))
            return generator
    
    def test_init_default_parameters(self):
        """Test generator initialization with default parameters"""
        with patch('illustrated_responses.Anthropic'):
            generator = IllustratedResponseGenerator(anthropic_api_key="test")
            assert generator.claude_model == "claude-3-opus-20240229"
            assert generator.max_retries == 3
            assert generator.image_cache is not None
            assert isinstance(generator.safety_filter, SafetyFilter)
    
    def test_init_custom_parameters(self):
        """Test generator initialization with custom parameters"""
        with patch('illustrated_responses.Anthropic'):
            generator = IllustratedResponseGenerator(
                anthropic_api_key="test",
                claude_model="claude-3-sonnet-20240229",
                max_retries=5,
                enable_caching=False,
                safety_level=SafetyLevel.STRICT
            )
            assert generator.claude_model == "claude-3-sonnet-20240229"
            assert generator.max_retries == 5
            assert generator.image_cache is None
            assert generator.safety_filter.safety_level == SafetyLevel.STRICT
    
    def test_add_image_generator(self):
        """Test adding image generators"""
        with patch('illustrated_responses.Anthropic'):
            generator = IllustratedResponseGenerator(anthropic_api_key="test")
            mock_gen = MockImageGenerator()
            generator.add_image_generator(ImageProvider.MOCK, mock_gen)
            
            assert ImageProvider.MOCK in generator.image_generators
            assert generator.image_generators[ImageProvider.MOCK] == mock_gen
    
    def test_extract_image_prompts(self):
        """Test extracting image prompts from Claude response"""
        with patch('illustrated_responses.Anthropic'):
            generator = IllustratedResponseGenerator(anthropic_api_key="test")
            
            response_text = """Here's some text. <function_call>create_image(A red car)</function_call>
            More text. <function_call>create_image("A blue house")</function_call>"""
            
            prompts = generator._extract_image_prompts(response_text)
            assert len(prompts) == 2
            assert "A red car" in prompts
            assert "A blue house" in prompts
    
    def test_clean_text_response(self):
        """Test cleaning function calls from text response"""
        with patch('illustrated_responses.Anthropic'):
            generator = IllustratedResponseGenerator(anthropic_api_key="test")
            
            response_text = """This is text before. <function_call>create_image(test)</function_call> This is text after."""
            cleaned = generator._clean_text_response(response_text)
            
            assert "function_call" not in cleaned
            assert "This is text before." in cleaned
            assert "This is text after." in cleaned
    
    def test_enhance_prompt_with_style(self):
        """Test enhancing prompts with style instructions"""
        with patch('illustrated_responses.Anthropic'):
            generator = IllustratedResponseGenerator(anthropic_api_key="test")
            
            prompt = "A beautiful landscape"
            enhanced = generator._enhance_prompt_with_style(prompt, ImageStyle.WATERCOLOR)
            
            assert prompt in enhanced
            assert "watercolor" in enhanced.lower()
    
    @pytest.mark.asyncio
    async def test_generate_illustrated_response_basic(self, generator_with_mock):
        """Test basic illustrated response generation"""
        response = await generator_with_mock.generate_illustrated_response(
            "Tell me about sunsets",
            image_provider=ImageProvider.MOCK
        )
        
        assert response.text_response is not None
        assert len(response.images) > 0
        assert response.generation_time > 0
        assert response.safety_check_passed is True
    
    @pytest.mark.asyncio
    async def test_generate_illustrated_response_no_images(self, mock_anthropic_client):
        """Test response generation when no images are requested"""
        mock_anthropic_client.messages.create.return_value.content[0].text = "Just text, no images."
        
        with patch('illustrated_responses.Anthropic', return_value=mock_anthropic_client):
            generator = IllustratedResponseGenerator(anthropic_api_key="test")
            response = await generator.generate_illustrated_response("Simple question")
            
            assert response.text_response is not None
            assert len(response.images) == 0
    
    @pytest.mark.asyncio
    async def test_generate_illustrated_response_with_style(self, generator_with_mock):
        """Test response generation with image style"""
        response = await generator_with_mock.generate_illustrated_response(
            "Create an artistic image",
            image_provider=ImageProvider.MOCK,
            image_style=ImageStyle.WATERCOLOR
        )
        
        assert len(response.images) > 0
        # Check if style was applied (mock generator doesn't actually apply styles)
        assert response.metadata['image_style'] == ImageStyle.WATERCOLOR.value
    
    @pytest.mark.asyncio
    async def test_generate_illustrated_response_html_format(self, generator_with_mock):
        """Test response generation with HTML formatting"""
        response = await generator_with_mock.generate_illustrated_response(
            "Tell me about art",
            image_provider=ImageProvider.MOCK,
            response_format=ResponseFormat.HTML
        )
        
        assert response.formatted_response is not None
        assert "<div class='illustrated-response'>" in response.formatted_response
        assert "<img src=" in response.formatted_response
    
    @pytest.mark.asyncio
    async def test_generate_illustrated_response_markdown_format(self, generator_with_mock):
        """Test response generation with Markdown formatting"""
        response = await generator_with_mock.generate_illustrated_response(
            "Explain photosynthesis",
            image_provider=ImageProvider.MOCK,
            response_format=ResponseFormat.MARKDOWN
        )
        
        assert response.formatted_response is not None
        assert "## Generated Images" in response.formatted_response
        assert "![Generated image" in response.formatted_response
    
    @pytest.mark.asyncio
    async def test_generate_illustrated_response_json_format(self, generator_with_mock):
        """Test response generation with JSON formatting"""
        response = await generator_with_mock.generate_illustrated_response(
            "Describe space",
            image_provider=ImageProvider.MOCK,
            response_format=ResponseFormat.JSON
        )
        
        assert response.formatted_response is not None
        json_data = json.loads(response.formatted_response)
        assert 'text_response' in json_data
        assert 'images' in json_data
        assert 'generation_time' in json_data
    
    @pytest.mark.asyncio
    async def test_generate_illustrated_response_with_composition(self, generator_with_mock):
        """Test response generation with image composition"""
        # Mock Claude to generate multiple images
        generator_with_mock.client.messages.create.return_value.content[0].text = """
        Here's info about animals. 
        <function_call>create_image(A red lion)</function_call>
        <function_call>create_image(A blue elephant)</function_call>
        <function_call>create_image(A green parrot)</function_call>
        """
        
        response = await generator_with_mock.generate_illustrated_response(
            "Tell me about animals",
            image_provider=ImageProvider.MOCK,
            compose_images=True,
            composition_layout='grid'
        )
        
        assert len(response.images) > 1
        assert response.composed_image is not None
        assert response.metadata['composed_images'] is True
    
    @pytest.mark.asyncio
    async def test_generate_illustrated_response_with_text_overlay(self, generator_with_mock):
        """Test response generation with text overlays"""
        response = await generator_with_mock.generate_illustrated_response(
            "Create a landscape image",
            image_provider=ImageProvider.MOCK,
            add_text_overlay=True
        )
        
        assert len(response.images) > 0
        assert response.metadata['text_overlay_added'] is True
    
    @pytest.mark.asyncio
    async def test_generate_batch_responses(self, generator_with_mock):
        """Test batch response generation"""
        prompts = [
            "Tell me about cats",
            "Explain quantum physics",
            "Describe a forest"
        ]
        
        responses = await generator_with_mock.generate_batch_responses(prompts)
        
        assert len(responses) == 3
        for response in responses:
            assert isinstance(response, IllustratedResponse)
            assert response.text_response is not None
    
    @pytest.mark.asyncio
    async def test_generate_response_error_handling(self):
        """Test error handling in response generation"""
        with patch('illustrated_responses.Anthropic') as mock_anthropic:
            mock_anthropic.return_value.messages.create.side_effect = Exception("API Error")
            
            generator = IllustratedResponseGenerator(anthropic_api_key="test")
            response = await generator.generate_illustrated_response("test")
            
            assert "Error generating response" in response.text_response
            assert response.generation_time >= 0
    
    @pytest.mark.asyncio
    async def test_safety_filtering_in_generation(self):
        """Test safety filtering during response generation"""
        with patch('illustrated_responses.Anthropic') as mock_anthropic:
            mock_response = Mock()
            mock_response.content = [Mock()]
            mock_response.content[0].text = "Here's content. <function_call>create_image(nsfw explicit content)</function_call>"
            mock_anthropic.return_value.messages.create.return_value = mock_response
            
            generator = IllustratedResponseGenerator(
                anthropic_api_key="test",
                safety_level=SafetyLevel.STRICT
            )
            generator.add_image_generator(ImageProvider.MOCK, MockImageGenerator(generation_delay=0.1))
            
            response = await generator.generate_illustrated_response("test")
            
            # Should have no images due to safety filtering
            assert len(response.images) == 0 or all(img.error_message for img in response.images)


class TestHelperFunctions:
    """Test helper functions"""
    
    def test_create_mock_generator(self):
        """Test creating mock generator"""
        generator = create_mock_generator(generation_delay=0.2, failure_rate=0.1)
        assert isinstance(generator, MockImageGenerator)
        assert generator.generation_delay == 0.2
        assert generator.failure_rate == 0.1
    
    def test_create_production_generator_with_keys(self):
        """Test creating production generator with API keys"""
        generator = create_production_generator(
            anthropic_api_key="test_anthropic",
            stability_api_key="test_stability",
            openai_api_key="test_openai"
        )
        
        assert isinstance(generator, IllustratedResponseGenerator)
        assert ImageProvider.STABILITY_AI in generator.image_generators
        assert ImageProvider.OPENAI_DALLE in generator.image_generators
        assert ImageProvider.MOCK in generator.image_generators
    
    def test_create_production_generator_without_keys(self):
        """Test creating production generator without image API keys"""
        generator = create_production_generator(
            anthropic_api_key="test_anthropic"
        )
        
        assert isinstance(generator, IllustratedResponseGenerator)
        # Should still have mock generator
        assert ImageProvider.MOCK in generator.image_generators


class TestIntegration:
    """Integration tests"""
    
    @pytest.mark.asyncio
    async def test_full_workflow_mock(self):
        """Test full workflow with mock generators"""
        with patch('illustrated_responses.Anthropic') as mock_anthropic:
            # Set up mock Claude response
            mock_response = Mock()
            mock_response.content = [Mock()]
            mock_response.content[0].text = """
            Photosynthesis is a process used by plants to convert light energy into chemical energy.
            <function_call>create_image(A green plant with sunlight and chemical formulas)</function_call>
            <function_call>create_image(Microscopic view of chloroplasts in a leaf)</function_call>
            """
            mock_anthropic.return_value.messages.create.return_value = mock_response
            
            # Create generator
            generator = IllustratedResponseGenerator(
                anthropic_api_key="test",
                enable_caching=True
            )
            generator.add_image_generator(ImageProvider.MOCK, MockImageGenerator(generation_delay=0.1))
            
            # Generate response
            response = await generator.generate_illustrated_response(
                "Explain photosynthesis with illustrations",
                response_format=ResponseFormat.MARKDOWN,
                image_style=ImageStyle.WATERCOLOR,
                add_text_overlay=True
            )
            
            # Verify results
            assert "photosynthesis" in response.text_response.lower()
            assert len(response.images) == 2
            assert response.formatted_response is not None
            assert "## Generated Images" in response.formatted_response
            assert all(img.image_data for img in response.images if not img.error_message)
            assert response.generation_time > 0
    
    @pytest.mark.asyncio
    async def test_caching_integration(self):
        """Test caching integration"""
        temp_dir = tempfile.mkdtemp()
        
        try:
            with patch('illustrated_responses.Anthropic') as mock_anthropic:
                mock_response = Mock()
                mock_response.content = [Mock()]
                mock_response.content[0].text = "Test. <function_call>create_image(A red apple)</function_call>"
                mock_anthropic.return_value.messages.create.return_value = mock_response
                
                generator = IllustratedResponseGenerator(
                    anthropic_api_key="test",
                    cache_dir=temp_dir
                )
                generator.add_image_generator(ImageProvider.MOCK, MockImageGenerator(generation_delay=0.2))
                
                # First generation (should cache)
                response1 = await generator.generate_illustrated_response("test")
                assert len(response1.images) > 0
                assert not response1.images[0].cached
                
                # Second generation (should use cache)
                response2 = await generator.generate_illustrated_response("test")
                assert len(response2.images) > 0
                assert response2.images[0].cached
                
                # Cache should make second generation faster
                assert response2.images[0].generation_time < response1.images[0].generation_time
        
        finally:
            shutil.rmtree(temp_dir)


# Performance and stress tests
class TestPerformance:
    """Performance and stress tests"""
    
    @pytest.mark.asyncio
    async def test_concurrent_generations(self):
        """Test concurrent image generations"""
        with patch('illustrated_responses.Anthropic') as mock_anthropic:
            mock_response = Mock()
            mock_response.content = [Mock()]
            mock_response.content[0].text = "Test. <function_call>create_image(Test image)</function_call>"
            mock_anthropic.return_value.messages.create.return_value = mock_response
            
            generator = IllustratedResponseGenerator(anthropic_api_key="test")
            generator.add_image_generator(ImageProvider.MOCK, MockImageGenerator(generation_delay=0.1))
            
            # Generate multiple responses concurrently
            tasks = []
            for i in range(10):
                task = generator.generate_illustrated_response(f"Test prompt {i}")
                tasks.append(task)
            
            responses = await asyncio.gather(*tasks)
            
            assert len(responses) == 10
            for response in responses:
                assert response.text_response is not None
                assert len(response.images) > 0
    
    @pytest.mark.asyncio
    async def test_batch_processing_performance(self):
        """Test batch processing performance"""
        with patch('illustrated_responses.Anthropic') as mock_anthropic:
            mock_response = Mock()
            mock_response.content = [Mock()]
            mock_response.content[0].text = "Test response without images."
            mock_anthropic.return_value.messages.create.return_value = mock_response
            
            generator = IllustratedResponseGenerator(anthropic_api_key="test")
            
            prompts = [f"Test prompt {i}" for i in range(20)]
            
            import time
            start_time = time.time()
            responses = await generator.generate_batch_responses(prompts)
            elapsed = time.time() - start_time
            
            assert len(responses) == 20
            # Batch processing should be reasonably fast
            assert elapsed < 30  # 30 seconds for 20 responses


if __name__ == "__main__":
    # Run basic tests
    print("Running Illustrated Responses Test Suite")
    print("=" * 50)
    
    # Run async tests
    async def run_basic_tests():
        # Test mock generator
        print("Testing Mock Image Generator...")
        mock_gen = MockImageGenerator(generation_delay=0.1)
        result = await mock_gen.generate_image("A red car")
        assert result.image_data is not None
        print("✓ Mock generator working")
        
        # Test safety filter
        print("Testing Safety Filter...")
        filter = SafetyFilter(SafetyLevel.MODERATE)
        is_safe, filtered = filter.filter_prompt("A beautiful landscape")
        assert is_safe is True
        print("✓ Safety filter working")
        
        # Test image processor
        print("Testing Image Processor...")
        processor = ImageProcessor()
        # Create simple test image
        from PIL import Image
        from io import BytesIO
        image = Image.new('RGB', (100, 100), 'red')
        buffer = BytesIO()
        image.save(buffer, format='JPEG')
        test_image = buffer.getvalue()
        
        styled = processor.apply_style(test_image, ImageStyle.VINTAGE)
        assert styled is not None
        print("✓ Image processor working")
        
        print("\n✓ All basic tests passed!")
        print("Run 'pytest test_illustrated_responses.py -v' for comprehensive testing")
    
    asyncio.run(run_basic_tests())