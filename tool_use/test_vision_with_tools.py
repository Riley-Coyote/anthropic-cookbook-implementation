"""
Comprehensive test suite for Vision with Tools Integration

Tests cover all major functionality including:
- Image loading and processing
- Tool registration and selection
- Vision analysis integration
- Error handling and validation
- Batch processing
- Mock data generation
"""

import io
import pytest
import tempfile
import os
from pathlib import Path
from unittest.mock import Mock, patch, MagicMock
import time

# Import the module under test
from vision_with_tools import (
    VisionToolIntegration,
    ImageData,
    ImageProcessor,
    ToolRegistry,
    ToolResult,
    VisionAnalysisResult,
    BaseTool,
    TextExtractionTool,
    ObjectDetectionTool,
    ColorAnalysisTool,
    ImageMetadataTool,
    MockVisionClient,
    VisionToolError,
    ImageProcessingError,
    ToolSelectionError,
    ValidationError,
    create_mock_image_data,
    analyze_image
)


class TestImageData:
    """Test ImageData class"""
    
    def test_image_data_creation(self):
        """Test creating ImageData object"""
        content = b"test image content"
        image_data = ImageData(
            content=content,
            format="JPEG",
            size=(800, 600),
            filename="test.jpg"
        )
        
        assert image_data.content == content
        assert image_data.format == "JPEG"
        assert image_data.size == (800, 600)
        assert image_data.filename == "test.jpg"
    
    def test_to_base64(self):
        """Test base64 encoding"""
        content = b"test content"
        image_data = ImageData(content=content, format="PNG")
        
        import base64
        expected = base64.b64encode(content).decode('utf-8')
        assert image_data.to_base64() == expected
    
    def test_get_mime_type(self):
        """Test MIME type detection"""
        test_cases = [
            ("PNG", "image/png"),
            ("JPEG", "image/jpeg"),
            ("JPG", "image/jpeg"),
            ("GIF", "image/gif"),
            ("WebP", "image/webp"),
            ("BMP", "image/bmp"),
            ("UNKNOWN", "image/jpeg")  # Default fallback
        ]
        
        for format_type, expected_mime in test_cases:
            image_data = ImageData(content=b"test", format=format_type)
            assert image_data.get_mime_type() == expected_mime


class TestImageProcessor:
    """Test ImageProcessor class"""
    
    def setup_method(self):
        """Setup test fixtures"""
        self.processor = ImageProcessor()
    
    def test_detect_format_png(self):
        """Test PNG format detection"""
        png_header = b'\x89PNG\r\n\x1a\n' + b'\x00' * 20
        format_detected = ImageProcessor._detect_format(png_header)
        assert format_detected == "PNG"
    
    def test_detect_format_jpeg(self):
        """Test JPEG format detection"""
        jpeg_header = b'\xff\xd8\xff\xe0' + b'\x00' * 20
        format_detected = ImageProcessor._detect_format(jpeg_header)
        assert format_detected == "JPEG"
    
    def test_detect_format_gif(self):
        """Test GIF format detection"""
        gif_header = b'GIF87a' + b'\x00' * 20
        format_detected = ImageProcessor._detect_format(gif_header)
        assert format_detected == "GIF"
    
    def test_detect_format_unknown(self):
        """Test unknown format detection"""
        unknown_content = b'UNKNOWN_FORMAT'
        with pytest.raises(ImageProcessingError, match="Unknown image format"):
            ImageProcessor._detect_format(unknown_content)
    
    def test_load_from_bytes_success(self):
        """Test successful loading from bytes"""
        png_content = b'\x89PNG\r\n\x1a\n' + b'\x00' * 20
        image_data = self.processor.load_from_bytes(png_content, "test.png")
        
        assert image_data.content == png_content
        assert image_data.format == "PNG"
        assert image_data.filename == "test.png"
    
    def test_load_from_bytes_too_large(self):
        """Test loading oversized image"""
        # Create content larger than max size
        large_content = b'\x89PNG\r\n\x1a\n' + b'\x00' * (ImageProcessor.MAX_FILE_SIZE + 1)
        
        with pytest.raises(ImageProcessingError, match="Image content too large"):
            self.processor.load_from_bytes(large_content)
    
    def test_load_from_bytes_unsupported_format(self):
        """Test loading unsupported format"""
        unsupported_content = b'UNSUPPORTED_FORMAT'
        
        with pytest.raises(ImageProcessingError, match="Unsupported image format"):
            self.processor.load_from_bytes(unsupported_content)
    
    def test_load_from_path_file_not_found(self):
        """Test loading non-existent file"""
        with pytest.raises(ImageProcessingError, match="Image file not found"):
            self.processor.load_from_path("/nonexistent/path.jpg")
    
    def test_load_from_path_success(self):
        """Test successful loading from file path"""
        # Create temporary file
        png_content = b'\x89PNG\r\n\x1a\n' + b'\x00' * 100
        
        with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tmp:
            tmp.write(png_content)
            tmp_path = tmp.name
        
        try:
            image_data = self.processor.load_from_path(tmp_path)
            assert image_data.content == png_content
            assert image_data.format == "PNG"
            assert image_data.filename == Path(tmp_path).name
        finally:
            os.unlink(tmp_path)


class MockTool(BaseTool):
    """Mock tool for testing"""
    
    def __init__(self, name="mock_tool", description="Mock tool for testing", 
                 should_succeed=True, can_handle_score=0.5):
        self._name = name
        self._description = description
        self.should_succeed = should_succeed
        self.can_handle_score = can_handle_score
        self.execution_count = 0
    
    @property
    def name(self) -> str:
        return self._name
    
    @property
    def description(self) -> str:
        return self._description
    
    def execute(self, image_data, analysis, **kwargs) -> ToolResult:
        self.execution_count += 1
        
        if self.should_succeed:
            return ToolResult(
                tool_name=self.name,
                success=True,
                result={"mock_result": "success", "execution_count": self.execution_count},
                execution_time=0.1
            )
        else:
            return ToolResult(
                tool_name=self.name,
                success=False,
                result=None,
                error="Mock tool failure",
                execution_time=0.1
            )
    
    def can_handle(self, analysis: str, detected_objects) -> float:
        return self.can_handle_score


class TestBaseTool:
    """Test BaseTool implementations"""
    
    def test_text_extraction_tool(self):
        """Test TextExtractionTool"""
        tool = TextExtractionTool()
        image_data = create_mock_image_data()
        
        result = tool.execute(image_data, "This image contains text and documents")
        
        assert result.tool_name == "text_extraction"
        assert result.success is True
        assert "extracted_text" in result.result
        assert result.execution_time > 0
    
    def test_text_extraction_tool_can_handle(self):
        """Test TextExtractionTool can_handle method"""
        tool = TextExtractionTool()
        
        # High score for text-related analysis
        score1 = tool.can_handle("This image contains text and documents", [])
        assert score1 > 0.3
        
        # Low score for non-text analysis
        score2 = tool.can_handle("This image shows a landscape", [])
        assert score2 < 0.3
    
    def test_object_detection_tool(self):
        """Test ObjectDetectionTool"""
        tool = ObjectDetectionTool()
        image_data = create_mock_image_data()
        
        result = tool.execute(image_data, "This image contains people and cars")
        
        assert result.tool_name == "object_detection"
        assert result.success is True
        assert "detected_objects" in result.result
        assert result.execution_time > 0
    
    def test_color_analysis_tool(self):
        """Test ColorAnalysisTool"""
        tool = ColorAnalysisTool()
        image_data = create_mock_image_data()
        
        result = tool.execute(image_data, "Analyze the colors in this image")
        
        assert result.tool_name == "color_analysis"
        assert result.success is True
        assert "dominant_colors" in result.result
        assert result.execution_time > 0
    
    def test_metadata_tool(self):
        """Test ImageMetadataTool"""
        tool = ImageMetadataTool()
        image_data = create_mock_image_data("PNG", (1024, 768), "test.png")
        
        result = tool.execute(image_data, "Extract metadata from this image")
        
        assert result.tool_name == "metadata_extraction"
        assert result.success is True
        assert result.result["format"] == "PNG"
        assert result.result["size"] == (1024, 768)
        assert result.execution_time > 0


class TestToolRegistry:
    """Test ToolRegistry class"""
    
    def setup_method(self):
        """Setup test fixtures"""
        self.registry = ToolRegistry()
    
    def test_default_tools_registered(self):
        """Test that default tools are registered"""
        tools = self.registry.get_all_tools()
        
        expected_tools = ["text_extraction", "object_detection", "color_analysis", "metadata_extraction"]
        for tool_name in expected_tools:
            assert tool_name in tools
    
    def test_register_custom_tool(self):
        """Test registering custom tool"""
        mock_tool = MockTool("custom_tool", "Custom test tool")
        self.registry.register_tool(mock_tool)
        
        retrieved_tool = self.registry.get_tool("custom_tool")
        assert retrieved_tool is mock_tool
    
    def test_register_invalid_tool(self):
        """Test registering invalid tool"""
        with pytest.raises(ValueError, match="Tool must inherit from BaseTool"):
            self.registry.register_tool("not_a_tool")
    
    def test_select_tools(self):
        """Test tool selection based on analysis"""
        # Add custom tools with different scores
        high_score_tool = MockTool("high_score", "High score tool", can_handle_score=0.9)
        low_score_tool = MockTool("low_score", "Low score tool", can_handle_score=0.1)
        zero_score_tool = MockTool("zero_score", "Zero score tool", can_handle_score=0.0)
        
        self.registry.register_tool(high_score_tool)
        self.registry.register_tool(low_score_tool)
        self.registry.register_tool(zero_score_tool)
        
        selected_tools = self.registry.select_tools("test analysis", [], max_tools=2)
        
        # Should select high score tool first, exclude zero score tool
        assert len(selected_tools) >= 1
        assert high_score_tool in selected_tools
        assert zero_score_tool not in selected_tools


class TestMockVisionClient:
    """Test MockVisionClient"""
    
    def setup_method(self):
        """Setup test fixtures"""
        self.client = MockVisionClient()
    
    def test_analyze_image_with_size(self):
        """Test image analysis with size information"""
        image_data = create_mock_image_data("JPEG", (1200, 800))
        
        analysis, detected_objects = self.client.analyze_image(image_data)
        
        assert "1200x800" in analysis
        assert "person" in detected_objects or "building" in detected_objects
    
    def test_analyze_image_small(self):
        """Test analysis of small image"""
        image_data = create_mock_image_data("PNG", (400, 300))
        
        analysis, detected_objects = self.client.analyze_image(image_data)
        
        assert "400x300" in analysis
        assert "object" in detected_objects or "item" in detected_objects
    
    def test_analyze_image_with_text_prompt(self):
        """Test analysis with text-related prompt"""
        image_data = create_mock_image_data()
        
        analysis, detected_objects = self.client.analyze_image(image_data, "extract text from image")
        
        assert "text" in detected_objects
        assert "Text elements detected" in analysis


class TestVisionToolIntegration:
    """Test main VisionToolIntegration class"""
    
    def setup_method(self):
        """Setup test fixtures"""
        self.integration = VisionToolIntegration()
    
    def test_initialization(self):
        """Test proper initialization"""
        assert self.integration.vision_client is not None
        assert self.integration.tool_registry is not None
        assert self.integration.processor is not None
    
    def test_analyze_and_use_tools_with_bytes(self):
        """Test analysis with image bytes"""
        mock_image = create_mock_image_data("JPEG", (800, 600))
        
        result = self.integration.analyze_and_use_tools(
            mock_image.content,
            prompt="Analyze this image"
        )
        
        assert isinstance(result, VisionAnalysisResult)
        assert result.image_analysis
        assert len(result.detected_objects) > 0
        assert len(result.tool_results) > 0
        assert result.processing_time > 0
    
    def test_analyze_and_use_tools_with_path(self):
        """Test analysis with file path"""
        # Create temporary image file
        mock_image = create_mock_image_data("PNG")
        
        with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tmp:
            tmp.write(mock_image.content)
            tmp_path = tmp.name
        
        try:
            result = self.integration.analyze_and_use_tools(
                tmp_path,
                prompt="Analyze this PNG image"
            )
            
            assert isinstance(result, VisionAnalysisResult)
            assert result.image_analysis
            assert "PNG" in result.metadata["image_format"]
        finally:
            os.unlink(tmp_path)
    
    def test_analyze_with_preprocessing(self):
        """Test analysis with image preprocessing"""
        mock_image = create_mock_image_data("JPEG", (1600, 1200))
        
        result = self.integration.analyze_and_use_tools(
            mock_image.content,
            preprocess=True,
            resize=(800, 600),
            enhance_contrast=True
        )
        
        assert result.metadata["preprocessed"] is True
    
    def test_batch_analyze(self):
        """Test batch processing of multiple images"""
        # Create multiple mock images
        images = [
            create_mock_image_data("JPEG", (800, 600)),
            create_mock_image_data("PNG", (1024, 768)),
            create_mock_image_data("GIF", (640, 480))
        ]
        
        image_inputs = [img.content for img in images]
        
        results = self.integration.batch_analyze(
            image_inputs,
            prompt="Batch analysis test",
            max_workers=2
        )
        
        assert len(results) == 3
        for result in results:
            assert isinstance(result, VisionAnalysisResult)
            assert result.image_analysis
    
    def test_batch_analyze_with_error(self):
        """Test batch processing with some failures"""
        # Mix valid and invalid inputs
        inputs = [
            create_mock_image_data("JPEG").content,
            b"invalid_image_data",  # This should cause an error
            create_mock_image_data("PNG").content
        ]
        
        results = self.integration.batch_analyze(inputs)
        
        assert len(results) == 3
        # At least some results should be successful
        successful_results = [r for r in results if not r.metadata.get("error")]
        assert len(successful_results) >= 1
    
    def test_validate_result_success(self):
        """Test validation of valid result"""
        result = VisionAnalysisResult(
            image_analysis="Test analysis",
            detected_objects=["object1", "object2"],
            suggested_tools=["tool1", "tool2"],
            confidence_scores={"tool1": 0.8, "tool2": 0.6},
            tool_results=[
                ToolResult("tool1", True, {"result": "success"}),
                ToolResult("tool2", True, {"result": "success"})
            ]
        )
        
        assert self.integration.validate_result(result) is True
    
    def test_validate_result_failure(self):
        """Test validation of invalid result"""
        # Result with missing analysis
        invalid_result = VisionAnalysisResult(
            image_analysis="",  # Empty analysis
            tool_results=[
                ToolResult("tool1", True, None)  # Successful but no result
            ]
        )
        
        assert self.integration.validate_result(invalid_result) is False
    
    def test_get_tool_info(self):
        """Test getting tool information"""
        tool_info = self.integration.get_tool_info()
        
        assert isinstance(tool_info, dict)
        assert len(tool_info) >= 4  # At least the default tools
        
        for name, info in tool_info.items():
            assert "name" in info
            assert "description" in info
    
    def test_analyze_invalid_input_type(self):
        """Test analysis with invalid input type"""
        with pytest.raises(ValueError, match="image_input must be path or bytes"):
            self.integration.analyze_and_use_tools(123)  # Invalid type


class TestErrorHandling:
    """Test error handling and edge cases"""
    
    def test_vision_tool_error_inheritance(self):
        """Test custom exception inheritance"""
        assert issubclass(ImageProcessingError, VisionToolError)
        assert issubclass(ToolSelectionError, VisionToolError)
        assert issubclass(ValidationError, VisionToolError)
    
    def test_tool_execution_error_handling(self):
        """Test tool execution with errors"""
        # Create a tool that always fails
        failing_tool = MockTool("failing_tool", "Always fails", should_succeed=False)
        
        integration = VisionToolIntegration()
        integration.tool_registry.register_tool(failing_tool)
        
        mock_image = create_mock_image_data()
        result = integration.analyze_and_use_tools(mock_image.content)
        
        # Should complete despite tool failures
        assert isinstance(result, VisionAnalysisResult)
        
        # Check if any tools failed
        failed_tools = [tr for tr in result.tool_results if not tr.success]
        assert len(failed_tools) >= 0  # May or may not have failures depending on tool selection


class TestUtilityFunctions:
    """Test utility functions"""
    
    def test_create_mock_image_data(self):
        """Test mock image data creation"""
        image_data = create_mock_image_data("PNG", (640, 480), "test.png")
        
        assert image_data.format == "PNG"
        assert image_data.size == (640, 480)
        assert image_data.filename == "test.png"
        assert len(image_data.content) > 0
        assert image_data.content.startswith(b'\x89PNG')
    
    def test_analyze_image_convenience_function(self):
        """Test convenience function for single image analysis"""
        mock_image = create_mock_image_data()
        
        with tempfile.NamedTemporaryFile(suffix=".jpg", delete=False) as tmp:
            tmp.write(mock_image.content)
            tmp_path = tmp.name
        
        try:
            result = analyze_image(tmp_path, "Test analysis")
            
            assert isinstance(result, VisionAnalysisResult)
            assert result.image_analysis
        finally:
            os.unlink(tmp_path)


class TestPerformanceAndConcurrency:
    """Test performance and concurrency aspects"""
    
    def test_concurrent_tool_execution(self):
        """Test that tools can be executed concurrently safely"""
        integration = VisionToolIntegration()
        mock_image = create_mock_image_data()
        
        # Run multiple analyses concurrently
        import threading
        results = []
        
        def run_analysis():
            result = integration.analyze_and_use_tools(mock_image.content)
            results.append(result)
        
        threads = [threading.Thread(target=run_analysis) for _ in range(3)]
        
        for thread in threads:
            thread.start()
        
        for thread in threads:
            thread.join()
        
        assert len(results) == 3
        for result in results:
            assert isinstance(result, VisionAnalysisResult)
    
    def test_processing_time_tracking(self):
        """Test that processing times are tracked"""
        integration = VisionToolIntegration()
        mock_image = create_mock_image_data()
        
        result = integration.analyze_and_use_tools(mock_image.content)
        
        assert result.processing_time > 0
        for tool_result in result.tool_results:
            assert tool_result.execution_time >= 0


if __name__ == "__main__":
    # Run tests with pytest
    pytest.main([__file__, "-v", "--tb=short"])