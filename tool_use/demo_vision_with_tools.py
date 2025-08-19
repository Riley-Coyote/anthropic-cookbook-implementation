#!/usr/bin/env python3
"""
Vision with Tools Integration - Comprehensive Demo

This script demonstrates all the key features of the Vision with Tools integration:
- Single image analysis
- Batch processing
- Custom tool creation
- Error handling
- Performance monitoring
- Result validation
"""

import time
import sys
from pathlib import Path

# Add current directory to path for imports
sys.path.insert(0, str(Path(__file__).parent))

from vision_with_tools import (
    VisionToolIntegration,
    BaseTool,
    ToolResult,
    create_mock_image_data,
    analyze_image,
    VisionToolError
)


class SentimentAnalysisTool(BaseTool):
    """Custom tool that analyzes sentiment/mood in images"""
    
    @property
    def name(self) -> str:
        return "sentiment_analysis"
    
    @property
    def description(self) -> str:
        return "Analyzes emotional sentiment and mood in images"
    
    def execute(self, image_data, analysis, **kwargs) -> ToolResult:
        """Mock sentiment analysis"""
        import time
        start_time = time.time()
        
        # Mock sentiment analysis based on image properties
        sentiments = []
        
        if image_data.size:
            width, height = image_data.size
            if width > height:
                sentiments.append("dynamic")
            else:
                sentiments.append("calm")
        
        if "bright" in analysis.lower() or "colorful" in analysis.lower():
            sentiments.append("positive")
        else:
            sentiments.append("neutral")
        
        result = ToolResult(
            tool_name=self.name,
            success=True,
            result={
                "sentiment": sentiments[0] if sentiments else "neutral",
                "mood_indicators": sentiments,
                "confidence": 0.75
            },
            execution_time=time.time() - start_time
        )
        
        return result
    
    def can_handle(self, analysis: str, detected_objects) -> float:
        sentiment_keywords = ["mood", "emotion", "feeling", "sentiment", "atmosphere"]
        score = sum(1 for keyword in sentiment_keywords 
                   if keyword.lower() in analysis.lower()) / len(sentiment_keywords)
        return min(score * 2, 1.0)  # Boost score for sentiment-related content


def demo_basic_functionality():
    """Demonstrate basic vision with tools functionality"""
    print("🔍 DEMO 1: Basic Functionality")
    print("-" * 50)
    
    # Create mock image data
    image_data = create_mock_image_data("JPEG", (1024, 768), "demo_photo.jpg")
    print(f"Created mock image: {image_data.filename} ({image_data.format}, {image_data.size})")
    
    # Initialize integration
    integration = VisionToolIntegration()
    
    # Analyze image
    start_time = time.time()
    result = integration.analyze_and_use_tools(
        image_data.content,
        prompt="Analyze this photo and extract any text or metadata",
        max_tools=3
    )
    
    print(f"\n📊 Analysis Results:")
    print(f"   Processing time: {result.processing_time:.3f}s")
    print(f"   Image analysis: {result.image_analysis}")
    print(f"   Detected objects: {result.detected_objects}")
    print(f"   Tools suggested: {result.suggested_tools}")
    print(f"   Confidence scores: {result.confidence_scores}")
    
    print(f"\n🛠 Tool Results:")
    for tool_result in result.tool_results:
        status = "✅" if tool_result.success else "❌"
        print(f"   {status} {tool_result.tool_name}: {tool_result.execution_time:.3f}s")
        if tool_result.success and tool_result.result:
            # Show first key from result
            if isinstance(tool_result.result, dict) and tool_result.result:
                first_key = list(tool_result.result.keys())[0]
                print(f"      └─ {first_key}: {tool_result.result[first_key]}")
    
    # Validate result
    is_valid = integration.validate_result(result)
    print(f"\n✅ Result validation: {'PASSED' if is_valid else 'FAILED'}")
    
    return integration


def demo_custom_tool(integration):
    """Demonstrate custom tool creation and registration"""
    print("\n\n🎨 DEMO 2: Custom Tool Integration")
    print("-" * 50)
    
    # Create and register custom tool
    sentiment_tool = SentimentAnalysisTool()
    integration.tool_registry.register_tool(sentiment_tool)
    
    print(f"Registered custom tool: {sentiment_tool.name}")
    print(f"Description: {sentiment_tool.description}")
    
    # Test the custom tool with sentiment-related prompt
    image_data = create_mock_image_data("PNG", (800, 1200), "mood_image.png")
    
    result = integration.analyze_and_use_tools(
        image_data.content,
        prompt="Analyze the mood and emotional sentiment of this bright, colorful image",
        max_tools=4
    )
    
    print(f"\n📊 Analysis with Custom Tool:")
    print(f"   Tools used: {result.suggested_tools}")
    
    # Find our custom tool result
    sentiment_result = next((tr for tr in result.tool_results 
                           if tr.tool_name == "sentiment_analysis"), None)
    
    if sentiment_result and sentiment_result.success:
        print(f"   🎭 Sentiment Analysis:")
        print(f"      Sentiment: {sentiment_result.result['sentiment']}")
        print(f"      Mood indicators: {sentiment_result.result['mood_indicators']}")
        print(f"      Confidence: {sentiment_result.result['confidence']:.2f}")
    else:
        print("   🎭 Sentiment tool not selected or failed")


def demo_batch_processing(integration):
    """Demonstrate batch processing capabilities"""
    print("\n\n📦 DEMO 3: Batch Processing")
    print("-" * 50)
    
    # Create multiple mock images with different characteristics
    images = [
        create_mock_image_data("JPEG", (1920, 1080), "landscape.jpg"),
        create_mock_image_data("PNG", (400, 600), "portrait.png"),
        create_mock_image_data("GIF", (640, 480), "animation.gif"),
        create_mock_image_data("WebP", (1024, 1024), "square.webp")
    ]
    
    print(f"Created {len(images)} mock images for batch processing")
    
    # Process in batch
    start_time = time.time()
    image_contents = [img.content for img in images]
    
    results = integration.batch_analyze(
        image_contents,
        prompt="Analyze these diverse images",
        max_workers=2
    )
    
    batch_time = time.time() - start_time
    
    print(f"\n📊 Batch Processing Results:")
    print(f"   Total processing time: {batch_time:.3f}s")
    print(f"   Average time per image: {batch_time/len(results):.3f}s")
    print(f"   Results obtained: {len(results)}")
    
    for i, result in enumerate(results):
        filename = images[i].filename if i < len(images) else f"image_{i}"
        tools_used = len(result.tool_results)
        success_rate = sum(1 for tr in result.tool_results if tr.success) / max(tools_used, 1)
        print(f"   📄 {filename}: {tools_used} tools, {success_rate:.1%} success")


def demo_error_handling(integration):
    """Demonstrate error handling capabilities"""
    print("\n\n⚠️  DEMO 4: Error Handling")
    print("-" * 50)
    
    # Test various error scenarios
    error_scenarios = [
        ("Invalid input type", lambda: integration.analyze_and_use_tools(123)),
        ("Non-existent file", lambda: integration.analyze_and_use_tools("/nonexistent/file.jpg")),
        ("Invalid image data", lambda: integration.analyze_and_use_tools(b"not_an_image")),
    ]
    
    for scenario_name, test_func in error_scenarios:
        print(f"\n🧪 Testing: {scenario_name}")
        try:
            test_func()
            print(f"   ❌ Expected error but got success")
        except VisionToolError as e:
            print(f"   ✅ Caught VisionToolError: {type(e).__name__}")
        except Exception as e:
            print(f"   ⚠️  Caught other error: {type(e).__name__}: {e}")


def demo_performance_monitoring(integration):
    """Demonstrate performance monitoring features"""
    print("\n\n⏱️  DEMO 5: Performance Monitoring")
    print("-" * 50)
    
    # Create different sized images to test performance
    image_sizes = [
        (400, 300, "small"),
        (1024, 768, "medium"), 
        (1920, 1080, "large"),
        (3840, 2160, "xlarge")
    ]
    
    print("Performance test with different image sizes:")
    
    for width, height, size_name in image_sizes:
        image_data = create_mock_image_data("JPEG", (width, height), f"{size_name}.jpg")
        
        # Time the analysis
        start_time = time.time()
        result = integration.analyze_and_use_tools(
            image_data.content,
            prompt=f"Quick analysis of {size_name} image",
            max_tools=2
        )
        total_time = time.time() - start_time
        
        # Calculate tool execution time
        tool_time = sum(tr.execution_time for tr in result.tool_results)
        overhead = total_time - tool_time
        
        print(f"   📏 {size_name:>7} ({width}x{height}): "
              f"{total_time:.3f}s total, {tool_time:.3f}s tools, {overhead:.3f}s overhead")


def demo_tool_information(integration):
    """Demonstrate tool information and registry features"""
    print("\n\n🔧 DEMO 6: Tool Registry Information")
    print("-" * 50)
    
    tool_info = integration.get_tool_info()
    
    print(f"Available tools ({len(tool_info)}):")
    for name, info in tool_info.items():
        print(f"   🛠️  {name}:")
        print(f"      Description: {info['description']}")
    
    # Show tool selection for different analysis types
    test_analyses = [
        "This image contains text and documents",
        "Photo with people and cars in the scene", 
        "Colorful artwork with vibrant hues",
        "Technical metadata needed for this file"
    ]
    
    print(f"\n🎯 Tool Selection Examples:")
    for analysis in test_analyses:
        selected_tools = integration.tool_registry.select_tools(analysis, [], max_tools=2)
        tool_names = [tool.name for tool in selected_tools]
        print(f"   📝 '{analysis[:30]}...': {tool_names}")


def main():
    """Run all demonstrations"""
    print("🌟 Vision with Tools Integration - Comprehensive Demo")
    print("=" * 60)
    
    try:
        # Demo 1: Basic functionality
        integration = demo_basic_functionality()
        
        # Demo 2: Custom tools
        demo_custom_tool(integration)
        
        # Demo 3: Batch processing
        demo_batch_processing(integration)
        
        # Demo 4: Error handling
        demo_error_handling(integration)
        
        # Demo 5: Performance monitoring
        demo_performance_monitoring(integration)
        
        # Demo 6: Tool information
        demo_tool_information(integration)
        
        print("\n" + "=" * 60)
        print("🎉 All demonstrations completed successfully!")
        print("\n📋 Demo Summary:")
        print("   ✅ Basic functionality")
        print("   ✅ Custom tool integration")
        print("   ✅ Batch processing")
        print("   ✅ Error handling")
        print("   ✅ Performance monitoring")
        print("   ✅ Tool registry features")
        
        print("\n💡 Key Takeaways:")
        print("   • The system successfully processes images and selects appropriate tools")
        print("   • Custom tools can be easily integrated")
        print("   • Batch processing scales well with multiple workers")
        print("   • Comprehensive error handling provides robust operation")
        print("   • Performance monitoring helps optimize usage")
        print("   • Tool registry provides flexible tool management")
        
    except Exception as e:
        print(f"\n❌ Demo failed with error: {e}")
        import traceback
        traceback.print_exc()
        return 1
    
    return 0


if __name__ == "__main__":
    sys.exit(main())