# Multimodal Claude Implementation

Production-ready implementations of multimodal capabilities using Claude's vision features, based on the [Anthropic Cookbook](https://github.com/anthropics/anthropic-cookbook) multimodal examples.

## Overview

This package provides comprehensive tools for working with images and documents using Claude's vision capabilities. It includes modules for basic vision tasks, advanced techniques, text transcription, chart analysis, and multi-agent coordination.

## Features

### 🖼️ Basic Vision Capabilities
- Image analysis from files and URLs
- Creative content generation from images
- Multi-image comparison and analysis
- Structured data extraction from images

### 🎯 Advanced Vision Techniques
- Expert role assignment for improved accuracy
- Few-shot learning with visual examples
- Visual prompting and chain-of-thought reasoning
- Color-aware analysis and verification

### 📝 Text Transcription
- Typed text extraction from images
- Handwritten text recognition
- Form processing and structured data extraction
- Multi-language support with translation

### 📊 Chart & Graph Analysis
- Chart data extraction and analysis
- PDF slide deck processing
- Financial data extraction
- Presentation narration and comparison

### 🤖 Sub-Agent Coordination
- Multi-agent document analysis
- Parallel processing of image collections
- Complex multi-stage analysis workflows
- Comparative analysis across sources

## Installation

```bash
pip install anthropic pillow pymupdf httpx
```

For development and testing:
```bash
pip install pytest pytest-asyncio
```

## Quick Start

### Basic Image Analysis

```python
from multimodal import VisionClient

# Initialize client
client = VisionClient(api_key="your-api-key")

# Analyze an image
result = client.analyze_image_from_path(
    "path/to/image.jpg", 
    "What do you see in this image?"
)
print(result)

# Generate creative content
sonnet = client.generate_creative_content(
    "path/to/image.jpg", 
    content_type="sonnet"
)
print(sonnet)
```

### Enhanced Vision with Best Practices

```python
from multimodal import EnhancedVisionClient

# Initialize enhanced client
client = EnhancedVisionClient()

# Count objects with expert prompting
count_result = client.count_objects_accurately(
    "path/to/image.jpg",
    object_type="dogs",
    use_expert_prompt=True
)

# Few-shot recognition
examples = [
    ("example1.jpg", "This is a red car"),
    ("example2.jpg", "This is a blue car")
]
result = client.few_shot_recognition(
    examples=examples,
    target_image="new_car.jpg",
    task_description="What color is this car?"
)
```

### Text Transcription

```python
from multimodal import TextTranscriber

# Initialize transcriber
transcriber = TextTranscriber()

# Transcribe typed text
text = transcriber.transcribe_typed_text("document.jpg")

# Extract structured data from forms
schema = {
    "name": "Person's full name",
    "date": "Document date",
    "amount": "Total amount"
}
data = transcriber.extract_structured_data("form.jpg", schema)

# Process receipts
receipt_data = transcriber.extract_key_information("receipt.jpg", "receipt")
```

### Chart and Graph Analysis

```python
from multimodal import ChartAnalyzer

# Initialize analyzer (requires PDF support)
analyzer = ChartAnalyzer()

# Analyze chart from image
analysis = analyzer.analyze_chart_from_image(
    "chart.png",
    "What trends do you see in this data?"
)

# Extract data points
data_points = analyzer.extract_data_points("chart.png", "bar")

# Analyze presentation PDF
presentation_analysis = analyzer.analyze_chart_from_pdf(
    "presentation.pdf",
    "Summarize the key financial metrics"
)
```

### Sub-Agent Coordination

```python
from multimodal import SubAgentCoordinator

# Initialize coordinator
coordinator = SubAgentCoordinator()

# Analyze financial documents
results = coordinator.analyze_financial_documents(
    document_urls=[
        "https://example.com/q1_report.pdf",
        "https://example.com/q2_report.pdf"
    ],
    question="How did revenue change quarter over quarter?"
)

# Process image collection
collection_results = coordinator.analyze_image_collection(
    image_paths=["img1.jpg", "img2.jpg", "img3.jpg"],
    analysis_task="Identify the main objects in each image"
)
```

## Module Documentation

### Basic Vision (`basic_vision`)

**VisionClient**: Core client for Claude vision API interactions
- `analyze_image_from_path()`: Analyze images from file paths
- `analyze_image_from_url()`: Analyze images from URLs  
- `analyze_multiple_images()`: Process multiple images together
- `describe_image()`: Generate image descriptions
- `generate_creative_content()`: Create stories, poems, etc.

**ImageProcessor**: High-level image processing pipeline
- `process_image_batch()`: Process multiple images in parallel
- `analyze_image_collection()`: Analyze entire directories
- `extract_structured_data()`: Extract specific data fields
- `compare_images()`: Compare multiple images
- `validate_image_quality()`: Assess image quality

### Best Practices (`best_practices`)

**EnhancedVisionClient**: Implements advanced vision techniques
- `count_objects_accurately()`: Expert-prompted object counting
- `few_shot_recognition()`: Learning from examples
- `visual_prompting()`: Process images with visual cues
- `chain_of_thought_analysis()`: Step-by-step reasoning
- `color_aware_analysis()`: Enhanced color understanding

### Text Transcription (`text_transcription`)

**TextTranscriber**: Advanced text extraction from images
- `transcribe_typed_text()`: Extract printed text
- `transcribe_handwritten_text()`: Process handwritten content
- `transcribe_form()`: Extract form data
- `extract_structured_data()`: Custom data extraction
- `document_qa()`: Ask questions about documents
- `extract_key_information()`: Extract predefined data types

### Chart Reading (`chart_reading`)

**ChartAnalyzer**: Analyze charts, graphs, and presentations
- `analyze_chart_from_image()`: Process chart images
- `analyze_chart_from_pdf()`: Process PDF documents
- `extract_data_points()`: Extract numerical data
- `calculate_metrics()`: Compute derived metrics
- `narrate_presentation()`: Create presentation narratives

### Sub-Agents (`sub_agents`)

**SubAgentCoordinator**: Coordinate multiple Claude instances
- `analyze_financial_documents()`: Multi-document financial analysis
- `analyze_image_collection()`: Parallel image processing
- `multi_stage_analysis()`: Sequential analysis stages
- `comparative_analysis()`: Cross-source comparisons

### Utilities (`utils`)

**ImageUtils**: Image processing utilities
- `resize_image()`: Resize while maintaining aspect ratio
- `pdf_to_images()`: Convert PDF pages to images
- `validate_image_format()`: Check image validity
- `optimize_image_quality()`: Compress images

**EncodingUtils**: Encoding and format utilities
- `encode_image_from_path()`: Base64 encode images
- `encode_image_from_url()`: Download and encode from URLs
- `get_media_type()`: Detect file media types
- `create_image_message()`: Format for Claude API

## Error Handling

The package includes comprehensive error handling:

```python
try:
    result = client.analyze_image_from_path("nonexistent.jpg", "Describe this")
except FileNotFoundError:
    print("Image file not found")
except Exception as e:
    print(f"Analysis failed: {e}")
```

## Testing

Run the test suite:

```bash
# Run all tests
pytest multimodal/tests/

# Run specific test file
pytest multimodal/tests/test_basic_vision.py

# Run with coverage
pytest multimodal/tests/ --cov=multimodal
```

## Configuration

### API Keys

Set your Anthropic API key:
```bash
export ANTHROPIC_API_KEY="your-api-key-here"
```

Or pass it directly:
```python
client = VisionClient(api_key="your-api-key")
```

### Model Selection

Choose different Claude models:
```python
# Use different models for different tasks
basic_client = VisionClient(model="claude-3-haiku-20240307")  # Faster, cheaper
advanced_client = VisionClient(model="claude-3-opus-20240229")  # More capable
```

### PDF Support

For PDF analysis, the package uses Claude's beta PDF feature:
```python
# PDF support requires beta header (handled automatically)
analyzer = ChartAnalyzer()
result = analyzer.analyze_chart_from_pdf("document.pdf", "Analyze this chart")
```

## Performance Tips

1. **Batch Processing**: Use parallel processing for multiple images
2. **Image Optimization**: Resize large images before processing
3. **Model Selection**: Use Haiku for simple tasks, Opus for complex analysis
4. **Caching**: Cache results for repeated analysis of the same content

## Examples

See the `/examples` directory for complete usage examples:
- `basic_usage.py`: Getting started examples
- `advanced_techniques.py`: Best practices implementation
- `document_processing.py`: Text extraction workflows
- `chart_analysis.py`: Data visualization analysis
- `multi_agent.py`: Sub-agent coordination examples

## Contributing

1. Fork the repository
2. Create a feature branch
3. Add tests for new functionality
4. Run the test suite
5. Submit a pull request

## License

This project is licensed under the MIT License. See LICENSE file for details.

## Acknowledgments

Based on the [Anthropic Cookbook](https://github.com/anthropics/anthropic-cookbook) multimodal examples. Special thanks to the Anthropic team for providing comprehensive examples and best practices.