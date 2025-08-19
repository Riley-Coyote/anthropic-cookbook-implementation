"""
Basic usage examples for the multimodal package.

This file demonstrates the fundamental capabilities of the multimodal package,
showing how to get started with image analysis using Claude's vision capabilities.
"""

import os
from pathlib import Path

# Uncomment these imports when running with the actual package
# from multimodal import VisionClient, ImageProcessor
# from multimodal.utils import ImageUtils

def basic_image_analysis_example():
    """
    Example: Basic image analysis from file path and URL.
    """
    print("=== Basic Image Analysis ===")
    
    # Initialize the vision client
    client = VisionClient()
    
    # Example 1: Analyze an image from file path
    print("1. Analyzing image from file path...")
    try:
        # Replace with your actual image path
        image_path = "sample_images/sunset.jpg"
        
        # Basic description
        description = client.describe_image(image_path, detail_level="medium")
        print(f"Description: {description}\n")
        
        # Ask specific questions
        analysis = client.analyze_image_from_path(
            image_path, 
            "What colors are prominent in this image?"
        )
        print(f"Color analysis: {analysis}\n")
        
    except FileNotFoundError:
        print("Sample image not found. Please provide a valid image path.\n")
    
    # Example 2: Analyze an image from URL
    print("2. Analyzing image from URL...")
    try:
        image_url = "https://upload.wikimedia.org/wikipedia/commons/thumb/c/ca/Machu_Picchu%2C_Peru_%282018%29.jpg/640px-Machu_Picchu%2C_Peru_%282018%29.jpg"
        
        description = client.analyze_image_from_url(
            image_url, 
            "Describe this image in two sentences."
        )
        print(f"URL analysis: {description}\n")
        
    except Exception as e:
        print(f"URL analysis failed: {e}\n")


def creative_content_generation_example():
    """
    Example: Generate creative content from images.
    """
    print("=== Creative Content Generation ===")
    
    client = VisionClient()
    
    # Replace with your actual image path
    image_path = "sample_images/landscape.jpg"
    
    if not os.path.exists(image_path):
        print("Sample image not found. Creating a placeholder...")
        print("Please provide a valid image path for this example.\n")
        return
    
    print("Generating creative content from image...")
    
    # Generate different types of creative content
    content_types = ["story", "poem", "haiku", "sonnet"]
    
    for content_type in content_types:
        try:
            print(f"\n--- {content_type.title()} ---")
            content = client.generate_creative_content(image_path, content_type)
            print(content)
        except Exception as e:
            print(f"Failed to generate {content_type}: {e}")


def multiple_image_analysis_example():
    """
    Example: Analyze multiple images together.
    """
    print("=== Multiple Image Analysis ===")
    
    client = VisionClient()
    
    # Sample image paths (replace with actual paths)
    image_paths = [
        "sample_images/image1.jpg",
        "sample_images/image2.jpg", 
        "sample_images/image3.jpg"
    ]
    
    # Filter to existing images
    existing_images = [path for path in image_paths if os.path.exists(path)]
    
    if len(existing_images) < 2:
        print("Need at least 2 images for comparison. Please provide valid image paths.\n")
        return
    
    print(f"Comparing {len(existing_images)} images...")
    
    try:
        # Compare multiple images
        comparison = client.analyze_multiple_images(
            existing_images,
            "Compare these images and identify their similarities and differences."
        )
        print(f"Comparison result: {comparison}\n")
        
    except Exception as e:
        print(f"Comparison failed: {e}\n")


def batch_processing_example():
    """
    Example: Process multiple images in batch with ImageProcessor.
    """
    print("=== Batch Processing ===")
    
    processor = ImageProcessor()
    
    # Sample image directory (replace with actual directory)
    image_directory = "sample_images/"
    
    if not os.path.exists(image_directory):
        print("Sample image directory not found. Please provide a valid directory.\n")
        return
    
    print("Processing image collection...")
    
    try:
        # Analyze entire image collection
        results = processor.analyze_image_collection(
            image_directory,
            "What is the main subject of this image?",
            file_patterns=["*.jpg", "*.png", "*.jpeg"]
        )
        
        print(f"Summary: {results['summary']}")
        print(f"Total images: {results['total_images']}")
        print(f"Successful: {results['successful']}")
        print(f"Failed: {results['failed']}\n")
        
        # Show individual results
        for result in results['results'][:3]:  # Show first 3 results
            if result['status'] == 'success':
                print(f"Image: {Path(result['image_path']).name}")
                print(f"Analysis: {result['analysis'][:100]}...\n")
        
    except Exception as e:
        print(f"Batch processing failed: {e}\n")


def structured_data_extraction_example():
    """
    Example: Extract structured data from images.
    """
    print("=== Structured Data Extraction ===")
    
    processor = ImageProcessor()
    
    # Sample image with text/data (replace with actual path)
    data_image_path = "sample_images/business_card.jpg"
    
    if not os.path.exists(data_image_path):
        print("Sample data image not found. Please provide a valid image path.\n")
        return
    
    print("Extracting structured data...")
    
    try:
        # Define schema for data extraction
        schema = {
            "name": "Person's full name",
            "title": "Job title or position",
            "company": "Company or organization name",
            "phone": "Phone number",
            "email": "Email address"
        }
        
        # Extract structured data
        extracted_data = processor.extract_structured_data(
            data_image_path, 
            schema, 
            output_format="json"
        )
        
        print("Extracted data:")
        if isinstance(extracted_data, dict):
            for key, value in extracted_data.items():
                if key != "raw_response":
                    print(f"  {key}: {value}")
        else:
            print(f"  Raw response: {extracted_data}")
        
        print()
        
    except Exception as e:
        print(f"Data extraction failed: {e}\n")


def image_quality_validation_example():
    """
    Example: Validate image quality and get recommendations.
    """
    print("=== Image Quality Validation ===")
    
    processor = ImageProcessor()
    
    # Sample image for quality assessment
    test_image = "sample_images/test_quality.jpg"
    
    if not os.path.exists(test_image):
        print("Sample image not found. Please provide a valid image path.\n")
        return
    
    print("Validating image quality...")
    
    try:
        quality_report = processor.validate_image_quality(test_image)
        
        print("Technical Analysis:")
        tech = quality_report.get("technical", {})
        print(f"  Valid format: {tech.get('valid_format', 'Unknown')}")
        print(f"  Dimensions: {tech.get('width', '?')} x {tech.get('height', '?')}")
        print(f"  Aspect ratio: {tech.get('aspect_ratio', '?')}")
        
        print("\nVisual Assessment:")
        visual = quality_report.get("visual_assessment", "No assessment available")
        print(f"  {visual[:200]}...")
        
        print()
        
    except Exception as e:
        print(f"Quality validation failed: {e}\n")


def main():
    """
    Run all basic usage examples.
    """
    print("Multimodal Package - Basic Usage Examples")
    print("=" * 50)
    
    # Check if API key is set
    if not os.getenv("ANTHROPIC_API_KEY"):
        print("Warning: ANTHROPIC_API_KEY environment variable not set.")
        print("Some examples may fail without a valid API key.\n")
    
    # Run examples
    try:
        basic_image_analysis_example()
        creative_content_generation_example()
        multiple_image_analysis_example()
        batch_processing_example()
        structured_data_extraction_example()
        image_quality_validation_example()
        
    except ImportError:
        print("Error: Could not import multimodal package.")
        print("Make sure the package is installed and in your Python path.")
    
    print("Examples completed!")


if __name__ == "__main__":
    main()