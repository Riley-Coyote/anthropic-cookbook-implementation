#!/usr/bin/env python3
"""
Example usage of the Web Page Reading implementation.

This script demonstrates various features of the WebPageReader library:
- Basic content extraction
- Mock client usage for testing
- Website crawling
- Metadata extraction
- Error handling

Run with: python example_usage.py
"""

import asyncio
import json
from web_page_reading import WebPageReader, CrawlConfig, create_sample_html


async def demo_basic_reading():
    """Demo basic web page reading with mock data."""
    print("=" * 60)
    print("DEMO: Basic Web Page Reading")
    print("=" * 60)
    
    async with WebPageReader(use_mock_client=True) as reader:
        # Add some mock responses
        reader.add_mock_response("https://example.com", create_sample_html())
        reader.add_mock_response(
            "https://example.com/page2", 
            """<html>
            <head><title>Page 2</title></head>
            <body>
                <h1>Second Page</h1>
                <p>This is the second page content.</p>
                <a href="/page3">Page 3</a>
            </body>
            </html>"""
        )
        reader.add_mock_response(
            "https://example.com/page3",
            """<html>
            <head>
                <title>Page 3 - Final</title>
                <meta name="description" content="The final page in our demo">
            </head>
            <body>
                <h1>Final Page</h1>
                <p>This is the final page with some metadata.</p>
                <img src="/images/final.jpg" alt="Final image">
            </body>
            </html>"""
        )
        
        # Read the main page
        print("Reading main page...")
        content = await reader.read_page("https://example.com")
        
        print(f"Title: {content.title}")
        print(f"Content type: {content.content_type}")
        print(f"Status code: {content.status_code}")
        print(f"Content length: {len(content.content)} characters")
        print(f"Cleaned content length: {len(content.cleaned_content)} characters")
        print(f"Number of links: {len(content.links)}")
        print(f"Number of images: {len(content.images)}")
        
        # Show metadata
        print("\nMetadata:")
        for key, value in content.metadata.items():
            print(f"  {key}: {value}")
        
        # Show links
        print("\nLinks found:")
        for link in content.links:
            print(f"  {link}")
        
        # Show images
        print("\nImages found:")
        for image in content.images:
            print(f"  {image}")
        
        # Show structured data (if any)
        if content.structured_data:
            print("\nStructured data:")
            print(json.dumps(content.structured_data, indent=2))


async def demo_crawling():
    """Demo website crawling functionality."""
    print("\n" + "=" * 60)
    print("DEMO: Website Crawling")
    print("=" * 60)
    
    async with WebPageReader(use_mock_client=True) as reader:
        # Set up a mock website structure
        reader.add_mock_response("https://myblog.com", create_sample_html())
        reader.add_mock_response(
            "https://myblog.com/page2",
            """<html>
            <head><title>Blog Post 1</title></head>
            <body>
                <h1>My First Blog Post</h1>
                <p>This is my first blog post content.</p>
                <a href="/page3">Next Post</a>
                <a href="/">Home</a>
            </body>
            </html>"""
        )
        reader.add_mock_response(
            "https://myblog.com/page3",
            """<html>
            <head><title>Blog Post 2</title></head>
            <body>
                <h1>My Second Blog Post</h1>
                <p>This is my second blog post content.</p>
                <a href="/page2">Previous Post</a>
                <a href="/">Home</a>
            </body>
            </html>"""
        )
        
        # Configure crawling
        config = CrawlConfig(
            max_depth=2,
            max_pages=10,
            delay_between_requests=0.1,  # Fast for demo
            respect_robots_txt=False,    # Skip for demo
            extract_images=True,
            extract_structured_data=True
        )
        
        print("Starting crawl...")
        pages = await reader.crawl_website("https://myblog.com", config)
        
        print(f"Crawled {len(pages)} pages:")
        for i, page in enumerate(pages, 1):
            print(f"\n{i}. {page.title}")
            print(f"   URL: {page.url}")
            print(f"   Status: {page.status_code}")
            print(f"   Content length: {len(page.content)} chars")
            print(f"   Links: {len(page.links)}")
            print(f"   Images: {len(page.images)}")
            if page.metadata:
                print(f"   Metadata keys: {list(page.metadata.keys())}")


async def demo_error_handling():
    """Demo error handling capabilities."""
    print("\n" + "=" * 60)
    print("DEMO: Error Handling")
    print("=" * 60)
    
    async with WebPageReader(use_mock_client=True) as reader:
        # Try to read a page that doesn't exist
        print("Reading non-existent page...")
        content = await reader.read_page("https://nonexistent.example.com")
        
        print(f"Status code: {content.status_code}")
        print(f"Error content: {content.content}")
        
        # Add a page with server error
        reader.add_mock_response(
            "https://error.example.com",
            "Internal Server Error",
            status_code=500,
            content_type="text/plain"
        )
        
        print("\nReading page with server error...")
        content = await reader.read_page("https://error.example.com")
        
        print(f"Status code: {content.status_code}")
        print(f"Content: {content.content}")
        print(f"Content type: {content.content_type}")


async def demo_content_types():
    """Demo handling of different content types."""
    print("\n" + "=" * 60)
    print("DEMO: Different Content Types")
    print("=" * 60)
    
    async with WebPageReader(use_mock_client=True) as reader:
        # HTML content
        reader.add_mock_response(
            "https://example.com/article.html",
            """<html>
            <head>
                <title>Rich Article</title>
                <meta name="author" content="John Doe">
                <meta property="og:title" content="Rich Article">
                <meta property="og:description" content="A rich article with metadata">
            </head>
            <body>
                <article>
                    <h1>Rich Article</h1>
                    <p>This is a rich article with lots of metadata.</p>
                    <img src="/images/article.jpg" alt="Article image">
                </article>
            </body>
            </html>""",
            content_type="text/html"
        )
        
        # JSON content (will be handled by fallback)
        reader.add_mock_response(
            "https://api.example.com/data.json",
            '{"title": "API Data", "description": "Some API response", "items": [1, 2, 3]}',
            content_type="application/json"
        )
        
        # Plain text content
        reader.add_mock_response(
            "https://example.com/readme.txt",
            "This is a plain text file\nwith multiple lines\nof content.",
            content_type="text/plain"
        )
        
        # Read different content types
        urls = [
            ("HTML Article", "https://example.com/article.html"),
            ("JSON Data", "https://api.example.com/data.json"),
            ("Plain Text", "https://example.com/readme.txt")
        ]
        
        for name, url in urls:
            print(f"\nReading {name}...")
            content = await reader.read_page(url)
            
            print(f"  Title: {content.title}")
            print(f"  Content type: {content.content_type}")
            print(f"  Content preview: {content.content[:100]}...")
            if content.metadata:
                print(f"  Metadata: {list(content.metadata.keys())}")


async def demo_rate_limiting():
    """Demo rate limiting functionality."""
    print("\n" + "=" * 60)
    print("DEMO: Rate Limiting")
    print("=" * 60)
    
    # Create a reader with strict rate limiting
    async with WebPageReader(use_mock_client=True, rate_limit=2.0) as reader:
        # Add multiple pages
        for i in range(5):
            reader.add_mock_response(
                f"https://example.com/page{i}",
                f"<html><head><title>Page {i}</title></head><body><p>Content {i}</p></body></html>"
            )
        
        print("Reading 5 pages with rate limit of 2 req/sec...")
        import time
        start_time = time.time()
        
        for i in range(5):
            url = f"https://example.com/page{i}"
            content = await reader.read_page(url)
            elapsed = time.time() - start_time
            print(f"  Page {i}: {content.title} (elapsed: {elapsed:.2f}s)")
        
        total_time = time.time() - start_time
        print(f"Total time: {total_time:.2f}s (should be ~2s due to rate limiting)")


async def main():
    """Run all demos."""
    print("Web Page Reading Implementation Demo")
    print("Based on Anthropic Cookbook")
    print()
    
    try:
        await demo_basic_reading()
        await demo_crawling()
        await demo_error_handling()
        await demo_content_types()
        await demo_rate_limiting()
        
        print("\n" + "=" * 60)
        print("DEMO COMPLETED SUCCESSFULLY")
        print("=" * 60)
        print("All features demonstrated successfully!")
        print("Check the test file (test_web_page_reading.py) for more detailed examples.")
        
    except Exception as e:
        print(f"\nError during demo: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    asyncio.run(main())