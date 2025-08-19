# Web Page Reading with Haiku

A comprehensive Python implementation for reading and extracting content from web pages, based on the Anthropic Cookbook. This library provides robust content extraction, JavaScript rendering support, and intelligent crawling capabilities optimized for use with language models like Haiku.

## Features

### Core Functionality
- **Multi-format Content Extraction**: HTML, PDF, and other web content types
- **JavaScript Rendering**: Optional browser-based rendering for dynamic content
- **Content Cleaning**: Readability-based extraction for clean, readable text
- **Metadata Extraction**: Open Graph, Twitter Cards, and schema.org data
- **Link and Media Discovery**: Automatic extraction of links and images
- **Structured Data Parsing**: JSON-LD, microdata, and RDFa support

### Web Crawling
- **Intelligent Crawling**: Configurable depth and page limits
- **Politeness Features**: Rate limiting and robots.txt compliance
- **Domain Filtering**: Allow/block lists for controlled crawling
- **Session Management**: Cookie and session handling

### Developer Features
- **Mock Client**: Built-in testing support with mock responses
- **Async/Await Support**: Full asynchronous operation
- **Proxy Support**: HTTP/HTTPS proxy configuration
- **Comprehensive Testing**: 20+ unit tests covering all features
- **Type Hints**: Full typing support for better IDE integration

## Installation

```bash
# Install dependencies
pip install -r requirements.txt

# For JavaScript rendering support (optional)
playwright install
```

## Quick Start

```python
import asyncio
from web_page_reading import WebPageReader, CrawlConfig

async def main():
    # Basic page reading
    async with WebPageReader() as reader:
        content = await reader.read_page("https://example.com")
        print(f"Title: {content.title}")
        print(f"Content length: {len(content.content)}")
        print(f"Links found: {len(content.links)}")
        
    # Website crawling
    async with WebPageReader() as reader:
        config = CrawlConfig(max_depth=2, max_pages=10)
        pages = await reader.crawl_website("https://example.com", config)
        print(f"Crawled {len(pages)} pages")

asyncio.run(main())
```

## API Reference

### WebPageReader

The main class for reading web content.

```python
reader = WebPageReader(
    user_agent="WebPageReader/1.0",  # User agent string
    timeout=30,                      # Request timeout in seconds
    max_content_size=50*1024*1024,   # Max content size (50MB)
    rate_limit=1.0,                  # Requests per second
    use_mock_client=False,           # Use mock client for testing
    proxy=None                       # Proxy URL
)
```

#### Methods

##### `read_page(url, use_javascript=False)`
Read content from a single web page.

```python
content = await reader.read_page("https://example.com")
content = await reader.read_page("https://spa-app.com", use_javascript=True)
```

**Returns**: `WebPageContent` object with extracted data.

##### `crawl_website(start_url, config)`
Crawl a website starting from the given URL.

```python
config = CrawlConfig(max_depth=2, max_pages=50)
pages = await reader.crawl_website("https://example.com", config)
```

**Returns**: List of `WebPageContent` objects.

### WebPageContent

Data class containing extracted content and metadata.

```python
@dataclass
class WebPageContent:
    url: str                          # Original URL
    title: str                        # Page title
    content: str                      # Raw text content
    cleaned_content: str              # Cleaned, readable content
    metadata: Dict[str, Any]          # Page metadata
    links: List[str]                  # Extracted links (absolute URLs)
    images: List[str]                 # Extracted images (absolute URLs)
    structured_data: Dict[str, Any]   # Schema.org and other structured data
    extraction_timestamp: datetime    # When content was extracted
    content_type: str                 # MIME type
    status_code: int                  # HTTP status code
    headers: Dict[str, str]           # HTTP headers
```

### CrawlConfig

Configuration for website crawling.

```python
@dataclass
class CrawlConfig:
    max_depth: int = 2                      # Maximum crawl depth
    max_pages: int = 100                    # Maximum pages to crawl
    delay_between_requests: float = 1.0     # Delay between requests (seconds)
    respect_robots_txt: bool = True         # Respect robots.txt
    allowed_domains: Set[str] = set()       # Allowed domains (empty = all)
    blocked_domains: Set[str] = set()       # Blocked domains
    follow_external_links: bool = False     # Follow links to other domains
    extract_images: bool = True             # Extract image URLs
    extract_structured_data: bool = True    # Extract structured data
    use_javascript_rendering: bool = False  # Use browser rendering
```

## Examples

### Basic Content Extraction

```python
import asyncio
from web_page_reading import WebPageReader

async def extract_article():
    async with WebPageReader() as reader:
        content = await reader.read_page("https://news.example.com/article")
        
        print(f"Title: {content.title}")
        print(f"Clean content: {content.cleaned_content[:500]}...")
        
        # Access metadata
        if 'description' in content.metadata:
            print(f"Description: {content.metadata['description']}")
        
        # Check for Open Graph data
        if 'open_graph' in content.metadata:
            og_data = content.metadata['open_graph']
            print(f"OG Title: {og_data.get('og:title', 'N/A')}")
            print(f"OG Image: {og_data.get('og:image', 'N/A')}")

asyncio.run(extract_article())
```

### JavaScript-Heavy Sites

```python
async def extract_spa():
    async with WebPageReader() as reader:
        # For single-page applications or dynamic content
        content = await reader.read_page(
            "https://dynamic-app.com", 
            use_javascript=True
        )
        
        print(f"Dynamic content: {content.cleaned_content}")

asyncio.run(extract_spa())
```

### Blog Crawling

```python
async def crawl_blog():
    config = CrawlConfig(
        max_depth=3,                    # Crawl 3 levels deep
        max_pages=50,                   # Limit to 50 pages
        delay_between_requests=1.0,     # Be polite with 1 second delay
        allowed_domains={"myblog.com"}  # Stay within the blog domain
    )
    
    async with WebPageReader() as reader:
        pages = await reader.crawl_website("https://myblog.com", config)
        
        for page in pages:
            print(f"Page: {page.title} ({page.url})")
            print(f"  Content length: {len(page.content)}")
            print(f"  Links: {len(page.links)}")
            print(f"  Images: {len(page.images)}")
            print()

asyncio.run(crawl_blog())
```

### E-commerce Product Data

```python
async def extract_product_data():
    async with WebPageReader() as reader:
        content = await reader.read_page("https://shop.example.com/product/123")
        
        # Look for structured data (schema.org)
        if 'json-ld' in content.structured_data:
            for item in content.structured_data['json-ld']:
                if item.get('@type') == 'Product':
                    print(f"Product: {item.get('name')}")
                    print(f"Price: {item.get('price')} {item.get('priceCurrency')}")
                    print(f"Availability: {item.get('availability')}")
        
        # Fallback to Open Graph data
        if 'open_graph' in content.metadata:
            og = content.metadata['open_graph']
            if 'og:price:amount' in og:
                print(f"Price: {og['og:price:amount']} {og.get('og:price:currency', '')}")

asyncio.run(extract_product_data())
```

### PDF Document Processing

```python
async def process_pdf():
    async with WebPageReader() as reader:
        content = await reader.read_page("https://example.com/document.pdf")
        
        if content.content_type == "application/pdf":
            print(f"PDF Title: {content.title}")
            print(f"Text content: {content.cleaned_content[:1000]}...")
            
            # PDF metadata might include author, creation date, etc.
            if content.metadata:
                print(f"PDF Metadata: {content.metadata}")

asyncio.run(process_pdf())
```

### Rate-Limited Crawling

```python
async def polite_crawling():
    # Configure for respectful crawling
    reader = WebPageReader(
        rate_limit=0.5,  # Maximum 0.5 requests per second
        user_agent="MyBot/1.0 (+https://mysite.com/bot)"
    )
    
    config = CrawlConfig(
        max_depth=2,
        max_pages=20,
        delay_between_requests=2.0,  # 2 second delay between requests
        respect_robots_txt=True      # Always respect robots.txt
    )
    
    async with reader:
        pages = await reader.crawl_website("https://example.com", config)
        print(f"Respectfully crawled {len(pages)} pages")

asyncio.run(polite_crawling())
```

### Using with Mock Data (Testing)

```python
async def test_with_mocks():
    # Create reader with mock client
    reader = WebPageReader(use_mock_client=True)
    
    # Add mock responses
    reader.add_mock_response(
        "https://test.com",
        """<html>
        <head><title>Test Page</title></head>
        <body><p>Test content</p></body>
        </html>""",
        status_code=200
    )
    
    async with reader:
        content = await reader.read_page("https://test.com")
        print(f"Mock page title: {content.title}")

asyncio.run(test_with_mocks())
```

## Advanced Configuration

### Custom Content Extractors

You can extend the system with custom extractors for specific content types:

```python
from web_page_reading import ContentExtractor, WebPageContent

class JSONExtractor(ContentExtractor):
    def can_handle(self, content_type: str, url: str) -> bool:
        return 'application/json' in content_type.lower()
    
    def extract(self, content: bytes, url: str) -> WebPageContent:
        import json
        data = json.loads(content.decode('utf-8'))
        return WebPageContent(
            url=url,
            title=data.get('title', ''),
            content=json.dumps(data, indent=2),
            content_type='application/json'
        )

# Add to reader
reader = WebPageReader()
reader.extractors.append(JSONExtractor())
```

### Proxy Configuration

```python
async def use_proxy():
    reader = WebPageReader(proxy="http://proxy.example.com:8080")
    
    async with reader:
        content = await reader.read_page("https://example.com")
        print(f"Content via proxy: {content.title}")

asyncio.run(use_proxy())
```

### Custom User Agents

```python
# Mobile user agent
mobile_reader = WebPageReader(
    user_agent="Mozilla/5.0 (iPhone; CPU iPhone OS 14_7_1 like Mac OS X) AppleWebKit/605.1.15 (KHTML, like Gecko) Version/14.1.2 Mobile/15E148 Safari/604.1"
)

# Bot user agent with contact info
bot_reader = WebPageReader(
    user_agent="MyResearchBot/1.0 (+https://university.edu/research; contact@university.edu)"
)
```

## Error Handling

The library handles various error conditions gracefully:

```python
async def handle_errors():
    async with WebPageReader() as reader:
        content = await reader.read_page("https://nonexistent.example.com")
        
        if content.status_code != 200:
            print(f"Error: {content.status_code}")
            print(f"Error message: {content.content}")
        else:
            print("Success!")

asyncio.run(handle_errors())
```

## Testing

Run the comprehensive test suite:

```bash
# Run all tests
pytest test_web_page_reading.py -v

# Run specific test categories
pytest test_web_page_reading.py::TestHTMLExtractor -v
pytest test_web_page_reading.py::TestWebPageReader -v

# Run with coverage
pytest test_web_page_reading.py --cov=web_page_reading
```

The test suite includes:
- Content extraction tests
- Mock client functionality
- Rate limiting verification
- Error handling scenarios  
- Integration tests with realistic data
- Performance and edge case testing

## Performance Considerations

### Memory Usage
- Set `max_content_size` to limit memory usage
- Use streaming for very large files
- Consider pagination for large crawls

### Network Efficiency
- Configure appropriate `rate_limit` values
- Use `delay_between_requests` for politeness
- Enable connection pooling through aiohttp session

### JavaScript Rendering
- JavaScript rendering is resource-intensive
- Use sparingly and only when needed
- Consider caching rendered content

## License

This implementation is provided as an educational example based on the Anthropic Cookbook. Please ensure compliance with the terms of service of any websites you crawl and respect robots.txt files.

## Contributing

This is a demonstration implementation. For production use, consider:

1. Adding more robust error handling
2. Implementing caching mechanisms  
3. Adding support for more content types
4. Enhancing the structured data extraction
5. Adding database integration for crawl results
6. Implementing distributed crawling capabilities

## Changelog

### v1.0.0
- Initial implementation with comprehensive features
- HTML and PDF content extraction
- JavaScript rendering support
- Mock client for testing
- Rate limiting and politeness features
- Comprehensive test suite with 20+ tests
- Full documentation and examples