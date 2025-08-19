"""
Web Page Reading Implementation with Haiku
==========================================

A comprehensive web page reading solution that extracts content from various web sources,
processes it for optimal readability, and provides structured data extraction capabilities.

This implementation includes:
- Content extraction from HTML, PDF, and other formats
- JavaScript rendering support
- Content cleaning and formatting
- Metadata extraction
- Rate limiting and politeness
- Mock web client for testing
- Link following and crawling
- Image and media extraction
- Structured data parsing
- Cookie and session handling
- Proxy support

Author: Claude (Anthropic)
Based on: Anthropic Cookbook - Web Page Reading with Haiku
"""

import asyncio
import json
import re
import time
import urllib.parse
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Set, Union, Any, Tuple
from urllib.robotparser import RobotFileParser
import logging

# Core dependencies
import requests
from bs4 import BeautifulSoup
import aiohttp
import asyncio

# Content processing
from readability import Document
import trafilatura
from newspaper import Article

# PDF processing
import PyPDF2
import fitz  # PyMuPDF

# JavaScript rendering
from playwright.async_api import async_playwright, Browser, Page

# Structured data extraction
import extruct
from w3lib.html import get_base_url

# Rate limiting
from asyncio import Semaphore
import backoff


# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@dataclass
class WebPageContent:
    """Structured representation of extracted web page content."""
    url: str
    title: str = ""
    content: str = ""
    cleaned_content: str = ""
    metadata: Dict[str, Any] = field(default_factory=dict)
    links: List[str] = field(default_factory=list)
    images: List[str] = field(default_factory=list)
    structured_data: Dict[str, Any] = field(default_factory=dict)
    extraction_timestamp: datetime = field(default_factory=datetime.now)
    content_type: str = "text/html"
    status_code: int = 200
    headers: Dict[str, str] = field(default_factory=dict)


@dataclass
class CrawlConfig:
    """Configuration for web crawling operations."""
    max_depth: int = 2
    max_pages: int = 100
    delay_between_requests: float = 1.0
    respect_robots_txt: bool = True
    allowed_domains: Set[str] = field(default_factory=set)
    blocked_domains: Set[str] = field(default_factory=set)
    follow_external_links: bool = False
    extract_images: bool = True
    extract_structured_data: bool = True
    use_javascript_rendering: bool = False


class ContentExtractor(ABC):
    """Abstract base class for content extractors."""
    
    @abstractmethod
    def can_handle(self, content_type: str, url: str) -> bool:
        """Check if this extractor can handle the given content type."""
        pass
    
    @abstractmethod
    def extract(self, content: bytes, url: str) -> WebPageContent:
        """Extract content from the given data."""
        pass


class HTMLExtractor(ContentExtractor):
    """Extractor for HTML content."""
    
    def can_handle(self, content_type: str, url: str) -> bool:
        return 'html' in content_type.lower()
    
    def extract(self, content: bytes, url: str) -> WebPageContent:
        """Extract content from HTML."""
        try:
            # Decode content
            html_content = content.decode('utf-8', errors='ignore')
            
            # Parse with BeautifulSoup
            soup = BeautifulSoup(html_content, 'html.parser')
            
            # Extract basic metadata
            title = soup.find('title')
            title_text = title.get_text().strip() if title else ""
            
            # Use readability for content extraction
            doc = Document(html_content)
            cleaned_content = doc.summary()
            cleaned_soup = BeautifulSoup(cleaned_content, 'html.parser')
            
            # Extract text content
            content_text = soup.get_text()
            cleaned_text = cleaned_soup.get_text()
            
            # Extract links
            links = []
            for link in soup.find_all('a', href=True):
                href = link['href']
                absolute_url = urllib.parse.urljoin(url, href)
                links.append(absolute_url)
            
            # Extract images
            images = []
            for img in soup.find_all('img', src=True):
                src = img['src']
                absolute_url = urllib.parse.urljoin(url, src)
                images.append(absolute_url)
            
            # Extract metadata
            metadata = self._extract_metadata(soup)
            
            # Extract structured data
            structured_data = self._extract_structured_data(html_content, url)
            
            return WebPageContent(
                url=url,
                title=title_text,
                content=content_text,
                cleaned_content=cleaned_text,
                metadata=metadata,
                links=links,
                images=images,
                structured_data=structured_data,
                content_type="text/html"
            )
            
        except Exception as e:
            logger.error(f"Error extracting HTML content from {url}: {e}")
            return WebPageContent(url=url, content=str(e))
    
    def _extract_metadata(self, soup: BeautifulSoup) -> Dict[str, Any]:
        """Extract metadata from HTML."""
        metadata = {}
        
        # Meta tags
        for meta in soup.find_all('meta'):
            name = meta.get('name') or meta.get('property') or meta.get('http-equiv')
            content = meta.get('content')
            if name and content:
                metadata[name] = content
        
        # Open Graph tags
        og_data = {}
        for meta in soup.find_all('meta', property=lambda x: x and x.startswith('og:')):
            prop = meta.get('property')
            content = meta.get('content')
            if prop and content:
                og_data[prop] = content
        
        if og_data:
            metadata['open_graph'] = og_data
        
        # Twitter Card tags
        twitter_data = {}
        for meta in soup.find_all('meta', name=lambda x: x and x.startswith('twitter:')):
            name = meta.get('name')
            content = meta.get('content')
            if name and content:
                twitter_data[name] = content
        
        if twitter_data:
            metadata['twitter_card'] = twitter_data
        
        return metadata
    
    def _extract_structured_data(self, html_content: str, url: str) -> Dict[str, Any]:
        """Extract structured data using extruct."""
        try:
            base_url = get_base_url(html_content, url)
            data = extruct.extract(html_content, base_url=base_url)
            return data
        except Exception as e:
            logger.error(f"Error extracting structured data: {e}")
            return {}


class PDFExtractor(ContentExtractor):
    """Extractor for PDF content."""
    
    def can_handle(self, content_type: str, url: str) -> bool:
        return 'pdf' in content_type.lower() or url.lower().endswith('.pdf')
    
    def extract(self, content: bytes, url: str) -> WebPageContent:
        """Extract content from PDF."""
        try:
            # Try PyMuPDF first (better text extraction)
            try:
                doc = fitz.open(stream=content, filetype="pdf")
                text_content = ""
                metadata = {}
                
                # Extract metadata
                if doc.metadata:
                    metadata = doc.metadata
                
                # Extract text from all pages
                for page_num in range(len(doc)):
                    page = doc.load_page(page_num)
                    text_content += page.get_text()
                
                doc.close()
                
            except Exception:
                # Fallback to PyPDF2
                import io
                reader = PyPDF2.PdfReader(io.BytesIO(content))
                text_content = ""
                metadata = reader.metadata if hasattr(reader, 'metadata') else {}
                
                for page in reader.pages:
                    text_content += page.extract_text()
            
            # Clean up text
            cleaned_content = re.sub(r'\n+', '\n', text_content)
            cleaned_content = re.sub(r' +', ' ', cleaned_content)
            
            return WebPageContent(
                url=url,
                title=metadata.get('title', ''),
                content=text_content,
                cleaned_content=cleaned_content,
                metadata=metadata,
                content_type="application/pdf"
            )
            
        except Exception as e:
            logger.error(f"Error extracting PDF content from {url}: {e}")
            return WebPageContent(url=url, content=str(e))


class MockWebClient:
    """Mock web client for testing purposes."""
    
    def __init__(self):
        self.responses = {}
        self.request_history = []
    
    def add_response(self, url: str, content: str, status_code: int = 200, 
                    headers: Dict[str, str] = None, content_type: str = "text/html"):
        """Add a mock response for a URL."""
        self.responses[url] = {
            'content': content.encode('utf-8'),
            'status_code': status_code,
            'headers': headers or {'Content-Type': content_type},
            'content_type': content_type
        }
    
    async def get(self, url: str, **kwargs) -> Dict[str, Any]:
        """Mock GET request."""
        self.request_history.append(('GET', url, kwargs))
        
        if url in self.responses:
            response = self.responses[url]
            return {
                'content': response['content'],
                'status_code': response['status_code'],
                'headers': response['headers'],
                'url': url
            }
        else:
            return {
                'content': b'Mock content not found',
                'status_code': 404,
                'headers': {'Content-Type': 'text/plain'},
                'url': url
            }


class RateLimiter:
    """Rate limiter for web requests."""
    
    def __init__(self, requests_per_second: float = 1.0, burst_size: int = 5):
        self.requests_per_second = requests_per_second
        self.min_interval = 1.0 / requests_per_second
        self.burst_size = burst_size
        self.semaphore = Semaphore(burst_size)
        self.last_request_time = 0.0
    
    async def acquire(self):
        """Acquire permission to make a request."""
        await self.semaphore.acquire()
        
        current_time = time.time()
        time_since_last = current_time - self.last_request_time
        
        if time_since_last < self.min_interval:
            sleep_time = self.min_interval - time_since_last
            await asyncio.sleep(sleep_time)
        
        self.last_request_time = time.time()
    
    def release(self):
        """Release the rate limiter."""
        self.semaphore.release()


class WebPageReader:
    """Main class for reading and extracting content from web pages."""
    
    def __init__(self, 
                 user_agent: str = "WebPageReader/1.0",
                 timeout: int = 30,
                 max_content_size: int = 50 * 1024 * 1024,  # 50MB
                 rate_limit: float = 1.0,
                 use_mock_client: bool = False,
                 proxy: Optional[str] = None):
        """
        Initialize the WebPageReader.
        
        Args:
            user_agent: User agent string for requests
            timeout: Request timeout in seconds
            max_content_size: Maximum content size to download
            rate_limit: Requests per second limit
            use_mock_client: Use mock client for testing
            proxy: Proxy URL if needed
        """
        self.user_agent = user_agent
        self.timeout = timeout
        self.max_content_size = max_content_size
        self.rate_limiter = RateLimiter(rate_limit)
        self.proxy = proxy
        
        # Content extractors
        self.extractors = [
            HTMLExtractor(),
            PDFExtractor()
        ]
        
        # Session for cookies
        self.session = aiohttp.ClientSession()
        
        # Mock client for testing
        self.use_mock_client = use_mock_client
        if use_mock_client:
            self.mock_client = MockWebClient()
        
        # Browser for JavaScript rendering
        self.browser: Optional[Browser] = None
        
        # Robots.txt cache
        self.robots_cache = {}
    
    async def __aenter__(self):
        return self
    
    async def __aexit__(self, exc_type, exc_val, exc_tb):
        await self.close()
    
    async def close(self):
        """Close all resources."""
        if self.session:
            await self.session.close()
        
        if self.browser:
            await self.browser.close()
    
    def add_mock_response(self, url: str, content: str, status_code: int = 200,
                         headers: Dict[str, str] = None, content_type: str = "text/html"):
        """Add mock response for testing."""
        if self.use_mock_client:
            self.mock_client.add_response(url, content, status_code, headers, content_type)
    
    async def read_page(self, url: str, use_javascript: bool = False) -> WebPageContent:
        """
        Read content from a single web page.
        
        Args:
            url: URL to read
            use_javascript: Whether to use JavaScript rendering
            
        Returns:
            WebPageContent object with extracted content
        """
        try:
            # Check robots.txt if enabled
            if not await self._can_fetch(url):
                logger.warning(f"Robots.txt disallows fetching {url}")
                return WebPageContent(url=url, content="Blocked by robots.txt", status_code=403)
            
            # Rate limiting
            await self.rate_limiter.acquire()
            
            try:
                if use_javascript:
                    response_data = await self._fetch_with_javascript(url)
                else:
                    response_data = await self._fetch_content(url)
                
                # Extract content using appropriate extractor
                content_type = response_data['headers'].get('Content-Type', 'text/html')
                
                extractor = self._get_extractor(content_type, url)
                if extractor:
                    content = extractor.extract(response_data['content'], url)
                    content.status_code = response_data['status_code']
                    content.headers = response_data['headers']
                    return content
                else:
                    # Fallback to basic content
                    text_content = response_data['content'].decode('utf-8', errors='ignore')
                    return WebPageContent(
                        url=url,
                        content=text_content,
                        status_code=response_data['status_code'],
                        headers=response_data['headers'],
                        content_type=content_type
                    )
                    
            finally:
                self.rate_limiter.release()
                
        except Exception as e:
            logger.error(f"Error reading page {url}: {e}")
            return WebPageContent(url=url, content=str(e), status_code=500)
    
    async def crawl_website(self, start_url: str, config: CrawlConfig) -> List[WebPageContent]:
        """
        Crawl a website starting from the given URL.
        
        Args:
            start_url: Starting URL for crawling
            config: Crawling configuration
            
        Returns:
            List of WebPageContent objects
        """
        visited_urls = set()
        crawled_pages = []
        urls_to_visit = [(start_url, 0)]  # (url, depth)
        
        while urls_to_visit and len(crawled_pages) < config.max_pages:
            url, depth = urls_to_visit.pop(0)
            
            # Skip if already visited or depth exceeded
            if url in visited_urls or depth > config.max_depth:
                continue
            
            # Check domain restrictions
            if not self._is_allowed_domain(url, config):
                continue
            
            visited_urls.add(url)
            
            # Read the page
            page_content = await self.read_page(url, config.use_javascript_rendering)
            crawled_pages.append(page_content)
            
            # Add delay between requests
            if config.delay_between_requests > 0:
                await asyncio.sleep(config.delay_between_requests)
            
            # Extract links for further crawling
            if depth < config.max_depth:
                for link in page_content.links:
                    if link not in visited_urls:
                        if config.follow_external_links or self._same_domain(url, link):
                            urls_to_visit.append((link, depth + 1))
        
        return crawled_pages
    
    async def _fetch_content(self, url: str) -> Dict[str, Any]:
        """Fetch content using HTTP client."""
        if self.use_mock_client:
            return await self.mock_client.get(url)
        
        headers = {'User-Agent': self.user_agent}
        
        async with self.session.get(
            url,
            headers=headers,
            timeout=aiohttp.ClientTimeout(total=self.timeout),
            proxy=self.proxy
        ) as response:
            # Check content size
            content_length = response.headers.get('Content-Length')
            if content_length and int(content_length) > self.max_content_size:
                raise ValueError(f"Content too large: {content_length} bytes")
            
            content = await response.read()
            
            if len(content) > self.max_content_size:
                raise ValueError(f"Content too large: {len(content)} bytes")
            
            return {
                'content': content,
                'status_code': response.status,
                'headers': dict(response.headers),
                'url': str(response.url)
            }
    
    async def _fetch_with_javascript(self, url: str) -> Dict[str, Any]:
        """Fetch content with JavaScript rendering using Playwright."""
        if not self.browser:
            playwright = await async_playwright().start()
            self.browser = await playwright.chromium.launch()
        
        page = await self.browser.new_page()
        
        try:
            # Set user agent
            await page.set_extra_http_headers({'User-Agent': self.user_agent})
            
            # Navigate to page
            response = await page.goto(url, timeout=self.timeout * 1000)
            
            # Wait for page to load
            await page.wait_for_load_state('networkidle')
            
            # Get content
            content = await page.content()
            
            return {
                'content': content.encode('utf-8'),
                'status_code': response.status,
                'headers': dict(response.headers),
                'url': url
            }
            
        finally:
            await page.close()
    
    def _get_extractor(self, content_type: str, url: str) -> Optional[ContentExtractor]:
        """Get appropriate content extractor."""
        for extractor in self.extractors:
            if extractor.can_handle(content_type, url):
                return extractor
        return None
    
    async def _can_fetch(self, url: str) -> bool:
        """Check if URL can be fetched according to robots.txt."""
        try:
            parsed_url = urllib.parse.urlparse(url)
            base_url = f"{parsed_url.scheme}://{parsed_url.netloc}"
            
            if base_url not in self.robots_cache:
                robots_url = urllib.parse.urljoin(base_url, '/robots.txt')
                
                try:
                    async with self.session.get(robots_url, timeout=10) as response:
                        if response.status == 200:
                            robots_content = await response.text()
                            rp = RobotFileParser()
                            rp.set_url(robots_url)
                            rp.read()
                            self.robots_cache[base_url] = rp
                        else:
                            self.robots_cache[base_url] = None
                except Exception:
                    self.robots_cache[base_url] = None
            
            robots_parser = self.robots_cache[base_url]
            if robots_parser:
                return robots_parser.can_fetch(self.user_agent, url)
            
            return True
            
        except Exception:
            return True  # Allow if robots.txt check fails
    
    def _is_allowed_domain(self, url: str, config: CrawlConfig) -> bool:
        """Check if URL domain is allowed."""
        try:
            domain = urllib.parse.urlparse(url).netloc.lower()
            
            if config.blocked_domains and domain in config.blocked_domains:
                return False
            
            if config.allowed_domains and domain not in config.allowed_domains:
                return False
            
            return True
            
        except Exception:
            return False
    
    def _same_domain(self, url1: str, url2: str) -> bool:
        """Check if two URLs are from the same domain."""
        try:
            domain1 = urllib.parse.urlparse(url1).netloc.lower()
            domain2 = urllib.parse.urlparse(url2).netloc.lower()
            return domain1 == domain2
        except Exception:
            return False


# Example usage and utilities
def create_sample_html():
    """Create sample HTML for testing."""
    return """
    <!DOCTYPE html>
    <html>
    <head>
        <title>Sample Web Page</title>
        <meta name="description" content="This is a sample web page for testing">
        <meta property="og:title" content="Sample Web Page">
        <meta property="og:description" content="Testing OpenGraph">
        <script type="application/ld+json">
        {
            "@context": "https://schema.org",
            "@type": "Article",
            "headline": "Sample Article",
            "author": "Test Author"
        }
        </script>
    </head>
    <body>
        <h1>Welcome to the Sample Page</h1>
        <p>This is the main content of the page.</p>
        <p>It contains multiple paragraphs with useful information.</p>
        <a href="/page2">Link to Page 2</a>
        <a href="https://example.com/external">External Link</a>
        <img src="/images/sample.jpg" alt="Sample Image">
    </body>
    </html>
    """


async def example_usage():
    """Example usage of the WebPageReader."""
    
    # Create reader with mock client for testing
    async with WebPageReader(use_mock_client=True) as reader:
        
        # Add mock responses
        reader.add_mock_response("https://example.com", create_sample_html())
        reader.add_mock_response("https://example.com/page2", 
                               "<html><head><title>Page 2</title></head><body><h1>Page 2</h1></body></html>")
        
        # Read a single page
        content = await reader.read_page("https://example.com")
        print(f"Title: {content.title}")
        print(f"Content length: {len(content.content)}")
        print(f"Number of links: {len(content.links)}")
        print(f"Metadata keys: {list(content.metadata.keys())}")
        
        # Crawl website
        crawl_config = CrawlConfig(
            max_depth=2,
            max_pages=10,
            delay_between_requests=0.1  # Faster for testing
        )
        
        pages = await reader.crawl_website("https://example.com", crawl_config)
        print(f"Crawled {len(pages)} pages")


if __name__ == "__main__":
    # Run example
    asyncio.run(example_usage())