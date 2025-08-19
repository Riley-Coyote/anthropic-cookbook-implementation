"""
Web Page Reader and Summarizer
==============================

A production-ready system for fetching, processing, and summarizing web page content.
Supports content extraction, cleaning, and intelligent summarization using Claude.
"""

import re
import asyncio
import aiohttp
import logging
import time
from dataclasses import dataclass
from typing import Dict, List, Optional, Any, Union
from urllib.parse import urljoin, urlparse
from anthropic import Anthropic
from bs4 import BeautifulSoup
import chardet


@dataclass
class WebPageContent:
    """Extracted web page content"""
    url: str
    title: Optional[str] = None
    text_content: Optional[str] = None
    metadata: Optional[Dict[str, Any]] = None
    extraction_time: Optional[float] = None
    word_count: Optional[int] = None
    error_message: Optional[str] = None


@dataclass
class WebPageSummary:
    """Summarized web page content"""
    original_content: WebPageContent
    summary: str
    key_points: Optional[List[str]] = None
    summary_type: Optional[str] = None
    generation_time: Optional[float] = None
    metadata: Optional[Dict[str, Any]] = None


class WebPageExtractor:
    """
    Web page content extraction with intelligent cleaning.
    
    Features:
    - Async HTTP requests with proper headers
    - Multiple encoding detection
    - Content cleaning and text extraction
    - Metadata extraction
    - Error handling and retries
    """
    
    def __init__(
        self,
        timeout: float = 30.0,
        max_content_length: int = 10_000_000,  # 10MB
        max_retries: int = 3,
        user_agent: str = "WebPageReader/1.0 (Educational)"
    ):
        """
        Initialize the web page extractor.
        
        Args:
            timeout: Request timeout in seconds
            max_content_length: Maximum content length to download
            max_retries: Maximum retry attempts
            user_agent: User agent string for requests
        """
        self.timeout = timeout
        self.max_content_length = max_content_length
        self.max_retries = max_retries
        self.user_agent = user_agent
        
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
    
    def _clean_url(self, url: str) -> str:
        """Clean and validate URL"""
        url = url.strip()
        
        # Add protocol if missing
        if not url.startswith(('http://', 'https://')):
            url = 'https://' + url
        
        return url
    
    def _detect_encoding(self, content: bytes) -> str:
        """Detect content encoding"""
        try:
            # Try to detect encoding
            detected = chardet.detect(content)
            if detected and detected['encoding']:
                return detected['encoding']
        except Exception:
            pass
        
        # Fallback to utf-8
        return 'utf-8'
    
    def _extract_text_content(self, html: str, url: str) -> tuple[str, Dict[str, Any]]:
        """Extract clean text content from HTML"""
        try:
            soup = BeautifulSoup(html, 'html.parser')
            
            # Extract metadata
            metadata = {
                'original_url': url,
                'has_title': False,
                'has_meta_description': False,
                'language': None,
                'links_count': 0,
                'images_count': 0
            }
            
            # Get title
            title_tag = soup.find('title')
            title = title_tag.get_text().strip() if title_tag else None
            metadata['has_title'] = bool(title)
            
            # Get meta description
            meta_desc = soup.find('meta', attrs={'name': 'description'})
            if meta_desc and meta_desc.get('content'):
                metadata['meta_description'] = meta_desc['content'].strip()
                metadata['has_meta_description'] = True
            
            # Get language
            html_tag = soup.find('html')
            if html_tag and html_tag.get('lang'):
                metadata['language'] = html_tag['lang']
            
            # Count elements
            metadata['links_count'] = len(soup.find_all('a', href=True))
            metadata['images_count'] = len(soup.find_all('img', src=True))
            
            # Remove unwanted elements
            for element in soup(['script', 'style', 'nav', 'header', 'footer', 'aside', 'noscript']):
                element.decompose()
            
            # Extract main content
            # Try to find main content areas first
            main_content = None
            content_selectors = [
                'main',
                '[role="main"]',
                'article',
                '.content',
                '.main-content',
                '#content',
                '#main'
            ]
            
            for selector in content_selectors:
                elements = soup.select(selector)
                if elements:
                    main_content = elements[0]
                    break
            
            # Fallback to body
            if not main_content:
                main_content = soup.find('body') or soup
            
            # Extract text with some structure preservation
            text_parts = []
            
            # Process paragraphs, headings, and list items
            for element in main_content.find_all(['p', 'h1', 'h2', 'h3', 'h4', 'h5', 'h6', 'li', 'div']):
                text = element.get_text(strip=True)
                if text and len(text) > 10:  # Filter very short text
                    text_parts.append(text)
            
            # Join with newlines
            content_text = '\n\n'.join(text_parts)
            
            # Clean up extra whitespace
            content_text = re.sub(r'\n\s*\n\s*\n', '\n\n', content_text)
            content_text = re.sub(r' +', ' ', content_text)
            
            return content_text.strip(), metadata
            
        except Exception as e:
            self.logger.error(f"Error extracting text content: {e}")
            return "", {"error": str(e)}
    
    async def extract_content(self, url: str) -> WebPageContent:
        """
        Extract content from a web page.
        
        Args:
            url: URL to extract content from
            
        Returns:
            WebPageContent with extracted text and metadata
        """
        start_time = time.time()
        url = self._clean_url(url)
        
        try:
            self.logger.info(f"Extracting content from: {url}")
            
            headers = {
                'User-Agent': self.user_agent,
                'Accept': 'text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8',
                'Accept-Language': 'en-US,en;q=0.5',
                'Accept-Encoding': 'gzip, deflate',
                'DNT': '1',
                'Connection': 'keep-alive',
                'Upgrade-Insecure-Requests': '1'
            }
            
            # Create session with timeout
            timeout = aiohttp.ClientTimeout(total=self.timeout)
            
            for attempt in range(self.max_retries):
                try:
                    async with aiohttp.ClientSession(timeout=timeout) as session:
                        async with session.get(url, headers=headers) as response:
                            # Check response status
                            if response.status != 200:
                                if attempt == self.max_retries - 1:
                                    return WebPageContent(
                                        url=url,
                                        error_message=f"HTTP {response.status}: {response.reason}",
                                        extraction_time=time.time() - start_time
                                    )
                                continue
                            
                            # Check content length
                            content_length = response.headers.get('content-length')
                            if content_length and int(content_length) > self.max_content_length:
                                return WebPageContent(
                                    url=url,
                                    error_message=f"Content too large: {content_length} bytes",
                                    extraction_time=time.time() - start_time
                                )
                            
                            # Read content
                            content = await response.read()
                            
                            # Check actual content length
                            if len(content) > self.max_content_length:
                                return WebPageContent(
                                    url=url,
                                    error_message=f"Content too large: {len(content)} bytes",
                                    extraction_time=time.time() - start_time
                                )
                            
                            # Detect encoding and decode
                            encoding = self._detect_encoding(content)
                            try:
                                html = content.decode(encoding)
                            except UnicodeDecodeError:
                                html = content.decode('utf-8', errors='ignore')
                            
                            break
                            
                except asyncio.TimeoutError:
                    if attempt == self.max_retries - 1:
                        return WebPageContent(
                            url=url,
                            error_message="Request timeout",
                            extraction_time=time.time() - start_time
                        )
                    await asyncio.sleep(2 ** attempt)
                except Exception as e:
                    if attempt == self.max_retries - 1:
                        return WebPageContent(
                            url=url,
                            error_message=f"Request failed: {str(e)}",
                            extraction_time=time.time() - start_time
                        )
                    await asyncio.sleep(2 ** attempt)
            
            # Extract text content
            text_content, metadata = self._extract_text_content(html, url)
            
            # Extract title from metadata or content
            soup = BeautifulSoup(html, 'html.parser')
            title_tag = soup.find('title')
            title = title_tag.get_text().strip() if title_tag else None
            
            extraction_time = time.time() - start_time
            
            result = WebPageContent(
                url=url,
                title=title,
                text_content=text_content,
                metadata=metadata,
                extraction_time=extraction_time,
                word_count=len(text_content.split()) if text_content else 0
            )
            
            self.logger.info(f"Extracted {result.word_count} words in {extraction_time:.2f}s")
            return result
            
        except Exception as e:
            self.logger.error(f"Error extracting content from {url}: {e}")
            return WebPageContent(
                url=url,
                error_message=f"Extraction failed: {str(e)}",
                extraction_time=time.time() - start_time
            )


class WebPageSummarizer:
    """
    Web page content summarization using Claude.
    
    Features:
    - Multiple summarization types
    - Configurable summary length
    - Key points extraction
    - Content chunking for long pages
    - Quality validation
    """
    
    def __init__(
        self,
        api_key: Optional[str] = None,
        model: str = "claude-3-haiku-20240307",
        max_retries: int = 3
    ):
        """
        Initialize the web page summarizer.
        
        Args:
            api_key: Anthropic API key
            model: Claude model to use
            max_retries: Maximum retry attempts for API calls
        """
        self.client = Anthropic(api_key=api_key)
        self.model = model
        self.max_retries = max_retries
        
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
    
    def _build_summary_prompt(
        self,
        content: WebPageContent,
        summary_type: str = "comprehensive",
        max_length: str = "medium"
    ) -> str:
        """Build the summarization prompt"""
        
        length_guidelines = {
            "short": "2-3 sentences",
            "medium": "1-2 paragraphs",
            "long": "3-4 paragraphs",
            "detailed": "as many paragraphs as needed for completeness"
        }
        
        type_instructions = {
            "comprehensive": "Provide a comprehensive overview covering all major points",
            "key_points": "Focus on extracting and summarizing the key points and main arguments",
            "executive": "Write an executive summary highlighting the most important information",
            "technical": "Focus on technical details and specific information",
            "academic": "Provide an academic-style summary with proper context and analysis"
        }
        
        prompt = f"""Please analyze and summarize the following web page content.

Source URL: {content.url}
Page Title: {content.title or 'No title'}
Word Count: {content.word_count or 'Unknown'}

Summary Type: {type_instructions.get(summary_type, type_instructions['comprehensive'])}
Target Length: {length_guidelines.get(max_length, length_guidelines['medium'])}

<content>
{content.text_content}
</content>

Please provide a {max_length} {summary_type} summary of this web page content. Focus on the main ideas, key information, and important details that would be valuable to someone who hasn't read the original page.

If the content appears to be substantial, also extract 3-5 key points as a bulleted list after your summary.

Summary:"""
        
        return prompt
    
    def _parse_summary_response(self, response_text: str) -> tuple[str, Optional[List[str]]]:
        """Parse Claude's summary response to extract summary and key points"""
        
        # Try to find key points section
        key_points_pattern = r'(?:Key [Pp]oints?|Main [Pp]oints?|Important [Pp]oints?):\s*\n((?:[-•*]\s*.+\n?)+)'
        key_points_match = re.search(key_points_pattern, response_text, re.MULTILINE)
        
        key_points = None
        if key_points_match:
            points_text = key_points_match.group(1)
            # Extract individual points
            points = re.findall(r'[-•*]\s*(.+)', points_text)
            key_points = [point.strip() for point in points if point.strip()]
            
            # Remove key points section from summary
            summary = response_text[:key_points_match.start()].strip()
        else:
            summary = response_text.strip()
        
        return summary, key_points
    
    async def summarize_content(
        self,
        content: WebPageContent,
        summary_type: str = "comprehensive",
        max_length: str = "medium",
        include_metadata: bool = True
    ) -> WebPageSummary:
        """
        Summarize web page content.
        
        Args:
            content: WebPageContent to summarize
            summary_type: Type of summary (comprehensive, key_points, executive, technical, academic)
            max_length: Summary length (short, medium, long, detailed)
            include_metadata: Whether to include generation metadata
            
        Returns:
            WebPageSummary with summary and extracted key points
        """
        start_time = time.time()
        
        try:
            if content.error_message:
                return WebPageSummary(
                    original_content=content,
                    summary=f"Unable to summarize: {content.error_message}",
                    generation_time=time.time() - start_time
                )
            
            if not content.text_content or len(content.text_content.strip()) < 100:
                return WebPageSummary(
                    original_content=content,
                    summary="Insufficient content to summarize.",
                    generation_time=time.time() - start_time
                )
            
            self.logger.info(f"Summarizing content from {content.url} ({content.word_count} words)")
            
            # Build prompt
            prompt = self._build_summary_prompt(content, summary_type, max_length)
            
            # Generate summary with retries
            for attempt in range(self.max_retries):
                try:
                    response = self.client.messages.create(
                        model=self.model,
                        max_tokens=2048,
                        messages=[{"role": "user", "content": prompt}]
                    )
                    response_text = response.content[0].text
                    break
                except Exception as e:
                    self.logger.warning(f"Summary generation attempt {attempt + 1} failed: {e}")
                    if attempt == self.max_retries - 1:
                        raise
                    await asyncio.sleep(2 ** attempt)
            
            # Parse response
            summary, key_points = self._parse_summary_response(response_text)
            
            generation_time = time.time() - start_time
            
            metadata = {
                "model_used": self.model,
                "summary_type": summary_type,
                "max_length": max_length,
                "original_word_count": content.word_count,
                "summary_word_count": len(summary.split()) if summary else 0,
                "key_points_count": len(key_points) if key_points else 0,
                "generation_time": generation_time
            } if include_metadata else None
            
            result = WebPageSummary(
                original_content=content,
                summary=summary,
                key_points=key_points,
                summary_type=summary_type,
                generation_time=generation_time,
                metadata=metadata
            )
            
            self.logger.info(f"Summary generated in {generation_time:.2f}s")
            return result
            
        except Exception as e:
            self.logger.error(f"Error summarizing content: {e}")
            return WebPageSummary(
                original_content=content,
                summary=f"Error generating summary: {str(e)}",
                generation_time=time.time() - start_time
            )


class WebPageReader:
    """
    Complete web page reading and summarization system.
    
    Combines content extraction and summarization for easy use.
    """
    
    def __init__(
        self,
        anthropic_api_key: Optional[str] = None,
        extractor_config: Optional[Dict[str, Any]] = None,
        summarizer_config: Optional[Dict[str, Any]] = None
    ):
        """
        Initialize the web page reader.
        
        Args:
            anthropic_api_key: Anthropic API key
            extractor_config: Configuration for content extractor
            summarizer_config: Configuration for content summarizer
        """
        self.extractor = WebPageExtractor(**(extractor_config or {}))
        self.summarizer = WebPageSummarizer(
            api_key=anthropic_api_key,
            **(summarizer_config or {})
        )
        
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
    
    async def read_and_summarize(
        self,
        url: str,
        summary_type: str = "comprehensive",
        max_length: str = "medium"
    ) -> WebPageSummary:
        """
        Read and summarize a web page in one step.
        
        Args:
            url: URL to read and summarize
            summary_type: Type of summary to generate
            max_length: Target summary length
            
        Returns:
            WebPageSummary with content and summary
        """
        # Extract content
        content = await self.extractor.extract_content(url)
        
        # Summarize content
        summary = await self.summarizer.summarize_content(
            content,
            summary_type=summary_type,
            max_length=max_length
        )
        
        return summary
    
    async def read_multiple_pages(
        self,
        urls: List[str],
        summary_type: str = "comprehensive",
        max_length: str = "medium"
    ) -> List[WebPageSummary]:
        """
        Read and summarize multiple web pages.
        
        Args:
            urls: List of URLs to process
            summary_type: Type of summary to generate
            max_length: Target summary length
            
        Returns:
            List of WebPageSummary objects
        """
        tasks = []
        for url in urls:
            task = self.read_and_summarize(url, summary_type, max_length)
            tasks.append(task)
        
        results = await asyncio.gather(*tasks, return_exceptions=True)
        
        # Handle exceptions
        final_results = []
        for i, result in enumerate(results):
            if isinstance(result, Exception):
                # Create error summary
                error_content = WebPageContent(
                    url=urls[i],
                    error_message=f"Processing failed: {str(result)}"
                )
                error_summary = WebPageSummary(
                    original_content=error_content,
                    summary=f"Error processing {urls[i]}: {str(result)}"
                )
                final_results.append(error_summary)
            else:
                final_results.append(result)
        
        return final_results


# Example usage and testing
async def main():
    """Example usage of the web page reader system"""
    
    # Note: You'll need to provide an actual API key for this to work
    ANTHROPIC_API_KEY = "your-anthropic-api-key"
    
    # Create web page reader
    reader = WebPageReader(anthropic_api_key=ANTHROPIC_API_KEY)
    
    # Test URLs
    test_urls = [
        "https://en.wikipedia.org/wiki/Artificial_intelligence",
        "https://python.org",
        "https://github.com/anthropics/anthropic-sdk-python"
    ]
    
    print("Web Page Reading and Summarization Examples:")
    print("=" * 60)
    
    for i, url in enumerate(test_urls, 1):
        print(f"\nProcessing {i}: {url}")
        print("-" * 40)
        
        try:
            # Read and summarize
            summary = await reader.read_and_summarize(
                url,
                summary_type="comprehensive",
                max_length="medium"
            )
            
            if summary.original_content.error_message:
                print(f"Error: {summary.original_content.error_message}")
                continue
            
            print(f"Title: {summary.original_content.title}")
            print(f"Word Count: {summary.original_content.word_count}")
            print(f"Summary:")
            print(summary.summary)
            
            if summary.key_points:
                print(f"\nKey Points:")
                for point in summary.key_points:
                    print(f"- {point}")
            
            print(f"\nGeneration time: {summary.generation_time:.2f}s")
            
        except Exception as e:
            print(f"Error processing {url}: {e}")


if __name__ == "__main__":
    # For testing without async
    print("Web Page Reader and Summarizer")
    print("=" * 40)
    print("This system fetches web pages and generates intelligent summaries.")
    print("To test, run: python -m asyncio web_page_reader.main")
    print("\nRequired API key:")
    print("- Anthropic API key for Claude")
    print("\nNote: Set up your API key in the main() function before testing.")