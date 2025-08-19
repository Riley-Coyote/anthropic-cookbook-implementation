"""
Wikipedia Search Integration - Production Implementation

A comprehensive Wikipedia search and content extraction system with advanced features
including multi-language support, caching, rate limiting, and disambiguation handling.

This implementation provides a complete solution for Wikipedia integration with the
Anthropic Cookbook patterns, suitable for production use.

Author: Anthropic Cookbook Implementation
Version: 1.0.0
"""

import asyncio
import json
import re
import time
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Tuple, Any, Union, Set
from urllib.parse import quote, unquote
import hashlib
import logging
from collections import defaultdict, deque

try:
    import aiohttp
    import requests
    from bs4 import BeautifulSoup
    import difflib
except ImportError as e:
    print(f"Missing required dependency: {e}")
    print("Install with: pip install aiohttp requests beautifulsoup4")
    raise


# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@dataclass
class WikipediaArticle:
    """Represents a Wikipedia article with comprehensive metadata."""
    
    title: str
    page_id: int
    url: str
    content: str = ""
    summary: str = ""
    sections: Dict[str, str] = field(default_factory=dict)
    categories: List[str] = field(default_factory=list)
    links: List[str] = field(default_factory=list)
    images: List[Dict[str, str]] = field(default_factory=list)
    references: List[Dict[str, str]] = field(default_factory=list)
    infobox: Dict[str, str] = field(default_factory=dict)
    coordinates: Optional[Tuple[float, float]] = None
    language: str = "en"
    last_modified: Optional[datetime] = None
    revision_id: Optional[int] = None
    disambiguation: bool = False
    redirect_target: Optional[str] = None
    
    def __post_init__(self):
        """Post-initialization processing."""
        if not self.summary and self.content:
            # Extract first paragraph as summary if not provided
            paragraphs = self.content.split('\n\n')
            self.summary = paragraphs[0] if paragraphs else ""


@dataclass
class SearchResult:
    """Represents a search result with relevance scoring."""
    
    title: str
    page_id: int
    snippet: str
    url: str
    score: float = 0.0
    match_type: str = "general"  # exact, fuzzy, category, fulltext
    language: str = "en"
    namespace: int = 0  # 0 = main, 14 = category, etc.


@dataclass
class CacheEntry:
    """Cache entry with expiration."""
    
    data: Any
    timestamp: datetime
    ttl_seconds: int = 3600  # 1 hour default
    
    @property
    def is_expired(self) -> bool:
        return datetime.now() - self.timestamp > timedelta(seconds=self.ttl_seconds)


class RateLimiter:
    """Simple rate limiter implementation."""
    
    def __init__(self, max_requests: int = 10, time_window: int = 60):
        self.max_requests = max_requests
        self.time_window = time_window
        self.requests = deque()
    
    async def acquire(self):
        """Acquire permission to make a request."""
        now = time.time()
        
        # Remove old requests outside the time window
        while self.requests and now - self.requests[0] > self.time_window:
            self.requests.popleft()
        
        # Check if we're at the limit
        if len(self.requests) >= self.max_requests:
            sleep_time = self.time_window - (now - self.requests[0])
            if sleep_time > 0:
                logger.info(f"Rate limit reached. Sleeping for {sleep_time:.2f} seconds.")
                await asyncio.sleep(sleep_time)
                return await self.acquire()
        
        # Record this request
        self.requests.append(now)


class MockWikipediaAPI:
    """Mock Wikipedia API for testing purposes."""
    
    def __init__(self):
        self.articles = {
            "Python (programming language)": {
                "page_id": 23862,
                "title": "Python (programming language)",
                "content": "Python is a high-level, general-purpose programming language. Its design philosophy emphasizes code readability with the use of significant indentation.",
                "summary": "Python is a high-level, general-purpose programming language.",
                "categories": ["Programming languages", "Python (programming language)", "Cross-platform software"],
                "links": ["Programming language", "Guido van Rossum", "Software development"],
                "sections": {
                    "History": "Python was conceived in the late 1980s by Guido van Rossum.",
                    "Philosophy": "The Zen of Python includes aphorisms such as 'Beautiful is better than ugly'.",
                    "Syntax": "Python uses whitespace indentation to delimit code blocks."
                }
            },
            "Artificial intelligence": {
                "page_id": 1335,
                "title": "Artificial intelligence",
                "content": "Artificial intelligence (AI) is intelligence demonstrated by machines, in contrast to natural intelligence displayed by animals including humans.",
                "summary": "Artificial intelligence (AI) is intelligence demonstrated by machines.",
                "categories": ["Artificial intelligence", "Computer science", "Emerging technologies"],
                "links": ["Machine learning", "Deep learning", "Neural networks"],
                "sections": {
                    "History": "The field of AI research was founded at a workshop at Dartmouth College in 1956.",
                    "Applications": "AI is used in various fields including healthcare, finance, and transportation.",
                    "Ethics": "AI ethics is a set of values, principles, and techniques that employ widely accepted standards."
                }
            }
        }
        
        self.search_results = {
            "python": [
                {"title": "Python (programming language)", "page_id": 23862, "snippet": "Python is a programming language"},
                {"title": "Python (mythology)", "page_id": 24314, "snippet": "In Greek mythology, Python was a serpent"}
            ],
            "AI": [
                {"title": "Artificial intelligence", "page_id": 1335, "snippet": "AI is intelligence demonstrated by machines"}
            ]
        }
    
    async def search(self, query: str, limit: int = 10) -> List[Dict]:
        """Mock search implementation."""
        await asyncio.sleep(0.1)  # Simulate network delay
        query_lower = query.lower()
        
        results = []
        for search_term, search_results in self.search_results.items():
            if search_term in query_lower:
                results.extend(search_results[:limit])
        
        return results
    
    async def get_page(self, title: str) -> Optional[Dict]:
        """Mock page retrieval."""
        await asyncio.sleep(0.1)  # Simulate network delay
        return self.articles.get(title)


class WikipediaSearch:
    """
    Production-ready Wikipedia search and content extraction system.
    
    Features:
    - Multi-language support
    - Advanced search strategies
    - Content extraction and summarization
    - Rate limiting and caching
    - Image and media retrieval
    - Citation extraction
    - Historical revisions access
    - Disambiguation handling
    """
    
    def __init__(
        self,
        language: str = "en",
        user_agent: str = "WikipediaSearch/1.0 (https://example.com/contact)",
        cache_ttl: int = 3600,
        rate_limit_requests: int = 10,
        rate_limit_window: int = 60,
        use_mock: bool = False
    ):
        """
        Initialize Wikipedia search client.
        
        Args:
            language: Wikipedia language edition (e.g., 'en', 'es', 'fr')
            user_agent: User agent string for API requests
            cache_ttl: Cache time-to-live in seconds
            rate_limit_requests: Maximum requests per time window
            rate_limit_window: Rate limiting time window in seconds
            use_mock: Use mock API for testing
        """
        self.language = language
        self.user_agent = user_agent
        self.base_url = f"https://{language}.wikipedia.org"
        self.api_url = f"{self.base_url}/api/rest_v1"
        self.wiki_api_url = f"{self.base_url}/w/api.php"
        
        # Initialize components
        self.cache: Dict[str, CacheEntry] = {}
        self.rate_limiter = RateLimiter(rate_limit_requests, rate_limit_window)
        self.session = None
        
        # Mock API for testing
        self.use_mock = use_mock
        if use_mock:
            self.mock_api = MockWikipediaAPI()
        
        # Statistics
        self.stats = {
            "requests_made": 0,
            "cache_hits": 0,
            "cache_misses": 0,
            "errors": 0
        }
    
    async def __aenter__(self):
        """Async context manager entry."""
        self.session = aiohttp.ClientSession(
            headers={"User-Agent": self.user_agent},
            timeout=aiohttp.ClientTimeout(total=30)
        )
        return self
    
    async def __aexit__(self, exc_type, exc_val, exc_tb):
        """Async context manager exit."""
        if self.session:
            await self.session.close()
    
    def _get_cache_key(self, method: str, **kwargs) -> str:
        """Generate cache key for method and parameters."""
        key_data = f"{method}:{json.dumps(kwargs, sort_keys=True)}"
        return hashlib.md5(key_data.encode()).hexdigest()
    
    def _get_from_cache(self, cache_key: str) -> Optional[Any]:
        """Retrieve item from cache if not expired."""
        if cache_key in self.cache:
            entry = self.cache[cache_key]
            if not entry.is_expired:
                self.stats["cache_hits"] += 1
                return entry.data
            else:
                del self.cache[cache_key]
        
        self.stats["cache_misses"] += 1
        return None
    
    def _store_in_cache(self, cache_key: str, data: Any, ttl: int = None) -> None:
        """Store item in cache."""
        ttl = ttl or 3600
        self.cache[cache_key] = CacheEntry(data, datetime.now(), ttl)
    
    async def _make_request(self, url: str, params: Dict = None) -> Optional[Dict]:
        """Make HTTP request with rate limiting and error handling."""
        await self.rate_limiter.acquire()
        
        try:
            if not self.session:
                raise RuntimeError("WikipediaSearch must be used as async context manager")
            
            self.stats["requests_made"] += 1
            
            async with self.session.get(url, params=params) as response:
                if response.status == 200:
                    return await response.json()
                elif response.status == 404:
                    return None
                else:
                    logger.warning(f"HTTP {response.status} for {url}")
                    return None
                    
        except Exception as e:
            self.stats["errors"] += 1
            logger.error(f"Request failed for {url}: {e}")
            return None
    
    async def search(
        self,
        query: str,
        limit: int = 10,
        search_type: str = "auto"
    ) -> List[SearchResult]:
        """
        Search Wikipedia with multiple strategies.
        
        Args:
            query: Search query
            limit: Maximum number of results
            search_type: Search strategy ('auto', 'exact', 'fuzzy', 'category', 'fulltext')
        
        Returns:
            List of SearchResult objects
        """
        cache_key = self._get_cache_key("search", query=query, limit=limit, search_type=search_type)
        cached_result = self._get_from_cache(cache_key)
        if cached_result:
            return cached_result
        
        if self.use_mock:
            raw_results = await self.mock_api.search(query, limit)
            results = [
                SearchResult(
                    title=r["title"],
                    page_id=r["page_id"],
                    snippet=r["snippet"],
                    url=f"{self.base_url}/wiki/{quote(r['title'])}",
                    score=1.0,
                    language=self.language
                )
                for r in raw_results
            ]
            self._store_in_cache(cache_key, results)
            return results
        
        results = []
        
        if search_type in ("auto", "exact"):
            results.extend(await self._exact_search(query, limit))
        
        if search_type in ("auto", "fulltext") and len(results) < limit:
            remaining = limit - len(results)
            results.extend(await self._fulltext_search(query, remaining))
        
        if search_type in ("auto", "fuzzy") and len(results) < limit:
            remaining = limit - len(results)
            results.extend(await self._fuzzy_search(query, remaining))
        
        if search_type == "category":
            results.extend(await self._category_search(query, limit))
        
        # Remove duplicates and sort by relevance
        seen_titles = set()
        unique_results = []
        for result in results:
            if result.title not in seen_titles:
                seen_titles.add(result.title)
                unique_results.append(result)
        
        unique_results.sort(key=lambda x: x.score, reverse=True)
        final_results = unique_results[:limit]
        
        self._store_in_cache(cache_key, final_results)
        return final_results
    
    async def _exact_search(self, query: str, limit: int) -> List[SearchResult]:
        """Exact title search."""
        params = {
            "action": "query",
            "format": "json",
            "list": "search",
            "srsearch": f"intitle:\"{query}\"",
            "srlimit": limit,
            "srwhat": "title"
        }
        
        data = await self._make_request(self.wiki_api_url, params)
        if not data or "query" not in data:
            return []
        
        results = []
        for item in data["query"]["search"]:
            results.append(SearchResult(
                title=item["title"],
                page_id=item["pageid"],
                snippet=item.get("snippet", ""),
                url=f"{self.base_url}/wiki/{quote(item['title'])}",
                score=0.9,
                match_type="exact",
                language=self.language
            ))
        
        return results
    
    async def _fulltext_search(self, query: str, limit: int) -> List[SearchResult]:
        """Full-text content search."""
        params = {
            "action": "query",
            "format": "json",
            "list": "search",
            "srsearch": query,
            "srlimit": limit,
            "srwhat": "text"
        }
        
        data = await self._make_request(self.wiki_api_url, params)
        if not data or "query" not in data:
            return []
        
        results = []
        for item in data["query"]["search"]:
            results.append(SearchResult(
                title=item["title"],
                page_id=item["pageid"],
                snippet=item.get("snippet", ""),
                url=f"{self.base_url}/wiki/{quote(item['title'])}",
                score=0.7,
                match_type="fulltext",
                language=self.language
            ))
        
        return results
    
    async def _fuzzy_search(self, query: str, limit: int) -> List[SearchResult]:
        """Fuzzy search using opensearch API."""
        params = {
            "action": "opensearch",
            "format": "json",
            "search": query,
            "limit": limit
        }
        
        data = await self._make_request(self.wiki_api_url, params)
        if not data or len(data) < 4:
            return []
        
        titles, descriptions, urls = data[1], data[2], data[3]
        results = []
        
        for i, (title, description, url) in enumerate(zip(titles, descriptions, urls)):
            # Calculate fuzzy match score
            score = difflib.SequenceMatcher(None, query.lower(), title.lower()).ratio()
            
            results.append(SearchResult(
                title=title,
                page_id=0,  # Not provided by opensearch
                snippet=description,
                url=url,
                score=score * 0.6,  # Lower base score for fuzzy matches
                match_type="fuzzy",
                language=self.language
            ))
        
        return results
    
    async def _category_search(self, category: str, limit: int) -> List[SearchResult]:
        """Search within a category."""
        params = {
            "action": "query",
            "format": "json",
            "list": "categorymembers",
            "cmtitle": f"Category:{category}",
            "cmlimit": limit
        }
        
        data = await self._make_request(self.wiki_api_url, params)
        if not data or "query" not in data:
            return []
        
        results = []
        for item in data["query"]["categorymembers"]:
            if item["ns"] == 0:  # Main namespace only
                results.append(SearchResult(
                    title=item["title"],
                    page_id=item["pageid"],
                    snippet="",
                    url=f"{self.base_url}/wiki/{quote(item['title'])}",
                    score=0.5,
                    match_type="category",
                    language=self.language
                ))
        
        return results
    
    async def get_article(self, title: str, include_sections: bool = True) -> Optional[WikipediaArticle]:
        """
        Retrieve a Wikipedia article with comprehensive content.
        
        Args:
            title: Article title
            include_sections: Whether to include section content
        
        Returns:
            WikipediaArticle object or None if not found
        """
        cache_key = self._get_cache_key("get_article", title=title, include_sections=include_sections)
        cached_result = self._get_from_cache(cache_key)
        if cached_result:
            return cached_result
        
        if self.use_mock:
            data = await self.mock_api.get_page(title)
            if data:
                article = WikipediaArticle(
                    title=data["title"],
                    page_id=data["page_id"],
                    url=f"{self.base_url}/wiki/{quote(title)}",
                    content=data["content"],
                    summary=data["summary"],
                    sections=data.get("sections", {}),
                    categories=data.get("categories", []),
                    links=data.get("links", []),
                    language=self.language
                )
                self._store_in_cache(cache_key, article)
                return article
            return None
        
        # Get basic page info
        page_info = await self._get_page_info(title)
        if not page_info:
            return None
        
        # Check for disambiguation or redirect
        if page_info.get("disambiguation", False):
            article = WikipediaArticle(
                title=page_info["title"],
                page_id=page_info["page_id"],
                url=f"{self.base_url}/wiki/{quote(page_info['title'])}",
                disambiguation=True,
                language=self.language
            )
            self._store_in_cache(cache_key, article)
            return article
        
        if "redirect" in page_info:
            article = WikipediaArticle(
                title=page_info["title"],
                page_id=page_info["page_id"],
                url=f"{self.base_url}/wiki/{quote(page_info['title'])}",
                redirect_target=page_info["redirect"],
                language=self.language
            )
            self._store_in_cache(cache_key, article)
            return article
        
        # Get content
        content = await self._get_page_content(title)
        if not content:
            return None
        
        # Build comprehensive article object
        article = WikipediaArticle(
            title=page_info["title"],
            page_id=page_info["page_id"],
            url=f"{self.base_url}/wiki/{quote(page_info['title'])}",
            content=content.get("content", ""),
            summary=content.get("summary", ""),
            sections=content.get("sections", {}) if include_sections else {},
            categories=content.get("categories", []),
            links=content.get("links", []),
            images=content.get("images", []),
            references=content.get("references", []),
            infobox=content.get("infobox", {}),
            coordinates=content.get("coordinates"),
            language=self.language,
            last_modified=content.get("last_modified"),
            revision_id=content.get("revision_id")
        )
        
        self._store_in_cache(cache_key, article)
        return article
    
    async def _get_page_info(self, title: str) -> Optional[Dict]:
        """Get basic page information."""
        params = {
            "action": "query",
            "format": "json",
            "titles": title,
            "prop": "info|pageprops",
            "inprop": "url",
            "redirects": 1
        }
        
        data = await self._make_request(self.wiki_api_url, params)
        if not data or "query" not in data:
            return None
        
        pages = data["query"]["pages"]
        if not pages or "-1" in pages:
            return None
        
        page = next(iter(pages.values()))
        
        result = {
            "title": page["title"],
            "page_id": page["pageid"],
            "url": page["fullurl"]
        }
        
        # Check for disambiguation
        pageprops = page.get("pageprops", {})
        if "disambiguation" in pageprops:
            result["disambiguation"] = True
        
        # Check for redirects
        if "redirects" in data["query"]:
            redirect_info = data["query"]["redirects"][0]
            result["redirect"] = redirect_info["to"]
        
        return result
    
    async def _get_page_content(self, title: str) -> Optional[Dict]:
        """Get comprehensive page content."""
        # Get page content using multiple API calls for different data
        tasks = [
            self._get_page_text(title),
            self._get_page_categories(title),
            self._get_page_links(title),
            self._get_page_images(title)
        ]
        
        results = await asyncio.gather(*tasks, return_exceptions=True)
        
        content = {}
        if not isinstance(results[0], Exception) and results[0]:
            content.update(results[0])
        if not isinstance(results[1], Exception) and results[1]:
            content["categories"] = results[1]
        if not isinstance(results[2], Exception) and results[2]:
            content["links"] = results[2]
        if not isinstance(results[3], Exception) and results[3]:
            content["images"] = results[3]
        
        return content if content else None
    
    async def _get_page_text(self, title: str) -> Optional[Dict]:
        """Get page text content and extract sections."""
        params = {
            "action": "query",
            "format": "json",
            "titles": title,
            "prop": "extracts|revisions",
            "exintro": False,
            "explaintext": True,
            "rvprop": "timestamp|ids"
        }
        
        data = await self._make_request(self.wiki_api_url, params)
        if not data or "query" not in data:
            return None
        
        pages = data["query"]["pages"]
        if not pages or "-1" in pages:
            return None
        
        page = next(iter(pages.values()))
        content = page.get("extract", "")
        
        result = {"content": content}
        
        # Extract summary (first paragraph)
        if content:
            paragraphs = content.split('\n\n')
            result["summary"] = paragraphs[0] if paragraphs else ""
        
        # Parse sections
        sections = {}
        current_section = None
        current_content = []
        
        for line in content.split('\n'):
            if line.startswith('== ') and line.endswith(' =='):
                # Save previous section
                if current_section:
                    sections[current_section] = '\n'.join(current_content).strip()
                # Start new section
                current_section = line.strip('= ')
                current_content = []
            elif current_section:
                current_content.append(line)
        
        # Save last section
        if current_section:
            sections[current_section] = '\n'.join(current_content).strip()
        
        result["sections"] = sections
        
        # Add revision info
        if "revisions" in page:
            rev = page["revisions"][0]
            result["revision_id"] = rev.get("revid")
            if "timestamp" in rev:
                result["last_modified"] = datetime.fromisoformat(
                    rev["timestamp"].replace('Z', '+00:00')
                )
        
        return result
    
    async def _get_page_categories(self, title: str) -> List[str]:
        """Get page categories."""
        params = {
            "action": "query",
            "format": "json",
            "titles": title,
            "prop": "categories",
            "cllimit": 500
        }
        
        data = await self._make_request(self.wiki_api_url, params)
        if not data or "query" not in data:
            return []
        
        pages = data["query"]["pages"]
        if not pages or "-1" in pages:
            return []
        
        page = next(iter(pages.values()))
        categories = page.get("categories", [])
        
        return [cat["title"].replace("Category:", "") for cat in categories]
    
    async def _get_page_links(self, title: str) -> List[str]:
        """Get page outbound links."""
        params = {
            "action": "query",
            "format": "json",
            "titles": title,
            "prop": "links",
            "pllimit": 500,
            "plnamespace": 0  # Main namespace only
        }
        
        data = await self._make_request(self.wiki_api_url, params)
        if not data or "query" not in data:
            return []
        
        pages = data["query"]["pages"]
        if not pages or "-1" in pages:
            return []
        
        page = next(iter(pages.values()))
        links = page.get("links", [])
        
        return [link["title"] for link in links]
    
    async def _get_page_images(self, title: str) -> List[Dict[str, str]]:
        """Get page images."""
        params = {
            "action": "query",
            "format": "json",
            "titles": title,
            "prop": "images",
            "imlimit": 50
        }
        
        data = await self._make_request(self.wiki_api_url, params)
        if not data or "query" not in data:
            return []
        
        pages = data["query"]["pages"]
        if not pages or "-1" in pages:
            return []
        
        page = next(iter(pages.values()))
        images = page.get("images", [])
        
        # Get image info
        image_info = []
        if images:
            image_titles = [img["title"] for img in images[:10]]  # Limit to 10 images
            info_params = {
                "action": "query",
                "format": "json",
                "titles": "|".join(image_titles),
                "prop": "imageinfo",
                "iiprop": "url|size|mime"
            }
            
            info_data = await self._make_request(self.wiki_api_url, info_params)
            if info_data and "query" in info_data:
                for page_id, img_page in info_data["query"]["pages"].items():
                    if "imageinfo" in img_page:
                        img_info = img_page["imageinfo"][0]
                        image_info.append({
                            "title": img_page["title"],
                            "url": img_info.get("url", ""),
                            "width": img_info.get("width", 0),
                            "height": img_info.get("height", 0),
                            "mime": img_info.get("mime", "")
                        })
        
        return image_info
    
    async def get_related_articles(self, title: str, limit: int = 10) -> List[SearchResult]:
        """
        Get articles related to the given title.
        
        Args:
            title: Article title
            limit: Maximum number of related articles
        
        Returns:
            List of related articles as SearchResult objects
        """
        cache_key = self._get_cache_key("get_related", title=title, limit=limit)
        cached_result = self._get_from_cache(cache_key)
        if cached_result:
            return cached_result
        
        related = []
        
        # Get articles from the same categories
        article = await self.get_article(title, include_sections=False)
        if article and article.categories:
            # Sample a few categories to avoid too many results
            sample_categories = article.categories[:3]
            for category in sample_categories:
                category_results = await self._category_search(category, limit // len(sample_categories) + 1)
                # Filter out the original article
                category_results = [r for r in category_results if r.title != title]
                related.extend(category_results)
        
        # Get articles linked from this page
        if article and article.links:
            # Sample some links
            sample_links = article.links[:5]
            for link_title in sample_links:
                if len(related) >= limit:
                    break
                try:
                    linked_article = await self.get_article(link_title, include_sections=False)
                    if linked_article and not linked_article.disambiguation:
                        related.append(SearchResult(
                            title=linked_article.title,
                            page_id=linked_article.page_id,
                            snippet=linked_article.summary[:200] if linked_article.summary else "",
                            url=linked_article.url,
                            score=0.4,
                            match_type="linked",
                            language=self.language
                        ))
                except Exception:
                    continue
        
        # Remove duplicates and sort
        seen_titles = set()
        unique_related = []
        for result in related:
            if result.title not in seen_titles and result.title != title:
                seen_titles.add(result.title)
                unique_related.append(result)
        
        unique_related.sort(key=lambda x: x.score, reverse=True)
        final_results = unique_related[:limit]
        
        self._store_in_cache(cache_key, final_results)
        return final_results
    
    async def get_article_revisions(self, title: str, limit: int = 10) -> List[Dict]:
        """
        Get revision history for an article.
        
        Args:
            title: Article title
            limit: Maximum number of revisions
        
        Returns:
            List of revision dictionaries
        """
        params = {
            "action": "query",
            "format": "json",
            "titles": title,
            "prop": "revisions",
            "rvlimit": limit,
            "rvprop": "ids|timestamp|user|comment|size"
        }
        
        data = await self._make_request(self.wiki_api_url, params)
        if not data or "query" not in data:
            return []
        
        pages = data["query"]["pages"]
        if not pages or "-1" in pages:
            return []
        
        page = next(iter(pages.values()))
        revisions = page.get("revisions", [])
        
        return [
            {
                "revision_id": rev["revid"],
                "timestamp": datetime.fromisoformat(rev["timestamp"].replace('Z', '+00:00')),
                "user": rev.get("user", "Anonymous"),
                "comment": rev.get("comment", ""),
                "size": rev.get("size", 0)
            }
            for rev in revisions
        ]
    
    async def extract_citations(self, title: str) -> List[Dict[str, str]]:
        """
        Extract citations/references from an article.
        
        Args:
            title: Article title
        
        Returns:
            List of citation dictionaries
        """
        # Get raw wikitext to parse references
        params = {
            "action": "query",
            "format": "json",
            "titles": title,
            "prop": "revisions",
            "rvprop": "content"
        }
        
        data = await self._make_request(self.wiki_api_url, params)
        if not data or "query" not in data:
            return []
        
        pages = data["query"]["pages"]
        if not pages or "-1" in pages:
            return []
        
        page = next(iter(pages.values()))
        if "revisions" not in page:
            return []
        
        content = page["revisions"][0].get("*", "")
        
        # Simple citation extraction using regex
        citations = []
        
        # Look for <ref> tags
        ref_pattern = r'<ref[^>]*>(.*?)</ref>'
        refs = re.findall(ref_pattern, content, re.DOTALL | re.IGNORECASE)
        
        for i, ref in enumerate(refs):
            # Clean up the reference text
            ref_clean = re.sub(r'<[^>]+>', '', ref).strip()
            if ref_clean:
                citations.append({
                    "id": str(i + 1),
                    "text": ref_clean[:500],  # Truncate long citations
                    "type": "inline"
                })
        
        # Look for external links
        ext_link_pattern = r'\[(https?://[^\s\]]+)\s*([^\]]*)\]'
        ext_links = re.findall(ext_link_pattern, content)
        
        for url, text in ext_links:
            citations.append({
                "id": f"ext_{len(citations) + 1}",
                "url": url,
                "text": text or url,
                "type": "external"
            })
        
        return citations[:50]  # Limit to 50 citations
    
    async def handle_disambiguation(self, title: str) -> List[SearchResult]:
        """
        Handle disambiguation pages by extracting linked articles.
        
        Args:
            title: Disambiguation page title
        
        Returns:
            List of disambiguated options as SearchResult objects
        """
        article = await self.get_article(title, include_sections=True)
        if not article or not article.disambiguation:
            return []
        
        # Extract disambiguation options from content
        options = []
        lines = article.content.split('\n')
        
        for line in lines:
            # Look for lines that start with * and contain links
            if line.startswith('*') and '[[' in line:
                # Extract the first link from the line
                link_match = re.search(r'\[\[([^\]|]+)', line)
                if link_match:
                    link_title = link_match.group(1)
                    # Extract description (text after the link)
                    description = re.sub(r'\[\[[^\]]+\]\]', '', line).strip(' *-,')
                    
                    options.append(SearchResult(
                        title=link_title,
                        page_id=0,  # Will be filled when accessed
                        snippet=description[:200],
                        url=f"{self.base_url}/wiki/{quote(link_title)}",
                        score=0.8,
                        match_type="disambiguation",
                        language=self.language
                    ))
        
        return options[:20]  # Limit to 20 options
    
    async def search_in_language(self, query: str, language: str, limit: int = 10) -> List[SearchResult]:
        """
        Search in a specific Wikipedia language edition.
        
        Args:
            query: Search query
            language: Language code (e.g., 'es', 'fr', 'de')
            limit: Maximum number of results
        
        Returns:
            List of SearchResult objects
        """
        # Create temporary search instance for the target language
        temp_search = WikipediaSearch(
            language=language,
            user_agent=self.user_agent,
            use_mock=self.use_mock
        )
        
        async with temp_search:
            return await temp_search.search(query, limit)
    
    def get_statistics(self) -> Dict[str, Any]:
        """Get usage statistics."""
        cache_size = len(self.cache)
        expired_entries = sum(1 for entry in self.cache.values() if entry.is_expired)
        
        return {
            **self.stats,
            "cache_size": cache_size,
            "expired_cache_entries": expired_entries,
            "cache_hit_rate": (
                self.stats["cache_hits"] / 
                (self.stats["cache_hits"] + self.stats["cache_misses"])
                if (self.stats["cache_hits"] + self.stats["cache_misses"]) > 0 
                else 0
            )
        }
    
    def clear_cache(self) -> None:
        """Clear the cache."""
        self.cache.clear()
    
    def cleanup_expired_cache(self) -> int:
        """Remove expired cache entries and return number removed."""
        expired_keys = [
            key for key, entry in self.cache.items()
            if entry.is_expired
        ]
        
        for key in expired_keys:
            del self.cache[key]
        
        return len(expired_keys)


# Convenience functions for common use cases

async def search_wikipedia(
    query: str,
    limit: int = 10,
    language: str = "en",
    search_type: str = "auto"
) -> List[SearchResult]:
    """
    Convenience function for Wikipedia search.
    
    Args:
        query: Search query
        limit: Maximum results
        language: Language edition
        search_type: Search strategy
    
    Returns:
        List of SearchResult objects
    """
    async with WikipediaSearch(language=language) as wiki:
        return await wiki.search(query, limit, search_type)


async def get_wikipedia_article(
    title: str,
    language: str = "en",
    include_sections: bool = True
) -> Optional[WikipediaArticle]:
    """
    Convenience function for getting a Wikipedia article.
    
    Args:
        title: Article title
        language: Language edition
        include_sections: Include section content
    
    Returns:
        WikipediaArticle object or None
    """
    async with WikipediaSearch(language=language) as wiki:
        return await wiki.get_article(title, include_sections)


async def get_wikipedia_summary(title: str, language: str = "en") -> Optional[str]:
    """
    Convenience function for getting just the article summary.
    
    Args:
        title: Article title
        language: Language edition
    
    Returns:
        Article summary or None
    """
    article = await get_wikipedia_article(title, language, include_sections=False)
    return article.summary if article else None


# Example usage and demonstration
async def main():
    """Example usage of the WikipediaSearch system."""
    print("Wikipedia Search Integration - Example Usage")
    print("=" * 50)
    
    # Initialize search client
    async with WikipediaSearch(language="en") as wiki:
        print("\n1. Basic Search:")
        results = await wiki.search("Python programming", limit=5)
        for i, result in enumerate(results, 1):
            print(f"  {i}. {result.title} (score: {result.score:.2f})")
            print(f"     {result.snippet[:100]}...")
        
        print("\n2. Get Full Article:")
        if results:
            article = await wiki.get_article(results[0].title)
            if article:
                print(f"  Title: {article.title}")
                print(f"  Summary: {article.summary[:200]}...")
                print(f"  Sections: {len(article.sections)}")
                print(f"  Categories: {len(article.categories)}")
                print(f"  Links: {len(article.links)}")
        
        print("\n3. Related Articles:")
        if results:
            related = await wiki.get_related_articles(results[0].title, limit=3)
            for i, rel in enumerate(related, 1):
                print(f"  {i}. {rel.title}")
        
        print("\n4. Statistics:")
        stats = wiki.get_statistics()
        for key, value in stats.items():
            print(f"  {key}: {value}")


if __name__ == "__main__":
    asyncio.run(main())