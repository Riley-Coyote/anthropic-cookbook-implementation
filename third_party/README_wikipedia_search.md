# Wikipedia Search Integration

A comprehensive, production-ready Wikipedia search and content extraction system built for the Anthropic Cookbook. This implementation provides advanced search capabilities, multi-language support, intelligent caching, and robust error handling.

## Features

### Core Functionality
- **Multi-strategy Search**: Exact match, fuzzy search, full-text search, and category-based search
- **Comprehensive Content Extraction**: Article text, sections, categories, links, images, and metadata
- **Multi-language Support**: Search across different Wikipedia language editions
- **Related Articles Discovery**: Find articles connected through categories and links
- **Disambiguation Handling**: Automatic detection and resolution of ambiguous terms

### Advanced Features
- **Rate Limiting**: Configurable request throttling to respect Wikipedia's API limits
- **Intelligent Caching**: Time-based caching with automatic cleanup of expired entries
- **Citation Extraction**: Parse and extract references from Wikipedia articles
- **Revision History**: Access to article revision history and change tracking
- **Image and Media Retrieval**: Extract images, media files, and associated metadata
- **Statistics Tracking**: Monitor API usage, cache performance, and error rates

### Production Ready
- **Async/Await Support**: Fully asynchronous API using aiohttp for high performance
- **Error Handling**: Comprehensive error handling for network issues and malformed responses
- **Mock API for Testing**: Built-in mock Wikipedia API for development and testing
- **Comprehensive Test Suite**: 25+ tests covering all functionality and edge cases
- **Type Hints**: Full type annotations for better IDE support and code quality

## Installation

```bash
# Install required dependencies
pip install -r requirements_wikipedia.txt

# Or install individually
pip install aiohttp requests beautifulsoup4 pytest pytest-asyncio
```

## Quick Start

### Basic Usage

```python
import asyncio
from wikipedia_search import search_wikipedia, get_wikipedia_article

async def main():
    # Simple search
    results = await search_wikipedia("Python programming", limit=5)
    for result in results:
        print(f"{result.title}: {result.snippet}")
    
    # Get full article
    article = await get_wikipedia_article("Artificial intelligence")
    if article:
        print(f"Title: {article.title}")
        print(f"Summary: {article.summary}")
        print(f"Sections: {len(article.sections)}")

asyncio.run(main())
```

### Advanced Usage

```python
import asyncio
from wikipedia_search import WikipediaSearch

async def advanced_example():
    async with WikipediaSearch(language="en") as wiki:
        # Different search strategies
        exact = await wiki.search("Machine Learning", search_type="exact")
        fuzzy = await wiki.search("Masheen Lerning", search_type="fuzzy")  # Handles typos
        
        # Get comprehensive article data
        article = await wiki.get_article("Deep learning", include_sections=True)
        
        # Find related articles
        related = await wiki.get_related_articles(article.title, limit=5)
        
        # Get article revisions
        revisions = await wiki.get_article_revisions(article.title, limit=10)
        
        # Extract citations
        citations = await wiki.extract_citations(article.title)
        
        # Check statistics
        stats = wiki.get_statistics()
        print(f"Cache hit rate: {stats['cache_hit_rate']:.2%}")

asyncio.run(advanced_example())
```

## API Reference

### Core Classes

#### `WikipediaSearch`

Main search client with comprehensive functionality.

**Constructor Parameters:**
- `language: str = "en"` - Wikipedia language edition
- `user_agent: str` - User agent string for API requests
- `cache_ttl: int = 3600` - Cache time-to-live in seconds
- `rate_limit_requests: int = 10` - Maximum requests per time window
- `rate_limit_window: int = 60` - Rate limiting time window in seconds
- `use_mock: bool = False` - Use mock API for testing

**Key Methods:**

```python
# Search Wikipedia
async def search(query: str, limit: int = 10, search_type: str = "auto") -> List[SearchResult]

# Get full article
async def get_article(title: str, include_sections: bool = True) -> Optional[WikipediaArticle]

# Find related articles
async def get_related_articles(title: str, limit: int = 10) -> List[SearchResult]

# Handle disambiguation pages
async def handle_disambiguation(title: str) -> List[SearchResult]

# Extract citations
async def extract_citations(title: str) -> List[Dict[str, str]]

# Get revision history
async def get_article_revisions(title: str, limit: int = 10) -> List[Dict]

# Search in different language
async def search_in_language(query: str, language: str, limit: int = 10) -> List[SearchResult]

# Management methods
def get_statistics() -> Dict[str, Any]
def clear_cache() -> None
def cleanup_expired_cache() -> int
```

#### `WikipediaArticle`

Comprehensive article representation.

**Properties:**
- `title: str` - Article title
- `page_id: int` - Wikipedia page ID
- `url: str` - Full Wikipedia URL
- `content: str` - Full article text
- `summary: str` - Article summary/introduction
- `sections: Dict[str, str]` - Article sections
- `categories: List[str]` - Article categories
- `links: List[str]` - Outbound links
- `images: List[Dict[str, str]]` - Images with metadata
- `references: List[Dict[str, str]]` - Citations and references
- `infobox: Dict[str, str]` - Infobox data
- `coordinates: Optional[Tuple[float, float]]` - Geographic coordinates
- `language: str` - Language edition
- `last_modified: Optional[datetime]` - Last modification date
- `revision_id: Optional[int]` - Current revision ID
- `disambiguation: bool` - Is disambiguation page
- `redirect_target: Optional[str]` - Redirect target if applicable

#### `SearchResult`

Search result representation.

**Properties:**
- `title: str` - Article title
- `page_id: int` - Wikipedia page ID
- `snippet: str` - Search result snippet
- `url: str` - Wikipedia URL
- `score: float` - Relevance score (0.0-1.0)
- `match_type: str` - Type of match (exact, fuzzy, category, fulltext)
- `language: str` - Language edition
- `namespace: int` - Wikipedia namespace

### Search Strategies

The system supports multiple search strategies:

1. **`auto`** (default): Combines multiple strategies for best results
2. **`exact`**: Exact title matching for precise results
3. **`fuzzy`**: Handles typos and approximate matches
4. **`fulltext`**: Searches article content, not just titles
5. **`category`**: Searches within specific categories

### Multi-language Support

```python
# Search in Spanish
async with WikipediaSearch(language="es") as wiki:
    results = await wiki.search("inteligencia artificial")

# Search across multiple languages
languages = ["en", "es", "fr", "de"]
for lang in languages:
    results = await wiki.search_in_language("machine learning", lang)
```

### Caching and Performance

The system includes intelligent caching to improve performance:

```python
async with WikipediaSearch(cache_ttl=3600) as wiki:  # 1 hour cache
    # First search - hits API
    await wiki.search("python")
    
    # Second search - hits cache (much faster)
    await wiki.search("python")
    
    # Check cache performance
    stats = wiki.get_statistics()
    print(f"Cache hit rate: {stats['cache_hit_rate']:.2%}")
    
    # Clean up expired entries
    removed = wiki.cleanup_expired_cache()
    print(f"Removed {removed} expired entries")
```

### Rate Limiting

Built-in rate limiting respects Wikipedia's API guidelines:

```python
# Configure rate limiting
wiki = WikipediaSearch(
    rate_limit_requests=10,  # 10 requests
    rate_limit_window=60     # per 60 seconds
)
```

### Error Handling

The system gracefully handles various error conditions:

```python
async with WikipediaSearch() as wiki:
    # Non-existent articles return None
    article = await wiki.get_article("Non Existent Article")
    if article is None:
        print("Article not found")
    
    # Network errors are caught and logged
    results = await wiki.search("query")  # Returns empty list on error
    
    # Malformed responses are handled gracefully
    # Statistics track error counts
    stats = wiki.get_statistics()
    print(f"Errors encountered: {stats['errors']}")
```

## Testing

The package includes a comprehensive test suite with 25+ tests:

```bash
# Run all tests
python -m pytest test_wikipedia_search.py -v

# Run specific test categories
python -m pytest test_wikipedia_search.py::TestWikipediaSearch -v
python -m pytest test_wikipedia_search.py::TestErrorHandling -v

# Run with coverage
python -m pytest test_wikipedia_search.py --cov=wikipedia_search
```

### Mock API for Development

Use the built-in mock API for development and testing:

```python
# Enable mock mode
wiki = WikipediaSearch(use_mock=True)

# Mock API provides sample articles for testing
async with wiki:
    results = await wiki.search("python")  # Returns mock data
    article = await wiki.get_article("Python (programming language)")
```

## Examples

### Example 1: Research Assistant

```python
async def research_topic(topic: str):
    """Research a topic comprehensively."""
    async with WikipediaSearch() as wiki:
        # Initial search
        results = await wiki.search(topic, limit=5)
        if not results:
            return f"No results found for {topic}"
        
        # Get main article
        main_article = await wiki.get_article(results[0].title)
        
        # Get related articles
        related = await wiki.get_related_articles(main_article.title, limit=5)
        
        # Extract citations for further reading
        citations = await wiki.extract_citations(main_article.title)
        
        return {
            "main_article": main_article,
            "related_articles": related,
            "citations": citations[:10]  # Top 10 citations
        }

# Usage
research_data = await research_topic("quantum computing")
```

### Example 2: Multi-language Content Finder

```python
async def find_multilingual_content(topic: str):
    """Find content in multiple languages."""
    languages = ["en", "es", "fr", "de", "it"]
    results = {}
    
    for lang in languages:
        async with WikipediaSearch(language=lang) as wiki:
            search_results = await wiki.search(topic, limit=1)
            if search_results:
                article = await wiki.get_article(search_results[0].title)
                results[lang] = {
                    "title": article.title,
                    "summary": article.summary,
                    "url": article.url
                }
    
    return results
```

### Example 3: Citation Extractor

```python
async def extract_academic_sources(topic: str):
    """Extract academic sources from Wikipedia articles."""
    async with WikipediaSearch() as wiki:
        # Find relevant articles
        results = await wiki.search(topic, limit=3)
        
        all_citations = []
        for result in results:
            citations = await wiki.extract_citations(result.title)
            # Filter for academic sources
            academic_citations = [
                cit for cit in citations 
                if any(domain in cit.get("url", "") for domain in 
                      ["doi.org", "pubmed", "arxiv.org", "scholar.google"])
            ]
            all_citations.extend(academic_citations)
        
        return all_citations
```

## Configuration

### Environment Variables

You can configure the system using environment variables:

```bash
export WIKIPEDIA_USER_AGENT="YourApp/1.0 (contact@example.com)"
export WIKIPEDIA_CACHE_TTL="7200"  # 2 hours
export WIKIPEDIA_RATE_LIMIT="20"   # 20 requests per minute
```

### Custom Configuration

```python
# Custom configuration
config = {
    "user_agent": "MyApp/1.0 (contact@example.com)",
    "cache_ttl": 7200,  # 2 hours
    "rate_limit_requests": 20,
    "rate_limit_window": 60
}

wiki = WikipediaSearch(**config)
```

## Performance Considerations

### Memory Usage

- Cache entries are automatically cleaned up when expired
- Use `cleanup_expired_cache()` periodically for long-running applications
- Consider reducing `cache_ttl` for memory-constrained environments

### API Usage

- Default rate limiting is conservative (10 requests/minute)
- Increase limits carefully, respecting Wikipedia's terms of service
- Use caching effectively to minimize API calls

### Async Best Practices

```python
# Good: Use context manager for proper cleanup
async with WikipediaSearch() as wiki:
    results = await wiki.search("topic")

# Good: Batch operations
async with WikipediaSearch() as wiki:
    tasks = [wiki.get_article(title) for title in titles]
    articles = await asyncio.gather(*tasks)

# Avoid: Creating new instances for each operation
# This prevents effective caching and rate limiting
```

## Contributing

### Development Setup

```bash
# Install development dependencies
pip install -r requirements_wikipedia.txt
pip install black flake8 mypy

# Run tests
python -m pytest test_wikipedia_search.py -v

# Format code
black wikipedia_search.py test_wikipedia_search.py

# Type checking
mypy wikipedia_search.py
```

### Adding Features

1. Add functionality to the main `WikipediaSearch` class
2. Include comprehensive error handling
3. Add caching for performance
4. Write tests covering normal and edge cases
5. Update documentation and examples

## License

This implementation is part of the Anthropic Cookbook and follows the same licensing terms.

## Changelog

### Version 1.0.0
- Initial implementation with full feature set
- Comprehensive test suite (25+ tests)
- Multi-language support
- Advanced caching and rate limiting
- Production-ready error handling
- Complete documentation and examples