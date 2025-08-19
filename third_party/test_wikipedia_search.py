"""
Comprehensive test suite for Wikipedia Search Integration

This test file provides thorough coverage of all WikipediaSearch functionality
including search strategies, content extraction, caching, rate limiting,
and error handling scenarios.

Run with: python -m pytest test_wikipedia_search.py -v
"""

import asyncio
import pytest
import time
from datetime import datetime, timedelta
from unittest.mock import Mock, patch, AsyncMock

# Import the classes to test
from wikipedia_search import (
    WikipediaSearch, WikipediaArticle, SearchResult, CacheEntry, 
    RateLimiter, MockWikipediaAPI, search_wikipedia, 
    get_wikipedia_article, get_wikipedia_summary
)


class TestDataStructures:
    """Test data structures and models."""
    
    def test_wikipedia_article_creation(self):
        """Test WikipediaArticle creation and post-initialization."""
        article = WikipediaArticle(
            title="Test Article",
            page_id=12345,
            url="https://en.wikipedia.org/wiki/Test_Article",
            content="This is a test article.\n\nSecond paragraph here."
        )
        
        assert article.title == "Test Article"
        assert article.page_id == 12345
        assert article.summary == "This is a test article."  # Auto-extracted
        assert article.language == "en"  # default
        assert not article.disambiguation
        assert article.redirect_target is None
    
    def test_search_result_creation(self):
        """Test SearchResult creation with defaults."""
        result = SearchResult(
            title="Python",
            page_id=23862,
            snippet="Python is a programming language",
            url="https://en.wikipedia.org/wiki/Python"
        )
        
        assert result.title == "Python"
        assert result.score == 0.0  # default
        assert result.match_type == "general"  # default
        assert result.language == "en"  # default
    
    def test_cache_entry_expiration(self):
        """Test cache entry expiration logic."""
        # Create entry that should be expired
        old_entry = CacheEntry(
            data="test",
            timestamp=datetime.now() - timedelta(seconds=3700),  # 1 hour + 100 seconds
            ttl_seconds=3600  # 1 hour
        )
        assert old_entry.is_expired
        
        # Create entry that should not be expired
        fresh_entry = CacheEntry(
            data="test",
            timestamp=datetime.now(),
            ttl_seconds=3600
        )
        assert not fresh_entry.is_expired


class TestRateLimiter:
    """Test rate limiting functionality."""
    
    @pytest.mark.asyncio
    async def test_rate_limiter_allows_requests_under_limit(self):
        """Test that rate limiter allows requests under the limit."""
        limiter = RateLimiter(max_requests=5, time_window=10)
        
        # Should allow 5 requests quickly
        start_time = time.time()
        for _ in range(5):
            await limiter.acquire()
        end_time = time.time()
        
        # Should complete quickly (no waiting)
        assert end_time - start_time < 1.0
    
    @pytest.mark.asyncio
    async def test_rate_limiter_blocks_excess_requests(self):
        """Test that rate limiter blocks requests over the limit."""
        limiter = RateLimiter(max_requests=2, time_window=5)
        
        # Make 2 requests (should be fast)
        for _ in range(2):
            await limiter.acquire()
        
        # Third request should be delayed
        start_time = time.time()
        await limiter.acquire()
        end_time = time.time()
        
        # Should have been delayed (but not the full window due to processing time)
        assert end_time - start_time > 3.0


class TestMockWikipediaAPI:
    """Test mock Wikipedia API for testing."""
    
    @pytest.mark.asyncio
    async def test_mock_search(self):
        """Test mock search functionality."""
        mock_api = MockWikipediaAPI()
        
        results = await mock_api.search("python", limit=5)
        assert len(results) > 0
        assert any("Python" in r["title"] for r in results)
    
    @pytest.mark.asyncio
    async def test_mock_get_page(self):
        """Test mock page retrieval."""
        mock_api = MockWikipediaAPI()
        
        page = await mock_api.get_page("Python (programming language)")
        assert page is not None
        assert page["title"] == "Python (programming language)"
        assert "programming language" in page["content"]
        
        # Test non-existent page
        non_existent = await mock_api.get_page("Non Existent Page")
        assert non_existent is None


class TestWikipediaSearch:
    """Test main WikipediaSearch functionality."""
    
    @pytest.fixture
    def mock_search(self):
        """Create a WikipediaSearch instance with mock API."""
        return WikipediaSearch(use_mock=True)
    
    @pytest.mark.asyncio
    async def test_context_manager(self, mock_search):
        """Test that WikipediaSearch works as async context manager."""
        async with mock_search as wiki:
            assert wiki.session is not None
            # Session should be created
        # Session should be closed after exiting context
    
    @pytest.mark.asyncio
    async def test_cache_functionality(self, mock_search):
        """Test caching mechanism."""
        async with mock_search as wiki:
            # First search should cache result
            results1 = await wiki.search("python", limit=5)
            cache_hits_before = wiki.stats["cache_hits"]
            
            # Second identical search should hit cache
            results2 = await wiki.search("python", limit=5)
            cache_hits_after = wiki.stats["cache_hits"]
            
            assert results1 == results2
            assert cache_hits_after > cache_hits_before
    
    @pytest.mark.asyncio
    async def test_search_basic(self, mock_search):
        """Test basic search functionality."""
        async with mock_search as wiki:
            results = await wiki.search("python", limit=5)
            
            assert isinstance(results, list)
            assert len(results) > 0
            assert all(isinstance(r, SearchResult) for r in results)
            assert any("Python" in r.title for r in results)
    
    @pytest.mark.asyncio
    async def test_search_strategies(self, mock_search):
        """Test different search strategies."""
        async with mock_search as wiki:
            # Test different search types
            exact_results = await wiki.search("python", search_type="exact")
            fuzzy_results = await wiki.search("python", search_type="fuzzy")
            fulltext_results = await wiki.search("python", search_type="fulltext")
            
            # All should return results (in mock)
            assert len(exact_results) > 0
            assert len(fuzzy_results) > 0
            assert len(fulltext_results) > 0
    
    @pytest.mark.asyncio
    async def test_get_article_basic(self, mock_search):
        """Test basic article retrieval."""
        async with mock_search as wiki:
            article = await wiki.get_article("Python (programming language)")
            
            assert isinstance(article, WikipediaArticle)
            assert article.title == "Python (programming language)"
            assert article.page_id > 0
            assert len(article.content) > 0
            assert len(article.summary) > 0
            assert article.language == "en"
    
    @pytest.mark.asyncio
    async def test_get_article_with_sections(self, mock_search):
        """Test article retrieval with sections."""
        async with mock_search as wiki:
            article = await wiki.get_article("Python (programming language)", include_sections=True)
            
            assert isinstance(article.sections, dict)
            assert len(article.sections) > 0
    
    @pytest.mark.asyncio
    async def test_get_article_nonexistent(self, mock_search):
        """Test handling of non-existent articles."""
        async with mock_search as wiki:
            article = await wiki.get_article("This Article Does Not Exist 12345")
            assert article is None
    
    @pytest.mark.asyncio
    async def test_get_related_articles(self, mock_search):
        """Test related articles functionality."""
        async with mock_search as wiki:
            related = await wiki.get_related_articles("Python (programming language)", limit=5)
            
            assert isinstance(related, list)
            # May be empty in mock, but should not error
            assert all(isinstance(r, SearchResult) for r in related)
    
    @pytest.mark.asyncio
    async def test_handle_disambiguation(self, mock_search):
        """Test disambiguation handling."""
        async with mock_search as wiki:
            # Test with mock disambiguation (won't exist in simple mock, but shouldn't error)
            options = await wiki.handle_disambiguation("Python")
            assert isinstance(options, list)
    
    @pytest.mark.asyncio
    async def test_statistics_tracking(self, mock_search):
        """Test statistics tracking."""
        async with mock_search as wiki:
            initial_stats = wiki.get_statistics()
            
            # Make some requests
            await wiki.search("python")
            await wiki.search("python")  # Should hit cache
            
            final_stats = wiki.get_statistics()
            
            # Verify stats are being tracked
            assert final_stats["cache_hits"] >= initial_stats["cache_hits"]
            assert final_stats["requests_made"] >= initial_stats["requests_made"]
            assert "cache_hit_rate" in final_stats
    
    @pytest.mark.asyncio
    async def test_cache_management(self, mock_search):
        """Test cache management functions."""
        async with mock_search as wiki:
            # Add some cached data
            await wiki.search("python")
            
            initial_cache_size = len(wiki.cache)
            assert initial_cache_size > 0
            
            # Clear cache
            wiki.clear_cache()
            assert len(wiki.cache) == 0
    
    @pytest.mark.asyncio
    async def test_expired_cache_cleanup(self, mock_search):
        """Test cleanup of expired cache entries."""
        async with mock_search as wiki:
            # Manually add expired entry
            expired_key = "test_expired"
            wiki.cache[expired_key] = CacheEntry(
                data="test",
                timestamp=datetime.now() - timedelta(seconds=7200),  # 2 hours ago
                ttl_seconds=3600  # 1 hour TTL
            )
            
            # Add fresh entry
            fresh_key = "test_fresh"
            wiki.cache[fresh_key] = CacheEntry(
                data="test",
                timestamp=datetime.now(),
                ttl_seconds=3600
            )
            
            assert len(wiki.cache) >= 2
            
            # Cleanup expired entries
            removed_count = wiki.cleanup_expired_cache()
            
            assert removed_count >= 1
            assert fresh_key in wiki.cache
            assert expired_key not in wiki.cache
    
    def test_cache_key_generation(self, mock_search):
        """Test cache key generation."""
        # Test that same parameters generate same key
        key1 = mock_search._get_cache_key("search", query="python", limit=5)
        key2 = mock_search._get_cache_key("search", query="python", limit=5)
        assert key1 == key2
        
        # Test that different parameters generate different keys
        key3 = mock_search._get_cache_key("search", query="java", limit=5)
        assert key1 != key3
    
    @pytest.mark.asyncio
    async def test_language_support(self):
        """Test multi-language support."""
        # Test different language initialization
        es_search = WikipediaSearch(language="es", use_mock=True)
        fr_search = WikipediaSearch(language="fr", use_mock=True)
        
        assert es_search.language == "es"
        assert es_search.base_url == "https://es.wikipedia.org"
        
        assert fr_search.language == "fr"
        assert fr_search.base_url == "https://fr.wikipedia.org"
    
    @pytest.mark.asyncio
    async def test_search_in_different_language(self, mock_search):
        """Test searching in different languages."""
        async with mock_search as wiki:
            # This will create a temporary search instance
            results = await wiki.search_in_language("python", "es", limit=5)
            assert isinstance(results, list)


class TestConvenienceFunctions:
    """Test convenience functions."""
    
    @pytest.mark.asyncio
    async def test_search_wikipedia_function(self):
        """Test search_wikipedia convenience function."""
        with patch('wikipedia_search.WikipediaSearch') as MockSearch:
            mock_instance = AsyncMock()
            mock_instance.search.return_value = [
                SearchResult("Test", 1, "snippet", "url")
            ]
            MockSearch.return_value.__aenter__.return_value = mock_instance
            
            results = await search_wikipedia("test query")
            assert len(results) == 1
            mock_instance.search.assert_called_once_with("test query", 10, "auto")
    
    @pytest.mark.asyncio
    async def test_get_wikipedia_article_function(self):
        """Test get_wikipedia_article convenience function."""
        with patch('wikipedia_search.WikipediaSearch') as MockSearch:
            mock_instance = AsyncMock()
            mock_article = WikipediaArticle("Test", 1, "url", "content", "summary")
            mock_instance.get_article.return_value = mock_article
            MockSearch.return_value.__aenter__.return_value = mock_instance
            
            article = await get_wikipedia_article("test title")
            assert article.title == "Test"
            mock_instance.get_article.assert_called_once_with("test title", True)
    
    @pytest.mark.asyncio
    async def test_get_wikipedia_summary_function(self):
        """Test get_wikipedia_summary convenience function."""
        with patch('wikipedia_search.get_wikipedia_article') as mock_get_article:
            mock_article = WikipediaArticle("Test", 1, "url", "content", "test summary")
            mock_get_article.return_value = mock_article
            
            summary = await get_wikipedia_summary("test title")
            assert summary == "test summary"
            
            # Test with None article
            mock_get_article.return_value = None
            summary = await get_wikipedia_summary("nonexistent")
            assert summary is None


class TestErrorHandling:
    """Test error handling scenarios."""
    
    @pytest.mark.asyncio
    async def test_network_error_handling(self):
        """Test handling of network errors."""
        search = WikipediaSearch(use_mock=False)  # Real API (will likely fail in test)
        
        async with search:
            # Mock a network error
            with patch.object(search, '_make_request', side_effect=Exception("Network error")):
                results = await search.search("test")
                # Should handle error gracefully
                assert isinstance(results, list)
                assert len(results) == 0
    
    @pytest.mark.asyncio
    async def test_malformed_response_handling(self, mock_search):
        """Test handling of malformed API responses."""
        async with mock_search as wiki:
            # Mock malformed response
            with patch.object(wiki, '_make_request', return_value={"invalid": "response"}):
                results = await wiki.search("test")
                # Should handle gracefully
                assert isinstance(results, list)
    
    def test_context_manager_error_handling(self):
        """Test context manager without proper usage."""
        search = WikipediaSearch(use_mock=True)
        
        # Should raise error when trying to use without context manager
        with pytest.raises(RuntimeError):
            asyncio.run(search._make_request("http://example.com"))


class TestPerformanceAndEdgeCases:
    """Test performance aspects and edge cases."""
    
    @pytest.mark.asyncio
    async def test_empty_search_query(self, mock_search):
        """Test handling of empty search queries."""
        async with mock_search as wiki:
            results = await wiki.search("", limit=5)
            # Should handle gracefully
            assert isinstance(results, list)
    
    @pytest.mark.asyncio
    async def test_very_long_search_query(self, mock_search):
        """Test handling of very long search queries."""
        async with mock_search as wiki:
            long_query = "a" * 1000  # Very long query
            results = await wiki.search(long_query, limit=5)
            # Should handle gracefully
            assert isinstance(results, list)
    
    @pytest.mark.asyncio
    async def test_zero_limit_search(self, mock_search):
        """Test search with zero limit."""
        async with mock_search as wiki:
            results = await wiki.search("python", limit=0)
            assert len(results) == 0
    
    @pytest.mark.asyncio
    async def test_negative_limit_search(self, mock_search):
        """Test search with negative limit."""
        async with mock_search as wiki:
            results = await wiki.search("python", limit=-1)
            # Should handle gracefully (likely return empty or default)
            assert isinstance(results, list)
    
    @pytest.mark.asyncio
    async def test_unicode_search_query(self, mock_search):
        """Test handling of unicode characters in search."""
        async with mock_search as wiki:
            unicode_query = "πυθών"  # Python in Greek
            results = await wiki.search(unicode_query, limit=5)
            # Should handle gracefully
            assert isinstance(results, list)
    
    @pytest.mark.asyncio
    async def test_special_characters_in_title(self, mock_search):
        """Test handling of special characters in article titles."""
        async with mock_search as wiki:
            special_title = "Test/Article With: Special?Characters"
            article = await wiki.get_article(special_title)
            # Should handle gracefully (likely return None for non-existent)
            assert article is None or isinstance(article, WikipediaArticle)


class TestIntegrationScenarios:
    """Test integration scenarios that combine multiple features."""
    
    @pytest.mark.asyncio
    async def test_search_and_get_article_workflow(self, mock_search):
        """Test complete workflow: search -> get article -> get related."""
        async with mock_search as wiki:
            # Search for articles
            search_results = await wiki.search("python", limit=3)
            assert len(search_results) > 0
            
            # Get full article for first result
            first_result = search_results[0]
            article = await wiki.get_article(first_result.title)
            assert isinstance(article, WikipediaArticle)
            assert article.title == first_result.title
            
            # Get related articles
            related = await wiki.get_related_articles(article.title, limit=3)
            assert isinstance(related, list)
    
    @pytest.mark.asyncio
    async def test_caching_across_multiple_operations(self, mock_search):
        """Test that caching works across different types of operations."""
        async with mock_search as wiki:
            initial_cache_size = len(wiki.cache)
            
            # Multiple operations that should populate cache
            await wiki.search("python")
            await wiki.get_article("Python (programming language)")
            await wiki.get_related_articles("Python (programming language)")
            
            final_cache_size = len(wiki.cache)
            assert final_cache_size > initial_cache_size
            
            # Repeat operations should hit cache
            initial_hits = wiki.stats["cache_hits"]
            await wiki.search("python")
            await wiki.get_article("Python (programming language)")
            final_hits = wiki.stats["cache_hits"]
            
            assert final_hits > initial_hits


# Pytest configuration and fixtures
@pytest.fixture(scope="session")
def event_loop():
    """Create an instance of the default event loop for the test session."""
    loop = asyncio.get_event_loop_policy().new_event_loop()
    yield loop
    loop.close()


if __name__ == "__main__":
    # Run tests directly
    pytest.main([__file__, "-v", "--tb=short"])