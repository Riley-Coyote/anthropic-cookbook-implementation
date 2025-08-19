#!/usr/bin/env python3
"""
Wikipedia Search Integration - Demo Script

This script demonstrates the comprehensive Wikipedia search functionality
with real-world usage examples.

Usage:
    python demo_wikipedia_search.py
"""

import asyncio
import sys
from datetime import datetime
from wikipedia_search import (
    WikipediaSearch, search_wikipedia, get_wikipedia_article, get_wikipedia_summary
)


async def demo_basic_search():
    """Demonstrate basic search functionality."""
    print("🔍 BASIC SEARCH DEMO")
    print("=" * 50)
    
    # Search for Python programming
    results = await search_wikipedia("Python programming language", limit=5)
    
    print(f"Found {len(results)} results for 'Python programming language':")
    for i, result in enumerate(results, 1):
        print(f"\n{i}. {result.title}")
        print(f"   Score: {result.score:.2f} | Type: {result.match_type}")
        print(f"   Snippet: {result.snippet[:100]}...")
        print(f"   URL: {result.url}")


async def demo_article_retrieval():
    """Demonstrate detailed article retrieval."""
    print("\n\n📖 ARTICLE RETRIEVAL DEMO")
    print("=" * 50)
    
    article = await get_wikipedia_article("Artificial intelligence")
    
    if article:
        print(f"Title: {article.title}")
        print(f"Page ID: {article.page_id}")
        print(f"Language: {article.language}")
        print(f"URL: {article.url}")
        print(f"\nSummary ({len(article.summary)} chars):")
        print(article.summary[:300] + "..." if len(article.summary) > 300 else article.summary)
        
        if article.sections:
            print(f"\nSections ({len(article.sections)}):")
            for section_name in list(article.sections.keys())[:5]:  # Show first 5 sections
                content_preview = article.sections[section_name][:100]
                print(f"  • {section_name}: {content_preview}...")
        
        if article.categories:
            print(f"\nCategories ({len(article.categories)}):")
            for category in article.categories[:8]:  # Show first 8 categories
                print(f"  • {category}")
        
        if article.links:
            print(f"\nLinked Articles ({len(article.links)} total):")
            for link in article.links[:10]:  # Show first 10 links
                print(f"  • {link}")


async def demo_advanced_features():
    """Demonstrate advanced features like caching, statistics, and related articles."""
    print("\n\n🚀 ADVANCED FEATURES DEMO")
    print("=" * 50)
    
    async with WikipediaSearch(language="en") as wiki:
        print("1. SEARCH STRATEGIES:")
        
        # Try different search strategies
        exact_results = await wiki.search("Machine learning", search_type="exact", limit=3)
        print(f"   Exact search: {len(exact_results)} results")
        
        fuzzy_results = await wiki.search("Masheen lerning", search_type="fuzzy", limit=3)
        print(f"   Fuzzy search (typos): {len(fuzzy_results)} results")
        
        fulltext_results = await wiki.search("neural networks deep learning", search_type="fulltext", limit=3)
        print(f"   Full-text search: {len(fulltext_results)} results")
        
        print("\n2. CACHING DEMONSTRATION:")
        
        # First search (should hit API)
        start_time = datetime.now()
        await wiki.search("Computer science", limit=5)
        first_duration = (datetime.now() - start_time).total_seconds()
        
        # Second search (should hit cache)
        start_time = datetime.now()
        await wiki.search("Computer science", limit=5)
        second_duration = (datetime.now() - start_time).total_seconds()
        
        print(f"   First search: {first_duration:.3f}s")
        print(f"   Second search (cached): {second_duration:.3f}s")
        print(f"   Speed improvement: {first_duration/second_duration:.1f}x faster")
        
        print("\n3. RELATED ARTICLES:")
        
        related = await wiki.get_related_articles("Artificial intelligence", limit=5)
        if related:
            print("   Related to 'Artificial intelligence':")
            for rel in related:
                print(f"   • {rel.title} (type: {rel.match_type})")
        
        print("\n4. STATISTICS:")
        
        stats = wiki.get_statistics()
        for key, value in stats.items():
            if key == "cache_hit_rate":
                print(f"   {key}: {value:.2%}")
            else:
                print(f"   {key}: {value}")


async def demo_multi_language():
    """Demonstrate multi-language support."""
    print("\n\n🌍 MULTI-LANGUAGE DEMO")
    print("=" * 50)
    
    languages = [
        ("en", "Artificial intelligence"),
        ("es", "Inteligencia artificial"),
        ("fr", "Intelligence artificielle"),
        ("de", "Künstliche Intelligenz")
    ]
    
    for lang_code, search_term in languages:
        try:
            async with WikipediaSearch(language=lang_code) as wiki:
                results = await wiki.search(search_term, limit=1)
                if results:
                    result = results[0]
                    print(f"{lang_code.upper()} ({search_term}):")
                    print(f"   Title: {result.title}")
                    print(f"   Snippet: {result.snippet[:100]}...")
                    print()
                else:
                    print(f"{lang_code.upper()}: No results found")
        except Exception as e:
            print(f"{lang_code.upper()}: Error - {e}")


async def demo_disambiguation():
    """Demonstrate disambiguation handling."""
    print("\n\n❓ DISAMBIGUATION DEMO")
    print("=" * 50)
    
    async with WikipediaSearch() as wiki:
        # Try a term that might be ambiguous
        article = await wiki.get_article("Python")
        
        if article and article.disambiguation:
            print("Found disambiguation page for 'Python'")
            options = await wiki.handle_disambiguation("Python")
            if options:
                print("Disambiguation options:")
                for option in options[:5]:  # Show first 5 options
                    print(f"  • {option.title}: {option.snippet[:80]}...")
        else:
            if article and article.redirect_target:
                print(f"'Python' redirects to: {article.redirect_target}")
            elif article:
                print(f"Found direct article: {article.title}")
            else:
                print("No article found for 'Python'")


async def demo_citations_and_revisions():
    """Demonstrate citation extraction and revision history."""
    print("\n\n📚 CITATIONS & REVISIONS DEMO")
    print("=" * 50)
    
    async with WikipediaSearch() as wiki:
        # Get citations
        citations = await wiki.extract_citations("Machine learning")
        if citations:
            print(f"Found {len(citations)} citations for 'Machine learning':")
            for i, citation in enumerate(citations[:3], 1):  # Show first 3
                citation_text = citation.get("text", citation.get("url", ""))
                print(f"  {i}. {citation_text[:100]}...")
                if citation.get("url"):
                    print(f"     URL: {citation['url']}")
        
        # Get revision history
        revisions = await wiki.get_article_revisions("Machine learning", limit=5)
        if revisions:
            print(f"\nLast {len(revisions)} revisions for 'Machine learning':")
            for revision in revisions:
                timestamp = revision['timestamp'].strftime("%Y-%m-%d %H:%M")
                print(f"  • {timestamp} by {revision['user']}: {revision['comment'][:50]}...")


async def demo_error_handling():
    """Demonstrate error handling and edge cases."""
    print("\n\n⚠️  ERROR HANDLING DEMO")
    print("=" * 50)
    
    async with WikipediaSearch() as wiki:
        # Test non-existent article
        print("1. Non-existent article:")
        article = await wiki.get_article("This Article Definitely Does Not Exist 12345")
        print(f"   Result: {article}")
        
        # Test empty search
        print("\n2. Empty search query:")
        results = await wiki.search("", limit=5)
        print(f"   Results: {len(results)}")
        
        # Test very long query
        print("\n3. Very long search query:")
        long_query = "artificial intelligence " * 50  # Very long
        results = await wiki.search(long_query[:500], limit=3)  # Truncate to reasonable length
        print(f"   Results: {len(results)}")
        
        # Test special characters
        print("\n4. Special characters in search:")
        results = await wiki.search("C++ programming", limit=3)
        print(f"   Results for 'C++': {len(results)}")


async def main():
    """Run all demonstration functions."""
    print("Wikipedia Search Integration - Comprehensive Demo")
    print("=" * 60)
    print("This demo showcases the full functionality of the Wikipedia Search system.")
    print("Note: Some features may be limited when using mock data or offline mode.")
    print()
    
    demos = [
        ("Basic Search", demo_basic_search),
        ("Article Retrieval", demo_article_retrieval),
        ("Advanced Features", demo_advanced_features),
        ("Multi-language Support", demo_multi_language),
        ("Disambiguation", demo_disambiguation),
        ("Citations & Revisions", demo_citations_and_revisions),
        ("Error Handling", demo_error_handling)
    ]
    
    for demo_name, demo_func in demos:
        try:
            print(f"\n{'='*20} {demo_name} {'='*20}")
            await demo_func()
        except Exception as e:
            print(f"Error in {demo_name}: {e}")
            continue
    
    print("\n" + "="*60)
    print("Demo completed! Check the output above for detailed results.")
    print("To run individual demos, call the specific demo functions.")


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        print("\nDemo interrupted by user.")
        sys.exit(0)
    except Exception as e:
        print(f"Demo failed: {e}")
        sys.exit(1)