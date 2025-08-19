#!/usr/bin/env python3
"""
Citation Management System - Usage Examples
==========================================

This script demonstrates practical usage scenarios for the citation management system.
Run this script to see real-world examples of how to use the system.
"""

import sys
import os
from pathlib import Path

# Add current directory to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from citation_management import (
    CitationManager, Citation, Author, CitationFormat, SourceType
)


def example_1_basic_citation_management():
    """Example 1: Basic citation creation and management"""
    print("EXAMPLE 1: Basic Citation Management")
    print("=" * 50)
    
    # Initialize citation manager
    cm = CitationManager("example_citations.db")
    
    # Create a journal article citation
    article = Citation(
        title="Artificial Intelligence in Academic Research: A Comprehensive Survey",
        authors=[
            Author(first_name="Sarah", last_name="Chen", orcid="0000-0000-0000-0001"),
            Author(first_name="Michael", last_name="Rodriguez"),
            Author(first_name="Elena", last_name="Petrov")
        ],
        year=2023,
        source_type=SourceType.JOURNAL_ARTICLE,
        journal="Nature Machine Intelligence",
        volume="5",
        issue="4",
        pages="234-251",
        doi="10.1038/s42256-023-00647-x",
        abstract="This comprehensive survey examines the current state and future directions of AI in academic research.",
        keywords=["artificial intelligence", "machine learning", "academic research", "survey"],
        tags=["AI", "research", "survey", "2023"]
    )
    
    # Add to database
    success = cm.add_citation(article)
    print(f"Added journal article: {'✓' if success else '✗'}")
    
    # Create a book citation
    book = Citation(
        title="The Future of Scientific Publishing",
        authors=[Author(first_name="Robert", last_name="Johnson", suffix="Jr.")],
        year=2022,
        source_type=SourceType.BOOK,
        publisher="MIT Press",
        location="Cambridge, MA",
        isbn="978-0262047326",
        abstract="An exploration of how digital transformation is reshaping academic publishing.",
        keywords=["publishing", "digital transformation", "academia"],
        tags=["publishing", "book", "academia"]
    )
    
    success = cm.add_citation(book)
    print(f"Added book citation: {'✓' if success else '✗'}")
    
    # Search citations
    results = cm.search_citations("artificial intelligence")
    print(f"Search for 'artificial intelligence': {len(results)} results")
    
    # Generate APA bibliography
    citation_ids = [article.id, book.id]
    bibliography = cm.generate_bibliography(citation_ids, CitationFormat.APA)
    print(f"\nAPA Bibliography:")
    print(bibliography)
    
    return cm, [article, book]


def example_2_advanced_search_and_filtering():
    """Example 2: Advanced search and filtering"""
    print("\n\nEXAMPLE 2: Advanced Search and Filtering")
    print("=" * 50)
    
    cm = CitationManager("example_citations.db")
    
    # Add more diverse citations for testing
    citations = [
        Citation(
            title="Deep Learning for Natural Language Processing",
            authors=[Author(first_name="Lisa", last_name="Wang")],
            year=2023,
            source_type=SourceType.CONFERENCE_PAPER,
            journal="Proceedings of NeurIPS 2023",
            pages="1234-1245",
            keywords=["deep learning", "NLP", "neural networks"],
            tags=["AI", "conference", "2023"]
        ),
        Citation(
            title="Quantum Computing: Theory and Applications",
            authors=[
                Author(first_name="David", last_name="Kim"),
                Author(first_name="Anna", last_name="Schmidt")
            ],
            year=2022,
            source_type=SourceType.BOOK,
            publisher="Academic Press",
            keywords=["quantum computing", "quantum algorithms", "physics"],
            tags=["quantum", "book", "physics"]
        ),
        Citation(
            title="Climate Change and Machine Learning",
            authors=[Author(first_name="Maria", last_name="Garcia")],
            year=2021,
            source_type=SourceType.JOURNAL_ARTICLE,
            journal="Environmental Science & Technology",
            volume="55",
            issue="12",
            keywords=["climate change", "machine learning", "environment"],
            tags=["climate", "ML", "environment"]
        )
    ]
    
    for citation in citations:
        cm.add_citation(citation)
    
    print("Added diverse citations for testing")
    
    # Various search examples
    print("\nSearch Examples:")
    
    # Search by keyword
    results = cm.search_citations("machine learning")
    print(f"1. Keyword 'machine learning': {len(results)} results")
    
    # Search by author
    results = cm.search_citations(author="Wang")
    print(f"2. Author 'Wang': {len(results)} results")
    
    # Search by year range
    results = cm.search_citations(year_range=(2022, 2023))
    print(f"3. Year range 2022-2023: {len(results)} results")
    
    # Search by source type
    results = cm.search_citations(source_type=SourceType.BOOK.value)
    print(f"4. Source type 'book': {len(results)} results")
    
    # Search by journal
    results = cm.search_citations(journal="Environmental")
    print(f"5. Journal containing 'Environmental': {len(results)} results")
    
    # Search by tag
    results = cm.search_citations(tag="AI")
    print(f"6. Tag 'AI': {len(results)} results")
    
    # Complex search
    results = cm.search_citations("learning", year=2023)
    print(f"7. 'learning' AND year=2023: {len(results)} results")
    
    return cm


def example_3_bibliography_generation():
    """Example 3: Bibliography generation in different formats"""
    print("\n\nEXAMPLE 3: Bibliography Generation")
    print("=" * 50)
    
    cm = CitationManager("example_citations.db")
    
    # Get all citations
    all_citations = cm.search_citations()
    citation_ids = [c.id for c in all_citations[:3]]  # Use first 3 citations
    
    if not citation_ids:
        print("No citations found in database")
        return
    
    formats = [
        (CitationFormat.APA, "American Psychological Association"),
        (CitationFormat.MLA, "Modern Language Association"),
        (CitationFormat.IEEE, "Institute of Electrical and Electronics Engineers"),
        (CitationFormat.CHICAGO, "Chicago Manual of Style")
    ]
    
    for format_style, format_name in formats:
        print(f"\n{format_name} ({format_style.value.upper()}):")
        print("-" * 40)
        bibliography = cm.generate_bibliography(citation_ids, format_style)
        # Truncate for display
        lines = bibliography.split('\n')
        for line in lines[:3]:  # Show first 3 entries
            if line.strip():
                print(line[:100] + "..." if len(line) > 100 else line)
        if len(lines) > 3:
            print("...")


def example_4_export_and_import():
    """Example 4: Export and import functionality"""
    print("\n\nEXAMPLE 4: Export and Import")
    print("=" * 50)
    
    cm = CitationManager("example_citations.db")
    
    # Get some citations for export
    citations = cm.search_citations()[:2]  # Get first 2 citations
    citation_ids = [c.id for c in citations]
    
    if not citation_ids:
        print("No citations available for export")
        return
    
    # Export examples
    formats = ["bibtex", "ris", "json"]
    
    for format_type in formats:
        try:
            exported = cm.export_citations(citation_ids, format_type)
            print(f"\n{format_type.upper()} Export (first 300 chars):")
            print("-" * 30)
            print(exported[:300] + "..." if len(exported) > 300 else exported)
            
            # Save to file
            filename = f"export_example.{format_type}"
            with open(filename, 'w', encoding='utf-8') as f:
                f.write(exported)
            print(f"Saved to {filename}")
            
        except Exception as e:
            print(f"Error exporting {format_type}: {e}")
    
    # Import example (using the JSON we just exported)
    try:
        with open("export_example.json", 'r', encoding='utf-8') as f:
            json_content = f.read()
        
        # Create new database for import test
        cm_import = CitationManager("import_test.db")
        imported_count = cm_import.import_citations(json_content, "json")
        print(f"\nImport test: Successfully imported {imported_count} citations")
        
    except Exception as e:
        print(f"Import test error: {e}")


def example_5_citation_validation():
    """Example 5: Citation validation and quality checking"""
    print("\n\nEXAMPLE 5: Citation Validation")
    print("=" * 50)
    
    cm = CitationManager("example_citations.db")
    
    # Test citations with different quality levels
    test_citations = [
        Citation(
            title="High Quality Citation with Complete Metadata",
            authors=[Author(first_name="Perfect", last_name="Author")],
            year=2023,
            source_type=SourceType.JOURNAL_ARTICLE,
            journal="High Impact Journal",
            volume="10",
            issue="5",
            pages="100-120",
            doi="10.1000/perfect-citation",
            abstract="This is a complete citation with all metadata fields properly filled."
        ),
        Citation(
            title="Minimal Citation",
            authors=[Author(first_name="Basic", last_name="Author")],
            year=2023
        ),
        Citation(
            title="Problematic Citation",
            year=2050,  # Future year
            doi="invalid-doi",
            url="not-a-real-url"
        )
    ]
    
    print("Validation Results:")
    print("-" * 30)
    
    for i, citation in enumerate(test_citations, 1):
        validation = cm.validate_citation(citation)
        
        print(f"\nCitation {i}: {citation.title}")
        print(f"  Valid: {'✓' if validation['valid'] else '✗'}")
        print(f"  Completeness: {validation['completeness_score']:.2f}")
        
        if validation['issues']:
            print(f"  Issues: {', '.join(validation['issues'])}")
        
        if validation['warnings']:
            print(f"  Warnings: {', '.join(validation['warnings'])}")


def example_6_database_statistics():
    """Example 6: Database statistics and analytics"""
    print("\n\nEXAMPLE 6: Database Statistics")
    print("=" * 50)
    
    cm = CitationManager("example_citations.db")
    
    stats = cm.get_statistics()
    
    print("Database Overview:")
    print(f"  Total citations: {stats['total_citations']}")
    print(f"  Database size: {stats['database_size']} bytes")
    
    if stats['by_type']:
        print("\nCitations by type:")
        for source_type, count in stats['by_type'].items():
            print(f"  {source_type}: {count}")
    
    if stats['by_year']:
        print("\nCitations by year:")
        for year, count in sorted(stats['by_year'].items()):
            print(f"  {year}: {count}")
    
    if stats['top_authors']:
        print("\nTop authors:")
        for author, count in list(stats['top_authors'].items())[:5]:
            print(f"  {author}: {count} citations")
    
    if stats['top_journals']:
        print("\nTop journals:")
        for journal, count in list(stats['top_journals'].items())[:5]:
            print(f"  {journal}: {count} citations")


def cleanup_example_files():
    """Clean up example database and export files"""
    files_to_remove = [
        "example_citations.db",
        "import_test.db",
        "export_example.bibtex",
        "export_example.ris",
        "export_example.json"
    ]
    
    removed_count = 0
    for filename in files_to_remove:
        if os.path.exists(filename):
            os.remove(filename)
            removed_count += 1
    
    print(f"\nCleanup: Removed {removed_count} example files")


def main():
    """Run all examples"""
    print("CITATION MANAGEMENT SYSTEM - USAGE EXAMPLES")
    print("=" * 60)
    print("This script demonstrates practical usage scenarios.")
    print()
    
    try:
        # Run examples
        cm, initial_citations = example_1_basic_citation_management()
        example_2_advanced_search_and_filtering()
        example_3_bibliography_generation()
        example_4_export_and_import()
        example_5_citation_validation()
        example_6_database_statistics()
        
        print("\n" + "=" * 60)
        print("ALL EXAMPLES COMPLETED SUCCESSFULLY!")
        print("=" * 60)
        
        # Ask if user wants to keep or clean up files
        response = input("\nRemove example files? (y/n): ").lower().strip()
        if response in ['y', 'yes']:
            cleanup_example_files()
        else:
            print("Example files retained for your inspection.")
            print("Database: example_citations.db")
            print("Exports: export_example.bibtex, export_example.ris, export_example.json")
        
    except Exception as e:
        print(f"\nError running examples: {e}")
        return False
    
    return True


if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)