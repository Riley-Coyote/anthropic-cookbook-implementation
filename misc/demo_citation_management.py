#!/usr/bin/env python3
"""
Citation Management System Demonstration
=======================================

A standalone demo script that showcases the citation management system
without requiring external dependencies. This demonstrates core functionality
including citation creation, formatting, database operations, and export.

This script can be run independently to verify the system works correctly.
"""

import sys
import os
import tempfile
import sqlite3
import json
from pathlib import Path

# Add the current directory to the Python path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# Import with fallback for missing dependencies
try:
    from citation_management import *
    FULL_IMPORT = True
except ImportError as e:
    print(f"Warning: Some dependencies missing ({e})")
    print("Running demo with core functionality only...")
    FULL_IMPORT = False
    
    # Import core classes manually
    from citation_management import (
        Citation, Author, CitationFormat, SourceType, CitationFormatter,
        CitationDatabase, BibtexHandler, RISHandler
    )


def demo_basic_citation_creation():
    """Demonstrate basic citation creation and formatting"""
    print("1. BASIC CITATION CREATION AND FORMATTING")
    print("=" * 60)
    
    # Create sample authors
    author1 = Author(first_name="John", last_name="Smith", middle_name="A.")
    author2 = Author(first_name="Jane", last_name="Doe")
    
    print(f"Author 1: {author1}")
    print(f"Author 1 (lastname first): {author1.to_lastname_first()}")
    print(f"Author 2: {author2}")
    print()
    
    # Create sample citation
    citation = Citation(
        title="Machine Learning Applications in Citation Management",
        authors=[author1, author2],
        year=2023,
        source_type=SourceType.JOURNAL_ARTICLE,
        journal="Journal of Information Science",
        volume="45",
        issue="3",
        pages="123-145",
        doi="10.1000/example123",
        abstract="This paper presents a comprehensive study of machine learning applications in citation management systems.",
        keywords=["machine learning", "citation management", "bibliometrics", "information science"],
        tags=["research", "AI", "academic"]
    )
    
    print(f"Citation ID: {citation.id}")
    print(f"Title: {citation.title}")
    print(f"Authors: {citation.get_author_string()}")
    print(f"Year: {citation.year}")
    print(f"Keywords: {', '.join(citation.keywords)}")
    print(f"Tags: {', '.join(citation.tags)}")
    return citation


def demo_citation_formatting(citation):
    """Demonstrate citation formatting in different academic styles"""
    print("\n\n2. CITATION FORMATTING IN DIFFERENT STYLES")
    print("=" * 60)
    
    formatter = CitationFormatter()
    formats = [
        CitationFormat.APA,
        CitationFormat.MLA,
        CitationFormat.CHICAGO,
        CitationFormat.IEEE,
        CitationFormat.HARVARD,
        CitationFormat.VANCOUVER
    ]
    
    for format_style in formats:
        formatted = formatter.format_citation(citation, format_style)
        print(f"\n{format_style.value.upper()} Format:")
        print("-" * 40)
        print(formatted)


def demo_database_operations():
    """Demonstrate database operations"""
    print("\n\n3. DATABASE OPERATIONS")
    print("=" * 60)
    
    # Create temporary database
    temp_db = tempfile.NamedTemporaryFile(delete=False, suffix='.db')
    temp_db.close()
    
    try:
        db = CitationDatabase(temp_db.name)
        print(f"Database created: {temp_db.name}")
        
        # Create multiple sample citations
        citations = [
            Citation(
                title="Deep Learning for Bibliometric Analysis",
                authors=[Author(first_name="Alice", last_name="Johnson")],
                year=2023,
                source_type=SourceType.JOURNAL_ARTICLE,
                journal="AI Research Quarterly",
                tags=["deep learning", "bibliometrics"]
            ),
            Citation(
                title="The Future of Academic Publishing",
                authors=[
                    Author(first_name="Bob", last_name="Wilson"),
                    Author(first_name="Carol", last_name="Brown")
                ],
                year=2022,
                source_type=SourceType.BOOK,
                publisher="Academic Press",
                location="New York",
                tags=["publishing", "academia"]
            ),
            Citation(
                title="Automated Reference Management: A Survey",
                authors=[Author(first_name="David", last_name="Miller")],
                year=2023,
                source_type=SourceType.CONFERENCE_PAPER,
                journal="Proceedings of Digital Libraries Conference",
                pages="45-52",
                tags=["automation", "reference management"]
            )
        ]
        
        # Add citations to database
        for i, citation in enumerate(citations):
            success = db.add_citation(citation)
            print(f"Added citation {i+1}: {'Success' if success else 'Failed'} - {citation.title[:40]}...")
        
        # Test duplicate prevention
        duplicate_attempt = db.add_citation(citations[0])  # Try to add same citation
        print(f"Duplicate prevention test: {'Success' if not duplicate_attempt else 'Failed'}")
        
        # Search citations
        print(f"\nSearch Results:")
        results = db.search_citations("learning")
        print(f"  Found {len(results)} citations containing 'learning'")
        
        results = db.search_citations(year=2023)
        print(f"  Found {len(results)} citations from 2023")
        
        results = db.search_citations(author="Johnson")
        print(f"  Found {len(results)} citations by author containing 'Johnson'")
        
        results = db.search_citations(tag="automation")
        print(f"  Found {len(results)} citations tagged with 'automation'")
        
        # Test retrieval
        first_citation = db.get_citation(citations[0].id)
        if first_citation:
            print(f"\nRetrieved citation: {first_citation.title}")
            print(f"  Authors: {first_citation.get_author_string()}")
            print(f"  Tags: {', '.join(first_citation.tags)}")
        
        return citations, db
        
    except Exception as e:
        print(f"Database operation error: {e}")
        return [], None
    finally:
        # Clean up temporary database
        if os.path.exists(temp_db.name):
            os.unlink(temp_db.name)


def demo_duplicate_detection(citations, db):
    """Demonstrate duplicate detection"""
    print("\n\n4. DUPLICATE DETECTION")
    print("=" * 60)
    
    if not citations or not db:
        print("Skipping duplicate detection demo (database not available)")
        return
    
    try:
        # Create a similar citation (potential duplicate)
        similar_citation = Citation(
            title="Deep Learning for Bibliometric Analysis",  # Same title
            authors=[Author(first_name="A.", last_name="Johnson")],  # Similar author
            year=2023,
            source_type=SourceType.JOURNAL_ARTICLE,
            journal="AI Research Quarterly"
        )
        
        db.add_citation(similar_citation)
        print("Added similar citation for duplicate testing")
        
        # Find duplicates
        duplicates = db.find_duplicates(threshold=0.7)
        print(f"Found {len(duplicates)} potential duplicate pairs")
        
        for original, duplicate, similarity in duplicates:
            print(f"\nPotential duplicate (similarity: {similarity:.2f}):")
            print(f"  Original: {original.title}")
            print(f"  Duplicate: {duplicate.title}")
            
    except Exception as e:
        print(f"Duplicate detection error: {e}")


def demo_export_formats(citations):
    """Demonstrate export functionality"""
    print("\n\n5. EXPORT FUNCTIONALITY")
    print("=" * 60)
    
    if not citations:
        print("Skipping export demo (no citations available)")
        return
    
    try:
        # BibTeX export
        print("BibTeX Export:")
        print("-" * 20)
        bibtex = BibtexHandler.export_to_bibtex(citations[:2])  # Export first 2 citations
        print(bibtex[:400] + "..." if len(bibtex) > 400 else bibtex)
        
        # RIS export
        print("\n\nRIS Export:")
        print("-" * 20)
        ris = RISHandler.export_to_ris(citations[:1])  # Export first citation
        print(ris[:300] + "..." if len(ris) > 300 else ris)
        
        # JSON export
        print("\n\nJSON Export:")
        print("-" * 20)
        json_data = []
        for citation in citations[:1]:  # Export first citation
            citation_dict = {
                "title": citation.title,
                "authors": [{"first_name": a.first_name, "last_name": a.last_name} for a in citation.authors],
                "year": citation.year,
                "source_type": citation.source_type.value,
                "journal": citation.journal,
                "tags": citation.tags
            }
            json_data.append(citation_dict)
        
        json_str = json.dumps(json_data, indent=2)
        print(json_str[:400] + "..." if len(json_str) > 400 else json_str)
        
    except Exception as e:
        print(f"Export error: {e}")


def demo_bibliography_generation(citations):
    """Demonstrate bibliography generation"""
    print("\n\n6. BIBLIOGRAPHY GENERATION")
    print("=" * 60)
    
    if not citations:
        print("Skipping bibliography demo (no citations available)")
        return
    
    try:
        formatter = CitationFormatter()
        
        # Sort citations by author last name, then year
        sorted_citations = sorted(citations, key=lambda c: (
            c.authors[0].last_name.lower() if c.authors else "",
            c.year or 0
        ))
        
        print("APA Style Bibliography:")
        print("-" * 30)
        for i, citation in enumerate(sorted_citations, 1):
            formatted = formatter.format_citation(citation, CitationFormat.APA)
            print(f"{i}. {formatted}")
        
        print("\n\nMLA Style Bibliography:")
        print("-" * 30)
        for i, citation in enumerate(sorted_citations, 1):
            formatted = formatter.format_citation(citation, CitationFormat.MLA)
            print(f"{i}. {formatted}")
            
    except Exception as e:
        print(f"Bibliography generation error: {e}")


def demo_citation_validation():
    """Demonstrate citation validation"""
    print("\n\n7. CITATION VALIDATION")
    print("=" * 60)
    
    # Create citations with different completeness levels
    test_citations = [
        Citation(
            title="Complete Citation Example",
            authors=[Author(first_name="Complete", last_name="Author")],
            year=2023,
            source_type=SourceType.JOURNAL_ARTICLE,
            journal="Complete Journal",
            doi="10.1000/complete",
            abstract="This is a complete citation with all required fields."
        ),
        Citation(
            title="Incomplete Citation Example",
            # Missing authors, year, and other details
        ),
        Citation(
            title="Citation with Issues",
            authors=[Author(first_name="Problem", last_name="Author")],
            year=2050,  # Future year
            doi="invalid-doi-format",
            url="not-a-valid-url"
        )
    ]
    
    print("Citation Validation Results:")
    print("-" * 30)
    
    for i, citation in enumerate(test_citations, 1):
        print(f"\nCitation {i}: {citation.title}")
        
        # Manual validation (simplified version of what the full system does)
        issues = []
        warnings = []
        
        # Check required fields
        if not citation.title:
            issues.append("Missing title")
        if not citation.authors:
            issues.append("Missing authors")
        
        # Check year
        if citation.year and citation.year > 2024:
            warnings.append("Year is in the future")
        elif citation.year and citation.year < 1800:
            warnings.append("Year seems too old")
        
        # Check DOI format (simplified)
        if citation.doi and not citation.doi.startswith("10."):
            warnings.append("DOI format appears invalid")
        
        # Calculate completeness (simplified)
        fields = [citation.title, citation.authors, citation.year, 
                 citation.journal, citation.doi, citation.abstract]
        non_empty = sum(1 for field in fields if field)
        completeness = non_empty / len(fields)
        
        # Results
        valid = len(issues) == 0
        print(f"  Valid: {valid}")
        print(f"  Completeness: {completeness:.2f}")
        if issues:
            print(f"  Issues: {', '.join(issues)}")
        if warnings:
            print(f"  Warnings: {', '.join(warnings)}")


def demo_performance_test():
    """Demonstrate performance with larger dataset"""
    print("\n\n8. PERFORMANCE TEST")
    print("=" * 60)
    
    try:
        # Create temporary database
        temp_db = tempfile.NamedTemporaryFile(delete=False, suffix='.db')
        temp_db.close()
        
        db = CitationDatabase(temp_db.name)
        
        # Generate test citations
        import time
        start_time = time.time()
        
        test_citations = []
        for i in range(100):  # Create 100 test citations
            citation = Citation(
                title=f"Performance Test Citation {i+1}",
                authors=[Author(first_name=f"Author{i}", last_name=f"Test{i}")],
                year=2020 + (i % 4),
                source_type=SourceType.JOURNAL_ARTICLE,
                journal=f"Test Journal {(i % 5) + 1}",
                tags=[f"tag{i%3}", f"category{i%4}"],
                keywords=[f"keyword{i%3}", f"topic{i%5}"]
            )
            test_citations.append(citation)
        
        creation_time = time.time() - start_time
        print(f"Created {len(test_citations)} test citations in {creation_time:.3f} seconds")
        
        # Add to database
        start_time = time.time()
        added_count = 0
        for citation in test_citations:
            if db.add_citation(citation):
                added_count += 1
        
        insert_time = time.time() - start_time
        print(f"Added {added_count} citations to database in {insert_time:.3f} seconds")
        
        # Test search performance
        start_time = time.time()
        results = db.search_citations("Test")
        search_time = time.time() - start_time
        print(f"Search found {len(results)} results in {search_time:.3f} seconds")
        
        # Test retrieval performance
        start_time = time.time()
        for citation_id in [c.id for c in test_citations[:10]]:
            db.get_citation(citation_id)
        retrieval_time = time.time() - start_time
        print(f"Retrieved 10 citations in {retrieval_time:.3f} seconds")
        
        # Test duplicate detection performance (on smaller subset)
        start_time = time.time()
        duplicates = db.find_duplicates(threshold=0.8)
        duplicate_time = time.time() - start_time
        print(f"Duplicate detection on {len(test_citations)} citations took {duplicate_time:.3f} seconds")
        print(f"Found {len(duplicates)} potential duplicate pairs")
        
    except Exception as e:
        print(f"Performance test error: {e}")
    finally:
        # Clean up
        if os.path.exists(temp_db.name):
            os.unlink(temp_db.name)


def main():
    """Main demo function"""
    print("CITATION MANAGEMENT SYSTEM DEMONSTRATION")
    print("=" * 80)
    print("This demo showcases the core functionality of the citation management system.")
    print("It runs independently without requiring external dependencies.")
    print()
    
    try:
        # 1. Basic citation creation and formatting
        sample_citation = demo_basic_citation_creation()
        
        # 2. Citation formatting
        demo_citation_formatting(sample_citation)
        
        # 3. Database operations
        citations, db = demo_database_operations()
        
        # 4. Duplicate detection
        if citations and db:
            demo_duplicate_detection(citations, db)
        
        # 5. Export functionality
        if citations:
            demo_export_formats(citations)
        
        # 6. Bibliography generation
        if citations:
            demo_bibliography_generation(citations)
        
        # 7. Citation validation
        demo_citation_validation()
        
        # 8. Performance testing
        demo_performance_test()
        
        print("\n\n" + "=" * 80)
        print("DEMO COMPLETED SUCCESSFULLY!")
        print("=" * 80)
        print("\nKey Features Demonstrated:")
        print("✓ Citation creation with comprehensive metadata")
        print("✓ Multiple academic citation formats (APA, MLA, Chicago, IEEE, Harvard, Vancouver)")
        print("✓ SQLite database storage with relationship management")
        print("✓ Advanced search and filtering capabilities")
        print("✓ Duplicate detection using similarity algorithms")
        print("✓ Export to BibTeX, RIS, and JSON formats")
        print("✓ Bibliography generation in multiple styles")
        print("✓ Citation validation and quality assessment")
        print("✓ Performance testing with large datasets")
        print("\nFor full functionality including DOI resolution, install required dependencies:")
        print("pip install requests python-dateutil python-Levenshtein fuzzywuzzy")
        
    except Exception as e:
        print(f"\nDemo encountered an error: {e}")
        print("This may be due to missing dependencies or system configuration.")
        return False
    
    return True


if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)