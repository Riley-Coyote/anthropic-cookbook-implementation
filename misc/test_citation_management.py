"""
Test Suite for Citation Management System
========================================

Comprehensive tests for all citation management features including:
- Citation creation and management
- Multiple format support
- DOI resolution
- Duplicate detection
- Import/export functionality
- Database operations
- Validation and verification
"""

import unittest
import tempfile
import os
import json
from datetime import datetime
from pathlib import Path

from citation_management import (
    CitationManager, Citation, Author, DOIResolver, CitationExtractor,
    CitationFormatter, CitationDatabase, BibtexHandler, RISHandler,
    CitationFormat, SourceType
)


class TestAuthor(unittest.TestCase):
    """Test Author class functionality"""
    
    def test_author_creation(self):
        """Test basic author creation"""
        author = Author(first_name="John", last_name="Smith", middle_name="A")
        self.assertEqual(str(author), "John A Smith")
        self.assertEqual(author.to_lastname_first(), "Smith, John A")
    
    def test_author_with_suffix(self):
        """Test author with suffix"""
        author = Author(first_name="John", last_name="Smith", suffix="Jr.")
        self.assertEqual(str(author), "John Smith Jr.")
        self.assertEqual(author.to_lastname_first(), "Smith, John Jr.")
    
    def test_author_lastname_only(self):
        """Test author with only last name"""
        author = Author(last_name="Smith")
        self.assertEqual(str(author), "Smith")
        self.assertEqual(author.to_lastname_first(), "Smith")


class TestCitation(unittest.TestCase):
    """Test Citation class functionality"""
    
    def test_citation_creation(self):
        """Test basic citation creation"""
        citation = Citation(
            title="Test Article",
            year=2023,
            source_type=SourceType.JOURNAL_ARTICLE
        )
        self.assertEqual(citation.title, "Test Article")
        self.assertEqual(citation.year, 2023)
        self.assertEqual(citation.source_type, SourceType.JOURNAL_ARTICLE)
        self.assertIsNotNone(citation.id)
        self.assertIsNotNone(citation.created_date)
    
    def test_citation_with_authors(self):
        """Test citation with multiple authors"""
        authors = [
            Author(first_name="John", last_name="Smith"),
            Author(first_name="Jane", last_name="Doe")
        ]
        citation = Citation(title="Test", authors=authors)
        
        self.assertEqual(len(citation.authors), 2)
        self.assertEqual(citation.get_author_string(), "John Smith and Jane Doe")
    
    def test_citation_author_string_formatting(self):
        """Test different author string formats"""
        authors = [
            Author(first_name="A", last_name="One"),
            Author(first_name="B", last_name="Two"),
            Author(first_name="C", last_name="Three"),
            Author(first_name="D", last_name="Four")
        ]
        citation = Citation(authors=authors)
        
        # Test "et al." for more than 3 authors
        author_string = citation.get_author_string()
        self.assertIn("et al.", author_string)
        
        # Test lastname_first format
        lastname_first = citation.get_author_string("lastname_first")
        self.assertIn("One, A", lastname_first)
    
    def test_citation_id_generation(self):
        """Test unique ID generation"""
        citation1 = Citation(title="Test 1")
        citation2 = Citation(title="Test 2")
        citation3 = Citation(title="Test 1")  # Same title
        
        self.assertNotEqual(citation1.id, citation2.id)
        self.assertEqual(citation1.id, citation3.id)  # Same content should generate same ID


class TestCitationFormatter(unittest.TestCase):
    """Test citation formatting in different styles"""
    
    def setUp(self):
        """Set up test fixtures"""
        self.formatter = CitationFormatter()
        self.sample_citation = Citation(
            title="Machine Learning in Academic Research",
            authors=[
                Author(first_name="John", last_name="Smith"),
                Author(first_name="Jane", last_name="Doe")
            ],
            year=2023,
            source_type=SourceType.JOURNAL_ARTICLE,
            journal="Journal of Computer Science",
            volume="45",
            issue="3",
            pages="123-145",
            doi="10.1000/test123"
        )
    
    def test_apa_formatting(self):
        """Test APA citation formatting"""
        formatted = self.formatter.format_citation(self.sample_citation, CitationFormat.APA)
        
        self.assertIn("Smith, J., & Doe, J.", formatted)
        self.assertIn("(2023)", formatted)
        self.assertIn("Machine Learning in Academic Research", formatted)
        self.assertIn("Journal of Computer Science", formatted)
        self.assertIn("45(3)", formatted)
        self.assertIn("123-145", formatted)
        self.assertIn("https://doi.org/10.1000/test123", formatted)
    
    def test_mla_formatting(self):
        """Test MLA citation formatting"""
        formatted = self.formatter.format_citation(self.sample_citation, CitationFormat.MLA)
        
        self.assertIn("Smith, John, and Jane Doe", formatted)
        self.assertIn('"Machine Learning in Academic Research"', formatted)
        self.assertIn("*Journal of Computer Science*", formatted)
        self.assertIn("vol. 45", formatted)
        self.assertIn("no. 3", formatted)
        self.assertIn("2023", formatted)
        self.assertIn("pp. 123-145", formatted)
    
    def test_ieee_formatting(self):
        """Test IEEE citation formatting"""
        formatted = self.formatter.format_citation(self.sample_citation, CitationFormat.IEEE)
        
        self.assertIn("J. Smith, J. Doe", formatted)
        self.assertIn('"Machine Learning in Academic Research"', formatted)
        self.assertIn("*Journal of Computer Science*", formatted)
        self.assertIn("vol. 45", formatted)
        self.assertIn("no. 3", formatted)
        self.assertIn("pp. 123-145", formatted)
        self.assertIn("2023", formatted)
    
    def test_chicago_formatting(self):
        """Test Chicago citation formatting"""
        formatted = self.formatter.format_citation(self.sample_citation, CitationFormat.CHICAGO)
        
        self.assertIn("John Smith and Jane Doe", formatted)
        self.assertIn('"Machine Learning in Academic Research"', formatted)
        self.assertIn("*Journal of Computer Science*", formatted)
    
    def test_harvard_formatting(self):
        """Test Harvard citation formatting"""
        formatted = self.formatter.format_citation(self.sample_citation, CitationFormat.HARVARD)
        
        self.assertIn("Smith, J. and Doe, J.", formatted)
        self.assertIn("2023", formatted)
        self.assertIn("'Machine Learning in Academic Research'", formatted)
    
    def test_vancouver_formatting(self):
        """Test Vancouver citation formatting"""
        formatted = self.formatter.format_citation(self.sample_citation, CitationFormat.VANCOUVER)
        
        self.assertIn("Smith J, Doe J", formatted)
        self.assertIn("Machine Learning in Academic Research", formatted)
        self.assertIn("Journal of Computer Science", formatted)


class TestCitationExtractor(unittest.TestCase):
    """Test citation extraction from text"""
    
    def setUp(self):
        """Set up test fixtures"""
        self.extractor = CitationExtractor()
    
    def test_doi_extraction(self):
        """Test DOI extraction from text"""
        text = "See the paper at https://doi.org/10.1038/nature12373 for details."
        dois = self.extractor.extract_dois(text)
        
        self.assertEqual(len(dois), 1)
        self.assertEqual(dois[0], "10.1038/nature12373")
    
    def test_multiple_doi_extraction(self):
        """Test extraction of multiple DOIs"""
        text = """
        First paper: 10.1000/182
        Second paper: doi:10.1038/nature12373
        Third reference: https://doi.org/10.1016/j.cell.2019.05.031
        """
        dois = self.extractor.extract_dois(text)
        
        self.assertGreaterEqual(len(dois), 2)
        self.assertIn("10.1000/182", dois)
    
    def test_pmid_extraction(self):
        """Test PubMed ID extraction"""
        text = "Reference: PMID: 12345678"
        pmids = self.extractor.extract_pmids(text)
        
        self.assertEqual(len(pmids), 1)
        self.assertEqual(pmids[0], "12345678")
    
    def test_arxiv_extraction(self):
        """Test arXiv ID extraction"""
        text = "Preprint available at arXiv:2023.12345"
        arxiv_ids = self.extractor.extract_arxiv_ids(text)
        
        self.assertEqual(len(arxiv_ids), 1)
        self.assertEqual(arxiv_ids[0], "2023.12345")
    
    def test_url_extraction(self):
        """Test URL extraction"""
        text = "Visit https://example.com and http://test.org for more info"
        urls = self.extractor.extract_urls(text)
        
        self.assertGreaterEqual(len(urls), 2)
        self.assertIn("https://example.com", urls)
        self.assertIn("http://test.org", urls)


class TestCitationDatabase(unittest.TestCase):
    """Test database operations"""
    
    def setUp(self):
        """Set up test database"""
        self.temp_db = tempfile.NamedTemporaryFile(delete=False, suffix='.db')
        self.temp_db.close()
        self.db = CitationDatabase(self.temp_db.name)
        
        self.sample_citation = Citation(
            title="Test Database Citation",
            authors=[Author(first_name="Test", last_name="Author")],
            year=2023,
            source_type=SourceType.JOURNAL_ARTICLE,
            journal="Test Journal",
            tags=["test", "database"],
            keywords=["testing", "database", "citation"]
        )
    
    def tearDown(self):
        """Clean up test database"""
        if os.path.exists(self.temp_db.name):
            os.unlink(self.temp_db.name)
    
    def test_add_citation(self):
        """Test adding citation to database"""
        success = self.db.add_citation(self.sample_citation)
        self.assertTrue(success)
        
        # Verify citation was added
        retrieved = self.db.get_citation(self.sample_citation.id)
        self.assertIsNotNone(retrieved)
        self.assertEqual(retrieved.title, self.sample_citation.title)
    
    def test_duplicate_prevention(self):
        """Test duplicate citation prevention"""
        # Add first citation
        success1 = self.db.add_citation(self.sample_citation)
        self.assertTrue(success1)
        
        # Try to add same citation again
        success2 = self.db.add_citation(self.sample_citation)
        self.assertFalse(success2)
    
    def test_search_citations(self):
        """Test citation search functionality"""
        self.db.add_citation(self.sample_citation)
        
        # Search by title
        results = self.db.search_citations("Database")
        self.assertEqual(len(results), 1)
        self.assertEqual(results[0].id, self.sample_citation.id)
        
        # Search by author
        results = self.db.search_citations(author="Author")
        self.assertEqual(len(results), 1)
        
        # Search by year
        results = self.db.search_citations(year=2023)
        self.assertEqual(len(results), 1)
        
        # Search by tag
        results = self.db.search_citations(tag="test")
        self.assertEqual(len(results), 1)
    
    def test_search_with_filters(self):
        """Test search with multiple filters"""
        self.db.add_citation(self.sample_citation)
        
        # Search with year range
        results = self.db.search_citations(year_range=(2020, 2025))
        self.assertEqual(len(results), 1)
        
        # Search with source type
        results = self.db.search_citations(source_type=SourceType.JOURNAL_ARTICLE.value)
        self.assertEqual(len(results), 1)
        
        # Search with journal
        results = self.db.search_citations(journal="Test")
        self.assertEqual(len(results), 1)
    
    def test_author_relationships(self):
        """Test author-citation relationships"""
        self.db.add_citation(self.sample_citation)
        
        retrieved = self.db.get_citation(self.sample_citation.id)
        self.assertEqual(len(retrieved.authors), 1)
        self.assertEqual(retrieved.authors[0].first_name, "Test")
        self.assertEqual(retrieved.authors[0].last_name, "Author")
    
    def test_tags_and_keywords(self):
        """Test tags and keywords storage/retrieval"""
        self.db.add_citation(self.sample_citation)
        
        retrieved = self.db.get_citation(self.sample_citation.id)
        self.assertIn("test", retrieved.tags)
        self.assertIn("database", retrieved.tags)
        self.assertIn("testing", retrieved.keywords)
        self.assertIn("citation", retrieved.keywords)


class TestDuplicateDetection(unittest.TestCase):
    """Test duplicate citation detection"""
    
    def setUp(self):
        """Set up test database with potential duplicates"""
        self.temp_db = tempfile.NamedTemporaryFile(delete=False, suffix='.db')
        self.temp_db.close()
        self.db = CitationDatabase(self.temp_db.name)
        
        # Create similar citations
        self.citation1 = Citation(
            title="Machine Learning in Healthcare",
            authors=[Author(first_name="John", last_name="Smith")],
            year=2023,
            doi="10.1000/test1"
        )
        
        self.citation2 = Citation(
            title="Machine Learning in Healthcare Applications",  # Similar title
            authors=[Author(first_name="J.", last_name="Smith")],  # Similar author
            year=2023,
            doi="10.1000/test2"  # Different DOI
        )
        
        self.citation3 = Citation(
            title="Deep Learning Fundamentals",  # Different title
            authors=[Author(first_name="Jane", last_name="Doe")],
            year=2022
        )
    
    def tearDown(self):
        """Clean up test database"""
        if os.path.exists(self.temp_db.name):
            os.unlink(self.temp_db.name)
    
    def test_duplicate_detection(self):
        """Test finding potential duplicates"""
        # Add citations
        self.db.add_citation(self.citation1)
        self.db.add_citation(self.citation2)
        self.db.add_citation(self.citation3)
        
        # Find duplicates
        duplicates = self.db.find_duplicates(threshold=0.6)
        
        # Should find citation1 and citation2 as potential duplicates
        self.assertGreater(len(duplicates), 0)
        
        # Check if the right pair was identified
        found_duplicate = False
        for dup in duplicates:
            if (dup[0].id in [self.citation1.id, self.citation2.id] and
                dup[1].id in [self.citation1.id, self.citation2.id]):
                found_duplicate = True
                break
        
        self.assertTrue(found_duplicate)
    
    def test_exact_duplicate_prevention(self):
        """Test that exact duplicates are prevented"""
        # Add citation twice
        success1 = self.db.add_citation(self.citation1)
        success2 = self.db.add_citation(self.citation1)
        
        self.assertTrue(success1)
        self.assertFalse(success2)


class TestBibtexHandler(unittest.TestCase):
    """Test BibTeX import/export functionality"""
    
    def setUp(self):
        """Set up test citations"""
        self.sample_citations = [
            Citation(
                title="Test Article One",
                authors=[Author(first_name="John", last_name="Smith")],
                year=2023,
                source_type=SourceType.JOURNAL_ARTICLE,
                journal="Test Journal",
                volume="1",
                issue="2",
                pages="10-20",
                doi="10.1000/test1"
            ),
            Citation(
                title="Test Book",
                authors=[Author(first_name="Jane", last_name="Doe")],
                year=2022,
                source_type=SourceType.BOOK,
                publisher="Test Publisher"
            )
        ]
    
    def test_bibtex_export(self):
        """Test BibTeX export functionality"""
        bibtex = BibtexHandler.export_to_bibtex(self.sample_citations)
        
        # Check for BibTeX structure
        self.assertIn("@article", bibtex)
        self.assertIn("@book", bibtex)
        self.assertIn("title = {Test Article One}", bibtex)
        self.assertIn("author = {John Smith}", bibtex)
        self.assertIn("year = {2023}", bibtex)
        self.assertIn("journal = {Test Journal}", bibtex)
    
    def test_bibtex_import(self):
        """Test BibTeX import functionality"""
        bibtex_content = """
        @article{test1,
          title = {Imported Article},
          author = {Smith, John and Doe, Jane},
          year = {2023},
          journal = {Imported Journal},
          volume = {5},
          pages = {100--110}
        }
        
        @book{test2,
          title = {Imported Book},
          author = {Brown, Bob},
          year = {2022},
          publisher = {Book Publisher}
        }
        """
        
        citations = BibtexHandler.import_from_bibtex(bibtex_content)
        
        self.assertEqual(len(citations), 2)
        
        # Check first citation
        article = citations[0]
        self.assertEqual(article.title, "Imported Article")
        self.assertEqual(len(article.authors), 2)
        self.assertEqual(article.authors[0].last_name, "Smith")
        self.assertEqual(article.year, 2023)
        self.assertEqual(article.journal, "Imported Journal")
        
        # Check second citation
        book = citations[1]
        self.assertEqual(book.title, "Imported Book")
        self.assertEqual(len(book.authors), 1)
        self.assertEqual(book.authors[0].last_name, "Brown")


class TestRISHandler(unittest.TestCase):
    """Test RIS export functionality"""
    
    def setUp(self):
        """Set up test citation"""
        self.sample_citation = Citation(
            title="RIS Test Article",
            authors=[
                Author(first_name="First", last_name="Author"),
                Author(first_name="Second", last_name="Author")
            ],
            year=2023,
            source_type=SourceType.JOURNAL_ARTICLE,
            journal="RIS Journal",
            volume="10",
            issue="5",
            pages="50-60",
            doi="10.1000/ris",
            abstract="Test abstract for RIS export",
            keywords=["ris", "export", "test"]
        )
    
    def test_ris_export(self):
        """Test RIS export functionality"""
        ris = RISHandler.export_to_ris([self.sample_citation])
        
        # Check RIS format structure
        self.assertIn("TY  - JOUR", ris)
        self.assertIn("TI  - RIS Test Article", ris)
        self.assertIn("AU  - Author, First", ris)
        self.assertIn("AU  - Author, Second", ris)
        self.assertIn("PY  - 2023", ris)
        self.assertIn("JO  - RIS Journal", ris)
        self.assertIn("VL  - 10", ris)
        self.assertIn("IS  - 5", ris)
        self.assertIn("DO  - 10.1000/ris", ris)
        self.assertIn("AB  - Test abstract", ris)
        self.assertIn("KW  - ris", ris)
        self.assertIn("ER  - ", ris)


class TestCitationManager(unittest.TestCase):
    """Test main CitationManager class"""
    
    def setUp(self):
        """Set up test citation manager"""
        self.temp_db = tempfile.NamedTemporaryFile(delete=False, suffix='.db')
        self.temp_db.close()
        self.manager = CitationManager(self.temp_db.name)
        
        self.sample_citation = Citation(
            title="Manager Test Citation",
            authors=[Author(first_name="Manager", last_name="Test")],
            year=2023,
            source_type=SourceType.JOURNAL_ARTICLE,
            journal="Manager Journal"
        )
    
    def tearDown(self):
        """Clean up test files"""
        if os.path.exists(self.temp_db.name):
            os.unlink(self.temp_db.name)
    
    def test_add_and_retrieve_citation(self):
        """Test adding and retrieving citations"""
        success = self.manager.add_citation(self.sample_citation)
        self.assertTrue(success)
        
        retrieved = self.manager.get_citation(self.sample_citation.id)
        self.assertIsNotNone(retrieved)
        self.assertEqual(retrieved.title, self.sample_citation.title)
    
    def test_search_functionality(self):
        """Test search functionality through manager"""
        self.manager.add_citation(self.sample_citation)
        
        results = self.manager.search_citations("Manager")
        self.assertEqual(len(results), 1)
        self.assertEqual(results[0].id, self.sample_citation.id)
    
    def test_bibliography_generation(self):
        """Test bibliography generation"""
        self.manager.add_citation(self.sample_citation)
        
        bibliography = self.manager.generate_bibliography(
            [self.sample_citation.id], 
            CitationFormat.APA
        )
        
        self.assertIn("Manager Test Citation", bibliography)
        self.assertIn("Test, M.", bibliography)
        self.assertIn("2023", bibliography)
    
    def test_export_import_cycle(self):
        """Test export and import cycle"""
        # Add citation
        self.manager.add_citation(self.sample_citation)
        
        # Export as JSON
        json_export = self.manager.export_citations([self.sample_citation.id], "json")
        self.assertIn("Manager Test Citation", json_export)
        
        # Create new manager and import
        temp_db2 = tempfile.NamedTemporaryFile(delete=False, suffix='.db')
        temp_db2.close()
        manager2 = CitationManager(temp_db2.name)
        
        try:
            imported_count = manager2.import_citations(json_export, "json")
            self.assertEqual(imported_count, 1)
            
            # Verify import
            results = manager2.search_citations("Manager")
            self.assertEqual(len(results), 1)
        finally:
            if os.path.exists(temp_db2.name):
                os.unlink(temp_db2.name)
    
    def test_cross_references(self):
        """Test cross-reference functionality"""
        # Create two citations
        citation1 = Citation(title="Citing Paper", year=2023)
        citation2 = Citation(title="Cited Paper", year=2022)
        
        self.manager.add_citation(citation1)
        self.manager.add_citation(citation2)
        
        # Add cross-reference
        success = self.manager.add_cross_reference(
            citation1.id, citation2.id, "Referenced in introduction"
        )
        self.assertTrue(success)
        
        # Check citation graph
        graph = self.manager.get_citation_graph()
        self.assertIn(citation1.id, graph)
        self.assertIn(citation2.id, graph[citation1.id])
    
    def test_citation_validation(self):
        """Test citation validation"""
        # Valid citation
        valid_citation = Citation(
            title="Valid Citation",
            authors=[Author(first_name="Valid", last_name="Author")],
            year=2023,
            doi="10.1000/valid"
        )
        
        validation = self.manager.validate_citation(valid_citation)
        self.assertTrue(validation['valid'])
        self.assertGreater(validation['completeness_score'], 0)
        
        # Invalid citation (missing required fields)
        invalid_citation = Citation()  # Empty citation
        
        validation = self.manager.validate_citation(invalid_citation)
        self.assertFalse(validation['valid'])
        self.assertGreater(len(validation['issues']), 0)
    
    def test_statistics_generation(self):
        """Test database statistics generation"""
        # Add some test data
        citations = [
            Citation(title="Stat Test 1", year=2023, source_type=SourceType.JOURNAL_ARTICLE),
            Citation(title="Stat Test 2", year=2023, source_type=SourceType.BOOK),
            Citation(title="Stat Test 3", year=2022, source_type=SourceType.JOURNAL_ARTICLE)
        ]
        
        for citation in citations:
            self.manager.add_citation(citation)
        
        stats = self.manager.get_statistics()
        
        self.assertEqual(stats['total_citations'], 3)
        self.assertIn('journal_article', stats['by_type'])
        self.assertIn('book', stats['by_type'])
        self.assertIn(2023, stats['by_year'])
        self.assertIn(2022, stats['by_year'])
        self.assertGreater(stats['database_size'], 0)


class TestCitationValidation(unittest.TestCase):
    """Test citation validation and quality checks"""
    
    def setUp(self):
        """Set up citation manager for validation tests"""
        self.temp_db = tempfile.NamedTemporaryFile(delete=False, suffix='.db')
        self.temp_db.close()
        self.manager = CitationManager(self.temp_db.name)
    
    def tearDown(self):
        """Clean up test files"""
        if os.path.exists(self.temp_db.name):
            os.unlink(self.temp_db.name)
    
    def test_doi_validation(self):
        """Test DOI format validation"""
        # Valid DOI
        valid_citation = Citation(
            title="Valid DOI Test",
            doi="10.1038/nature12373"
        )
        validation = self.manager.validate_citation(valid_citation)
        self.assertNotIn("DOI format appears invalid", validation['warnings'])
        
        # Invalid DOI
        invalid_citation = Citation(
            title="Invalid DOI Test",
            doi="invalid-doi"
        )
        validation = self.manager.validate_citation(invalid_citation)
        self.assertIn("DOI format appears invalid", validation['warnings'])
    
    def test_year_validation(self):
        """Test year validation"""
        current_year = datetime.now().year
        
        # Future year
        future_citation = Citation(
            title="Future Test",
            year=current_year + 10
        )
        validation = self.manager.validate_citation(future_citation)
        self.assertIn("Year is in the future", validation['warnings'])
        
        # Very old year
        old_citation = Citation(
            title="Old Test",
            year=1500
        )
        validation = self.manager.validate_citation(old_citation)
        self.assertIn("Year seems too old", validation['warnings'])
    
    def test_url_validation(self):
        """Test URL format validation"""
        # Valid URL
        valid_citation = Citation(
            title="Valid URL Test",
            url="https://example.com/paper"
        )
        validation = self.manager.validate_citation(valid_citation)
        self.assertNotIn("URL format appears invalid", validation['warnings'])
        
        # Invalid URL
        invalid_citation = Citation(
            title="Invalid URL Test",
            url="not-a-url"
        )
        validation = self.manager.validate_citation(invalid_citation)
        self.assertIn("URL format appears invalid", validation['warnings'])
    
    def test_completeness_score(self):
        """Test citation completeness scoring"""
        # Complete citation
        complete_citation = Citation(
            title="Complete Citation",
            authors=[Author(first_name="Complete", last_name="Author")],
            year=2023,
            journal="Complete Journal",
            doi="10.1000/complete",
            abstract="Complete abstract"
        )
        validation = self.manager.validate_citation(complete_citation)
        self.assertEqual(validation['completeness_score'], 1.0)
        
        # Incomplete citation
        incomplete_citation = Citation(
            title="Incomplete Citation"
            # Missing most fields
        )
        validation = self.manager.validate_citation(incomplete_citation)
        self.assertLess(validation['completeness_score'], 0.5)


class TestIntegration(unittest.TestCase):
    """Integration tests for complete workflows"""
    
    def setUp(self):
        """Set up integration test environment"""
        self.temp_db = tempfile.NamedTemporaryFile(delete=False, suffix='.db')
        self.temp_db.close()
        self.manager = CitationManager(self.temp_db.name)
    
    def tearDown(self):
        """Clean up test files"""
        if os.path.exists(self.temp_db.name):
            os.unlink(self.temp_db.name)
    
    def test_complete_workflow(self):
        """Test complete citation management workflow"""
        # 1. Create and add citations
        citations = [
            Citation(
                title="Workflow Test Article 1",
                authors=[Author(first_name="First", last_name="Author")],
                year=2023,
                source_type=SourceType.JOURNAL_ARTICLE,
                journal="Workflow Journal",
                tags=["workflow", "test"]
            ),
            Citation(
                title="Workflow Test Book",
                authors=[Author(first_name="Second", last_name="Author")],
                year=2022,
                source_type=SourceType.BOOK,
                publisher="Workflow Publisher",
                tags=["workflow", "book"]
            )
        ]
        
        for citation in citations:
            success = self.manager.add_citation(citation)
            self.assertTrue(success)
        
        # 2. Search citations
        results = self.manager.search_citations("Workflow")
        self.assertEqual(len(results), 2)
        
        # 3. Generate bibliography
        citation_ids = [c.id for c in citations]
        bibliography = self.manager.generate_bibliography(citation_ids, CitationFormat.APA)
        self.assertIn("Workflow Test Article 1", bibliography)
        self.assertIn("Workflow Test Book", bibliography)
        
        # 4. Export citations
        bibtex_export = self.manager.export_citations(citation_ids, "bibtex")
        self.assertIn("@article", bibtex_export)
        self.assertIn("@book", bibtex_export)
        
        # 5. Get statistics
        stats = self.manager.get_statistics()
        self.assertEqual(stats['total_citations'], 2)
        self.assertIn('journal_article', stats['by_type'])
        self.assertIn('book', stats['by_type'])
        
        # 6. Test validation
        for citation in citations:
            validation = self.manager.validate_citation(citation)
            self.assertTrue(validation['valid'])
    
    def test_duplicate_management_workflow(self):
        """Test duplicate detection and management workflow"""
        # Create similar citations
        citation1 = Citation(
            title="Duplicate Test Paper",
            authors=[Author(first_name="Duplicate", last_name="Author")],
            year=2023
        )
        
        citation2 = Citation(
            title="Duplicate Test Paper",  # Same title
            authors=[Author(first_name="D.", last_name="Author")],  # Similar author
            year=2023
        )
        
        # Add both citations
        self.manager.add_citation(citation1)
        self.manager.add_citation(citation2)
        
        # Find duplicates
        duplicates = self.manager.find_duplicates(threshold=0.7)
        self.assertGreater(len(duplicates), 0)
        
        # Merge duplicates
        success = self.manager.merge_citations(citation1.id, citation2.id)
        self.assertTrue(success)
        
        # Verify merge
        merged_citation = self.manager.get_citation(citation1.id)
        self.assertIsNotNone(merged_citation)
        
        deleted_citation = self.manager.get_citation(citation2.id)
        self.assertIsNone(deleted_citation)


if __name__ == '__main__':
    # Configure logging for tests
    logging.basicConfig(level=logging.WARNING)
    
    # Create test suite
    test_suite = unittest.TestSuite()
    
    # Add all test classes
    test_classes = [
        TestAuthor,
        TestCitation,
        TestCitationFormatter,
        TestCitationExtractor,
        TestCitationDatabase,
        TestDuplicateDetection,
        TestBibtexHandler,
        TestRISHandler,
        TestCitationManager,
        TestCitationValidation,
        TestIntegration
    ]
    
    for test_class in test_classes:
        tests = unittest.TestLoader().loadTestsFromTestCase(test_class)
        test_suite.addTests(tests)
    
    # Run tests
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(test_suite)
    
    # Print summary
    print(f"\n{'='*60}")
    print(f"Test Summary:")
    print(f"Total tests run: {result.testsRun}")
    print(f"Failures: {len(result.failures)}")
    print(f"Errors: {len(result.errors)}")
    print(f"Success rate: {((result.testsRun - len(result.failures) - len(result.errors)) / result.testsRun * 100):.1f}%")
    
    if result.failures:
        print(f"\nFailures:")
        for test, traceback in result.failures:
            print(f"  - {test}: {traceback.split('AssertionError: ')[-1].split('\\n')[0]}")
    
    if result.errors:
        print(f"\nErrors:")
        for test, traceback in result.errors:
            print(f"  - {test}: {traceback.split('\\n')[-2]}")
    
    print(f"{'='*60}")