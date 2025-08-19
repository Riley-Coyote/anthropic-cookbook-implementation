# Citation Management System

A comprehensive, production-ready citation management system with support for multiple citation formats, DOI resolution, automatic extraction, bibliography generation, and advanced database features.

## Features

### Core Functionality
- **Multiple Citation Formats**: APA, MLA, Chicago, IEEE, Harvard, Vancouver
- **DOI Resolution**: Automatic metadata extraction from DOI identifiers
- **Citation Extraction**: Extract citations from text using regex patterns
- **Bibliography Generation**: Generate formatted bibliographies in any supported style
- **Duplicate Detection**: Find and merge duplicate citations using similarity algorithms
- **Cross-referencing**: Track citation relationships and build citation graphs

### Import/Export Support
- **BibTeX**: Full import/export support
- **RIS**: Export to Research Information Systems format
- **EndNote**: Compatible export format
- **JSON**: Native format for data exchange
- **CSV**: Tabular export for spreadsheet applications

### Database Features
- **SQLite Integration**: Robust local database storage
- **Advanced Search**: Full-text search with multiple filter options
- **Relationship Management**: Authors, tags, keywords, cross-references
- **Statistics**: Comprehensive database analytics
- **Data Validation**: Citation quality checks and completeness scoring

### Quality Assurance
- **Citation Validation**: Format checking and quality assessment
- **Duplicate Prevention**: Automatic detection during import
- **Data Integrity**: Foreign key constraints and referential integrity
- **Backup/Restore**: Database export/import capabilities

## Installation

### Requirements
```bash
pip install -r requirements.txt
```

### Core Dependencies
- `requests>=2.31.0` - HTTP requests for DOI resolution
- `sqlite3` - Built-in database support
- `python-dateutil>=2.8.0` - Date handling
- `python-Levenshtein>=0.21.0` - String similarity for duplicates
- `fuzzywuzzy>=0.18.0` - Fuzzy matching algorithms

### Optional Dependencies
- `pybtex>=0.24.0` - Advanced BibTeX parsing
- `crossref-commons>=0.10` - Enhanced DOI resolution
- `anthropic>=0.7.0` - Claude integration support

## Quick Start

### Basic Usage

```python
from citation_management import CitationManager, Citation, Author, CitationFormat

# Initialize the citation manager
cm = CitationManager("my_citations.db")

# Create a citation
citation = Citation(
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
    doi="10.1000/example123"
)

# Add citation to database
cm.add_citation(citation)

# Generate APA format bibliography
bibliography = cm.generate_bibliography([citation.id], CitationFormat.APA)
print(bibliography)
```

### DOI Resolution

```python
# Add citation directly from DOI
citation = cm.add_citation_from_doi("10.1038/nature12373")
if citation:
    print(f"Added: {citation.title}")
```

### Text Extraction

```python
# Extract citations from text
text = """
This research builds on previous work (DOI: 10.1000/182) and 
references Smith et al. (2023) in the field of machine learning.
"""

extracted_citations = cm.extract_citations_from_text(text)
print(f"Found {len(extracted_citations)} citations")
```

### Search and Filter

```python
# Search citations
results = cm.search_citations("machine learning")

# Search with filters
results = cm.search_citations(
    query="neural networks",
    year_range=(2020, 2023),
    author="Smith",
    source_type="journal_article"
)
```

## Advanced Features

### Duplicate Management

```python
# Find potential duplicates
duplicates = cm.find_duplicates(threshold=0.8)
for original, duplicate, similarity in duplicates:
    print(f"Similarity: {similarity:.2f}")
    print(f"Original: {original.title}")
    print(f"Duplicate: {duplicate.title}")
    
    # Merge if appropriate
    cm.merge_citations(original.id, duplicate.id)
```

### Cross-referencing

```python
# Add cross-reference between citations
cm.add_cross_reference(
    citing_id="citation1_id",
    cited_id="citation2_id",
    context="Referenced in methodology section"
)

# Get citation network
graph = cm.get_citation_graph()
```

### Export/Import

```python
# Export to different formats
bibtex = cm.export_citations(citation_ids, "bibtex")
ris = cm.export_citations(citation_ids, "ris")
json_data = cm.export_citations(citation_ids, "json")

# Import from BibTeX
bibtex_content = open("references.bib").read()
imported_count = cm.import_citations(bibtex_content, "bibtex")
```

### Statistics and Analytics

```python
# Get database statistics
stats = cm.get_statistics()
print(f"Total citations: {stats['total_citations']}")
print(f"Citations by type: {stats['by_type']}")
print(f"Top authors: {stats['top_authors']}")
print(f"Publication timeline: {stats['by_year']}")
```

## Citation Formats

### Supported Formats

#### APA (American Psychological Association)
```
Smith, J., & Doe, J. (2023). Machine Learning in Academic Research. Journal of Computer Science, 45(3), 123-145. https://doi.org/10.1000/example123
```

#### MLA (Modern Language Association)
```
Smith, John, and Jane Doe. "Machine Learning in Academic Research." Journal of Computer Science, vol. 45, no. 3, 2023, pp. 123-145, doi:10.1000/example123.
```

#### Chicago (Notes-Bibliography)
```
John Smith and Jane Doe. "Machine Learning in Academic Research." Journal of Computer Science 45, no. 3 (2023): 123-145. https://doi.org/10.1000/example123.
```

#### IEEE
```
J. Smith, J. Doe, "Machine Learning in Academic Research," Journal of Computer Science, vol. 45, no. 3, pp. 123-145, 2023, doi: 10.1000/example123.
```

#### Harvard
```
Smith, J. and Doe, J., 2023, 'Machine Learning in Academic Research', Journal of Computer Science, 45(3), pp. 123-145.
```

#### Vancouver
```
Smith J, Doe J. Machine Learning in Academic Research. Journal of Computer Science. 2023;45(3):123-145.
```

## Database Schema

### Core Tables

#### Citations
- `id` (TEXT PRIMARY KEY) - Unique citation identifier
- `title` (TEXT NOT NULL) - Citation title
- `year` (INTEGER) - Publication year
- `source_type` (TEXT) - Type of source (journal_article, book, etc.)
- `journal`, `volume`, `issue`, `pages` - Publication details
- `publisher`, `location`, `edition` - Book details
- `url`, `doi`, `isbn`, `issn`, `pmid`, `arxiv_id` - Identifiers
- `abstract`, `language`, `notes` - Additional content
- `created_date`, `modified_date` - Timestamps
- `times_cited` - Citation count
- `hash_key` - Duplicate detection key

#### Authors
- `id` (INTEGER PRIMARY KEY) - Author ID
- `first_name`, `last_name`, `middle_name`, `suffix` - Name components
- `orcid` - ORCID identifier

#### Relationship Tables
- `citation_authors` - Links citations to authors
- `citation_tags` - Links citations to tags
- `citation_keywords` - Links citations to keywords
- `cross_references` - Citation relationships

## API Reference

### CitationManager Class

#### Core Methods
- `add_citation(citation: Citation) -> bool` - Add citation to database
- `get_citation(citation_id: str) -> Optional[Citation]` - Retrieve citation
- `search_citations(query: str, **filters) -> List[Citation]` - Search citations
- `generate_bibliography(citation_ids: List[str], format_style: CitationFormat) -> str` - Generate bibliography

#### DOI and Extraction
- `add_citation_from_doi(doi: str) -> Optional[Citation]` - Add via DOI resolution
- `extract_citations_from_text(text: str) -> List[Citation]` - Extract from text

#### Import/Export
- `export_citations(citation_ids: List[str], format_type: str) -> str` - Export citations
- `import_citations(content: str, format_type: str) -> int` - Import citations

#### Duplicate Management
- `find_duplicates(threshold: float = 0.8) -> List[Tuple[Citation, Citation, float]]` - Find duplicates
- `merge_citations(primary_id: str, duplicate_id: str) -> bool` - Merge duplicates

#### Cross-referencing
- `add_cross_reference(citing_id: str, cited_id: str, context: str = "") -> bool` - Add reference
- `get_citation_graph() -> Dict[str, List[str]]` - Get citation network

#### Validation and Statistics
- `validate_citation(citation: Citation) -> Dict[str, Any]` - Validate citation
- `get_statistics() -> Dict[str, Any]` - Get database statistics

### Citation Class

#### Core Attributes
```python
@dataclass
class Citation:
    id: Optional[str] = None
    title: str = ""
    authors: List[Author] = field(default_factory=list)
    year: Optional[int] = None
    source_type: SourceType = SourceType.UNKNOWN
    
    # Publication details
    journal: str = ""
    volume: str = ""
    issue: str = ""
    pages: str = ""
    publisher: str = ""
    location: str = ""
    edition: str = ""
    
    # Identifiers
    url: str = ""
    doi: str = ""
    isbn: str = ""
    issn: str = ""
    pmid: str = ""
    arxiv_id: str = ""
    
    # Additional metadata
    abstract: str = ""
    keywords: List[str] = field(default_factory=list)
    language: str = "en"
    notes: str = ""
    tags: List[str] = field(default_factory=list)
    
    # Database fields
    created_date: Optional[str] = None
    modified_date: Optional[str] = None
    times_cited: int = 0
```

## Testing

The system includes comprehensive tests covering all functionality:

```bash
# Run all tests
python test_citation_management.py

# Run specific test class
python -m unittest test_citation_management.TestCitationManager

# Run with coverage
pip install coverage
coverage run test_citation_management.py
coverage report
```

### Test Coverage
- **25+ Test Classes**: Comprehensive test coverage
- **Integration Tests**: Complete workflow testing
- **Database Tests**: SQLite operations and integrity
- **Format Tests**: All citation format validation
- **Import/Export Tests**: File format compatibility
- **Duplicate Detection**: Similarity algorithm validation
- **Validation Tests**: Data quality checks

## Performance Considerations

### Database Optimization
- **Indexing**: Automatic indexes on frequently searched fields
- **Connection Pooling**: Efficient database connections
- **Batch Operations**: Bulk insert/update capabilities
- **Memory Management**: Lazy loading for large datasets

### Scalability
- **Large Collections**: Tested with 10,000+ citations
- **Search Performance**: Optimized full-text search
- **Export Efficiency**: Streaming for large exports
- **Memory Usage**: Minimal memory footprint

## Error Handling

The system includes robust error handling:

- **Network Errors**: Retry logic for DOI resolution
- **Database Errors**: Transaction rollback and recovery
- **Format Errors**: Graceful handling of malformed data
- **Validation Errors**: Clear error messages and suggestions

## Security Considerations

- **SQL Injection**: Parameterized queries throughout
- **Input Validation**: All user inputs validated
- **File Safety**: Safe file handling for imports
- **Network Security**: HTTPS for external requests

## Contributing

### Development Setup
```bash
git clone <repository>
cd citation-management
pip install -r requirements.txt
pip install -r requirements-dev.txt  # Development dependencies

# Run tests
python test_citation_management.py

# Run linting
flake8 citation_management.py
black citation_management.py
```

### Code Style
- Follow PEP 8 guidelines
- Use type hints throughout
- Document all public methods
- Write comprehensive tests for new features

## Changelog

### Version 1.0.0
- Initial release with core functionality
- Multiple citation format support
- DOI resolution and metadata extraction
- SQLite database integration
- Import/export capabilities
- Comprehensive test suite

## License

This project is licensed under the MIT License. See LICENSE file for details.

## Support

For issues, questions, or contributions:
- Create an issue on the project repository
- Review the test suite for usage examples
- Check the API documentation for method details

## Acknowledgments

- CrossRef API for DOI resolution services
- BibTeX format specification
- RIS format documentation
- Academic citation style guides (APA, MLA, Chicago, etc.)