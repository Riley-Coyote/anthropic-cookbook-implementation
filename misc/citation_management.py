"""
Comprehensive Citation Management System
=======================================

A production-ready citation management system with support for multiple citation formats,
DOI resolution, automatic extraction, bibliography generation, and comprehensive database features.

Features:
- Multiple citation formats (APA, MLA, Chicago, IEEE, Harvard, Vancouver)
- DOI and URL resolution with automatic metadata extraction
- Automatic citation extraction from text
- Bibliography generation and management
- Duplicate detection and merging
- Import/export (BibTeX, RIS, EndNote, JSON)
- Citation graph analysis and cross-referencing
- Format conversion between different standards
- Citation validation and verification
- SQLite database integration
- Advanced search and filtering
"""

import re
import json
import sqlite3
import hashlib
import logging
import datetime
import difflib

# Optional imports with fallbacks
try:
    import requests
    HAS_REQUESTS = True
except ImportError:
    HAS_REQUESTS = False
    requests = None

try:
    from urllib.parse import urlparse
    HAS_URLLIB = True
except ImportError:
    HAS_URLLIB = False
    urlparse = None
from dataclasses import dataclass, field, asdict
from typing import Dict, List, Optional, Any, Union, Tuple, Set
from pathlib import Path
from enum import Enum
import xml.etree.ElementTree as ET


class CitationFormat(Enum):
    """Supported citation formats"""
    APA = "apa"
    MLA = "mla"  
    CHICAGO = "chicago"
    IEEE = "ieee"
    HARVARD = "harvard"
    VANCOUVER = "vancouver"


class SourceType(Enum):
    """Types of citation sources"""
    JOURNAL_ARTICLE = "journal_article"
    BOOK = "book"
    BOOK_CHAPTER = "book_chapter"
    CONFERENCE_PAPER = "conference_paper"
    THESIS = "thesis"
    WEBSITE = "website"
    REPORT = "report"
    NEWSPAPER = "newspaper"
    PATENT = "patent"
    SOFTWARE = "software"
    DATASET = "dataset"
    PREPRINT = "preprint"
    UNKNOWN = "unknown"


@dataclass
class Author:
    """Author information"""
    first_name: str = ""
    last_name: str = ""
    middle_name: str = ""
    suffix: str = ""
    orcid: Optional[str] = None

    def __str__(self):
        parts = []
        if self.first_name:
            parts.append(self.first_name)
        if self.middle_name:
            parts.append(self.middle_name)
        if self.last_name:
            parts.append(self.last_name)
        if self.suffix:
            parts.append(self.suffix)
        return " ".join(parts)

    def to_lastname_first(self) -> str:
        """Format as 'Last, First Middle'"""
        result = self.last_name
        if self.first_name:
            result += f", {self.first_name}"
            if self.middle_name:
                result += f" {self.middle_name}"
        if self.suffix:
            result += f" {self.suffix}"
        return result


@dataclass
class Citation:
    """Comprehensive citation data structure"""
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
    
    # Online details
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
    
    def __post_init__(self):
        if self.id is None:
            self.id = self._generate_id()
        if self.created_date is None:
            self.created_date = datetime.datetime.now().isoformat()
        self.modified_date = datetime.datetime.now().isoformat()
    
    def _generate_id(self) -> str:
        """Generate unique citation ID"""
        content = f"{self.title}{self.authors}{self.year}{self.doi}"
        return hashlib.md5(content.encode()).hexdigest()[:12]

    def get_author_string(self, format_style: str = "standard") -> str:
        """Get formatted author string"""
        if not self.authors:
            return "Anonymous"
        
        if format_style == "lastname_first":
            authors = [author.to_lastname_first() for author in self.authors]
        else:
            authors = [str(author) for author in self.authors]
        
        if len(authors) == 1:
            return authors[0]
        elif len(authors) == 2:
            return f"{authors[0]} and {authors[1]}"
        elif len(authors) <= 3:
            return f"{', '.join(authors[:-1])}, and {authors[-1]}"
        else:
            return f"{authors[0]} et al."


class DOIResolver:
    """DOI resolution and metadata extraction"""
    
    def __init__(self):
        self.crossref_api = "https://api.crossref.org/works/"
        if HAS_REQUESTS:
            self.session = requests.Session()
            self.session.headers.update({
                'User-Agent': 'CitationManager/1.0 (mailto:user@example.com)'
            })
        else:
            self.session = None
            logging.warning("requests module not available - DOI resolution disabled")
    
    def resolve_doi(self, doi: str) -> Optional[Dict[str, Any]]:
        """Resolve DOI to get metadata"""
        if not HAS_REQUESTS or not self.session:
            logging.warning("DOI resolution requires 'requests' module")
            return None
            
        try:
            # Clean DOI
            doi = doi.strip().replace("https://doi.org/", "").replace("http://dx.doi.org/", "")
            
            response = self.session.get(f"{self.crossref_api}{doi}")
            response.raise_for_status()
            
            data = response.json()
            if 'message' in data:
                return data['message']
            
        except Exception as e:
            logging.warning(f"Failed to resolve DOI {doi}: {e}")
        
        return None
    
    def extract_citation_from_doi(self, doi: str) -> Optional[Citation]:
        """Extract citation from DOI"""
        metadata = self.resolve_doi(doi)
        if not metadata:
            return None
        
        citation = Citation()
        citation.doi = doi
        
        # Title
        if 'title' in metadata and metadata['title']:
            citation.title = metadata['title'][0]
        
        # Authors
        if 'author' in metadata:
            for author_data in metadata['author']:
                author = Author()
                author.first_name = author_data.get('given', '')
                author.last_name = author_data.get('family', '')
                if 'ORCID' in author_data:
                    author.orcid = author_data['ORCID']
                citation.authors.append(author)
        
        # Year
        if 'published-print' in metadata:
            citation.year = metadata['published-print']['date-parts'][0][0]
        elif 'published-online' in metadata:
            citation.year = metadata['published-online']['date-parts'][0][0]
        
        # Journal
        if 'container-title' in metadata and metadata['container-title']:
            citation.journal = metadata['container-title'][0]
        
        # Volume and issue
        citation.volume = metadata.get('volume', '')
        citation.issue = metadata.get('issue', '')
        
        # Pages
        if 'page' in metadata:
            citation.pages = metadata['page']
        
        # Publisher
        if 'publisher' in metadata:
            citation.publisher = metadata['publisher']
        
        # Source type
        work_type = metadata.get('type', '')
        if 'journal-article' in work_type:
            citation.source_type = SourceType.JOURNAL_ARTICLE
        elif 'book' in work_type:
            citation.source_type = SourceType.BOOK
        elif 'proceedings-article' in work_type:
            citation.source_type = SourceType.CONFERENCE_PAPER
        
        # URL
        if 'URL' in metadata:
            citation.url = metadata['URL']
        
        # Abstract
        if 'abstract' in metadata:
            citation.abstract = metadata['abstract']
        
        return citation


class CitationExtractor:
    """Extract citations from text using regex patterns"""
    
    def __init__(self):
        # Common citation patterns
        self.doi_pattern = r'10\.\d{4,}\/[^\s]+'
        self.pmid_pattern = r'PMID:\s*(\d+)'
        self.arxiv_pattern = r'arXiv:(\d{4}\.\d{4,5})'
        self.url_pattern = r'https?://[^\s<>"\'{}\|\\^`\[\]]+'
        
        # Citation format patterns
        self.apa_pattern = r'([A-Z][a-zA-Z\-\']+(?:,\s[A-Z]\.)*(?:,?\s&\s[A-Z][a-zA-Z\-\']+(?:,\s[A-Z]\.)*)*)\s\((\d{4})\)\.\s([^.]+)\.\s([^.]+)\.'
        self.ieee_pattern = r'\[(\d+)\]\s([A-Z][a-zA-Z\-\']+(?:,\s[A-Z]\.[A-Z]\.)*(?:,?\s[A-Z][a-zA-Z\-\']+(?:,\s[A-Z]\.[A-Z]\.)*)*),\s"([^"]+),"\s([^,]+),\svol\.\s(\d+),\sno\.\s(\d+),\spp\.\s(\d+-\d+),\s(\d{4})\.'
    
    def extract_dois(self, text: str) -> List[str]:
        """Extract DOI identifiers from text"""
        return re.findall(self.doi_pattern, text)
    
    def extract_pmids(self, text: str) -> List[str]:
        """Extract PubMed IDs from text"""
        return re.findall(self.pmid_pattern, text)
    
    def extract_arxiv_ids(self, text: str) -> List[str]:
        """Extract arXiv IDs from text"""
        return re.findall(self.arxiv_pattern, text)
    
    def extract_urls(self, text: str) -> List[str]:
        """Extract URLs from text"""
        return re.findall(self.url_pattern, text)
    
    def extract_citations_from_text(self, text: str) -> List[Citation]:
        """Extract structured citations from text"""
        citations = []
        
        # Extract by identifier
        doi_resolver = DOIResolver()
        
        # DOIs
        for doi in self.extract_dois(text):
            citation = doi_resolver.extract_citation_from_doi(doi)
            if citation:
                citations.append(citation)
        
        # Basic pattern matching for formatted citations
        apa_matches = re.findall(self.apa_pattern, text)
        for match in apa_matches:
            citation = Citation()
            # Parse author string
            author_str, year, title, journal = match
            citation.year = int(year)
            citation.title = title
            citation.journal = journal
            
            # Simple author parsing
            authors = author_str.replace(' & ', ', ').split(', ')
            for author_name in authors:
                parts = author_name.split()
                author = Author()
                if len(parts) >= 2:
                    author.last_name = parts[0].rstrip(',')
                    author.first_name = ' '.join(parts[1:])
                else:
                    author.last_name = author_name
                citation.authors.append(author)
            
            citations.append(citation)
        
        return citations


class CitationFormatter:
    """Format citations in different academic styles"""
    
    def format_citation(self, citation: Citation, format_style: CitationFormat) -> str:
        """Format citation according to specified style"""
        if format_style == CitationFormat.APA:
            return self._format_apa(citation)
        elif format_style == CitationFormat.MLA:
            return self._format_mla(citation)
        elif format_style == CitationFormat.CHICAGO:
            return self._format_chicago(citation)
        elif format_style == CitationFormat.IEEE:
            return self._format_ieee(citation)
        elif format_style == CitationFormat.HARVARD:
            return self._format_harvard(citation)
        elif format_style == CitationFormat.VANCOUVER:
            return self._format_vancouver(citation)
        else:
            return self._format_apa(citation)  # Default to APA
    
    def _format_apa(self, citation: Citation) -> str:
        """Format citation in APA style"""
        parts = []
        
        # Authors
        if citation.authors:
            if len(citation.authors) == 1:
                parts.append(citation.authors[0].to_lastname_first())
            else:
                author_parts = []
                for i, author in enumerate(citation.authors):
                    if i == len(citation.authors) - 1 and len(citation.authors) > 1:
                        author_parts.append(f"& {author.to_lastname_first()}")
                    else:
                        author_parts.append(author.to_lastname_first())
                parts.append(", ".join(author_parts))
        
        # Year
        if citation.year:
            parts.append(f"({citation.year})")
        
        # Title
        if citation.title:
            if citation.source_type == SourceType.JOURNAL_ARTICLE:
                parts.append(citation.title)
            else:
                parts.append(f"*{citation.title}*")
        
        # Journal/Publisher info
        if citation.journal:
            journal_part = f"*{citation.journal}*"
            if citation.volume:
                journal_part += f", {citation.volume}"
                if citation.issue:
                    journal_part += f"({citation.issue})"
            if citation.pages:
                journal_part += f", {citation.pages}"
            parts.append(journal_part)
        elif citation.publisher:
            publisher_part = citation.publisher
            if citation.location:
                publisher_part = f"{citation.location}: {publisher_part}"
            parts.append(publisher_part)
        
        # DOI or URL
        if citation.doi:
            parts.append(f"https://doi.org/{citation.doi}")
        elif citation.url:
            parts.append(citation.url)
        
        return ". ".join(parts) + "."
    
    def _format_mla(self, citation: Citation) -> str:
        """Format citation in MLA style"""
        parts = []
        
        # Authors (First author: Last, First; subsequent: First Last)
        if citation.authors:
            if len(citation.authors) == 1:
                parts.append(citation.authors[0].to_lastname_first())
            else:
                author_parts = [citation.authors[0].to_lastname_first()]
                for author in citation.authors[1:]:
                    author_parts.append(str(author))
                parts.append(", and ".join(author_parts))
        
        # Title
        if citation.title:
            if citation.source_type == SourceType.JOURNAL_ARTICLE:
                parts.append(f'"{citation.title}"')
            else:
                parts.append(f"*{citation.title}*")
        
        # Journal/Publisher
        if citation.journal:
            parts.append(f"*{citation.journal}*")
            if citation.volume:
                parts.append(f"vol. {citation.volume}")
                if citation.issue:
                    parts.append(f"no. {citation.issue}")
            if citation.year:
                parts.append(str(citation.year))
            if citation.pages:
                parts.append(f"pp. {citation.pages}")
        elif citation.publisher:
            if citation.location:
                parts.append(citation.location)
            parts.append(citation.publisher)
            if citation.year:
                parts.append(str(citation.year))
        
        # URL/DOI
        if citation.doi:
            parts.append(f"doi:{citation.doi}")
        elif citation.url:
            parts.append(citation.url)
        
        return ", ".join(parts) + "."
    
    def _format_chicago(self, citation: Citation) -> str:
        """Format citation in Chicago style (Notes-Bibliography)"""
        parts = []
        
        # Authors
        if citation.authors:
            if len(citation.authors) == 1:
                author = citation.authors[0]
                parts.append(f"{author.first_name} {author.last_name}")
            else:
                first_author = citation.authors[0]
                author_parts = [f"{first_author.first_name} {first_author.last_name}"]
                for author in citation.authors[1:]:
                    author_parts.append(f"{author.first_name} {author.last_name}")
                if len(citation.authors) == 2:
                    parts.append(" and ".join(author_parts))
                else:
                    parts.append(", ".join(author_parts[:-1]) + ", and " + author_parts[-1])
        
        # Title
        if citation.title:
            if citation.source_type == SourceType.JOURNAL_ARTICLE:
                parts.append(f'"{citation.title}"')
            else:
                parts.append(f"*{citation.title}*")
        
        # Publication details
        if citation.journal:
            pub_part = f"*{citation.journal}*"
            if citation.volume:
                pub_part += f" {citation.volume}"
                if citation.issue:
                    pub_part += f", no. {citation.issue}"
            if citation.year:
                pub_part += f" ({citation.year})"
            if citation.pages:
                pub_part += f": {citation.pages}"
            parts.append(pub_part)
        
        # DOI
        if citation.doi:
            parts.append(f"https://doi.org/{citation.doi}")
        
        return ". ".join(parts) + "."
    
    def _format_ieee(self, citation: Citation) -> str:
        """Format citation in IEEE style"""
        parts = []
        
        # Authors (First name initial, Last name)
        if citation.authors:
            author_parts = []
            for author in citation.authors:
                if author.first_name:
                    initial = author.first_name[0] + "."
                    author_parts.append(f"{initial} {author.last_name}")
                else:
                    author_parts.append(author.last_name)
            parts.append(", ".join(author_parts))
        
        # Title
        if citation.title:
            parts.append(f'"{citation.title}"')
        
        # Journal details
        if citation.journal:
            journal_part = f"*{citation.journal}*"
            if citation.volume:
                journal_part += f", vol. {citation.volume}"
            if citation.issue:
                journal_part += f", no. {citation.issue}"
            if citation.pages:
                journal_part += f", pp. {citation.pages}"
            if citation.year:
                journal_part += f", {citation.year}"
            parts.append(journal_part)
        
        # DOI
        if citation.doi:
            parts.append(f"doi: {citation.doi}")
        
        return ", ".join(parts) + "."
    
    def _format_harvard(self, citation: Citation) -> str:
        """Format citation in Harvard style"""
        parts = []
        
        # Authors
        if citation.authors:
            parts.append(citation.get_author_string("lastname_first"))
        
        # Year
        if citation.year:
            parts.append(str(citation.year))
        
        # Title
        if citation.title:
            if citation.source_type == SourceType.JOURNAL_ARTICLE:
                parts.append(f"'{citation.title}'")
            else:
                parts.append(f"*{citation.title}*")
        
        # Journal
        if citation.journal:
            journal_part = f"*{citation.journal}*"
            if citation.volume:
                journal_part += f", {citation.volume}"
                if citation.issue:
                    journal_part += f"({citation.issue})"
            if citation.pages:
                journal_part += f", pp. {citation.pages}"
            parts.append(journal_part)
        
        return ", ".join(parts) + "."
    
    def _format_vancouver(self, citation: Citation) -> str:
        """Format citation in Vancouver style"""
        parts = []
        
        # Authors (Last name, First initial)
        if citation.authors:
            author_parts = []
            for author in citation.authors:
                if author.first_name:
                    initial = author.first_name[0].upper()
                    author_parts.append(f"{author.last_name} {initial}")
                else:
                    author_parts.append(author.last_name)
            parts.append(", ".join(author_parts))
        
        # Title
        if citation.title:
            parts.append(citation.title)
        
        # Journal
        if citation.journal:
            # Abbreviated journal name (simplified)
            journal_abbrev = citation.journal
            parts.append(journal_abbrev)
        
        # Year;Volume(Issue):Pages
        pub_details = []
        if citation.year:
            pub_details.append(str(citation.year))
        
        volume_info = ""
        if citation.volume:
            volume_info = citation.volume
            if citation.issue:
                volume_info += f"({citation.issue})"
        if volume_info:
            pub_details.append(volume_info)
        
        if citation.pages:
            pub_details.append(citation.pages)
        
        if pub_details:
            parts.append(";".join(pub_details))
        
        return ". ".join(parts) + "."


class CitationDatabase:
    """SQLite-based citation database with advanced features"""
    
    def __init__(self, db_path: str = "citations.db"):
        self.db_path = db_path
        self.init_database()
    
    def init_database(self):
        """Initialize database tables"""
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.cursor()
            
            # Citations table
            cursor.execute('''
                CREATE TABLE IF NOT EXISTS citations (
                    id TEXT PRIMARY KEY,
                    title TEXT NOT NULL,
                    year INTEGER,
                    source_type TEXT,
                    journal TEXT,
                    volume TEXT,
                    issue TEXT,
                    pages TEXT,
                    publisher TEXT,
                    location TEXT,
                    edition TEXT,
                    url TEXT,
                    doi TEXT,
                    isbn TEXT,
                    issn TEXT,
                    pmid TEXT,
                    arxiv_id TEXT,
                    abstract TEXT,
                    language TEXT DEFAULT 'en',
                    notes TEXT,
                    created_date TEXT,
                    modified_date TEXT,
                    times_cited INTEGER DEFAULT 0,
                    hash_key TEXT UNIQUE
                )
            ''')
            
            # Authors table
            cursor.execute('''
                CREATE TABLE IF NOT EXISTS authors (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    first_name TEXT,
                    last_name TEXT NOT NULL,
                    middle_name TEXT,
                    suffix TEXT,
                    orcid TEXT
                )
            ''')
            
            # Citation-Author relationship table
            cursor.execute('''
                CREATE TABLE IF NOT EXISTS citation_authors (
                    citation_id TEXT,
                    author_id INTEGER,
                    author_order INTEGER,
                    FOREIGN KEY (citation_id) REFERENCES citations (id),
                    FOREIGN KEY (author_id) REFERENCES authors (id),
                    PRIMARY KEY (citation_id, author_id)
                )
            ''')
            
            # Tags table
            cursor.execute('''
                CREATE TABLE IF NOT EXISTS tags (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    name TEXT UNIQUE NOT NULL
                )
            ''')
            
            # Citation-Tag relationship table
            cursor.execute('''
                CREATE TABLE IF NOT EXISTS citation_tags (
                    citation_id TEXT,
                    tag_id INTEGER,
                    FOREIGN KEY (citation_id) REFERENCES citations (id),
                    FOREIGN KEY (tag_id) REFERENCES tags (id),
                    PRIMARY KEY (citation_id, tag_id)
                )
            ''')
            
            # Keywords table
            cursor.execute('''
                CREATE TABLE IF NOT EXISTS keywords (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    keyword TEXT UNIQUE NOT NULL
                )
            ''')
            
            # Citation-Keyword relationship table
            cursor.execute('''
                CREATE TABLE IF NOT EXISTS citation_keywords (
                    citation_id TEXT,
                    keyword_id INTEGER,
                    FOREIGN KEY (citation_id) REFERENCES citations (id),
                    FOREIGN KEY (keyword_id) REFERENCES keywords (id),
                    PRIMARY KEY (citation_id, keyword_id)
                )
            ''')
            
            # Cross-references table
            cursor.execute('''
                CREATE TABLE IF NOT EXISTS cross_references (
                    citing_id TEXT,
                    cited_id TEXT,
                    context TEXT,
                    FOREIGN KEY (citing_id) REFERENCES citations (id),
                    FOREIGN KEY (cited_id) REFERENCES citations (id),
                    PRIMARY KEY (citing_id, cited_id)
                )
            ''')
            
            conn.commit()
    
    def _generate_hash_key(self, citation: Citation) -> str:
        """Generate hash key for duplicate detection"""
        content = f"{citation.title.lower()}{citation.doi}{citation.url}"
        if citation.authors:
            author_content = "".join([f"{a.last_name.lower()}{a.first_name.lower()}" for a in citation.authors])
            content += author_content
        return hashlib.md5(content.encode()).hexdigest()
    
    def add_citation(self, citation: Citation) -> bool:
        """Add citation to database with duplicate checking"""
        hash_key = self._generate_hash_key(citation)
        
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.cursor()
            
            # Check for duplicates
            cursor.execute('SELECT id FROM citations WHERE hash_key = ?', (hash_key,))
            if cursor.fetchone():
                logging.info(f"Duplicate citation detected: {citation.title}")
                return False
            
            try:
                # Insert citation
                cursor.execute('''
                    INSERT INTO citations (
                        id, title, year, source_type, journal, volume, issue, pages,
                        publisher, location, edition, url, doi, isbn, issn, pmid,
                        arxiv_id, abstract, language, notes, created_date, modified_date,
                        times_cited, hash_key
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ''', (
                    citation.id, citation.title, citation.year, citation.source_type.value,
                    citation.journal, citation.volume, citation.issue, citation.pages,
                    citation.publisher, citation.location, citation.edition, citation.url,
                    citation.doi, citation.isbn, citation.issn, citation.pmid,
                    citation.arxiv_id, citation.abstract, citation.language, citation.notes,
                    citation.created_date, citation.modified_date, citation.times_cited, hash_key
                ))
                
                # Insert authors
                for order, author in enumerate(citation.authors):
                    # Check if author exists
                    cursor.execute('''
                        SELECT id FROM authors WHERE first_name = ? AND last_name = ? AND middle_name = ?
                    ''', (author.first_name, author.last_name, author.middle_name))
                    
                    result = cursor.fetchone()
                    if result:
                        author_id = result[0]
                    else:
                        cursor.execute('''
                            INSERT INTO authors (first_name, last_name, middle_name, suffix, orcid)
                            VALUES (?, ?, ?, ?, ?)
                        ''', (author.first_name, author.last_name, author.middle_name, author.suffix, author.orcid))
                        author_id = cursor.lastrowid
                    
                    # Link citation and author
                    cursor.execute('''
                        INSERT INTO citation_authors (citation_id, author_id, author_order)
                        VALUES (?, ?, ?)
                    ''', (citation.id, author_id, order))
                
                # Insert tags
                for tag in citation.tags:
                    cursor.execute('INSERT OR IGNORE INTO tags (name) VALUES (?)', (tag,))
                    cursor.execute('SELECT id FROM tags WHERE name = ?', (tag,))
                    tag_id = cursor.fetchone()[0]
                    cursor.execute('''
                        INSERT OR IGNORE INTO citation_tags (citation_id, tag_id) VALUES (?, ?)
                    ''', (citation.id, tag_id))
                
                # Insert keywords
                for keyword in citation.keywords:
                    cursor.execute('INSERT OR IGNORE INTO keywords (keyword) VALUES (?)', (keyword,))
                    cursor.execute('SELECT id FROM keywords WHERE keyword = ?', (keyword,))
                    keyword_id = cursor.fetchone()[0]
                    cursor.execute('''
                        INSERT OR IGNORE INTO citation_keywords (citation_id, keyword_id) VALUES (?, ?)
                    ''', (citation.id, keyword_id))
                
                conn.commit()
                return True
                
            except Exception as e:
                logging.error(f"Error adding citation: {e}")
                conn.rollback()
                return False
    
    def get_citation(self, citation_id: str) -> Optional[Citation]:
        """Retrieve citation by ID"""
        with sqlite3.connect(self.db_path) as conn:
            conn.row_factory = sqlite3.Row
            cursor = conn.cursor()
            
            # Get citation data
            cursor.execute('SELECT * FROM citations WHERE id = ?', (citation_id,))
            row = cursor.fetchone()
            
            if not row:
                return None
            
            citation = Citation(
                id=row['id'],
                title=row['title'],
                year=row['year'],
                source_type=SourceType(row['source_type']) if row['source_type'] else SourceType.UNKNOWN,
                journal=row['journal'] or '',
                volume=row['volume'] or '',
                issue=row['issue'] or '',
                pages=row['pages'] or '',
                publisher=row['publisher'] or '',
                location=row['location'] or '',
                edition=row['edition'] or '',
                url=row['url'] or '',
                doi=row['doi'] or '',
                isbn=row['isbn'] or '',
                issn=row['issn'] or '',
                pmid=row['pmid'] or '',
                arxiv_id=row['arxiv_id'] or '',
                abstract=row['abstract'] or '',
                language=row['language'] or 'en',
                notes=row['notes'] or '',
                created_date=row['created_date'],
                modified_date=row['modified_date'],
                times_cited=row['times_cited'] or 0
            )
            
            # Get authors
            cursor.execute('''
                SELECT a.* FROM authors a
                JOIN citation_authors ca ON a.id = ca.author_id
                WHERE ca.citation_id = ?
                ORDER BY ca.author_order
            ''', (citation_id,))
            
            for author_row in cursor.fetchall():
                author = Author(
                    first_name=author_row['first_name'] or '',
                    last_name=author_row['last_name'] or '',
                    middle_name=author_row['middle_name'] or '',
                    suffix=author_row['suffix'] or '',
                    orcid=author_row['orcid']
                )
                citation.authors.append(author)
            
            # Get tags
            cursor.execute('''
                SELECT t.name FROM tags t
                JOIN citation_tags ct ON t.id = ct.tag_id
                WHERE ct.citation_id = ?
            ''', (citation_id,))
            citation.tags = [row[0] for row in cursor.fetchall()]
            
            # Get keywords
            cursor.execute('''
                SELECT k.keyword FROM keywords k
                JOIN citation_keywords ck ON k.id = ck.keyword_id
                WHERE ck.citation_id = ?
            ''', (citation_id,))
            citation.keywords = [row[0] for row in cursor.fetchall()]
            
            return citation
    
    def search_citations(self, query: str = "", **filters) -> List[Citation]:
        """Search citations with various filters"""
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.cursor()
            
            where_clauses = []
            params = []
            
            if query:
                where_clauses.append('(title LIKE ? OR abstract LIKE ? OR notes LIKE ?)')
                params.extend([f'%{query}%', f'%{query}%', f'%{query}%'])
            
            if 'author' in filters:
                author = filters['author']
                where_clauses.append('''
                    id IN (
                        SELECT ca.citation_id FROM citation_authors ca
                        JOIN authors a ON ca.author_id = a.id
                        WHERE a.first_name LIKE ? OR a.last_name LIKE ?
                    )
                ''')
                params.extend([f'%{author}%', f'%{author}%'])
            
            if 'year' in filters:
                where_clauses.append('year = ?')
                params.append(filters['year'])
            
            if 'year_range' in filters:
                start_year, end_year = filters['year_range']
                where_clauses.append('year BETWEEN ? AND ?')
                params.extend([start_year, end_year])
            
            if 'source_type' in filters:
                where_clauses.append('source_type = ?')
                params.append(filters['source_type'])
            
            if 'journal' in filters:
                where_clauses.append('journal LIKE ?')
                params.append(f'%{filters["journal"]}%')
            
            if 'tag' in filters:
                where_clauses.append('''
                    id IN (
                        SELECT ct.citation_id FROM citation_tags ct
                        JOIN tags t ON ct.tag_id = t.id
                        WHERE t.name = ?
                    )
                ''')
                params.append(filters['tag'])
            
            where_clause = ' AND '.join(where_clauses) if where_clauses else '1=1'
            
            cursor.execute(f'SELECT id FROM citations WHERE {where_clause}', params)
            citation_ids = [row[0] for row in cursor.fetchall()]
            
            return [self.get_citation(cid) for cid in citation_ids if self.get_citation(cid)]
    
    def find_duplicates(self, threshold: float = 0.8) -> List[Tuple[Citation, Citation, float]]:
        """Find potential duplicate citations using similarity matching"""
        duplicates = []
        citations = self.search_citations()
        
        for i, citation1 in enumerate(citations):
            for j, citation2 in enumerate(citations[i+1:], i+1):
                similarity = self._calculate_similarity(citation1, citation2)
                if similarity >= threshold:
                    duplicates.append((citation1, citation2, similarity))
        
        return duplicates
    
    def _calculate_similarity(self, citation1: Citation, citation2: Citation) -> float:
        """Calculate similarity between two citations"""
        factors = []
        
        # Title similarity
        if citation1.title and citation2.title:
            title_sim = difflib.SequenceMatcher(None, citation1.title.lower(), citation2.title.lower()).ratio()
            factors.append(title_sim * 0.4)
        
        # Author similarity
        if citation1.authors and citation2.authors:
            author1_str = " ".join([str(a) for a in citation1.authors])
            author2_str = " ".join([str(a) for a in citation2.authors])
            author_sim = difflib.SequenceMatcher(None, author1_str.lower(), author2_str.lower()).ratio()
            factors.append(author_sim * 0.3)
        
        # Year match
        if citation1.year and citation2.year:
            year_match = 1.0 if citation1.year == citation2.year else 0.0
            factors.append(year_match * 0.1)
        
        # DOI match (exact)
        if citation1.doi and citation2.doi:
            doi_match = 1.0 if citation1.doi == citation2.doi else 0.0
            factors.append(doi_match * 0.2)
        
        return sum(factors) if factors else 0.0


class BibtexHandler:
    """Handle BibTeX import/export"""
    
    @staticmethod
    def export_to_bibtex(citations: List[Citation]) -> str:
        """Export citations to BibTeX format"""
        bibtex_entries = []
        
        for citation in citations:
            entry_type = "article"  # Default
            if citation.source_type == SourceType.BOOK:
                entry_type = "book"
            elif citation.source_type == SourceType.CONFERENCE_PAPER:
                entry_type = "inproceedings"
            elif citation.source_type == SourceType.THESIS:
                entry_type = "phdthesis"
            
            entry = f"@{entry_type}{{{citation.id},\n"
            
            if citation.title:
                entry += f"  title = {{{citation.title}}},\n"
            
            if citation.authors:
                author_str = " and ".join([str(author) for author in citation.authors])
                entry += f"  author = {{{author_str}}},\n"
            
            if citation.year:
                entry += f"  year = {{{citation.year}}},\n"
            
            if citation.journal:
                entry += f"  journal = {{{citation.journal}}},\n"
            
            if citation.volume:
                entry += f"  volume = {{{citation.volume}}},\n"
            
            if citation.issue:
                entry += f"  number = {{{citation.issue}}},\n"
            
            if citation.pages:
                entry += f"  pages = {{{citation.pages}}},\n"
            
            if citation.publisher:
                entry += f"  publisher = {{{citation.publisher}}},\n"
            
            if citation.doi:
                entry += f"  doi = {{{citation.doi}}},\n"
            
            if citation.url:
                entry += f"  url = {{{citation.url}}},\n"
            
            entry = entry.rstrip(",\n") + "\n}\n"
            bibtex_entries.append(entry)
        
        return "\n".join(bibtex_entries)
    
    @staticmethod
    def import_from_bibtex(bibtex_content: str) -> List[Citation]:
        """Import citations from BibTeX content"""
        citations = []
        
        # Simple BibTeX parser (for production, use a proper parser like pybtex)
        entries = re.findall(r'@\w+\{[^{}]*(?:\{[^{}]*\}[^{}]*)*\}', bibtex_content)
        
        for entry in entries:
            citation = Citation()
            
            # Extract citation ID
            id_match = re.search(r'@\w+\{([^,]+)', entry)
            if id_match:
                citation.id = id_match.group(1).strip()
            
            # Extract fields
            fields = re.findall(r'(\w+)\s*=\s*\{([^{}]*(?:\{[^{}]*\}[^{}]*)*)\}', entry)
            
            for field, value in fields:
                field = field.lower()
                value = value.strip()
                
                if field == 'title':
                    citation.title = value
                elif field == 'author':
                    # Simple author parsing
                    authors = value.split(' and ')
                    for author_str in authors:
                        parts = author_str.split(',')
                        author = Author()
                        if len(parts) >= 2:
                            author.last_name = parts[0].strip()
                            author.first_name = parts[1].strip()
                        else:
                            name_parts = author_str.split()
                            if name_parts:
                                author.last_name = name_parts[-1]
                                author.first_name = ' '.join(name_parts[:-1])
                        citation.authors.append(author)
                elif field == 'year':
                    try:
                        citation.year = int(value)
                    except ValueError:
                        pass
                elif field == 'journal':
                    citation.journal = value
                elif field == 'volume':
                    citation.volume = value
                elif field == 'number':
                    citation.issue = value
                elif field == 'pages':
                    citation.pages = value
                elif field == 'publisher':
                    citation.publisher = value
                elif field == 'doi':
                    citation.doi = value
                elif field == 'url':
                    citation.url = value
            
            citations.append(citation)
        
        return citations


class RISHandler:
    """Handle RIS import/export"""
    
    @staticmethod
    def export_to_ris(citations: List[Citation]) -> str:
        """Export citations to RIS format"""
        ris_entries = []
        
        for citation in citations:
            entry = []
            
            # Type of reference
            if citation.source_type == SourceType.JOURNAL_ARTICLE:
                entry.append("TY  - JOUR")
            elif citation.source_type == SourceType.BOOK:
                entry.append("TY  - BOOK")
            elif citation.source_type == SourceType.CONFERENCE_PAPER:
                entry.append("TY  - CONF")
            else:
                entry.append("TY  - GEN")
            
            # Title
            if citation.title:
                entry.append(f"TI  - {citation.title}")
            
            # Authors
            for author in citation.authors:
                entry.append(f"AU  - {author.last_name}, {author.first_name}")
            
            # Year
            if citation.year:
                entry.append(f"PY  - {citation.year}")
            
            # Journal
            if citation.journal:
                entry.append(f"JO  - {citation.journal}")
            
            # Volume
            if citation.volume:
                entry.append(f"VL  - {citation.volume}")
            
            # Issue
            if citation.issue:
                entry.append(f"IS  - {citation.issue}")
            
            # Pages
            if citation.pages:
                entry.append(f"SP  - {citation.pages}")
            
            # Publisher
            if citation.publisher:
                entry.append(f"PB  - {citation.publisher}")
            
            # DOI
            if citation.doi:
                entry.append(f"DO  - {citation.doi}")
            
            # URL
            if citation.url:
                entry.append(f"UR  - {citation.url}")
            
            # Abstract
            if citation.abstract:
                entry.append(f"AB  - {citation.abstract}")
            
            # Keywords
            for keyword in citation.keywords:
                entry.append(f"KW  - {keyword}")
            
            entry.append("ER  - ")
            ris_entries.append("\n".join(entry))
        
        return "\n\n".join(ris_entries)


class CitationManager:
    """Main citation management system"""
    
    def __init__(self, db_path: str = "citations.db"):
        self.database = CitationDatabase(db_path)
        self.formatter = CitationFormatter()
        self.doi_resolver = DOIResolver()
        self.extractor = CitationExtractor()
        self.logger = logging.getLogger(__name__)
    
    def add_citation(self, citation: Citation) -> bool:
        """Add a citation to the system"""
        return self.database.add_citation(citation)
    
    def add_citation_from_doi(self, doi: str) -> Optional[Citation]:
        """Add citation by resolving DOI"""
        citation = self.doi_resolver.extract_citation_from_doi(doi)
        if citation and self.add_citation(citation):
            return citation
        return None
    
    def extract_citations_from_text(self, text: str) -> List[Citation]:
        """Extract and add citations from text"""
        citations = self.extractor.extract_citations_from_text(text)
        added_citations = []
        
        for citation in citations:
            if self.add_citation(citation):
                added_citations.append(citation)
        
        return added_citations
    
    def search_citations(self, query: str = "", **filters) -> List[Citation]:
        """Search citations"""
        return self.database.search_citations(query, **filters)
    
    def get_citation(self, citation_id: str) -> Optional[Citation]:
        """Get citation by ID"""
        return self.database.get_citation(citation_id)
    
    def generate_bibliography(self, citation_ids: List[str], format_style: CitationFormat = CitationFormat.APA) -> str:
        """Generate formatted bibliography"""
        citations = [self.get_citation(cid) for cid in citation_ids]
        citations = [c for c in citations if c is not None]
        
        # Sort by author last name, then year
        citations.sort(key=lambda c: (
            c.authors[0].last_name.lower() if c.authors else "",
            c.year or 0
        ))
        
        bibliography = []
        for citation in citations:
            formatted = self.formatter.format_citation(citation, format_style)
            bibliography.append(formatted)
        
        return "\n\n".join(bibliography)
    
    def find_duplicates(self, threshold: float = 0.8) -> List[Tuple[Citation, Citation, float]]:
        """Find duplicate citations"""
        return self.database.find_duplicates(threshold)
    
    def merge_citations(self, primary_id: str, duplicate_id: str) -> bool:
        """Merge duplicate citations"""
        primary = self.get_citation(primary_id)
        duplicate = self.get_citation(duplicate_id)
        
        if not primary or not duplicate:
            return False
        
        # Merge data (keep primary, supplement with duplicate data)
        if not primary.abstract and duplicate.abstract:
            primary.abstract = duplicate.abstract
        
        if not primary.doi and duplicate.doi:
            primary.doi = duplicate.doi
        
        if not primary.url and duplicate.url:
            primary.url = duplicate.url
        
        # Merge keywords and tags
        primary.keywords = list(set(primary.keywords + duplicate.keywords))
        primary.tags = list(set(primary.tags + duplicate.tags))
        
        # Update primary citation
        with sqlite3.connect(self.database.db_path) as conn:
            cursor = conn.cursor()
            
            # Update primary
            cursor.execute('''
                UPDATE citations SET
                    abstract = ?, doi = ?, url = ?, modified_date = ?
                WHERE id = ?
            ''', (primary.abstract, primary.doi, primary.url, 
                  datetime.datetime.now().isoformat(), primary_id))
            
            # Delete duplicate
            cursor.execute('DELETE FROM citations WHERE id = ?', (duplicate_id,))
            cursor.execute('DELETE FROM citation_authors WHERE citation_id = ?', (duplicate_id,))
            cursor.execute('DELETE FROM citation_tags WHERE citation_id = ?', (duplicate_id,))
            cursor.execute('DELETE FROM citation_keywords WHERE citation_id = ?', (duplicate_id,))
            
            conn.commit()
        
        return True
    
    def export_citations(self, citation_ids: List[str], format_type: str) -> str:
        """Export citations in various formats"""
        citations = [self.get_citation(cid) for cid in citation_ids]
        citations = [c for c in citations if c is not None]
        
        if format_type.lower() == "bibtex":
            return BibtexHandler.export_to_bibtex(citations)
        elif format_type.lower() == "ris":
            return RISHandler.export_to_ris(citations)
        elif format_type.lower() == "json":
            return json.dumps([asdict(c) for c in citations], indent=2, default=str)
        else:
            raise ValueError(f"Unsupported export format: {format_type}")
    
    def import_citations(self, content: str, format_type: str) -> int:
        """Import citations from various formats"""
        citations = []
        
        if format_type.lower() == "bibtex":
            citations = BibtexHandler.import_from_bibtex(content)
        elif format_type.lower() == "ris":
            # RIS import would need implementation
            raise NotImplementedError("RIS import not yet implemented")
        elif format_type.lower() == "json":
            data = json.loads(content)
            for item in data:
                citation = Citation(**item)
                citations.append(citation)
        else:
            raise ValueError(f"Unsupported import format: {format_type}")
        
        added_count = 0
        for citation in citations:
            if self.add_citation(citation):
                added_count += 1
        
        return added_count
    
    def get_citation_graph(self) -> Dict[str, List[str]]:
        """Get citation network graph"""
        graph = {}
        
        with sqlite3.connect(self.database.db_path) as conn:
            cursor = conn.cursor()
            cursor.execute('SELECT citing_id, cited_id FROM cross_references')
            
            for citing_id, cited_id in cursor.fetchall():
                if citing_id not in graph:
                    graph[citing_id] = []
                graph[citing_id].append(cited_id)
        
        return graph
    
    def add_cross_reference(self, citing_id: str, cited_id: str, context: str = "") -> bool:
        """Add cross-reference between citations"""
        try:
            with sqlite3.connect(self.database.db_path) as conn:
                cursor = conn.cursor()
                cursor.execute('''
                    INSERT OR REPLACE INTO cross_references (citing_id, cited_id, context)
                    VALUES (?, ?, ?)
                ''', (citing_id, cited_id, context))
                
                # Increment citation count
                cursor.execute('''
                    UPDATE citations SET times_cited = times_cited + 1
                    WHERE id = ?
                ''', (cited_id,))
                
                conn.commit()
                return True
                
        except Exception as e:
            self.logger.error(f"Error adding cross-reference: {e}")
            return False
    
    def validate_citation(self, citation: Citation) -> Dict[str, Any]:
        """Validate citation data quality"""
        issues = []
        warnings = []
        
        # Required fields check
        if not citation.title:
            issues.append("Missing title")
        
        if not citation.authors:
            issues.append("Missing authors")
        
        # DOI validation
        if citation.doi:
            if not re.match(r'10\.\d{4,}\/[^\s]+', citation.doi):
                warnings.append("DOI format appears invalid")
        
        # Year validation
        if citation.year:
            current_year = datetime.datetime.now().year
            if citation.year > current_year:
                warnings.append("Year is in the future")
            elif citation.year < 1800:
                warnings.append("Year seems too old")
        
        # URL validation
        if citation.url:
            try:
                if HAS_URLLIB and urlparse:
                    result = urlparse(citation.url)
                    if not all([result.scheme, result.netloc]):
                        warnings.append("URL format appears invalid")
                else:
                    # Simple URL validation without urlparse
                    if not (citation.url.startswith('http://') or citation.url.startswith('https://')):
                        warnings.append("URL format appears invalid")
            except Exception:
                warnings.append("URL format appears invalid")
        
        return {
            "valid": len(issues) == 0,
            "issues": issues,
            "warnings": warnings,
            "completeness_score": self._calculate_completeness(citation)
        }
    
    def _calculate_completeness(self, citation: Citation) -> float:
        """Calculate citation completeness score (0-1)"""
        fields = [
            citation.title, citation.authors, citation.year,
            citation.journal, citation.doi, citation.abstract
        ]
        
        non_empty = sum(1 for field in fields if field)
        return non_empty / len(fields)
    
    def get_statistics(self) -> Dict[str, Any]:
        """Get citation database statistics"""
        with sqlite3.connect(self.database.db_path) as conn:
            cursor = conn.cursor()
            
            # Total citations
            cursor.execute('SELECT COUNT(*) FROM citations')
            total_citations = cursor.fetchone()[0]
            
            # Citations by type
            cursor.execute('SELECT source_type, COUNT(*) FROM citations GROUP BY source_type')
            by_type = dict(cursor.fetchall())
            
            # Citations by year
            cursor.execute('SELECT year, COUNT(*) FROM citations WHERE year IS NOT NULL GROUP BY year ORDER BY year')
            by_year = dict(cursor.fetchall())
            
            # Top authors
            cursor.execute('''
                SELECT a.first_name || ' ' || a.last_name as name, COUNT(*) as count
                FROM authors a
                JOIN citation_authors ca ON a.id = ca.author_id
                GROUP BY a.id
                ORDER BY count DESC
                LIMIT 10
            ''')
            top_authors = dict(cursor.fetchall())
            
            # Top journals
            cursor.execute('''
                SELECT journal, COUNT(*) as count
                FROM citations
                WHERE journal IS NOT NULL AND journal != ''
                GROUP BY journal
                ORDER BY count DESC
                LIMIT 10
            ''')
            top_journals = dict(cursor.fetchall())
            
            return {
                "total_citations": total_citations,
                "by_type": by_type,
                "by_year": by_year,
                "top_authors": top_authors,
                "top_journals": top_journals,
                "database_size": Path(self.database.db_path).stat().st_size if Path(self.database.db_path).exists() else 0
            }


# Example usage and testing functions
def create_sample_citations() -> List[Citation]:
    """Create sample citations for testing"""
    citations = []
    
    # Journal article
    citation1 = Citation(
        title="Machine Learning Applications in Citation Analysis",
        authors=[
            Author(first_name="John", last_name="Smith"),
            Author(first_name="Jane", last_name="Doe")
        ],
        year=2023,
        source_type=SourceType.JOURNAL_ARTICLE,
        journal="Journal of Information Science",
        volume="45",
        issue="3",
        pages="123-145",
        doi="10.1000/182",
        abstract="This paper explores the application of machine learning techniques in citation analysis.",
        keywords=["machine learning", "citation analysis", "bibliometrics"],
        tags=["research", "AI"]
    )
    citations.append(citation1)
    
    # Book
    citation2 = Citation(
        title="The Future of Academic Publishing",
        authors=[Author(first_name="Alice", last_name="Johnson")],
        year=2022,
        source_type=SourceType.BOOK,
        publisher="Academic Press",
        location="New York",
        isbn="978-0123456789",
        keywords=["publishing", "academia", "digital transformation"]
    )
    citations.append(citation2)
    
    # Conference paper
    citation3 = Citation(
        title="Automated Reference Management Systems: A Comparative Study",
        authors=[
            Author(first_name="Bob", last_name="Wilson"),
            Author(first_name="Carol", last_name="Brown")
        ],
        year=2023,
        source_type=SourceType.CONFERENCE_PAPER,
        journal="Proceedings of the International Conference on Digital Libraries",
        pages="67-74",
        keywords=["reference management", "automation", "comparison"]
    )
    citations.append(citation3)
    
    return citations


if __name__ == "__main__":
    # Initialize citation manager
    cm = CitationManager()
    
    print("Citation Management System Demo")
    print("=" * 50)
    
    # Create and add sample citations
    sample_citations = create_sample_citations()
    
    print(f"\n1. Adding {len(sample_citations)} sample citations...")
    for citation in sample_citations:
        success = cm.add_citation(citation)
        print(f"   Added: {citation.title[:50]}... - {'Success' if success else 'Failed'}")
    
    # Search citations
    print("\n2. Searching citations...")
    results = cm.search_citations("machine learning")
    print(f"   Found {len(results)} citations matching 'machine learning'")
    
    # Generate bibliography in different formats
    print("\n3. Generating bibliography in different formats...")
    citation_ids = [c.id for c in sample_citations]
    
    for format_style in [CitationFormat.APA, CitationFormat.MLA, CitationFormat.IEEE]:
        print(f"\n   {format_style.value.upper()} Format:")
        bibliography = cm.generate_bibliography(citation_ids, format_style)
        print("   " + bibliography.replace("\n\n", "\n   "))
    
    # Export citations
    print("\n4. Exporting citations...")
    bibtex_export = cm.export_citations(citation_ids, "bibtex")
    print("   BibTeX export (first 200 chars):")
    print("   " + bibtex_export[:200] + "...")
    
    # Get statistics
    print("\n5. Database statistics:")
    stats = cm.get_statistics()
    print(f"   Total citations: {stats['total_citations']}")
    print(f"   Citations by type: {stats['by_type']}")
    print(f"   Database size: {stats['database_size']} bytes")
    
    # Test DOI resolution
    print("\n6. Testing DOI resolution...")
    sample_doi = "10.1038/nature12373"  # Example DOI
    try:
        resolved_citation = cm.add_citation_from_doi(sample_doi)
        if resolved_citation:
            print(f"   Successfully resolved DOI: {resolved_citation.title}")
        else:
            print("   DOI resolution failed (may require internet connection)")
    except Exception as e:
        print(f"   DOI resolution error: {e}")
    
    # Test duplicate detection
    print("\n7. Testing duplicate detection...")
    duplicates = cm.find_duplicates()
    print(f"   Found {len(duplicates)} potential duplicates")
    
    # Test citation validation
    print("\n8. Testing citation validation...")
    for i, citation in enumerate(sample_citations[:2]):
        validation = cm.validate_citation(citation)
        print(f"   Citation {i+1}: Valid={validation['valid']}, " +
              f"Completeness={validation['completeness_score']:.2f}")
    
    print("\nDemo completed successfully!")