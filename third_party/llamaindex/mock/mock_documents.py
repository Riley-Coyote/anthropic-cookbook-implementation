"""
Mock document implementations for testing and development.
"""

import hashlib
from typing import Any, Dict, List, Optional, Union
from pathlib import Path


class MockDocument:
    """
    Mock document class that mimics LlamaIndex's Document.
    
    This provides the basic functionality of a document object
    without requiring the actual LlamaIndex library.
    """
    
    def __init__(self, text: str, metadata: Optional[Dict[str, Any]] = None,
                 id_: Optional[str] = None):
        """
        Initialize mock document.
        
        Args:
            text: Document text content
            metadata: Optional metadata dictionary
            id_: Optional document ID
        """
        self.text = text
        self.metadata = metadata or {}
        
        # Generate ID if not provided
        if id_ is None:
            # Create hash-based ID for consistency
            self.id_ = hashlib.md5(text.encode('utf-8')).hexdigest()[:16]
        else:
            self.id_ = id_
        
        # Additional attributes that might be expected
        self.doc_id = self.id_
        self.node_id = self.id_
    
    def get_content(self, metadata_mode: str = "all") -> str:
        """
        Get document content with optional metadata.
        
        Args:
            metadata_mode: How to include metadata ("all", "none", etc.)
            
        Returns:
            Document content string
        """
        if metadata_mode == "none":
            return self.text
        elif metadata_mode == "all" and self.metadata:
            metadata_str = ", ".join(f"{k}: {v}" for k, v in self.metadata.items())
            return f"{self.text}\n\nMetadata: {metadata_str}"
        else:
            return self.text
    
    def get_text(self) -> str:
        """Get the text content."""
        return self.text
    
    def get_metadata_str(self) -> str:
        """Get metadata as string."""
        if not self.metadata:
            return ""
        
        return ", ".join(f"{k}: {v}" for k, v in self.metadata.items())
    
    def set_content(self, text: str):
        """Set the document content."""
        self.text = text
        # Update ID to reflect new content
        self.id_ = hashlib.md5(text.encode('utf-8')).hexdigest()[:16]
        self.doc_id = self.id_
        self.node_id = self.id_
    
    def copy(self) -> 'MockDocument':
        """Create a copy of the document."""
        return MockDocument(
            text=self.text,
            metadata=self.metadata.copy(),
            id_=self.id_
        )
    
    def __str__(self) -> str:
        return self.text
    
    def __repr__(self) -> str:
        text_preview = self.text[:50] + "..." if len(self.text) > 50 else self.text
        return f"MockDocument(id='{self.id_}', text='{text_preview}')"
    
    def __len__(self) -> int:
        return len(self.text)
    
    def __eq__(self, other) -> bool:
        if not isinstance(other, MockDocument):
            return False
        return self.id_ == other.id_ and self.text == other.text
    
    def __hash__(self) -> int:
        return hash((self.id_, self.text))


class MockSimpleDirectoryReader:
    """
    Mock directory reader that mimics LlamaIndex's SimpleDirectoryReader.
    
    This allows loading documents from files or creating mock documents
    for testing purposes.
    """
    
    def __init__(self, input_dir: Optional[str] = None, 
                 input_files: Optional[List[str]] = None,
                 recursive: bool = True,
                 required_exts: Optional[List[str]] = None,
                 file_extractor: Optional[Dict[str, Any]] = None,
                 num_files_limit: Optional[int] = None,
                 file_metadata: Optional[Callable] = None):
        """
        Initialize mock directory reader.
        
        Args:
            input_dir: Directory to read from
            input_files: Specific files to read
            recursive: Whether to read recursively
            required_exts: Required file extensions
            file_extractor: File extraction configuration
            num_files_limit: Maximum number of files to read
            file_metadata: Function to extract metadata from files
        """
        self.input_dir = input_dir
        self.input_files = input_files or []
        self.recursive = recursive
        self.required_exts = required_exts or ['.txt', '.md', '.py', '.json']
        self.file_extractor = file_extractor
        self.num_files_limit = num_files_limit
        self.file_metadata = file_metadata
    
    def load_data(self, show_progress: bool = False) -> List[MockDocument]:
        """
        Load documents from specified sources.
        
        Args:
            show_progress: Whether to show progress (ignored in mock)
            
        Returns:
            List of MockDocument objects
        """
        documents = []
        
        # Load from specific files
        if self.input_files:
            for file_path in self.input_files:
                doc = self._load_file(file_path)
                if doc:
                    documents.append(doc)
        
        # Load from directory
        elif self.input_dir:
            documents.extend(self._load_directory(self.input_dir))
        
        # Apply file limit if specified
        if self.num_files_limit and len(documents) > self.num_files_limit:
            documents = documents[:self.num_files_limit]
        
        # If no files found or specified, create sample documents
        if not documents:
            documents = self._create_sample_documents()
        
        return documents
    
    def _load_file(self, file_path: str) -> Optional[MockDocument]:
        """Load a single file."""
        path = Path(file_path)
        
        if not path.exists():
            print(f"Warning: File {file_path} does not exist. Creating mock document.")
            return self._create_mock_document_for_file(file_path)
        
        # Check file extension
        if self.required_exts and path.suffix not in self.required_exts:
            return None
        
        try:
            # Read file content
            with open(path, 'r', encoding='utf-8', errors='ignore') as f:
                text = f.read()
            
            # Create metadata
            metadata = {
                'file_path': str(path),
                'file_name': path.name,
                'file_extension': path.suffix,
                'file_size': path.stat().st_size
            }
            
            # Add custom metadata if function provided
            if self.file_metadata:
                try:
                    custom_metadata = self.file_metadata(str(path))
                    if isinstance(custom_metadata, dict):
                        metadata.update(custom_metadata)
                except Exception as e:
                    print(f"Warning: Error extracting metadata from {path}: {e}")
            
            return MockDocument(text=text, metadata=metadata)
        
        except Exception as e:
            print(f"Error loading file {file_path}: {e}")
            return self._create_mock_document_for_file(file_path)
    
    def _load_directory(self, directory: str) -> List[MockDocument]:
        """Load all files from a directory."""
        documents = []
        dir_path = Path(directory)
        
        if not dir_path.exists():
            print(f"Warning: Directory {directory} does not exist. Creating mock documents.")
            return self._create_sample_documents()
        
        # Get file pattern
        if self.recursive:
            pattern = "**/*"
        else:
            pattern = "*"
        
        files_loaded = 0
        for file_path in dir_path.glob(pattern):
            if file_path.is_file():
                # Check extension
                if self.required_exts and file_path.suffix not in self.required_exts:
                    continue
                
                doc = self._load_file(str(file_path))
                if doc:
                    documents.append(doc)
                    files_loaded += 1
                
                # Check file limit
                if self.num_files_limit and files_loaded >= self.num_files_limit:
                    break
        
        return documents
    
    def _create_mock_document_for_file(self, file_path: str) -> MockDocument:
        """Create a mock document for a file that doesn't exist."""
        path = Path(file_path)
        
        # Generate content based on file name/type
        if 'paul_graham' in str(path).lower():
            text = self._get_paul_graham_sample()
        elif any(company in str(path).lower() for company in ['uber', 'lyft']):
            text = self._get_financial_sample(str(path))
        elif 'city' in str(path).lower() or any(city in str(path).lower() 
                                               for city in ['toronto', 'seattle', 'chicago', 'boston', 'houston']):
            text = self._get_city_sample(str(path))
        else:
            text = f"Mock content for {path.name}. This is a sample document created for testing purposes."
        
        metadata = {
            'file_path': str(path),
            'file_name': path.name,
            'file_extension': path.suffix,
            'source': 'mock_generated'
        }
        
        return MockDocument(text=text, metadata=metadata)
    
    def _create_sample_documents(self) -> List[MockDocument]:
        """Create sample documents for testing."""
        samples = [
            {
                'text': self._get_paul_graham_sample(),
                'metadata': {'source': 'paul_graham_essay', 'type': 'essay'}
            },
            {
                'text': self._get_financial_sample('uber'),
                'metadata': {'source': 'uber_financial', 'type': 'financial'}
            },
            {
                'text': self._get_financial_sample('lyft'),
                'metadata': {'source': 'lyft_financial', 'type': 'financial'}
            },
            {
                'text': self._get_city_sample('toronto'),
                'metadata': {'source': 'toronto_info', 'type': 'encyclopedia'}
            }
        ]
        
        return [MockDocument(text=sample['text'], metadata=sample['metadata']) 
                for sample in samples]
    
    def _get_paul_graham_sample(self) -> str:
        """Get Paul Graham essay sample text."""
        return """What I Worked On

Before college the two main things I worked on, outside of school, were writing and programming. I didn't write essays. I wrote what beginning writers were supposed to write then, and probably still are: short stories. My stories were awful. They had hardly any plot, just characters with strong feelings, which I imagined made them deep.

The first programs I tried writing were on the IBM 1401 that our school district used for what was then called "data processing." This was in 9th grade, so I was 13 or 14. The school district's 1401 happened to be in the basement of our junior high school, and my friend Rich Draves and I got permission to use it. It was like a mini-mainframe. It had a card reader and a line printer. You typed programs on punch cards, then read them into the computer and executed them. I was puzzled by the 1401. I couldn't figure out what to do with it. And in retrospect there's not much I could have done with it. The only form of input to programs was data stored on punched cards, and I didn't have any data stored on punched cards. The only other option was to do things like calculate sines and cosines and print them out. I wrote a few programs that did that."""
    
    def _get_financial_sample(self, company: str) -> str:
        """Get financial data sample text."""
        if 'uber' in company.lower():
            return """Uber Technologies Inc. Financial Overview 2021

Revenue Growth: Uber's revenue grew by $8.5 billion, or 57%, from $14.1 billion in 2020 to $22.6 billion in 2021. This significant growth was driven by recovery in mobility demand as COVID-19 restrictions eased worldwide, expansion of food delivery services through Uber Eats, and continued growth in international markets.

Business Segments: Uber operates three main business segments: Mobility (ridesharing), Delivery (food delivery), and Freight (logistics). The Mobility segment includes ridesharing services in over 70 countries. The Delivery segment has seen explosive growth, particularly during the pandemic. The Freight segment connects shippers with carriers.

Financial Performance: Despite strong revenue growth, Uber continued to invest heavily in driver incentives, market expansion, and technology development. The company's diversified portfolio helped it weather the pandemic's impact on traditional ridesharing while capitalizing on increased demand for delivery services."""
        
        else:  # lyft
            return """Lyft Inc. Financial Overview 2021

Revenue Growth: Lyft's revenue increased by $843.6 million, or 36%, in 2021 compared to 2020, growing from $2.4 billion to $3.2 billion. This growth was primarily driven by a significant increase in the number of Active Riders in 2021 as vaccines became more widely distributed and more communities reopened.

Market Focus: Unlike its larger competitor, Lyft focuses primarily on the North American ridesharing market. The company has built a strong brand around community and driver experience, positioning itself as a more socially conscious alternative in the ridesharing space.

Recovery Strategy: Lyft's 2021 performance demonstrated the company's resilience and ability to recover from the pandemic's impact. The revenue growth was partially offset by increased driver incentives recorded as a reduction to revenue, reflecting the competitive landscape for driver acquisition."""
    
    def _get_city_sample(self, city: str) -> str:
        """Get city information sample text."""
        if 'toronto' in city.lower():
            return """Toronto

Toronto is the capital city of the Canadian province of Ontario. With a recorded population of 2,794,356 in 2021, it is the most populous city in Canada and the fourth-most populous city in North America. The city is the anchor of the Golden Horseshoe, an urban agglomeration of 9,765,188 people (as of 2021) surrounding the western end of Lake Ontario, while the Greater Toronto Area proper had a 2021 population of 6,712,341.

Toronto is an international centre of business, finance, arts, sports and culture, and is recognized as one of the most multicultural and cosmopolitan cities in the world. Indigenous peoples have travelled through and inhabited the Toronto area for more than 10,000 years. After the broadly disputed Toronto Purchase, when the Mississauga surrendered the area to the British Crown, the British established the town of York in 1793 and later designated it as the capital of Upper Canada."""
        
        elif 'seattle' in city.lower():
            return """Seattle

Seattle is a seaport city on the West Coast of the United States. It is the seat of King County, Washington. With a 2020 population of 737,015, it is the largest city in both the state of Washington and the Pacific Northwest region of North America. The Seattle metropolitan area's population is 4.02 million, making it the 15th-largest in the United States.

Seattle is the birthplace of grunge music and has a reputation for coffee culture and the technology industry. Major companies like Microsoft, Amazon, and Starbucks were founded in the Seattle area. The city is known for its vibrant music scene, outdoor recreation opportunities, and distinctive landmarks like the Space Needle."""
        
        else:  # generic city
            return f"""{city.title()}

{city.title()} is a major city with a rich history and diverse population. The city serves as an important economic and cultural center, contributing significantly to its region's development. Known for its distinctive architecture, cultural institutions, and economic opportunities, {city.title()} continues to evolve while maintaining its unique character and heritage."""
    
    def list_files(self) -> List[str]:
        """List files that would be loaded."""
        files = []
        
        if self.input_files:
            files.extend(self.input_files)
        
        elif self.input_dir:
            dir_path = Path(self.input_dir)
            if dir_path.exists():
                pattern = "**/*" if self.recursive else "*"
                for file_path in dir_path.glob(pattern):
                    if (file_path.is_file() and 
                        (not self.required_exts or file_path.suffix in self.required_exts)):
                        files.append(str(file_path))
        
        return files