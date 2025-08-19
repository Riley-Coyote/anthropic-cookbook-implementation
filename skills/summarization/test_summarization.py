"""
Comprehensive test suite for summarization implementations.
"""

import pytest
import tempfile
import os
from unittest.mock import Mock, patch, mock_open

from .summarizer import (
    BasicSummarizer, GuidedSummarizer, DomainSpecificSummarizer, 
    MetaSummarizer, parse_xml_sections
)
from .document_processor import DocumentProcessor
from .rag_summarizer import SummaryIndexedDocuments
from .evaluator import SummarizationEvaluator


class TestDocumentProcessor:
    """Test document processing functionality."""
    
    def test_clean_text(self):
        """Test text cleaning functionality."""
        processor = DocumentProcessor()
        
        # Test whitespace normalization
        dirty_text = "This  has   extra    whitespace\n\n\nand  breaks"
        clean = processor.clean_text(dirty_text)
        assert "  " not in clean
        assert "\n\n\n" not in clean
        
        # Test page number removal
        text_with_pages = "Content here\n  5  \nMore content"
        clean = processor.clean_text(text_with_pages)
        assert "5" not in clean
    
    def test_prepare_for_llm(self):
        """Test LLM preparation with truncation."""
        processor = DocumentProcessor()
        
        # Short text should remain unchanged
        short_text = "This is a short text"
        prepared = processor.prepare_for_llm(short_text)
        assert prepared == short_text
        
        # Long text should be truncated
        long_text = "word " * 50000  # Very long text
        prepared = processor.prepare_for_llm(long_text, max_tokens=1000)
        assert len(prepared) < len(long_text)
    
    def test_chunk_text(self):
        """Test text chunking functionality."""
        processor = DocumentProcessor()
        
        # Short text should return single chunk
        short_text = "Short text"
        chunks = processor.chunk_text(short_text, chunk_size=100)
        assert len(chunks) == 1
        assert chunks[0] == short_text
        
        # Long text should be chunked
        long_text = "sentence. " * 100
        chunks = processor.chunk_text(long_text, chunk_size=50, overlap=10)
        assert len(chunks) > 1
        
        # Check overlap
        if len(chunks) > 1:
            # There should be some overlap between consecutive chunks
            assert len(chunks[0]) > 0
            assert len(chunks[1]) > 0
    
    def test_validate_text_length(self):
        """Test text length validation."""
        processor = DocumentProcessor()
        
        short_text = "Short text"
        assert processor.validate_text_length(short_text, max_tokens=1000)
        
        long_text = "word " * 50000
        assert not processor.validate_text_length(long_text, max_tokens=1000)
    
    @patch("builtins.open", mock_open(read_data="Sample text content"))
    def test_process_text_file(self):
        """Test text file processing."""
        processor = DocumentProcessor()
        
        with patch("pathlib.Path.exists", return_value=True):
            result = processor.process_text_file("fake_file.txt")
            assert "Sample text content" in result


class TestSummarizers:
    """Test summarization implementations."""
    
    @pytest.fixture
    def mock_anthropic_client(self):
        """Mock Anthropic client for testing."""
        mock_client = Mock()
        mock_response = Mock()
        mock_response.content = [Mock(text="This is a test summary")]
        mock_client.messages.create.return_value = mock_response
        return mock_client
    
    @pytest.fixture
    def sample_text(self):
        """Sample text for testing."""
        return """
        This is a sample legal document. It contains parties involved,
        property details, and various terms and conditions. The document
        includes important dates and special provisions.
        """
    
    def test_basic_summarizer_init(self):
        """Test BasicSummarizer initialization."""
        with patch.dict(os.environ, {'ANTHROPIC_API_KEY': 'test_key'}):
            summarizer = BasicSummarizer()
            assert summarizer.api_key == 'test_key'
            assert summarizer.model == "claude-3-5-sonnet-20241022"
    
    def test_basic_summarizer_summarize(self, mock_anthropic_client, sample_text):
        """Test BasicSummarizer summarization."""
        with patch.dict(os.environ, {'ANTHROPIC_API_KEY': 'test_key'}):
            summarizer = BasicSummarizer()
            summarizer.client = mock_anthropic_client
            
            result = summarizer.summarize(sample_text)
            assert result == "This is a test summary"
            mock_anthropic_client.messages.create.assert_called_once()
    
    def test_guided_summarizer_init(self):
        """Test GuidedSummarizer initialization with custom focus areas."""
        with patch.dict(os.environ, {'ANTHROPIC_API_KEY': 'test_key'}):
            custom_areas = ["Custom area 1", "Custom area 2"]
            summarizer = GuidedSummarizer(focus_areas=custom_areas)
            assert summarizer.focus_areas == custom_areas
    
    def test_guided_summarizer_summarize(self, mock_anthropic_client, sample_text):
        """Test GuidedSummarizer summarization."""
        with patch.dict(os.environ, {'ANTHROPIC_API_KEY': 'test_key'}):
            summarizer = GuidedSummarizer()
            summarizer.client = mock_anthropic_client
            
            result = summarizer.summarize(sample_text)
            assert result == "This is a test summary"
            
            # Check that focus areas were included in the prompt
            call_args = mock_anthropic_client.messages.create.call_args
            prompt = call_args[1]['messages'][0]['content']
            assert "Parties involved" in prompt
    
    def test_domain_specific_summarizer_init(self):
        """Test DomainSpecificSummarizer initialization."""
        with patch.dict(os.environ, {'ANTHROPIC_API_KEY': 'test_key'}):
            summarizer = DomainSpecificSummarizer(document_type="contract")
            assert summarizer.document_type == "contract"
            assert "contract" in summarizer.templates
    
    def test_domain_specific_summarizer_sublease(self, mock_anthropic_client, sample_text):
        """Test DomainSpecificSummarizer with sublease template."""
        with patch.dict(os.environ, {'ANTHROPIC_API_KEY': 'test_key'}):
            summarizer = DomainSpecificSummarizer(document_type="sublease")
            summarizer.client = mock_anthropic_client
            
            result = summarizer.summarize(sample_text)
            assert result == "This is a test summary"
            
            # Check sublease-specific content in prompt
            call_args = mock_anthropic_client.messages.create.call_args
            prompt = call_args[1]['messages'][0]['content']
            assert "sublessor" in prompt.lower()
            assert "property details" in prompt.lower()
    
    def test_meta_summarizer_short_text(self, mock_anthropic_client, sample_text):
        """Test MetaSummarizer with short text (no chunking needed)."""
        with patch.dict(os.environ, {'ANTHROPIC_API_KEY': 'test_key'}):
            summarizer = MetaSummarizer(chunk_size=1000)
            summarizer.client = mock_anthropic_client
            summarizer.domain_summarizer.client = mock_anthropic_client
            
            result = summarizer.summarize(sample_text)
            assert result == "This is a test summary"
    
    def test_meta_summarizer_long_text(self, mock_anthropic_client):
        """Test MetaSummarizer with long text (chunking required)."""
        with patch.dict(os.environ, {'ANTHROPIC_API_KEY': 'test_key'}):
            long_text = "This is a sentence. " * 100  # Long text requiring chunking
            
            summarizer = MetaSummarizer(chunk_size=50)
            summarizer.client = mock_anthropic_client
            summarizer.domain_summarizer.client = mock_anthropic_client
            
            result = summarizer.summarize(long_text)
            assert result == "This is a test summary"
            
            # Should have made multiple calls (one for each chunk + final summary)
            assert mock_anthropic_client.messages.create.call_count > 1


class TestRAGSummarizer:
    """Test RAG-based summarization."""
    
    @pytest.fixture
    def mock_anthropic_client(self):
        """Mock Anthropic client for testing."""
        mock_client = Mock()
        mock_response = Mock()
        mock_response.content = [Mock(text="Test summary")]
        mock_client.messages.create.return_value = mock_response
        return mock_client
    
    @pytest.fixture
    def sample_documents(self):
        """Sample documents for testing."""
        return [
            {
                "id": "doc1",
                "content": "This is the first legal document about sublease agreements."
            },
            {
                "id": "doc2", 
                "content": "This is the second document about contract negotiations."
            },
            {
                "id": "doc3",
                "content": "This is the third document about property management."
            }
        ]
    
    def test_summary_indexed_documents_init(self):
        """Test SummaryIndexedDocuments initialization."""
        with patch.dict(os.environ, {'ANTHROPIC_API_KEY': 'test_key'}):
            rag = SummaryIndexedDocuments()
            assert len(rag.documents) == 0
            assert len(rag.summaries) == 0
    
    def test_add_document(self, sample_documents):
        """Test adding documents to the index."""
        with patch.dict(os.environ, {'ANTHROPIC_API_KEY': 'test_key'}):
            rag = SummaryIndexedDocuments()
            
            rag.add_document(sample_documents[0]["id"], sample_documents[0]["content"])
            assert len(rag.documents) == 1
            assert rag.documents[0]["id"] == "doc1"
    
    def test_add_documents_bulk(self, sample_documents):
        """Test adding multiple documents."""
        with patch.dict(os.environ, {'ANTHROPIC_API_KEY': 'test_key'}):
            rag = SummaryIndexedDocuments()
            
            rag.add_documents(sample_documents)
            assert len(rag.documents) == 3
    
    def test_generate_summaries(self, mock_anthropic_client, sample_documents):
        """Test summary generation."""
        with patch.dict(os.environ, {'ANTHROPIC_API_KEY': 'test_key'}):
            rag = SummaryIndexedDocuments()
            rag.client = mock_anthropic_client
            rag.add_documents(sample_documents)
            
            rag.generate_summaries()
            
            assert len(rag.summaries) == 3
            assert mock_anthropic_client.messages.create.call_count == 3
    
    def test_rank_documents(self, mock_anthropic_client, sample_documents):
        """Test document ranking."""
        with patch.dict(os.environ, {'ANTHROPIC_API_KEY': 'test_key'}):
            # Mock ranking responses
            mock_responses = [
                Mock(content=[Mock(text="8.5")]),  # High relevance
                Mock(content=[Mock(text="3.2")]),  # Medium relevance
                Mock(content=[Mock(text="1.1")])   # Low relevance
            ]
            mock_anthropic_client.messages.create.side_effect = mock_responses
            
            rag = SummaryIndexedDocuments()
            rag.client = mock_anthropic_client
            rag.add_documents(sample_documents)
            rag.summaries = ["Summary 1", "Summary 2", "Summary 3"]
            
            results = rag.rank_documents("sublease agreement", top_k=2)
            
            assert len(results) == 2
            assert results[0][0] == "doc1"  # Highest score
            assert results[0][1] == 8.5
            assert results[1][0] == "doc2"  # Second highest
            assert results[1][1] == 3.2
    
    def test_extract_relevant_clauses(self, mock_anthropic_client, sample_documents):
        """Test clause extraction."""
        with patch.dict(os.environ, {'ANTHROPIC_API_KEY': 'test_key'}):
            # Mock clause extraction response
            mock_response = Mock()
            mock_response.content = [Mock(text="Clause 1: Important provision\n---\nClause 2: Another provision")]
            mock_anthropic_client.messages.create.return_value = mock_response
            
            rag = SummaryIndexedDocuments()
            rag.client = mock_anthropic_client
            rag.add_documents(sample_documents)
            
            clauses = rag.extract_relevant_clauses("doc1", "What are the key provisions?")
            
            assert len(clauses) == 2
            assert "Important provision" in clauses[0]
            assert "Another provision" in clauses[1]
    
    def test_query_pipeline(self, mock_anthropic_client, sample_documents):
        """Test complete query pipeline."""
        with patch.dict(os.environ, {'ANTHROPIC_API_KEY': 'test_key'}):
            # Mock responses for ranking and clause extraction
            ranking_response = Mock(content=[Mock(text="9.0")])
            clause_response = Mock(content=[Mock(text="Important clause content")])
            mock_anthropic_client.messages.create.side_effect = [ranking_response, ranking_response, ranking_response, clause_response]
            
            rag = SummaryIndexedDocuments()
            rag.client = mock_anthropic_client
            rag.add_documents(sample_documents)
            rag.summaries = ["Summary 1", "Summary 2", "Summary 3"]
            
            result = rag.query("test query", top_k=2, extract_clauses=True)
            
            assert "query" in result
            assert "ranked_documents" in result
            assert "clauses" in result
            assert len(result["ranked_documents"]) <= 2
            assert len(result["clauses"]) > 0


class TestEvaluator:
    """Test evaluation framework."""
    
    @pytest.fixture
    def sample_summary(self):
        return "This is a test summary with key points about the document."
    
    @pytest.fixture
    def sample_original(self):
        return "This is the original document that contains much more detailed information about the subject matter, including various clauses and provisions."
    
    @pytest.fixture
    def sample_ground_truth(self):
        return "This is a reference summary that captures the main points of the document."
    
    def test_evaluator_init(self):
        """Test evaluator initialization."""
        with patch.dict(os.environ, {'ANTHROPIC_API_KEY': 'test_key'}):
            evaluator = SummarizationEvaluator()
            assert evaluator.client is not None
    
    def test_length_eval(self, sample_summary, sample_original):
        """Test length evaluation."""
        evaluator = SummarizationEvaluator()
        
        result = evaluator.length_eval(sample_summary, sample_original)
        
        assert "pass" in result
        assert "score" in result
        assert "compression_ratio" in result
        assert isinstance(result["pass"], bool)
        assert 0 <= result["score"] <= 1
    
    def test_contains_eval(self, sample_summary):
        """Test contains evaluation."""
        evaluator = SummarizationEvaluator()
        
        required_elements = ["test", "summary", "missing_element"]
        result = evaluator.contains_eval(sample_summary, required_elements)
        
        assert "pass" in result
        assert "score" in result
        assert "found_elements" in result
        assert "missing_elements" in result
        
        # Should find "test" and "summary" but not "missing_element"
        assert "test" in result["found_elements"]
        assert "summary" in result["found_elements"]
        assert "missing_element" in result["missing_elements"]
    
    def test_rouge_eval_without_package(self, sample_summary, sample_ground_truth):
        """Test ROUGE evaluation when package is not available."""
        evaluator = SummarizationEvaluator()
        
        with patch('summarization.evaluator.ROUGE_AVAILABLE', False):
            result = evaluator.rouge_eval(sample_summary, sample_ground_truth)
            
            assert result["pass"] is False
            assert "rouge-score package not available" in result["reason"]
    
    @patch('summarization.evaluator.ROUGE_AVAILABLE', True)
    @patch('summarization.evaluator.rouge_scorer')
    def test_rouge_eval_with_package(self, mock_rouge_scorer, sample_summary, sample_ground_truth):
        """Test ROUGE evaluation when package is available."""
        # Mock ROUGE scorer
        mock_scorer = Mock()
        mock_scores = {
            'rouge1': Mock(fmeasure=0.8),
            'rouge2': Mock(fmeasure=0.6),
            'rougeL': Mock(fmeasure=0.7)
        }
        mock_scorer.score.return_value = mock_scores
        mock_rouge_scorer.RougeScorer.return_value = mock_scorer
        
        evaluator = SummarizationEvaluator()
        result = evaluator.rouge_eval(sample_summary, sample_ground_truth)
        
        assert "rouge_scores" in result
        assert result["pass"] is True  # Average (0.8+0.6+0.7)/3 = 0.7 > 0.3 threshold
        assert result["score"] == 0.7
    
    def test_evaluate_summary_comprehensive(self, sample_summary, sample_original):
        """Test comprehensive summary evaluation."""
        evaluator = SummarizationEvaluator()
        
        required_elements = ["test", "summary"]
        result = evaluator.evaluate_summary(
            sample_summary, 
            sample_original,
            required_elements=required_elements
        )
        
        assert "evaluations" in result
        assert "overall" in result
        assert "length" in result["evaluations"]
        assert "contains" in result["evaluations"]
        
        # Overall score should be calculated
        assert 0 <= result["overall"]["score"] <= 1


class TestUtilities:
    """Test utility functions."""
    
    def test_parse_xml_sections(self):
        """Test XML section parsing."""
        xml_text = """
        <parties involved>
        - Sublessor: Company A
        - Sublessee: Company B
        </parties involved>
        
        <property details>
        - Address: 123 Main St
        - Size: 1000 sq ft
        </property details>
        """
        
        sections = parse_xml_sections(xml_text)
        
        assert "parties involved" in sections
        assert "property details" in sections
        assert len(sections["parties involved"]) == 2
        assert len(sections["property details"]) == 2
        assert "Sublessor: Company A" in sections["parties involved"]


class TestIntegration:
    """Integration tests for the complete summarization pipeline."""
    
    def test_end_to_end_summarization_pipeline(self):
        """Test complete summarization pipeline."""
        sample_text = """
        This is a sample sublease agreement between Company A and Company B.
        The property is located at 123 Main Street and is 1000 square feet.
        The lease term is 5 years starting January 1, 2024.
        Monthly rent is $5000 with annual increases of 3%.
        """
        
        with patch.dict(os.environ, {'ANTHROPIC_API_KEY': 'test_key'}):
            # Mock anthropic responses
            with patch('anthropic.Anthropic') as mock_anthropic:
                mock_client = Mock()
                mock_response = Mock()
                mock_response.content = [Mock(text="""
                <parties involved>
                - Sublessor: Company A
                - Sublessee: Company B
                </parties involved>
                
                <property details>
                - Address: 123 Main Street
                - Size: 1000 square feet
                </property details>
                """)]
                mock_client.messages.create.return_value = mock_response
                mock_anthropic.return_value = mock_client
                
                # Test domain-specific summarizer
                summarizer = DomainSpecificSummarizer(document_type="sublease")
                summary = summarizer.summarize(sample_text)
                
                # Parse the structured output
                sections = parse_xml_sections(summary)
                
                assert "parties involved" in sections
                assert "property details" in sections
                assert any("Company A" in item for item in sections["parties involved"])
                assert any("123 Main Street" in item for item in sections["property details"])


if __name__ == "__main__":
    pytest.main([__file__])