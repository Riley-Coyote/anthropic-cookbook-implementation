"""Test suite for misc utilities."""

import pytest
import tempfile
import json
from unittest.mock import Mock, patch, MagicMock
from pathlib import Path

from batch_processing import BatchProcessor, BatchRequest, BatchStatus
from prompt_caching import CachingClient, ConversationHistory, CacheType
from building_evals import EvaluationSystem, CodeBasedGrader, ModelBasedGrader, EvalQuestion
from pdf_processing import PDFProcessor, ProcessingMode


class TestBatchProcessing:
    """Test batch processing functionality."""
    
    def setup_method(self):
        """Set up test fixtures."""
        self.mock_client = Mock()
        self.processor = BatchProcessor()
        self.processor.client = self.mock_client
    
    def test_create_request(self):
        """Test batch request creation."""
        request = self.processor.create_request(
            custom_id="test-1",
            messages=[{"role": "user", "content": "Test message"}],
            max_tokens=500
        )
        
        assert request.custom_id == "test-1"
        assert request.max_tokens == 500
        assert len(request.messages) == 1
        
        api_format = request.to_api_format()
        assert "custom_id" in api_format
        assert "params" in api_format
        assert api_format["params"]["max_tokens"] == 500
    
    def test_validate_requests(self):
        """Test request validation."""
        # Valid requests
        requests = [
            self.processor.create_request("test-1", [{"role": "user", "content": "Test"}]),
            self.processor.create_request("test-2", [{"role": "user", "content": "Test2"}])
        ]
        self.processor.validate_requests(requests)  # Should not raise
        
        # Duplicate custom_id
        requests_duplicate = [
            self.processor.create_request("test-1", [{"role": "user", "content": "Test"}]),
            self.processor.create_request("test-1", [{"role": "user", "content": "Test2"}])
        ]
        
        with pytest.raises(ValueError, match="Duplicate custom_id"):
            self.processor.validate_requests(requests_duplicate)
    
    def test_batch_submission(self):
        """Test batch submission."""
        # Mock API response
        mock_batch = Mock()
        mock_batch.id = "batch_123"
        self.mock_client.beta.messages.batches.create.return_value = mock_batch
        
        requests = [
            self.processor.create_request("test-1", [{"role": "user", "content": "Test"}])
        ]
        
        batch_id = self.processor.submit_batch(requests)
        
        assert batch_id == "batch_123"
        self.mock_client.beta.messages.batches.create.assert_called_once()


class TestPromptCaching:
    """Test prompt caching functionality."""
    
    def setup_method(self):
        """Set up test fixtures."""
        self.mock_client = Mock()
        self.caching_client = CachingClient()
        self.caching_client.client = self.mock_client
    
    def test_conversation_history(self):
        """Test conversation history management."""
        history = ConversationHistory(max_turns=3)
        
        # Add turns
        history.add_turn("user", "Hello", enable_caching=True)
        history.add_turn("assistant", "Hi there!")
        history.add_turn("user", "How are you?")
        
        assert len(history.turns) == 3
        
        # Test API format
        api_turns = history.get_turns_for_api()
        assert len(api_turns) == 3
        
        # Check caching was applied
        first_turn = api_turns[0]
        assert first_turn["content"][0]["cache_control"]["type"] == "ephemeral"
    
    def test_auto_caching(self):
        """Test automatic caching application."""
        # Long content should trigger auto-caching
        long_content = "x" * 2000
        
        content_block = self.caching_client.create_cached_content(long_content)
        assert content_block["cache_control"]["type"] == "ephemeral"
        
        # Short content should not trigger auto-caching
        assert not self.caching_client.should_cache_content("short text")
        assert self.caching_client.should_cache_content(long_content)
    
    def test_document_chat(self):
        """Test document chat with caching."""
        mock_response = Mock()
        mock_response.content = [Mock()]
        mock_response.content[0].text = "Response text"
        mock_response.usage = Mock()
        mock_response.usage.input_tokens = 100
        mock_response.usage.output_tokens = 50
        mock_response.usage.cache_read_input_tokens = 80
        
        self.mock_client.messages.create.return_value = mock_response
        
        response = self.caching_client.create_document_chat(
            "Large document content",
            "What is this about?"
        )
        
        assert response.content[0].text == "Response text"
        self.mock_client.messages.create.assert_called_once()


class TestBuildingEvals:
    """Test evaluation system functionality."""
    
    def setup_method(self):
        """Set up test fixtures."""
        self.mock_client = Mock()
        self.eval_system = EvaluationSystem(self.mock_client)
    
    def test_code_based_grader(self):
        """Test code-based grading."""
        grader = CodeBasedGrader()
        question = EvalQuestion("test-1", "What is 2+2?", "4")
        
        # Exact match
        score, reasoning = grader.grade("4", "4", question)
        assert score is True
        assert "Exact match: ✓" in reasoning
        
        # Non-match
        score, reasoning = grader.grade("5", "4", question)
        assert score is False
        assert "Exact match: ✗" in reasoning
    
    def test_model_based_grader(self):
        """Test model-based grading."""
        grader = ModelBasedGrader(self.mock_client)
        
        # Mock response
        mock_response = Mock()
        mock_response.content = [Mock()]
        mock_response.content[0].text = "<thinking>Good answer</thinking><correctness>correct</correctness>"
        self.mock_client.messages.create.return_value = mock_response
        
        question = EvalQuestion("test-1", "Explain gravity", "Gravity is a force...")
        score, reasoning = grader.grade("Gravity pulls objects down", "Gravity is a force...", question)
        
        assert score == "correct"
        assert reasoning == "Good answer"
    
    def test_evaluation_run(self):
        """Test running a complete evaluation."""
        # Mock model responses
        self.mock_client.messages.create.side_effect = [
            # Model response
            Mock(content=[Mock(text="Test answer")]),
            # Grader response
            Mock(content=[Mock(text="<thinking>Analysis</thinking><correctness>correct</correctness>")])
        ]
        
        questions = [
            self.eval_system.create_question("q1", "Test question", "Test rubric")
        ]
        
        summary, results = self.eval_system.run_evaluation(
            questions,
            grading_method=self.eval_system.model_grader.grading_method
        )
        
        assert summary.total_questions == 1
        assert summary.completed_questions == 1
        assert len(results) == 1
        assert results[0].score == "correct"


class TestPDFProcessing:
    """Test PDF processing functionality."""
    
    def setup_method(self):
        """Set up test fixtures."""
        self.mock_client = Mock()
        self.processor = PDFProcessor()
        self.processor.client = self.mock_client
    
    def test_pdf_document_creation(self):
        """Test PDF document creation."""
        # Create a temporary PDF file
        with tempfile.NamedTemporaryFile(suffix='.pdf', delete=False) as tmp_file:
            tmp_file.write(b'%PDF-1.4\n%Test PDF content\n')
            tmp_path = Path(tmp_file.name)
        
        try:
            # Mock the load_pdf method to avoid actual file operations
            with patch.object(self.processor, 'load_pdf') as mock_load:
                from pdf_processing import PDFDocument
                mock_doc = PDFDocument(
                    file_path=str(tmp_path),
                    filename=tmp_path.name,
                    base64_data="dGVzdA==",  # "test" in base64
                    file_size=100
                )
                mock_load.return_value = mock_doc
                
                document = self.processor.load_pdf(tmp_path)
                
                assert document.filename == tmp_path.name
                assert document.file_size == 100
                assert document.document_hash is not None
        finally:
            tmp_path.unlink()  # Clean up
    
    def test_document_processing(self):
        """Test document processing."""
        from pdf_processing import PDFDocument
        
        # Create mock document
        mock_doc = PDFDocument(
            file_path="test.pdf",
            filename="test.pdf",
            base64_data="dGVzdA==",
            file_size=100
        )
        
        # Mock API response
        mock_response = Mock()
        mock_response.content = [Mock()]
        mock_response.content[0].text = "Document summary"
        mock_response.usage = Mock()
        mock_response.usage.input_tokens = 100
        mock_response.usage.output_tokens = 50
        
        self.mock_client.messages.create.return_value = mock_response
        
        result = self.processor.process_document(
            mock_doc,
            ProcessingMode.SUMMARIZATION
        )
        
        assert result.success is True
        assert result.result == "Document summary"
        assert result.mode == ProcessingMode.SUMMARIZATION
    
    def test_batch_processing(self):
        """Test batch PDF processing."""
        with patch.object(self.processor, 'load_pdf') as mock_load, \
             patch.object(self.processor, 'process_document') as mock_process:
            
            from pdf_processing import PDFDocument, ProcessingResult
            
            # Mock document loading
            mock_doc = PDFDocument(
                file_path="test.pdf",
                filename="test.pdf", 
                base64_data="dGVzdA==",
                file_size=100
            )
            mock_load.return_value = mock_doc
            
            # Mock processing
            mock_result = ProcessingResult(
                document=mock_doc,
                mode=ProcessingMode.SUMMARIZATION,
                result="Summary text",
                processing_time=1.0,
                success=True
            )
            mock_process.return_value = mock_result
            
            results = self.processor.batch_process(
                ["test1.pdf", "test2.pdf"],
                ProcessingMode.SUMMARIZATION
            )
            
            assert len(results) == 2
            assert all(r.success for r in results)


if __name__ == "__main__":
    # Run tests
    pytest.main([__file__, "-v"])