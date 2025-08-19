#!/usr/bin/env python3
"""
Test suite for Structured JSON Extraction
"""

import pytest
import json
import sys
import os
from unittest.mock import Mock, patch, MagicMock
from datetime import datetime

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from structured_json_extraction import (
    StructuredJSONExtractor,
    ExtractionType,
    ExtractionResult
)


class TestExtractionResult:
    """Test suite for ExtractionResult class"""
    
    def test_extraction_result_creation(self):
        """Test creating an ExtractionResult"""
        result = ExtractionResult(
            extraction_type=ExtractionType.NAMED_ENTITIES,
            input_text="Test text",
            extracted_data={"entities": []}
        )
        
        assert result.extraction_type == ExtractionType.NAMED_ENTITIES
        assert result.input_text == "Test text"
        assert result.extracted_data == {"entities": []}
        assert result.error is None
        assert result.timestamp is not None
    
    def test_extraction_result_with_error(self):
        """Test ExtractionResult with error"""
        result = ExtractionResult(
            extraction_type=ExtractionType.SENTIMENT_ANALYSIS,
            input_text="Test text",
            extracted_data=None,
            error="API error"
        )
        
        assert result.extracted_data is None
        assert result.error == "API error"
    
    def test_extraction_result_to_dict(self):
        """Test converting ExtractionResult to dictionary"""
        result = ExtractionResult(
            extraction_type=ExtractionType.TEXT_CLASSIFICATION,
            input_text="Short text",
            extracted_data={"category": "tech"}
        )
        
        result_dict = result.to_dict()
        
        assert result_dict["extraction_type"] == "text_classification"
        assert result_dict["input_text"] == "Short text"
        assert result_dict["extracted_data"] == {"category": "tech"}
        assert "timestamp" in result_dict
    
    def test_extraction_result_truncates_long_text(self):
        """Test that long input text is truncated in to_dict"""
        long_text = "x" * 1000
        result = ExtractionResult(
            extraction_type=ExtractionType.ARTICLE_SUMMARY,
            input_text=long_text,
            extracted_data={"summary": "test"}
        )
        
        result_dict = result.to_dict()
        assert len(result_dict["input_text"]) == 503  # 500 + "..."
        assert result_dict["input_text"].endswith("...")


class TestStructuredJSONExtractor:
    """Test suite for StructuredJSONExtractor class"""
    
    def test_initialization_without_api_key(self):
        """Test initialization without API key raises error"""
        with patch.dict(os.environ, {}, clear=True):
            with pytest.raises(ValueError, match="API key not provided"):
                StructuredJSONExtractor(api_key=None)
    
    @patch('structured_json_extraction.Anthropic')
    def test_initialization_with_api_key(self, mock_anthropic):
        """Test successful initialization with API key"""
        extractor = StructuredJSONExtractor(api_key="test_key")
        assert extractor.api_key == "test_key"
        assert extractor.extraction_history == []
        assert extractor.model_name == "claude-3-haiku-20240307"
    
    @patch('structured_json_extraction.Anthropic')
    def test_extract_named_entities(self, mock_anthropic):
        """Test named entity extraction"""
        # Setup mock
        mock_client = MagicMock()
        mock_anthropic.return_value = mock_client
        
        mock_tool_use = Mock()
        mock_tool_use.type = "tool_use"
        mock_tool_use.name = "print_entities"
        mock_tool_use.input = {
            "entities": [
                {
                    "name": "John Smith",
                    "type": "PERSON",
                    "context": "John Smith works at Google",
                    "confidence": 0.95
                },
                {
                    "name": "Google",
                    "type": "ORGANIZATION",
                    "context": "John Smith works at Google",
                    "confidence": 0.98
                }
            ]
        }
        
        mock_response = Mock()
        mock_response.content = [mock_tool_use]
        
        mock_client.messages.create.return_value = mock_response
        
        # Test extraction
        extractor = StructuredJSONExtractor(api_key="test_key")
        result = extractor.extract_named_entities("John Smith works at Google")
        
        assert result.extraction_type == ExtractionType.NAMED_ENTITIES
        assert result.extracted_data is not None
        assert len(result.extracted_data["entities"]) == 2
        assert result.extracted_data["entities"][0]["name"] == "John Smith"
        assert result.error is None
    
    @patch('structured_json_extraction.Anthropic')
    def test_analyze_sentiment(self, mock_anthropic):
        """Test sentiment analysis"""
        # Setup mock
        mock_client = MagicMock()
        mock_anthropic.return_value = mock_client
        
        mock_tool_use = Mock()
        mock_tool_use.type = "tool_use"
        mock_tool_use.name = "print_sentiment_scores"
        mock_tool_use.input = {
            "overall_sentiment": "positive",
            "positive_score": 0.8,
            "negative_score": 0.1,
            "neutral_score": 0.1,
            "confidence": 0.9,
            "emotions": {
                "joy": 0.7,
                "anger": 0.0,
                "fear": 0.0,
                "sadness": 0.0,
                "surprise": 0.2,
                "disgust": 0.0
            }
        }
        
        mock_response = Mock()
        mock_response.content = [mock_tool_use]
        
        mock_client.messages.create.return_value = mock_response
        
        # Test sentiment analysis
        extractor = StructuredJSONExtractor(api_key="test_key")
        result = extractor.analyze_sentiment("This is amazing!")
        
        assert result.extraction_type == ExtractionType.SENTIMENT_ANALYSIS
        assert result.extracted_data["overall_sentiment"] == "positive"
        assert result.extracted_data["positive_score"] == 0.8
        assert result.extracted_data["confidence"] == 0.9
        assert "emotions" in result.extracted_data
    
    @patch('structured_json_extraction.Anthropic')
    def test_classify_text(self, mock_anthropic):
        """Test text classification"""
        # Setup mock
        mock_client = MagicMock()
        mock_anthropic.return_value = mock_client
        
        mock_tool_use = Mock()
        mock_tool_use.type = "tool_use"
        mock_tool_use.name = "print_classification"
        mock_tool_use.input = {
            "primary_category": "Technology",
            "categories": [
                {"name": "Technology", "score": 0.9},
                {"name": "Science", "score": 0.6},
                {"name": "Business", "score": 0.3}
            ],
            "confidence": 0.85
        }
        
        mock_response = Mock()
        mock_response.content = [mock_tool_use]
        
        mock_client.messages.create.return_value = mock_response
        
        # Test classification
        extractor = StructuredJSONExtractor(api_key="test_key")
        categories = ["Technology", "Science", "Business", "Politics"]
        result = extractor.classify_text("AI breakthrough announced", categories)
        
        assert result.extraction_type == ExtractionType.TEXT_CLASSIFICATION
        assert result.extracted_data["primary_category"] == "Technology"
        assert len(result.extracted_data["categories"]) == 3
        assert result.extracted_data["confidence"] == 0.85
    
    @patch('structured_json_extraction.Anthropic')
    def test_extract_key_value_pairs(self, mock_anthropic):
        """Test key-value pair extraction"""
        # Setup mock
        mock_client = MagicMock()
        mock_anthropic.return_value = mock_client
        
        mock_tool_use = Mock()
        mock_tool_use.type = "tool_use"
        mock_tool_use.name = "extract_characteristics"
        mock_tool_use.input = {
            "height": "6 feet",
            "weight": "180 lbs",
            "hair_color": "brown",
            "eye_color": "blue"
        }
        
        mock_response = Mock()
        mock_response.content = [mock_tool_use]
        
        mock_client.messages.create.return_value = mock_response
        
        # Test extraction
        extractor = StructuredJSONExtractor(api_key="test_key")
        result = extractor.extract_key_value_pairs(
            "The person is 6 feet tall, weighs 180 lbs, has brown hair and blue eyes."
        )
        
        assert result.extraction_type == ExtractionType.KEY_VALUE_PAIRS
        assert result.extracted_data["height"] == "6 feet"
        assert result.extracted_data["weight"] == "180 lbs"
        assert result.extracted_data["hair_color"] == "brown"
        assert result.extracted_data["eye_color"] == "blue"
    
    @patch('structured_json_extraction.Anthropic')
    def test_extract_custom_schema(self, mock_anthropic):
        """Test custom schema extraction"""
        # Setup mock
        mock_client = MagicMock()
        mock_anthropic.return_value = mock_client
        
        mock_tool_use = Mock()
        mock_tool_use.type = "tool_use"
        mock_tool_use.name = "extract_data"
        mock_tool_use.input = {
            "name": "John Doe",
            "age": 30,
            "email": "john@example.com"
        }
        
        mock_response = Mock()
        mock_response.content = [mock_tool_use]
        
        mock_client.messages.create.return_value = mock_response
        
        # Test extraction
        extractor = StructuredJSONExtractor(api_key="test_key")
        
        custom_schema = {
            "type": "object",
            "properties": {
                "name": {"type": "string"},
                "age": {"type": "integer"},
                "email": {"type": "string"}
            },
            "required": ["name", "age", "email"]
        }
        
        result = extractor.extract_custom_schema(
            "John Doe is 30 years old. His email is john@example.com",
            custom_schema
        )
        
        assert result.extraction_type == ExtractionType.CUSTOM_SCHEMA
        assert result.extracted_data["name"] == "John Doe"
        assert result.extracted_data["age"] == 30
        assert result.extracted_data["email"] == "john@example.com"
    
    @patch('structured_json_extraction.Anthropic')
    def test_extract_article_summary(self, mock_anthropic):
        """Test article summary extraction"""
        # Setup mock
        mock_client = MagicMock()
        mock_anthropic.return_value = mock_client
        
        mock_tool_use = Mock()
        mock_tool_use.type = "tool_use"
        mock_tool_use.name = "print_summary"
        mock_tool_use.input = {
            "author": "Jane Smith",
            "topics": ["AI", "Ethics"],
            "summary": "An article about AI ethics.",
            "coherence": 85,
            "persuasion": 0.7,
            "key_points": ["Point 1", "Point 2"],
            "counterpoint": "Alternative perspective"
        }
        
        mock_response = Mock()
        mock_response.content = [mock_tool_use]
        
        mock_client.messages.create.return_value = mock_response
        
        # Test extraction
        extractor = StructuredJSONExtractor(api_key="test_key")
        result = extractor.extract_article_summary(
            "Article text here...",
            include_counterpoint=True
        )
        
        assert result.extraction_type == ExtractionType.ARTICLE_SUMMARY
        assert result.extracted_data["author"] == "Jane Smith"
        assert "AI" in result.extracted_data["topics"]
        assert result.extracted_data["coherence"] == 85
        assert "counterpoint" in result.extracted_data
    
    @patch('structured_json_extraction.requests')
    @patch('structured_json_extraction.Anthropic')
    def test_extract_from_url(self, mock_anthropic, mock_requests):
        """Test extraction from URL"""
        # Setup mock for requests
        mock_response = Mock()
        mock_response.status_code = 200
        mock_response.text = "<html><body><p>Test article content</p></body></html>"
        mock_requests.get.return_value = mock_response
        
        # Setup mock for Anthropic
        mock_client = MagicMock()
        mock_anthropic.return_value = mock_client
        
        mock_tool_use = Mock()
        mock_tool_use.type = "tool_use"
        mock_tool_use.name = "print_summary"
        mock_tool_use.input = {"summary": "Test summary"}
        
        mock_api_response = Mock()
        mock_api_response.content = [mock_tool_use]
        
        mock_client.messages.create.return_value = mock_api_response
        
        # Test extraction
        extractor = StructuredJSONExtractor(api_key="test_key")
        result = extractor.extract_from_url(
            "https://example.com/article",
            ExtractionType.ARTICLE_SUMMARY
        )
        
        assert result.extracted_data is not None
        assert mock_requests.get.called
        assert mock_client.messages.create.called
    
    @patch('structured_json_extraction.Anthropic')
    def test_batch_extract(self, mock_anthropic):
        """Test batch extraction"""
        # Setup mock
        mock_client = MagicMock()
        mock_anthropic.return_value = mock_client
        
        mock_tool_use = Mock()
        mock_tool_use.type = "tool_use"
        mock_tool_use.name = "print_sentiment_scores"
        mock_tool_use.input = {
            "overall_sentiment": "positive",
            "positive_score": 0.8,
            "negative_score": 0.1,
            "neutral_score": 0.1,
            "confidence": 0.9
        }
        
        mock_response = Mock()
        mock_response.content = [mock_tool_use]
        
        mock_client.messages.create.return_value = mock_response
        
        # Test batch extraction
        extractor = StructuredJSONExtractor(api_key="test_key")
        texts = ["Text 1", "Text 2", "Text 3"]
        results = extractor.batch_extract(texts, ExtractionType.SENTIMENT_ANALYSIS)
        
        assert len(results) == 3
        assert all(r.extraction_type == ExtractionType.SENTIMENT_ANALYSIS for r in results)
        assert mock_client.messages.create.call_count == 3
    
    @patch('structured_json_extraction.Anthropic')
    def test_extraction_history(self, mock_anthropic):
        """Test extraction history tracking"""
        # Setup mock
        mock_client = MagicMock()
        mock_anthropic.return_value = mock_client
        
        mock_tool_use = Mock()
        mock_tool_use.type = "tool_use"
        mock_tool_use.name = "print_entities"
        mock_tool_use.input = {"entities": []}
        
        mock_response = Mock()
        mock_response.content = [mock_tool_use]
        
        mock_client.messages.create.return_value = mock_response
        
        # Test history
        extractor = StructuredJSONExtractor(api_key="test_key")
        
        assert len(extractor.get_history()) == 0
        
        extractor.extract_named_entities("Text 1")
        extractor.extract_named_entities("Text 2")
        
        history = extractor.get_history()
        assert len(history) == 2
        
        extractor.clear_history()
        assert len(extractor.get_history()) == 0
    
    @patch('structured_json_extraction.Anthropic')
    def test_save_results(self, mock_anthropic, tmp_path):
        """Test saving results to file"""
        # Setup mock
        mock_client = MagicMock()
        mock_anthropic.return_value = mock_client
        
        # Create test results
        extractor = StructuredJSONExtractor(api_key="test_key")
        
        result1 = ExtractionResult(
            extraction_type=ExtractionType.NAMED_ENTITIES,
            input_text="Test 1",
            extracted_data={"entities": []}
        )
        result2 = ExtractionResult(
            extraction_type=ExtractionType.SENTIMENT_ANALYSIS,
            input_text="Test 2",
            extracted_data={"sentiment": "positive"}
        )
        
        extractor.extraction_history = [result1, result2]
        
        # Save results
        output_file = tmp_path / "test_results.json"
        extractor.save_results(str(output_file))
        
        # Verify file was created and contains correct data
        assert output_file.exists()
        
        with open(output_file) as f:
            saved_data = json.load(f)
        
        assert len(saved_data) == 2
        assert saved_data[0]["extraction_type"] == "named_entities"
        assert saved_data[1]["extraction_type"] == "sentiment_analysis"
    
    @patch('structured_json_extraction.Anthropic')
    def test_error_handling(self, mock_anthropic):
        """Test error handling in extraction"""
        # Setup mock to raise an exception
        mock_client = MagicMock()
        mock_anthropic.return_value = mock_client
        mock_client.messages.create.side_effect = Exception("API Error")
        
        # Test extraction with error
        extractor = StructuredJSONExtractor(api_key="test_key")
        result = extractor.extract_named_entities("Test text")
        
        assert result.extracted_data is None
        assert result.error is not None
        assert "API Error" in result.error
        assert len(extractor.get_history()) == 1
    
    @patch('structured_json_extraction.Anthropic')
    def test_no_tool_use_in_response(self, mock_anthropic):
        """Test handling when no tool use is in response"""
        # Setup mock with no tool use
        mock_client = MagicMock()
        mock_anthropic.return_value = mock_client
        
        mock_text_block = Mock()
        mock_text_block.type = "text"
        mock_text_block.text = "Some text response"
        
        mock_response = Mock()
        mock_response.content = [mock_text_block]
        
        mock_client.messages.create.return_value = mock_response
        
        # Test extraction
        extractor = StructuredJSONExtractor(api_key="test_key")
        result = extractor.extract_named_entities("Test text")
        
        assert result.extracted_data is None
        assert result.error == "No extraction found in response"


@pytest.fixture
def extractor():
    """Fixture for StructuredJSONExtractor with mocked Anthropic client"""
    with patch('structured_json_extraction.Anthropic'):
        return StructuredJSONExtractor(api_key="test_key")


def test_extraction_types_enum():
    """Test ExtractionType enum values"""
    assert ExtractionType.ARTICLE_SUMMARY.value == "article_summary"
    assert ExtractionType.NAMED_ENTITIES.value == "named_entities"
    assert ExtractionType.SENTIMENT_ANALYSIS.value == "sentiment_analysis"
    assert ExtractionType.TEXT_CLASSIFICATION.value == "text_classification"
    assert ExtractionType.CUSTOM_SCHEMA.value == "custom_schema"
    assert ExtractionType.KEY_VALUE_PAIRS.value == "key_value_pairs"


def test_integration_flow(extractor):
    """Integration test for complete extraction flow"""
    with patch.object(extractor, '_extract_with_tool') as mock_extract:
        # Setup mock return value
        mock_extract.return_value = ExtractionResult(
            extraction_type=ExtractionType.NAMED_ENTITIES,
            input_text="Test",
            extracted_data={"entities": [{"name": "Test Entity"}]}
        )
        
        # Test multiple extraction types
        extractor.extract_named_entities("Test 1")
        extractor.analyze_sentiment("Test 2")
        extractor.classify_text("Test 3", ["Cat1", "Cat2"])
        extractor.extract_key_value_pairs("Test 4")
        
        assert mock_extract.call_count == 4
        
        # Verify different extraction types were called
        call_args = [call[1]['extraction_type'] for call in mock_extract.call_args_list]
        assert ExtractionType.NAMED_ENTITIES in call_args
        assert ExtractionType.SENTIMENT_ANALYSIS in call_args
        assert ExtractionType.TEXT_CLASSIFICATION in call_args
        assert ExtractionType.KEY_VALUE_PAIRS in call_args


if __name__ == "__main__":
    # Run tests with pytest
    pytest.main([__file__, "-v"])